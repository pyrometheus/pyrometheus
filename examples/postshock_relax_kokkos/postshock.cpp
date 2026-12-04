// Post-shock relaxation of air5 in many cells, in one fused Kokkos kernel.
//
// The problem is the adiabatic, constant-volume, two-temperature one of
// ../postshock_relax/adiabatic.py: heavy-particle temperature Th and
// vibrational temperature Tv relax while air dissociates. Every cell is
// an independent copy of it, started from a slightly different Th. One
// thread integrates one cell over the whole time interval, with
//
//   * the right-hand side (chemistry, VT transfer and both energy
//     equations) fused into a single device function that calls the
//     Pyrometheus-generated functions of air5.hpp,
//   * Crank-Nicolson steps, solved by Newton's method with a
//     finite-difference Jacobian and a dense LU factorization, all in
//     the thread's registers and local memory.
//
// See README.txt.

#include <Kokkos_Core.hpp>

#include "pyrometheus_kokkos.hpp"

#include "air5.hpp"
#include "air5_extras.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace pk = pyro::kokkos;

using mech_t = pyro::air5<double>;
using extras_t = pyro::air5_extras;

constexpr int num_species = mech_t::num_species;
constexpr int num_variables = num_species + mech_t::num_temperatures;

// Densities of the species [kg/m^3], then Th and Tv [K].
using state_t = std::array<double, num_variables>;
using matrix_t = std::array<std::array<double, num_variables>, num_variables>;

// {{{ the fused right-hand side

KOKKOS_INLINE_FUNCTION double total_density(state_t const &state)
{
    double density = 0.0;
    for (int i = 0; i < num_species; ++i)
        density += state[i];
    return density;
}

// Pyrometheus's thermochemistry wants mass fractions and temperatures.
KOKKOS_INLINE_FUNCTION mech_t::SpeciesT mass_fractions_of(
    state_t const &state)
{
    const double inverse_density = 1.0 / total_density(state);
    mech_t::SpeciesT mass_fractions;
    for (int i = 0; i < num_species; ++i)
        mass_fractions[i] = state[i] * inverse_density;
    return mass_fractions;
}

KOKKOS_INLINE_FUNCTION mech_t::TemperatureT temperatures_of(
    state_t const &state)
{
    return {state[num_species], state[num_species + 1]};
}

// d(state)/dt. The equations are those of adiabatic.py, whose comments
// explain where they come from.
KOKKOS_INLINE_FUNCTION state_t rhs(state_t const &state)
{
    const auto molecular_weights = extras_t::molecular_weights();
    const auto cv_tr = extras_t::translational_rotational_specific_heat_cv();

    const double density = total_density(state);
    const auto mass_fractions = mass_fractions_of(state);
    const auto temperature = temperatures_of(state);

    auto production_rates = mech_t::get_net_production_rates(
        density, temperature, mass_fractions);
    const double vt_source = mech_t::get_vt_energy_transfer_source(
        density, temperature, mass_fractions);
    const auto tr_energy = mech_t::get_translational_rotational_energy(
        temperature);
    const auto vib_energy = mech_t::get_nasa_polynomial_vibrational_energy(
        temperature);
    const auto vib_cv = mech_t::get_nasa_polynomial_vibrational_specific_heat(
        temperature);

    state_t derivative;
    double chemistry_energy = 0.0, heavy_cv = 0.0, vibrational_cv = 0.0;
    for (int i = 0; i < num_species; ++i) {
        // mol/(m^3 s) -> kg/(m^3 s)
        derivative[i] = production_rates[i] * molecular_weights[i];
        chemistry_energy += derivative[i] * (tr_energy[i] + vib_energy[i]);
        heavy_cv += mass_fractions[i] * cv_tr[i];
        vibrational_cv += mass_fractions[i] * vib_cv[i];
    }
    derivative[num_species] =
        (-chemistry_energy - vt_source) / (density * heavy_cv);
    // Chemistry and the chemistry-vibration coupling cancel in the Tv
    // equation, which leaves VT transfer alone.
    derivative[num_species + 1] = vt_source / (density * vibrational_cv);
    return derivative;
}

// Internal energy per volume [J/m^3], split between Th and Tv as the
// energy equations split it; it is what the integration conserves.
KOKKOS_INLINE_FUNCTION double total_energy(state_t const &state)
{
    const auto temperature = temperatures_of(state);
    const auto tr_energy = mech_t::get_translational_rotational_energy(
        temperature);
    const auto vib_energy = mech_t::get_nasa_polynomial_vibrational_energy(
        temperature);
    double energy = 0.0;
    for (int i = 0; i < num_species; ++i)
        energy += state[i] * (tr_energy[i] + vib_energy[i]);
    return energy;
}

// }}}

// {{{ implicit step

// Newton's method works with scaled corrections: a species density is
// good to a tiny absolute tolerance, a temperature to a relative one.
constexpr double relative_tolerance = 1.0e-8;
constexpr double density_tolerance = 1.0e-14;
constexpr double temperature_tolerance = 1.0e-6;
constexpr int max_newton_iterations = 30;

KOKKOS_INLINE_FUNCTION double tolerance_of(int variable, double value)
{
    const double absolute =
        variable < num_species ? density_tolerance : temperature_tolerance;
    return absolute + relative_tolerance * Kokkos::abs(value);
}

// Forward-difference Jacobian of rhs at *state*, whose derivative is
// *derivative*.
KOKKOS_INLINE_FUNCTION matrix_t jacobian(
    state_t const &state, state_t const &derivative)
{
    matrix_t result;
    for (int j = 0; j < num_variables; ++j) {
        state_t perturbed = state;
        const double scale = j < num_species
            ? Kokkos::max(Kokkos::abs(state[j]), 1.0e-6 * total_density(state))
            : state[j];
        const double step = 1.0e-7 * scale;
        perturbed[j] += step;
        const state_t shifted = rhs(perturbed);
        for (int i = 0; i < num_variables; ++i)
            result[i][j] = (shifted[i] - derivative[i]) / step;
    }
    return result;
}

// In-place LU factorization with partial pivoting.
KOKKOS_INLINE_FUNCTION void lu_factor(
    matrix_t &a, std::array<int, num_variables> &pivot)
{
    for (int k = 0; k < num_variables; ++k) {
        int largest = k;
        for (int i = k + 1; i < num_variables; ++i)
            if (Kokkos::abs(a[i][k]) > Kokkos::abs(a[largest][k]))
                largest = i;
        pivot[k] = largest;
        if (largest != k)
            for (int j = 0; j < num_variables; ++j) {
                const double swapped = a[k][j];
                a[k][j] = a[largest][j];
                a[largest][j] = swapped;
            }
        for (int i = k + 1; i < num_variables; ++i) {
            a[i][k] /= a[k][k];
            for (int j = k + 1; j < num_variables; ++j)
                a[i][j] -= a[i][k] * a[k][j];
        }
    }
}

KOKKOS_INLINE_FUNCTION state_t lu_solve(
    matrix_t const &lu, std::array<int, num_variables> const &pivot,
    state_t right_hand_side)
{
    // The factorization swapped whole rows, so apply every swap before
    // eliminating (as LAPACK's getrs does).
    for (int k = 0; k < num_variables; ++k) {
        const double swapped = right_hand_side[k];
        right_hand_side[k] = right_hand_side[pivot[k]];
        right_hand_side[pivot[k]] = swapped;
    }
    for (int k = 0; k < num_variables; ++k)
        for (int i = k + 1; i < num_variables; ++i)
            right_hand_side[i] -= lu[i][k] * right_hand_side[k];
    for (int i = num_variables - 1; i >= 0; --i) {
        for (int j = i + 1; j < num_variables; ++j)
            right_hand_side[i] -= lu[i][j] * right_hand_side[j];
        right_hand_side[i] /= lu[i][i];
    }
    return right_hand_side;
}

// Factorizes Newton's matrix, I - step_size / 2 * d(rhs)/d(state), at
// *state*, whose derivative is *derivative*.
KOKKOS_INLINE_FUNCTION void factor_newton_matrix(
    state_t const &state, state_t const &derivative, double step_size,
    matrix_t &matrix, std::array<int, num_variables> &pivot)
{
    matrix = jacobian(state, derivative);
    for (int i = 0; i < num_variables; ++i)
        for (int j = 0; j < num_variables; ++j)
            matrix[i][j] = (i == j ? 1.0 : 0.0) - 0.5 * step_size * matrix[i][j];
    lu_factor(matrix, pivot);
}

// One Crank-Nicolson step of size *step_size* from *previous*. Returns
// whether Newton's method converged.
//
// Newton's matrix is kept for as long as it converges well (a chord
// method) and is rebuilt where it does not, as during the first,
// violent steps.
KOKKOS_INLINE_FUNCTION bool crank_nicolson_step(
    state_t const &previous, double step_size, state_t &state)
{
    const state_t previous_derivative = rhs(previous);
    matrix_t matrix;
    std::array<int, num_variables> pivot;
    factor_newton_matrix(
        previous, previous_derivative, step_size, matrix, pivot);

    // Start from the previous state: the problem is so stiff that an
    // explicit Euler predictor overshoots into unphysical temperatures.
    state = previous;

    double previous_error = 0.0;
    for (int iteration = 0; iteration < max_newton_iterations; ++iteration) {
        const state_t derivative = rhs(state);
        state_t residual;
        for (int i = 0; i < num_variables; ++i)
            residual[i] = -(state[i] - previous[i]
                - 0.5 * step_size * (derivative[i] + previous_derivative[i]));
        const state_t correction = lu_solve(matrix, pivot, residual);
        double error = 0.0;
        for (int i = 0; i < num_variables; ++i) {
            state[i] += correction[i];
            error = Kokkos::max(
                error, Kokkos::abs(correction[i]) / tolerance_of(i, state[i]));
        }
        // NaNs compare false, so they are caught here rather than by max.
        if (!(error == error))
            return false;
        if (error < 1.0)
            return true;
        if (iteration > 0 && error > 0.2 * previous_error)
            factor_newton_matrix(
                state, rhs(state), step_size, matrix, pivot);
        previous_error = error;
    }
    return false;
}

// }}}

// {{{ the kernel

using state_view = pk::cell_view<state_t>;
using scalar_view = pk::cell_view<double>;

struct march_cells
{
    state_view state;                  // in: initial state; out: final state
    Kokkos::View<double *> times;      // num_steps + 1 times, the first being 0
    Kokkos::View<double **, Kokkos::LayoutRight> history;  // cell 0's path
    Kokkos::View<int *> failed_steps;  // per cell

    KOKKOS_INLINE_FUNCTION void operator()(int cell) const
    {
        const auto num_steps = times.extent(0) - 1;
        state_t current;
        for (int i = 0; i < num_variables; ++i)
            current[i] = state(cell, i);
        if (cell == 0)
            for (int i = 0; i < num_variables; ++i)
                history(0, i) = current[i];

        int failures = 0;
        for (std::size_t step = 0; step < num_steps; ++step) {
            state_t next;
            if (!crank_nicolson_step(
                    current, times(step + 1) - times(step), next))
                ++failures;
            current = next;
            if (cell == 0)
                for (int i = 0; i < num_variables; ++i)
                    history(step + 1, i) = current[i];
        }

        failed_steps(cell) = failures;
        for (int i = 0; i < num_variables; ++i)
            state(cell, i) = current[i];
    }
};

// }}}

// {{{ driver

struct options
{
    int num_cells = 50000;
    int num_steps = 2000;
    double first_time = 1.0e-8;
    double final_time = 1.0e-3;
    double spread = 0.2;  // the hottest cell starts at (1 + spread) * 1e4 K
    std::string output_dir = ".";
};

options parse_options(int argc, char **argv)
{
    options result;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string name = argv[i], value = argv[i + 1];
        if (name == "--num-cells") result.num_cells = std::stoi(value);
        else if (name == "--num-steps") result.num_steps = std::stoi(value);
        else if (name == "--first-time") result.first_time = std::stod(value);
        else if (name == "--final-time") result.final_time = std::stod(value);
        else if (name == "--spread") result.spread = std::stod(value);
        else if (name == "--output-dir") result.output_dir = value;
        else {
            std::cerr << "unknown option " << name << "\n";
            std::exit(2);
        }
    }
    return result;
}

// What adiabatic.py starts from: cold air at 500 K and 1 kPa, whose heavy
// particles have been shocked to 1e4 K while the vibrational energy
// still sits at 500 K.
state_t initial_state(double heavy_temperature)
{
    constexpr double pressure = 1.0e3, cold_temperature = 500.0;
    const auto molecular_weights = extras_t::molecular_weights();
    std::array<double, num_species> mole_fractions{};
    mole_fractions[mech_t::get_species_index("O2")] = 0.21;
    mole_fractions[mech_t::get_species_index("N2")] = 0.79;
    double mixture_weight = 0.0;
    for (int i = 0; i < num_species; ++i)
        mixture_weight += mole_fractions[i] * molecular_weights[i];
    const double density = pressure * mixture_weight
        / (mech_t::gas_constant * cold_temperature);
    state_t state;
    for (int i = 0; i < num_species; ++i)
        state[i] = density * mole_fractions[i] * molecular_weights[i]
            / mixture_weight;
    state[num_species] = heavy_temperature;
    state[num_species + 1] = cold_temperature;
    return state;
}

void write_history(
    std::string const &path, std::vector<double> const &times,
    Kokkos::View<double **, Kokkos::LayoutRight>::host_mirror_type const &history)
{
    std::ofstream out(path);
    out << std::setprecision(17) << "# time";
    for (int i = 0; i < num_species; ++i)
        out << " density_" << mech_t::species_names[i];
    out << " temperature_heavy temperature_vibrational\n";
    for (std::size_t step = 0; step < times.size(); ++step) {
        out << times[step];
        for (int i = 0; i < num_variables; ++i)
            out << ' ' << history(step, i);
        out << '\n';
    }
}

int main(int argc, char **argv)
{
    Kokkos::initialize(argc, argv);
    int status = 0;
    {
        const options opts = parse_options(argc, argv);
        const int num_cells = opts.num_cells, num_steps = opts.num_steps;

        // The first step reaches first_time, the others are spaced
        // geometrically up to final_time: the relaxation is logarithmic.
        std::vector<double> times(num_steps + 1, 0.0);
        const double ratio = std::pow(
            opts.final_time / opts.first_time, 1.0 / (num_steps - 1));
        for (int step = 1; step <= num_steps; ++step)
            times[step] = opts.first_time * std::pow(ratio, step - 1);

        // Cell 0 is the case of adiabatic.py; the others are hotter.
        state_view state("state", num_cells);
        auto host_state = Kokkos::create_mirror_view(state);
        for (int cell = 0; cell < num_cells; ++cell) {
            const double fraction =
                num_cells > 1 ? double(cell) / (num_cells - 1) : 0.0;
            const state_t initial =
                initial_state(1.0e4 * (1.0 + opts.spread * fraction));
            for (int i = 0; i < num_variables; ++i)
                host_state(cell, i) = initial[i];
        }
        Kokkos::deep_copy(state, host_state);
        auto initial_energy = pk::result_view<&total_energy>(
            "initial_energy", num_cells);
        pk::map_cells<&total_energy>(initial_energy, state);

        Kokkos::View<double *> device_times("times", num_steps + 1);
        Kokkos::deep_copy(device_times, Kokkos::View<const double *,
            Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                times.data(), times.size()));
        Kokkos::View<double **, Kokkos::LayoutRight> history(
            "history", num_steps + 1, num_variables);
        Kokkos::View<int *> failed_steps("failed_steps", num_cells);

        std::cout << "post-shock air5, " << num_cells << " cells, " << num_steps
                  << " steps to " << opts.final_time << " s, on "
                  << Kokkos::DefaultExecutionSpace().name() << "\n";

        Kokkos::fence();
        Kokkos::Timer timer;
        Kokkos::parallel_for(
            "march_cells", Kokkos::RangePolicy<>(0, num_cells),
            march_cells{state, device_times, history, failed_steps});
        Kokkos::fence();
        const double elapsed = timer.seconds();

        auto final_energy = pk::result_view<&total_energy>(
            "final_energy", num_cells);
        pk::map_cells<&total_energy>(final_energy, state);
        Kokkos::fence();

        // {{{ report and write

        auto h_state = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), state);
        auto h_initial = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), initial_energy);
        auto h_final = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), final_energy);
        auto h_failed = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), failed_steps);
        auto h_history = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), history);

        double worst_energy = 0.0, worst_mass = 0.0;
        long failed_cells = 0;
        for (int cell = 0; cell < num_cells; ++cell) {
            const double energy_change =
                (h_final(cell) - h_initial(cell)) / h_initial(cell);
            // Written so that a NaN counts as the worst case.
            if (!(std::abs(energy_change) <= worst_energy))
                worst_energy = std::abs(energy_change);
            double mass = 0.0;
            for (int i = 0; i < num_species; ++i)
                mass += h_state(cell, i);
            worst_mass = std::max(worst_mass, std::abs(
                mass / total_density(initial_state(0.0)) - 1.0));
            failed_cells += h_failed(cell) > 0;
        }
        std::cout << std::setprecision(4)
                  << "integration: " << elapsed << " s ("
                  << num_cells * double(num_steps) / elapsed
                  << " cell-steps/s)\n"
                  << "cell 0 at the end: Th = "
                  << h_state(0, num_species) << " K, Tv = "
                  << h_state(0, num_species + 1) << " K\n"
                  << "hottest cell at the end: Th = "
                  << h_state(num_cells - 1, num_species) << " K, Tv = "
                  << h_state(num_cells - 1, num_species + 1) << " K\n"
                  << "worst relative change in energy " << worst_energy
                  << ", in mass " << worst_mass << "\n"
                  << "cells with a step where Newton failed to converge: "
                  << failed_cells << "\n";
        if (failed_cells > 0)
            status = 1;

        write_history(opts.output_dir + "/cell_zero_history.dat", times,
                      h_history);
        std::ofstream final_out(opts.output_dir + "/final_states.dat");
        final_out << std::setprecision(17) << "# cell";
        for (int i = 0; i < num_species; ++i)
            final_out << " density_" << mech_t::species_names[i];
        final_out << " temperature_heavy temperature_vibrational"
                  << " relative_energy_change\n";
        for (int cell = 0; cell < num_cells; ++cell) {
            final_out << cell;
            for (int i = 0; i < num_variables; ++i)
                final_out << ' ' << h_state(cell, i);
            final_out << ' '
                      << (h_final(cell) - h_initial(cell)) / h_initial(cell)
                      << '\n';
        }

        // }}}
    }
    Kokkos::finalize();
    return status;
}

// }}}
