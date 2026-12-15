"""The collision-integral table lookup, its slopes and the mixture
functions that take the collision integrals as input, in generated C++
with a forward automatic-differentiation scalar, in a Kokkos kernel.

The program instantiates ``get_collision_integrals`` (with the table),
``get_collision_integral_slopes``, ``get_mixture_viscosity``,
``get_species_binary_mass_diffusivities`` and the
``_from_collision_integrals`` forms of these and of the thermal
conductivities, with ``double`` and with ``Sacado::Fad::SFad``, seeded
with the heavy temperature. It also rebuilds the integrals from the
stored ``double`` values and slopes with
``collision_integrals_from_values_and_slopes``, as a caller does that
keeps them between kernels. Checks:

- the lookup's derivative is the slope of the table interval its value
  uses, zero outside the table and at its last node, and equals
  ``get_collision_integral_slopes``.
- the input forms given the looked-up integrals, and given the rebuilt
  ones, give the values and derivatives of the one-call functions.
- the conductivities' input form compiles with Fad, its value equals the
  generated Python, and its derivative equals central differences of the
  generated Python. The one-call conductivities are not instantiated
  with Fad: their conditionals do not compile with Sacado yet.

As for test_cpp_sacado_diffusion, the program needs ``$PYRO_KOKKOS_ROOT``
and ``$PYRO_SACADO_ROOT``, and runs only by hand.
"""

import os
import shutil
import subprocess

import numpy as np
import pytest

import plato_cassette
from pyrometheus.codegen.cpp_bandit import CppBanditCodeGenerator
from test_cpp_bandit import CppSpec, make_python_gas
from test_cpp_kokkos import kokkos_compiler

kokkos_root = os.environ.get("PYRO_KOKKOS_ROOT")
sacado_root = os.environ.get("PYRO_SACADO_ROOT")

pytestmark = pytest.mark.skipif(
    kokkos_root is None or sacado_root is None or shutil.which("cmake") is None
    or not plato_cassette.plato_available(),
    reason="needs Plato (live or recorded), PYRO_KOKKOS_ROOT, "
           "PYRO_SACADO_ROOT and cmake")

cases = [
    CppSpec("plato", "air5-TTv-table", ("air5", "air5", "TTv"),
            collision_integral_table=True),
    CppSpec("plato", "air5-empty-table", ("air5", "air5", "empty"),
            collision_integral_table=True),
]

driver_tpl = """
#include <Kokkos_Core.hpp>
#include <Sacado.hpp>
#define PYRO_HOST_DEVICE KOKKOS_INLINE_FUNCTION
#include "mech.hpp"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <type_traits>

using fad_t = Sacado::Fad::SFad<double, 1>;
using out_t = Kokkos::View<double**>;

template <class S>
struct evaluate
{{
    using mech_t = pyro::mech<S>;
    using mech_d = pyro::mech<double>;
    static constexpr int num_species = mech_t::num_species;
    static constexpr int num_temp = mech_t::num_temperatures;
    static constexpr int num_pairs = mech_t::num_collision_pairs;
    static constexpr int num_values =
        9 * num_pairs + 3 + 3 * num_species * num_species + 2 * num_temp;
    Kokkos::View<double**> state;
    out_t out;

    KOKKOS_INLINE_FUNCTION void store(int cell, int &k, S const &value) const
    {{
        if constexpr (std::is_same_v<S, double>) {{
            out(cell, k++) = value;
        }} else {{
            out(cell, k++) = value.val();
            out(cell, k++) = value.dx(0);
        }}
    }}

    template <class T>
    KOKKOS_INLINE_FUNCTION void store_all(int cell, int &k, T const &values) const
    {{
        for (auto const &row : values)
            for (auto const &value : row)
                store(cell, k, value);
    }}

    KOKKOS_INLINE_FUNCTION void operator()(int cell) const
    {{
        std::array<S, num_temp> temperatures;
        std::array<double, num_temp> plain;
        for (int t = 0; t < num_temp; ++t) {{
            temperatures[t] = state(cell, t);
            plain[t] = state(cell, t);
        }}
        if constexpr (!std::is_same_v<S, double>)
            temperatures[0] = S(1, 0, state(cell, 0));
        typename mech_t::TemperatureT temperature = {temperature_init};
        typename mech_d::TemperatureT plain_temperature = {plain_init};
        typename mech_t::SpeciesT mass_fractions;
        for (int i = 0; i < num_species; ++i)
            mass_fractions[i] = state(cell, num_temp + i);

        const auto integrals = mech_t::get_collision_integrals(temperature);
        const auto slopes = mech_t::get_collision_integral_slopes(temperature);
        // What a caller keeps between kernels: the double values and slopes.
        const auto rebuilt = mech_t::collision_integrals_from_values_and_slopes(
            temperature, mech_d::get_collision_integrals(plain_temperature),
            mech_d::get_collision_integral_slopes(plain_temperature));

        int k = 0;
        store_all(cell, k, integrals);
        store_all(cell, k, slopes);
        store_all(cell, k, rebuilt);
        store(cell, k, mech_t::get_mixture_viscosity(temperature, mass_fractions));
        store(cell, k, mech_t::get_mixture_viscosity_from_collision_integrals(
            temperature, mass_fractions, integrals));
        store(cell, k, mech_t::get_mixture_viscosity_from_collision_integrals(
            temperature, mass_fractions, rebuilt));
        store_all(cell, k,
                  mech_t::get_species_binary_mass_diffusivities(temperature));
        store_all(cell, k,
                  mech_t::get_species_binary_mass_diffusivities_from_collision_integrals(
                      temperature, integrals));
        store_all(cell, k,
                  mech_t::get_species_binary_mass_diffusivities_from_collision_integrals(
                      temperature, rebuilt));
        const auto conductivities =
            mech_t::get_mixture_thermal_conductivities_from_collision_integrals(
                temperature, mass_fractions, integrals);
        const auto conductivities_rebuilt =
            mech_t::get_mixture_thermal_conductivities_from_collision_integrals(
                temperature, mass_fractions, rebuilt);
        for (int t = 0; t < num_temp; ++t)
            store(cell, k, conductivities[t]);
        for (int t = 0; t < num_temp; ++t)
            store(cell, k, conductivities_rebuilt[t]);
    }}
}};

int main(int argc, char **argv)
{{
    Kokkos::initialize(argc, argv);
    {{
        std::ifstream in(argv[1]);
        int num_cells, num_state;
        in >> num_cells >> num_state;
        Kokkos::View<double**> state("state", num_cells, num_state);
        auto host = Kokkos::create_mirror_view(state);
        // std::stod reads inf, which operator>> does not.
        std::string token;
        for (int c = 0; c < num_cells; ++c)
            for (int j = 0; j < num_state; ++j) {{
                in >> token;
                host(c, j) = std::stod(token);
            }}
        Kokkos::deep_copy(state, host);
        constexpr int num_values = evaluate<double>::num_values;
        out_t values("values", num_cells, num_values);
        out_t derivatives("derivatives", num_cells, 2 * num_values);
        Kokkos::parallel_for("double", num_cells,
                             evaluate<double>{{state, values}});
        Kokkos::parallel_for("fad", num_cells,
                             evaluate<fad_t>{{state, derivatives}});
        Kokkos::fence();
        auto v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), values);
        auto d = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), derivatives);
        std::cout << std::setprecision(17);
        for (int c = 0; c < num_cells; ++c) {{
            for (std::size_t j = 0; j < v.extent(1); ++j)
                std::cout << v(c, j) << ' ';
            std::cout << '\\n';
            for (std::size_t j = 0; j < d.extent(1); ++j)
                std::cout << d(c, j) << ' ';
            std::cout << '\\n';
        }}
    }}
    Kokkos::finalize();
}}
"""

# Heavy temperatures between table nodes, 10 K above a node, below and
# above the table, where the lookup is clamped, at its last node, and an
# infinite temperature, which the rebuilt integrals must survive.
heavy_temperatures = [325.0, 1010.0, 9255.0, 150.0, 1.5e5, 100200.0, np.inf]


@pytest.fixture(scope="module", params=cases, ids=lambda spec: spec.label)
def mech(request):
    mechanism = request.param.make_mechanism()
    yield mechanism
    mechanism.finalize()


def state_rows(mech):
    rng = np.random.default_rng(17)
    rows = []
    for heavy in heavy_temperatures:
        mass_fractions = rng.uniform(0.05, 1.0, mech.num_species)
        temperatures = [heavy, 0.8 * heavy][:mech.num_temp]
        rows.append([*temperatures, *(mass_fractions / mass_fractions.sum())])
    return np.array(rows)


def build_driver(tmp_path, header, num_temp):
    def initializer(name):
        if num_temp == 1:
            return f"{name}[0]"
        return "{" + ", ".join(f"{name}[{t}]" for t in range(num_temp)) + "}"

    (tmp_path / "mech.hpp").write_text(header)
    (tmp_path / "driver.cpp").write_text(driver_tpl.format(
        temperature_init=initializer("temperatures"),
        plain_init=initializer("plain")))
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.18)
project(pyro_sacado_collision_integrals CXX)
find_package(Kokkos REQUIRED)
add_executable(driver driver.cpp)
target_include_directories(driver PRIVATE {tmp_path} {sacado_root}/include)
target_link_libraries(driver Kokkos::kokkos)
""")
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build"),
         f"-DKokkos_ROOT={kokkos_root}", "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CXX_COMPILER={kokkos_compiler(kokkos_root)}",
         "-DCMAKE_CXX_STANDARD=20"],
        ["cmake", "--build", str(tmp_path / "build")],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"{command[1]} failed:\n{result.stdout[-3000:]}"
                f"\n{result.stderr[-3000:]}")
    return tmp_path / "build" / "driver"


def interval_slopes(mech, heavy):
    """:returns: The slope of the table interval that the lookup at
    *heavy* uses, ``[kind][pair]``, zero outside the table and at its last
    node."""
    table = mech.collision_integral_table
    if not (table.minimum_temperature <= heavy <= table.maximum_temperature):
        return np.zeros(mech.collision_integral_values.shape[1:])
    inverse_step = 1.0 / table.temperature_step
    left = int((heavy - table.minimum_temperature) * inverse_step)
    right = min(left + 1, table.num_nodes - 1)
    values = mech.collision_integral_values
    return (values[right] - values[left]) * inverse_step


def python_transport(gas, row, num_temp):
    """:returns: The viscosity and the thermal conductivities of the
    generated Python."""
    temperature = row[:num_temp] if num_temp > 1 else row[0]
    mass_fractions = row[num_temp:]
    return np.concatenate([
        np.atleast_1d(gas.get_mixture_viscosity(temperature, mass_fractions)),
        np.atleast_1d(gas.get_mixture_thermal_conductivities(
            temperature, mass_fractions))])


def blocks(sizes):
    start = 0
    for size in sizes:
        yield slice(start, start + size)
        start += size


def test_sacado_collision_integrals_and_input_forms(mech, tmp_path):
    gas = make_python_gas(mech)
    num_temp, num_species = mech.num_temp, mech.num_species
    num_pairs = mech.collision_integral_values.shape[2]
    driver = build_driver(
        tmp_path, CppBanditCodeGenerator.generate("mech", mech), num_temp)
    rows = state_rows(mech)
    inputs = tmp_path / "inputs.txt"
    with open(inputs, "w") as f:
        f.write(f"{rows.shape[0]} {rows.shape[1]}\n")
        for row in rows:
            f.write(" ".join(f"{x:.17g}" for x in row) + "\n")
    result = subprocess.run([str(driver), str(inputs)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()

    num_integrals, num_matrix = 3 * num_pairs, num_species ** 2
    (integrals, slopes, rebuilt, viscosity, viscosity_from, viscosity_rebuilt,
     diffusivities, diffusivities_from, diffusivities_rebuilt,
     conductivities, conductivities_rebuilt) = blocks([
         num_integrals, num_integrals, num_integrals, 1, 1, 1,
         num_matrix, num_matrix, num_matrix, num_temp, num_temp])
    for cell, row in enumerate(rows):
        heavy = row[0]
        temperature = row[:num_temp] if num_temp > 1 else row[0]
        doubles = np.array(lines[2 * cell].split(), dtype=float)
        fads = np.array(lines[2 * cell + 1].split(), dtype=float).reshape(-1, 2)
        message = f"cell {cell}, T = {heavy} K"
        # The rebuilt integrals equal the looked-up ones, also at an infinite
        # temperature (the last node, zero derivative). The derivatives are
        # equal exactly, the values to the rounding of the multiply-add
        # that the compiler may contract differently in double and in Fad.
        np.testing.assert_allclose(fads[rebuilt, 0], fads[integrals, 0],
                                   rtol=4e-16, atol=0, err_msg=message)
        np.testing.assert_array_equal(fads[rebuilt, 1], fads[integrals, 1],
                                      err_msg=message)
        if not np.isfinite(heavy):
            np.testing.assert_array_equal(
                fads[rebuilt, 0],
                np.ravel(mech.collision_integral_values[-1]), err_msg=message)
            np.testing.assert_array_equal(fads[rebuilt, 1], 0.0,
                                          err_msg=message)
            continue

        np.testing.assert_allclose(
            doubles[integrals],
            np.ravel(gas.get_collision_integrals(temperature)),
            rtol=4e-16, atol=0, err_msg=message)
        np.testing.assert_allclose(
            fads[:, 0], doubles, rtol=1e-12, atol=0, err_msg=message)
        # In Fad, the interpolation weight carries the derivative 1 / dT,
        # so each entry's derivative is the interval slope, exactly, and
        # the slope function gives the same numbers.
        expected_slopes = np.ravel(interval_slopes(mech, heavy))
        np.testing.assert_array_equal(
            fads[integrals, 1], expected_slopes, err_msg=message)
        np.testing.assert_array_equal(
            doubles[slopes], expected_slopes, err_msg=message)
        # The input forms, given the looked-up integrals or the integrals
        # rebuilt from stored values and slopes.
        for one_call, from_integrals in (
                (viscosity, viscosity_from),
                (viscosity, viscosity_rebuilt),
                (diffusivities, diffusivities_from),
                (diffusivities, diffusivities_rebuilt),
                (conductivities, conductivities_rebuilt)):
            np.testing.assert_allclose(
                fads[from_integrals], fads[one_call], rtol=1e-14, atol=0,
                err_msg=message)
        # Viscosity and conductivities against the generated Python, and
        # their derivatives against central differences with both probes
        # inside one table interval or both outside the table.
        expected = python_transport(gas, row, num_temp)
        actual = np.concatenate([doubles[viscosity], doubles[conductivities]])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0,
                                   err_msg=message)
        if heavy == mech.collision_integral_table.maximum_temperature:
            continue    # the probes would straddle the last node
        step = 1e-6 * heavy
        plus, minus = row.copy(), row.copy()
        plus[0] += step
        minus[0] -= step
        difference = (python_transport(gas, plus, num_temp)
                      - python_transport(gas, minus, num_temp)) / (2 * step)
        derivative = np.concatenate(
            [fads[viscosity, 1], fads[conductivities, 1]])
        np.testing.assert_allclose(
            derivative, difference, rtol=1e-6,
            atol=1e-6 * np.abs(difference).max(), err_msg=message)
