"""The collision-integral table lookup and the mixture functions that take
the collision integrals as input, in generated C++ with a forward
automatic-differentiation scalar, in a Kokkos kernel.

The program instantiates ``get_collision_integrals`` (with the table),
``get_mixture_viscosity``, ``get_species_binary_mass_diffusivities`` and
their ``_from_collision_integrals`` forms with ``double`` and with
``Sacado::Fad::SFad``, seeded with the heavy temperature. The lookup's
derivative must be the slope of the table interval its value uses, and
zero outside the table. The input forms, given the looked-up values and
derivatives, must give what the other functions give, derivatives
included, so that a caller can look the integrals up in one kernel and
apply the mixture rules in another.

The thermal conductivities are left out: their vibrational heat
capacities hold conditional expressions, which do not compile with
Sacado yet.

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
#include <type_traits>

using fad_t = Sacado::Fad::SFad<double, 1>;
using out_t = Kokkos::View<double**>;

template <class S>
struct evaluate
{{
    using mech_t = pyro::mech<S>;
    static constexpr int num_species = mech_t::num_species;
    static constexpr int num_temp = mech_t::num_temperatures;
    static constexpr int num_pairs = mech_t::num_collision_pairs;
    static constexpr int num_values =
        3 * num_pairs + 2 + 2 * num_species * num_species;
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

    KOKKOS_INLINE_FUNCTION void operator()(int cell) const
    {{
        std::array<S, num_temp> temperatures;
        for (int t = 0; t < num_temp; ++t)
            temperatures[t] = state(cell, t);
        if constexpr (!std::is_same_v<S, double>)
            temperatures[0] = S(1, 0, state(cell, 0));
        typename mech_t::TemperatureT temperature = {temperature_init};
        typename mech_t::SpeciesT mass_fractions;
        for (int i = 0; i < num_species; ++i)
            mass_fractions[i] = state(cell, num_temp + i);
        const auto integrals = mech_t::get_collision_integrals(temperature);
        const S viscosity =
            mech_t::get_mixture_viscosity(temperature, mass_fractions);
        const S viscosity_from =
            mech_t::get_mixture_viscosity_from_collision_integrals(
                temperature, mass_fractions, integrals);
        const auto diffusivities =
            mech_t::get_species_binary_mass_diffusivities(temperature);
        const auto diffusivities_from =
            mech_t::get_species_binary_mass_diffusivities_from_collision_integrals(
                temperature, integrals);
        int k = 0;
        for (int kind = 0; kind < 3; ++kind)
            for (int pair = 0; pair < num_pairs; ++pair)
                store(cell, k, integrals[kind][pair]);
        store(cell, k, viscosity);
        store(cell, k, viscosity_from);
        for (int i = 0; i < num_species; ++i)
            for (int j = 0; j < num_species; ++j)
                store(cell, k, diffusivities[i][j]);
        for (int i = 0; i < num_species; ++i)
            for (int j = 0; j < num_species; ++j)
                store(cell, k, diffusivities_from[i][j]);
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
        for (int c = 0; c < num_cells; ++c)
            for (int j = 0; j < num_state; ++j)
                in >> host(c, j);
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

# Heavy temperatures between table nodes, 10 K above a node, and below
# and above the table, where the lookup is clamped.
heavy_temperatures = [325.0, 1010.0, 9255.0, 150.0, 1.5e5]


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
    temperature_init = (
        "temperatures[0]" if num_temp == 1
        else "{" + ", ".join(f"temperatures[{t}]" for t in range(num_temp))
        + "}")
    (tmp_path / "mech.hpp").write_text(header)
    (tmp_path / "driver.cpp").write_text(
        driver_tpl.format(temperature_init=temperature_init))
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
    *heavy* uses, ``[kind][pair]``, zero outside the table."""
    table = mech.collision_integral_table
    if not (table.minimum_temperature <= heavy <= table.maximum_temperature):
        return np.zeros(mech.collision_integral_values.shape[1:])
    inverse_step = 1.0 / table.temperature_step
    left = int((heavy - table.minimum_temperature) * inverse_step)
    right = min(left + 1, table.num_nodes - 1)
    values = mech.collision_integral_values
    return (values[right] - values[left]) * inverse_step


def python_viscosity(gas, row, num_temp):
    temperature = row[:num_temp] if num_temp > 1 else row[0]
    return gas.get_mixture_viscosity(temperature, row[num_temp:])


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

    integrals = slice(0, 3 * num_pairs)
    viscosity, viscosity_from = 3 * num_pairs, 3 * num_pairs + 1
    diffusivities = slice(viscosity_from + 1,
                          viscosity_from + 1 + num_species ** 2)
    diffusivities_from = slice(diffusivities.stop, None)
    for cell, row in enumerate(rows):
        heavy = row[0]
        temperature = row[:num_temp] if num_temp > 1 else row[0]
        doubles = np.array(lines[2 * cell].split(), dtype=float)
        fads = np.array(lines[2 * cell + 1].split(), dtype=float).reshape(-1, 2)
        message = f"cell {cell}, T = {heavy} K"

        np.testing.assert_allclose(
            doubles[integrals],
            np.ravel(gas.get_collision_integrals(temperature)),
            rtol=4e-16, atol=0, err_msg=message)
        np.testing.assert_allclose(
            fads[:, 0], doubles, rtol=1e-12, atol=0, err_msg=message)
        # In Fad, the interpolation weight carries the derivative 1 / dT,
        # so each entry's derivative is the interval slope, exactly.
        np.testing.assert_array_equal(
            fads[integrals, 1], np.ravel(interval_slopes(mech, heavy)),
            err_msg=message)
        # The input forms, given the looked-up values and slopes.
        for one_call, from_integrals in (
                (viscosity, viscosity_from),
                (diffusivities, diffusivities_from)):
            np.testing.assert_allclose(
                fads[from_integrals], fads[one_call], rtol=1e-14, atol=0,
                err_msg=message)
        # The viscosity's derivative against central differences of the
        # generated Python, both probes inside one table interval.
        step = 1e-6 * heavy
        plus, minus = row.copy(), row.copy()
        plus[0] += step
        minus[0] -= step
        difference = (python_viscosity(gas, plus, num_temp)
                      - python_viscosity(gas, minus, num_temp)) / (2 * step)
        assert fads[viscosity, 1] == pytest.approx(difference, rel=1e-6), (
            message)
