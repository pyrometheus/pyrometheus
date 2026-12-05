"""The Stefan-Maxwell diffusion fluxes of the generated C++ with a forward
automatic-differentiation scalar, in a Kokkos kernel.

The program instantiates ``get_species_diffusion_fluxes`` and
``get_species_diffusion_fluxes_from_binary_diffusivities`` (with the
mole fractions and binary diffusivities it computes from the state) with
``double`` and with ``Sacado::Fad::SFad``, seeded with the temperatures
and the first mass fraction. Values must equal the ``double``
instantiation and the generated Python, and derivatives must match
central differences of the generated Python.

Only these functions are instantiated: other generated functions with
conditional expressions do not compile with Sacado yet. The program
needs a Kokkos install (``$PYRO_KOKKOS_ROOT``, as for
``test_cpp_kokkos``) and Trilinos' Sacado headers (``$PYRO_SACADO_ROOT``,
the install prefix holding ``include/Sacado.hpp``), and is skipped
without them.

CI does not set these variables, so these tests run only by hand. The
program is built with the compiler recorded in the Kokkos install. When
that is an MPI wrapper (mpicxx), its compiler variable (OMPI_CXX for Open MPI) must
name the compiler that built Kokkos, for example clang++ for an Apple
Clang build.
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
    CppSpec("plato", "air5-TTv", ("air5", "air5", "TTv")),
    CppSpec("plato", "air5-empty", ("air5", "air5", "empty")),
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

constexpr int num_seeds = {num_seeds};
using fad_t = Sacado::Fad::SFad<double, num_seeds>;
using out_t = Kokkos::View<double**>;

template <class S>
struct evaluate
{{
    using mech_t = pyro::mech<S>;
    static constexpr int num_species = mech_t::num_species;
    static constexpr int num_temp = mech_t::num_temperatures;
    Kokkos::View<double**> state;
    out_t out;

    KOKKOS_INLINE_FUNCTION static S seed(int index, double value)
    {{
        if constexpr (std::is_same_v<S, double>)
            return value;
        else
            return S(num_seeds, index, value);
    }}

    KOKKOS_INLINE_FUNCTION void store(int cell, int &k, S const &value) const
    {{
        if constexpr (std::is_same_v<S, double>) {{
            out(cell, k++) = value;
        }} else {{
            out(cell, k++) = value.val();
            for (int d = 0; d < num_seeds; ++d)
                out(cell, k++) = value.dx(d);
        }}
    }}

    KOKKOS_INLINE_FUNCTION void operator()(int cell) const
    {{
        std::array<S, num_temp> temperatures;
        for (int t = 0; t < num_temp; ++t)
            temperatures[t] = seed(t, state(cell, t));
        typename mech_t::TemperatureT temperature = {temperature_init};
        typename mech_t::SpeciesT mass_fractions, gradients;
        for (int i = 0; i < num_species; ++i) {{
            mass_fractions[i] = state(cell, num_temp + i);
            gradients[i] = state(cell, num_temp + num_species + i);
        }}
        mass_fractions[0] = seed(num_temp, state(cell, num_temp));
        const auto fluxes = mech_t::get_species_diffusion_fluxes(
            temperature, mass_fractions, gradients);
        const auto fluxes_from =
            mech_t::get_species_diffusion_fluxes_from_binary_diffusivities(
                temperature, mech_t::get_mole_fractions(mass_fractions),
                mech_t::get_species_binary_mass_diffusivities(temperature),
                gradients);
        int k = 0;
        for (int i = 0; i < num_species; ++i)
            store(cell, k, fluxes[i]);
        for (int i = 0; i < num_species; ++i)
            store(cell, k, fluxes_from[i]);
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
        constexpr int num_values = 2 * evaluate<double>::num_species;
        out_t values("values", num_cells, num_values);
        out_t derivatives("derivatives", num_cells, num_values * (1 + num_seeds));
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

# (Th, Tv) away from the NASA interval breaks and the fit bounds.
diffusion_states = [(2500.0, 1800.0), (9000.0, 3000.0), (4000.0, 7500.0)]


@pytest.fixture(scope="module", params=cases, ids=lambda spec: spec.label)
def mech(request):
    mechanism = request.param.make_mechanism()
    yield mechanism
    mechanism.finalize()


def state_rows(mech):
    rng = np.random.default_rng(13)
    rows = []
    for state in diffusion_states:
        mass_fractions = rng.uniform(0.05, 1.0, mech.num_species)
        gradients = rng.normal(scale=100.0, size=mech.num_species)
        rows.append([*state[:mech.num_temp],
                     *(mass_fractions / mass_fractions.sum()),
                     *(gradients - gradients.mean())])
    return np.array(rows)


def python_fluxes(gas, row, num_temp, num_species):
    temperature = row[:num_temp] if num_temp > 1 else row[0]
    mass_fractions = row[num_temp:num_temp + num_species]
    gradients = row[num_temp + num_species:]
    fluxes = gas.get_species_diffusion_fluxes(
        temperature, mass_fractions, gradients)
    fluxes_from = gas.get_species_diffusion_fluxes_from_binary_diffusivities(
        temperature, gas.get_mole_fractions(mass_fractions),
        np.asarray(gas.get_species_binary_mass_diffusivities(temperature)),
        gradients)
    return np.concatenate([np.asarray(fluxes), np.asarray(fluxes_from)])


def central_differences(gas, row, num_temp, num_species):
    """:returns: ``(num_values, num_seeds)``: differences in the
    temperatures, then in the first mass fraction."""
    columns = []
    for index in range(num_temp + 1):
        step = 1e-6 * row[index]
        plus, minus = row.copy(), row.copy()
        plus[index] += step
        minus[index] -= step
        columns.append(
            (python_fluxes(gas, plus, num_temp, num_species)
             - python_fluxes(gas, minus, num_temp, num_species)) / (2 * step))
    return np.stack(columns, axis=-1)


def build_driver(tmp_path, header, num_temp):
    temperature_init = (
        "temperatures[0]" if num_temp == 1
        else "{" + ", ".join(f"temperatures[{t}]" for t in range(num_temp))
        + "}")
    (tmp_path / "mech.hpp").write_text(header)
    (tmp_path / "driver.cpp").write_text(driver_tpl.format(
        num_seeds=num_temp + 1, temperature_init=temperature_init))
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.18)
project(pyro_sacado_diffusion CXX)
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


def test_sacado_diffusion_fluxes_match_double_and_differences(mech, tmp_path):
    gas = make_python_gas(mech)
    num_temp, num_species = mech.num_temp, mech.num_species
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

    num_seeds = num_temp + 1
    for cell, row in enumerate(rows):
        doubles = np.array(lines[2 * cell].split(), dtype=float)
        fads = np.array(lines[2 * cell + 1].split(), dtype=float).reshape(
            -1, 1 + num_seeds)
        expected = python_fluxes(gas, row, num_temp, num_species)
        slopes = central_differences(gas, row, num_temp, num_species)
        for part in (slice(0, num_species), slice(num_species, None)):
            scale = np.abs(expected[part]).max()
            np.testing.assert_allclose(
                doubles[part], expected[part], rtol=1e-12, atol=1e-12 * scale,
                err_msg=f"cell {cell}, double against Python")
            # Sacado may contract multiply-adds differently from double.
            np.testing.assert_allclose(
                fads[part, 0], doubles[part], rtol=1e-12, atol=1e-12 * scale,
                err_msg=f"cell {cell}, Fad value against double")
            slope_scale = np.abs(slopes[part]).max()
            np.testing.assert_allclose(
                fads[part, 1:], slopes[part], rtol=1e-6,
                atol=1e-6 * slope_scale,
                err_msg=f"cell {cell}, Fad derivatives against differences")
