"""Generated C++ instantiated with an automatic-differentiation scalar.

Codes that need Jacobians run the generated functions with a forward
automatic-differentiation type as ``ScalarT``, inside device kernels.
Two layers are checked:

* the generated header: every conditional joins two ``ScalarT`` branches
  (expression templates of different types cannot be joined), and no
  function body reads a host constant (a static ``constexpr`` member),
  which device code cannot do;
* a Kokkos program that evaluates every generated function with
  ``Sacado::Fad::SFad`` in a kernel, seeded with the temperatures and the
  density. Values must equal the ``double`` instantiation, and
  derivatives must match central differences of the generated Python.

The program needs a Kokkos install (``$PYRO_KOKKOS_ROOT``, as for
``test_cpp_kokkos``) and Trilinos' Sacado headers
(``$PYRO_SACADO_ROOT``, the install prefix holding
``include/Sacado.hpp``). Without them those tests are skipped.

CI does not set these variables, so the program runs only by hand. It is
built with the compiler recorded in the Kokkos install. When that is an
MPI wrapper (mpicxx), its compiler variable (OMPI_CXX for Open MPI) must
name the compiler that built Kokkos, for example clang++ for an Apple
Clang build.
"""

import inspect
import os
import re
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

cases = [
    CppSpec("plato", "air5-TTv", ("air5", "air5", "TTv")),
    CppSpec("plato", "air5-empty", ("air5", "air5", "empty")),
    CppSpec("cantera", "sandiego", ("sandiego",)),
]


@pytest.fixture(scope="module", params=cases, ids=lambda spec: spec.label)
def mech(request):
    spec = request.param
    if spec.library == "plato" and not plato_cassette.plato_available():
        pytest.skip("plato is not available")
    mechanism = spec.make_mechanism()
    yield mechanism
    if spec.library == "plato":
        mechanism.finalize()


def function_bodies(header):
    """:returns: The header from the first member function on, where
    only device-readable values may appear."""
    return header[header.index("PYRO_HOST_DEVICE\n    static"):]


# {{{ the generated header

def test_conditionals_join_scalar_branches(mech):
    header = CppBanditCodeGenerator.generate("scalar_branches", mech)
    # The temperature iteration picks between two calls that both return
    # ScalarT; every other conditional comes from an expression.
    header = re.sub(r"do_energy\s*\?", "", header)
    branches = re.findall(r"\?\s*(\S{0,8})", header)
    if not branches:
        pytest.skip("this mechanism generates no conditional")
    assert all(branch.startswith("ScalarT(") for branch in branches)
    assert len(branches) == header.count(" : ScalarT(")


def test_function_bodies_read_no_host_constants(mech):
    bodies = function_bodies(
        CppBanditCodeGenerator.generate("no_host_constants", mech))
    for constant in ("gas_constant", "one_atm", "molecular_weights",
                     "inv_molecular_weights"):
        assert re.search(rf"(?<![\w.]){constant}(?!\w)", bodies) is None, \
            constant

# }}}


# {{{ Sacado in a Kokkos kernel

# The arguments a kernel can supply; derivatives are seeded with respect
# to the temperatures and the density.
kernel_arguments = {
    "density": "density",
    "temperature": "temperature",
    "mass_fractions": "mass_fractions",
    "pressure": "pressure",
    "concentrations": "mech_t::get_concentrations(density, mass_fractions)",
    "net_production_rates":
        "mech_t::get_net_production_rates(density, temperature, mass_fractions)",
}

driver_tpl = """
#include <Kokkos_Core.hpp>
#include <Sacado.hpp>
#define PYRO_HOST_DEVICE KOKKOS_INLINE_FUNCTION
#include "{header_name}"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>

constexpr int num_seeds = {num_seeds};
using fad_t = Sacado::Fad::SFad<double, num_seeds>;
using out_t = Kokkos::View<double**>;

// Stores a value, then its derivatives when it has any.
KOKKOS_INLINE_FUNCTION void store(out_t const &out, int cell, int &k, double v)
{{
    out(cell, k++) = v;
}}

KOKKOS_INLINE_FUNCTION void store(out_t const &out, int cell, int &k,
                                  fad_t const &v)
{{
    out(cell, k++) = v.val();
    for (int d = 0; d < num_seeds; ++d)
        out(cell, k++) = v.dx(d);
}}

template <class T, std::size_t N>
KOKKOS_INLINE_FUNCTION void store(out_t const &out, int cell, int &k,
                                  std::array<T, N> const &values)
{{
    for (std::size_t i = 0; i < N; ++i)
        store(out, cell, k, values[i]);
}}

template <class S>
struct evaluate
{{
    using mech_t = pyro::{struct_name}<S>;
    Kokkos::View<double**> state;
    out_t out;

    KOKKOS_INLINE_FUNCTION void operator()(int cell) const
    {{
        constexpr int num_temp = mech_t::num_temperatures;
        std::array<S, num_temp> temperatures;
        for (int t = 0; t < num_temp; ++t)
            temperatures[t] = seed(t, state(cell, 1 + t));
        typename mech_t::TemperatureT temperature = {temperature_init};
        const S density = seed(num_temp, state(cell, 0));
        const S pressure = 1.0e5;
        typename mech_t::SpeciesT mass_fractions;
        for (int i = 0; i < mech_t::num_species; ++i)
            mass_fractions[i] = state(cell, 1 + num_temp + i);
        int k = 0;
{calls}
    }}

    KOKKOS_INLINE_FUNCTION static S seed(int index, double value)
    {{
        if constexpr (std::is_same_v<S, double>)
            return value;
        else
            return S(num_seeds, index, value);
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
        auto host_state = Kokkos::create_mirror_view(state);
        for (int c = 0; c < num_cells; ++c)
            for (int j = 0; j < num_state; ++j)
                in >> host_state(c, j);
        Kokkos::deep_copy(state, host_state);
        out_t values("values", num_cells, {num_values});
        out_t derivatives("derivatives", num_cells,
                          {num_values} * (1 + num_seeds));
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


def mappable_functions(gas):
    """:returns: ``{name: argument names}`` of the generated functions a
    kernel can call from the state alone."""
    functions = {}
    for name in dir(gas):
        if not name.startswith("get_") or name in (
                "get_species_name", "get_species_index", "get_temperature"):
            continue
        parameters = list(inspect.signature(getattr(gas, name)).parameters)
        if parameters and all(p in kernel_arguments for p in parameters):
            functions[name] = parameters
    return functions


def build_driver(tmp_path, header, struct_name, functions, sizes, num_temp):
    calls = "\n".join(
        f"        store(out, cell, k, mech_t::{name}("
        + ", ".join(kernel_arguments[p] for p in parameters) + "));"
        for name, parameters in functions.items())
    temperature_init = (
        "temperatures[0]" if num_temp == 1
        else "{" + ", ".join(f"temperatures[{t}]" for t in range(num_temp))
        + "}")
    (tmp_path / f"{struct_name}.hpp").write_text(header)
    (tmp_path / "driver.cpp").write_text(driver_tpl.format(
        header_name=f"{struct_name}.hpp", struct_name=struct_name,
        num_seeds=num_temp + 1, num_values=sum(sizes.values()),
        temperature_init=temperature_init, calls=calls))
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.18)
project(pyro_sacado_driver CXX)
find_package(Kokkos REQUIRED)
add_executable(driver driver.cpp)
target_include_directories(driver PRIVATE {tmp_path} {sacado_root}/include)
target_link_libraries(driver Kokkos::kokkos)
""")
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build"),
         f"-DKokkos_ROOT={kokkos_root}", "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CXX_COMPILER={kokkos_compiler(kokkos_root)}",
         "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_CXX_FLAGS_RELEASE=-O1"],
        ["cmake", "--build", str(tmp_path / "build")],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"{command[1]} failed:\n{result.stdout[-3000:]}"
                f"\n{result.stderr[-3000:]}")
    return tmp_path / "build" / "driver"


# (density, Th, Tv): away from the NASA interval breaks, the fit bounds
# and the rate floor, where one-sided slopes would spoil differences.
sacado_states = [
    (5e-2, 2500.0, 1800.0),
    (1e-2, 9000.0, 3000.0),
    (2e-2, 4000.0, 7500.0),
]


def state_rows(mech):
    rng = np.random.default_rng(11)
    rows = []
    for density, heavy, vibrational in sacado_states:
        temperature = [heavy, vibrational][:mech.num_temp]
        mass_fractions = rng.uniform(0.05, 1.0, mech.num_species)
        rows.append([density, *temperature,
                     *(mass_fractions / mass_fractions.sum())])
    return np.array(rows)


def python_values(gas, functions, row, num_temp):
    density = row[0]
    temperature = row[1:1 + num_temp] if num_temp > 1 else row[1]
    mass_fractions = row[1 + num_temp:]
    values = {
        "density": density, "temperature": temperature,
        "mass_fractions": mass_fractions, "pressure": 1e5,
    }
    values["concentrations"] = gas.get_concentrations(density, mass_fractions)
    values["net_production_rates"] = gas.get_net_production_rates(
        density, temperature, mass_fractions)
    return {
        name: np.asarray(getattr(gas, name)(
            *[values[p] for p in parameters]), dtype=float).ravel()
        for name, parameters in functions.items()
    }


def central_differences(gas, functions, row, num_temp):
    """:returns: ``{name: (num_entries, num_seeds)}`` of central
    differences in the temperatures, then the density."""
    columns = []
    for seed in range(num_temp + 1):
        index = 1 + seed if seed < num_temp else 0
        step = 1e-6 * row[index]
        plus, minus = row.copy(), row.copy()
        plus[index] += step
        minus[index] -= step
        up = python_values(gas, functions, plus, num_temp)
        down = python_values(gas, functions, minus, num_temp)
        columns.append({name: (up[name] - down[name]) / (2 * step)
                        for name in functions})
    return {name: np.stack([column[name] for column in columns], axis=-1)
            for name in functions}


@pytest.mark.skipif(
    kokkos_root is None or sacado_root is None or shutil.which("cmake") is None,
    reason="needs PYRO_KOKKOS_ROOT, PYRO_SACADO_ROOT and cmake")
def test_sacado_kernel_matches_double_and_differences(mech, tmp_path):
    gas = make_python_gas(mech)
    functions = mappable_functions(gas)
    assert "get_net_production_rates" in functions
    num_temp = mech.num_temp
    rows = state_rows(mech)
    reference = [python_values(gas, functions, row, num_temp) for row in rows]
    sizes = {name: reference[0][name].size for name in functions}

    header = CppBanditCodeGenerator.generate("sacado_mech", mech)
    driver = build_driver(
        tmp_path, header, "sacado_mech", functions, sizes, num_temp)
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
        differences = central_differences(gas, functions, row, num_temp)
        offset = 0
        for name in functions:
            size = sizes[name]
            value = doubles[offset:offset + size]
            fad = fads[offset:offset + size]
            offset += size
            expected = reference[cell][name]
            scale = np.abs(expected).max()
            # The double instantiation is the one the parity suites check.
            np.testing.assert_allclose(
                value, expected, rtol=1e-10, atol=1e-10 * scale,
                err_msg=f"{name}, cell {cell}, double")
            np.testing.assert_allclose(
                fad[:, 0], value, rtol=1e-12, atol=1e-12 * scale,
                err_msg=f"{name}, cell {cell}, Fad value")
            slope = differences[name]
            np.testing.assert_allclose(
                fad[:, 1:], slope, rtol=1e-5,
                atol=1e-5 * max(np.abs(slope).max(), 1e-300),
                err_msg=f"{name}, cell {cell}, derivatives")

# }}}


# vim: foldmethod=marker
