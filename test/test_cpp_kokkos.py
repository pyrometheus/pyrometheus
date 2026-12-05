"""Kokkos offload of the C++ that the Bandit layer generates.

The generated per-cell functions are annotated for host and device, and
``pyrometheus_kokkos.hpp`` maps them over ``Kokkos::View``s, one cell per
thread. Two layers are checked:

* the generated header: every function that can run on a device carries
  ``PYRO_HOST_DEVICE``, and the host-only ones (strings) do not;
* the mapping, in a program built against Kokkos (``$PYRO_KOKKOS_ROOT``,
  the install prefix of a host build) whose results are compared with the
  Python that bandit generates from the same mechanism.

The Kokkos tests are skipped when ``$PYRO_KOKKOS_ROOT`` is not set.

CI does not set these variables, so these tests run only by hand. The
program is built with the compiler recorded in the Kokkos install. When
that is an MPI wrapper (mpicxx), its compiler variable (OMPI_CXX for Open MPI) must
name the compiler that built Kokkos, for example clang++ for an Apple
Clang build.
"""

import os
import pathlib
import re
import shlex
import shutil
import subprocess

import numpy as np
import pytest

import plato_cassette
from pyrometheus.codegen.cpp_bandit import (
    CppBanditCodeGenerator, kokkos_include_directory)
from test_cpp_bandit import CppSpec, make_python_gas

# Install prefixes of Kokkos builds: PYRO_KOKKOS_ROOT for a host one,
# PYRO_KOKKOS_CUDA_ROOT for a CUDA one. A CUDA program is built wherever
# nvcc is, and run through PYRO_KOKKOS_CUDA_LAUNCHER (such as "srun
# --gpus=1") when the build machine has no GPU.
kokkos_roots = {
    "host": os.environ.get("PYRO_KOKKOS_ROOT"),
    "cuda": os.environ.get("PYRO_KOKKOS_CUDA_ROOT"),
}
kokkos_launchers = {
    "host": [],
    "cuda": shlex.split(os.environ.get("PYRO_KOKKOS_CUDA_LAUNCHER", "")),
}

host_only_functions = {"get_species_name", "get_species_index"}

cases = [
    CppSpec("plato", "air5-TTv", ("air5", "air5", "TTv")),
    CppSpec("cantera", "uiuc", ("uiuc",)),
]


@pytest.fixture(params=cases, ids=lambda spec: spec.label)
def spec(request):
    if request.param.library == "plato" and not plato_cassette.plato_available():
        pytest.skip("plato is not available")
    return request.param


@pytest.fixture
def mech(spec):
    mechanism = spec.make_mechanism()
    yield mechanism
    if spec.library == "plato":
        mechanism.finalize()


# {{{ annotations

def static_functions(header):
    """:returns: ``{name: declaration line}`` of the generated static
    member functions.
    """
    pattern = re.compile(
        r"^\s*(?:PYRO_HOST_DEVICE\s+)?static\s+(?!constexpr)[^=;(]*?\b"
        r"(get_\w+|solve_\w+)\s*\(", re.M)
    return {
        match.group(1): match.group(0) for match in pattern.finditer(header)}


def test_header_defines_host_device_macro_only_when_unset(spec, mech):
    header = CppBanditCodeGenerator.generate("annotated", mech)
    assert "#ifndef PYRO_HOST_DEVICE" in header
    # A host compiler must see the macro as nothing, so that existing
    # users of the header are not affected.
    assert "#define PYRO_HOST_DEVICE\n" in header


def test_device_functions_are_annotated(spec, mech):
    header = CppBanditCodeGenerator.generate("annotated", mech)
    functions = static_functions(header)
    assert "get_net_production_rates" in functions
    for name, declaration in functions.items():
        annotated = "PYRO_HOST_DEVICE" in declaration
        assert annotated == (name not in host_only_functions), name


def test_device_compilation_does_not_throw(spec, mech):
    """Exceptions cannot be thrown on a device: the temperature iteration
    gives up there by returning its last iterate.
    """
    header = CppBanditCodeGenerator.generate("annotated", mech)
    if "throw std::runtime_error" not in header:
        pytest.skip("this mechanism generates no temperature iteration")
    before_throw = header.split("throw std::runtime_error")[0]
    assert before_throw.rstrip().endswith("#else")

# }}}


# {{{ Kokkos driver

def kokkos_compiler(root):
    """:returns: The compiler that built the Kokkos install at *root*."""
    configs = pathlib.Path(root).glob(
        "lib*/cmake/Kokkos/KokkosConfigCommon.cmake")
    for config in configs:
        found = re.search(
            r'set\(Kokkos_CXX_COMPILER "([^"]+)"', config.read_text())
        if found:
            return found.group(1)
    raise RuntimeError(f"no Kokkos installation at {root}")


# function -> (python arguments, spelled as the driver's variables)
functions_to_map = {
    "get_density": ("pressure", "temperature", "mass_fractions"),
    "get_species_enthalpies_rt": ("temperature",),
    "get_mixture_internal_energy_mass": ("temperature", "mass_fractions"),
    "get_net_production_rates": ("density", "temperature", "mass_fractions"),
    "get_vibrational_energy_source": ("density", "temperature", "mass_fractions"),
    "get_species_diffusion_fluxes": (
        "temperature", "mass_fractions", "mole_fraction_gradients"),
    "get_species_diffusion_fluxes_from_binary_diffusivities": (
        "temperature", "mole_fractions", "binary_diffusivities",
        "mole_fraction_gradients"),
}


def mole_fraction_gradient_values(num_species):
    """:returns: A mole-fraction gradient [1/m] that every cell shares.
    It sums to zero."""
    values = 100.0 * np.arange(1, num_species + 1)
    return values - values.mean()


# Per-cell inputs that some mapped functions take, made by mapping other
# generated functions first.
derived_inputs = {
    "mole_fractions": ("get_mole_fractions", "mass_fractions"),
    "binary_diffusivities": (
        "get_species_binary_mass_diffusivities", "temperature"),
}

driver_tpl = """
#include "{header_name}"
#include "pyrometheus_kokkos.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>

using mech_t = pyro::{struct_name}<double>;
namespace pk = pyro::kokkos;

template <class View>
void read_cells(View view, std::istream &in)
{{
    auto host = Kokkos::create_mirror_view(view);
    for (std::size_t cell = 0; cell < host.extent(0); ++cell) {{
        if constexpr (View::rank == 1) {{
            in >> host(cell);
        }} else {{
            for (std::size_t i = 0; i < host.extent(1); ++i)
                in >> host(cell, i);
        }}
    }}
    Kokkos::deep_copy(view, host);
}}

template <class View>
void write_cells(std::string const &name, View view, std::ostream &out)
{{
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
    for (std::size_t cell = 0; cell < host.extent(0); ++cell) {{
        out << name;
        if constexpr (View::rank == 1) {{
            out << ' ' << host(cell);
        }} else {{
            for (std::size_t i = 0; i < host.extent(1); ++i)
                out << ' ' << host(cell, i);
        }}
        out << '\\n';
    }}
}}

int main(int argc, char **argv)
{{
    Kokkos::initialize(argc, argv);
    {{
        std::ifstream in(argv[1]);
        std::size_t num_cells;
        in >> num_cells;
        pk::cell_view<mech_t::TemperatureT> temperature("temperature", num_cells);
        pk::cell_view<double> density("density", num_cells);
        pk::cell_view<mech_t::SpeciesT> mass_fractions("y", num_cells);
        read_cells(density, in);
        read_cells(temperature, in);
        read_cells(mass_fractions, in);
        const double pressure = 1.0e5;
{prelude}

        std::cout << std::setprecision(17);
{calls}
    }}
    Kokkos::finalize();
}}
"""

call_tpl = """
        {{
            pk::result_view<&mech_t::{name}> result("{name}", num_cells);
            pk::map_cells<&mech_t::{name}>(result, {arguments});
            Kokkos::fence();
            write_cells("{name}", result, std::cout);
        }}
"""


prelude_tpl = """
        pk::result_view<&mech_t::{function}> {name}("{name}", num_cells);
        pk::map_cells<&mech_t::{function}>({name}, {argument});
"""


def driver_source(struct_name, names, num_species):
    used = {argument for name in names for argument in functions_to_map[name]}
    prelude = ""
    if "mole_fraction_gradients" in used:
        prelude += (
            "        const mech_t::SpeciesT mole_fraction_gradients = {"
            + ", ".join(repr(float(value)) for value in
                        mole_fraction_gradient_values(num_species))
            + "};\n")
    for name, (function, argument) in derived_inputs.items():
        if name in used:
            prelude += prelude_tpl.format(
                name=name, function=function, argument=argument)
    calls = ""
    for name in names:
        arguments = functions_to_map[name]
        calls += call_tpl.format(name=name, arguments=", ".join(arguments))
    return driver_tpl.format(
        header_name=f"{struct_name}.hpp", struct_name=struct_name,
        prelude=prelude, calls=calls)


def build_driver(tmp_path, root, header, struct_name, names, num_species):
    (tmp_path / f"{struct_name}.hpp").write_text(header)
    (tmp_path / "driver.cpp").write_text(
        driver_source(struct_name, names, num_species))
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.18)
project(pyro_kokkos_driver CXX)
find_package(Kokkos REQUIRED)
add_executable(driver driver.cpp)
target_include_directories(driver PRIVATE {tmp_path} {kokkos_include_directory()})
target_link_libraries(driver Kokkos::kokkos)
""")
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build"),
         f"-DKokkos_ROOT={root}", "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CXX_COMPILER={kokkos_compiler(root)}",
         "-DCMAKE_CXX_STANDARD=20"],
        ["cmake", "--build", str(tmp_path / "build")],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"{command[1]} failed:\n{result.stdout[-3000:]}"
                f"\n{result.stderr[-3000:]}")
    return tmp_path / "build" / "driver"


def write_inputs(path, mech, num_cells=64, seed=3):
    rng = np.random.default_rng(seed)
    num_temp = mech.num_temp
    density = rng.uniform(1e-2, 1e-1, num_cells)
    temperature = rng.uniform(1500.0, 9000.0, (num_cells, num_temp))
    if num_temp == 2:  # Tv no hotter than Th, as after a shock wave
        temperature[:, 1] = temperature[:, 0] * rng.uniform(0.3, 1.0, num_cells)
    mass_fractions = rng.uniform(0.05, 1.0, (num_cells, mech.num_species))
    mass_fractions /= mass_fractions.sum(axis=1, keepdims=True)
    with open(path, "w") as f:
        f.write(f"{num_cells}\n")
        for block in (density[:, None], temperature, mass_fractions):
            for row in block:
                f.write(" ".join(f"{x:.17g}" for x in row) + "\n")
    return density, temperature, mass_fractions


def run_driver(driver, inputs, launcher=()):
    result = subprocess.run(
        [*launcher, str(driver), str(inputs)], capture_output=True, text=True,
        env={**os.environ, "OMP_NUM_THREADS": "4"})
    assert result.returncode == 0, result.stderr
    rows = {}
    for line in result.stdout.splitlines():
        name, *values = line.split()
        rows.setdefault(name, []).append([float(v) for v in values])
    return {name: np.array(values) for name, values in rows.items()}


@pytest.fixture(params=list(kokkos_roots))
def backend(request):
    if kokkos_roots[request.param] is None or shutil.which("cmake") is None:
        pytest.skip(f"no Kokkos {request.param} build (and cmake) to use")
    return request.param


def test_kokkos_map_matches_generated_python(spec, mech, backend, tmp_path):
    kokkos_root = kokkos_roots[backend]
    header = CppBanditCodeGenerator.generate("kokkos_mech", mech)
    gas = make_python_gas(mech)
    names = [name for name in functions_to_map if hasattr(gas, name)]
    assert "get_net_production_rates" in names

    driver = build_driver(tmp_path, kokkos_root, header, "kokkos_mech", names,
                          mech.num_species)
    inputs = tmp_path / "inputs.txt"
    density, temperature, mass_fractions = write_inputs(inputs, mech)
    results = run_driver(driver, inputs, kokkos_launchers[backend])

    values = {"pressure": 1.0e5}
    for cell in range(len(density)):
        values.update(
            density=density[cell],
            temperature=(temperature[cell] if mech.num_temp > 1
                         else temperature[cell, 0]),
            mass_fractions=mass_fractions[cell])
        for name, (function, argument) in derived_inputs.items():
            if hasattr(gas, function):
                values[name] = np.asarray(
                    getattr(gas, function)(values[argument]))
        values["mole_fraction_gradients"] = mole_fraction_gradient_values(
            mech.num_species)
        for name in names:
            expected = np.asarray(getattr(gas, name)(
                *[values[argument] for argument in functions_to_map[name]]),
                dtype=float).ravel()
            actual = results[name][cell]
            rtol = 1e-10
            np.testing.assert_allclose(
                actual, expected, rtol=rtol,
                atol=rtol * np.abs(expected).max(), err_msg=f"{name}, cell {cell}")

# }}}
