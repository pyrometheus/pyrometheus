"""The post-shock example that integrates many cells in one Kokkos kernel
(examples/postshock_relax_kokkos), built for a host Kokkos
($PYRO_KOKKOS_ROOT) from the code that generate.py writes, and run on a
few cells. Cell 0 is the case of examples/postshock_relax, so its end
state is checked against Plato's own solution of it, which that example
carries. Skipped without Kokkos or Plato (live or recorded).
"""

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

import plato_cassette
from pyrometheus.codegen.cpp_bandit import kokkos_include_directory
from test_cpp_kokkos import kokkos_compiler

kokkos_root = os.environ.get("PYRO_KOKKOS_ROOT")

pytestmark = [
    pytest.mark.skipif(
        kokkos_root is None or shutil.which("cmake") is None,
        reason="$PYRO_KOKKOS_ROOT is not set, or there is no cmake"),
    pytest.mark.skipif(
        not plato_cassette.plato_available(), reason="plato is not available"),
]

examples = pathlib.Path(__file__).parent.parent / "examples"
example = examples / "postshock_relax_kokkos"
plato_solution = examples / "postshock_relax" / "plato_solution_adiabatic.dat"


def load_generate_script():
    spec = importlib.util.spec_from_file_location(
        "postshock_generate", example / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("postshock_kokkos")
    generated = tmp_path / "generated"
    sys.argv = ["generate.py", "--output-dir", str(generated)]
    load_generate_script().main()
    assert (generated / "air5.hpp").is_file()
    assert (generated / "air5_extras.hpp").is_file()

    build = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(example), "-B", str(build),
         f"-DKokkos_ROOT={kokkos_root}", "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CXX_COMPILER={kokkos_compiler(kokkos_root)}",
         f"-DPYRO_GENERATED_DIR={generated}",
         f"-DPYRO_KOKKOS_INCLUDE_DIR={kokkos_include_directory()}"],
        ["cmake", "--build", str(build)],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    result = subprocess.run(
        [str(build / "postshock"), "--num-cells", "4", "--num-steps", "1000",
         "--output-dir", str(tmp_path)],
        capture_output=True, text=True,
        env={**os.environ, "OMP_NUM_THREADS": "4", "OMP_PROC_BIND": "false"})
    return result, tmp_path


def test_integration_runs_without_newton_failures(run):
    result, _ = run
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cells with a step where Newton failed to converge: 0" in result.stdout


def test_cell_zero_ends_where_plato_does(run):
    _, tmp_path = run
    ours = np.loadtxt(tmp_path / "cell_zero_history.dat")
    plato = np.loadtxt(plato_solution)
    # Plato's last output time is just short of 1e-3 s, where the
    # temperatures vary slowly.
    np.testing.assert_allclose(ours[-1, 6:8], plato[-1, 6:8], rtol=5e-3)
    density = ours[-1, 1:6].sum()
    np.testing.assert_allclose(
        ours[-1, 1:6] / density, plato[-1, 1:6], rtol=0.1, atol=1e-4)


def test_mass_is_conserved_in_every_cell(run):
    _, tmp_path = run
    states = np.loadtxt(tmp_path / "final_states.dat")
    assert states.shape[0] == 4
    initial = np.loadtxt(tmp_path / "cell_zero_history.dat")[0, 1:6].sum()
    np.testing.assert_allclose(states[:, 1:6].sum(axis=1), initial, rtol=1e-12)


def test_hotter_cells_end_hotter(run):
    _, tmp_path = run
    states = np.loadtxt(tmp_path / "final_states.dat")
    assert np.all(np.diff(states[:, 6]) > 0)
