"""The generated C++ electron terms of an ionized two-temperature (TTv)
mechanism with an automatic-differentiation scalar: no conditional
expression on the scalar type in the new functions, and, where Sacado's
headers are given, a Fad build whose values are the double ones and
whose slopes are central differences.

Sacado is found from ``PYROMETHEUS_SACADO_INCLUDE``, a list of include
folders separated by ``:`` (Sacado's and, for a Trilinos built with
Kokkos, Kokkos'). ``PYROMETHEUS_SACADO_LIBS`` holds extra linker
arguments, for instance the Kokkos core library.
"""

import os
import shutil
import subprocess

import numpy as np
import pytest

from plato_cassette import plato_available, plato_db_path

pytestmark = pytest.mark.skipif(
    not plato_available(), reason="Plato is not available")


@pytest.fixture(scope="module")
def header():
    from pyrometheus.bandit.impl.plato import PlatoMechanism
    from pyrometheus.codegen.cpp_bandit import CppBanditCodeGenerator
    mech = PlatoMechanism("nitrogen5", "nitrogen5", "TTv", plato_db_path())
    try:
        yield CppBanditCodeGenerator.generate("nitrogen5_ttv", mech)
    finally:
        mech.finalize()


def electron_function_text(header):
    """:returns: The text of the generated electron-heavy transfer, from
    the table value of a scalar to the end of the TE source.
    """
    start = header.index("electron_table_value(T const &x)")
    end = header.index("get_vibrational_energy_source_from_rates_of_progress")
    return header[start:end]


def test_electron_terms_have_no_conditional_expression(header):
    text = electron_function_text(header)
    assert "get_electron_heavy_energy_transfer_source" in text
    assert "?" not in text


fad_source = r"""
#include <cmath>
#include <cstdio>
#include <Sacado.hpp>
#include "nitrogen5_ttv.hpp"

using G = pyro::nitrogen5_ttv<double>;
using Fad = Sacado::Fad::SFad<double, 2>;
using GF = pyro::nitrogen5_ttv<Fad>;

int main()
{
    G::SpeciesT y = {0.0, 0.5, 0.3, 0.1, 0.1};
    y[0] = G::molecular_weights[0]
        * (y[3] / G::molecular_weights[3] + y[4] / G::molecular_weights[4]);
    const double rho = 5e-2;
    const double states[4][2] = {
        {9000.0, 3013.7}, {4021.3, 8007.9}, {15000.0, 12011.3},
        {2500.0, 150000.0}};
    for (auto const &state : states) {
        G::TemperatureT t = {state[0], state[1]};
        GF::TemperatureT tf = {Fad(2, 0, state[0]), Fad(2, 1, state[1])};
        GF::SpeciesT yf;
        for (int i = 0; i < G::num_species; ++i)
            yf[i] = y[i];
        const double value =
            G::get_electron_heavy_energy_transfer_source(rho, t, y);
        const Fad fad =
            GF::get_electron_heavy_energy_transfer_source(Fad(rho), tf, yf);
        std::printf("%.17e %.17e", value, fad.val());
        for (int k = 0; k < 2; ++k) {
            const double h = 1e-4 * t[k];
            G::TemperatureT up = t, down = t;
            up[k] += h;
            down[k] -= h;
            const double slope = (
                G::get_electron_heavy_energy_transfer_source(rho, up, y)
                - G::get_electron_heavy_energy_transfer_source(rho, down, y)
            ) / (2.0 * h);
            std::printf(" %.17e %.17e", fad.dx(k), slope);
        }
        std::printf("\n");
    }
    return 0;
}
"""


def sacado_flags():
    include = os.environ.get("PYROMETHEUS_SACADO_INCLUDE")
    if not include:
        return None
    flags = [f"-I{folder}" for folder in include.split(":") if folder]
    return flags, os.environ.get("PYROMETHEUS_SACADO_LIBS", "").split()


def test_electron_terms_build_with_sacado_fad(header, tmp_path):
    flags = sacado_flags()
    compiler = shutil.which("c++")
    if flags is None or compiler is None:
        pytest.skip("PYROMETHEUS_SACADO_INCLUDE or a C++ compiler is missing")
    includes, libs = flags
    (tmp_path / "nitrogen5_ttv.hpp").write_text(header)
    (tmp_path / "fad.cpp").write_text(fad_source)
    exe = tmp_path / "fad"
    subprocess.run(
        [compiler, "-std=c++20", "-O1", "-ffp-contract=off",
         f"-I{tmp_path}", *includes, str(tmp_path / "fad.cpp"),
         "-o", str(exe), *libs],
        check=True)
    output = subprocess.run(
        [str(exe)], check=True, capture_output=True, text=True).stdout
    for line in output.strip().split("\n"):
        values = np.array(line.split(), dtype=float)
        value, fad_value = values[:2]
        assert fad_value == pytest.approx(value, rel=1e-14)
        for fad_slope, central in values[2:].reshape(2, 2):
            # A node of the electron-neutral table inside the step would
            # break the central difference, so the states are off nodes.
            assert fad_slope == pytest.approx(central, rel=1e-6, abs=1e-12)


def test_table_state_is_off_nodes():
    # The Te of the Fad states are off the 50 K nodes by more than the
    # central-difference step (1e-4 of Te), except above the table, where
    # the clamp gives slope 0 on both sides.
    for te in (3013.7, 8007.9, 12011.3):
        offset = abs(te / 50.0 - round(te / 50.0)) * 50.0
        assert offset > 1e-4 * te
