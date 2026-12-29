"""Mixture enthalpy and energy of the Fortran that the Bandit Plato
backend generates for ionized multi-temperature mixtures, where the
electron's NASA polynomials are at the electron temperature. The source
is compiled with f2py and compared with a species-by-species sum of its
own species functions, and with the generated Python.

Skipped when gfortran, meson or ninja is unavailable, or when neither
Plato nor its recorded answers are.
"""

import numpy as np
import pytest

from bandit_parity import make_generated_gas
from fortran_build import (
    compile_fortran_module, toolchain_available, toolchain_reason
)
from plato_cassette import plato_available, plato_db_path

if plato_available():
    from pyrometheus.bandit.impl.plato import PlatoMechanism
else:
    PlatoMechanism = None

pytestmark = [
    pytest.mark.skipif(not toolchain_available, reason=toolchain_reason),
    pytest.mark.skipif(
        PlatoMechanism is None,
        reason="neither Plato nor its recorded answers are available",
    ),
]

# (Th, Tv, Te), truncated to the temperatures a case carries.
states = [
    (6500.0, 6500.0, 6500.0),
    (9000.0, 3000.0, 12000.0),
    (4000.0, 8000.0, 5000.0),
]


@pytest.fixture(scope="module", params=["TTv", "TTvTe"])
def gases(request, tmp_path_factory):
    from pyrometheus.codegen.fortran_bandit import FortranBanditCodeGenerator
    transfer = request.param
    mech = PlatoMechanism("air11", "air11_park93", transfer, plato_db_path())
    try:
        module_name = f"libpyro_fortran_plato_air11_{transfer.lower()}"
        source = FortranBanditCodeGenerator.generate(module_name, mech)
        module = compile_fortran_module(
            tmp_path_factory.mktemp(transfer), source, module_name
        )
        python_gas = make_generated_gas(mech)
        yield mech.num_temp, python_gas, getattr(module, module_name)
    finally:
        mech.finalize()


def ionized_mass_fractions(gas):
    """Equal heavy mole fractions, one electron per singly charged ion."""
    names = list(gas.species_names)
    mole_fractions = np.array(
        [0.0 if name == "em" else 1.0 for name in names]
    )
    ions = [index for index, name in enumerate(names) if name.endswith("p")]
    mole_fractions[names.index("em")] = mole_fractions[ions].sum()
    weighted = mole_fractions * gas.molecular_weights
    return weighted / weighted.sum()


def species_sum(python_gas, fortran_gas, temperature, mass_fractions):
    """Return the mixture enthalpy and energy from the Fortran species
    h/RT and e/RT, each species with all temperatures set to its own:
    the electron's (the last one), Th for the rest.
    """
    enthalpy = 0.0
    energy = 0.0
    for index, name in enumerate(python_gas.species_names):
        own = temperature[-1] if name == "em" else temperature[0]
        uniform = np.full(temperature.size, own)
        weight = (mass_fractions[index] * python_gas.gas_constant
                  / python_gas.molecular_weights[index] * own)
        enthalpy += weight * fortran_gas.get_species_enthalpies_rt(
            uniform)[index]
        energy += weight * fortran_gas.get_species_internal_energies_rt(
            uniform)[index]
    return enthalpy, energy


@pytest.mark.parametrize("state", states)
def test_fortran_mixture_energies_sum_species_at_their_temperatures(
        gases, state):
    num_temp, python_gas, fortran_gas = gases
    temperature = np.array(state[:num_temp])
    mass_fractions = ionized_mass_fractions(python_gas)
    enthalpy, energy = species_sum(
        python_gas, fortran_gas, temperature, mass_fractions
    )
    assert fortran_gas.get_mixture_enthalpy_mass(
        temperature, mass_fractions
    ) == pytest.approx(enthalpy, rel=1e-13)
    assert fortran_gas.get_mixture_energy_mass(
        temperature, mass_fractions
    ) == pytest.approx(energy, rel=1e-13)


@pytest.mark.parametrize("state", states)
def test_fortran_mixture_energies_match_generated_python(gases, state):
    num_temp, python_gas, fortran_gas = gases
    temperature = np.array(state[:num_temp])
    mass_fractions = ionized_mass_fractions(python_gas)
    assert fortran_gas.get_mixture_enthalpy_mass(
        temperature, mass_fractions
    ) == pytest.approx(
        python_gas.get_mixture_enthalpy_mass(temperature, mass_fractions),
        rel=1e-13
    )
    assert fortran_gas.get_mixture_energy_mass(
        temperature, mass_fractions
    ) == pytest.approx(
        python_gas.get_mixture_internal_energy_mass(
            temperature, mass_fractions),
        rel=1e-13
    )
