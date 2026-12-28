"""Parity of the generated source of ionized two-temperature (TTv)
mixtures with Plato's ``get_source`` (get_source_mt_sts,
kinetics_source.F90): the species rows, with the electron in the
electron-impact and associative-ionization kinetics, and the Tv row, which
carries the energy of electron-impact reactions, VT, CV and the
electron-heavy transfer (TE).

The states are those of the ionized source references of hegel-gpus
(tools/nlte/plato_ion_data.py, mode source): three cation fractions, two
densities and the (Th, Tv) pairs of that mode, the ones above Plato's NASA
fits (20000 K) left out. Plato's Python interface continues the fits
there differently from Plato's NASA build, which bandit follows.
"""

import numpy as np
import pytest

from bandit_parity import make_generated_gas
from plato_cassette import plato_available, plato_db_path, plato_source_terms

pytestmark = pytest.mark.skipif(
    not plato_available(), reason="Plato is not available")


cases = [("nitrogen5", "nitrogen5"), ("air11", "air11_park93")]

# The (Th, Tv) pairs of hegel-gpus' source references inside the fits.
temperatures = [
    (9000.0, 3013.7), (4021.3, 8007.9), (15000.0, 12011.3),
    (6500.0, 912.6), (998.0, 1003.3), (6011.0, 5988.7), (300.0, 290.0),
    (250.0, 5013.1), (18000.0, 4521.7), (2500.0, 15017.3),
    (12000.0, 11987.3), (7031.7, 7031.7),
]
cation_fractions = [1e-6, 1e-2, 0.3]
densities = [1e-3, 5e-2]

# Plato raises Th to -0.3333333333 rather than -1/3 in Millikan-White,
# which moves VT by up to ~1e-8 (test_plato_parity.relaxation_time_rtol).
tv_rtol = 2e-8


@pytest.fixture(scope="module", params=cases, ids=lambda c: c[0])
def ionized(request):
    from pyrometheus.bandit.impl.plato import PlatoMechanism
    mixture, reaction_set = request.param
    mech = PlatoMechanism(mixture, reaction_set, "TTv", plato_db_path())
    yield mech, make_generated_gas(mech)
    mech.finalize()


def species_kinds(mech):
    names = mech.species_names
    electron = names.index("em")
    ions = [s for s, name in enumerate(names) if name.endswith("p")]
    neutrals = [s for s in range(len(names))
                if s != electron and s not in ions]
    return electron, ions, neutrals


def partial_densities(mech, gas, cation_fraction, density):
    """:returns: The partial densities of hegel-gpus' point states: the
    cations share *cation_fraction* of the heavy mole fraction, molecules
    and atoms half of the rest each, and the electrons neutralize the
    cations (electronDensity, nlte_species.hpp).
    """
    electron, ions, neutrals = species_kinds(mech)
    weights = gas.molecular_weights
    molecules = [s for s in neutrals
                 if mech.namespace.thermochem.n_vib_modes(s + 1) > 0]
    atoms = [s for s in neutrals if s not in molecules]
    fractions = np.zeros(mech.num_species)
    fractions[ions] = cation_fraction / len(ions)
    fractions[molecules] = 0.5 * (1.0 - cation_fraction) / len(molecules)
    fractions[atoms] = 0.5 * (1.0 - cation_fraction) / len(atoms)
    heavy_weight = fractions @ weights
    rho = density * fractions * weights / heavy_weight
    rho[electron] = sum(weights[electron] / weights[s] * rho[s] for s in ions)
    return rho


def generated_source(gas, rho, temperature):
    density = rho.sum()
    mass_fractions = rho / density
    production = gas.get_net_production_rates(
        density, temperature, mass_fractions) * gas.molecular_weights
    tv_source = gas.get_vibrational_energy_source(
        density, temperature, mass_fractions)
    return production, tv_source


@pytest.mark.parametrize("density", densities)
@pytest.mark.parametrize("cation_fraction", cation_fractions)
@pytest.mark.parametrize("state", temperatures)
def test_ionized_source_matches_plato(ionized, state, cation_fraction,
                                      density):
    mech, gas = ionized
    rho = partial_densities(mech, gas, cation_fraction, density)
    temperature = np.array(state)
    expected = plato_source_terms(
        mech.namespace.thermochem, rho, temperature)
    production, tv_source = generated_source(gas, rho, temperature)
    num_species = mech.num_species
    np.testing.assert_allclose(
        production, expected[:num_species],
        rtol=1e-10, atol=1e-10 * np.abs(expected[:num_species]).max())
    assert tv_source == pytest.approx(expected[num_species + 1], rel=tv_rtol)


@pytest.mark.parametrize("state", [(9000.0, 3013.7), (4021.3, 8007.9),
                                   (15000.0, 12011.3), (2500.0, 15017.3)])
def test_electron_terms_without_molecules_match_plato(ionized, state):
    # Without molecules VT vanishes and CV holds the atoms' electronic
    # energy only, so the Tv row is mostly the electron terms: the energy
    # of electron-impact ionization and TE.
    mech, gas = ionized
    electron, ions, neutrals = species_kinds(mech)
    atoms = [s for s in neutrals
             if mech.namespace.thermochem.n_vib_modes(s + 1) == 0]
    atomic_ions = [s for s in ions
                   if mech.namespace.thermochem.n_vib_modes(s + 1) == 0]
    weights = gas.molecular_weights
    rho = np.zeros(mech.num_species)
    rho[atoms] = 1e-2 / len(atoms)
    rho[atomic_ions] = 1e-3 / len(atomic_ions)
    rho[electron] = sum(weights[electron] / weights[s] * rho[s]
                        for s in atomic_ions)
    temperature = np.array(state)
    expected = plato_source_terms(
        mech.namespace.thermochem, rho, temperature)
    density = rho.sum()
    mass_fractions = rho / density
    assert gas.get_vt_energy_transfer_source(
        density, temperature, mass_fractions) == 0.0
    te = gas.get_electron_heavy_energy_transfer_source(
        density, temperature, mass_fractions)
    _, tv_source = generated_source(gas, rho, temperature)
    num_species = mech.num_species
    assert abs(te) > 1e-3 * abs(expected[num_species + 1])
    assert tv_source == pytest.approx(expected[num_species + 1], rel=1e-12)


def test_electron_terms_vanish_at_thermal_equilibrium(ionized):
    mech, gas = ionized
    rho = partial_densities(mech, gas, 1e-2, 5e-2)
    density = rho.sum()
    temperature = np.array([7031.7, 7031.7])
    assert gas.get_electron_heavy_energy_transfer_source(
        density, temperature, rho / density) == 0.0


def test_species_charges_match_plato(ionized):
    mech, gas = ionized
    electron, ions, neutrals = species_kinds(mech)
    expected = np.zeros(mech.num_species, dtype=int)
    expected[electron] = -1
    expected[ions] = 1
    np.testing.assert_array_equal(gas.species_charges, expected)


@pytest.mark.parametrize("electron_temperature", [50.0, 150000.0])
def test_electron_neutral_table_holds_its_end_values(ionized,
                                                     electron_temperature):
    # Plato clamps Te to its table (apply_bound, transport_function.F90:188).
    mech, gas = ionized
    table = mech.electron_heavy_energy_transfer
    end = (table.table_minimum if electron_temperature < table.table_minimum
           else table.table_maximum)
    q11 = gas.get_electron_neutral_collision_integrals(
        np.array([5000.0, electron_temperature]))
    np.testing.assert_array_equal(
        q11, gas.get_electron_neutral_collision_integrals(
            np.array([5000.0, end])))
    column = 0 if end == table.table_minimum else -1
    np.testing.assert_array_equal(
        q11, [row[column] for row in table.electron_neutral_q11_table])
