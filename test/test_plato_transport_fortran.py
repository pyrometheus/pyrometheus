"""Parity of the generated Fortran transport and VT energy transfer
subroutines against Plato.

The generated module is compiled with numpy.f2py and its transport
subroutines are compared with Plato's own transport evaluations at
heavy temperatures on Plato's collision-integral table nodes, where its
interpolated tables equal the fits bandit generates. The VT source is
compared with the Landau-Teller part of Plato's Tv-equation source.

Requires Plato or its recorded answers (see :mod:`plato_cassette`),
gfortran, meson and ninja.
"""


import numpy as np
import pytest

from fortran_build import (
    compile_fortran_module,
    toolchain_available,
    toolchain_reason,
)

from plato_cassette import plato_available, plato_db_path, plato_source_terms

try:
    if not plato_available():
        raise ImportError("Plato unavailable")
    from pyrometheus.bandit.impl.plato import PlatoMechanism
    from pyrometheus.codegen.fortran_bandit import FortranBanditCodeGenerator
except ImportError:
    PlatoMechanism = None

pytestmark = [
    pytest.mark.skipif(
        PlatoMechanism is None,
        reason="neither Plato nor its recorded answers are available",
    ),
    pytest.mark.skipif(not toolchain_available, reason=toolchain_reason),
]

# (Th, Tv), with Th on Plato's table nodes (200 K + k 50 K).
states = [(300.0, 300.0), (1000.0, 1000.0), (5050.0, 3000.0), (15000.0, 8000.0)]
mole_fraction_sets = {
    "air": {"N2": 0.79, "O2": 0.21},
    "dissociated": {"N": 0.3, "O": 0.2, "N2": 0.3, "NO": 0.05, "O2": 0.15},
    "atomic": {"N": 0.7, "O": 0.25, "N2": 0.02, "NO": 0.01, "O2": 0.02},
}


class CompiledCase:
    def __init__(self, mech, module):
        self.mech = mech
        self.module = module

    @property
    def oracle(self):
        return self.mech.namespace.thermochem

    def temperature(self, state):
        if self.mech.num_temp == 1:
            return state[0]
        return np.array(state[:self.mech.num_temp])

    def mole_fractions(self, name):
        mole_fractions = np.zeros(self.mech.num_species)
        for species_name, value in mole_fraction_sets[name].items():
            mole_fractions[self.mech.species_index(species_name)] = value
        return mole_fractions / mole_fractions.sum()

    def mass_fractions(self, name):
        weighted = self.mole_fractions(name) * self.mech.molecular_weights
        return weighted / weighted.sum()

    def number_density(self, temperature, mole_fractions, pressure=1e5):
        return self.oracle.number_density(
            pressure, np.atleast_1d(temperature), mole_fractions
        )


@pytest.fixture(scope="module", params=["empty", "TTv"])
def case(request, tmp_path_factory):
    mech = PlatoMechanism("air5", "air5", request.param, plato_db_path())
    fortran_module_name = f"air5_{request.param.lower()}_transport"
    source = FortranBanditCodeGenerator.generate(fortran_module_name, mech)
    module = compile_fortran_module(
        tmp_path_factory.mktemp(fortran_module_name), source,
        f"libpyro_{fortran_module_name}",
    )
    yield CompiledCase(mech, getattr(module, fortran_module_name))
    mech.finalize()


@pytest.mark.parametrize("state", states)
def test_fortran_binary_diffusivities_match_plato(case, state):
    temperature = case.temperature(state)
    mole_fractions = case.mole_fractions("dissociated")
    pressure = 1e5
    expected = case.oracle.binary_diffusion_coefficients(
        case.number_density(temperature, mole_fractions, pressure),
        np.atleast_1d(temperature), mole_fractions
    )
    actual = case.module.get_species_binary_mass_diffusivities(temperature)
    np.testing.assert_allclose(actual / pressure, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("state", states)
def test_fortran_species_viscosities_match_pure_gases_in_plato(case, state):
    temperature = case.temperature(state)
    viscosities = case.module.get_species_viscosities(temperature)
    for species_index in range(case.mech.num_species):
        pure = np.zeros(case.mech.num_species)
        pure[species_index] = 1.0
        expected = case.oracle.viscosity(
            case.number_density(temperature, pure),
            np.atleast_1d(temperature), pure
        )
        assert viscosities[species_index] == pytest.approx(
            expected, rel=1e-10, abs=0)


@pytest.mark.parametrize("composition", mole_fraction_sets)
@pytest.mark.parametrize("state", states)
def test_fortran_mixture_viscosity_matches_plato(case, state, composition):
    temperature = case.temperature(state)
    mole_fractions = case.mole_fractions(composition)
    expected = case.oracle.viscosity(
        case.number_density(temperature, mole_fractions),
        np.atleast_1d(temperature), mole_fractions
    )
    actual = case.module.get_mixture_viscosity(
        temperature, case.mass_fractions(composition))
    assert actual == pytest.approx(expected, rel=1e-11, abs=0)


@pytest.mark.parametrize("composition", mole_fraction_sets)
@pytest.mark.parametrize("state", states)
def test_fortran_thermal_conductivities_match_plato(case, state, composition):
    temperature = case.temperature(state)
    mole_fractions = case.mole_fractions(composition)
    expected = case.oracle.thermal_conductivities(
        case.number_density(temperature, mole_fractions),
        np.atleast_1d(temperature), mole_fractions
    )
    actual = case.module.get_mixture_thermal_conductivities(
        temperature, case.mass_fractions(composition))
    np.testing.assert_allclose(
        np.atleast_1d(actual), expected, rtol=1e-11, atol=0)


@pytest.mark.parametrize("composition", mole_fraction_sets)
@pytest.mark.parametrize("state", states)
def test_fortran_effective_diffusivities_match_plato(case, state, composition):
    temperature = case.temperature(state)
    mole_fractions = case.mole_fractions(composition)
    pressure = 1e5
    expected = case.oracle.effective_diffusion_coefficients(
        case.number_density(temperature, mole_fractions, pressure),
        np.atleast_1d(temperature), mole_fractions
    )
    actual = case.module.get_species_effective_diffusivities(
        pressure, temperature, case.mass_fractions(composition))
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=0)


@pytest.mark.parametrize("position", range(4))
def test_fortran_transport_outside_the_tables_matches_plato(case, position):
    """Below and above the range of Plato's collision-integral tables,
    which Plato's coll_int clamps to."""
    low, high, _ = case.oracle.collision_integral_table_range()
    state = [(0.5 * low, 0.5 * low), (0.75 * low, 0.75 * low),
             (low - 1.0, low - 1.0), (1.2 * high, 0.1 * high)][position]
    temperature = case.temperature(state)
    mole_fractions = case.mole_fractions("dissociated")
    number_density = case.number_density(temperature, mole_fractions)
    plato_temperature = np.atleast_1d(temperature)
    np.testing.assert_allclose(
        case.module.get_species_binary_mass_diffusivities(temperature) / 1e5,
        case.oracle.binary_diffusion_coefficients(
            number_density, plato_temperature, mole_fractions),
        rtol=1e-12, atol=0)
    assert case.module.get_mixture_viscosity(
        temperature, case.mass_fractions("dissociated")
    ) == pytest.approx(case.oracle.viscosity(
        number_density, plato_temperature, mole_fractions), rel=1e-11, abs=0)
    np.testing.assert_allclose(
        np.atleast_1d(case.module.get_mixture_thermal_conductivities(
            temperature, case.mass_fractions("dissociated"))),
        case.oracle.thermal_conductivities(
            number_density, plato_temperature, mole_fractions),
        rtol=1e-11, atol=0)
    np.testing.assert_allclose(
        case.module.get_species_effective_diffusivities(
            1e5, temperature, case.mass_fractions("dissociated")),
        case.oracle.effective_diffusion_coefficients(
            number_density, plato_temperature, mole_fractions),
        rtol=1e-11, atol=0)


# (Th, Tv) out of vibrational equilibrium, frozen and hot.
vt_states = [(9000.0, 3000.0), (15000.0, 7000.0), (4000.0, 8000.0)]


@pytest.mark.parametrize("composition", mole_fraction_sets)
@pytest.mark.parametrize("state", vt_states)
def test_fortran_vt_energy_transfer_matches_plato(case, state, composition):
    if case.mech.num_temp == 1:
        pytest.skip("needs a vibrational temperature")
    temperature = case.temperature(state)
    mass_fractions = case.mass_fractions(composition)
    density = 5e-2
    num_species = case.mech.num_species
    # Plato's Tv source is the Landau-Teller (VT) term plus the energy
    # species carry as they react, sum_s omega_s e_vib,s(Tv).
    omega = plato_source_terms(
        case.oracle, density * mass_fractions, temperature
    )
    chemistry_vibration = np.sum(
        omega[:num_species]
        * case.module.get_nasa_polynomial_vibrational_energy(temperature)
    )
    actual = case.module.get_vt_energy_transfer_source(
        density, temperature, mass_fractions
    )
    # Plato raises Th to -0.3333333333 rather than -1/3 in Millikan-White.
    assert actual == pytest.approx(
        omega[num_species + 1] - chemistry_vibration,
        rel=2e-8, abs=1e-10 * abs(chemistry_vibration)
    )


# {{{ rate floor and fit range

# (Th, Tv) below Plato's rate floor, Tmin_rate = 350 K, and above the
# NASA fits (20000 K).
extreme_states = [
    (50.0, 50.0), (300.0, 100.0), (2000.0, 100.0), (100.0, 3000.0),
    (25000.0, 25000.0), (25000.0, 10000.0),
]


@pytest.mark.parametrize("state", extreme_states)
def test_fortran_production_rates_at_extreme_temperatures_match_plato(
        case, state):
    temperature = case.temperature(state)
    mass_fractions = case.mass_fractions("dissociated")
    density = 5e-2
    expected = plato_source_terms(
        case.oracle, density * mass_fractions, temperature
    )[:case.mech.num_species]
    actual = case.module.get_net_production_rates(
        density, temperature, mass_fractions
    ) * case.mech.molecular_weights
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(
        actual, expected, rtol=1e-10, atol=1e-10 * np.abs(expected).max()
    )


@pytest.mark.parametrize("state", extreme_states[:4])
def test_fortran_vt_energy_transfer_below_rate_floor_matches_plato(
        case, state):
    if case.mech.num_temp == 1:
        pytest.skip("needs a vibrational temperature")
    temperature = case.temperature(state)
    rate_temperature = case.module.get_rate_temperature(temperature)
    np.testing.assert_array_equal(
        rate_temperature, np.maximum(temperature, 350.0))
    mass_fractions = case.mass_fractions("dissociated")
    density = 5e-2
    num_species = case.mech.num_species
    omega = plato_source_terms(
        case.oracle, density * mass_fractions, temperature
    )
    chemistry_vibration = np.sum(
        omega[:num_species]
        * case.module.get_nasa_polynomial_vibrational_energy(rate_temperature)
    )
    actual = case.module.get_vt_energy_transfer_source(
        density, temperature, mass_fractions
    )
    assert actual == pytest.approx(
        omega[num_species + 1] - chemistry_vibration,
        rel=2e-8, abs=1e-10 * abs(chemistry_vibration)
    )


@pytest.mark.parametrize("state", vt_states + extreme_states)
def test_fortran_vibrational_energy_source_matches_plato(case, state):
    # Plato's Tv-equation source is VT plus CV for air5
    # (kinetics_source.F90, get_source_mt_sts).
    if case.mech.num_temp == 1:
        pytest.skip("needs a vibrational temperature")
    temperature = case.temperature(state)
    mass_fractions = case.mass_fractions("dissociated")
    density = 5e-2
    num_species = case.mech.num_species
    omega = plato_source_terms(
        case.oracle, density * mass_fractions, temperature
    )
    vibronic_energy = case.module.get_nasa_polynomial_vibrational_energy(
        case.module.get_rate_temperature(temperature))
    terms = omega[:num_species] * vibronic_energy
    cv = case.module.get_cv_energy_transfer_source(
        density, temperature, mass_fractions)
    assert cv == pytest.approx(
        np.sum(terms), rel=1e-9, abs=1e-9 * np.abs(terms).max())
    assert case.module.get_vibrational_energy_source(
        density, temperature, mass_fractions
    ) == pytest.approx(
        omega[num_species + 1], rel=2e-8, abs=1e-9 * np.abs(terms).max())
    net_production_rates = case.module.get_net_production_rates(
        density, temperature, mass_fractions)
    assert case.module.get_cv_energy_transfer_source_from_production_rates(
        temperature, net_production_rates) == cv
    assert case.module.get_vibrational_energy_source_from_production_rates(
        density, temperature, mass_fractions, net_production_rates
    ) == case.module.get_vibrational_energy_source(
        density, temperature, mass_fractions)

# }}}
