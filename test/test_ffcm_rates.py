"""Tests for the rate forms FFCM-2 needs beyond Troe/Lindemann falloff:
SRI falloff and PLOG (pressure-dependent Arrhenius) reactions.

Expressions are checked against the Cantera solution they were built
from; the generated Python is checked against Cantera as well.
"""

import pathlib

import cantera as ct
import numpy as np
import pytest
from pymbolic import evaluate, substitute

from pyrometheus.bandit.impl.cantera import CanteraMechanism
from bandit_parity import language_available, make_language_gas, make_generated_gas


mech_path = str(pathlib.Path(__file__).parent / "mechs" / "ffcm_two.yaml")

temperatures = [500.0, 900.0, 1400.0, 2500.0]
# Spans below, on, between and above the PLOG pressure levels, which
# FFCM-2 places at 0.1, 1, 3, 10 and 100 atm (among others).
pressures_atm = [0.01, 0.1, 0.5, 1.0, 3.0, 7.0, 10.0, 100.0, 1000.0]


@pytest.fixture(scope="module")
def ffcm():
    return ct.Solution(mech_path), CanteraMechanism(mech_path)


def reaction_indices(sol, reaction_type):
    return [
        i for i, reaction in enumerate(sol.reactions())
        if reaction.reaction_type == reaction_type
    ]


def state_context(sol, temperature, pressure_atm):
    sol.TPY = (
        temperature, pressure_atm * ct.one_atm,
        np.full(sol.n_species, 1 / sol.n_species)
    )
    return {
        "temperature": sol.T,
        "concentrations": sol.concentrations,
        "exp": np.exp,
        "log": np.log,
    }


def test_ffcm_has_sri_and_plog_reactions(ffcm):
    sol, _ = ffcm
    assert len(reaction_indices(sol, "falloff-SRI")) == 2
    assert len(reaction_indices(sol, "pressure-dependent-Arrhenius")) == 91


@pytest.mark.parametrize("temperature", temperatures)
@pytest.mark.parametrize("pressure_atm", [0.01, 1.0, 50.0])
def test_sri_rate_coefficients_match_cantera(ffcm, temperature, pressure_atm):
    sol, mech = ffcm
    context = state_context(sol, temperature, pressure_atm)
    falloff_subst = mech._falloff_substitution_map()
    indices = reaction_indices(sol, "falloff-SRI")
    actual = [
        evaluate(
            substitute(mech.rate_coeffs[i].expr, falloff_subst), context
        )
        for i in indices
    ]
    np.testing.assert_allclose(
        actual, sol.forward_rate_constants[indices], rtol=1e-11
    )


@pytest.mark.parametrize("temperature", temperatures)
@pytest.mark.parametrize("pressure_atm", pressures_atm)
def test_plog_rate_coefficients_match_cantera(ffcm, temperature, pressure_atm):
    sol, mech = ffcm
    context = state_context(sol, temperature, pressure_atm)
    indices = reaction_indices(sol, "pressure-dependent-Arrhenius")
    actual = [evaluate(mech.rate_coeffs[i].expr, context) for i in indices]
    np.testing.assert_allclose(
        actual, sol.forward_rate_constants[indices], rtol=1e-10
    )


def test_plog_reactions_with_repeated_pressure_are_covered(ffcm):
    # Cantera sums the Arrhenius terms given at one pressure; make sure
    # the parity test above actually exercises such reactions.
    sol, _ = ffcm
    repeated = [
        i for i in reaction_indices(sol, "pressure-dependent-Arrhenius")
        if len({pressure for pressure, _ in sol.reaction(i).rate.rates})
        < len(sol.reaction(i).rate.rates)
    ]
    assert len(repeated) == 6


def troe_reactions_with_zero_temperature(sol):
    # Troe's T3 or T1 of zero switches that term of the center off.
    return [
        i for i in reaction_indices(sol, "falloff-Troe")
        if 0.0 in list(sol.reaction(i).rate.falloff_coeffs)[1:3]
    ]


@pytest.mark.parametrize("temperature", temperatures)
def test_troe_with_a_zero_temperature_term_matches_cantera(
        ffcm, temperature):
    sol, mech = ffcm
    indices = troe_reactions_with_zero_temperature(sol)
    assert indices == [396, 397]
    context = state_context(sol, temperature, 5.0)
    falloff_subst = mech._falloff_substitution_map()
    actual = [
        evaluate(
            substitute(mech.rate_coeffs[i].expr, falloff_subst), context
        )
        for i in indices
    ]
    np.testing.assert_allclose(
        actual, sol.forward_rate_constants[indices], rtol=1e-11
    )


def test_generated_python_divides_by_no_zero(ffcm):
    # A literal zero divisor is a warning in NumPy and a hazard under
    # strict floating-point traps in Fortran.
    sol, mech = ffcm
    gas = make_generated_gas(mech)
    state_context(sol, 1400.0, 5.0)
    with np.errstate(divide="raise", invalid="raise"):
        gas.get_net_production_rates(
            np.array(sol.density_mass), np.array(sol.T), sol.Y
        )


def test_falloff_rejects_ambiguous_blending_parameters():
    from pyrometheus.bandit.chem_expr.kinetics import make_falloff_reaction
    arrhenius = {"a": 0.0, "b": 0.0, "t_a": 0.0}
    with pytest.raises(ValueError):
        make_falloff_reaction(
            reaction_index=0, falloff_index=0, num_species=2,
            high_rate_params=arrhenius, low_rate_params=arrhenius,
            third_body_efficiencies={},
            troe_parameters=[0.5, 1.0, 2.0, 3.0],
            sri_parameters=[0.1, 100.0, 1000.0, 1.0, 0.0],
        )


@pytest.mark.parametrize("temperature, pressure_atm", [
    (1000.0, 0.3), (1600.0, 10.0), (2200.0, 120.0)
])
def test_generated_python_matches_cantera_for_ffcm(
        ffcm, temperature, pressure_atm):
    # Net production rates, not forward rate constants: Bandit folds the
    # third-body concentration into its coefficients, Cantera does not.
    sol, mech = ffcm
    gas = make_generated_gas(mech)
    state_context(sol, temperature, pressure_atm)
    actual = np.asarray(gas.get_net_production_rates(
        np.array(sol.density_mass), np.array(sol.T), sol.Y
    )).ravel()
    expected = sol.net_production_rates
    np.testing.assert_allclose(
        actual, expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max()
    )


@pytest.mark.parametrize("language", ["cpp", "fortran"])
@pytest.mark.parametrize("temperature, pressure_atm", [
    (1000.0, 0.3), (1600.0, 10.0), (2200.0, 120.0)
])
def test_compiled_code_matches_cantera_for_ffcm(
        ffcm, language, temperature, pressure_atm, tmp_path_factory):
    # The SRI and PLOG expressions go through each language's own
    # rendering of If/Comparison, so compile and run them.
    reason = language_available(language)
    if reason is not None:
        pytest.skip(reason)
    sol, mech = ffcm
    gas = _compiled_ffcm(mech, language, tmp_path_factory)
    state_context(sol, temperature, pressure_atm)
    actual = np.asarray(gas.get_net_production_rates(
        sol.density_mass, sol.T, sol.Y
    )).ravel()
    expected = sol.net_production_rates
    np.testing.assert_allclose(
        actual, expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max()
    )


_compiled = {}


def _compiled_ffcm(mech, language, tmp_path_factory):
    # Compiling takes long enough to do once per language.
    if language not in _compiled:
        _compiled[language] = make_language_gas(
            mech, language, tmp_path_factory.mktemp(f"ffcm_{language}"),
            "ffcm")
    return _compiled[language]
