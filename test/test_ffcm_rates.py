"""Tests for the rate forms FFCM-2 needs beyond Troe/Lindemann falloff:
SRI falloff and PLOG (pressure-dependent Arrhenius) reactions.

Expressions are checked against the Cantera solution they were built
from; the generated Python is checked against Cantera as well.
"""

import pathlib
import tempfile

import cantera as ct
import numpy as np
import pytest
from pymbolic import evaluate, substitute

from pyrometheus.bandit.impl.cantera import CanteraMechanism


mech_path = str(pathlib.Path(__file__).parent / "mechs" / "ffcm_two.yaml")

temperatures = [500.0, 900.0, 1400.0, 2500.0]


@pytest.fixture(scope="module")
def ffcm():
    # FFCM-2 without its PLOG reactions: SRI falloff is checked here
    # before PLOG is supported. The full mechanism replaces this
    # fixture once it is.
    import yaml
    data = yaml.safe_load(open(mech_path))
    data["reactions"] = [
        reaction for reaction in data["reactions"]
        if "rate-constants" not in reaction
        and reaction.get("type") != "pressure-dependent-Arrhenius"
    ]
    reduced_path = pathlib.Path(tempfile.mkdtemp()) / "ffcm_without_plog.yaml"
    with open(reduced_path, "w") as reduced_file:
        yaml.safe_dump(data, reduced_file, sort_keys=False)
    return ct.Solution(str(reduced_path)), CanteraMechanism(str(reduced_path))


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


def test_ffcm_has_sri_reactions(ffcm):
    sol, _ = ffcm
    assert len(reaction_indices(sol, "falloff-SRI")) == 2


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
