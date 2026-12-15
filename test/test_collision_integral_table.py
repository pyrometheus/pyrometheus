"""The rounding checks of collision-integral tables.

A mechanism refuses a table whose measured entry errors
(:func:`~pyrometheus.bandit.collision_integral_table.entry_errors`)
exceed the a priori count of its fit form
(:func:`~pyrometheus.bandit.collision_integral_table.entry_error_counts`).
These tests check the refusal on a numerically unstable form of the same
fits and on perturbed table entries, and check the fixed count of the
Laricchiuta form against the counting function.

The table's agreement with Plato is checked in test_plato_parity.py.

Requires Plato (PLATO_DB and an importable ``plato``) or its recorded
answers under ``test/data/plato`` (see :mod:`plato_cassette`).
"""

import numpy as np
import pytest

from plato_cassette import plato_available, plato_db_path
from pyrometheus.bandit.collision_integral_table import (
    CollisionIntegralTable,
    check_entry_errors,
    entry_error_counts,
    entry_errors,
    laricchiuta_entry_error_counts,
    tabulate,
    unit_roundoff,
)

if plato_available():
    from pyrometheus.bandit.impl.plato import PlatoMechanism
else:
    PlatoMechanism = None

pytestmark = pytest.mark.skipif(
    PlatoMechanism is None,
    reason="neither Plato nor its recorded answers are available",
)


# Plato holds one live instance per process, so each mechanism is
# finalized as soon as it is built: the tests need only its expressions.
@pytest.fixture(scope="module")
def tabulated():
    mech = PlatoMechanism("air5", "air5", "TTv", plato_db_path(),
                          collision_integral_table=True)
    mech.finalize()
    return mech


def test_table_range_holds_whole_steps():
    table = CollisionIntegralTable(200.0, 100200.0, 50.0)
    assert table.num_nodes == 2001
    assert table.node_temperatures()[-1] == 100200.0
    with pytest.raises(ValueError):
        CollisionIntegralTable(200.0, 1000.0, 300.0)


def test_check_entry_errors_refuses_errors_above_the_count():
    counts = laricchiuta_entry_error_counts
    check_entry_errors([count * unit_roundoff for count in counts], counts)
    with pytest.raises(ValueError, match="b_star"):
        check_entry_errors(
            [unit_roundoff, unit_roundoff, 2 * counts[2] * unit_roundoff],
            counts)


def test_perturbed_table_entries_are_refused(tabulated):
    # A short table keeps the 40-digit evaluation quick.
    table = CollisionIntegralTable(200.0, 1200.0, 50.0)
    fits = tabulated.pair_collision_integral_fits
    heavy = tabulated.heavy_temperature
    values = tabulate(table, fits, heavy)
    errors = entry_errors(table, fits, heavy, values)
    check_entry_errors(errors, laricchiuta_entry_error_counts)
    values[7, 1, 3] *= 1 + 1e-12
    with pytest.raises(ValueError, match="q_22"):
        check_entry_errors(entry_errors(table, fits, heavy, values),
                           laricchiuta_entry_error_counts)


class UnstableFitMechanism(PlatoMechanism or object):
    """The same fits, evaluated as f (1 + 1e6) - 1e6 f, which loses about
    six digits to cancellation."""

    def make_pair_collision_integrals(self, species_index, partner_index):
        fits = super().make_pair_collision_integrals(
            species_index, partner_index)
        for name in ("q_11", "q_22", "b_star"):
            fit = getattr(fits, name)
            setattr(fits, name, fit * (1 + 1e6) - 1e6 * fit)
        return fits


def test_unstable_fit_form_is_refused():
    with pytest.raises(ValueError, match="a priori rounding bound"):
        UnstableFitMechanism("air5", "air5", "TTv", plato_db_path(),
                             collision_integral_table=True)
    # Without a table the fits are evaluated as they are, and the
    # refusal finalized Plato, so a new mechanism can be built.
    UnstableFitMechanism("air5", "air5", "TTv", plato_db_path()).finalize()


def test_fortran_refuses_a_table(tabulated):
    from pyrometheus.codegen.fortran_bandit import FortranBanditCodeGenerator
    with pytest.raises(NotImplementedError):
        FortranBanditCodeGenerator.generate("air5", tabulated)


def test_table_needs_a_count_for_the_fit_form(tabulated):
    tabulated.collision_integral_entry_error_counts = None
    try:
        with pytest.raises(ValueError, match="a priori rounding bound"):
            tabulated.make_collision_integral_table()
    finally:
        tabulated.collision_integral_entry_error_counts = (
            laricchiuta_entry_error_counts)


def test_laricchiuta_count_bounds_the_fits(tabulated):
    # The full count runs over all 2000 segments (about 4 minutes) and is
    # largest on the last one, near 1e5 K, where the logarithms are
    # largest. Every 50th segment and the last ten bound it from below.
    table = tabulated.collision_integral_table
    last = table.num_nodes - 1
    segments = sorted(set(range(0, last, 50)) | set(range(last - 10, last)))
    counts = entry_error_counts(
        table, tabulated.pair_collision_integral_fits,
        tabulated.heavy_temperature, segments)
    assert np.all(counts <= laricchiuta_entry_error_counts)
    # The count is an upper bound of the measured rounding, and close to
    # the fixed count, so the fixed count is not loose.
    assert np.all(
        tabulated.collision_integral_entry_errors <= counts * unit_roundoff)
    assert np.all(counts >= 0.9 * np.array(laricchiuta_entry_error_counts))


# A short table keeps the counting and the 40-digit evaluation quick.
short_table = CollisionIntegralTable(200.0, 1200.0, 50.0)


def test_fixed_count_needs_its_mixture_and_table():
    # laricchiuta_entry_error_counts was counted for air5 on Plato's
    # default table only.
    with pytest.raises(ValueError, match="entry_error_counts"):
        PlatoMechanism("air5", "air5", "TTv", plato_db_path(),
                       collision_integral_table=short_table)


def test_count_computed_for_another_table():
    mech = PlatoMechanism(
        "air5", "air5", "TTv", plato_db_path(),
        collision_integral_table=short_table,
        collision_integral_entry_error_counts="compute")
    mech.finalize()
    counts = np.asarray(mech.collision_integral_entry_error_counts)
    assert np.all(mech.collision_integral_entry_errors
                  <= counts * unit_roundoff)
    # Below 1200 K the logarithms are small, so the count is lower than
    # on the full table.
    assert np.all(counts <= laricchiuta_entry_error_counts)


@pytest.mark.parametrize("arguments", [
    ("air5", "air5", "TTvTe"), ("air11", "air11_park93", "TTv")])
def test_table_without_transport_is_refused(arguments):
    with pytest.raises(ValueError, match="needs generated transport"):
        PlatoMechanism(*arguments, plato_db_path(),
                       collision_integral_table=True)


def test_literals_in_the_counts():
    import mpmath
    import pymbolic.primitives as p
    from mpmath import iv
    from pyrometheus.bandit.collision_integral_table import (
        _exact_evaluator, _interval_rounding)
    temperature = p.Variable("node_temperature")
    # A numpy integer prints as np.int64(3), which the exact evaluator
    # must write as 3.
    evaluator = _exact_evaluator(np.int64(3) * temperature, {})
    assert evaluator(mpmath.mpf(2)) == 6
    unit = mpmath.mpf(2) ** -53
    interval = iv.mpf([1, 2])
    # An integer-valued literal is exact below 2^53, and rounded above.
    _, small = _interval_rounding(4.0 * temperature, interval, unit)
    _, large = _interval_rounding(1e23 * temperature, interval, unit)
    assert small == 2 * unit * 4
    assert large > 2 * unit * mpmath.mpf(10) ** 23


class PerturbedParameterMechanism(PlatoMechanism or object):
    """air5 with the well depth of one pair changed in its 13th digit."""

    def _laricchiuta_parameters(self, species_index, partner_index):
        well_depth, sigma_squared, coefficients = (
            super()._laricchiuta_parameters(species_index, partner_index))
        if (species_index, partner_index) == (0, 1):
            well_depth = well_depth * (1 + 1e-12)
        return well_depth, sigma_squared, coefficients


def test_fixed_count_needs_its_pair_parameters():
    with pytest.raises(ValueError, match="compute"):
        PerturbedParameterMechanism("air5", "air5", "TTv", plato_db_path(),
                                    collision_integral_table=True)


def test_count_must_be_counts_or_compute():
    with pytest.raises(ValueError, match="counts per kind"):
        PlatoMechanism("air5", "air5", "TTv", plato_db_path(),
                       collision_integral_table=short_table,
                       collision_integral_entry_error_counts="count")
