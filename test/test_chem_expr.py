"""Behavior of Bandit's symbolic expression builders that does not depend
on a thermochemistry library.
"""

import pytest

from pyrometheus.bandit.chem_expr.thermo import nasa_poly_gibbs_expr


def test_gibbs_expressions_reject_what_is_not_a_polynomial():
    with pytest.raises(TypeError, match="str"):
        nasa_poly_gibbs_expr("not a polynomial")


# {{{ NASA functions outside the fit range

def nasa9_air_nitrogen(clamp_to_range):
    """:returns: The NASA-9 fit of N2 (McBride et al., 2002) between
    200 K and 6000 K."""
    import numpy as np
    from pyrometheus.bandit.chem_expr.thermo import PolynomialParameters
    coeffs = np.array([
        [2.210371497e4, -3.818461820e2, 6.082738360, -8.530914410e-3,
         1.384646189e-5, -9.625793620e-9, 2.519705809e-12,
         7.108460860e2, -1.076003744e1],
        [5.877124060e5, -2.239249073e3, 6.066949220, -6.139685500e-4,
         1.491806679e-7, -1.923105485e-11, 1.061954386e-15,
         1.283210415e4, -1.586640027e1],
    ]).T
    return PolynomialParameters(
        num_intervals=2, num_coeff=9,
        t_bounds=np.array([200.0, 1000.0, 6000.0]), coeffs=coeffs,
        break_comparison=">=", clamp_to_range=clamp_to_range,
    )


def evaluate_nasa(variable, clamp_to_range, temperature):
    import numpy as np
    from pymbolic import evaluate
    from pyrometheus.bandit.chem_expr.thermo import NasaPoly
    poly = NasaPoly(poly_params=nasa9_air_nitrogen(clamp_to_range),
                    variable=variable)
    return evaluate(poly.expr, {"temperature": temperature, "log": np.log})


@pytest.mark.parametrize("variable", ["cp", "enthalpy", "entropy", "gibbs"])
@pytest.mark.parametrize("temperature", [200.0, 999.0, 3000.0, 6000.0])
def test_clamped_nasa_functions_equal_the_fit_inside_it(variable, temperature):
    assert evaluate_nasa(variable, True, temperature) == evaluate_nasa(
        variable, False, temperature)


@pytest.mark.parametrize("bound, outside", [(200.0, 50.0), (6000.0, 9000.0)])
def test_clamped_nasa_functions_continue_from_the_bound(bound, outside):
    import numpy as np
    cp_r = evaluate_nasa("cp", False, bound)
    assert evaluate_nasa("cp", True, outside) == cp_r
    # h = h(bound) + cp (T - bound), s = s(bound) + cp ln(T / bound)
    enthalpy = outside * evaluate_nasa("enthalpy", True, outside)
    assert enthalpy == pytest.approx(
        bound * evaluate_nasa("enthalpy", False, bound)
        + cp_r * (outside - bound), rel=1e-14)
    entropy = evaluate_nasa("entropy", True, outside)
    assert entropy == pytest.approx(
        evaluate_nasa("entropy", False, bound)
        + cp_r * np.log(outside / bound), rel=1e-14)
    assert evaluate_nasa("gibbs", True, outside) == pytest.approx(
        enthalpy / outside - entropy, rel=1e-14)

# }}}
