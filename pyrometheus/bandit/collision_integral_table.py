"""
Collision-integral tables
-------------------------

Plato evaluates its collision-integral fits once, on a table of heavy
temperatures, and interpolates them linearly at run time
(``coll_int`` in transport_coll_int_neut.F90). A mechanism given a
:class:`CollisionIntegralTable` does the same: the table holds its own
fits at the nodes, and generated code looks them up in Plato's
operation order.

Each table entry is a fit evaluated in double precision, so it carries a
rounding error. :func:`entry_errors` measures it against the same fit
expressions in high precision, and :func:`entry_error_counts` bounds it
a priori from the operations of the fit. A mechanism refuses a table
whose measured error exceeds the a priori bound
(:func:`check_entry_errors`), so a numerically less stable fit form
cannot pass unnoticed.

.. autoclass:: CollisionIntegralTable
.. autofunction:: tabulate
.. autofunction:: entry_errors
.. autofunction:: entry_error_counts
.. autofunction:: check_entry_errors
.. autodata:: laricchiuta_entry_error_counts
.. autodata:: laricchiuta_count_mixture
.. autodata:: laricchiuta_count_table
.. autodata:: laricchiuta_count_parameters
.. autofunction:: laricchiuta_parameter_fingerprint
"""

from dataclasses import dataclass

import numpy as np
import pymbolic.primitives as p

from pyrometheus.bandit.chem_expr.transport import (
    collision_integral_kinds,
    collision_integral_pairs,
)


unit_roundoff = 2.0 ** -53

# A priori bounds of the table entries of Laricchiuta fits, in units of
# unit_roundoff, per kind (Q11, Q22, B*): entry_error_counts of the fit
# form in chem_expr/transport.py, the largest over the air5 pairs of
# Plato's database and the 50 K segments from 200 K to 100200 K (56.6,
# 55.6 and 438.8), rounded up. They hold for that mixture on that table
# only (laricchiuta_count_mixture, laricchiuta_count_table). Other pairs,
# another table or a change of the fit form need a new count.
laricchiuta_entry_error_counts = (60.0, 60.0, 440.0)
laricchiuta_count_mixture = "air5"
# laricchiuta_parameter_fingerprint of the air5 pairs that were counted.
laricchiuta_count_parameters = (
    "232c90f7df2b3c1dee9c5014d8a233d9a7e82607cf301df065af6b7c10369b17")


def laricchiuta_parameter_fingerprint(parameters):
    """:arg parameters: The Laricchiuta parameters of every pair, in the
        order of :func:`collision_integral_pairs`, as ``(well_depth,
        sigma_squared, coefficients)``.
    :returns: A SHA-256 hex digest of their round-trip decimal forms, which
        changes with any parameter.
    """
    import hashlib
    import json
    data = [
        [repr(float(well_depth)), repr(float(sigma_squared)),
         [repr(float(c)) for c in np.ravel(coefficients)]]
        for well_depth, sigma_squared, coefficients in parameters
    ]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


@dataclass(frozen=True)
class CollisionIntegralTable:
    """Equally spaced heavy temperatures [K] at which the collision
    integrals are tabulated, as Plato's ``T_table_coll``
    (transport_data.F90): node *k* is at
    ``minimum_temperature + k * temperature_step``.
    """
    minimum_temperature: float
    maximum_temperature: float
    temperature_step: float

    def __post_init__(self):
        intervals = (
            (self.maximum_temperature - self.minimum_temperature)
            / self.temperature_step
        )
        if not (intervals >= 1 and intervals == int(intervals)):
            raise ValueError(
                "the table range must hold a whole number of steps, got "
                f"{self.minimum_temperature} K to "
                f"{self.maximum_temperature} K by {self.temperature_step} K"
            )

    @property
    def num_nodes(self) -> int:
        return int(
            (self.maximum_temperature - self.minimum_temperature)
            / self.temperature_step
        ) + 1

    def node_temperatures(self) -> np.ndarray:
        return (
            self.minimum_temperature
            + np.arange(self.num_nodes, dtype=np.float64)
            * self.temperature_step
        )


# The table on which laricchiuta_entry_error_counts was counted.
laricchiuta_count_table = CollisionIntegralTable(200.0, 100200.0, 50.0)


def _in_node_temperature(expr, heavy_temperature):
    from pymbolic import substitute
    return substitute(expr, {heavy_temperature: p.Variable("node_temperature")})


def _fit_expressions(fits, heavy_temperature):
    """:returns: The fit of each kind and pair, ``[kind][pair]``, in the
        variable ``node_temperature``.
    """
    return [
        [
            _in_node_temperature(getattr(fits[pair], kind), heavy_temperature)
            for pair in collision_integral_pairs(_num_species(fits))
        ]
        for kind in collision_integral_kinds
    ]


def _num_species(fits):
    return 1 + max(j for _, j in fits)


def tabulate(table: CollisionIntegralTable, fits, heavy_temperature):
    """:arg fits: A dictionary from pairs ``(i, j)``, ``j >= i``, to
        objects with the expressions ``q_11``, ``q_22`` and ``b_star``.
    :returns: The fits at the nodes of *table* in double precision, of
        shape ``(num_nodes, 3, num_pairs)``.
    """
    from pymbolic import evaluate
    context = {
        "node_temperature": table.node_temperatures(),
        "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    }
    expressions = _fit_expressions(fits, heavy_temperature)
    values = np.empty(
        (table.num_nodes, len(expressions), len(expressions[0])))
    for kind, row in enumerate(expressions):
        for pair, expr in enumerate(row):
            values[:, kind, pair] = np.broadcast_to(
                evaluate(expr, context), (table.num_nodes,))
    return values


def _exact_evaluator(expr, constants):
    """:returns: A Python function of ``node_temperature`` that evaluates
        *expr* in mpmath. Every non-integer literal becomes the exact
        decimal of its ``repr``, the literal that generated code holds.
    """
    import mpmath
    from pymbolic.mapper.stringifier import StringifyMapper

    class ExactSource(StringifyMapper):
        def map_constant(self, expr, enclosing_prec):
            if isinstance(expr, (float, np.floating)):
                name = f"literal_{len(constants)}"
                constants[name] = mpmath.mpf(repr(float(expr)))
                return name
            if isinstance(expr, (int, np.integer)):
                return str(int(expr))
            raise TypeError(f"entry_errors: no rule for the constant {expr!r}")

        def map_call(self, expr, enclosing_prec):
            return "mpmath.{}({})".format(
                expr.function.name,
                ", ".join(self.rec(arg, 0) for arg in expr.parameters))

    source = ExactSource()(expr)
    namespace = {"mpmath": mpmath, **constants}
    return eval(f"lambda node_temperature: {source}", namespace)


def entry_errors(table: CollisionIntegralTable, fits, heavy_temperature,
                 values, digits=40):
    """Measure the rounding error of the table entries *values*.

    :returns: Per kind (Q11, Q22, B*), the largest relative error
        ``|v - exact| / |v|`` of the table entries *values* over nodes and
        pairs. ``exact`` is the same fit expression evaluated with mpmath
        at *digits* decimal digits, every literal taken as the exact
        decimal of its printed form and the node temperatures as exact.
        The rounding of the coefficients that the fit expression folds
        before printing is not included.
    """
    import mpmath
    expressions = _fit_expressions(fits, heavy_temperature)
    errors = np.zeros(len(expressions))
    with mpmath.workdps(digits):
        temperatures = [
            mpmath.mpf(repr(float(t))) for t in table.node_temperatures()]
        for kind, row in enumerate(expressions):
            for pair, expr in enumerate(row):
                evaluator = _exact_evaluator(expr, {})
                for node, temperature in enumerate(temperatures):
                    value = mpmath.mpf(float(values[node, kind, pair]))
                    errors[kind] = max(errors[kind], float(
                        abs(value - evaluator(temperature)) / abs(value)))
    return errors


def check_entry_errors(errors, counts):
    """Raise :class:`ValueError` if a measured entry error of
    :func:`entry_errors` exceeds its a priori bound *counts* (units of
    the unit roundoff, :func:`entry_error_counts`).
    """
    over = [
        f"{kind}: {error:.3e} > {count:g} u"
        for kind, error, count in zip(collision_integral_kinds, errors, counts)
        if not error <= count * unit_roundoff
    ]
    if over:
        raise ValueError(
            "collision-integral table entries exceed their a priori "
            "rounding bound (" + ", ".join(over) + "). The fit form needs "
            "a new count (entry_error_counts)"
        )


# {{{ a priori count

def _interval_rounding(expr, temperature, unit):
    """:returns: An interval enclosure of *expr* for the temperatures in
        the interval *temperature*, and a first-order bound of the
        absolute rounding error of its double-precision evaluation.
    """
    import mpmath
    from mpmath import iv

    def magnitude(x):
        return max(abs(mpmath.mpf(x.a)), abs(mpmath.mpf(x.b)))

    def mignitude(x):
        lower, upper = mpmath.mpf(x.a), mpmath.mpf(x.b)
        if lower <= 0 <= upper:
            return mpmath.mpf(0)
        return min(abs(lower), abs(upper))

    def rec(e):
        if isinstance(e, (int, np.integer)):
            return iv.mpf(int(e)), mpmath.mpf(0)
        if isinstance(e, (float, np.floating)):
            value = float(e)
            # An integer below 2^53 is printed exactly. Any other literal is
            # a decimal that the compiler rounds to a double.
            exact = value == int(value) and abs(value) < 2.0 ** 53
            conversion = (mpmath.mpf(0) if exact
                          else unit * abs(mpmath.mpf(repr(value))))
            return iv.mpf(repr(value)), conversion
        if isinstance(e, p.Variable) and e.name == "node_temperature":
            return temperature, mpmath.mpf(0)
        if isinstance(e, (p.Sum, p.Product)):
            operands = [rec(child) for child in e.children]
            magnitudes = [magnitude(x) for x, _ in operands]
            result = operands[0][0]
            for x, _ in operands[1:]:
                result = result + x if isinstance(e, p.Sum) else result * x
            if isinstance(e, p.Sum):
                return result, (
                    sum(error for _, error in operands)
                    + (len(operands) - 1) * unit * sum(magnitudes))
            error = sum(
                error * mpmath.fprod(
                    m for j, m in enumerate(magnitudes) if j != i)
                for i, (_, error) in enumerate(operands))
            return result, error + (len(operands) - 1) * unit * magnitude(
                result)
        if isinstance(e, p.Quotient):
            (num, num_error), (den, den_error) = (
                rec(e.numerator), rec(e.denominator))
            result = num / den
            return result, (
                (num_error + magnitude(result) * den_error) / mignitude(den)
                + unit * magnitude(result))
        if isinstance(e, p.Call) and e.function.name in ("exp", "log"):
            (arg, arg_error), = [rec(x) for x in e.parameters]
            # exp and log are taken as correctly rounded to 1 ulp (2u).
            if e.function.name == "exp":
                result = iv.exp(arg)
                return result, magnitude(result) * (arg_error + 2 * unit)
            result = iv.log(arg)
            return result, (arg_error / mignitude(arg)
                            + 2 * unit * magnitude(result))
        raise TypeError(
            f"entry_error_counts: no rule for {type(e).__name__}")

    return rec(expr)


def entry_error_counts(table: CollisionIntegralTable, fits, heavy_temperature,
                       segments=None):
    """:returns: Per kind (Q11, Q22, B*), an a priori first-order bound of
        the relative rounding error of the table entries, in units of the
        unit roundoff u, the largest over pairs and table segments: u per
        rounded operation, 2u per ``exp`` and ``log``, u per non-integer
        literal (its conversion), the node temperatures exact. The
        magnitudes come from interval enclosures (mpmath.iv) of
        every intermediate on a segment, so a cancellation enters with its
        condition from the formula. No floating-point evaluation of the
        fits is used.

    :arg segments: The indices of the table segments to bound, all by
        default. A subset gives a lower bound of the full count.
    """
    import mpmath
    from mpmath import iv
    nodes = table.node_temperatures()
    if segments is None:
        segments = range(table.num_nodes - 1)
    expressions = _fit_expressions(fits, heavy_temperature)
    counts = np.zeros(len(expressions))
    # The interval context has no local precision manager, so its
    # precision is restored by hand.
    interval_precision = iv.prec
    iv.prec = 113
    try:
        with mpmath.workprec(113):
            unit = mpmath.mpf(2) ** -53
            for kind, row in enumerate(expressions):
                for expr in row:
                    for segment in segments:
                        temperature = iv.mpf([repr(float(nodes[segment])),
                                              repr(float(nodes[segment + 1]))])
                        value, error = _interval_rounding(
                            expr, temperature, unit)
                        lower, upper = mpmath.mpf(value.a), mpmath.mpf(value.b)
                        smallest = (mpmath.mpf(0) if lower <= 0 <= upper
                                    else min(abs(lower), abs(upper)))
                        counts[kind] = max(
                            counts[kind], float(error / smallest / unit))
    finally:
        iv.prec = interval_precision
    return counts

# }}}
