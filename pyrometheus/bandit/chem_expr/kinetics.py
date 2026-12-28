import numpy as np
import pymbolic.primitives as p
from pymbolic import substitute
from dataclasses import dataclass, field
from typing import Dict, Union, Optional, List, Tuple


# {{{

def _ones_like(arg):
    return 0 * arg + 1

# }}}


# {{{ Constants

_boltzmann = 1.380649e-23
_avogadro = 6.02214076e23

# }}}


# {{{ Common variables

log = p.Variable("log")
exp = p.Variable("exp")
k_fwd = p.Variable("k_fwd")
log_k_eq = p.Variable("log_k_eq")
r_net = p.Variable("r_net")
conc = p.Variable("concentrations")
_temp = p.Variable("temperature")

k_high = p.Variable("k_high")
k_low = p.Variable("k_low")
reduced_pressure = p.Variable("reduced_pressure")
falloff_center = p.Variable("falloff_center")
falloff_factor = p.Variable("falloff_factor")
falloff_function = p.Variable("falloff_function")
falloff_rate_coefficients = p.Variable("falloff_rate_coefficients")

# Falloff blending is conventionally written in base-ten logarithms, but
# only exp/log/sqrt are differentiable by chem_expr.jacobian, so the
# conversion factor is carried explicitly instead.
_log_of_ten = float(np.log(10))

# }}}


# {{{ Rate Coefficients

@dataclass
class RateCoefficient:
    reaction_index: Union[int, p.Variable]
    expr: p.ExpressionNode = field(init=False)
    params: Optional[dict] = None


@dataclass
class ArrheniusCoefficient(RateCoefficient):
    def __post_init__(self,):
        self.a = p.Variable("a")[self.reaction_index]
        self.b = p.Variable("b")[self.reaction_index]
        self.t_a = p.Variable("t_a")[self.reaction_index]
        self.expr = exp(self.a + self.b * log(_temp)
                        - self.t_a / _temp)

        if self.params:
            self.hardcore_parameters(self.params)
        else:
            self.standarize_parameters()

    def hardcore_parameters(self, params: dict):
        from pymbolic import substitute
        self.expr = substitute(self.expr, {
            self.a: params["a"],
            self.b: params["b"],
            self.t_a: params["t_a"]
        })

    def standardize_parameters(self):
        from pymbolic import substitute
        self.expr = substitute(self.expr, {
            self.a: p.Variable("params")[self.reaction_index, 0],
            self.b: p.Variable("params")[self.reaction_index, 1],
            self.t_a: p.Variable("params")[self.reaction_index, 2],
        })


def make_arrhenius(reaction_index: int,
                   temperature: Optional[p.Variable] = None,
                   **kwargs) -> ArrheniusCoefficient:
    coeff = ArrheniusCoefficient(
        reaction_index=reaction_index,
        **kwargs
    )
    if temperature:
        coeff.expr = substitute(
            coeff.expr,
            {_temp: temperature}
        )
    else:
        pass

    return coeff

# }}}


# {{{ Third bodies

def third_body_concentration_expr(
        num_species: int,
        efficiencies: Dict[int, float],
        default_efficiency: float = 1.0) -> p.ExpressionNode:
    """Return the efficiency-weighted sum of species concentrations that
    a third body contributes to a rate coefficient.

    :arg efficiencies: Collision efficiencies keyed by species index.
        Every species absent from it takes *default_efficiency*.
    """
    weighted_terms = [
        efficiency * conc[species_index]
        for species_index, efficiency in efficiencies.items()
    ]
    default_terms = [
        conc[species_index] for species_index in range(num_species)
        if species_index not in efficiencies
    ]
    if default_terms:
        default_sum = np.sum(default_terms)
        weighted_terms.append(
            default_sum if default_efficiency == 1
            else default_efficiency * default_sum
        )
    return np.sum(weighted_terms)

# }}}


# {{{ Pressure-dependent (falloff) rate coefficients

@dataclass
class FalloffReaction:
    """The staged pieces of one pressure-dependent rate coefficient.
    Each field is an expression written in terms of the staged arrays
    resolved before it, so that generated code can evaluate them in
    field order without recomputing shared subexpressions.
    """
    reaction_index: int
    falloff_index: int
    high_rate_expr: p.ExpressionNode
    low_rate_expr: p.ExpressionNode
    falloff_center: p.ExpressionNode
    reduced_pressure: p.ExpressionNode
    falloff_factor: p.ExpressionNode
    falloff_function: p.ExpressionNode
    rate_coefficient: p.ExpressionNode


@dataclass
class FalloffRateCoefficient(RateCoefficient):
    """Stands in for a pressure-dependent coefficient in the forward
    rate array, deferring to the separately staged falloff results.
    """
    falloff_index: int = 0

    def __post_init__(self):
        self.expr = falloff_rate_coefficients[self.falloff_index]


def reduced_pressure_expr(
        falloff_index: int,
        third_body_concentration: p.ExpressionNode) -> p.ExpressionNode:
    """Return the reduced pressure, the ratio of the low- to the
    high-pressure rate scaled by the third-body concentration.
    """
    return (
        third_body_concentration
        * k_low[falloff_index] / k_high[falloff_index]
    )


def troe_falloff_center_expr(
        falloff_index: int,
        troe_parameters: Optional[List[float]],
        temperature: p.ExpressionNode) -> p.ExpressionNode:
    """Return the base-ten logarithm of the Troe falloff center, or 0
    for Lindemann reactions, whose blending function is unity.

    :arg troe_parameters: The Troe coefficients, ordered as Cantera
        reports them: the weight, then the third, first and (optionally)
        second characteristic temperatures.
    """
    if troe_parameters is None:
        return 0

    weight = troe_parameters[0]
    # A characteristic temperature of zero is a limit, exp(-T / 0) -> 0,
    # that mechanisms use to switch a term off. Dropping the term keeps a
    # zero divisor out of the generated code, where it is a warning in
    # NumPy and a hazard under strict floating-point traps elsewhere.
    terms = [
        coefficient * exp(-temperature / characteristic_temperature)
        for coefficient, characteristic_temperature in (
            (1 - weight, troe_parameters[1]), (weight, troe_parameters[2])
        )
        if characteristic_temperature != 0
    ]
    if len(troe_parameters) == 4:
        terms.append(exp(-troe_parameters[3] / temperature))
    if not terms:
        raise ValueError(
            "Troe parameters switch off every term of the falloff center"
        )
    return log(np.sum(terms)) / _log_of_ten


def troe_falloff_factor_expr(
        falloff_index: int,
        troe_parameters: Optional[List[float]]) -> p.ExpressionNode:
    """Return the Troe broadening factor, or 0 for Lindemann reactions.
    """
    if troe_parameters is None:
        return 0

    log_reduced_pressure = (
        log(reduced_pressure[falloff_index]) / _log_of_ten
    )
    shift = -0.4 - 0.67 * falloff_center[falloff_index]
    slope = 0.75 - 1.27 * falloff_center[falloff_index]
    return p.If(
        p.Comparison(reduced_pressure[falloff_index], ">", 0),
        (log_reduced_pressure + shift)
        / (slope - 0.14 * (log_reduced_pressure + shift)),
        -1 / 0.14
    )


def falloff_function_expr(
        falloff_index: int,
        troe_parameters: Optional[List[float]]) -> p.ExpressionNode:
    """Return the falloff blending function, unity for Lindemann.
    """
    if troe_parameters is None:
        return 1

    return exp(
        _log_of_ten * falloff_center[falloff_index]
        / (1 + falloff_factor[falloff_index] ** 2)
    )


def sri_falloff_center_expr(
        falloff_index: int,
        sri_parameters: List[float],
        temperature: p.ExpressionNode) -> p.ExpressionNode:
    """Return the natural logarithm of the SRI base term,
    ``a * exp(-b / T) + exp(-T / c)``, which the SRI blending raises to
    the broadening power. It occupies the same staged slot as the Troe
    center so that generated code needs no new array.

    :arg sri_parameters: ``[a, b, c]`` or ``[a, b, c, d, e]``, as
        Cantera reports them.
    """
    a, b, c = sri_parameters[:3]
    return log(a * exp(-b / temperature) + exp(-temperature / c))


def sri_falloff_factor_expr(falloff_index: int) -> p.ExpressionNode:
    """Return the SRI exponent ``1 / (1 + log10(Pr)**2)``, zero for a
    non-positive reduced pressure (where the blending is ``d * T**e``).
    """
    log_reduced_pressure = (
        log(reduced_pressure[falloff_index]) / _log_of_ten
    )
    return p.If(
        p.Comparison(reduced_pressure[falloff_index], ">", 0),
        1 / (1 + log_reduced_pressure ** 2),
        0
    )


def sri_falloff_function_expr(
        falloff_index: int,
        sri_parameters: List[float],
        temperature: p.ExpressionNode) -> p.ExpressionNode:
    """Return the SRI blending function
    ``d * (a * exp(-b / T) + exp(-T / c))**X * T**e``.
    """
    d, e = sri_parameters[3:5] if len(sri_parameters) == 5 else (1.0, 0.0)
    blending = exp(
        falloff_factor[falloff_index] * falloff_center[falloff_index]
    )
    if d != 1:
        blending = d * blending
    if e != 0:
        # exp/log keeps the power differentiable by chem_expr.jacobian.
        blending = blending * exp(e * log(temperature))
    return blending


def falloff_rate_coefficient_expr(falloff_index: int) -> p.ExpressionNode:
    """Return the pressure-dependent forward rate coefficient, blending
    the high-pressure limit down by the reduced pressure.
    """
    return (
        k_high[falloff_index] * falloff_function[falloff_index]
        * reduced_pressure[falloff_index]
        / (1 + reduced_pressure[falloff_index])
    )


def make_falloff_reaction(
        reaction_index: int,
        falloff_index: int,
        num_species: int,
        high_rate_params: dict,
        low_rate_params: dict,
        third_body_efficiencies: Dict[int, float],
        default_efficiency: float = 1.0,
        troe_parameters: Optional[List[float]] = None,
        temperature: Optional[p.Variable] = None,
        sri_parameters: Optional[List[float]] = None) -> FalloffReaction:
    """Assemble the staged pieces of one pressure-dependent reaction.
    Lindemann reactions are those with neither *troe_parameters* nor
    *sri_parameters*; giving both is ambiguous and raises.
    """
    if troe_parameters is not None and sri_parameters is not None:
        raise ValueError(
            "a falloff reaction is either Troe or SRI, not both"
        )
    if sri_parameters is not None and len(sri_parameters) not in (3, 5):
        raise ValueError(
            "SRI parameters must be [a, b, c] or [a, b, c, d, e], got "
            f"{len(sri_parameters)} values"
        )
    temperature_var = temperature if temperature else _temp
    if sri_parameters is not None:
        center = sri_falloff_center_expr(
            falloff_index, sri_parameters, temperature_var)
        factor = sri_falloff_factor_expr(falloff_index)
        blending = sri_falloff_function_expr(
            falloff_index, sri_parameters, temperature_var)
    else:
        center = troe_falloff_center_expr(
            falloff_index, troe_parameters, temperature_var)
        factor = troe_falloff_factor_expr(falloff_index, troe_parameters)
        blending = falloff_function_expr(falloff_index, troe_parameters)
    third_body_concentration = third_body_concentration_expr(
        num_species, third_body_efficiencies, default_efficiency
    )
    return FalloffReaction(
        reaction_index=reaction_index,
        falloff_index=falloff_index,
        high_rate_expr=make_arrhenius(
            reaction_index=falloff_index, params=high_rate_params,
            temperature=temperature
        ).expr,
        low_rate_expr=make_arrhenius(
            reaction_index=falloff_index, params=low_rate_params,
            temperature=temperature
        ).expr,
        falloff_center=center,
        reduced_pressure=reduced_pressure_expr(
            falloff_index, third_body_concentration
        ),
        falloff_factor=factor,
        falloff_function=blending,
        rate_coefficient=falloff_rate_coefficient_expr(falloff_index),
    )


def make_falloff_rate_coefficient(
        reaction_index: int,
        falloff_index: int) -> FalloffRateCoefficient:
    return FalloffRateCoefficient(
        reaction_index=reaction_index, falloff_index=falloff_index
    )

# }}}


# {{{ Pressure-interpolated (PLOG) rate coefficients

def pressure_expr(
        num_species: int,
        gas_constant: float,
        temperature: p.ExpressionNode) -> p.ExpressionNode:
    """Return the ideal-gas pressure, ``R * T * sum(concentrations)``,
    in the units of *gas_constant* times those of the concentrations.
    """
    # TODO: staging this sum once per call, rather than inlining it in
    # every PLOG reaction, would shrink the generated source.
    return gas_constant * temperature * np.sum(
        [conc[i] for i in range(num_species)]
    )


def plog_rate_coefficient_expr(
        levels: List[Tuple[float, List[Dict[str, float]]]],
        pressure: p.ExpressionNode,
        temperature: p.ExpressionNode) -> p.ExpressionNode:
    """Return a PLOG rate coefficient, log-linear in pressure between
    neighboring levels and held at the end levels beyond them.

    :arg levels: ``(pressure, arrhenius_terms)`` pairs in ascending,
        distinct pressure; the terms at one level (two or more where a
        mechanism repeats a pressure) are summed, as Cantera does. Each
        term is a dict of ``a`` (the logarithm of the pre-exponential
        factor), ``b`` and ``t_a``.
    """
    def log_arrhenius(term):
        return term["a"] + term["b"] * log(temperature) \
            - term["t_a"] / temperature

    def log_level_rate(terms):
        if len(terms) == 1:
            return log_arrhenius(terms[0])
        return log(np.sum([exp(log_arrhenius(term)) for term in terms]))

    level_pressures = [float(level_pressure) for level_pressure, _ in levels]
    log_rates = [log_level_rate(terms) for _, terms in levels]
    if len(levels) == 1:
        return exp(log_rates[0])

    log_pressure = log(pressure)
    log_level_pressures = [float(np.log(value)) for value in level_pressures]

    def interpolated(i):
        slope = (
            (log_rates[i + 1] - log_rates[i])
            / (log_level_pressures[i + 1] - log_level_pressures[i])
        )
        return log_rates[i] + (log_pressure - log_level_pressures[i]) * slope

    # Built from the top interval down, so each If tests one boundary.
    result = interpolated(len(levels) - 2)
    for i in range(len(levels) - 3, -1, -1):
        result = p.If(
            p.Comparison(pressure, "<", level_pressures[i + 1]),
            interpolated(i), result
        )
    result = p.If(
        p.Comparison(pressure, "<=", level_pressures[0]),
        log_rates[0],
        p.If(
            p.Comparison(pressure, ">=", level_pressures[-1]),
            log_rates[-1], result
        )
    )
    return exp(result)


@dataclass
class PlogCoefficient(RateCoefficient):
    levels: Optional[list] = None
    pressure: Optional[p.ExpressionNode] = None

    def __post_init__(self):
        self.expr = plog_rate_coefficient_expr(
            self.levels, self.pressure, _temp
        )


def make_plog(reaction_index: int, levels, pressure) -> PlogCoefficient:
    return PlogCoefficient(
        reaction_index=reaction_index, levels=levels, pressure=pressure
    )

# }}}


# {{{ Species-production and Reaction-progress Rates

def mass_action_rxn_progress_rate_expr(
        rxn_index: int,
        indices: List[int],
        stoich_coeff: List[float]) -> p.ExpressionNode:
    """Return the mass-action expression, as a pymbolic ExpressionNode for
    the rate of progress.
    """
    return np.prod([
        conc[i]**nu for i, nu in zip(indices, stoich_coeff)
    ])


def reaction_progress_rate_expr(
        rxn_index: int,
        reversible: bool,
        indices: Tuple[List[int], ...],
        stoich_coeff: Tuple[List[int], ...]) -> p.ExpressionNode:
    """Return the net rate of progress of reaction with index *rxn_index*
    as a pymbolic ExpressionNode.
    """
    r_fwd = mass_action_rxn_progress_rate_expr(
        rxn_index, indices[0], stoich_coeff[0]
    )
    if reversible:
        assert len(indices) == 2 and len(stoich_coeff) == 2
        r_rev = mass_action_rxn_progress_rate_expr(
            rxn_index, indices[1], stoich_coeff[1]
        )
        return k_fwd[rxn_index] * (r_fwd - exp(log_k_eq[rxn_index]) * r_rev)
    else:
        return k_fwd[rxn_index] * r_fwd


def species_production_rate_expr(sp_index: int,
                                 fwd_part_set: List[int],
                                 rev_part_set: List[int],
                                 stoich_fwd: List[float],
                                 stoich_rev: List[float]) -> p.ExpressionNode:
    """Return the production rate for species with index *sp_index* as
    a pymbolic ExpressionNode
    """
    if not (fwd_part_set or rev_part_set):
        # Leaves r_net unread, which a mechanism without reactions lacks.
        return 0
    ones = _ones_like(r_net[0])
    sum_fwd = sum(nu * r_net[i] for nu, i in zip(stoich_fwd, fwd_part_set))
    sum_rev = sum(nu * r_net[i] for nu, i in zip(stoich_rev, rev_part_set))
    return (sum_rev - sum_fwd) * ones

# }}}


# {{{ Vibrational-translational (VT) energy transfer

def pairwise_relaxation_time_expr(
        millikan_white_a: float,
        millikan_white_b: float,
        park_cross_section: float,
        reduced_molar_mass_sqrt: float,
        atmospheric_pressure: float,
        temperature: p.ExpressionNode) -> p.ExpressionNode:
    """Return the pressure-scaled Millikan-White + Park VT relaxation time
    for one (VT-active molecule, heavy collision partner) pair, as a
    pymbolic ExpressionNode in *temperature*.
    """
    millikan_white_term = exp(
        millikan_white_a * (temperature ** (-1 / 3) - millikan_white_b)
        - 18.42
    ) * atmospheric_pressure

    park_high_temperature_factor = p.If(
        p.Comparison(temperature, "<=", 20000),
        (temperature / 50000) ** 2,
        1 / 6.25,
    )
    # sqrt(pi * boltzmann_constant / (8 * avogadro_number)), matching
    # PLATO's VT_FAC_PARK (general_transfer.F90)

    park_relaxation_constant = np.sqrt(
        np.pi * _boltzmann / (8 * _avogadro)
    )
    park_term = (
        park_relaxation_constant * temperature ** 0.5
        * park_high_temperature_factor
        / park_cross_section * reduced_molar_mass_sqrt
    )
    return millikan_white_term + park_term


def vt_mean_relaxation_rate_expr(
        pressure: p.ExpressionNode,
        heavy_partner_mole_ratios: List[p.ExpressionNode],
        pairwise_relaxation_times: List[p.ExpressionNode]) -> p.ExpressionNode:
    """Return the inverse mean VT relaxation time (SSH frequency average)
    for one VT-active molecule, given the mass-fraction-over-molar-mass
    weight of every heavy collision partner and the corresponding pairwise
    relaxation times from :func:`pairwise_relaxation_time_expr`.

    *pairwise_relaxation_times* are pressure-normalized (Pa*s, a function of
    temperature only, per the Millikan-White scaling p*tau = f(T)); the
    actual mean relaxation rate 1/tau at the current gas state requires
    multiplying the SSH-averaged frequency by the current *pressure*
    (matching PLATO's ``ov_tau_VT = (p*Dm)/N`` in ``add_Omega_VT``).
    """
    heavy_partner_weight_sum = sum(heavy_partner_mole_ratios)
    relaxation_rate_sum = sum(
        weight / relaxation_time
        for weight, relaxation_time in zip(
            heavy_partner_mole_ratios, pairwise_relaxation_times)
    )
    return pressure * relaxation_rate_sum / heavy_partner_weight_sum


def vt_energy_transfer_expr(
        density: p.ExpressionNode,
        molecule_mass_fraction: p.ExpressionNode,
        vibrational_energy_at_heavy_temperature: p.ExpressionNode,
        vibrational_energy_at_vibrational_temperature: p.ExpressionNode,
        mean_relaxation_rate: p.ExpressionNode) -> p.ExpressionNode:
    """Return the Landau-Teller VT energy-transfer contribution of one
    VT-active molecule to Omega_VT [W/m^3].
    """
    return (
        density * molecule_mass_fraction
        * (vibrational_energy_at_heavy_temperature
           - vibrational_energy_at_vibrational_temperature)
        * mean_relaxation_rate
    )

# }}}


# {{{ Electron-heavy translational energy transfer (TE)

# Plato's constants (utils_constants.F90:58-71) and the factors it forms
# from them: the Debye length (general_mixture.F90:78), the closest impact
# parameter of charged pairs and the lower bound of the reduced
# temperature of the shielded Coulomb fits
# (transport_utils_coll_int_sc.F90:56-67), and the electron thermal speed
# (transport_function.F90:170).
_plato_pi = float(np.arccos(-1.0))
_plato_electron_mass = 9.1093837015e-31
_plato_elementary_charge = 1.602176634e-19
_plato_vacuum_permittivity = 8.8541878128e-12
_debye_length_factor = (
    (_plato_vacuum_permittivity * _boltzmann)
    / (_plato_elementary_charge * _plato_elementary_charge)
)
_impact_parameter_factor = (
    _plato_elementary_charge * _plato_elementary_charge
    / (8.0 * _plato_pi * _plato_vacuum_permittivity * _boltzmann)
)
_reduced_temperature_minimum = 0.1
_electron_ion_q11_fit = (
    -1.67070199e-4, 4.87662165e-3, -6.34929831e-2, 5.49816993e-1,
    -7.91157696e-1,
)
_electron_thermal_speed_factor = (8.0 / 3.0) * np.sqrt(
    (8.0 * _boltzmann) / (_plato_pi * _plato_electron_mass)
)

mixture_molecular_weight = p.Variable("mixture_molecular_weight")
mole_fractions = p.Variable("mole_fractions")
tolerant_sum_inverse = p.Variable("tolerant_sum_inverse")
tolerant_mole_fractions = p.Variable("tolerant_mole_fractions")
number_density = p.Variable("number_density")
electron_neutral_q11 = p.Variable("electron_neutral_q11")
debye_length = p.Variable("debye_length")
reduced_temperature = p.Variable("reduced_temperature")
log_reduced_temperature = p.Variable("log_reduced_temperature")
electron_ion_q11 = p.Variable("electron_ion_q11")
relaxation_frequency = p.Variable("relaxation_frequency")


@dataclass
class ElectronHeavyEnergyTransfer:
    """The elastic energy transfer between free electrons and heavy
    particles, ``3/2 kB ne (Th - Te) nu_eh``, as Plato forms it
    (transfer_te.F90:57-77, transport_function.F90:153-229), in stages
    that generated code evaluates in field order. Each stage is written
    in the staged values before it, ``density``, ``mass_fractions``,
    ``pressure`` and ``temperature``.

    .. attribute:: table_minimum, table_maximum, table_inverse_step

        The range of Plato's electron-neutral table and the inverse of
        its node spacing [K, 1/K].

    .. attribute:: electron_neutral_q11

        Per electron-neutral interaction, Q(1,1) [m^2] at the nodes,
        read linearly at the electron temperature clamped to the table.

    .. attribute:: debye_length, reduced_temperature

        The bounded stages as conditional expressions. Generated code
        that must not branch on a scalar type in an expression (C++ with
        automatic differentiation) forms them from
        ``unbounded_debye_length`` and ``debye_length_cap``, and from
        ``unbounded_reduced_temperature`` and
        ``reduced_temperature_minimum``.
    """
    reduced_temperature_minimum = _reduced_temperature_minimum
    electron_temperature: p.ExpressionNode
    table_minimum: float
    table_maximum: float
    table_inverse_step: float
    electron_neutral_q11_table: List[List[float]]
    mixture_molecular_weight: p.ExpressionNode
    mole_fractions: List[p.ExpressionNode]
    tolerant_sum_inverse: p.ExpressionNode
    tolerant_mole_fractions: List[p.ExpressionNode]
    number_density: p.ExpressionNode
    debye_length: p.ExpressionNode
    unbounded_debye_length: p.ExpressionNode
    debye_length_cap: p.ExpressionNode
    reduced_temperature: p.ExpressionNode
    unbounded_reduced_temperature: p.ExpressionNode
    log_reduced_temperature: p.ExpressionNode
    electron_ion_q11: p.ExpressionNode
    relaxation_frequency: p.ExpressionNode
    source: p.ExpressionNode

    @property
    def num_electron_neutral(self):
        return len(self.electron_neutral_q11_table)

    @property
    def num_table_nodes(self):
        return len(self.electron_neutral_q11_table[0])

    @property
    def table_step(self):
        return 1.0 / self.table_inverse_step


def _composition_stages(molecular_weights, electron_index,
                        mole_fraction_tolerance, th, te):
    """:returns: The mixture molecular weight, the mole fractions, the
    inverse sum and the mole fractions with the tolerance, and the number
    density, in the stages of :class:`ElectronHeavyEnergyTransfer`.
    """
    mass_fractions = p.Variable("mass_fractions")
    species = range(len(molecular_weights))
    weight = 1 / np.sum([
        mass_fractions[c] / molecular_weights[c] for c in species])
    fractions = [
        mass_fractions[c] * (mixture_molecular_weight / molecular_weights[c])
        for c in species
    ]
    tolerant_sum = 1 / np.sum([
        mole_fractions[c] + mole_fraction_tolerance for c in species])
    tolerant = [
        (mole_fractions[c] + mole_fraction_tolerance) * tolerant_sum_inverse
        for c in species
    ]
    density_of_particles = p.Variable("pressure") / (
        _boltzmann * th
        * (1.0 + mole_fractions[electron_index] * (te / th - 1.0))
    )
    return weight, fractions, tolerant_sum, tolerant, density_of_particles


def _coulomb_stages(electron_index, electron_ion_species, th, te):
    """:returns: The Debye length, the reduced temperature and the
    shielded Coulomb Q(1,1) of an electron and a singly charged cation,
    in the stages of :class:`ElectronHeavyEnergyTransfer`.
    """
    # charge_comp_ueS of a singly charged cation is 1 (get_Ds_2)
    ion_sum = np.sum([tolerant_mole_fractions[c] * 1.0
                      for c in electron_ion_species])
    unbounded_debye = p.Variable("sqrt")(
        _debye_length_factor / (
            number_density
            * (tolerant_mole_fractions[electron_index] / te + ion_sum / th)
        )
    )
    electron_parameter = 1.0 * (_impact_parameter_factor / te)
    heavy_parameter = _impact_parameter_factor / th
    debye_cap = 10000.0 * (electron_parameter + heavy_parameter)
    shielded = p.If(
        p.Comparison(debye_cap, "<", unbounded_debye),
        debye_cap, unbounded_debye)
    unbounded_reduced = debye_length / (2.0 * electron_parameter)
    reduced = p.If(
        p.Comparison(unbounded_reduced, "<", _reduced_temperature_minimum),
        _reduced_temperature_minimum, unbounded_reduced)
    # The powers as Plato forms them: l2 = l1 l1, l3 = l2 l1, l4 = l3 l1
    l1 = log_reduced_temperature
    l2 = p.Product((l1, l1))
    l3 = p.Product((l1, l1, l1))
    l4 = p.Product((l1, l1, l1, l1))
    a = _electron_ion_q11_fit
    coulomb = (
        (_plato_pi * debye_length * debye_length)
        / (reduced_temperature * reduced_temperature)
    ) * exp(a[0] * l4 + a[1] * l3 + a[2] * l2 + a[3] * l1 + a[4])
    return (shielded, unbounded_debye, debye_cap, reduced,
            unbounded_reduced, coulomb)


def make_electron_heavy_energy_transfer(
        molecular_weights: np.ndarray,
        component_masses: List[float],
        electron_index: int,
        electron_neutral_species: List[int],
        electron_ion_species: List[int],
        mole_fraction_tolerance: float,
        heavy_temperature: p.ExpressionNode,
        electron_temperature: p.ExpressionNode,
        table: Dict) -> ElectronHeavyEnergyTransfer:
    """:returns: Plato's TE term for singly charged cations (``Zh_max``
    of 1), with the grouping of its operations (a code printer that drops
    redundant parentheses may regroup them to round-off): the mole
    fractions of
    get_comp_mole_fractions_from_dens (thermo_query.F90:465-496), the
    tolerance of comp_tol (utils_fun.F90:114-141), the number density of
    get_nb_density (thermo_query.F90:104-114), the Debye length of
    get_Ds_2 (transport_function.F90:123-147), eI_Q11 for charge 1
    (transport_utils_coll_int_sc.F90:118-160) and
    get_electron_heavy_relax_freq (transport_function.F90:153-229).

    :arg component_masses: Plato's ``mass_comp`` [kg], which the
        relaxation frequency divides by.
    """
    th, te = heavy_temperature, electron_temperature
    weight, fractions, tolerant_sum, tolerant, density_of_particles = (
        _composition_stages(molecular_weights, electron_index,
                            mole_fraction_tolerance, th, te))
    (shielded, unbounded_debye, debye_cap, reduced, unbounded_reduced,
     coulomb) = _coulomb_stages(electron_index, electron_ion_species, th, te)
    neutral_terms = [
        electron_neutral_q11[k]
        * (number_density * mole_fractions[c]) / component_masses[c]
        for k, c in enumerate(electron_neutral_species)
    ]
    ion_terms = [
        (number_density * mole_fractions[c] / component_masses[c])
        * electron_ion_q11
        for c in electron_ion_species
    ]
    frequency = (
        _plato_electron_mass
        * (_electron_thermal_speed_factor * p.Variable("sqrt")(te))
        * np.sum(neutral_terms + ion_terms)
    )
    source = (
        1.5 * _boltzmann
        * (number_density * mole_fractions[electron_index])
        * (th - te) * relaxation_frequency
    )
    return ElectronHeavyEnergyTransfer(
        electron_temperature=te,
        table_minimum=float(table["table_minimum"]),
        table_maximum=float(table["table_maximum"]),
        table_inverse_step=float(table["table_inverse_step"]),
        electron_neutral_q11_table=[
            list(map(float, column))
            for column in table["electron_neutral_q11"]],
        mixture_molecular_weight=weight,
        mole_fractions=fractions,
        tolerant_sum_inverse=tolerant_sum,
        tolerant_mole_fractions=tolerant,
        number_density=density_of_particles,
        debye_length=shielded,
        unbounded_debye_length=unbounded_debye,
        debye_length_cap=debye_cap,
        reduced_temperature=reduced,
        unbounded_reduced_temperature=unbounded_reduced,
        log_reduced_temperature=log(reduced_temperature),
        electron_ion_q11=coulomb,
        relaxation_frequency=frequency,
        source=source,
    )

# }}}
