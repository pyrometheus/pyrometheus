import numpy as np
import pymbolic.primitives as p
from dataclasses import dataclass, field, InitVar
from typing import List, Optional


# {{{ Constants

_boltzmann = 1.380649e-23
_avogadro = 6.02214076e23
_elementary_charge = 1.602176634e-19
_universal_gas_constant = _boltzmann * _avogadro
_square_angstrom = 1e-20

exp = p.Variable("exp")
log = p.Variable("log")
sqrt = p.Variable("sqrt")

# Chapman-Enskog first-approximation prefactors, with molar masses in
# kg/mol: mu = viscosity_factor sqrt(T M) / Q22 and
# 1/(n D) = diffusivity_factor Q11 sqrt(mu_ij) / sqrt(T).
viscosity_factor = 5 / 16 * np.sqrt(np.pi * _boltzmann / _avogadro)
diffusivity_factor = (16 / 3) / np.sqrt(2 * np.pi * _universal_gas_constant)
conductivity_factor = 15 / 4

# }}}


# {{{ Collision integrals

@dataclass
class LaricchiutaParameters:
    """Phenomenological-potential fit of Laricchiuta et al. (2007) for one
    pair of collision partners.

    .. attribute:: well_depth

        Potential well depth phi0 [eV].

    .. attribute:: sigma_squared

        Squared reference diameter [Angstrom^2].

    .. attribute:: coefficients

        Fit coefficients of shape ``(4, 7)``, one row per integral
        sigma^2 Omega(l,s) with (l,s) = (1,1), (1,2), (1,3), (2,2).
    """
    well_depth: float
    sigma_squared: float
    coefficients: np.ndarray


def laricchiuta_log_omega_expr(coefficients, log_reduced_temperature):
    """:returns: The logarithm of the reduced collision integral
        Omega(l,s)* from Laricchiuta et al. (2007), Eq. (15).
    """
    a = coefficients
    x = log_reduced_temperature
    rising = exp((x - a[2]) / a[3])
    falling = exp((a[2] - x) / a[3])
    upper = exp((x - a[5]) / a[6])
    lower = exp((a[5] - x) / a[6])
    return (
        (a[0] + a[1] * x) * (rising / (rising + falling))
        + a[4] * upper / (upper + lower)
    )


@dataclass
class PairCollisionIntegrals:
    """Collision integrals Q(l,s) = pi sigma^2 Omega(l,s)* [m^2] and
    their ratios for one pair of collision partners, as expressions in
    *temperature*.
    """
    parameters: InitVar[LaricchiutaParameters]
    temperature: InitVar[p.ExpressionNode]
    q_11: p.ExpressionNode = field(init=False)
    q_22: p.ExpressionNode = field(init=False)
    a_star: p.ExpressionNode = field(init=False)
    b_star: p.ExpressionNode = field(init=False)
    c_star: p.ExpressionNode = field(init=False)

    def __post_init__(self, parameters, temperature):
        log_reduced_temperature = log(
            (_boltzmann * temperature / _elementary_charge)
            / parameters.well_depth
        )
        omega_11, omega_12, omega_13, omega_22 = (
            parameters.sigma_squared
            * exp(laricchiuta_log_omega_expr(row, log_reduced_temperature))
            for row in parameters.coefficients
        )
        to_area = np.pi * _square_angstrom
        self.q_11 = to_area * omega_11
        self.q_22 = to_area * omega_22
        self.a_star = omega_22 / omega_11
        self.b_star = (5 * omega_12 - 4 * omega_13) / omega_11
        self.c_star = omega_12 / omega_11


# The collision integrals that the mixture rules read, in the order in
# which tables and generated code hold them.
collision_integral_kinds = ("q_11", "q_22", "b_star")


def collision_integral_pairs(num_species):
    """:returns: The species pairs ``(i, j)``, ``j >= i``, in the order
        in which tables and generated code hold their collision integrals.
    """
    return [(i, j) for i in range(num_species) for j in range(i, num_species)]


@dataclass
class GivenPairCollisionIntegrals:
    """Collision integrals of one pair given as expressions, such as
    table lookups or input arguments, rather than as fits in
    temperature. A* is formed from Q22 and Q11, as Plato forms it from
    its looked-up values (``coll_int``, transport_coll_int_neut.F90).
    It has the attributes of :class:`PairCollisionIntegrals` that the
    mixture rules read.

    .. attribute:: q_11
    .. attribute:: q_22

        Q(1,1) and Q(2,2) [m^2], as given.

    .. attribute:: b_star

        B*, as given.

    .. attribute:: a_star

        Q(2,2) / Q(1,1).

    .. attribute:: c_star

        *None*: C* is not given, and the mixture rules do not read it.
    """
    q_11: p.ExpressionNode
    q_22: p.ExpressionNode
    b_star: p.ExpressionNode
    a_star: p.ExpressionNode = field(init=False)
    c_star: Optional[p.ExpressionNode] = field(init=False, default=None)

    def __post_init__(self):
        self.a_star = self.q_22 / self.q_11


def collision_integral_inputs(num_species, name="collision_integrals"):
    """:returns: A dictionary from pairs ``(i, j)``, ``j >= i``, to
        :class:`GivenPairCollisionIntegrals` that read the pair's values
        from the array variable *name*, indexed ``[kind][pair]`` in the
        orders of :data:`collision_integral_kinds` and
        :func:`collision_integral_pairs`.
    """
    values = p.Variable(name)
    return {
        pair: GivenPairCollisionIntegrals(
            *(values[kind][index]
              for kind in range(len(collision_integral_kinds))))
        for index, pair in enumerate(collision_integral_pairs(num_species))
    }

# }}}


# {{{ Mixture transport

def inverse_number_density_diffusivity_expr(
        q_11, reduced_molar_mass, temperature) -> p.ExpressionNode:
    """:returns: 1/(n D_ij) [s/m^2 m^3] of a heavy pair in the
        Chapman-Enskog first approximation, with *reduced_molar_mass* in
        kg/mol.
    """
    return (
        diffusivity_factor * q_11 * np.sqrt(reduced_molar_mass)
        / sqrt(temperature)
    )


@dataclass
class StefanMaxwellDiffusion:
    """Mass diffusion fluxes of a neutral mixture from the regularized
    Stefan-Maxwell equations, as Plato forms and solves them
    (``get_Stefan_Maxwell_tranp_mat_neut`` in transport_matrix.F90 and
    ``Stefan_Maxwell_neut_diff_flux`` in transport_flux.F90), with
    mole-fraction gradients as the only driving forces (no pressure or
    thermal diffusion).

    The model holds when the chemical components are the species. Plato's
    second branch of ``get_lev_diff_flux`` (transport_flux.F90), for
    grouped or state-to-state levels of one component, is not ported, nor
    is its ionized (ambipolar) system.

    With B_ij = p D_ij, the binary diffusivities times pressure, the
    system is

    .. math::

        \\sum_j G_{ij} u_j = -d_i, \\quad
        G_{ij} = \\delta_{ij} \\sum_{k \\neq i} \\frac{X_i X_k}{B_{ik}}
            - (1 - \\delta_{ij}) \\frac{X_i X_j}{B_{ij}}
            + \\frac{y_i y_j}{\\bar{B}},

    with y_i = M_i X_i / sum_k M_k X_k the mass fractions of the mole
    fractions X_i and B-bar the mean of B_ij over the pairs i < j. The
    last term makes the singular Stefan-Maxwell matrix symmetric positive
    definite and gives sum_i y_i u_i = 0, so the fluxes
    J_i = M_i X_i u_i / (R T) sum to zero when the d_i do. u_i is the
    diffusion velocity times pressure, so J_i does not depend on
    pressure.

    The expressions use ``mole_fractions[i]``,
    ``binary_diffusivities[i][j]`` and the intermediate variables
    ``mass_fractions[i]`` and ``inverse_average_diffusivity``.

    .. attribute:: mass_fractions

        y_i in terms of the mole fractions.

    .. attribute:: inverse_average_diffusivity

        1 / B-bar.

    .. attribute:: matrix

        G_ij.

    .. attribute:: flux_factors

        M_i X_i / (R T), which turn the solution u_i into J_i
        [kg/(m^2 s)].
    """
    molar_masses: InitVar[np.ndarray]
    temperature: InitVar[p.ExpressionNode]
    mass_fractions: list = field(init=False)
    inverse_average_diffusivity: p.ExpressionNode = field(init=False)
    matrix: list = field(init=False)
    flux_factors: list = field(init=False)

    def __post_init__(self, molar_masses, temperature):
        num_species = len(molar_masses)
        species = range(num_species)
        mole_fractions = p.Variable("mole_fractions")
        diffusivities = p.Variable("binary_diffusivities")
        mass_fractions = p.Variable("mass_fractions")
        inverse_average = p.Variable("inverse_average_diffusivity")

        mixture_molar_mass = sum(
            molar_masses[k] * mole_fractions[k] for k in species)
        self.mass_fractions = [
            molar_masses[i] * mole_fractions[i] / mixture_molar_mass
            for i in species
        ]
        # A single species has no pair; its self-diffusivity stands in.
        pairs = [(i, j) for i in species for j in species if i < j] \
            or [(0, 0)]
        self.inverse_average_diffusivity = len(pairs) / sum(
            diffusivities[i][j] for i, j in pairs)

        def stefan_maxwell(i, j):
            if i != j:
                return -(mole_fractions[i] * mole_fractions[j]
                         / diffusivities[i][j])
            return sum(
                mole_fractions[i] * mole_fractions[k] / diffusivities[i][k]
                for k in species if k != i
            )

        self.matrix = [
            [
                stefan_maxwell(i, j)
                + mass_fractions[i] * mass_fractions[j] * inverse_average
                for j in species
            ]
            for i in species
        ]
        self.flux_factors = [
            molar_masses[i] * mole_fractions[i]
            / (_universal_gas_constant * temperature)
            for i in species
        ]


@dataclass
class MixtureTransport:
    """First-order Chapman-Enskog transport of a heavy-particle mixture,
    following the symmetric transport systems of Devoto and of Ferziger
    and Kaper.

    The matrices are expressions in ``mole_fractions[i]`` and the heavy
    temperature; the viscosity and translational conductivity follow
    from solving ``matrix x = mole_fractions`` and forming
    ``sum(mole_fractions * x)``.

    .. attribute:: inverse_number_density_diffusivities

        1/(n D_ij), shape ``(N, N)``.

    .. attribute:: species_viscosities
    .. attribute:: viscosity_matrix
    .. attribute:: conductivity_matrix
    .. attribute:: internal_conductivities

        Internal (Eucken) conductivity, one entry per heat capacity row of
        *internal_specific_heats*.

    .. attribute:: number_density_effective_diffusivities

        n D_i of each species in the mixture, from
        D_i = (1 - X_i) / (sum_j X_j / D_ij - X_i / D_ii).

    .. attribute:: stefan_maxwell

        The regularized Stefan-Maxwell diffusion fluxes, a
        :class:`StefanMaxwellDiffusion`.
    """
    molar_masses: InitVar[np.ndarray]
    # PairCollisionIntegrals or GivenPairCollisionIntegrals
    pair_collision_integrals: InitVar[List[List[object]]]
    temperature: InitVar[p.ExpressionNode]
    internal_specific_heats: InitVar[List[List[p.ExpressionNode]]]
    inverse_number_density_diffusivities: list = field(init=False)
    species_viscosities: list = field(init=False)
    viscosity_matrix: list = field(init=False)
    conductivity_matrix: list = field(init=False)
    internal_conductivities: list = field(init=False)
    number_density_effective_diffusivities: list = field(init=False)
    stefan_maxwell: StefanMaxwellDiffusion = field(init=False)

    def __post_init__(self, molar_masses, pair_collision_integrals,
                      temperature, internal_specific_heats):
        num_species = len(molar_masses)
        self.stefan_maxwell = StefanMaxwellDiffusion(
            molar_masses=molar_masses, temperature=temperature)
        mole_fractions = p.Variable("mole_fractions")
        species = range(num_species)

        self.inverse_number_density_diffusivities = [
            [
                inverse_number_density_diffusivity_expr(
                    pair_collision_integrals[i][j].q_11,
                    molar_masses[i] * molar_masses[j]
                    / (molar_masses[i] + molar_masses[j]),
                    temperature,
                )
                for j in species
            ]
            for i in species
        ]
        self.species_viscosities = [
            viscosity_factor * sqrt(temperature) * np.sqrt(molar_masses[i])
            / pair_collision_integrals[i][i].q_22
            for i in species
        ]
        species_conductivities = [
            conductivity_factor * self.species_viscosities[i]
            * _universal_gas_constant / molar_masses[i]
            for i in species
        ]

        viscosity_matrix = [[0] * num_species for _ in species]
        conductivity_matrix = [[0] * num_species for _ in species]
        for i in species:
            mole_fraction_squared = mole_fractions[i] * mole_fractions[i]
            viscosity_matrix[i][i] = (
                mole_fraction_squared / self.species_viscosities[i]
            )
            conductivity_matrix[i][i] = (
                mole_fraction_squared / species_conductivities[i]
            )
        for i in species:
            for j in range(i + 1, num_species):
                integrals = pair_collision_integrals[i][j]
                mass_sum = molar_masses[i] + molar_masses[j]
                mass_share_i = molar_masses[i] / mass_sum
                mass_share_j = molar_masses[j] / mass_sum
                weight = (
                    mole_fractions[i] * mole_fractions[j]
                    * self.inverse_number_density_diffusivities[i][j]
                )

                viscosity_weight = 2 * _avogadro * weight / mass_sum
                scaled_a_star = 0.6 * integrals.a_star
                viscosity_matrix[i][j] = viscosity_weight * (-1 + scaled_a_star)
                viscosity_matrix[j][i] = viscosity_matrix[i][j]
                viscosity_matrix[i][i] += viscosity_weight * (
                    1 + (molar_masses[j] / molar_masses[i]) * scaled_a_star
                )
                viscosity_matrix[j][j] += viscosity_weight * (
                    1 + (molar_masses[i] / molar_masses[j]) * scaled_a_star
                )

                conductivity_weight = weight / (25 * _boltzmann)
                shares_product = mass_share_i * mass_share_j
                conductivity_matrix[i][j] = -conductivity_weight * shares_product * (
                    55 - 16 * integrals.a_star - 12 * integrals.b_star
                )
                conductivity_matrix[j][i] = conductivity_matrix[i][j]
                cross = 16 * integrals.a_star * shares_product
                remainder = 25 - 12 * integrals.b_star
                conductivity_matrix[i][i] += conductivity_weight * (
                    30 * mass_share_i * mass_share_i + cross
                    + remainder * mass_share_j * mass_share_j
                )
                conductivity_matrix[j][j] += conductivity_weight * (
                    30 * mass_share_j * mass_share_j + cross
                    + remainder * mass_share_i * mass_share_i
                )
        self.viscosity_matrix = viscosity_matrix
        self.conductivity_matrix = conductivity_matrix

        # Generalized Eucken: lambda_int = sum_i M_i X_i Cv_int,i
        # / (N_A sum_j X_j / (n D_ij)), heavy particles only.
        diffusion_weights = [
            _avogadro * sum(
                mole_fractions[j]
                * self.inverse_number_density_diffusivities[i][j]
                for j in species
            )
            for i in species
        ]
        self.number_density_effective_diffusivities = [
            (1 - mole_fractions[i]) / (
                sum(
                    mole_fractions[j]
                    * self.inverse_number_density_diffusivities[i][j]
                    for j in species
                )
                - mole_fractions[i]
                * self.inverse_number_density_diffusivities[i][i]
            )
            for i in species
        ]
        self.internal_conductivities = [
            sum(
                molar_masses[i] * mole_fractions[i] * heat_capacities[i]
                / diffusion_weights[i]
                for i in species
            )
            for heat_capacities in internal_specific_heats
        ]

# }}}
