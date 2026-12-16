from __future__ import annotations
import numpy as np
import pymbolic.primitives as p
from typing import List, Union, Tuple, ForwardRef
from pyrometheus.bandit.chem_expr.kinetics import (FalloffReaction,
                                                   RateCoefficient)
from pyrometheus.bandit.chem_expr.thermo import (SpeciesNASAThermo,
                                                 SpeciesVibrationalThermo)
from pyrometheus.bandit.chem_expr.transport import (
    GivenPairCollisionIntegrals,
    MixtureTransport,
    PairCollisionIntegrals,
    collision_integral_inputs,
)
from pyrometheus.bandit.collision_integral_table import (
    CollisionIntegralTable,
    check_entry_errors,
    entry_error_counts,
    entry_errors,
    tabulate,
)


class BaseNamespace:
    pass


class BaseMechanism:
    """
    .. attribute:: mass_action_rates
    .. attribute:: species_prod_rates

    .. automethod:: reactant_indices
    .. automethod:: product_indices
    .. automethod:: stoichiometric_coefficients
    .. automethod:: participation_set
    .. automethod:: make_mass_action_rate
    .. automethod:: make_rates
    """

    nonequil_thermo: bool = False
    pyro_generated: bool = False
    pyro_compiled: bool = False
    pyro_code: str = None
    pyro_engine: ForwardRef("Thermochemistry") = None  # noqa: F821
    rate_coeffs: np.ndarray = np.empty(shape=(0,), dtype=RateCoefficient)
    falloff_reactions: np.ndarray = np.empty(
        shape=(0,), dtype=FalloffReaction
    )
    equil_constants: np.ndarray = np.empty(shape=(0,), dtype=p.ExpressionNode)
    mass_action_rates: np.ndarray = np.empty(
        shape=(0,), dtype=p.ExpressionNode
    )
    species_prod_rates: np.ndarray = np.empty(
        shape=(0,), dtype=p.ExpressionNode
    )
    species_nasa_thermo_polynomials: np.ndarray = np.empty(
        shape=(0,), dtype=SpeciesNASAThermo
    )
    species_vib_thermo_expressions: np.ndarray = np.empty(
        shape=(0,), dtype=SpeciesVibrationalThermo
    )
    pressure_relaxation_time_exprs: np.ndarray = np.empty(
        shape=(0,), dtype=p.ExpressionNode
    )
    vt_energy_transfer_exprs: np.ndarray = np.empty(
        shape=(0,), dtype=p.ExpressionNode
    )
    translational_rotational_energy_exprs: np.ndarray = np.empty(
        shape=(0,), dtype=p.ExpressionNode
    )
    nasa_polynomial_vibrational_energy_exprs: np.ndarray = np.empty(
        shape=(0,), dtype=p.ExpressionNode
    )
    nasa_polynomial_vibrational_specific_heat_exprs: np.ndarray = np.empty(
        shape=(0,), dtype=p.ExpressionNode
    )
    species_production_rate_jacobian_exprs: np.ndarray = np.empty(
        shape=(0,), dtype=object
    )
    param_vals: np.ndarray = np.empty(shape=(0,), dtype=np.float64)
    # What the mixture transport reads: the fits, or with a table the
    # input array collision_integrals (GivenPairCollisionIntegrals).
    pair_collision_integrals: List[List[Union[
        PairCollisionIntegrals, GivenPairCollisionIntegrals]]] = None
    mixture_transport: MixtureTransport = None
    # The mixture transport in the collision integrals given as the input
    # array ``collision_integrals[kind][pair]``
    # (chem_expr.transport.collision_integral_inputs), for the generated
    # ``*_from_collision_integrals`` functions.
    collision_integral_transport: MixtureTransport = None
    # With a table, the collision integrals of the mixture transport are
    # looked up in it, as Plato does, instead of evaluated from their fits
    # (see make_transport). None evaluates the fits.
    collision_integral_table: CollisionIntegralTable = None
    # A priori bounds of the table entries of this mechanism's fit form,
    # per kind (Q11, Q22, B*), in units of the unit roundoff. A table
    # needs them (collision_integral_table.entry_error_counts). "compute"
    # counts them for this mechanism's pairs and table when the table is
    # built, which takes minutes for a full table.
    collision_integral_entry_error_counts: Union[
        Tuple[float, ...], str] = None
    # The fits of every pair (i, j), j >= i, whether or not a table is used.
    pair_collision_integral_fits: dict = None
    # With a table: the fits at its nodes, (num_nodes, 3, num_pairs), and
    # the measured relative rounding error of the entries per kind.
    collision_integral_values: np.ndarray = None
    collision_integral_entry_errors: np.ndarray = None
    mole_fraction_tolerance: float = 0.0
    # Lowest temperature [K] at which rates, equilibrium constants and
    # energy transfer are evaluated; colder temperatures are raised to it.
    # None leaves them unbounded.
    rate_temperature_floor: float = None
    # Chemistry-vibration (CV) energy transfer to the vibrational energy
    # equation, in the staged ``net_production_rates`` and
    # ``vibronic_energies``; None when the mechanism has no CV term.
    cv_energy_transfer_expr: p.ExpressionNode = None

    # Composing the full chemistry graph and differentiating it (see
    # make_species_production_rate_jacobian) gets slower than the staged
    # primal evaluation as a mechanism grows; this is only a hint used to
    # warn callers, not a hard limit.
    _jac_warning_threshold = 50

    def __init__(self):
        pass

    @property
    def num_species(self):
        """
        :returns: The number of species in the mechanism.
        """
        raise NotImplementedError

    @property
    def num_reactions(self):
        """
        :returns: The number of reactions in the mechanism.
        """
        raise NotImplementedError

    @property
    def num_temp(self):
        """
        :returns: The number of temperatures carried by the mechanism (1
            for single-temperature thermochemistry, >1 for multi-
            temperature/nonequilibrium mechanisms).
        """
        raise NotImplementedError

    @property
    def molecular_weights(self):
        """
        :returns: The molecular weights for the species in the mechanism.
        """
        raise NotImplementedError

    def has_nonequilibrium_energy_modes(self) -> bool:
        return self.nonequil_thermo

    def species_translational_temperature(self, species_index: int):
        """:returns: The temperature that sets the translational energy,
            and so the partial pressure, of the species with index
            *species_index*: the heavy-particle temperature, unless an
            adapter gives the electron its own.
        """
        if self.num_temp == 1:
            return p.Variable("temperature")
        return p.Variable("temperature")[0]

    @property
    def pressure_over_density_expr(self):
        """:returns: :math:`R \\sum_k Y_k T_k / W_k`, which the equation
            of state multiplies by density to give pressure. Species are
            grouped by translational temperature, so a gas with one
            reduces to :math:`R T / W`.
        """
        mass_fractions = p.Variable("mass_fractions")
        groups = {}
        for species_index in range(self.num_species):
            groups.setdefault(
                self.species_translational_temperature(species_index), []
            ).append(species_index)
        return self.namespace.gas_constant * sum(
            temperature * sum(
                mass_fractions[species_index]
                * (1 / self.molecular_weights[species_index])
                for species_index in members
            )
            for temperature, members in groups.items()
        )

    def _temperature_components(self):
        """:returns: Each temperature as the generated code reads it."""
        if self.num_temp == 1:
            return [p.Variable("temperature")]
        return [p.Variable("temperature")[k] for k in range(self.num_temp)]

    @property
    def rate_temperature_exprs(self):
        """:returns: Each temperature raised to
            :attr:`rate_temperature_floor`, in the order the generated
            code holds them, or *None* without a floor.
        """
        if self.rate_temperature_floor is None:
            return None
        floor = float(self.rate_temperature_floor)
        return [
            p.If(p.Comparison(temperature, "<", floor), floor, temperature)
            for temperature in self._temperature_components()
        ]

    def at_rate_temperature(self, expr):
        """:returns: *expr* reading the floored temperatures that
            generated code holds in ``rate_temperature``, or *expr*
            itself without a floor.
        """
        if self.rate_temperature_floor is None:
            return expr
        from pymbolic import substitute
        return substitute(
            expr, {p.Variable("temperature"): p.Variable("rate_temperature")}
        )

    @property
    def rate_temperature_name(self):
        """:returns: The name generated kinetics passes temperatures by."""
        if self.rate_temperature_floor is None:
            return "temperature"
        return "rate_temperature"

    @property
    def num_vt_molecules(self):
        """
        :returns: The number of VT-active molecules in the mechanism.
        """
        raise NotImplementedError

    def reactant_indices(self, reaction_index: int):
        """:returns: The indices for reactants in reaction with index
        *reaction_index*.

        """
        raise NotImplementedError

    def product_indices(self, reaction_index: int):
        raise NotImplementedError

    def stoichiometric_coefficients(self, reaction_index: int):
        """:returns: A list of stoichiometric coefficients for the
        reaction with index *reaction_index*.
        """
        raise NotImplementedError

    def reaction_orders(self, reaction_index: int):
        """:returns: The concentration exponents of the forward rate of
        the reaction with index *reaction_index*. Defaults to the
        reactant stoichiometric coefficients; libraries that let a
        mechanism declare orders independently of stoichiometry
        override this.
        """
        return self.stoichiometric_coefficients(reaction_index)[0]

    def participation_set(self,
                          species_id: Union[int, str]) -> Tuple[List[int]]:
        """:return: A tuple of lists of indices for the reactions in
        which the species with ID *species_id* participates. The first
        list in the tuple corresponds to reactions where *specie_id*
        appears as a reactant, and the second list to reactions where
        it appears as a product.

        """
        raise NotImplementedError

    def falloff_reaction_indices(self):
        """:returns: The indices of the reactions whose rate
        coefficients are pressure-dependent, in ascending order.
        Mechanisms without falloff inherit the empty default.
        """
        return []

    def has_falloff_reactions(self) -> bool:
        return bool(self.falloff_reactions.size)

    def falloff_index(self, reaction_index: int) -> int:
        """:returns: The slot the reaction with index *reaction_index*
        occupies in the staged falloff arrays.
        """
        return self.falloff_reaction_indices().index(reaction_index)

    def make_falloff_reaction(self,
                              reaction_index,
                              falloff_index,
                              hardcode_params) -> FalloffReaction:
        """:return: The staged pieces of a pressure-dependent rate
        coefficient as a :class:`chem_expr.kinetics.FalloffReaction`.
        """
        raise NotImplementedError

    def make_rate_coefficient(self,
                              reaction_index,
                              hardcode_params) -> RateCoefficient:
        """:return: A rate coefficient expression as a
        :class:`chem_expr.kinetics.RateCoefficient`.
        """
        raise NotImplementedError

    def make_species_nasa_thermo(self, species_index) -> SpeciesNASAThermo:
        """:return: NASA polynomial expressions as a
        "class:`chem_expr.thermo.SpeciesNASAThermo`
        """
        raise NotImplementedError

    def make_species_vibrational_thermo(
            self, species_index) -> SpeciesVibrationalThermo:
        """:return: Harmonic-oscillator expressions as a
        "class:`chem_expr.thermo.SpeciesVibrationalThermo`
        """
        raise NotImplementedError

    def make_vt_relaxation_time_exprs(self, vt_molecule_index):
        """:return: A list of pairwise VT relaxation-time expressions
        (one per heavy collision partner) for the VT-active molecule with
        index *vt_molecule_index*, as
        :class:`pymbolic.primitives.ExpressionNode`.
        """
        raise NotImplementedError

    def make_vt_energy_transfer_expr(self, vt_molecule_index) -> p.ExpressionNode:
        """:return: The Landau-Teller energy-transfer contribution of the
        VT-active molecule with index *vt_molecule_index* to Omega_VT, as a
        :class:`pymbolic.primitives.ExpressionNode`.
        """
        raise NotImplementedError

    def make_cv_energy_transfer_expr(self):
        """:return: The chemistry-vibration (CV) energy transfer: the
        vibrational energy species carry as they are produced or
        destroyed, in terms of the staged ``net_production_rates``
        [kmol/(m^3 s)] and ``vibronic_energies`` [J/kg], or *None* for a
        mechanism without the term.
        """
        return None

    @property
    def translational_rotational_specific_heat_cv(self):
        """
        :returns: Per-species translational-rotational Cv [J/(kg K)]
        (equipartition theorem: 3/2 R for atoms, 5/2 R for linear
        molecules).
        """
        raise NotImplementedError

    @property
    def translational_rotational_specific_heat_cp(self):
        """
        :returns: Per-species translational-rotational Cp [J/(kg K)].
        """
        raise NotImplementedError

    @property
    def standard_enthalpy_of_formation(self):
        """
        :returns: Per-species standard enthalpy of formation [J/kg]: the
        NASA9 enthalpy evaluated at the standard reference temperature.
        """
        raise NotImplementedError

    @property
    def standard_energy_of_formation(self):
        """
        :returns: Per-species standard energy of formation [J/kg].
        """
        raise NotImplementedError

    def make_translational_rotational_energy_expr(
            self, species_index) -> p.ExpressionNode:
        """:return: The translational-rotational internal energy
        expression for species with index *species_index*, as a
        :class:`pymbolic.primitives.ExpressionNode`.
        """
        raise NotImplementedError

    def make_nasa_polynomial_vibrational_energy_expr(
            self, species_index) -> p.ExpressionNode:
        """:return: The NASA-polynomial-based vibronic energy expression
        for species with index *species_index*, as a
        :class:`pymbolic.primitives.ExpressionNode`.
        """
        raise NotImplementedError

    def make_nasa_polynomial_vibrational_specific_heat_expr(
            self, species_index) -> p.ExpressionNode:
        """:return: The NASA-polynomial-based vibronic specific heat
        expression for species with index *species_index*, as a
        :class:`pymbolic.primitives.ExpressionNode`.
        """
        raise NotImplementedError

    def has_transport(self) -> bool:
        """:returns: Whether the mechanism builds transport properties."""
        return False

    @property
    def heavy_temperature(self) -> p.ExpressionNode:
        """:returns: The heavy-particle translational temperature."""
        if self.num_temp == 1:
            return p.Variable("temperature")
        return p.Variable("temperature")[0]

    def make_pair_collision_integrals(
            self, species_index, partner_index) -> PairCollisionIntegrals:
        """:returns: The collision integrals between the species with
        indices *species_index* and *partner_index*, in the heavy-particle
        temperature.
        """
        raise NotImplementedError

    def make_internal_specific_heat_exprs(self) -> List[List[p.ExpressionNode]]:
        """:returns: The internal (non-translational) specific heats
        [J/(kg K)] that carry energy in each energy equation, one list of
        per-species expressions for each temperature.
        """
        raise NotImplementedError

    def make_mass_action_rate(self, reaction_index, hardcode_params=True):
        """
        :returns: mass action rate for *reaction_index* as a
        :class:`pymbolic.primitives.Expression`. The resulting
        symbolic rate is a product between a
        :class:`rate_coeff.RateCoefficient` and a
        :class:`pymbolic.primitives.Product` of reactant
        concentrations.
        """
        conc = p.Variable("concentrations")
        indices = self.reactants(reaction_index)
        stoich = self.stoichiometric_coefficients(reaction_index)
        rate_coeff, param_vals = self.make_rate_coefficient(
            reaction_index, hardcode_params
        )
        if isinstance(rate_coeff, RateCoefficient):
            if not hardcode_params:
                self.param_vals = np.vstack(
                    (self.param_vals, param_vals)
                ) if self.param_vals.size else param_vals

            return rate_coeff.expr * np.prod([
                conc[i] ** nu for i, nu in zip(indices, stoich)
            ])
        else:
            return 0

    def make_falloff_rates(self, hardcode_params=True):
        """Loop over pressure-dependent reactions to stage their
        limiting rate coefficients and blending functions by invoking
        :class:`BaseMechanism.make_falloff_reaction`.
        """
        assert not self.falloff_reactions.size
        for falloff_index, reaction_index in enumerate(
                self.falloff_reaction_indices()):
            self.falloff_reactions = np.append(
                self.falloff_reactions,
                self.make_falloff_reaction(
                    reaction_index, falloff_index, hardcode_params
                )
            )

    def make_rates(self, hardcode_params=True):
        """Loop over reactions to create their corresponding mass
        action rate expression by invoking
        :class:`BaseMechanism.make_mass_action_rate`.
        """
        # Staged first: a pressure-dependent reaction's coefficient
        # refers to its falloff slot, which must already be assigned.
        self.make_falloff_rates(hardcode_params)
        assert not self.rate_coeffs.size
        assert not self.mass_action_rates.size
        for irxn in range(self.num_reactions):
            self.rate_coeffs = np.append(
                self.rate_coeffs,
                self.make_rate_coefficient(irxn, hardcode_params)[0]
            )
            self.mass_action_rates = np.append(
                self.mass_action_rates,
                self.make_mass_action_rate(irxn)
            )

        assert not self.species_prod_rates.size
        for isp in range(self.num_species):
            self.species_prod_rates = np.append(
                self.species_prod_rates,
                self.make_species_production_rate(isp,)
            )

    def make_thermo(self,):
        # Make NASA thermo first
        assert not self.species_nasa_thermo_polynomials.size
        for isp in range(self.num_species):
            self.species_nasa_thermo_polynomials = np.append(
                self.species_nasa_thermo_polynomials,
                self.make_species_nasa_thermo(isp)
            )

        # Make equilibrium constnats
        assert not self.equil_constants.size
        for irxn in range(self.num_reactions):
            self.equil_constants = np.append(
                self.equil_constants,
                self.make_equilibrium_constant(irxn)
            )

        # Now check for vibrational nonequlibrium
        if self.has_nonequilibrium_energy_modes():
            for isp in range(self.num_species):
                self.species_vib_thermo_expressions = np.append(
                    self.species_vib_thermo_expressions,
                    self.make_species_vibrational_thermo(isp)
                )
            self.make_vt_transfer()
            self.make_nasa_polynomial_vibrational_thermo()
            self.cv_energy_transfer_expr = (
                self.make_cv_energy_transfer_expr()
            )

    def make_nasa_polynomial_vibrational_thermo(self):
        """Loop over species to build their translational-rotational and
        NASA-polynomial-based vibronic energy/specific-heat expressions by
        invoking :class:`BaseMechanism.make_translational_rotational_energy_expr`,
        :class:`BaseMechanism.make_nasa_polynomial_vibrational_energy_expr`, and
        :class:`BaseMechanism.make_nasa_polynomial_vibrational_specific_heat_expr`.
        """
        assert not self.translational_rotational_energy_exprs.size
        assert not self.nasa_polynomial_vibrational_energy_exprs.size
        assert not self.nasa_polynomial_vibrational_specific_heat_exprs.size
        for species_index in range(self.num_species):
            self.translational_rotational_energy_exprs = np.append(
                self.translational_rotational_energy_exprs,
                self.make_translational_rotational_energy_expr(species_index)
            )
            self.nasa_polynomial_vibrational_energy_exprs = np.append(
                self.nasa_polynomial_vibrational_energy_exprs,
                self.make_nasa_polynomial_vibrational_energy_expr(species_index)
            )
            self.nasa_polynomial_vibrational_specific_heat_exprs = np.append(
                self.nasa_polynomial_vibrational_specific_heat_exprs,
                self.make_nasa_polynomial_vibrational_specific_heat_expr(
                    species_index)
            )

    def make_transport(self):
        """Build the collision integrals of every species pair, then the
        mixture transport expressions, by invoking
        :class:`BaseMechanism.make_pair_collision_integrals` and
        :class:`BaseMechanism.make_internal_specific_heat_exprs`.

        With a :attr:`collision_integral_table`, the fits are tabulated
        at its nodes, and the mixture transport reads the collision
        integrals from the input array ``collision_integrals``, which
        generated code fills from the table. The table is refused if an
        entry's rounding error exceeds
        :attr:`collision_integral_entry_error_counts`.
        """
        assert self.mixture_transport is None
        species = range(self.num_species)
        self.pair_collision_integral_fits = {
            (i, j): self.make_pair_collision_integrals(i, j)
            for i in species for j in species if i <= j
        }
        internal_specific_heats = self.make_internal_specific_heat_exprs()

        def pair_matrix(upper):
            return [
                [upper[min(i, j), max(i, j)] for j in species]
                for i in species
            ]

        def mixture_transport(pair_collision_integrals):
            return MixtureTransport(
                # kg/kmol -> kg/mol, the unit the Chapman-Enskog factors use
                molar_masses=self.molecular_weights / 1e3,
                pair_collision_integrals=pair_collision_integrals,
                temperature=self.heavy_temperature,
                internal_specific_heats=internal_specific_heats,
            )

        inputs = pair_matrix(collision_integral_inputs(self.num_species))
        self.collision_integral_transport = mixture_transport(inputs)
        if self.collision_integral_table is None:
            self.pair_collision_integrals = pair_matrix(
                self.pair_collision_integral_fits)
            self.mixture_transport = mixture_transport(
                self.pair_collision_integrals)
        else:
            self.make_collision_integral_table()
            self.pair_collision_integrals = inputs
            self.mixture_transport = self.collision_integral_transport

    def make_collision_integral_table(self):
        """Tabulate the fits of :attr:`pair_collision_integral_fits` at the
        nodes of :attr:`collision_integral_table` into
        :attr:`collision_integral_values`, shape ``(num_nodes, 3,
        num_pairs)``, and their measured rounding errors into
        :attr:`collision_integral_entry_errors`. Raises
        :class:`ValueError` if a measured error exceeds its a priori
        bound.
        """
        if self.collision_integral_entry_error_counts is None:
            raise ValueError(
                "a collision-integral table needs the a priori rounding "
                "bound of the fit form for these pairs and this table "
                "(collision_integral_entry_error_counts): compute it with "
                "collision_integral_table.entry_error_counts and pass it, "
                'or pass "compute"'
            )
        table = self.collision_integral_table
        fits = self.pair_collision_integral_fits
        if isinstance(self.collision_integral_entry_error_counts, str):
            if self.collision_integral_entry_error_counts != "compute":
                raise ValueError(
                    "collision_integral_entry_error_counts must be counts "
                    'per kind or "compute", got '
                    f"{self.collision_integral_entry_error_counts!r}")
            self.collision_integral_entry_error_counts = tuple(
                entry_error_counts(table, fits, self.heavy_temperature))
        self.collision_integral_values = tabulate(
            table, fits, self.heavy_temperature)
        self.collision_integral_entry_errors = entry_errors(
            table, fits, self.heavy_temperature,
            self.collision_integral_values)
        check_entry_errors(self.collision_integral_entry_errors,
                           self.collision_integral_entry_error_counts)

    def make_vt_transfer(self):
        """Loop over VT-active molecules to build their pairwise
        relaxation-time expressions and Landau-Teller energy-transfer
        contributions by invoking
        :class:`BaseMechanism.make_vt_relaxation_time_exprs` and
        :class:`BaseMechanism.make_vt_energy_transfer_expr`.
        """
        assert not self.pressure_relaxation_time_exprs.size
        assert not self.vt_energy_transfer_exprs.size
        for vt_molecule_index in range(self.num_vt_molecules):
            self.pressure_relaxation_time_exprs = np.append(
                self.pressure_relaxation_time_exprs,
                self.make_vt_relaxation_time_exprs(vt_molecule_index)
            )
            self.vt_energy_transfer_exprs = np.append(
                self.vt_energy_transfer_exprs,
                self.make_vt_energy_transfer_expr(vt_molecule_index)
            )

    def _compose_species_production_rate_graph(self):
        """Fully substitute the staged placeholder arrays
        (``concentrations``, ``k_fwd``, ``log_k_eq``, ``r_net``) with the
        actual upstream expressions already stored on this mechanism --
        the same expressions codegen renders, just composed into one
        graph per species instead of staged, so the whole thing can be
        differentiated in one pass.

        :returns: A list of :class:`pymbolic.primitives.ExpressionNode`,
            one per species, in terms of ``density``, ``temperature``
            (bare, or indexed if :attr:`num_temp` > 1), and
            ``mass_fractions`` only.
        """
        from pymbolic import substitute

        conc = p.Variable("concentrations")
        k_fwd = p.Variable("k_fwd")
        log_k_eq = p.Variable("log_k_eq")
        gibbs_rt = p.Variable("gibbs_rt")
        r_net = p.Variable("r_net")
        density = p.Variable("density")
        mass_fractions = p.Variable("mass_fractions")

        conc_subst = {
            conc[k]: density * mass_fractions[k] / self.molecular_weights[k]
            for k in range(self.num_species)
        }
        # equil_constants[j] is itself staged one level deeper, in terms
        # of per-species Gibbs energy placeholders (see
        # chem_expr/thermo.py:equilibrium_constant_expr) -- substitute
        # those with the actual NASA-polynomial Gibbs expressions before
        # folding equil_constants into rate_subst below.
        gibbs_subst = {
            gibbs_rt[i]: self.species_nasa_thermo_polynomials[i].gibbs_poly.expr
            for i in range(self.num_species)
        }
        # Pressure-dependent coefficients are themselves staged, so
        # they must be fully resolved before standing in for k_fwd --
        # substitute() is a single pass and would otherwise leave the
        # falloff placeholders dangling in the differentiated graph.
        falloff_subst = self._falloff_substitution_map()
        rate_subst = {
            k_fwd[j]: substitute(self.rate_coeffs[j].expr, falloff_subst)
            for j in range(self.num_reactions)
        }
        rate_subst.update({
            log_k_eq[j]: substitute(self.equil_constants[j], gibbs_subst)
            for j in range(self.num_reactions)
        })
        # Generated kinetics reads floored temperatures. Every temperature
        # in a rate of progress is a kinetic one, so with a floor they all
        # become ``rate_temperature``, which the Jacobian differentiates
        # once and chains to ``temperature``.
        r_net_subst = {
            r_net[j]: self.at_rate_temperature(substitute(
                substitute(self.mass_action_rates[j], rate_subst),
                conc_subst
            ))
            for j in range(self.num_reactions)
        }

        return [
            substitute(self.species_prod_rates[i], r_net_subst)
            for i in range(self.num_species)
        ]

    def _falloff_substitution_map(self):
        """Resolve the staged falloff placeholders into expressions in
        terms of ``temperature`` and ``concentrations`` alone.

        The levels below are ordered by dependency and resolved
        bottom-up, each against everything already in the map: pymbolic
        substitution is a single pass, so a placeholder introduced by a
        replacement is never itself replaced. Reordering this list
        silently leaves placeholders behind rather than raising.

        :returns: A substitution map, empty for mechanisms with no
            pressure-dependent reactions.
        """
        from pymbolic import substitute
        from pyrometheus.bandit.chem_expr.kinetics import (
            k_high, k_low, reduced_pressure, falloff_center,
            falloff_factor, falloff_function, falloff_rate_coefficients
        )

        staged_levels = [
            (k_high, "high_rate_expr"),
            (k_low, "low_rate_expr"),
            (falloff_center, "falloff_center"),
            (reduced_pressure, "reduced_pressure"),
            (falloff_factor, "falloff_factor"),
            (falloff_function, "falloff_function"),
            (falloff_rate_coefficients, "rate_coefficient"),
        ]
        falloff_subst = {}
        for placeholder, level in staged_levels:
            for falloff in self.falloff_reactions:
                falloff_subst[placeholder[falloff.falloff_index]] = substitute(
                    getattr(falloff, level), falloff_subst
                )
        return falloff_subst

    def _species_production_rate_jacobian_wrt_vars(self):
        """:returns: The ordered list of state-variable leaves the
        species-production-rate Jacobian is differentiated against:
        density, then each temperature, then each mass fraction. This
        ordering is the column order of
        :attr:`species_production_rate_jacobian_exprs` and of
        ``get_net_production_rates_jacobian`` in generated code.
        """
        density = p.Variable("density")
        mass_fractions = p.Variable("mass_fractions")
        if self.num_temp == 1:
            temperature_vars = [p.Variable("temperature")]
        else:
            temperature_vars = [
                p.Variable("temperature")[t] for t in range(self.num_temp)
            ]
        return (
            [density] + temperature_vars
            + [mass_fractions[k] for k in range(self.num_species)]
        )

    def make_species_production_rate_jacobian(self):
        """Compose the full species-production-rate graph and
        differentiate it symbolically, w.r.t. density, each
        temperature, and each mass fraction. Populates
        :attr:`species_production_rate_jacobian_exprs` with shape
        ``(num_species, 1 + num_temp + num_species)``.

        This is opt-in: unlike :meth:`make_rates`/:meth:`make_thermo`,
        it is not called automatically, because composing collapses the
        staged/shared intermediate arrays the rest of this class keeps
        separate, and symbolic differentiation cost grows with mechanism
        size -- callers (or code generators, via
        ``CodeGenerationOptions.compute_jacobian``) ask for this
        explicitly.
        """
        if self.num_species > self._jac_warning_threshold:
            import warnings
            warnings.warn(
                f"Composing and differentiating the analytic "
                f"species-production-rate Jacobian for "
                f"{self.num_species} species may be slow -- symbolic "
                f"differentiation cost grows with mechanism size.",
                stacklevel=2,
            )

        from pyrometheus.bandit.chem_expr.jacobian import jacobian_row

        composed = self._compose_species_production_rate_graph()
        wrt_vars = [
            self.at_rate_temperature(var)
            for var in self._species_production_rate_jacobian_wrt_vars()
        ]
        rows = [jacobian_row(w_dot_i, wrt_vars) for w_dot_i in composed]
        if self.rate_temperature_floor is not None:
            rows = [self._chain_rate_temperature(row) for row in rows]
        self.species_production_rate_jacobian_exprs = np.array(
            rows, dtype=object,
        )

    def _chain_rate_temperature(self, row):
        """:returns: *row*, differentiated with respect to
        ``rate_temperature``, turned into derivatives with respect to
        ``temperature``: each floored temperature has slope 1 above the
        floor and 0 below it.
        """
        floor = float(self.rate_temperature_floor)
        chained = list(row)
        for k, temperature in enumerate(self._temperature_components()):
            column = 1 + k
            entry = chained[column]
            if not (isinstance(entry, (int, float)) and entry == 0):
                chained[column] = p.If(
                    p.Comparison(temperature, "<", floor), 0, entry
                )
        return chained

    def make_pyro(self, pyro_np=np):
        """
        Generate the computational engine using Pyrometheus.
        """
        from minipyro.codegen.python import get_thermochem_class
        pyro_class, self.pyro_code = get_thermochem_class(
            self,
            self.hardcode_params
        )
        self.pyro_engine = pyro_class(pyro_np)
        self.pyro_generated = True

    def compile_pyro(self, pyro_name, wg_size, *args):
        assert self.pyro_generated
        self.pyro_graph = getattr(self.pyro_engine, pyro_name)(*args)
        self.pyro_graph.compile(pyro_name, wg_size)
        self.pyro_compiled = True

    def compute(self, pyro_name, *args):
        assert self.pyro_compiled
        return self.pyro_graph.evaluate(*args)

    def print_pyro_code(self):
        print(20*"==" + "Pyro Code" + 20*"==")
        print(self.pyro_code)
        print(40*"==")

    def print_dev_code(self):
        print(20*"==" + "CUDA Code" + 20*"==")
        print(self.pyro_graph.cuda_code)
        print(40*"==")
