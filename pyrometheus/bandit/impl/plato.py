import numpy as np
import pymbolic.primitives as p
from typing import Dict, List, Union, Tuple
from pymbolic.primitives import Variable
from pyrometheus.bandit.general_thermochem import BaseNamespace, BaseMechanism
from pyrometheus.bandit.chem_expr.kinetics import (
    RateCoefficient,
    make_arrhenius,
    reaction_progress_rate_expr,
    species_production_rate_expr,
    pairwise_relaxation_time_expr,
    vt_mean_relaxation_rate_expr,
    vt_energy_transfer_expr,
    conc, k_fwd, log_k_eq, exp,
)
from pyrometheus.bandit.chem_expr.transport import (
    LaricchiutaParameters,
    PairCollisionIntegrals,
    collision_integral_pairs,
)
from pyrometheus.bandit.collision_integral_table import (
    CollisionIntegralTable,
    laricchiuta_count_mixture,
    laricchiuta_count_parameters,
    laricchiuta_count_table,
    laricchiuta_entry_error_counts,
    laricchiuta_parameter_fingerprint,
)
from pyrometheus.bandit.chem_expr.thermo import (
    PolynomialParameters,
    SpeciesNASAThermo,
    SpeciesVibrationalThermo,
    make_species_nasa_thermo,
    make_species_vibrational_thermo,
    equilibrium_constant_expr,
    translational_rotational_energy_expr,
    nasa_polynomial_vibrational_energy_expr,
    nasa_polynomial_vibrational_specific_heat_expr,
)

# Standard thermodynamic reference temperature [K], matching the convention
# NASA9 polynomials are fit against (h(T_ref) equals the standard enthalpy
# of formation).
standard_reference_temperature = 298.15

# Plato's TMIN_RATE_DEF (utils_constants.F90) [K].
default_rate_temperature_floor = 350.0


def mixture_rate_temperature_floor(plato_db_path, mixture):
    """:returns: The ``TMIN_RATE`` that the mixture file of *mixture* in
    Plato's database sets, or Plato's default when it sets none or the
    database is not at hand (a recording of Plato needs none). Read as
    Plato's parser does (utils_file_parse.F90): ``KEY = value`` lines,
    ``#`` starting a comment, Fortran ``d`` exponents.
    """
    import os
    import pathlib
    if plato_db_path is None:
        plato_db_path = os.environ.get("PLATO_DB")
    if plato_db_path is None:
        return default_rate_temperature_floor
    path = pathlib.Path(plato_db_path) / "mixture" / mixture
    if not path.is_file():
        return default_rate_temperature_floor
    for line in path.read_text().splitlines():
        key, equals, value = line.split("#", 1)[0].partition("=")
        if equals and key.strip() == "TMIN_RATE":
            return float(value.strip().lower().replace("d", "e"))
    return default_rate_temperature_floor


# {{{ Map reaction type from human-readable to plato naming convention

_reaction_dict = {
    "heavy_particle_dissociation": "dh_cat_mt",
    "exchange": "exc",
    "electron_impact_dissociation": "de",
    "electron_impact_ionization": "ie",
    "associative_ionization": "ai",
}

# }}}


# {{{ Temperature substitutions. Convention taken from plato::kinetics_rate.F90

_temp_map = {
    "translational": Variable("temperature"),
    "geometric_ttv": Variable("sqrt")(
        Variable("temperature")[0]
        * Variable("temperature")[1]
    )
}


_rxn_type_temp = {
    "dh_cat_mt": "geometric_ttv",
    "exc": "translational",
    "de": "electron",
    "ie": "electron",
    "ai": "translational",
}

# }}}


class Plato(BaseNamespace):

    one_atm = 101325.0
    ref_pressure = 1.0e5
    avogadro = 6.02214076e23
    boltzmann = 1.380649e-23
    # Plato defines R = k_B N_A (utils_constants.F90); in J/(kmol K).
    gas_constant = 1e3 * boltzmann * avogadro

    def __init__(self, mixture, reaction_set, transfer, plato_db_path):
        from plato import Thermochemistry
        self.thermochem = Thermochemistry(
            solver="thermo",
            mixture=mixture,
            reaction=reaction_set,
            transfer=transfer,
            db_path=plato_db_path,
            quiet=True
        )

    def __getattr__(self, name, *args):
        if args:
            return getattr(self.thermochem, name)(*args)
        else:
            return getattr(self.thermochem, name)

    def finalize(self):
        self.thermochem.finalize()

    @property
    def nonequil_thermo(self):
        return self.thermochem.vt_active


class PlatoMechanism(BaseMechanism):
    """
    .. attribute:: clamp_thermo_to_fit_range

        Whether the NASA functions hold Cp at the nearest fit bound outside
        the fit range and continue h and s from it, as Plato does since
        its clamp-and-extrapolate change (``clamp_to_range``,
        nasa_thermo_utils.F90). Plato's Python interface does not report
        it, so it is set here.

    .. attribute:: rate_temperature_floor

        Plato's ``Tmin_rate``: get_source raises every temperature to it
        before it evaluates rates, equilibrium constants, the pressure and
        the energy transfer terms (kinetics_source.F90, get_source_mt_sts).
        A mixture file may set it with ``TMIN_RATE``
        (thermo_initialize.F90). Plato's Python interface cannot report
        it, so unless it is passed it is read from the mixture file in the
        database, and is otherwise Plato's ``TMIN_RATE_DEF``
        (utils_constants.F90).

    .. attribute:: collision_integral_table

        A :class:`.CollisionIntegralTable` whose nodes hold the collision
        integrals that generated transport looks up and interpolates
        linearly, as Plato's ``coll_int`` (transport_coll_int_neut.F90), or
        *None* to evaluate the fits at the actual temperature. Passing
        *True* takes the range and step Plato reports
        (``collision_integral_table_range``), so that the transport matches
        Plato's to round-off at every temperature. A mechanism without
        generated transport refuses a table.

    .. attribute:: collision_integral_entry_error_counts

        The a priori rounding bound of the table entries per kind (Q11,
        Q22, B*) in units of the unit roundoff. By default it is
        :data:`.laricchiuta_entry_error_counts` for the mixture and table on
        which it was counted, and a table is refused for any other mixture
        or table unless the counts are passed, or ``"compute"`` is passed to
        count them when the table is built.
    """

    def __init__(self,
                 mixture,
                 reaction_set,
                 transfer,
                 plato_db_path,
                 pyro_np=np,
                 hardcode_params=True,
                 clamp_thermo_to_fit_range=True,
                 rate_temperature_floor=None,
                 collision_integral_table=None,
                 collision_integral_entry_error_counts=None):
        self.hardcode_params = hardcode_params
        self.clamp_thermo_to_fit_range = clamp_thermo_to_fit_range
        if rate_temperature_floor is None:
            rate_temperature_floor = mixture_rate_temperature_floor(
                plato_db_path, mixture)
        self.rate_temperature_floor = rate_temperature_floor
        self.namespace = Plato(mixture, reaction_set, transfer, plato_db_path)
        self.nonequil_thermo = self.namespace.nonequil_thermo
        self._build_reaction_list()
        self.make_rates(hardcode_params)
        self.make_thermo()
        try:
            if self.has_transport():
                self.mole_fraction_tolerance = self.namespace.__getattr__(
                    "mole_fraction_tolerance"
                )()
                self._set_collision_integral_table(
                    mixture, collision_integral_table,
                    collision_integral_entry_error_counts)
                self.make_transport()
            elif collision_integral_table:
                raise ValueError(
                    "a collision-integral table needs generated transport, "
                    f"which {mixture} with {transfer} does not have")
        except ValueError:
            # A refused table must not leave Plato's one live instance per
            # process open.
            self.finalize()
            raise

    def _set_collision_integral_table(self, mixture, table, counts):
        if table is True:
            table = CollisionIntegralTable(
                *self.namespace.__getattr__("collision_integral_table_range")()
            )
        self.collision_integral_table = table or None
        # The fixed counts hold for the mixture, the pair parameters and
        # the table they were counted on.
        if (counts is None and mixture == laricchiuta_count_mixture
                and table == laricchiuta_count_table
                and laricchiuta_parameter_fingerprint(
                    self._laricchiuta_parameters(i, j)
                    for i, j in collision_integral_pairs(self.num_species))
                == laricchiuta_count_parameters):
            counts = laricchiuta_entry_error_counts
        self.collision_integral_entry_error_counts = counts

    def finalize(self):
        self.namespace.finalize()

    # {{{ Assemble reactions data
    def _num_reactions_by_type(self,
                               rxn_type: str):
        rxn_label = _reaction_dict[rxn_type]
        method_name = f"n_reactions_{rxn_label}"
        return self.namespace.__getattr__(method_name)

    def _reaction_getter_by_type(self,
                                 rxn_access: str,
                                 rxn_type: str,
                                 rxn_index: int):
        rxn_label = _reaction_dict[rxn_type]
        method_name = f"get_{rxn_label}_{rxn_access}"
        return self.namespace.__getattr__(method_name, rxn_index)

    def _build_reaction_list(self):
        self._reactions = []

        num_rxn = self._num_reactions_by_type(
            rxn_type="heavy_particle_dissociation",
        )
        for r in range(1, num_rxn + 1):
            i, j, k = self._reaction_getter_by_type(
                rxn_access="species",
                rxn_type="heavy_particle_dissociation",
                rxn_index=r
            )
            a, b, c = self._reaction_getter_by_type(
                rxn_access="arrhenius",
                rxn_type="heavy_particle_dissociation",
                rxn_index=r
            )
            num_p = self._reaction_getter_by_type(
                rxn_access="partners",
                rxn_type="heavy_particle_dissociation",
                rxn_index=r
            )
            partners = [p - 1 for p in num_p]
            self._reactions.append({
                "type": "dh_cat_mt",
                "plato_index": r,
                "reactant_species": [i - 1],
                "product_species": [j - 1, k - 1],
                "partners": partners,
                "arrhenius": (a, b, c),
                "reversible": True,
                "temperature": _rxn_type_temp["dh_cat_mt"],
            })

        num_rxn = self._num_reactions_by_type(
            rxn_type="exchange",
        )
        for r in range(1, num_rxn + 1):
            i, j, k, ell = self._reaction_getter_by_type(
                rxn_access="species",
                rxn_type="exchange",
                rxn_index=r
            )
            a, b, c = self._reaction_getter_by_type(
                rxn_access="arrhenius",
                rxn_type="exchange",
                rxn_index=r
            )
            self._reactions.append({
                "type": "exc",
                "plato_index": r,
                "reactant_species": [i - 1, j - 1],
                "product_species": [k - 1, ell - 1],
                "partners": [],
                "arrhenius": (a, b, c),
                "reversible": True,
                "temperature": _rxn_type_temp["exc"],
            })

        num_rxn = self._num_reactions_by_type(
            rxn_type="electron_impact_dissociation"
        )
        for r in range(1, num_rxn + 1):
            i, j, k = self._reaction_getter_by_type(
                rxn_access="species",
                rxn_type="electron_impact_dissociation",
                rxn_index=r
            )
            a, b, c = self._reaction_getter_by_type(
                rxn_access="arrhenius",
                rxn_type="electron_impact_dissociation",
                rxn_index=r,
            )
            self._reactions.append({
                "type": "de",
                "plato_index": r,
                "reactant_species": [i - 1],
                "product_species": [j - 1, k - 1],
                "partners": [],
                "arrhenius": (a, b, c),
                "reversible": True,
                "temperature": _rxn_type_temp["de"],
            })

        num_rxn = self._num_reactions_by_type(
            rxn_type="electron_impact_ionization"
        )
        for r in range(1, num_rxn + 1):
            i, j = self._reaction_getter_by_type(
                rxn_access="species",
                rxn_type="electron_impact_ionization",
                rxn_index=r
            )
            a, b, c = self._reaction_getter_by_type(
                rxn_access="arrhenius",
                rxn_type="electron_impact_ionization",
                rxn_index=r
            )
            self._reactions.append({
                "type": "ie",
                "plato_index": r,
                "reactant_species": [i - 1],
                "product_species": [j - 1],
                "partners": [],
                "arrhenius": (a, b, c),
                "reversible": True,
                "temperature": _rxn_type_temp["ie"],
            })

        num_rxn = self._num_reactions_by_type(
            rxn_type="associative_ionization",
        )
        for r in range(1, num_rxn + 1):
            i, j, k = self._reaction_getter_by_type(
                rxn_access="species",
                rxn_type="associative_ionization",
                rxn_index=r
            )
            a, b, c = self._reaction_getter_by_type(
                rxn_access="arrhenius",
                rxn_type="associative_ionization",
                rxn_index=r
            )
            self._reactions.append({
                "type": "ai",
                "plato_index": r,
                "reactant_species": [i - 1, j - 1],
                "product_species": [k - 1],
                "partners": [],
                "arrhenius": (a, b, c),
                "reversible": True,
                "temperature": _rxn_type_temp["ai"],
            })

    # }}}

    # {{{ Abstract interface

    @property
    def num_temp(self):
        """Return number of temperatures."""
        return self.namespace.n_temp

    @property
    def num_species(self):
        """Return number of species."""
        return self.namespace.n_species

    @property
    def num_reactions(self):
        """Return number of reactions."""
        return len(self._reactions)

    @property
    def num_vt_molecules(self):
        """Return number of VT-active molecules."""
        return self.namespace.n_vt_molecules

    @property
    def molecular_weights(self):
        """Return species molecular weights in kg/kmol."""
        return np.array([1e3 * m for m in self.namespace.molar_masses])

    @property
    def translational_rotational_specific_heat_cv(self):
        """Return per-species translational-rotational Cv [J/(kg K)]:
        equipartition theorem, 3/2 R for atoms (0 rotational degrees of
        freedom) or 5/2 R for linear molecules (2 rotational degrees of
        freedom, inferred from whether the species has vibrational modes).
        """
        specific_gas_constant = (
            self.namespace.gas_constant
            / self.molecular_weights
        )
        rotational_degrees_of_freedom = np.array([
            2 if len(self.species_vibrational_temperature(species_index))
            else 0
            for species_index in range(self.num_species)
        ])
        return (
            0.5
            * (3 + rotational_degrees_of_freedom)
            * specific_gas_constant
        )

    @property
    def translational_rotational_specific_heat_cp(self):
        """Return per-species translational-rotational Cp [J/(kg K)]."""
        specific_gas_constant = (
            self.namespace.gas_constant
            / self.molecular_weights
        )
        return (
            self.translational_rotational_specific_heat_cv
            + specific_gas_constant
        )

    @property
    def standard_enthalpy_of_formation(self):
        """Return per-species standard enthalpy of formation [J/kg] at the
        standard reference temperature.
        """
        specific_gas_constant = (
            self.namespace.gas_constant
            / self.molecular_weights
        )
        return (
            self.standard_energy_of_formation
            + specific_gas_constant * standard_reference_temperature
        )

    @property
    def standard_energy_of_formation(self):
        """Return per-species standard energy of formation [J/kg] at the
        standard reference temperature.
        """
        # Plato's tabulated value, not the NASA9 fit at 298.15 K: the two
        # differ by up to ~200 J/kg, and Plato splits energy with the former.
        return np.array(self.namespace.__getattr__("formation_energies"))

    @property
    def species_names(self):
        """Return species names."""
        return self.namespace.species_names

    @property
    def reactions(self):
        """Return all reactions in the mechanism as a `typing:List`."""
        return self._reactions

    def species_vibrational_temperature(self, species_index) -> np.ndarray:
        # theta_vib expects a 1-based component index but species_index is
        # zero-based
        return self.namespace.__getattr__("theta_vib", species_index + 1)

    def _nasa_polynomial_interval_bounds(self, species_index):
        """Return NASA poly interval temperature bounds."""
        return self.namespace.__getattr__("nasa_temp_bounds", species_index)

    def _nasa_polynomial_coefficients(self, species_index):
        """Return NASA poly coefficients."""
        return self.namespace.__getattr__("nasa_cp_coeffs", species_index)

    def _nasa_polynomial_offsets(self, species_index, interval_index):
        """Return NASA poly offsets for enthalpy and entropy."""
        return self.namespace.__getattr__(
            "nasa_b_consts", species_index, interval_index
        )

    def nasa_polynomial_parameterization(self, species_index):
        t_bounds = self._nasa_polynomial_interval_bounds(species_index)
        cp_coeffs = self._nasa_polynomial_coefficients(species_index)
        num_intervals = len(cp_coeffs)
        _coeffs_list = []
        for interval in range(num_intervals):
            b1, b2 = self._nasa_polynomial_offsets(species_index, interval + 1)
            _coeffs_list.append(
                np.append(cp_coeffs[interval], [b1, b2])
            )
        coeffs = np.column_stack(_coeffs_list)
        num_coeff, num_intervals = coeffs.shape
        return t_bounds, coeffs

    def species_thermo_params(self, species_index) -> PolynomialParameters:
        t_bounds, coeffs = self.nasa_polynomial_parameterization(
            species_index + 1
        )
        num_coeff, num_intervals = coeffs.shape
        # Plato's interval search (nasa_thermo_utils.F90) assigns T equal
        # to a break to the upper interval.
        return PolynomialParameters(
            num_intervals=num_intervals,
            num_coeff=num_coeff,
            t_bounds=t_bounds,
            coeffs=coeffs,
            break_comparison=">=",
            clamp_to_range=self.clamp_thermo_to_fit_range,
        )

    def reaction(self, reaction_index: int) -> Dict:
        return self._reactions[reaction_index]

    def is_reversible(self, reaction_index: int) -> bool:
        return self._reactions[reaction_index]["reversible"]

    def species_name(self, species_index: int) -> str:
        return self.species_names[species_index]

    def species_index(self, species_name: str) -> int:
        return self.species_names.index(species_name)

    def reactants(self, reaction_index: int) -> List[int]:
        return self.reaction(reaction_index)["reactant_species"]

    def products(self, reaction_index: int) -> List[int]:
        return self.reaction(reaction_index)["product_species"]

    def stoichiometric_coefficients(
            self, reaction_index: int) -> Tuple[List[int], List[int]]:
        rxn = self.reaction(reaction_index)
        return (
            [1] * len(rxn["reactant_species"]),
            [1] * len(rxn["product_species"]),
        )

    def participation_set(
            self, species_id: Union[int, str]) -> Tuple[List[int], List[int]]:
        if isinstance(species_id, str):
            sp_idx = self.species_index(species_id)
        else:
            sp_idx = species_id

        fwd_set = [r for r, rxn in enumerate(self.reactions)
                   if sp_idx in rxn["reactant_species"]]
        rev_set = [r for r, rxn in enumerate(self.reactions)
                   if sp_idx in rxn["product_species"]]
        return fwd_set, rev_set

    def production_balance(
            self, species_index: int
    ) -> Tuple[Tuple[List[int], List[int]], Tuple[List[int], List[int]]]:
        fwd_set, rev_set = self.participation_set(species_index)
        # Count actual occurrences: homoatomic dissociation (e.g. N2->N+N)
        # gives stoich 2
        stoich_fwd = [
            self._reactions[r]["reactant_species"].count(species_index)
            for r in fwd_set
        ]
        stoich_rev = [
            self._reactions[r]["product_species"].count(species_index)
            for r in rev_set
        ]
        return (fwd_set, rev_set), (stoich_fwd, stoich_rev)

    # }}}

    # {{{ Make methods

    @property
    def electron_temperature(self):
        """:returns: The last temperature, which Plato's transfer models
            assign to the electrons. Indexed from the front so that
            array-indexed backends can render it.
        """
        return Variable("temperature")[self.num_temp - 1]

    def make_rate_coefficient(self,
                              reaction_index,
                              hardcode_params,
                              temperature=None) -> RateCoefficient:
        """:returns: the forward Arrhenius coefficient and its parameters,
            evaluated at the reaction type's controlling temperature
            unless *temperature* overrides it.
        """
        a, b, c = self.reaction(reaction_index)["arrhenius"]
        temp_type = self.reaction(reaction_index)["temperature"]

        if temperature is not None:
            temp_var = temperature
        elif self.num_temp == 1:
            temp_var = Variable("temperature")
        elif temp_type == "translational":
            temp_var = _temp_map[temp_type][0]
        elif temp_type == "electron":
            temp_var = self.electron_temperature
        else:
            temp_var = _temp_map[temp_type]

        _mol_to_kmol = 1e3
        if hardcode_params:
            params = {
                "a": np.log(a * self.namespace.avogadro * _mol_to_kmol),
                "b": b,
                "t_a": c
            }
            k_fwd = make_arrhenius(
                reaction_index=reaction_index,
                params=params,
                temperature=temp_var
            )
        else:
            params = np.array([np.log(a), b, c])
            k_fwd = make_arrhenius(
                reaction_index=reaction_index,
                temperature=temp_var
            )

        return k_fwd, params

    def make_mass_action_rate(self, reaction_index):
        rxn = self.reaction(reaction_index)
        rxn_type = rxn["type"]
        reac = rxn["reactant_species"]
        prod = rxn["product_species"]
        stoich_reac, stoich_prod = self.stoichiometric_coefficients(
            reaction_index
        )

        if rxn_type == "dh_cat_mt":
            # Third-body: sum over collision-partner concentrations
            m_sum = sum(conc[m] for m in rxn["partners"])
            r_fwd = k_fwd[reaction_index] * conc[reac[0]]
            r_rev = (
                exp(log_k_eq[reaction_index])
                * self._backward_dissociation_base_rate(reaction_index)
                * conc[prod[0]] * conc[prod[1]]
            )
            return m_sum * (r_fwd - r_rev)
        else:
            return reaction_progress_rate_expr(
                reaction_index,
                rxn["reversible"],
                (reac, prod),
                (stoich_reac, stoich_prod),
            )

    def _backward_dissociation_base_rate(self, reaction_index):
        """:returns: the rate coefficient that the equilibrium constant
            divides to give the recombination rate.
        """
        if self.num_temp == 1:
            return k_fwd[reaction_index]
        # Park's model drives only dissociation by sqrt(Th Tv);
        # recombination stays at Th (kinetics_rate.F90, Dh_cat_mt).
        k_translational, _ = self.make_rate_coefficient(
            reaction_index, self.hardcode_params,
            temperature=_temp_map["translational"][0]
        )
        return k_translational.expr

    def make_species_production_rate(self, species_index):
        part_sets, stoich_coeffs = self.production_balance(species_index)
        return species_production_rate_expr(
            species_index,
            part_sets[0],
            part_sets[1],
            stoich_coeffs[0],
            stoich_coeffs[1],
        )

    def species_translational_temperature(self, species_index: int):
        """:returns: The electron temperature for the electron, the
        heavy-particle temperature for every other species.
        """
        if (self.num_temp > 1
                and self.species_names[species_index] == "em"):
            return self.electron_temperature
        return super().species_translational_temperature(species_index)

    def make_species_nasa_thermo(self, species_index) -> SpeciesNASAThermo:
        sp_name = self.species_names[species_index]
        poly_params = self.species_thermo_params(species_index)
        t_var = (
            Variable("temperature") if self.num_temp == 1 else
            (
                self.electron_temperature if sp_name == "em" else
                Variable("temperature")[0]
            )
        )
        return make_species_nasa_thermo(
            poly_params,
            t_var
        )

    def make_species_vibrational_thermo(
            self, species_index
    ) -> SpeciesVibrationalThermo:
        vib_temp = self.species_vibrational_temperature(species_index)
        return make_species_vibrational_thermo(
            (self.namespace.gas_constant
             / self.molecular_weights[species_index]),
            vib_temp
        )

    def make_vt_relaxation_time_exprs(self, vt_molecule_index):
        heavy_temperature = Variable("temperature")[0]
        millikan_white_a = self.namespace.vt_mw_a()[vt_molecule_index, :]
        millikan_white_b = self.namespace.vt_mw_b()[vt_molecule_index, :]
        park_cross_section = self.namespace.vt_park_sigma()[vt_molecule_index]
        reduced_molar_mass_sqrt = (
            self.namespace.vt_sqrmu()[vt_molecule_index, :]
        )
        return [
            pairwise_relaxation_time_expr(
                millikan_white_a[heavy_partner_index],
                millikan_white_b[heavy_partner_index],
                park_cross_section,
                reduced_molar_mass_sqrt[heavy_partner_index],
                self.namespace.one_atm,
                heavy_temperature,
            )
            for heavy_partner_index in range(self.namespace.n_heavy)
        ]

    def make_vt_energy_transfer_expr(self,
                                     vt_molecule_index) -> p.ExpressionNode:
        from pymbolic import substitute
        mass_fractions = Variable("mass_fractions")
        heavy_species_indices = [
            self.namespace.n_e + heavy_partner_index
            for heavy_partner_index in range(self.namespace.n_heavy)
        ]
        heavy_partner_mole_ratios = [
            mass_fractions[heavy_species_index]
            / self.molecular_weights[heavy_species_index]
            for heavy_species_index in heavy_species_indices
        ]
        mean_relaxation_rate = vt_mean_relaxation_rate_expr(
            Variable("pressure"),
            heavy_partner_mole_ratios,
            self.make_vt_relaxation_time_exprs(vt_molecule_index)
        )

        species_index = (
            int(self.namespace.vt_molecule_ids()[vt_molecule_index])
            - 1
        )
        vibrational_thermo = self.species_vib_thermo_expressions[species_index]
        vibrational_energy_at_vib_temperature = vibrational_thermo.energy_expr
        vibrational_energy_at_heavy_temperature = substitute(
            vibrational_thermo.energy_expr,
            {Variable("temperature")[1]: Variable("temperature")[0]}
        )

        return vt_energy_transfer_expr(
            Variable("density"),
            mass_fractions[species_index],
            vibrational_energy_at_heavy_temperature,
            vibrational_energy_at_vib_temperature,
            mean_relaxation_rate,
        )

    def has_charged_species(self) -> bool:
        """:returns: Whether the mixture holds electrons or ions, which
        Plato names ``em`` and with a trailing ``p``.
        """
        return any(
            name == "em" or name.endswith("p") for name in self.species_names
        )

    def make_cv_energy_transfer_expr(self):
        """:returns: Plato's CV term in its NASA build, sum over heavy
        species of omega_s e_vib,s(Tv), with omega_s the mass production
        rate and e_vib,s the NASA vibronic energy at the rate temperature
        (add_Omega_CVE, nasa_thermo_utils_source.F90, called from
        transfer_cv.F90 and kinetics_source.F90). Plato's build without
        NASA polynomials sums over molecules only, with harmonic-oscillator
        energies (transfer_cv.F90), which this adapter does not generate:
        it reads NASA polynomials in every build.

        Not generated for mixtures with charged species: the term carries
        the production rates, and bandit's ionized kinetics is not yet
        Plato's (electron-impact reactions lose the electron).
        """
        # TODO: generate it for ionized mixtures once their kinetics
        # matches Plato.
        if not self.namespace.cv_active or self.has_charged_species():
            return None
        net_production_rates = Variable("net_production_rates")
        vibronic_energies = Variable("vibronic_energies")
        return sum(
            self.molecular_weights[species_index]
            * net_production_rates[species_index]
            * vibronic_energies[species_index]
            for species_index in range(
                self.namespace.n_e, self.num_species)
        )

    def make_translational_rotational_energy_expr(
            self,
            species_index) -> p.ExpressionNode:
        heavy_temperature = Variable("temperature")[0]
        return translational_rotational_energy_expr(
            self.translational_rotational_specific_heat_cv[species_index],
            standard_reference_temperature,
            self.standard_energy_of_formation[species_index],
            heavy_temperature,
        )

    def make_nasa_polynomial_vibrational_energy_expr(
            self,
            species_index) -> p.ExpressionNode:
        from pymbolic import substitute
        vibrational_temperature = Variable("temperature")[1]
        specific_gas_constant = (
            self.namespace.gas_constant / self.molecular_weights[species_index]
        )
        nasa_poly = self.species_nasa_thermo_polynomials
        enthalpy_rt_at_vibrational_temperature = substitute(
            nasa_poly[species_index].enthalpy_poly.expr,
            {Variable("temperature")[0]: vibrational_temperature}
        )
        return nasa_polynomial_vibrational_energy_expr(
            enthalpy_rt_at_vibrational_temperature,
            specific_gas_constant,
            self.translational_rotational_specific_heat_cp[species_index],
            standard_reference_temperature,
            self.standard_enthalpy_of_formation[species_index],
            vibrational_temperature,
        )

    def make_nasa_polynomial_vibrational_specific_heat_expr(
            self,
            species_index) -> p.ExpressionNode:
        from pymbolic import substitute
        vibrational_temperature = Variable("temperature")[1]
        specific_gas_constant = (
            self.namespace.gas_constant / self.molecular_weights[species_index]
        )
        cp_r_at_vibrational_temperature = substitute(
            self.species_nasa_thermo_polynomials[species_index].cp_poly.expr,
            {Variable("temperature")[0]: vibrational_temperature}
        )
        return nasa_polynomial_vibrational_specific_heat_expr(
            cp_r_at_vibrational_temperature,
            specific_gas_constant,
            self.translational_rotational_specific_heat_cp[species_index],
        )

    def has_transport(self) -> bool:
        """:returns: Whether every species pair uses a collision-integral
        fit bandit can generate, and Plato can evaluate transport for the
        number of temperatures (its NASA-9 heat capacities take at most
        two).
        """
        if self.num_temp > 2:
            return False
        return all(
            self.namespace.__getattr__(
                "collision_integral_fit", species_index + 1, partner_index + 1
            ) == "laricchiuta"
            for species_index in range(self.num_species)
            for partner_index in range(species_index, self.num_species)
        )

    def _laricchiuta_parameters(self, species_index, partner_index):
        """:returns: Plato's ``(well_depth, sigma_squared, coefficients)``
        of the pair."""
        return self.namespace.__getattr__(
            "laricchiuta_parameters", species_index + 1, partner_index + 1
        )

    def make_pair_collision_integrals(
            self, species_index, partner_index) -> PairCollisionIntegrals:
        well_depth, sigma_squared, coefficients = (
            self._laricchiuta_parameters(species_index, partner_index))
        return PairCollisionIntegrals(
            parameters=LaricchiutaParameters(
                well_depth=well_depth,
                sigma_squared=sigma_squared,
                coefficients=coefficients,
            ),
            temperature=self.heavy_temperature,
        )

    def make_internal_specific_heat_exprs(self):
        """:returns: The rotational heat capacity in the heavy-particle
        equation and the NASA-9 vibronic heat capacity in the vibrational
        one, as Plato's internal-conductivity model books them; with a
        single temperature both share one equation.
        """
        specific_gas_constants = (
            self.namespace.gas_constant / self.molecular_weights
        )
        rotational = (
            self.translational_rotational_specific_heat_cv
            - 1.5 * specific_gas_constants
        )
        if self.num_temp == 1:
            vibronic = [
                self.species_nasa_thermo_polynomials[i].cp_poly.expr
                * specific_gas_constants[i]
                - self.translational_rotational_specific_heat_cp[i]
                for i in range(self.num_species)
            ]
            return [[rotational[i] + vibronic[i]
                     for i in range(self.num_species)]]
        return [
            list(rotational),
            [self.make_nasa_polynomial_vibrational_specific_heat_expr(i)
             for i in range(self.num_species)],
        ]

    def make_equilibrium_constant(self, reaction_index):
        rxn = self.reaction(reaction_index)
        reac = rxn["reactant_species"]
        prod = rxn["product_species"]
        stoich_reac, stoich_prod = self.stoichiometric_coefficients(
            reaction_index
        )
        expr = equilibrium_constant_expr(
            reaction_index,
            (reac, prod),
            (stoich_reac, stoich_prod),
            self.namespace.ref_pressure,
            self.namespace.gas_constant
        )
        if self.num_temp > 1:
            from pymbolic import substitute
            expr = substitute(
                expr,
                {"temperature": Variable("temperature")[0]}
            )

        return expr

    # }}}
