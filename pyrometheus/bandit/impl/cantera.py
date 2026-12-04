import numpy as np
import cantera as ct
from typing import List, Union, Tuple, Dict
from pyrometheus.bandit.general_thermochem import BaseNamespace, BaseMechanism
from pymbolic.primitives import Variable
from pyrometheus.bandit.chem_expr.kinetics import (
    make_arrhenius,
    reaction_progress_rate_expr,
    make_falloff_rate_coefficient,
    make_falloff_reaction,
    make_plog,
    pressure_expr,
    species_production_rate_expr,
    third_body_concentration_expr
)
from pyrometheus.bandit.chem_expr.thermo import (
    PolynomialParameters,
    SpeciesNASAThermo,
    equilibrium_constant_expr,
    make_species_nasa_thermo,
)


def _integral_if_whole(coefficient: float) -> Union[int, float]:
    """Cantera reports stoichiometric coefficients and reaction orders as
    floats. Keep the whole-numbered ones as integers so that generated
    exponents read ``**2`` rather than ``**2.0``.
    """
    if float(coefficient).is_integer():
        return int(coefficient)
    return float(coefficient)


class Cantera(BaseNamespace):

    def __init__(self, source, phase=None):
        self.one_atm = ct.one_atm
        self.gas_constant = ct.gas_constant
        if isinstance(source, ct.Solution):
            self.sol = source
        else:
            self.sol = ct.Solution(source, phase)

    def __getattr__(self, name, *args):
        if args:
            return getattr(self.sol, name)(*args)
        else:
            return getattr(self.sol, name)


class CanteraMechanism(BaseMechanism):

    num_temp = 1

    def __init__(self, file_name, pyro_np=np, hardcode_params=True,
                 phase=None):
        """:arg file_name: A Cantera mechanism file, read for *phase*, or a
            :class:`cantera.Solution`.
        """
        self.hardcode_params = hardcode_params
        self.namespace = Cantera(file_name, phase)
        self.make_rates(hardcode_params)
        self.make_thermo()

    @property
    def num_species(self):
        return self.namespace.__getattr__("n_species")

    @property
    def num_reactions(self):
        return self.namespace.__getattr__("n_reactions")

    @property
    def molecular_weights(self):
        return self.namespace.__getattr__("molecular_weights")

    @property
    def species_names(self):
        return self.namespace.__getattr__("species_names")

    def reactions(self) -> List[ct.Reaction]:
        return self.namespace.__getattr__("reactions").__call__()

    def reaction(self, reaction_index: int) -> ct.Reaction:
        return self.namespace.__getattr__("reaction", reaction_index)

    def is_reversible(self, reaction_index: int) -> bool:
        return self.reaction(reaction_index).reversible

    def species(self, species_index: int) -> ct.Species:
        return self.namespace.__getattr__("species", species_index)

    def species_index(self, species_name: str) -> int:
        return self.namespace.__getattr__("species_index", species_name)

    def species_name(self, species_index: int) -> str:
        return self.species_names[species_index]

    def reactants(self, reaction_index: int) -> List[int]:
        reac_dict = self.reaction(reaction_index).reactants
        return [self.species_index(sp) for sp in reac_dict]

    def products(self, reaction_index: int) -> List[int]:
        prod_dict = self.reaction(reaction_index).products
        return [self.species_index(sp) for sp in prod_dict]

    def reaction_stoichiometry(self, reaction_index: int) -> Tuple[Dict]:
        return tuple((
            self.reaction(reaction_index).reactants,
            self.reaction(reaction_index).products
        ))

    def stoichiometric_coefficient(self,
                                   reaction_index: int,
                                   species_index: int,
                                   direction: str) -> Union[int, float]:
        species_name = self.species_name(species_index)
        reac_dict, prod_dict = self.reaction_stoichiometry(reaction_index)
        if direction == "fwd":
            return _integral_if_whole(reac_dict[species_name])
        elif direction == "rev":
            return _integral_if_whole(prod_dict[species_name])
        else:
            raise ValueError

    def stoichiometric_coefficients(
            self, reaction_index: int
    ) -> Tuple[List[Union[int, float]], List[Union[int, float]]]:
        reac_dict, prod_dict = self.reaction_stoichiometry(reaction_index)
        return tuple((
            [_integral_if_whole(v) for v in reac_dict.values()],
            [_integral_if_whole(v) for v in prod_dict.values()]
        ))

    def reaction_orders(
            self, reaction_index: int
    ) -> List[Union[int, float]]:
        """:returns: The concentration exponents of the forward rate,
        one per reactant, in the order :meth:`reactants` returns them.
        Cantera lists only the reactants whose order departs from their
        stoichiometric coefficient, so the rest fall back to it.
        """
        reaction = self.reaction(reaction_index)
        orders = reaction.orders
        return [
            _integral_if_whole(orders.get(species_name, coefficient))
            for species_name, coefficient in reaction.reactants.items()
        ]

    def participation_set(
            self, species_id: Union[int, str]
    ) -> Tuple[List[int]]:

        if isinstance(species_id, int):
            assert species_id < self.num_species
            species_name = self.species_name(species_id)
        elif isinstance(species_id, str):
            assert species_id in self.species_names
            species_name = species_id

        fwd_set = [i for i, r in enumerate(self.reactions())
                   if species_name in r.reactants]
        rev_set = [i for i, r in enumerate(self.reactions())
                   if species_name in r.products]

        return (fwd_set, rev_set)

    def production_balance(
            self, species_index: int
    ) -> Tuple[List[int], List[int]]:

        fwd_set, rev_set = self.participation_set(species_index)

        fwd_coeff = []
        rev_coeff = []
        for reaction_index in fwd_set:
            fwd_coeff += [self.stoichiometric_coefficient(
                reaction_index, species_index, "fwd"
            )]

        for reaction_index in rev_set:
            rev_coeff += [self.stoichiometric_coefficient(
                reaction_index, species_index, "rev"
            )]
        return (
            (fwd_set, rev_set),
            (fwd_coeff, rev_coeff)
        )

    def _third_body_concentration(self, reaction):
        third_body = reaction.third_body
        efficiencies = {
            self.species_index(species_name): float(efficiency)
            for species_name, efficiency in third_body.efficiencies.items()
        }
        return third_body_concentration_expr(
            self.num_species, efficiencies,
            float(third_body.default_efficiency)
        )

    def _arrhenius_params(self, rate) -> Dict[str, float]:
        return {
            "a": np.log(rate.pre_exponential_factor),
            "b": rate.temperature_exponent,
            "t_a": rate.activation_energy / self.namespace.gas_constant
        }

    def _plog_levels(self, reaction):
        """Group a PLOG reaction's Arrhenius entries by pressure.
        Cantera sums the entries that share a pressure, so each level
        carries every term given at it.
        """
        levels = {}
        for pressure, rate in reaction.rate.rates:
            levels.setdefault(float(pressure), []).append(
                self._arrhenius_params(rate)
            )
        return sorted(levels.items())

    def falloff_reaction_indices(self) -> List[int]:
        return [
            reaction_index for reaction_index in range(self.num_reactions)
            if self.reaction(reaction_index).reaction_type.startswith(
                "falloff"
            )
        ]

    def make_rate_coefficient(self, reaction_index, hardcode_params):
        reaction = self.reaction(reaction_index)
        reaction_type = reaction.reaction_type
        if reaction_type.startswith("falloff"):
            return make_falloff_rate_coefficient(
                reaction_index, self.falloff_index(reaction_index)
            ), None
        if reaction_type == "pressure-dependent-Arrhenius":
            if not hardcode_params:
                raise NotImplementedError(
                    "PLOG reactions support only hardcoded rate parameters"
                )
            return make_plog(
                reaction_index,
                self._plog_levels(reaction),
                pressure_expr(
                    self.num_species, self.namespace.gas_constant,
                    Variable("temperature")
                )
            ), None
        if reaction_type not in ("Arrhenius", "three-body-Arrhenius"):
            raise NotImplementedError(
                f"unsupported reaction type '{reaction_type}' in reaction "
                f"{reaction_index}"
            )

        params = self._arrhenius_params(reaction.rate)
        if hardcode_params:
            rate_coeff = make_arrhenius(
                reaction_index=reaction_index, params=params
            )
        else:
            params = np.array([params["a"], params["b"], params["t_a"]])
            rate_coeff = make_arrhenius(reaction_index=reaction_index)
        # Cantera 3 keeps the third-body factor out of the rate
        # constant; folding it in here lets the generated code treat
        # every reaction's coefficient uniformly.
        if reaction.third_body is not None:
            rate_coeff.expr = (
                rate_coeff.expr
                * self._third_body_concentration(reaction)
            )
        return rate_coeff, params

    def make_falloff_reaction(self, reaction_index, falloff_index,
                              hardcode_params):
        if not hardcode_params:
            raise NotImplementedError(
                "pressure-dependent reactions support only hardcoded "
                "rate parameters"
            )
        reaction = self.reaction(reaction_index)
        third_body = reaction.third_body
        # Cantera reports no blending coefficients for Lindemann
        # reactions; Troe and SRI are told apart by reaction type, since
        # both report coefficients.
        falloff_type = reaction.reaction_type.split("-", 1)[1]
        coefficients = list(reaction.rate.falloff_coeffs) or None
        if falloff_type not in ("Troe", "SRI", "Lindemann"):
            raise NotImplementedError(
                f"unsupported falloff type '{falloff_type}' in reaction "
                f"{reaction_index}"
            )
        troe_parameters = coefficients if falloff_type == "Troe" else None
        sri_parameters = coefficients if falloff_type == "SRI" else None
        return make_falloff_reaction(
            reaction_index=reaction_index,
            falloff_index=falloff_index,
            num_species=self.num_species,
            high_rate_params=self._arrhenius_params(reaction.rate.high_rate),
            low_rate_params=self._arrhenius_params(reaction.rate.low_rate),
            third_body_efficiencies={
                self.species_index(species_name): float(efficiency)
                for species_name, efficiency
                in third_body.efficiencies.items()
            },
            default_efficiency=float(third_body.default_efficiency),
            troe_parameters=troe_parameters,
            sri_parameters=sri_parameters
        )

    def make_mass_action_rate(self, reaction_index):
        reac_indices = self.reactants(reaction_index)
        prod_indices = self.products(reaction_index)
        # The forward rate follows the declared reaction orders, while
        # the reverse rate follows product stoichiometry, since the
        # equilibrium constant it is scaled by is thermodynamic.
        _, prod_stoich = self.stoichiometric_coefficients(reaction_index)
        return reaction_progress_rate_expr(
            reaction_index,
            self.is_reversible(reaction_index),
            tuple((reac_indices, prod_indices)),
            tuple((self.reaction_orders(reaction_index), prod_stoich))
        )

    def make_species_production_rate(self, species_index):
        part_sets, stoich_coeffs = self.production_balance(species_index)
        return species_production_rate_expr(
            species_index,
            part_sets[0],
            part_sets[1],
            stoich_coeffs[0],
            stoich_coeffs[1]
        )

    def _nasa_polynomial_parameters(
            self, species_index: int
    ) -> PolynomialParameters:
        thermo = self.species(species_index).thermo
        if not isinstance(thermo, ct.NasaPoly2):
            raise NotImplementedError(
                f"unsupported thermodynamic model "
                f"'{type(thermo).__name__}' for species "
                f"'{self.species_name(species_index)}'"
            )
        # NasaPoly2 packs the interval bound first, then the high- and
        # low-temperature coefficient sets, in that order.
        coeffs = thermo.coeffs
        return PolynomialParameters(
            num_intervals=2,
            num_coeff=7,
            t_bounds=np.array([thermo.min_temp, coeffs[0], thermo.max_temp]),
            coeffs=np.column_stack((coeffs[8:15], coeffs[1:8]))
        )

    def make_species_nasa_thermo(self, species_index) -> SpeciesNASAThermo:
        return make_species_nasa_thermo(
            self._nasa_polynomial_parameters(species_index),
            Variable("temperature")
        )

    def make_equilibrium_constant(self, reaction_index):
        return equilibrium_constant_expr(
            reaction_index,
            tuple((self.reactants(reaction_index),
                   self.products(reaction_index))),
            self.stoichiometric_coefficients(reaction_index),
            self.namespace.one_atm,
            self.namespace.gas_constant
        )
