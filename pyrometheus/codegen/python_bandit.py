from numbers import Number

import pymbolic.primitives as p
from pymbolic.mapper.stringifier import StringifyMapper, PREC_NONE, PREC_CALL
import numpy as np  # noqa: F401

from mako.template import Template
from pyrometheus.bandit.general_thermochem import BaseMechanism
from pyrometheus.bandit.chem_expr.transport import (
    _boltzmann as transport_boltzmann,
    collision_integral_kinds,
    collision_integral_pairs,
)

from . import CodeGenerator, CodeGenerationOptions


file_extension = "py"


# {{{ code generation helpers


class CodeGenerationMapper(StringifyMapper):
    def map_constant(self, expr, enclosing_prec):
        return repr(expr)

    OP_NAMES = {
            ">=": "greater_equal",
            ">": "greater",
            "==": "equal",
            "!=": "not_equal",
            "<=": "less_equal",
            "<": "less",
            }

    def map_comparison(self, expr, enclosing_prec, *args, **kwargs):
        return (f"self.pyro_np.{self.OP_NAMES[expr.operator]}"
                f"({self.rec(expr.left, PREC_NONE, *args, **kwargs)}, "
                f"{self.rec(expr.right, PREC_NONE, *args, **kwargs)})")

    def map_if(self, expr, enclosing_prec, *args, **kwargs):
        return "self.pyro_np.where(%s, %s, %s)" % (
            self.rec(expr.condition, PREC_NONE, *args, **kwargs),
            self.rec(expr.then, PREC_NONE, *args, **kwargs),
            self.rec(expr.else_, PREC_NONE, *args, **kwargs),
        )

    def map_call(self, expr, enclosing_prec, *args, **kwargs):
        return self.format(
            "self.pyro_np.%s(%s)",
            self.rec(expr.function, PREC_CALL, *args, **kwargs),
            self.join_rec(", ", expr.parameters, PREC_NONE, *args, **kwargs),
        )


def str_np_inner(ary):
    if isinstance(ary, Number):
        return repr(ary)
    elif ary.shape:
        return "[%s]" % (", ".join(str_np_inner(ary_i) for ary_i in ary))
    raise TypeError("invalid argument to str_np_inner")


def str_np(ary):
    return "np.array(%s)" % str_np_inner(ary)


def collision_table(bandit_mech):
    """:returns: The collision-integral table that generated transport
    looks up, or *None* if it evaluates the fits or has no transport.
    """
    if not bandit_mech.has_transport():
        return None
    return bandit_mech.collision_integral_table


def str_nested(ary):
    """:returns: *ary* as a nested Python list literal of round-trip
    floats.
    """
    if np.ndim(ary) == 0:
        return repr(float(ary))
    return "[%s]" % ", ".join(str_nested(entry) for entry in ary)


def temperature_leading_term(bandit_mech):
    """Return the temperature that scales mixture-averaged enthalpy and
    energy: the translational temperature for multi-temperature
    mechanisms, or the single temperature otherwise.
    """
    return "temperature[0]" if bandit_mech.num_temp > 1 else "temperature"


# }}}

# {{{ Template

code_tpl = Template(
    """
import numpy as np


class Thermochemistry:

    def __init__(self, pyro_np):
        self.pyro_np = pyro_np
        self.num_temperatures = ${bandit_mech.num_temp}
        self.num_species = ${bandit_mech.num_species}
        self.num_reactions = ${bandit_mech.num_reactions}
        self.one_atm = ${bandit_mech.namespace.one_atm}
        self.gas_constant = ${bandit_mech.namespace.gas_constant}
        self.molecular_weights = ${str_np(bandit_mech.molecular_weights)}
        self.inv_molecular_weights = 1/self.molecular_weights
        self.species_names = ${bandit_mech.species_names}
        self.species_indices = ${dict([[bandit_mech.species_name(i), i]
                                       for i in range(bandit_mech.num_species)])}
        %if collision_table is not None:
        # Collision integrals at the table nodes, written [node][kind][pair]
        # and held [kind][pair][node].
        self._collision_integral_values = pyro_np.asarray(np.moveaxis(np.array([
            %for node in bandit_mech.collision_integral_values:
            ${str_nested(node)},
            %endfor
        ]), 0, -1))
        %endif

    def _pyro_zeros_like(self, argument):
        return 0 * argument

    def _pyro_ones_like(self, argument):
        return 0 * argument + 1.0

    def _pyro_make_array(self, res_list):
        # Object arrays would break pyro_np.exp, so stay with a float
        # array whenever every entry is a scalar. Assigning the list
        # wholesale trips https://github.com/numpy/numpy/issues/16564
        from numbers import Number
        all_numbers = all(isinstance(entry, Number) for entry in res_list)
        result = np.empty(
            (len(res_list),), dtype=np.float64 if all_numbers else object
        )
        for index in range(len(res_list)):
            result[index] = res_list[index]

        return result

    def get_species_index(self, species_name):
        return self.species_indices[species_name]

    def get_mixture_molecular_weight(self, mass_fractions):
        return 1 / (
            %for i in range(bandit_mech.num_species):
            + self.inv_molecular_weights[${i}] * mass_fractions[${i}]
            %endfor
        )

    def get_mole_fractions(self, mass_fractions):
        mix_mol_weight = self.get_mixture_molecular_weight(mass_fractions)
        return self._pyro_make_array([
            %for i in range(bandit_mech.num_species):
            self.inv_molecular_weights[${i}] * mass_fractions[${i}]
            * mix_mol_weight,
            %endfor
        ])

    def get_density(self, pressure, temperature, mass_fractions):
        return pressure / (${cgm(bandit_mech.pressure_over_density_expr)})

    def get_pressure(self, density, temperature, mass_fractions):
        return density * (${cgm(bandit_mech.pressure_over_density_expr)})

    def get_concentrations(self, density, mass_fractions):
        return self._pyro_make_array([
            %for i in range(bandit_mech.num_species):
            density * mass_fractions[${i}] / self.molecular_weights[${i}],
            %endfor
        ])

    def get_species_specific_heats_cp_r(self, temperature):
        return self._pyro_make_array([
            %for sp_thermo in bandit_mech.species_nasa_thermo_polynomials:
            ${cgm(sp_thermo.cp_poly.expr)},
            %endfor
        ])

    def get_species_enthalpies_rt(self, temperature):
        return self._pyro_make_array([
            %for sp_thermo in bandit_mech.species_nasa_thermo_polynomials:
            ${cgm(sp_thermo.enthalpy_poly.expr)},
            %endfor
        ])

    def get_species_specific_heats_cv_r(self, temperature):
        cp_r = self.get_species_specific_heats_cp_r(temperature)
        return cp_r - self._pyro_ones_like(cp_r)

    def get_species_internal_energies_rt(self, temperature):
        h_rt = self.get_species_enthalpies_rt(temperature)
        return h_rt - self._pyro_ones_like(h_rt)

    def get_mass_average_property(self, mass_fractions, spec_property):
        return (
            %for i in range(bandit_mech.num_species):
            + self.inv_molecular_weights[${i}] * mass_fractions[${i}]
            * spec_property[${i}]
            %endfor
        )

    def get_mixture_specific_heat_cp_mass(self, temperature, mass_fractions):
        cp_r = self.get_species_specific_heats_cp_r(temperature)
        return self.gas_constant * self.get_mass_average_property(
            mass_fractions, cp_r)

    def get_mixture_specific_heat_cv_mass(self, temperature, mass_fractions):
        cv_r = self.get_species_specific_heats_cv_r(temperature)
        return self.gas_constant * self.get_mass_average_property(
            mass_fractions, cv_r)

    def get_mixture_enthalpy_mass(self, temperature, mass_fractions):
        h_rt = self.get_species_enthalpies_rt(temperature)
        return self.gas_constant * ${temperature_leading_term(bandit_mech)} <%
            %>* self.get_mass_average_property(mass_fractions, h_rt)

    def get_mixture_internal_energy_mass(self, temperature, mass_fractions):
        e_rt = self.get_species_internal_energies_rt(temperature)
        return self.gas_constant * ${temperature_leading_term(bandit_mech)} <%
            %>* self.get_mass_average_property(mass_fractions, e_rt)

    %if bandit_mech.num_temp == 1:
    def get_temperature(self, enthalpy_or_energy, t_guess, mass_fractions,
                        do_energy=False):
        if do_energy is False:
            pv_fun = self.get_mixture_specific_heat_cp_mass
            he_fun = self.get_mixture_enthalpy_mass
        else:
            pv_fun = self.get_mixture_specific_heat_cv_mass
            he_fun = self.get_mixture_internal_energy_mass

        num_iter = 500
        tol = 1.0e-6
        iter_temp = t_guess * self._pyro_ones_like(enthalpy_or_energy)

        for _ in range(num_iter):
            iter_rhs = enthalpy_or_energy - he_fun(iter_temp, mass_fractions)
            iter_deriv = -pv_fun(iter_temp, mass_fractions)
            dt = -iter_rhs / iter_deriv
            iter_temp = iter_temp + dt
            if self.pyro_np.all(self.pyro_np.abs(dt) < tol):
                return iter_temp

        raise RuntimeError("Temperature iteration failed to converge")

    %endif
    def get_species_gibbs_rt(self, temperature):
        return self._pyro_make_array([
            %for sp_thermo in bandit_mech.species_nasa_thermo_polynomials:
            ${cgm(sp_thermo.gibbs_poly.expr)},
            %endfor
        ])

    def get_equilibrium_constants(self, temperature):
        %if bandit_mech.num_reactions:
        gibbs_rt = self.get_species_gibbs_rt(temperature)
        %endif
        return self._pyro_make_array([
            %for i, expr in enumerate(bandit_mech.equil_constants):
            %if bandit_mech.is_reversible(i):
            ${cgm(expr)},
            %else:
            -0.17364695002734*temperature,
            %endif
            %endfor
        ])

    %if bandit_mech.has_falloff_reactions():
    def get_falloff_rates(self, temperature, concentrations):
        ones = self._pyro_ones_like(temperature)
        k_high = self._pyro_make_array([
            %for falloff in bandit_mech.falloff_reactions:
            ${cgm(falloff.high_rate_expr)},
            %endfor
        ])
        k_low = self._pyro_make_array([
            %for falloff in bandit_mech.falloff_reactions:
            ${cgm(falloff.low_rate_expr)},
            %endfor
        ])
        falloff_center = self._pyro_make_array([
            %for falloff in bandit_mech.falloff_reactions:
            ${cgm(falloff.falloff_center)} * ones,
            %endfor
        ])
        reduced_pressure = self._pyro_make_array([
            %for falloff in bandit_mech.falloff_reactions:
            ${cgm(falloff.reduced_pressure)},
            %endfor
        ])
        falloff_factor = self._pyro_make_array([
            %for falloff in bandit_mech.falloff_reactions:
            ${cgm(falloff.falloff_factor)} * ones,
            %endfor
        ])
        falloff_function = self._pyro_make_array([
            %for falloff in bandit_mech.falloff_reactions:
            ${cgm(falloff.falloff_function)} * ones,
            %endfor
        ])
        return self._pyro_make_array([
            %for falloff in bandit_mech.falloff_reactions:
            ${cgm(falloff.rate_coefficient)},
            %endfor
        ])

    %endif
    def get_fwd_rate_coefficients(self, temperature, concentrations):
        %if bandit_mech.has_falloff_reactions():
        falloff_rate_coefficients = self.get_falloff_rates(
            temperature, concentrations)
        %endif
        return self._pyro_make_array([
            %for rate_coeff in bandit_mech.rate_coeffs:
            ${cgm(rate_coeff.expr)},
            %endfor
        ])

    %if bandit_mech.rate_temperature_floor is not None:
    def get_rate_temperature(self, temperature):
        %if bandit_mech.num_temp == 1:
        return ${cgm(bandit_mech.rate_temperature_exprs[0])}
        %else:
        return self._pyro_make_array([
            %for expr in bandit_mech.rate_temperature_exprs:
            ${cgm(expr)},
            %endfor
        ])
        %endif

    %endif
    def get_net_rates_of_progress(self, temperature, concentrations):
        %if bandit_mech.num_reactions:
        %if bandit_mech.rate_temperature_floor is not None:
        rate_temperature = self.get_rate_temperature(temperature)
        %endif
        k_fwd = self.get_fwd_rate_coefficients(${rate_temperature}, concentrations)
        log_k_eq = self.get_equilibrium_constants(${rate_temperature})
        %endif
        return self._pyro_make_array([
            %for expr in bandit_mech.mass_action_rates:
            ${cgm(bandit_mech.at_rate_temperature(expr))},
            %endfor
        ])

    def get_net_production_rates(self, density, temperature, mass_fractions):
        %if bandit_mech.num_reactions:
        concentrations = self.get_concentrations(density, mass_fractions)
        r_net = self.get_net_rates_of_progress(temperature, concentrations)
        ones = self._pyro_ones_like(r_net[0])
        %else:
        ones = self._pyro_ones_like(density * mass_fractions[0])
        %endif
        return self._pyro_make_array([
            %for expr in bandit_mech.species_prod_rates:
            ${cgm(expr)} * ones,
            %endfor
        ])

    %if bandit_mech.has_nonequilibrium_energy_modes():
    def get_species_vibrational_energies(self, temperature):
        ones = self._pyro_ones_like(temperature[1])
        return self._pyro_make_array([
            %for sp_thermo in bandit_mech.species_vib_thermo_expressions:
            ${cgm(sp_thermo.energy_expr)} * ones,
            %endfor
        ])

    def get_species_vibrational_specific_heats(self, temperature):
        ones = self._pyro_ones_like(temperature[1])
        return self._pyro_make_array([
            %for sp_thermo in bandit_mech.species_vib_thermo_expressions:
            ${cgm(sp_thermo.specific_heat_expr)} * ones,
            %endfor
        ])

    def get_pressure_relaxation_times(self, temperature):
        ones = self._pyro_ones_like(temperature[0])
        return self._pyro_make_array([
            %for expr in bandit_mech.pressure_relaxation_time_exprs:
            ${cgm(expr)} * ones,
            %endfor
        ])

    def get_vt_energy_transfer_source(self, density, temperature, mass_fractions):
        ones = self._pyro_ones_like(temperature[0])
        %if bandit_mech.rate_temperature_floor is not None:
        rate_temperature = self.get_rate_temperature(temperature)
        %endif
        pressure = self.get_pressure(density, ${rate_temperature}, mass_fractions)
        return (
            %for expr in bandit_mech.vt_energy_transfer_exprs:
            + ${cgm(bandit_mech.at_rate_temperature(expr))}
            %endfor
        ) * ones

    def get_translational_rotational_energy(self, temperature):
        ones = self._pyro_ones_like(temperature[0])
        return self._pyro_make_array([
            %for expr in bandit_mech.translational_rotational_energy_exprs:
            ${cgm(expr)} * ones,
            %endfor
        ])

    def get_nasa_polynomial_vibrational_energy(self, temperature):
        ones = self._pyro_ones_like(temperature[1])
        return self._pyro_make_array([
            %for expr in bandit_mech.nasa_polynomial_vibrational_energy_exprs:
            ${cgm(expr)} * ones,
            %endfor
        ])

    def get_nasa_polynomial_vibrational_specific_heat(self, temperature):
        ones = self._pyro_ones_like(temperature[1])
        return self._pyro_make_array([
            %for expr in bandit_mech.nasa_polynomial_vibrational_specific_heat_exprs:
            ${cgm(expr)} * ones,
            %endfor
        ])
    %if bandit_mech.cv_energy_transfer_expr is not None:

    def get_cv_energy_transfer_source_from_production_rates(
            self, temperature, net_production_rates):
        %if bandit_mech.rate_temperature_floor is not None:
        rate_temperature = self.get_rate_temperature(temperature)
        %endif
        vibronic_energies = self.get_nasa_polynomial_vibrational_energy(
            ${rate_temperature})
        return ${cgm(bandit_mech.cv_energy_transfer_expr)}

    def get_cv_energy_transfer_source(self, density, temperature, mass_fractions):
        return self.get_cv_energy_transfer_source_from_production_rates(
            temperature,
            self.get_net_production_rates(density, temperature, mass_fractions))

    def get_vibrational_energy_source_from_production_rates(
            self, density, temperature, mass_fractions, net_production_rates):
        return (
            self.get_vt_energy_transfer_source(
                density, temperature, mass_fractions)
            + self.get_cv_energy_transfer_source_from_production_rates(
                temperature, net_production_rates)
        )

    def get_vibrational_energy_source(self, density, temperature, mass_fractions):
        return self.get_vibrational_energy_source_from_production_rates(
            density, temperature, mass_fractions,
            self.get_net_production_rates(density, temperature, mass_fractions))
    %endif
    %endif
    %if bandit_mech.has_transport():
<% transport = bandit_mech.mixture_transport %>
    def _pyro_linear_solve(self, matrix, rhs):
        lhs = self._pyro_make_array([
            self._pyro_make_array(row) for row in matrix
        ])
        lhs = self.pyro_np.moveaxis(lhs, (0, 1), (-2, -1))
        rhs = self.pyro_np.moveaxis(self._pyro_make_array(rhs), 0, -1)
        solution = self.pyro_np.linalg.solve(lhs, rhs[..., None])[..., 0]
        return self.pyro_np.moveaxis(solution, -1, 0)

    def _get_transport_mole_fractions(self, mass_fractions):
        shifted = (
            self.get_mole_fractions(mass_fractions)
            + ${repr(bandit_mech.mole_fraction_tolerance)}
        )
        return shifted / self.pyro_np.sum(shifted, axis=0)
<%
    table = collision_table
    fit_expressions = [
        [getattr(bandit_mech.pair_collision_integral_fits[pair], kind)
         for pair in collision_integral_pairs(bandit_mech.num_species)]
        for kind in collision_integral_kinds
    ]
    if table is not None:
        minimum = repr(float(table.minimum_temperature))
        step = repr(float(table.temperature_step))
        inverse_step = repr(1.0 / table.temperature_step)
        last_node = table.num_nodes - 1
%>
    %if table is None:
    def get_collision_integrals(self, temperature):
        return self._pyro_make_array([
            %for row in fit_expressions:
            self._pyro_make_array([
                %for expr in row:
                ${cgm(expr)},
                %endfor
            ]),
            %endfor
        ])
    %else:
    def get_collision_integrals(self, temperature):
        # Plato's lookup (coll_int, transport_coll_int_neut.F90) in its
        # operation order: the heavy temperature clamped to the table range,
        # the left node, and linear interpolation. Two intended deviations
        # from Plato: the right node is clamped to the last node (Plato reads
        # one entry past its table at Tmax, with weight 0), and a NaN
        # temperature takes node 0 and gives NaN through the interpolation
        # weight (Plato's MAX and MIN with NaN are unspecified).
        clamped = self.pyro_np.minimum(
            self.pyro_np.maximum(${cgm(bandit_mech.heavy_temperature)}, ${minimum}),
            ${repr(float(table.maximum_temperature))})
        position = (clamped - ${minimum}) * ${inverse_step}
        left = self.pyro_np.where(
            position >= 0.0,
            self.pyro_np.where(position <= ${last_node}, position, ${last_node}),
            0.0).astype(np.int64)
        right = self.pyro_np.minimum(left + 1, ${last_node})
        weight = (clamped - (${minimum} + left * ${step})) * ${inverse_step}
        lower = self._collision_integral_values[..., left]
        upper = self._collision_integral_values[..., right]
        return lower + (upper - lower) * weight

    def get_collision_integral_slopes(self, temperature):
        # The derivatives of get_collision_integrals in the heavy
        # temperature: (b - a) / dT of the interval the lookup uses, where an
        # interior node takes the interval on its right, and zero below and
        # above the table and at its last node.
        heavy = ${cgm(bandit_mech.heavy_temperature)}
        clamped = self.pyro_np.minimum(
            self.pyro_np.maximum(heavy, ${minimum}),
            ${repr(float(table.maximum_temperature))})
        position = (clamped - ${minimum}) * ${inverse_step}
        left = self.pyro_np.where(
            position >= 0.0,
            self.pyro_np.where(position <= ${last_node}, position, ${last_node}),
            0.0).astype(np.int64)
        right = self.pyro_np.minimum(left + 1, ${last_node})
        outside = self.pyro_np.logical_or(
            heavy < ${minimum}, heavy > ${repr(float(table.maximum_temperature))})
        lower = self._collision_integral_values[..., left]
        upper = self._collision_integral_values[..., right]
        return self.pyro_np.where(
            outside, 0.0, (upper - lower) * ${inverse_step})
    %endif

    def get_species_binary_mass_diffusivities(self, temperature):
        %if table is not None:
        collision_integrals = self.get_collision_integrals(temperature)
        %endif
        return self._pyro_make_array([
            %for row in transport.inverse_number_density_diffusivities:
            self._pyro_make_array([
                %for expr in row:
                ${cgm(boltzmann * bandit_mech.heavy_temperature / expr)},
                %endfor
            ]),
            %endfor
        ])

    def get_species_effective_diffusivities(
            self, pressure, temperature, mass_fractions):
        %if table is not None:
        collision_integrals = self.get_collision_integrals(temperature)
        %endif
        mole_fractions = self._get_transport_mole_fractions(mass_fractions)
        number_density = pressure / (
            ${repr(boltzmann)} * ${cgm(bandit_mech.heavy_temperature)})
        return self._pyro_make_array([
            %for expr in transport.number_density_effective_diffusivities:
            ${cgm(expr)} / number_density,
            %endfor
        ])

<% stefan_maxwell = transport.stefan_maxwell %>
    def get_species_diffusion_fluxes_from_binary_diffusivities(
            self, temperature, mole_fractions, binary_diffusivities,
            mole_fraction_gradients):
        # Regularized Stefan-Maxwell equations, as Plato solves them for a
        # neutral mixture whose chemical components are its species (grouped or
        # state-to-state levels are not supported). The mole fractions are used
        # as given (no shift), and the binary diffusivities are D_ij times
        # pressure. HEGEL's face flux (NS_NLTE_diff_flux.F90, mass_diff_flux_SM)
        # is this function with: the pressure p_f, the temperatures and the mole
        # fractions averaged over the face stencil (the wall state on a
        # gas-surface-interaction wall face), the mole fractions then shifted by
        # 1e-15 and renormalized, the face gradient of each mole fraction times
        # p_f / (n k T_h), which is 1 for a neutral gas, as gradient (on an
        # anchored gas-surface-interaction wall face, (X_w - X_L) / d_wall), and
        # B_face = p_f * 0.5 * (B_L / p_L + B_R / p_R) from the two face states L
        # and R only (the ghost state on a boundary face), as HEGEL averages the
        # cell D_ij in m^2/s.
        mass_fractions = self._pyro_make_array([
            %for expr in stefan_maxwell.mass_fractions:
            ${cgm(expr)},
            %endfor
        ])
        inverse_average_diffusivity = (
            ${cgm(stefan_maxwell.inverse_average_diffusivity)})
        solution = self._pyro_linear_solve([
            %for row in stefan_maxwell.matrix:
            [
                %for expr in row:
                ${cgm(expr)},
                %endfor
            ],
            %endfor
        ], [
            %for i in range(bandit_mech.num_species):
            -mole_fraction_gradients[${i}],
            %endfor
        ])
        return self._pyro_make_array([
            %for i, expr in enumerate(stefan_maxwell.flux_factors):
            ${cgm(expr)} * solution[${i}],
            %endfor
        ])

    def get_species_diffusion_fluxes(
            self, temperature, mass_fractions, mole_fraction_gradients):
        return self.get_species_diffusion_fluxes_from_binary_diffusivities(
            temperature, self._get_transport_mole_fractions(mass_fractions),
            self.get_species_binary_mass_diffusivities(temperature),
            mole_fraction_gradients)

    def get_species_viscosities(self, temperature):
        %if table is not None:
        collision_integrals = self.get_collision_integrals(temperature)
        %endif
        return self._pyro_make_array([
            %for expr in transport.species_viscosities:
            ${cgm(expr)},
            %endfor
        ])

    def get_mixture_viscosity(self, temperature, mass_fractions):
        %if table is not None:
        collision_integrals = self.get_collision_integrals(temperature)
        %endif
        mole_fractions = self._get_transport_mole_fractions(mass_fractions)
        solution = self._pyro_linear_solve([
            %for row in transport.viscosity_matrix:
            [
                %for expr in row:
                ${cgm(expr)},
                %endfor
            ],
            %endfor
        ], mole_fractions)
        return (
            %for i in range(bandit_mech.num_species):
            + mole_fractions[${i}] * solution[${i}]
            %endfor
        )

    def get_mixture_thermal_conductivities(self, temperature, mass_fractions):
        %if table is not None:
        collision_integrals = self.get_collision_integrals(temperature)
        %endif
        mole_fractions = self._get_transport_mole_fractions(mass_fractions)
        solution = self._pyro_linear_solve([
            %for row in transport.conductivity_matrix:
            [
                %for expr in row:
                ${cgm(expr)},
                %endfor
            ],
            %endfor
        ], mole_fractions)
        translational = (
            %for i in range(bandit_mech.num_species):
            + mole_fractions[${i}] * solution[${i}]
            %endfor
        )
        return self._pyro_make_array([
            %for k, expr in enumerate(transport.internal_conductivities):
            ${cgm(expr)}${" + translational" if k == 0 else ""},
            %endfor
        ])
<% given = bandit_mech.collision_integral_transport %>
    # The functions below take the collision integrals as the argument
    # collision_integrals[kind][pair], as get_collision_integrals returns
    # them: kinds Q11 [m^2], Q22 [m^2] and B*, pairs (i, j), j >= i, row by
    # row. A* is formed as Q22 / Q11. With the same integrals they give
    # what the functions without the suffix give.
    def get_species_binary_mass_diffusivities_from_collision_integrals(
            self, temperature, collision_integrals):
        return self._pyro_make_array([
            %for row in given.inverse_number_density_diffusivities:
            self._pyro_make_array([
                %for expr in row:
                ${cgm(boltzmann * bandit_mech.heavy_temperature / expr)},
                %endfor
            ]),
            %endfor
        ])

    def get_mixture_viscosity_from_collision_integrals(
            self, temperature, mass_fractions, collision_integrals):
        mole_fractions = self._get_transport_mole_fractions(mass_fractions)
        solution = self._pyro_linear_solve([
            %for row in given.viscosity_matrix:
            [
                %for expr in row:
                ${cgm(expr)},
                %endfor
            ],
            %endfor
        ], mole_fractions)
        return (
            %for i in range(bandit_mech.num_species):
            + mole_fractions[${i}] * solution[${i}]
            %endfor
        )

    def get_mixture_thermal_conductivities_from_collision_integrals(
            self, temperature, mass_fractions, collision_integrals):
        mole_fractions = self._get_transport_mole_fractions(mass_fractions)
        solution = self._pyro_linear_solve([
            %for row in given.conductivity_matrix:
            [
                %for expr in row:
                ${cgm(expr)},
                %endfor
            ],
            %endfor
        ], mole_fractions)
        translational = (
            %for i in range(bandit_mech.num_species):
            + mole_fractions[${i}] * solution[${i}]
            %endfor
        )
        return self._pyro_make_array([
            %for k, expr in enumerate(given.internal_conductivities):
            ${cgm(expr)}${" + translational" if k == 0 else ""},
            %endfor
        ])
    %endif
""", strict_undefined=True)

# }}}


# {{{

class PythonBanditCodeGenerator(CodeGenerator):
    @staticmethod
    def get_name() -> str:
        return "python"

    @staticmethod
    def load_mechanism(mech_path: str, phase: str = None) -> BaseMechanism:
        from pyrometheus.bandit.impl.cantera import CanteraMechanism
        return CanteraMechanism(mech_path, phase=phase)

    @staticmethod
    def supports_overloading() -> bool:
        return True

    @staticmethod
    def generate(name: str,
                 bandit_mech: BaseMechanism,
                 opts: CodeGenerationOptions = None) -> str:
        if opts is None:
            opts = CodeGenerationOptions()

        if opts.directive_offload is not None:
            raise TypeError(
                "OpenMP/ACC directive based offloading is not supported for "
                "Python code generation"
            )

        return code_tpl.render(
            bandit_mech=bandit_mech,
            str_np=str_np,
            temperature_leading_term=temperature_leading_term,
            boltzmann=transport_boltzmann,
            collision_table=collision_table(bandit_mech),
            collision_integral_kinds=collision_integral_kinds,
            collision_integral_pairs=collision_integral_pairs,
            str_nested=str_nested,
            cgm=CodeGenerationMapper(),
            rate_temperature=bandit_mech.rate_temperature_name,
            Variable=p.Variable,
        ).strip() + "\n"

    @staticmethod
    def compile_class(name: str, source: str):
        """Compile the generated Python source code into a class definition"""
        exec_dict = {}
        exec(compile(source, "<generated code>", "exec"), exec_dict)
        exec_dict["_MODULE_SOURCE_CODE"] = source

        return exec_dict[name]

    @staticmethod
    def get_thermochem_class(bandit_mech: BaseMechanism):
        """For the mechanism given by *bandit_mech*, return an instance of
        Pyrometheus' generated Python class for thermochemistry.
        """
        name = "Thermochemistry"
        return PythonBanditCodeGenerator.compile_class(
            name=name,
            source=PythonBanditCodeGenerator.generate(
                name,
                bandit_mech
            )
        )

# }}}
