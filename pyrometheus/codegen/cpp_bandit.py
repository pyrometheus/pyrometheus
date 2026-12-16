"""
C++ code generation (Bandit)
-----------------------------

.. autoclass:: CppBanditCodeGenerator
"""

from numbers import Number

import numpy as np
import pymbolic.primitives as p
from mako.template import Template
from pymbolic.mapper.stringifier import (
    StringifyMapper, PREC_NONE, PREC_CALL, PREC_PRODUCT, PREC_UNARY,
    PREC_LOGICAL_AND, PREC_LOGICAL_OR, PREC_IF,
)

from pyrometheus.bandit.general_thermochem import BaseMechanism
from pyrometheus.bandit.chem_expr.transport import (
    _boltzmann as transport_boltzmann,
    collision_integral_kinds,
    collision_integral_pairs,
)

from . import CodeGenerator, CodeGenerationOptions
from .python_bandit import collision_table


file_extension = "hpp"


# {{{ code generation helpers

def float_to_cpp(number):
    """:returns: A C++ double literal for *number* that round-trips, so
    integer-valued constants never fall into integer division.
    """
    value = float(number)
    if not np.isfinite(value):
        raise ValueError(f"cannot generate the non-finite constant {value}")
    literal = repr(value)
    if value < 0:
        literal = f"({literal})"
    return literal


def str_np(ary):
    return ", ".join(float_to_cpp(entry) for entry in ary)


def temperature_type(bandit_mech):
    """:returns: The C++ type of the *temperature* argument: a scalar
    for single-temperature mechanisms, an array of ``num_temperatures``
    otherwise, matching how expressions index it.
    """
    if bandit_mech.num_temp > 1:
        return "TemperaturesT"
    return "ScalarT"


def temperature_leading_term(bandit_mech):
    """:returns: The heavy-particle temperature that scales mixture
    enthalpy and energy.
    """
    return "temperature[0]" if bandit_mech.num_temp > 1 else "temperature"

# }}}


# {{{ C++ expression generation

class CppExpressionMapper(StringifyMapper):
    """Converts expressions to C++, keeping the evaluation order of the
    Python and Fortran backends so that the three agree to round-off.
    """

    def map_constant(self, expr, enclosing_prec):
        if isinstance(expr, (bool, np.bool_)):
            return "true" if expr else "false"
        if isinstance(expr, Number):
            return float_to_cpp(expr)
        raise TypeError(f"cannot generate the constant {expr!r}")

    def map_variable(self, expr, enclosing_prec):
        return expr.name

    def map_subscript(self, expr, enclosing_prec):
        indices = expr.index if isinstance(expr.index, tuple) else (expr.index,)

        def index_to_cpp(index):
            if isinstance(index, (int, np.integer)):
                return str(int(index))
            return self.rec(index, PREC_NONE)

        return self.parenthesize_if_needed(
            self.rec(expr.aggregate, PREC_CALL) + "".join(
                f"[{index_to_cpp(index)}]" for index in indices),
            enclosing_prec, PREC_CALL)

    def map_product(self, expr, enclosing_prec, *args, **kwargs):
        return self.parenthesize_if_needed(
            self.join_rec(" * ", expr.children, PREC_PRODUCT, *args, **kwargs),
            enclosing_prec, PREC_PRODUCT)

    def map_power(self, expr, enclosing_prec, *args, **kwargs):
        # Squares become products, always parenthesized: as a divisor,
        # a / x * x would otherwise parse as (a / x) * x.
        if p.is_constant(expr.exponent) and expr.exponent == 2:
            base = self.rec(expr.base, PREC_PRODUCT, *args, **kwargs)
            return f"({base} * {base})"
        return self.format(
            "pow(%s, %s)",
            self.rec(expr.base, PREC_NONE, *args, **kwargs),
            self.rec(expr.exponent, PREC_NONE, *args, **kwargs))

    def map_logical_not(self, expr, enclosing_prec, *args, **kwargs):
        return self.parenthesize_if_needed(
            "!" + self.rec(expr.child, PREC_UNARY, *args, **kwargs),
            enclosing_prec, PREC_UNARY)

    def map_logical_and(self, expr, enclosing_prec, *args, **kwargs):
        return self.parenthesize_if_needed(
            self.join_rec(" && ", expr.children, PREC_LOGICAL_AND,
                          *args, **kwargs),
            enclosing_prec, PREC_LOGICAL_AND)

    def map_logical_or(self, expr, enclosing_prec, *args, **kwargs):
        return self.parenthesize_if_needed(
            self.join_rec(" || ", expr.children, PREC_LOGICAL_OR,
                          *args, **kwargs),
            enclosing_prec, PREC_LOGICAL_OR)

    def map_if(self, expr, enclosing_prec, *args, **kwargs):
        return "(%s ? %s : %s)" % (
            self.rec(expr.condition, PREC_IF, *args, **kwargs),
            self.rec(expr.then, PREC_IF, *args, **kwargs),
            self.rec(expr.else_, PREC_IF, *args, **kwargs),
        )


class CppScalarSelectMapper(CppExpressionMapper):
    """Converts both arms of a conditional to ``ScalarT``, so that the
    conditional compiles with automatic-differentiation scalars whose
    expression templates give the arms different types. For ``double``
    the conversion leaves every value unchanged.
    """

    def map_if(self, expr, enclosing_prec, *args, **kwargs):
        return "(%s ? ScalarT(%s) : ScalarT(%s))" % (
            self.rec(expr.condition, PREC_IF, *args, **kwargs),
            self.rec(expr.then, PREC_NONE, *args, **kwargs),
            self.rec(expr.else_, PREC_NONE, *args, **kwargs),
        )

# }}}


# {{{ header template

header_tpl = Template("""
#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
%if collision_table is not None:
#include <type_traits>
%endif

// Marks the functions that can run on a device. Empty for a host compiler,
// so existing users of the header are unaffected; define it before
// including this header to use another annotation, such as
// KOKKOS_INLINE_FUNCTION.
#ifndef PYRO_HOST_DEVICE
#if defined(__CUDACC__) || defined(__HIPCC__)
#define PYRO_HOST_DEVICE __host__ __device__
#else
#define PYRO_HOST_DEVICE
#endif
#endif

namespace pyro {

using std::exp;
using std::log;
using std::pow;
using std::sqrt;

template <typename ScalarT = double>
struct ${name}
{
    static constexpr int num_species = ${bandit_mech.num_species};
    static constexpr int num_reactions = ${bandit_mech.num_reactions};
    static constexpr int num_temperatures = ${bandit_mech.num_temp};

    using SpeciesT = std::array<ScalarT, num_species>;
    using Species2T = std::array<SpeciesT, num_species>;
    using ReactionsT = std::array<ScalarT, num_reactions>;
    using TemperaturesT = std::array<ScalarT, num_temperatures>;
    using TemperatureT = ${temperature_type(bandit_mech)};

    static constexpr double one_atm =
        ${float_to_cpp(bandit_mech.namespace.one_atm)};
    static constexpr double gas_constant =
        ${float_to_cpp(bandit_mech.namespace.gas_constant)};
    static constexpr std::array<double, num_species> molecular_weights = {
        ${str_np(bandit_mech.molecular_weights)}
    };
    static constexpr std::array<double, num_species> inv_molecular_weights = {
        ${str_np(1/bandit_mech.molecular_weights)}
    };
    static constexpr std::array<const char*, num_species> species_names = {
        ${", ".join(f'"{name}"' for name in bandit_mech.species_names)}
    };

    static std::string get_species_name(int species_index)
    {
        return species_names.at(species_index);
    }

    static int get_species_index(std::string const &species_name)
    {
        for (int species_index = 0; species_index < num_species; ++species_index)
            if (species_name == species_names[species_index])
                return species_index;
        return -1;
    }

    PYRO_HOST_DEVICE
    static ScalarT get_specific_gas_constant(SpeciesT const &mass_fractions)
    {
        return gas_constant * (
            %for i in range(bandit_mech.num_species):
            + inv_molecular_weights[${i}] * mass_fractions[${i}]
            %endfor
        );
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mixture_molecular_weight(SpeciesT const &mass_fractions)
    {
        return 1.0 / (
            %for i in range(bandit_mech.num_species):
            + inv_molecular_weights[${i}] * mass_fractions[${i}]
            %endfor
        );
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_mole_fractions(SpeciesT const &mass_fractions)
    {
        const ScalarT mix_mol_weight = get_mixture_molecular_weight(mass_fractions);
        SpeciesT mole_fractions;
        %for i in range(bandit_mech.num_species):
        mole_fractions[${i}] =
            inv_molecular_weights[${i}] * mass_fractions[${i}] * mix_mol_weight;
        %endfor
        return mole_fractions;
    }

    PYRO_HOST_DEVICE
    static ScalarT get_density(
        ScalarT pressure, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        return pressure / (${cgm(bandit_mech.pressure_over_density_expr)});
    }

    PYRO_HOST_DEVICE
    static ScalarT get_pressure(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        return density * (${cgm(bandit_mech.pressure_over_density_expr)});
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_concentrations(
        ScalarT density, SpeciesT const &mass_fractions)
    {
        SpeciesT concentrations;
        %for i in range(bandit_mech.num_species):
        concentrations[${i}] =
            density * mass_fractions[${i}] * inv_molecular_weights[${i}];
        %endfor
        return concentrations;
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mass_average_property(
        SpeciesT const &mass_fractions, SpeciesT const &spec_property)
    {
        return (
            %for i in range(bandit_mech.num_species):
            + inv_molecular_weights[${i}] * mass_fractions[${i}]
                * spec_property[${i}]
            %endfor
        );
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_specific_heats_cp_r(TemperatureT const &temperature)
    {
        SpeciesT cp_r;
        %for i, sp_thermo in enumerate(bandit_mech.species_nasa_thermo_polynomials):
        cp_r[${i}] = ${cgm(sp_thermo.cp_poly.expr)};
        %endfor
        return cp_r;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_specific_heats_cv_r(TemperatureT const &temperature)
    {
        SpeciesT cv_r = get_species_specific_heats_cp_r(temperature);
        for (auto &entry : cv_r)
            entry -= 1.0;
        return cv_r;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_enthalpies_rt(TemperatureT const &temperature)
    {
        SpeciesT h_rt;
        %for i, sp_thermo in enumerate(bandit_mech.species_nasa_thermo_polynomials):
        h_rt[${i}] = ${cgm(sp_thermo.enthalpy_poly.expr)};
        %endfor
        return h_rt;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_internal_energies_rt(TemperatureT const &temperature)
    {
        SpeciesT e_rt = get_species_enthalpies_rt(temperature);
        for (auto &entry : e_rt)
            entry -= 1.0;
        return e_rt;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_gibbs_rt(TemperatureT const &temperature)
    {
        SpeciesT g_rt;
        %for i, sp_thermo in enumerate(bandit_mech.species_nasa_thermo_polynomials):
        g_rt[${i}] = ${cgm(sp_thermo.gibbs_poly.expr)};
        %endfor
        return g_rt;
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mixture_specific_heat_cp_mass(
        TemperatureT const &temperature, SpeciesT const &mass_fractions)
    {
        return gas_constant * get_mass_average_property(
            mass_fractions, get_species_specific_heats_cp_r(temperature));
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mixture_specific_heat_cv_mass(
        TemperatureT const &temperature, SpeciesT const &mass_fractions)
    {
        return gas_constant * get_mass_average_property(
            mass_fractions, get_species_specific_heats_cv_r(temperature));
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mixture_enthalpy_mass(
        TemperatureT const &temperature, SpeciesT const &mass_fractions)
    {
        return gas_constant * ${temperature_leading_term(bandit_mech)}
            * get_mass_average_property(
                mass_fractions, get_species_enthalpies_rt(temperature));
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mixture_internal_energy_mass(
        TemperatureT const &temperature, SpeciesT const &mass_fractions)
    {
        return gas_constant * ${temperature_leading_term(bandit_mech)}
            * get_mass_average_property(
                mass_fractions, get_species_internal_energies_rt(temperature));
    }

    %if bandit_mech.num_temp == 1:
    PYRO_HOST_DEVICE
    static ScalarT get_temperature(
        ScalarT enthalpy_or_energy, ScalarT t_guess,
        SpeciesT const &mass_fractions, bool do_energy = false)
    {
        using std::abs;
        constexpr int num_iter = 500;
        constexpr double tol = 1.0e-6;
        ScalarT iter_temp = t_guess;
        for (int iter = 0; iter < num_iter; ++iter) {
            const ScalarT iter_rhs = enthalpy_or_energy - (do_energy
                ? get_mixture_internal_energy_mass(iter_temp, mass_fractions)
                : get_mixture_enthalpy_mass(iter_temp, mass_fractions));
            const ScalarT iter_deriv = -(do_energy
                ? get_mixture_specific_heat_cv_mass(iter_temp, mass_fractions)
                : get_mixture_specific_heat_cp_mass(iter_temp, mass_fractions));
            const ScalarT iter_dt = -iter_rhs / iter_deriv;
            iter_temp += iter_dt;
            if (abs(iter_dt) < tol)
                return iter_temp;
        }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        // Exceptions cannot be thrown on a device.
        // TODO: report non-convergence to the caller of device code.
        return iter_temp;
#else
        throw std::runtime_error("Temperature iteration failed to converge");
#endif
    }

    %endif
    PYRO_HOST_DEVICE
    static ReactionsT get_equilibrium_constants(
        [[maybe_unused]] TemperatureT const &temperature)
    {
        %if bandit_mech.num_reactions:
        const SpeciesT gibbs_rt = get_species_gibbs_rt(temperature);
        %endif
        ReactionsT log_k_eq;
        %for i, expr in enumerate(bandit_mech.equil_constants):
        %if bandit_mech.is_reversible(i):
        log_k_eq[${i}] = ${cgm(expr)};
        %else:
        log_k_eq[${i}] =
            -0.17364695002734 * ${temperature_leading_term(bandit_mech)};
        %endif
        %endfor
        return log_k_eq;
    }

    %if bandit_mech.has_falloff_reactions():
<% num_falloff = len(bandit_mech.falloff_reactions) %>
    using FalloffT = std::array<ScalarT, ${num_falloff}>;

    PYRO_HOST_DEVICE
    static FalloffT get_falloff_rates(
        TemperatureT const &temperature, SpeciesT const &concentrations)
    {
        FalloffT k_high, k_low, falloff_center, reduced_pressure;
        FalloffT falloff_factor, falloff_function, falloff_rate_coefficients;
        <%
            falloff_stages = [
                ("high_rate_expr", "k_high"),
                ("low_rate_expr", "k_low"),
                ("falloff_center", "falloff_center"),
                ("reduced_pressure", "reduced_pressure"),
                ("falloff_factor", "falloff_factor"),
                ("falloff_function", "falloff_function"),
                ("rate_coefficient", "falloff_rate_coefficients"),
            ]
        %>
        %for attribute, target in falloff_stages:
        %for i, falloff in enumerate(bandit_mech.falloff_reactions):
        ${target}[${i}] = ${cgm(getattr(falloff, attribute))};
        %endfor
        %endfor
        return falloff_rate_coefficients;
    }

    %endif
    PYRO_HOST_DEVICE
    static ReactionsT get_fwd_rate_coefficients(
        TemperatureT const &temperature,
        [[maybe_unused]] SpeciesT const &concentrations)
    {
        %if bandit_mech.has_falloff_reactions():
        const FalloffT falloff_rate_coefficients = get_falloff_rates(
            temperature, concentrations);
        %endif
        ReactionsT k_fwd;
        %for i, rate_coeff in enumerate(bandit_mech.rate_coeffs):
        k_fwd[${i}] = ${cgm(rate_coeff.expr)};
        %endfor
        return k_fwd;
    }

    %if bandit_mech.rate_temperature_floor is not None:
    // Kinetics reads every temperature raised to the floor below which
    // its library stops evaluating rates.
    PYRO_HOST_DEVICE
    static TemperatureT get_rate_temperature(TemperatureT const &temperature)
    {
        %if bandit_mech.num_temp == 1:
        return ${cgm(bandit_mech.rate_temperature_exprs[0])};
        %else:
        TemperatureT rate_temperature;
        %for k, expr in enumerate(bandit_mech.rate_temperature_exprs):
        rate_temperature[${k}] = ${cgm(expr)};
        %endfor
        return rate_temperature;
        %endif
    }

    %endif
    PYRO_HOST_DEVICE
    static ReactionsT get_net_rates_of_progress(
        [[maybe_unused]] TemperatureT const &temperature,
        [[maybe_unused]] SpeciesT const &concentrations)
    {
        %if bandit_mech.num_reactions:
        %if bandit_mech.rate_temperature_floor is not None:
        const TemperatureT rate_temperature = get_rate_temperature(temperature);
        %endif
        const ReactionsT k_fwd =
            get_fwd_rate_coefficients(${rate_temperature}, concentrations);
        const ReactionsT log_k_eq = get_equilibrium_constants(${rate_temperature});
        %endif
        ReactionsT r_net;
        %for i, expr in enumerate(bandit_mech.mass_action_rates):
        r_net[${i}] = ${cgm(bandit_mech.at_rate_temperature(expr))};
        %endfor
        return r_net;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_net_production_rates(
        [[maybe_unused]] ScalarT density,
        [[maybe_unused]] TemperatureT const &temperature,
        [[maybe_unused]] SpeciesT const &mass_fractions)
    {
        %if bandit_mech.num_reactions:
        const SpeciesT concentrations = get_concentrations(density, mass_fractions);
        const ReactionsT r_net =
            get_net_rates_of_progress(temperature, concentrations);
        %endif
        SpeciesT omega;
        %for i, expr in enumerate(bandit_mech.species_prod_rates):
        omega[${i}] = ${cgm(expr)};
        %endfor
        return omega;
    }

    %if opts.compute_jacobian:
<% num_variables = 1 + bandit_mech.num_temp + bandit_mech.num_species %>
    using JacobianT = std::array<std::array<ScalarT, ${num_variables}>, num_species>;

    // jacobian[i][j] = d omega[i] / d x[j], with x = [density,
    // temperature[0..num_temperatures), mass_fractions[0..num_species)].
    PYRO_HOST_DEVICE
    static JacobianT get_net_production_rates_jacobian(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        %if bandit_mech.rate_temperature_floor is not None:
        [[maybe_unused]] const TemperatureT rate_temperature =
            get_rate_temperature(temperature);
        %endif
        JacobianT jacobian;
        %for i, row in enumerate(bandit_mech.species_production_rate_jacobian_exprs):
        %for j, entry in enumerate(row):
        jacobian[${i}][${j}] = ${cgm(entry)};
        %endfor
        %endfor
        return jacobian;
    }

    %endif
    %if bandit_mech.has_nonequilibrium_energy_modes():
<% num_vt = len(bandit_mech.pressure_relaxation_time_exprs) %>
    PYRO_HOST_DEVICE
    static SpeciesT get_species_vibrational_energies(TemperatureT const &temperature)
    {
        SpeciesT energies;
        %for i, sp_thermo in enumerate(bandit_mech.species_vib_thermo_expressions):
        energies[${i}] = ${cgm(sp_thermo.energy_expr)};
        %endfor
        return energies;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_vibrational_specific_heats(
        TemperatureT const &temperature)
    {
        SpeciesT specific_heats;
        %for i, sp_thermo in enumerate(bandit_mech.species_vib_thermo_expressions):
        specific_heats[${i}] = ${cgm(sp_thermo.specific_heat_expr)};
        %endfor
        return specific_heats;
    }

    PYRO_HOST_DEVICE
    static std::array<ScalarT, ${num_vt}> get_pressure_relaxation_times(
        TemperatureT const &temperature)
    {
        std::array<ScalarT, ${num_vt}> relaxation_times;
        %for i, expr in enumerate(bandit_mech.pressure_relaxation_time_exprs):
        relaxation_times[${i}] = ${cgm(expr)};
        %endfor
        return relaxation_times;
    }

    PYRO_HOST_DEVICE
    static ScalarT get_vt_energy_transfer_source(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        %if bandit_mech.rate_temperature_floor is not None:
        const TemperatureT rate_temperature = get_rate_temperature(temperature);
        %endif
        [[maybe_unused]] const ScalarT pressure = get_pressure(
            density, ${rate_temperature}, mass_fractions);
        return 0.0
            %for expr in bandit_mech.vt_energy_transfer_exprs:
            + ${cgm(bandit_mech.at_rate_temperature(expr))}
            %endfor
            ;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_translational_rotational_energy(
        TemperatureT const &temperature)
    {
        SpeciesT energies;
        %for i, expr in enumerate(bandit_mech.translational_rotational_energy_exprs):
        energies[${i}] = ${cgm(expr)};
        %endfor
        return energies;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_nasa_polynomial_vibrational_energy(
        TemperatureT const &temperature)
    {
        SpeciesT energies;
        <% vibronic_exprs = bandit_mech.nasa_polynomial_vibrational_energy_exprs %>
        %for i, expr in enumerate(vibronic_exprs):
        energies[${i}] = ${cgm(expr)};
        %endfor
        return energies;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_nasa_polynomial_vibrational_specific_heat(
        TemperatureT const &temperature)
    {
        SpeciesT specific_heats;
        <%
            vibronic_exprs = (
                bandit_mech.nasa_polynomial_vibrational_specific_heat_exprs)
        %>
        %for i, expr in enumerate(vibronic_exprs):
        specific_heats[${i}] = ${cgm(expr)};
        %endfor
        return specific_heats;
    }

    %if bandit_mech.cv_energy_transfer_expr is not None:
    // Chemistry-vibration (CV) transfer: the vibrational energy species
    // carry as they react.
    PYRO_HOST_DEVICE
    static ScalarT get_cv_energy_transfer_source_from_production_rates(
        TemperatureT const &temperature, SpeciesT const &net_production_rates)
    {
        %if bandit_mech.rate_temperature_floor is not None:
        const TemperatureT rate_temperature = get_rate_temperature(temperature);
        %endif
        const SpeciesT vibronic_energies =
            get_nasa_polynomial_vibrational_energy(${rate_temperature});
        return ${cgm(bandit_mech.cv_energy_transfer_expr)};
    }

    PYRO_HOST_DEVICE
    static ScalarT get_cv_energy_transfer_source(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        return get_cv_energy_transfer_source_from_production_rates(
            temperature,
            get_net_production_rates(density, temperature, mass_fractions));
    }

    // Vibrational energy source: VT relaxation plus CV transfer.
    PYRO_HOST_DEVICE
    static ScalarT get_vibrational_energy_source_from_production_rates(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions, SpeciesT const &net_production_rates)
    {
        return get_vt_energy_transfer_source(density, temperature, mass_fractions)
            + get_cv_energy_transfer_source_from_production_rates(
                temperature, net_production_rates);
    }

    PYRO_HOST_DEVICE
    static ScalarT get_vibrational_energy_source(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        return get_vibrational_energy_source_from_production_rates(
            density, temperature, mass_fractions,
            get_net_production_rates(density, temperature, mass_fractions));
    }

    %endif
    %endif
    %if bandit_mech.has_transport():
<%
    transport = bandit_mech.mixture_transport
    heavy = bandit_mech.heavy_temperature
%>
    PYRO_HOST_DEVICE
    static SpeciesT get_transport_mole_fractions(SpeciesT const &mass_fractions)
    {
        SpeciesT mole_fractions = get_mole_fractions(mass_fractions);
        ScalarT total = 0.0;
        for (auto &entry : mole_fractions) {
            entry += ${float_to_cpp(bandit_mech.mole_fraction_tolerance)};
            total += entry;
        }
        for (auto &entry : mole_fractions)
            entry /= total;
        return mole_fractions;
    }

    // Transport matrices are symmetric positive definite, so Gaussian
    // elimination needs no pivoting.
    PYRO_HOST_DEVICE
    static SpeciesT solve_transport_system(Species2T matrix, SpeciesT solution)
    {
        for (int k = 0; k < num_species - 1; ++k) {
            for (int i = k + 1; i < num_species; ++i) {
                const ScalarT multiplier = matrix[i][k] / matrix[k][k];
                for (int j = k + 1; j < num_species; ++j)
                    matrix[i][j] -= multiplier * matrix[k][j];
                solution[i] -= multiplier * solution[k];
            }
        }
        for (int i = num_species - 1; i >= 0; --i) {
            for (int j = i + 1; j < num_species; ++j)
                solution[i] -= matrix[i][j] * solution[j];
            solution[i] /= matrix[i][i];
        }
        return solution;
    }
<%
    table = collision_table
    pairs = collision_integral_pairs(bandit_mech.num_species)
    num_kinds = len(collision_integral_kinds)
    fit_expressions = [
        [getattr(bandit_mech.pair_collision_integral_fits[pair], kind)
         for pair in pairs]
        for kind in collision_integral_kinds
    ]
    if table is not None:
        minimum = float_to_cpp(table.minimum_temperature)
        maximum = float_to_cpp(table.maximum_temperature)
        step = float_to_cpp(table.temperature_step)
        inverse_step = float_to_cpp(1.0 / table.temperature_step)
        num_nodes = table.num_nodes
        last_node = float_to_cpp(num_nodes - 1)
        node_size = num_kinds * len(pairs)
        table_range = "%g K to %g K every %g K" % (
            table.minimum_temperature, table.maximum_temperature,
            table.temperature_step)
        table_shape = "%d nodes x %d kinds x %d pairs" % (
            num_nodes, num_kinds, len(pairs))
%>
    // Collision integrals [kind][pair]: kinds Q11 [m^2], Q22 [m^2] and B*,
    // pairs (i, j), j >= i, row by row.
    static constexpr int num_collision_pairs = ${len(pairs)};
    using CollisionIntegralsT =
        std::array<std::array<ScalarT, num_collision_pairs>, ${num_kinds}>;

    %if table is None:
    PYRO_HOST_DEVICE
    static CollisionIntegralsT get_collision_integrals(
        TemperatureT const &temperature)
    {
        CollisionIntegralsT collision_integrals;
        %for c, row in enumerate(fit_expressions):
        %for k, expr in enumerate(row):
        collision_integrals[${c}][${k}] = ${cgm(expr)};
        %endfor
        %endfor
        return collision_integrals;
    }
    %else:
    using CollisionValuesT =
        std::array<std::array<double, num_collision_pairs>, ${num_kinds}>;

    // Collision integrals at the table nodes, ${table_range},
    // [node][kind][pair], as a function-local constant array. nvcc 12.8 for
    // sm_80 places it in global memory, read through the read-only path.
    // Without relocatable device code each translation unit that uses it in
    // device code carries its own copy.
    PYRO_HOST_DEVICE
    static const double *collision_integral_values()
    {
        static constexpr double values[] = {
            %for node in bandit_mech.collision_integral_values:
            ${", ".join(float_to_cpp(v) for v in node.ravel())},
            %endfor
        };
        static_assert(
            sizeof(values) == ${num_nodes * node_size} * sizeof(double),
            "${table_shape}");
        return values;
    }

    // The value of a scalar, or of an automatic-differentiation scalar
    // that provides val(), to find the table node. ScalarT is double or
    // such a scalar over double (Sacado's Fad types, nested ones included).
    template <typename T>
    PYRO_HOST_DEVICE
    static double collision_table_value(T const &x)
    {
        if constexpr (std::is_arithmetic_v<T>)
            return x;
        else
            return collision_table_value(x.val());
    }

    // The left node of Plato's lookup (coll_int, transport_coll_int_neut.F90)
    // and the interpolation weight, in its operation order: the heavy
    // temperature clamped to the table range, the left node, the weight
    // (Th - T_left) / dT. The position is found in double from the value of
    // the temperature, and the weight is a ScalarT, so in an automatic-
    // differentiation scalar it carries the derivative 1 / dT. Two intended
    // deviations from Plato: the right node is clamped to the last node
    // (Plato reads one entry past its table at Tmax, with weight 0), and a
    // NaN temperature takes node 0 and gives NaN through the weight (Plato's
    // MAX and MIN with NaN are unspecified).
    PYRO_HOST_DEVICE
    static int collision_table_node(
        TemperatureT const &temperature, ScalarT &weight)
    {
        const ScalarT heavy = ${cgm(bandit_mech.heavy_temperature)};
        ScalarT clamped = heavy;
        if (collision_table_value(heavy) < ${minimum})
            clamped = ScalarT(${minimum});
        if (collision_table_value(heavy) > ${maximum})
            clamped = ScalarT(${maximum});
        const double position =
            (collision_table_value(clamped) - ${minimum}) * ${inverse_step};
        const int left = static_cast<int>(
            position >= 0.0
                ? (position <= ${last_node} ? position : ${last_node})
                : 0.0);
        weight =
            (clamped - (${minimum} + static_cast<double>(left) * ${step}))
            * ${inverse_step};
        return left;
    }

    // The collision integrals by linear interpolation in the table. In an
    // automatic-differentiation scalar the derivative is the slope of the
    // node interval [T_k, T_k+1) that holds the heavy temperature, so an
    // interior node takes the interval on its right. Below the table, above
    // it and at its last node the derivative is zero.
    PYRO_HOST_DEVICE
    static CollisionIntegralsT get_collision_integrals(
        TemperatureT const &temperature)
    {
        const double *table = collision_integral_values();
        ScalarT weight;
        const int left = collision_table_node(temperature, weight);
        const int right = left + 1 < ${num_nodes} ? left + 1 : ${num_nodes - 1};
        const double *lower = table + left * ${node_size};
        const double *upper = table + right * ${node_size};
        CollisionIntegralsT collision_integrals;
        for (int kind = 0; kind < ${num_kinds}; ++kind) {
            for (int pair = 0; pair < num_collision_pairs; ++pair) {
                const int entry = kind * num_collision_pairs + pair;
                collision_integrals[kind][pair] =
                    lower[entry] + (upper[entry] - lower[entry]) * weight;
            }
        }
        return collision_integrals;
    }

    // The derivatives of the looked-up integrals in the heavy temperature,
    // exactly those an automatic-differentiation scalar carries through
    // get_collision_integrals: (b - a) / dT of the interval the lookup
    // uses, zero below and above the table, and zero at its last node.
    PYRO_HOST_DEVICE
    static CollisionIntegralsT get_collision_integral_slopes(
        TemperatureT const &temperature)
    {
        const double *table = collision_integral_values();
        ScalarT weight;
        const int left = collision_table_node(temperature, weight);
        const int right = left + 1 < ${num_nodes} ? left + 1 : ${num_nodes - 1};
        const double heavy = collision_table_value(
            ${cgm(bandit_mech.heavy_temperature)});
        const bool outside = heavy < ${minimum} || heavy > ${maximum};
        const double *lower = table + left * ${node_size};
        const double *upper = table + right * ${node_size};
        CollisionIntegralsT slopes;
        for (int kind = 0; kind < ${num_kinds}; ++kind) {
            for (int pair = 0; pair < num_collision_pairs; ++pair) {
                const int entry = kind * num_collision_pairs + pair;
                slopes[kind][pair] = outside
                    ? 0.0 : (upper[entry] - lower[entry]) * ${inverse_step};
            }
        }
        return slopes;
    }

    // Collision integrals as ScalarT from stored double values and slopes:
    // value + slope (Th - value of Th). The value is the stored value
    // exactly, and in an automatic-differentiation scalar the derivative is
    // the slope times that of Th, as get_collision_integrals gives it. For
    // AD scalars only: the rebuilt value does not follow Th, so a caller
    // that takes finite differences in double must look the integrals up
    // again at the perturbed temperature. A temperature that is not finite
    // adds nothing (inf - inf would be NaN), and its slopes are zero. This
    // guard needs IEEE semantics: a build with -ffast-math, -Ofast or
    // -ffinite-math-only must not pass inf (nvcc --use_fast_math keeps it).
    PYRO_HOST_DEVICE
    static CollisionIntegralsT collision_integrals_from_values_and_slopes(
        TemperatureT const &temperature, CollisionValuesT const &values,
        CollisionValuesT const &slopes)
    {
        const ScalarT heavy = ${cgm(bandit_mech.heavy_temperature)};
        const double value = collision_table_value(heavy);
        const ScalarT offset =
            value - value == 0.0 ? ScalarT(heavy - value) : ScalarT(0.0);
        CollisionIntegralsT collision_integrals;
        for (int kind = 0; kind < ${num_kinds}; ++kind)
            for (int pair = 0; pair < num_collision_pairs; ++pair)
                collision_integrals[kind][pair] =
                    values[kind][pair] + slopes[kind][pair] * offset;
        return collision_integrals;
    }
    %endif

    PYRO_HOST_DEVICE
    static Species2T get_species_binary_mass_diffusivities(
        TemperatureT const &temperature)
    {
        %if table is not None:
        const CollisionIntegralsT collision_integrals =
            get_collision_integrals(temperature);
        %endif
        Species2T binary_diffusivities;
        %for i, row in enumerate(transport.inverse_number_density_diffusivities):
        %for j, expr in enumerate(row):
        binary_diffusivities[${i}][${j}] = ${cgm(boltzmann * heavy / expr)};
        %endfor
        %endfor
        return binary_diffusivities;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_effective_diffusivities(
        ScalarT pressure, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        %if table is not None:
        const CollisionIntegralsT collision_integrals =
            get_collision_integrals(temperature);
        %endif
        const SpeciesT mole_fractions = get_transport_mole_fractions(mass_fractions);
        const ScalarT number_density =
            pressure / (${float_to_cpp(boltzmann)} * ${cgm(heavy)});
        SpeciesT diffusivities;
        %for i, expr in enumerate(transport.number_density_effective_diffusivities):
        diffusivities[${i}] = (${cgm(expr)}) / number_density;
        %endfor
        return diffusivities;
    }

<% stefan_maxwell = transport.stefan_maxwell %>
    // Regularized Stefan-Maxwell equations, as Plato solves them for a
    // neutral mixture whose chemical components are its species (grouped or
    // state-to-state levels are not supported). The mole fractions are used
    // as given (no shift), and the binary diffusivities are D_ij times
    // pressure. HEGEL's face flux (NS_NLTE_diff_flux.F90, mass_diff_flux_SM)
    // is this function with: the pressure p_f, the temperatures and the mole
    // fractions averaged over the face stencil (the wall state on a
    // gas-surface-interaction wall face), the mole fractions then shifted by
    // 1e-15 and renormalized, the face gradient of each mole fraction times
    // p_f / (n k T_h), which is 1 for a neutral gas, as gradient (on an
    // anchored gas-surface-interaction wall face, (X_w - X_L) / d_wall), and
    // B_face = p_f * 0.5 * (B_L / p_L + B_R / p_R) from the two face states L
    // and R only (the ghost state on a boundary face), as HEGEL averages the
    // cell D_ij in m^2/s.
    PYRO_HOST_DEVICE
    static SpeciesT get_species_diffusion_fluxes_from_binary_diffusivities(
        TemperatureT const &temperature, SpeciesT const &mole_fractions,
        Species2T const &binary_diffusivities,
        SpeciesT const &mole_fraction_gradients)
    {
        SpeciesT mass_fractions;
        %for i, expr in enumerate(stefan_maxwell.mass_fractions):
        mass_fractions[${i}] = ${cgm(expr)};
        %endfor
        const ScalarT inverse_average_diffusivity =
            ${cgm(stefan_maxwell.inverse_average_diffusivity)};
        Species2T matrix;
        %for i, row in enumerate(stefan_maxwell.matrix):
        %for j, expr in enumerate(row):
        matrix[${i}][${j}] = ${cgm(expr)};
        %endfor
        %endfor
        SpeciesT driving_forces;
        for (int i = 0; i < num_species; ++i)
            driving_forces[i] = -mole_fraction_gradients[i];
        const SpeciesT solution = solve_transport_system(matrix, driving_forces);
        SpeciesT fluxes;
        %for i, expr in enumerate(stefan_maxwell.flux_factors):
        fluxes[${i}] = (${cgm(expr)}) * solution[${i}];
        %endfor
        return fluxes;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_diffusion_fluxes(
        TemperatureT const &temperature, SpeciesT const &mass_fractions,
        SpeciesT const &mole_fraction_gradients)
    {
        return get_species_diffusion_fluxes_from_binary_diffusivities(
            temperature, get_transport_mole_fractions(mass_fractions),
            get_species_binary_mass_diffusivities(temperature),
            mole_fraction_gradients);
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_viscosities(TemperatureT const &temperature)
    {
        %if table is not None:
        const CollisionIntegralsT collision_integrals =
            get_collision_integrals(temperature);
        %endif
        SpeciesT viscosities;
        %for i, expr in enumerate(transport.species_viscosities):
        viscosities[${i}] = ${cgm(expr)};
        %endfor
        return viscosities;
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mixture_viscosity(
        TemperatureT const &temperature, SpeciesT const &mass_fractions)
    {
        %if table is not None:
        const CollisionIntegralsT collision_integrals =
            get_collision_integrals(temperature);
        %endif
        const SpeciesT mole_fractions = get_transport_mole_fractions(mass_fractions);
        Species2T matrix;
        %for i, row in enumerate(transport.viscosity_matrix):
        %for j, expr in enumerate(row):
        matrix[${i}][${j}] = ${cgm(expr)};
        %endfor
        %endfor
        const SpeciesT solution = solve_transport_system(matrix, mole_fractions);
        return 0.0
            %for i in range(bandit_mech.num_species):
            + mole_fractions[${i}] * solution[${i}]
            %endfor
            ;
    }

    PYRO_HOST_DEVICE
    static TemperaturesT get_mixture_thermal_conductivities(
        TemperatureT const &temperature, SpeciesT const &mass_fractions)
    {
        %if table is not None:
        const CollisionIntegralsT collision_integrals =
            get_collision_integrals(temperature);
        %endif
        const SpeciesT mole_fractions = get_transport_mole_fractions(mass_fractions);
        Species2T matrix;
        %for i, row in enumerate(transport.conductivity_matrix):
        %for j, expr in enumerate(row):
        matrix[${i}][${j}] = ${cgm(expr)};
        %endfor
        %endfor
        const SpeciesT solution = solve_transport_system(matrix, mole_fractions);
        TemperaturesT conductivities;
        %for k, expr in enumerate(transport.internal_conductivities):
        conductivities[${k}] = ${cgm(expr)};
        %endfor
        %for i in range(bandit_mech.num_species):
        conductivities[0] += mole_fractions[${i}] * solution[${i}];
        %endfor
        return conductivities;
    }
<% given = bandit_mech.collision_integral_transport %>
    // The functions below take the collision integrals as
    // get_collision_integrals returns them. A* is formed as Q22 / Q11. With
    // the same integrals they give what the functions without the suffix
    // give. They compute each symmetric matrix entry once, and their
    // conditionals convert both arms to ScalarT, so that they compile with
    // automatic-differentiation scalars. The one-call
    // get_mixture_thermal_conductivities keeps its conditionals as they
    // are and does not compile with Sacado's Fad: AD callers use the form
    // below.
    PYRO_HOST_DEVICE
    static Species2T get_species_binary_mass_diffusivities_from_collision_integrals(
        TemperatureT const &temperature,
        CollisionIntegralsT const &collision_integrals)
    {
        Species2T binary_diffusivities;
        %for i, row in enumerate(given.inverse_number_density_diffusivities):
        %for j, expr in enumerate(row):
        %if j < i:
        binary_diffusivities[${i}][${j}] = binary_diffusivities[${j}][${i}];
        %else:
        binary_diffusivities[${i}][${j}] = ${cgm_select(boltzmann * heavy / expr)};
        %endif
        %endfor
        %endfor
        return binary_diffusivities;
    }

    PYRO_HOST_DEVICE
    static ScalarT get_mixture_viscosity_from_collision_integrals(
        TemperatureT const &temperature, SpeciesT const &mass_fractions,
        CollisionIntegralsT const &collision_integrals)
    {
        const SpeciesT mole_fractions = get_transport_mole_fractions(mass_fractions);
        Species2T matrix;
        %for i, row in enumerate(given.viscosity_matrix):
        %for j, expr in enumerate(row):
        %if j < i:
        matrix[${i}][${j}] = matrix[${j}][${i}];
        %else:
        matrix[${i}][${j}] = ${cgm_select(expr)};
        %endif
        %endfor
        %endfor
        const SpeciesT solution = solve_transport_system(matrix, mole_fractions);
        return 0.0
            %for i in range(bandit_mech.num_species):
            + mole_fractions[${i}] * solution[${i}]
            %endfor
            ;
    }

    PYRO_HOST_DEVICE
    static TemperaturesT get_mixture_thermal_conductivities_from_collision_integrals(
        TemperatureT const &temperature, SpeciesT const &mass_fractions,
        CollisionIntegralsT const &collision_integrals)
    {
        const SpeciesT mole_fractions = get_transport_mole_fractions(mass_fractions);
        Species2T matrix;
        %for i, row in enumerate(given.conductivity_matrix):
        %for j, expr in enumerate(row):
        %if j < i:
        matrix[${i}][${j}] = matrix[${j}][${i}];
        %else:
        matrix[${i}][${j}] = ${cgm_select(expr)};
        %endif
        %endfor
        %endfor
        const SpeciesT solution = solve_transport_system(matrix, mole_fractions);
        TemperaturesT conductivities;
        %for k, expr in enumerate(given.internal_conductivities):
        conductivities[${k}] = ${cgm_select(expr)};
        %endfor
        %for i in range(bandit_mech.num_species):
        conductivities[0] += mole_fractions[${i}] * solution[${i}];
        %endfor
        return conductivities;
    }

    %endif
};

}  // namespace pyro
""", strict_undefined=True)

# }}}


def kokkos_include_directory() -> str:
    """:returns: The directory holding ``pyrometheus_kokkos.hpp``, the
    header that maps generated C++ over ``Kokkos::View``s. Add it to the
    include path of a program built against Kokkos.
    """
    import pathlib
    return str(pathlib.Path(__file__).parent / "include")


class CppBanditCodeGenerator(CodeGenerator):
    @staticmethod
    def get_name() -> str:
        return "cpp"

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
                "C++ code generation"
            )

        if opts.compute_jacobian:
            bandit_mech.make_species_production_rate_jacobian()

        return header_tpl.render(
            name=name,
            bandit_mech=bandit_mech,
            opts=opts,
            cgm=CppExpressionMapper(),
            cgm_select=CppScalarSelectMapper(),
            rate_temperature=bandit_mech.rate_temperature_name,
            str_np=str_np,
            float_to_cpp=float_to_cpp,
            boltzmann=transport_boltzmann,
            collision_table=collision_table(bandit_mech),
            collision_integral_kinds=collision_integral_kinds,
            collision_integral_pairs=collision_integral_pairs,
            temperature_type=temperature_type,
            temperature_leading_term=temperature_leading_term,
        ).strip() + "\n"


# vim: foldmethod=marker
