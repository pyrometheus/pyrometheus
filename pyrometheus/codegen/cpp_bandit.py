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
    _boltzmann as transport_boltzmann
)

from . import CodeGenerator, CodeGenerationOptions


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

# }}}


# {{{ ionized two-temperature source

# The electron terms of the vibrational energy source of an ionized
# mixture (the electron temperature is the vibrational one): the energy
# of electron-impact reactions, the electron-heavy transfer (TE) with its
# electron-neutral table, and the sources that add them to VT and CV.
# Rendered into the header template only for such a mechanism.
ionized_source_tpl = Template("""
    PYRO_HOST_DEVICE
    static SpeciesT get_net_production_rates_from_rates_of_progress(
        [[maybe_unused]] ReactionsT const &r_net)
    {
        SpeciesT omega;
        %for i, expr in enumerate(bandit_mech.species_prod_rates):
        omega[${i}] = ${cgm(expr)};
        %endfor
        return omega;
    }

    // The energy that electron-impact reactions take from the electrons.
    PYRO_HOST_DEVICE
    static ScalarT get_electron_impact_energy_source(
        [[maybe_unused]] ReactionsT const &r_net)
    {
        %if bandit_mech.electron_impact_energy_expr is not None:
        return ${cgm(bandit_mech.electron_impact_energy_expr)};
        %else:
        return 0.0;
        %endif
    }

<%
    te = bandit_mech.electron_heavy_energy_transfer
    at_rate = bandit_mech.at_rate_temperature
%>
    %if te is not None:
<%
    num_nodes = te.num_table_nodes
    last_node = num_nodes - 1
    minimum = float_to_cpp(te.table_minimum)
    maximum = float_to_cpp(te.table_maximum)
    inverse_step = float_to_cpp(te.table_inverse_step)
    step = float_to_cpp(te.table_step)
    reduced_minimum = float_to_cpp(te.reduced_temperature_minimum)
%>
    using ElectronNeutralT = std::array<ScalarT, ${te.num_electron_neutral}>;

    // The value of a scalar, also of an automatic-differentiation one.
    template <typename T>
    PYRO_HOST_DEVICE
    static double electron_table_value(T const &x)
    {
        if constexpr (std::is_arithmetic_v<T>)
            return x;
        else
            return electron_table_value(x.val());
    }

    // Plato's electron-neutral Q(1,1) table [m^2], one row of nodes per
    // interaction (Q_11_table, transport_data.F90).
    PYRO_HOST_DEVICE
    static const double *electron_neutral_q11_values()
    {
        static constexpr double values[${te.num_electron_neutral * num_nodes}] = {
            %for row in te.electron_neutral_q11_table:
            ${", ".join(float_to_cpp(value) for value in row)},
            %endfor
        };
        return values;
    }

    // Linear in the table at the electron temperature clamped to the
    // table (get_electron_heavy_relax_freq, transport_function.F90:
    // 188-205). The node is found from the value of the temperature, so
    // an automatic-differentiation scalar carries the slope of its node
    // interval. Two intended deviations from Plato: the right node is
    // held at the last node (Plato reads one entry past its table at the
    // top, with weight 0), and a NaN temperature takes node 0.
    PYRO_HOST_DEVICE
    static ElectronNeutralT get_electron_neutral_collision_integrals(
        TemperatureT const &temperature)
    {
        const double *table = electron_neutral_q11_values();
        const ScalarT electron = ${cgm(te.electron_temperature)};
        ScalarT clamped = electron;
        if (electron_table_value(electron) < ${minimum})
            clamped = ScalarT(${minimum});
        if (electron_table_value(electron) > ${maximum})
            clamped = ScalarT(${maximum});
        const double position =
            (electron_table_value(clamped) - ${minimum}) * ${inverse_step};
        int left = 0;
        if (position >= 0.0)
            left = static_cast<int>(position);
        if (left > ${last_node})
            left = ${last_node};
        int right = left + 1;
        if (right > ${last_node})
            right = ${last_node};
        const ScalarT weight =
            (clamped - (${minimum} + static_cast<double>(left) * ${step}))
            * ${inverse_step};
        ElectronNeutralT q11;
        %for k in range(te.num_electron_neutral):
        q11[${k}] = table[${k * num_nodes} + left]
            + (table[${k * num_nodes} + right] - table[${k * num_nodes} + left])
            * weight;
        %endfor
        return q11;
    }

    // Elastic energy transfer between free electrons and heavy particles,
    // 3/2 kB ne (Th - Te) nu_eh (add_Omega_TE, transfer_te.F90:57-77), at
    // the rate temperatures (kinetics_source.F90:556-564).
    PYRO_HOST_DEVICE
    static ScalarT get_electron_heavy_energy_transfer_source(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        %if bandit_mech.rate_temperature_floor is not None:
        const TemperatureT rate_temperature = get_rate_temperature(temperature);
        %endif
        const ScalarT pressure = get_pressure(
            density, ${rate_temperature}, mass_fractions);
        const ScalarT mixture_molecular_weight =
            ${cgm(at_rate(te.mixture_molecular_weight))};
        SpeciesT mole_fractions;
        %for i, expr in enumerate(te.mole_fractions):
        mole_fractions[${i}] = ${cgm(at_rate(expr))};
        %endfor
        const ScalarT tolerant_sum_inverse =
            ${cgm(at_rate(te.tolerant_sum_inverse))};
        SpeciesT tolerant_mole_fractions;
        %for i, expr in enumerate(te.tolerant_mole_fractions):
        tolerant_mole_fractions[${i}] = ${cgm(at_rate(expr))};
        %endfor
        const ScalarT number_density =
            ${cgm(at_rate(te.number_density))};
        const ElectronNeutralT electron_neutral_q11 =
            get_electron_neutral_collision_integrals(${rate_temperature});
        // min(Ds0, cap) and max(Tse, TS_MIN) of Plato with a branch on
        // the value, not a conditional expression on ScalarT
        const ScalarT unbounded_debye_length =
            ${cgm(at_rate(te.unbounded_debye_length))};
        const ScalarT debye_length_cap =
            ${cgm(at_rate(te.debye_length_cap))};
        ScalarT debye_length = unbounded_debye_length;
        if (debye_length_cap < unbounded_debye_length)
            debye_length = debye_length_cap;
        const ScalarT unbounded_reduced_temperature =
            ${cgm(at_rate(te.unbounded_reduced_temperature))};
        ScalarT reduced_temperature = unbounded_reduced_temperature;
        if (unbounded_reduced_temperature < ${reduced_minimum})
            reduced_temperature = ScalarT(${reduced_minimum});
        const ScalarT log_reduced_temperature =
            ${cgm(at_rate(te.log_reduced_temperature))};
        const ScalarT electron_ion_q11 =
            ${cgm(at_rate(te.electron_ion_q11))};
        const ScalarT relaxation_frequency =
            ${cgm(at_rate(te.relaxation_frequency))};
        return ${cgm(at_rate(te.source))};
    }

    %endif
    // Vibrational energy source of an ionized mixture, in Plato's order
    // (get_source_mt_sts, kinetics_source.F90:534-564): the energy of
    // electron-impact reactions, VT, CV, then TE.
    PYRO_HOST_DEVICE
    static ScalarT get_vibrational_energy_source_from_rates_of_progress(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions, ReactionsT const &r_net,
        SpeciesT const &net_production_rates)
    {
        return get_electron_impact_energy_source(r_net)
            + get_vt_energy_transfer_source(density, temperature, mass_fractions)
            + get_cv_energy_transfer_source_from_production_rates(
                temperature, net_production_rates)
            %if te is not None:
            + get_electron_heavy_energy_transfer_source(
                density, temperature, mass_fractions)
            %endif
            ;
    }

    // The same, with the rates of progress evaluated again.
    PYRO_HOST_DEVICE
    static ScalarT get_vibrational_energy_source_from_production_rates(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions, SpeciesT const &net_production_rates)
    {
        return get_vibrational_energy_source_from_rates_of_progress(
            density, temperature, mass_fractions,
            get_net_rates_of_progress(
                temperature, get_concentrations(density, mass_fractions)),
            net_production_rates);
    }

    PYRO_HOST_DEVICE
    static ScalarT get_vibrational_energy_source(
        ScalarT density, TemperatureT const &temperature,
        SpeciesT const &mass_fractions)
    {
        const ReactionsT r_net = get_net_rates_of_progress(
            temperature, get_concentrations(density, mass_fractions));
        return get_vibrational_energy_source_from_rates_of_progress(
            density, temperature, mass_fractions, r_net,
            get_net_production_rates_from_rates_of_progress(r_net));
    }
""", strict_undefined=True)

# }}}


# {{{ header template

header_tpl = Template("""
#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
%if bandit_mech.electron_heavy_energy_transfer is not None:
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
    %if bandit_mech.species_charges is not None:
    // Charges in units of the elementary charge.
    static constexpr std::array<int, num_species> species_charges = {
        ${", ".join(str(int(z)) for z in bandit_mech.species_charges)}
    };
    %endif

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

    %if bandit_mech.electron_gibbs_rt_exprs is not None:
    // Every species' Gibbs energy at the electron temperature, which the
    // equilibrium constants of the electron-temperature reactions read.
    PYRO_HOST_DEVICE
    static SpeciesT get_species_gibbs_rt_at_electron_temperature(
        TemperatureT const &temperature)
    {
        SpeciesT g_rt;
        %for i, expr in enumerate(bandit_mech.electron_gibbs_rt_exprs):
        g_rt[${i}] = ${cgm(expr)};
        %endfor
        return g_rt;
    }

    %endif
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
        %if bandit_mech.electron_gibbs_rt_exprs is not None:
        const SpeciesT electron_gibbs_rt =
            get_species_gibbs_rt_at_electron_temperature(temperature);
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

    %if not bandit_mech.has_electron_energy_terms:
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

    %else:
${ionized_source_tpl.render(
    bandit_mech=bandit_mech, cgm=cgm, rate_temperature=rate_temperature,
    float_to_cpp=float_to_cpp)}
    %endif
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

    PYRO_HOST_DEVICE
    static Species2T get_species_binary_mass_diffusivities(
        TemperatureT const &temperature)
    {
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
        const SpeciesT mole_fractions = get_transport_mole_fractions(mass_fractions);
        const ScalarT number_density =
            pressure / (${float_to_cpp(boltzmann)} * ${cgm(heavy)});
        SpeciesT diffusivities;
        %for i, expr in enumerate(transport.number_density_effective_diffusivities):
        diffusivities[${i}] = (${cgm(expr)}) / number_density;
        %endfor
        return diffusivities;
    }

    PYRO_HOST_DEVICE
    static SpeciesT get_species_viscosities(TemperatureT const &temperature)
    {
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
            rate_temperature=bandit_mech.rate_temperature_name,
            str_np=str_np,
            float_to_cpp=float_to_cpp,
            boltzmann=transport_boltzmann,
            temperature_type=temperature_type,
            temperature_leading_term=temperature_leading_term,
            ionized_source_tpl=ionized_source_tpl,
        ).strip() + "\n"


# vim: foldmethod=marker
