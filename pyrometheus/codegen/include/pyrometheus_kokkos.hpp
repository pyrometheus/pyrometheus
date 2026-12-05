#pragma once

// Maps the per-cell functions that Pyrometheus generates in C++ over
// Kokkos::Views, one cell per thread:
//
//     pyro::kokkos::cell_view<mech_t::SpeciesT> rates("rates", num_cells);
//     pyro::kokkos::map_cells<&mech_t::get_net_production_rates>(
//         rates, density, temperature, mass_fractions);
//
// Each argument is a view or a plain scalar, which is broadcast to every
// cell. An array parameter (std::array or Kokkos::Array, whichever
// PYRO_ARRAY names) reads from a view with one more rank (and an array of
// arrays from one with two more); a scalar parameter
// from a rank-1 view. The first extent of every view is the cell index.
//
// Include this header before the generated one, or define
// PYRO_HOST_DEVICE as KOKKOS_INLINE_FUNCTION before either, so that the
// generated functions are callable from the Kokkos backend in use.

#include <Kokkos_Core.hpp>

#ifndef PYRO_HOST_DEVICE
#define PYRO_HOST_DEVICE KOKKOS_INLINE_FUNCTION
#endif

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace pyro::kokkos {

// {{{ element types

template <class T>
struct is_std_array : std::false_type {};

template <class T, std::size_t N>
struct is_std_array<std::array<T, N>> : std::true_type {};

// Generated code built with PYRO_ARRAY = Kokkos::Array.
template <class T, std::size_t N>
struct is_std_array<Kokkos::Array<T, N>> : std::true_type {};

template <class T>
inline constexpr bool is_std_array_v = is_std_array<T>::value;

// The data type of the View that stores one T per cell: T*, T*[N] or,
// for an array of arrays, T*[N][M] (Kokkos reads the extents off the
// array type that wraps the pointer).
template <class T>
struct view_data { using type = T *; };

template <class T, std::size_t N>
struct view_data<std::array<T, N>>
{
    using type = typename view_data<T>::type[N];
};

template <class T, std::size_t N>
struct view_data<Kokkos::Array<T, N>>
{
    using type = typename view_data<T>::type[N];
};

template <class T, class Space = Kokkos::DefaultExecutionSpace>
using cell_view = Kokkos::View<typename view_data<T>::type, Space>;

template <class Function>
struct function_traits;

template <class R, class... Args>
struct function_traits<R (*)(Args...)>
{
    using result = R;
    using arguments = std::tuple<Args...>;
};

template <auto Function>
using result_type = typename function_traits<decltype(Function)>::result;

template <auto Function, class Space = Kokkos::DefaultExecutionSpace>
using result_view = cell_view<result_type<Function>, Space>;

// }}}

namespace detail {

// {{{ gather and scatter

// Reads the T at *cell* from *view*, whose trailing indices *indices*
// have been fixed by the enclosing arrays.
template <class T, class View, class... Indices>
KOKKOS_INLINE_FUNCTION T gather(View const &view, int cell, Indices... indices)
{
    if constexpr (is_std_array_v<T>) {
        T array;
        for (std::size_t i = 0; i < array.size(); ++i)
            array[i] = gather<typename T::value_type>(
                view, cell, indices..., static_cast<int>(i));
        return array;
    } else {
        return view(cell, indices...);
    }
}

template <class T, class View, class... Indices>
KOKKOS_INLINE_FUNCTION void scatter(
    View const &view, int cell, T const &value, Indices... indices)
{
    if constexpr (is_std_array_v<T>) {
        for (std::size_t i = 0; i < value.size(); ++i)
            scatter(view, cell, value[i], indices..., static_cast<int>(i));
    } else {
        view(cell, indices...) = value;
    }
}

// An argument is a view, or else a value that every cell shares.
template <class T, class Argument>
KOKKOS_INLINE_FUNCTION std::decay_t<T> argument_at(
    Argument const &argument, int cell)
{
    if constexpr (Kokkos::is_view<Argument>::value)
        return gather<std::decay_t<T>>(argument, cell);
    else
        return argument;
}

// }}}

// {{{ the kernel

// Holds the arguments, which are of different types, so that a kernel
// can capture them by value on a device (std::tuple is not usable there).
template <std::size_t Index, class Argument>
struct leaf { Argument value; };

template <class Indices, class... Arguments>
struct pack;

template <std::size_t... Indices, class... Arguments>
struct pack<std::index_sequence<Indices...>, Arguments...>
    : leaf<Indices, Arguments>...
{
    KOKKOS_INLINE_FUNCTION pack(Arguments const &...arguments)
        : leaf<Indices, Arguments>{arguments}... {}
};

template <std::size_t Index, class Argument>
KOKKOS_INLINE_FUNCTION Argument const &get(leaf<Index, Argument> const &item)
{
    return item.value;
}

template <auto Function, class Parameters, class Output, class Pack,
          class Indices>
struct cell_kernel;

template <auto Function, class... Parameters, class Output, class Pack,
          std::size_t... Indices>
struct cell_kernel<Function, std::tuple<Parameters...>, Output, Pack,
                   std::index_sequence<Indices...>>
{
    Output output;
    Pack arguments;

    KOKKOS_INLINE_FUNCTION void operator()(int cell) const
    {
        scatter(output, cell, Function(
            argument_at<Parameters>(get<Indices>(arguments), cell)...));
    }
};

// }}}

}  // namespace detail

/// Evaluates *Function*, a generated per-cell function, in every cell:
/// ``output(cell) = Function(arguments(cell)...)``. Runs in the execution
/// space of *output*, and returns without waiting for it to finish.
template <auto Function, class Output, class... Arguments>
void map_cells(Output const &output, Arguments const &...arguments)
{
    using parameters = typename function_traits<decltype(Function)>::arguments;
    static_assert(std::tuple_size_v<parameters> == sizeof...(Arguments),
                  "one argument per parameter of the mapped function");
    using indices = std::index_sequence_for<Arguments...>;
    using pack = detail::pack<indices, Arguments...>;
    using kernel = detail::cell_kernel<Function, parameters, Output, pack,
                                       indices>;

    Kokkos::parallel_for(
        "pyrometheus::map_cells",
        Kokkos::RangePolicy<typename Output::execution_space>(
            0, output.extent(0)),
        kernel{output, pack(arguments...)});
}

}  // namespace pyro::kokkos
