Mechanism Libraries
===================

Pyrometheus 2 reads mechanisms through *Bandit*, a layer that turns the
data of a thermochemistry library into symbolic expressions and renders
them as Python, C++ or Fortran. Three libraries are supported:

.. list-table::
   :header-rows: 1

   * - Library
     - Mechanism
     - Temperatures
     - Ions and electrons
     - Energy exchange
     - Transport
   * - `Cantera <https://cantera.org>`__
     - YAML file
     - one
     - no
     - --
     - no
   * - `Mutation++ <https://github.com/mutationpp/Mutationpp>`__
     - mixture name
     - one or two (``ChemNonEq1T``, ``ChemNonEqTTv``)
     - yes
     - Landau--Teller VT, NASA energy split
     - no
   * - Plato (experimental)
     - mixture and reaction set
     - one, two or three (``empty``, ``TTv``, ``TTvTe``)
     - partial
     - Landau--Teller VT, NASA energy split
     - neutral mixtures

The code generated for each library is checked against that library
itself, in every language, by the test suite.

Plato is not publicly available. ``PlatoMechanism`` is experimental
and needs access to Plato and its database. Its test suites replay
recorded Plato answers, so they run without it. Answers outside the
NASA fits were recorded with Plato's ``python-interface`` branch at
708bc5b plus main's commit 85a9067, which brings the clamp. Eleven
mixture thermal conductivities of air5 above 20000 K were recorded
again that way, as the earlier ones predate that commit.

With Plato's ionized mixtures (``air11``), the generated kinetics leave
the electron out of electron-impact reactions and evaluate their reverse
rates at the heavy temperature; electron energy terms and ionized
transport are not generated. For ions and electrons, use Mutation++.

For neutral mixtures, Plato's transport includes the mass diffusion
fluxes of its regularized Stefan-Maxwell equations, the model HEGEL
uses with ``FLUID_MASS_DIFF = STEFAN_MAXWELL``.
``get_species_diffusion_fluxes(temperature, mass_fractions,
mole_fraction_gradients)`` returns them in kg/(m^2 s), driven by the
mole-fraction gradients only (no pressure or thermal diffusion). Like
the other transport functions, it adds Plato's tolerance (1e-14) to every
mole fraction and renormalizes. The Stefan-Maxwell matrix is regularized
with the mass conservation constraint, so the fluxes sum to zero when
the gradients do. Both functions hold for mixtures whose chemical
components are the species: Plato's grouped and state-to-state levels
(the second branch of ``get_lev_diff_flux``) and its ionized
(ambipolar) system are not ported.

``get_species_diffusion_fluxes_from_binary_diffusivities`` uses the mole
fractions as given, with no shift, and the binary diffusivities B_ij
(D_ij times pressure), so that a flow solver can supply its own face
values. HEGEL's face flux (``mass_diff_flux_SM`` in
NS_NLTE_diff_flux.F90) is this function with:

- the pressure p_f, the temperatures and the mole fractions averaged over
  the face stencil (``side%avg``, ``avg_3d_fem`` in three dimensions,
  face_grad_avg_3d_fem.F90), or the wall state on a
  gas-surface-interaction wall face.
- those mole fractions shifted by 1e-15 and renormalized (``comp_tol``,
  fluid_model_nlte_utils.F90).
- as mole-fraction gradients, the face gradient of each mole fraction
  (``side%norm_gradient``) times p_f / (n k T_h), which is 1 for a
  neutral gas, or on an anchored gas-surface-interaction wall face the
  one-sided difference (X_w - X_L) / d_wall.
- B_face = p_f 0.5 (B_L / p_L + B_R / p_R) from the two face states L and
  R only, as HEGEL averages the cell D_ij in m^2/s. On a boundary face R
  is the ghost state, whose D_ij HEGEL computes from the ghost state
  (``map_phys_from_prim`` in NS_NLTE_var.F90, through
  ``nlte_library_get_transp_coeff``).

With the same inputs, the fluxes agree with Plato's solver to 1e-16 to
5e-16 of the largest flux. ``get_species_diffusion_fluxes`` differs from
it by about 1e-14 at Plato's collision-integral table nodes (its shift is
1e-14, HEGEL's 1e-15) and by up to 6.5e-5 between them. That difference
comes from the binary diffusivities: Plato interpolates its
collision-integral tables linearly in temperature
(transport_coll_int_neut.F90, ``coll_int``), while bandit evaluates the
fits, and the two D_ij differ by 7.8e-5 at 1025 K and 1.8e-6 at 7525 K
but by 4e-16 or less on the nodes. The parity tests of the fits use
table nodes only.

Plato reads the range and step of its collision-integral tables from
the mixture file (TMIN_COLL_INT, TMAX_COLL_INT, DT_COLL_INT, by default
200 K, 100200 K and 50 K, transport_data.F90, reported by Plato's Python
interface, ``plato.Thermochemistry.collision_integral_table_range()``), and ``coll_int`` clamps the heavy
temperature to that range before it interpolates (``apply_bound``),
below the lowest and above the highest table temperature. bandit
evaluates its fits at the actual temperature, so the two differ outside
the range. Measured with live Plato for air5 TTv with the default
range, N2-O2 air and p = 1e5 Pa, the relative differences are:

- at 100 K: binary diffusivities 28%, diffusion fluxes 27%, viscosity
  26%, translational-rotational conductivity 26%, vibrational
  conductivity 27%.
- at 150 K: about 12% for each of these.
- at 199 K: 0.22% for each of these.

Mixtures with a lower TMAX_COLL_INT (for example 40000 K) also
differ above it.

Collision-integral tables
-------------------------

``PlatoMechanism(..., collision_integral_table=True)`` makes the
generated transport use Plato's table instead of the fits: the fits are
evaluated once at Plato's nodes (range and step from
``collision_integral_table_range()``), and the generated
``get_collision_integrals(temperature)`` clamps the heavy temperature to
the table range and interpolates linearly, in the operations and order
of ``coll_int``. Every transport function then reads its collision
integrals from it. The integrals match Plato's to 4.4e-16 at and between
the nodes of the recorded air5 states, against up to 2e-3 for the fits
between nodes. A
:class:`~pyrometheus.bandit.collision_integral_table.CollisionIntegralTable`
in place of *True* sets another range and step. The table is generated
for Python and C++. Fortran generation refuses it, and so does a
mechanism without generated transport.

The lookup deviates from Plato in two cases, on purpose. At the last
node Plato reads one entry past its table with weight 0, and the lookup
clamps the right node to the last node instead, which gives the same
value. A NaN temperature takes node 0 and gives NaN through the
interpolation weight, where Plato's ``MAX`` and ``MIN`` with NaN are
unspecified.

Derivatives. The looked-up integrals are piecewise linear in the heavy
temperature, so their derivative jumps at every node (every 50 K by
default). In an automatic-differentiation scalar the derivative is the
slope of the interval [T_k, T_k+1) that holds the temperature: an
interior node takes the interval on its right, and the derivative is
zero below the table, above it and at its last node, where the
temperature is clamped. ``get_collision_integral_slopes(temperature)``
returns these slopes in the layout of ``get_collision_integrals``. In
C++, ``collision_integrals_from_values_and_slopes(temperature, values,
slopes)`` rebuilds the integrals as ``ScalarT`` from stored ``double``
values and slopes (value + slope (Th - value of Th)), so that a caller
that keeps the integrals between kernels gets the same derivatives as
the lookup. It serves automatic-differentiation scalars only: the
rebuilt value does not follow the temperature, so a caller that takes
finite differences in double looks the integrals up again at the
perturbed temperature. A temperature that is not finite adds no offset,
so the rebuilt integrals stay finite at an infinite temperature. This
guard needs IEEE semantics: a build with -ffast-math, -Ofast or
-ffinite-math-only must not pass inf (nvcc --use_fast_math keeps it).
Slopes exist only with a table, whose lookup is
piecewise linear. With the fits, an automatic-differentiation scalar
through ``get_collision_integrals`` gives the derivative.

The C++ lookup finds the node from the value of the temperature. An
automatic-differentiation ``ScalarT`` must provide ``val()``, as
Sacado's Fad types do, nested ones included. The table and the
interpolation are in ``double``. The functions return ``std::array``
values and are marked only with ``PYRO_HOST_DEVICE``. pyrometheus has no
macro that forces inlining.

C++ holds the table as a function-local constant array, 0.72 MB for
air5 (2001 nodes, 3 kinds, 15 pairs). For an A100 build, nvcc 12.8
(sm_80, through Kokkos 5.2.1's nvcc_wrapper) places it in global memory,
read through the read-only path, with no constant-memory section, as
checked with ptxas and the SASS of a hegel-gpus build on Anvil. Without
relocatable device code each translation unit that uses it in device
code carries its own copy. The cost of the lookup depends on where the
rows of neighbouring cells fall, which is to be measured on the A100.

Each table entry is a fit evaluated in double precision. When it builds
the table, the mechanism measures the relative error of every entry
against the same fit expression in 40-digit mpmath
(:func:`~pyrometheus.bandit.collision_integral_table.entry_errors`) and
refuses the table if the largest error of a kind exceeds an a priori
bound of the fit form. The bound counts the rounded operations of the
fit, with interval enclosures of every intermediate on each table
interval
(:func:`~pyrometheus.bandit.collision_integral_table.entry_error_counts`).
For the Laricchiuta fits of air5 on Plato's default table, with the
pair parameters they were counted with (recorded as a SHA-256 digest of
the parameters, ``laricchiuta_count_parameters``), it is 60 u
for Q11 and Q22 and 440 u for B* (u = 2^-53), where the measured errors
are 7.3 u, 5.7 u and 34 u. These counts hold for that mixture, those
parameters and that table only. For any other the mechanism refuses a table unless
``collision_integral_entry_error_counts`` is passed, or ``"compute"`` to
count it when the table is built (minutes for a full table). A
numerically less stable form of the same fits is refused. A change of
the fit form needs a new count: the test suite reruns the count on a
subset of the intervals and fails if the fixed bound is below it.

Whether or not a table is used, the generated code also has transport
functions that take the collision integrals as input, so that a caller
can compute them in one kernel and apply the mixture rules in another:

- ``get_collision_integrals(temperature)``: Q11 [m^2], Q22 [m^2] and B*
  of every pair, ``[kind][pair]``, pairs (i, j) with j >= i, row by row.
  Without a table it evaluates the fits.
- ``get_species_binary_mass_diffusivities_from_collision_integrals(
  temperature, collision_integrals)``
- ``get_mixture_viscosity_from_collision_integrals(temperature,
  mass_fractions, collision_integrals)``
- ``get_mixture_thermal_conductivities_from_collision_integrals(
  temperature, mass_fractions, collision_integrals)``

They form A* as Q22 / Q11, as Plato does. With the integrals that
``get_collision_integrals`` returns, they give what the functions without
the suffix give: the same values with a table, and within 1e-14 with the
fits, whose A* is formed from the reduced integrals. In C++ they compute
each symmetric matrix entry once, and their conditionals convert both
arms to ``ScalarT``, so that they compile with Sacado's Fad types, the
thermal conductivities included. The one-call
``get_mixture_thermal_conductivities`` keeps its conditionals as
generated before and does not compile with Fad: automatic-differentiation
callers use the ``_from_collision_integrals`` form. Switching the
one-call form changes the default generated C++ text and is left open.

.. automodule:: pyrometheus.bandit.collision_integral_table

Building a mechanism
--------------------

Each library has its own mechanism class, and
:func:`pyrometheus.bandit.load_mechanism` builds any of them by name:

.. code-block:: python

    from pyrometheus.bandit import load_mechanism
    from pyrometheus.bandit.impl.cantera import CanteraMechanism
    from pyrometheus.bandit.impl.mutation import MutationMechanism

    sandiego = CanteraMechanism("sandiego.yaml", phase="gas")
    air = MutationMechanism("air_11", state_model="ChemNonEqTTv",
                            thermo_database="NASA-9")
    same_air = load_mechanism("mutation", "air_11",
                              state_model="ChemNonEqTTv")

``CanteraMechanism`` also accepts a :class:`cantera.Solution`.
Mutation++ must include the Python bindings added in
`mutationpp/Mutationpp#341 <https://github.com/mutationpp/Mutationpp/pull/341>`__.

.. autofunction:: pyrometheus.bandit.load_mechanism

Generating code
---------------

From Python, generate source for a mechanism, or a ready-to-use Python
class:

.. code-block:: python

    import numpy as np
    import pyrometheus as pyro
    from pyrometheus.codegen.cpp_bandit import CppBanditCodeGenerator

    gas = pyro.get_thermochem_class(air)(np)
    header = CppBanditCodeGenerator.generate("air", air)

From the command line, ``--library`` selects how the mechanism is read::

    python -m pyrometheus --language python --mechanism sandiego.yaml \
        --phase gas --name sandiego --output sandiego.py
    python -m pyrometheus --language cpp --library mutation \
        --mechanism air_11 --state-model ChemNonEqTTv \
        --name air --output air.hpp

Generated C++ is a header-only, C++17 ``pyro::<name><ScalarT>`` struct
of static functions on ``std::array``. Generated Fortran is a module
whose functions run inside loops, offloadable with directives.

Multi-temperature mechanisms
----------------------------

Wherever a function takes ``temperature``, a mechanism with several
temperatures takes all of them as an array: the heavy-particle
temperature first, then the vibrational one and, for Plato's ``TTvTe``,
the electron one. This includes ``get_pressure`` and
``get_density``, where the electrons' partial pressure follows the
electron temperature.

Two-temperature mechanisms also generate the energy-exchange terms an
adiabatic reactor needs: ``get_vt_energy_transfer_source``,
``get_pressure_relaxation_times``, and the NASA energy split into
``get_translational_rotational_energy`` at the heavy temperature and
``get_nasa_polynomial_vibrational_energy`` (with its specific heat) at
the vibrational one. ``examples/postshock_relax`` integrates isothermal
and adiabatic post-shock relaxation with them.

Mechanisms read from Plato follow three more of its rules. Kinetics and
energy transfer read every temperature raised to Plato's rate floor,
which ``get_rate_temperature`` returns. The floor is the ``TMIN_RATE``
of the mixture file, or 350 K when the file sets none.
``get_cv_energy_transfer_source`` gives the vibronic energy that species
carry as they react, and ``get_vibrational_energy_source`` the sum of it
and the VT term, which is Plato's vibrational source for neutral
mixtures. Both have a ``_from_production_rates`` form that takes the
net production rates a caller already holds. They are not generated for
mixtures with ions or electrons, whose kinetics bandit does not yet
match, and whose vibrational source in Plato also carries the energy of
electron-impact reactions. Outside the NASA fits, Cp stays at its value
at the nearest bound, h continues from it linearly in T and s linearly
in ln T. Plato does the same since its main branch commit 85a9067, so
checking these functions against a live Plato needs that commit or a
later one. Plato's ``python-interface`` branch at 708bc5b predates it.

Coming from Pyrometheus 1
-------------------------

The ``python``, ``cpp`` and ``fortran`` generators are now Bandit's. The
1.x generators remain, deprecated, as ``python-legacy``, ``cpp-legacy``
and ``fortran-legacy``, and read Cantera mechanisms only.
``pyrometheus.get_thermochem_class`` and
``pyrometheus.generate`` still accept a :class:`cantera.Solution`,
through the 1.x generator and with a :class:`DeprecationWarning`; pass
``CanteraMechanism(solution)`` to use Bandit instead.
