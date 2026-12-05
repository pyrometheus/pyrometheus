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
mole-fraction gradients only (no pressure or thermal diffusion). The
Stefan-Maxwell matrix is regularized with the mass conservation
constraint, so the fluxes sum to zero when the gradients do.
``get_species_diffusion_fluxes_from_binary_diffusivities`` takes the
mole fractions as given, with no floor, and the binary diffusivities
B_ij (D_ij times pressure), so that a flow solver can apply its own floor
and face averages. HEGEL's face flux is this function with the face mole
fractions floored at 1e-15 and, as HEGEL averages the cell D_ij in
m^2/s, B_face = p_f 0.5 (B_L / p_L + B_R / p_R). Both functions hold for
mixtures whose chemical components are the species: Plato's grouped and
state-to-state levels and its ionized (ambipolar) system are not ported.

With the same inputs, the fluxes agree with Plato's solver to 1e-16 to
5e-16 of the largest flux. ``get_species_diffusion_fluxes`` differs from
it by about 1e-14 at Plato's collision-integral table nodes (its
mole-fraction floor is 1e-14, HEGEL's 1e-15) and by up to 6.5e-5 between
nodes, where Plato interpolates its tables linearly and bandit evaluates
the fits. The parity tests use table nodes only.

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
