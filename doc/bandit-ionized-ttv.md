# Ionized two-temperature mixtures from Plato in bandit (design)

Scope: Plato mechanisms with free electrons and singly charged cations in the
two-temperature model `TTv` (nitrogen5, air11 with air11_park93), where the
electron temperature is the vibrational temperature, `Te = Tv`. bandit generates
the source of the conservation equations, as Plato's `get_source` forms it in
its NASA build: the species mass production rates and the source of the
vibrational energy equation. It does not generate a third temperature (`TTvTe`),
the source Jacobian of these terms, or transport for charged species. The
electron kinetics (the first three rows of the table below) holds for any
electron temperature, so the one-temperature and `TTvTe` mechanisms get it too.

References are Plato 8ba78a2d (`src/`, NASA build, `PLATO_HAVE_NASA_POLY`,
no cache). The Python interface used for the parity tests (python-interface
708bc5b) evaluates the same source inside the NASA fit range.

## 1. What bandit gets

| Term | Plato | bandit |
|---|---|---|
| Rate temperatures | every temperature raised to `Tmin_rate` (`kinetics/kinetics_source.F90:181`) | `get_rate_temperature`, unchanged |
| De, `AB + em = A + B + em` | `w = ne (kf n_AB - kb n_A n_B)` (`kinetics_source.F90:368-383`), `kf(Te)`, `kb = kf kB Te / exp(-(Q_A + Q_B - Q_AB))` at `Te` (`kinetics/kinetics_rate.F90:774-803`) | the electron in both sides of the stoichiometry and as a factor of the rate of progress, `Keq` from the Gibbs energies at `Te` |
| Ie, `A + em = A+ + em + em` | `w = ne (kf n_A - kb n_A+ ne)` (`kinetics_source.F90:402-416`), `kb = kf kB Te / exp(-(Q_e + Q_A+ - Q_A))` at `Te` (`kinetics_rate.F90:838-866`) | the same, the electron produced once |
| AI, `A + B = AB+ + em` | `w = kf(Th) n_A n_B - kb(Te) ne n_AB+` (`kinetics_source.F90:458-473`), `kf(Th)` (`kinetics_rate.F90:723-735`), `kb = kf_Arr(Te) / exp(-((Q_e + Q_AB+) - (Q_A + Q_B)))` (`kinetics_rate.F90:868-895`) | the forward Arrhenius law at `Th`, the backward one at `Te` divided by `Keq(Te)` |
| Electron energy of a reaction | `omega_ee -= w (Ef_products - Ef_reactants)` for De and Ie (`kinetics_source.F90:381, 414`), the start of the `Te` row (`:534`, the `Tv` row in `TTv`) | `get_electron_impact_energy_source(r_net)`, `-sum_r w_r dEf_r` with `Ef` per kmol from Plato's formation energies |
| Electron energy and heat capacity | `e_em = Cv_tr (T_nt - T_REF) + ef` at the last temperature, `Cv` of `em` 0 at `Th` and `Cv_tr` at `T_nt` (`thermo/nasa_thermo_prop_species_mass.F90:190-238`, electron `:218-221`, and `:399-`, electron `:424-427`) | `em` translational-rotational energy `ef` and heat capacity 0, vibronic energy `Cv_tr (Te - T_REF)` and heat capacity `Cv_tr` (`TTv` only) |
| VT | over the heavy species only: molecules relax with heavy partners (`kinetics/transfer_vt.F90:279-352`, loops over `nb_h`). The electron enters through the mixture pressure `p = p_h + ne kB Te` (`thermo/thermo_query.F90:197-225`, called at `kinetics_source.F90:529`) and the total density | unchanged: bandit's VT already sums the heavy partners and takes the pressure with the electron at `Te` |
| CV | `sum_s omega_s e_ve,s(Tv)` over the heavy species (`thermo/nasa_thermo_utils_source.F90:38-67`, `s = ne + 1 .. ns`) | the term bandit has for neutral mixtures, now also generated for ionized `TTv` |
| TE | `3/2 kB ne (Th - Te) nu_eh` (`kinetics/transfer_te.F90:57-77`) with `nu_eh = me vth sum_c (nd X_c / m_c) Q11_c` (`transport/transport_function.F90:153-229`): electron-neutral `Q11` linear in Plato's table at `Te` clamped to the table, shielded Coulomb `Q11` of the cations (`transport/transport_utils_coll_int_sc.F90:118-160`) with the Debye length of the mole fractions with the tolerance `X_tol` (`transport_function.F90:123-147`, `utils/utils_fun.F90:114-141`), `nd = p / (kB Th (1 + X_e (Te / Th - 1)))` (`thermo_query.F90:104-114`), all at the floored temperatures (`kinetics_source.F90:556-564`) | `get_electron_heavy_energy_transfer_source`, the electron-neutral table in the generated code |
| Species charges | from the component data | `species_charges` in the generated code of a mechanism with charged species |

The vibrational energy source of an ionized `TTv` mechanism is
`VT + CV + electron impact energy + TE`, in Plato's row order (the electron
energy term first, then VT, CV, TE). `get_vibrational_energy_source` gives it.
`get_vibrational_energy_source_from_rates_of_progress` takes the rates of
progress, so a caller that has them evaluates the kinetics once.

Plato's Python interface exports neither the electron-neutral table nor the
component masses `mass_comp` that `nu_eh` divides by (they are the rounded
molar masses of the component files, not the NASA ones), so
`pyrometheus/bandit/impl/plato_library.py` reads them from the module variables
of the loaded library. Where a database has no `MOLAR_MASS` lines, Plato's
`mass_comp` is 0 and its TE term is infinite: bandit then takes the species
molar masses over Avogadro's number and warns.

Two intended differences from Plato in the table lookup: at the top of the
table the right node is held at the last node (Plato reads one entry past its
table there, with weight 0), and a temperature that is not a number takes node
0.

## 2. What stays in the flow solver (hegel-gpus)

- The electron pressure work `-p_e div u` in the electron energy equation: a
  flow term, not a source of the gas model.
- The source Jacobian: Plato's analytic form, hand-written in hegel-gpus
  (`nlte_plato_kinetics.hpp`). bandit's symbolic Jacobian is not the solver path.
- The closure of the electron density from the ions and the fold of the
  electron column.

## 3. Generated code

- The added functions are generated only for a mechanism with charged species
  in `TTv`. A neutral mechanism gets the code of before, byte for byte.
- The functions stay templated on `ScalarT` and callable on a device. The TE
  functions use no conditional expression on `ScalarT`. The table lookup
  finds the node from the value of the temperature (`x.val()` for an
  automatic-differentiation scalar), and the bounds of the Debye length and
  of the reduced temperature are `if` statements. The conditionals of the
  NASA polynomials at `Te`, used by the equilibrium constants, are those
  bandit already writes for every temperature. `test/test_cpp_bandit_ionized.py`
  checks the TE text for `?` and, with Sacado's headers given in
  `PYROMETHEUS_SACADO_INCLUDE`, builds TE with `Sacado::Fad::SFad` and
  compares its values with the double ones and its slopes with central
  differences.
- The table is a function-local `static constexpr` array, as in bandit's
  collision-integral table. A device compile (nvcc, hipcc) has not been run.
- The source from production rates evaluates the rates of progress again.
  A caller that has them calls
  `get_vibrational_energy_source_from_rates_of_progress`.
- Fortran: an ionized multi-temperature mechanism is not generated, the
  generator stops with the reason. The one-temperature form still is. No
  user of bandit generates Fortran for ionized mixtures (hegel-gpus takes
  the C++ header).
- Plato's library data is read only for an ionized `TTv` mechanism. Other
  charged mechanisms take the charges from Plato's species names, which
  the library charges are checked against in `TTv`.
- The test recordings of air11 (`test/data/plato`) get the new calls only, no
  recorded answer changes. The TE data and the nitrogen5 recording come from
  the database a74c3fb with Plato's Python interface 708bc5b, inside the NASA
  fits. Above the fits that interface continues the fits differently from
  Plato's NASA build, so a live run there fails for air11 the tests that fail
  for air5 already. They are not marked, as for air5: the recordings, made
  with a Plato that continues the fits as the NASA build does, pass.
