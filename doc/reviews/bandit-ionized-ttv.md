# Review of the ionized two-temperature source in bandit

Range a710654..9447fad of branch bandit-ionized. Two independent reviewers
(correctness and verification) followed the hegel-gpus reviewer roles. The
Plato reference was 8ba78a2d. The tests ran with Plato python-interface
708bc5b and the database a74c3fb.

## Correctness review, 9447fad: 1 blocker, 1 major

| # | Severity | Finding | Resolution |
|---|---|---|---|
| 1 | Blocker | The bounds of the Debye length and of the reduced temperature were conditional expressions on `ScalarT` in the generated C++, so a Sacado Fad build failed there | `if` statements on the scalar (`cpp_bandit.py`), the unbounded stages kept in `ElectronHeavyEnergyTransfer` |
| 2 | Major | No test built the new C++ with a Fad scalar | `test/test_cpp_bandit_ionized.py`: no `?` in the TE text, and with Sacado's headers a Fad build of TE (values against double, slopes against central differences) |
| 3 | Minor | The C++ printer regroups some products, so C++ follows Plato's grouping only to round-off (8e-15) | the docstring says so |
| 4 | Minor | Self-consistency tolerance 1e-15 to 1e-14 without a reason | reason written in the test |
| 5 | Minor | A NaN temperature in the Python table lookup depends on the platform | the position is set to 0 when not at least 0, as in C++ |
| 6 | Minor | The electron's rotational heat capacity at Th became -1.5 R_e in TTv | set to 0 |
| 7 | Minor | The source from production rates evaluates the rates of progress again | documented, the rates-of-progress form avoids it |
| 8 | Question | Plato's library data was read for every charged mechanism | read for ionized TTv only, other charges from the species names |
| 9 | Question | Device compile of the function-local table not run | noted in the design note |

Checked without a defect: the De, Ie and AI kinetics and their Keq at Te,
species production, the electron-impact energy term, the electron energy
and heat capacity, CV and VT, every TE constant and formula, the table
lookup, byte-identical neutral output, the recordings (only added calls).

## Verification review, 9447fad: 0 blockers, 0 majors

All ten claims reproduced: byte-identical air5, nitrogen2 and oxygen2 code
(27 files), replay 1585 passed, live 79 failed before and 123 after (all 44
added are air11 states outside the NASA fits, the failures air5 has
already), the ionized source test 160 passed live, the parity numbers
against live Plato and against the stored 8ba78a2d values, the cassettes
only add keys, no private data, flake8 clean. Two minors on claim wording:
the double and Fad values agree to 1e-14 without FMA contraction (4e-12
with clang's default contraction), and the Th slope against central
differences needs a step of 1e-4 (round-off at 1e-6). Two questions: the
live out-of-fit failures are unmarked, as for air5, and Fortran stops for
ionized multi-temperature mechanisms on purpose.

## Re-review of the fixes, 4a0bbfa: 0 blockers, 0 majors open

The correctness reviewer re-reviewed blocker 1 and major 2 on 4a0bbfa
(range 9447fad..4a0bbfa). Both are resolved: the TE functions hold no `?`,
the unwrapped header builds with `Sacado::Fad::SFad`, and the new Fad test
ran (3 passed, no skip). The fix changes no result. Neutral output, and
one-temperature and TTvTe ionized output, is byte-identical to 9447fad,
and TE in C++ double and Fad is unchanged to the last digit from Te =
150 K to 150000 K. The Python change affects a NaN temperature only.
Minors 3 to 6 and question 8 are resolved as listed above. No new blocker
or major.
