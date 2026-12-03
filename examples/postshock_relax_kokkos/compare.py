"""Compare cell 0 of the Kokkos run with adiabatic.py's solution.

Cell 0 of postshock.cpp is the case that ../postshock_relax/adiabatic.py
integrates, so the two trajectories must agree up to the time-stepping
error of either. Run

    python ../postshock_relax/adiabatic.py --library plato

first (it writes examples_postshock_relax_adiabatic_plato.dat), then

    python compare.py --reference examples_postshock_relax_adiabatic_plato.dat \\
                      --history cell_zero_history.dat

Exits with an error when the worst relative difference in a temperature,
or in a species density that matters (above ``--density-floor`` of the
total), is above ``--tolerance``.
"""

import argparse
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", required=True)
    parser.add_argument("--history", default="cell_zero_history.dat")
    parser.add_argument("--first-time", type=float, default=1.0e-7,
                        help="Compare from this time on: before it the "
                        "relaxation is too fast for a coarse step.")
    parser.add_argument("--density-floor", type=float, default=1.0e-4)
    parser.add_argument("--tolerance", type=float, default=2.0e-2)
    args = parser.parse_args()

    reference = np.loadtxt(args.reference)
    history = np.loadtxt(args.history)
    with open(args.history) as f:
        names = f.readline().lstrip("# ").split()[1:]

    times = history[:, 0]
    keep = times >= args.first_time
    # The reference is dense in time, so linear interpolation is exact
    # to far better than the differences looked for here.
    interpolated = np.column_stack([
        np.interp(times[keep], reference[:, 0], reference[:, 1 + k])
        for k in range(len(names))])
    actual = history[keep, 1:]

    total = interpolated[:, :-2].sum(axis=1, keepdims=True)
    worst = 0.0
    for k, name in enumerate(names):
        if name.startswith("density"):
            mask = interpolated[:, k] > args.density_floor * total[:, 0]
        else:
            mask = np.ones(len(times[keep]), dtype=bool)
        if not mask.any():
            continue
        error = np.abs(actual[mask, k] - interpolated[mask, k]) \
            / np.abs(interpolated[mask, k])
        worst = max(worst, error.max())
        print(f"{name:26s} worst relative difference {error.max():.2e}")
    print(f"worst overall {worst:.2e} (tolerance {args.tolerance:.1e})")
    return 0 if worst <= args.tolerance else 1


if __name__ == "__main__":
    sys.exit(main())
