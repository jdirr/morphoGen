"""The laws of a steel strip crossed by a laser weld, from its measured fields and its force.

Four strips of Eurofer-97 (Harte 2020, Zenodo, Apache 2.0): the plate and the plate welded by
laser, each before and after a heat treatment. The law of the plate comes from the welded strip and
from the plate alone, two independent tests; the metal softened beside the weld gets its own; the
metal of the weld, across the pull and harder, stays elastic, and its law is not to be had from
this test. The strength along each strip is read without any law.

    python examples/welded_sheets.py weld_data               # downloads 140 MB, then two minutes
"""

import argparse

import numpy as np

from morphogen.laser import law_error, strength_profile
from morphogen.validation import welded_sheets

STRAINS = np.array([0.002, 0.005, 0.01, 0.02, 0.03, 0.05])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("directory", help="where to keep the files")
    parser.add_argument("names", nargs="*", default=list(welded_sheets.TESTS))
    args = parser.parse_args()
    fits = {}
    for name in args.names:
        welded_sheets.fetch(args.directory, name)
        fit = fits[name] = welded_sheets.identified(args.directory, name)
        print(f"\n{name}\n{fit.table()}")
        for k, law in enumerate(fit.laws):
            stress = " ".join(f"{v:5.0f}" for v in law.flow.stress(STRAINS))
            print(f"  phase {k}: {stress} MPa at the plastic strains {STRAINS}")
        for strain in (0.005, 0.01):
            at, stress = strength_profile(fit.tests[0], strain, step=1.5)
            found = " ".join("  --" if np.isnan(v) else f"{v:4.0f}" for v in stress)
            print(f"  strength at {100 * strain:g} %, {at[0]:.1f} to {at[-1]:.1f} mm: {found} MPa")
    if {"plate", "weld"} <= set(fits):
        gap = law_error(fits["weld"].laws[0], fits["plate"].law, 0.05, start=0.002)
        print(f"\nthe plate found beside the weld and alone: {100 * gap:.1f} % apart")


if __name__ == "__main__":
    main()
