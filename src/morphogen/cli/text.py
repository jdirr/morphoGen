"""The results printed and written by several commands."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def properties_table(path, row: dict) -> None:
    """A row appended to a CSV table (its header written with the first)."""
    target = Path(path)
    new = not target.exists()
    with open(target, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def matrix_text(matrix) -> str:
    """A matrix as the commands print it (the round-off below 1e-12 of its largest entry
    as zeros)."""
    m = np.asarray(matrix, dtype=float)
    m = np.where(np.abs(m) < 1e-12 * np.abs(m).max(), 0.0, m)
    return np.array2string(m, formatter={"float_kind": "{:11.5g}".format})


def print_elastic(stiffness, compliance=None, units=("of the moduli", "their inverse")):
    """The stiffness ``C`` and its compliance ``S = C^-1`` as the commands print them, with
    their notation (:func:`morphogen.homogenization.postprocess.notation`) and ``units``
    (those of C, those of S)."""
    from morphogen.homogenization.postprocess import compliance as inverse
    from morphogen.homogenization.postprocess import notation

    c = np.asarray(stiffness, dtype=float)
    s = inverse(c) if compliance is None else np.asarray(compliance, dtype=float)
    print(f"stiffness C ({notation(c)}), units {units[0]}:")
    print(matrix_text(c))
    print(f"compliance S = C^-1, units {units[1]}:")
    print(matrix_text(s))
