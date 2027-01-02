"""The stiffnesses of plane cells of pixels, against those that a published figure prints.

Bowbrick Smith et al. (2026) trained a convolutional network on the stiffness of 87,473 cells of
50 x 50 pixels, solid and void, with the symmetries of the square, over the Young's modulus and the
Poisson's ratio of their solid. The cells and their stiffnesses are not published, but a figure of
their supplement (S12) draws thirty cells, for a solid of 1 GPa and ν = 0.29, with what the network
predicted and the *actual* value, to two decimals: the ten worst predictions of ``C11``, of ``C12``
and of ``C33``. :func:`printed_cells` gives the cells, read pixel by pixel off the image, and these
numbers; :func:`compared` sets them against
:func:`~morphogen.homogenization.pixel_stiffness`.

What comes out (theory notes §514): eighteen of the thirty numbers are, to their last digit, the
``C11`` of the cell drawn above them in plane strain with one ordinary element per pixel, **in the
three rows**, those of ``C12`` and of ``C33`` included, where chance gives two or three. Seventeen
are with :func:`compared`, whose elements differ from the ordinary ones by a thousandth. The others
are not the stiffness of their cells: one of them, 0.68 GPa, is above the bound of Voigt. The figure
therefore checks eighteen values of ``C11``, found by another program, and none of ``C12`` and
``C33``.

Cite: Bowbrick Smith, J., et al. (2026). A unified multi-material structure-to-property framework:
an adaptive and transferable machine learning approach. arXiv:2612.44679 (CC BY 4.0).
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

import numpy as np

from morphogen.homogenization.fine_pixels import pixel_stiffness
from morphogen.homogenization.materials import Material

__all__ = ["compared", "printed_cells"]

#: The solid of the figure: its Young's modulus (GPa) and its Poisson's ratio
SOLID = (1.0, 0.29)
#: Half the last digit that the figure prints (GPa)
DIGIT = 0.005


@cache
def _figure() -> dict:
    path = resources.files("morphogen.validation") / "data" / "pixel_cells.json"
    return json.loads(path.read_text(encoding="utf-8"))


def printed_cells() -> dict:
    """The thirty cells of the figure: ``cells``, their pixels ``(30, 50, 50)``, 1 for the solid;
    ``row``, the component that heads the row of each (``"C11"``, ``"C12"``, ``"C33"``);
    ``printed`` and ``predicted``, the actual value and that of the network (GPa)."""
    given = _figure()["cells"]
    rows = [[int(word, 16) for word in one["quadrant"].split()] for one in given]
    quarter = (np.array(rows)[:, :, None] >> np.arange(24, -1, -1)) & 1
    half = np.concatenate([quarter, quarter[:, ::-1]], axis=1)
    return {
        "cells": np.concatenate([half, half[:, :, ::-1]], axis=2).astype(np.uint8),
        "row": [one["row"] for one in given],
        "printed": np.array([one["printed"] for one in given]),
        "predicted": np.array([one["predicted"] for one in given]),
    }


def compared(solid=SOLID, *, plane: str = "strain", extrapolate: bool = False, **options) -> dict:
    """The stiffness of the thirty cells for a ``solid`` (its Young's modulus and its Poisson's
    ratio) against the numbers printed: ``stiffness`` ``(30, 3, 3)``, by
    :func:`~morphogen.homogenization.pixel_stiffness` and its ``options``; ``same``, whether each
    number is the ``C11`` of its cell, rounded; ``voigt``, the most that ``C11`` may be, the mean
    of the solid in the cell. By default as the authors computed them, on one element per pixel."""
    figure = printed_cells()
    young, poisson = solid
    stiffness = pixel_stiffness(figure["cells"], {1: Material(young=young, poisson=poisson)},
                                plane=plane, extrapolate=extrapolate, **options)  # fmt: skip
    if plane == "strain":
        full = young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    else:
        full = young / (1.0 - poisson**2)
    return {
        "stiffness": stiffness,
        "same": np.abs(stiffness[:, 0, 0] - figure["printed"]) <= DIGIT * (1.0 + 1e-9),
        "voigt": full * figure["cells"].mean(axis=(1, 2)),
    }
