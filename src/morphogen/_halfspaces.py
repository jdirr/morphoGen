"""The largest ball in an intersection of half-spaces, and the unit to look for it in: what
the exact cells of the tessellations and the random polyhedra share."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog


def unit_scale(length: float, extent: float | None = None, *, least: float = 1e-2) -> float:
    """The power of two that brings a ``length`` of a structure (the size of a polyhedron, the
    spacing of cells) near one when it multiplies the coordinates; 1, nothing to change, for
    the usual sizes: a ``length`` from ``least`` on, an ``extent`` (by default the ``length``)
    up to 1e4.

    The tolerances of :func:`largest_ball` are absolute, 1e-7 on each row: a structure of
    micrometres given in metres falls below them. A power of two rounds nothing: the numbers
    are those of the same structure in another unit."""
    if length >= least and (length if extent is None else extent) <= 1e4:
        return 1.0
    return 2.0 ** -round(math.log2(length)) if 0.0 < length < math.inf else 1.0


def largest_ball(a, b, norms=None) -> tuple[np.ndarray, float]:
    """The centre and the radius of the largest ball in ``a x <= b`` (zeros if there is none),
    by a linear program, for a polyhedron of a usual size (:func:`unit_scale`). ``norms``: the
    lengths of the rows of ``a``, if they are known."""
    lengths = np.linalg.norm(a, axis=1) if norms is None else norms
    res = linprog(
        c=[0.0, 0.0, 0.0, -1.0],
        A_ub=np.column_stack([a, lengths]),
        b_ub=b,
        bounds=[(None, None)] * 3 + [(0.0, None)],
        method="highs",
    )
    if res.status != 0:
        return np.zeros(3), 0.0
    centre, radius = res.x[:3], float(res.x[3])
    if norms is None and radius > 0.0 and np.any(a @ centre >= b):
        # rows too short for the tolerance, which let the centre out: the same, by unit normals
        return largest_ball(a / lengths[:, None], b / lengths, np.ones(len(b)))
    return centre, radius
