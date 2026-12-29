"""How well heat crosses from one cell to another.

The homogenized conductivity of a cell is that of the cell among copies of itself. Where two
different cells meet, the flux must pass from the struts of one to those of the other through
the section that they share on the face: the joint adds a resistance that homogenization does
not see, and two cells whose struts miss each other are cut apart.

:func:`cell_joint` measures it on a periodic stack ``[Aⁿ Bⁿ]`` along the axis that the heat
follows, periodic across: with ``L`` the edge of a cell, the stack of length ``2nL`` holds two
joints, and

    2nL / k_stack = nL / k_A + nL / k_B + 2 R

gives the resistance ``R`` of one joint, the mean of the two (from A to B, from B to A). It is
the drop of temperature that a unit flux takes across a joint beyond that of the cells. ``R =
0`` when each cell is uniform across the axis; between two members of one family
(:class:`~morphogen.optimization.family.CellFamily`), whose sections are nested, it is the
constriction of the flux into the thinner one; between cells that do not touch it is that of
the void.

**A frame.** Cells that hold the same frame (:func:`~morphogen.optimization.family.cell_frame`,
:meth:`~morphogen.optimization.family.CellFamily.framed`) touch over the whole of it, whatever
they are inside. A cell optimized around its frame (``held_solid`` of
:class:`~morphogen.optimization.topology.CellOptimization`) uses the frame's material for its
own properties. The frame costs density: :func:`cell_joint` tells whether it pays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen.analysis.connectivity import wrapping
from morphogen.homogenization.materials import Material
from morphogen.optimization.cell import PeriodicCell

__all__ = ["CellJoint", "cell_joint"]


@dataclass
class CellJoint:
    """The joint of two cells across the faces normal to ``axis`` (see the module).

    ``conductivities``: those of the two cells along the axis; ``resistance``: that of a joint,
    per unit area (a length over a conductivity); ``stack``: the conductivity of ``cells``
    cells of each in turn, ``series`` what it would be without joints; ``contact``: the section
    that the solids share on the face, over the smaller of theirs (the lesser of the two
    joints of the stack); ``connected``: whether a path of the solid crosses the stack."""

    axis: str
    cells: int
    length: float
    conductivities: tuple[float, float]
    stack: float
    series: float
    resistance: float
    contact: float
    connected: bool

    @property
    def efficiency(self) -> float:
        """The conductivity of one cell of each between their joints over that without joints:
        ``(L/k_A + L/k_B) / (L/k_A + L/k_B + 2R)``, 1 for a joint that costs nothing."""
        cells = self.length / self.conductivities[0] + self.length / self.conductivities[1]
        return cells / (cells + 2.0 * self.resistance)

    @property
    def equivalent_length(self) -> float:
        """The length of the two cells (half of each) that resists as much as a joint, over
        the edge of a cell."""
        cells = 0.5 / self.conductivities[0] + 0.5 / self.conductivities[1]
        return self.resistance / (self.length * cells)

    def summary(self) -> dict:
        """The joint in a mapping of plain values (JSON)."""
        return {
            "axis": self.axis,
            "cells": self.cells,
            "conductivities": list(self.conductivities),
            "stack": self.stack,
            "series": self.series,
            "resistance": self.resistance,
            "equivalent_length": self.equivalent_length,
            "efficiency": self.efficiency,
            "contact": self.contact,
            "connected": self.connected,
        }


def _cover(cell, name: str) -> np.ndarray:
    cover = np.asarray(cell, dtype=float)
    if cover.ndim == 2:
        cover = cover[:, :, None]
    if cover.ndim != 3 or cover.min() < 0 or cover.max() > 1:
        raise ValueError(f"{name}: the solid fraction of each voxel of a cell, in [0, 1]")
    if not cover.any():
        raise ValueError(f"{name}: a cell with solid")
    return cover


def cell_joint(
    first,
    second,
    axis: int | str = 0,
    *,
    cells: int = 2,
    conductivity: float = 1.0,
    void: float = 1e-3,
    voxel_size: float = 1.0,
    tol: float = 1e-6,
) -> CellJoint:
    """The joint of two periodic cells across their faces normal to ``axis`` (see the module):
    ``first`` and ``second`` their solid fractions voxel by voxel (cubic voxels of edge
    ``voxel_size``, the same shape), such as the members of two families
    (:meth:`~morphogen.optimization.family.CellFamily.member`); ``cells`` of each in the stack
    (the resistance settles as the joints move apart: compare two numbers of cells);
    ``conductivity`` that of the solid, ``void`` the ratio of that of the void to it; ``tol``
    that of the solver, small since the joint is a difference."""
    a, b = _cover(first, "first"), _cover(second, "second")
    if a.shape != b.shape:
        raise ValueError("first, second: two cells of the same voxels")
    if isinstance(axis, str):
        if axis not in ("x", "y", "z"):
            raise ValueError("axis: x, y or z")
        axis = "xyz".index(axis)
    axis = int(axis)
    if not 0 <= axis <= 2 or a.shape[axis] < 2:
        raise ValueError("axis: one along which the cells have several voxels")
    if int(cells) != cells or cells < 1:
        raise ValueError("cells: a positive number of cells of each")
    if not 0.0 < float(void) < 1.0:
        raise ValueError("void: in (0, 1)")
    # the axis first, the planar one (one voxel) last
    a, b = np.moveaxis(a, axis, 0), np.moveaxis(b, axis, 0)
    n, length = int(cells), a.shape[0] * float(voxel_size)
    material = Material(young=1.0, poisson=0.3, conductivity=float(conductivity))

    def along(cover) -> float:
        solver = PeriodicCell(cover.shape, voxel_size, physics="thermal", material=material,
                              cases=(0,), tol=tol)  # fmt: skip
        return float(solver.solve(void + (1.0 - void) * cover)[0][0, 0])

    stacked = np.concatenate([a] * n + [b] * n)
    k_a, k_b, k_stack = along(a), along(b), along(stacked)
    contact = []
    for one, other in ((a[-1], b[0]), (b[-1], a[0])):
        least = min(one.sum(), other.sum())
        contact.append(float(np.minimum(one, other).sum() / least) if least > 0 else 0.0)
    return CellJoint(
        axis="xyz"[axis],
        cells=n,
        length=length,
        conductivities=(k_a, k_b),
        stack=k_stack,
        series=2.0 / (1.0 / k_a + 1.0 / k_b),
        resistance=0.5 * n * length * (2.0 / k_stack - 1.0 / k_a - 1.0 / k_b),
        contact=min(contact),
        connected=bool(wrapping((stacked > 0.5).astype(np.uint8))["x"]),
    )
