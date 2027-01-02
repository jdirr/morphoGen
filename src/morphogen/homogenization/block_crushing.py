"""The crushing of blocks whose cells are of several kinds, from the curves of the uniform
blocks of each: layers, columns, cores and maps of cells
(:mod:`morphogen.models.cell_arrangement`; theory notes, §480).

Two blocks can be read from the curves of their parts alone: layers one above the other carry
the same force (:func:`~morphogen.homogenization.graded_crushing.stack_curve`), and columns
side by side between two platens take the same compression, so that their forces add up
(:func:`parallel_curve`). Any other arrangement lies between the two. :func:`block_curves`
takes its map of cells both ways:

* ``columns``: each column of cells is a stack of its own, crushed beside the others between
  the platens, with nothing between them: the cells do not help their neighbours;
* ``layers``: each layer of cells stays flat, all its cells at the same compression, and the
  layers are in series: the cells help their neighbours as much as they can.

Both are the curve itself for a block of layers, and for columns that run through the block.
The first is made of stresses in equilibrium: for elastic cells it is a lower bound of the
stiffness of the block, for cells of a perfectly plastic solid a lower bound of its load. The
second is an upper bound of the stiffness when the cells do not widen as they are pressed, and
otherwise an estimate. A weak layer cannot spread between two strong ones, which hardly deform
while it is crushed: it is stiffer and stronger than its uniform specimen, whose sides are free,
nearly twice for a sheet of Schwarz P. The curves of the weaker cells crushed with their sides
held (their lateral strains zero) give a second, higher reading, and layers lie between the two.
Columns yield together, and hold each other only as far as one spreads less than the other.

For lattices, which soften, fold and densify, all of these are estimates. A measure outside of
them, at the same compression, is what else the cells do to each other, or what the uniform
specimens do not have: another density as printed, or a junction that does not carry its load
(:mod:`morphogen.morphology.junctions`).

Nothing is fitted. The blocks and the uniform specimens are of the same size and crushed
slowly; the curves end where the first of their columns is at the end of its own data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.absorption import EnergyAbsorption, energy_absorption
from morphogen.homogenization.graded_crushing import CrushLayer, StackCurve, stack_curve


@dataclass(frozen=True)
class BlockCurve:
    """A curve of nominal ``stress`` against the compression ``strain`` (where the force
    falls at once, two points at the same compression), and the ``density`` of the block,
    its mass over its volume (None if not known)."""

    strain: np.ndarray = field(repr=False)
    stress: np.ndarray = field(repr=False)
    density: float | None = None

    def absorption(self, window: tuple[float, float] | None = None) -> EnergyAbsorption:
        """The measures of the energy absorbed along the curve
        (:func:`~morphogen.homogenization.absorption.energy_absorption`)."""
        options = {} if window is None else {"window": window}
        return energy_absorption(self.strain, self.stress, density=self.density, **options)


def _sides(curve: BlockCurve, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The stresses just before and just after each of the compressions ``at``, which lie on
    the curve: the same but where the stress falls at once."""
    e, s = curve.strain, curve.stress
    out = []
    for side in ("left", "right"):
        if side == "left":  # the first of the points at this compression, or the next one
            k = np.clip(np.searchsorted(e, at, side="left"), 1, len(e) - 1)
        else:  # the last one, and the next
            k = np.clip(np.searchsorted(e, at, side="right"), 1, len(e) - 1)
        rise = e[k] - e[k - 1]
        share = np.divide(at - e[k - 1], rise, out=np.ones_like(at), where=rise > 0)
        out.append(s[k - 1] + share * (s[k] - s[k - 1]))
    before, after = out
    after = np.where(at >= e[-1], s[-1], after)
    return np.where(at <= e[0], s[0], before), after


def parallel_curve(columns, shares=None) -> BlockCurve:
    """The curve of ``columns`` side by side between two rigid platens, at the same
    compression: the mean of their stresses weighted by their ``shares`` of the area (equal by
    default). The columns: layers (:class:`~morphogen.homogenization.graded_crushing.CrushLayer`,
    their heights not read), stacks (:func:`~morphogen.homogenization.graded_crushing.stack_curve`)
    or curves of this module. The curve ends with the shortest of theirs."""
    columns = [_curve_of(one) for one in columns]
    if not columns:
        raise ValueError("parallel_curve: at least one column")
    weights = np.ones(len(columns)) if shares is None else np.asarray(shares, dtype=float).ravel()
    if weights.size != len(columns) or not np.all(weights > 0) or not np.isfinite(weights).all():
        raise ValueError("shares: one positive share of the area for each column")
    weights = weights / weights.sum()
    end = min(one.strain[-1] for one in columns)
    at = np.unique(np.concatenate([one.strain for one in columns]))
    at = at[at <= end]
    before, after = (
        sum(w * s for w, s in zip(weights, each, strict=True))
        for each in zip(*(_sides(one, at) for one in columns), strict=True)
    )
    falls = np.flatnonzero(np.abs(after - before) > 1e-12 * np.abs(before).max(initial=0.0))
    strain = np.insert(at, falls + 1, at[falls])
    stress = np.insert(before, falls + 1, after[falls])
    densities = [one.density for one in columns]
    density = None if any(d is None for d in densities) else float(weights @ densities)
    return BlockCurve(strain, stress, density)


def _curve_of(one) -> BlockCurve:
    if isinstance(one, BlockCurve):
        return one
    if isinstance(one, CrushLayer):
        return BlockCurve(one.strain, one.stress, one.density)
    if isinstance(one, StackCurve):
        density = None if one.mass is None else one.mass / one.height
        return BlockCurve(one.strain, one.stress, density)
    raise TypeError("parallel_curve: layers (CrushLayer), stacks (stack_curve) or block curves")


@dataclass(frozen=True)
class BlockCurves:
    """The two estimates of :func:`block_curves`: ``columns`` (each column of cells free of
    its neighbours) and ``layers`` (each layer of cells kept flat), and the ``shares`` of the
    cells that each model has."""

    columns: BlockCurve = field(repr=False)
    layers: BlockCurve = field(repr=False)
    shares: tuple[float, ...]

    def energies(self, compression: float) -> tuple[float, float]:
        """The energies per unit volume up to a ``compression``: of the columns and of the
        layers."""
        return tuple(
            one.absorption().absorbed_up_to(compression) for one in (self.columns, self.layers)
        )

    def interaction(self, strain, stress, compression: float) -> tuple[float, float]:
        """What a block measured or computed (its curve, ``strain`` and ``stress``) absorbs up
        to a ``compression`` beyond the two estimates: its energy over that of the columns and
        over that of the layers, less 1. Two numbers of opposite signs: it lies between them;
        two positive ones: the cells do more together than either says."""
        own = energy_absorption(strain, stress).absorbed_up_to(compression)
        low, high = self.energies(compression)
        return own / low - 1.0, own / high - 1.0


def _stacks(counts, curves, beyond: str) -> BlockCurve:
    """The columns of each composition (``counts``: columns, kinds), stacks side by side: the
    cells of one kind crush as their uniform specimen, one layer of their heights."""
    kinds, same = np.unique(counts, axis=0, return_counts=True)
    stacks = []
    for row in kinds:
        layers = [curves[k].of_height(float(row[k] / row.sum())) for k in np.flatnonzero(row)]
        stacks.append(stack_curve(layers, beyond=beyond))
    return parallel_curve(stacks, same)


def _flats(counts, curves, beyond: str) -> BlockCurve:
    """The layers of each composition (``counts``: layers, kinds), their cells side by side,
    then in series."""
    kinds, same = np.unique(counts, axis=0, return_counts=True)
    layers = []
    for row, n in zip(kinds, same, strict=True):
        used = np.flatnonzero(row)
        flat = parallel_curve([curves[k] for k in used], row[used])
        stiffness = float(row[used] @ [curves[k].stiffness for k in used] / row.sum())
        height = float(n / len(counts))
        layers.append(CrushLayer(height, flat.strain, flat.stress, flat.density, stiffness))
    return _curve_of(stack_curve(layers, beyond=beyond))


def block_curves(cells, curves, *, axis: int = 2, beyond: str = "rigid") -> BlockCurves:
    """The two estimates of the curve of a block crushed along ``axis`` (see the module), from
    its map of ``cells`` — the rank of the model of each cell along x, y and z, or an
    arrangement (:class:`~morphogen.models.cell_arrangement.CellArrangementStructure`) — and
    the ``curves`` of the uniform blocks of each model
    (:class:`~morphogen.homogenization.graded_crushing.CrushLayer`, their heights not read).
    The cells of one kind in a column, and the layers of the same composition, crush as one:
    a block of one model has its curve. ``beyond``: what a model does past the end of its curve,
    as for :func:`~morphogen.homogenization.graded_crushing.stack_curve`: it is ``rigid``, which
    holds for a curve measured into its densification, or the estimates ``stop`` there."""
    cells = np.asarray(getattr(cells, "cells", cells))
    curves = tuple(curves)
    if cells.ndim != 3 or not cells.size or not np.issubdtype(cells.dtype, np.integer):
        raise ValueError("cells: the rank of the model of each cell along x, y and z")
    if not all(isinstance(one, CrushLayer) for one in curves):
        raise TypeError("curves: a CrushLayer for each model")
    if cells.min() < 0 or cells.max() >= len(curves):
        raise ValueError(f"cells: {len(curves)} curves, for models from 0 to {cells.max()}")
    if axis not in (0, 1, 2):
        raise ValueError("axis: 0, 1 or 2")
    along = np.moveaxis(cells, axis, 0).reshape(cells.shape[axis], -1)
    counts = np.stack([along == k for k in range(len(curves))])
    columns = _stacks(counts.sum(axis=1).T, curves, beyond)
    layers = _flats(counts.sum(axis=2).T, curves, beyond)
    shares = np.bincount(cells.ravel(), minlength=len(curves)) / cells.size
    return BlockCurves(columns, layers, tuple(float(x) for x in shares))
