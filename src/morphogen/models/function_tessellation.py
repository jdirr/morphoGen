"""Random tessellations built from Boolean random functions (Jeulin 2021, ch. 10).

Every germ ``x_k`` of a Poisson process carries a primary function, a distance from it, and
each point goes to the germ of the least value there: the classes are the zones of influence
of the infimum Boolean random function ``Z(x) = ∧_k Z_k(x - x_k)`` (10.12, 10.16, 10.18):

* ``growth: voronoi``: ``Z_k = d_k`` (cones; the Voronoi tessellation);
* ``growth: johnson_mehl``: ``Z_k = d_k + t_k``, germs born at times ``t_k`` uniform on ``[0,
  birth_time]`` and growing at unit speed (10.8; a germ born inside a grain loses its whole
  class in the Euclidean metric);
* ``growth: laguerre``: ``Z_k = d_k^2 - R_k^2`` (paraboloids; the power diagram, 10.10).

The distance ``d_k`` is that of a local metric of its own (§10.2.1): a spheroid of unit
volume about an axis drawn from ``orientation``, of aspect ratio ``aspect_ratio`` (1: the
Euclidean distance), divided by ``1 + roughness · g(u)``, ``g = Re((u_x + i u_y)^m)`` of the
direction ``u`` turned by a random rotation of the germ (``modes = m``): the deterministic
modulation of the radius of §10.4.2, with random rotations for rough boundaries (``cos(mθ)
cos^m φ`` in spherical angles, smooth on the sphere; the book's example ``cos(12θ) cos(12φ)``
is not continuous at the poles). Classes can be non-convex and non-connected.

A ``reach`` stops the growth (§10.4.3, the incomplete tessellations): the points of ``Z >
reach`` belong to none, and form the boundary phase, the complement of a Boolean model of the
sets ``B_k = {Z_k < reach}``: its fraction is ``exp(-θ E[|B|])``, ``|B| = 4/3 π r^3 E[(1 + ρ
g)^3]``, ``r`` the reach (Voronoi), ``reach - t`` (Johnson-Mehl) or ``sqrt(reach + R^2)``
(Laguerre), ``E[(1 + ρ g)^3] = 1 + 3 ρ^2 E[g^2]``, the local metrics keeping volumes.

The cells take independent phases of probabilities ``phase_fractions``.

Thick boundaries by erosion (§10.4.3): ``erosion = r`` erodes every class by the ball of
radius ``r``, ``C'_k = C_k ⊖ B_r``; the points within ``r`` of the boundary of their class are
the boundary phase. Exact for the Voronoi and Laguerre tessellations of the Euclidean metric,
whose cells are convex: the distance to the boundary is the least distance to the bisecting
planes. The probability that a set lies in one eroded class is that of the set dilated by the
ball in the tessellation (Jeulin 2021, p. 326): for the Voronoi cells and a ball, a quadrature
(:meth:`FunctionTessellation.eroded_probability`).

Two scales (§10.4.2): Poisson germs of a second, finer intensity ``fine_intensity`` carry the
same primary functions. ``two_scale: composite``: each germ's function is completed by those of
the fine germs of its zone of influence, raised by ``fine_offset`` (10.22), ``Z''_k = Z_k(x -
x_k) ∧ (∧_l Z_l(x - x_l) + z_2)``, and each point goes to the germ of the least composite
function: the classes take the rough boundaries of the fine cells near their own. ``two_scale:
germs``: the combination of two tessellations, each fine class given whole to the class of its
germ.

The probability ``P(K)`` that a compact set ``K`` lies in one class (10.21) is the integral over
the germ ``y`` of its class and its function of ``exp(-θ E μ(F(K, y)))``, ``F(K, y) = ∪_{x ∈ K}
B_l(Z_k(x - y))_x`` the flower of ``K`` (10.19): :meth:`FunctionTessellation.compact_probability`
computes it for any set of points, rough boundaries included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels.flowers import (
    boundary_distance,
    flower_measures,
    least_at,
    watershed,
)
from morphogen.kernels.primary import influence
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.implicit import band_of, grid_key
from morphogen.orientations import Isotropic, OrientationDistribution
from morphogen.seeding import SeedLike, make_rng

#: Growths of the germs.
GROWTHS = ("voronoi", "johnson_mehl", "laguerre")
#: Constructions of two scales (§10.4.2).
TWO_SCALES = ("composite", "germs")


def modulation_moments(modes: int) -> tuple[float, float]:
    """``E[g^2]`` and ``E[g^3]`` of ``g = Re((u_x + i u_y)^m)`` over the unit sphere."""
    x, w = np.polynomial.legendre.leggauss(64)  # cos of the polar angle
    theta = np.linspace(0.0, 2.0 * math.pi, 257)[:-1]
    s = np.sqrt(1.0 - x * x)[:, None]
    g = s**modes * np.cos(modes * theta)[None, :]
    m2 = float(np.sum(w[:, None] * g**2) / (2.0 * len(theta)))
    m3 = float(np.sum(w[:, None] * g**3) / (2.0 * len(theta)))
    return m2, m3


@register_kind
class InfluenceTessellation(Microstructure):
    """Germs with their primary functions (metrics, times, weights) and the phases of their
    classes; the points beyond ``reach`` (if any) of the phase ``boundary_phase``."""

    kind = "influence_tessellation"
    pointwise = True

    def __init__(self, domain: Domain, centers, axes, aspects, frames, times, weights,
                 cell_phases, *, growth: str, roughness: float, modes: int,
                 reach: float | None, boundary_phase: int, n_phases: int,
                 erosion: float | None = None, fine: dict | None = None,
                 watershed: dict | None = None, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.watershed = None
        if watershed is not None:
            self.watershed = {"resolution": int(watershed["resolution"]),
                              "length": float(watershed.get("length", 0.0))}  # fmt: skip
        self.centers = np.ascontiguousarray(centers, dtype=float).reshape(-1, 3)
        n = len(self.centers)
        self.axes = np.ascontiguousarray(axes, dtype=float).reshape(n, 3)
        self.aspects = np.ascontiguousarray(aspects, dtype=float).reshape(n)
        self.frames = np.ascontiguousarray(frames, dtype=float).reshape(n, 3, 3)
        self.times = np.ascontiguousarray(times, dtype=float).reshape(n)
        self.weights = np.ascontiguousarray(weights, dtype=float).reshape(n)
        self.cell_phases = np.ascontiguousarray(cell_phases, dtype=np.int64).reshape(n)
        self.growth = str(growth)
        self.roughness = float(roughness)
        self.modes = int(modes)
        self.reach = None if reach is None else float(reach)
        self.boundary_phase = int(boundary_phase)
        self.n_phases = int(n_phases)
        self.erosion = None if erosion is None else float(erosion)
        self.fine = None
        if fine is not None:
            m = len(np.asarray(fine["centers"], dtype=float).reshape(-1, 3))
            self.fine = {
                "centers": np.ascontiguousarray(fine["centers"], dtype=float).reshape(m, 3),
                "axes": np.ascontiguousarray(fine["axes"], dtype=float).reshape(m, 3),
                "aspects": np.ascontiguousarray(fine["aspects"], dtype=float).reshape(m),
                "frames": np.ascontiguousarray(fine["frames"], dtype=float).reshape(m, 3, 3),
                "times": np.ascontiguousarray(fine["times"], dtype=float).reshape(m),
                "weights": np.ascontiguousarray(fine["weights"], dtype=float).reshape(m),
                "owner": np.ascontiguousarray(fine["owner"], dtype=np.int64).reshape(m),
                "offset": float(fine.get("offset", 0.0)),
                "mode": str(fine.get("mode", "composite")),
            }

    @property
    def has_boundary(self) -> bool:
        """Whether some points belong to no class (a reach or an erosion)."""
        return self.reach is not None or self.erosion is not None

    @property
    def n_cells(self) -> int:
        return len(self.centers)

    @property
    def has_labels(self) -> bool:
        return True

    def _nearest_bound(self, grid: Grid, centers) -> float:
        """A bound of the Euclidean distance from any voxel of the grid to its nearest germ
        (from a grid of at most 48 points a side, plus half the diagonal of its cells, along the
        axes that it has fewer points on)."""
        coarse = Grid(grid.domain, tuple(min(int(n), 48) for n in grid.shape))
        pts = coarse.center_points()
        fewer = np.less(coarse.shape, grid.shape)
        margin = 0.5 * float(np.linalg.norm(coarse.spacing[fewer]))
        margin += 1e-9 * float(np.max(self.domain.lengths))
        if self.domain.periodic:
            lengths = np.asarray(self.domain.lengths, dtype=float)
            tree = cKDTree(np.mod(centers - self.domain.lower, lengths), boxsize=lengths)
            d0, _ = tree.query(np.mod(pts - self.domain.lower, lengths))
        else:
            d0, _ = cKDTree(centers).query(pts)
        return float(np.max(d0)) + margin

    def _radius_of(self, value: float, aspects, weights) -> float:
        """The Euclidean distance beyond which no germ of these metrics and weights takes a
        value below ``value``."""
        stretch = min(np.min(aspects ** (1.0 / 3.0)), np.min(aspects ** (-2.0 / 3.0)))
        if self.growth == "laguerre":
            value = math.sqrt(max(value + float(np.max(weights)), 0.0))
        return max(value, 0.0) * (1.0 + self.roughness) / float(stretch)

    def _influence(self, grid: Grid, centers, axes, aspects, frames, times, weights, phases,
                   margin: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The least values of the phases and of all, and the labels, of a set of germs at
        the voxels: over a first radius (beyond the nearest germ of every voxel), then over
        the shell where they could still win, from the largest of the least values found.
        Those of a phase are exact up to ``margin`` above the least of all."""
        shape = grid.shape
        best = np.full((self.n_phases + 1, *shape), np.inf)
        label = np.full(shape, -1, dtype=np.int64)
        if len(centers):
            growth = {"voronoi": 0, "johnson_mehl": 1, "laguerre": 2}[self.growth]
            args = (growth, centers, axes, aspects, frames, self.roughness, self.modes, times,
                    weights, phases)  # fmt: skip
            where = (np.asarray(grid.domain.lower, dtype=float),
                     np.asarray(grid.spacing, dtype=float), np.asarray(shape, dtype=np.int64),
                     np.asarray(self.domain.lengths, dtype=float), self.domain.periodic, best,
                     label)  # fmt: skip
            first = self._nearest_bound(grid, centers)
            influence(*args, 0.0, first, margin, *where)
            top = float(np.max(best[-1]))
            second = self._radius_of(top + margin, aspects, weights) * 1.0001 + 1e-12
            if second > first:
                influence(*args, first, second, margin, *where)
        return best, label

    def _evaluate(self, grid: Grid, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The least values of the phases and of all, and the labels (the germs of the
        classes), at the voxels; with two scales, those of the composite functions (10.22)
        or of the fine cells given to the classes of their germs; with ``watershed``, the
        labels of the basins of the function (§10.4.2), read on their own lattice."""
        best, label = self._zones(grid, margin)
        if self.watershed is not None:
            label = self._basins_at(grid)
        return best, label

    def _watershed_grid(self) -> Grid:
        """The lattice of the basins: the box (periodic), or the box and the germs about it,
        at the spacing of ``resolution`` cells along the longest edge of the box."""
        step = float(np.max(self.domain.lengths)) / self.watershed["resolution"]
        if self.domain.periodic or not self.n_cells:
            lower, upper = self.domain.lower, self.domain.upper
            window = self.domain
        else:
            lower = np.minimum(self.domain.lower, self.centers.min(axis=0) - step)
            upper = np.maximum(self.domain.upper, self.centers.max(axis=0) + step)
            window = Domain(size=tuple(upper - lower), origin=tuple(lower), periodic=False)
        shape = tuple(max(1, math.ceil(float(v) / step)) for v in (upper - lower))
        return Grid(window, shape)

    def _basins(self) -> tuple[Grid, np.ndarray]:
        cached = getattr(self, "_basin_cache", None)
        if cached is None:
            grid = self._watershed_grid()
            length = self.watershed["length"]
            erosions = np.eye(3) if length > 0.0 else ()
            data = self.watershed_labels(grid=grid, erosions=erosions, length=length).data
            cached = (grid, np.asarray(data, dtype=np.int64))
            self._basin_cache = cached
        return cached

    def _basins_at(self, grid: Grid) -> np.ndarray:
        """The basin of the lattice voxel holding each voxel centre of ``grid`` (a point
        query: the same at every grid)."""
        lattice, data = self._basins()
        lower = np.asarray(lattice.domain.lower, dtype=float)
        h = np.asarray(lattice.spacing, dtype=float)
        idx = []
        for a in range(3):
            c = grid.centers(a)
            if self.domain.periodic:
                c = self.domain.lower[a] + np.mod(c - self.domain.lower[a], self.domain.lengths[a])
            idx.append(np.clip(np.floor((c - lower[a]) / h[a]).astype(np.int64), 0,
                               lattice.shape[a] - 1))  # fmt: skip
        return data[np.ix_(*idx)]

    def _zones(self, grid: Grid, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The least values and the zones of influence at the voxels (no watershed)."""
        key, cached = grid_key(grid), getattr(self, "_cache", None)
        if cached is not None and cached[0] == key and cached[3] >= margin:
            return cached[1], cached[2]
        f = self.fine
        best, label = self._influence(grid, self.centers, self.axes, self.aspects, self.frames,
                                      self.times, self.weights, self.cell_phases,
                                      margin)  # fmt: skip
        if f is not None and len(f["centers"]) and self.n_cells:  # (a class to be given to)
            phases = self.cell_phases[f["owner"]]
            fine_best, fine_label = self._influence(grid, f["centers"], f["axes"],
                                                    f["aspects"], f["frames"], f["times"],
                                                    f["weights"], phases, margin)  # fmt: skip
            owner = f["owner"][np.maximum(fine_label, 0)]
            if f["mode"] == "germs":
                best, label = fine_best, owner
            else:
                shifted = fine_best + f["offset"]
                label = np.where(best[-1] <= shifted[-1], label, owner)
                best = np.minimum(best, shifted)
        self._cache = (key, best, label, margin)
        return best, label

    def boundary_distances(self, shape=None, *, voxel_size=None,
                           grid: Grid | None = None) -> np.ndarray:  # fmt: skip
        """The Euclidean distance from each voxel to the boundary of its class (Voronoi and
        Laguerre cells of the Euclidean metric: convex), at most twice the erosion."""
        return self._distances(self.grid(shape, voxel_size=voxel_size, grid=grid)).copy()

    def _distances(self, grid: Grid) -> np.ndarray:
        """The distances of :meth:`boundary_distances`, kept for the last grid."""
        key, cached = grid_key(grid), getattr(self, "_distance_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        _, label = self._evaluate(grid)
        bound = 2.0 * (self.erosion or 1.0)
        out = np.full(grid.shape, bound)
        if self.n_cells > 1:
            pts = grid.center_points().reshape(-1, 3)
            v = pts - self.centers[label.reshape(-1)]
            if self.domain.periodic:
                lengths = np.asarray(self.domain.lengths, dtype=float)
                v -= lengths * np.round(v / lengths)
            dmax = float(np.sqrt(np.max(np.sum(v * v, axis=1))))
            wmax = float(np.max(self.weights)) if self.growth == "laguerre" else 0.0
            reach = bound + math.sqrt((dmax + bound) ** 2 + wmax) + 1e-9
            weights = self.weights if self.growth == "laguerre" else np.zeros(self.n_cells)
            boundary_distance(self.centers, weights, label, reach,
                              np.asarray(grid.domain.lower, dtype=float),
                              np.asarray(grid.spacing, dtype=float),
                              np.asarray(grid.shape, dtype=np.int64),
                              np.asarray(self.domain.lengths, dtype=float),
                              self.domain.periodic, out)  # fmt: skip
        self._distance_cache = (key, out)
        return out

    def _outside(self, grid: Grid, best) -> np.ndarray:
        """The voxels of no class: beyond the reach, or within the erosion of a boundary."""
        out = np.zeros(grid.shape, dtype=bool)
        if self.reach is not None:
            out |= best[-1] > self.reach
        if self.erosion is not None:
            out |= self._distances(grid) < self.erosion
        return out

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The class of each voxel (the index of its germ; the points beyond the reach:
        ``n_cells``)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        best, label = self._evaluate(grid)
        if self.has_boundary:
            label = np.where(self._outside(grid, best), self.n_cells, label)
        return VoxelImage.from_grid(label.astype(np.int32), grid, name="cell",
                                    metadata=self.image_metadata())  # fmt: skip

    def _phase_image(self, best, label, grid: Grid) -> np.ndarray:
        out = self.cell_phases[np.maximum(label, 0)] if self.n_cells else np.zeros(grid.shape)
        if self.has_boundary:
            out = np.where(self._outside(grid, best), self.boundary_phase, out)
        return out.astype(np.uint8)

    def _phases_on(self, grid: Grid) -> np.ndarray:
        best, label = self._evaluate(grid)
        return self._phase_image(best, label, grid)

    def implicit_phases(self) -> list[int]:
        """Those of the cells, and of the points of none; in a box without a germ, 0 alone, or
        that of the points beyond the reach."""
        if not self.n_cells:
            return [0 if self.reach is None else self.boundary_phase]
        phases = set(range(self.n_phases)) & set(np.unique(self.cell_phases).tolist())
        if self.has_boundary:
            phases.add(self.boundary_phase)
        return sorted(phases)

    def _cell_size(self) -> float:
        """The edge of a cube of the mean volume of a cell, in the box of the germs (those of a
        window stand around it too); in a box thinner than its cells, the edge of a square of
        their mean area, or their mean length in one long along an axis alone."""
        box = np.sort(np.maximum(self.domain.lengths, np.ptp(self.centers, axis=0)))[::-1]
        sizes = [float(np.prod(box[:d]) / self.n_cells) ** (1.0 / d) for d in (1, 2, 3)]
        return next(sizes[k] for k in (2, 1, 0) if k == 0 or box[k] >= sizes[k])

    def _scale(self) -> float:
        laguerre = self.growth == "laguerre"  # (a difference of squared distances)
        return 0.5 / self._cell_size() if laguerre else 0.5

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        """Half the least value of the germs of the phase minus that of the others (negative
        in its cells, zero on their boundaries), and with a reach, ``reach - Z`` for the points
        not reached (a phase of their own, or merged into that of some cells); exact within the
        band of the grid (four voxels, or twice the mean size of a cell where that is less),
        clipped to it beyond."""
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        if not self.n_cells:  # (no germ in the box: all of it is one phase)
            data = np.full(grid.shape, -band_of(grid), dtype=np.float32)
            return VoxelImage.from_grid(data, grid, name="level_set",
                                        metadata=self.image_metadata())  # fmt: skip
        band = min(band_of(grid), 2.0 * self._cell_size())  # (voxels larger than the cells)
        best, _ = self._evaluate(grid, band / self._scale())
        inf = np.full(grid.shape, np.inf)
        data = inf
        if phase < self.n_phases:  # cells of the phase
            own = best[phase]
            rival = np.min([best[q] for q in range(self.n_phases) if q != phase] + [inf], axis=0)
            with np.errstate(invalid="ignore"):
                data = own - rival
            if self.reach is not None:
                data = np.maximum(data, own - self.reach)
        if self.reach is not None and phase == self.boundary_phase:
            data = np.minimum(data, self.reach - best[-1])
        data = data * self._scale()
        if self.erosion is not None:  # lengths: the distance to the boundary of the class
            dist = self._distances(grid)
            if phase < self.n_phases:
                data = np.maximum(data, self.erosion - dist)
            if phase == self.boundary_phase:
                data = np.minimum(data, dist - self.erosion)
        data = np.clip(np.nan_to_num(data, nan=band), -band, band)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if self.implicit_phases() != [0, 1]:
            raise NotImplementedError(
                "function_tessellation: the functions of its phases (phase_level_set)"
            )
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def function_values(self, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        """The infimum Boolean random function ``Z(x) = ∧_k Z_k(x - x_k)`` (10.12) at the voxels
        (with two scales, of the composite functions), whose zones of influence are the
        classes."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        best, _ = self._zones(grid)
        return VoxelImage.from_grid(best[-1].astype(np.float32), grid, name="function",
                                    metadata=self.image_metadata())  # fmt: skip

    def watershed_labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None,
                         erosions=(), length: float = 0.0) -> VoxelImage:  # fmt: skip
        """The classes of the watershed of the function (Jeulin 2021, §10.4.2, Figs 10.9 to
        10.13): ``Z`` or the infimum of its erosions by segments of ``length`` along the
        directions ``erosions``, ``Z_∧(K)(x) = inf_{y ∈ K_x} Z(y)`` (10.14), flooded from the
        voxels of the germs as markers. Without erosion the basins are the zones of influence
        up to the voxels; eroded by segments, the classes stretch along them. Computed on the
        whole grid (not point by point)."""
        from scipy.ndimage import grey_erosion

        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        values = self.function_values(grid=grid).data.astype(float)
        if len(erosions) and length > 0.0:
            eroded = np.full(values.shape, np.inf)
            h = np.asarray(grid.spacing, dtype=float)
            for e in erosions:
                e = np.asarray(e, dtype=float) / np.linalg.norm(e)
                ends = np.array([-0.5, 0.5 + 1e-12]) * length
                steps = np.arange(*ends, float(h.min()))
                offsets = np.unique(np.rint(steps[:, None] * e[None, :] / h).astype(int), axis=0)
                span = np.abs(offsets).max(axis=0)
                footprint = np.zeros(tuple(2 * span + 1), dtype=bool)
                footprint[tuple((offsets + span).T)] = True
                mode = "wrap" if self.domain.periodic else "nearest"
                eroded = np.minimum(eroded, grey_erosion(values, footprint=footprint, mode=mode))
            values = eroded
        markers = np.full(grid.shape, -1, dtype=np.int64)
        lower = np.asarray(grid.domain.lower, dtype=float)
        h = np.asarray(grid.spacing, dtype=float)
        n = np.asarray(grid.shape)
        pos = self.centers
        if self.domain.periodic:
            lengths = np.asarray(self.domain.lengths, dtype=float)
            pos = lower + np.mod(pos - lower, lengths)
        idx = np.floor((pos - lower) / h).astype(int)
        inside = np.all((idx >= 0) & (idx < n), axis=1)
        for s in np.flatnonzero(inside):
            markers[tuple(idx[s])] = s
        out = watershed(np.ascontiguousarray(values), markers, bool(self.domain.periodic))
        return VoxelImage.from_grid(out.astype(np.int32), grid, name="cell",
                                    metadata=self.image_metadata())  # fmt: skip

    def summary(self) -> dict:
        return {"n_cells": self.n_cells}

    def _geometry(self) -> dict:
        return {
            "centers": self.centers.tolist(),
            "axes": self.axes.tolist(),
            "aspects": self.aspects.tolist(),
            "frames": self.frames.tolist(),
            "times": self.times.tolist(),
            "weights": self.weights.tolist(),
            "cell_phases": self.cell_phases.tolist(),
            "growth": self.growth,
            "roughness": self.roughness,
            "modes": self.modes,
            "reach": self.reach,
            "boundary_phase": self.boundary_phase,
            "n_phases": self.n_phases,
            "erosion": self.erosion,
            "watershed": self.watershed,
            "fine": None
            if self.fine is None
            else {
                k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.fine.items()
            },
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["centers"], g["axes"], g["aspects"], g["frames"], g["times"],
                   g["weights"], g["cell_phases"], growth=g["growth"],
                   roughness=g["roughness"], modes=g["modes"], reach=g["reach"],
                   boundary_phase=g["boundary_phase"], n_phases=g["n_phases"],
                   erosion=g.get("erosion"), fine=g.get("fine"),
                   watershed=g.get("watershed"), **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class FunctionTessellation(Model):
    """Random tessellation built from a Boolean random function (Jeulin 2021, ch. 10): each
    point goes to the Poisson germ whose primary function is the least there, cones
    (Voronoi), cones raised by birth times (Johnson-Mehl) or paraboloids lowered by weights
    (Laguerre), in local metrics of their own (random spheroids) and with rough boundaries;
    a growth stopped at a level leaves thick boundaries."""

    name = "function_tessellation"
    family = "Tessellations and polycrystals"
    phases: ClassVar[dict[int, str]] = {0: "cells of phase 0", 1: "cells of phase 1"}
    has_level_set: ClassVar[bool] = False
    count_label = "cells"

    intensity: float | None = param(None, doc="Germs per unit volume", unit="1/volume")
    n_cells: int | None = param(None, doc="Mean number of germs in the box (instead of "
                                "intensity)", kind="int")  # fmt: skip
    growth: str = param("voronoi", doc="voronoi (cones), johnson_mehl (cones raised by "
                        "birth times) or laguerre (paraboloids lowered by weights)",
                        kind="str")  # fmt: skip
    birth_time: float = param(
        1.0, doc="Johnson-Mehl: the births uniform on [0, birth_time] (unit speed)",
        unit="length",
    )  # fmt: skip
    radius: Distribution | None = param(
        None, doc="Laguerre: the radii R of the germs (power d^2 - R^2)", kind="distribution",
        unit="length",
    )  # fmt: skip
    aspect_ratio: Distribution = param(
        1.0, doc="Aspect ratio of the spheroidal local metric of each germ (1: Euclidean)",
        kind="distribution",
    )  # fmt: skip
    orientation: OrientationDistribution = param(
        Isotropic(), doc="Distribution of the axes of the local metrics", kind="orientation"
    )
    roughness: float = param(
        0.0, doc="Amplitude of the modulation of the radii in random directions (rough "
        "boundaries), below 1", kind="fraction",
    )  # fmt: skip
    modes: int = param(6, doc="Order of the modulation of the radii", kind="int")
    reach: float | None = param(
        None, doc="Level at which the growth stops: the points beyond, the boundary phase",
    )  # fmt: skip
    phase_fractions: tuple[float, ...] = param(
        (0.5, 0.5), doc="Probabilities of the phases of the cells", kind="floats"
    )
    boundary_phase: int | None = param(
        None, doc="Phase of the points not reached or eroded (default: after those of the "
        "cells)", kind="int",
    )  # fmt: skip
    erosion: float | None = param(
        None, doc="Radius of the ball that erodes every class: thick boundaries (Voronoi or "
        "Laguerre cells of the Euclidean metric)", unit="length",
    )  # fmt: skip
    fine_intensity: float | None = param(
        None, doc="Intensity of the germs of the second, finer scale (§10.4.2)",
        unit="1/volume",
    )  # fmt: skip
    fine_offset: float = param(
        0.0, doc="Composite functions: the fine functions raised by this level (z2)",
    )  # fmt: skip
    two_scale: str = param(
        "composite", doc="composite (the fine functions of each zone of influence join its "
        "germ's, 10.22) or germs (each fine cell to the class of its germ)", kind="str",
    )  # fmt: skip
    watershed: bool = param(
        False, doc="The classes are the basins of the watershed of the function flooded from "
        "the germs (§10.4.2), on a lattice of its own", kind="bool",
    )  # fmt: skip
    watershed_length: float = param(
        0.0, doc="watershed: the function first eroded by segments of this length along the "
        "three axes (10.14)", unit="length",
    )  # fmt: skip
    watershed_resolution: int = param(
        64, doc="watershed: cells of its lattice along the longest edge of the box", kind="int"
    )

    def _validate(self) -> None:
        if (self.intensity is None) == (self.n_cells is None):
            raise ValueError("give exactly one of intensity or n_cells")
        if self.intensity is not None:
            check_positive(self.intensity, "intensity")
        else:
            check_positive(self.n_cells, "n_cells")
        if self.growth not in GROWTHS:
            raise ValueError(f"growth: one of {', '.join(GROWTHS)}, got {self.growth!r}")
        if self.growth == "laguerre" and self.radius is None:
            raise ValueError("growth laguerre: give the radius of the germs")
        check_positive(self.birth_time, "birth_time", allow_zero=True)
        check_fraction(self.roughness, "roughness", open_interval=False)
        if self.roughness >= 1.0:
            raise ValueError("roughness: below 1")
        if self.modes < 1:
            raise ValueError("modes: a positive integer")
        p = np.asarray(self.phase_fractions, dtype=float)
        if len(p) < 1 or np.any(p < 0) or abs(p.sum() - 1.0) > 1e-6:
            raise ValueError("phase_fractions: fractions summing to 1")
        if self.reach is not None and self.growth != "laguerre":
            check_positive(self.reach, "reach")
        if self.erosion is not None:
            check_positive(self.erosion, "erosion")
            if self.growth == "johnson_mehl" or self.roughness or self.fine_intensity:
                raise ValueError(
                    "erosion: Voronoi or Laguerre cells of the Euclidean metric, "
                    "without roughness nor two scales (convex cells)"
                )
            nodes = np.append(np.asarray(self.aspect_ratio.quadrature(16)[0], dtype=float),
                              float(self.aspect_ratio.upper()))  # fmt: skip
            if np.any(nodes != 1.0):
                raise ValueError("erosion: the Euclidean metric (aspect_ratio 1)")
        if self.fine_intensity is not None:
            check_positive(self.fine_intensity, "fine_intensity")
        if self.two_scale not in TWO_SCALES:
            raise ValueError(f"two_scale: one of {', '.join(TWO_SCALES)}, got {self.two_scale!r}")
        if self.watershed:
            if self.reach is not None or self.erosion is not None:
                raise ValueError("watershed: without a reach nor an erosion (every point in a "
                                 "basin)")  # fmt: skip
            if self.watershed_resolution < 8:
                raise ValueError("watershed_resolution: at least 8 cells")
            check_positive(self.watershed_length, "watershed_length", allow_zero=True)

    @property
    def n_phases(self) -> int:
        return len(self.phase_fractions)

    @property
    def boundary(self) -> int:
        return self.n_phases if self.boundary_phase is None else int(self.boundary_phase)

    def active_phases(self) -> dict[int, str]:
        out = {k: f"cells of phase {k}" for k, p in enumerate(self.phase_fractions) if p > 0}
        if self.reach is not None or self.erosion is not None:
            out[self.boundary] = "boundaries (not reached or eroded)"
        return out

    def theta(self, domain: Domain | None = None) -> float:
        if self.intensity is not None:
            return float(self.intensity)
        if domain is None:
            raise ValueError("function_tessellation: n_cells needs the domain")
        return float(self.n_cells) / domain.volume

    def _reached(self, level) -> np.ndarray:
        """``E[|{Z_k < level}|]`` at the levels, without the modulation (unit-volume metrics)."""
        z = np.asarray(level, dtype=float)
        ball = 4.0 / 3.0 * math.pi
        t = self.birth_time
        if self.growth == "voronoi" or (self.growth == "johnson_mehl" and t == 0.0):
            return ball * np.maximum(z, 0.0) ** 3
        if self.growth == "johnson_mehl":
            return ball * (np.maximum(z, 0.0) ** 4 - np.maximum(z - t, 0.0) ** 4) / (4.0 * t)
        r, w = self.radius.quadrature(96)
        w = np.asarray(w, dtype=float) / np.sum(w)
        r2 = np.asarray(r, dtype=float) ** 2
        return ball * np.sum(w * np.maximum(z[..., None] + r2, 0.0) ** 1.5, axis=-1)

    def mean_reached_volume(self, level: float) -> float:
        """``E[|{Z_k < level}|]``: the mean volume a germ reaches at the level (10.4.3)."""
        m2, _ = modulation_moments(int(self.modes))
        return float((1.0 + 3.0 * self.roughness**2 * m2) * self._reached(level))

    def _margin(self, theta: float) -> float:
        """A distance from the box beyond which a germ owns none of its points but with a
        probability below ``e^-30`` a point: the level ``z`` of ``θ E|{Z < z}| = 30``, above
        the least value at a point with that probability, and the Euclidean distance at which
        every function exceeds it (over the least stretch of the metrics)."""
        wmax = float(self.radius.upper()) ** 2 if self.growth == "laguerre" else 0.0
        # the levels are squares of lengths with the functions of Laguerre, else lengths
        lo, hi = -wmax, theta ** (-2.0 / 3.0 if self.growth == "laguerre" else -1.0 / 3.0)
        while theta * self.mean_reached_volume(hi) < 30.0:
            lo, hi = hi, 2.0 * hi
        z = brentq(lambda v: theta * self.mean_reached_volume(v) - 30.0, lo, hi, xtol=1e-12 * hi)
        q = np.asarray(self.aspect_ratio.quadrature(64)[0], dtype=float)
        q = np.append(q, float(self.aspect_ratio.upper()))
        stretch = float(np.min(np.minimum(q ** (-2.0 / 3.0), q ** (1.0 / 3.0)))) / (
            1.0 + self.roughness
        )
        return (math.sqrt(z + wmax) if self.growth == "laguerre" else z) / stretch

    def unreached_fraction(self, domain: Domain | None = None) -> float:
        """The fraction of the points that no germ reaches: ``exp(-θ E[|{Z_k < reach}|])``."""
        if self.reach is None:
            return 0.0
        return math.exp(-self.theta(domain) * self.mean_reached_volume(self.reach))

    def _metrics(self, rng, n: int):
        """``n`` primary functions: the axes and aspect ratios of their metrics, their birth
        times and weights."""
        aspects = self.aspect_ratio.sample(rng, n)
        axes = self.orientation.sample(rng, n).reshape(n, 3)
        times = (rng.uniform(0.0, self.birth_time, n) if self.growth == "johnson_mehl"
                 else np.zeros(n))  # fmt: skip
        weights = (self.radius.sample(rng, n) ** 2 if self.growth == "laguerre"
                   else np.zeros(n))  # fmt: skip
        return axes, aspects, times, weights

    def _scalar_nodes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Nodes and probabilities of the birth times (Johnson-Mehl) or squared radii
        (Laguerre) of the functions."""
        if self.growth == "johnson_mehl" and self.birth_time > 0.0:
            x, w = np.polynomial.legendre.leggauss(n)
            return 0.5 * self.birth_time * (x + 1.0), 0.5 * w
        if self.growth == "laguerre":
            r, w = self.radius.quadrature(n)
            return np.asarray(r, dtype=float) ** 2, np.asarray(w, dtype=float) / np.sum(w)
        return np.zeros(1), np.ones(1)

    def _value(self, d, s):
        """``Z`` at the distance ``d`` of a function of time or squared radius ``s``."""
        if self.growth == "voronoi":
            return d
        if self.growth == "johnson_mehl":
            return d + s
        return d * d - s

    def _radius(self, z, s):
        """The radius of ``{Z < z}`` in its metric."""
        if self.growth == "voronoi":
            return np.maximum(z, 0.0)
        if self.growth == "johnson_mehl":
            return np.maximum(z - s, 0.0)
        return np.sqrt(np.maximum(z + s, 0.0))

    def _two_point(self, h, domain, samples: int, seed: int) -> tuple[float, float]:
        """``P(x, x + h in the same class)`` and ``P(neither reached)`` (see
        ``same_class_probability``)."""
        from scipy.interpolate import RegularGridInterpolator

        from morphogen.models.random_functions import _ball_lens

        if self.roughness:
            raise NotImplementedError("two-point probabilities: without roughness")
        theta = self.theta(domain)
        rng = np.random.default_rng(seed)
        hv = np.asarray(h, dtype=float)
        hv = np.array([0.0, 0.0, float(hv)]) if hv.ndim == 0 else hv.reshape(3)
        nodes, probs = self._scalar_nodes(16)

        def functions(n):  # |h| in drawn metrics, times or weights on the nodes, weights
            axes, q, _, _ = self._metrics(rng, n)
            t = (axes @ hv)[:, None] * axes
            v = q[:, None] ** (1.0 / 3.0) * (hv - t) + q[:, None] ** (-2.0 / 3.0) * t
            idx = np.arange(n) % len(nodes)
            weight = probs[idx] / np.bincount(idx, minlength=len(nodes))[idx]
            return np.linalg.norm(v, axis=1), nodes[idx], weight

        ak, sk, pk = functions(samples)  # the functions k of the classes
        dl, sl, pl = functions(256)  # the functions l of the flowers
        r0 = (40.0 / (theta * 4.0 / 3.0 * math.pi)) ** (1.0 / 3.0)  # θ|B(r0)| = 40
        smax = float(np.max(nodes))
        if self.growth == "voronoi":
            rmax, lo, hi = r0, 0.0, r0
        elif self.growth == "johnson_mehl":
            rmax, lo, hi = r0 + smax, 0.0, r0 + smax
        else:
            rmax, lo, hi = math.sqrt(r0 * r0 + smax), -smax, r0 * r0

        def to_z(y):  # the values from ζ, uniform in the distance (Laguerre: squared)
            return y * y + lo if self.growth == "laguerre" else y + lo

        def to_y(z):
            z = np.maximum(np.clip(z, lo, hi) - lo, 0.0)
            return np.sqrt(z) if self.growth == "laguerre" else z

        def union(z1, z2):  # E_l |B_l(x, z1) ∪ B_l(x + h, z2)|
            lens = np.zeros(np.broadcast(z1, z2).shape)
            for j in range(len(dl)):
                lens += pl[j] * _ball_lens(dl[j], self._radius(z1, sl[j]),
                                           self._radius(z2, sl[j]))  # fmt: skip
            return self._reached(z1) + self._reached(z2) - lens

        # tabulated in the sum and the difference of the ζ, symmetric: the kink of the lens
        # (the smaller ball inside at h = 0) on the boundary of the table
        top = float(to_y(hi))
        sig, tau = np.linspace(0.0, 2.0 * top, 257), top * np.linspace(0.0, 1.0, 129) ** 2
        gs, gt = np.meshgrid(sig, tau, indexing="ij")
        table = RegularGridInterpolator((sig, tau), union(to_z((gs + gt) / 2), to_z((gs - gt) / 2)))
        # y = x - A_k^{-1} r u: r on [0, r_k], the cosine c of u with A_k h on [-1, c_k(r)],
        # r_k and c_k the bounds of the points of both values below the reach (none: rmax, 1)
        x, wx = np.polynomial.legendre.leggauss(40)
        xc, wxc = np.polynomial.legendre.leggauss(16)
        a = ak[:, None]
        if self.reach is None:
            rk = np.full(samples, rmax)
        else:
            if self.growth == "voronoi":
                reach = np.full(samples, self.reach)
            elif self.growth == "johnson_mehl":
                reach = np.maximum(self.reach - sk, 0.0)
            else:
                reach = np.sqrt(np.maximum(self.reach + sk, 0.0))
            rk = np.minimum(rmax, reach)
        r = 0.5 * rk[:, None] * (x + 1.0)
        wr = 0.5 * rk[:, None] * wx * r * r  # r^2 dr
        if self.reach is None:
            ck = np.ones(r.shape)
        else:
            d2max = reach[:, None] ** 2
            with np.errstate(divide="ignore", invalid="ignore"):
                ck = (d2max - a * a - r * r) / (2.0 * a * r)
            ck = np.clip(np.where(a * r > 0, ck, np.where(a * a + r * r < d2max, 1.0, -1.0)),
                         -1.0, 1.0)  # fmt: skip
        half = 0.5 * (ck[:, None, :] + 1.0)
        c = half * (xc[None, :, None] + 1.0) - 1.0
        wc = half * wxc[None, :, None]
        d2 = np.sqrt(np.maximum(a[:, :, None] ** 2 + r[:, None, :] ** 2
                                + 2.0 * a[:, :, None] * r[:, None, :] * c, 0.0))  # fmt: skip
        z1 = np.broadcast_to(self._value(r[:, None, :], sk[:, None, None]), d2.shape)
        z2 = self._value(d2, sk[:, None, None])
        y1, y2 = to_y(z1), to_y(z2)
        f = np.exp(-theta * table((y1 + y2, np.abs(y1 - y2))))
        same = float(theta * 2.0 * math.pi * np.einsum("k,kcr,kcr,kr->", pk, f, wc, wr))
        neither = 0.0
        if self.reach is not None:
            neither = math.exp(-theta * float(union(np.array(self.reach), np.array(self.reach))))
        return same, neither

    def same_class_probability(self, h, domain: Domain | None = None, samples: int = 4096,
                               seed: int = 0) -> float:  # fmt: skip
        """``P(x, x + h in the same class)`` (10.7, 10.21): ``θ ∫ E_k exp(-θ E_l |B_l(x, z_1) ∪
        B_l(x + h, z_2)|) dy`` over the germ ``y`` of the class and its function ``k``, ``z_i =
        Z_k(x_i - y)`` (both below the reach, if any), ``B_l(c, z)`` the germs whose function
        ``l`` is below ``z`` at ``c`` (the flower of §10.4.1): two ellipsoids of the metric of
        ``l`` of volumes ``E|{Z_l < z}|``, less their lens averaged over 256 functions ``l``,
        tabulated in ``(z_1, z_2)``. ``y = x - A_k^{-1} r u`` in the metric of ``k`` (of unit
        determinant): ``z_2`` depends on ``r`` and on the cosine of ``u`` with ``A_k h``, both
        integrated by Gauss-Legendre (40 and 16 nodes); the times (Johnson-Mehl) or radii
        (Laguerre) on 16 nodes of their laws, the axes and aspect ratios drawn (``samples``
        functions ``k``). ``h``: a distance along ``z`` or a vector. With rough boundaries,
        :meth:`compact_probability` of the two points."""
        if self.roughness or self.fine_intensity is not None:
            hv = np.asarray(h, dtype=float)
            hv = np.array([0.0, 0.0, float(hv)]) if hv.ndim == 0 else hv.reshape(3)
            return self.compact_probability(np.array([np.zeros(3), hv]), domain, seed=seed)
        return self._two_point(h, domain, samples, seed)[0]

    def two_scale_probability(self, points, domain: Domain | None = None, *,
                              samples: int = 2000,
                              seed: int = 0) -> tuple[float, float]:  # fmt: skip
        """``P(K)`` with two scales (§10.4.2) and its standard error: the frequency with which
        the ``points`` fall in one class over ``samples`` realizations of the germs about
        them. No flower formula holds there: the fine germs of each zone of influence depend on
        the coarse tessellation. The label of a point is the germ of the least coarse function,
        unless a fine function raised by ``fine_offset`` is lower (``composite``, 10.22), or
        the germ of the zone of the fine germ of the least fine function (``germs``); only the
        fine germs that are least at the points need their zone. The fine germs are drawn
        within the margin of the fine intensity of the points, the coarse germs within that
        margin and the coarse one (both those of :meth:`generate`: a germ beyond owns a point
        with a probability below ``e^-30``)."""
        if self.fine_intensity is None:
            raise ValueError("two scales: give fine_intensity")
        theta = self.theta(domain)
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        fine_margin = self._margin(float(self.fine_intensity))
        coarse_margin = fine_margin + self._margin(theta)
        growth = {"voronoi": 0, "johnson_mehl": 1, "laguerre": 2}[self.growth]
        rng = np.random.default_rng(seed)
        period = np.ones(3)
        rough, modes = float(self.roughness), int(self.modes)

        def germs(intensity, margin):
            size = hi - lo + 2.0 * margin
            n = int(rng.poisson(intensity * float(np.prod(size))))
            centers = lo - margin + rng.random((n, 3)) * size
            axes, aspects, times, weights = self._metrics(rng, n)
            frames = (Rotation.random(n, random_state=rng).as_matrix() if n
                      else np.zeros((0, 3, 3)))  # fmt: skip
            return centers, axes, aspects, frames, times, weights

        def least(at, g):
            value = np.full(len(at), np.inf)
            index = np.full(len(at), -1, dtype=np.int64)
            if len(g[0]):
                least_at(growth, np.ascontiguousarray(at), *g[:4], rough, modes, g[4], g[5],
                         period, False, value, index)  # fmt: skip
            return value, index

        hits = 0
        for _ in range(int(samples)):
            coarse = germs(theta, coarse_margin)
            fine = germs(float(self.fine_intensity), fine_margin)
            vf, lf = least(pts, fine)
            owner = np.full(len(pts), -1, dtype=np.int64)
            ok = lf >= 0
            if ok.any():
                owner[ok] = least(fine[0][lf[ok]], coarse)[1]
            if self.two_scale == "germs":
                label = owner
            else:
                vc, lc = least(pts, coarse)
                label = np.where(vc <= vf + self.fine_offset, lc, owner)
            hits += int(np.all(label == label[0]) and label[0] >= 0)
        p = hits / int(samples)
        return p, math.sqrt(max(p * (1.0 - p), 1e-12) / int(samples))

    def _function_pool(self, rng, n: int):
        """``n`` primary functions (metrics, frames, times, weights) and the volume of the set
        of radius 1 of each metric (a spherical quadrature of its extent)."""
        axes, aspects, times, weights = self._metrics(rng, n)
        # the times or weights at their quantiles, shuffled: stratified
        level = rng.permutation((np.arange(n) + 0.5) / n)
        if self.growth == "johnson_mehl":
            times = self.birth_time * level
        elif self.growth == "laguerre":
            lo, hi = np.zeros(n), np.full(n, float(self.radius.upper()))
            for _ in range(60):  # the quantiles of the radii, by bisection of their law
                mid = 0.5 * (lo + hi)
                below = np.asarray(self.radius.cdf(mid), dtype=float) < level
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            weights = (0.5 * (lo + hi)) ** 2
        frames = Rotation.random(n, random_state=rng).as_matrix()
        k = np.arange(2048) + 0.5  # a Fibonacci sphere
        z = 1.0 - 2.0 * k / 2048
        phi = math.pi * (1.0 + 5**0.5) * k
        s = np.sqrt(1.0 - z * z)
        u = np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)
        volumes = np.empty(n)
        for i in range(n):
            t = u @ axes[i]
            q = aspects[i]
            d = np.sqrt((1.0 - t * t) * q ** (2.0 / 3.0) + t * t * q ** (-4.0 / 3.0))
            if self.roughness:
                w = u @ frames[i].T
                g = np.hypot(w[:, 0], w[:, 1]) ** self.modes * np.cos(
                    self.modes * np.arctan2(w[:, 1], w[:, 0])
                )
                d = d / (1.0 + self.roughness * g)
            volumes[i] = 4.0 * math.pi * float(np.mean(d**-3.0)) / 3.0
        if self.roughness:  # the mean over the frames, exact: (4/3) π E[(1 + ρ g)^3]
            m2, m3 = modulation_moments(int(self.modes))
            r = self.roughness
            volumes *= 4.0 / 3.0 * math.pi * (1.0 + 3.0 * r * r * m2 + r**3 * m3) / volumes.mean()
        return axes, aspects, frames, times, weights, volumes

    def compact_probability(self, points, domain: Domain | None = None, *,
                            directions: int | None = None, radial: int = 48,
                            samples: int = 128, pool: int | None = None,
                            seed: int = 0) -> float:  # fmt: skip
        """``P(K)``, the probability that the set of ``points`` lies in one class (Jeulin 2021,
        Theorem 10.2, (10.21), p. 320): ``θ ∫ E_k exp(-θ E_l μ(F_lk(K, y))) dy`` over the germ
        ``y`` and its function ``k``, the flower ``F_lk(K, y) = ∪_{x ∈ K} {c : Z_l(x - c) <
        Z_k(x - y)}`` (10.19). The germ is at ``y = c - A_k^{-1} ρ u`` from the centre ``c`` of
        the points in the metric of ``k`` (``dy = ρ^2 dρ du``): ``radial`` Gauss-Legendre
        nodes in ``ρ``, ``directions`` pairs of a direction ``u`` (a Fibonacci sphere) and a
        function ``k`` (512, or 2048 with rough boundaries). The mean measure of the flower is
        estimated by ``samples`` draws of the estimator of Karp and Luby over a ``pool`` of
        functions ``l`` (by default ``samples`` of them, so that each estimate goes through
        the whole pool; :func:`~morphogen.kernels.flowers.flower_measures`); the times or
        weights of the functions at their quantiles (stratified), and with rough boundaries
        the volumes of the pool scaled to their exact mean. Local metrics and rough
        boundaries included; with a reach, every point of ``K`` reached. A compact set by a
        dense sampling of its points; in convex classes (Voronoi, Laguerre), its extreme
        points suffice. A single point gives 1 (without a reach), two points
        :meth:`same_class_probability`."""
        if self.fine_intensity is not None:  # no flower formula: local realizations
            return self.two_scale_probability(points, domain, seed=seed)[0]
        theta = self.theta(domain)
        if directions is None:  # rough boundaries: the frames of the functions k vary more
            directions = 2048 if self.roughness else 512
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        centre = pts.mean(axis=0)
        rng = np.random.default_rng(seed)
        growth = {"voronoi": 0, "johnson_mehl": 1, "laguerre": 2}[self.growth]
        pool_fns = self._function_pool(rng, int(samples if pool is None else pool))
        axes, aspects, frames, times, weights = self._function_pool(rng, int(directions))[:5]
        k = np.arange(directions) + 0.5
        z = 1.0 - 2.0 * k / directions
        phi = math.pi * (1.0 + 5**0.5) * k
        sz = np.sqrt(1.0 - z * z)
        u = np.stack([sz * np.cos(phi), sz * np.sin(phi), z], axis=1)
        # the reach of the integral: the radius where a single point has e^-40 of its own
        r0 = (40.0 / (theta * 4.0 / 3.0 * math.pi)) ** (1.0 / 3.0)
        q = np.asarray(aspects, dtype=float)
        stretch = float(np.max(np.maximum(q ** (-1.0 / 3.0), q ** (2.0 / 3.0))))
        stretch *= 1.0 + self.roughness
        extra = self.birth_time if self.growth == "johnson_mehl" else 0.0
        if self.growth == "laguerre":
            extra = float(np.sqrt(np.max(pool_fns[4]))) + float(np.sqrt(np.max(weights)))
        size = float(np.max(np.linalg.norm(pts - centre, axis=1))) if len(pts) > 1 else 0.0
        rmax = (r0 + extra) * stretch + 2.0 * size
        x, w = np.polynomial.legendre.leggauss(int(radial))
        rho = 0.5 * rmax * (x + 1.0)
        wr = 0.5 * rmax * w * rho * rho
        values = np.empty((directions * len(rho), len(pts)))
        alive = np.ones(directions * len(rho), dtype=bool)
        row = 0
        for i in range(directions):
            a, qa = axes[i], aspects[i]
            # y = c - A^-1 ρ u: A^-1 = q^(-1/3) (I - a a^T) + q^(2/3) a a^T
            along = a * (u[i] @ a)
            back = qa ** (-1.0 / 3.0) * (u[i] - along) + qa ** (2.0 / 3.0) * along
            for r in rho:
                y = centre - r * back
                for j, xj in enumerate(pts):
                    dv = xj - y
                    t = dv @ a
                    d = math.sqrt(max(dv @ dv - t * t, 0.0) * qa ** (2.0 / 3.0)
                                  + t * t * qa ** (-4.0 / 3.0))  # fmt: skip
                    if self.roughness and dv @ dv > 0.0:
                        e = frames[i] @ (dv / np.linalg.norm(dv))
                        g = math.hypot(e[0], e[1]) ** self.modes * math.cos(
                            self.modes * math.atan2(e[1], e[0])
                        )
                        d /= 1.0 + self.roughness * g
                    values[row, j] = (d if growth == 0 else d + times[i] if growth == 1
                                      else d * d - weights[i])  # fmt: skip
                if self.reach is not None and np.any(values[row] > self.reach):
                    alive[row] = False
                row += 1
        measures = np.zeros(len(values))
        live = np.flatnonzero(alive)
        if len(live):
            out = np.empty(len(live))
            flower_measures(growth, pts, np.ascontiguousarray(values[live]), pool_fns[0],
                            pool_fns[1], pool_fns[2], pool_fns[3], pool_fns[4], pool_fns[5],
                            float(self.roughness), int(self.modes), int(samples),
                            int(rng.integers(2**31)), out)  # fmt: skip
            measures[live] = out
        f = np.where(alive, np.exp(-theta * measures), 0.0).reshape(directions, len(rho))
        return float(theta * 4.0 * math.pi * np.mean(f @ wr))

    def eroded_probability(self, radius: float, domain: Domain | None = None) -> float:
        """``P(B_r)``: the probability that a ball of radius ``r`` lies in one cell of the
        Poisson-Voronoi tessellation, the fraction of the classes eroded by it (§10.4.3; the
        dilated set in (10.21)). The flower of the ball seen from the germ ``y`` at ``s`` from
        its centre is star-shaped about ``y``, of radius ``2 (u·(c - y) + r)^+`` along ``u``:
        its volume ``4π/(3s) ((s + r)^4 - ((r - s)^+)^4)``, and ``P(B_r) = θ ∫ 4π s^2
        exp(-θ μ(F)) ds`` by quadrature."""
        if self.growth != "voronoi" or self.roughness:
            raise NotImplementedError(
                "eroded_probability: Poisson-Voronoi cells (see compact_probability for the others)"
            )
        theta = self.theta(domain)
        r = float(radius)
        top = (60.0 / (theta * 4.0 / 3.0 * math.pi)) ** (1.0 / 3.0) + r
        x, w = np.polynomial.legendre.leggauss(200)
        s = 0.5 * top * (x + 1.0)
        flower = np.where(
            s < r, 32.0 * math.pi / 3.0 * (r**3 + r * s * s),
            4.0 * math.pi / (3.0 * np.maximum(s, 1e-300)) * (s + r) ** 4,
        )  # fmt: skip
        ds = 0.5 * top * w
        return float(theta * np.sum(ds * 4.0 * math.pi * s * s * np.exp(-theta * flower)))

    def phase_covariance(self, h, phase: int = 1, domain: Domain | None = None,
                         samples: int = 4096, seed: int = 0) -> float:  # fmt: skip
        """``P(x, x + h in the phase)``: ``p P_s + p^2 (P_r - P_s)``, ``P_s`` the probability of
        the same class, ``P_r = 1 - 2q + P_0`` that both are reached (``q`` the unreached
        fraction, ``P_0 = exp(-θ E|B(x, reach) ∪ B(x + h, reach)|)`` that neither is), the
        classes of independent phases of probabilities ``p``; for the boundary phase, plus
        ``P_0 + 2 p (q - P_0)``."""
        phase = int(phase)
        p = float(self.phase_fractions[phase]) if phase < self.n_phases else 0.0
        same, neither = self._two_point(h, domain, samples, seed)
        q = self.unreached_fraction(domain)
        out = p * same + p * p * (1.0 - 2.0 * q + neither - same)
        if self.reach is not None and phase == self.boundary:
            out += neither + 2.0 * p * (q - neither)
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> InfluenceTessellation:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        theta = self.theta(domain)
        window = domain if domain.periodic else domain.dilated(self._margin(theta))
        n = int(rng.poisson(theta * window.volume))
        centers = window.lower + rng.random((n, 3)) * window.lengths
        axes, aspects, times, weights = self._metrics(rng, n)
        frames = Rotation.random(n, random_state=rng).as_matrix() if n else np.zeros((0, 3, 3))
        p = np.asarray(self.phase_fractions, dtype=float)
        cell_phases = rng.choice(len(p), size=n, p=p / p.sum())
        fine = None
        if self.fine_intensity is not None:
            m = int(rng.poisson(self.fine_intensity * window.volume))
            f_centers = window.lower + rng.random((m, 3)) * window.lengths
            f_axes, f_aspects, f_times, f_weights = self._metrics(rng, m)
            f_frames = (Rotation.random(m, random_state=rng).as_matrix() if m
                        else np.zeros((0, 3, 3)))  # fmt: skip
            # the zone of influence of each fine germ: the germ of the least function there
            owner = np.zeros(m, dtype=np.int64)
            if m and n:
                least = np.empty(m)
                growth = {"voronoi": 0, "johnson_mehl": 1, "laguerre": 2}[self.growth]
                least_at(growth, f_centers, centers, axes, aspects, frames,
                         float(self.roughness), int(self.modes), times, weights,
                         np.asarray(domain.lengths, dtype=float), domain.periodic, least,
                         owner)  # fmt: skip
            fine = {"centers": f_centers, "axes": f_axes, "aspects": f_aspects,
                    "frames": f_frames, "times": f_times, "weights": f_weights, "owner": owner,
                    "offset": float(self.fine_offset), "mode": self.two_scale}  # fmt: skip
        return InfluenceTessellation(
            domain, centers, axes, aspects, frames, times, weights, cell_phases,
            growth=self.growth, roughness=self.roughness, modes=self.modes, reach=self.reach,
            boundary_phase=self.boundary, n_phases=self.n_phases, erosion=self.erosion,
            fine=fine, model=self, seed=seed_info,
            watershed=({"resolution": self.watershed_resolution,
                        "length": self.watershed_length} if self.watershed else None),
        )  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return self.theta(domain) * domain.volume

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.intensity is not None or domain is not None:
            theta = self.theta(domain)
            out["intensity"] = theta
            out["mean_cell_volume"] = 1.0 / theta
            q = self.unreached_fraction(domain)
            if self.erosion is not None and self.growth == "voronoi":
                q = 1.0 - self.eroded_probability(self.erosion, domain)
                out["eroded_boundary_fraction"] = q
            if self.erosion is None or self.growth == "voronoi":
                for k, p in enumerate(self.phase_fractions):
                    out[f"phase_fraction_{k}"] = (1.0 - q) * float(p)
            if self.reach is not None:
                out["unreached_fraction"] = q
        return out
