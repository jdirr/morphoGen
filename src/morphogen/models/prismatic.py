"""The prismatic layer of mollusc shells: calcite prisms whose sections coarsen with the
growth of the shell as a two-dimensional polycrystal under normal grain growth.

Between the organic periostracum and the inner nacre, the shell of the fan mussel *Pinna
nobilis* is a layer a few millimetres thick of calcite prisms, tens of micrometres wide
and up to millimetres long, wrapped in organic envelopes about 1 um thick (Bayerlein et
al. 2014). Its sections normal to the growth axis are space-filling polygons with curved
sides and triple junctions near 120 degrees. Along the axis, from the periostracum to the
nacre, a prism smaller than its neighbours loses its sides one by one (6, 5, 4, 3) and
tapers into a cone that vanishes, while the larger ones widen: the mean radius of the
sections grows from about 24 to 33 um over 1.1 to 1.8 mm of shell (3.1 to 5.5 um per mm in
three samples), and the distribution of the radius over its mean is the same at every
height. The sections coarsen as a two-dimensional polycrystal under normal grain growth,
the height playing the role of time (Bayerlein et al. 2014).

The model grows such a layer along ``axis``. Germs of the plane normal to it (points of
a random sequential addition at least ``regularity`` jamming distance apart; Poisson
points for 0) give Voronoi cells, the organic pattern from which the first prisms grow on
the periostracum (Checa et al. 2005), that coarsen by curvature-driven normal grain growth
(:mod:`morphogen.automata.grain_growth`: threshold dynamics, the interfaces finer than
the cells). The section at the height ``z`` above the base of the domain is the
tessellation after the time ``t = t0 + c z / k_t``, with ``c`` the asked growth of the mean
area per unit height (``coarsening``) and ``k_t`` the rate of the mean area per unit time in
the self-similar regime of the scheme (:data:`~morphogen.automata.grain_growth.MEAN_AREA_RATE`,
measured): there the mean area grows linearly with the height, ``<A>(z) = pi radius^2 + c
z``, the growth exponent 2 of the radius of Burke and Turnbull (1952). (Bayerlein et al.
fitted a radius linear in the height, the exponent 1 that a drag of the triple junctions
gives, Zöllner and Rios 2014; over their range of radii the two laws differ by 1 %.) The
base of the domain, at the time ``t0``, is the section whose mean area reaches ``pi
radius^2``, after a coarsening that multiplied the mean area of the cells of the germs by
``precoarsening``: 1 starts on their Voronoi tessellation, 2.5 and more on the
self-similar sections, whose scaled distribution no longer changes.

The prisms are the grains followed from section to section (their labels): none appears
above the base, and each tapers and ends where its grain vanishes. The area of a prism of
``n`` sides changes as ``dA/dz = K' (n - 6)`` (von Neumann 1952; Mullins 1956), with ``K' =
c VON_NEUMANN_RATE / MEAN_AREA_RATE`` (0.925 c, measured), and the sections have six sides
on average (Euler's relation with triple junctions). The organic walls (phase 0) are the
points closer than half of ``wall_thickness`` to the boundary of their prism, the calcite
(phase 1) the rest. Each prism is a crystal of calcite: its c-axis (the third axis of the
crystal) about the growth axis, tilted by a von Mises-Fisher law of RMS angle
``misorientation``, and turned about it by a uniform angle (a fibre texture).

The sections are those of the cubic cells of ``cell_size`` (an eighth of the radius at
most: the rates of the scheme are measured with 8 cells per radius and more) along the
axis, each at the time of its height (the nearest step). Each cell keeps its prism, the
two prisms across its nearest interfaces and its distances to them; at any point, the
signed distance to each interface between two prisms is interpolated (bilinearly in the
plane, linearly along the axis) from the cells that know it, the point belongs to the
prism whose interfaces all lie farthest on its side, and its distance to the boundary of
the prism is the nearest of them. The interfaces are then straight between the centres
of the cells, and a wall thinner than the cells keeps its thickness at any resolution
(within 3 % of the walls of a Voronoi tessellation for walls from 0.1 to 3 cells, the
exact cells given). A periodic domain gives sections periodic in their plane; along the
axis the layer coarsens, its top and bottom differing by the coarsening over the height
of the domain. A domain that is not periodic is a window of a periodic computation wider
by three mean radii of the top on each side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._jit import njit, prange
from morphogen._utils import check_positive
from morphogen.automata.grain_growth import (
    MEAN_AREA_RATE,
    RADII_PER_SIGMA,
    VON_NEUMANN_RATE,
    GrainGrowth,
)
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.lattice_field import _decode, _encode, lattice_shape
from morphogen.models.planar import hardcore_germs, jamming_distance, plane_axes
from morphogen.orientations import Aligned, VonMisesFisher, fibre_orientations
from morphogen.seeding import SeedLike, make_rng

#: Ratio of the root mean square radius of the sections to their mean radius in the
#: self-similar regime: 1.068 to 1.076 over fourteen runs of the scheme (measured)
RADIUS_RATIO = 1.07
#: Levels of the distances stored (an unsigned integer of 16 bits up to the cap)
_LEVELS = 65535
#: Most interfaces around a point
_PAIRS = 16


# -- the functions of the prisms at points -------------------------------------------------


@njit(cache=True)
def _corner(x, n, periodic):
    """The cells around the fractional coordinate ``x`` (the centres of the cells at the
    integers) along an axis of ``n`` cells, and the weight of the second."""
    if periodic:
        i0 = math.floor(x)
        t = x - i0
        i0 %= n
        return i0, (i0 + 1) % n, t
    if x <= 0.0:
        return 0, 0, 0.0
    if x >= n - 1:
        return n - 1, n - 1, 0.0
    i0 = math.floor(x)
    return i0, i0 + 1, x - i0


@njit(cache=True)
def _prism_at(grains, across, near, across2, near2, cap, k0, k1, tz, i0, i1, tu, j0, j1,
              tv, ck, ci, cj, cw, pa, pb, ps):  # fmt: skip
    """The prism of a point and its distance to the boundary of the prism, from the eight
    cells around it. The interfaces are the pairs of prisms ``pa < pb`` that the cells
    know (a prism and one of the two across); the signed distance to each, positive on the
    side of ``pa``, is interpolated over the cells in one of its prisms: the distance of a
    cell to the interface if it knows it, otherwise its distance to its farther interface
    (no nearer than that). The point belongs to the prism of a cell whose nearest
    interface lies farthest on its side."""
    m = 0
    for corner in range(8):
        w = (tz if corner & 4 else 1.0 - tz) * (tu if corner & 1 else 1.0 - tu)
        w *= tv if corner & 2 else 1.0 - tv
        if w <= 0.0:
            continue
        ck[m] = k1 if corner & 4 else k0
        ci[m] = i1 if corner & 1 else i0
        cj[m] = j1 if corner & 2 else j0
        cw[m] = w
        m += 1
    n_pairs = 0
    for c in range(m):
        a = grains[ck[c], ci[c], cj[c]]
        for q in range(2):
            b = across[ck[c], ci[c], cj[c]] if q == 0 else across2[ck[c], ci[c], cj[c]]
            if b == a:
                continue
            lo = min(a, b)
            hi = max(a, b)
            found = False
            for p in range(n_pairs):
                if pa[p] == lo and pb[p] == hi:
                    found = True
                    break
            if not found and n_pairs < pa.shape[0]:
                pa[n_pairs] = lo
                pb[n_pairs] = hi
                n_pairs += 1
    for p in range(n_pairs):
        s = 0.0
        ws = 0.0
        for c in range(m):
            k, i, j = ck[c], ci[c], cj[c]
            a = grains[k, i, j]
            if a != pa[p] and a != pb[p]:
                continue
            other = pb[p] if a == pa[p] else pa[p]
            b2 = across[k, i, j]
            b3 = across2[k, i, j]
            if b2 == other:
                d = near[k, i, j]
            elif b3 == other or b3 != a:
                d = near2[k, i, j]
            elif b2 != a:
                d = near[k, i, j]
            else:
                d = cap
            s += cw[c] * (d if a == pa[p] else -d)
            ws += cw[c]
        ps[p] = s / ws
    label = grains[ck[0], ci[0], cj[0]]
    best = -np.inf
    for c in range(m):
        g = grains[ck[c], ci[c], cj[c]]
        phi = cap
        for p in range(n_pairs):
            if pa[p] == g:
                phi = min(phi, ps[p])
            elif pb[p] == g:
                phi = min(phi, -ps[p])
        if phi > best:
            best = phi
            label = g
    return label, min(cap, max(0.0, best))


@njit(parallel=True, cache=True)
def _layer(grains, across, near, across2, near2, cap, z, us, vs, periodic, labels, out):
    """The prisms and distances of the points of a layer of a grid normal to the axis:
    the fractional section ``z`` and cells ``us``, ``vs`` along the two axes of the plane."""
    nz, nu, nv = grains.shape
    k0, k1, tz = _corner(z, nz, False)
    for i in prange(us.shape[0]):
        ck = np.empty(8, np.int64)
        ci = np.empty(8, np.int64)
        cj = np.empty(8, np.int64)
        cw = np.empty(8)
        pa = np.empty(_PAIRS, np.int32)
        pb = np.empty(_PAIRS, np.int32)
        ps = np.empty(_PAIRS)
        i0, i1, tu = _corner(us[i], nu, periodic)
        for j in range(vs.shape[0]):
            j0, j1, tv = _corner(vs[j], nv, periodic)
            lab, d = _prism_at(grains, across, near, across2, near2, cap, k0, k1, tz, i0, i1,
                               tu, j0, j1, tv, ck, ci, cj, cw, pa, pb, ps)  # fmt: skip
            labels[i, j] = lab
            out[i, j] = d


@njit(parallel=True, cache=True)
def _points(grains, across, near, across2, near2, cap, zs, us, vs, periodic, labels, out):
    """The prisms and distances at points (fractional sections and cells)."""
    nz, nu, nv = grains.shape
    n = zs.shape[0]
    chunk = 1024
    for block in prange((n + chunk - 1) // chunk):
        ck = np.empty(8, np.int64)
        ci = np.empty(8, np.int64)
        cj = np.empty(8, np.int64)
        cw = np.empty(8)
        pa = np.empty(_PAIRS, np.int32)
        pb = np.empty(_PAIRS, np.int32)
        ps = np.empty(_PAIRS)
        for p in range(block * chunk, min(n, (block + 1) * chunk)):
            k0, k1, tz = _corner(zs[p], nz, False)
            i0, i1, tu = _corner(us[p], nu, periodic)
            j0, j1, tv = _corner(vs[p], nv, periodic)
            lab, d = _prism_at(grains, across, near, across2, near2, cap, k0, k1, tz, i0, i1,
                               tu, j0, j1, tv, ck, ci, cj, cw, pa, pb, ps)  # fmt: skip
            labels[p] = lab
            out[p] = d


# -- the realizations ----------------------------------------------------------------------


@register_kind
class PrismaticStructure(Microstructure):
    """Prisms along ``axis`` known by their sections. In section ``k`` (at the height
    ``heights[k]``), each cell holds its prism (``grains``), the prisms across its two
    nearest interfaces (``across``, ``across2``; its own prism for none) and its distances
    to them (``near``, ``near2``, stored on 16 bits up to ``cap``), on cells of ``spacing``
    from the corner ``origin`` of the plane (the box of a periodic domain; around a window,
    one more cell on each side). The prisms are the grains of the cells, numbered first;
    the grains only across their interfaces (beyond the margin of a window) follow. Phase
    1 (calcite) lies farther than half of ``wall`` from the boundary of its prism, phase 0
    (the organic walls) nearer. ``orientations``: the Bunge angles of the prisms
    (degrees); ``ends``: the height at which each prism vanishes (NaN for those that reach
    the top); ``statistics``: the number of grains and their mean area in the plane of the
    computation, section by section."""

    kind = "prismatic_layer"
    pointwise = True
    #: The interpolated distances near the walls have slopes up to about sqrt(2)
    lipschitz = 2.0

    def __init__(self, domain, axis, origin, spacing, heights, wall, cap, grains, across,
                 near, across2, near2, orientations=None, ends=None, statistics=None,
                 **kwargs):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.origin = np.asarray(origin, dtype=float).reshape(2)
        self.spacing = np.asarray(spacing, dtype=float).reshape(2)
        self.heights = np.asarray(heights, dtype=float).reshape(-1)
        self.wall = float(wall)
        self.cap = float(cap)
        self.grains = np.ascontiguousarray(grains, dtype=np.int32)
        self.across = np.ascontiguousarray(across, dtype=np.int32)
        self.across2 = np.ascontiguousarray(across2, dtype=np.int32)
        self.levels = []
        for name, levels in (("near", near), ("near2", near2)):
            levels = np.asarray(levels)
            if levels.dtype != np.uint16 or levels.shape != self.grains.shape:
                raise ValueError(f"{name}: levels of 16 bits, one per cell")
            self.levels.append(np.ascontiguousarray(levels))
        scale = np.float32(self.cap / _LEVELS)
        self.near = self.levels[0].astype(np.float32) * scale
        self.near2 = self.levels[1].astype(np.float32) * scale
        if not (self.grains.shape == self.across.shape == self.across2.shape):
            raise ValueError("grains, across and across2: the same shape")
        if self.grains.shape[0] != len(self.heights):
            raise ValueError("heights: one per section")
        n = int(self.grains.max(initial=-1)) + 1  # the prisms: the grains of the cells
        self.orientations = (
            None if orientations is None else np.asarray(orientations, dtype=float).reshape(-1, 3)
        )
        self.ends = (
            np.full(n, np.nan)
            if ends is None
            else np.array([np.nan if e is None else float(e) for e in ends], dtype=float)
        )
        self.statistics = dict(statistics or {})
        #: the phase of each prism (its calcite; its walls are those of the voxels)
        self.cell_phases = np.ones(len(self.ends), dtype=np.uint8)

    # -- the sections ------------------------------------------------------------------------

    @property
    def n_prisms(self) -> int:
        return len(self.ends)

    @property
    def n_sections(self) -> int:
        return len(self.heights)

    @property
    def has_labels(self) -> bool:
        return True

    @property
    def _margin(self) -> int:
        return 0 if self.domain.periodic else 1

    def section(self, k: int) -> np.ndarray:
        """The prisms of the cells of section ``k`` over the domain (an image of their
        labels, along the two axes of the plane in increasing order)."""
        m = self._margin
        g = self.grains[int(k)]
        return g[m : g.shape[0] - m, m : g.shape[1] - m].copy()

    def lattice(self) -> Grid:
        """The grid of the cells of the computation over the domain (its sections)."""
        b, c = plane_axes(self.axis)
        shape = [0, 0, 0]
        m = self._margin
        shape[b] = self.grains.shape[1] - 2 * m
        shape[c] = self.grains.shape[2] - 2 * m
        shape[self.axis] = self.n_sections
        return Grid(self.domain, tuple(shape))

    def _fractional(self, coordinate, i: int) -> np.ndarray:
        """Coordinates along the axis ``i`` of the plane (0 or 1) in cells, their centres at
        the integers."""
        return (np.asarray(coordinate, dtype=float) - self.origin[i]) / self.spacing[i] - 0.5

    def _section_index(self, z) -> np.ndarray:
        """Heights in sections, the sections at the integers (equally spaced)."""
        z = np.asarray(z, dtype=float)
        if len(self.heights) < 2:
            return np.zeros_like(z)
        dz = (self.heights[-1] - self.heights[0]) / (len(self.heights) - 1)
        return (z - self.heights[0]) / dz

    @property
    def _arrays(self):
        return self.grains, self.across, self.near, self.across2, self.near2, self.cap

    def _evaluate_grid(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        """The prisms and the distances to their boundaries at the voxel centres of a grid."""
        b, c = plane_axes(self.axis)
        us = self._fractional(grid.centers(b), 0)
        vs = self._fractional(grid.centers(c), 1)
        zs = self._section_index(grid.centers(self.axis))
        labels = np.empty((len(zs), len(us), len(vs)), dtype=np.int32)
        dist = np.empty((len(zs), len(us), len(vs)), dtype=np.float32)
        periodic = bool(self.domain.periodic)
        lab = np.empty((len(us), len(vs)), dtype=np.int32)
        out = np.empty((len(us), len(vs)))
        for k, z in enumerate(zs):
            _layer(*self._arrays, float(z), us, vs, periodic, lab, out)
            labels[k] = lab
            dist[k] = out
        return np.moveaxis(labels, 0, self.axis), np.moveaxis(dist, 0, self.axis)

    def _evaluate_points(self, points) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.domain.periodic:
            pts = self.domain.wrap(pts)
        b, c = plane_axes(self.axis)
        us = np.ascontiguousarray(self._fractional(pts[:, b], 0))
        vs = np.ascontiguousarray(self._fractional(pts[:, c], 1))
        zs = np.ascontiguousarray(self._section_index(pts[:, self.axis]))
        labels = np.empty(len(pts), dtype=np.int32)
        dist = np.empty(len(pts))
        _points(*self._arrays, zs, us, vs, bool(self.domain.periodic), labels, dist)
        return labels, dist

    def _grid_of(self, shape, voxel_size, grid) -> Grid:
        if shape is None and voxel_size is None and grid is None:
            return self.lattice()
        return self.grid(shape, voxel_size=voxel_size, grid=grid)

    def _calcite(self, dist: np.ndarray) -> np.ndarray:
        if self.wall <= 0.0:
            return np.ones(dist.shape, dtype=bool)
        return dist > 0.5 * self.wall

    # -- discretization ----------------------------------------------------------------------

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        """Phase image: 1 (calcite) farther than half a wall from the boundary of its prism,
        0 (organic walls) nearer; by default on the cells of the computation."""
        grid = self._grid_of(shape, voxel_size, grid)
        ss = int(supersampling)
        meta = self.image_metadata()
        if ss == 1:
            data = self._calcite(self._evaluate_grid(grid)[1]).astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=meta)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self._calcite(self._evaluate_grid(fine)[1]).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=meta)

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the prisms (``int32`` labels, the walls in the prism of their side)."""
        grid = self._grid_of(shape, voxel_size, grid)
        data = self._evaluate_grid(grid)[0]
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Half the wall less the distance to the boundary of the prism: negative in the
        calcite, the signed distance to the walls near them (down to ``wall / 2 - cap``)."""
        grid = self._grid_of(shape, voxel_size, grid)
        dist = self._evaluate_grid(grid)[1]
        data = (np.float32(0.5 * self.wall) - dist).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """As :meth:`level_set`, at the points (a distance within ``cap`` of the walls)."""
        return 0.5 * self.wall - self._evaluate_points(points)[1]

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the calcite of the prisms (phase 1)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = self._calcite(self._evaluate_points(pts)[1])
        if not self.domain.periodic:
            out &= np.all((pts >= self.domain.lower) & (pts <= self.domain.upper), axis=1)
        return out

    def prisms_at(self, points) -> np.ndarray:
        """The prism of each point (its label)."""
        return self._evaluate_points(points)[0]

    # -- description -------------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"n_prisms": self.n_prisms, "n_sections": self.n_sections}
        areas = self.statistics.get("mean_area")
        if areas:
            out["mean_area_base"] = float(areas[0])
            out["mean_area_top"] = float(areas[-1])
        return out

    def _geometry(self) -> dict:
        return {
            "axis": self.axis,
            "origin": self.origin.tolist(),
            "spacing": self.spacing.tolist(),
            "heights": self.heights.tolist(),
            "wall": self.wall,
            "cap": self.cap,
            "grains": _encode(self.grains),
            "across": _encode(self.across),
            "near": _encode(self.levels[0]),
            "across2": _encode(self.across2),
            "near2": _encode(self.levels[1]),
            "orientations": None if self.orientations is None else self.orientations.tolist(),
            "ends": [float(e) if np.isfinite(e) else None for e in self.ends],
            "statistics": self.statistics,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["axis"],
            geometry["origin"],
            geometry["spacing"],
            geometry["heights"],
            geometry["wall"],
            geometry["cap"],
            _decode(geometry["grains"]),
            _decode(geometry["across"]),
            _decode(geometry["near"]),
            _decode(geometry["across2"]),
            _decode(geometry["near2"]),
            orientations=geometry.get("orientations"),
            ends=geometry.get("ends"),
            statistics=geometry.get("statistics"),
            **kwargs,
        )


# -- the model -------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class PrismaticLayer(Model):
    """The prismatic layer of mollusc shells (*Pinna nobilis*): calcite prisms along
    ``axis`` in organic walls, whose sections coarsen with the height as a two-dimensional
    polycrystal under normal grain growth (Bayerlein et al. 2014; see the module)."""

    name = "prismatic_layer"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {0: "organic walls", 1: "calcite prisms"}
    count_label = "prisms"

    radius: float = param(
        1.0, doc="Mean radius of the prisms at the base of the domain: the radius of the disc "
        "of their mean area", unit="length",
    )  # fmt: skip
    coarsening: float = param(
        0.04, doc="Growth of the mean area of the sections of the prisms per unit height, in "
        "the self-similar regime (an area per length; 0: sections that do not change)",
        unit="length",
    )  # fmt: skip
    wall_thickness: float = param(
        0.04, doc="Thickness of the organic walls between the prisms (0: no walls, a "
        "polycrystal of prisms)", unit="length",
    )  # fmt: skip
    regularity: float = param(
        0.7, doc="Least distance of the germs of the first cells, in jamming distances (0: "
        "Poisson germs)", kind="fraction",
    )  # fmt: skip
    precoarsening: float = param(
        3.0, doc="Mean area of the prisms at the base of the domain over that of the Voronoi "
        "cells of their germs (1: the base is their tessellation; 2.5 and more: the "
        "self-similar sections of the coarsening)",
    )  # fmt: skip
    misorientation: float = param(
        0.0, doc="RMS angle of the c-axes of the calcite of the prisms to the growth axis, in "
        "degrees (a von Mises-Fisher law; 0: along the axis)", unit="deg",
    )  # fmt: skip
    axis: int = param(
        2, doc="Growth axis, from the periostracum to the nacre (0: x, 1: y, 2: z)", kind="int"
    )
    cell_size: float | None = param(
        None, doc="Edge of the cubic cells of the computation: the pixels of the sections and "
        "their spacing along the axis (default: radius / 8)", unit="length",
    )  # fmt: skip

    def _validate(self) -> None:
        r = check_positive(self.radius, "radius")
        check_positive(self.coarsening, "coarsening", allow_zero=True)
        w = check_positive(self.wall_thickness, "wall_thickness", allow_zero=True)
        if w >= r:
            raise ValueError("wall_thickness: thinner than the radius of the prisms")
        if not 0.0 <= self.regularity <= 0.95:
            raise ValueError("regularity: from 0 (Poisson germs) to 0.95 (near jamming)")
        if not 1.0 <= self.precoarsening <= 20.0:
            raise ValueError("precoarsening: a ratio of mean areas from 1 to 20")
        if not 0.0 <= self.misorientation <= 90.0:
            raise ValueError("misorientation: an RMS angle from 0 to 90 degrees")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if self.cell_size is not None:
            h = check_positive(self.cell_size, "cell_size")
            if r < 8.0 * h * (1.0 - 1e-9):
                raise ValueError(
                    "cell_size: at most an eighth of the radius (the coarsening is measured "
                    "with 8 cells per radius and more)"
                )
            if r / math.sqrt(self.precoarsening) < 2.0 * h:
                raise ValueError(
                    "cell_size: the cells of the germs (radius / sqrt(precoarsening)) at least "
                    "two cells in radius"
                )

    @property
    def cell(self) -> float:
        """Edge of the cells of the computation."""
        return self.radius / 8.0 if self.cell_size is None else float(self.cell_size)

    @property
    def base_area(self) -> float:
        """Mean area of the sections of the prisms at the base of the domain."""
        return math.pi * self.radius**2

    def texture(self):
        """Law of the c-axes of the prisms: along the growth axis, or a von Mises-Fisher law
        about it of concentration ``2 / s^2`` (``s``: the RMS angle, in radians)."""
        e = [0.0, 0.0, 0.0]
        e[self.axis] = 1.0
        if self.misorientation == 0.0:
            return Aligned(tuple(e))
        s = math.radians(self.misorientation)
        return VonMisesFisher(kappa=2.0 / (s * s), axis=tuple(e))

    # -- generation --------------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrismaticStructure:
        rng, seed_info = make_rng(seed)
        a = self.axis
        b, c = plane_axes(a)
        shape = lattice_shape(domain, self.cell)
        spacing = domain.lengths / np.array(shape, dtype=float)
        hb, hc, hz = (float(spacing[i]) for i in (b, c, a))
        nb, nc, nz = shape[b], shape[c], shape[a]
        h = math.sqrt(hb * hc)
        a0 = self.base_area
        top = a0 + self.coarsening * float(domain.lengths[a])
        if domain.periodic:
            mb = mc = 0
        else:  # a window of a periodic computation wider by three mean radii of the top
            margin = 3.0 * math.sqrt(top / math.pi)
            mb, mc = (max(2, math.ceil(margin / s)) for s in (hb, hc))
        sim = (nb + 2 * mb, nc + 2 * mc)
        area = sim[0] * hb * sim[1] * hc
        mean = self.precoarsening * area / a0
        n = max(2, round(mean)) if domain.periodic else max(2, int(rng.poisson(mean)))
        germs = hardcore_germs(n, (sim[0] * hb, sim[1] * hc),
                               self.regularity * jamming_distance(n, area), rng)  # fmt: skip
        euler = fibre_orientations(rng, n, self.texture())
        growth = GrainGrowth.voronoi(germs, sim, (hb, hc), follow=RADII_PER_SIGMA)
        # the coarsening below the domain, until the mean area of its base
        target = area / a0
        limit = 1000 + 50.0 * a0 / (MEAN_AREA_RATE * growth.step_time)
        while self.precoarsening > 1.0 and growth.count() > target and growth.steps < limit:
            growth.step()
        base, start = growth.steps, growth.time
        # the sections, one per layer of cells along the axis, at the heat times of their
        # heights (the nearest steps)
        cap = 0.5 * self.wall_thickness + 2.0 * h
        e = 0 if domain.periodic else 1
        window = (slice(mb - e, mb + nb + e), slice(mc - e, mc + nc + e))
        store = (nz, nb + 2 * e, nc + 2 * e)
        grains, across, across2 = (np.empty(store, dtype=np.int32) for _ in range(3))
        near, near2 = (np.empty(store, dtype=np.uint16) for _ in range(2))
        heights = float(domain.lower[a]) + (np.arange(nz) + 0.5) * hz
        gone = np.full(n, np.nan)
        stats: dict[str, list] = {"height": [], "n_grains": [], "mean_area": []}
        state = -1
        for k in range(nz):
            growth.advance(start + self.coarsening * (k + 0.5) * hz / MEAN_AREA_RATE)
            if growth.steps == base:  # a step at least, whose convolutions give the walls
                growth.step()
            if growth.steps != state:  # a new state (sections may share one)
                state = growth.steps
                d2, a2, d3, a3 = growth.distance(cap)
                section = (
                    growth.lab1[window],
                    a2[window],
                    a3[window],
                    np.rint(np.clip(d2[window], 0.0, cap) * (_LEVELS / cap)),
                    np.rint(np.clip(d3[window], 0.0, cap) * (_LEVELS / cap)),
                )
                alive = growth.present()
                count = int(np.count_nonzero(alive))
            grains[k], across[k], across2[k], near[k], near2[k] = section
            gone[np.isnan(gone) & ~alive] = heights[k]
            stats["height"].append(float(heights[k]))
            stats["n_grains"].append(count)
            stats["mean_area"].append(area / count)
        stats["steps"] = [int(base), int(growth.steps)]
        # the prisms: the grains of the cells kept, in the order of their germs; then the
        # grains only across their interfaces (beyond the margin of a window)
        present = np.unique(grains)
        beyond = np.setdiff1d(np.union1d(np.unique(across), np.unique(across2)), present)
        relabel = np.full(n, -1, dtype=np.int32)
        relabel[present] = np.arange(len(present), dtype=np.int32)
        relabel[beyond] = len(present) + np.arange(len(beyond), dtype=np.int32)
        return PrismaticStructure(
            domain,
            a,
            (float(domain.lower[b]) - e * hb, float(domain.lower[c]) - e * hc),
            (hb, hc),
            heights,
            self.wall_thickness,
            cap,
            relabel[grains],
            relabel[across],
            near,
            relabel[across2],
            near2,
            orientations=euler[present],
            ends=[None if np.isnan(g) else float(g) for g in gone[present]],
            statistics=stats,
            model=self,
            seed=seed_info,
        )

    # -- theory ------------------------------------------------------------------------------

    def expected_count(self, domain: Domain) -> float:
        """Mean number of prisms at the base of the domain (the others end below its top)."""
        b, c = plane_axes(self.axis)
        return float(domain.lengths[b] * domain.lengths[c] / self.base_area)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The self-similar coarsening: the mean area at the base, the mean radius there
        (the radius of the mean area over :data:`RADIUS_RATIO`), the growth of the mean area
        per unit height, the constant ``K'`` of ``dA/dz = K' (n - 6)`` (the ratio of the two
        rates of the scheme), the mean number of sides (6) and the angle of the triple
        junctions; with a domain, the mean area at its top."""
        out = {
            "mean_area": self.base_area,
            "mean_radius": self.radius / RADIUS_RATIO,
            "coarsening_rate": self.coarsening,
            "von_neumann_slope": self.coarsening * VON_NEUMANN_RATE / MEAN_AREA_RATE,
            "mean_sides": 6.0,
            "junction_angle": 120.0,
        }
        if domain is not None:
            out["mean_area_top"] = self.base_area + self.coarsening * float(
                domain.lengths[self.axis]
            )
        return out


__all__ = ["RADIUS_RATIO", "PrismaticLayer", "PrismaticStructure"]
