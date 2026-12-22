"""Fruit tissues: the parenchyma of apple and pear, polyhedral cells with thin walls, the air
spaces between them, and the stone cells of pear.

The flesh of apple and pear (the cortex) is a parenchyma: cells of a few tens to a few hundred
micrometres, their primary walls a micrometre or two thick, filled with a liquid under the
turgor pressure, and air spaces between them that carry the gases of respiration (Verboven et
al. 2008). Apple cortex holds 23.0 % of air, pear cortex 5.1 % ('Jonagold' and 'Conference',
Verboven et al. 2008, by synchrotron tomography): the voids of apple are large and irregular,
often larger than the cells, of lysigenous origin, and form an incompletely connected network
whose long voids run radially; those of pear are small channels with triangular to polygonal
concave sections, of schizogenous origin, which surround every cell in a continuous network,
except in the groups of brachysclereids (stone cells, strongly lignified) around which the
cells grow radially (Verboven et al. 2008). The cells of the apple cortex grow from about 50 um
at the periphery to 300 um inside, elongated radially in radial columns (Khan and Vincent
1990). Herremans et al. (2015) measured the cells and voids of four cultivars of apple and
pear in 3D; Mebatsion et al. modelled the cells of fruit tissues by tessellations.

**The cells.** The germs of the cells are placed by random sequential addition (spheres of their
sizes, scaled to fill a third of the box) in the preimage of the box by the stretch ``A =
diag(t)``, ``t = e^(2/3)`` along the radial ``axis`` and ``e^(-1/3)`` across (``e`` the
``elongation``, a map that keeps volumes), and the cells are the images of their Laguerre cells
(weights: the squared radii): elongated along the axis. A point ``x`` belongs to the cell ``i``
of least power distance of its preimage ``y = A^-1 x``; its distances to the faces of its cell,
in the space of the tissue, are ``(p_j(y) - p_i(y)) / (2 |A^-1 (g_j - g_i)|)``.

**Walls and air spaces.** The cells are rounded: each cell is opened (in the sense of
mathematical morphology) by a ball of radius ``rho``, which cuts its edges along arcs of that
radius; between three cells meeting along an edge at 120 degrees, the three arcs leave a channel
whose section is the concave triangle of area ``(sqrt(3) - pi / 2) rho^2`` (a Plateau border),
the schizogenous air space. Near an edge, the distance of a point to the opened cell is that to
the corner of the cell eroded by ``rho`` (the two faces nearest the point, of normals ``m_1``,
``m_2``, ``c = m_1 . m_2``): with ``delta_k = rho - d_k``, ``sqrt((delta_1^2 - 2 c delta_1
delta_2 + delta_2^2) / (1 - c^2))`` when both multipliers ``G^-1 delta`` are positive, else
``max(delta_1, delta_2, 0)``. The wall is the layer of half the ``wall_thickness`` inside the
opened cell (each cell holds its half of the wall it shares), the cell content (phase 2) the
rest. A share ``cavity_share`` of the porosity is made of whole cells emptied (lysigenous
cavities, the large voids of apple). ``rho`` is solved so that the air spaces take the
``porosity`` (on random points).

**Stone cells.** In pear, groups of stone cells (brachysclereids) of diameter ``cluster_size``
take ``sclereid_fraction`` of the volume: their cells, of size ``sclereid_size``, have thick
lignified walls (``sclereid_wall``, phase 3) around small lumens (phase 4), and no air spaces
between them (they are not rounded).

**Closed forms.** The hexagonal prisms of a honeycomb (germs on a triangular lattice, cells
along the axis) leave two channels per hexagon of area ``(sqrt(3) - pi / 2) rho^2``: a porosity
``2 (sqrt(3) - pi / 2) rho^2 / A`` (``A`` the area of a hexagon) and, along the prisms, an
effective diffusivity ``phi D_air + (1 - phi) D_cells`` (the rule of mixtures of parallel
channels). An isotropic network of straight channels conducts a third of its porosity:
``D = phi D_air / 3``. The tissue under turgor (:func:`turgid_tissue_moduli`): the walls,
stretched by the incompressible contents of the cells (Nilsson et al. 1958; Warner, Thiel and
Donald 2000), give an isotropic network of membranes the shear modulus ``G = (7 - 5 nu) / (30
(1 - nu^2)) E_w t S_V`` under an affine deformation (``t S_V`` the volume fraction of the walls)
and the turgor ``P``, the tension of the walls ``N = 3 P phi_l / (2 S_V)`` (the mean stress
vanishes), the shear modulus ``(4 / 15) N S_V = (2 / 5) phi_l P``; the tissue, incompressible,
has ``E = 3 G``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution, LogNormal
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng

AIR, WALL, CONTENT, SCLEREID_WALL, LUMEN = 0, 1, 2, 3, 4
#: The kinds of cells
PARENCHYMA, SCLEREID, CAVITY = 0, 1, 2
#: The fraction of the box that the spheres of the germs fill
GERM_FILL = 0.3
#: Points per query (bounds the memory of large grids)
_CHUNK = 1 << 17
#: The random points that estimate the porosity while ``rho`` is solved
_SAMPLES = 120_000


def stretches(elongation: float, axis: int) -> np.ndarray:
    """The stretches ``t`` along x, y and z of an elongation ``e`` along ``axis`` that keeps
    volumes: ``e^(2/3)`` along it, ``e^(-1/3)`` across."""
    t = np.full(3, float(elongation) ** (-1.0 / 3.0))
    t[int(axis)] = float(elongation) ** (2.0 / 3.0)
    return t


def rounded_distance(d1, d2, c, rho) -> np.ndarray:
    """The implicit function of a convex cell opened by a ball of radius ``rho`` (negative inside)
    at points whose distances to the two nearest faces of the cell are ``d1 <= d2`` (positive
    inside), ``c`` the cosine of the angle of their inward normals: ``-min(d1, d2)`` in the cell
    eroded by ``rho``, else the distance to the eroded cell less ``rho`` (see the module)."""
    d1, d2 = np.asarray(d1, dtype=float), np.asarray(d2, dtype=float)
    c = np.clip(np.asarray(c, dtype=float), -0.999999, 0.999999)
    rho = np.asarray(rho, dtype=float)
    e1, e2 = rho - d1, rho - d2
    det = 1.0 - c * c
    l1 = (e1 - c * e2) / det
    l2 = (e2 - c * e1) / det
    corner = (l1 > 0.0) & (l2 > 0.0)
    q = np.maximum((e1 * e1 - 2.0 * c * e1 * e2 + e2 * e2) / det, 0.0)
    dist = np.where(corner, np.sqrt(q), np.maximum(np.maximum(e1, e2), 0.0))
    inside = (e1 <= 0.0) & (e2 <= 0.0)
    return np.where(inside, -np.minimum(d1, d2), dist - rho)


class CellularStructure(Microstructure):
    """Cells of a tissue: the images by the stretch ``A = diag(stretch)`` of the Laguerre cells of
    ``germs`` (in the preimage of the box, the weights their squared ``radii``), each of a
    ``kind``; ``box`` the box of the germs (lower and upper corners, in the space of the tissue),
    periodic with the domain. :meth:`faces` gives the two faces of its cell nearest each point."""

    def __init__(self, domain, germs, radii, kinds, stretch=(1.0, 1.0, 1.0), box=None, **kwargs):
        super().__init__(domain, **kwargs)
        self.germs = np.ascontiguousarray(germs, dtype=float).reshape(-1, 3)
        n = len(self.germs)
        self.radii = np.asarray(radii, dtype=float).reshape(n)
        self.kinds = np.asarray(kinds, dtype=np.int64).reshape(n)
        self.stretch = np.asarray(stretch, dtype=float).reshape(3)
        if box is None:
            box = (domain.lower.tolist(), domain.upper.tolist())
        self.box = (np.asarray(box[0], dtype=float), np.asarray(box[1], dtype=float))
        self.periodic = bool(domain.periodic)
        self._tree = None

    @property
    def n_cells(self) -> int:
        return len(self.germs)

    def _setup(self) -> None:
        if self._tree is not None:
            return
        lo, hi = self.box
        self._lo = lo / self.stretch
        self._lengths = (hi - lo) / self.stretch
        w = self.radii**2
        self._weights = w
        wmax = float(w.max(initial=0.0))
        lift = np.sqrt(np.maximum(wmax - w, 0.0))
        g = self.germs - self._lo
        if self.periodic:
            g = np.mod(g, self._lengths)
            g[g >= self._lengths] = 0.0
        boxsize = None
        if self.periodic:
            boxsize = [*self._lengths, 4.0 * (math.sqrt(wmax) + 1.0) + 1.0]
        self._tree = cKDTree(np.column_stack([g, lift]), boxsize=boxsize)

    def _preimage(self, points) -> np.ndarray:
        return np.asarray(points, dtype=float).reshape(-1, 3) / self.stretch

    def _query(self, y, k: int):
        self._setup()
        q = y - self._lo
        if self.periodic:
            q = np.mod(q, self._lengths)
            q[q >= self._lengths] = 0.0
        q = np.column_stack([q, np.zeros(len(q))])
        return self._tree.query(q, k=k, workers=settings.workers())

    def _offset(self, y, cells) -> np.ndarray:
        """``y - g`` of points of the preimage from germs (the nearest periodic image)."""
        v = y - self.germs[cells]
        if self.periodic:
            v -= self._lengths * np.round(v / self._lengths)
        return v

    def cell_of(self, points) -> np.ndarray:
        """The cell of each point (the germ of least power distance of its preimage)."""
        y = self._preimage(points)
        out = np.empty(len(y), dtype=np.int64)
        for start in range(0, len(y), _CHUNK):
            out[start : start + _CHUNK] = self._query(y[start : start + _CHUNK], 1)[1]
        return out

    def faces(self, points, k: int = 16):
        """The cell of each point, the distances ``d1 <= d2`` to the two nearest faces of its cell
        (in the space of the tissue, positive inside), the neighbours across them and the cosine
        of the angle of their inward normals."""
        y = self._preimage(points)
        n = len(y)
        cell = np.zeros(n, dtype=np.int64)
        d1 = np.full(n, np.inf)
        d2 = np.full(n, np.inf)
        j1 = np.full(n, -1, dtype=np.int64)
        j2 = np.full(n, -1, dtype=np.int64)
        cos = np.zeros(n)
        if self.n_cells < 2 or not n:
            return cell, d1, d2, j1, j2, cos
        k = min(self.n_cells, k)
        for start in range(0, n, _CHUNK // k):
            sl = slice(start, min(n, start + _CHUNK // k))
            yy = y[sl]
            _, idx = self._query(yy, k)
            idx = np.asarray(idx).reshape(len(yy), k)
            own = idx[:, 0]
            v_i = self._offset(yy, own)
            p_i = np.einsum("ij,ij->i", v_i, v_i) - self._weights[own]
            dist = np.full((len(yy), k - 1), np.inf)
            normal = np.zeros((len(yy), k - 1, 3))
            for col in range(1, k):
                j = idx[:, col]
                v_j = self._offset(yy, j)
                p_j = np.einsum("ij,ij->i", v_j, v_j) - self._weights[j]
                grad = (v_i - v_j) / self.stretch  # A^-1 (g_j - g_i): the outward normal
                norm = np.maximum(np.linalg.norm(grad, axis=1), 1e-300)
                dist[:, col - 1] = (p_j - p_i) / (2.0 * norm)
                normal[:, col - 1] = grad / norm[:, None]
            order = np.argsort(dist, axis=1)[:, :2]
            rows = np.arange(len(yy))
            cell[sl] = own
            d1[sl] = dist[rows, order[:, 0]]
            d2[sl] = dist[rows, order[:, 1]]
            j1[sl] = idx[rows, order[:, 0] + 1]
            j2[sl] = idx[rows, order[:, 1] + 1]
            cos[sl] = np.einsum("ij,ij->i", normal[rows, order[:, 0]], normal[rows, order[:, 1]])
        return cell, d1, d2, j1, j2, cos

    # -- grids ---------------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, fn, dtype) -> np.ndarray:
        nx, ny, nz = (int(v) for v in grid.shape)
        out = np.empty((nx, ny, nz), dtype=dtype)
        step = max(1, _CHUNK // max(nx * ny, 1))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            out[:, :, k0:k1] = fn(grid.center_points(k0, k1)).reshape(nx, ny, k1 - k0)
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._on_grid(grid, self.phases_at, np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(int(n) * ss for n in grid.shape))
        ph = (self._on_grid(fine, self.phases_at, np.uint8) == 1).astype(np.float32)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    @property
    def has_labels(self) -> bool:
        return True

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the cells (int32)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, self.cell_of, np.int32)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None, grid=None):
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        from morphogen.models.implicit import band_of

        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = band_of(grid)
        data = self._on_grid(grid, lambda p: self.phase_level_sets_at(p, band)[phase], np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def phases_at(self, points) -> np.ndarray:
        values = self.phase_level_sets_at(points, 1.0)
        keys = sorted(values)
        stack = np.stack([np.asarray(values[k]) for k in keys])
        return np.asarray(keys, dtype=np.uint8)[np.argmin(stack, axis=0)]

    def fractions(self, samples: int = 200_000, seed: int = 0) -> dict[int, float]:
        """The volume fractions of the phases, on ``samples`` uniform random points of the domain
        (a standard error ``sqrt(f (1 - f) / samples)``)."""
        rng = np.random.default_rng(seed)
        pts = self.domain.lower + rng.random((int(samples), 3)) * self.domain.lengths
        ph = self.phases_at(pts)
        return {int(k): float(np.mean(ph == k)) for k in self.implicit_phases()}

    def _common_geometry(self) -> dict:
        return {
            "germs": self.germs.tolist(),
            "radii": self.radii.tolist(),
            "kinds": self.kinds.tolist(),
            "stretch": self.stretch.tolist(),
            "box": [self.box[0].tolist(), self.box[1].tolist()],
        }


def hardcore_germs(radii, lengths, rng) -> np.ndarray:
    """Centres in ``[0, lengths)`` of spheres of ``radii`` placed without overlap by random
    sequential addition, the largest first."""
    from morphogen.kernels.rsa import random_sequential_addition

    radii = np.asarray(radii, dtype=float)
    if not len(radii):
        return np.zeros((0, 3))
    order = np.argsort(-radii, kind="stable")
    pos = random_sequential_addition(radii[order], np.asarray(lengths, dtype=float), 0.0, rng,
                                     max_attempts=20_000 * len(radii) + 100_000)  # fmt: skip
    out = np.empty_like(pos)
    out[order] = pos
    return out


def _large(law: Distribution) -> float:
    """A large size of a law: its mean and four standard deviations (at most its bound)."""
    return min(law.upper(), law.mean() + 4.0 * law.std())


def draw_sizes(law: Distribution, rng, volume: float) -> np.ndarray:
    """Equivalent diameters of cells drawn from ``law`` until their volumes fill ``volume`` (the
    closest count)."""
    if volume <= 0:
        return np.zeros(0)
    mean_v = math.pi * law.moment(3) / 6.0
    d = np.zeros(0)
    while True:
        d = np.concatenate([d, law.sample(rng, int(1.1 * volume / mean_v) + 8)])
        cum = np.cumsum(math.pi * d**3 / 6.0)
        if cum[-1] >= volume:
            break
    k = int(np.searchsorted(cum, volume))
    n = k + 1 if k == 0 or cum[k] - volume <= volume - cum[k - 1] else k
    return d[: max(n, 1)]


# ----------------------------------------------------------------------------------------------
# Fruit tissue


@register_kind
class FruitTissueStructure(CellularStructure):
    """A realization of :class:`FruitTissue`: cells (parenchyma, stone cells, cavities) rounded by
    ``rho`` (the parenchyma), their walls of ``wall`` (``sclereid_wall`` for the stone cells), see
    :mod:`morphogen.models.fruit`."""

    kind = "fruit_tissue"
    pointwise = True

    def __init__(self, domain, germs, radii, kinds, stretch=(1.0, 1.0, 1.0), box=None, *,
                 rho=0.0, wall=0.0, sclereid_wall=0.0, **kwargs):  # fmt: skip
        super().__init__(domain, germs, radii, kinds, stretch, box, **kwargs)
        self.rho = float(rho)
        self.wall = float(wall)
        self.sclereid_wall = float(sclereid_wall)

    def implicit_phases(self) -> list[int]:
        out = {AIR, WALL, CONTENT}
        if np.any(self.kinds == SCLEREID):
            out |= {SCLEREID_WALL, LUMEN}
        return sorted(out)

    def _cell_function(self, cells, d1, d2, cos, rho=None):
        """The function of the opened cells (negative inside) at points of distances ``d1``,
        ``d2`` to their nearest faces; the stone cells are not rounded."""
        r = self.rho if rho is None else float(rho)
        radius = np.where(self.kinds[cells] == SCLEREID, 0.0, r)
        return rounded_distance(d1, d2, cos, radius)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases at points (see the module), clipped to
        ``[-reach, reach]``."""
        if not np.isfinite(reach):
            reach = float(2.0 * self.radii.max(initial=1.0) * self.stretch.max())
        cells, d1, d2, _, _, cos = self.faces(points)
        return self._functions(cells, d1, d2, cos, reach)

    def _functions(self, cells, d1, d2, cos, reach, rho=None) -> dict[int, np.ndarray]:
        f = self._cell_function(cells, d1, d2, cos, rho)
        kind = self.kinds[cells]
        cavity = kind == CAVITY
        stone = kind == SCLEREID
        half = np.where(stone, 0.5 * self.sclereid_wall, 0.5 * self.wall)
        face = np.minimum(d1, d2)
        air = np.where(cavity, -face, -f)
        wall = np.where(cavity, face, np.maximum(f, -f - half))
        inner = np.where(cavity, np.inf, f + half)
        out = {AIR: air}
        out[WALL] = np.where(stone, reach, wall)
        out[CONTENT] = np.where(stone, reach, inner)
        if SCLEREID_WALL in self.implicit_phases():
            out[SCLEREID_WALL] = np.where(stone, wall, reach)
            out[LUMEN] = np.where(stone, inner, reach)
        return {k: np.clip(v, -reach, reach) for k, v in out.items()}

    def porosity(self, samples: int = 200_000, seed: int = 0) -> float:
        """The volume fraction of the air spaces (on random points, :meth:`fractions`)."""
        return self.fractions(samples, seed)[AIR]

    def summary(self) -> dict:
        return {
            "n_cells": int(np.sum(self.kinds == PARENCHYMA)),
            "n_cavities": int(np.sum(self.kinds == CAVITY)),
            "n_sclereids": int(np.sum(self.kinds == SCLEREID)),
            "rho": self.rho,
        }

    def _geometry(self) -> dict:
        out = self._common_geometry()
        out.update(rho=self.rho, wall=self.wall, sclereid_wall=self.sclereid_wall)
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["germs"], g["radii"], g["kinds"], g.get("stretch", (1, 1, 1)),
                   g.get("box"), rho=g.get("rho", 0.0), wall=g.get("wall", 0.0),
                   sclereid_wall=g.get("sclereid_wall", 0.0), **kwargs)  # fmt: skip


def turgid_tissue_moduli(
    wall_young: float,
    wall_poisson: float,
    wall_fraction: float,
    turgor: float = 0.0,
    liquid_fraction: float = 1.0,
) -> dict[str, float]:
    """The moduli of a tissue of cells filled with an incompressible liquid under the ``turgor``
    pressure ``P`` (see the module): the affine estimate of an isotropic network of walls (plane
    stress membranes of modulus ``E_w``, Poisson's ratio ``nu``, volume fraction ``t S_V``)
    stretched by the cells that keep their volumes, ``G_w = (7 - 5 nu) / (30 (1 - nu^2)) E_w t
    S_V`` (an upper bound of the stretching of the walls), and of their tension, ``G_P = (2 / 5)
    phi_l P``; ``E = 3 (G_w + G_P)`` (an incompressible tissue)."""
    nu = float(wall_poisson)
    g_wall = (7.0 - 5.0 * nu) / (30.0 * (1.0 - nu * nu)) * float(wall_young) * float(wall_fraction)
    g_turgor = 0.4 * float(liquid_fraction) * float(turgor)
    g = g_wall + g_turgor
    return {"shear_walls": g_wall, "shear_turgor": g_turgor, "shear": g, "young": 3.0 * g}


def honeycomb_porosity(rho: float, spacing: float) -> float:
    """The porosity of hexagonal prisms (germs on a triangular lattice of ``spacing``) rounded by
    ``rho``: two channels of area ``(sqrt(3) - pi / 2) rho^2`` per hexagon of area ``sqrt(3) /
    2 spacing^2``."""
    return 2.0 * (math.sqrt(3.0) - 0.5 * math.pi) * rho**2 / (0.5 * math.sqrt(3.0) * spacing**2)


@register
@dataclass(frozen=True)
class FruitTissue(Model):
    """The parenchyma of fruits (apple, pear): polyhedral cells elongated along the radial axis,
    thin walls, the air spaces between them, channels along the edges of the cells (rounded
    cells) and cavities of whole cells, and the groups of stone cells of pear with their thick
    lignified walls (see :mod:`morphogen.models.fruit`)."""

    name = "fruit_tissue"
    family = "Food microstructures"
    phases: ClassVar[dict[int, str]] = {
        AIR: "air spaces",
        WALL: "cell walls",
        CONTENT: "cell contents",
        SCLEREID_WALL: "stone cell walls",
        LUMEN: "stone cell lumens",
    }
    count_label = "cells"
    has_level_set: ClassVar[bool] = False

    cell_size: Distribution = param(
        LogNormal(150.0, 40.0),
        doc="The equivalent diameter of the parenchyma cells (a number or a law)",
        kind="distribution",
        unit="length",
    )
    wall_thickness: float = param(2.0, doc="The thickness of the cell walls", unit="length")
    porosity: float = param(0.23, doc="The volume fraction of the air spaces", kind="fraction")
    cavity_share: float = param(
        0.0,
        doc="The share of the porosity in cavities of whole cells (lysigenous voids); the rest "
        "in channels along the edges of the cells",
        kind="fraction",
    )
    elongation: float = param(
        1.0, doc="The elongation of the cells along the axis (the radial direction of the fruit)"
    )
    axis: int = param(0, doc="The radial axis of the fruit (0: x, 1: y, 2: z)", kind="int")
    sclereid_fraction: float = param(
        0.0, doc="The volume fraction of the groups of stone cells", kind="fraction"
    )
    cluster_size: float = param(150.0, doc="The diameter of the groups of stone cells",
                                unit="length")  # fmt: skip
    sclereid_size: float = param(30.0, doc="The equivalent diameter of the stone cells",
                                 unit="length")  # fmt: skip
    sclereid_wall: float = param(10.0, doc="The thickness of the walls of the stone cells",
                                 unit="length")  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.wall_thickness, "wall_thickness", allow_zero=True)
        check_fraction(self.porosity, "porosity", open_interval=False)
        if self.porosity >= 0.5:
            raise ValueError("porosity: below 0.5")
        check_fraction(self.cavity_share, "cavity_share", open_interval=False)
        check_positive(self.elongation, "elongation")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        check_fraction(self.sclereid_fraction, "sclereid_fraction", open_interval=False)
        if self.sclereid_fraction > 0.3:
            raise ValueError("sclereid_fraction: at most 0.3 (groups placed without overlap)")
        for name in ("cluster_size", "sclereid_size", "sclereid_wall"):
            check_positive(getattr(self, name), name)
        if self.sclereid_fraction > 0 and self.sclereid_size >= self.cluster_size:
            raise ValueError("sclereid_size: below cluster_size")

    def active_phases(self) -> dict[int, str]:
        out = {k: v for k, v in self.phases.items() if k in (AIR, WALL, CONTENT)}
        if self.sclereid_fraction > 0:
            out.update({k: self.phases[k] for k in (SCLEREID_WALL, LUMEN)})
        return out

    def expected_count(self, domain: Domain) -> float:
        v = math.pi * self.cell_size.moment(3) / 6.0
        return (1.0 - self.sclereid_fraction) * domain.volume / v

    def _germs(self, rng, lengths):
        """The germs (in the preimage box ``[0, lengths)``), their radii and kinds: groups of
        stone cells, then the parenchyma about them."""
        volume = float(np.prod(lengths))
        centres_c = np.zeros((0, 3))
        rc = 0.5 * self.cluster_size
        if self.sclereid_fraction > 0:
            n_c = max(1, round(self.sclereid_fraction * volume / (math.pi * self.cluster_size**3
                                                                   / 6.0)))  # fmt: skip
            centres_c = hardcore_germs(np.full(n_c, rc), lengths, rng)
        # parenchyma: sizes until they fill the rest; their germs outside the groups
        sizes = draw_sizes(self.cell_size, rng, volume * (1.0 - self.sclereid_fraction))
        c = (GERM_FILL / max(1.0 - self.sclereid_fraction, 1e-6)) ** (1.0 / 3.0)
        radii = 0.5 * c * sizes
        germs = hardcore_germs(radii, lengths, rng)
        if len(centres_c):
            tree = cKDTree(centres_c, boxsize=lengths)
            far = tree.query(np.mod(germs, lengths), k=1)[0] > rc
            germs, radii = germs[far], radii[far]
        kinds = np.full(len(germs), PARENCHYMA)
        if len(centres_c):  # stone cells: a jittered lattice in each group
            s = self.sclereid_size
            r_s = 0.5 * c * s
            m = math.ceil(rc / s)
            grid = np.stack(np.meshgrid(*[np.arange(-m, m + 1)] * 3, indexing="ij"), -1)
            grid = grid.reshape(-1, 3) * s
            inside = np.linalg.norm(grid, axis=1) <= rc - 0.5 * s
            grid = grid[inside]
            parts = []
            for cc in centres_c:
                jitter = (rng.random(grid.shape) - 0.5) * 0.4 * s
                parts.append(np.mod(cc + grid + jitter, lengths))
            stones = np.concatenate(parts) if parts else np.zeros((0, 3))
            germs = np.concatenate([germs, stones])
            radii = np.concatenate([radii, np.full(len(stones), r_s)])
            kinds = np.concatenate([kinds, np.full(len(stones), SCLEREID)])
        return germs, radii, kinds

    def generate(self, domain: Domain, seed: SeedLike = None) -> FruitTissueStructure:
        rng, seed_info = make_rng(seed)
        t = stretches(self.elongation, self.axis)
        margin = 1.5 * _large(self.cell_size) * float(t.max())
        box_domain = domain if domain.periodic else domain.dilated(margin)
        lengths = np.asarray(box_domain.lengths, dtype=float) / t
        if np.any(lengths < 1.3 * max(_large(self.cell_size), self.cluster_size
                                      if self.sclereid_fraction else 0.0)):  # fmt: skip
            raise ValueError(
                "fruit_tissue: the box must span 1.3 times the largest cell (and group)"
            )
        germs, radii, kinds = self._germs(rng, lengths)
        germs = germs + np.asarray(box_domain.lower) / t
        box = (box_domain.lower, box_domain.upper)
        structure = FruitTissueStructure(domain, germs, radii, kinds, t, box,
                                         wall=self.wall_thickness,
                                         sclereid_wall=self.sclereid_wall,
                                         model=self, seed=seed_info)  # fmt: skip
        if self.porosity > 0:
            kinds, rho = self._porosity(structure, rng, box_domain)
            structure = FruitTissueStructure(domain, germs, radii, kinds, t, box, rho=rho,
                                             wall=self.wall_thickness,
                                             sclereid_wall=self.sclereid_wall,
                                             model=self, seed=seed_info)  # fmt: skip
        return structure

    def _porosity(self, structure, rng, box_domain):
        """Empty cells for the cavities, then solve ``rho`` for the porosity (on random points of
        the box)."""
        pts = box_domain.lower + rng.random((_SAMPLES, 3)) * box_domain.lengths
        cells, d1, d2, _, _, cos = structure.faces(pts)
        kinds = structure.kinds.copy()
        target = self.porosity * self.cavity_share
        if target > 0:
            counts = np.bincount(cells, minlength=structure.n_cells) / len(pts)
            order = rng.permutation(np.flatnonzero(kinds == PARENCHYMA))
            total = 0.0
            for i in order:
                if total + 0.5 * counts[i] >= target:
                    break
                kinds[i] = CAVITY
                total += counts[i]
        structure.kinds = kinds
        trial = structure

        def porosity(rho):
            f = trial._functions(cells, d1, d2, cos, 1.0, rho)[AIR]
            return float(np.mean(f < 0.0))

        lo, hi = 0.0, 0.5 * self.cell_size.mean()
        if porosity(hi) < self.porosity:
            raise ValueError(
                f"fruit_tissue: the porosity {self.porosity:g} is beyond what rounded cells reach "
                f"({porosity(hi):.3g}); give more of it to the cavities (cavity_share)"
            )
        if porosity(0.0) >= self.porosity:
            return kinds, 0.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if porosity(mid) < self.porosity else (lo, mid)
        return kinds, 0.5 * (lo + hi)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The porosity, its shares of channels and cavities, the volume fraction of the stone
        cells, the number of parenchyma cells per unit volume and the stretches of the cells."""
        v = math.pi * self.cell_size.moment(3) / 6.0
        t = stretches(self.elongation, self.axis)
        return {
            "porosity": self.porosity,
            "channel_porosity": self.porosity * (1.0 - self.cavity_share),
            "cavity_porosity": self.porosity * self.cavity_share,
            "sclereid_fraction": self.sclereid_fraction,
            "cell_density": (1.0 - self.sclereid_fraction) / v,
            "axial_stretch": float(t[self.axis]),
        }
