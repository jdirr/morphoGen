"""The starchy endosperm of the wheat grain: starch granules of two populations in a protein
matrix, inside the cells of the endosperm walled by thin cell walls; vitreous or mealy.

**Cells.** The cells of the starchy endosperm are the Voronoi cells of germs placed at random
at least ``0.6 (V / n)^(1/3)`` apart (``n`` cells of an equivalent diameter ``cell_size``
in the volume ``V``); their walls are the points within half of ``wall_thickness`` of a face
between two cells. The germs and the cells are periodic in the box.

**Granules.** Wheat starch has two populations of granules: A-type granules, lenticular,
larger than about 10 um, and B-type granules, near-spherical and smaller; the B-type
granules are more than 90 % of the granules by number but less than 30 % of the starch by
volume (McNelly et al. 2024, after Kamble et al. 2023 and Lindeboom et al. 2004). The A-type
granules are lenses of a thickness over their rim diameter ``a_aspect_ratio``, the B-type
granules spheres; their laws of equivalent diameters are by number, and ``b_fraction`` is the
share of the B-type granules in the volume of the starch, ``starch_fraction`` that of the
starch in the endosperm. The defaults follow the volume distributions measured with a
Coulter counter for the cultivar Claire (McNelly et al. 2024): a normal law of mean 20.8 um
and standard deviation 5.8 um for the A-type granules and a log-normal law of parameters
1.905 and 0.388 for the B-type ones, 22.2 % of the starch; by number, a normal law of
location 16 um and scale 5.5 um between 10 and 35 um (its mean by volume is 20.8 um) and a
log-normal law of mean 4.6 um and standard deviation 1.9 um (``mu - 3 sigma^2``), so that
92 % of the granules are B-type.

The A-type granules form first, early in the development of the grain, the B-type ones later
(McNelly et al. 2024): the A-type granules are placed small inside the cells, then moved,
turned and grown to their sizes by hard-particle Monte Carlo, each kept inside its cell, half
a wall from its faces (:func:`morphogen.kernels.convex.grow_confined`); the B-type granules are
then placed small in the space left, each inside the cell of its centre
(:func:`morphogen.kernels.convex.fill_voids`), and grown among the A-type ones
(:func:`morphogen.kernels.convex.grow_among`). A granule jammed short of its size keeps the
scale it reached: the summary gives the smallest scales of both populations (1 when every
granule has its size) and the exact fractions of the starch.

**Matrix and pores.** In a vitreous endosperm the protein matrix fills the space between the
granules and the walls. In a mealy endosperm air spaces open between the granules: the
pores are the points of the matrix farthest from the granules and the walls, those beyond a
distance ``t`` of both, ``t`` solved for a ``porosity`` (by the distances of random points);
the protein coats the granules and lines the walls. A ``debonded_fraction`` of the granules
is moreover separated from the matrix by an air ``gap``, the weak adhesion of the starch to
the protein of soft wheats; the gaps add to the air spaces (their share in the summary).

The phases: 0 the pores (air), 1 the starch, 2 the protein matrix, 3 the cell walls. The
labels: the granules, then the matrix of each cell, then the walls, then the pores. The
lengths are in micrometres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import Voronoi

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution, LogNormal, TruncatedNormal
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import convex as K
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.particles import (
    Bodies,
    ParticleStructure,
    PolyhedronTable,
    matrix_quaternions,
    quaternion_matrices,
    random_rotations,
    shape_area,
    shape_volume,
)
from morphogen.models.tessellation import Tessellation
from morphogen.orientations import matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

PORE, STARCH, PROTEIN, WALL = 0, 1, 2, 3
#: The phase of the debonded granules among the bodies (starch, told apart for their gap)
_DEBONDED = 4
#: Points processed at once
_CHUNK = 1 << 19
#: Random points by which the pores are solved
_SAMPLES = 100_000
#: The share of the B-type granules that may be missing before the realization is refused
MISSING = 0.02


# -- cells ----------------------------------------------------------------------------------------


def cell_planes(germs, box) -> tuple[np.ndarray, np.ndarray]:
    """The faces of the Voronoi cells of germs in a periodic box: the planes ``n . (x - g_i)
    <= d`` of the cell of each germ ``g_i`` (rows ``(nx, ny, nz, d)``, those of the cell ``i``
    ``planes[ptr[i]:ptr[i + 1]]``), the bisectors with the germs, or their periodic images,
    that share a face with it."""
    g = np.asarray(germs, dtype=float).reshape(-1, 3)
    box = np.asarray(box, dtype=float)
    n = len(g)
    shifts = np.stack(np.meshgrid(*[[0, -1, 1]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    images = (g[None, :, :] + shifts[:, None, :] * box).reshape(-1, 3)
    rows: list[list] = [[] for _ in range(n)]
    if n == 1:  # the cell of a single germ: the box about it
        for k in range(3):
            for s in (1.0, -1.0):
                v = np.zeros(3)
                v[k] = s
                rows[0].append([*v, 0.5 * box[k]])
    else:
        vor = Voronoi(images)
        for p, q in vor.ridge_points:
            for a, b in ((p, q), (q, p)):
                if a < n:  # a germ of the box (the first block of images: no shift)
                    v = images[b] - images[a]
                    length = float(np.linalg.norm(v))
                    rows[a].append([*(v / length), 0.5 * length])
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    planes = np.asarray([r for rr in rows for r in rr], dtype=float).reshape(-1, 4)
    return ptr, planes


def spread_germs(rng, box, n: int) -> np.ndarray:
    """``n`` germs uniform in a periodic box, each at least ``0.6 (V / n)^(1/3)`` from the
    others (random sequential addition; nearer when they do not fit)."""
    box = np.asarray(box, dtype=float)
    gap = 0.6 * float(np.prod(box) / n) ** (1.0 / 3.0)
    out = np.zeros((0, 3))
    while len(out) < n:
        for _ in range(2000):
            x = rng.random(3) * box
            v = out - x
            v -= box * np.round(v / box)
            if not len(out) or np.min(np.sum(v * v, axis=1)) >= gap * gap:
                out = np.vstack([out, x])
                break
        else:
            gap *= 0.9
    return out


# -- the structure --------------------------------------------------------------------------------


@register_kind
class EndospermStructure(Microstructure):
    """The starchy endosperm of a wheat grain (see :mod:`morphogen.models.wheat`): its cells
    (a periodic Voronoi tessellation) and their walls, its granules (``granules``, a
    :class:`~morphogen.models.particles.ParticleStructure`; ``granule_types`` 0 for A-type, 1
    for B-type), the protein matrix and the pores beyond ``coating`` of the granules and the
    walls (none: a vitreous endosperm), the debonded granules with their ``gap``."""

    kind = "wheat_endosperm"
    pointwise = True
    has_labels = True
    lipschitz = 1.0
    #: The phases whose labels are grains (a colour per granule in the figures)
    grain_phases = (STARCH,)

    def __init__(
        self,
        domain: Domain,
        cells: Tessellation,
        granules: ParticleStructure,
        granule_types,
        wall_thickness: float,
        coating: float | None = None,
        gap: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(domain, **kwargs)
        self.cells = cells
        self.granules = granules
        n = granules.n_bodies
        self.granule_types = np.asarray(granule_types, dtype=np.int64).reshape(n)
        self.wall_thickness = float(wall_thickness)
        self.coating = None if coating is None else float(coating)
        self.gap = float(gap)

    # -- tables ---------------------------------------------------------------------------

    @property
    def n_granules(self) -> int:
        return self.granules.n_bodies

    @property
    def n_cells(self) -> int:
        return self.cells.n_cells

    @property
    def debonded(self) -> np.ndarray:
        """Whether each granule is separated from the matrix by a gap."""
        return self.granules.bodies.phases == _DEBONDED

    @property
    def wall_label(self) -> int:
        return self.n_granules + self.n_cells

    @property
    def pore_label(self) -> int:
        return self.wall_label + 1

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each label: the granules, the matrix of each cell, the walls, the
        pores."""
        return np.concatenate(
            [np.full(self.n_granules, STARCH), np.full(self.n_cells, PROTEIN), [WALL, PORE]]
        ).astype(np.uint8)

    @property
    def orientations(self) -> np.ndarray:
        """The orientation of each label (Bunge angles, degrees): the axes of the granules,
        zero for the others."""
        b = self.granules.bodies
        rest = np.zeros((self.n_cells + 2, 3))
        if not len(b):
            return rest
        return np.concatenate([matrix_to_euler(np.transpose(b.rotations, (0, 2, 1))), rest])

    def implicit_phases(self) -> list[int]:
        out = {STARCH, PROTEIN}
        if self.wall_thickness > 0.0:
            out.add(WALL)
        if self.coating is not None or (self.gap > 0.0 and self.debonded.any()):
            out.add(PORE)
        return sorted(out)

    # -- points ---------------------------------------------------------------------------

    def _reach(self) -> float:
        out = 0.5 * self.wall_thickness
        if self.coating is not None:
            out = max(out, 0.5 * self.wall_thickness + self.coating)
        return max(out, self.gap) + 1e-9

    def _classify(self, pts, holder, f_all, f_deb, cell, wall_d) -> np.ndarray:
        """The labels of points from the granule holding each (-1: none), the functions of
        the granules and of the debonded ones, the cell of each and its distance to the walls."""
        out = self.n_granules + cell.astype(np.int64)
        half = 0.5 * self.wall_thickness
        wall = wall_d < half
        out[wall] = self.wall_label
        pore = np.zeros(len(pts), dtype=bool)
        if self.gap > 0.0:
            pore |= (f_deb > 0.0) & (f_deb <= self.gap)
        if self.coating is not None:
            pore |= (f_all > self.coating) & (wall_d > half + self.coating)
        out[pore & ~wall] = self.pore_label
        inside = holder >= 0
        out[inside] = holder[inside]
        return out

    def _point_labels(self, pts) -> np.ndarray:
        reach = self._reach()
        out, index, holder = self.granules._point_values(pts, reach)
        f_all = out[:, -1]  # the smallest function of all the granules
        f_deb = out[:, index[_DEBONDED]] if _DEBONDED in index else np.full(len(pts), np.inf)
        cell = self.cells.cell_of(pts)
        wall_d = self.cells.boundary_distance(pts, reach)
        return self._classify(pts, holder, f_all, f_deb, cell, wall_d)

    def label_of(self, points) -> np.ndarray:
        """The label at points (see :mod:`morphogen.models.wheat`)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.empty(len(pts), dtype=np.int64)
        for start in range(0, len(pts), _CHUNK):
            out[start : start + _CHUNK] = self._point_labels(pts[start : start + _CHUNK])
        return out

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point (uint8): that of its label."""
        return self.cell_phases[self.label_of(points)]

    phase_at = phases_at

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == STARCH

    # -- grids ----------------------------------------------------------------------------

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels: the granules by their kernels of rasterization, the rest by
        the cells, their walls and the distances to the granules."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        holder = self.granules.labels(grid=grid).data.astype(np.int64)
        holder[holder >= self.n_granules] = -1
        reach = self._reach()
        need = self.coating is not None or self.gap > 0.0
        functions = self.granules._grid_functions(grid, reach) if need and self.n_granules else {}
        # the function of the matrix is minus the smallest function of the granules
        f_all = -functions[PROTEIN] if functions else np.full(grid.shape, np.inf)
        f_deb = functions.get(_DEBONDED, np.full(grid.shape, np.inf))
        nx, ny, nz = grid.shape
        data = np.empty(grid.shape, dtype=np.int32)
        step = max(1, _CHUNK // (nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            pts = grid.center_points(k0, k1)
            cell = self.cells.cell_of(pts)
            wall_d = self.cells.boundary_distance(pts, reach)
            data[:, :, k0:k1] = self._classify(
                pts,
                holder[:, :, k0:k1].reshape(-1),
                np.asarray(f_all[:, :, k0:k1], dtype=float).reshape(-1),
                np.asarray(f_deb[:, :, k0:k1], dtype=float).reshape(-1),
                cell,
                wall_d,
            ).reshape(nx, ny, k1 - k0)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        phases = self.cell_phases
        if ss == 1:
            data = phases[self.labels(grid=grid).data]
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (phases[self.labels(grid=fine).data] == STARCH).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The signed distances of the voxels of a phase to those of the others (half a voxel
        at the interfaces), clipped to four voxels."""
        from morphogen.models.implicit import band_of
        from morphogen.models.transformed import _distance

        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(
                f"phase {phase}: the phases of this structure are {self.implicit_phases()}"
            )
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = band_of(grid)
        image = self.voxelize(grid=grid).data == phase
        spacing = np.asarray(grid.spacing, dtype=float)
        mode = "wrap" if self.domain.periodic else "nearest"
        inside = _distance(image, spacing, mode, band)
        outside = _distance(~image, spacing, mode, band)
        h = 0.5 * float(spacing.min())
        data = np.where(image, -(inside - h), outside - h).astype(np.float32)
        np.clip(data, -band, band, out=data)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(STARCH, shape, voxel_size=voxel_size, grid=grid)

    # -- description ----------------------------------------------------------------------

    def granule_volumes(self) -> np.ndarray:
        """The exact volume of each granule."""
        return self.granules.bodies.volumes()

    def phase_fractions(self, samples: int = 200_000, seed: int = 0) -> dict[str, float]:
        """The fractions of the phases at random points of the box, and the exact fraction of
        the starch and of its two populations (the granules do not overlap; in a box that is
        not periodic, those cut by its faces counted whole)."""
        rng = np.random.default_rng(seed)
        pts = self.domain.lower + rng.random((int(samples), 3)) * self.domain.lengths
        ph = self.phases_at(pts)
        v = self.granule_volumes()
        box = self.domain.volume
        return {
            "starch": float(v.sum() / box),
            "a_type": float(v[self.granule_types == 0].sum() / box),
            "b_type": float(v[self.granule_types == 1].sum() / box),
            "protein": float(np.mean(ph == PROTEIN)),
            "walls": float(np.mean(ph == WALL)),
            "pores": float(np.mean(ph == PORE)),
            "starch_points": float(np.mean(ph == STARCH)),
        }

    def summary(self) -> dict:
        out = {
            "n_cells": self.n_cells,
            "n_a_type": int(np.count_nonzero(self.granule_types == 0)),
            "n_b_type": int(np.count_nonzero(self.granule_types == 1)),
            "n_debonded": int(np.count_nonzero(self.debonded)),
        }
        out.update(self.metadata.get("summary", {}))
        return out

    def _geometry(self) -> dict:
        return {
            "cells": self.cells._geometry(),
            "granules": self.granules._geometry(),
            "granule_types": self.granule_types.tolist(),
            "wall_thickness": self.wall_thickness,
            "coating": self.coating,
            "gap": self.gap,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        periodic = Domain(size=tuple(domain.lengths), origin=tuple(domain.lower), periodic=True)
        cells = Tessellation._from_geometry(periodic, geometry["cells"])
        granules = ParticleStructure._from_geometry(periodic, geometry["granules"])
        return cls(
            domain,
            cells,
            granules,
            geometry["granule_types"],
            geometry["wall_thickness"],
            geometry.get("coating"),
            geometry.get("gap", 0.0),
            **kwargs,
        )


# -- the model ------------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class WheatEndosperm(Model):
    """The starchy endosperm of wheat (see :mod:`morphogen.models.wheat`): A-type and B-type
    starch granules packed in the cells of a tessellation walled by thin cell walls, in a
    protein matrix, vitreous or mealy (air spaces between the granules, debonded granules)."""

    name = "wheat_endosperm"
    family = "Food microstructures"
    phases: ClassVar[dict[int, str]] = {
        PORE: "pores",
        STARCH: "starch",
        PROTEIN: "protein",
        WALL: "cell walls",
    }
    has_level_set: ClassVar[bool] = False
    count_label = "granules"

    cell_size: float = param(
        100.0,
        doc="The equivalent diameter of the endosperm cells (um; an assumption)",
        unit="length",
    )
    wall_thickness: float = param(
        2.0, doc="The thickness of the cell walls (um; an assumption)", unit="length"
    )
    starch_fraction: float = param(
        0.55,
        doc="The volume fraction of the starch in the endosperm (an assumption)",
        kind="fraction",
    )
    b_fraction: float = param(
        0.222,
        doc="The share of the B-type granules in the volume of the starch (22.2 %, the "
        "cultivar Claire, McNelly et al. 2024)",
        kind="fraction",
    )
    a_diameter: Distribution = param(
        TruncatedNormal(16.0, 5.5, 10.0, 35.0),
        doc="The equivalent diameters of the A-type granules, by number (um)",
        kind="distribution",
        unit="length",
    )
    a_aspect_ratio: float = param(
        0.35,
        doc="The thickness of the lenticular A-type granules over their rim diameter (an "
        "assumption)",
        kind="fraction",
    )
    b_diameter: Distribution = param(
        LogNormal(4.6, 1.9),
        doc="The equivalent diameters of the B-type granules, by number (um)",
        kind="distribution",
        unit="length",
    )
    porosity: float = param(
        0.0,
        doc="The volume fraction of the air spaces between the granules of a mealy "
        "endosperm (0: vitreous); the gaps of the debonded granules come in addition",
        kind="fraction",
    )
    debonded_fraction: float = param(
        0.0,
        doc="The share of the granules separated from the matrix by an air gap",
        kind="fraction",
    )
    gap: float = param(
        0.5, doc="The thickness of the air gap about the debonded granules (um)", unit="length"
    )
    sweeps: int = param(
        3000,
        doc="The largest number of Monte Carlo sweeps of each population of granules",
        kind="int",
    )

    def _validate(self) -> None:
        check_positive(self.cell_size, "cell_size")
        check_positive(self.wall_thickness, "wall_thickness", allow_zero=True)
        check_fraction(self.starch_fraction, "starch_fraction")
        if not 0.0 <= self.b_fraction < 1.0:
            raise ValueError(f"b_fraction: in [0, 1), got {self.b_fraction!r}")
        if not 0.0 < self.a_aspect_ratio < 1.0:
            raise ValueError(f"a_aspect_ratio: in (0, 1), got {self.a_aspect_ratio!r}")
        if not 0.0 <= self.porosity < 1.0 - self.starch_fraction:
            raise ValueError(f"porosity: in [0, 1 - starch_fraction), got {self.porosity!r}")
        check_fraction(self.debonded_fraction, "debonded_fraction", open_interval=False)
        check_positive(self.gap, "gap", allow_zero=True)
        if self.sweeps < 1:
            raise ValueError("sweeps: 1 or more")

    # -- closed forms ---------------------------------------------------------------------

    def lens_ratios(self) -> tuple[float, float]:
        """The rim diameter of an A-type granule over its equivalent diameter, and its area
        over that of the sphere of its volume."""
        r = self.a_aspect_ratio
        unit = np.array([[1.0, 1.0, r, 0.0]])  # rim radius 1, half thickness r
        v = float(shape_volume(K.LENS, unit)[0])
        a = float(shape_area(K.LENS, unit)[0])
        d_eq = (6.0 * v / math.pi) ** (1.0 / 3.0)
        return 2.0 / d_eq, a / (math.pi * d_eq**2)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The fractions of the starch and of its two populations, the share of the B-type
        granules in number, ``(w / E_B[d^3]) / ((1 - w) / E_A[d^3] + w / E_B[d^3])``, the
        numbers of granules per unit volume, the specific surface of the starch ``6 phi ((1 -
        w) psi E_A[d^2] / E_A[d^3] + w E_B[d^2] / E_B[d^3])`` (``psi`` the area of a lens
        over that of the sphere of its volume) and the porosity."""
        phi = self.starch_fraction
        w = self.b_fraction
        ea3, eb3 = self.a_diameter.moment(3), self.b_diameter.moment(3)
        na = (1.0 - w) * phi / (math.pi * ea3 / 6.0)
        nb = w * phi / (math.pi * eb3 / 6.0)
        _, psi = self.lens_ratios()
        surface = (1.0 - w) * psi * self.a_diameter.moment(2) / ea3
        surface += w * self.b_diameter.moment(2) / eb3
        out = {
            "starch_fraction": phi,
            "a_fraction": (1.0 - w) * phi,
            "b_fraction": w * phi,
            "b_number_share": nb / (na + nb),
            "a_density": na,
            "b_density": nb,
            "specific_surface": 6.0 * phi * surface,
            "porosity": self.porosity,
            "cell_density": 1.0 / (math.pi * self.cell_size**3 / 6.0),
        }
        return out

    def expected_count(self, domain: Domain) -> float:
        th = self.theory()
        return (th["a_density"] + th["b_density"]) * domain.volume

    # -- realizations ---------------------------------------------------------------------

    def _diameters(self, rng, law: Distribution, volume: float) -> np.ndarray:
        if volume <= 0.0:
            return np.zeros(0)
        mean_v = math.pi * law.moment(3) / 6.0
        d = np.empty(0)
        while True:
            d = np.concatenate([d, law.sample(rng, int(1.1 * volume / mean_v) + 16)])
            cum = np.cumsum(math.pi * d**3 / 6.0)
            if cum[-1] >= volume:
                break
        k = int(np.searchsorted(cum, volume))
        n = k + 1 if k == 0 or cum[k] - volume <= volume - cum[k - 1] else k
        return np.sort(d[:n])[::-1]

    def generate(self, domain: Domain, seed: SeedLike = None) -> EndospermStructure:
        rng, seed_info = make_rng(seed)
        box = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        volume = float(np.prod(box))
        periodic = Domain(size=tuple(box), origin=tuple(lower), periodic=True)
        # the cells
        n_cells = max(1, round(volume / (math.pi * self.cell_size**3 / 6.0)))
        germs = spread_germs(rng, box, n_cells)
        ptr, planes = cell_planes(germs, box)
        cells = Tessellation(periodic, lower + germs)
        margin = 0.5 * self.wall_thickness
        summary: dict = {}
        # the granules: the A-type ones grown in their cells, then the B-type ones added
        phi, w = self.starch_fraction, self.b_fraction
        da = self._diameters(rng, self.a_diameter, (1.0 - w) * phi * volume)
        db = self._diameters(rng, self.b_diameter, w * phi * volume)
        rim, _ = self.lens_ratios()
        a_params = np.zeros((len(da), 4))
        a_params[:, 0] = a_params[:, 1] = 0.5 * rim * da
        a_params[:, 2] = 0.5 * self.a_aspect_ratio * rim * da
        b_params = np.zeros((len(db), 4))
        b_params[:, 0] = 0.5 * db
        table = PolyhedronTable()
        a = Bodies.single(np.zeros((len(da), 3)), random_rotations(rng, len(da)),
                          np.full(len(da), STARCH), K.LENS, a_params, -1, table)  # fmt: skip
        b = Bodies.single(np.zeros((len(db), 3)), random_rotations(rng, len(db)),
                          np.full(len(db), STARCH), K.SPHERE, b_params, -1, table)  # fmt: skip
        pos_a, rot_a, scale_a, _ = self._grow(rng, a, box, germs, ptr, planes, margin, summary)
        a = _rescaled(a, scale_a)
        a.centers, a.rotations = pos_a, rot_a
        bodies = Bodies.concatenate([a, b])
        bodies.table = table
        n_a, n = len(a), len(a) + len(b)
        pos = np.zeros((n, 3))
        pos[:n_a] = pos_a
        placed = np.ones(n, dtype=bool)
        if len(b):
            placed, rotations, scale = self._fill(
                rng, bodies, pos, box, n_a, germs, ptr, planes, margin, summary
            )
            missing = int(np.count_nonzero(~placed))
            summary["b_missing"] = missing
            if missing > MISSING * len(b):
                raise ValueError(
                    f"wheat_endosperm: {missing} of {len(b)} B-type granules found no room; "
                    "lower the starch fraction or the share of the B-type granules"
                )
            bodies = _rescaled(bodies, np.where(placed, scale, 1.0))
            bodies.table = table
            bodies.rotations = rotations
            bodies.centers = np.where(placed[:, None], pos, 0.0)
        types = np.concatenate([np.zeros(n_a, dtype=np.int64), np.ones(n - n_a, dtype=np.int64)])
        bodies, types = bodies.subset(placed), types[placed]
        bodies.table = table
        bodies.centers = lower + bodies.centers
        if self.debonded_fraction > 0.0 and len(bodies):
            k = round(self.debonded_fraction * len(bodies))
            chosen = rng.choice(len(bodies), size=k, replace=False)
            bodies.phases[chosen] = _DEBONDED
        granules = ParticleStructure(periodic, bodies, matrix_phase=PROTEIN)
        out = EndospermStructure(
            domain,
            cells,
            granules,
            types,
            self.wall_thickness,
            None,
            self.gap if self.debonded_fraction > 0.0 else 0.0,
            model=self,
            seed=seed_info,
        )
        if self.porosity > 0.0 or out.gap > 0.0:
            coating, gaps = self._pores(out, rng)
            out.coating = coating if self.porosity > 0.0 else None
            summary["gaps"] = gaps
        summary["coating"] = out.coating if out.coating is not None else math.nan
        v = bodies.volumes()
        summary["starch_fraction"] = float(v.sum() / volume)
        summary["a_fraction"] = float(v[types == 0].sum() / volume)
        summary["b_fraction"] = float(v[types == 1].sum() / volume)
        out.metadata["summary"] = summary
        return out

    def _grow(self, rng, a: Bodies, box, germs, ptr, planes, margin, summary):
        """The A-type granules placed small in the cells, then grown in them: their centres,
        axes, scales and cells."""
        n = len(a)
        if not n:
            return np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0), np.zeros(0, np.int64)
        brad = a.body_radii()
        fraction = float(a.volumes().sum() / np.prod(box))
        s0 = min(1.0, (0.2 / fraction) ** (1.0 / 3.0)) if fraction > 0 else 1.0
        if np.any(box < 4.5 * float(brad.max())):
            raise ValueError(
                "wheat_endosperm: the box must span 4.5 bounding radii of the largest A-type "
                f"granule ({4.5 * float(brad.max()):.4g})"
            )
        pos = np.zeros((n, 3))
        scale = np.full(n, s0)
        home = np.full(n, -1, dtype=np.int64)
        ncs = np.maximum(1, np.floor(box / (2.0 * s0 * float(brad.max()) + 1e-12)))
        ncs = ncs.astype(np.int64)
        while np.prod(ncs) > 2**22:
            ncs = np.maximum(1, ncs // 2)
        heads = np.full(int(np.prod(ncs)), -1, dtype=np.int64)
        nxts = np.full(n, -1, dtype=np.int64)
        empty_head = np.full(1, -1, dtype=np.int64)
        order = np.argsort(-brad, kind="stable").astype(np.int64)
        for _ in range(6):  # those that find no room are placed smaller, to grow later
            K.fill_voids(
                pos, a.rotations, scale, brad, *a.kernel_args(), box, order,
                box.copy(), np.ones(3, dtype=np.int64), empty_head,
                np.full(n, -1, dtype=np.int64), box / ncs, ncs, heads, nxts, 0.0, 4000, 0,
                germs, planes, ptr, margin, home, n, int(rng.integers(0, 2**31 - 1)),
                *a.table.kernel_args()[:3],
            )  # fmt: skip
            order = np.flatnonzero(~np.isfinite(pos[:, 0])).astype(np.int64)
            if not len(order):
                break
            scale[order] *= 0.5
        else:
            raise ValueError(
                "wheat_endosperm: the A-type granules do not fit in the cells; enlarge the "
                "cells or lower the starch fraction"
            )
        quat = matrix_quaternions(a.rotations)
        step = 0.2 * float(np.mean(brad))
        done = K.grow_confined(
            pos, quat, scale, brad, *a.kernel_args(), box, home, germs, planes, ptr, margin,
            int(self.sweeps), step, 0.2, 0.1, 100, int(rng.integers(0, 2**31 - 1)),
            *a.table.kernel_args()[:3],
        )  # fmt: skip
        summary["sweeps"] = int(done)
        summary["smallest_scale"] = float(scale.min())
        return pos, quaternion_matrices(quat), scale, home

    def _fill(self, rng, bodies, pos, box, n_a, germs, ptr, planes, margin, summary):
        """The B-type granules placed small in the space left by the A-type ones, each in the
        cell of its centre, then grown among them to their sizes
        (:func:`morphogen.kernels.convex.grow_among`): their centres in ``pos``, their axes
        and scales; whether each granule is placed."""
        n = len(bodies)
        brad = bodies.body_radii()
        r_b = float(brad[n_a:].max())
        r_a = float(brad[:n_a].max()) if n_a else r_b
        ncb = np.maximum(1, np.floor(box / (r_a + 2.0 * r_b + 1e-12))).astype(np.int64)
        headb = np.full(int(np.prod(ncb)), -1, dtype=np.int64)
        nxtb = np.full(n, -1, dtype=np.int64)
        K._build_cells(pos, n_a, np.zeros(3), box / ncb, ncb, True, headb, nxtb)
        ncs = np.maximum(1, np.floor(box / (4.0 * r_b + 1e-12))).astype(np.int64)
        while np.prod(ncs) > 2**22:
            ncs = np.maximum(1, ncs // 2)
        heads = np.full(int(np.prod(ncs)), -1, dtype=np.int64)
        nxts = np.full(n, -1, dtype=np.int64)
        home = np.full(n, -1, dtype=np.int64)
        scale = np.ones(n)
        scale[n_a:] = 0.7
        order = (n_a + np.argsort(-brad[n_a:], kind="stable")).astype(np.int64)
        for _ in range(4):  # those that find no room are placed smaller, to grow later
            K.fill_voids(
                pos, bodies.rotations, scale, brad, *bodies.kernel_args(), box, order,
                box / ncb, ncb, headb, nxtb, box / ncs, ncs, heads, nxts, 0.0, 2000, 0,
                germs, planes, ptr, margin, home, n, int(rng.integers(0, 2**31 - 1)),
                *bodies.table.kernel_args()[:3],
            )  # fmt: skip
            order = np.flatnonzero(~np.isfinite(pos[:, 0])).astype(np.int64)
            if not len(order):
                break
            scale[order] *= 0.5
        placed = np.isfinite(pos[:, 0])
        keep = np.flatnonzero(placed)
        sub = bodies.subset(keep)
        p = np.ascontiguousarray(pos[keep])
        quat = matrix_quaternions(sub.rotations)
        sc = np.ascontiguousarray(scale[keep])
        n_fixed = int(np.count_nonzero(keep < n_a))
        hb = box / ncb
        nxtb = np.full(len(keep), -1, dtype=np.int64)
        headb = np.full(int(np.prod(ncb)), -1, dtype=np.int64)
        K._build_cells(p, n_fixed, np.zeros(3), hb, ncb, True, headb, nxtb)
        done = K.grow_among(
            p, quat, sc, brad[keep], *sub.kernel_args(), box, n_fixed, hb, ncb, headb, nxtb,
            box / ncs, ncs, home[keep], germs, planes, ptr, margin, int(self.sweeps),
            0.2 * float(np.mean(brad[n_a:])), 0.2, 0.1, 100, int(rng.integers(0, 2**31 - 1)),
            *bodies.table.kernel_args()[:3],
        )  # fmt: skip
        summary["b_sweeps"] = int(done)
        summary["b_smallest_scale"] = float(sc[n_fixed:].min()) if len(sc) > n_fixed else 1.0
        pos[keep] = p
        scale[keep] = sc
        rotations = bodies.rotations.copy()
        rotations[keep] = quaternion_matrices(quat)
        return placed, rotations, scale

    def _pores(self, structure: EndospermStructure, rng) -> tuple[float, float]:
        """The distance ``t`` beyond which the matrix is pores, for the porosity of the air
        spaces, and the share of the gaps of the debonded granules: the distances to the
        granules and the walls of random points of the matrix, the air spaces the farthest of
        them outside the gaps. The distances are computed within a reach, doubled until the
        air spaces lie within it."""
        dom = structure.domain
        pts = dom.lower + rng.random((_SAMPLES, 3)) * dom.lengths
        g = structure.granules
        radii = g._body_radii()
        reach = max(float(np.median(radii)) if len(radii) else 1.0, structure.wall_thickness)
        half = 0.5 * structure.wall_thickness
        while True:
            depth, gaps = [], 0
            for k0 in range(0, len(pts), 20_000):
                p = pts[k0 : k0 + 20_000]
                out, index, holder = g._point_values(p, max(reach, structure.gap))
                f_all = out[:, -1]
                f_deb = out[:, index[_DEBONDED]] if _DEBONDED in index else np.inf
                wall_d = structure.cells.boundary_distance(p, reach + half)
                matrix = (holder < 0) & (wall_d >= half)
                gap = matrix & (f_deb > 0.0) & (f_deb <= structure.gap)
                gaps += int(np.count_nonzero(gap))
                depth.append(np.minimum(f_all, wall_d - half)[matrix & ~gap])
            depth = np.sort(np.concatenate(depth))[::-1]
            share = gaps / len(pts)
            wanted = round(self.porosity * len(pts))
            if wanted <= 0:
                return math.inf, share
            if wanted >= len(depth):
                raise ValueError("wheat_endosperm: the porosity exceeds the space of the matrix")
            if depth[wanted] < reach or reach > float(np.max(dom.lengths)):
                return float(depth[wanted]), share
            reach *= 2.0


def _rescaled(bodies: Bodies, scale) -> Bodies:
    """The bodies scaled about their centres."""
    from morphogen.models.granular import _scaled

    return _scaled(bodies, scale)
