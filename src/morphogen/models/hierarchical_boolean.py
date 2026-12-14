"""Boolean models implanted in the cells of a random tessellation (Jeulin 2021, §6.15.2).

In each cell ``C_i`` of a random tessellation (Poisson planes, STIT, Cauwe, Voronoi...)
an independent Boolean model of spheres ``A_i`` is implanted at its own intensity ``Y_i``,
drawn per cell from a law (``intensity``), and only in a fraction ``occupancy`` of the cells
(``Y = 0`` in the others): ``A = ∪_i (A_i ∩ C_i)``, a two-scale random set (the clusters of
the cells, the grains in them). For ``K`` a point or a pair of points (exercise 6.15.2,
p. 215–218):

* ``P(x ∉ A) = Φ(E V(A'))``, ``Φ(s) = 1 - p + p E[exp(-s Y)]`` the Laplace transform of
  the intensity of a cell (``p`` the occupancy);
* ``Q(h) = r(h) Φ(E μ(A' ∪ A'_h)) + (1 - r(h)) Φ(E V(A'))²``, ``r(h)`` the probability that
  ``x`` and ``x + h`` lie in one cell of the tessellation.

At scales below the cells the model is a Boolean model of a random intensity; at larger
scales, a binary mosaic of the cells with grains and without. The realization draws the
germs of all the Boolean models at the largest intensity and keeps each one, in each cell
its sphere meets, with the probability ``Y_i / Y_max`` (an independent thinning per cell,
so that the cells' processes are independent Poisson processes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen import theory
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.superposition import SuperposedTessellation, _mix, cell_identity
from morphogen.seeding import SeedLike, make_rng


def _uniform(keys) -> np.ndarray:
    """Uniform numbers of ``[0, 1)`` from 64-bit keys (splitmix64)."""
    return (_mix(keys) >> np.uint64(11)).astype(np.float64) / float(2**53)


@register_kind
class CellBooleanStructure(Microstructure):
    """Phase 1 is the union over the cells ``C_i`` of a tessellation of the spheres kept
    in each: a sphere of the dominating germs belongs to the Boolean model of a cell with
    the probability ``Y_i / Y_max`` (independently per cell), ``Y_i`` the intensity of the
    cell."""

    kind = "cell_boolean"

    def __init__(self, domain: Domain, tessellation: Microstructure, centres, radii, *,
                 intensity: Distribution, occupancy: float, y_max: float, key: int,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.tessellation = tessellation
        self.centres = np.ascontiguousarray(centres, dtype=float).reshape(-1, 3)
        self.radii = np.ascontiguousarray(radii, dtype=float).reshape(-1)
        self.intensity = intensity
        self.occupancy = float(occupancy)
        self.y_max = float(y_max)
        self.key = int(key)
        self._cells: dict[int, float] = {}

    def __len__(self) -> int:
        return len(self.radii)

    def cell_intensity(self, ids) -> np.ndarray:
        """The intensity ``Y`` of the cells of 64-bit identities ``ids`` (0 for an empty
        cell): drawn once per cell, from its identity and the key of the realization."""
        ids = np.asarray(ids, dtype=np.uint64).reshape(-1)
        unique, inverse = np.unique(ids, return_inverse=True)
        values = np.empty(len(unique))
        for k, cell in enumerate(unique):
            c = int(cell)
            if c not in self._cells:
                rng = np.random.default_rng([self.key, c & 0xFFFFFFFF, c >> 32])
                occupied = rng.random() < self.occupancy
                self._cells[c] = float(self.intensity.sample(rng, 1)[0]) if occupied else 0.0
            values[k] = self._cells[c]
        return values[inverse]

    def _accept(self, germ: int, ids: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the sphere ``germ`` belongs to the Boolean models of the cells ``ids``."""
        salt = np.uint64((self.key * 0x9E3779B1 + germ * 0x85EBCA77) & 0xFFFFFFFFFFFFFFFF)
        with np.errstate(over="ignore"):
            u = _uniform(ids ^ salt)
        return u * self.y_max < y

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """``min (|x - c| - R)`` over the spheres kept in the cell of each point, clipped to
        ``[-reach, reach]`` (a distance to the spheres within a cell; the boundaries of the
        cells cut them)."""
        if not np.isfinite(reach):
            reach = 0.1 * float(self.domain.lengths.min())
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        out = np.full(len(pts), float(reach))
        if not len(self) or not len(pts):
            return out
        ids = cell_identity(self.tessellation, pts)
        y = self.cell_intensity(ids)
        if self.domain.periodic:
            wrapped = self.domain.wrap(pts) - self.domain.lower
            tree = cKDTree(wrapped, boxsize=self.domain.lengths)
            centres = np.mod(self.centres - self.domain.lower, self.domain.lengths)
        else:
            tree = cKDTree(pts)
            centres = self.centres
        for g in range(len(self)):
            near = tree.query_ball_point(centres[g], self.radii[g] + reach)
            if not near:
                continue
            idx = np.asarray(near)
            keep = self._accept(g, ids[idx], y[idx])
            if not keep.any():
                continue
            idx = idx[keep]
            delta = pts[idx] - self.centres[g]
            if self.domain.periodic:
                delta -= np.round(delta / self.domain.lengths) * self.domain.lengths
            d = np.sqrt(np.einsum("ij,ij->i", delta, delta)) - self.radii[g]
            out[idx] = np.minimum(out[idx], d)
        return np.clip(out, -reach, reach)

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points, reach=1.0) <= 0.0

    def _grid_points(self, grid: Grid) -> np.ndarray:
        axes = [grid.centers(a) for a in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            inside = self.contains(self._grid_points(grid)).reshape(grid.shape)
            return VoxelImage.from_grid(inside.astype(np.uint8), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self.contains(self._grid_points(fine)).reshape(fine.shape).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max())
        data = self.level_set_at(self._grid_points(grid), band).reshape(grid.shape)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def summary(self) -> dict:
        return {"n_germs": len(self)}

    def _geometry(self) -> dict:
        return {"tessellation": self.tessellation.to_dict(), "centres": self.centres.tolist(),
                "radii": self.radii.tolist(), "intensity": self.intensity.to_config(),
                "occupancy": self.occupancy, "y_max": self.y_max, "key": self.key}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        from morphogen.distributions import distribution_from_config

        return cls(domain, Microstructure.from_dict(geometry["tessellation"]),
                   geometry["centres"], geometry["radii"],
                   intensity=distribution_from_config(geometry["intensity"]),
                   occupancy=geometry["occupancy"], y_max=geometry["y_max"],
                   key=geometry["key"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class HierarchicalBoolean(Model):
    """Boolean models of spheres implanted independently in the cells of a random
    tessellation, each cell at an intensity drawn from a law, a fraction ``occupancy`` of
    the cells holding one (Jeulin 2021, §6.15.2): the clusters of the cells, the grains in
    them. The theory gives the fraction and the covariance from the Laplace transform of
    the intensity and the probability that two points lie in one cell (Poisson planes,
    STIT and Cauwe tessellations, Voronoi cells of Poisson germs)."""

    name = "hierarchical_boolean"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "spheres"}
    count_label = "germs"

    tessellation: Model = param(
        doc="The tessellation whose cells hold the Boolean models (poisson_mosaic, "
        "stit_tessellation, cauwe_tessellation, voronoi, laguerre...)", kind="model",
    )  # fmt: skip
    radius: Distribution = param(
        Constant(0.5), doc="Radius of the spheres (number or distribution)",
        kind="distribution", unit="length",
    )  # fmt: skip
    intensity: Distribution = param(
        Constant(1.0), doc="The law of the intensity Y of the germs in an occupied cell",
        kind="distribution", unit="1/length^3",
    )  # fmt: skip
    occupancy: float = param(
        1.0, doc="The probability that a cell holds a Boolean model (0 < p <= 1)"
    )

    def _validate(self) -> None:
        if not 0.0 < self.occupancy <= 1.0:
            raise ValueError(f"occupancy: in (0, 1], got {self.occupancy}")
        if float(self.intensity.upper()) <= 0.0:
            raise ValueError("intensity: a positive law")

    # -- the closed forms -------------------------------------------------------------

    def laplace(self, s) -> np.ndarray:
        """``Φ(s) = 1 - p + p E[exp(-s Y)]``: the probability that a cell's Boolean model
        misses a set of measure ``s`` of the dilated grains (exercise 6.15.2, ii)."""
        s = np.asarray(s, dtype=float)
        x, w = self.intensity.quadrature(256)
        w = w / np.sum(w)
        mean = np.sum(w * np.exp(-s[..., None] * x), axis=-1)
        return 1.0 - self.occupancy + self.occupancy * mean

    def _grain_volume(self) -> float:
        return 4.0 / 3.0 * math.pi * self.radius.moment(3)

    def _union(self, h) -> np.ndarray:
        """``E μ(A' ∪ A'_h) = 2 E V - E K(h)`` of the spheres."""
        h = np.abs(np.asarray(h, dtype=float))
        x, w = self.radius.quadrature(256)
        w = w / np.sum(w)
        k = np.sum(w * theory.sphere_covariogram(h[..., None], x), axis=-1)
        return 2.0 * self._grain_volume() - k

    def same_cell(self, h, domain: Domain | None = None) -> np.ndarray:
        """``r(h)``: two points ``h`` apart in one cell of the tessellation."""
        return SuperposedTessellation(components=(self.tessellation,)).same_class(h, domain=domain)

    def complement_covariance(self, h, domain: Domain | None = None) -> np.ndarray:
        """``Q(h) = r(h) Φ(E μ(A' ∪ A'_h)) + (1 - r(h)) Φ(E V)²`` (exercise 6.15.2, iii,
        p. 217)."""
        r = self.same_cell(h, domain)
        q = float(self.laplace(self._grain_volume()))
        return r * self.laplace(self._union(h)) + (1.0 - r) * q * q

    def covariance(self, h, domain: Domain | None = None) -> np.ndarray:
        """``C(h) = 1 - 2q + Q(h)`` of the spheres."""
        q = float(self.laplace(self._grain_volume()))
        return 1.0 - 2.0 * q + self.complement_covariance(h, domain)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        x, w = self.intensity.quadrature(256)
        w = w / np.sum(w)
        q = float(self.laplace(self._grain_volume()))
        return {
            "volume_fraction": 1.0 - q,
            "mean_intensity": self.occupancy * float(np.sum(w * x)),
            "mean_grain_volume": self._grain_volume(),
        }

    def expected_count(self, domain: Domain) -> float:
        x, w = self.intensity.quadrature(256)
        return self.occupancy * float(np.sum(w * x) / np.sum(w)) * domain.volume

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> CellBooleanStructure:
        rng, seed_info = make_rng(seed)
        child = int(rng.integers(0, 2**31))
        tess = self.tessellation.generate(domain, seed=child)
        y_max = float(self.intensity.upper())
        r_max = float(self.radius.upper())
        window = domain if domain.periodic else domain.dilated(r_max)
        n = int(rng.poisson(y_max * window.volume))
        centres = window.lower + rng.random((n, 3)) * window.lengths
        radii = self.radius.sample(rng, n)
        key = int(rng.integers(0, 2**62))
        return CellBooleanStructure(domain, tess, centres, radii, intensity=self.intensity,
                                    occupancy=self.occupancy, y_max=y_max, key=key,
                                    model=self, seed=seed_info)  # fmt: skip
