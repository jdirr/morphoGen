"""Superpositions of independent random tessellations: the classes are the intersections
of the cells of their components (Jeulin 2021, §7.10.1), each of a phase drawn
independently (a mosaic built on the superposition, §8.6-§8.7).

**Closed forms.** A set ``K`` lies in one class when it lies in one cell of each component,
independently: ``P(K) = Π_k P_k(K)`` (Exercise 7.10.1). Two points ``h`` apart lie in one
class with the probability ``Q(h) = Π_k Q_k(h)``, and the mosaic has the covariance ``p^2
+ p q Q(h)`` (Eq. 8.40):

* Poisson planes and STIT: ``Q_k(h) = exp(-λ_k(h) |h|)``; Poisson planes and STITs of
  intensities ``γ_k`` superposed are, cell by cell, the Poisson polyhedra of ``Σ_k γ_k``
  (the union of Poisson planes is Poisson): their classes have the intensity and the
  means of the cells of Poisson planes of ``Σ γ_k`` (Remark 7.1: the intersection of STITs
  is no STIT, the hierarchy of its nesting lost);
* Cauwe tessellations: Theorem 7.5 (:meth:`~morphogen.models.cauwe.CauweTessellation.
  cell_capacity`); the Cauwe tessellations are not stable under superposition;
* Voronoi tessellations of Poisson germs: Theorem 7.1 (Gilbert 1962), ``θ ∫ exp(-θ
  |B(x_1, r_1) ∪ B(x_2, r_2)|) dy``, the flower of the two points about the germ ``y``
  (:func:`voronoi_same_cell`).

**Realizations.** Each component is a realization of its model (seeds derived from that
of the superposition); a point's class is identified by a 64-bit key mixing the keys of
its cells (:func:`morphogen.kernels.hyperplanes.splitmix64`), which also draws its phase:
the same class, the same phase, at any point and on any grid. The implicit functions of the
phases are those of the voxels of a grid (signed Euclidean distances to the other phases).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import ndimage

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.lattice_field import LatticeField
from morphogen.models.nested import _child_seeds
from morphogen.models.poisson_mosaic import Hyperplanes, PoissonMosaicStructure
from morphogen.models.stit import StitStructure
from morphogen.models.tessellation import Tessellation
from morphogen.seeding import SeedLike, make_rng

#: The models whose realizations are tessellations (cells at every point)
TESSELLATIONS = (
    "voronoi", "laguerre", "poisson_mosaic", "stit_tessellation", "cauwe_tessellation",
    "geodesic_voronoi", "nucleation_growth",
)  # fmt: skip
_CHUNK = 1 << 20
_UNIT = 1.0 / 9007199254740992.0  # 2^-53


def _mix(x) -> np.ndarray:
    """:func:`~morphogen.kernels.hyperplanes.splitmix64` of an array of keys."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def cell_identity(micro: Microstructure, points) -> np.ndarray:
    """The 64-bit identity of the cell of each point of a tessellation: the key of its
    cell (Poisson planes, Cauwe, STIT), its germ (Voronoi, Laguerre) or its label (the
    zones of a lattice)."""
    pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
    if isinstance(micro, PoissonMosaicStructure):
        return micro.cell_keys(pts)
    if isinstance(micro, StitStructure):
        return micro.keys[micro.cells_at(pts)]
    if isinstance(micro, Tessellation):
        return _mix(np.asarray(micro.cell_of(pts), dtype=np.int64).astype(np.uint64))
    if isinstance(micro, LatticeField) and micro.cell_labels is not None:
        labels = micro.cell_labels[micro._nearest(pts)].astype(np.int64)
        return _mix(labels.astype(np.uint64))
    raise ValueError(f"{type(micro).__name__}: a tessellation (cells at every point)")


def voronoi_same_cell(h, intensity: float, dimension: int = 3) -> np.ndarray:
    """Theorem 7.1 for the Voronoi tessellation of Poisson germs of ``intensity``: the
    probability that two points ``h`` apart lie in one cell, ``θ ∫ exp(-θ |F(y)|) dy``, the
    flower ``F(y)`` the union of the balls about the points through the germ ``y`` (its
    volume that of the two balls less their lens), integrated over the half-plane of the
    axis of the points (Gauss-Legendre)."""
    theta = float(intensity)
    scale = theta ** (-1.0 / dimension)
    h = np.atleast_1d(np.asarray(h, dtype=float))
    out = np.empty(h.shape)
    xs, ws = np.polynomial.legendre.leggauss(200)
    for i, d in enumerate(h.reshape(-1)):
        reach = 4.5 * scale + d
        z = 0.5 * d + reach * xs  # along the axis, about the middle
        wz = reach * ws
        rho = 0.5 * reach * (xs + 1.0)  # across it
        wr = 0.5 * reach * ws
        zz, rr = np.meshgrid(z, rho, indexing="ij")
        r1 = np.hypot(zz, rr)
        r2 = np.hypot(zz - d, rr)
        if dimension == 3:
            union = 4.0 / 3.0 * math.pi * (r1**3 + r2**3) - _lens3(r1, r2, d)
            weight = 2.0 * math.pi * rr  # the circles about the axis
        else:
            union = math.pi * (r1**2 + r2**2) - _lens2(r1, r2, d)
            weight = 2.0 * np.ones_like(rr)  # both sides of the axis
        out.reshape(-1)[i] = theta * float(wz @ (weight * np.exp(-theta * union)) @ wr)
    return out


def _lens3(r1, r2, d):
    """The volume of the intersection of two balls of radii ``r1``, ``r2``, ``d`` apart."""
    if d <= 0:
        return 4.0 / 3.0 * math.pi * np.minimum(r1, r2) ** 3
    s = np.clip(r1 + r2 - d, 0.0, None)
    v = math.pi * s * s * (d * d + 2.0 * d * (r1 + r2) - 3.0 * (r1 - r2) ** 2) / (12.0 * d)
    inside = d <= np.abs(r1 - r2)
    return np.where(inside, 4.0 / 3.0 * math.pi * np.minimum(r1, r2) ** 3, v)


def _lens2(r1, r2, d):
    """The area of the intersection of two discs of radii ``r1``, ``r2``, ``d`` apart."""
    if d <= 0:
        return math.pi * np.minimum(r1, r2) ** 2
    a = np.clip((d * d + r1 * r1 - r2 * r2) / (2.0 * d * np.maximum(r1, 1e-300)), -1.0, 1.0)
    b = np.clip((d * d + r2 * r2 - r1 * r1) / (2.0 * d * np.maximum(r2, 1e-300)), -1.0, 1.0)
    k = (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)
    lens = r1 * r1 * np.arccos(a) + r2 * r2 * np.arccos(b) - 0.5 * np.sqrt(np.clip(k, 0, None))
    inside = d <= np.abs(r1 - r2)
    return np.where(inside, math.pi * np.minimum(r1, r2) ** 2, lens)


@register_kind
class SuperposedStructure(Microstructure):
    """The classes of a superposition of tessellations (the realizations of its
    components), of the phases drawn by their keys."""

    kind = "superposed_tessellation"
    pointwise = True
    has_labels = True

    def __init__(self, domain: Domain, components, fractions=(0.5, 0.5), **kwargs) -> None:
        super().__init__(domain, **kwargs)
        self.components = list(components)
        self.fractions = tuple(float(p) for p in fractions)
        self.cum = Hyperplanes.cumulated(self.fractions)

    def class_keys(self, points) -> np.ndarray:
        """The 64-bit key of the class of each point: the keys of its cells mixed."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        key = np.zeros(len(pts), dtype=np.uint64)
        for j, micro in enumerate(self.components):
            salt = np.uint64((0x9E3779B97F4A7C15 * (j + 1)) & 0xFFFFFFFFFFFFFFFF)
            key = _mix(key ^ cell_identity(micro, pts) ^ salt)
        return key

    def phases_at(self, points) -> np.ndarray:
        u = (_mix(self.class_keys(points)) >> np.uint64(11)).astype(np.float64) * _UNIT
        phase = np.searchsorted(self.cum, u, side="right")
        return np.minimum(phase, len(self.cum) - 1).astype(np.uint8)

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def implicit_phases(self) -> list[int]:
        return sorted(k for k, p in enumerate(self.fractions) if p > 0)

    def _sample(self, grid: Grid, values_of, dtype) -> np.ndarray:
        nx, ny, nz = grid.shape
        out = np.empty(grid.shape, dtype=dtype)
        step = max(1, _CHUNK // max(1, nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            out[:, :, k0:k1] = values_of(grid.center_points(k0, k1)).reshape(nx, ny, k1 - k0)
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._sample(grid, self.phases_at, np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._sample(fine, self.phases_at, np.uint8) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the classes (int32): the upper 31 bits of their keys, the same on every
        grid (two of ``N`` classes share a label with a probability about ``N^2 / 2^32``)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._sample(grid, lambda p: (self.class_keys(p) >> np.uint64(33)).astype(np.int32),
                            np.int32)  # fmt: skip
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        """The signed distance of the voxels of the grid to those of the other phases
        (negative in ``phase``), within four voxels."""
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        inside = self._sample(grid, self.phases_at, np.uint8) == phase
        band = 4.0 * float(np.max(grid.spacing))
        spacing = tuple(float(s) for s in grid.spacing)
        if inside.all() or not inside.any():
            data = np.full(grid.shape, -band if inside.all() else band)
        else:
            data = np.where(inside, -ndimage.distance_transform_edt(inside, sampling=spacing),
                            ndimage.distance_transform_edt(~inside, sampling=spacing))  # fmt: skip
        data = np.clip(data, -band, band).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if 1 not in self.implicit_phases():
            raise NotImplementedError("this mosaic has no phase 1")
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def summary(self) -> dict:
        return {"n_components": len(self.components)}

    def _geometry(self) -> dict:
        return {"components": [m.to_dict() for m in self.components],
                "fractions": list(self.fractions)}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        parts = [Microstructure.from_dict(d) for d in geometry["components"]]
        return cls(domain, parts, geometry.get("fractions", (0.5, 0.5)), **kwargs)


@register
@dataclass(frozen=True)
class SuperposedTessellation(Model):
    """Superposition of independent random tessellations (Jeulin 2021, §7.10.1): the
    classes are the intersections of the cells of the components (Voronoi, Laguerre,
    Poisson planes, STIT, Cauwe, geodesic zones), each of a phase drawn independently; the
    intersection of STITs, no STIT any more (Remark 7.1), and the mosaics of §8.6–8.7 on
    the intersections of STITs. ``P(K) = Π_k P_k(K)``: the covariance in closed form when
    the components give theirs."""

    name = "superposed_tessellation"
    family = "Tessellations and polycrystals"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "phase 1"}
    count_label = "classes"

    components: tuple[Model, ...] = param(
        doc="The tessellations superposed (voronoi, laguerre, poisson_mosaic, stit_tessellation, "
        "cauwe_tessellation, geodesic_voronoi, nucleation_growth)",
        kind="models",
    )  # fmt: skip
    phase_fractions: tuple[float, ...] = param(
        (0.5, 0.5), doc="Probabilities of the phases 0, 1, ... of each class", kind="floats"
    )

    def _validate(self) -> None:
        if len(self.components) < 1:
            raise ValueError("components: one tessellation or more")
        for m in self.components:
            if m.name not in TESSELLATIONS:
                raise ValueError(f"components: tessellations ({', '.join(TESSELLATIONS)}), "
                                 f"got {m.name!r}")  # fmt: skip
        p = np.asarray(self.phase_fractions, dtype=float)
        if p.ndim != 1 or len(p) < 1 or np.any(p < 0) or abs(p.sum() - 1.0) > 1e-9:
            raise ValueError("phase_fractions: non-negative probabilities summing to 1")

    def active_phases(self) -> dict[int, str]:
        return {k: f"phase {k}" for k, p in enumerate(self.phase_fractions) if p > 0}

    @property
    def has_level_set(self) -> bool:
        return False  # the functions of the voxels of grids only

    def generate(self, domain: Domain, seed: SeedLike = None) -> SuperposedStructure:
        rng, seed_info = make_rng(seed)
        seeds = _child_seeds(rng, seed_info, len(self.components))
        parts = [m.generate(domain, s) for m, s in zip(self.components, seeds, strict=True)]
        return SuperposedStructure(domain, parts, self.phase_fractions, model=self,
                                   seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The mean number of classes meeting the box when the components are Poisson
        planes and STITs of isotropic normals (the cells of Poisson planes of ``Σ γ_k``);
        the product of the numbers of cells of the components otherwise, a bound."""
        gamma = self._planes_density(domain)
        if gamma is not None:
            from morphogen.models.poisson_mosaic import expected_cells

            return expected_cells(domain.lengths, gamma)
        return float(np.prod([m.expected_count(domain) for m in self.components]))

    def _planes_density(self, domain: Domain | None) -> float | None:
        """``Σ γ_k`` when every component is Poisson planes or a STIT of isotropic
        normals, None otherwise."""
        from morphogen.orientations import Isotropic

        total = 0.0
        for m in self.components:
            if m.name not in ("poisson_mosaic", "stit_tessellation") or m.axes is not None:
                return None
            if not isinstance(m.normals, Isotropic):
                return None
            total += m.gamma(domain)
        return total

    def same_class(self, h, *, domain: Domain | None = None) -> np.ndarray:
        """``Q(h) = Π_k Q_k(h)``: two points ``h`` apart in one class (isotropic
        components: Poisson planes and STITs, Cauwe, Voronoi of Poisson germs)."""
        h = np.asarray(h, dtype=float)
        out = np.ones_like(h)
        for m in self.components:
            if m.name in ("poisson_mosaic", "stit_tessellation"):
                if m.axes is not None or m.law().isotropic is False:
                    raise NotImplementedError("same_class: isotropic components")
                out = out * np.exp(-0.5 * m.gamma(domain) * np.abs(h))
            elif m.name == "cauwe_tessellation":
                out = out * m.cell_capacity(h, domain=domain)
            elif m.name == "voronoi" and getattr(m, "germs", "poisson") == "poisson":
                out = out * voronoi_same_cell(np.abs(h), m.theta(domain))
            else:
                raise NotImplementedError(f"same_class: no closed form for {m.name}")
        return out

    def covariance(self, h, *, phase: int = 1, domain: Domain | None = None) -> np.ndarray:
        """``C(h) = p^2 + p q Q(h)`` (Eq. 8.40 on the classes)."""
        p = self.phase_fractions[phase] if phase < len(self.phase_fractions) else 0.0
        return p * p + p * (1.0 - p) * self.same_class(h, domain=domain)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {f"volume_fraction_{k}": float(p) for k, p in enumerate(self.phase_fractions)}
        if len(self.phase_fractions) >= 2:
            out["volume_fraction"] = float(self.phase_fractions[1])
        try:
            gamma = self._planes_density(domain)
        except ValueError:  # n_cells without a domain
            return out
        if gamma is not None:
            nv = math.pi * gamma**3 / 48.0
            out.update(surface_density=gamma, intensity=nv, mean_cell_volume=1.0 / nv,
                       chord_intensity=0.5 * gamma, mean_faces=6.0, mean_edges=12.0,
                       mean_vertices=8.0)  # fmt: skip
            for k, p in enumerate(self.phase_fractions):
                out[f"specific_surface_{k}"] = 2.0 * p * (1.0 - p) * gamma
        return out


__all__ = [
    "TESSELLATIONS",
    "SuperposedStructure",
    "SuperposedTessellation",
    "cell_identity",
    "voronoi_same_cell",
]
