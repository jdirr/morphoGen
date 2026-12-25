"""Hierarchical mosaics (Jeulin 2021, §8.9.3): the cells of a tessellation each filled
with an independent realization of a model whose parameter is drawn for each cell.

**Construction.** A realization of a stationary tessellation (``tessellation``: a STIT, a
Poisson tessellation, any tessellation that locates the cell of a point) is made first;
then, in each cell ``C_i``, the parameter ``θ_i`` of the model ``inner`` is drawn from the
law ``law`` (the parameter named ``parameter``), and a realization of the model of that
parameter is made in the box of the cell; realizations in two cells are independent. The
phase of a point is that of the realization of its cell: a structure of two scales.

**The theory** (Eqs 8.44, 8.52). With ``r_1(h)`` the probability that ``x`` and ``x + h``
lie in one cell, the random set of the model of parameter ``θ`` of fraction ``p_θ`` and
covariance ``C_θ(h)``, and ``p = E_θ p_θ``:

* the volume fraction is ``p``;
* the covariance is ``C(h) = p² + r_1(h) (E_θ C_θ(h) - p²)``: within a cell the points share
  a realization, across cells they are independent (``E_θ p_θ²`` beyond the cells is
  replaced by ``p²``).

When the inner model has the covariance in closed form, :meth:`HierarchicalMosaic.covariance`
gives it, ``E_θ`` by a quadrature over the quantiles of the law, ``r_1`` that of the
tessellation (``exp(-λ(h) |h|)`` for a STIT or Poisson planes: their one-cell probability).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
from scipy import ndimage

from morphogen.distributions import Distribution, Uniform
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.boolean import BooleanSpheres
from morphogen.models.implicit import band_of, phase_function, phases_of, sampled_spacing
from morphogen.models.nested import _child_seeds
from morphogen.models.stit import CELL_INITIALS, StitStructure, StitTessellation
from morphogen.seeding import SeedLike, make_rng


@register_kind
class HierarchicalMosaicStructure(Microstructure):
    """The cells of a tessellation, each holding a realization of its own: the phase of a
    point is that of the realization of its cell."""

    kind = "hierarchical_mosaic"
    pointwise = True  # the cell, then its realization, at each point

    def __init__(self, domain: Domain, outer: Microstructure, inner: list, values, **kwargs):
        super().__init__(domain, **kwargs)
        self.outer = outer
        self.inner = list(inner)
        self.values = np.asarray(values, dtype=float).reshape(-1)

    @property
    def n_cells(self) -> int:
        return len(self.inner)

    def implicit_phases(self) -> list[int]:
        """0, 1 and the other phases of the realizations."""
        return sorted({0, 1}.union(*(m.implicit_phases() for m in self.inner)))

    def phases_at(self, points, spacing: float | None = None) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        cells = np.asarray(self.outer.cells_at(pts), dtype=np.int64)
        out = np.zeros(len(pts), dtype=np.uint8)
        spacing = self._lookup_spacing(spacing)
        for c in np.unique(cells):
            at = cells == c
            out[at] = phases_of(self.inner[int(c)], pts[at], spacing)
        return out

    def _lookup_spacing(self, spacing=None) -> float:
        """That of the images in which the cells are read where they are not known at points (a
        coating made by distances between voxels): one for all, whatever their size, so that
        their cost is about that of a few images of the mosaic."""
        near = float(np.max(self.domain.lengths)) / 128.0
        return near if spacing is None else min(near, float(np.min(spacing)))

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def _located(self, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points as rows, their cells and their distances to the walls of these."""
        if not isinstance(self.outer, StitStructure):
            raise NotImplementedError("hierarchical_mosaic: no level sets in the cells of a STIT "
                                      "started from others (tessellation, initial: voronoi or "
                                      "dead_leaves), whose walls have no distance")  # fmt: skip
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return (pts, *self.outer._locate(pts))

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The functions of the phases at points: in each cell, those of the realization of
        the cell, clipped to the distance to the walls of the cell (across which the phase
        may change). Negative in its phase, continuous across the walls, each is at most the
        distance to the boundary of the phase (zero on the walls, whatever the phases on
        their two sides). NotImplementedError where the tessellation has no distance to its
        walls (a STIT started from cells: ``initial: voronoi`` or ``dead_leaves``)."""
        pts, cells, wall = self._located(points)
        out = {k: wall.copy() for k in self.implicit_phases()}  # (positive: not of the cell)
        for c in np.unique(cells):
            at, micro = cells == c, self.inner[int(c)]
            phases = micro.implicit_phases()
            if len(phases) == 1:  # the whole cell
                out[phases[0]][at] = -wall[at]
                continue
            for k, phi in micro.phase_level_sets_at(pts[at], reach).items():
                out[k][at] = np.clip(phi, -wall[at], wall[at])
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of phase 1 (:meth:`phase_level_sets_at`), which the cells may know when
        they do not know those of all their phases (a coated TPMS)."""
        pts, cells, out = self._located(points)
        for c in np.unique(cells):
            at, micro = cells == c, self.inner[int(c)]
            phases = micro.implicit_phases()
            if phases == [1]:  # the whole cell
                out[at] = -out[at]
            elif 1 in phases:
                out[at] = np.clip(micro.level_set_at(pts[at], reach), -out[at], out[at])
        return out

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """That of :meth:`phase_level_sets_at`, clipped to a band of four voxels. In the cells
        whose functions are those of grids (a coated gyroid) it is interpolated in an image of
        the cell, as fine as the one in which its phases are read."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band, spacing = band_of(grid), self._lookup_spacing(sampled_spacing(grid))
        self._located(self.domain.lower)  # (refused before the first image)
        data, cell = np.empty(grid.shape, dtype=np.float32), None
        for c, block, at, points in self._voxels_of_cells(grid):
            if c != cell:
                cell, micro = c, self.inner[c]
                phases = micro.implicit_phases()
                function = phase_function(micro, phase, band, spacing)
            wall = np.minimum(self._located(points)[2], band)
            if phase not in phases:
                data[block][at] = wall
            elif len(phases) == 1:  # the whole cell
                data[block][at] = -wall
            else:
                data[block][at] = np.clip(function(points), -wall, wall)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def _voxels_of_cells(self, grid: Grid):
        """The voxels of a grid, cell after cell (what is read in an image is then read in that of
        one cell at a time): the cell, a block of the grid that holds voxels of it, their places
        in the block and their centres, by blocks of 4 million voxels at most."""
        cells = self._at_centres(grid, self.outer.cells_at, np.int32) + 1
        centres = [grid.centers(a) for a in range(3)]
        for c, block in enumerate(ndimage.find_objects(cells)):
            if block is None:  # (a cell between the centres)
                continue
            rows = [b.stop - b.start for b in block]
            step = max(1, (1 << 22) // (rows[1] * rows[2]))
            for start in range(block[0].start, block[0].stop, step):
                part = (slice(start, min(start + step, block[0].stop)), *block[1:])
                at = np.nonzero(cells[part] == c + 1)
                points = np.stack([x[b][i] for x, b, i in zip(centres, part, at, strict=True)], 1)
                if len(points):
                    yield c, part, at, points

    def _phases_on(self, grid: Grid) -> np.ndarray:
        spacing = self._lookup_spacing(sampled_spacing(grid))
        out = np.zeros(grid.shape, dtype=np.uint8)
        for c, block, at, points in self._voxels_of_cells(grid):
            out[block][at] = phases_of(self.inner[c], points, spacing)
        return out

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The cell of each voxel."""
        return self.outer.labels(shape, voxel_size=voxel_size, grid=grid)

    def summary(self) -> dict:
        return {"cells": self.n_cells, "mean_parameter": float(self.values.mean())
                if len(self.values) else float("nan")}  # fmt: skip

    def _geometry(self) -> dict:
        return {"outer": self.outer.to_dict(), "inner": [m.to_dict() for m in self.inner],
                "values": self.values.tolist()}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, Microstructure.from_dict(geometry["outer"]),
                   [Microstructure.from_dict(g) for g in geometry["inner"]],
                   geometry["values"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class HierarchicalMosaic(Model):
    """Hierarchical mosaic (Jeulin 2021, §8.9.3): the cells of a tessellation, each filled
    with an independent realization of the model ``inner`` whose ``parameter`` is drawn for
    each cell from ``law``: two scales, the covariance ``p² + r_1(h)(E_θ C_θ(h) - p²)``."""

    name = "hierarchical_mosaic"
    family = "Tessellations and polycrystals"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "phase 1"}
    count_label = "cells"

    tessellation: Model = param(
        StitTessellation(surface_density=0.5), doc="The tessellation of the first scale (a "
        "model whose structure locates the cell of a point: STIT, Poisson planes)",
        kind="model",
    )  # fmt: skip
    inner: Model = param(
        BooleanSpheres(radius=0.4, volume_fraction=0.3), doc="The model realized in each cell",
        kind="model",
    )  # fmt: skip
    parameter: str = param("volume_fraction", doc="The parameter of inner drawn for each cell",
                           kind="str")  # fmt: skip
    law: Distribution = param(
        Uniform(0.1, 0.5), doc="The law of the parameter in each cell", kind="distribution"
    )

    def _validate(self) -> None:
        if not isinstance(self.tessellation, StitTessellation):
            raise ValueError("tessellation: a stit_tessellation (initial: poisson, with a small "
                             "surface density, for the cells of Poisson planes)")  # fmt: skip
        if not hasattr(self.inner, self.parameter):
            raise ValueError(f"parameter: a parameter of the model {self.inner.name}, got "
                             f"{self.parameter!r}")  # fmt: skip

    @property
    def has_level_set(self) -> bool:
        """Whether the realizations of the cells have their own level sets, and the cells a
        distance to their walls."""
        return bool(self.inner.has_level_set) and self.tessellation.initial not in CELL_INITIALS

    @property
    def level_set_of_phase_1(self) -> bool:
        cells = self.tessellation.initial not in CELL_INITIALS
        return bool(self.inner.level_set_of_phase_1) and cells

    def active_phases(self) -> dict[int, str]:
        others = {k: name for k, name in self.inner.active_phases().items() if k > 1}
        return {**self.phases, **others}

    @property
    def next_phase(self) -> int:
        """2, or the first after it that the inner structure does not have."""
        return max(self.phases) + 1

    @property
    def supports_periodic(self) -> bool:
        return bool(getattr(self.tessellation, "supports_periodic", False))

    def generate(self, domain: Domain, seed: SeedLike = None) -> HierarchicalMosaicStructure:
        rng, seed_info = make_rng(seed)
        seeds = _child_seeds(rng, seed_info, 2)
        outer = self.tessellation.generate(domain, seeds[0])
        local = np.random.default_rng(seeds[1])
        cells = getattr(outer, "cells", None)
        n = outer.n_cells if hasattr(outer, "n_cells") else len(cells)
        values = np.asarray(self.law.sample(local, n), dtype=float).reshape(n)
        inner = []
        for i in range(n):
            if cells is not None:  # the box of the cell, a little wider
                lo, hi = cells[i].vertices.min(axis=0), cells[i].vertices.max(axis=0)
                pad = 1e-6 * float(np.max(domain.lengths))
                box = Domain(tuple(hi - lo + 2 * pad), origin=tuple(lo - pad), periodic=False)
            else:
                box = Domain(tuple(domain.lengths), origin=tuple(domain.lower), periodic=False)
            model = replace(self.inner, **{self.parameter: float(values[i])})
            inner.append(model.generate(box, int(local.integers(2**63))))
        return HierarchicalMosaicStructure(domain, outer, inner, values, model=self,
                                           seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return self.tessellation.expected_count(domain)

    def _models(self, n: int = 32) -> tuple[list, np.ndarray, np.ndarray]:
        """The inner models at the nodes of a quadrature over the law of the parameter, these
        nodes and their weights: those of the values that the inner model takes, as any other
        stops a realization (a fraction above 1, rare, of a lognormal law)."""
        nodes, weights = (np.asarray(v, dtype=float).reshape(-1) for v in self.law.quadrature(n))
        models, refused = [], None
        for value in nodes:
            try:
                models.append(replace(self.inner, **{self.parameter: float(value)}))
            except ValueError as error:
                models.append(None)
                refused = error
        taken = np.array([m is not None for m in models])
        if not taken.any():
            raise refused
        weights = weights[taken] / weights[taken].sum()
        return [m for m in models if m is not None], nodes[taken], weights

    def covariance(self, h, direction=None, *, domain: Domain | None = None) -> np.ndarray:
        """``C(h) = p² + r_1(h) (E_θ C_θ(h) - p²)`` (Eq. 8.52), the inner covariance and
        fraction averaged over the quantiles of the law, ``r_1`` the one-cell probability
        of the tessellation (``(C_1(h) - f²) / (f - f²)`` of its mosaic of fraction ``f``)."""
        h = np.asarray(h, dtype=float)
        models, _, w = self._models()
        p = float(np.dot(w, [m.theory().get("volume_fraction") for m in models]))
        ec = np.tensordot(w, [np.asarray(m.covariance(h), dtype=float) for m in models], 1)
        f = float(self.tessellation.phase_fractions[1])
        c1 = np.asarray(self.tessellation.covariance(h, direction, domain=domain), dtype=float)
        r1 = (c1 - f * f) / (f - f * f)
        return p * p + r1 * (ec - p * p)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        models, thetas, w = self._models()
        fractions = [m.theory().get("volume_fraction") for m in models]
        out = {"mean_parameter": float(np.dot(w, thetas))}
        if all(f is not None for f in fractions):
            f = np.asarray(fractions, dtype=float)
            p = float(np.dot(w, f))
            out.update(volume_fraction=p, volume_fraction_1=p, volume_fraction_0=1.0 - p,
                       fraction_variance_between_cells=float(np.dot(w, (f - p) ** 2)))  # fmt: skip
        if domain is not None:
            out["expected_cells"] = self.expected_count(domain)
        return out


__all__ = ["HierarchicalMosaic", "HierarchicalMosaicStructure"]
