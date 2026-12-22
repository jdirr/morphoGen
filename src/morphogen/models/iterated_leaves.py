"""Iterated dead leaves: the classes of a dead leaves tessellation as the grains of the next
one, or of a Boolean model (Jeulin 2021, §11.2.9, §14.2.4), and leaves of random cubes
(the polycrystalline salt of §11.2.8).

The classes of a dead leaves tessellation (DLRT) are the visible parts of its leaves:
grains that are not convex, nor even connected. Laid as the leaves of a new DLRT they
give a second generation of grains, and so on. Their reduced covariogram follows from
that of the leaves ``r(h) = K(h) / K(0)`` by (11.22), p. 340 (14.26, p. 517):

    r_k(h) = r(h) / (2^k - r(h) (2^k - 1))

and ``P(K ⊂ A'_k)`` for any compact set by the product (11.23)/(14.27). The DLRT of
generation ``k`` (built with the grains of generation ``k - 1``, the plain DLRT for
``k = 1``) holds two points ``h`` apart in one class with the probability ``r_k(h)``; a
mosaic of phases on it has the covariance ``p_i r_k + p_i² (1 - r_k)``; a Boolean model of
the grains of generation ``k`` the covariance of its complement ``q^(2 - r_k(h))``.

The grains are sets of cells of a lattice (`cell_size`): each generation is a perfect
simulation of the DLRT on a periodic lattice (`kernels.voxel_leaves`), whose classes are
cut out as the next grains (a box of `library_size` cells along each axis), and the last
is laid on the lattice of the domain. Leaves of generation 0: spheres of random radii, or
cubes of random sides, their axes along ``z`` and turned at random about it (§11.2.8:
sections are dead leaves of squares).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen import theory
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.kernels import voxel_leaves as vl
from morphogen.models.base import Model, param, register
from morphogen.models.lattice_field import LatticeField, lattice_shape
from morphogen.seeding import SeedLike, make_rng

GRAINS = ("sphere", "cube")
OUTPUTS = ("tessellation", "boolean")


def iterated_covariogram(r, k: int):
    """``r_k = r / (2^k - r (2^k - 1))``, the reduced covariogram of the grains of
    generation ``k`` from that of the leaves (11.22): ``r_0 = r``."""
    r = np.asarray(r, dtype=float)
    a = 2.0**k
    return r / (a - r * (a - 1.0))


@register
@dataclass(frozen=True)
class IteratedDeadLeaves(Model):
    """Dead leaves tessellations iterated: the classes of one as the leaves of the next
    (Jeulin 2021, §11.2.9), a mosaic of phases on the last one, or a Boolean model of its
    classes as grains (§14.2.4). Leaves of generation 0: spheres or cubes turned about
    ``z`` (the polycrystalline salt of §11.2.8). On a lattice of cells of `cell_size`."""

    name = "iterated_dead_leaves"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "phase 1"}
    count_label = "classes"

    size: Distribution = param(
        Constant(1.0), doc="Radius of the spheres, or side of the cubes, of generation 0",
        kind="distribution", unit="length",
    )  # fmt: skip
    grain: str = param("sphere", doc="The leaves of generation 0: sphere or cube", kind="str")
    generations: int = param(
        2, doc="k: the classes of the tessellation are the grains of generation k (1: the "
        "plain dead leaves tessellation)", kind="int",
    )  # fmt: skip
    output: str = param(
        "tessellation", doc="tessellation (a mosaic of its classes) or boolean (a Boolean "
        "model of its classes as grains)", kind="str",
    )  # fmt: skip
    phase_fractions: tuple[float, ...] = param(
        (0.5, 0.5), doc="tessellation: the probability of each phase for a class",
        kind="floats",
    )  # fmt: skip
    volume_fraction: float = param(0.3, doc="boolean: the volume fraction of the union",
                                   kind="fraction")  # fmt: skip
    cell_size: float = param(0.2, doc="Edge of the cells of the lattice", unit="length")
    library_size: int = param(
        48, doc="Cells along each axis of the periodic boxes whose classes give the grains "
        "of each generation", kind="int",
    )  # fmt: skip

    def _validate(self) -> None:
        if self.grain not in GRAINS:
            raise ValueError(f"grain: one of {', '.join(GRAINS)}, got {self.grain!r}")
        if self.output not in OUTPUTS:
            raise ValueError(f"output: one of {', '.join(OUTPUTS)}, got {self.output!r}")
        if self.generations < 1:
            raise ValueError("generations: at least 1")
        if self.output == "tessellation":
            f = np.asarray(self.phase_fractions, dtype=float)
            if f.ndim != 1 or len(f) < 1 or np.any(f < 0) or not np.isclose(f.sum(), 1.0):
                raise ValueError("phase_fractions: nonnegative, summing to 1")
        if not 0.0 < self.volume_fraction < 1.0:
            raise ValueError("volume_fraction: in (0, 1)")
        if self.cell_size <= 0:
            raise ValueError("cell_size: positive")
        extent = 2.0 * float(self.size.upper()) * (math.sqrt(2.0) if self.grain == "cube" else 1.0)
        if self.library_size * self.cell_size < 2.5 * extent:
            raise ValueError("library_size: the boxes of the grains must be at least 2.5 "
                             "leaves wide (library_size * cell_size)")  # fmt: skip

    def active_phases(self) -> dict[int, str]:
        if self.output == "boolean":
            return {0: "matrix", 1: "grains"}
        return {i: f"phase {i}" for i, p in enumerate(self.phase_fractions) if p > 0}

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return sorted(self.active_phases()) == [0, 1]

    # -- the closed forms -------------------------------------------------------------

    def leaf_covariogram(self, h, direction: str = "x") -> np.ndarray:
        """``r(h)``: the reduced covariogram of the leaves of generation 0 along ``x`` (or
        ``z``): spheres; cubes turned about ``z``, averaged over their angle."""
        h = np.abs(np.asarray(h, dtype=float))
        x, w = self.size.quadrature(64)
        w = w / np.sum(w)
        if self.grain == "sphere":
            k = np.sum(w * theory.sphere_covariogram(h[..., None], x), axis=-1)
            return k / float(np.sum(w * 4.0 / 3.0 * math.pi * x**3))
        if direction == "z":
            k = np.sum(w * x * x * np.maximum(x - h[..., None], 0.0), axis=-1)
        else:  # the angle uniform on [0, π/2) by symmetry
            phi = (np.arange(64) + 0.5) * (math.pi / 2.0) / 64
            c, s = np.abs(np.cos(phi)), np.abs(np.sin(phi))
            hh = h[..., None, None]
            k = (np.maximum(x - hh * c[:, None], 0.0) * np.maximum(x - hh * s[:, None], 0.0)
                 * x).mean(axis=-2)  # fmt: skip
            k = np.sum(w * k, axis=-1)
        return k / float(np.sum(w * x**3))

    def same_class_probability(self, h, direction: str = "x") -> np.ndarray:
        """``r_k(h)``: two points ``h`` apart in one class of the tessellation of
        generation ``k`` (11.9, 11.22)."""
        return iterated_covariogram(self.leaf_covariogram(h, direction), self.generations)

    def grain_covariogram(self, h, direction: str = "x") -> np.ndarray:
        """``r_k(h)``: the reduced covariogram of the grains of generation ``k`` (11.22,
        14.26)."""
        return self.same_class_probability(h, direction)

    def covariance(self, h, phase: int = 1, direction: str = "x") -> np.ndarray:
        """The probability that ``x`` and ``x + h`` both lie in ``phase``: for the mosaic
        ``p r_k + p² (1 - r_k)``; for the Boolean model of the grains of generation ``k``,
        ``1 - 2q + q^(2 - r_k)`` of its grains (phase 1) and ``q^(2 - r_k)`` of its matrix."""
        r = self.same_class_probability(h, direction)
        if self.output == "boolean":
            q = 1.0 - self.volume_fraction
            qq = q ** (2.0 - r)
            return 1.0 - 2.0 * q + qq if phase == 1 else qq
        p = float(self.phase_fractions[phase])
        return p * r + p * p * (1.0 - r)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out: dict[str, float] = {"generations": float(self.generations)}
        if self.output == "boolean":
            out["volume_fraction"] = self.volume_fraction
        else:
            for i, p in enumerate(self.phase_fractions):
                out[f"phase_{i}_fraction"] = float(p)
            if len(self.phase_fractions) == 2:
                out["volume_fraction"] = float(self.phase_fractions[1])
        return out

    # -- realizations ------------------------------------------------------------------

    def _leaves(self, rng, n: int = 256):
        """The library of the leaves of generation 0."""
        sizes = self.size.sample(rng, n) / self.cell_size
        shifts = rng.uniform(-0.5, 0.5, (n, 3))  # the centres anywhere in their cells
        if self.grain == "sphere":
            grains = [vl.ball_offsets(s, d) for s, d in zip(sizes, shifts, strict=True)]
        else:
            angles = rng.uniform(0.0, math.pi / 2.0, n)
            grains = [
                vl.cube_offsets(s, a, d) for s, a, d in zip(sizes, angles, shifts, strict=True)
            ]
        return vl.masks([g for g in grains if len(g)] or [np.zeros((1, 3), np.int64)])

    def library(self, rng, generation: int):
        """The grains of a generation (0: the leaves), cut out of periodic boxes."""
        offsets, starts = self._leaves(rng)
        shape = (self.library_size,) * 3
        for _ in range(generation):
            labels, centres, _ = vl.dead_leaves(shape, offsets, starts, rng, periodic=True)
            offsets, starts = vl.classes(labels, centres, shape)
        return offsets, starts

    def expected_count(self, domain: Domain) -> float:
        return float(domain.volume / (self.cell_size**3 * 8.0))

    def generate(self, domain: Domain, seed: SeedLike = None) -> LatticeField:
        rng, seed_info = make_rng(seed)
        shape = lattice_shape(domain, self.cell_size)
        periodic = bool(domain.periodic)
        if self.output == "tessellation":
            offsets, starts = self.library(rng, self.generations - 1)
            labels = self._lay(shape, offsets, starts, rng, periodic)
            ids, cells = np.unique(labels, return_inverse=True)
            cells = cells.reshape(shape).astype(np.int32)
            f = np.asarray(self.phase_fractions, dtype=float)
            colours = rng.choice(len(f), size=len(ids), p=f / f.sum()).astype(np.uint8)
            phases = colours[cells]
            attributes = {"classes": len(ids), "generations": self.generations}
            return LatticeField(domain, phases, labels=cells, model=self, seed=seed_info,
                                attributes=attributes)  # fmt: skip
        offsets, starts = self.library(rng, self.generations)
        sizes = np.diff(starts)
        mean = float(np.mean(sizes))  # cells of the typical grain (counted by number)
        theta = -math.log(1.0 - self.volume_fraction) / mean  # germs per cell
        phases = np.zeros(int(np.prod(shape)), dtype=np.int64) - 1
        n = int(rng.poisson(theta * np.prod(shape)))
        if not periodic:  # germs in the box dilated by the largest grain
            reach = int(np.abs(offsets).max()) + 1
            big = np.asarray(shape) + 2 * reach
            n = int(rng.poisson(theta * np.prod(big)))
            c = np.column_stack([rng.integers(0, int(s), n) for s in big]) - reach
        else:
            c = np.column_stack([rng.integers(0, int(s), n) for s in shape])
        g = rng.integers(0, len(sizes), n)
        vl._stamp(phases, np.asarray(shape, dtype=np.int64), periodic,
                  np.ascontiguousarray(c, dtype=np.int64), g.astype(np.int64), offsets, starts,
                  0)  # fmt: skip
        phases = (phases.reshape(shape) >= 0).astype(np.uint8)
        attributes = {"grains": int(n), "mean_grain_cells": mean, "generations": self.generations}
        return LatticeField(domain, phases, model=self, seed=seed_info, attributes=attributes)

    def _lay(self, shape, offsets, starts, rng, periodic: bool):
        if periodic:
            labels, _, _ = vl.dead_leaves(shape, offsets, starts, rng, periodic=True)
            return labels
        reach = int(np.abs(offsets).max()) + 1  # a periodic box wider by a grain, cropped
        big = tuple(int(s) + 2 * reach for s in shape)
        labels, _, _ = vl.dead_leaves(big, offsets, starts, rng, periodic=True)
        return labels[reach : reach + shape[0], reach : reach + shape[1], reach : reach + shape[2]]
