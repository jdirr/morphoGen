"""Composite dead leaves: the boundaries of a dead leaves tessellation dilated by a ball, a
connected random set that percolates at every volume fraction (Jeulin 2021, exercises
11.13.4 and 11.13.5, p. 412–414).

Dilating by a ball ``B(δ)`` the boundaries of the classes of a dead leaves tessellation of
spheres of radii ``R`` gives the same random set as dead leaves of composite spheres of
radius ``R + δ``: a core of radius ``R - δ`` (the interior of the cells, phase 0) inside a
shell (the dilated boundaries, phase 1). The first leaf over a point ``x`` meets ``B(x, δ)``
in the first case, covers ``x`` in the second: the same leaf, and ``x`` is in its core when
the ball lies in the leaf. A composite leaf is laid as its core on top of its whole ball, so
that the realization is a :class:`~morphogen.models.deadleaves.DeadLeaves` of twice as many
leaves.

For a connected compact set ``K`` (exercise 11.13.4):

    Q(K) = P(K in the cores) = μ(A' ⊖ (Ǩ ⊕ B̌)) / μ(A' ⊕ (Ǩ ⊕ B̌)),

so that ``q = E[(R - δ)³] / E[(R + δ)³]``, for a ball of radius ``r`` ``E[(R - δ - r)³] /
E[(R + δ + r)³]``, for a segment of length ``l`` ``E[K_(R-δ)(l)] / E[V(R + δ) + π (R + δ)² l]``.
The covariances of the parts ``i, j`` of composite grains of one intensity (11.175):

    C_ij(h) = (K_ij(h) + (K_i(0) - K_iA'(h)) P_j + (K_j(0) - K_A'j(h)) P_i) / (2 K(0) - K(h)),

``K_ij(h) = E μ(A'_i ∩ (A'_j - h))``, ``K`` the covariogram of the whole grain and ``P_i =
K_i(0) / K(0)``: here balls and their lenses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen import theory
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.models.aggregates import _lens
from morphogen.models.base import Model, param, register
from morphogen.models.deadleaves import DeadLeaves, DeadLeavesModel
from morphogen.seeding import SeedLike, make_rng


@dataclass(frozen=True)
class _Shifted(Distribution):
    """The law of ``X + shift``."""

    law: Distribution
    shift: float
    kind = "shifted"

    def sample(self, rng, n):
        return self.law.sample(rng, n) + self.shift

    def moment(self, k):
        x, w = self.quadrature(256)
        return float(np.sum(w * x**k) / np.sum(w))

    def upper(self):
        return float(self.law.upper()) + self.shift

    def quadrature(self, n=128):
        x, w = self.law.quadrature(n)
        return np.asarray(x, dtype=float) + self.shift, w

    def to_config(self):
        return {"type": "shifted", "law": self.law.to_config(), "shift": self.shift}

    def _scaled(self, factor):
        return _Shifted(self.law.scaled(factor), self.shift * factor)


@register
@dataclass(frozen=True)
class CompositeDeadLeaves(Model):
    """The boundaries of the classes of a dead leaves tessellation of spheres dilated by a
    ball (Jeulin 2021, exercise 11.13.4): dead leaves of composite spheres, cores of radius
    ``R - δ`` (phase 0, the interiors of the cells) in shells of radius ``R + δ`` (phase 1,
    the dilated boundaries), a connected phase 1 at every fraction; its capacities of
    balls and segments and the covariances of its phases (11.175) in closed form."""

    name = "composite_dead_leaves"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "cells", 1: "boundaries"}
    count_label = "leaves"

    radius: Distribution = param(
        Constant(1.0), doc="Radius R of the spheres of the dead leaves tessellation",
        kind="distribution", unit="length",
    )  # fmt: skip
    boundary: float = param(0.2, doc="Radius δ of the ball dilating the boundaries", unit="length")

    def _validate(self) -> None:
        if self.boundary <= 0:
            raise ValueError("boundary: positive")

    def _nodes(self):
        x, w = self.radius.quadrature(128)
        return np.asarray(x, dtype=float), np.asarray(w, dtype=float) / np.sum(w)

    def leaf_model(self) -> DeadLeavesModel:
        """The dead leaves of the composite spheres, of radius ``R + δ``."""
        return DeadLeavesModel(radius=_Shifted(self.radius, self.boundary), phase_fractions=(1.0,))

    # -- the closed forms -------------------------------------------------------------

    def capacity(self, r=0.0) -> np.ndarray:
        """``Q(B(r))``: the ball of radius ``r`` in the cells, ``E[(R - δ - r)³₊] / E[(R + δ
        + r)³]`` (exercise 11.13.4; ``r = 0`` the fraction of the cells)."""
        r = np.asarray(r, dtype=float)[..., None]
        x, w = self._nodes()
        num = np.sum(w * np.maximum(x - self.boundary - r, 0.0) ** 3, axis=-1)
        return num / np.sum(w * (x + self.boundary + r) ** 3, axis=-1)

    def lineal_path(self, length) -> np.ndarray:
        """``Q(l)``: a segment of length ``l`` in the cells, ``E[K_(R-δ)(l)] / E[V(R + δ) +
        π (R + δ)² l]`` (exercise 11.13.4)."""
        l = np.asarray(length, dtype=float)[..., None]
        x, w = self._nodes()
        num = np.sum(w * theory.sphere_covariogram(l, np.maximum(x - self.boundary, 0.0)), -1)
        b = x + self.boundary
        den = np.sum(w * (4.0 / 3.0 * math.pi * b**3 + math.pi * b * b * l), axis=-1)
        return num / den

    def _parts(self, h):
        """``K(h)``, ``K_00``, ``K_0A'`` (the cores and whole leaves) averaged over ``R``."""
        h = np.abs(np.asarray(h, dtype=float))[..., None]
        x, w = self._nodes()
        a, b = np.maximum(x - self.boundary, 0.0), x + self.boundary
        k = np.sum(w * theory.sphere_covariogram(h, b), axis=-1)
        k00 = np.sum(w * theory.sphere_covariogram(h, a), axis=-1)
        k0a = np.sum(w * _lens(a, b, h), axis=-1)
        return k, k00, k0a

    def covariance(self, h, phase: int = 1, other: int | None = None) -> np.ndarray:
        """``C_ij(h) = P(x in phase i, x + h in phase j)`` by (11.175): the cells (0) and the
        dilated boundaries (1)."""
        j = phase if other is None else other
        i = phase
        k, k00, k0a = self._parts(h)
        k0, k000, _ = self._parts(0.0)
        # the parts: the core (0) and the shell (1) of the composite leaf A'
        kii = {(0, 0): k00, (0, 1): k0a - k00, (1, 0): k0a - k00, (1, 1): k - 2.0 * k0a + k00}
        kia = {0: k0a, 1: k - k0a}  # μ(A'_i ∩ (A' - h)) = μ(A' ∩ (A'_i - h))
        kzero = {0: k000, 1: k0 - k000}
        p = {0: k000 / k0, 1: 1.0 - k000 / k0}
        num = kii[(i, j)] + (kzero[i] - kia[i]) * p[j] + (kzero[j] - kia[j]) * p[i]
        return num / (2.0 * k0 - k)

    def specific_surface(self) -> float:
        """The area of the boundaries of the cells per unit volume, ``-4 C_00'(0) = E[S(R -
        δ)] / E[V(R + δ)] + E[V(R - δ)] E[S(R + δ)] / E[V(R + δ)]²`` by (11.175): the
        spheres of the visible cores, and the boundaries of the classes across them."""
        x, w = self._nodes()
        a, b = np.maximum(x - self.boundary, 0.0), x + self.boundary
        v, v0 = np.sum(w * b**3) * 4.0 / 3.0 * math.pi, np.sum(w * a**3) * 4.0 / 3.0 * math.pi
        s, s0 = np.sum(w * b * b) * 4.0 * math.pi, np.sum(w * a * a) * 4.0 * math.pi
        return float(s0 / v + v0 * s / v**2)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        q = float(self.capacity(0.0))
        return {"volume_fraction": 1.0 - q, "cell_fraction": q,
                "specific_surface": self.specific_surface()}  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return 2.0 * self.leaf_model().expected_count(domain)

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> DeadLeaves:
        rng, seed_info = make_rng(seed)
        leaves = self.leaf_model().generate(domain, seed=rng)  # spheres of radii R + δ
        return dilated_boundaries(domain, leaves.centers, leaves.radii - self.boundary,
                                  self.boundary, model=self, seed=seed_info)  # fmt: skip


def dilated_boundaries(domain: Domain, centers, radii, boundary: float, **kwargs) -> DeadLeaves:
    """The boundaries of the classes of the dead leaves of the spheres ``B(centers, radii)``
    (the first on top) dilated by ``B(boundary)``: phase 1, the cells eroded phase 0. A point
    is in the cells when the first leaf meeting the ball ``B(x, δ)`` contains it: each leaf
    is laid as its core ``B(c, R - δ)`` (phase 0) on top of its ball ``B(c, R + δ)``
    (phase 1)."""
    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    n = len(radii)
    out = np.empty(2 * n)
    out[0::2] = np.maximum(radii - boundary, 0.0)
    out[1::2] = radii + boundary
    phases = np.tile(np.array([0, 1], dtype=np.uint8), n)
    return DeadLeaves(domain, np.repeat(centers, 2, axis=0), out, phases, **kwargs)
