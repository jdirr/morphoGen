"""Boolean aggregates of boxes: the Boolean model of aggregates of §14.2.5 whose grains
``A'`` and germ domain ``B'`` are rectangles with parallel edges in the plane (Jeulin 2021,
exercise 14.3.1, p. 529–530), or boxes in space (its extension, "with additional terms").

An aggregate is the union of the grains ``A'`` (edges ``a_i``) implanted on the Poisson
points (intensity ``θ``) of a box ``B'`` (edges ``b_i``); the aggregates are implanted on
the Poisson points of intensity ``θ_a``. The measure of an aggregate dilated by a box ``K``
(edges ``c_i``) is (14.33), ``E μ(A ⊕ Ǩ) = ∫ (1 - exp(-θ μ(B' ∩ (A' ⊕ Ǩ)ˇ_x))) dx``, whose
integrand is a product of the trapezoidal profiles of the overlaps along each axis (14.72):
with ``A_i = a_i + c_i``, ``m_i = min(A_i, b_i)`` and ``λ = θ Π m_i``::

    E μ(A ⊕ Ǩ) = Π (A_i + b_i) - Σ_S Π_{i in S} 2 m_i Π_{i not in S} |A_i - b_i| S_|S|(λ),

over the subsets ``S`` of the axes (the ramps of the profiles), ``S_k(λ) = ∫_[0,1]^k
exp(-λ u_1 … u_k) du = Σ_n (-λ)^n / (n! (n + 1)^k)``: ``S_0 = e^-λ``, ``S_1 = (1 - e^-λ) /
λ``, ``S_2 = Ein(λ) / λ``. In the plane it is (14.73), and (14.74) for ``A' = B'``.
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import integrate, special

from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.polyhedra import PolyhedronUnion
from morphogen.seeding import SeedLike, make_rng


def _ein(x: float) -> float:
    """``Ein(x) = ∫_0^x (1 - e^-t) / t dt = Σ_n≥1 (-1)^(n+1) x^n / (n n!)``."""
    if x < 1.0:
        n = np.arange(1, 30)
        return float(np.sum((-1.0) ** (n + 1) * x**n / (n * special.factorial(n))))
    return float(special.exp1(x) + math.log(x) + np.euler_gamma)


def ramp_integral(k: int, lam: float) -> float:
    """``S_k(λ) = ∫_[0,1]^k exp(-λ u_1 … u_k) du`` (``k <= 3``)."""
    if lam <= 0.0:
        return 1.0
    if k == 0:
        return math.exp(-lam)
    if k == 1:
        return -math.expm1(-lam) / lam
    if k == 2:
        return _ein(lam) / lam
    if k == 3:
        return integrate.quad(lambda u: ramp_integral(2, lam * u), 0.0, 1.0, limit=200)[0]
    raise ValueError("at most three axes")


def _overlap(t, a, b):
    """Length of ``[-b/2, b/2] ∩ [t - a/2, t + a/2]`` (the profiles of (14.72))."""
    return np.clip(0.5 * (a + b) - np.abs(t), 0.0, min(a, b))


@register
@dataclass(frozen=True)
class BoxAggregates(Model):
    """Boolean model of aggregates of boxes (Jeulin 2021, exercise 14.3.1): each aggregate
    the union of boxes ``A'`` (``edges``) implanted on the Poisson germs (``grain_intensity``)
    of a box ``B'`` (``germ_edges``), the edges parallel; rectangles extruded along z in the
    plane (``dimension`` 2, the exercise) or boxes in space. The capacities of boxes
    (14.73)-(14.74) and the covariance in closed form."""

    name = "box_aggregates"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "aggregates"}
    count_label = "boxes"

    edges: tuple[float, ...] = param(
        (0.8, 0.4, 0.4), doc="Edges a_x, a_y, a_z of the grains A'", kind="floats", unit="length"
    )
    germ_edges: tuple[float, ...] = param(
        (0.6, 0.3, 0.3), doc="Edges b_x, b_y, b_z of the box B' of the germs of an aggregate",
        kind="floats", unit="length",
    )  # fmt: skip
    grain_intensity: float = param(
        10.0, doc="Germs of the grains per unit measure (area in the plane) of B'",
        unit="1/length^d",
    )  # fmt: skip
    dimension: int = param(
        2, doc="2: rectangles in the x-y plane extruded along z (exercise 14.3.1); 3: boxes",
        kind="int",
    )  # fmt: skip
    volume_fraction: float | None = param(0.3, doc="Fraction of the union", kind="fraction")
    intensity: float | None = param(
        None, doc="Aggregates per unit measure (area in the plane)", unit="1/length^d"
    )

    def _validate(self) -> None:
        if self.dimension not in (2, 3):
            raise ValueError("dimension: 2 or 3")
        d = self.dimension
        for label, v in (("edges", self.edges), ("germ_edges", self.germ_edges)):
            if len(v) < d or any(x <= 0 for x in v[:d]):
                raise ValueError(f"{label}: {d} positive edges")
        if self.grain_intensity <= 0:
            raise ValueError("grain_intensity: positive")
        if (self.volume_fraction is None) == (self.intensity is None):
            raise ValueError("give the volume fraction or the intensity of the aggregates")
        if self.volume_fraction is not None and not 0 < self.volume_fraction < 1:
            raise ValueError("volume_fraction: between 0 and 1")
        if self.intensity is not None and self.intensity <= 0:
            raise ValueError("intensity: positive")

    def _edges(self):
        d = self.dimension
        return np.asarray(self.edges[:d], float), np.asarray(self.germ_edges[:d], float)

    # -- the closed forms ---------------------------------------------------------------

    def dilated_measure(self, box=None) -> float:
        """``E μ(A ⊕ Ǩ)`` for the box ``K`` of edges ``box`` (none: the aggregate),
        (14.73) in the plane and its extension to space."""
        a, b = self._edges()
        c = np.zeros_like(a) if box is None else np.asarray(box, dtype=float)[: len(a)]
        big = a + c
        m = np.minimum(big, b)
        lam = self.grain_intensity * float(np.prod(m))
        total = float(np.prod(big + b))
        for k in range(len(a) + 1):
            for ramps in itertools.combinations(range(len(a)), k):
                factor = np.prod([2.0 * m[i] if i in ramps else abs(big[i] - b[i])
                                  for i in range(len(a))])  # fmt: skip
                total -= float(factor) * ramp_integral(k, lam)
        return total

    @property
    def theta(self) -> float:
        """The intensity of the aggregates."""
        if self.intensity is not None:
            return float(self.intensity)
        return -math.log1p(-self.volume_fraction) / self.dilated_measure()

    def capacity(self, box) -> float:
        """``T(K) = 1 - exp(-θ_a E μ(A ⊕ Ǩ))``: the box ``K`` (edges ``box``) hits the union
        (14.31)."""
        return 1.0 - math.exp(-self.theta * self.dilated_measure(box))

    def covariance(self, h, axis: int = 0, n: int = 200) -> np.ndarray:
        """``C(h) = 1 - 2 q + q² exp(θ_a E μ(A ∩ A_h))`` along an axis, the covariogram of
        an aggregate ``∫ P(x in A, x + h in A) dx`` by quadrature on ``n`` points an axis
        (the profiles of the two grains and of their intersection along each axis)."""
        a, b = self._edges()
        theta, t = self.theta, self.grain_intensity
        q = math.exp(-theta * self.dilated_measure())
        out = []
        for hv in np.atleast_1d(np.asarray(h, dtype=float)):
            shift = np.zeros(len(a))
            shift[axis] = abs(hv)
            first, second, both, step = [], [], [], 1.0
            for i in range(len(a)):
                lo, hi = -0.5 * (a[i] + b[i]) - shift[i], 0.5 * (a[i] + b[i])
                x = lo + (np.arange(n) + 0.5) * (hi - lo) / n
                first.append(_overlap(x, a[i], b[i]))
                second.append(_overlap(x + shift[i], a[i], b[i]))
                # B' ∩ A'_x ∩ A'_(x+h) along the axis
                top = np.minimum(x + 0.5 * a[i], 0.5 * b[i])
                bottom = np.maximum(x + shift[i] - 0.5 * a[i], -0.5 * b[i])
                both.append(np.clip(top - bottom, 0.0, None))
                step *= (hi - lo) / n
            u0, u1, v = (functools.reduce(np.multiply.outer, f) for f in (first, second, both))
            p = 1.0 - np.exp(-t * u0) - np.exp(-t * u1) + np.exp(-t * (u0 + u1 - v))
            out.append(float(np.sum(p)) * step)
        return 1.0 - 2.0 * q + q * q * np.exp(theta * np.array(out))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        m = self.dilated_measure()
        _, b = self._edges()
        return {"intensity": self.theta, "volume_fraction": 1.0 - math.exp(-self.theta * m),
                "mean_aggregate_measure": m,
                "grains_per_aggregate": self.grain_intensity * float(np.prod(b))}  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        _, b = self._edges()
        measure = domain.volume if self.dimension == 3 else domain.lengths[0] * domain.lengths[1]
        return self.theta * measure * self.grain_intensity * float(np.prod(b))

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> PolyhedronUnion:
        rng, seed_info = make_rng(seed)
        d = self.dimension
        a, b = self._edges()
        reach = float(np.max(0.5 * (a + b)))
        window = domain if domain.periodic else domain.dilated(reach)
        lengths = window.lengths[:d]
        n = int(rng.poisson(self.theta * float(np.prod(lengths))))
        centres = window.lower[:d] + rng.random((n, d)) * lengths
        counts = rng.poisson(self.grain_intensity * float(np.prod(b)), size=n)
        germs = np.repeat(centres, counts, axis=0)
        germs += (rng.random((len(germs), d)) - 0.5) * b
        half = np.empty((len(germs), 3))
        half[:, :d] = 0.5 * a
        boxes = np.empty((len(germs), 3))
        boxes[:, :d] = germs
        if d == 2:  # prisms through the thickness, as stacks of overlapping boxes (bounded)
            lz, reach_z = float(domain.lengths[2]), float(np.max(a))
            k = max(1, math.ceil(lz / reach_z))
            levels = domain.lower[2] + (np.arange(k) + 0.5) * lz / k
            boxes = np.repeat(boxes, k, axis=0)
            half = np.repeat(half, k, axis=0)
            boxes[:, 2] = np.tile(levels, len(germs))
            half[:, 2] = 0.5 * lz / k + 0.5 * reach_z  # overlapping: the field is the planar one
        if domain.periodic:
            boxes = domain.lower + np.mod(boxes - domain.lower, domain.lengths)
        k = len(boxes)
        eye = np.repeat(np.eye(3), 2, axis=0) * np.tile([1.0, -1.0], 3)[:, None]
        normals = np.tile(eye, (k, 1))
        offsets = np.repeat(boxes, 2, axis=1) * np.tile([1.0, -1.0], 3) + np.repeat(half, 2, axis=1)
        return PolyhedronUnion(domain, normals, offsets.reshape(-1), np.full(k, 6), boxes,
                               np.linalg.norm(half, axis=1), model=self,
                               seed=seed_info)  # fmt: skip
