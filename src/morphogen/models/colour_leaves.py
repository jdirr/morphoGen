"""Colour dead leaves whose intensities vary in time: the coverage of the leaves (the last
leaf seen from above) or the germination in a melt (the first leaf seen from below; Jeulin
2021, §11.4.1–11.4.3, p. 353–357).

Between ``t`` and ``t + dt`` the leaves of phase ``i`` fall at the intensity ``θ_i(t)``:
here ``θ_i(u) E[V_i] = c_i (a_i + 1) u^(a_i)`` over the times ``u`` in ``[0, 1]``, ``c_i``
the mean number of leaves of phase ``i`` over a point by the end of the fall (its
coverage) and ``a_i >= 0`` the growth of its rate (``a_i = 0`` constant). In the coverage
process (11.33) a point takes the phase of the last leaf over it, in the germination in a
melt (11.34) that of the first: a crystal grows in the liquid alone. A point that no leaf
covers stays liquid, the phase ``m`` after the ``m`` phases of the leaves.

The two constructions give the same tessellation when the intensities are constant
(reversing the time); otherwise the phases weigh the early (germination) or the late
(coverage) leaves. With ``Λ(u) = Σ_i c_i u^(a_i + 1)``, the fraction of the phase ``i`` is
(11.36) ``∫ λ_i(u) exp(-(Λ(1) - Λ(u))) du`` for the coverage and (11.37) ``∫ λ_i(u)
exp(-Λ(u)) du`` for the germination, ``λ_i = dΛ_i / du``; the covariances (11.40) and, for
the germination, by the same argument: the first event over ``{x, x + h}`` at ``u``, both
points covered by one leaf of phase ``i`` or one of them, the other first covered later by
a leaf of phase ``j``:

    C_ij(h) = ∫ (δ_ij λ_i r_i + λ_i (1 - r_i) G_j(u) + λ_j (1 - r_j) G_i(u)) Q(h, u) du,

``Q(h, u) = exp(-Σ_k c_k u^(a_k + 1) (2 - r_k(h)))`` neither point covered before ``u``,
``G_j(u) = ∫_u^1 λ_j(w) exp(-(Λ(w) - Λ(u))) dw`` and ``r_k`` the reduced covariogram of
the leaves of phase ``k``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen import theory
from morphogen.distributions import Distribution
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.deadleaves import DeadLeaves
from morphogen.seeding import SeedLike, make_rng

ORDERS = ("germination", "coverage")


@register
@dataclass(frozen=True)
class ColourDeadLeaves(Model):
    """Colour dead leaves of spheres whose intensities vary in time (Jeulin 2021, §11.4.1):
    the leaves of each phase fall at a rate growing as a power of the time, a point taking
    the phase of the first leaf over it (germination in a melt, (11.34)) or of the last
    (coverage, (11.33)), the points left uncovered liquid; fractions (11.36)-(11.37) and
    covariances of all the phases by quadrature."""

    name = "colour_dead_leaves"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "phase 1", 2: "liquid"}
    level_set_of_phase_1 = True
    count_label = "leaves"

    phase_radius: tuple[Distribution, ...] = param(
        (1.0, 0.6), doc="Radius of the spheres of each phase (numbers or distributions)",
        kind="distributions", unit="length",
    )  # fmt: skip
    coverages: tuple[float, ...] = param(
        (2.0, 2.0), doc="Mean number of leaves of each phase over a point by the end of the fall",
        kind="floats",
    )  # fmt: skip
    time_exponents: tuple[float, ...] = param(
        (0.0, 3.0), doc="Exponents a_i of the rates of the phases, θ_i(t) ∝ t^a_i over the "
        "fall (0: constant)", kind="floats",
    )  # fmt: skip
    order: str = param(
        "germination", doc="germination (the first leaf over a point: crystals growing in a "
        "melt) or coverage (the last leaf: dead leaves seen from above)", kind="str",
    )  # fmt: skip

    def _validate(self) -> None:
        m = len(self.phase_radius)
        if not 1 <= m <= 254:
            raise ValueError("phase_radius: one law of radii per phase (1 to 254 phases)")
        if len(self.coverages) != m or len(self.time_exponents) != m:
            raise ValueError("coverages, time_exponents: one value per phase of phase_radius")
        if any(c <= 0 for c in self.coverages):
            raise ValueError("coverages: positive")
        if any(a < 0 for a in self.time_exponents):
            raise ValueError("time_exponents: non-negative")
        if self.order not in ORDERS:
            raise ValueError(f"order: {' or '.join(ORDERS)}, got {self.order!r}")

    def active_phases(self) -> dict[int, str]:
        m = len(self.phase_radius)
        return {**{i: f"phase {i}" for i in range(m)}, m: "liquid"}

    # -- the closed forms ---------------------------------------------------------------

    def _time(self, n=4001):
        u = np.linspace(0.0, 1.0, n)
        c = np.asarray(self.coverages, dtype=float)[:, None]
        a = np.asarray(self.time_exponents, dtype=float)[:, None]
        cum = c * u ** (a + 1.0)  # Λ_i(u)
        rate = c * (a + 1.0) * u**a  # λ_i(u)
        return u, cum, rate

    def reduced_covariogram(self, h) -> np.ndarray:
        """``r_i(h) = K_i(h) / K_i(0)`` of the spheres of each phase (rows)."""
        h = np.abs(np.asarray(h, dtype=float))
        out = []
        for law in self.phase_radius:
            x, w = law.quadrature(128)
            x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
            k = np.sum(w * theory.sphere_covariogram(h[..., None], x), axis=-1)
            out.append(k / np.sum(w * 4.0 / 3.0 * math.pi * x**3))
        return np.array(out)

    def fractions(self) -> np.ndarray:
        """The fractions of the phases, the liquid last: (11.37) for the germination,
        (11.36) for the coverage."""
        u, cum, rate = self._time()
        total = cum.sum(axis=0)
        weight = np.exp(-total) if self.order == "germination" else np.exp(total - total[-1])
        p = np.trapezoid(rate * weight, u, axis=1)
        return np.append(p, math.exp(-total[-1]))

    def _cumulative(self, f, u, reverse=False):
        """``∫_0^u f`` (or ``∫_u^1 f``) on the grid by the trapezoidal rule."""
        if reverse:
            return self._cumulative(f[..., ::-1], u[::-1] * -1.0 + 1.0)[..., ::-1]
        steps = 0.5 * (f[..., 1:] + f[..., :-1]) * np.diff(u)
        return np.concatenate([np.zeros((*f.shape[:-1], 1)), np.cumsum(steps, axis=-1)], -1)

    def covariance(self, h, phase: int = 0, other: int | None = None) -> np.ndarray:
        """``C_ij(h) = P(x in phase i, x + h in phase j)`` (11.40) for the coverage, by the
        same argument for the germination; ``m`` the liquid."""
        i, j = phase, (phase if other is None else other)
        m = len(self.phase_radius)
        h = np.atleast_1d(np.asarray(h, dtype=float))
        u, cum, rate = self._time()
        total = cum.sum(axis=0)
        r = self.reduced_covariogram(h)  # (m, len(h))
        # the probability that a point alone ends in phase j, once free at u (germination:
        # its first leaf after u; coverage: its last leaf before u), the liquid as phase m
        if self.order == "germination":
            g = [self._cumulative(rate[k] * np.exp(-total), u, reverse=True) * np.exp(total)
                 for k in range(m)]  # fmt: skip
            g.append(np.exp(-(total[-1] - total)))
            pair = np.exp(-np.einsum("ku,kh->hu", cum, 2.0 - r))  # neither covered before u
            end = pair[:, -1]
        else:
            g = [self._cumulative(rate[k] * np.exp(total), u) * np.exp(-total)
                 for k in range(m)]  # fmt: skip
            g.append(np.exp(-total))
            left = cum[:, -1:] - cum  # Λ_k(1) - Λ_k(u)
            pair = np.exp(-np.einsum("ku,kh->hu", left, 2.0 - r))  # neither covered after u
            end = pair[:, 0]
        lam = [rate[k] for k in range(m)] + [np.zeros_like(u)]
        rr = [r[k][:, None] for k in range(m)] + [np.ones((len(h), 1))]
        f = lam[i] * (1.0 - rr[i]) * g[j] + lam[j] * (1.0 - rr[j]) * g[i]
        if i == j:
            f = f + lam[i] * rr[i]
        out = np.trapezoid(f * pair, u, axis=1)
        if i == j == m:
            out = out + end
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        p = self.fractions()
        out = {f"fraction_{i}": float(v) for i, v in enumerate(p[:-1])}
        out["liquid_fraction"] = float(p[-1])
        if len(p) == 3:
            out["volume_fraction"] = float(p[1])
        return out

    def expected_count(self, domain: Domain) -> float:
        return sum(c * domain.volume / (4.0 / 3.0 * math.pi * law.moment(3))
                   for c, law in zip(self.coverages, self.phase_radius, strict=True))  # fmt: skip

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> DeadLeaves:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        reach = max(law.upper() for law in self.phase_radius)
        window = domain if domain.periodic else domain.dilated(reach)
        centres, radii, phases, times = [], [], [], []
        for i, (law, c, a) in enumerate(
            zip(self.phase_radius, self.coverages, self.time_exponents, strict=True)
        ):
            n = int(rng.poisson(c * window.volume / (4.0 / 3.0 * math.pi * law.moment(3))))
            centres.append(window.lower + rng.random((n, 3)) * window.lengths)
            radii.append(law.sample(rng, n))
            phases.append(np.full(n, i, dtype=np.uint8))
            times.append(rng.random(n) ** (1.0 / (a + 1.0)))  # density (a + 1) t^a
        t = np.concatenate(times)
        order = np.argsort(t if self.order == "germination" else -t, kind="stable")
        return DeadLeaves(
            domain,
            np.concatenate(centres)[order],
            np.concatenate(radii)[order],
            np.concatenate(phases)[order],
            background=len(self.phase_radius),
            model=self,
            seed=seed_info,
        )
