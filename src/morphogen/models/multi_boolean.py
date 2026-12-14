"""Multi-component Boolean models (Jeulin 2021, §6.14): Poisson germs carrying several grains
at once, one per component.

Every point of a Poisson process of intensity ``θ`` carries a multiple grain ``A' = (A'_1,
..., A'_m)``, here concentric balls of independent radii ``R_i`` (one law per component);
the component ``A_i`` is the Boolean model of the grains ``A'_i``. Germs of single grains,
of intensity ``θ_i``, carry the grain of one component only. The components are not
independent: the multivariate Choquet capacity (6.59) is that of one Boolean model,

``P(K_1 ⊂ A_1^c, ..., K_m ⊂ A_m^c) = exp(-θ E μ(∪_i A'_i ⊕ Ǩ_i) - Σ_i θ_i E μ(A'_i ⊕ Ǩ_i))``,

so that the cross covariances of the complements (6.61) are

``Q_ij(h) = P(x ∉ A_i, x + h ∉ A_j) = q_i q_j exp(θ E μ(A'_i ∩ (A'_j - h)))``, ``i ≠ j``,

``q_i = exp(-(θ + θ_i) E μ(A'_i))``: the lens of two balls of radii ``R_i`` and ``R_j`` at
the distance ``|h|``, averaged over both laws. The components are independent if and only
if every grain is single (``θ = 0``, Proposition 6.7). Each component, and every union of
components, is a Boolean model (6.62, Proposition 6.8): ``A_i ∪ A_j`` that of the balls of
radius ``max(R_i, R_j)`` of the multiple grains and of the single grains of both.

**Phases.** The phase ``i`` (``1..m``) is the component ``i`` out of the components before
it, the phase ``0`` the complement of their union (a multiphase medium, the construction of
§4.5.1 on dependent components): the fraction of phase ``i`` is ``P(x ∉ A_1 ∪ ... ∪
A_(i-1)) - P(x ∉ A_1 ∪ ... ∪ A_i)``, with ``P(x ∉ A_1 ∪ ... ∪ A_k) = exp(-θ E V(max_(j <= k)
R_j) - Σ_(j <= k) θ_j E V(R_j))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive, exactly_one
from morphogen.distributions import Distribution
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.combination import Combined
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from morphogen.seeding import SeedLike, make_rng


def lens_volume(a, b, d) -> np.ndarray:
    """``|B_a ∩ (B_b + d)|``: the volume shared by balls of radii ``a`` and ``b`` whose
    centres are ``d`` apart."""
    a, b, d = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (a, b, d)))
    out = np.zeros(a.shape)
    small = np.minimum(a, b)
    inside = d <= np.abs(a - b)
    out[inside] = 4.0 / 3.0 * math.pi * small[inside] ** 3
    part = (~inside) & (d < a + b)
    dd = np.maximum(d[part], 1e-300)
    s = a[part] + b[part] - d[part]
    out[part] = (math.pi * s * s * (dd * dd + 2.0 * dd * (a[part] + b[part])
                 - 3.0 * (a[part] - b[part]) ** 2) / (12.0 * dd))  # fmt: skip
    return out


def _ball(r) -> np.ndarray:
    return 4.0 / 3.0 * math.pi * np.asarray(r, dtype=float) ** 3


@register
@dataclass(frozen=True)
class MultiBoolean(Model):
    """Boolean model of several components (Jeulin 2021, §6.14): Poisson germs each carrying
    concentric balls, one per component, of independent radii; germs of single grains of a
    component. Phase ``i`` is the component ``i`` out of those before it, phase 0 the
    complement of their union. Give the intensity of the multiple grains or the volume
    fraction of the union; the closed forms are those of the module."""

    name = "multi_boolean"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "component 1", 2: "component 2"}
    has_level_set: ClassVar[bool] = False
    count_label = "germs"

    radii: tuple[Distribution, ...] = param(
        (1.0, 0.6),
        doc="Radius of the ball of each component (numbers or distributions)",
        kind="distributions",
        unit="length",
    )
    intensity: float | None = param(
        None, doc="Germs of the multiple grains per unit volume", unit="1/length^3"
    )
    volume_fraction: float | None = param(
        None, doc="Volume fraction of the union of the components (sets the intensity)",
        kind="fraction",
    )  # fmt: skip
    single_intensities: tuple[float, ...] | None = param(
        None,
        doc="Germs of single grains of each component per unit volume (0 by default)",
        kind="floats",
        unit="1/length^3",
    )

    def _validate(self) -> None:
        if not 1 <= len(self.radii) <= 254:
            raise ValueError("radii: one law per component, from 1 to 254 components")
        exactly_one("intensity", self.intensity, "volume_fraction", self.volume_fraction)
        if self.intensity is not None:
            check_positive(self.intensity, "intensity", allow_zero=True)
        else:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.single_intensities is not None:
            if len(self.single_intensities) != len(self.radii):
                raise ValueError("single_intensities: one per component")
            for x in self.single_intensities:
                check_positive(x, "single_intensities", allow_zero=True)
        if self.volume_fraction is not None:
            singles = sum(t * self._mean_volume(i) for i, t in enumerate(self.singles()))
            if singles >= -math.log1p(-self.volume_fraction):
                raise ValueError("volume_fraction: the single grains alone cover more")

    @property
    def m(self) -> int:
        return len(self.radii)

    def singles(self) -> tuple[float, ...]:
        return tuple(self.single_intensities or (0.0,) * self.m)

    def active_phases(self) -> dict[int, str]:
        return {0: "matrix", **{i + 1: f"component {i + 1}" for i in range(self.m)}}

    # -- the closed forms -------------------------------------------------------------

    def _mean_volume(self, i: int) -> float:
        return 4.0 / 3.0 * math.pi * self.radii[i].moment(3)

    def _max_volume(self, components) -> float:
        """``E V(B_(max R_j))`` over the components ``j`` (independent radii)."""
        components = list(components)
        if len(components) == 1:
            return self._mean_volume(components[0])
        top = max(float(self.radii[j].upper()) for j in components)
        x, w = np.polynomial.legendre.leggauss(256)
        r = 0.5 * top * (x + 1.0)
        below = np.ones_like(r)
        for j in components:
            below = below * np.clip(self.radii[j].cdf(r), 0.0, 1.0)
        # E max^3 = ∫ 3 r² P(max > r) dr
        return 4.0 / 3.0 * math.pi * float(0.5 * top * np.sum(w * 3.0 * r * r * (1.0 - below)))

    @property
    def theta(self) -> float:
        """The intensity of the germs of the multiple grains."""
        if self.intensity is not None:
            return float(self.intensity)
        singles = sum(t * self._mean_volume(i) for i, t in enumerate(self.singles()))
        return (-math.log1p(-self.volume_fraction) - singles) / self._max_volume(range(self.m))

    def missed(self, components) -> float:
        """``P(x ∉ A_j for the components j)``."""
        components = list(components)
        theta, singles = self.theta, self.singles()
        return math.exp(-theta * self._max_volume(components)
                        - sum(singles[j] * self._mean_volume(j) for j in components))  # fmt: skip

    def component_fraction(self, i: int) -> float:
        """The volume fraction of the component ``i`` (from 0), a Boolean model of
        intensity ``θ + θ_i``."""
        return 1.0 - self.missed([i])

    def phase_fractions(self) -> list[float]:
        """The fractions of the phases 0 (the complement of the union), 1, ..., m."""
        out = [self.missed(range(self.m))]
        previous = 1.0
        for k in range(self.m):
            now = self.missed(range(k + 1))
            out.append(previous - now)
            previous = now
        return out

    def _lens(self, i: int, j: int, h) -> np.ndarray:
        """``E |B_(R_i) ∩ (B_(R_j) + h)|``: one ball for ``i = j``, independent radii
        otherwise."""
        h = np.asarray(h, dtype=float)
        a, wa = self.radii[i].quadrature(48)
        if i == j:
            return np.sum(wa * lens_volume(a, a, h[..., None]), axis=-1)
        b, wb = self.radii[j].quadrature(48)
        lens = lens_volume(a[:, None], b[None, :], h[..., None, None])
        return np.einsum("...ab,a,b->...", lens, wa, wb)

    def complement_covariance(self, i: int, j: int, h) -> np.ndarray:
        """``Q_ij(h) = P(x ∉ A_i, x + h ∉ A_j)`` (6.61): ``q_i q_j exp(θ E μ(A'_i ∩ (A'_j
        - h)))``, and for one component ``q_i² exp((θ + θ_i) K_i(h))``."""
        theta, singles = self.theta, self.singles()
        rate = theta + singles[i] if i == j else theta
        q_i, q_j = self.missed([i]), self.missed([j])
        return q_i * q_j * np.exp(rate * self._lens(i, j, h))

    def cross_covariance(self, i: int, j: int, h) -> np.ndarray:
        """``C_ij(h) = P(x ∈ A_i, x + h ∈ A_j) = 1 - q_i - q_j + Q_ij(h)``."""
        q_i, q_j = self.missed([i]), self.missed([j])
        return 1.0 - q_i - q_j + self.complement_covariance(i, j, h)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        theta, singles = self.theta, self.singles()
        out = {"intensity": theta, "volume_fraction": 1.0 - self.missed(range(self.m))}
        for i in range(self.m):
            q = self.missed([i])
            surface = 4.0 * math.pi * self.radii[i].moment(2)
            out[f"component_{i + 1}_fraction"] = 1.0 - q
            out[f"component_{i + 1}_specific_surface"] = (theta + singles[i]) * q * surface
        for k, p in enumerate(self.phase_fractions()):
            out[f"phase_{k}_fraction"] = p
        return out

    def expected_count(self, domain: Domain) -> float:
        """The mean number of germs (multiple and single) in the domain."""
        return (self.theta + sum(self.singles())) * domain.volume

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> Combined:
        rng, seed_info = make_rng(seed)
        extent = max(float(r.upper()) for r in self.radii)
        if domain.periodic:
            if 2.0 * extent >= min(domain.size):
                raise ValueError(f"{self.name}: balls (radius {extent:g}) must be smaller than "
                                 f"half the periodic box (edge {min(domain.size):g})")  # fmt: skip
            window = domain
        else:
            window = domain.dilated(extent)
        n = int(rng.poisson(self.theta * window.volume))
        germs = window.lower + rng.random((n, 3)) * window.lengths
        parts = []
        for law, single in zip(self.radii, self.singles(), strict=True):
            k = int(rng.poisson(single * window.volume))
            centres = np.vstack([germs, window.lower + rng.random((k, 3)) * window.lengths])
            radii = law.sample(rng, n + k)
            balls = Spheres(centres, radii)
            if not domain.periodic:
                balls = balls.subset(domain.distance_to_box(centres) <= radii)
            parts.append(PrimitiveUnion(domain, spheres=balls))
        empty = PrimitiveUnion(domain)
        # later parts cover earlier ones: the first component last, over the others
        order = list(range(self.m - 1, -1, -1))
        return Combined(domain, "inclusions", [empty, *(parts[i] for i in order)],
                        [i + 1 for i in order], model=self, seed=seed_info)  # fmt: skip
