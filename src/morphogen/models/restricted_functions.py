"""Random functions of a stationary random function restricted to random balls (Jeulin 2021,
§14.2.7).

Each primary function is an independent realization of a stationary random function ``Y``
restricted to a ball of random radius about a Poisson germ: ``Z'_k(x) = m + a Y_k(x)`` on the
ball, nothing outside. ``Y`` is a random-phase field of ``M`` cosines, ``Y(x) = sqrt(2 / M)
Σ_j cos(κ_j · x + φ_j)``, its wave vectors normal of variance ``1 / l^2`` (the covariance
``exp(-h^2 / 2 l^2)`` on average over them) and its phases uniform: at a point its law is
that of the sum of ``M`` independent arcsine variables, of unit variance, Gaussian as ``M``
grows. The models combine the restricted functions:

* ``sup``: the Boolean random function of the restricted functions over the floor ``m - a
  sqrt(2 M)`` (below all their values). The functions above ``z`` at a point are Poisson, of
  mean ``c T(z)``, ``T(z) = P(Y > (z - m) / a)`` and ``c`` the coverage of the balls (the
  restriction independent of the field), so that ``P(Z <= z) = exp(-c T(z))``; two points
  ``h`` apart: ``P(Z(x) <= z_1, Z(x + h) <= z_2) = exp(-θ [E m(B) (T(z_1) + T(z_2)) - E K(h)
  P_2(h)])``, ``K`` the geometric covariogram of the balls and ``P_2`` the bivariate law
  ``P(Y(0) > ., Y(h) > .)`` of one field;
* ``first``: the dead leaves of the restricted functions, complete coverage: ``Z`` has the
  law of ``m + a Y``; two points ``h`` apart see the same function with the probability ``s(h)
  = r / (2 - r)`` of the dead leaves, so that ``P(Z(x) > z_1, Z(x + h) > z_2) = s(h) P_2 + (1 -
  s(h)) T(z_1) T(z_2)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np

from morphogen._jit import njit
from morphogen._utils import check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.random_functions import (
    BooleanFunction,
    DeadLeavesFunction,
    RandomFunction,
    _ball_lens,
    _check_intensity,
    _quadrature,
    _settle,
)
from morphogen.seeding import SeedLike, make_rng

_SAMPLES = 1_000_000
_CHUNK = 20_000
_MAX_MODES = 64


@njit(cache=True)
def _restricted(first, centers, radii, waves, phases, mean, amplitude, shifts, lower, spacing,
                shape, period, periodic, z, label):  # fmt: skip
    """The restricted fields at the centres of the voxels of a grid: their supremum (``first``
    False) or the first over each voxel (``first`` True, in the order of the list; ``label``
    -1: none yet). Function ``s``: ``mean + amplitude sqrt(2 / M) Σ_q cos(κ_sq · d + φ_sq)`` on
    its ball, ``d`` the offset from its centre (from its nearest periodic image)."""
    m = waves.shape[1]
    norm = math.sqrt(2.0 / m)
    for s in range(len(radii)):
        r = radii[s]
        for t in range(shifts.shape[0]):
            c0 = centers[s, 0] + shifts[t, 0]
            c1 = centers[s, 1] + shifts[t, 1]
            c2 = centers[s, 2] + shifts[t, 2]
            i_lo = max(math.ceil((c0 - r - lower[0]) / spacing[0] - 0.5), 0)
            i_hi = min(math.floor((c0 + r - lower[0]) / spacing[0] - 0.5), shape[0] - 1)
            j_lo = max(math.ceil((c1 - r - lower[1]) / spacing[1] - 0.5), 0)
            j_hi = min(math.floor((c1 + r - lower[1]) / spacing[1] - 0.5), shape[1] - 1)
            k_lo = max(math.ceil((c2 - r - lower[2]) / spacing[2] - 0.5), 0)
            k_hi = min(math.floor((c2 + r - lower[2]) / spacing[2] - 0.5), shape[2] - 1)
            for i in range(i_lo, i_hi + 1):
                dx = lower[0] + (i + 0.5) * spacing[0] - c0
                if periodic and abs(dx) > 0.5 * period[0]:
                    continue
                for j in range(j_lo, j_hi + 1):
                    dy = lower[1] + (j + 0.5) * spacing[1] - c1
                    if periodic and abs(dy) > 0.5 * period[1]:
                        continue
                    for k in range(k_lo, k_hi + 1):
                        dz = lower[2] + (k + 0.5) * spacing[2] - c2
                        if periodic and abs(dz) > 0.5 * period[2]:
                            continue
                        if dx * dx + dy * dy + dz * dz > r * r:
                            continue
                        if first and label[i, j, k] >= 0:
                            continue
                        v = 0.0
                        for q in range(m):
                            v += math.cos(waves[s, q, 0] * dx + waves[s, q, 1] * dy
                                          + waves[s, q, 2] * dz + phases[s, q])  # fmt: skip
                        v = mean + amplitude * norm * v
                        if first or v > z[i, j, k]:
                            z[i, j, k] = v
                            label[i, j, k] = s


def _shifts(domain: Domain) -> np.ndarray:
    """The periodic images to visit: the 27 shifts of the box by its edges, or none."""
    if not domain.periodic:
        return np.zeros((1, 3))
    a = np.array([-1.0, 0.0, 1.0])
    g = np.stack(np.meshgrid(a, a, a, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.ascontiguousarray(g * np.asarray(domain.lengths, dtype=float))


@register_kind
class RestrictedRandomFunction(RandomFunction):
    """Random-phase fields restricted to balls, in their order: their supremum over a floor or
    the first over each point (``combination``); the phases by thresholds."""

    kind = "restricted_function"

    def __init__(self, domain: Domain, centers, radii, waves, phases, *, modes: int,
                 mean: float, amplitude: float, combination: str, thresholds, floor: float,
                 scale: float = 1.0, **kwargs) -> None:  # fmt: skip
        n = len(np.asarray(radii, dtype=float).reshape(-1))
        super().__init__(domain, centers, None, radii, np.ones(n), None, germs="points",
                         primary="cylinder", exponent=1.0, combination=combination,
                         thresholds=thresholds, floor=floor, scale=scale, **kwargs)  # fmt: skip
        self.modes = int(modes)
        self.waves = np.ascontiguousarray(waves, dtype=float).reshape(n, self.modes, 3)
        self.phases = np.ascontiguousarray(phases, dtype=float).reshape(n, self.modes)
        self.mean = float(mean)
        self.amplitude = float(amplitude)

    def _evaluate(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        z = np.full(grid.shape, self.floor)
        label = np.full(grid.shape, -1, dtype=np.int64)
        _restricted(self.combination == "first", self.centers, self.radii, self.waves,
                    self.phases, self.mean, self.amplitude, _shifts(self.domain),
                    np.asarray(grid.domain.lower, dtype=float),
                    np.asarray(grid.spacing, dtype=float), np.asarray(grid.shape, np.int64),
                    np.asarray(self.domain.lengths, dtype=float), self.domain.periodic, z,
                    label)  # fmt: skip
        return z, label

    def values_at(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        z = np.full(len(pts), self.floor)
        done = np.zeros(len(pts), dtype=bool)
        norm = math.sqrt(2.0 / self.modes)
        lengths = np.asarray(self.domain.lengths, dtype=float)
        for s in range(self.n_functions):
            d = pts - self.centers[s]
            if self.domain.periodic:
                d -= lengths * np.round(d / lengths)
            inside = np.einsum("ij,ij->i", d, d) <= self.radii[s] ** 2
            if self.combination == "first":
                inside &= ~done
            if not np.any(inside):
                continue
            v = self.mean + self.amplitude * norm * np.sum(
                np.cos(d[inside] @ self.waves[s].T + self.phases[s]), axis=1
            )
            if self.combination == "first":
                z[inside], done[inside] = v, True
            else:
                z[inside] = np.maximum(z[inside], v)
        return z

    def _geometry(self) -> dict:
        return {
            "centers": self.centers.tolist(),
            "radii": self.radii.tolist(),
            "waves": self.waves.tolist(),
            "phases": self.phases.tolist(),
            "modes": self.modes,
            "mean": self.mean,
            "amplitude": self.amplitude,
            "combination": self.combination,
            "thresholds": self.thresholds.tolist(),
            "floor": self.floor,
            "scale": self.scale,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["centers"], g["radii"], g["waves"], g["phases"], modes=g["modes"],
                   mean=g["mean"], amplitude=g["amplitude"], combination=g["combination"],
                   thresholds=g["thresholds"], floor=g["floor"], scale=g["scale"],
                   **kwargs)  # fmt: skip


@lru_cache(maxsize=8)
def _field_law(modes: int) -> np.ndarray:
    """``10^6`` values of ``Y = sqrt(2 / M) Σ cos φ_j`` at a point (sorted)."""
    rng = np.random.default_rng(1427)
    out = np.empty(_SAMPLES)
    for i in range(0, _SAMPLES, _CHUNK):
        phases = rng.uniform(0.0, 2.0 * math.pi, (min(_CHUNK, _SAMPLES - i), modes))
        out[i : i + len(phases)] = np.cos(phases).sum(axis=1)
    return np.sort(math.sqrt(2.0 / modes) * out)


@register
@dataclass(frozen=True)
class RestrictedFunction(Model):
    """Random functions of a stationary random function restricted to random balls (Jeulin
    2021, §14.2.7): each primary function an independent random-phase field of ``modes``
    cosines (unit variance, covariance ``exp(-h^2 / 2 l^2)`` on average) on a ball about a
    Poisson germ; their supremum over a floor (Boolean) or the first over each point (dead
    leaves, complete coverage). Its phases: above a threshold of the function."""

    name = "restricted_function"
    family = "Random functions and reconstructions"
    count_label = "primary functions"
    phases: ClassVar[dict[int, str]] = {0: "below the threshold", 1: "above the threshold"}

    radius: Distribution = param(doc="Radius of the balls", kind="distribution", unit="length")
    combination: str = param("sup", doc="sup (Boolean) or first (dead leaves)", kind="str")
    correlation_length: float = param(1.0, doc="Correlation length l of the fields",
                                      unit="length")  # fmt: skip
    modes: int = param(8, doc="Number M of cosines of each field (1 to 64)", kind="int")
    mean: float = param(0.0, doc="Mean m of the fields")
    amplitude: float = param(1.0, doc="Standard deviation a of the fields")
    intensity: float | None = param(None, doc="Germs per unit volume (sup)", unit="1/volume")
    coverage: float | None = param(None, doc="Mean number of balls over a point (sup)")
    thresholds: tuple[float, ...] | None = param(None, doc="Threshold of the phase 1",
                                                 kind="floats")  # fmt: skip
    volume_fraction: float | None = param(None, doc="Fraction above the threshold (sets it)",
                                          kind="fraction")  # fmt: skip

    def _validate(self) -> None:
        if self.combination not in ("sup", "first"):
            raise ValueError(f"combination: sup or first, got {self.combination!r}")
        check_positive(self.correlation_length, "correlation_length")
        check_positive(self.amplitude, "amplitude")
        if not 1 <= int(self.modes) <= _MAX_MODES:
            raise ValueError(f"modes: 1 to {_MAX_MODES}")
        if self.combination == "sup":
            _check_intensity(self.intensity, self.coverage)
        elif self.intensity is not None or self.coverage is not None:
            raise ValueError("combination first: complete coverage, no intensity or coverage")
        if (self.thresholds is None) == (self.volume_fraction is None):
            raise ValueError("give one of thresholds or volume_fraction")
        if self.thresholds is not None and len(self.thresholds) != 1:
            raise ValueError("thresholds: one threshold")
        if self.volume_fraction is not None:
            if not 0.0 < self.volume_fraction < 1.0:
                raise ValueError("volume_fraction: between 0 and 1")
            if self.combination == "sup" and self.volume_fraction >= 1.0 - math.exp(
                -self.mean_coverage
            ):
                raise ValueError("volume_fraction: above the fraction covered by the balls")

    def _scalar(self) -> BooleanFunction | DeadLeavesFunction:
        common = dict(radius=self.radius, primary="cylinder", volume_fraction=0.5)
        if self.combination == "first":
            return DeadLeavesFunction(**common)
        return BooleanFunction(intensity=self.intensity, coverage=self.coverage, **common)

    @property
    def floor(self) -> float:
        """Below every value of the fields: ``m - a sqrt(2 M)``."""
        return self.mean - self.amplitude * math.sqrt(2.0 * int(self.modes))

    @property
    def mean_coverage(self) -> float:
        """Mean number of balls over a point (sup)."""
        return self._scalar().mean_coverage

    def field_tail(self, y) -> np.ndarray:
        """``P(Y > y)`` of the unit field at a point (the sum of ``M`` arcsine variables)."""
        s = _field_law(int(self.modes))
        return 1.0 - np.searchsorted(s, np.asarray(y, dtype=float), side="right") / len(s)

    def _reduced(self, z) -> np.ndarray:
        return (np.asarray(z, dtype=float) - self.mean) / self.amplitude

    def distribution(self, z) -> np.ndarray:
        """``P(Z <= z)``: ``exp(-c T(z))`` (sup, 0 below the floor), ``1 - T(z)`` (first)."""
        z = np.asarray(z, dtype=float)
        tail = self.field_tail(self._reduced(z))
        if self.combination == "first":
            return 1.0 - tail
        return np.where(z < self.floor, 0.0, np.exp(-self.mean_coverage * tail))

    def field_thresholds(self) -> np.ndarray:
        if self.thresholds is not None:
            return np.asarray(self.thresholds, dtype=float)
        s = _field_law(int(self.modes))
        p = self.volume_fraction  # P(Y > y) = p
        if self.combination == "sup":  # exp(-c P(Y > y)) = 1 - f
            p = -math.log(1.0 - self.volume_fraction) / self.mean_coverage
        y = float(s[round((1.0 - p) * (len(s) - 1))])
        return np.array([self.mean + self.amplitude * y])

    def same_function_probability(self, h) -> np.ndarray:
        """Two points ``h`` apart on the same visible function (first: dead leaves)."""
        return self._scalar().same_function_probability(h)

    def field_bivariate(self, h: float, y1: float, y2: float, samples: int = 400_000) -> float:
        """``P(Y(x) > y_1, Y(x + h) > y_2)`` of one field (from ``samples`` fields: wave numbers
        along ``h`` normal of variance ``1 / l^2``, uniform phases)."""
        rng = np.random.default_rng(2021)
        m, norm, hits = int(self.modes), math.sqrt(2.0 / int(self.modes)), 0
        for i in range(0, samples, _CHUNK):
            k = min(_CHUNK, samples - i)
            kh = rng.normal(0.0, float(h) / self.correlation_length, (k, m))
            phi = rng.uniform(0.0, 2.0 * math.pi, (k, m))
            y0 = norm * np.cos(phi).sum(axis=1)
            y1h = norm * np.cos(kh + phi).sum(axis=1)
            hits += int(np.count_nonzero((y0 > y1) & (y1h > y2)))
        return hits / samples

    def bivariate(self, h: float, z1: float, z2: float) -> float:
        """``P(Z(x) > z_1, Z(x + h) > z_2)`` (module notes)."""
        a1, a2 = float(self._reduced(z1)), float(self._reduced(z2))
        t1, t2 = float(self.field_tail(a1)), float(self.field_tail(a2))
        p2 = self.field_bivariate(h, a1, a2)
        if self.combination == "first":
            s = float(self.same_function_probability(float(h)))
            return s * p2 + (1.0 - s) * t1 * t2
        base = self._scalar()
        r, w = _quadrature(self.radius, 48)
        lens = float(np.sum(w * _ball_lens(float(h), r, r)))  # E K(h)
        c = self.mean_coverage
        f1, f2 = math.exp(-c * t1), math.exp(-c * t2)
        g = math.exp(-c * (t1 + t2) + base.theta * lens * p2)
        return 1.0 - f1 - f2 + g

    def generate(self, domain: Domain, seed: SeedLike = None) -> RestrictedRandomFunction:
        base = self._scalar()
        base._check_domain(domain)
        rng, seed_info = make_rng(seed)
        if self.combination == "first":
            centers, _, R, _, _ = _settle(base, rng, domain, "first")
        else:
            n = int(rng.poisson(base._hits(domain, base.theta)))
            centers, _, R, _ = base._draw(rng, domain, n)
        m, n = int(self.modes), len(R)
        waves = rng.normal(0.0, 1.0 / self.correlation_length, (n, m, 3))
        phases = rng.uniform(0.0, 2.0 * math.pi, (n, m))
        return RestrictedRandomFunction(
            domain, centers, R, waves, phases, modes=m, mean=self.mean,
            amplitude=self.amplitude, combination=self.combination,
            thresholds=self.field_thresholds(), floor=self.floor,
            scale=self.correlation_length / self.amplitude, model=self, seed=seed_info,
        )  # fmt: skip

    def active_phases(self) -> dict[int, str]:
        return dict(self.phases)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        t = float(self.field_thresholds()[0])
        out = {"threshold": t, "volume_fraction": 1.0 - float(self.distribution(t))}
        if self.combination == "sup":
            out["coverage"] = self.mean_coverage
            out["floor_fraction"] = math.exp(-self.mean_coverage)
        return out
