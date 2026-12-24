"""Multiscale random functions: the Cox random functions and the hierarchical Boolean random
function (Jeulin 2021, §9.12, exercises 9.15.2 and 15.12.2).

* :class:`CoxFunction` (``cox_function``): the germs of a Boolean, dilution or dead leaves
  function (a finite coverage) are those of a Cox process, Poisson of the intensity ``θ`` of
  the function in the phase 1 of another model (the aggregates, a Boolean model of large
  spheres...) and of ``θ r`` outside it: the two-scale Cox functions of §9.12 (Fig. 9.9) and
  the Cox dilution functions of exercise 15.12.2. The primary functions are whole. The law of
  ``Z(x)`` is that of a Laplace transform of the measure of the sections in the aggregates;
  when the functions are small beside the aggregates, ``F(z) = p F_θ(z) + (1 - p) F_θr(z)``,
  ``p`` the fraction of the aggregates. The mean of a dilution function is exact: ``(p + (1 -
  p) r) θ E[∫ Z']``.
* :class:`HierarchicalFunction` (``hierarchical_function``, exercise 9.15.2): a Poisson-Voronoi
  tessellation delimits classes; in each class a Boolean random function of its own random
  intensity ``Y`` (independent from class to class), restricted to the class. With ``Φ`` the
  Laplace transform of ``Y`` and ``r(h)`` the probability that ``x`` and ``x + h`` share a
  class: ``F(z) = Φ(E[m(r(z))])`` and ``F(h, z_1, z_2) = r(h) Φ(E[m(r_1) + m(r_2) - J(h; r_1,
  r_2)]) + (1 - r(h)) Φ(E[m(r_1)]) Φ(E[m(r_2)])``, exact.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from morphogen._utils import check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.kernels.primary import GERMS, PROFILES, SUP, combine, combine_points
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.random_functions import (
    BooleanFunction,
    DeadLeavesFunction,
    DilutionFunction,
    RandomFunction,
    _PrimaryModel,
    _quadrature,
    cross_covariogram,
    measure,
)
from morphogen.seeding import SeedLike, make_rng


def _quantiles(distribution, cums, lo: float, hi: float) -> np.ndarray:
    """The levels leaving the fractions ``cums`` below them, of a law on ``[lo, hi]``."""
    out, span = [], hi - lo
    a, b = lo - 1e-9 * span, hi + 1e-9 * span
    for q in cums:
        g = lambda z, q=q: float(distribution(z)) - q  # noqa: E731
        out.append(a if g(a) >= 0 else b if g(b) <= 0 else brentq(g, a, b, xtol=1e-10 * span))
    return np.asarray(out, dtype=float)


def _cums(model: _PrimaryModel):
    if model.volume_fraction is not None:
        return [1.0 - model.volume_fraction]
    return list(np.cumsum(model.phase_fractions)[:-1])


# -- Cox random functions ------------------------------------------------------------------


@register
@dataclass(frozen=True)
class CoxFunction(Model):
    """Cox random function (Jeulin 2021, §9.12, exercise 15.12.2): a Boolean, dilution or dead
    leaves function (a finite coverage) whose germs are Poisson of its intensity in the phase
    1 of another model (the aggregates) and of a fraction ``outside_ratio`` of it outside:
    the primary functions gathered at the scale of the aggregates."""

    name = "cox_function"
    family = "Random functions and reconstructions"
    count_label = "primary functions"

    function: Model = param(
        doc="The random function (boolean_function, dilution_function, or dead_leaves_function "
        "with a coverage), on points; its intensity is that in the aggregates", kind="model",
    )  # fmt: skip
    aggregates: Model = param(doc="Model whose phase 1 holds the germs", kind="model")
    outside_ratio: float = param(
        0.0, doc="Intensity of the germs outside the aggregates, over that inside"
    )

    def _validate(self) -> None:
        f = self.function
        if not isinstance(f, (BooleanFunction, DilutionFunction, DeadLeavesFunction)):
            raise ValueError("function: a boolean_function, dilution_function or "
                             "dead_leaves_function")  # fmt: skip
        if isinstance(f, DeadLeavesFunction) and f.coverage is None:
            raise ValueError("function: a dead_leaves_function of a finite coverage")
        if f.germs != "points":
            raise ValueError("function: primary functions on points")
        if not 0.0 <= self.outside_ratio:
            raise ValueError("outside_ratio: a number >= 0")

    phases: ClassVar[dict[int, str]] = {0: "below the threshold", 1: "above the threshold"}

    def active_phases(self) -> dict[int, str]:
        return self.function.active_phases()

    @property
    def supports_periodic(self) -> bool:  # type: ignore[override]
        return bool(self.aggregates.supports_periodic)

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return self.function.has_level_set

    @property
    def combination(self) -> str:
        f = self.function
        if isinstance(f, BooleanFunction):
            return "sup"
        return "sum" if isinstance(f, DilutionFunction) else "first"

    def _theta(self) -> float:
        f = self.function
        if isinstance(f, DeadLeavesFunction):
            return f.coverage / f.mean_support()
        return f.theta

    def aggregate_fraction(self) -> float:
        p = self.aggregates.theory().get("volume_fraction")
        if p is None:
            raise NotImplementedError("cox_function: the aggregates give no volume fraction")
        return float(p)

    def _scaled(self, factor: float):
        """The function with its intensity times ``factor`` (None: no germ)."""
        f = self.function
        if factor <= 0:
            return None
        if isinstance(f, DeadLeavesFunction):
            return dataclasses.replace(f, coverage=f.coverage * factor)
        if f.intensity is not None:
            return dataclasses.replace(f, intensity=f.intensity * factor)
        return dataclasses.replace(f, coverage=f.coverage * factor)

    def distribution(self, z) -> np.ndarray:
        """``P(Z <= z)`` for functions small beside the aggregates: ``p F_θ(z) + (1 - p)
        F_θr(z)`` (§9.12; without germs outside, ``Z`` is the floor 0 there)."""
        z = np.asarray(z, dtype=float)
        p = self.aggregate_fraction()
        inside = self.function.distribution(z)
        out = self._scaled(self.outside_ratio)
        if out is None:  # the floor 0 outside the aggregates
            outside = (z >= 0.0).astype(float)
        else:
            outside = out.distribution(z)
        return p * inside + (1.0 - p) * outside

    def field_thresholds(self) -> np.ndarray:
        return _cox_thresholds(self).copy()

    def mean(self) -> float:
        """The mean of a Cox dilution function, exact (ex. 15.12.2): ``E[θ(x)] E[∫ Z']``."""
        f = self.function
        if not isinstance(f, DilutionFunction):
            raise NotImplementedError("mean: of a dilution function")
        p = self.aggregate_fraction()
        return (p + (1.0 - p) * self.outside_ratio) * f.mean()

    def variance(self) -> float:
        """The variance of a Cox dilution function of functions small beside the aggregates
        (ex. 15.12.2): ``E[θ] g(0) + W^2(0) (∫ Z')^2``, ``W^2(0) = (θ (1 - r))^2 p (1 - p)``
        the variance of the intensity."""
        f = self.function
        if not isinstance(f, DilutionFunction):
            raise NotImplementedError("variance: of a dilution function")
        p = self.aggregate_fraction()
        mean_rate = p + (1.0 - p) * self.outside_ratio
        integral = f.mean() / f.theta
        spread = (f.theta * (1.0 - self.outside_ratio)) ** 2 * p * (1.0 - p)
        return mean_rate * float(f.covariance(0.0)) + spread * integral**2

    def generate(self, domain: Domain, seed: SeedLike = None) -> RandomFunction:
        f = self.function
        f._check_domain(domain)
        rng, seed_info = make_rng(seed)
        theta = self._theta()
        reach = f._reach()
        window = domain if domain.periodic else domain.dilated(reach)
        aggregates = self.aggregates.generate(window, int(rng.integers(2**31)))
        n = int(rng.poisson(f._hits(domain, theta)))
        centers, directions, R, H = f._draw(rng, domain, n)
        rate = np.where(aggregates.contains(centers), 1.0, self.outside_ratio)
        keep = rng.random(n) < rate
        return RandomFunction(
            domain, centers[keep], directions[keep], R[keep], H[keep], None, germs="points",
            primary=f.primary, exponent=f.profile_exponent, combination=self.combination,
            thresholds=self.field_thresholds(),
            sign=-1.0 if getattr(f, "operation", "sup") == "inf" else 1.0, scale=f._scale(),
            model=self, seed=seed_info,
        )  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        p = self.aggregate_fraction()
        return (p + (1.0 - p) * self.outside_ratio) * self.function._hits(domain, self._theta())

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        t = self.field_thresholds()
        p = self.aggregate_fraction()
        out = {"aggregate_fraction": p, "intensity_inside": self._theta(),
               "intensity_outside": self._theta() * self.outside_ratio}  # fmt: skip
        cdf = [float(self.distribution(x)) for x in t]
        if len(t) == 1:
            out["threshold"] = float(t[0])
            out["volume_fraction"] = 1.0 - cdf[0]
        else:
            edges = [0.0, *cdf, 1.0]
            for k in range(len(t) + 1):
                out[f"phase_fraction_{k}"] = edges[k + 1] - edges[k]
        if isinstance(self.function, DilutionFunction):
            out["field_mean"] = self.mean()
            out["field_variance"] = self.variance()
        return out


@lru_cache(maxsize=32)
def _cox_thresholds(model: CoxFunction) -> np.ndarray:
    f = model.function
    if f.thresholds is not None:
        return np.asarray(f.thresholds, dtype=float)
    lo, hi = f._range()
    if isinstance(f, DilutionFunction):
        hi = float(np.max(f._sample()))
    return _quantiles(model.distribution, _cums(f), lo, hi)


# -- the hierarchical Boolean random function -------------------------------------------------


@register_kind
class HierarchicalFunctionStructure(RandomFunction):
    """The primary functions of the classes of a Voronoi tessellation, each class the
    supremum of its own functions alone (``classes``: the class of each function)."""

    kind = "hierarchical_function"

    def __init__(self, domain: Domain, centers, directions, radii, heights, cell_germs, classes,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, centers, directions, radii, heights, None, **kwargs)
        self.cell_germs = np.ascontiguousarray(cell_germs, dtype=float).reshape(-1, 3)
        self.classes = np.ascontiguousarray(classes, dtype=np.int64).reshape(-1)

    def _cells_at(self, points: np.ndarray) -> np.ndarray:
        if self.domain.periodic:
            tree = cKDTree(self.domain.wrap(self.cell_germs) - self.domain.lower,
                           boxsize=self.domain.lengths)  # fmt: skip
            return tree.query(self.domain.wrap(points) - self.domain.lower)[1]
        return cKDTree(self.cell_germs).query(points)[1]

    def _evaluate(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        axes = np.meshgrid(*(grid.centers(a) for a in range(3)), indexing="ij")
        cells = self._cells_at(np.stack([a.ravel() for a in axes], axis=1)).reshape(grid.shape)
        z = np.full(grid.shape, self.floor)
        label = np.full(grid.shape, -1, dtype=np.int64)
        lower = np.asarray(grid.domain.lower, dtype=float)
        spacing = np.asarray(grid.spacing, dtype=float)
        order = np.argsort(self.classes, kind="stable")
        starts = np.searchsorted(self.classes[order], np.arange(len(self.cell_germs) + 1))
        dummy = np.zeros((1, 1, 1))
        for c in np.unique(cells):
            mine = order[starts[c] : starts[c + 1]]
            where = cells == c
            if not len(mine):
                continue
            idx = np.argwhere(where)
            lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
            sub = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
            zc = np.full(tuple(hi - lo), self.floor)
            lc = np.full(tuple(hi - lo), -1, dtype=np.int64)
            combine(SUP, GERMS.index("points"), np.ascontiguousarray(self.centers[mine]),
                    np.ascontiguousarray(self.directions[mine]),
                    np.ascontiguousarray(self.radii[mine]),
                    np.ascontiguousarray(self.heights[mine]), np.ones(len(mine), dtype=np.bool_),
                    PROFILES.index(self.primary), self.exponent, 0.0, lower + lo * spacing,
                    spacing, np.asarray(hi - lo, dtype=np.int64),
                    np.asarray(self.domain.lengths, dtype=float), self.domain.periodic, zc,
                    dummy, dummy, lc)  # fmt: skip
            inside = where[sub]
            z[sub][inside] = zc[inside]
            label[sub][inside] = np.where(lc[inside] >= 0, mine[np.maximum(lc[inside], 0)], -1)
        return z, label

    def values_at(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        cells = self._cells_at(pts)
        out = np.full(len(pts), self.floor)
        for c in np.unique(cells):
            mine = np.flatnonzero(self.classes == c)
            at = np.flatnonzero(cells == c)
            if not len(mine):
                continue
            z = np.full(len(at), self.floor)
            label = np.full(len(at), -1, dtype=np.int64)
            combine_points(SUP, GERMS.index("points"), np.ascontiguousarray(self.centers[mine]),
                           np.ascontiguousarray(self.directions[mine]),
                           np.ascontiguousarray(self.radii[mine]),
                           np.ascontiguousarray(self.heights[mine]),
                           np.ones(len(mine), dtype=np.bool_), PROFILES.index(self.primary),
                           self.exponent, 0.0, np.ascontiguousarray(pts[at]),
                           np.asarray(self.domain.lengths, dtype=float), self.domain.periodic,
                           z, np.zeros(len(at)), np.zeros(len(at)), label)  # fmt: skip
            out[at] = z
        return out

    def _geometry(self) -> dict:
        out = super()._geometry()
        out["cell_germs"] = self.cell_germs.tolist()
        out["classes"] = self.classes.tolist()
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["centers"], g["directions"], g["radii"], g["heights"],
                   g["cell_germs"], g["classes"], germs=g["germs"], primary=g["primary"],
                   exponent=g["exponent"], combination=g["combination"],
                   thresholds=g["thresholds"], sign=g["sign"], top=g["top"], floor=g["floor"],
                   scale=g["scale"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class HierarchicalFunction(_PrimaryModel):
    """Hierarchical Boolean random function (Jeulin 2021, exercise 9.15.2): the classes of a
    Poisson-Voronoi tessellation, each holding a Boolean random function (the supremum of
    primary functions on points) of its own random intensity ``Y``, restricted to the class;
    the classes independent. Its phases are the thresholds of the function."""

    name = "hierarchical_function"
    family = "Random functions and reconstructions"
    profiles = ("power", "sphere", "cylinder", "gaussian")

    cell_intensity: float = param(1.0, doc="Germs of the Voronoi classes per unit volume",
                                  unit="1/volume")  # fmt: skip
    intensity: Distribution = param(
        0.2, doc="Law of the intensity Y of the primary functions in a class (germs per unit "
        "volume)", kind="distribution", unit="1/volume",
    )  # fmt: skip

    def _validate(self) -> None:
        super()._validate()
        check_positive(self.cell_intensity, "cell_intensity")
        if self.germs != "points":
            raise ValueError("hierarchical_function: primary functions on points")

    def laplace(self, lam) -> np.ndarray:
        """``Φ(λ) = E[e^(-λ Y)]``."""
        y, w = _quadrature(self.intensity, 64)
        lam = np.asarray(lam, dtype=float)
        return np.sum(w * np.exp(-lam[..., None] * y), axis=-1)

    def distribution(self, z) -> np.ndarray:
        """``P(Z <= z) = Φ(E[m(r(z))])``."""
        z = np.asarray(z, dtype=float)
        R, H, w = self._nodes()
        lam = np.sum(w * measure("points", self._section(z, R, H)), axis=-1)
        return np.where(z < 0.0, 0.0, self.laplace(lam))

    def same_class_probability(self, h) -> np.ndarray:
        """``r(h)``: two points ``h`` apart in one Poisson-Voronoi class (10.21)."""
        from morphogen.models.function_tessellation import FunctionTessellation

        cells = FunctionTessellation(intensity=self.cell_intensity)
        h = np.atleast_1d(np.asarray(h, dtype=float))
        return np.array([float(cells.same_class_probability(x)) for x in h.ravel()]).reshape(
            h.shape
        )

    def bivariate(self, h, z1: float, z2: float) -> np.ndarray:
        """``P(Z(x) <= z_1, Z(x + h) <= z_2) = r(h) Φ(E[m(r_1) + m(r_2) - J]) + (1 - r(h))
        Φ(E[m(r_1)]) Φ(E[m(r_2)])`` (ex. 9.15.2 ii)."""
        R, H, w = self._nodes()
        h = np.atleast_1d(np.asarray(h, dtype=float))
        r1 = self._section(np.asarray(float(z1)), R, H)
        r2 = self._section(np.asarray(float(z2)), R, H)
        m1 = float(np.sum(w * measure("points", r1)))
        m2 = float(np.sum(w * measure("points", r2)))
        joint = m1 + m2 - np.sum(w * cross_covariogram("points", h[..., None], r1, r2), axis=-1)
        r = self.same_class_probability(h)
        return r * self.laplace(joint) + (1.0 - r) * self.laplace(m1) * self.laplace(m2)

    def generate(self, domain: Domain, seed: SeedLike = None) -> HierarchicalFunctionStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        reach = self._reach()
        spacing = self.cell_intensity ** (-1.0 / 3.0)
        cells_window = domain if domain.periodic else domain.dilated(3.0 * spacing)
        k = max(1, int(rng.poisson(self.cell_intensity * cells_window.volume)))
        cell_germs = cells_window.lower + rng.random((k, 3)) * cells_window.lengths
        structure = HierarchicalFunctionStructure(
            domain, np.zeros((0, 3)), None, np.zeros(0), np.zeros(0), cell_germs,
            np.zeros(0, dtype=np.int64), germs="points", primary=self.primary,
            exponent=self.profile_exponent, combination="sup", thresholds=[0.0],
        )  # fmt: skip
        # the extent of each class on a check grid, dilated by the largest radius
        step = 0.25 * spacing
        shape = tuple(int(np.clip(math.ceil(s / step), 4, 200)) for s in domain.lengths)
        check = Grid(domain, shape)
        axes = np.meshgrid(*(check.centers(a) for a in range(3)), indexing="ij")
        pts = np.stack([a.ravel() for a in axes], axis=1)
        owner = structure._cells_at(pts)
        Y = self.intensity.sample(rng, k)
        parts = []
        pad = reach + float(np.max(check.spacing))
        for c in np.unique(owner):
            box = pts[owner == c]
            lo, hi = box.min(axis=0) - pad, box.max(axis=0) + pad
            if domain.periodic:  # at most one period: the images come back through the faces
                whole = hi - lo >= domain.lengths
                lo, hi = np.where(whole, domain.lower, lo), np.where(whole, domain.upper, hi)
            else:
                lo, hi = np.maximum(lo, domain.lower - reach), np.minimum(hi, domain.upper + reach)
            n = int(rng.poisson(max(Y[c], 0.0) * float(np.prod(hi - lo))))
            if n:
                c_pts = lo + rng.random((n, 3)) * (hi - lo)
                if domain.periodic:
                    c_pts = domain.wrap(c_pts)
                parts.append((c_pts, np.full(n, c)))
        centers = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, 3))
        classes = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, dtype=int)
        R = self.radius.sample(rng, len(centers))
        H = R.copy() if self.height is None else self.height.sample(rng, len(centers))
        return HierarchicalFunctionStructure(
            domain, centers, None, R, H, cell_germs, classes, germs="points",
            primary=self.primary, exponent=self.profile_exponent, combination="sup",
            thresholds=self.field_thresholds(), scale=self._scale(), model=self,
            seed=seed_info,
        )  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        zmax = self.max_height()
        z = np.linspace(0.0, zmax, 2001)
        tail = 1.0 - self.distribution(z)
        mean = float(np.trapezoid(tail, z))
        second = float(np.trapezoid(2.0 * z * tail, z))
        R, _, w = self._nodes()
        return {
            "cell_intensity": self.cell_intensity,
            "mean_intensity": float(self.intensity.mean()),
            "floor_fraction": float(self.laplace(np.sum(w * measure("points", R)))),
            "field_mean": mean,
            "field_variance": second - mean * mean,
            **self._theory_phases(),
        }
