"""Multivariate random functions and the hybrid tokens of spheres and cylinders (Jeulin
2021, §9.14, §11.6, §15.2–15.5 and exercise 15.12.3).

A *multivariate* random function has ``m`` components built on the same Poisson germs: each
germ carries a primary function of every component, about the same centre and with a
common support of radius ``R`` (the components differ by their heights ``H_i``, drawn
independently from a law of their own), and germs of *single* primary functions carry one
component only. Each component is a scalar random function of
:mod:`morphogen.models.random_functions`; the components are correlated through the germs
they share, and independent when every germ is single (Proposition 9.8). They are combined
as one model combines them:

* ``sup`` (§9.14): each component the supremum of its primary functions (multivariate
  Boolean random functions). With ``r_i(z) = R f^-1(z / H_i)`` the radius of the section
  ``{H_i f > z}``, ``θ`` the intensity of the germs of all the components and ``θ_i`` that of
  the single ones (9.42–9.44):

  ``P(Z_1 <= z_1, ..., Z_m <= z_m) = exp(-θ E[m(max_i r_i(z_i))] - Σ_i θ_i E[m(r_i(z_i))])``

  (concentric sections: their union is the largest), and between two points

  ``P(Z_i(x) <= z_1, Z_j(x + h) <= z_2) = F_i(z_1) F_j(z_2) exp(θ E[J(h; r_i, r_j)])``

  (``θ + θ_i`` for ``i = j``), never below the product: no negative correlation.
* ``first`` (§11.6): the dead leaves of the composite functions, complete coverage, every
  germ carrying all the components (the common support of Proposition 11.12): at a point
  the components are those of the same leaf, at a uniform point of its support,
  ``P(Z_1 > z_1, ..., Z_m > z_m) = E[m(min_i r_i(z_i))] / E[m(R)]`` (11.127); between two
  points, the law (11.79) with the sections of the two components.
* ``sum`` (§15.2–15.5): the sums (multivariate dilution functions): the means ``(θ + θ_i)
  E[∫ H_i f]`` and the cross covariances ``θ E[H_i H_j R^k] g(h / R)``, ``g`` the transitive
  covariogram of the unit profile (15.13–15.14).

The phases come from one threshold per component: ``bits``, the phase ``Σ_i 2^i [Z_i >
t_i]`` (each combination of levels a phase), or ``priority``, the first component above its
threshold (phase ``i + 1``; phase 0 below all).

:class:`HybridTokens` (``hybrid_tokens``, exercise 15.12.3) is the dilution function of two
kinds of tokens of value 1: Poisson spheres of space and vertical Poisson cylinders, and
the random sets of the points covered by one sphere and no cylinder (phase 1) or by one
cylinder and no sphere (phase 2).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels.primary import GERMS, PROFILES, combine, combine_points
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.random_functions import (
    _PRIMARY_DOC,
    COMBINATIONS,
    BooleanFunction,
    DeadLeavesFunction,
    DilutionFunction,
    _quadrature,
    _settle,
    _unit_integral,
    _unit_transitive,
    cross_covariogram,
    measure,
    profile_values,
    section_fraction,
)
from morphogen.seeding import SeedLike, make_rng

#: Rules of the phases of a multivariate function.
RULES = ("bits", "priority")
#: The combinations of a multivariate function.
MULTI_COMBINATIONS = ("sup", "first", "sum")
_DIMS = {"points": 3, "lines": 2, "planes": 1}


def phase_codes(z: np.ndarray, thresholds: np.ndarray, rule: str) -> np.ndarray:
    """The phases of the values ``z`` (components on the first axis) and their thresholds:
    ``bits`` ``Σ_i 2^i [z_i > t_i]``, ``priority`` the first component above its threshold
    plus one (0 below all)."""
    above = z > thresholds.reshape((-1,) + (1,) * (z.ndim - 1))
    if rule == "bits":
        weights = (2 ** np.arange(len(thresholds))).reshape(above.shape[:1] + (1,) * (z.ndim - 1))
        return np.sum(above * weights, axis=0).astype(np.uint8)
    out = np.zeros(z.shape[1:], dtype=np.uint8)
    for i in range(len(thresholds) - 1, -1, -1):  # the first component above wins
        out[above[i]] = i + 1
    return out


def phase_functions(z: np.ndarray, thresholds: np.ndarray, rule: str,
                    scale: float) -> dict[int, np.ndarray]:  # fmt: skip
    """Functions negative in each phase: the largest of the margins by which the components
    miss the levels that the phase requires (scaled to a length)."""
    m = len(thresholds)
    t = thresholds.reshape((-1,) + (1,) * (z.ndim - 1))
    below, above = z - t, t - z  # <= 0: below the threshold; < 0: above it
    out = {}
    if rule == "bits":
        for code in range(2**m):
            parts = [above[i] if code >> i & 1 else below[i] for i in range(m)]
            out[code] = scale * np.max(parts, axis=0)
        return out
    out[0] = scale * np.max(below, axis=0)
    for i in range(m):
        parts = [above[i]] + [below[j] for j in range(i)]
        out[i + 1] = scale * np.max(parts, axis=0)
    return out


@register_kind
class MultivariateRandomFunction(Microstructure):
    """The components of a multivariate random function on germs (points, lines or planes):
    each germ a common support of radius ``R`` and the heights of the components it carries
    (``mask``); the phases by the thresholds of the components (``rule``)."""

    kind = "multivariate_function"

    def __init__(self, domain: Domain, centers, directions, radii, heights, mask, *, germs: str,
                 primary: str, exponent: float, combination: str, thresholds, rule: str,
                 scale: float = 1.0, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.centers = np.ascontiguousarray(centers, dtype=float).reshape(-1, 3)
        n = len(self.centers)
        self.directions = np.ascontiguousarray(directions, dtype=float).reshape(n, 3)
        self.radii = np.ascontiguousarray(radii, dtype=float).reshape(n)
        self.heights = np.ascontiguousarray(heights, dtype=float).reshape(n, -1)
        self.mask = np.ascontiguousarray(mask, dtype=np.bool_).reshape(self.heights.shape)
        self.germs = str(germs)
        self.primary = str(primary)
        self.exponent = float(exponent)
        self.combination = str(combination)
        self.thresholds = np.asarray(thresholds, dtype=float).reshape(-1)
        self.rule = str(rule)
        self.scale = float(scale)

    @property
    def n_components(self) -> int:
        return self.heights.shape[1]

    @property
    def n_functions(self) -> int:
        return len(self.radii)

    def _component(self, i: int):
        keep = self.mask[:, i]
        return (np.ascontiguousarray(self.centers[keep]),
                np.ascontiguousarray(self.directions[keep]),
                np.ascontiguousarray(self.radii[keep]),
                np.ascontiguousarray(self.heights[keep, i]))  # fmt: skip

    def _evaluate(self, grid: Grid) -> np.ndarray:
        """The components at the centres of the voxels of a grid (first axis: components)."""
        mode = COMBINATIONS[self.combination]
        shape = grid.shape
        out = np.empty((self.n_components, *shape))
        for i in range(self.n_components):
            c, d, r, h = self._component(i)
            z = np.zeros(shape)
            label = np.full(shape, -1, dtype=np.int64)
            dummy = np.zeros((1, 1, 1))
            combine(mode, GERMS.index(self.germs), c, d, r, h, np.ones(len(r), dtype=np.bool_),
                    PROFILES.index(self.primary), self.exponent, 0.0,
                    np.asarray(grid.domain.lower, dtype=float),
                    np.asarray(grid.spacing, dtype=float), np.asarray(shape, dtype=np.int64),
                    np.asarray(self.domain.lengths, dtype=float), self.domain.periodic, z, dummy,
                    dummy, label)  # fmt: skip
            out[i] = z
        return out

    def field(self, shape=None, *, voxel_size=None, grid: Grid | None = None,
              component: int = 0) -> VoxelImage:  # fmt: skip
        """A component of the random function at the centres of the voxels (float32)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        z = self._evaluate(grid)[int(component)]
        return VoxelImage.from_grid(z.astype(np.float32), grid, name="field",
                                    metadata=self.image_metadata())  # fmt: skip

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            codes = phase_codes(self._evaluate(grid), self.thresholds, self.rule)
            return VoxelImage.from_grid(codes, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = phase_codes(self._evaluate(fine), self.thresholds, self.rule) == 1
        nx, ny, nz = grid.shape
        data = ph.astype(np.float32).reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5))
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="fraction",
                                    metadata=self.image_metadata())  # fmt: skip

    def values_at(self, points) -> np.ndarray:
        """The components at points (rows): an array ``(m, len(points))``."""
        mode = COMBINATIONS[self.combination]
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        n = len(pts)
        out = np.empty((self.n_components, n))
        for i in range(self.n_components):
            c, d, r, h = self._component(i)
            z = np.zeros(n)
            label = np.full(n, -1, dtype=np.int64)
            combine_points(mode, GERMS.index(self.germs), c, d, r, h,
                           np.ones(len(r), dtype=np.bool_), PROFILES.index(self.primary),
                           self.exponent, 0.0, pts, np.asarray(self.domain.lengths, dtype=float),
                           self.domain.periodic, z, np.zeros(n), np.zeros(n), label)  # fmt: skip
            out[i] = z
        return out

    def phases_at(self, points) -> np.ndarray:
        return phase_codes(self.values_at(points), self.thresholds, self.rule)

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    # -- implicit functions ------------------------------------------------------------------

    @property
    def n_phases(self) -> int:
        m = len(self.thresholds)
        return 2**m if self.rule == "bits" else m + 1

    def implicit_phases(self) -> list[int]:
        return list(range(self.n_phases))

    @property
    def phase_names(self) -> dict[int, str]:
        if self.model is not None:
            return self.model.active_phases()
        return {k: f"phase {k}" for k in self.implicit_phases()}

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases of this structure are "
                             f"{self.implicit_phases()}")  # fmt: skip
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        z = self._evaluate(grid)
        data = phase_functions(z, self.thresholds, self.rule, self.scale)[phase]
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        raise NotImplementedError(
            "multivariate_function: several phases: the functions of the phases (phase_level_set)"
        )

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        return phase_functions(self.values_at(points), self.thresholds, self.rule, self.scale)

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    def summary(self) -> dict:
        return {"n_functions": self.n_functions, "n_components": self.n_components}

    def _geometry(self) -> dict:
        return {
            "centers": self.centers.tolist(),
            "directions": self.directions.tolist(),
            "radii": self.radii.tolist(),
            "heights": self.heights.tolist(),
            "mask": self.mask.astype(int).tolist(),
            "germs": self.germs,
            "primary": self.primary,
            "exponent": self.exponent,
            "combination": self.combination,
            "thresholds": self.thresholds.tolist(),
            "rule": self.rule,
            "scale": self.scale,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["centers"], g["directions"], g["radii"], g["heights"], g["mask"],
                   germs=g["germs"], primary=g["primary"], exponent=g["exponent"],
                   combination=g["combination"], thresholds=g["thresholds"], rule=g["rule"],
                   scale=g["scale"], **kwargs)  # fmt: skip


def _active_names(m: int, rule: str) -> dict[int, str]:
    if rule == "bits":
        return {code: ", ".join(f"Z{i + 1} {'>' if code >> i & 1 else '<='} t{i + 1}"
                                for i in range(m)) for code in range(2**m)}  # fmt: skip
    names = {0: "below every threshold"}
    names.update({i + 1: f"component {i + 1} the first above its threshold" for i in range(m)})
    return names


@register
@dataclass(frozen=True)
class MultivariateFunction(Model):
    """Multivariate random function (Jeulin 2021, §9.14, §11.6, §15.2): germs carrying a
    primary function of every component about the same centre (a common support of radius
    ``R``, a height of each component), and germs of single primary functions; each
    component the supremum (Boolean), the last to fall (dead leaves) or the sum (dilution)
    of its primary functions; the phases by one threshold per component."""

    name = "multivariate_function"
    count_label = "germs"
    #: The phases of two components and the rule ``bits`` (overridden by active_phases)
    phases: ClassVar[dict[int, str]] = _active_names(2, "bits")

    radius: Distribution = param(
        doc="Radius R of the common support of the primary functions of a germ",
        kind="distribution", unit="length",
    )  # fmt: skip
    heights: tuple[Distribution, ...] = param(
        (1.0, 1.0), doc="Height H_i of the primary functions of each component (numbers or "
        "distributions; independent)", kind="distributions",
    )  # fmt: skip
    combination: str = param(
        "sup", doc="sup (Boolean functions), first (dead leaves, complete coverage) or sum "
        "(dilution functions)", kind="str",
    )  # fmt: skip
    primary: str = param("power", doc=_PRIMARY_DOC, kind="str")
    exponent: float = param(1.0, doc="Exponent of the power profile (1 cones, 2 paraboloids)")
    germs: str = param(
        "points", doc="Germs of the primary functions: points, lines or planes (Poisson "
        "varieties, isotropic)", kind="str",
    )  # fmt: skip
    intensity: float | None = param(
        None, doc="Germs of all the components per unit volume (points), length of lines or "
        "area of planes per unit volume (sup and sum)", unit="1/volume",
    )  # fmt: skip
    coverage: float | None = param(
        None, doc="Mean number of supports of the germs of all the components over a point "
        "(instead of intensity; sup and sum)",
    )  # fmt: skip
    single_intensities: tuple[float, ...] | None = param(
        None, doc="Intensities of the germs of single primary functions of each component "
        "(sup and sum; 0 by default)", kind="floats",
    )  # fmt: skip
    thresholds: tuple[float, ...] | None = param(
        None, doc="Threshold of each component", kind="floats"
    )
    volume_fractions: tuple[float, ...] | None = param(
        None, doc="Fraction of each component above its threshold (sets the thresholds)",
        kind="floats",
    )  # fmt: skip
    rule: str = param(
        "bits", doc="Phases: bits (each combination of levels) or priority (the first "
        "component above its threshold)", kind="str",
    )  # fmt: skip

    def _validate(self) -> None:
        m = len(self.heights)
        if not 2 <= m <= 4:
            raise ValueError("heights: two to four components")
        if self.combination not in MULTI_COMBINATIONS:
            raise ValueError(f"combination: one of {', '.join(MULTI_COMBINATIONS)}, got "
                             f"{self.combination!r}")  # fmt: skip
        profiles = DilutionFunction.profiles if self.combination == "sum" else (
            BooleanFunction.profiles)  # fmt: skip
        if self.primary not in profiles:
            raise ValueError(f"primary: one of {', '.join(profiles)}, got {self.primary!r}")
        check_positive(self.exponent, "exponent")
        if self.germs not in GERMS:
            raise ValueError(f"germs: one of {', '.join(GERMS)}, got {self.germs!r}")
        if self.rule not in RULES:
            raise ValueError(f"rule: one of {', '.join(RULES)}, got {self.rule!r}")
        if self.combination == "first":
            if self.intensity is not None or self.coverage is not None:
                raise ValueError("combination first: complete coverage, no intensity")
            if self.single_intensities is not None and any(self.single_intensities):
                raise ValueError("combination first: every germ carries all the components "
                                 "(no single_intensities)")  # fmt: skip
        elif (self.intensity is None) == (self.coverage is None):
            raise ValueError("give exactly one of intensity or coverage")
        else:
            check_positive(self.intensity if self.intensity is not None else self.coverage,
                           "intensity" if self.intensity is not None else "coverage")  # fmt: skip
        if self.single_intensities is not None:
            if len(self.single_intensities) != m or any(t < 0 for t in self.single_intensities):
                raise ValueError("single_intensities: one non-negative number per component")
        if (self.thresholds is None) == (self.volume_fractions is None):
            raise ValueError("give one of thresholds or volume_fractions")
        given = self.thresholds if self.thresholds is not None else self.volume_fractions
        if len(given) != m:
            raise ValueError("thresholds or volume_fractions: one per component")
        if self.volume_fractions is not None:
            for f in self.volume_fractions:
                check_fraction(f, "volume_fractions")

    # -- the components --------------------------------------------------------------------

    @property
    def n_components(self) -> int:
        return len(self.heights)

    @property
    def supports_periodic(self) -> bool:  # type: ignore[override]
        return self.germs == "points"

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return False

    def active_phases(self) -> dict[int, str]:
        return _active_names(self.n_components, self.rule)

    def _singles(self) -> np.ndarray:
        if self.single_intensities is None:
            return np.zeros(self.n_components)
        return np.asarray(self.single_intensities, dtype=float)

    def _scalar(self, i: int, intensity: float | None):
        """The scalar model of the component ``i`` (its germs of intensity ``intensity``)."""
        common = dict(radius=self.radius, height=self.heights[i], primary=self.primary,
                      exponent=self.exponent, germs=self.germs)  # fmt: skip
        if self.thresholds is not None:
            common["thresholds"] = (float(self.thresholds[i]),)
        else:
            common["volume_fraction"] = float(self.volume_fractions[i])
        if self.combination == "sup":
            return BooleanFunction(intensity=intensity, **common)
        if self.combination == "first":
            return DeadLeavesFunction(**common)
        return DilutionFunction(intensity=intensity, **common)

    @property
    def mean_support(self) -> float:
        r, w = _quadrature(self.radius, 64)
        return float(np.sum(w * measure(self.germs, r)))

    @property
    def theta(self) -> float:
        """The intensity of the germs of all the components."""
        if self.combination == "first":
            return 1.0 / self.mean_support  # one support over a point per unit of time
        if self.intensity is not None:
            return float(self.intensity)
        return float(self.coverage) / self.mean_support

    def component(self, i: int):
        """The scalar random function of the component ``i`` (Proposition 9.7): its germs those
        of all the components and its single ones."""
        if self.combination == "first":
            return self._scalar(i, None)
        return self._scalar(i, self.theta + float(self._singles()[i]))

    def field_thresholds(self) -> np.ndarray:
        return np.array([float(self.component(i).field_thresholds()[0])
                         for i in range(self.n_components)])  # fmt: skip

    # -- the joint law at a point -------------------------------------------------------------

    def _height_nodes(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [_quadrature(law, n) for law in self.heights]

    def _union_measure(self, levels, n: int = 20) -> float:
        """``E[m(max_{i in S} r_i(z_i))]`` over the components ``S`` with a level (None:
        unconstrained): the measure of the union of their concentric sections."""
        idx = [i for i, z in enumerate(levels) if z is not None]
        if not idx:
            return 0.0
        r, wr = _quadrature(self.radius, 2 * n)
        fractions, weights = [], []
        for i in idx:
            h, wh = _quadrature(self.heights[i], n)
            fractions.append(section_fraction(self.primary, self.exponent,
                                              float(levels[i]) / h))  # fmt: skip
            weights.append(wh)
        biggest = np.zeros(1)
        total = np.ones(1)
        for s, w in zip(fractions, weights, strict=True):  # the largest section, all combinations
            biggest = np.maximum.outer(biggest, s).ravel()
            total = np.outer(total, w).ravel()
        values = measure(self.germs, np.outer(r, biggest))
        return float(np.sum(wr[:, None] * total[None, :] * values))

    def joint_distribution(self, levels) -> float:
        """``P(Z_i <= z_i for the components with a level)`` (None: no condition), (9.42) for
        sup, (11.127) for first; from 2·10^5 draws at a point for sum."""
        levels = list(levels)
        if self.combination == "sup":
            singles = self._singles()
            out = self.theta * self._union_measure(levels)
            for i, z in enumerate(levels):
                if z is not None and singles[i] > 0:
                    alone = [None] * len(levels)
                    alone[i] = z
                    out += singles[i] * self._union_measure(alone)
            return math.exp(-out)
        if self.combination == "first":
            return 1.0 - self._union_measure(levels) / self.mean_support
        draws = _joint_draws(self)
        keep = np.ones(draws.shape[1], dtype=bool)
        for i, z in enumerate(levels):
            if z is not None:
                keep &= draws[i] <= z
        return float(np.mean(keep))

    def phase_fractions(self) -> np.ndarray:
        """The fraction of each phase, from the joint law at a point (inclusion-exclusion)."""
        t = self.field_thresholds()
        m = self.n_components

        def below(subset):
            return self.joint_distribution([t[i] if i in subset else None for i in range(m)])

        if self.rule == "bits":
            out = np.zeros(2**m)
            for code in range(2**m):
                up = [i for i in range(m) if code >> i & 1]
                down = [i for i in range(m) if not code >> i & 1]
                total = 0.0
                for k in range(len(up) + 1):
                    for extra in itertools.combinations(up, k):
                        total += (-1) ** k * below(set(down) | set(extra))
                out[code] = total
            return out
        out = np.zeros(m + 1)
        out[0] = below(set(range(m)))
        for i in range(m):
            out[i + 1] = below(set(range(i))) - below(set(range(i + 1)))
        return out

    # -- two points -------------------------------------------------------------------------

    def bivariate(self, i: int, j: int, h, z1: float, z2: float) -> np.ndarray:
        """Between the component ``i`` at ``x`` and ``j`` at ``x + h``: ``P(Z_i <= z_1, Z_j <=
        z_2)`` for sup (9.44); ``P(Z_i > z_1, Z_j > z_2)`` for first (11.79, the common
        support)."""
        h = np.asarray(h, dtype=float)
        r, wr = _quadrature(self.radius, 48)
        hi, wi = _quadrature(self.heights[i], 24)
        hj, wj = _quadrature(self.heights[j], 24)
        s1 = section_fraction(self.primary, self.exponent, float(z1) / hi)
        s2 = section_fraction(self.primary, self.exponent, float(z2) / hj)
        # nodes (R, H_i, H_j); the same germ for the same component: H_i = H_j
        same = i == j
        R = np.repeat(r, len(hi) * (1 if same else len(hj)))
        if same:
            r1 = R * np.tile(s1, len(r))
            r2 = R * np.tile(section_fraction(self.primary, self.exponent, float(z2) / hi),
                             len(r))  # fmt: skip
            w = np.outer(wr, wi).ravel()
        else:
            r1 = R * np.tile(np.repeat(s1, len(hj)), len(r))
            r2 = R * np.tile(np.tile(s2, len(hi)), len(r))
            w = np.outer(wr, np.outer(wi, wj).ravel()).ravel()
        g = self.germs
        joint = np.sum(w * cross_covariogram(g, h[..., None], r1, r2), axis=-1)
        if self.combination == "sup":
            fi = float(self.component(i).distribution(z1))
            fj = float(self.component(j).distribution(z2))
            rate = self.theta + (float(self._singles()[i]) if same else 0.0)
            return fi * fj * np.exp(rate * joint)
        if self.combination != "first":
            raise NotImplementedError("bivariate: the laws of sup and first (sum: covariance)")
        k0 = self.mean_support
        m = self.n_components
        t1 = 1.0 - self.joint_distribution([z1 if k == i else None for k in range(m)])
        t2 = 1.0 - self.joint_distribution([z2 if k == j else None for k in range(m)])
        Rw = r
        a = np.sum(w * cross_covariogram(g, h[..., None], r1, R), axis=-1)
        b = np.sum(w * cross_covariogram(g, h[..., None], R, r2), axis=-1)
        kk = np.sum(wr * cross_covariogram(g, h[..., None], Rw, Rw), axis=-1)
        num = joint - a * t2 - b * t1 + 2.0 * k0 * t1 * t2
        return num / (2.0 * k0 - kk)

    def covariance(self, i: int, j: int, h) -> np.ndarray:
        """The centred cross covariance of the components ``i`` and ``j`` of a sum (15.13):
        ``θ E[H_i H_j R^k] g(h / R)`` (``θ + θ_i`` and ``E[H_i^2]`` for ``i = j``)."""
        if self.combination != "sum":
            raise NotImplementedError("covariance: the components of a sum")
        s, g1 = _unit_transitive(self.germs, self.primary, self.exponent)
        k = _DIMS[self.germs]
        r, wr = _quadrature(self.radius, 64)
        h = np.asarray(h, dtype=float)
        if i == j:
            hh = float(self.heights[i].moment(2))
            rate = self.theta + float(self._singles()[i])
        else:
            hh = float(self.heights[i].mean() * self.heights[j].mean())
            rate = self.theta

        def unit(x):
            return np.interp(x, s, g1, right=0.0)

        if self.germs == "points":
            vals = unit(h[..., None] / r)
        else:
            from morphogen.models.random_functions import _GL_W, _GL_X

            c = _GL_X.reshape((-1,) + (1,) * (h.ndim + 1))
            cw = _GL_W.reshape(c.shape)
            proj = np.sqrt(1.0 - c * c) if self.germs == "lines" else c
            vals = np.sum(cw * unit(proj * h[..., None] / r), axis=0)
        return rate * hh * np.sum(wr * r**k * vals, axis=-1)

    def means(self) -> np.ndarray:
        """The means of the components of a sum (15.12): ``(θ + θ_i) E[H_i R^k] ∫ f``."""
        if self.combination != "sum":
            return np.array([float(self.component(i).theory()["field_mean"])
                             for i in range(self.n_components)])  # fmt: skip
        k = _DIMS[self.germs]
        unit = _unit_integral(self.germs, self.primary, self.exponent)
        rk = float(self.radius.moment(k))
        rates = self.theta + self._singles()
        return np.array([rates[i] * float(self.heights[i].mean()) * rk * unit
                         for i in range(self.n_components)])  # fmt: skip

    # -- realizations -------------------------------------------------------------------------

    def _scale(self) -> float:
        mean_h = np.mean([float(law.mean()) for law in self.heights])
        return float(self.radius.mean() / mean_h) if mean_h > 0 else 1.0

    def generate(self, domain: Domain, seed: SeedLike = None) -> MultivariateRandomFunction:
        base = self._scalar(0, 1.0 if self.combination != "first" else None)
        base._check_domain(domain)
        rng, seed_info = make_rng(seed)
        m = self.n_components
        if self.combination == "first":
            extra = []

            def draw(k):
                c, d, r, _ = base._draw(rng, domain, k)
                hs = np.column_stack([law.sample(rng, k) for law in self.heights])
                extra.append(hs)
                return c, d, r, hs[:, 0]

            centers, directions, R, _, _ = _settle(base, rng, domain, "first", draw=draw)
            heights = np.concatenate(extra)
            mask = np.ones(heights.shape, dtype=bool)
        else:
            parts = [(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros((0, m)),
                      np.zeros((0, m), dtype=bool))]  # fmt: skip
            for i, rate in [(-1, self.theta), *enumerate(self._singles())]:
                if rate <= 0:
                    continue
                n = int(rng.poisson(base._hits(domain, rate)))
                c, d, r, _ = base._draw(rng, domain, n)
                hs = np.column_stack([law.sample(rng, n) for law in self.heights])
                keep = np.ones((n, m), dtype=bool) if i < 0 else np.eye(m, dtype=bool)[[i] * n]
                parts.append((c, d, r, hs, keep.reshape(n, m)))
            centers, directions, R, heights, mask = (np.concatenate([p[k] for p in parts])
                                                     for k in range(5))  # fmt: skip
        return MultivariateRandomFunction(
            domain, centers, directions, R, heights, mask, germs=self.germs,
            primary=self.primary, exponent=self.component(0).profile_exponent,
            combination=self.combination, thresholds=self.field_thresholds(), rule=self.rule,
            scale=self._scale(), model=self, seed=seed_info,
        )  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        if self.combination == "first":
            raise NotImplementedError("multivariate_function first: drawn until settled")
        base = self._scalar(0, 1.0)
        return base._hits(domain, self.theta + float(np.sum(self._singles())))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        t = self.field_thresholds()
        out: dict[str, float] = {}
        if self.combination != "first":
            out["intensity"] = self.theta
            out["coverage"] = self.theta * self.mean_support
        for i in range(self.n_components):
            out[f"threshold_{i + 1}"] = float(t[i])
            out[f"fraction_above_{i + 1}"] = 1.0 - float(self.component(i).distribution(t[i]))
        for k, f in enumerate(self.phase_fractions()):
            out[f"phase_fraction_{k}"] = float(f)
        if self.combination == "sum":
            means = self.means()
            for i in range(self.n_components):
                out[f"field_mean_{i + 1}"] = float(means[i])
                out[f"field_variance_{i + 1}"] = float(self.covariance(i, i, 0.0))
            v = [float(self.covariance(i, i, 0.0)) for i in range(2)]
            out["correlation_12"] = float(self.covariance(0, 1, 0.0)) / math.sqrt(v[0] * v[1])
        return out


@lru_cache(maxsize=16)
def _joint_draws(model: MultivariateFunction) -> np.ndarray:
    """2·10^5 draws of the components of a sum at a point (rows: components): a Poisson
    number of supports of each kind of germs covering it, each at a uniform point of its
    support, of radii weighted by their supports."""
    rng = np.random.default_rng(1955)
    size = 200_000
    m = model.n_components
    dims = _DIMS[model.germs]
    expo = model.component(0).profile_exponent
    out = np.zeros((m, size))
    rates = [(None, model.theta)] + [(i, s) for i, s in enumerate(model._singles()) if s > 0]
    for which, rate in rates:
        count = rng.poisson(rate * model.mean_support, size)
        total = int(count.sum())
        u = rng.random(total) ** (1.0 / dims)
        f = profile_values(model.primary, expo, u)
        owner = np.repeat(np.arange(size), count)  # f depends on u alone, not on R
        for i in range(m):
            if which is not None and i != which:
                continue
            h = model.heights[i].sample(rng, total)
            out[i] += np.bincount(owner, weights=h * f, minlength=size)
    return out


# -- the hybrid tokens of spheres and cylinders (exercise 15.12.3) ------------------------------


@register_kind
class HybridTokensStructure(Microstructure):
    """Poisson spheres and vertical cylinders, tokens of value 1: phase 1 the points under
    one sphere and no cylinder, phase 2 under one cylinder and no sphere, phase 0 the
    others."""

    kind = "hybrid_tokens"

    def __init__(self, domain: Domain, sphere_centers, sphere_radii, axis_points, cylinder_radii,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.sphere_centers = np.ascontiguousarray(sphere_centers, dtype=float).reshape(-1, 3)
        self.sphere_radii = np.ascontiguousarray(sphere_radii, dtype=float).reshape(-1)
        self.axis_points = np.ascontiguousarray(axis_points, dtype=float).reshape(-1, 3)
        self.cylinder_radii = np.ascontiguousarray(cylinder_radii, dtype=float).reshape(-1)

    def counts(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        """The numbers of spheres and of cylinders over the centres of the voxels."""
        lower = np.asarray(grid.domain.lower, dtype=float)
        spacing = np.asarray(grid.spacing, dtype=float)
        shape = np.asarray(grid.shape, dtype=np.int64)
        period = np.asarray(self.domain.lengths, dtype=float)
        out = []
        for kind, centers, radii in ((0, self.sphere_centers, self.sphere_radii),
                                     (1, self.axis_points, self.cylinder_radii)):  # fmt: skip
            z = np.zeros(grid.shape)
            label = np.full(grid.shape, -1, dtype=np.int64)
            dirs = np.tile([0.0, 0.0, 1.0], (len(radii), 1))
            dummy = np.zeros((1, 1, 1))
            combine(COMBINATIONS["sum"], kind, np.ascontiguousarray(centers),
                    np.ascontiguousarray(dirs), np.ascontiguousarray(radii), np.ones(len(radii)),
                    np.ones(len(radii), dtype=np.bool_), PROFILES.index("cylinder"), 1.0, 0.0,
                    lower, spacing, shape, period, self.domain.periodic and kind == 0, z, dummy,
                    dummy, label)  # fmt: skip
            out.append(np.rint(z).astype(np.int64))
        if self.domain.periodic:  # vertical cylinders: periodic in x and y by their images
            out[1] = self._periodic_cylinders(grid)
        return out[0], out[1]

    def _periodic_cylinders(self, grid: Grid) -> np.ndarray:
        x = grid.centers(0)[:, None]
        y = grid.centers(1)[None, :]
        lx, ly = self.domain.lengths[0], self.domain.lengths[1]
        n = np.zeros(grid.shape[:2], dtype=np.int64)
        for (cx, cy, _), r in zip(self.axis_points, self.cylinder_radii, strict=True):
            dx = x - cx
            dy = y - cy
            dx -= lx * np.round(dx / lx)
            dy -= ly * np.round(dy / ly)
            n += (dx * dx + dy * dy <= r * r).astype(np.int64)
        return np.repeat(n[:, :, None], grid.shape[2], axis=2)

    def _counts_at(self, points) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        lengths = self.domain.lengths
        d = pts[:, None, :] - self.sphere_centers[None, :, :]
        if self.domain.periodic:
            d -= lengths * np.round(d / lengths)
        ns = np.sum(np.sum(d * d, axis=-1) <= self.sphere_radii**2, axis=1)
        e = pts[:, None, :2] - self.axis_points[None, :, :2]
        if self.domain.periodic:
            e -= lengths[:2] * np.round(e / lengths[:2])
        nc = np.sum(np.sum(e * e, axis=-1) <= self.cylinder_radii**2, axis=1)
        return ns, nc

    @staticmethod
    def _phase(ns, nc) -> np.ndarray:
        out = np.zeros(np.shape(ns), dtype=np.uint8)
        out[(ns == 1) & (nc == 0)] = 1
        out[(nc == 1) & (ns == 0)] = 2
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            return VoxelImage.from_grid(self._phase(*self.counts(grid)), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._phase(*self.counts(fine)) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phases_at(self, points) -> np.ndarray:
        return self._phase(*self._counts_at(points))

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    # -- implicit functions: signed distances of the voxels of each phase --------------------

    @property
    def n_phases(self) -> int:
        return 3

    def implicit_phases(self) -> list[int]:
        return [0, 1, 2]

    @property
    def phase_names(self) -> dict[int, str]:
        return dict(HybridTokens.phases)

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        """The signed distance to the phase on the voxels of the grid (negative inside): the
        phases are levels of counts, not of a continuous function."""
        from scipy.ndimage import distance_transform_edt

        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases of this structure are [0, 1, 2]")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        inside = self._phase(*self.counts(grid)) == phase
        h = tuple(float(x) for x in grid.spacing)
        out = distance_transform_edt(~inside, sampling=h) - distance_transform_edt(
            inside, sampling=h
        )
        return VoxelImage.from_grid(out.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def summary(self) -> dict:
        return {"n_spheres": len(self.sphere_radii), "n_cylinders": len(self.cylinder_radii)}

    def _geometry(self) -> dict:
        return {
            "sphere_centers": self.sphere_centers.tolist(),
            "sphere_radii": self.sphere_radii.tolist(),
            "axis_points": self.axis_points.tolist(),
            "cylinder_radii": self.cylinder_radii.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["sphere_centers"], g["sphere_radii"], g["axis_points"],
                   g["cylinder_radii"], **kwargs)  # fmt: skip


def _disc_covariogram(h, r) -> np.ndarray:
    """The covariogram of a disc of radius ``r`` at ``h`` (the lens of two discs)."""
    h = np.minimum(np.abs(np.asarray(h, dtype=float)), 2.0 * r)
    u = h / (2.0 * r)
    return 2.0 * r * r * (np.arccos(u) - u * np.sqrt(1.0 - u * u))


def _ball_covariogram(h, r) -> np.ndarray:
    h = np.minimum(np.abs(np.asarray(h, dtype=float)), 2.0 * r)
    return math.pi / 12.0 * (4.0 * r + h) * (2.0 * r - h) ** 2


@register
@dataclass(frozen=True)
class HybridTokens(Model):
    """Hybrid tokens of spheres and cylinders (Jeulin 2021, exercise 15.12.3): Poisson spheres
    and vertical Poisson cylinders (discs of the horizontal plane extruded), each a token of
    value 1; phase 1 the points under one sphere and no cylinder, phase 2 under one cylinder
    and no sphere (the inclusions of the elastic media of their model), phase 0 the rest."""

    name = "hybrid_tokens"
    count_label = "spheres and cylinders"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "one sphere", 2: "one cylinder"}

    sphere_radius: Distribution = param(doc="Radius of the spheres", kind="distribution",
                                        unit="length")  # fmt: skip
    cylinder_radius: Distribution = param(doc="Radius of the vertical cylinders",
                                          kind="distribution", unit="length")  # fmt: skip
    sphere_coverage: float = param(0.3, doc="θ'_S: mean number of spheres over a point")
    cylinder_coverage: float = param(0.3, doc="θ'_C: mean number of cylinders over a point")

    def _validate(self) -> None:
        check_positive(self.sphere_coverage, "sphere_coverage")
        check_positive(self.cylinder_coverage, "cylinder_coverage")

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return False

    def _theta_s(self) -> float:
        return self.sphere_coverage / (4.0 / 3.0 * math.pi * float(self.sphere_radius.moment(3)))

    def _theta_d(self) -> float:
        return self.cylinder_coverage / (math.pi * float(self.cylinder_radius.moment(2)))

    def fractions(self) -> tuple[float, float]:
        """``p_s = θ'_S e^-θ'`` and ``p_c = θ'_C e^-θ'``, ``θ' = θ'_S + θ'_C``."""
        q = math.exp(-(self.sphere_coverage + self.cylinder_coverage))
        return self.sphere_coverage * q, self.cylinder_coverage * q

    def _reduced(self, h, horizontal) -> tuple[np.ndarray, np.ndarray]:
        """``r_S(h)`` and ``r_d(h')``, the reduced covariograms averaged over the radii, at the
        distance ``h`` and its horizontal projection ``h'``."""
        rs, ws = _quadrature(self.sphere_radius, 48)
        rd, wd = _quadrature(self.cylinder_radius, 48)
        h = np.asarray(h, dtype=float)[..., None]
        hp = np.asarray(horizontal, dtype=float)[..., None]
        ks = np.sum(ws * _ball_covariogram(h, rs), axis=-1)
        kd = np.sum(wd * _disc_covariogram(hp, rd), axis=-1)
        return (ks / np.sum(ws * 4.0 / 3.0 * math.pi * rs**3),
                kd / np.sum(wd * math.pi * rd**2))  # fmt: skip

    def covariances(self, h, horizontal=None) -> dict[str, np.ndarray]:
        """``C_ss``, ``C_cc`` and ``C_sc`` at ``h`` (``horizontal``: its projection on the
        horizontal plane; ``h`` itself by default, a horizontal vector), ``θ' r = θ'_S r_S +
        θ'_C r_d``: ``C_sc = p_s p_c (1 - r_S)(1 - r_d) exp(θ' r)``, the book's; ``C_ss =
        exp(θ' r) (p_s^2 (1 - r_S)^2 + p_s r_S e^-θ')`` and ``C_cc = exp(θ' r) (p_c^2 (1 -
        r_d)^2 + p_c r_d e^-θ')``: the book's answer (p. 554) leaves out its second term, one
        token over both points, without which the covariance does not reach ``p_s`` at 0."""
        h = np.asarray(h, dtype=float)
        horizontal = h if horizontal is None else np.asarray(horizontal, dtype=float)
        rs, rd = self._reduced(h, horizontal)
        ps, pc = self.fractions()
        e = np.exp(self.sphere_coverage * rs + self.cylinder_coverage * rd)
        q = math.exp(-(self.sphere_coverage + self.cylinder_coverage))
        return {"ss": e * (ps * ps * (1.0 - rs) ** 2 + ps * rs * q),
                "cc": e * (pc * pc * (1.0 - rd) ** 2 + pc * rd * q),
                "sc": ps * pc * (1.0 - rs) * (1.0 - rd) * e}  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None) -> HybridTokensStructure:
        rng, seed_info = make_rng(seed)
        rs_max = float(self.sphere_radius.upper())
        rd_max = float(self.cylinder_radius.upper())
        if domain.periodic:
            if 2.0 * max(rs_max, rd_max) >= min(domain.lengths):
                raise ValueError("hybrid_tokens: tokens too large for the periodic box")
            ws, wd = domain, domain
        else:
            ws, wd = domain.dilated(rs_max), domain.dilated(rd_max)
        n = int(rng.poisson(self._theta_s() * ws.volume))
        sc = ws.lower + rng.random((n, 3)) * ws.lengths
        sr = self.sphere_radius.sample(rng, n)
        area = wd.lengths[0] * wd.lengths[1]
        k = int(rng.poisson(self._theta_d() * area))
        ap = np.zeros((k, 3))
        ap[:, :2] = wd.lower[:2] + rng.random((k, 2)) * wd.lengths[:2]
        ap[:, 2] = domain.center[2]
        cr = self.cylinder_radius.sample(rng, k)
        return HybridTokensStructure(domain, sc, sr, ap, cr, model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float:
        return float(self._theta_s() * domain.volume
                     + self._theta_d() * domain.lengths[0] * domain.lengths[1])  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        ps, pc = self.fractions()
        return {
            "sphere_intensity": self._theta_s(),
            "cylinder_intensity": self._theta_d(),
            "phase_fraction_0": 1.0 - ps - pc,
            "phase_fraction_1": ps,
            "phase_fraction_2": pc,
        }
