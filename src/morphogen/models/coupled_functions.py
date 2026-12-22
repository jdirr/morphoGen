"""Coupled sequential alternate random functions (Jeulin 2021, §13.2.2).

Two sequential alternate random functions are driven by the same germs, the roles of the
primary functions exchanged (13.7): a germ of ``P_1`` (deposits, the share ``p``) raises
``Z^a`` to ``Z^a ∨ H f`` and lowers ``Z^b`` to ``Z^b ∧ H f``; a germ of ``P_2`` (abrasions)
lowers ``Z^a`` to ``Z^a ∧ (top - H f)`` and raises ``Z^b`` to ``Z^b ∨ (top - H f)``, each
within the support of its primary function (the values ``∓∞`` outside it exchanged). After
the germs of a coverage ``c`` (the mean number of supports over a point), from the initial
values ``Z_0^a = -∞``, ``Z_0^b = +∞`` (or the reverse), a point is settled at the level ``z``
by the last germ that touches it there, and (13.9):

``P(Z^a ≥ z) = a_1 / (a_1 + a_2) (1 - e^{-(a_1 + a_2)}) + [Z_0^a ≥ z] e^{-(a_1 + a_2)}``,

``a_1 = p c E[m(R r(z / H))] / E[m(R)]`` the deposits above ``z``, ``a_2 = (1 - p) c E[m(R
r((top - z) / H))] / E[m(R)]`` the pits below it (``r`` the radius of the section of the unit
profile); ``Z^b`` is the same with ``b_1 = (1 - p) c E[m(R) - m(R r((top - z) / H))] / E[m(R)]``
(the pits whose rim lifts it above ``z``) and ``b_2 = p c E[m(R) - m(R r(z / H))] / E[m(R)]``
(the deposits whose flanks bring it below ``z``).

Proposition 13.2 states that ``Z^a ∨ Z^b`` is a ``∨``-Boolean random function of the primary
functions ``H f`` and ``top - H f`` (and ``Z^a ∧ Z^b`` a ``∧``-BRF for the reverse initial
values). It does not hold: a deposit of value ``v``, a pit of value ``w < v``, then a deposit
of value ``u``, ``w < u < v``, at a point leave ``Z^a = Z^b = u`` while the supremum of the
three is ``v``; and a point that no germ touched keeps ``Z^b = +∞``. The update of the
supremum ``(Z^a ∨ H f) ∨ (Z^b ∧ H f) = Z^a ∨ H f`` forgets ``Z^b``: it is not ``(Z^a ∨ Z^b) ∨ H
f``. :meth:`CoupledAlternateFunction.claimed_supremum_law` gives the law the proposition
claims, which the realizations contradict.

The initial values ``∓∞`` stand in the realizations as a floor below every value and a
ceiling above them (``min(0, top - max H) - 1`` and ``max(top, max H) + 1``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.mosaic_functions import level_functions
from morphogen.models.random_functions import (
    _PRIMARY_DOC,
    BooleanFunction,
    _quadrature,
    measure,
    profile_values,
    section_fraction,
)
from morphogen.seeding import SeedLike, make_rng

OUTPUTS = ("a", "b", "max", "min")


@register_kind
class CoupledAlternateStructure(Microstructure):
    """The germs of two coupled alternate functions in their order of time: centres, radii,
    heights, kinds (deposit or abrasion); the component whose levels make the phases."""

    kind = "coupled_alternate"
    pointwise = True
    lipschitz = None

    def __init__(self, domain: Domain, centers, radii, heights, deposits, *, primary: str,
                 exponent: float, top: float, start, output: str, thresholds,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.centers = np.ascontiguousarray(centers, dtype=float).reshape(-1, 3)
        n = len(self.centers)
        self.radii = np.asarray(radii, dtype=float).reshape(n)
        self.heights = np.asarray(heights, dtype=float).reshape(n)
        self.deposits = np.asarray(deposits, dtype=bool).reshape(n)
        self.primary = str(primary)
        self.exponent = float(exponent)
        self.top = float(top)
        self.start = np.asarray(start, dtype=float).reshape(2)
        self.output = str(output)
        self.thresholds = np.asarray(thresholds, dtype=float).reshape(-1)

    def components_at(self, points) -> np.ndarray:
        """``(Z^a, Z^b)`` at points (rows): an array ``(2, n)``; the germs applied in their
        order of time, each within its support."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        out = np.repeat(self.start[:, None], len(pts), axis=1)
        if not len(self.radii) or not len(pts):
            return out
        lower = np.asarray(self.domain.lower, dtype=float)
        lengths = np.asarray(self.domain.lengths, dtype=float)
        periodic = self.domain.periodic
        if periodic:
            rel = np.mod(pts - lower, lengths)
            tree = cKDTree(np.minimum(rel, np.nextafter(lengths, 0)), boxsize=lengths)
            centers = np.mod(self.centers - lower, lengths)
            centers = np.minimum(centers, np.nextafter(lengths, 0))
        else:
            rel, tree, centers = pts - lower, cKDTree(pts - lower), self.centers - lower
        za, zb = out
        for k in range(len(self.radii)):
            idx = tree.query_ball_point(centers[k], self.radii[k])
            if not idx:
                continue
            idx = np.asarray(idx)
            d = rel[idx] - centers[k]
            if periodic:
                d -= lengths * np.round(d / lengths)
            u = np.linalg.norm(d, axis=1) / self.radii[k]
            v = self.heights[k] * profile_values(self.primary, self.exponent, u)
            if self.deposits[k]:
                za[idx] = np.maximum(za[idx], v)
                zb[idx] = np.minimum(zb[idx], v)
            else:
                w = self.top - v
                za[idx] = np.minimum(za[idx], w)
                zb[idx] = np.maximum(zb[idx], w)
        return out

    def values_at(self, points) -> np.ndarray:
        """The output component at points: ``Z^a``, ``Z^b``, their supremum or infimum."""
        z = self.components_at(points)
        if self.output == "a":
            return z[0]
        if self.output == "b":
            return z[1]
        return z.max(axis=0) if self.output == "max" else z.min(axis=0)

    def _points(self, grid: Grid) -> np.ndarray:
        c = [grid.centers(a) for a in range(3)]
        return np.stack(np.meshgrid(*c, indexing="ij"), -1).reshape(-1, 3)

    def field(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        z = self.values_at(self._points(grid)).reshape(grid.shape).astype(np.float32)
        return VoxelImage.from_grid(z, grid, name="field", metadata=self.image_metadata())

    def _phases(self, z: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.thresholds, z, side="left").astype(np.uint8)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            data = self._phases(self.values_at(self._points(grid))).reshape(grid.shape)
            meta = self.image_metadata()
            return VoxelImage.from_grid(data, grid, name="phase", metadata=meta)
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._phases(self.values_at(self._points(fine))) == 1).reshape(fine.shape)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phases_at(self, points) -> np.ndarray:
        return self._phases(self.values_at(points))

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def implicit_phases(self) -> list[int]:
        return list(range(len(self.thresholds) + 1))

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        z = self.values_at(self._points(grid)).reshape(grid.shape)
        data = level_functions(z, self.thresholds, int(phase))
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if len(self.thresholds) != 1:
            raise NotImplementedError("several phases: the functions of the phases "
                                      "(phase_level_set)")  # fmt: skip
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        z = self.values_at(points)
        return {k: level_functions(z, self.thresholds, k) for k in self.implicit_phases()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    def summary(self) -> dict:
        return {"n_functions": len(self.radii), "n_deposits": int(self.deposits.sum())}

    def _geometry(self) -> dict:
        return {"centers": self.centers.tolist(), "radii": self.radii.tolist(),
                "heights": self.heights.tolist(), "deposits": self.deposits.astype(int).tolist(),
                "primary": self.primary, "exponent": self.exponent, "top": self.top,
                "start": self.start.tolist(), "output": self.output,
                "thresholds": self.thresholds.tolist()}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["centers"], g["radii"], g["heights"], g["deposits"],
                   primary=g["primary"], exponent=g["exponent"], top=g["top"],
                   start=g["start"], output=g["output"], thresholds=g["thresholds"],
                   **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class CoupledAlternateFunction(Model):
    """Coupled sequential alternate random functions (Jeulin 2021, §13.2.2): two functions
    driven by the same deposits and pits, their roles exchanged (13.7), from the initial
    values ``-∞`` and ``+∞`` after a finite coverage; the phases the levels of one of them,
    of their supremum or of their infimum (Proposition 13.2, which does not hold)."""

    name = "coupled_alternate"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "below the threshold", 1: "above the threshold"}
    count_label = "functions"

    radius: Distribution = param(
        doc="Radius R of the supports of the primary functions", kind="distribution",
        unit="length",
    )  # fmt: skip
    height: Distribution = param(1.0, doc="Height H of the primary functions",
                                 kind="distribution")  # fmt: skip
    primary: str = param("power", doc=_PRIMARY_DOC, kind="str")
    exponent: float = param(1.0, doc="Exponent of the power profile (1 cones, 2 paraboloids)")
    deposit_fraction: float = param(
        0.5, doc="Share p of the germs of P_1 (deposits of Z^a) among the germs",
        kind="fraction",
    )  # fmt: skip
    top: float | None = param(None, doc="Level from which the pits hang (default: the mean height)")
    coverage: float = param(
        3.0, doc="Mean number of supports over a point at the end (the time of the sequence)"
    )
    initial: str = param(
        "opposite", doc="opposite: Z0^a = -inf and Z0^b = +inf; swapped: the reverse",
        kind="str",
    )  # fmt: skip
    output: str = param(
        "a", doc="The function whose levels are the phases: a, b, max (Z^a ∨ Z^b) or min",
        kind="str",
    )  # fmt: skip
    thresholds: tuple[float, ...] | None = param(
        None, doc="Thresholds of the phases (increasing)", kind="floats"
    )
    volume_fraction: float | None = param(
        None, doc="Fraction of phase 1, above one threshold (outputs a and b)", kind="fraction"
    )

    def _validate(self) -> None:
        check_fraction(self.deposit_fraction, "deposit_fraction", open_interval=False)
        check_positive(self.coverage, "coverage")
        check_positive(self.exponent, "exponent")
        if self.primary not in BooleanFunction.profiles:
            raise ValueError(f"primary: one of {', '.join(BooleanFunction.profiles)}")
        if self.initial not in ("opposite", "swapped"):
            raise ValueError(f"initial: opposite or swapped, got {self.initial!r}")
        if self.output not in OUTPUTS:
            raise ValueError(f"output: one of {', '.join(OUTPUTS)}, got {self.output!r}")
        if (self.thresholds is None) == (self.volume_fraction is None):
            raise ValueError("give one of thresholds or volume_fraction")
        if self.volume_fraction is not None and self.output not in ("a", "b"):
            raise ValueError("volume_fraction: outputs a and b (no law of max and min)")

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return False

    @property
    def top_level(self) -> float:
        return float(self.height.mean() if self.top is None else self.top)

    def _profile_exponent(self) -> float:
        return BooleanFunction(radius=1.0, primary=self.primary, exponent=self.exponent,
                               intensity=1.0, volume_fraction=0.5).profile_exponent  # fmt: skip

    def _start(self) -> np.ndarray:
        floor = min(0.0, self.top_level - self.height.upper()) - 1.0
        ceiling = max(self.top_level, self.height.upper()) + 1.0
        return np.array([floor, ceiling] if self.initial == "opposite" else [ceiling, floor])

    def _shares(self, level, strict: bool) -> np.ndarray:
        """``E[m(R r(level / H))] / E[m(R)]``: the mean share of a support where ``H f``
        exceeds ``level`` (``>``; ``>=`` unless ``strict``)."""
        level = np.asarray(level, dtype=float)
        r, wr = _quadrature(self.radius, 48)
        h, wh = _quadrature(self.height, 48)
        s = section_fraction(self.primary, self._profile_exponent(), level[..., None] / h, strict)
        shape = (-1,) + (1,) * s.ndim
        m = measure("points", r.reshape(shape) * s[None])
        k = np.sum(np.sum(wr.reshape(shape) * m, axis=0) * wh, axis=-1)
        return k / float(np.sum(wr * measure("points", r)))

    def rates(self, z) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(a_1, a_2, b_1, b_2)`` at the level ``z``: the mean numbers of germs over a point
        that raise ``Z^a`` above ``z``, lower it below, raise ``Z^b`` above, lower it below."""
        p, c = self.deposit_fraction, self.coverage
        depth = self.top_level - np.asarray(z, dtype=float)
        a1 = p * c * self._shares(z, False)
        a2 = (1.0 - p) * c * self._shares(depth, True)
        b1 = (1.0 - p) * c * (1.0 - self._shares(depth, True))
        b2 = p * c * (1.0 - self._shares(z, False))
        return a1, a2, b1, b2

    def exceedance(self, z, component: str | None = None) -> np.ndarray:
        """``P(Z(x) ≥ z)`` of ``Z^a`` (13.9) or ``Z^b`` after the coverage ``c``, from their
        initial values."""
        component = component or self.output
        if component not in ("a", "b"):
            raise NotImplementedError("exceedance: the components a and b")
        a1, a2, b1, b2 = self.rates(z)
        up, down = (a1, a2) if component == "a" else (b1, b2)
        total = up + down
        start = self._start()[0 if component == "a" else 1]
        settled = np.where(total > 0, up / np.where(total > 0, total, 1.0), 0.0)
        z = np.asarray(z, dtype=float)
        return settled * (1.0 - np.exp(-total)) + np.where(start >= z, 1.0, 0.0) * np.exp(-total)

    def claimed_supremum_law(self, z) -> np.ndarray:
        """``P(Z(x) < z)`` of the ``∨``-Boolean random function of the deposits ``H f`` and of
        the rims ``top - H f`` that Proposition 13.2 gives ``Z^a ∨ Z^b`` (it does not hold):
        ``exp(-p c E[m(H f ≥ z)] - (1 - p) c E[m(top - H f ≥ z)]) / E[m(R)]``."""
        p, c = self.deposit_fraction, self.coverage
        depth = self.top_level - np.asarray(z, dtype=float)
        rims = 1.0 - self._shares(depth, True)
        return np.exp(-p * c * self._shares(z, False) - (1.0 - p) * c * rims)

    def field_thresholds(self) -> np.ndarray:
        if self.thresholds is not None:
            return np.asarray(self.thresholds, dtype=float)
        lo, hi = self._start().min() + 0.5, self._start().max() - 0.5
        target = float(self.volume_fraction)
        f = lambda z: float(self.exceedance(z)) - target  # noqa: E731
        return np.array([brentq(f, lo, hi, xtol=1e-10)])

    def generate(self, domain: Domain, seed: SeedLike = None) -> CoupledAlternateStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        r, wr = _quadrature(self.radius, 48)
        theta = self.coverage / float(np.sum(wr * measure("points", r)))
        margin = 0.0 if domain.periodic else float(self.radius.upper())
        if domain.periodic and 2.0 * self.radius.upper() >= min(domain.size):
            raise ValueError(f"{self.name}: supports wider than half the periodic box")
        lengths = np.asarray(domain.lengths, dtype=float) + 2.0 * margin
        n = int(rng.poisson(theta * float(np.prod(lengths))))
        centers = np.asarray(domain.lower, dtype=float) - margin + rng.random((n, 3)) * lengths
        return CoupledAlternateStructure(
            domain, centers, self.radius.sample(rng, n), self.height.sample(rng, n),
            rng.random(n) < self.deposit_fraction, primary=self.primary,
            exponent=self._profile_exponent(), top=self.top_level, start=self._start(),
            output=self.output, thresholds=self.field_thresholds(), model=self, seed=seed_info,
        )  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        r, wr = _quadrature(self.radius, 48)
        margin = 0.0 if domain.periodic else float(self.radius.upper())
        volume = float(np.prod(np.asarray(domain.lengths, dtype=float) + 2.0 * margin))
        return self.coverage / float(np.sum(wr * measure("points", r))) * volume

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        t = self.field_thresholds()
        out = {"top": self.top_level, "coverage": self.coverage}
        if self.output in ("a", "b"):
            out["volume_fraction"] = float(self.exceedance(t[0]))
        else:
            out["claimed_volume_fraction"] = float(1.0 - self.claimed_supremum_law(t[0]))
        out["untouched_fraction"] = math.exp(-self.coverage)
        return out
