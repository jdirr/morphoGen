"""Sequential random functions with Markovian jumps (Jeulin 2021, §11.10).

Events fall one after the other; each brings an independent stationary random function
``Y_k`` restricted to its random support ``A'_k = {Y_k > z_0}`` (the thresholded functions of
Theorem 11.21), and each point keeps the first value it receives: the coverage of what is
already defined is limited to the outside of ``A_0(t) = ∪ A'_k``. Along time the value at a
point is a Markov jump process; after infinitely many events every point is defined. Here
``Y_k`` are independent unit Gaussian fields of covariance ``exp(-h^2 / 2 l^2)`` (those of
:class:`~morphogen.models.gaussian.GaussianExcursion`, exact at any resolution), so that,
with ``p_0 = P(Y > z_0)`` (11.166):

* ``P(Z > z) = P(Y > z) / p_0`` for ``z >= z_0``: the law of ``Y`` above ``z_0``;
* between two points ``h`` apart, the first event that reaches either of them settles it,
  and the other later if it misses it: ``P(Z(x) > z_1, Z(x + h) > z_2) = [B(z_1, z_2) + (P(Y >
  z_1) - B(z_1, z_0)) T(z_2) + (P(Y > z_2) - B(z_0, z_2)) T(z_1)] / (1 - D)``, ``B(a, b) =
  P(Y(x) > a, Y(x + h) > b)``, ``T(z) = P(Y > z) / p_0``, ``D = B'(z_0, z_0)`` the probability
  that an event misses both;
* the two points take their values from the same event with the probability ``B(z_0, z_0) /
  (1 - D)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy

from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.gaussian import GaussianExcursion, GaussianField
from morphogen.seeding import SeedLike, make_rng


@register_kind
class MarkovJumpFunction(Microstructure):
    """The events of a Markov jump function, in their order: Gaussian fields, each defining
    the points above ``level`` that no event before it defined; the phases by thresholds."""

    kind = "markov_jump_function"
    pointwise = True

    def __init__(self, domain: Domain, events, *, level: float, thresholds, scale: float = 1.0,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.events = list(events)
        self.level = float(level)
        self.thresholds = np.asarray(thresholds, dtype=float).reshape(-1)
        self.scale = float(scale)

    @property
    def n_events(self) -> int:
        return len(self.events)

    def _evaluate(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        z = np.full(grid.shape, self.level)
        label = np.full(grid.shape, -1, dtype=np.int64)
        for k, event in enumerate(self.events):
            y = np.asarray(event.field(grid=grid).data, dtype=float)
            take = (label < 0) & (y > self.level)
            z[take], label[take] = y[take], k
            if not np.any(label < 0):
                break
        return z, label

    def field(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The random function ``Z`` (the level ``z_0`` where no event reached)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        return VoxelImage.from_grid(self._evaluate(grid)[0].astype(np.float32), grid,
                                    name="field", metadata=self.image_metadata())  # fmt: skip

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The event that defined each voxel (-1: none)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        return VoxelImage.from_grid(self._evaluate(grid)[1].astype(np.int32), grid,
                                    name="labels", metadata=self.image_metadata())  # fmt: skip

    def _phases(self, z: np.ndarray) -> np.ndarray:
        return np.sum(z[..., None] > self.thresholds, axis=-1).astype(np.uint8)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            return VoxelImage.from_grid(self._phases(self._evaluate(grid)[0]), grid,
                                        name="phase", metadata=self.image_metadata())  # fmt: skip
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._phases(self._evaluate(fine)[0]) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def values_at(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        z = np.full(len(pts), self.level)
        left = np.ones(len(pts), dtype=bool)
        for event in self.events:
            idx = np.flatnonzero(left)
            if not len(idx):
                break
            y = event.values_at(pts[idx])
            take = y > self.level
            z[idx[take]] = y[take]
            left[idx[take]] = False
        return z

    def phases_at(self, points) -> np.ndarray:
        return self._phases(self.values_at(points))

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    @property
    def n_phases(self) -> int:
        return len(self.thresholds) + 1

    def implicit_phases(self) -> list[int]:
        return list(range(self.n_phases))

    @property
    def phase_names(self) -> dict[int, str]:
        if self.model is not None:
            return self.model.active_phases()
        return {k: f"phase {k}" for k in self.implicit_phases()}

    def _functions(self, z: np.ndarray) -> dict[int, np.ndarray]:
        out = {}
        t = self.thresholds
        for k in range(self.n_phases):
            below = t[k - 1] - z if k > 0 else np.full(z.shape, -np.inf)
            above = z - t[k] if k < len(t) else np.full(z.shape, -np.inf)
            out[k] = self.scale * np.maximum(below, above)
        return out

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases of this structure are "
                             f"{self.implicit_phases()}")  # fmt: skip
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._functions(self._evaluate(grid)[0])[phase].astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if self.n_phases != 2:
            raise NotImplementedError("markov_jump_function: several thresholds: the functions "
                                      "of the phases (phase_level_set)")  # fmt: skip
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        return self._functions(self.values_at(points))

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    def summary(self) -> dict:
        return {"n_events": self.n_events}

    def _geometry(self) -> dict:
        return {
            "level": self.level,
            "thresholds": self.thresholds.tolist(),
            "scale": self.scale,
            "events": [
                {
                    "correlation_length": e.correlation_length,
                    "box_lower": e.box_lower.tolist(),
                    "box_lengths": e.box_lengths.tolist(),
                    "mode_seed": e.mode_seed,
                }
                for e in self.events
            ],
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        events = [GaussianField(domain, e["correlation_length"], g["level"], e["box_lower"],
                                e["box_lengths"], e["mode_seed"]) for e in g["events"]]  # fmt: skip
        return cls(domain, events, level=g["level"], thresholds=g["thresholds"],
                   scale=g["scale"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class MarkovJump(Model):
    """Sequential random function with Markovian jumps (Jeulin 2021, §11.10): independent
    Gaussian fields falling one after the other, each defining the points where it exceeds
    the level ``z_0`` and that no field before it defined; the value of a point is that of the
    first field above ``z_0`` there. Its phases are the thresholds of the function."""

    name = "markov_jump_function"
    family = "Random functions and reconstructions"
    count_label = "events"
    phases: ClassVar[dict[int, str]] = {0: "below the threshold", 1: "above the threshold"}

    correlation_length: float = param(
        1.0, doc="Correlation length l of the fields, covariance exp(-h^2 / 2 l^2)", unit="length"
    )
    support_fraction: float = param(
        0.3, doc="Fraction p_0 of space that each field defines, above its level z_0",
        kind="fraction",
    )  # fmt: skip
    thresholds: tuple[float, ...] | None = param(
        None, doc="Thresholds of the phases (above z_0, increasing)", kind="floats"
    )
    volume_fraction: float | None = param(
        None, doc="Fraction of phase 1, above one threshold (sets it)", kind="fraction"
    )
    phase_fractions: tuple[float, ...] | None = param(
        None, doc="Fractions of the phases 0, 1, ... from the lowest values (set the "
        "thresholds)", kind="floats",
    )  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.correlation_length, "correlation_length")
        check_fraction(self.support_fraction, "support_fraction")
        given = [x is not None for x in (self.thresholds, self.volume_fraction,
                                         self.phase_fractions)]  # fmt: skip
        if sum(given) != 1:
            raise ValueError("give one of thresholds, volume_fraction or phase_fractions")
        if self.thresholds is not None:
            t = np.asarray(self.thresholds, dtype=float)
            if len(t) == 0 or np.any(np.diff(t) <= 0) or np.any(t < self.level):
                raise ValueError("thresholds: increasing numbers above the level z_0")
        if self.phase_fractions is not None:
            p = np.asarray(self.phase_fractions, dtype=float)
            if len(p) < 2 or np.any(p <= 0) or abs(p.sum() - 1.0) > 1e-6:
                raise ValueError("phase_fractions: two or more positive fractions summing to 1")

    @property
    def level(self) -> float:
        """The level ``z_0`` of the supports: ``P(Y > z_0) = p_0``."""
        return float(scipy.stats.norm.isf(self.support_fraction))

    @property
    def n_thresholds(self) -> int:
        if self.thresholds is not None:
            return len(self.thresholds)
        return 1 if self.volume_fraction is not None else len(self.phase_fractions) - 1

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return self.n_thresholds == 1

    def active_phases(self) -> dict[int, str]:
        if self.n_thresholds == 1:
            return dict(self.phases)
        return {k: f"phase {k}" for k in range(self.n_thresholds + 1)}

    def exceedance(self, z) -> np.ndarray:
        """``P(Z > z) = P(Y > z) / p_0`` above ``z_0`` (11.166), 1 below."""
        z = np.asarray(z, dtype=float)
        return np.where(z < self.level, 1.0, scipy.stats.norm.sf(z) / self.support_fraction)

    def field_thresholds(self) -> np.ndarray:
        if self.thresholds is not None:
            return np.asarray(self.thresholds, dtype=float)
        tails = [self.volume_fraction] if self.volume_fraction is not None else list(
            1.0 - np.cumsum(self.phase_fractions)[:-1])  # fmt: skip
        return np.array([float(scipy.stats.norm.isf(t * self.support_fraction)) for t in tails])

    def _rho(self, h) -> np.ndarray:
        return np.exp(-0.5 * (np.asarray(h, dtype=float) / self.correlation_length) ** 2)

    @staticmethod
    def _both_above(a: float, b: float, rho: float) -> float:
        """``P(Y_1 > a, Y_2 > b)`` of a unit bivariate normal law of correlation ``rho``."""
        rho = min(rho, 1.0 - 1e-12)
        cdf = scipy.stats.multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf(
            [a, b]
        )
        return float(1.0 - scipy.stats.norm.cdf(a) - scipy.stats.norm.cdf(b) + cdf)

    def bivariate(self, h: float, z1: float, z2: float) -> float:
        """``P(Z(x) > z_1, Z(x + h) > z_2)`` for ``z_1, z_2 >= z_0``: the first event reaching
        either point settles it, the other later if it misses it."""
        z0, p0 = self.level, self.support_fraction
        rho = float(self._rho(h))
        b = self._both_above
        miss = 1.0 - 2.0 * p0 + b(z0, z0, rho)
        t1, t2 = scipy.stats.norm.sf(z1) / p0, scipy.stats.norm.sf(z2) / p0
        num = (b(z1, z2, rho) + (scipy.stats.norm.sf(z1) - b(z1, z0, rho)) * t2
               + (scipy.stats.norm.sf(z2) - b(z0, z2, rho)) * t1)  # fmt: skip
        return float(num / (1.0 - miss))

    def same_event_probability(self, h: float) -> float:
        """Two points ``h`` apart defined by the same event: ``B(z_0, z_0) / (1 - D)``."""
        z0, p0 = self.level, self.support_fraction
        both = self._both_above(z0, z0, float(self._rho(h)))
        return both / (2.0 * p0 - both)

    def generate(self, domain: Domain, seed: SeedLike = None) -> MarkovJumpFunction:
        rng, seed_info = make_rng(seed)
        support = GaussianExcursion(correlation_length=self.correlation_length,
                                    threshold=self.level)  # fmt: skip
        step = self.correlation_length / 3.0
        shape = tuple(int(np.clip(math.ceil(s / step), 8, 64)) for s in domain.lengths)
        check = Grid(domain, shape)
        defined = np.zeros(shape, dtype=bool)
        events, stalled = [], 0
        while not defined.all():
            event = support.generate(domain, int(rng.integers(2**62)))
            events.append(event)
            before = int(defined.sum())
            defined |= np.asarray(event.field(grid=check).data) > self.level
            stalled = stalled + 1 if int(defined.sum()) == before else 0
            if stalled > 200 or len(events) > 10**4:
                raise RuntimeError("markov_jump_function: the events do not cover the domain")
        for _ in range(len(events) // 3 + 1):
            events.append(support.generate(domain, int(rng.integers(2**62))))
        return MarkovJumpFunction(domain, events, level=self.level,
                                  thresholds=self.field_thresholds(),
                                  scale=self.correlation_length, model=self,
                                  seed=seed_info)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        t = self.field_thresholds()
        out = {"level": self.level, "events_per_point": 1.0 / self.support_fraction}
        if len(t) == 1:
            out["threshold"] = float(t[0])
            out["volume_fraction"] = float(self.exceedance(t[0]))
        else:
            tails = [1.0, *[float(self.exceedance(x)) for x in t], 0.0]
            for k in range(len(t) + 1):
                out[f"phase_fraction_{k}"] = tails[k] - tails[k + 1]
        return out
