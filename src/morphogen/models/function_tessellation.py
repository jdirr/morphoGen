"""Random tessellations built from Boolean random functions (Jeulin 2021, ch. 10).

Every germ ``x_k`` of a Poisson process carries a primary function, a distance from it, and
each point goes to the germ of the least value there: the classes are the zones of influence
of the infimum Boolean random function ``Z(x) = ∧_k Z_k(x - x_k)`` (10.12, 10.16, 10.18):

* ``growth: voronoi``: ``Z_k = d_k`` (cones; the Voronoi tessellation);
* ``growth: johnson_mehl``: ``Z_k = d_k + t_k``, germs born at times ``t_k`` uniform on ``[0,
  birth_time]`` and growing at unit speed (10.8; a germ born inside a grain loses its whole
  class in the Euclidean metric);
* ``growth: laguerre``: ``Z_k = d_k^2 - R_k^2`` (paraboloids; the power diagram, 10.10).

The distance ``d_k`` is that of a local metric of its own (§10.2.1): a spheroid of unit
volume about an axis drawn from ``orientation``, of aspect ratio ``aspect_ratio`` (1: the
Euclidean distance), divided by ``1 + roughness · g(u)``, ``g = Re((u_x + i u_y)^m)`` of the
direction ``u`` turned by a random rotation of the germ (``modes = m``): the deterministic
modulation of the radius of §10.4.2, with random rotations for rough boundaries (``cos(mθ)
cos^m φ`` in spherical angles, smooth on the sphere; the book's example ``cos(12θ) cos(12φ)``
is not continuous at the poles). Classes can be non-convex and non-connected.

A ``reach`` stops the growth (§10.4.3, the incomplete tessellations): the points of ``Z >
reach`` belong to none, and form the boundary phase, the complement of a Boolean model of the
sets ``B_k = {Z_k < reach}``: its fraction is ``exp(-θ E[|B|])``, ``|B| = 4/3 π r^3 E[(1 + ρ
g)^3]``, ``r`` the reach (Voronoi), ``reach - t`` (Johnson-Mehl) or ``sqrt(reach + R^2)``
(Laguerre), ``E[(1 + ρ g)^3] = 1 + 3 ρ^2 E[g^2]``, the local metrics keeping volumes.

The cells take independent phases of probabilities ``phase_fractions``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels.primary import influence
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.orientations import Isotropic, OrientationDistribution
from morphogen.seeding import SeedLike, make_rng

#: Growths of the germs.
GROWTHS = ("voronoi", "johnson_mehl", "laguerre")


def modulation_moments(modes: int) -> tuple[float, float]:
    """``E[g^2]`` and ``E[g^3]`` of ``g = Re((u_x + i u_y)^m)`` over the unit sphere."""
    x, w = np.polynomial.legendre.leggauss(64)  # cos of the polar angle
    theta = np.linspace(0.0, 2.0 * math.pi, 257)[:-1]
    s = np.sqrt(1.0 - x * x)[:, None]
    g = s**modes * np.cos(modes * theta)[None, :]
    m2 = float(np.sum(w[:, None] * g**2) / (2.0 * len(theta)))
    m3 = float(np.sum(w[:, None] * g**3) / (2.0 * len(theta)))
    return m2, m3


@register_kind
class InfluenceTessellation(Microstructure):
    """Germs with their primary functions (metrics, times, weights) and the phases of their
    classes; the points beyond ``reach`` (if any) of the phase ``boundary_phase``."""

    kind = "influence_tessellation"

    def __init__(self, domain: Domain, centers, axes, aspects, frames, times, weights,
                 cell_phases, *, growth: str, roughness: float, modes: int,
                 reach: float | None, boundary_phase: int, n_phases: int,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.centers = np.ascontiguousarray(centers, dtype=float).reshape(-1, 3)
        n = len(self.centers)
        self.axes = np.ascontiguousarray(axes, dtype=float).reshape(n, 3)
        self.aspects = np.ascontiguousarray(aspects, dtype=float).reshape(n)
        self.frames = np.ascontiguousarray(frames, dtype=float).reshape(n, 3, 3)
        self.times = np.ascontiguousarray(times, dtype=float).reshape(n)
        self.weights = np.ascontiguousarray(weights, dtype=float).reshape(n)
        self.cell_phases = np.ascontiguousarray(cell_phases, dtype=np.int64).reshape(n)
        self.growth = str(growth)
        self.roughness = float(roughness)
        self.modes = int(modes)
        self.reach = None if reach is None else float(reach)
        self.boundary_phase = int(boundary_phase)
        self.n_phases = int(n_phases)

    @property
    def n_cells(self) -> int:
        return len(self.centers)

    @property
    def has_labels(self) -> bool:
        return True

    def _factors(self) -> tuple[float, float]:
        """Bounds of ``Z`` per unit Euclidean distance: the least and largest stretches of
        the metrics, with the modulation."""
        q = self.aspects
        a, c = q ** (-1.0 / 3.0), q ** (2.0 / 3.0)
        lo = float(np.min(1.0 / np.maximum(a, c))) / (1.0 + self.roughness)
        hi = float(np.max(1.0 / np.minimum(a, c))) / (1.0 - self.roughness)
        return lo, hi

    def _nearest_bound(self, grid: Grid) -> float:
        """A bound of the Euclidean distance from any voxel of the grid to its nearest germ
        (from a grid of at most 48 points a side, plus half the diagonal of its cells)."""
        coarse = Grid(grid.domain, tuple(min(int(n), 48) for n in grid.shape))
        pts = coarse.center_points()
        margin = 0.5 * float(np.linalg.norm(coarse.spacing))
        if self.domain.periodic:
            lengths = np.asarray(self.domain.lengths, dtype=float)
            tree = cKDTree(np.mod(self.centers - self.domain.lower, lengths), boxsize=lengths)
            d0, _ = tree.query(np.mod(pts - self.domain.lower, lengths))
        else:
            d0, _ = cKDTree(self.centers).query(pts)
        return float(np.max(d0)) + margin

    def _radius_of(self, value: float) -> float:
        """The Euclidean distance beyond which no germ takes a value below ``value``."""
        lo, _ = self._factors()
        if self.growth == "laguerre":
            return math.sqrt(max(value + float(self.weights.max(initial=0.0)), 0.0)) / lo
        return max(value, 0.0) / lo

    def _evaluate(self, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        """The least values of the phases and of all, and the labels, at the voxels: the
        germs over a first radius (beyond the nearest germ of every voxel), then over the
        shell where they could still win, from the largest of the least values found."""
        key = (grid.shape, tuple(np.asarray(grid.domain.lower, dtype=float)),
               tuple(np.asarray(grid.spacing, dtype=float)))  # fmt: skip
        cached = getattr(self, "_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        shape = grid.shape
        best = np.full((self.n_phases + 1, *shape), np.inf)
        label = np.full(shape, -1, dtype=np.int64)
        if self.n_cells:
            args = ({"voronoi": 0, "johnson_mehl": 1, "laguerre": 2}[self.growth], self.centers,
                    self.axes, self.aspects, self.frames, self.roughness, self.modes,
                    self.times, self.weights, self.cell_phases)  # fmt: skip
            where = (np.asarray(grid.domain.lower, dtype=float),
                     np.asarray(grid.spacing, dtype=float), np.asarray(shape, dtype=np.int64),
                     np.asarray(self.domain.lengths, dtype=float), self.domain.periodic, best,
                     label)  # fmt: skip
            first = 1.5 * self._nearest_bound(grid)
            influence(*args, 0.0, first, *where)
            top = float(np.max(best[-1]))
            if self.reach is not None:
                top = min(top, self.reach)
            second = self._radius_of(top) * 1.0001 + 1e-12
            if second > first:
                influence(*args, first, second, *where)
        self._cache = (key, best, label)
        return best, label

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The class of each voxel (the index of its germ; the points beyond the reach:
        ``n_cells``)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        best, label = self._evaluate(grid)
        if self.reach is not None:
            label = np.where(best[-1] > self.reach, self.n_cells, label)
        return VoxelImage.from_grid(label.astype(np.int32), grid, name="cell",
                                    metadata=self.image_metadata())  # fmt: skip

    def _phase_image(self, best, label) -> np.ndarray:
        out = self.cell_phases[np.maximum(label, 0)]
        if self.reach is not None:
            out = np.where(best[-1] > self.reach, self.boundary_phase, out)
        return out.astype(np.uint8)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            best, label = self._evaluate(grid)
            return VoxelImage.from_grid(self._phase_image(best, label), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        best, label = self._evaluate(fine)
        ph = (self._phase_image(best, label) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def implicit_phases(self) -> list[int]:
        phases = set(range(self.n_phases)) & set(np.unique(self.cell_phases).tolist())
        if self.reach is not None:
            phases.add(self.boundary_phase)
        return sorted(phases) if phases else [0]

    @property
    def phase_names(self) -> dict[int, str]:
        names = {k: f"cells of phase {k}" for k in self.implicit_phases()}
        if self.reach is not None:
            names[self.boundary_phase] = "not reached (boundaries)"
        return names

    def _scale(self) -> float:
        if self.growth == "laguerre":  # a difference of squared distances
            spacing = (self.domain.volume / max(self.n_cells, 1)) ** (1.0 / 3.0)
            return 0.5 / spacing
        return 0.5

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        """Half the least value of the germs of the phase minus that of the others (negative
        in its cells, zero on their boundaries), and with a reach, ``reach - Z`` for the points
        not reached (a phase of their own, or merged into that of some cells)."""
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        best, _ = self._evaluate(grid)
        inf = np.full(grid.shape, np.inf)
        data = inf
        if phase < self.n_phases:  # cells of the phase
            own = best[phase]
            rival = np.min([best[q] for q in range(self.n_phases) if q != phase] + [inf], axis=0)
            with np.errstate(invalid="ignore"):
                data = own - rival
            if self.reach is not None:
                data = np.maximum(data, own - self.reach)
        if self.reach is not None and phase == self.boundary_phase:
            data = np.minimum(data, self.reach - best[-1])
        data = np.nan_to_num(data * self._scale(), nan=1e3, posinf=1e3, neginf=-1e3)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if self.implicit_phases() != [0, 1]:
            raise NotImplementedError(
                "function_tessellation: the functions of its phases (phase_level_set)"
            )
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def summary(self) -> dict:
        return {"n_cells": self.n_cells}

    def _geometry(self) -> dict:
        return {
            "centers": self.centers.tolist(),
            "axes": self.axes.tolist(),
            "aspects": self.aspects.tolist(),
            "frames": self.frames.tolist(),
            "times": self.times.tolist(),
            "weights": self.weights.tolist(),
            "cell_phases": self.cell_phases.tolist(),
            "growth": self.growth,
            "roughness": self.roughness,
            "modes": self.modes,
            "reach": self.reach,
            "boundary_phase": self.boundary_phase,
            "n_phases": self.n_phases,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["centers"], g["axes"], g["aspects"], g["frames"], g["times"],
                   g["weights"], g["cell_phases"], growth=g["growth"],
                   roughness=g["roughness"], modes=g["modes"], reach=g["reach"],
                   boundary_phase=g["boundary_phase"], n_phases=g["n_phases"],
                   **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class FunctionTessellation(Model):
    """Random tessellation built from a Boolean random function (Jeulin 2021, ch. 10): each
    point goes to the Poisson germ whose primary function is the least there, cones
    (Voronoi), cones raised by birth times (Johnson-Mehl) or paraboloids lowered by weights
    (Laguerre), in local metrics of their own (random spheroids) and with rough boundaries;
    a growth stopped at a level leaves thick boundaries."""

    name = "function_tessellation"
    phases: ClassVar[dict[int, str]] = {0: "cells of phase 0", 1: "cells of phase 1"}
    has_level_set: ClassVar[bool] = False
    count_label = "cells"

    intensity: float | None = param(None, doc="Germs per unit volume", unit="1/volume")
    n_cells: int | None = param(None, doc="Mean number of germs in the box (instead of "
                                "intensity)", kind="int")  # fmt: skip
    growth: str = param("voronoi", doc="voronoi (cones), johnson_mehl (cones raised by "
                        "birth times) or laguerre (paraboloids lowered by weights)",
                        kind="str")  # fmt: skip
    birth_time: float = param(
        1.0, doc="Johnson-Mehl: the births uniform on [0, birth_time] (unit speed)",
        unit="length",
    )  # fmt: skip
    radius: Distribution | None = param(
        None, doc="Laguerre: the radii R of the germs (power d^2 - R^2)", kind="distribution",
        unit="length",
    )  # fmt: skip
    aspect_ratio: Distribution = param(
        1.0, doc="Aspect ratio of the spheroidal local metric of each germ (1: Euclidean)",
        kind="distribution",
    )  # fmt: skip
    orientation: OrientationDistribution = param(
        Isotropic(), doc="Distribution of the axes of the local metrics", kind="orientation"
    )
    roughness: float = param(
        0.0, doc="Amplitude of the modulation of the radii in random directions (rough "
        "boundaries), below 1", kind="fraction",
    )  # fmt: skip
    modes: int = param(6, doc="Order of the modulation of the radii", kind="int")
    reach: float | None = param(
        None, doc="Level at which the growth stops: the points beyond, the boundary phase",
    )  # fmt: skip
    phase_fractions: tuple[float, ...] = param(
        (0.5, 0.5), doc="Probabilities of the phases of the cells", kind="floats"
    )
    boundary_phase: int | None = param(
        None, doc="Phase of the points not reached (default: after those of the cells)",
        kind="int",
    )  # fmt: skip

    def _validate(self) -> None:
        if (self.intensity is None) == (self.n_cells is None):
            raise ValueError("give exactly one of intensity or n_cells")
        if self.intensity is not None:
            check_positive(self.intensity, "intensity")
        else:
            check_positive(self.n_cells, "n_cells")
        if self.growth not in GROWTHS:
            raise ValueError(f"growth: one of {', '.join(GROWTHS)}, got {self.growth!r}")
        if self.growth == "laguerre" and self.radius is None:
            raise ValueError("growth laguerre: give the radius of the germs")
        check_positive(self.birth_time, "birth_time", allow_zero=True)
        check_fraction(self.roughness, "roughness", open_interval=False)
        if self.roughness >= 1.0:
            raise ValueError("roughness: below 1")
        if self.modes < 1:
            raise ValueError("modes: a positive integer")
        p = np.asarray(self.phase_fractions, dtype=float)
        if len(p) < 1 or np.any(p < 0) or abs(p.sum() - 1.0) > 1e-6:
            raise ValueError("phase_fractions: fractions summing to 1")
        if self.reach is not None and self.growth != "laguerre":
            check_positive(self.reach, "reach")

    @property
    def n_phases(self) -> int:
        return len(self.phase_fractions)

    @property
    def boundary(self) -> int:
        return self.n_phases if self.boundary_phase is None else int(self.boundary_phase)

    def active_phases(self) -> dict[int, str]:
        out = {k: f"cells of phase {k}" for k, p in enumerate(self.phase_fractions) if p > 0}
        if self.reach is not None:
            out[self.boundary] = "not reached (boundaries)"
        return out

    def theta(self, domain: Domain | None = None) -> float:
        if self.intensity is not None:
            return float(self.intensity)
        if domain is None:
            raise ValueError("function_tessellation: n_cells needs the domain")
        return float(self.n_cells) / domain.volume

    def _reached(self, level) -> np.ndarray:
        """``E[|{Z_k < level}|]`` at the levels, without the modulation (unit-volume metrics)."""
        z = np.asarray(level, dtype=float)
        ball = 4.0 / 3.0 * math.pi
        t = self.birth_time
        if self.growth == "voronoi" or (self.growth == "johnson_mehl" and t == 0.0):
            return ball * np.maximum(z, 0.0) ** 3
        if self.growth == "johnson_mehl":
            return ball * (np.maximum(z, 0.0) ** 4 - np.maximum(z - t, 0.0) ** 4) / (4.0 * t)
        r, w = self.radius.quadrature(96)
        w = np.asarray(w, dtype=float) / np.sum(w)
        r2 = np.asarray(r, dtype=float) ** 2
        return ball * np.sum(w * np.maximum(z[..., None] + r2, 0.0) ** 1.5, axis=-1)

    def mean_reached_volume(self, level: float) -> float:
        """``E[|{Z_k < level}|]``: the mean volume a germ reaches at the level (10.4.3)."""
        m2, _ = modulation_moments(int(self.modes))
        return float((1.0 + 3.0 * self.roughness**2 * m2) * self._reached(level))

    def _margin(self, theta: float) -> float:
        """A distance from the box beyond which a germ owns none of its points but with a
        probability below ``e^-30`` a point: the level ``z`` of ``θ E|{Z < z}| = 30``, above
        the least value at a point with that probability, and the Euclidean distance at which
        every function exceeds it (over the least stretch of the metrics)."""
        wmax = float(self.radius.upper()) ** 2 if self.growth == "laguerre" else 0.0
        lo, hi = -wmax, 1.0
        while theta * self.mean_reached_volume(hi) < 30.0:
            lo, hi = hi, 2.0 * hi
        z = brentq(lambda v: theta * self.mean_reached_volume(v) - 30.0, lo, hi)
        q = np.asarray(self.aspect_ratio.quadrature(64)[0], dtype=float)
        q = np.append(q, float(self.aspect_ratio.upper()))
        stretch = float(np.min(np.minimum(q ** (-2.0 / 3.0), q ** (1.0 / 3.0)))) / (
            1.0 + self.roughness
        )
        return (math.sqrt(z + wmax) if self.growth == "laguerre" else z) / stretch

    def unreached_fraction(self, domain: Domain | None = None) -> float:
        """The fraction of the points that no germ reaches: ``exp(-θ E[|{Z_k < reach}|])``."""
        if self.reach is None:
            return 0.0
        return math.exp(-self.theta(domain) * self.mean_reached_volume(self.reach))

    def _metrics(self, rng, n: int):
        """``n`` primary functions: the axes and aspect ratios of their metrics, their birth
        times and weights."""
        aspects = self.aspect_ratio.sample(rng, n)
        axes = self.orientation.sample(rng, n).reshape(n, 3)
        times = (rng.uniform(0.0, self.birth_time, n) if self.growth == "johnson_mehl"
                 else np.zeros(n))  # fmt: skip
        weights = (self.radius.sample(rng, n) ** 2 if self.growth == "laguerre"
                   else np.zeros(n))  # fmt: skip
        return axes, aspects, times, weights

    def _scalar_nodes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Nodes and probabilities of the birth times (Johnson-Mehl) or squared radii
        (Laguerre) of the functions."""
        if self.growth == "johnson_mehl" and self.birth_time > 0.0:
            x, w = np.polynomial.legendre.leggauss(n)
            return 0.5 * self.birth_time * (x + 1.0), 0.5 * w
        if self.growth == "laguerre":
            r, w = self.radius.quadrature(n)
            return np.asarray(r, dtype=float) ** 2, np.asarray(w, dtype=float) / np.sum(w)
        return np.zeros(1), np.ones(1)

    def _value(self, d, s):
        """``Z`` at the distance ``d`` of a function of time or squared radius ``s``."""
        if self.growth == "voronoi":
            return d
        if self.growth == "johnson_mehl":
            return d + s
        return d * d - s

    def _radius(self, z, s):
        """The radius of ``{Z < z}`` in its metric."""
        if self.growth == "voronoi":
            return np.maximum(z, 0.0)
        if self.growth == "johnson_mehl":
            return np.maximum(z - s, 0.0)
        return np.sqrt(np.maximum(z + s, 0.0))

    def _two_point(self, h, domain, samples: int, seed: int) -> tuple[float, float]:
        """``P(x, x + h in the same class)`` and ``P(neither reached)`` (see
        ``same_class_probability``)."""
        from scipy.interpolate import RegularGridInterpolator

        from morphogen.models.random_functions import _ball_lens

        if self.roughness:
            raise NotImplementedError("two-point probabilities: without roughness")
        theta = self.theta(domain)
        rng = np.random.default_rng(seed)
        hv = np.asarray(h, dtype=float)
        hv = np.array([0.0, 0.0, float(hv)]) if hv.ndim == 0 else hv.reshape(3)
        nodes, probs = self._scalar_nodes(16)

        def functions(n):  # |h| in drawn metrics, times or weights on the nodes, weights
            axes, q, _, _ = self._metrics(rng, n)
            t = (axes @ hv)[:, None] * axes
            v = q[:, None] ** (1.0 / 3.0) * (hv - t) + q[:, None] ** (-2.0 / 3.0) * t
            idx = np.arange(n) % len(nodes)
            weight = probs[idx] / np.bincount(idx, minlength=len(nodes))[idx]
            return np.linalg.norm(v, axis=1), nodes[idx], weight

        ak, sk, pk = functions(samples)  # the functions k of the classes
        dl, sl, pl = functions(256)  # the functions l of the flowers
        r0 = (40.0 / (theta * 4.0 / 3.0 * math.pi)) ** (1.0 / 3.0)  # θ|B(r0)| = 40
        smax = float(np.max(nodes))
        if self.growth == "voronoi":
            rmax, lo, hi = r0, 0.0, r0
        elif self.growth == "johnson_mehl":
            rmax, lo, hi = r0 + smax, 0.0, r0 + smax
        else:
            rmax, lo, hi = math.sqrt(r0 * r0 + smax), -smax, r0 * r0

        def to_z(y):  # the values from ζ, uniform in the distance (Laguerre: squared)
            return y * y + lo if self.growth == "laguerre" else y + lo

        def to_y(z):
            z = np.maximum(np.clip(z, lo, hi) - lo, 0.0)
            return np.sqrt(z) if self.growth == "laguerre" else z

        def union(z1, z2):  # E_l |B_l(x, z1) ∪ B_l(x + h, z2)|
            lens = np.zeros(np.broadcast(z1, z2).shape)
            for j in range(len(dl)):
                lens += pl[j] * _ball_lens(dl[j], self._radius(z1, sl[j]),
                                           self._radius(z2, sl[j]))  # fmt: skip
            return self._reached(z1) + self._reached(z2) - lens

        # tabulated in the sum and the difference of the ζ, symmetric: the kink of the lens
        # (the smaller ball inside at h = 0) on the boundary of the table
        top = float(to_y(hi))
        sig, tau = np.linspace(0.0, 2.0 * top, 257), top * np.linspace(0.0, 1.0, 129) ** 2
        gs, gt = np.meshgrid(sig, tau, indexing="ij")
        table = RegularGridInterpolator((sig, tau), union(to_z((gs + gt) / 2), to_z((gs - gt) / 2)))
        # y = x - A_k^{-1} r u: r on [0, r_k], the cosine c of u with A_k h on [-1, c_k(r)],
        # r_k and c_k the bounds of the points of both values below the reach (none: rmax, 1)
        x, wx = np.polynomial.legendre.leggauss(40)
        xc, wxc = np.polynomial.legendre.leggauss(16)
        a = ak[:, None]
        if self.reach is None:
            rk = np.full(samples, rmax)
        else:
            if self.growth == "voronoi":
                reach = np.full(samples, self.reach)
            elif self.growth == "johnson_mehl":
                reach = np.maximum(self.reach - sk, 0.0)
            else:
                reach = np.sqrt(np.maximum(self.reach + sk, 0.0))
            rk = np.minimum(rmax, reach)
        r = 0.5 * rk[:, None] * (x + 1.0)
        wr = 0.5 * rk[:, None] * wx * r * r  # r^2 dr
        if self.reach is None:
            ck = np.ones(r.shape)
        else:
            d2max = reach[:, None] ** 2
            with np.errstate(divide="ignore", invalid="ignore"):
                ck = (d2max - a * a - r * r) / (2.0 * a * r)
            ck = np.clip(np.where(a * r > 0, ck, np.where(a * a + r * r < d2max, 1.0, -1.0)),
                         -1.0, 1.0)  # fmt: skip
        half = 0.5 * (ck[:, None, :] + 1.0)
        c = half * (xc[None, :, None] + 1.0) - 1.0
        wc = half * wxc[None, :, None]
        d2 = np.sqrt(np.maximum(a[:, :, None] ** 2 + r[:, None, :] ** 2
                                + 2.0 * a[:, :, None] * r[:, None, :] * c, 0.0))  # fmt: skip
        z1 = np.broadcast_to(self._value(r[:, None, :], sk[:, None, None]), d2.shape)
        z2 = self._value(d2, sk[:, None, None])
        y1, y2 = to_y(z1), to_y(z2)
        f = np.exp(-theta * table((y1 + y2, np.abs(y1 - y2))))
        same = float(theta * 2.0 * math.pi * np.einsum("k,kcr,kcr,kr->", pk, f, wc, wr))
        neither = 0.0
        if self.reach is not None:
            neither = math.exp(-theta * float(union(np.array(self.reach), np.array(self.reach))))
        return same, neither

    def same_class_probability(self, h, domain: Domain | None = None, samples: int = 4096,
                               seed: int = 0) -> float:  # fmt: skip
        """``P(x, x + h in the same class)`` (10.7, 10.21): ``θ ∫ E_k exp(-θ E_l |B_l(x, z_1) ∪
        B_l(x + h, z_2)|) dy`` over the germ ``y`` of the class and its function ``k``, ``z_i =
        Z_k(x_i - y)`` (both below the reach, if any), ``B_l(c, z)`` the germs whose function
        ``l`` is below ``z`` at ``c`` (the flower of §10.4.1): two ellipsoids of the metric of
        ``l`` of volumes ``E|{Z_l < z}|``, less their lens averaged over 256 functions ``l``,
        tabulated in ``(z_1, z_2)``. ``y = x - A_k^{-1} r u`` in the metric of ``k`` (of unit
        determinant): ``z_2`` depends on ``r`` and on the cosine of ``u`` with ``A_k h``, both
        integrated by Gauss-Legendre (40 and 16 nodes); the times (Johnson-Mehl) or radii
        (Laguerre) on 16 nodes of their laws, the axes and aspect ratios drawn (``samples``
        functions ``k``). ``h``: a distance along ``z`` or a vector. Without roughness."""
        return self._two_point(h, domain, samples, seed)[0]

    def phase_covariance(self, h, phase: int = 1, domain: Domain | None = None,
                         samples: int = 4096, seed: int = 0) -> float:  # fmt: skip
        """``P(x, x + h in the phase)``: ``p P_s + p^2 (P_r - P_s)``, ``P_s`` the probability of
        the same class, ``P_r = 1 - 2q + P_0`` that both are reached (``q`` the unreached
        fraction, ``P_0 = exp(-θ E|B(x, reach) ∪ B(x + h, reach)|)`` that neither is), the
        classes of independent phases of probabilities ``p``; for the boundary phase, plus
        ``P_0 + 2 p (q - P_0)``."""
        phase = int(phase)
        p = float(self.phase_fractions[phase]) if phase < self.n_phases else 0.0
        same, neither = self._two_point(h, domain, samples, seed)
        q = self.unreached_fraction(domain)
        out = p * same + p * p * (1.0 - 2.0 * q + neither - same)
        if self.reach is not None and phase == self.boundary:
            out += neither + 2.0 * p * (q - neither)
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> InfluenceTessellation:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        theta = self.theta(domain)
        window = domain if domain.periodic else domain.dilated(self._margin(theta))
        n = int(rng.poisson(theta * window.volume))
        centers = window.lower + rng.random((n, 3)) * window.lengths
        axes, aspects, times, weights = self._metrics(rng, n)
        frames = Rotation.random(n, random_state=rng).as_matrix() if n else np.zeros((0, 3, 3))
        p = np.asarray(self.phase_fractions, dtype=float)
        cell_phases = rng.choice(len(p), size=n, p=p / p.sum())
        return InfluenceTessellation(
            domain, centers, axes, aspects, frames, times, weights, cell_phases,
            growth=self.growth, roughness=self.roughness, modes=self.modes, reach=self.reach,
            boundary_phase=self.boundary, n_phases=self.n_phases, model=self, seed=seed_info,
        )  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return self.theta(domain) * domain.volume

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.intensity is not None or domain is not None:
            theta = self.theta(domain)
            out["intensity"] = theta
            out["mean_cell_volume"] = 1.0 / theta
            q = self.unreached_fraction(domain)
            for k, p in enumerate(self.phase_fractions):
                out[f"phase_fraction_{k}"] = (1.0 - q) * float(p)
            if self.reach is not None:
                out["unreached_fraction"] = q
        return out
