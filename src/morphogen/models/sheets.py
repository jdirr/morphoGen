"""Rough sheets: the surface of a sheet changed by impacts or by the rolls that press it
(Jeulin 2021, exercise 15.12.4, p. 554-555, and §9.10.2, p. 291-292).

The sheet is the phase 1, below its surface ``z < z0 + s(x, y)``; the height ``s`` is a random
function of the plane:

* **Indentation** (exercise 15.12.4): droplets or tools hitting the surface at the Poisson
  points of the plane (intensity ``θ``) remove matter under them and deposit it around: a
  dilution random function ``s(x) = a Σ_k Z'(|x - x_k| / R)`` whose primary function has a
  negative core and a positive rim, of zero integral (the volume is conserved):

  - ``difference``: ``Z'(u) = exp(-u^2) - 2 exp(-2 u^2)``;
  - ``hat``: ``Z'(u) = (u^2 - 1) exp(-u^2)``.

  Its mean is zero and its centred covariance ``C(h) = θ a^2 R^2 g(|h| / R)``, ``g`` the
  transitive covariogram of ``Z'`` in the plane (15.10 with these functions):
  ``g(s) = (π/6) (6 e^{-s^2} - 8 e^{-2 s^2/3} + 3 e^{-s^2/2})`` and ``(π/32) (8 + s^4 - 8 s^2)
  e^{-s^2/2}``, ``C(0) = θ a^2 R^2 π/6`` and ``π/4``. Both covariances become negative (a
  hole effect) and their integral range is zero, since ``∫ Z' = 0``.

* **Roughness transfer by rolling** (§9.10.2): the roll is a Boolean random function of
  peaks ``P(x) = ∨_k h_k (1 - (|x - x_k| / w_k)^α)^+`` on Poisson points; it presses the
  sheet by increments of penetration. At each increment the peaks that meet the sheet push
  its surface down to theirs (``s = min(s, H - d - P)``, ``H`` the highest possible peak,
  ``d`` the penetration), and the volume each one removes rises in a rim about its
  indentation, the plastic flow of the metal: at the distance ``r`` from the boundary of the
  indentation, ``B(r) = k r exp(-β r^2)`` (9.33), ``k`` such that the volume is conserved,
  the displacements of neighbouring indentations added. The book determines the law of
  ``β`` from punching tests that it does not give; here the crest of the rim of an
  indentation of equivalent radius ``a`` (``π a^2`` its area) lies at ``c a``, ``β = 1 /
  (2 c^2 a^2)``, ``c`` the parameter ``rim_width``. Rims that rise under the roll are pressed
  again at the next increment, and a few last passes at the final penetration
  (``relaxations``) leave them where the roll is not. The process is computed on a lattice
  of the plane (periodic along ``x`` and ``y``), whose heights the structure interpolates.
  Without rims, the fraction of the sheet in contact is that the roll reaches,
  ``1 - F(H - d)``, ``F(z) = exp(-θ E[π w^2 ((1 - z/h)^+)^{2/α}])`` the law of the
  Boolean random function (9.6); the rims raise it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Constant, Distribution, Uniform
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng

#: The primary functions of the indentations (exercise 15.12.4).
PROFILES = ("difference", "hat")
#: The reach of the primary functions of the indentations, in units of ``R`` (``e^-20``).
REACH = 4.5


def indentation_profile(profile: str, u) -> np.ndarray:
    """``Z'(u)``: ``exp(-u^2) - 2 exp(-2u^2)`` (``difference``) or ``(u^2 - 1) exp(-u^2)``
    (``hat``), ``u`` the distance to the impact over ``R``."""
    t = np.asarray(u, dtype=float) ** 2
    if profile == "difference":
        return np.exp(-t) - 2.0 * np.exp(-2.0 * t)
    return (t - 1.0) * np.exp(-t)


def _profile_slope(profile: str, t) -> np.ndarray:
    """``dZ'/d(u^2)`` at ``t = u^2``."""
    if profile == "difference":
        return -np.exp(-t) + 4.0 * np.exp(-2.0 * t)
    return (2.0 - t) * np.exp(-t)


def indentation_covariogram(profile: str, s) -> np.ndarray:
    """``g(s) = ∫ Z'(x) Z'(x + s) dx`` in the plane, ``Z'`` of unit radius (exercise
    15.12.4): ``(π/6)(6 e^{-s^2} - 8 e^{-2s^2/3} + 3 e^{-s^2/2})`` and ``(π/32)(8 + s^4 -
    8 s^2) e^{-s^2/2}``."""
    s2 = np.asarray(s, dtype=float) ** 2
    if profile == "difference":
        return math.pi / 6.0 * (6.0 * np.exp(-s2) - 8.0 * np.exp(-2.0 * s2 / 3.0)
                                + 3.0 * np.exp(-0.5 * s2))  # fmt: skip
    return math.pi / 32.0 * (8.0 + s2 * s2 - 8.0 * s2) * np.exp(-0.5 * s2)


@register_kind
class SheetSurface(Microstructure):
    """A sheet below the surface ``z < base + s(x, y)``: ``s`` a sum of primary functions on
    impacts (``impacts``), or heights on a lattice of the plane of the box, periodic along
    ``x`` and ``y`` and interpolated bilinearly (``heights``)."""

    kind = "sheet_surface"
    pointwise = True  # its height at the (x, y) of any point

    def __init__(self, domain: Domain, base: float, *, impacts=None, profile: str = "difference",
                 scale: float = 1.0, amplitude: float = 1.0, heights=None,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.base = float(base)
        self.profile = str(profile)
        self.scale = float(scale)
        self.amplitude = float(amplitude)
        self.impacts = None
        self.heights = None
        if heights is not None:
            self.heights = np.ascontiguousarray(heights, dtype=float)
            if self.heights.ndim != 2:
                raise ValueError("heights: a lattice (nx, ny) of the plane of the box")
        else:
            self.impacts = np.ascontiguousarray(
                impacts if impacts is not None else np.empty((0, 2)), dtype=float
            ).reshape(-1, 2)
            self._tree = cKDTree(self.impacts) if len(self.impacts) else None

    # -- the height -------------------------------------------------------------------------

    def _lattice(self, xy):
        nx, ny = self.heights.shape
        lo = self.domain.lower[:2]
        h = self.domain.lengths[:2] / np.array([nx, ny])
        u = (xy[:, 0] - lo[0]) / h[0] - 0.5
        v = (xy[:, 1] - lo[1]) / h[1] - 0.5
        i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fu, fv = u - i0, v - j0
        i0, j0 = np.mod(i0, nx), np.mod(j0, ny)
        i1, j1 = np.mod(i0 + 1, nx), np.mod(j0 + 1, ny)
        s = self.heights
        return s[i0, j0], s[i1, j0], s[i0, j1], s[i1, j1], fu, fv, h

    def _impacts(self, xy):
        """The terms of the impacts within reach of each point: their indices and the
        squared distances over ``R^2``."""
        reach = REACH * self.scale
        tree = cKDTree(xy)
        rows, cols = [], []
        for k, near in enumerate(tree.query_ball_point(self.impacts, reach)):
            if near:
                rows.append(np.asarray(near, dtype=np.int64))
                cols.append(np.full(len(near), k, dtype=np.int64))
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return np.concatenate(rows), np.concatenate(cols)

    def height_at(self, xy) -> np.ndarray:
        """The height ``s`` of the surface at points ``(x, y)``."""
        xy = np.ascontiguousarray(xy, dtype=float).reshape(-1, 2)
        if self.heights is not None:
            a, b, c, d, fu, fv, _ = self._lattice(xy)
            return (1 - fu) * (1 - fv) * a + fu * (1 - fv) * b + (1 - fu) * fv * c + fu * fv * d
        out = np.zeros(len(xy))
        if self._tree is None or not len(xy):
            return out
        p, k = self._impacts(xy)
        if len(p):
            t = np.sum((xy[p] - self.impacts[k]) ** 2, axis=1) / self.scale**2
            np.add.at(out, p, indentation_profile(self.profile, np.sqrt(t)))
        return self.amplitude * out

    def slope_at(self, xy) -> np.ndarray:
        """The gradient of the height at points ``(x, y)`` (exact for the impacts; that of
        the bilinear interpolation for the lattice)."""
        xy = np.ascontiguousarray(xy, dtype=float).reshape(-1, 2)
        out = np.zeros((len(xy), 2))
        if self.heights is not None:
            a, b, c, d, fu, fv, h = self._lattice(xy)
            out[:, 0] = ((1 - fv) * (b - a) + fv * (d - c)) / h[0]
            out[:, 1] = ((1 - fu) * (c - a) + fu * (d - b)) / h[1]
            return out
        if self._tree is None or not len(xy):
            return out
        p, k = self._impacts(xy)
        if len(p):
            delta = xy[p] - self.impacts[k]
            t = np.sum(delta**2, axis=1) / self.scale**2
            g = (2.0 * self.amplitude / self.scale**2) * _profile_slope(self.profile, t)
            np.add.at(out, p, g[:, None] * delta)
        return out

    def height_map(self, shape=None) -> np.ndarray:
        """The heights on a grid ``(nx, ny)`` of the face ``z`` of the box (by default that of
        the lattice, or 128 along ``x``)."""
        if shape is None:
            if self.heights is not None:
                return self.heights.copy()
            n = 128
            shape = (n, max(1, round(n * self.domain.lengths[1] / self.domain.lengths[0])))
        nx, ny = int(shape[0]), int(shape[1])
        lo, size = self.domain.lower, self.domain.lengths
        x = lo[0] + (np.arange(nx) + 0.5) * size[0] / nx
        y = lo[1] + (np.arange(ny) + 0.5) * size[1] / ny
        xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
        return self.height_at(xy).reshape(nx, ny)

    # -- the structure ------------------------------------------------------------------------

    def _columns(self, grid: Grid):
        cx, cy, cz = (grid.centers(a) for a in range(3))
        xy = np.stack(np.meshgrid(cx, cy, indexing="ij"), axis=-1).reshape(-1, 2)
        return xy, cz

    def contains(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        return pts[:, 2] < self.base + self.height_at(pts[:, :2])

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """``(z - base - s) / sqrt(1 + |∇s|^2)``: the vertical distance to the surface over
        the secant of its slope, the distance to its tangent plane."""
        if not np.isfinite(reach):
            reach = 0.1 * float(self.domain.lengths.min())
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        s = self.height_at(pts[:, :2])
        g = self.slope_at(pts[:, :2])
        value = (pts[:, 2] - self.base - s) / np.sqrt(1.0 + np.sum(g * g, axis=1))
        return np.clip(value, -reach, reach)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        target = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        xy, cz = self._columns(target)
        s = self.height_at(xy).reshape(target.shape[0], target.shape[1])
        inside = cz[None, None, :] < self.base + s[:, :, None]
        if ss == 1:
            return VoxelImage.from_grid(inside.astype(np.uint8), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        nx, ny, nz = grid.shape
        data = (
            inside.astype(np.float32)
            .reshape(nx, ss, ny, ss, nz, ss)
            .mean(axis=(1, 3, 5), dtype=np.float32)
        )
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max())
        xy, cz = self._columns(grid)
        nx, ny = grid.shape[0], grid.shape[1]
        s = self.height_at(xy).reshape(nx, ny)
        g = self.slope_at(xy).reshape(nx, ny, 2)
        norm = np.sqrt(1.0 + np.sum(g * g, axis=2))
        data = (cz[None, None, :] - self.base - s[:, :, None]) / norm[:, :, None]
        return VoxelImage.from_grid(np.clip(data, -band, band).astype(np.float32), grid,
                                    name="level_set", metadata=self.image_metadata())  # fmt: skip

    def summary(self) -> dict:
        if self.heights is not None:
            return {"lattice": list(self.heights.shape),
                    "mean_height": float(self.heights.mean()),
                    "rms_height": float(self.heights.std())}  # fmt: skip
        return {"n_impacts": len(self.impacts)}

    def _geometry(self) -> dict:
        out = {"base": self.base, "profile": self.profile, "scale": self.scale,
               "amplitude": self.amplitude}  # fmt: skip
        if self.heights is not None:
            out["heights"] = self.heights.tolist()
        else:
            out["impacts"] = self.impacts.tolist()
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["base"], impacts=g.get("impacts"), profile=g["profile"],
                   scale=g["scale"], amplitude=g["amplitude"], heights=g.get("heights"),
                   **kwargs)  # fmt: skip


def _base(domain: Domain, level: float) -> float:
    return float(domain.lower[2] + level * domain.lengths[2])


@register
@dataclass(frozen=True)
class SheetIndentation(Model):
    """A sheet whose surface is changed by impacts at random (Jeulin 2021, exercise
    15.12.4: plasma spraying, peening): a dilution random function of the plane whose primary
    function, of zero integral, removes matter under each impact and deposits it about it;
    the mean, covariance (a hole effect, a zero integral range) and cumulants of the
    height in closed form."""

    name = "sheet_indentation"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "air", 1: "sheet"}
    count_label = "impacts"
    supports_periodic: ClassVar[bool] = False

    intensity: float = param(0.3, doc="Impacts per unit area of the surface", unit="1/area")
    radius: float = param(1.0, doc="Scale R of the primary functions (the core of an "
                          "impact)", unit="length")  # fmt: skip
    amplitude: float = param(0.4, doc="Height a of the primary functions (the depth of a "
                             "lone impact)", unit="length")  # fmt: skip
    profile: str = param("difference", doc="difference: exp(-u²) - 2 exp(-2u²); hat: (u² - "
                         "1) exp(-u²), u the distance over R", kind="str")  # fmt: skip
    level: float = param(0.5, doc="Mean height of the surface in the box (a fraction of its "
                         "height)", kind="fraction")  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.intensity, "intensity")
        check_positive(self.radius, "radius")
        check_positive(self.amplitude, "amplitude")
        check_fraction(self.level, "level")
        if self.profile not in PROFILES:
            raise ValueError(f"profile: one of {', '.join(PROFILES)}, got {self.profile!r}")

    def covariance(self, h) -> np.ndarray:
        """The centred covariance of the height, ``C(h) = θ a^2 R^2 g(|h| / R)``."""
        h = np.abs(np.asarray(h, dtype=float))
        return (self.intensity * self.amplitude**2 * self.radius**2
                * indentation_covariogram(self.profile, h / self.radius))  # fmt: skip

    def cumulant(self, order: int) -> float:
        """The cumulant of order ``n`` of the height, ``θ a^n R^2 2π ∫ Z'(u)^n u du`` (the
        cumulants of a dilution random function, 15.7): the mean (zero), the variance, the
        third..."""
        u, w = np.polynomial.legendre.leggauss(256)
        u = 0.5 * REACH * 2.0 * (u + 1.0)  # [0, 2 REACH]
        w = 0.5 * REACH * 2.0 * w
        f = indentation_profile(self.profile, u) ** int(order)
        integral = 2.0 * math.pi * float(np.sum(w * f * u))
        return self.intensity * self.amplitude ** int(order) * self.radius**2 * integral

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        variance = float(self.covariance(0.0))
        out = {"mean_height": 0.0, "height_variance": variance,
               "height_skewness": self.cumulant(3) / variance**1.5,
               "integral_range": 0.0}  # fmt: skip
        if domain is not None:
            out["volume_fraction"] = float(self.level)
        return out

    def expected_count(self, domain: Domain) -> float:
        return self.intensity * float(domain.lengths[0] * domain.lengths[1])

    def generate(self, domain: Domain, seed: SeedLike = None) -> SheetSurface:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        margin = REACH * self.radius
        lo = domain.lower[:2] - margin
        size = domain.lengths[:2] + 2.0 * margin
        n = int(rng.poisson(self.intensity * float(size[0] * size[1])))
        impacts = lo + rng.random((n, 2)) * size
        return SheetSurface(domain, _base(domain, self.level), impacts=impacts,
                            profile=self.profile, scale=self.radius, amplitude=self.amplitude,
                            model=self, seed=seed_info)  # fmt: skip


def _wrap_window(lo: int, size: int, n: int) -> np.ndarray:
    return np.mod(np.arange(lo, lo + size), n)


@register
@dataclass(frozen=True)
class RoughnessTransfer(Model):
    """A steel sheet whose roughness is transferred from the roll that presses it (Jeulin 2021,
    §9.10.2: the skin pass): the peaks of the roll, a Boolean random function, indent the
    sheet by increments, and the volume they push down rises in rims about the indentations
    (9.33), so that the volume of the sheet is conserved; computed on a lattice of the plane."""

    name = "roughness_transfer"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "air", 1: "sheet"}
    count_label = "peaks"
    supports_periodic: ClassVar[bool] = False

    peak_intensity: float = param(0.15, doc="Peaks of the roll per unit area",
                                  unit="1/area")  # fmt: skip
    peak_radius: Distribution = param(Constant(1.5), doc="Radius w of the peaks of the roll",
                                      kind="distribution", unit="length")  # fmt: skip
    peak_height: Distribution = param(Uniform(0.2, 0.6), doc="Height h of the peaks of the "
                                      "roll", kind="distribution", unit="length")  # fmt: skip
    exponent: float = param(2.0, doc="Profile h (1 - (d/w)^α) of the peaks (α = 2: "
                            "paraboloids)")  # fmt: skip
    depth: float = param(0.2, doc="Penetration of the roll from the top of its highest "
                         "possible peak", unit="length")  # fmt: skip
    increments: int = param(8, doc="Increments of the penetration", kind="int")
    rim_width: float = param(0.5, doc="Crest of the rims, at this fraction of the equivalent "
                             "radius of their indentation")  # fmt: skip
    relaxations: int = param(4, doc="Last passes at the final penetration, pressing the "
                             "rims that rise under the roll", kind="int")  # fmt: skip
    resolution: int = param(128, doc="Cells of the lattice of the sheet along x", kind="int")
    level: float = param(0.5, doc="Mean height of the surface in the box (a fraction of its "
                         "height)", kind="fraction")  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.peak_intensity, "peak_intensity")
        check_positive(self.exponent, "exponent")
        check_positive(self.depth, "depth")
        check_positive(self.rim_width, "rim_width")
        check_fraction(self.level, "level")
        if self.increments < 1:
            raise ValueError("increments: a positive integer")
        if self.relaxations < 0:
            raise ValueError("relaxations: zero or a positive integer")
        if self.resolution < 8:
            raise ValueError("resolution: at least 8 cells")

    # -- the roll -----------------------------------------------------------------------------

    def roll_distribution(self, z) -> np.ndarray:
        """``F(z) = P(P(x) < z) = exp(-θ E[π w^2 ((1 - z/h)^+)^{2/α}])``, the law of the
        Boolean random function of the peaks (9.6)."""
        z = np.atleast_1d(np.asarray(z, dtype=float))
        hw, hp = self.peak_height.quadrature(64)
        ww, wp = self.peak_radius.quadrature(32)
        hw, ww = np.asarray(hw, dtype=float), np.asarray(ww, dtype=float)
        hp, wp = np.asarray(hp, dtype=float) / np.sum(hp), np.asarray(wp, dtype=float) / np.sum(wp)
        w2 = float(np.sum(wp * ww * ww))
        frac = np.clip(1.0 - z[:, None] / hw[None, :], 0.0, None) ** (2.0 / self.exponent)
        area = math.pi * w2 * np.sum(hp[None, :] * frac, axis=1)
        return np.where(z > 0.0, np.exp(-self.peak_intensity * area), 0.0)

    def contact_fraction(self, depth: float | None = None) -> float:
        """The fraction of the sheet the roll reaches at the penetration ``depth`` without the
        rims, ``1 - F(H - d)``; the rims raise it."""
        d = self.depth if depth is None else float(depth)
        top = float(self.peak_height.upper())
        return float(1.0 - self.roll_distribution(top - d)[0])

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {"mean_height": 0.0, "contact_fraction_without_rims": self.contact_fraction()}
        if domain is not None:
            out["volume_fraction"] = float(self.level)
        return out

    def expected_count(self, domain: Domain) -> float:
        return self.peak_intensity * float(domain.lengths[0] * domain.lengths[1])

    def _lattice(self, domain: Domain):
        nx = int(self.resolution)
        ny = max(1, round(nx * float(domain.lengths[1] / domain.lengths[0])))
        return nx, ny, float(domain.lengths[0]) / nx, float(domain.lengths[1]) / ny

    def roll(self, domain: Domain, rng) -> tuple[np.ndarray, np.ndarray]:
        """The peaks of the roll on the lattice of the sheet: their Boolean random function
        ``P`` and the index of the peak that gives it its value (-1 where none)."""
        nx, ny, hx, hy = self._lattice(domain)
        lx, ly = float(domain.lengths[0]), float(domain.lengths[1])
        n = int(rng.poisson(self.peak_intensity * lx * ly))
        centres = rng.random((n, 2)) * np.array([lx, ly])
        w = self.peak_radius.sample(rng, n)
        h = self.peak_height.sample(rng, n)
        top = np.zeros((nx, ny))
        label = np.full((nx, ny), -1, dtype=np.int64)
        xc = (np.arange(nx) + 0.5) * hx
        yc = (np.arange(ny) + 0.5) * hy
        for k in range(n):
            ri, rj = math.ceil(w[k] / hx) + 1, math.ceil(w[k] / hy) + 1
            i0, j0 = int(centres[k, 0] / hx), int(centres[k, 1] / hy)
            ii = _wrap_window(i0 - ri, 2 * ri + 1, nx)
            jj = _wrap_window(j0 - rj, 2 * rj + 1, ny)
            dx = xc[ii] - centres[k, 0]
            dy = yc[jj] - centres[k, 1]
            dx -= lx * np.round(dx / lx)
            dy -= ly * np.round(dy / ly)
            d = np.sqrt(dx[:, None] ** 2 + dy[None, :] ** 2) / w[k]
            v = h[k] * np.clip(1.0 - d**self.exponent, 0.0, None)
            block = np.ix_(ii, jj)
            better = v > top[block]
            top[block] = np.where(better, v, top[block])
            label[block] = np.where(better, k, label[block])
        return top, label

    def transfer(self, domain: Domain, rng) -> tuple[np.ndarray, dict]:
        """The heights of the sheet after the rolling, and a record of the process (the
        volume pushed, the contact, the largest overlap left under the roll)."""
        nx, ny, hx, hy = self._lattice(domain)
        cell = hx * hy
        peaks, label = self.roll(domain, rng)
        top = float(self.peak_height.upper())
        s = np.zeros((nx, ny))
        pushed = 0.0
        contact = np.zeros((nx, ny), dtype=bool)
        steps = int(self.increments) + int(self.relaxations)
        for step in range(1, steps + 1):
            d = self.depth * min(step, self.increments) / self.increments
            roll = top - d - peaks
            excess = s - roll
            touch = excess > 1e-12
            if not touch.any():
                continue
            contact = touch | (excess > -1e-12)
            groups = np.where(touch, label, -2)
            free = touch & (label < 0)  # rims risen under the roll where it has no peak
            if free.any():
                lab, _ = ndimage.label(free)
                groups = np.where(free, label.max() + lab, groups)
            volumes = np.bincount(np.where(touch, groups, 0).ravel() + 1,
                                  weights=np.where(touch, excess, 0.0).ravel())  # fmt: skip
            s = np.where(touch, roll, s)
            for g in np.flatnonzero(volumes[1:] > 0.0):
                volume = float(volumes[g + 1]) * cell
                pushed += volume
                self._rim(s, groups == g, contact, volume, hx, hy)
        overlap = float(np.max(s - (top - self.depth - peaks)))
        return s, {"pushed_volume": pushed, "contact_fraction": float(contact.mean()),
                   "largest_overlap": max(overlap, 0.0), "n_peaks": int(label.max() + 1),
                   "roll": peaks}  # fmt: skip

    def _rim(self, s, zone, contact, volume, hx, hy) -> None:
        """Raise the rim of an indentation ``zone`` by ``volume``, ``B(r) = k r exp(-β r^2)``
        about it, on the points not in contact with the roll (periodic lattice)."""
        nx, ny = s.shape
        ii, jj = np.nonzero(zone)
        area = len(ii) * hx * hy
        radius = math.sqrt(area / math.pi)
        crest = self.rim_width * max(radius, 0.5 * min(hx, hy))
        beta = 1.0 / (2.0 * crest * crest)
        for spread in (1.0, 2.0, 4.0):
            reach = 3.0 * spread / math.sqrt(beta)
            # the zone unwrapped about its first point, and a window about it
            ui = ii - nx * np.round((ii - ii[0]) / nx).astype(np.int64)
            uj = jj - ny * np.round((jj - jj[0]) / ny).astype(np.int64)
            pi, pj = math.ceil(reach / hx) + 1, math.ceil(reach / hy) + 1
            i0, j0 = int(ui.min()) - pi, int(uj.min()) - pj
            wi = min(int(ui.max()) - int(ui.min()) + 2 * pi + 1, nx)
            wj = min(int(uj.max()) - int(uj.min()) + 2 * pj + 1, ny)
            rows, cols = _wrap_window(i0, wi, nx), _wrap_window(j0, wj, ny)
            local = np.zeros((wi, wj), dtype=bool)
            li, lj = np.mod(ui - i0, nx), np.mod(uj - j0, ny)
            keep = (li < wi) & (lj < wj)
            local[li[keep], lj[keep]] = True
            r = ndimage.distance_transform_edt(~local, sampling=(hx, hy))
            weights = np.where((r > 0.0) & (r < reach) & ~contact[np.ix_(rows, cols)],
                               r * np.exp(-beta * r * r), 0.0)  # fmt: skip
            total = float(weights.sum())
            if total > 0.0:
                np.add.at(s, np.ix_(rows, cols), volume * weights / (total * hx * hy))
                return
        free = ~contact
        if free.any():  # nowhere about it: spread over the sheet out of contact
            s[free] += volume / (free.sum() * hx * hy)

    def generate(self, domain: Domain, seed: SeedLike = None) -> SheetSurface:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        heights, _ = self.transfer(domain, rng)
        return SheetSurface(domain, _base(domain, self.level), heights=heights, model=self,
                            seed=seed_info)  # fmt: skip
