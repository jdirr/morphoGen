"""Spinodoids: the level sets of a sum of waves of one wavelength (Cahn 1965; Soyarslan et
al. 2018; Kumar, Tan, Zheng & Kochmann 2020).

The field::

    phi(x) = sqrt(2 / N) sum_i cos(k_i . x + gamma_i),        |k_i| = beta = 2 pi / lambda,

of ``N`` waves of directions ``k_i / beta`` drawn uniformly on the unit sphere, or within
cones of half-angles ``theta_1``, ``theta_2``, ``theta_3`` about the axes (Kumar et al.
2020: a direction within the cone of one axis at least), and of phases ``gamma_i``
uniform in ``[0, 2 pi)``, has the mean 0 and the variance 1; for many waves its values are
normal (Cahn's approximation of the early spinodal decomposition by a Gaussian random
field). The solid is a side of a level ``t`` (network ``phi <= t``, sheet ``|phi| <= t``,
other network ``phi >= t``), placed for a volume fraction ``f`` by the normal law:
``t = Phi^-1(f)``, ``Phi^-1((1 + f) / 2)`` or ``Phi^-1(1 - f)``; a profile of fractions
along an axis grades the level as in :mod:`morphogen.models.tpms`.

In a periodic box the waves are the modes of the box ``k = 2 pi m / L`` whose length lies
within a shell ``|k| / beta in [1 - w/2, 1 + w/2]`` (``bandwidth`` ``w``) and whose direction
lies in the cones, ``N`` of them at most drawn at random (one of each pair ``+-m``): the
realization is periodic. In a box that is not periodic the directions are drawn on the
sphere.

Rice's formula gives the specific surface of a level ``t`` of a Gaussian field,
``S_V = (2 / pi) exp(-t^2 / 2) <sqrt(d . Lambda d)>``, the mean over the directions ``d``
of the root mean square of the derivative of ``phi`` along ``d``, ``Lambda = E[grad phi
grad phi] = beta^2 E[n n]`` (``beta^2 / 3`` times the identity for isotropic waves); a
sheet has two such surfaces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
import scipy

from morphogen._jit import njit, prange
from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.affine import ANISOTROPY, Anisotropy, anisotropic
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng, seed_from_description

#: Relative width of the shell of the modes of a periodic box.
BANDWIDTH = 0.2
#: Levels of a graded spinodoid per interval of its fractions.
_GRADED_SAMPLES = 64
VARIANTS = ("network", "sheet", "upper_network")


def level_of_fraction(variant: str, fraction):
    """The level of the normal law whose solid has the volume fraction ``fraction``."""
    f = np.asarray(fraction, dtype=float)
    if variant == "sheet":
        t = scipy.stats.norm.ppf(0.5 * (1.0 + f))
    elif variant == "upper_network":
        t = scipy.stats.norm.ppf(1.0 - f)
    else:
        t = scipy.stats.norm.ppf(f)
    return float(t) if np.ndim(t) == 0 else t


def in_cones(n: np.ndarray, angles) -> np.ndarray:
    """Whether the unit vectors ``n`` lie within the cone of half-angle ``angles[a]``
    (degrees) about the axis ``a`` of at least one axis (``0``: no cone about that axis)."""
    n = np.asarray(n, dtype=float).reshape(-1, 3)
    out = np.zeros(len(n), dtype=bool)
    for a, theta in enumerate(angles):
        if theta > 0.0:
            out |= np.abs(n[:, a]) >= math.cos(math.radians(theta)) - 1e-12
    return out


@lru_cache(maxsize=16)
def _sphere(n: int = 20000) -> np.ndarray:
    """``n`` nearly uniform directions (a Fibonacci sphere)."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    a = math.pi * (3.0 - math.sqrt(5.0)) * i
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


def rice_surface(second_moments: np.ndarray, level: float) -> float:
    """Specific surface of the level ``level`` of a unit-variance Gaussian field whose
    gradient has the second moments ``Lambda`` (Rice's formula, averaged over the
    directions)."""
    d = _sphere()
    rms = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, second_moments, d), 0.0))
    return float(2.0 / math.pi * math.exp(-0.5 * level * level) * rms.mean())


def cone_moments(angles) -> np.ndarray:
    """``E[n n]`` of the directions uniform within the cones (on a fine sphere)."""
    d = _sphere()
    d = d[in_cones(d, angles)]
    return d.T @ d / len(d)


@njit(parallel=True, cache=True)
def _waves_at(k, phase, amp, pts, grad, phi, dphi):
    """``phi`` (and its gradient) at points: the sum of the waves."""
    for p in prange(pts.shape[0]):
        x, y, z = pts[p, 0], pts[p, 1], pts[p, 2]
        s = 0.0
        gx = 0.0
        gy = 0.0
        gz = 0.0
        for i in range(k.shape[0]):
            a = k[i, 0] * x + k[i, 1] * y + k[i, 2] * z + phase[i]
            s += math.cos(a)
            if grad:
                sn = math.sin(a)
                gx -= k[i, 0] * sn
                gy -= k[i, 1] * sn
                gz -= k[i, 2] * sn
        phi[p] = amp * s
        if grad:
            dphi[p, 0] = amp * gx
            dphi[p, 1] = amp * gy
            dphi[p, 2] = amp * gz


@register_kind
class SpinodoidStructure(Microstructure):
    """The solid of a level of a sum of waves (see the module): the network, the sheet
    or the other network, at a level or at a table of levels along an axis (graded)."""

    kind = "spinodoid"
    pointwise = True

    def __init__(
        self,
        domain,
        wavelength,
        n_waves,
        cone_angles,
        variant,
        level,
        wave_seed,
        *,
        bandwidth=BANDWIDTH,
        levels=None,
        gradient_axis=0,
        **kwargs,
    ):
        super().__init__(domain, **kwargs)
        self.wavelength = float(wavelength)
        self.n_waves = int(n_waves)
        self.cone_angles = tuple(float(a) for a in cone_angles)
        self.variant = variant
        self.level = float(level)
        self.wave_seed = wave_seed
        self.bandwidth = float(bandwidth)
        self.levels = None if levels is None else np.asarray(levels, dtype=float)
        self.gradient_axis = int(gradient_axis)
        self._waves = None

    # -- the waves ---------------------------------------------------------------------------

    def waves(self) -> tuple[np.ndarray, np.ndarray]:
        """The wave vectors ``k_i`` (rows) and phases ``gamma_i`` (the phase of each wave
        at the lower corner of the domain)."""
        if self._waves is None:
            rng = np.random.default_rng(seed_from_description(self.wave_seed))
            beta = 2.0 * math.pi / self.wavelength
            if self.domain.periodic:
                k = self._modes(beta, rng)
            else:
                k = self._directions(rng) * beta
            phase = rng.uniform(0.0, 2.0 * math.pi, len(k))
            self._waves = (np.ascontiguousarray(k), phase)
        return self._waves

    def _directions(self, rng) -> np.ndarray:
        out = []
        count = 0
        while count < self.n_waves:
            n = rng.standard_normal((max(4 * self.n_waves, 1000), 3))
            n /= np.linalg.norm(n, axis=1)[:, None]
            n = n[in_cones(n, self.cone_angles)]
            out.append(n)
            count += len(n)
        return np.concatenate(out)[: self.n_waves]

    def _modes(self, beta, rng) -> np.ndarray:
        lengths = self.domain.lengths
        hi = beta * (1.0 + 0.5 * self.bandwidth)
        lo = beta * (1.0 - 0.5 * self.bandwidth)
        n_max = np.floor(hi * lengths / (2.0 * math.pi)).astype(int)
        axes = [np.arange(-n, n + 1) for n in n_max]
        m = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        half = (m[:, 0] > 0) | ((m[:, 0] == 0) & (m[:, 1] > 0))
        half |= (m[:, 0] == 0) & (m[:, 1] == 0) & (m[:, 2] > 0)
        k = 2.0 * math.pi * m[half] / lengths
        size = np.linalg.norm(k, axis=1)
        keep = (size >= lo) & (size <= hi)
        k, size = k[keep], size[keep]
        k = k[in_cones(k / size[:, None], self.cone_angles)]
        if len(k) == 0:
            raise ValueError(
                "spinodoid: no mode of the periodic box in the shell and the cones; widen the "
                "box, the bandwidth or the cones"
            )
        if len(k) > self.n_waves:
            k = k[rng.choice(len(k), self.n_waves, replace=False)]
        return k

    @property
    def amplitude(self) -> float:
        return math.sqrt(2.0 / len(self.waves()[0]))

    def second_moments(self) -> np.ndarray:
        """``Lambda = E[grad phi grad phi]`` of the realization: ``(1 / N) sum k k``."""
        k = self.waves()[0]
        return k.T @ k / len(k)

    # -- the field ---------------------------------------------------------------------------

    def values_at(self, points, gradient: bool = False):
        """``phi`` at points (rows), and its gradient with ``gradient``."""
        k, phase = self.waves()
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3) - self.domain.lower
        phi = np.empty(len(pts))
        dphi = np.empty((len(pts), 3) if gradient else (1, 3))
        _waves_at(k, phase, self.amplitude, np.ascontiguousarray(pts), gradient, phi, dphi)
        return (phi, dphi) if gradient else phi

    def field(self, grid: Grid, gradient: bool = False):
        """``phi`` at the voxel centres of a grid (and its gradient, ``(3, nx, ny, nz)``):
        each plane of voxels a product of the factors of its waves along ``y`` and ``z``."""
        k, phase = self.waves()
        amp = self.amplitude
        nx, ny, nz = grid.shape
        x0 = grid.origin + 0.5 * grid.spacing - self.domain.lower
        xs = x0[0] + grid.spacing[0] * np.arange(nx)
        ey = np.exp(1j * np.outer(x0[1] + grid.spacing[1] * np.arange(ny), k[:, 1]))
        ezt = np.exp(1j * np.outer(k[:, 2], x0[2] + grid.spacing[2] * np.arange(nz)))
        phi = np.empty((nx, ny, nz))
        dphi = np.empty((3, nx, ny, nz)) if gradient else None
        for i, x in enumerate(xs):
            u = amp * np.exp(1j * (k[:, 0] * x + phase))
            phi[i] = ((ey * u) @ ezt).real
            if gradient:
                for a in range(3):  # d/dx_a Re(u e) = Re(i k_a u e)
                    dphi[a, i] = ((ey * (1j * k[:, a] * u)) @ ezt).real
        return (phi, dphi) if gradient else phi

    # -- the levels --------------------------------------------------------------------------

    def _level_at(self, coordinate):
        """The level at coordinates along the gradient axis, and its slope."""
        if self.levels is None:
            return self.level, 0.0
        axis = self.gradient_axis
        lo, length = self.domain.lower[axis], self.domain.lengths[axis]
        m = len(self.levels)
        s = np.clip((np.asarray(coordinate, dtype=float) - lo) / length, 0.0, 1.0)
        positions = np.linspace(0.0, 1.0, m)
        t = np.interp(s, positions, self.levels)
        j = np.clip((s * (m - 1)).astype(int), 0, m - 2)
        slope = (self.levels[j + 1] - self.levels[j]) * (m - 1) / length
        return t, slope

    def _function(self, phi, t):
        if self.variant == "sheet":
            return np.abs(phi) - t
        if self.variant == "upper_network":
            return t - phi
        return phi - t

    def _distance(self, phi, dphi, coordinate, axis_first: bool):
        """``f / |grad f|`` with the gradient of ``phi`` (components first or last)."""
        t, slope = self._level_at(coordinate)
        f = self._function(phi, t)
        g = [dphi[a] if axis_first else dphi[:, a] for a in range(3)]
        sign = np.sign(phi) if self.variant == "sheet" else 1.0
        g = [sign * c for c in g]
        g[self.gradient_axis] = g[self.gradient_axis] - slope
        norm = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
        return f / np.maximum(norm, 1e-12 * 2.0 * math.pi / self.wavelength)

    def _grid_coordinate(self, grid: Grid) -> np.ndarray:
        axis = self.gradient_axis
        c = grid.origin[axis] + (np.arange(grid.shape[axis]) + 0.5) * grid.spacing[axis]
        shape = [1, 1, 1]
        shape[axis] = -1
        return c.reshape(shape)

    # -- the interface of the structures -----------------------------------------------------

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        phi = self.field(fine)
        t, _ = self._level_at(self._grid_coordinate(fine))
        inside = self._function(phi, t) <= 0.0
        if ss == 1:
            data = inside.astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """First-order distance ``f / |grad f|`` of the function of the solid (``phi - t``,
        ``|phi| - t`` or ``t - phi``; negative in the solid)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        phi, dphi = self.field(grid, gradient=True)
        data = self._distance(phi, dphi, self._grid_coordinate(grid), True)
        return VoxelImage.from_grid(
            data.astype(np.float32), grid, name="level_set", metadata=self.image_metadata()
        )

    def contains(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        t, _ = self._level_at(pts[:, self.gradient_axis])
        return self._function(self.values_at(pts), t) <= 0.0

    #: The first-order distance is a distance near the surface; margin for its curvature
    lipschitz = 1.5

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The first-order distance of :meth:`level_set` at the points."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        phi, dphi = self.values_at(pts, gradient=True)
        return self._distance(phi, dphi, pts[:, self.gradient_axis], False)

    def summary(self) -> dict:
        out = {"waves": len(self.waves()[0]), "wavelength": self.wavelength}
        if self.levels is not None:
            out["graded"] = "xyz"[self.gradient_axis]
        return out

    def _geometry(self) -> dict:
        out = {
            "wavelength": self.wavelength,
            "n_waves": self.n_waves,
            "cone_angles": list(self.cone_angles),
            "variant": self.variant,
            "level": self.level,
            "wave_seed": self.wave_seed,
            "bandwidth": self.bandwidth,
        }
        if self.levels is not None:
            out["levels"] = self.levels.tolist()
            out["gradient_axis"] = self.gradient_axis
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["wavelength"],
            geometry["n_waves"],
            geometry["cone_angles"],
            geometry["variant"],
            geometry["level"],
            geometry["wave_seed"],
            bandwidth=geometry.get("bandwidth", BANDWIDTH),
            levels=geometry.get("levels"),
            gradient_axis=geometry.get("gradient_axis", 0),
            **kwargs,
        )


@register
@anisotropic
@dataclass(frozen=True)
class Spinodoid(Model):
    """Spinodoid: a level of a sum of waves of one wavelength in random directions, on the
    sphere or within cones about the axes (see the module): the network, the sheet or the
    other network, at a level, a volume fraction or a profile of the fraction along an
    axis (graded, in a non-periodic domain)."""

    name = "spinodoid"
    family = "Lattices, foams and TPMS"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}

    wavelength: float = param(1.0, doc="Wavelength 2 pi / |k| of the waves", unit="length")
    n_waves: int = param(
        1000,
        doc="Number of waves (in a periodic box: at most, among the modes of the shell)",
        kind="int",
    )
    cone_angles: tuple[float, ...] = param(
        (90.0, 90.0, 90.0),
        doc="Half-angles (degrees) of the cones of the directions about x, y and z (0: no "
        "cone; 90, 90, 90: isotropic; 15, 0, 0: lamellar; 0, 15, 15: columnar)",
        kind="floats",
    )
    variant: str = param(
        "network",
        doc="'network' (phi <= level), 'sheet' (|phi| <= level) or 'upper_network' (phi >= level)",
        kind="str",
    )
    volume_fraction: float | None = param(None, doc="Target solid volume fraction", kind="fraction")
    level: float | None = param(None, doc="Level t of the field (of unit variance)")
    fraction_gradient: tuple[float, ...] | None = param(
        None,
        doc="Solid volume fractions at equally spaced positions from the lower to the upper "
        "face of the domain along gradient_axis, interpolated linearly: a graded spinodoid "
        "(non-periodic domains)",
        kind="floats",
    )
    gradient_axis: int = param(
        0, doc="Axis of the gradient of the volume fraction: 0, 1 or 2", kind="int"
    )
    bandwidth: float = param(
        BANDWIDTH,
        doc="Periodic boxes: relative width of the shell of the modes about the wavelength",
    )
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        check_positive(self.wavelength, "wavelength")
        if int(self.n_waves) != self.n_waves or self.n_waves < 10:
            raise ValueError("n_waves: an integer, at least 10")
        if len(self.cone_angles) != 3:
            raise ValueError("cone_angles: three half-angles (degrees)")
        if not all(0.0 <= a <= 90.0 for a in self.cone_angles):
            raise ValueError("cone_angles: between 0 and 90 degrees")
        if not any(a > 0.0 for a in self.cone_angles):
            raise ValueError("cone_angles: one cone at least")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant: expected one of {list(VARIANTS)}, got {self.variant!r}")
        given = [v is not None for v in (self.level, self.volume_fraction, self.fraction_gradient)]
        if sum(given) != 1:
            raise ValueError(
                "give exactly one of 'level', 'volume_fraction' and 'fraction_gradient'"
            )
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.fraction_gradient is not None:
            if len(self.fraction_gradient) < 2:
                raise ValueError(
                    "fraction_gradient: the fractions at two positions at least (the lower "
                    "and upper faces)"
                )
            for f in self.fraction_gradient:
                check_fraction(f, "fraction_gradient")
        if self.gradient_axis not in (0, 1, 2):
            raise ValueError("gradient_axis: 0, 1 or 2")
        if self.variant == "sheet" and self.level is not None and self.level < 0:
            raise ValueError("level: must be non-negative for a sheet")
        if not 0.0 < self.bandwidth < 1.0:
            raise ValueError("bandwidth: between 0 and 1")

    def mean_fraction(self) -> float:
        """The target volume fraction, or the mean of a graded profile."""
        if self.fraction_gradient is not None:
            f = np.asarray(self.fraction_gradient, dtype=float)
            return float(np.mean(0.5 * (f[1:] + f[:-1])))
        if self.volume_fraction is not None:
            return float(self.volume_fraction)
        t = float(self.level)
        if self.variant == "sheet":
            return float(2.0 * scipy.stats.norm.cdf(t) - 1.0)
        if self.variant == "upper_network":
            return float(scipy.stats.norm.sf(t))
        return float(scipy.stats.norm.cdf(t))

    @property
    def iso_level(self) -> float:
        if self.level is not None:
            return float(self.level)
        return level_of_fraction(self.variant, self.mean_fraction())

    def graded_levels(self) -> np.ndarray | None:
        """The table of the levels of a graded spinodoid (None for a constant level)."""
        if self.fraction_gradient is None:
            return None
        f = np.asarray(self.fraction_gradient, dtype=float)
        s = np.linspace(0.0, 1.0, _GRADED_SAMPLES * (len(f) - 1) + 1)
        fractions = np.interp(s, np.linspace(0.0, 1.0, len(f)), f)
        return np.asarray(level_of_fraction(self.variant, fractions), dtype=float)

    def generate(self, domain: Domain, seed: SeedLike = None) -> SpinodoidStructure:
        rng, seed_info = make_rng(seed)
        levels = self.graded_levels()
        if levels is not None and domain.periodic:
            raise ValueError("spinodoid: a graded spinodoid needs a non-periodic domain")
        # the waves are drawn from a child seed so that they can be regenerated lazily
        wave_seed = {"entropy": int(rng.integers(0, 2**63)), "spawn_key": []}
        return SpinodoidStructure(
            domain,
            self.wavelength,
            self.n_waves,
            self.cone_angles,
            self.variant,
            self.iso_level if levels is None else float(np.mean(levels)),
            wave_seed,
            bandwidth=self.bandwidth,
            levels=levels,
            gradient_axis=self.gradient_axis,
            model=self,
            seed=seed_info,
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fraction; for a constant level, the specific surface of Rice's
        formula for Gaussian waves of the directions of the cones."""
        out = {"volume_fraction": self.mean_fraction()}
        if self.fraction_gradient is not None:
            return out
        t = self.iso_level
        beta = 2.0 * math.pi / self.wavelength
        moments = beta * beta * cone_moments(self.cone_angles)
        surface = rice_surface(moments, t)
        out["level"] = t
        out["specific_surface"] = 2.0 * surface if self.variant == "sheet" else surface
        return out
