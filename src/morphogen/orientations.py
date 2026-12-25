"""Orientation distributions of fibre axes, and random crystallographic orientations.

Fibre axes are given in configuration files as::

    orientation: isotropic                              # uniform on the unit sphere
    orientation: {type: aligned, direction: [0, 0, 1]}  # all fibres along a direction
    orientation: {type: planar, normal: [0, 0, 1]}      # uniform in the plane normal to `normal`
    orientation: {type: beta, beta: 0.1, axis: [0, 0, 1]}  # Schladitz's beta law about `axis`
    orientation: {type: girdle, sigma: 0.4, axis: [0, 0, 1]}  # Gaussian girdle (Chatti et al.)
    orientation: {type: von_mises_fisher, kappa: 10, axis: [0, 0, 1]}  # about `axis`
    orientation: {type: mixture, laws: [...], weights: [0.4, 0.6]}  # Altendorf et al. 2014

Every law has a quadrature (:meth:`OrientationDistribution.quadrature`): axes and weights
that average functions of the axis (the covariances of the fibre models), and
:func:`angle_weights` gives the law of the angle between the axes and a direction.

Crystal orientations are Bunge Euler angles (phi1, Phi, phi2), convention ZXZ, of
rotations drawn uniformly on SO(3), of a fibre texture about the axes of one of these
laws (:func:`fibre_orientations`), or of the texture of an orientation map::

    texture: {type: measured, file: map.ctf, spread: 2.0}  # the grains of an EBSD map
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, is_dataclass, replace
from functools import cache, lru_cache

import numpy as np
import scipy

from morphogen._utils import as_number, as_numbers, unit_vector
from morphogen.distributions import merged_sizes


def _graded(lo, hi, step: float, reach: float = 14.0) -> tuple[np.ndarray, np.ndarray]:
    """Nodes of the intervals ``[lo, hi]`` (arrays: the nodes along a last axis) that gather at
    both ends at every scale, down to ``e^-reach`` (a millionth) of the interval, and their
    weights: the trapezoidal rule in ``s = log((x - lo) / (hi - x))``, from ``-reach`` to it."""
    s = np.linspace(-reach, reach, 2 * round(reach / step) + 1)
    near = 1.0 / (1.0 + np.exp(np.abs(s)))  # from the nearest end, in intervals
    w = near * (1.0 - near)
    lo, hi = (np.asarray(x, dtype=float)[..., None] for x in (lo, hi))
    width = hi - lo
    return np.where(s < 0.0, lo + width * near, hi - width * near), width * (w / w.sum())


def _polar_angles(step: float) -> tuple[np.ndarray, np.ndarray]:
    """Angles of [0, pi/2] (:func:`_graded`) and the weights of a mean over the sphere."""
    b, w = _graded(0.0, 0.5 * np.pi, step)
    return b, w * np.sin(b) / (w @ np.sin(b))


#: Angles of [0, pi/2], gathered at both ends at every scale, at which functions of the angle
#: between an axis and a direction are tabulated (:func:`angle_weights`); the weights of isotropic
#: axes
ANGLE_GRID, _ISOTROPIC = _polar_angles(0.15)
#: The angles of isotropic axes and their weights, for a mean without a table
_EVERY_ANGLE = _polar_angles(0.075)


def uniform_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    """``n`` directions uniformly distributed on the unit sphere."""
    cos_t = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    return np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)


def orthonormal_basis(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors completing each direction into a right-handed orthonormal basis."""
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    # pick the coordinate axis least aligned with each direction
    helper = np.zeros_like(d)
    helper[np.arange(len(d)), np.argmin(np.abs(d), axis=1)] = 1.0
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(d, e1)
    return e1, e2


class OrientationDistribution(ABC):
    """Distribution of undirected axes."""

    @abstractmethod
    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draw ``n`` unit vectors, shape (n, 3)."""

    @abstractmethod
    def to_config(self):
        """Plain configuration value."""

    def about(self) -> tuple | None:
        """``(axis, log_density, flat)`` of a law symmetric about ``axis``: the logarithm of its
        density at the cosine ``q`` to it, to a constant (None for the axes along it, and for those
        of the plane normal to it), and whether the axes gather about this plane rather than about
        ``axis``. None for the other laws."""
        return None

    def quadrature(self, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
        """Axes (m x 3) and weights (m, summing to 1) such that ``sum(w f(u))``
        approximates ``E[f(u)]`` for smooth functions of the axis. The laws below have
        rules of their own; this default takes ``8 n^2`` axes drawn from a fixed seed (a
        deterministic Monte Carlo rule)."""
        u = self.sample(np.random.default_rng(2026), 8 * n * n).reshape(-1, 3)
        return u, np.full(len(u), 1.0 / len(u))


def _about(axis, cosines, weights, azimuths) -> tuple[np.ndarray, np.ndarray]:
    """The product rule of the axes at the polar ``cosines`` (of the given weights)
    about ``axis``, each at ``azimuths``: a number of equally spaced ones, or their angles
    from the first vector of :func:`orthonormal_basis` and their weights."""
    a = np.asarray(axis, dtype=float)
    e1, e2 = orthonormal_basis(a[None])
    if isinstance(azimuths, int):
        phi = (np.arange(azimuths) + 0.5) * (2.0 * np.pi / azimuths)
        w = np.repeat(np.asarray(weights, dtype=float) / azimuths, azimuths)
    else:
        phi, w = azimuths[0], np.outer(weights, azimuths[1]).ravel()
    c = np.clip(np.asarray(cosines, dtype=float), -1.0, 1.0)[:, None, None]
    side = np.cos(phi)[None, :, None] * e1 + np.sin(phi)[None, :, None] * e2
    u = c * a + np.sqrt(1.0 - c * c) * side
    return u.reshape(-1, 3), w


def _legendre(n: int, lo: float = 0.0, hi: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights of ``[lo, hi]`` (weights summing to its length)."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    return lo + 0.5 * (x + 1.0) * (hi - lo), 0.5 * (hi - lo) * w


@dataclass(frozen=True)
class Isotropic(OrientationDistribution):
    def sample(self, rng, n):
        return uniform_unit_vectors(rng, int(n))

    def to_config(self):
        return "isotropic"

    def quadrature(self, n=24):
        """Gauss-Legendre in the cosine to z (``n`` nodes) times ``2n`` azimuths."""
        c, w = _legendre(n, -1.0, 1.0)
        return _about((0.0, 0.0, 1.0), c, 0.5 * w, 2 * n)


@dataclass(frozen=True)
class Aligned(OrientationDistribution):
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        u = unit_vector(self.direction, "aligned.direction")
        object.__setattr__(self, "direction", tuple(float(c) for c in u))

    def sample(self, rng, n):
        return np.tile(np.array(self.direction), (int(n), 1))

    def to_config(self):
        return {"type": "aligned", "direction": list(self.direction)}

    def about(self):
        return self.direction, None, False

    def quadrature(self, n=24):
        return np.array([self.direction]), np.ones(1)


@dataclass(frozen=True)
class Planar(OrientationDistribution):
    """Directions uniformly distributed in the plane orthogonal to ``normal``."""

    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        u = unit_vector(self.normal, "planar.normal")
        if np.max(np.abs(u - np.asarray(self.normal, dtype=float))) <= 1e-15:
            u = np.asarray(self.normal, dtype=float)  # a unit normal kept (round trips)
        object.__setattr__(self, "normal", tuple(float(c) for c in u))

    def sample(self, rng, n):
        e1, e2 = orthonormal_basis(np.array([self.normal]))
        phi = rng.uniform(0.0, 2.0 * np.pi, int(n))[:, None]
        return np.cos(phi) * e1 + np.sin(phi) * e2

    def to_config(self):
        return {"type": "planar", "normal": list(self.normal)}

    def about(self):
        return self.normal, None, True

    def quadrature(self, n=24):
        """``8n`` equally spaced azimuths in the plane (the trapezoidal rule)."""
        return _about(self.normal, np.zeros(1), np.ones(1), 8 * n)


@dataclass(frozen=True)
class Beta(OrientationDistribution):
    """The beta law of Schladitz et al. (2006) about ``axis`` (Ohser & Schladitz 2009),
    of density ``beta sin(t) / (4 pi (1 + (beta^2 - 1) cos^2 t)^(3/2))`` in the angle
    ``t`` to the axis: uniform for ``beta = 1``, concentrated on the axis as ``beta -> 0``
    and on the plane normal to it as ``beta -> infinity``. Drawn as isotropic directions
    whose component along the axis is divided by ``beta`` (the angular central Gaussian
    law of ``diag(1, 1, 1 / beta^2)``), so that ``P(|cos t| <= c) = beta c / sqrt(1 +
    (beta^2 - 1) c^2)``."""

    beta: float = 1.0
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        if not (np.isfinite(self.beta) and self.beta > 0.0):
            raise ValueError(f"beta.beta: a positive number, got {self.beta!r}")
        u = unit_vector(self.axis, "beta.axis")
        if np.max(np.abs(u - np.asarray(self.axis, dtype=float))) <= 1e-15:
            u = np.asarray(self.axis, dtype=float)  # a unit axis kept (round trips)
        object.__setattr__(self, "beta", float(self.beta))
        object.__setattr__(self, "axis", tuple(float(c) for c in u))

    def sample(self, rng, n):
        v = uniform_unit_vectors(rng, int(n))
        a = np.array(self.axis)
        v += (1.0 / self.beta - 1.0) * (v @ a)[:, None] * a
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def to_config(self):
        return {"type": "beta", "beta": self.beta, "axis": list(self.axis)}

    def about(self):
        def log_density(q):
            return -1.5 * np.log((1.0 - q) * (1.0 + q) + (self.beta * q) ** 2)

        return self.axis, log_density, self.beta > 1.0

    def quadrature(self, n=24):
        """The quantiles ``c = u / sqrt(beta^2 (1 - u^2) + u^2)`` of ``|cos t|`` at ``n``
        Gauss-Legendre nodes ``u`` of [0, 1], both signs, times ``2n`` azimuths."""
        u, w = _legendre(n)
        c = u / np.sqrt(self.beta**2 * (1.0 - u * u) + u * u)
        return _about(self.axis, np.concatenate([-c, c]), np.concatenate([w, w]) / 2.0, 2 * n)


@dataclass(frozen=True)
class Girdle(OrientationDistribution):
    """The Gaussian girdle of Chatti et al. (2018, eq. 3) about ``axis``: the angle ``t`` to
    the axis of density proportional to ``sin(t) exp(-(t - pi/2)^2 / 2 sigma^2)`` on [0, pi]
    (``sigma`` in radians), the azimuth uniform: axes gathered about the plane normal to the
    axis as ``sigma -> 0``, isotropic as ``sigma`` grows (their compressed entangled fibres:
    0.4; at most 20, where the density is within 0.4 % of the isotropic one: the rejection
    below keeps fewer draws as ``sigma`` grows). Drawn by rejection: normal angles truncated
    to [0, pi], each kept with the probability ``sin(t)``."""

    sigma: float = 0.4
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        if not (np.isfinite(self.sigma) and self.sigma > 0.0):
            raise ValueError(f"girdle.sigma: a positive angle in radians, got {self.sigma!r}")
        if self.sigma > 20.0:
            raise ValueError(
                f"girdle.sigma: at most 20 radians, got {self.sigma!r} (the girdle is then "
                "isotropic within 0.4 %: use the isotropic law)"
            )
        u = unit_vector(self.axis, "girdle.axis")
        if np.max(np.abs(u - np.asarray(self.axis, dtype=float))) <= 1e-15:
            u = np.asarray(self.axis, dtype=float)  # a unit axis kept (round trips)
        object.__setattr__(self, "sigma", float(self.sigma))
        object.__setattr__(self, "axis", tuple(float(c) for c in u))

    def sample(self, rng, n):
        n = int(n)
        angles = np.empty(0)
        while len(angles) < n:
            t = rng.normal(0.5 * np.pi, self.sigma, max(2 * (n - len(angles)), 64))
            t = t[(t >= 0.0) & (t <= np.pi)]
            angles = np.concatenate([angles, t[rng.random(len(t)) < np.sin(t)]])
        t = angles[:n]
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        a = np.array(self.axis)
        e1, e2 = orthonormal_basis(a)
        side = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
        return np.cos(t)[:, None] * a + np.sin(t)[:, None] * side

    def to_config(self):
        return {"type": "girdle", "sigma": self.sigma, "axis": list(self.axis)}

    def about(self):
        return self.axis, lambda q: -0.5 * (np.arcsin(q) / self.sigma) ** 2, True

    def quadrature(self, n=24):
        """``2n`` Gauss-Legendre nodes of the angle ``t`` over ``pi/2 +- 8 sigma`` (within
        [0, pi]) weighted by its density, times ``2n`` azimuths."""
        lo, hi = (
            max(0.0, 0.5 * np.pi - 8.0 * self.sigma),
            min(np.pi, 0.5 * np.pi + 8.0 * self.sigma),
        )
        t, w = _legendre(2 * n, lo, hi)
        w = w * np.sin(t) * np.exp(-((t - 0.5 * np.pi) ** 2) / (2.0 * self.sigma**2))
        return _about(self.axis, np.cos(t), w / w.sum(), 2 * n)


@dataclass(frozen=True)
class VonMisesFisher(OrientationDistribution):
    """The von Mises-Fisher law about ``axis``, of density ``kappa exp(kappa cos t) / (4 pi
    sinh kappa)`` in the angle ``t`` to the axis: uniform for ``kappa = 0``, concentrated
    on the axis as ``kappa`` grows (``E[1 - cos t] ~ 1 / kappa``). Drawn by inverting the
    law of ``w = cos t``, ``w = 1 + ln(u + (1 - u) e^(-2 kappa)) / kappa``, the azimuth
    uniform (as the steps of :func:`morphogen.models.fibers.von_mises_fisher`)."""

    kappa: float = 10.0
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        if not (np.isfinite(self.kappa) and self.kappa >= 0.0):
            raise ValueError(f"von_mises_fisher.kappa: a non-negative number, got {self.kappa!r}")
        u = unit_vector(self.axis, "von_mises_fisher.axis")
        if np.max(np.abs(u - np.asarray(self.axis, dtype=float))) <= 1e-15:
            u = np.asarray(self.axis, dtype=float)  # a unit axis kept (round trips)
        object.__setattr__(self, "kappa", float(self.kappa))
        object.__setattr__(self, "axis", tuple(float(c) for c in u))

    def _cosines(self, u) -> np.ndarray:
        """The quantiles of ``cos t`` at the probabilities ``u`` in (0, 1]."""
        k = self.kappa
        if k < 1e-8:
            return 2.0 * u - 1.0
        return 1.0 + np.log(u + (1.0 - u) * math.exp(-2.0 * k)) / k

    def sample(self, rng, n):
        n = int(n)
        w = self._cosines(1.0 - rng.random(n))
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        a = np.array(self.axis)
        e1, e2 = orthonormal_basis(a[None])
        s = np.sqrt(np.clip(1.0 - w * w, 0.0, None))
        return w[:, None] * a + s[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)

    def to_config(self):
        return {"type": "von_mises_fisher", "kappa": self.kappa, "axis": list(self.axis)}

    def about(self):
        def log_density(q):  # of the lines: both senses
            return self.kappa * np.abs(q) + np.log1p(np.exp(-2.0 * self.kappa * np.abs(q)))

        return self.axis, log_density, False

    def quadrature(self, n=24):
        """The quantiles of ``cos t`` at ``2n`` Gauss-Legendre nodes of [0, 1], times
        ``2n`` azimuths."""
        u, w = _legendre(2 * n)
        return _about(self.axis, self._cosines(u), w, 2 * n)


@dataclass(frozen=True)
class Mixture(OrientationDistribution):
    """A mixture of laws: an axis follows ``laws[i]`` with the probability ``weights[i]``
    (normalized), as the mixed beta laws of Altendorf, Jeulin & Willot (2014, eq. 2), an
    orthotropic law of glass fibres (0.393 of a beta law of 0.114 about z, 0.607 of one of
    10.1 about a normal to it)."""

    laws: tuple[OrientationDistribution, ...] = (Isotropic(),)
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        laws = tuple(self.laws)
        if not laws or not all(isinstance(law, OrientationDistribution) for law in laws):
            raise ValueError("mixture.laws: one or more orientation laws")
        weights = (1.0,) * len(laws) if self.weights is None else self.weights
        w = as_numbers(weights, "mixture.weights")
        if w.shape != (len(laws),) or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("mixture.weights: one non-negative weight per law, not all zero")
        if abs(w.sum() - 1.0) > 1e-12:  # normalized weights kept (round trips)
            w = w / w.sum()
        object.__setattr__(self, "laws", laws)
        object.__setattr__(self, "weights", tuple(float(x) for x in w))

    def sample(self, rng, n):
        n = int(n)
        which = rng.choice(len(self.laws), size=n, p=np.asarray(self.weights))
        out = np.empty((n, 3))
        for i, law in enumerate(self.laws):
            idx = np.flatnonzero(which == i)
            if len(idx):
                out[idx] = law.sample(rng, len(idx)).reshape(-1, 3)
        return out

    def to_config(self):
        return {"type": "mixture", "laws": [law.to_config() for law in self.laws],
                "weights": list(self.weights)}  # fmt: skip

    def quadrature(self, n=24):
        """The rules of the laws, their weights times those of the mixture."""
        rules = [law.quadrature(n) for law in self.laws]
        u = np.concatenate([r[0].reshape(-1, 3) for r in rules])
        w = np.concatenate([p * r[1] for p, r in zip(self.weights, rules, strict=True)])
        return u, w


@dataclass(frozen=True)
class Measured(OrientationDistribution):
    """The texture of an orientation map (EBSD, :mod:`morphogen.io.ebsd`): the crystals
    have the orientations of the grains of the map (``file``: an ``.ang`` or a ``.ctf``
    file, or the name of a map that comes with morphoGen; ``threshold`` and
    ``min_size``: those of its grains; ``axes`` and ``setting``: those of its
    orientations), each drawn with the area of its grain, then turned about a random
    axis by an angle of the half-normal law of standard deviation ``spread`` degrees (0:
    the orientations of the grains themselves). ``phase``: the phase of the map whose
    grains are taken (the one of largest area by default). As a law of axes, it is that
    of the third axes of these crystals."""

    file: str = ""
    spread: float = 0.0
    threshold: float = 5.0
    min_size: int = 5
    phase: int | None = None
    axes: str = "map"
    setting: int = 1

    def __post_init__(self) -> None:
        if not self.file:
            raise ValueError("measured.file: the orientation map (.ang or .ctf)")
        if not (np.isfinite(self.spread) and self.spread >= 0.0):
            raise ValueError(f"measured.spread: an angle, not negative, got {self.spread!r}")
        object.__setattr__(self, "file", str(self.file))
        object.__setattr__(self, "spread", float(self.spread))
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "min_size", int(self.min_size))
        self._model()  # (the checks of its other parameters)

    def _model(self):
        from morphogen.models.ebsd import EBSD

        try:
            return EBSD(file=self.file, threshold=self.threshold, min_size=self.min_size,
                        axes=self.axes, setting=self.setting)  # fmt: skip
        except ValueError as exc:
            raise ValueError(f"measured.{exc}") from None

    def grains(self):
        """The orientations (Bunge angles, degrees) and the areas of the grains of the
        phase of the map, and the Laue class of that phase."""
        grains = self._model().grains()
        phase = self.phase
        if phase is None:
            areas = np.bincount(grains.phase, weights=grains.areas)
            phase = int(np.argmax(areas))
        of = grains.phase == phase
        if not of.any():
            raise ValueError(f"measured.phase: no grain of the phase {phase} in the map")
        return grains.orientations[of], grains.areas[of], grains.lattice(phase)

    def orientations(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Bunge angles (degrees) of ``n`` crystals of the texture of the map."""
        from morphogen.texture import sample_texture

        euler, areas, _ = self.grains()
        return sample_texture(rng, euler, int(n), weights=areas, spread=self.spread)

    def sample(self, rng, n):
        return euler_to_matrix(self.orientations(rng, n))[:, 2, :]

    def to_config(self):
        out = {"type": "measured", "file": self.file}
        defaults = {"spread": 0.0, "threshold": 5.0, "min_size": 5, "phase": None, "axes": "map",
                    "setting": 1}  # fmt: skip
        for name, default in defaults.items():
            if getattr(self, name) != default:
                out[name] = getattr(self, name)
        return out


def half_sphere(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Directions of the half sphere ``z >= 0`` and their weights (summing to 1): ``n``
    Gauss-Legendre cosines times ``2n`` azimuths, the mean over the directions of an even
    function (``f(-u) = f(u)``)."""
    c, w = _legendre(n)
    return _about((0.0, 0.0, 1.0), c, w, 2 * n)


def _laws_of(orientation: OrientationDistribution, share: float = 1.0) -> list:
    """The laws of a mixture, those of its mixtures included, and their shares."""
    if not isinstance(orientation, Mixture):
        return [(share, orientation)] if share > 0.0 else []
    pairs = zip(orientation.weights, orientation.laws, strict=True)
    return [part for p, law in pairs for part in _laws_of(law, share * p)]


def _line_angle(u, v) -> np.ndarray:
    """The angles in [0, pi/2] between the lines along ``u`` and ``v`` (vectors: the last axis)."""
    return np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.abs(np.sum(u * v, axis=-1)))


def _angles_to(law: OrientationDistribution, lag: float,
               steps=(0.15, 0.5)) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The angles between the axes of ``law``, symmetric about one, and a direction at the angle
    ``lag`` to it, and their weights: the axes in polar coordinates about this direction, whose
    nodes gather at the angles 0 and pi/2 to it, where fibres or platelets share the most, and at
    the angles and azimuths of the axis of the law and of the plane normal to it, where its density
    varies the fastest: at every scale, down to far below the width of the law. ``steps``: those of
    the angles and of the azimuths (:func:`_graded`)."""
    _, log_density, flat = law.about()
    cos, sin = math.cos(lag), math.sin(lag)
    if log_density is None:
        if not flat:
            return np.array([lag]), np.ones(1)
        a, w = _graded(0.0, 0.5 * np.pi, 0.15)
        return np.arctan2(np.hypot(cos, sin * np.sin(a)), sin * np.cos(a)), w / w.sum()
    near = 2.0 ** -np.arange(52.0)  # angles to the axis, or to the plane
    density = log_density(np.sin(near) if flat else np.cos(near))
    width = near[np.argmax(density > np.max(density) - 1.0)]
    reach = max(14.0, math.log(3e3 / width))
    ends = np.unique([0.0, lag, 0.5 * np.pi - lag, 0.5 * np.pi])
    b, w = (x.ravel() for x in _graded(ends[:-1], ends[1:], steps[0], reach))
    along, across = np.cos(b) * cos, np.sin(b) * sin
    plane = np.arccos(np.clip(-along / np.maximum(across, 1e-300), -1.0, 1.0))
    ends = np.stack([np.zeros(len(b)), plane, np.full(len(b), np.pi)])
    a, wa = _graded(ends[:-1], ends[1:], steps[1], reach)
    q = np.clip(along[:, None] + across[:, None] * np.cos(a), -1.0, 1.0)
    density = log_density(q)
    w = w * np.sin(b) * np.sum(wa * np.exp(density - np.max(density)), axis=(0, 2))
    return b, w / w.sum()


def _from_grid(angles) -> scipy.sparse.csr_matrix:
    """The interpolation from the nodes :data:`ANGLE_GRID` (columns) to ``angles`` (rows): cubic, in
    the variable that spaces the nodes equally."""
    n, first, last = len(ANGLE_GRID), ANGLE_GRID[0], ANGLE_GRID[-1]
    s, lo, hi = (np.log(b / (0.5 * np.pi - b)) for b in (np.clip(angles, first, last), first, last))
    x = (s - lo) / (hi - lo) * (n - 1)
    i = np.clip(np.floor(x).astype(np.intp) - 1, 0, n - 4)
    a, b, c, d = (x - i - k for k in range(4))
    shares = [-b * c * d / 6.0, a * c * d / 2.0, -a * b * d / 2.0, a * b * c / 6.0]
    nodes, rows = i[:, None] + np.arange(4), np.arange(0, 4 * len(i) + 1, 4)
    return scipy.sparse.csr_matrix((np.stack(shares, axis=1).ravel(), nodes.ravel(), rows),
                                   shape=(len(i), n))  # fmt: skip


def _on_grid(angles, weights) -> np.ndarray:
    """The weights of ``angles`` shared among the nodes of :data:`ANGLE_GRID` about them."""
    return _from_grid(angles).T @ weights


def angle_weights(orientation: OrientationDistribution, direction=None, n: int = 24, *,
                  grid: bool = False):  # fmt: skip
    """The angles ``b`` in [0, pi/2] between the axes of ``orientation`` and ``direction``
    (between undirected lines) and their weights, so that ``sum(w f(b))`` approximates
    ``E[f(b)]``: 375 angles gathered at 0 and at pi/2 for isotropic axes or without a direction (a
    direction uniform on the sphere); the angles of aligned and planar axes; those of the other
    laws, from their densities in polar coordinates about ``direction`` (or from the axes of
    ``quadrature(n)`` for a law without an axis of symmetry). Beyond a thousand, the angles close
    to each other count for two (:func:`morphogen.distributions.merged_sizes`). With ``grid``, the
    weights of the nodes :data:`ANGLE_GRID` that stand for all these angles."""
    if direction is None or isinstance(orientation, Isotropic):
        b, w = (ANGLE_GRID, _ISOTROPIC) if grid else _EVERY_ANGLE
        return b.copy(), w.copy()
    d = unit_vector(direction, "direction")
    rules = []
    for share, law in _laws_of(orientation):
        about = law.about()
        if isinstance(law, Isotropic):
            b, w = _EVERY_ANGLE
        elif about is None:
            u, w = law.quadrature(n)
            b = _line_angle(u.reshape(-1, 3), d)
        else:
            b, w = _angles_to(law, float(_line_angle(np.asarray(about[0]), d)))
        rules.append((b, share * w))
    b, w = (np.concatenate(x) for x in zip(*rules, strict=True))
    if grid:
        return ANGLE_GRID.copy(), _on_grid(b, w)
    if len(b) > 1024:
        order = np.argsort(b)
        b, w = b[order], w[order]
        inside = np.clip(b, 1e-9, 0.5 * np.pi - 1e-9)
        b, w = merged_sizes(b, w, np.floor(12.0 * np.log(inside / (0.5 * np.pi - inside))))
    return b, w


@lru_cache(maxsize=32)
def _by_angle(law: OrientationDistribution) -> np.ndarray:
    """The weights of :data:`ANGLE_GRID` for the angles between the axes of ``law`` and the
    directions at these same angles to its axis (columns)."""
    return np.stack([_on_grid(*_angles_to(law, b, (0.3, 0.7))) for b in ANGLE_GRID], axis=1)


def _upright(law: OrientationDistribution) -> OrientationDistribution:
    """The same law about the axis z, for what does not depend on the axis (:func:`_by_angle`)."""
    _, log_density, flat = law.about()
    if log_density is None:
        return Planar() if flat else Aligned()
    return replace(law, axis=(0.0, 0.0, 1.0)) if is_dataclass(law) and hasattr(law, "axis") else law


def means_by_direction(orientation: OrientationDistribution) -> tuple[np.ndarray, np.ndarray]:
    """For the mean over the sphere of ``f(m)``, ``m`` the mean over the axes of ``orientation`` of
    a function of the angle between an axis and a direction, of ``values`` at the angles
    :data:`ANGLE_GRID`: the ``columns`` and the ``weights`` (some of them negative) such that it is
    ``f(values @ columns) @ weights``.

    What the axes of a law share along a direction depends on its angle to the axis of the law
    alone, and varies the fastest near this axis or near the plane normal to it. For laws about one
    axis, the directions are at the angles :data:`ANGLE_GRID` to it. For several axes, ``m`` is a
    sum of such functions, of a law each; with ``m_i`` this sum where what the others share is a
    constant, their mean at the axis ``i`` (over the plane normal to it, when the axes of the law
    gather there), the mean of ``f(m)`` is the sum of those of the ``f(m_i)``, integrals over one
    angle, and that of what remains, ``f(m) - f(m_1) - f(m_2) - ...``, over directions that cover
    the sphere (:func:`_spread`): small where ``m`` varies the fastest. The laws beyond the
    sixteen of the greatest shares count in ``m`` only. For laws without an axis of symmetry,
    12 azimuths at 24 angles to the main axis of their axes."""
    laws = _laws_of(orientation)
    if all(isinstance(law, Isotropic) or law.about() for _, law in laws):
        return _about_their_axes(tuple(laws))
    u, w = orientation.quadrature()
    directions, weights = _about_main_axis(u, w)
    return np.stack([_on_grid(_line_angle(u, v), w) for v in directions], axis=1), weights


@lru_cache(maxsize=4)
def _about_their_axes(laws: tuple) -> tuple[np.ndarray, np.ndarray]:
    """:func:`means_by_direction` of isotropic laws and of laws symmetric about an axis, each with
    its share."""
    even = sum(share for share, law in laws if isinstance(law, Isotropic)) * _ISOTROPIC
    parts = sorted((part for part in laws if not isinstance(part[1], Isotropic)),
                   key=lambda part: -part[0])  # fmt: skip
    axes = [np.asarray(law.about()[0], dtype=float) for _, law in parts]
    tables = [share * _by_angle(_upright(law)) for share, law in parts]
    if all(_line_angle(axis, axes[0]) < 1e-9 for axis in axes):
        return even[:, None] + sum(tables), _ISOTROPIC if axes else np.ones(1)
    # the axes of the sixteen first laws, or 64 directions of the planes where their axes gather
    flat = [law.about()[2] for _, law in parts[:16]]
    ends = [_about(axis, np.zeros(1), np.ones(1), 64)[0] if in_plane else axis[None]
            for axis, in_plane in zip(axes, flat, strict=False)]  # fmt: skip
    directions, weights = _spread([x[0] for x in ends if len(x) == 1])
    n, first = len(directions), np.cumsum([len(directions), *(len(x) for x in ends)])
    directions = np.concatenate([directions, *ends])
    mean, others, rules = np.tile(even, (len(directions), 1)), [], [weights]
    for k, (axis, table) in enumerate(zip(axes, tables, strict=True)):
        angles = _line_angle(directions, axis)
        own = _from_grid(angles) @ table.T
        mean += own
        if k < len(ends):
            others.append(-own[first[k] : first[k + 1]].mean(axis=0))
            rules.append(_ISOTROPIC - _on_grid(angles[:n], weights))
    for k, rest in enumerate(others):
        rest += mean[first[k] : first[k + 1]].mean(axis=0)
    alone = [table + rest[:, None] for table, rest in zip(tables, others, strict=False)]
    return np.concatenate([mean[:n].T, *alone], axis=1), np.concatenate(rules)


def _spread(axes) -> tuple[np.ndarray, np.ndarray]:
    """Directions that cover the half sphere and their weights in a mean over it: 2000 spread evenly
    (Fibonacci's spiral), and 34 rings of 12 about each of ``axes``, each ``e^(1/4)`` times closer
    to it than the one before, from 0.26 to 7e-5 radians. A direction stands for the inverse of the
    density of all of them about it, the rings fading out at 0.3 radians from their axis."""
    n, m, widest = 2000, 12, 0.3
    k = np.arange(n) + 0.5
    z, turn = 1.0 - k / n, k * math.pi * (3.0 - math.sqrt(5.0))
    r = np.sqrt(1.0 - z * z)
    t = widest * np.exp(-0.25 * (np.arange(34) + 0.5))
    phi = (np.arange(m) + 0.5 * (np.arange(34) % 2)[:, None]) * (2.0 * np.pi / m)
    x, y = np.sin(t)[:, None] * np.cos(phi), np.sin(t)[:, None] * np.sin(phi)
    sets = [np.stack([r * np.cos(turn), r * np.sin(turn), z], axis=1)]
    for axis in axes:
        e1, e2 = orthonormal_basis(axis)
        rings = np.cos(t)[:, None, None] * axis + x[..., None] * e1 + y[..., None] * e2
        sets.append(rings.reshape(-1, 3))
    directions = np.concatenate(sets)

    def fading(t):
        return np.maximum(1.0 - (t / widest) ** 2, 0.0) ** 2

    density = np.full(len(directions), n / (2.0 * np.pi))
    for axis in axes:
        b = np.maximum(_line_angle(directions, axis), t[-1])
        density += fading(b) * m / (2.0 * np.pi * 0.25 * b * np.sin(b))
    weights = np.concatenate([np.ones(n), np.tile(np.repeat(fading(t), m), len(axes))]) / density
    return directions, weights / weights.sum()


def _about_main_axis(axes, weights) -> tuple[np.ndarray, np.ndarray]:
    """Directions and their weights in a mean over the sphere: 12 azimuths times 24 cosines to the
    main axis of ``axes`` (the one that stands apart from the two others), half of them gathered
    about it and half about the plane normal to it."""
    values, vectors = np.linalg.eigh((weights[:, None] * axes).T @ axes)
    axis = vectors[:, 2 if values[2] - values[1] >= values[1] - values[0] else 0]
    t, w = _legendre(12)
    near = 0.5 * t**4
    return _about(axis, np.concatenate([near, 1.0 - near]), np.tile(2.0 * t**3 * w, 2), 12)


def orientation_tensors(axes, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """The orientation tensors of undirected axes (Advani & Tucker 1987), ``a2 = <u u>``
    (3 x 3, trace 1) and ``a4 = <u u u u>`` (3 x 3 x 3 x 3, fully symmetric, contracting
    to ``a2``), means over the rows of ``axes`` weighted by ``weights`` (equal by
    default): even in ``u``, so that the sign of an axis does not count."""
    u = np.asarray(axes, dtype=float).reshape(-1, 3)
    if not len(u):
        raise ValueError("orientation tensors: no axes")
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    w = np.full(len(u), 1.0 / len(u)) if weights is None else np.asarray(weights, float)
    if w.shape != (len(u),) or np.any(w < 0.0) or not w.sum() > 0.0:
        raise ValueError("orientation tensors: one non-negative weight per axis, not all zero")
    w = w / w.sum()
    a2 = np.einsum("n,ni,nj->ij", w, u, u)
    a4 = np.einsum("n,ni,nj,nk,nl->ijkl", w, u, u, u, u, optimize=True)
    return a2, a4


#: The laws that :func:`fit_orientation` fits to measured axes
FITTED_LAWS = ("von_mises_fisher", "beta", "girdle")


@dataclass(frozen=True)
class OrientationFit:
    """A law fitted to axes by maximum likelihood: the ``law`` (with its axis), the mean
    log-likelihood of an axis (``log_likelihood``, of the density of ``c = |cos t|`` on
    [0, 1], ``t`` the angle to the law's axis: 0 for isotropic axes), the
    Kolmogorov-Smirnov distance ``ks`` between the law of ``c`` and that of the axes, and
    the number of axes ``count`` (the voxels of an image are not independent draws: the
    distance measures the fit, not a test)."""

    law: OrientationDistribution
    log_likelihood: float
    ks: float
    count: int


def _girdle_norm(sigma: float) -> float:
    """``Z = 2 int_0^(pi/2) cos s exp(-s^2 / 2 sigma^2) ds``, the normalizing constant of
    the girdle's density of the angle (128 Gauss-Legendre nodes over [0, min(pi/2, 10
    sigma)])."""
    s, w = _legendre(128, 0.0, min(0.5 * np.pi, 10.0 * sigma))
    return float(2.0 * np.sum(w * np.cos(s) * np.exp(-(s * s) / (2.0 * sigma * sigma))))


def _axial_log_density(law: str, value: float, c: np.ndarray) -> np.ndarray:
    """The log-density of ``c = |cos t|`` in [0, 1] for the parameter ``value`` of a law."""
    if law == "von_mises_fisher":  # kappa cosh(kappa c) / sinh(kappa), stable for large kappa
        k = value
        if k < 1e-8:
            return np.zeros_like(c)
        return (math.log(k) + k * (c - 1.0) + np.log1p(np.exp(-2.0 * k * c))
                - math.log1p(-math.exp(-2.0 * k)))  # fmt: skip
    if law == "beta":  # beta / (1 + (beta^2 - 1) c^2)^(3/2)
        b = value
        return math.log(b) - 1.5 * np.log1p((b * b - 1.0) * c * c)
    s = value  # girdle: 2 exp(-(acos c - pi/2)^2 / 2 sigma^2) / Z
    t = np.arccos(np.clip(c, 0.0, 1.0))
    return math.log(2.0 / _girdle_norm(s)) - (t - 0.5 * np.pi) ** 2 / (2.0 * s * s)


def _axial_cdf(law: str, value: float, c: np.ndarray) -> np.ndarray:
    """``P(|cos t| <= c)`` for the parameter ``value`` of a law."""
    if law == "von_mises_fisher":
        k = value
        if k < 1e-8:
            return np.asarray(c, float)
        return np.exp(k * (c - 1.0)) * -np.expm1(-2.0 * k * c) / -math.expm1(-2.0 * k)
    if law == "beta":
        return value * c / np.sqrt(1.0 + (value * value - 1.0) * c * c)
    s = value  # the angle t in [acos c, pi/2], twice (both halves of [0, pi])
    t0 = np.arccos(np.clip(c, 0.0, 1.0))
    x, w = _legendre(64)
    tt = t0[:, None] + (0.5 * np.pi - t0[:, None]) * x[None, :]
    f = np.sin(tt) * np.exp(-((tt - 0.5 * np.pi) ** 2) / (2.0 * s * s))
    return 2.0 * (0.5 * np.pi - t0) * (f @ w) / _girdle_norm(s)


#: The bounds of the logarithm of each law's parameter in the search of its likelihood
_FIT_BOUNDS = {"von_mises_fisher": (-12.0, 14.0), "beta": (-12.0, 12.0),
               "girdle": (math.log(1e-3), math.log(20.0))}  # fmt: skip


def fit_orientation(axes, law: str = "von_mises_fisher", *, weights=None,
                    axis=None) -> OrientationFit:  # fmt: skip
    """The law ``law`` (von_mises_fisher, beta, girdle) fitted to undirected axes (rows of
    ``axes``, weighted by ``weights``) by maximum likelihood. The axis of the law is
    ``axis`` if given; otherwise the principal axis of the orientation tensor ``a2`` of the
    largest eigenvalue (von Mises-Fisher: axes gathered about it) or of the smallest
    (girdle: axes gathered about the plane normal to it), the better of the two for the
    beta law (``beta < 1`` about the first, ``beta > 1`` about the second). The parameter
    maximizes the weighted mean log-density of ``c = |cos t|`` (the law folded on the
    half sphere, as the axes have no sign), its logarithm searched by Brent's method in
    bounds wide enough for any law short of a single direction."""
    from scipy.optimize import minimize_scalar

    if law not in FITTED_LAWS:
        raise ValueError(f"fit_orientation: law one of {FITTED_LAWS}, got {law!r}")
    u = np.asarray(axes, dtype=float).reshape(-1, 3)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    w = np.full(len(u), 1.0 / len(u)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    if axis is not None:
        candidates = [unit_vector(axis, "fit_orientation.axis")]
    else:
        a2, _ = orientation_tensors(u, w)
        vecs = np.linalg.eigh(a2)[1]
        first, last = vecs[:, 2], vecs[:, 0]
        candidates = {"von_mises_fisher": [first], "girdle": [last], "beta": [first, last]}[law]
    lo, hi = _FIT_BOUNDS[law]
    best = None
    for a in candidates:
        c = np.clip(np.abs(u @ a), 0.0, 1.0)
        res = minimize_scalar(lambda x, c=c: -float(w @ _axial_log_density(law, math.exp(x), c)),
                              bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-6})  # fmt: skip
        if best is None or res.fun < best[0]:
            best = (float(res.fun), math.exp(float(res.x)), a, c)
    neg, value, a, c = best
    order = np.argsort(c)
    cdf_data = np.cumsum(w[order])
    cdf_law = _axial_cdf(law, value, c[order])
    ks = float(max(np.max(np.abs(cdf_data - cdf_law)),
                   np.max(np.abs(cdf_data - w[order] - cdf_law))))  # fmt: skip
    a = tuple(float(x) for x in a)
    fitted = {"von_mises_fisher": lambda: VonMisesFisher(kappa=value, axis=a),
              "beta": lambda: Beta(beta=value, axis=a),
              "girdle": lambda: Girdle(sigma=value, axis=a)}[law]()  # fmt: skip
    return OrientationFit(fitted, -neg, ks, len(u))


_TYPES = "isotropic, aligned, planar, beta, girdle, von_mises_fisher, mixture, measured"


def orientation_from_config(value, name: str = "orientation") -> OrientationDistribution:
    """An orientation distribution from a configuration value: its name (``isotropic``) or
    a mapping with its ``type`` (isotropic, aligned, planar, beta, girdle,
    von_mises_fisher, mixture; measured: the texture of an orientation map) and
    parameters."""
    if isinstance(value, OrientationDistribution):
        return value
    if isinstance(value, str):
        value = {"type": value}
    if not isinstance(value, dict) or "type" not in value:
        raise ValueError(
            f"{name}: expected 'isotropic' or a mapping with a 'type' key ({_TYPES}), got {value!r}"
        )
    cfg = dict(value)
    kind = str(cfg.pop("type")).lower()
    if kind == "mixture" and isinstance(cfg.get("laws"), (list, tuple)):  # the laws first
        laws = cfg["laws"]
        cfg["laws"] = tuple(
            orientation_from_config(v, f"{name}.laws[{i}]") for i, v in enumerate(laws)
        )
    try:
        if kind == "isotropic" and not cfg:
            return Isotropic()
        if kind == "aligned" and set(cfg) <= {"direction"}:
            return Aligned(cfg.get("direction", (0.0, 0.0, 1.0)))
        if kind == "planar" and set(cfg) <= {"normal"}:
            return Planar(cfg.get("normal", (0.0, 0.0, 1.0)))
        if kind == "beta" and set(cfg) <= {"beta", "axis"}:
            beta = as_number(cfg.get("beta", 1.0), "beta.beta")
            return Beta(beta, cfg.get("axis", (0.0, 0.0, 1.0)))
        if kind == "girdle" and set(cfg) <= {"sigma", "axis"}:
            sigma = as_number(cfg.get("sigma", 0.4), "girdle.sigma")
            return Girdle(sigma, cfg.get("axis", (0.0, 0.0, 1.0)))
        if kind in ("von_mises_fisher", "vmf") and set(cfg) <= {"kappa", "axis"}:
            kappa = as_number(cfg.get("kappa", 10.0), "von_mises_fisher.kappa")
            return VonMisesFisher(kappa, cfg.get("axis", (0.0, 0.0, 1.0)))
        if kind == "measured" and set(cfg) <= {"file", "spread", "threshold", "min_size",
                                               "phase", "axes", "setting"}:  # fmt: skip
            return Measured(**cfg)
        if kind == "mixture" and "laws" in cfg and set(cfg) <= {"laws", "weights"}:
            if not isinstance(cfg["laws"], tuple):
                raise ValueError("mixture.laws: a list of orientation laws")
            return Mixture(cfg["laws"], cfg.get("weights"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from None
    raise ValueError(f"{name}: invalid orientation {value!r}")


def random_orientations(rng: np.random.Generator, n: int, *, degrees: bool = True) -> np.ndarray:
    """Bunge Euler angles (phi1, Phi, phi2) of ``n`` rotations uniform on SO(3).

    Uniformity on SO(3) means phi1 and phi2 uniform on [0, 2 pi) and cos(Phi) uniform on
    [-1, 1] (the Haar measure is sin(Phi) dphi1 dPhi dphi2 / 8 pi^2).
    """
    phi1 = rng.uniform(0.0, 2.0 * np.pi, n)
    Phi = np.arccos(rng.uniform(-1.0, 1.0, n))
    phi2 = rng.uniform(0.0, 2.0 * np.pi, n)
    euler = np.stack([phi1, Phi, phi2], axis=1)
    return np.degrees(euler) if degrees else euler


def fibre_orientations(
    rng: np.random.Generator, n: int, law: OrientationDistribution, *, degrees: bool = True
) -> np.ndarray:
    """Bunge Euler angles of ``n`` crystals of a fibre texture: the third axis of each
    crystal (the axis c of a hexagonal lattice) is a direction of the sample drawn from
    ``law`` (:class:`VonMisesFisher` about an axis: a basal texture; :class:`Planar`: axes
    c in a plane...), and the crystal is turned about it by a uniform angle. A measured
    texture (:class:`Measured`) gives the orientations of the grains of its map."""
    if isinstance(law, Measured):
        euler = law.orientations(rng, int(n))
        return euler if degrees else np.radians(euler)
    axes = np.asarray(law.sample(rng, int(n)), dtype=float).reshape(-1, 3)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    e1, e2 = orthonormal_basis(axes)
    spin = rng.uniform(0.0, 2.0 * np.pi, len(axes))
    c, s = np.cos(spin)[:, None], np.sin(spin)[:, None]
    # the rows of g: the axes of the crystal in those of the sample (crystal = g @ sample)
    g = np.stack([c * e1 + s * e2, -s * e1 + c * e2, axes], axis=1)
    return matrix_to_euler(g, degrees=degrees)


def euler_to_matrix(euler, *, degrees: bool = True) -> np.ndarray:
    """Bunge (ZXZ, passive) rotation matrices g, crystal = g @ sample, shape (n, 3, 3)."""
    e = np.asarray(euler, dtype=float).reshape(-1, 3)
    if degrees:
        e = np.radians(e)
    c1, s1 = np.cos(e[:, 0]), np.sin(e[:, 0])
    c, s = np.cos(e[:, 1]), np.sin(e[:, 1])
    c2, s2 = np.cos(e[:, 2]), np.sin(e[:, 2])
    g = np.empty((len(e), 3, 3))
    g[:, 0, 0] = c1 * c2 - s1 * s2 * c
    g[:, 0, 1] = s1 * c2 + c1 * s2 * c
    g[:, 0, 2] = s2 * s
    g[:, 1, 0] = -c1 * s2 - s1 * c2 * c
    g[:, 1, 1] = -s1 * s2 + c1 * c2 * c
    g[:, 1, 2] = c2 * s
    g[:, 2, 0] = s1 * s
    g[:, 2, 1] = -c1 * s
    g[:, 2, 2] = c
    return g


def matrix_to_euler(g, *, degrees: bool = True) -> np.ndarray:
    """Inverse of :func:`euler_to_matrix`; angles in [0, 360) x [0, 180] x [0, 360)."""
    g = np.asarray(g, dtype=float).reshape(-1, 3, 3)
    Phi = np.arccos(np.clip(g[:, 2, 2], -1.0, 1.0))
    sin_phi = np.sin(Phi)
    regular = sin_phi > 1e-9
    phi1 = np.where(
        regular, np.arctan2(g[:, 2, 0], -g[:, 2, 1]), np.arctan2(g[:, 0, 1], g[:, 0, 0])
    )
    phi2 = np.where(regular, np.arctan2(g[:, 0, 2], g[:, 1, 2]), 0.0)
    euler = np.stack([np.mod(phi1, 2 * np.pi), Phi, np.mod(phi2, 2 * np.pi)], axis=1)
    return np.degrees(euler) if degrees else euler


# -- the lattices of crystals (homogenization.crystal, texture and variants use them) -----


@cache
def _lattice_rotations(lattice: str) -> tuple:
    """The proper rotations of the point group of a lattice (24 of the cube, 12 of the
    hexagonal prism), in the axes of the crystal."""
    out = []
    if lattice == "cubic":
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1.0, -1.0), repeat=3):
                m = np.zeros((3, 3))
                for i, (p, s) in enumerate(zip(perm, signs, strict=True)):
                    m[i, p] = s
                if np.linalg.det(m) > 0:
                    out.append(m)
        return tuple(out)
    if lattice != "hexagonal":
        raise ValueError(f"lattice: cubic or hexagonal, got {lattice!r}")
    for k in range(6):
        a = k * math.pi / 3.0
        c, s = math.cos(a), math.sin(a)
        out.append(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
        b = k * math.pi / 6.0  # a two-fold axis of the basal plane
        u = np.array([math.cos(b), math.sin(b), 0.0])
        out.append(2.0 * np.outer(u, u) - np.eye(3))
    return tuple(out)


def _lattice_vector(indices, lattice: str, ratio: float | None, plane: bool) -> np.ndarray:
    """The normal of a plane or a direction of a lattice in the Cartesian axes of the
    crystal (not normalized): Miller indices of the cube; Miller-Bravais indices of the
    hexagonal lattice, ``a_1`` along the first axis and ``c`` along the third."""
    if lattice == "cubic":
        return np.array(indices, dtype=float)
    h, k, i, last = indices
    if h + k + i != 0:
        raise ValueError(f"crystal: Miller-Bravais indices {indices}: the first three sum to 0")
    if plane:
        return np.array([h, (h + 2.0 * k) / math.sqrt(3.0), last / ratio])
    u, v = h - i, k - i  # the three-index direction
    return np.array([u - 0.5 * v, 0.5 * math.sqrt(3.0) * v, last * ratio])
