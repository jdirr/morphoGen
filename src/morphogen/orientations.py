"""Orientation distributions of fibre axes, and random crystallographic orientations.

Fibre axes are given in configuration files as::

    orientation: isotropic                              # uniform on the unit sphere
    orientation: {type: aligned, direction: [0, 0, 1]}  # all fibres along a direction
    orientation: {type: planar, normal: [0, 0, 1]}      # uniform in the plane normal to `normal`
    # in that plane, more often near `direction`: order 0 is planar, order 1 aligned
    orientation: {type: planar_von_mises, direction: [1, 0, 0], order: 0.3, normal: [0, 0, 1]}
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
from dataclasses import dataclass
from functools import cache

import numpy as np

from morphogen._utils import unit_vector

#: Angles of the uniform grid of [0, pi/2] on which functions of the angle between an axis
#: and a direction are tabulated when a law has more axes than that (:func:`angle_weights`)
ANGLE_GRID = 193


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

    def quadrature(self, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
        """Axes (m x 3) and weights (m, summing to 1) such that ``sum(w f(u))``
        approximates ``E[f(u)]`` for smooth functions of the axis. The laws below have
        rules of their own; this default takes ``8 n^2`` axes drawn from a fixed seed (a
        deterministic Monte Carlo rule)."""
        u = self.sample(np.random.default_rng(2026), 8 * n * n).reshape(-1, 3)
        return u, np.full(len(u), 1.0 / len(u))


def _about(axis, cosines, weights, azimuths: int) -> tuple[np.ndarray, np.ndarray]:
    """The product rule of the axes at the polar ``cosines`` (of the given weights)
    about ``axis``, each at ``azimuths`` equally spaced azimuths."""
    a = np.asarray(axis, dtype=float)
    e1, e2 = orthonormal_basis(a[None])
    phi = (np.arange(azimuths) + 0.5) * (2.0 * np.pi / azimuths)
    c = np.clip(np.asarray(cosines, dtype=float), -1.0, 1.0)[:, None, None]
    side = np.cos(phi)[None, :, None] * e1 + np.sin(phi)[None, :, None] * e2
    u = c * a + np.sqrt(1.0 - c * c) * side
    w = np.repeat(np.asarray(weights, dtype=float) / azimuths, azimuths)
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

    def quadrature(self, n=24):
        """``8n`` equally spaced azimuths in the plane (the trapezoidal rule)."""
        return _about(self.normal, np.zeros(1), np.ones(1), 8 * n)


@dataclass(frozen=True)
class PlanarVonMises(OrientationDistribution):
    """Directions in the plane orthogonal to ``normal``, more often near ``direction``: the
    von Mises law of twice their angle ``t`` to it (Mardia & Jupp 2000, axial data), of density
    ``exp(κ cos 2t) / (π I0(κ))`` over half a turn. Its ``order`` is the mean of ``cos 2t``,
    ``I1(κ) / I0(κ)``: 0 for the directions of :class:`Planar`, 1 for those of
    :class:`Aligned`; it is the order that
    :func:`morphogen.morphology.profiles.orientation_profile` measures. The part of
    ``direction`` along the normal is left out."""

    direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    order: float = 0.3
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        if not 0.0 <= self.order <= 1.0:
            raise ValueError(f"planar_von_mises.order: from 0 to 1, got {self.order!r}")
        n = unit_vector(self.normal, "planar_von_mises.normal")
        d = unit_vector(self.direction, "planar_von_mises.direction")
        flat = d - (d @ n) * n
        if np.linalg.norm(flat) < 1e-6:
            raise ValueError("planar_von_mises.direction: not along the normal")
        flat /= np.linalg.norm(flat)
        for name, u in (("normal", n), ("direction", flat)):
            given = np.asarray(getattr(self, name), dtype=float)
            if np.max(np.abs(u - given)) <= 1e-15:
                u = given  # a unit vector kept (round trips)
            object.__setattr__(self, name, tuple(float(c) for c in u))
        object.__setattr__(self, "order", float(self.order))

    @property
    def concentration(self) -> float:
        """``κ``, such that ``I1(κ) / I0(κ)`` is the order (infinite for 1)."""
        r = self.order
        if r >= 1.0 - 1e-9:
            return math.inf
        if r < 1e-9:
            return 2.0 * r
        from scipy.optimize import brentq
        from scipy.special import ive

        return float(brentq(lambda k: ive(1, k) / ive(0, k) - r, r, 2.0 / (1.0 - r), xtol=1e-13))

    def _at(self, angles) -> np.ndarray:
        """The axes at the ``angles`` (radians) to the direction, in the plane."""
        d = np.asarray(self.direction)
        side = np.cross(self.normal, d)
        t = np.asarray(angles, dtype=float)[:, None]
        return np.cos(t) * d + np.sin(t) * side

    def sample(self, rng, n):
        k = self.concentration
        if math.isinf(k):
            return np.tile(np.array(self.direction), (int(n), 1))
        half = 0.5 * rng.vonmises(0.0, k, int(n))
        return self._at(half + np.pi * rng.integers(0, 2, int(n)))

    def to_config(self):
        return {"type": "planar_von_mises", "direction": list(self.direction),
                "order": self.order, "normal": list(self.normal)}  # fmt: skip

    def quadrature(self, n=24):
        """``8n`` equally spaced angles over the half turn (the trapezoidal rule), or over what
        the law reaches of it when it is narrow."""
        k = self.concentration
        if math.isinf(k):
            return np.array([self.direction]), np.ones(1)
        # beyond it the density is below 1e-13 of its largest
        reach = 0.5 * math.acos(1.0 - 30.0 / k) if k > 15.0 else 0.5 * math.pi
        t = ((np.arange(8 * n) + 0.5) / (8 * n) * 2.0 - 1.0) * reach
        w = np.exp(k * (np.cos(2.0 * t) - 1.0))
        return self._at(t), w / w.sum()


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
        w = np.ones(len(laws)) if self.weights is None else np.asarray(self.weights, dtype=float)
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


def angle_weights(orientation: OrientationDistribution, direction=None, n: int = 24, *,
                  grid: bool = False):  # fmt: skip
    """The angles ``b`` in [0, pi/2] between the axes of ``orientation`` and ``direction``
    (between undirected lines) and their weights, so that ``sum(w f(b))`` approximates
    ``E[f(b)]``: 128 Gauss-Legendre nodes of ``cos b`` in [0, 1] for isotropic axes or
    without a direction (a direction uniform on the sphere); otherwise the angles of the
    axes of the quadrature of the law, gathered on the :data:`ANGLE_GRID` nodes of a
    uniform grid of [0, pi/2] when there are more, or always with ``grid`` (the weight of
    an angle shared by the two nodes about it, in proportion to their nearness: linear
    interpolation of ``f``)."""
    if (direction is None or isinstance(orientation, Isotropic)) and not grid:
        c, w = _legendre(128)
        return np.arccos(c), w
    if direction is None:
        orientation, direction = Isotropic(), (0.0, 0.0, 1.0)
    d = unit_vector(direction, "direction")
    u, w = orientation.quadrature(n)
    angle = np.arccos(np.clip(np.abs(u.reshape(-1, 3) @ d), 0.0, 1.0))
    if len(angle) <= ANGLE_GRID and not grid:
        return angle, w
    grid = np.linspace(0.0, 0.5 * np.pi, ANGLE_GRID)
    pos = angle / grid[1]
    i = np.minimum(pos.astype(np.int64), ANGLE_GRID - 2)
    frac = pos - i
    out = np.zeros(ANGLE_GRID)
    np.add.at(out, i, w * (1.0 - frac))
    np.add.at(out, i + 1, w * frac)
    return grid, out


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


_TYPES = ", ".join(("isotropic", "aligned", "planar", "planar_von_mises", "beta", "girdle",
                    "von_mises_fisher", "mixture", "measured"))  # fmt: skip


def orientation_from_config(value, name: str = "orientation") -> OrientationDistribution:
    """An orientation distribution from a configuration value: its name (``isotropic``) or
    a mapping with its ``type`` (isotropic, aligned, planar, planar_von_mises, beta, girdle,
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
            return Aligned(tuple(cfg.get("direction", (0.0, 0.0, 1.0))))
        if kind == "planar" and set(cfg) <= {"normal"}:
            return Planar(tuple(cfg.get("normal", (0.0, 0.0, 1.0))))
        if kind == "planar_von_mises" and set(cfg) <= {"direction", "order", "normal"}:
            direction = tuple(cfg.get("direction", (1.0, 0.0, 0.0)))
            normal = tuple(cfg.get("normal", (0.0, 0.0, 1.0)))
            return PlanarVonMises(direction, float(cfg.get("order", 0.3)), normal)
        if kind == "beta" and set(cfg) <= {"beta", "axis"}:
            return Beta(float(cfg.get("beta", 1.0)), tuple(cfg.get("axis", (0.0, 0.0, 1.0))))
        if kind == "girdle" and set(cfg) <= {"sigma", "axis"}:
            axis = tuple(cfg.get("axis", (0.0, 0.0, 1.0)))
            return Girdle(float(cfg.get("sigma", 0.4)), axis)
        if kind in ("von_mises_fisher", "vmf") and set(cfg) <= {"kappa", "axis"}:
            axis = tuple(cfg.get("axis", (0.0, 0.0, 1.0)))
            return VonMisesFisher(float(cfg.get("kappa", 10.0)), axis)
        if kind == "measured" and set(cfg) <= {"file", "spread", "threshold", "min_size",
                                               "phase", "axes", "setting"}:  # fmt: skip
            return Measured(**cfg)
        if kind == "mixture" and "laws" in cfg and set(cfg) <= {"laws", "weights"}:
            if not isinstance(cfg["laws"], tuple):
                raise ValueError("mixture.laws: a list of orientation laws")
            weights = cfg.get("weights")
            return Mixture(cfg["laws"], None if weights is None else tuple(map(float, weights)))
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
