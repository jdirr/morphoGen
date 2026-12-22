"""Displacement fields that deform a structure between two images, and their inverses.

A deformation maps a point ``X`` of the reference configuration to ``x = X + u(X)``;
``u`` is given in the reference (Lagrangian), as digital volume correlation measures it at
the centres of its subsets. To image the deformed structure, each point ``x`` of the
deformed image is mapped back, ``X = φ^{-1}(x)``, and takes the phase of the structure at
``X``: the geometry is exact, never resampled from the reference image. The inverse is
exact for affine maps; otherwise Newton's iterations ``X <- X - (I + ∇u(X))^{-1} (X +
u(X) - x)`` from ``X = x - u(x)``, which converge while ``|∇u|`` stays below 1.

* :class:`Affine`: ``x = c + F (X - c) + t`` about a centre ``c``: translations, rotations
  and stretches (:func:`translation`, :func:`rotation`, :func:`stretch`), the rigid and
  homogeneous fields of the synthetic beads of Tong et al. (2026);
* :class:`Sinusoidal`: one component ``u_i = A(s) sin(2 π s / λ(s))`` along a coordinate
  ``s`` from the edge of the image, the amplitude and the wavelength varying linearly
  across it (Tong et al. 2026, Eq. 12; the DIC Challenge sample 14 of Reu et al. 2018);
* :class:`NodalField`: displacements at the nodes of a regular grid, trilinear between
  them, plus a uniform gradient: the fields of the solvers, among them the periodic
  elastic field of a voxel image under a macroscopic strain, ``u = E X + w``
  (:func:`elastic_field`, the FFT solver of :mod:`morphogen.homogenization.fft`): a
  ground truth that follows the microstructure, as the finite element fields of the
  synthetic fibre networks of Sarkar & Notbohm (2022).

Reu, P. L. et al. (2018). DIC challenge: developing images and guidelines for evaluating
accuracy and resolution of 2D analyses. *Exp. Mech.* 58, 1067-1099.
Sarkar, M., Notbohm, J. (2022). Quantification of errors in applying DIC to fiber networks
imaged by confocal microscopy. *Exp. Mech.* 62, 1175-1189.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from morphogen._jit import njit, prange
from morphogen._utils import as_triplet

log = logging.getLogger("morphogen")


def _points(points) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    return pts.reshape(-1, 3)


class Deformation(ABC):
    """A displacement field of the reference configuration (lengths of the structure)."""

    kind = ""

    @abstractmethod
    def displacement(self, points) -> np.ndarray:
        """``u(X)`` at points (rows) of the reference configuration."""

    @abstractmethod
    def gradient(self, points) -> np.ndarray:
        """``∂u_i / ∂X_j`` at points (n x 3 x 3)."""

    def deform(self, points) -> np.ndarray:
        """``x = X + u(X)``."""
        pts = _points(points)
        return pts + self.displacement(pts)

    def inverse(self, points, *, tol: float = 1e-10, maxiter: int = 50) -> np.ndarray:
        """The reference points ``X`` of points ``x`` of the deformed configuration, by
        Newton's iterations (``tol``: on the mismatch ``|X + u(X) - x|``, relative to the
        largest coordinate)."""
        x = _points(points)
        X = x - self.displacement(x)
        scale = max(1.0, float(np.abs(x).max(initial=0.0)))
        for _ in range(int(maxiter)):
            r = X + self.displacement(X) - x
            err = np.abs(r).max(axis=1)
            todo = err > tol * scale
            if not todo.any():
                return X
            jac = self.gradient(X[todo]) + np.eye(3)
            X[todo] -= np.linalg.solve(jac, r[todo][:, :, None])[:, :, 0]
        r = np.abs(X + self.displacement(X) - x).max()
        if r > 1e3 * tol * scale:
            log.warning(
                "inverse of the deformation: mismatch %.2e after %d iterations "
                "(is |grad u| below 1?)",
                r,
                maxiter,
            )
        return X

    @abstractmethod
    def to_dict(self) -> dict:
        """The parameters of the field (JSON)."""


@dataclass(frozen=True, eq=False)
class Affine(Deformation):
    """``x = c + F (X - c) + t``: the deformation gradient ``matrix`` ``F`` about the
    ``centre`` ``c``, then the ``translation`` ``t``."""

    matrix: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)

    kind = "affine"

    def __post_init__(self) -> None:
        f = np.asarray(self.matrix, dtype=float)
        if f.shape != (3, 3):
            raise ValueError("matrix: the 3 x 3 deformation gradient")
        if not np.linalg.det(f) > 0.0:
            raise ValueError("matrix: a deformation gradient of positive determinant")
        object.__setattr__(self, "matrix", f)
        object.__setattr__(self, "translation", as_triplet(self.translation, "translation"))
        object.__setattr__(self, "centre", as_triplet(self.centre, "centre"))

    def displacement(self, points) -> np.ndarray:
        rel = _points(points) - np.asarray(self.centre)
        return rel @ (self.matrix - np.eye(3)).T + np.asarray(self.translation)

    def gradient(self, points) -> np.ndarray:
        n = len(_points(points))
        return np.broadcast_to(self.matrix - np.eye(3), (n, 3, 3)).copy()

    def inverse(self, points, *, tol: float = 1e-10, maxiter: int = 50) -> np.ndarray:
        c = np.asarray(self.centre)
        rel = _points(points) - c - np.asarray(self.translation)
        return c + np.linalg.solve(self.matrix, rel.T).T

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "matrix": self.matrix.tolist(),
            "translation": list(self.translation),
            "centre": list(self.centre),
        }


def translation(vector) -> Affine:
    """A rigid translation by ``vector``."""
    return Affine(translation=as_triplet(vector, "translation"))


def rotation(angle: float, axis=(0.0, 0.0, 1.0), centre=(0.0, 0.0, 0.0)) -> Affine:
    """A rigid rotation by ``angle`` (degrees, counterclockwise about ``axis``) about the
    line through ``centre`` (Rodrigues' formula)."""
    a = np.asarray(as_triplet(axis, "axis"))
    norm = float(np.linalg.norm(a))
    if norm == 0.0:
        raise ValueError("axis: a nonzero vector")
    a = a / norm
    t = math.radians(float(angle))
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    r = np.eye(3) + math.sin(t) * k + (1.0 - math.cos(t)) * k @ k
    return Affine(matrix=r, centre=as_triplet(centre, "centre"))


def stretch(stretches, centre=(0.0, 0.0, 0.0)) -> Affine:
    """The principal ``stretches`` along x, y and z (``F = diag(λ1, λ2, λ3)``, Tong et al.
    2026, Eq. 13) about ``centre``."""
    lam = as_triplet(stretches, "stretches", positive=True)
    return Affine(matrix=np.diag(lam), centre=as_triplet(centre, "centre"))


@dataclass(frozen=True)
class Sinusoidal(Deformation):
    """The ``component`` (0, 1, 2: x, y, z) of ``u`` is ``A(s) sin(2 π s / λ(s))``, ``s``
    the coordinate ``along`` an axis from ``start``; the amplitude goes linearly from
    ``amplitude[0]`` to ``amplitude[1]`` and the wavelength from ``wavelength[0]`` to
    ``wavelength[1]`` over ``length``, and keep their end values beyond."""

    amplitude: tuple[float, float] = (1.0, 1.0)
    wavelength: tuple[float, float] = (200.0, 10.0)
    length: float = 1.0
    component: int = 0
    along: int = 0
    start: float = 0.0

    kind = "sinusoidal"

    def __post_init__(self) -> None:
        amp = tuple(float(v) for v in np.broadcast_to(np.asarray(self.amplitude, float), 2))
        lam = tuple(float(v) for v in np.broadcast_to(np.asarray(self.wavelength, float), 2))
        if min(lam) <= 0.0:
            raise ValueError("wavelength: positive lengths")
        if not self.length > 0.0:
            raise ValueError("length: a positive length")
        if int(self.component) not in (0, 1, 2) or int(self.along) not in (0, 1, 2):
            raise ValueError("component, along: axes 0, 1 or 2")
        object.__setattr__(self, "amplitude", amp)
        object.__setattr__(self, "wavelength", lam)
        object.__setattr__(self, "component", int(self.component))
        object.__setattr__(self, "along", int(self.along))

    def _terms(self, points):
        s = _points(points)[:, self.along] - float(self.start)
        t = np.clip(s / float(self.length), 0.0, 1.0)
        inside = (s > 0.0) & (s < float(self.length))
        a0, a1 = self.amplitude
        l0, l1 = self.wavelength
        a = a0 + (a1 - a0) * t
        lam = l0 + (l1 - l0) * t
        da = np.where(inside, (a1 - a0) / float(self.length), 0.0)
        dlam = np.where(inside, (l1 - l0) / float(self.length), 0.0)
        theta = 2.0 * math.pi * s / lam
        dtheta = 2.0 * math.pi * (lam - s * dlam) / lam**2
        return a, da, theta, dtheta

    def displacement(self, points) -> np.ndarray:
        pts = _points(points)
        a, _, theta, _ = self._terms(pts)
        u = np.zeros_like(pts)
        u[:, self.component] = a * np.sin(theta)
        return u

    def gradient(self, points) -> np.ndarray:
        pts = _points(points)
        a, da, theta, dtheta = self._terms(pts)
        g = np.zeros((len(pts), 3, 3))
        g[:, self.component, self.along] = da * np.sin(theta) + a * np.cos(theta) * dtheta
        return g

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "amplitude": list(self.amplitude),
            "wavelength": list(self.wavelength),
            "length": float(self.length),
            "component": self.component,
            "along": self.along,
            "start": float(self.start),
        }


@dataclass(frozen=True, eq=False)
class NodalField(Deformation):
    """Displacements ``values`` (``nx x ny x nz x 3``) at the nodes ``origin + (i, j, k)
    spacing`` of a grid, trilinear between them (periodic: the node ``n`` is the node 0),
    plus the uniform displacement gradient ``gradient_mean`` about ``origin``: ``u(X) = H (X
    - origin) + w(X)``."""

    values: np.ndarray
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    periodic: bool = True
    gradient_mean: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))

    kind = "nodal"

    def __post_init__(self) -> None:
        w = np.asarray(self.values, dtype=float)
        if w.ndim != 4 or w.shape[3] != 3:
            raise ValueError("values: an array nx x ny x nz x 3")
        if not self.periodic and min(w.shape[:3]) < 2:
            raise ValueError("values: at least two nodes along each axis")
        h = np.asarray(self.gradient_mean, dtype=float)
        if h.shape != (3, 3):
            raise ValueError("gradient_mean: a 3 x 3 matrix")
        object.__setattr__(self, "values", w)
        object.__setattr__(self, "gradient_mean", h)
        object.__setattr__(self, "spacing", as_triplet(self.spacing, "spacing", positive=True))
        object.__setattr__(self, "origin", as_triplet(self.origin, "origin"))

    def _arrays(self):
        return (
            np.ascontiguousarray(self.values),
            np.asarray(self.origin, float),
            np.asarray(self.spacing, float),
            bool(self.periodic),
            np.ascontiguousarray(self.gradient_mean),
        )

    def displacement(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(_points(points))
        u = np.empty_like(pts)
        g = np.empty((0, 3, 3))
        _nodal_at(*self._arrays(), pts, u, g, False)
        return u

    def gradient(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(_points(points))
        u = np.empty_like(pts)
        g = np.empty((len(pts), 3, 3))
        _nodal_at(*self._arrays(), pts, u, g, True)
        return g

    def inverse(self, points, *, tol: float = 1e-10, maxiter: int = 50) -> np.ndarray:
        x = np.ascontiguousarray(_points(points))
        X = np.empty_like(x)
        scale = max(1.0, float(np.abs(x).max(initial=0.0)))
        worst = _nodal_inverse(*self._arrays(), x, X, float(tol) * scale, int(maxiter))
        if worst > 1e3 * tol * scale:
            log.warning(
                "inverse of the deformation: mismatch %.2e after %d iterations "
                "(is |grad u| below 1?)",
                worst,
                maxiter,
            )
        return X

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "shape": list(self.values.shape[:3]),
            "spacing": list(self.spacing),
            "origin": list(self.origin),
            "periodic": bool(self.periodic),
            "gradient_mean": self.gradient_mean.tolist(),
        }


@njit(cache=True)
def _nodal_point(values, origin, spacing, periodic, mean, p, u, g, grad):
    """``u`` (and ``g`` = ``∇u`` when ``grad``) of a nodal field at the point ``p``."""
    nx, ny, nz = values.shape[0], values.shape[1], values.shape[2]
    n = (nx, ny, nz)
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    t = np.empty(3)
    for a in range(3):
        r = (p[a] - origin[a]) / spacing[a]
        b = int(np.floor(r))
        if not periodic:
            b = min(max(b, 0), n[a] - 2)
        t[a] = r - b
        if periodic:
            lo[a] = b % n[a]
            hi[a] = (b + 1) % n[a]
        else:
            lo[a] = b
            hi[a] = b + 1
    for c in range(3):
        u[c] = 0.0
        if grad:
            for d in range(3):
                g[c, d] = 0.0
    for q in range(8):
        a, b, c = q >> 2, (q >> 1) & 1, q & 1
        i = hi[0] if a else lo[0]
        j = hi[1] if b else lo[1]
        k = hi[2] if c else lo[2]
        wx = t[0] if a else 1.0 - t[0]
        wy = t[1] if b else 1.0 - t[1]
        wz = t[2] if c else 1.0 - t[2]
        dx = (1.0 if a else -1.0) / spacing[0]
        dy = (1.0 if b else -1.0) / spacing[1]
        dz = (1.0 if c else -1.0) / spacing[2]
        for m in range(3):
            v = values[i, j, k, m]
            u[m] += wx * wy * wz * v
            if grad:
                g[m, 0] += dx * wy * wz * v
                g[m, 1] += wx * dy * wz * v
                g[m, 2] += wx * wy * dz * v
    for m in range(3):
        for d in range(3):
            u[m] += mean[m, d] * (p[d] - origin[d])
            if grad:
                g[m, d] += mean[m, d]


@njit(parallel=True, cache=True)
def _nodal_at(values, origin, spacing, periodic, mean, pts, out_u, out_g, grad):
    for n in prange(pts.shape[0]):
        u = np.empty(3)
        g = np.empty((3, 3))
        _nodal_point(values, origin, spacing, periodic, mean, pts[n], u, g, grad)
        for m in range(3):
            out_u[n, m] = u[m]
            if grad:
                for d in range(3):
                    out_g[n, m, d] = g[m, d]


@njit(parallel=True, cache=True)
def _nodal_inverse(values, origin, spacing, periodic, mean, x, out, tol, maxiter):
    """``X`` with ``X + u(X) = x`` for each point, by Newton's iterations from ``x - u(x)``;
    the largest mismatch left."""
    worst = np.zeros(x.shape[0])
    for n in prange(x.shape[0]):
        u = np.empty(3)
        g = np.empty((3, 3))
        X = np.empty(3)
        _nodal_point(values, origin, spacing, periodic, mean, x[n], u, g, False)
        for m in range(3):
            X[m] = x[n, m] - u[m]
        err = 0.0
        for _ in range(maxiter):
            _nodal_point(values, origin, spacing, periodic, mean, X, u, g, True)
            r0 = X[0] + u[0] - x[n, 0]
            r1 = X[1] + u[1] - x[n, 1]
            r2 = X[2] + u[2] - x[n, 2]
            err = max(abs(r0), abs(r1), abs(r2))
            if err <= tol:
                break
            a00, a01, a02 = 1.0 + g[0, 0], g[0, 1], g[0, 2]
            a10, a11, a12 = g[1, 0], 1.0 + g[1, 1], g[1, 2]
            a20, a21, a22 = g[2, 0], g[2, 1], 1.0 + g[2, 2]
            c00 = a11 * a22 - a12 * a21
            c01 = a02 * a21 - a01 * a22
            c02 = a01 * a12 - a02 * a11
            c10 = a12 * a20 - a10 * a22
            c11 = a00 * a22 - a02 * a20
            c12 = a02 * a10 - a00 * a12
            c20 = a10 * a21 - a11 * a20
            c21 = a01 * a20 - a00 * a21
            c22 = a00 * a11 - a01 * a10
            det = a00 * c00 + a01 * c10 + a02 * c20
            X[0] -= (c00 * r0 + c01 * r1 + c02 * r2) / det
            X[1] -= (c10 * r0 + c11 * r1 + c12 * r2) / det
            X[2] -= (c20 * r0 + c21 * r1 + c22 * r2) / det
        worst[n] = err
        for m in range(3):
            out[n, m] = X[m]
    return worst.max() if x.shape[0] else 0.0


def elastic_field(image, materials, strain, *, tol: float = 1e-8) -> NodalField:
    """The periodic elastic displacement of a voxel image of phases under the macroscopic
    ``strain`` (a symmetric 3 x 3 tensor, or 6 components in morphoGen's Voigt order 11,
    22, 33, 23, 31, 12 with engineering shears): ``u = E (X - origin) + w``, ``w`` the
    periodic fluctuation that the FFT solver computes at the corners of the voxels
    (:meth:`~morphogen.homogenization.fft.FFTElasticProblem.fluctuation`)."""
    from morphogen.homogenization.fft import FFTElasticProblem

    e = np.asarray(strain, dtype=float)
    if e.shape == (3, 3):
        if not np.allclose(e, e.T):
            raise ValueError("strain: a symmetric tensor")
        voigt = np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[1, 2], 2 * e[2, 0], 2 * e[0, 1]])
    elif e.shape == (6,):
        voigt = e
        e = np.array(
            [[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2], [e[4] / 2, e[3] / 2, e[2]]]
        )
    else:
        raise ValueError("strain: a 3 x 3 tensor or 6 components (Voigt)")
    problem = FFTElasticProblem(image, materials, tol=tol)
    w = problem.fluctuation(voigt)
    return NodalField(
        values=w, spacing=image.spacing, origin=image.origin, periodic=True, gradient_mean=e
    )


def from_dict(data: dict) -> Deformation:
    """A deformation from :meth:`Deformation.to_dict` (not the nodal fields, whose values
    are kept apart)."""
    data = dict(data)
    kind = data.pop("kind", None)
    if kind == "affine":
        return Affine(
            matrix=np.asarray(data["matrix"]),
            translation=data["translation"],
            centre=data["centre"],
        )
    if kind == "sinusoidal":
        return Sinusoidal(**data)
    raise ValueError(f"deformation: kind 'affine' or 'sinusoidal', got {kind!r}")
