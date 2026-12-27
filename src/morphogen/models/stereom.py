"""Stereom, the porous calcite of the skeleton of echinoderms: Primitive-like, Diamond-like
and disordered networks in one connected layered solid.

The plates and spines of sea urchins, starfish and crinoids are a labyrinth of calcite
trabeculae, the stereom, whose pores hold the living tissue. In an interambulacral plate of
the sea urchin *Cidaris rugosa*, Jessop et al. (2024) found three networks stacked across
the plate, all of them bicontinuous (one connected solid, one connected pore space): below
the outer face a slightly sheared **Primitive** network, in the middle a **Diamond** one
whose [111] direction is 16 degrees from the normal of the plate, and on the inner face a
**disordered** one, coarser and denser. The model stacks such layers along ``axis``, from
the lower face of the box (the inside of the animal) up.

**One layer.** The solid is the lower side of a level of a nodal function ``F`` (``u``, ``v``
and ``w`` 2 pi times the coordinates along the axes of the cell)::

    primitive:  F = cos u + cos v + cos w
    diamond:    F = sin u sin v sin w + sin u cos v cos w + cos u sin v cos w + cos u cos v sin w

on a lattice whose cell has three equal edges ``cell_size`` at equal angles ``angle`` (90:
cubic; the Primitive network of the sea urchin: 77), oriented by the normal of its lattice
planes ``planes``, ``tilt`` degrees from the axis of the stack towards ``azimuth``, and by
its ``twist`` about that normal, and placed at random. **Disorder** moves the points: ``F``
is read at ``x + d(x)``, ``d`` a smooth Gaussian random field of root mean square
``disorder`` (in cells) along each axis and of correlation ``exp(-r^2 / 2 l^2)``, ``l`` the
``correlation`` (in cells). The network keeps its connections, while its cells bend and
their order fades with distance: the mean of a harmonic of wave vector ``G`` is multiplied by
``exp(-(G s)^2 / 2)``, ``s = disorder * cell_size`` (a Debye-Waller factor), and the
correlation of ``F`` between two points ``r`` apart is::

    C(r) = sum_G c_G cos(G.r) exp(-(G s)^2 (1 - exp(-r^2 / 2 l^2)))

over the 6 harmonics of the Primitive or the 8 of the Diamond function
(:func:`nodal_correlation`). A tenth of a cell leaves a crystal with thermal-like motion;
from two to three tenths no positional order is left beyond a few cells, and the network is
an amorphous one of the same connections. The disordered layer is the Diamond network so
displaced by default: about four struts meet at the nodes of the disordered layer of the scan,
and its widths, surface, conduction and order are near those of this network (theory notes 402).

**The stack.** The uniform random position of its lattice gives ``F`` at any point the law
of ``F`` over a cell, whatever the displacements: with ``C`` its distribution function, ``z =
Phi^-1(C(F))`` is a standard Gaussian variable. Those of two layers are independent, so that
across a transition the combination::

    z = sqrt(p) z_1 + sqrt(1 - p) z_2

is a standard Gaussian variable as well, ``p`` going smoothly from 1 to 0 over the width
``transition``. The solid ``{z <= Phi^-1(phi(s))}`` then has, on average over realizations,
**exactly** the fraction ``phi(s)`` at each height ``s``, within the layers, whose
``volume_fraction`` may vary linearly between two values, and across the transitions; the
networks merge into each other and stay connected.

**Periodic boxes.** The reciprocal vectors of the lattices are moved to the nearest ones of
the box (the cells are strained: ``lattice_error`` of the summary, the smaller the larger
the box), the displacements are those of the periodic box, and the last layer passes into
the first. The fractions stay exact.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numba import njit, prange
from scipy.spatial.transform import Rotation
from scipy.special import ndtri

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng

#: The nodal functions, by their code in the kernels
SURFACES = {"primitive": 0, "diamond": 1}
#: The largest value of the nodal functions (the least is its opposite)
_HIGHEST = {"primitive": 3.0, "diamond": math.sqrt(2.0)}
#: The harmonics of the nodal functions (cycles per cell along its axes), one of each pair
_HARMONICS = {
    "primitive": np.eye(3),
    "diamond": np.array([(1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)], dtype=float),
}
#: The three stereoms of the sea urchin *Cidaris rugosa* (micrometres and degrees). The
#: fractions, the cells of the first two, the angle of the axes and the orientation of the
#: Diamond are those of Jessop et al. (2024), Table 1 (means of eight samples each). The
#: orientation of the Primitive, the disorder of the three and the cell of the disordered one
#: are fitted on their scan (theory notes 402)
STEREOMS = {
    "primitive": {
        "surface": "primitive", "cell_size": 26.0, "volume_fraction": 0.38, "angle": 77.0,
        "disorder": 0.18, "correlation": 1.0, "planes": (1.0, 0.0, 0.0), "tilt": 23.0,
        "azimuth": 0.0, "twist": None,
    },
    "diamond": {
        "surface": "diamond", "cell_size": 37.0, "volume_fraction": 0.31, "angle": 90.0,
        "disorder": 0.2, "correlation": 1.0, "planes": (1.0, 1.0, 1.0), "tilt": 16.0,
        "azimuth": 0.0, "twist": None,
    },
    "disordered": {
        "surface": "diamond", "cell_size": 60.0, "volume_fraction": 0.48, "angle": 90.0,
        "disorder": 0.3, "correlation": 1.0, "planes": (1.0, 1.0, 1.0), "tilt": None,
        "azimuth": 0.0, "twist": None,
    },
}  # fmt: skip
#: Probability beyond which the Gaussian variable of a nodal function is cut
_TAIL = 1e-6
#: Nodes of the table of the distribution of a nodal function
_NODES = 2001
#: Voxels evaluated at once
_CHUNK = 1 << 21


# -- the nodal functions -----------------------------------------------------------------------


def _conditional(surface: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``F = shift + amplitude cos(w - w0)`` along ``w``, for ``u`` and ``v`` uniform: the
    shifts and the amplitudes at the points of a midpoint rule."""
    q = (np.arange(n) + 0.5) * math.pi / n
    a, b = np.meshgrid(q, q, indexing="ij")
    if surface == "primitive":  # (cos u + cos v) + cos w
        shift = np.cos(a) + np.cos(b)
        return shift.ravel(), np.ones(n * n)
    # cos(u - v) sin w + sin(u + v) cos w, u - v and u + v uniform and independent
    return np.zeros(n * n), np.sqrt(np.cos(a) ** 2 + np.sin(b) ** 2).ravel()


def _check_surface(surface: str) -> None:
    if surface not in SURFACES:
        raise ValueError(f"surface: {' or '.join(SURFACES)}, got {surface!r}")


def nodal_fraction(surface: str, level, n: int = 192):
    """The volume fraction of ``{F <= level}`` for the nodal function of a surface
    (``primitive`` or ``diamond``): integrated in closed form along one axis of the cell,
    and by a midpoint rule of ``n^2`` points over the others."""
    _check_surface(surface)
    shift, amplitude = _conditional(surface, n)
    t = np.atleast_1d(np.asarray(level, dtype=float))
    out = np.empty(t.shape)
    for i, value in np.ndenumerate(t):
        out[i] = 1.0 - np.arccos(np.clip((value - shift) / amplitude, -1.0, 1.0)).mean() / math.pi
    return out if np.ndim(level) else float(out[0])


@functools.cache
def _score_table(surface: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Levels ``F``, the Gaussian variable ``Phi^-1(C(F))`` and its slope (read-only)."""
    half = _HIGHEST[surface] * np.sin(0.5 * math.pi * np.linspace(-1.0, 0.0, _NODES // 2 + 1))
    lower = ndtri(np.clip(nodal_fraction(surface, half), _TAIL, 0.5))
    levels = np.concatenate([half, -half[-2::-1]])
    score = np.concatenate([lower, -lower[-2::-1]])
    slope = np.gradient(score, levels)
    for table in (levels, score, slope):
        table.flags.writeable = False
    return levels, score, slope


def nodal_level(surface: str, fraction):
    """The level of the nodal function of a surface below which lies the volume fraction
    ``fraction`` of the cell. Both networks come apart into the blobs of their nodes below the
    level -1, a fraction of 0.213 for the Primitive and of 0.080 for the Diamond one."""
    _check_surface(surface)
    levels, score, _ = _score_table(surface)
    out = np.interp(ndtri(np.asarray(fraction, dtype=float)), score, levels)
    return out if np.ndim(fraction) else float(out)


def lattice_axes(cell_size: float, angle: float = 90.0) -> np.ndarray:
    """The axes (columns) of a cell of three edges ``cell_size`` at equal angles ``angle``
    (degrees, between 0 and 120), symmetric about the direction (1, 1, 1)."""
    c = math.cos(math.radians(angle))
    # the symmetric square root of the Gram matrix (1 - c) I + c J: a cube stretched along
    # its diagonal
    along, across = math.sqrt(max(1.0 + 2.0 * c, 0.0)), math.sqrt(1.0 - c)
    return cell_size * (across * np.eye(3) + (along - across) / 3.0 * np.ones((3, 3)))


def nodal_correlation(
    surface: str, r, cell_size: float, disorder: float, correlation: float, angle: float = 90.0
) -> np.ndarray:
    """The correlation of the nodal function between points ``r`` apart (rows, in the frame of
    the cell of :func:`lattice_axes`), of a lattice displaced by a Gaussian field: the sum of
    its harmonics, each multiplied by ``exp(-(G s)^2 (1 - exp(-r^2 / 2 l^2)))``."""
    _check_surface(surface)
    r = np.atleast_2d(np.asarray(r, dtype=float))
    waves = 2.0 * math.pi * _HARMONICS[surface] @ np.linalg.inv(lattice_axes(cell_size, angle))
    spread = (disorder * cell_size) ** 2 * (waves**2).sum(axis=1)
    lost = -np.expm1(-0.5 * (r**2).sum(axis=1) / (correlation * cell_size) ** 2)
    return (np.cos(r @ waves.T) * np.exp(-np.outer(lost, spread))).mean(axis=1)


def long_range_order(
    surface: str, disorder: float, cell_size: float = 1.0, angle: float = 90.0
) -> float:
    """The share of the variance of the nodal function left in the Bragg peaks of its
    displaced lattice: the mean of ``exp(-(G s)^2)`` over its harmonics (1 for a crystal;
    ``exp(-4 pi^2 disorder^2)`` for the cubic Primitive, ``exp(-12 pi^2 disorder^2)`` for the
    Diamond network)."""
    _check_surface(surface)
    waves = 2.0 * math.pi * _HARMONICS[surface] @ np.linalg.inv(lattice_axes(cell_size, angle))
    return float(np.exp(-((disorder * cell_size) ** 2) * (waves**2).sum(axis=1)).mean())


@njit(cache=True, inline="always")
def _nodal(code, u, v, w):
    """A nodal function and its derivatives."""
    su, cu = math.sin(u), math.cos(u)
    sv, cv = math.sin(v), math.cos(v)
    sw, cw = math.sin(w), math.cos(w)
    if code == 0:
        return cu + cv + cw, -su, -sv, -sw
    ss, cc, sc, cs = sv * sw, cv * cw, sv * cw, cv * sw
    return (su * (ss + cc) + cu * (sc + cs), cu * (ss + cc) - su * (sc + cs),
            su * (cs - sc) + cu * (cc - ss), su * (sc - cs) + cu * (cc - ss))  # fmt: skip


@njit(cache=True, inline="always")
def _displaced(code, b, offset, x, y, z, d, j, grad, out):
    """``F`` at ``x + d`` and, in ``out``, its gradient (``j[a, c]``: ``d d_a / d x_c``)."""
    px, py, pz = x + d[0], y + d[1], z + d[2]
    f, fu, fv, fw = _nodal(
        code,
        b[0, 0] * px + b[0, 1] * py + b[0, 2] * pz + offset[0],
        b[1, 0] * px + b[1, 1] * py + b[1, 2] * pz + offset[1],
        b[2, 0] * px + b[2, 1] * py + b[2, 2] * pz + offset[2],
    )
    if grad:
        g0 = fu * b[0, 0] + fv * b[1, 0] + fw * b[2, 0]
        g1 = fu * b[0, 1] + fv * b[1, 1] + fw * b[2, 1]
        g2 = fu * b[0, 2] + fv * b[1, 2] + fw * b[2, 2]
        out[0] = g0 + g0 * j[0, 0] + g1 * j[1, 0] + g2 * j[2, 0]
        out[1] = g1 + g0 * j[0, 1] + g1 * j[1, 1] + g2 * j[2, 1]
        out[2] = g2 + g0 * j[0, 2] + g1 * j[1, 2] + g2 * j[2, 2]
    return f


@njit(parallel=True, cache=True)
def _at_points(code, b, offset, k, e, phase, pts, grad, f, df):
    """A displaced nodal function (and its gradient) at points."""
    for p in prange(pts.shape[0]):
        x, y, z = pts[p, 0], pts[p, 1], pts[p, 2]
        d = np.zeros(3)
        j = np.zeros((3, 3))
        out = np.zeros(3)
        for m in range(k.shape[0]):
            a = k[m, 0] * x + k[m, 1] * y + k[m, 2] * z + phase[m]
            c = math.cos(a)
            s = math.sin(a) if grad else 0.0
            for i in range(3):
                d[i] += e[m, i] * c
                if grad:
                    for q in range(3):
                        j[i, q] -= e[m, i] * k[m, q] * s
        f[p] = _displaced(code, b, offset, x, y, z, d, j, grad, out)
        if grad:
            for i in range(3):
                df[p, i] = out[i]


@njit(cache=True, fastmath=True)
def _displacement(re, im, cz, sz, ex, ey, ez, d):
    """The displacement at a voxel: the waves of a column of voxels times those of ``z``."""
    d0 = d1 = d2 = 0.0
    for m in range(re.shape[0]):
        c = re[m] * cz[m] - im[m] * sz[m]
        d0 += ex[m] * c
        d1 += ey[m] * c
        d2 += ez[m] * c
    d[0], d[1], d[2] = d0, d1, d2


@njit(cache=True, fastmath=True)
def _slopes(re, im, cz, sz, k, e, j):
    """The gradient of the displacement at a voxel."""
    for i in range(3):
        for q in range(3):
            total = 0.0
            ei, kq = e[i], k[q]
            for m in range(re.shape[0]):
                total += ei[m] * kq[m] * (re[m] * sz[m] + im[m] * cz[m])
            j[i, q] = -total


@njit(parallel=True, cache=True)
def _on_grid(code, b, offset, k, e, phase, xs, ys, zs, grad, f, df):
    """A displaced nodal function (and its gradient, components first) at the points of a
    grid: each wave the product of its factors along the three axes."""
    n_waves = k.shape[0]
    kt, et = k.T.copy(), e.T.copy()
    cz = np.empty((zs.size, n_waves))
    sz = np.empty((zs.size, n_waves))
    for q in range(zs.size):
        for m in range(n_waves):
            cz[q, m] = math.cos(k[m, 2] * zs[q])
            sz[q, m] = math.sin(k[m, 2] * zs[q])
    for i in prange(xs.size):
        re, im = np.empty(n_waves), np.empty(n_waves)
        d, out = np.zeros(3), np.zeros(3)
        j = np.zeros((3, 3))
        for p in range(ys.size):
            for m in range(n_waves):
                a = k[m, 0] * xs[i] + k[m, 1] * ys[p] + phase[m]
                re[m], im[m] = math.cos(a), math.sin(a)
            for q in range(zs.size):
                if n_waves:
                    _displacement(re, im, cz[q], sz[q], et[0], et[1], et[2], d)
                    if grad:
                        _slopes(re, im, cz[q], sz[q], kt, et, j)
                f[i, p, q] = _displaced(
                    code, b, offset, xs[i], ys[p], zs[q], d, j, grad, out)  # fmt: skip
                if grad:
                    df[0, i, p, q], df[1, i, p, q], df[2, i, p, q] = out[0], out[1], out[2]


# -- lattices ----------------------------------------------------------------------------------


@dataclass
class Lattice:
    """The displaced lattice of a layer, about the lower corner of the box.

    ``surface``: its nodal function; ``reciprocal``: its reciprocal vectors (rows, cycles per
    unit of length); ``offset``: the phases of its axes; ``waves``, ``amplitudes`` and
    ``phases``: the displacement ``sum_m amplitudes_m cos(waves_m . x + phases_m)``."""

    surface: str
    reciprocal: np.ndarray
    offset: np.ndarray
    waves: np.ndarray
    amplitudes: np.ndarray
    phases: np.ndarray

    def __post_init__(self) -> None:
        _check_surface(self.surface)
        for name, shape in (("reciprocal", (3, 3)), ("offset", (3,)), ("waves", (-1, 3)),
                            ("amplitudes", (-1, 3)), ("phases", (-1,))):  # fmt: skip
            value = np.asarray(getattr(self, name), dtype=float).reshape(shape)
            setattr(self, name, np.ascontiguousarray(value))

    def _arguments(self) -> tuple:
        return (SURFACES[self.surface], 2.0 * math.pi * self.reciprocal, self.offset,
                self.waves, self.amplitudes, self.phases)  # fmt: skip

    def at_points(self, points, gradient: bool = False):
        """The nodal function at points (rows, from the lower corner), and its gradient."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        f = np.empty(len(pts))
        df = np.empty((len(pts), 3) if gradient else (1, 3))
        _at_points(*self._arguments(), pts, gradient, f, df)
        return f, (df.T if gradient else None)

    def on_grid(self, xs, ys, zs, gradient: bool = False):
        """The nodal function at the points of a grid of coordinates (from the lower corner),
        and its gradient (components first)."""
        shape = (len(xs), len(ys), len(zs))
        f = np.empty(shape)
        df = np.empty((3, *shape) if gradient else (3, 1, 1, 1))
        coordinates = (np.ascontiguousarray(c, dtype=float) for c in (xs, ys, zs))
        _on_grid(*self._arguments(), *coordinates, gradient, f, df)
        return f, (df if gradient else None)

    def displacement(self, points) -> np.ndarray:
        """The displacement at points (rows, from the lower corner)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return np.cos(pts @ self.waves.T + self.phases) @ self.amplitudes

    def to_dict(self) -> dict:
        return {
            "surface": self.surface,
            "reciprocal": self.reciprocal.tolist(),
            "offset": self.offset.tolist(),
            "waves": self.waves.tolist(),
            "amplitudes": self.amplitudes.tolist(),
            "phases": self.phases.tolist(),
        }


def orientation_of(axes, planes, axis: int, tilt: float, azimuth: float, twist: float):
    """The rotation that puts the normal of the lattice planes ``planes`` of a cell of axes
    ``axes`` (columns) at ``tilt`` degrees from the axis ``axis`` of the box, towards the
    ``azimuth`` (degrees, from the axis after it in x, y, z, x...), the cell turned by
    ``twist`` degrees about that normal."""
    normal = np.linalg.inv(axes).T @ np.asarray(planes, dtype=float)
    normal /= np.linalg.norm(normal)
    side = np.eye(3)[int(np.argmin(np.abs(normal).round(9)))]
    side = side - (side @ normal) * normal
    side /= np.linalg.norm(side)
    own = np.stack([side, np.cross(normal, side), normal], axis=1)
    t, a, w = (math.radians(v) for v in (tilt, azimuth, twist))
    frame = np.eye(3)[:, [(axis + 1) % 3, (axis + 2) % 3, axis]]
    down = np.array([math.cos(t) * math.cos(a), math.cos(t) * math.sin(a), -math.sin(t)])
    up = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
    target = frame @ np.stack([down, np.cross(up, down), up], axis=1)
    turn = np.array([[math.cos(w), -math.sin(w), 0.0], [math.sin(w), math.cos(w), 0.0],
                     [0.0, 0.0, 1.0]])  # fmt: skip
    return target @ turn @ own.T


def _displacement_waves(rng, n: int, rms: float, length: float, domain: Domain):
    """Waves, amplitudes and phases of a Gaussian displacement field of root mean square
    ``rms`` per component and of correlation ``exp(-r^2 / 2 length^2)`` (summed over the
    images of a periodic box)."""
    if rms == 0.0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    if domain.periodic:  # the Gaussian spectrum on the modes of the box, axis by axis
        waves = np.empty((n, 3))
        for a, edge in enumerate(domain.lengths):
            step = 2.0 * math.pi / edge
            modes = np.arange(
                -math.ceil(7.0 / (length * step)), math.ceil(7.0 / (length * step)) + 1
            )
            weight = np.exp(-0.5 * (modes * step * length) ** 2)
            waves[:, a] = step * rng.choice(modes, n, p=weight / weight.sum())
    else:
        waves = rng.standard_normal((n, 3)) / length
    direction = rng.standard_normal((n, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    # unit vectors: E[d d^T] = rms^2 I
    return waves, rms * math.sqrt(6.0 / n) * direction, rng.uniform(0.0, 2.0 * math.pi, n)


# -- the realizations --------------------------------------------------------------------------


def _step(x):
    """The root of the smooth step ``x^2 (3 - 2 x)`` from 0 to 1, and its derivative."""
    x = np.clip(x, 0.0, 1.0)
    root = np.sqrt(3.0 - 2.0 * x)
    return x * root, np.where((x > 0.0) & (x < 1.0), 3.0 * (1.0 - x) / root, 0.0)


@register_kind
class StereomStructure(Microstructure):
    """Layers of displaced nodal networks merging into each other (see the module).

    ``lattices``: one :class:`Lattice` per layer, from the lower face up; ``faces``: the
    heights of the ``n + 1`` faces of the layers above the lower face of the box; ``fractions``:
    the solid fractions of each layer at its lower and upper faces."""

    kind = "stereom"

    #: The first-order distance is a distance near the surface; margin for its curvature
    lipschitz = 1.5

    def __init__(
        self, domain, lattices, faces, fractions, *, axis=2, transition=1.0, lattice_error=0.0,
        **kwargs,
    ):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.lattices = [v if isinstance(v, Lattice) else Lattice(**v) for v in lattices]
        self.faces = np.asarray(faces, dtype=float)
        self.fractions = np.asarray(fractions, dtype=float).reshape(-1, 2)
        self.axis = int(axis)
        self.transition = float(transition)
        self.lattice_error = float(lattice_error)

    # -- the layers ----------------------------------------------------------------------------

    def _shares(self, s):
        """For each layer, ``sqrt(p)`` at heights ``s``, its slope, the solid fraction of the
        layer there and its slope."""
        s = np.asarray(s, dtype=float)
        length = self.domain.lengths[self.axis]
        n = len(self.lattices)
        for i, (lo, hi) in enumerate(zip(self.faces[:-1], self.faces[1:], strict=True)):
            x = s
            closed = self.domain.periodic and n > 1
            if self.domain.periodic:  # the image of the height nearest to the layer
                middle = 0.5 * (lo + hi)
                x = middle + np.mod(s - middle + 0.5 * length, length) - 0.5 * length
            root, slope = np.ones(s.shape), np.zeros(s.shape)
            if i > 0 or closed:
                root, slope = _step((x - lo) / self.transition + 0.5)
                slope = slope / self.transition
            if i < n - 1 or closed:
                above, falls = _step(0.5 - (x - hi) / self.transition)
                root, slope = root * above, slope * above - root * falls / self.transition
            f0, f1 = self.fractions[i]
            grade = (f1 - f0) / (hi - lo)
            inside = (x > lo) & (x < hi)
            yield root, slope, f0 + grade * (np.clip(x, lo, hi) - lo), np.where(inside, grade, 0.0)

    def fraction_at(self, height):
        """The expected solid fraction at heights above the lower face of the box."""
        return sum(root**2 * phi for root, _, phi, _ in self._shares(height))

    def layer_at(self, points) -> np.ndarray:
        """The rank (from 0) of the layer that dominates at points (rows)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        s = pts[:, self.axis] - self.domain.lower[self.axis]
        return np.argmax([root for root, *_ in self._shares(s)], axis=0)

    # -- the function of the solid -------------------------------------------------------------

    def _function(self, s, evaluate, shape, spread, gradient: bool):
        """``z - Phi^-1(phi)`` and its gradient (components first), for points at heights
        ``s``: ``evaluate(lattice, keep)`` gives the nodal function at those of heights
        ``s[keep]``, ``spread`` shapes an array of heights to that of the points."""
        f = np.zeros(shape)
        df = np.zeros((3, *shape)) if gradient else None
        fraction = np.zeros(s.shape)
        change = np.zeros(s.shape)
        for lattice, (root, slope, phi, grade) in zip(self.lattices, self._shares(s), strict=True):
            fraction += root**2 * phi
            change += 2.0 * root * slope * phi + root**2 * grade
            keep = root > 0.0
            if not keep.any():
                continue
            where = spread(keep)
            value, dvalue = evaluate(lattice, keep)
            levels, score, slopes = _score_table(lattice.surface)
            z = np.interp(value, levels, score)
            f[where] += spread(root[keep], True) * z
            if gradient:
                rate = spread(root[keep], True) * np.interp(value, levels, slopes)
                for a in range(3):
                    df[a][where] += rate * dvalue[a]
                df[self.axis][where] += spread(slope[keep], True) * z
        level = ndtri(fraction)
        f -= spread(level, True)
        if gradient:
            density = np.exp(-0.5 * level**2) / math.sqrt(2.0 * math.pi)
            df[self.axis] -= spread(change / density, True)
        return f, df

    def _at(self, points, gradient: bool = False):
        x = np.asarray(points, dtype=float).reshape(-1, 3) - self.domain.lower

        def spread(values, _=False):
            return values if _ else (values,)

        def evaluate(lattice, keep):
            return lattice.at_points(x[keep], gradient)

        return self._function(x[:, self.axis], evaluate, (len(x),), spread, gradient)

    def _slabs(self, grid: Grid, gradient: bool):
        """The function on slabs of planes of a grid: ``(first, last, f, df)``."""
        centers = [grid.centers(a) - self.domain.lower[a] for a in range(3)]
        step = max(1, _CHUNK // (grid.shape[1] * grid.shape[2]))
        axis = self.axis

        def spread(values, _=False):
            if _:
                return values.reshape([-1 if a == axis else 1 for a in range(3)])
            return tuple(values if a == axis else slice(None) for a in range(3))

        for i in range(0, grid.shape[0], step):
            cut = [centers[0][i : i + step], centers[1], centers[2]]

            def evaluate(lattice, keep, cut=cut):
                kept = [c[keep] if a == axis else c for a, c in enumerate(cut)]
                return lattice.on_grid(*kept, gradient)

            shape = tuple(len(c) for c in cut)
            f, df = self._function(cut[axis], evaluate, shape, spread, gradient)
            yield i, i + shape[0], f, df

    @staticmethod
    def _distance(f, df):
        slope = np.sqrt((df**2).sum(axis=0))
        return f / np.maximum(slope, 1e-9 * max(float(slope.max(initial=0.0)), 1e-300))

    # -- the interface of the structures -------------------------------------------------------

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = np.empty(fine.shape, dtype=bool)
        for i, j, f, _ in self._slabs(fine, False):
            inside[i:j] = f <= 0.0
        if ss == 1:
            data = inside.astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """First-order distance ``f / |grad f|`` of the function of the solid (negative in
        the calcite)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = np.empty(grid.shape, dtype=np.float32)
        for i, j, f, df in self._slabs(grid, True):
            data[i:j] = self._distance(f, df)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def contains(self, points) -> np.ndarray:
        return self._at(points)[0] <= 0.0

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The first-order distance of :meth:`level_set` at the points."""
        return self._distance(*self._at(points, True))

    def summary(self) -> dict:
        return {
            "layers": len(self.lattices),
            "faces": self.faces.tolist(),
            "waves": [len(v.waves) for v in self.lattices],
            "lattice_error": self.lattice_error,
        }

    def _geometry(self) -> dict:
        return {
            "lattices": [v.to_dict() for v in self.lattices],
            "faces": self.faces.tolist(),
            "fractions": self.fractions.tolist(),
            "axis": self.axis,
            "transition": self.transition,
            "lattice_error": self.lattice_error,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["lattices"],
            geometry["faces"],
            geometry["fractions"],
            axis=geometry["axis"],
            transition=geometry["transition"],
            lattice_error=geometry["lattice_error"],
            **kwargs,
        )


# -- the model ---------------------------------------------------------------------------------


def _numbers(value, where: str, size: int) -> tuple:
    try:
        out = tuple(float(v) for v in (value if np.ndim(value) else [value] * size))
    except (TypeError, ValueError):
        out = ()
    if len(out) != size or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{where}: {size} number{'s' * (size > 1)}, got {value!r}")
    return out


def _layer(value, rank: int) -> dict:
    """A layer of the model, its parameters completed by those of its type."""
    where = f"layers[{rank}]"
    given = {"type": value} if isinstance(value, str) else value
    if not isinstance(given, dict) or given.get("type") not in STEREOMS:
        raise ValueError(
            f"{where}: a type of stereom ({', '.join(STEREOMS)}) or a mapping with one, "
            f"got {value!r}"
        )
    defaults = STEREOMS[given["type"]]
    unknown = sorted(set(given) - {"type", "thickness", *defaults} | set(given) & {"surface"})
    if unknown:
        valid = ", ".join(k for k in ("type", "thickness", *defaults) if k != "surface")
        raise ValueError(f"{where}: unknown keys {unknown}; valid keys: {valid}")
    out = {"thickness": None, **defaults, **given}
    for key in ("cell_size", "disorder", "correlation", "angle", "azimuth"):
        (out[key],) = _numbers(out[key], f"{where}.{key}", 1)
    for key in ("thickness", "tilt", "twist"):
        if out[key] is not None:
            (out[key],) = _numbers(out[key], f"{where}.{key}", 1)
    for key in ("thickness", "cell_size", "correlation"):
        if out[key] is not None:
            check_positive(out[key], f"{where}.{key}")
    check_positive(out["disorder"], f"{where}.disorder", allow_zero=True)
    out["volume_fraction"] = _numbers(out["volume_fraction"], f"{where}.volume_fraction", 2)
    if not all(0.01 <= v <= 0.99 for v in out["volume_fraction"]):
        raise ValueError(f"{where}.volume_fraction: one or two fractions between 0.01 and 0.99")
    if not 0.0 < out["angle"] < 120.0:
        raise ValueError(f"{where}.angle: an angle between 0 and 120 degrees")
    out["planes"] = _numbers(out["planes"], f"{where}.planes", 3)
    if np.ndim(given.get("planes", (1, 0, 0))) == 0 or not any(out["planes"]):
        raise ValueError(f"{where}.planes: three indices of lattice planes, not all zero")
    return out


@register
@dataclass(frozen=True)
class Stereom(Model):
    """Stereom, the porous calcite skeleton of echinoderms (Jessop et al. 2024): layers of
    Primitive, Diamond and disordered networks of calcite in one connected solid."""

    name: ClassVar[str] = "stereom"
    phases: ClassVar[dict[int, str]] = {0: "pores", 1: "calcite"}

    layers: tuple = param(
        ("disordered", "diamond", "primitive"),
        doc="The layers from the lower face up (the inside of the animal first): 'primitive', "
        "'diamond' or 'disordered' (the stereoms of a sea urchin, in micrometres), or mappings "
        "of a 'type' and of what differs from it: thickness (in a box that is not periodic, "
        "the last layer goes on to the upper face), cell_size, volume_fraction (one, or two "
        "from its lower to its upper face), angle between the axes of the cell, "
        "disorder (rms displacement of the network) and correlation (its length), in cells, "
        "planes, tilt, azimuth and twist (null: random) of the lattice",
        kind="json",
    )
    axis: int = param(
        2, doc="Axis across the layers, the normal of the plate (0, 1, 2)", kind="int"
    )
    transition: float = param(
        25.0, doc="Width over which two layers merge into each other", unit="length")  # fmt: skip
    n_waves: int = param(
        128, doc="Waves of the displacement field of each layer", kind="int")  # fmt: skip

    def _validate(self) -> None:
        if isinstance(self.layers, (str, dict)):
            object.__setattr__(self, "layers", (self.layers,))
        if not isinstance(self.layers, tuple) or not self.layers:
            raise ValueError("layers: a list of at least one layer")
        self.layer_values()
        if self.axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        check_positive(self.transition, "transition")
        if self.n_waves < 16:
            raise ValueError("n_waves: at least 16 waves (the displacements are then Gaussian)")

    def layer_values(self) -> list[dict]:
        """The layers with all their parameters, those left out taken from their types."""
        return [_layer(v, i) for i, v in enumerate(self.layers)]

    def layer_faces(self, domain: Domain) -> np.ndarray:
        """The heights of the faces of the layers above the lower face of the box: the layers
        without a thickness share what the others leave, the last one goes on to the upper
        face of the box."""
        length = float(domain.lengths[self.axis])
        given = [v["thickness"] for v in self.layer_values()]
        free = given.count(None)
        total = sum(v for v in given if v is not None)
        if free and not total < length:
            raise ValueError(
                f"layers: the thicknesses given add up to {total:g}, no less than the {length:g} "
                "of the box along the axis: nothing is left for the others"
            )
        if domain.periodic and not free and abs(total - length) > 1e-6 * length:
            raise ValueError(
                f"layers: in a periodic box the thicknesses add up to its {length:g} along the "
                f"axis, got {total:g}"
            )
        faces = np.cumsum([0.0] + [(length - total) / free if v is None else v for v in given])
        if not domain.periodic and faces[-2] >= length:
            raise ValueError(
                f"layers: the last layer starts at {faces[-2]:g}, beyond the {length:g} of the box"
            )
        faces[-1] = length
        if len(given) > 1 and np.diff(faces).min() < self.transition:
            raise ValueError(
                f"transition: at most the thickness of the thinnest layer "
                f"({np.diff(faces).min():g}), got {self.transition:g}"
            )
        return faces

    def generate(self, domain: Domain, seed: SeedLike = None) -> StereomStructure:
        faces = self.layer_faces(domain)
        rng, seed_info = make_rng(seed)
        lattices, error = [], 0.0
        for rank, (values, child) in enumerate(
            zip(self.layer_values(), rng.spawn(len(self.layers)), strict=True)
        ):
            cell = values["cell_size"]
            axes = lattice_axes(cell, values["angle"])
            whole = Rotation.from_quat(child.standard_normal(4)).as_matrix()
            twist = child.uniform(0.0, 360.0)
            if values["tilt"] is None:
                turn = whole
            else:
                twist = twist if values["twist"] is None else values["twist"]
                angles = values["tilt"], values["azimuth"], twist
                turn = orientation_of(axes, values["planes"], self.axis, *angles)
            reciprocal = np.linalg.inv(turn @ axes)
            if domain.periodic:
                whole_cycles = np.rint(reciprocal * domain.lengths)
                if abs(np.linalg.det(whole_cycles)) < 0.5:
                    raise ValueError(
                        f"layers[{rank}]: the periodic box is too small for a lattice of cells "
                        f"of {cell:g}: widen it, or align the lattice with it (tilt and twist)"
                    )
                strained = whole_cycles / domain.lengths
                stretch = np.linalg.svd(reciprocal @ np.linalg.inv(strained), compute_uv=False)
                error = max(error, float(np.abs(stretch - 1.0).max()))
                reciprocal = strained
            rms, length = values["disorder"] * cell, values["correlation"] * cell
            waves = _displacement_waves(child, self.n_waves, rms, length, domain)
            offset = child.uniform(0.0, 2.0 * math.pi, 3)
            lattices.append(Lattice(values["surface"], reciprocal, offset, *waves))
        return StereomStructure(
            domain,
            lattices,
            faces,
            [v["volume_fraction"] for v in self.layer_values()],
            axis=self.axis,
            transition=self.transition,
            lattice_error=error,
            model=self,
            seed=seed_info,
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The expected solid fraction of the box (without a box: of the stack of the given
        thicknesses, or of equal ones), and for a single layer the share of its order that is
        of long range (:func:`long_range_order`)."""
        values = self.layer_values()
        out = {}
        if domain is not None:
            faces = self.layer_faces(domain)
            blank = StereomStructure(
                domain, [Lattice("primitive", np.eye(3), np.zeros(3), [], [], [])] * len(values),
                faces, [v["volume_fraction"] for v in values], axis=self.axis,
                transition=self.transition)  # fmt: skip
            # polynomials between the ends of the transitions and of the layers
            half = 0.5 * self.transition
            knots = np.concatenate([faces, faces - half, faces + half])
            knots = np.unique(np.clip(knots, 0.0, faces[-1]))
            nodes, weights = np.polynomial.legendre.leggauss(4)
            middle, radius = 0.5 * (knots[1:] + knots[:-1]), 0.5 * np.diff(knots)
            at = blank.fraction_at(middle[:, None] + radius[:, None] * nodes)
            out["volume_fraction"] = float((radius[:, None] * weights * at).sum() / faces[-1])
        else:
            thickness = [v["thickness"] for v in values]
            known = [t is not None for t in thickness]
            if all(known) or not any(known):
                share = np.array([1.0 if t is None else t for t in thickness])
                mean = np.array([np.mean(v["volume_fraction"]) for v in values])
                out["volume_fraction"] = float(share @ mean / share.sum())
        if len(values) == 1:
            v = values[0]
            out["long_range_order"] = long_range_order(
                v["surface"], v["disorder"], v["cell_size"], v["angle"])  # fmt: skip
        return out
