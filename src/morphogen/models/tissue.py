"""Bone tissue grown into the pores of a scaffold, at a rate set by the curvature of its surface.

Pre-osteoblasts cultured in the channels of a scaffold lay down tissue first in the concave
corners of the pores, not on their flat or convex parts, and the surface of the tissue
rounds off as it grows (Rumpler et al. 2008; Bidan et al. 2013); on a convex surface only a
monolayer of cells forms (Bidan et al. 2012). The surface of the tissue, the boundary of the
medium that still fills the pore, moves into the medium at the normal speed (Rumpler et al.
2008; Bidan et al. 2012, 2013, Eq. 1)::

    v = lambda kappa+,      kappa+ = max(kappa, 0),

``kappa`` the curvature of the boundary of the medium, positive where the pore is locally
convex (the surface of the tissue concave). Cells that pull as tensile chords of length ``l``
across a curved surface give this law, with ``lambda = alpha l^2 / 8`` for ``alpha`` layers
of chords a day (the chord model of Bidan et al. 2012, Eq. 3 to 6). In the plane, for pores
that are prismatic channels as in the experiments, ``kappa`` is the curvature of the
section; in space, the sum ``kappa_1 + kappa_2`` of the principal curvatures, so that a
channel grows as in the plane.

Closed forms (Bidan et al. 2012, Eq. 6 to 8; Bidan et al. 2013, Eq. 2):

* a circular pore of radius ``R0`` stays circular: ``R^2 = R0^2 - 2 lambda t``, filled at
  ``t = R0^2 / (2 lambda)``; a spherical one, ``R^2 = R0^2 - 4 lambda t``;
* any convex pore loses area at the rate ``2 pi lambda``, whatever its shape and size, since
  the curvature of a closed convex curve integrates to ``2 pi`` (Fenchel's theorem, as used
  by Bidan et al. 2013): its tissue covers ``2 pi lambda t`` until it closes;
* a pore that is not convex grows faster at first, at ``2 pi lambda kappa+*`` with
  ``kappa+* = (1 / 2 pi) ∮ kappa+ ds`` (2 for crosses, whose convex corners only grow), then
  at ``2 pi lambda`` once its surface has become convex.

Measured on MC3T3-E1 pre-osteoblasts in hydroxyapatite channels: 0.020 mm^2/day in squares
and 0.036 mm^2/day in crosses of 6.28 mm perimeter between days 4 and 14 (Bidan et al.
2013), 0.0284 mm^2/day in circles of 1 mm between days 7 and 14 (Bidan et al. 2012), that
is ``lambda`` = 0.0032 and 0.0045 mm^2/day, after a lag of about 4 days while the cells
settle; the growth slows down after about 18 days, which the law does not describe. A
thermodynamically consistent growth law of the tissue in a circular pore, with its
stresses, is derived by Dunlop et al. (2010).

The law is solved by a level-set method (Osher and Sethian 1988): ``phi``, the signed
distance to the boundary of the medium (negative in it), evolves by
``phi_t = lambda max(kappa, 0) |grad phi|`` with ``kappa = div(grad phi / |grad phi|)`` by
central differences, in explicit steps below the parabolic limit ``h^2 / (2 d lambda)``
(``d``: the dimension, ``h``: the cells). The speed is never negative: the scaffold never
moves and the tissue never recedes. The time at which the surface passes each cell is kept:
the age of the tissue, which grades its properties, the tissue near the surface being the
youngest, its cells and fibres aligned with the surface (Bidan et al. 2012; Kollmannsberger
et al. 2018).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numba
import numpy as np
from scipy import ndimage

from morphogen._jit import njit, prange
from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.automata import MAX_MARGIN
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.lattice_field import LatticeField, _decode, _encode, _trilinear
from morphogen.models.nested import _child_seeds
from morphogen.models.planar import plane_axes
from morphogen.seeding import SeedLike, make_rng

MEDIUM, SCAFFOLD, TISSUE = 0, 1, 2

#: Pores of the built-in arrays: prismatic channels (their sections), and spherical cavities.
PRISMATIC = ("circle", "square", "triangle", "hexagon", "cross")
PORES = (*PRISMATIC, "sphere")

#: Times at which the kinetics of a realization are recorded (and the start).
SAMPLES = 40

#: Fewest cells across a pore (or the arm of a cross).
MIN_CELLS = 4

#: The shift of the pores from the centres of the periods of an array, in cells along each
#: axis: their walls then do not pass through the centres of the cells.
_SHIFT = (math.sqrt(2.0) - 1.0) / 2.0

#: Fewest cells of a plane and of a spatial lattice computed in parallel: below, one thread
#: does a step faster than the start of the others.
_PARALLEL_CELLS = {2: 50_000, 3: 15_000}

# -- the pores of the arrays ----------------------------------------------------------------


def pore_polygon(pore: str, size: float, arm: float = 1.0 / 3.0) -> np.ndarray | None:
    """The vertices of the section of a polygonal pore centred at the origin, in the axes
    ``(u, v)`` of its plane (counterclockwise; None for circles): squares of side ``size``,
    equilateral triangles of side ``size`` with a vertex along ``v``, hexagons ``size`` wide
    across their flats (normal to ``v``), crosses ``size`` wide from tip to tip with arms
    ``arm * size`` wide."""
    if pore == "square":
        a = 0.5 * size
        return np.array([[a, -a], [a, a], [-a, a], [-a, -a]])
    if pore in ("triangle", "hexagon"):
        start, count = (90.0, 3) if pore == "triangle" else (0.0, 6)
        angles = np.radians(start + np.arange(count) * 360.0 / count)
        r = size / math.sqrt(3.0)
        return np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    if pore == "cross":
        w, b = 0.5 * size, 0.5 * arm * size
        return np.array(
            [[b, -w], [b, -b], [w, -b], [w, b], [b, b], [b, w],
             [-b, w], [-b, b], [-w, b], [-w, -b], [-b, -b], [-b, -w]]
        )  # fmt: skip
    return None


def pore_extent(pore: str, size: float) -> tuple[float, ...]:
    """The extent of a pore along the axes of its array (the plane, or space for spheres)."""
    if pore == "triangle":
        return (size, size * math.sqrt(3.0) / 2.0)
    if pore == "hexagon":
        return (2.0 * size / math.sqrt(3.0), size)
    return (size, size, size) if pore == "sphere" else (size, size)


def pore_measures(pore: str, size: float, arm: float = 1.0 / 3.0) -> dict[str, float]:
    """Area, perimeter and non-convexity ``kappa+* = (1 / 2 pi) ∮ kappa+ ds`` of the section
    of a prismatic pore (Bidan et al. 2013), or volume and surface of a spherical one."""
    if pore == "sphere":
        r = 0.5 * size
        return {"volume": 4.0 / 3.0 * math.pi * r**3, "surface": 4.0 * math.pi * r * r}
    if pore == "circle":
        area, perimeter = math.pi * size * size / 4.0, math.pi * size
    elif pore == "cross":
        area, perimeter = size * size * (1.0 - (1.0 - arm) ** 2), 4.0 * size
    else:
        v = pore_polygon(pore, size)
        e = np.roll(v, -1, axis=0) - v
        area = 0.5 * float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))
        perimeter = float(np.sum(np.hypot(e[:, 0], e[:, 1])))
    # convex pores: kappa+ = kappa, of integral 2 pi; crosses: eight right-angled corners
    return {"area": area, "perimeter": perimeter, "non_convexity": 2.0 if pore == "cross" else 1.0}


def _polygon_distance(points: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Signed distance from points of the plane (rows) to a simple polygon, negative
    inside (the even-odd rule)."""
    a = vertices
    b = np.roll(vertices, -1, axis=0)
    e = b - a
    w = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nmk,mk->nm", w, e) / np.einsum("mk,mk->m", e, e), 0.0, 1.0)
    d = np.linalg.norm(w - t[..., None] * e[None], axis=2).min(axis=1)
    y = points[:, 1:2]
    ay, by = a[None, :, 1], b[None, :, 1]
    crosses = (ay > y) != (by > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cut = a[None, :, 0] + (y - ay) * (b[None, :, 0] - a[None, :, 0]) / (by - ay)
    inside = np.count_nonzero(crosses & (points[:, 0:1] < x_cut), axis=1) % 2 == 1
    return np.where(inside, -d, d)


def pore_distance(points: np.ndarray, pore: str, size: float, arm: float = 1.0 / 3.0):
    """Signed distance from points (rows of two coordinates in the plane of the section, three
    for spheres) to the boundary of a pore centred at the origin, negative in the pore."""
    points = np.asarray(points, dtype=float)
    if pore in ("circle", "sphere"):
        return np.linalg.norm(points, axis=1) - 0.5 * size
    return _polygon_distance(points, pore_polygon(pore, size, arm))


def _array_distance(points, pore: str, size: float, arm: float, period) -> np.ndarray:
    """Signed distance to the boundaries of the pores of an array of ``period`` (the pore
    of a period and its neighbours; negative in the pores): the minimum of their signed
    distances, the pores being apart."""
    period = np.asarray(period, dtype=float)
    out = np.full(len(points), np.inf)
    for shift in np.ndindex(*(3,) * len(period)):
        offset = (np.array(shift) - 1) * period
        out = np.minimum(out, pore_distance(points - offset, pore, size, arm))
    return out


# -- the level-set method -------------------------------------------------------------------


@njit(inline="always")
def _below(i, n, periodic):
    """The cell before ``i`` along an axis of ``n`` cells (periodic, or mirrored)."""
    if i > 0:
        return i - 1
    return n - 1 if periodic else 0


@njit(inline="always")
def _above(i, n, periodic):
    """The cell after ``i`` along an axis of ``n`` cells (periodic, or mirrored)."""
    if i < n - 1:
        return i + 1
    return 0 if periodic else n - 1


@njit(parallel=True, cache=True)
def _step_plane(phi, out, arrival, t, dt, rate, h, kmax, periodic):
    """One explicit step of ``phi_t = rate min(max(kappa, 0), kmax) |grad phi|`` on a plane
    lattice (central differences; periodic, or mirrored at the faces), recording in
    ``arrival`` the time at which ``phi`` changes sign at a cell (linear in the step)."""
    nx, ny = phi.shape
    cx, cy = 0.5 / h[0], 0.5 / h[1]
    cxx, cyy = 1.0 / (h[0] * h[0]), 1.0 / (h[1] * h[1])
    cxy = 0.25 / (h[0] * h[1])
    speed = dt * rate
    for i in prange(nx):
        im, ip = _below(i, nx, periodic), _above(i, nx, periodic)
        for j in range(ny):
            jm, jp = _below(j, ny, periodic), _above(j, ny, periodic)
            p = phi[i, j]
            px = (phi[ip, j] - phi[im, j]) * cx
            py = (phi[i, jp] - phi[i, jm]) * cy
            pxx = (phi[ip, j] - 2.0 * p + phi[im, j]) * cxx
            pyy = (phi[i, jp] - 2.0 * p + phi[i, jm]) * cyy
            pxy = (phi[ip, jp] - phi[ip, jm] - phi[im, jp] + phi[im, jm]) * cxy
            g2 = px * px + py * py
            new = p
            if g2 > 1e-24:
                g = math.sqrt(g2)
                k = (pxx * py * py - 2.0 * px * py * pxy + pyy * px * px) / (g2 * g)
                if k > 0.0:
                    new = p + speed * min(k, kmax) * g
            out[i, j] = new
            if p < 0.0 <= new:
                arrival[i, j] = t + dt * (-p) / (new - p)


@njit(parallel=True, cache=True)
def _step_space(phi, out, arrival, t, dt, rate, h, kmax, periodic):
    """As :func:`_step_plane` in space, ``kappa`` the sum of the principal curvatures."""
    nx, ny, nz = phi.shape
    cx, cy, cz = 0.5 / h[0], 0.5 / h[1], 0.5 / h[2]
    cxx, cyy, czz = 1.0 / (h[0] * h[0]), 1.0 / (h[1] * h[1]), 1.0 / (h[2] * h[2])
    cxy, cxz, cyz = 0.25 / (h[0] * h[1]), 0.25 / (h[0] * h[2]), 0.25 / (h[1] * h[2])
    speed = dt * rate
    for i in prange(nx):
        im, ip = _below(i, nx, periodic), _above(i, nx, periodic)
        for j in range(ny):
            jm, jp = _below(j, ny, periodic), _above(j, ny, periodic)
            for k in range(nz):
                km, kp = _below(k, nz, periodic), _above(k, nz, periodic)
                p = phi[i, j, k]
                px = (phi[ip, j, k] - phi[im, j, k]) * cx
                py = (phi[i, jp, k] - phi[i, jm, k]) * cy
                pz = (phi[i, j, kp] - phi[i, j, km]) * cz
                pxx = (phi[ip, j, k] - 2.0 * p + phi[im, j, k]) * cxx
                pyy = (phi[i, jp, k] - 2.0 * p + phi[i, jm, k]) * cyy
                pzz = (phi[i, j, kp] - 2.0 * p + phi[i, j, km]) * czz
                pxy = (phi[ip, jp, k] - phi[ip, jm, k] - phi[im, jp, k] + phi[im, jm, k]) * cxy
                pxz = (phi[ip, j, kp] - phi[ip, j, km] - phi[im, j, kp] + phi[im, j, km]) * cxz
                pyz = (phi[i, jp, kp] - phi[i, jp, km] - phi[i, jm, kp] + phi[i, jm, km]) * cyz
                g2 = px * px + py * py + pz * pz
                new = p
                if g2 > 1e-24:
                    g = math.sqrt(g2)
                    num = (
                        (pyy + pzz) * px * px
                        + (pxx + pzz) * py * py
                        + (pxx + pyy) * pz * pz
                        - 2.0 * (px * py * pxy + px * pz * pxz + py * pz * pyz)
                    )
                    kappa = num / (g2 * g)
                    if kappa > 0.0:
                        new = p + speed * min(kappa, kmax) * g
                out[i, j, k] = new
                if p < 0.0 <= new:
                    arrival[i, j, k] = t + dt * (-p) / (new - p)


def _gradient(f: np.ndarray, spacing, periodic: bool) -> list[np.ndarray]:
    """Central differences of a field along each of its axes (zero along an axis of one
    cell; one-sided at the faces of a field that is not periodic)."""
    out = []
    for a, h in enumerate(spacing):
        n = f.shape[a]
        if n < 2:
            out.append(np.zeros_like(f))
        elif periodic:
            out.append((np.roll(f, -1, axis=a) - np.roll(f, 1, axis=a)) / (2.0 * h))
        else:
            out.append(np.gradient(f, h, axis=a))
    return out


def medium_measure(phi: np.ndarray, spacing, periodic: bool = True) -> float:
    """Area (in the plane) or volume of the region ``phi < 0`` of a lattice field, to within
    a fraction of the cells: each cell counts ``clip(1/2 - phi / w, 0, 1)``, ``w = sum_a
    |d phi / d x_a| h_a`` the variation of ``phi`` across the cell along its normal."""
    phi = np.asarray(phi, dtype=float)
    grads = _gradient(phi, spacing, periodic)
    w = sum(np.abs(g) * h for g, h in zip(grads, spacing, strict=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(w > 0, np.clip(0.5 - phi / w, 0.0, 1.0), (phi < 0).astype(float))
    return float(frac.sum() * np.prod(spacing))


@njit(parallel=True, cache=True)
def _tangent_distances(shape, cells, band, nearest, foot, normal, h, half, periodic, out):
    """For each cell of a lattice of ``shape`` (its indices: the rows of ``cells``), the
    distance to the closest of the tangent segments (discs in space) of half-width ``half``
    of the boundary at the feet ``foot`` (in cells from their centres) of the cells of the
    ``band`` (flat) within two cells of its nearest one (``nearest``, unwrapped across
    periodic faces), of normals ``normal``."""
    nd = len(shape)
    count = 5**nd
    for c in prange(cells.shape[0]):
        best = np.inf
        position = np.empty(nd)
        for k in range(count):
            code = k
            flat = 0
            inside = True
            for a in range(nd):
                b = nearest[c, a] + code % 5 - 2
                code //= 5
                w = b
                if periodic:
                    w = b % shape[a]
                elif b < 0 or b >= shape[a]:
                    inside = False
                    break
                flat = flat * shape[a] + w
                position[a] = b
            if not inside or not band[flat]:
                continue
            dn = 0.0
            for a in range(nd):
                position[a] = (cells[c, a] - position[a] - foot[flat, a]) * h[a]
                dn += position[a] * normal[flat, a]
            lateral = 0.0
            for a in range(nd):
                t = position[a] - dn * normal[flat, a]
                lateral += t * t
            excess = max(math.sqrt(lateral) - half, 0.0)
            d = math.sqrt(dn * dn + excess * excess)
            if d < best:
                best = d
        out[c] = best


def signed_distance(f: np.ndarray, spacing, periodic: bool, reach: float | None = None):
    """The signed distance to the zero set of a lattice field (positive where ``f >= 0``),
    the zero set kept where ``f`` puts it: at the cells beside it, ``f / |grad f|`` (central
    differences); beyond, the distance to the closest of the segments (discs in space) half
    a cell wide tangent to it at the feet of the cells beside it near their nearest one (by
    the Euclidean distance transform), exact to ``kappa h^2 / 8`` for a boundary of curvature
    ``kappa``; within ``[-reach, reach]`` when given."""
    f = np.asarray(f, dtype=float)
    h = np.asarray(spacing, dtype=float)
    nd = f.ndim
    positive = f >= 0
    band = np.zeros(f.shape, dtype=bool)
    for a in range(nd):
        if f.shape[a] < 2:
            continue
        if periodic:
            band |= np.roll(positive, 1, axis=a) != positive
            band |= np.roll(positive, -1, axis=a) != positive
        else:
            change = np.diff(positive, axis=a)
            lo = [slice(None)] * nd
            hi = [slice(None)] * nd
            lo[a], hi[a] = slice(0, -1), slice(1, None)
            band[tuple(lo)] |= change
            band[tuple(hi)] |= change
    far = float(np.sqrt(np.sum((np.array(f.shape) * h) ** 2)))
    if not band.any():  # no boundary: all positive or all negative
        return np.where(positive, far, -far)
    grads = _gradient(f, h, periodic)
    norm = np.sqrt(sum(g * g for g in grads))
    safe = np.where(norm > 0, norm, 1.0)
    diagonal = float(np.sqrt(np.sum(h * h)))
    d_band = np.where(norm > 0, f / safe, np.sign(f) * 0.5 * h.min())
    d_band = np.clip(d_band, -diagonal, diagonal)
    normal = np.stack([np.where(norm > 0, g / safe, 0.0).ravel() for g in grads], axis=1)
    # the feet of the cells of the band on the zero set, in cells from their centres
    foot = np.stack([(-d_band.ravel() * normal[:, a]) / h[a] for a in range(nd)], axis=1)
    # a periodic field: its images within reach around it
    width = [n // 2 + 1 if reach is None else min(n // 2 + 1, math.ceil(reach / hh) + 3)
             for n, hh in zip(f.shape, h, strict=True)]  # fmt: skip
    pad = [(w, w) if periodic and n > 1 else (0, 0) for w, n in zip(width, f.shape, strict=True)]
    mask = np.pad(~band, pad, mode="wrap") if periodic else ~band
    indices = np.zeros((nd, *mask.shape), dtype=np.int32)
    ndimage.distance_transform_edt(mask, sampling=h, return_distances=False,
                                   return_indices=True, indices=indices)  # fmt: skip
    core = tuple(slice(p0, p0 + n) for (p0, _), n in zip(pad, f.shape, strict=True))
    nearest = np.stack([(indices[a][core] - pad[a][0]).ravel() for a in range(nd)], axis=1)
    cells = np.stack([i.ravel() for i in np.indices(f.shape)], axis=1)
    out = np.empty(f.size)
    shape = np.array(f.shape, dtype=np.int64)
    half = 0.5 * float(h.max())
    _tangent_distances(shape, cells, band.ravel(), nearest.astype(np.int64), foot, normal, h,
                       half, periodic, out)  # fmt: skip
    out = out.reshape(f.shape)
    if reach is not None:
        out = np.minimum(out, reach)
    return np.where(band, d_band, np.where(positive, out, -out))


def grow(phi, spacing, rate: float, duration: float, periodic: bool = True,
         samples: int = SAMPLES):  # fmt: skip
    """The level-set method of the module on a plane or spatial lattice field ``phi``
    (negative in the medium): ``phi`` after ``duration``, the times at which its boundary
    passed the cells (inf where it did not, NaN where ``phi >= 0`` at first), about
    ``samples`` times and the measure of the medium at those times (:func:`medium_measure`)."""
    phi = np.array(phi, dtype=np.float64)
    h = np.asarray(spacing, dtype=np.float64)
    dims = phi.ndim
    arrival = np.full(phi.shape, np.inf)
    arrival[phi >= 0] = np.nan
    times, medium = [0.0], [medium_measure(phi, h, periodic)]
    if duration <= 0 or not (phi < 0).any():
        return phi, arrival, np.array(times), np.array(medium)
    hmin = float(h.min())
    n = math.ceil(duration / (hmin * hmin / (2.0 * dims * rate)))
    dt = duration / n
    kmax = (dims - 1) / hmin  # the largest curvature a lattice resolves
    step = _step_plane if dims == 2 else _step_space
    out = np.empty_like(phi)
    every = max(1, n // max(1, samples))
    threads = numba.get_num_threads()
    if phi.size < _PARALLEL_CELLS[dims]:
        numba.set_num_threads(1)
    try:
        for s in range(n):
            step(phi, out, arrival, s * dt, dt, rate, h, kmax, periodic)
            phi, out = out, phi
            if (s + 1) % every == 0 or s + 1 == n:
                times.append(duration if s + 1 == n else (s + 1) * dt)
                medium.append(medium_measure(phi, h, periodic))
                if not (phi < 0).any():  # filled: nothing moves any more
                    if s + 1 < n:
                        times.append(duration)
                        medium.append(medium[-1])
                    break
    finally:
        numba.set_num_threads(threads)
    return phi, arrival, np.array(times), np.array(medium)


def _tiled(cell: np.ndarray, shape) -> np.ndarray:
    """A lattice of ``shape`` cells covered by copies of ``cell`` from its first corner."""
    reps = [-(-int(n) // int(m)) for n, m in zip(shape, cell.shape, strict=True)]
    out = np.tile(cell, reps)
    return np.ascontiguousarray(out[: shape[0], : shape[1], : shape[2]])


# -- realizations ---------------------------------------------------------------------------


@register_kind
class TissueStructure(LatticeField):
    """Tissue grown into the pores of a scaffold, on a lattice of the domain: the signed
    distances to the scaffold (``initial``, positive in it) and to the medium left at the end
    (``final``, positive in the scaffold and the tissue), and the time at which the surface
    of the tissue passed each cell (``arrival``, from the start of the culture: NaN in the
    scaffold, inf in the medium). The phases of the cells are the medium (0), the scaffold
    (1, ``initial >= 0``) and the tissue (2, ``final >= 0`` elsewhere); elsewhere than at
    the cells, the distances are interpolated (trilinearly), so that the interfaces are
    smooth at any resolution. Planar structures have one cell along their axis.

    The age of the tissue, to grade its properties: :attr:`age` at the cells,
    :meth:`age_at` at any point, :meth:`age_image` on a grid; :meth:`phases_at_time` gives
    the phases at an earlier time of the culture, and ``attributes["kinetics"]``, along the
    culture (``time``), the fraction of the cells in the tissue (``tissue_fraction``), that
    of the pores filled (``transformed``) and, for the built-in pores, the tissue of a pore
    from the level set (``pore_tissue``: the area of its section, the volume of a sphere).
    """

    kind = "tissue_growth"

    def __init__(self, domain: Domain, initial, final, arrival, *, time: float,
                 lag: float = 0.0, attributes: dict | None = None, **kwargs) -> None:  # fmt: skip
        initial = np.ascontiguousarray(initial, dtype=np.float32)
        final = np.ascontiguousarray(final, dtype=np.float32)
        arrival = np.ascontiguousarray(arrival, dtype=np.float32)
        if initial.ndim != 3 or final.shape != initial.shape or arrival.shape != initial.shape:
            raise ValueError("initial, final, arrival: 3D arrays of the same shape")
        phases = np.where(initial >= 0, SCAFFOLD, np.where(final >= 0, TISSUE, MEDIUM))
        super().__init__(domain, phases.astype(np.uint8), attributes=attributes, **kwargs)
        self.initial, self.final, self.arrival = initial, final, arrival
        self.time = float(time)
        self.lag = float(lag)
        self._cells: dict[str, np.ndarray] = {}

    # -- fields --------------------------------------------------------------------------

    def _cell_field(self, name: str) -> np.ndarray:
        """A field of the cells in double precision, for the interpolation: the distances,
        or the arrival times extended to the scaffold (the start of the growth) and to the
        medium (the end), continuous across both interfaces."""
        if name not in self._cells:
            if name == "arrival":
                values = np.where(self.phases == SCAFFOLD, self.lag, self.arrival)
                values = np.where(self.phases == MEDIUM, self.time, values)
            else:
                values = getattr(self, name)
            self._cells[name] = np.ascontiguousarray(values, dtype=np.float64)
        return self._cells[name]

    def _interpolated(self, name: str, points) -> np.ndarray:
        pts = np.ascontiguousarray(np.asarray(points, dtype=float).reshape(-1, 3))
        out = np.empty(len(pts))
        _trilinear(self._cell_field(name), self.domain.lower, self.cell_size, pts,
                   self.domain.periodic, out)  # fmt: skip
        return out

    def _functions_at(self, points) -> dict[int, np.ndarray]:
        initial = self._interpolated("initial", points)
        final = self._interpolated("final", points)
        return {MEDIUM: final, SCAFFOLD: -initial, TISSUE: np.maximum(-final, initial)}

    def phases_at(self, points=None, *, t: float | None = None) -> np.ndarray:
        """The phase of each point (rows; uint8), from the signs of the interpolated
        distances. A number, or ``t``, is still read as a time, with a FutureWarning: the
        phases of the cells then are those of :meth:`phases_at_time`."""
        if t is not None or np.ndim(points) == 0:
            warnings.warn("phases_at takes points: the phases of the cells at a time t of the "
                          "culture are given by phases_at_time(t)", FutureWarning,
                          stacklevel=2)  # fmt: skip
            return self.phases_at_time(points if t is None else t)
        initial = self._interpolated("initial", points)
        final = self._interpolated("final", points)
        out = np.where(initial >= 0, SCAFFOLD, np.where(final >= 0, TISSUE, MEDIUM))
        return out.astype(np.uint8)

    @property
    def lipschitz(self) -> float:
        """The largest slope of the trilinear interpolants of the distances."""
        slopes = []
        for field in (self.initial, self.final):
            parts = [
                float(np.abs(np.diff(field, axis=a)).max()) / float(self.cell_size[a])
                for a in range(3)
                if field.shape[a] > 1
            ]
            slopes.append(float(np.sqrt(np.sum(np.square(parts)))) if parts else 1.0)
        return max(slopes)

    # -- the phases and their implicit functions -----------------------------------------

    def implicit_phases(self) -> list[int]:
        return [MEDIUM, SCAFFOLD, TISSUE]

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the medium (``final``), the scaffold (``-initial``) and
        the tissue (``max(-final, initial)``) at the points, interpolated, within
        ``[-reach, reach]``."""
        out = self._functions_at(points)
        if np.isfinite(reach):
            out = {k: np.clip(v, -float(reach), float(reach)) for k, v in out.items()}
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of the scaffold (phase 1) at the points."""
        return self.phase_level_sets_at(points, reach)[SCAFFOLD]

    def level_at(self, points) -> np.ndarray:
        """The implicit function of the scaffold (phase 1) at the points."""
        return self._functions_at(points)[SCAFFOLD]

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the scaffold (phase 1)."""
        return self._interpolated("initial", points) >= 0

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        """The implicit function of a phase (see :meth:`phase_level_sets_at`) at the centres
        of the voxels of a grid (by default, the lattice)."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        if shape is None and voxel_size is None and grid is None:
            grid = self.lattice
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._sample(grid, lambda p: self._functions_at(p)[phase].astype(np.float32))
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The implicit function of the scaffold (phase 1)."""
        return self.phase_level_set(SCAFFOLD, shape, voxel_size=voxel_size, grid=grid)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        """The phases (medium 0, scaffold 1, tissue 2): the cells themselves on the lattice,
        elsewhere the signs of the interpolated distances; with ``supersampling``, the
        fraction of the scaffold in each voxel."""
        if shape is None and voxel_size is None and grid is None:
            grid = self.lattice
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        meta = self.image_metadata()
        if ss == 1:
            if self._on_lattice(grid):
                data = self.phases.copy()
            else:
                data = self._sample(grid, self.phases_at)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=meta)
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self._sample(fine, lambda p: self.contains(p).astype(np.float32))
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=meta)

    # -- the age of the tissue -----------------------------------------------------------

    @property
    def age(self) -> np.ndarray:
        """The age of the tissue at the cells: the time since its surface passed them
        (float32; NaN in the scaffold and the medium)."""
        out = np.full(self.shape, np.nan, dtype=np.float32)
        tissue = self.phases == TISSUE
        out[tissue] = self.time - self.arrival[tissue]
        return out

    def age_at(self, points) -> np.ndarray:
        """The age of the tissue at points, interpolated between the cells (NaN outside the
        tissue): the arrival times extended to the scaffold (the start of the growth) and to
        the medium (the end) are continuous across the interfaces."""
        age = self.time - self._interpolated("arrival", points)
        return np.where(self.phases_at(points) == TISSUE, age, np.nan)

    def age_image(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The age of the tissue at the centres of the voxels of a grid (by default the
        lattice; float32, NaN outside the tissue), to grade its properties."""
        if shape is None and voxel_size is None and grid is None:
            grid = self.lattice
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        if self._on_lattice(grid):
            data = self.age
        else:
            data = self._sample(grid, lambda p: self.age_at(p).astype(np.float32))
        return VoxelImage.from_grid(data, grid, name="age", metadata=self.image_metadata())

    def phases_at_time(self, t: float) -> np.ndarray:
        """The phases of the cells at the time ``t`` of the culture (up to the end)."""
        out = np.where(self.initial >= 0, SCAFFOLD, MEDIUM).astype(np.uint8)
        out[(self.initial < 0) & (self.arrival <= float(t))] = TISSUE
        return out

    # -- description ---------------------------------------------------------------------

    def summary(self) -> dict:
        counts = np.bincount(self.phases.ravel(), minlength=3) / self.phases.size
        return {
            "lattice": "x".join(str(n) for n in self.shape),
            "scaffold_fraction": float(counts[SCAFFOLD]),
            "tissue_fraction": float(counts[TISSUE]),
            "medium_fraction": float(counts[MEDIUM]),
        }

    def _geometry(self) -> dict:
        geo = {
            "initial": _encode(self.initial),
            "final": _encode(self.final),
            "arrival": _encode(self.arrival),
            "time": self.time,
            "lag": self.lag,
        }
        if self.attributes:
            geo["attributes"] = self.attributes
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            _decode(geometry["initial"]),
            _decode(geometry["final"]),
            _decode(geometry["arrival"]),
            time=geometry["time"],
            lag=geometry.get("lag", 0.0),
            attributes=geometry.get("attributes"),
            **kwargs,
        )


# -- the model ------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class TissueGrowth(Model):
    """Bone tissue grown into the pores of a scaffold, at a rate proportional to the
    curvature of its surface where it is concave (Rumpler et al. 2008; Bidan et al. 2012,
    2013).

    The pores are those of a built-in array (``pore``: prismatic channels of circular,
    square, triangular, hexagonal or cross-shaped section along ``axis``, or spherical
    cavities, ``pore_size`` wide and ``spacing`` apart on a square or cubic array), or the
    pore space of the realization of another model (``scaffold``, whose phase 1 is the
    scaffold, or whose phase ``pore_phase`` is the pore space). The surface of the tissue
    moves into the medium at ``rate`` times its curvature, from ``lag`` to ``time``
    (``dimension`` 2: the curvature of the section, the tissue extruded along ``axis``; 3:
    the sum of the principal curvatures), on a lattice of cells of ``cell_size``. A periodic
    domain holds whole pores of the array (its spacing fitted to it); another is a window of
    the array from its lower corner. The realization keeps the age of the tissue
    (:class:`TissueStructure`); :meth:`theory` gives the closed forms of the pores of the
    array.
    """

    name = "tissue_growth"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {MEDIUM: "medium", SCAFFOLD: "scaffold", TISSUE: "tissue"}
    has_level_set = False
    count_label = "pores"

    pore: str = param(
        "square",
        doc="Pores of the built-in array: circle, square, triangle, hexagon or cross "
        "(prismatic channels along axis), or sphere (cavities, dimension 3); ignored with a "
        "scaffold",
        kind="str",
    )
    pore_size: float = param(
        1.0,
        doc="Width of the pores: the diameter of circles and spheres, the side of squares "
        "and triangles, the width of hexagons across their flats, of crosses from tip to tip",
        unit="length",
    )
    arm_width: float = param(
        1.0 / 3.0,
        doc="Crosses: the width of their arms, as a fraction of pore_size (1/3: five equal "
        "squares, the cross that tiles the plane)",
        kind="fraction",
    )
    spacing: float | None = param(
        None,
        doc="Distance between the centres of neighbouring pores of the array, square in the "
        "plane of the channels, cubic for spheres (default: 1.5 pore_size); fitted to a "
        "periodic box, rounded to whole cells in a window",
        unit="length",
    )
    scaffold: Model | None = param(
        None,
        doc="Model whose phase 1 is the scaffold (honeycomb, tpms, strut_lattice...), "
        "instead of the built-in pores",
        kind="model",
    )
    pore_phase: int | None = param(
        None,
        doc="Scaffold: the phase of its realizations that is the pore space (default: all "
        "their phases but 1)",
        kind="int",
    )
    rate: float = param(
        0.0032,
        doc="Growth constant lambda: the surface of the tissue moves at lambda times its "
        "curvature (0.0032 mm^2/day in squares, Bidan et al. 2013; 0.0045 mm^2/day in "
        "circles, Bidan et al. 2012)",
        unit="length^2/time",
    )
    time: float = param(21.0, doc="Culture time", unit="time")
    lag: float = param(
        0.0,
        doc="Time before the tissue starts to grow, while the cells settle (about 4 days, "
        "Bidan et al. 2012, 2013)",
        unit="time",
    )
    dimension: int = param(
        2,
        doc="2: growth in the section normal to axis, extruded along it; 3: in space, at the "
        "sum of the principal curvatures",
        kind="int",
    )
    axis: int = param(
        2, doc="Axis of the channels and of the extrusion (0: x, 1: y, 2: z)", kind="int"
    )
    cell_size: float | None = param(
        None,
        doc="Edge of the cells of the lattice of the computation (default: pore_size / 50; "
        "with a scaffold, 1/100 of the smallest edge of the domain in the plane of growth)",
        unit="length",
    )

    def _validate(self) -> None:
        if self.pore not in PORES:
            raise ValueError(f"pore: one of {list(PORES)}")
        check_positive(self.pore_size, "pore_size")
        check_fraction(self.arm_width, "arm_width")
        if self.spacing is not None:
            check_positive(self.spacing, "spacing")
        check_positive(self.rate, "rate")
        check_positive(self.time, "time", allow_zero=True)
        check_positive(self.lag, "lag", allow_zero=True)
        if self.dimension not in (2, 3):
            raise ValueError("dimension: 2 or 3")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if self.cell_size is not None:
            check_positive(self.cell_size, "cell_size")
        if self.scaffold is not None:
            if self.pore_phase is not None and self.pore_phase < 0:
                raise ValueError("pore_phase: a phase of the scaffold (a non-negative integer)")
            return
        if self.pore_phase is not None:
            raise ValueError("pore_phase: the phase of the pores of a scaffold (give scaffold)")
        if self.pore == "sphere" and self.dimension != 3:
            raise ValueError("pore sphere: cavities in space (dimension: 3)")
        extent = pore_extent(self.pore, self.pore_size)
        if self.spacing is not None and self.spacing <= max(extent):
            raise ValueError(
                f"spacing: wider than the pores ({max(extent):g} across), to leave walls "
                "between them"
            )
        narrowest = self.pore_size * (self.arm_width if self.pore == "cross" else 1.0)
        if narrowest < MIN_CELLS * self.cell_length():
            raise ValueError(
                f"cell_size: at least {MIN_CELLS} cells across the pores (or the arms of the "
                f"crosses, {narrowest:g} wide)"
            )

    # -- geometry ------------------------------------------------------------------------

    @property
    def array_spacing(self) -> float:
        """The spacing of the pores of the built-in array."""
        return 1.5 * self.pore_size if self.spacing is None else float(self.spacing)

    def cell_length(self, domain: Domain | None = None) -> float:
        """The edge of the cells of the computation."""
        if self.cell_size is not None:
            return float(self.cell_size)
        if self.scaffold is None:
            return self.pore_size / 50.0
        if domain is None:
            raise ValueError("cell_size: the default for a scaffold depends on the domain")
        axes = (0, 1, 2) if self.dimension == 3 else plane_axes(self.axis)
        return float(min(domain.lengths[a] for a in axes)) / 100.0

    def _array_axes(self) -> tuple[int, ...]:
        """The axes of the array of pores: the plane of the channels, or space."""
        return (0, 1, 2) if self.pore == "sphere" else plane_axes(self.axis)

    def array_plan(self, domain: Domain) -> dict:
        """The lattice of the domain and that of a period of the array of pores: the
        number of cells of each (``shape``, ``cells``), their edges (``spacing``) and the
        period of the array along each axis (``period``; 0 along the channels). A periodic
        box holds whole periods of whole cells; in a window, the spacing is rounded to whole
        cells of the lattice of the domain."""
        h = self.cell_length(domain)
        s = self.array_spacing
        array_axes = self._array_axes()
        shape, cells = [1, 1, 1], [1, 1, 1]
        period, spacing = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        for a in range(3):
            length = float(domain.lengths[a])
            if a in array_axes:
                if domain.periodic:
                    repeats = max(1, round(length / s))
                    period[a] = length / repeats
                    cells[a] = max(MIN_CELLS, round(period[a] / h))
                    shape[a] = repeats * cells[a]
                else:
                    shape[a] = max(1, round(length / h))
                    cells[a] = max(MIN_CELLS, round(s / (length / shape[a])))
                    period[a] = cells[a] * length / shape[a]
                spacing[a] = period[a] / cells[a]
            elif self.dimension == 3:  # along the channels: invariant
                shape[a] = max(1, round(length / h))
                cells[a] = min(shape[a], MIN_CELLS)
                spacing[a] = length / shape[a]
            else:
                spacing[a] = length
        return {"shape": shape, "cells": cells, "spacing": spacing, "period": period}

    def _check_array(self, plan: dict) -> None:
        axes = self._array_axes()
        for a, e in zip(axes, pore_extent(self.pore, self.pore_size), strict=True):
            if plan["period"][a] <= e:
                raise ValueError(
                    f"spacing: the pores ({e:g} across) fill the period of the array along "
                    f"axis {a} ({plan['period'][a]:g}): a larger spacing, or domain"
                )

    def _pore_cell(self, plan: dict) -> np.ndarray:
        """The signed distance to the boundary of the pores (negative in them) at the cells
        of a period, the pore at its centre: a plane field of the section of a channel, or a
        spatial one."""
        axes = self._array_axes()
        coords = [(np.arange(plan["cells"][a]) + 0.5 - _SHIFT) * plan["spacing"][a]
                  - 0.5 * plan["period"][a] for a in axes]  # fmt: skip
        mesh = np.meshgrid(*coords, indexing="ij")
        points = np.column_stack([m.ravel() for m in mesh])
        period = [plan["period"][a] for a in axes]
        phi = _array_distance(points, self.pore, self.pore_size, self.arm_width, period)
        return phi.reshape(mesh[0].shape)

    # -- generation ----------------------------------------------------------------------

    @property
    def duration(self) -> float:
        """The time of growth, after the lag."""
        return max(0.0, self.time - self.lag)

    def generate(self, domain: Domain, seed: SeedLike = None) -> TissueStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        if self.scaffold is None:
            fields, metadata = self._grow_array(domain)
        else:
            child = _child_seeds(rng, seed_info, 1)[0]
            fields, metadata = self._grow_scaffold(domain, child)
        initial, final, arrival, kinetics = fields
        return TissueStructure(
            domain,
            initial,
            final,
            arrival,
            time=self.time,
            lag=self.lag,
            attributes={"kinetics": kinetics},
            model=self,
            seed=seed_info,
            metadata=metadata,
        )

    def _finish(self, initial, final, arrival, times, crop=None):
        """The fields of the realization in single precision, their signs consistent with
        the arrival times at the cells (the tissue is where the surface passed), and the
        kinetics: the culture times and the fraction of the cells of the domain in the
        tissue at them."""
        initial = initial.astype(np.float32)
        arrival = arrival + self.lag  # (NaN in the scaffold, inf where the surface did not pass)
        reached = np.isfinite(arrival)
        final = final.astype(np.float32)
        tiny = np.float32(1e-30)
        final = np.where(reached | (initial >= 0), np.maximum(final, 0), np.minimum(final, -tiny))
        if crop is not None:
            initial, final, arrival = initial[crop], final[crop], arrival[crop]
        culture = self.lag + np.asarray(times, dtype=float)
        if self.lag > 0:
            culture = np.concatenate([[0.0], culture])
        culture = np.minimum(culture, self.time)  # (no growth when the lag outlasts the culture)
        reached = np.sort(arrival[np.isfinite(arrival)])
        fraction = np.searchsorted(reached, culture, side="right") / arrival.size
        pores = float(np.mean(initial < 0))
        kinetics = {
            "time": [float(t) for t in culture],
            "tissue_fraction": [float(f) for f in fraction],
            # the fraction of the pores filled (as the transformed fraction of a growth)
            "transformed": [float(f) / pores if pores > 0 else 0.0 for f in fraction],
        }
        return initial, final, arrival.astype(np.float32), kinetics

    def _grow_array(self, domain: Domain):
        """The array of pores: one period grown on its periodic lattice, tiled over the
        lattice of the domain."""
        plan = self.array_plan(domain)
        self._check_array(plan)
        cell = self._pore_cell(plan)
        cell = cell.astype(np.float32).astype(np.float64)  # the scaffold as it is stored
        axes = self._array_axes()
        h = [plan["spacing"][a] for a in axes]
        if self.dimension == 3 and self.pore != "sphere":  # channels in space
            cell = np.repeat(np.expand_dims(cell, self.axis), plan["cells"][self.axis], self.axis)
            h = plan["spacing"]
        phi, arrival, times, medium = grow(cell, h, self.rate, self.duration, periodic=True)
        initial = cell
        if cell.ndim == 2:  # the plane of the channels, one cell along their axis
            initial, phi, arrival = (np.expand_dims(f, self.axis) for f in (cell, phi, arrival))
        shape = plan["shape"]
        initial, final, arrival = (_tiled(f, shape) for f in (initial, phi, arrival))
        initial, final, arrival, kinetics = self._finish(initial, final, arrival, times)
        # tissue in a pore: an area of the section of a channel (the projected tissue area
        # of Bidan et al.), a volume for spheres
        depth = 1.0
        if self.dimension == 3 and self.pore != "sphere":
            depth = plan["cells"][self.axis] * plan["spacing"][self.axis]
        pore = (medium[0] - medium) / depth
        pore = np.concatenate([[0.0], pore]) if self.lag > 0 else pore
        kinetics["pore_tissue"] = [float(v) for v in pore]
        metadata = {
            "spacing": [plan["period"][a] for a in axes],
            "cells": list(plan["cells"]),
            "centre": [float(domain.lower[a]) + 0.5 * plan["period"][a]
                       + _SHIFT * plan["spacing"][a] for a in axes],
        }  # fmt: skip
        return (initial, final, arrival, kinetics), metadata

    def _scaffold_function(self, micro, grid: Grid) -> np.ndarray:
        """A function of the cells of a grid positive in the scaffold of a realization and
        negative in its pores: the implicit function of its phase 1 (or of the phase of its
        pores), or its voxels, smoothed over a cell, for the structures without one."""
        phase = SCAFFOLD if self.pore_phase is None else int(self.pore_phase)
        sign = -1.0 if self.pore_phase is None else 1.0
        try:
            return sign * np.asarray(micro.phase_level_set(phase, grid=grid).data, dtype=float)
        except NotImplementedError:
            data = micro.voxelize(grid=grid).data
            solid = (data == SCAFFOLD) if self.pore_phase is None else (data != phase)
            sigma = [1.0 if n > 1 else 0.0 for n in grid.shape]
            mode = "wrap" if grid.domain.periodic else "nearest"
            return ndimage.gaussian_filter(solid.astype(float), sigma, mode=mode) - 0.5

    def _grow_scaffold(self, domain: Domain, seed):
        """The pores of the realization of another model: grown on the lattice of the domain
        (periodic), or of the domain enlarged on each side by the distance the surface
        travels (at most 32 cells), mirrored at its faces, the window cut from it."""
        h = self.cell_length(domain)
        dims = self.dimension
        axes = (0, 1, 2) if dims == 3 else plane_axes(self.axis)
        shape = [1 if (dims == 2 and a == self.axis) else max(1, round(domain.lengths[a] / h))
                 for a in range(3)]  # fmt: skip
        box, crop = domain, None
        if not domain.periodic:
            reach = 2.0 * math.sqrt(2.0 * self.rate * self.duration)
            margin = min(MAX_MARGIN, math.ceil(reach / h) + 2)
            cell = domain.lengths / np.array(shape)
            pad = np.array([margin if a in axes else 0 for a in range(3)])
            box = Domain(
                size=tuple(domain.lengths + 2 * pad * cell),
                origin=tuple(domain.lower - pad * cell),
                periodic=False,
                unit=domain.unit,
            )
            crop = tuple(slice(int(p), int(p) + n) for p, n in zip(pad, shape, strict=True))
            shape = [n + 2 * int(p) for n, p in zip(shape, pad, strict=True)]
        grid = Grid(box, tuple(shape))
        micro = self.scaffold.generate(box, seed)
        f = self._scaffold_function(micro, grid)
        spacing = grid.spacing
        if dims == 2:
            f = np.squeeze(f, axis=self.axis)
            spacing = [spacing[a] for a in axes]
        # the surface reaches a point at the distance D in the medium after D^2 / (2 lambda)
        # at least (the life of a disc of radius D; of a ball, D^2 / (4 lambda)): beyond the
        # reach of the growth, the distances need not be exact
        reach = math.sqrt(2.0 * (dims - 1) * self.rate * self.duration) + 4.0 * max(spacing)
        initial = signed_distance(f, spacing, domain.periodic, reach)
        initial = initial.astype(np.float32).astype(np.float64)
        phi, arrival, times, _ = grow(initial, spacing, self.rate, self.duration,
                                      periodic=domain.periodic)  # fmt: skip
        if dims == 2:
            initial, phi, arrival = (np.expand_dims(a, self.axis) for a in (initial, phi, arrival))
        initial, final, arrival, kinetics = self._finish(initial, phi, arrival, times, crop)
        return (initial, final, arrival, kinetics), {}

    def evolution(self, domain: Domain, seed: SeedLike = None, frames: int = 20):
        """The phases of the lattice of the domain at ``frames`` evenly spaced times of the
        culture, from its start to its end (the realization of ``generate(domain, seed)``)."""
        micro = self.generate(domain, seed)
        times = np.linspace(0.0, self.time, max(2, int(frames)))
        return [micro.phases_at_time(t) for t in times]

    # -- theory --------------------------------------------------------------------------

    def expected_count(self, domain: Domain) -> float | None:
        """The pores of the array in the domain (None with a scaffold)."""
        if self.scaffold is not None:
            return None
        period = self.array_plan(domain)["period"]
        return float(np.prod([domain.lengths[a] / period[a] for a in self._array_axes()]))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The pore of the array and its closed forms (Bidan et al. 2012, 2013): its area,
        perimeter, circularity ``4 pi A / P^2`` and non-convexity ``kappa+*``, the initial
        rate ``2 pi lambda kappa+*`` of its tissue; for convex sections, the tissue area
        ``min(A, 2 pi lambda t)`` and the closure time ``A / (2 pi lambda)``; circles, the
        radius ``(R0^2 - 2 lambda t)^1/2``; spheres, ``(R0^2 - 4 lambda t)^1/2``, their
        volume of tissue and closure ``R0^2 / (4 lambda)``. With a domain, the fractions of
        the domain (the spacing fitted to it); none with a scaffold."""
        if self.scaffold is not None:
            return {}
        lam, tau = self.rate, self.duration
        r0 = 0.5 * self.pore_size
        measures = pore_measures(self.pore, self.pore_size, self.arm_width)
        out: dict[str, float] = {}
        if self.pore == "sphere":
            v0 = measures["volume"]
            r2 = max(r0 * r0 - 4.0 * lam * tau, 0.0)
            out.update(
                pore_volume=v0,
                pore_surface=measures["surface"],
                radius=math.sqrt(r2),
                tissue_volume=v0 - 4.0 / 3.0 * math.pi * r2**1.5,
                closure_time=self.lag + r0 * r0 / (4.0 * lam),
            )
            tissue, pore = out["tissue_volume"], v0
        else:
            area, perimeter = measures["area"], measures["perimeter"]
            kplus = measures["non_convexity"]
            out.update(
                pore_area=area,
                pore_perimeter=perimeter,
                circularity=4.0 * math.pi * area / perimeter**2,
                non_convexity=kplus,
                initial_area_rate=2.0 * math.pi * lam * kplus,
            )
            tissue = pore = None
            if kplus == 1.0:  # convex: 2 pi lambda until closure
                out["tissue_area"] = min(area, 2.0 * math.pi * lam * tau)
                out["closure_time"] = self.lag + area / (2.0 * math.pi * lam)
                tissue, pore = out["tissue_area"], area
            if self.pore == "circle":
                out["radius"] = math.sqrt(max(r0 * r0 - 2.0 * lam * tau, 0.0))
        if domain is not None:
            plan = self.array_plan(domain)
            cell = float(np.prod([plan["period"][a] for a in self._array_axes()]))
            out["porosity"] = (pore if pore is not None else measures["area"]) / cell
            if tissue is not None:
                out["tissue_fraction"] = tissue / cell
            if self.pore != "sphere":
                out["initial_fraction_rate"] = out["initial_area_rate"] / cell
        return out
