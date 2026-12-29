"""The effective crack energy of a microstructure: the least energy of a surface that cuts
its periodic cell in two, by maximum flow, with bounds.

A brittle solid spends its toughness ``gamma(x)`` (an energy per unit area) on the cracks
that go through it. When the heterogeneities are small, the energy of its cracks (Francfort
& Marigo 1998) tends to that of a homogeneous solid whose elasticity is the usual one and
whose toughness depends on the normal ``n`` of the crack alone (Braides, Defranceschi &
Vitali 1996; Cagnetti, Dal Maso, Scardia & Zeppieri 2019 for random media)::

    gamma_eff(n) = min_p < gamma(x) |n + grad p| >,        p periodic,

the toughness-weighted area of the least surface of mean normal ``n``, per unit area of its
plane: the crack avoids the tough phases when the detour costs less than they do, and seeks
the weak ones and the pores. The stiffness plays no part in it. It is the energy of the
crack once it is through: a lower bound of the largest energy release rate that the crack
needs on its way (Hossain et al. 2014), which obstacles may raise.

**Maximum flow.** The dual of this minimal cut (Strang 1983) is the largest flow that the
medium carries along ``n`` when ``gamma`` limits its flux::

    gamma_eff(n) = max { <v> . n :  div v = 0,  |v(x)| <= gamma(x) }.

Every compatible field ``n + grad p`` gives an upper bound, every admissible flow a lower
bound. The solver returns both (:class:`CrackEnergy`: ``lower``, ``upper``), and stops once
they agree to the tolerance: the energy of the voxel image is known to that tolerance
whatever the state of the iterations. What remains is the error of the voxels.

**Anisotropic toughness** (Ernesti & Schneider 2022). Crystals that cleave, and fibres, have
``gamma(x, n) = |G(x) n|``, ``G`` a symmetric tensor whose eigenvalues are the toughnesses of
the cracks normal to its three axes; the flow lies in the ellipsoid ``|G^-1 v| <= 1``. A weak
plane of normal 1 is ``(g, b g, b g)``, a fibre of axis 3 ``(g, g, G)``. The axes turn with
the grains (their Bunge angles) or the fibres.

**Voxels** (Ernesti & Schneider 2021, the combinatorial continuous maximum flow of Couprie,
Grady, Talbot & Najman 2011). The flow is on the faces of the voxels, its divergence is
exact, and the flux of a voxel is limited by the mean square of its six faces: ``(v_x^2 +
v_x-^2 + v_y^2 + v_y-^2 + v_z^2 + v_z-^2) / 2 <= gamma^2``. A crack has no preferred
direction on this grid (a graph of voxels has: :func:`graph_cut_energy`), and the flow has no
ripples. With ``A v = (v, S v) / sqrt(2)`` the flow of the six faces of each voxel (``S`` the
shift by one voxel, ``A* A = 1``), the constraint is local, and the dual cut is ``min <|G xi|>``
over the fields ``xi`` of six components with ``A* xi = n + grad p``.

**Solver**: the alternating direction method of multipliers of the same authors, damping 1/4,
one pair of scalar FFTs per iteration (the Poisson equation of the grid). Its penalty starts
at ``2 E / N``, with ``E`` the energy of the best flat section and ``N`` the number of voxels
between the cracks of a cell: the field ``xi`` of a crack one voxel wide is ``N`` high, which
sets the scale of the penalty. It then balances the two gaps that the bounds must close, that
between the energy of the field and the flow, and the excess of the flow over the toughness.

**Bounds.** The field of each iteration is compatible: its energy is an upper bound. For the
lower bound, the flow is made free of divergence (what is left moves the bound by one per cent
of the tolerance at most) with a correction weighted by the toughness
(none through the pores, whose faces are closed: the flow then avoids them exactly), and
divided by its largest excess over the toughness. When a few weak voxels rule that excess, the
flow is clipped there and corrected again, a few times, which removes it.

*Interfaces*: the toughness of the interface between two phases (or two grains) limits that of
the voxels on both sides of it, a layer two voxels thick: a crack along the interface pays the
toughness of the interface, whatever its direction, and one that crosses it gains a length of
the order of a voxel (an energy too low, by an error of the first order; that of a layer on one
side alone does not vanish). The gaps between particles need four voxels at least:
thinner, the layers fill them.

Typical use::

    from morphogen.fracture import CrackEnergyProblem

    problem = CrackEnergyProblem(image, {0: 1.0, 1: 10.0})      # tough particles
    crack = problem.solve("x")                                    # a crack normal to x
    crack.energy, crack.lower, crack.upper, crack.area
    problem.rose(range(0, 180, 15))                               # normals in the plane xy
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange
from scipy import fft as sfft

from morphogen import settings
from morphogen.image import VoxelImage
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

_R2 = 1.0 / math.sqrt(2.0)
#: The first penalty of the solver over ``E / N`` (see the module)
PENALTY = 2.0
#: The ratio of the two gaps of the solver, either way, past which its penalty changes
BALANCE = 10.0
#: The damping of the alternating direction method (Ernesti & Schneider 2021)
DAMPING = 0.25
#: The normals of a rose (degrees)
ROSE = tuple(float(a) for a in range(0, 180, 15))


@njit(cache=True)
def _support(h, turn, semi, m):
    """``||G h||`` of the material ``m`` in its axes."""
    s = 0.0
    for a in range(3):
        g0, g1, g2 = turn[m, a, 0], turn[m, a, 1], turn[m, a, 2]
        u = g0 * h[0] + g1 * h[1] + g2 * h[2]
        o = g0 * h[3] + g1 * h[4] + g2 * h[5]
        s += semi[m, a] ** 2 * (u * u + o * o)
    return math.sqrt(s)


@njit(cache=True)
def _project(t, turn, semi, m, a, v):
    """``v``: the point of the ellipsoid ``||G^-1 v|| <= 1`` of the material ``m`` closest to
    ``t`` (``a``: work space of six components in its axes). The multiplier solves
    ``sum g^2 t^2 / (g^2 + l)^2 = 1`` by the Newton iterations on the inverse of its root,
    which grow to the solution from 0."""
    inside = 0.0
    for i in range(3):
        g0, g1, g2 = turn[m, i, 0], turn[m, i, 1], turn[m, i, 2]
        a[i] = g0 * t[0] + g1 * t[1] + g2 * t[2]
        a[i + 3] = g0 * t[3] + g1 * t[4] + g2 * t[5]
        inside += (a[i] ** 2 + a[i + 3] ** 2) / semi[m, i] ** 2
    if inside <= 1.0:
        for c in range(6):
            v[c] = t[c]
        return
    lam = 0.0
    for _ in range(50):
        p = q = 0.0
        for i in range(3):
            g = semi[m, i] ** 2
            x = g * (a[i] ** 2 + a[i + 3] ** 2) / (g + lam) ** 2
            p += x
            q += x / (g + lam)
        root = math.sqrt(p)
        if root - 1.0 <= 1e-13:
            break
        lam += p / q * (root - 1.0)
    for i in range(3):
        f = semi[m, i] ** 2 / (semi[m, i] ** 2 + lam)
        a[i] *= f
        a[i + 3] *= f
    for c in range(3):
        g0, g1, g2 = turn[m, 0, c], turn[m, 1, c], turn[m, 2, c]
        v[c] = g0 * a[0] + g1 * a[1] + g2 * a[2]
        v[c + 3] = g0 * a[3] + g1 * a[4] + g2 * a[5]


@njit(parallel=True, cache=True)
def _gather(w, r, half, q):
    """The components of ``A* r`` (``half`` false) or ``A* (w + r) / 2`` on the faces."""
    nx, ny, nz = r.shape[:3]
    for i in prange(nx):
        ip = i + 1 if i + 1 < nx else 0
        for j in range(ny):
            jp = j + 1 if j + 1 < ny else 0
            for k in range(nz):
                kp = k + 1 if k + 1 < nz else 0
                x = r[i, j, k, 0] + r[ip, j, k, 3]
                y = r[i, j, k, 1] + r[i, jp, k, 4]
                z = r[i, j, k, 2] + r[i, j, kp, 5]
                if half:
                    x = 0.5 * (x + w[i, j, k, 0] + w[ip, j, k, 3])
                    y = 0.5 * (y + w[i, j, k, 1] + w[i, jp, k, 4])
                    z = 0.5 * (z + w[i, j, k, 2] + w[i, j, kp, 5])
                q[i, j, k, 0] = _R2 * x
                q[i, j, k, 1] = _R2 * y
                q[i, j, k, 2] = _R2 * z


@njit(parallel=True, cache=True)
def _divergence(q, inv, d):
    """The outflow of each voxel (``inv``: the inverse of its edges)."""
    nx, ny, nz = d.shape
    for i in prange(nx):
        im = i - 1 if i else nx - 1
        for j in range(ny):
            jm = j - 1 if j else ny - 1
            for k in range(nz):
                km = k - 1 if k else nz - 1
                d[i, j, k] = (
                    (q[i, j, k, 0] - q[im, j, k, 0]) * inv[0]
                    + (q[i, j, k, 1] - q[i, jm, k, 1]) * inv[1]
                    + (q[i, j, k, 2] - q[i, j, km, 2]) * inv[2]
                )


@njit(parallel=True, cache=True)
def _density(q, p, r, mean, inv, rho, mat, turn, semi, isotropic, density):
    """The norm of the field of the crack in each voxel (``density``), and its sums over the
    voxels of each material: of the norm (the area) and of the energy."""
    nx, ny, nz = p.shape
    sums = np.zeros((nx, 2 * semi.shape[0]))
    for i in prange(nx):
        im = i - 1 if i else nx - 1
        ip = i + 1 if i + 1 < nx else 0
        h = np.empty(6)
        for j in range(ny):
            jm = j - 1 if j else ny - 1
            jp = j + 1 if j + 1 < ny else 0
            for k in range(nz):
                km = k - 1 if k else nz - 1
                kp = k + 1 if k + 1 < nz else 0
                p0 = p[i, j, k]
                h[0] = mean[0] + q[i, j, k, 0] - inv[0] * (p[ip, j, k] - p0)
                h[1] = mean[1] + q[i, j, k, 1] - inv[1] * (p[i, jp, k] - p0)
                h[2] = mean[2] + q[i, j, k, 2] - inv[2] * (p[i, j, kp] - p0)
                h[3] = mean[0] + q[im, j, k, 0] - inv[0] * (p0 - p[im, j, k])
                h[4] = mean[1] + q[i, jm, k, 1] - inv[1] * (p0 - p[i, jm, k])
                h[5] = mean[2] + q[i, j, km, 2] - inv[2] * (p0 - p[i, j, km])
                stretch = 0.0
                for c in range(6):
                    h[c] = (_R2 * h[c] - r[i, j, k, c]) / rho
                    stretch += h[c] * h[c]
                m = mat[i, j, k]
                size = math.sqrt(stretch)
                density[i, j, k] = size
                sums[i, 2 * m] += size
                g = semi[m, 0] * size if isotropic[m] else _support(h, turn, semi, m)
                sums[i, 2 * m + 1] += g
    return _total(sums, p.size)


@njit(parallel=True, cache=True)
def _update(w, r, q, p, mean, inv, rho, damping, mat, turn, semi, isotropic):
    """One step of the solver, in place, from the potential ``p`` of the flow ``q`` of the
    faces of ``r = 2 v - w``; ``w = v + rho e`` and ``r`` hold its two fields, the flow ``v`` and
    the field ``e`` of the crack. Returns the energy of the compatible field (an upper bound)
    and the mean flow."""
    nx, ny, nz = p.shape
    a, b = 2.0 * (1.0 - damping), 1.0 - 2.0 * damping
    sums = np.zeros((nx, 4))
    for i in prange(nx):
        im = i - 1 if i else nx - 1
        ip = i + 1 if i + 1 < nx else 0
        x, h, t, v, work = np.empty(6), np.empty(6), np.empty(6), np.empty(6), np.empty(6)
        energy = f0 = f1 = f2 = 0.0
        for j in range(ny):
            jm = j - 1 if j else ny - 1
            jp = j + 1 if j + 1 < ny else 0
            for k in range(nz):
                km = k - 1 if k else nz - 1
                kp = k + 1 if k + 1 < nz else 0
                p0 = p[i, j, k]
                x[0] = mean[0] + q[i, j, k, 0] - inv[0] * (p[ip, j, k] - p0)
                x[1] = mean[1] + q[i, j, k, 1] - inv[1] * (p[i, jp, k] - p0)
                x[2] = mean[2] + q[i, j, k, 2] - inv[2] * (p[i, j, kp] - p0)
                x[3] = mean[0] + q[im, j, k, 0] - inv[0] * (p0 - p[im, j, k])
                x[4] = mean[1] + q[i, jm, k, 1] - inv[1] * (p0 - p[i, jm, k])
                x[5] = mean[2] + q[i, j, km, 2] - inv[2] * (p0 - p[i, j, km])
                m = mat[i, j, k]
                size = stretch = 0.0
                for c in range(6):
                    wc, rc = w[i, j, k, c], r[i, j, k, c]
                    hc, e = _R2 * x[c] - rc, 0.5 * (wc - rc)
                    tc = 0.5 * (wc + rc) + a * hc - b * e
                    stretch += hc * hc
                    size += tc * tc
                    h[c], t[c] = hc, tc
                if isotropic[m]:
                    g = semi[m, 0]
                    energy += g * math.sqrt(stretch)
                    f = 1.0 if size <= g * g else g / math.sqrt(size)
                    for c in range(6):
                        v[c] = f * t[c]
                else:
                    energy += _support(h, turn, semi, m)
                    _project(t, turn, semi, m, work, v)
                for c in range(6):
                    w[i, j, k, c] = t[c]
                    r[i, j, k, c] = 2.0 * v[c] - t[c]
                f0 += v[0] + v[3]
                f1 += v[1] + v[4]
                f2 += v[2] + v[5]
        sums[i, 0] = energy / rho
        sums[i, 1], sums[i, 2], sums[i, 3] = f0 * _R2, f1 * _R2, f2 * _R2
    return _total(sums, p.size)


@njit(cache=True)
def _total(sums, n):
    out = np.zeros(sums.shape[1])
    for i in range(sums.shape[0]):
        for c in range(sums.shape[1]):
            out[c] += sums[i, c]
    return out / n


@njit(parallel=True, cache=True)
def _rescale(w, r, factor):
    """The fields for a penalty times ``factor``: ``v`` and ``e`` kept."""
    nx, ny, nz = w.shape[:3]
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                for c in range(6):
                    v = 0.5 * (w[i, j, k, c] + r[i, j, k, c])
                    e = 0.5 * factor * (w[i, j, k, c] - r[i, j, k, c])
                    w[i, j, k, c] = v + e
                    r[i, j, k, c] = v - e


@njit(parallel=True, cache=True)
def _correct(q, p, inv, weight, mat):
    """``q - k grad p`` in place, ``k`` the least weight of the two voxels of each face; no
    flow through the faces of weight 0 (those of the voids)."""
    nx, ny, nz = p.shape
    for i in prange(nx):
        ip = i + 1 if i + 1 < nx else 0
        for j in range(ny):
            jp = j + 1 if j + 1 < ny else 0
            for k in range(nz):
                kp = k + 1 if k + 1 < nz else 0
                here, p0 = weight[mat[i, j, k]], p[i, j, k]
                g = min(here, weight[mat[ip, j, k]])
                q[i, j, k, 0] = q[i, j, k, 0] - g * inv[0] * (p[ip, j, k] - p0) if g > 0 else 0.0
                g = min(here, weight[mat[i, jp, k]])
                q[i, j, k, 1] = q[i, j, k, 1] - g * inv[1] * (p[i, jp, k] - p0) if g > 0 else 0.0
                g = min(here, weight[mat[i, j, kp]])
                q[i, j, k, 2] = q[i, j, k, 2] - g * inv[2] * (p[i, j, kp] - p0) if g > 0 else 0.0


@njit(parallel=True, cache=True)
def _excess(q, mat, turn, semi, isotropic, void):
    """The largest ``||G^-1 A q||`` of the solid voxels, and the mean of ``q``."""
    nx, ny, nz = mat.shape
    largest = np.zeros(nx)
    sums = np.zeros((nx, 3))
    for i in prange(nx):
        im = i - 1 if i else nx - 1
        big = 0.0
        for j in range(ny):
            jm = j - 1 if j else ny - 1
            for k in range(nz):
                km = k - 1 if k else nz - 1
                for c in range(3):
                    sums[i, c] += q[i, j, k, c]
                m = mat[i, j, k]
                if void[m]:
                    continue
                x, y, z = q[i, j, k, 0], q[i, j, k, 1], q[i, j, k, 2]
                xm, ym, zm = q[im, j, k, 0], q[i, jm, k, 1], q[i, j, km, 2]
                if isotropic[m]:
                    s = (x * x + y * y + z * z + xm * xm + ym * ym + zm * zm) / semi[m, 0] ** 2
                else:
                    s = 0.0
                    for a in range(3):
                        g0, g1, g2 = turn[m, a, 0], turn[m, a, 1], turn[m, a, 2]
                        u = g0 * x + g1 * y + g2 * z
                        o = g0 * xm + g1 * ym + g2 * zm
                        s += (u * u + o * o) / semi[m, a] ** 2
                big = max(big, s)
        largest[i] = big
    return math.sqrt(0.5 * largest.max()), _total(sums, mat.size)


@njit(parallel=True, cache=True)
def _weighted_laplacian(p, inv, weight, mat, out):
    """``-div k grad p``, ``k`` the least weight of the two voxels of each face."""
    nx, ny, nz = p.shape
    g0, g1, g2 = inv[0] ** 2, inv[1] ** 2, inv[2] ** 2
    for i in prange(nx):
        im = i - 1 if i else nx - 1
        ip = i + 1 if i + 1 < nx else 0
        for j in range(ny):
            jm = j - 1 if j else ny - 1
            jp = j + 1 if j + 1 < ny else 0
            for k in range(nz):
                km = k - 1 if k else nz - 1
                kp = k + 1 if k + 1 < nz else 0
                here, p0 = weight[mat[i, j, k]], p[i, j, k]
                out[i, j, k] = (
                    g0 * min(here, weight[mat[im, j, k]]) * (p0 - p[im, j, k])
                    + g0 * min(here, weight[mat[ip, j, k]]) * (p0 - p[ip, j, k])
                    + g1 * min(here, weight[mat[i, jm, k]]) * (p0 - p[i, jm, k])
                    + g1 * min(here, weight[mat[i, jp, k]]) * (p0 - p[i, jp, k])
                    + g2 * min(here, weight[mat[i, j, km]]) * (p0 - p[i, j, km])
                    + g2 * min(here, weight[mat[i, j, kp]]) * (p0 - p[i, j, kp])
                )


@njit(parallel=True, cache=True)
def _clip(q, w, mat, turn, semi, isotropic, relaxation):
    """``w = A q + relaxation (P(A q) - A q)``: the flow of the faces extended to the voxels,
    ``P`` its admissible part in each."""
    nx, ny, nz = mat.shape
    for i in prange(nx):
        im = i - 1 if i else nx - 1
        t, v, work = np.empty(6), np.empty(6), np.empty(6)
        for j in range(ny):
            jm = j - 1 if j else ny - 1
            for k in range(nz):
                km = k - 1 if k else nz - 1
                for c in range(3):
                    t[c] = _R2 * q[i, j, k, c]
                t[3] = _R2 * q[im, j, k, 0]
                t[4] = _R2 * q[i, jm, k, 1]
                t[5] = _R2 * q[i, j, km, 2]
                m = mat[i, j, k]
                if isotropic[m]:
                    size = 0.0
                    for c in range(6):
                        size += t[c] * t[c]
                    g = semi[m, 0]
                    f = 1.0 if size <= g * g else g / math.sqrt(size)
                    for c in range(6):
                        v[c] = f * t[c]
                else:
                    _project(t, turn, semi, m, work, v)
                for c in range(6):
                    w[i, j, k, c] = t[c] + relaxation * (v[c] - t[c])


class _Poisson:
    """``p = (div grad)^+ d`` on the periodic grid (backward divergence of the forward
    gradient), by one pair of real FFTs."""

    def __init__(self, shape, inv):
        self.shape = shape
        self.flat = tuple(n for n in shape if n > 1) or (1,)
        steps = [g for n, g in zip(shape, inv, strict=True) if n > 1] or [1.0]
        symbol = 0.0
        for axis, (n, g) in enumerate(zip(self.flat, steps, strict=True)):
            count = n // 2 + 1 if axis == len(self.flat) - 1 else n
            line = (2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(count) / n)) * g**2
            symbol = symbol + line.reshape((-1,) + (1,) * (len(self.flat) - 1 - axis))
        symbol.flat[0] = 1.0
        self.inverse = -1.0 / symbol
        self.inverse.flat[0] = 0.0

    def __call__(self, d):
        threads = settings.workers()
        hat = sfft.rfftn(d.reshape(self.flat), workers=threads)
        hat *= self.inverse
        return sfft.irfftn(hat, s=self.flat, workers=threads, overwrite_x=True).reshape(self.shape)


# --- the toughness of the voxels -----------------------------------------------------------


def _principal(value, phase) -> tuple[np.ndarray, np.ndarray]:
    """The three toughnesses of a phase and its axes (rows): one value, the toughnesses of
    the cracks normal to its axes 1, 2 and 3, or its symmetric tensor."""
    array = np.asarray(value, dtype=float)
    axes = np.eye(3)
    if array.ndim == 0:
        semi = np.full(3, float(array))
    elif array.shape == (3,):
        semi = array.copy()
    elif array.shape == (3, 3) and np.allclose(array, array.T):
        semi, vectors = np.linalg.eigh(0.5 * (array + array.T))
        axes = vectors.T
    else:
        raise ValueError(f"toughness of the phase {phase}: one value, those of the cracks normal "
                         "to its three axes, or a symmetric 3 x 3 tensor")  # fmt: skip
    if not np.all(np.isfinite(semi)) or np.any(semi < 0) or (np.any(semi == 0) and np.any(semi)):
        raise ValueError(f"toughness of the phase {phase}: positive values, or 0 for a void (a "
                         "phase that does not break: a value some fifty times those around it, "
                         "beyond which cracks go round it)")  # fmt: skip
    return semi, axes


def _interface_table(interfaces, phases) -> tuple[np.ndarray, float]:
    """The toughness of the interfaces between the ``phases`` (a matrix, infinite without
    any), and that of the boundaries between the grains of a phase."""
    table = np.full((len(phases), len(phases)), math.inf)
    grains = math.inf
    if interfaces is None:
        return table, grains
    if not isinstance(interfaces, dict):
        interfaces = {"phases": interfaces}
    index = {p: i for i, p in enumerate(phases)}
    for key, value in sorted(interfaces.items(), key=lambda kv: str(kv[0]) != "phases"):
        value = float(value)
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"interfaces: a positive toughness of {key!r}")
        if key == "grains":
            grains = value
        elif key == "phases":
            table[:] = value
        else:
            try:
                a, b = (int(p) for p in (key.split("-") if isinstance(key, str) else key))
            except (TypeError, ValueError):
                raise ValueError(f"interfaces: 'phases', 'grains' or a pair of phases ('0-1'), "
                                 f"got {key!r}") from None  # fmt: skip
            if a == b:
                raise ValueError("interfaces: two phases, or 'grains' within one")
            if a in index and b in index:
                table[index[a], index[b]] = table[index[b], index[a]] = value
    np.fill_diagonal(table, math.inf)
    return table, grains


def _normal(value) -> np.ndarray:
    """The unit normal of a crack: an axis (``"x"``, ``"y"``, ``"z"``) or a vector."""
    if isinstance(value, str):
        if value not in ("x", "y", "z"):
            raise ValueError(f"normal: 'x', 'y', 'z' or a vector, got {value!r}")
        return np.eye(3)["xyz".index(value)]
    n = np.asarray(value, dtype=float).ravel()
    if n.size == 2:
        n = np.append(n, 0.0)
    if n.size != 3 or not np.all(np.isfinite(n)) or not np.any(n):
        raise ValueError(f"normal: 'x', 'y', 'z' or a vector, got {value!r}")
    return n / np.linalg.norm(n)


def _in_plane(angles, plane: str) -> dict[float, np.ndarray]:
    """The unit normals at ``angles`` (degrees) in a ``plane`` of two axes, from the first."""
    if len(plane) != 2 or plane[0] == plane[1] or not set(plane) <= set("xyz"):
        raise ValueError(f"plane: two axes ('xy'), got {plane!r}")
    a, b = (np.eye(3)["xyz".index(c)] for c in plane)
    out = {}
    for angle in angles:
        n = math.cos(math.radians(angle)) * a + math.sin(math.radians(angle)) * b
        n[np.abs(n) < 1e-15] = 0.0
        out[float(angle)] = n
    return out


@dataclass
class CrackEnergy:
    """The effective crack energy along a ``normal`` (:meth:`CrackEnergyProblem.solve`), per
    unit area of the plane normal to it.

    Attributes
    ----------
    lower, upper
        Its bounds for the image: an admissible flow and a compatible field.
    flat
        The energy of the best flat section, for a normal along an axis: the crack would pay
        it without deflection.
    mean
        The mean toughness of the cracks of this normal (that of a crack that does not
        choose its way: the upper bound of a random medium).
    area
        The area of the crack in the solid, per unit area of its plane (1: flat, in a solid
        without voids; the way of the crack through the voids costs nothing, and has no area).
    phases
        For each solid phase, the ``area`` of the crack in it and its share of the ``energy``;
        ``"interfaces"``: those of the voxels along the interfaces, when these have their own
        toughness.
    crack
        The norm of the field of the crack in each voxel (0 away from it, about the number of
        voxels between two cracks on it), as an image.
    flow
        With ``fields``, the admissible flow of the lower bound at the centres of the voxels.
    """

    normal: np.ndarray
    lower: float
    upper: float
    mean: float
    area: float
    flat: float | None = None
    phases: dict = field(default_factory=dict)
    iterations: int = 0
    converged: bool = True
    seconds: float = 0.0
    crack: VoxelImage | None = field(default=None, repr=False)
    flow: np.ndarray | None = field(default=None, repr=False)

    @property
    def energy(self) -> float:
        """The middle of the bounds."""
        return 0.5 * (self.lower + self.upper)

    @property
    def gap(self) -> float:
        """The relative width of the bounds, ``(upper - lower) / upper``."""
        return (self.upper - self.lower) / self.upper if self.upper > 0 else 0.0

    def to_dict(self) -> dict:
        """The numbers of the result (without the fields)."""
        return {
            "normal": [float(c) for c in self.normal],
            "energy": float(self.energy),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "gap": float(self.gap),
            "flat": None if self.flat is None else float(self.flat),
            "mean": float(self.mean),
            "area": float(self.area),
            "phases": {str(p): dict(v) for p, v in self.phases.items()},
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "seconds": float(self.seconds),
        }


class _Voxels:
    """The toughness of the voxels of an ``image``, from the arguments of
    :class:`CrackEnergyProblem`. ``wrap``: the opposite faces of the image touch (default: if it
    is periodic), and an interface may lie there."""

    def __init__(self, image, toughness, interfaces=None, grains=None, orientations=None, *,
                 wrap: bool | None = None):  # fmt: skip
        if not isinstance(image, VoxelImage):
            image = VoxelImage(np.asarray(image), periodic=True)
        if image.data.dtype.kind not in "iub":
            raise ValueError("the toughness by phase needs an integer phase image")
        self.image = image
        self.shape = image.shape
        if grains is not None:
            grains = np.asarray(grains.data if isinstance(grains, VoxelImage) else grains)
            if grains.shape != self.shape:
                raise ValueError("grains: one grain label per voxel of the image")
        self._materials(toughness, interfaces, grains, orientations,
                        bool(image.periodic) if wrap is None else wrap)  # fmt: skip

    def _materials(self, toughness, interfaces, grains, orientations, wrap: bool) -> None:
        """The material of each voxel (``mat``) and the tables of the materials: their three
        toughnesses, their axes, their phase, and whether they lie along an interface."""
        from morphogen.fracture.toughness import Toughness
        from morphogen.orientations import euler_to_matrix

        data = self.image.data.astype(np.int64)
        phases, index = np.unique(data, return_inverse=True)
        index = index.reshape(self.shape)
        self.phases = tuple(int(p) for p in phases)
        if isinstance(toughness, Toughness):
            if interfaces is None:
                interfaces = toughness.interfaces
            values = toughness.phases
            if isinstance(values, dict):
                values = {p: values.get(p, toughness.default) for p in self.phases}
                values = {p: v for p, v in values.items() if v is not None}
        else:
            values = toughness
        if isinstance(values, dict):
            values = {int(p): v for p, v in values.items()}
            missing = [p for p in self.phases if p not in values]
            if missing:
                raise ValueError(f"no toughness for the phase(s) {missing}; phases present: "
                                 f"{list(self.phases)}")  # fmt: skip
        else:
            values = dict.fromkeys(self.phases, values)

        mat = np.empty(self.shape, dtype=np.int64)
        semi, turn, phase = [], [], []
        for i, p in enumerate(self.phases):
            sizes, axes = _principal(values[p], p)
            here = index == i
            if grains is not None and orientations is not None and np.ptp(sizes) > 0:
                labels, inverse = np.unique(grains[here], return_inverse=True)
                euler = np.asarray(orientations, dtype=float).reshape(-1, 3)
                if labels[0] < 0 or labels[-1] >= len(euler):
                    raise ValueError("orientations: the Bunge angles of every grain label")
                rotations = axes @ euler_to_matrix(euler[labels])
                mat[here] = len(semi) + inverse
            else:
                if np.ptp(sizes) > 0 and grains is not None:
                    log.info("toughness: the axes of the phase %d are those of the sample (no "
                             "orientations)", p)  # fmt: skip
                rotations = axes[None]
                mat[here] = len(semi)
            semi += [sizes] * len(rotations)
            turn += list(rotations)
            phase += [i] * len(rotations)
        semi, phase = np.array(semi), np.array(phase)
        edge = np.zeros(len(semi), dtype=bool)

        table, boundary = _interface_table(interfaces, self.phases)
        empty = [i for i, p in enumerate(self.phases) if not np.any(_principal(values[p], p)[0])]
        table[empty] = table[:, empty] = math.inf  # (the walls of the voids)
        if math.isfinite(boundary) and grains is None:
            raise ValueError("interfaces: the boundaries of the grains need their labels (grains)")
        if np.isfinite(table).any() or math.isfinite(boundary):
            limit = np.full(self.shape, math.inf)
            for axis in range(3):
                if self.shape[axis] == 1:
                    continue
                other = np.roll(index, -1, axis)
                value = table[index, other]
                if math.isfinite(boundary):
                    value = np.where((index == other) & (grains != np.roll(grains, -1, axis)),
                                     boundary, value)  # fmt: skip
                if not wrap:
                    value[(slice(None),) * axis + (-1,)] = math.inf
                limit = np.minimum(limit, np.minimum(value, np.roll(value, 1, axis)))
            lowered = limit < semi[mat].max(axis=-1)
            if lowered.any():
                pairs, inverse = np.unique(
                    np.stack([mat[lowered].astype(float), limit[lowered]]), axis=1,
                    return_inverse=True,
                )  # fmt: skip
                source = pairs[0].astype(np.int64)
                mat[lowered] = len(semi) + inverse.ravel()
                semi = np.concatenate([semi, np.minimum(semi[source], pairs[1][:, None])])
                turn += [turn[s] for s in source]
                phase = np.concatenate([phase, phase[source]])
                edge = np.concatenate([edge, np.ones(len(source), dtype=bool)])
        self.mat = np.ascontiguousarray(mat.astype(np.int32))
        self.semi = np.ascontiguousarray(semi, dtype=float)
        self.turn = np.ascontiguousarray(np.array(turn), dtype=float)
        self.phase, self.edge = phase, edge
        self.isotropic = np.ptp(self.semi, axis=1) == 0
        self.void = self.semi.max(axis=1) == 0
        self._used = np.unique(self.mat)

    def _along(self, normal) -> np.ndarray:
        """``|G n|`` of each material."""
        return np.linalg.norm(self.semi * (self.turn @ normal), axis=1)


class CrackEnergyProblem(_Voxels):
    """The effective crack energy of the voxel ``image`` of a periodic cell (see the module).

    ``toughness``: one value, or one for each phase: a number (0: a void), three numbers (the
    toughnesses of the cracks normal to the axes 1, 2 and 3 of the phase) or the symmetric
    tensor ``G`` of ``|G n|``; or a :class:`~morphogen.fracture.toughness.Toughness`.
    ``interfaces``: the toughness of the interfaces, one value for every pair of phases, or a
    dict of the keys ``"phases"``, ``"grains"`` (the boundaries of the grains of one phase) and
    pairs (``(0, 1)`` or ``"0-1"``). ``grains`` (the label of each voxel: an image or an array)
    and ``orientations`` (the Bunge angles of each label, in degrees) turn the axes of the
    anisotropic phases. An image one voxel thick is a section of the plane, its cracks
    normal to it."""

    #: The passes that clip the flow of the lower bound, at most, and their relaxation
    PASSES = 30
    RELAXATION = 1.9

    def __init__(self, image, toughness, *, interfaces=None, grains=None, orientations=None):
        super().__init__(image, toughness, interfaces, grains, orientations, wrap=True)
        if not self.image.periodic:
            log.info("crack energy: the image is treated as the cell of a periodic medium")
        spacing = np.asarray(self.image.spacing, dtype=float)
        self._inv = spacing.min() / spacing
        self._poisson = _Poisson(self.shape, self._inv)

    # -- the toughness along a normal --

    def mean(self, normal="x") -> float:
        """The mean of the toughness of the cracks of a ``normal`` over the voxels."""
        counts = np.bincount(self.mat.ravel(), minlength=len(self.semi))
        return float(counts @ self._along(_normal(normal)) / self.mat.size)

    def flat(self, axis="x") -> tuple[float, int]:
        """The energy of the best flat section normal to an ``axis``, and the layer of voxels
        it goes through."""
        n = _normal(axis)
        a = int(np.argmax(np.abs(n)))
        if abs(n[a]) < 1.0 - 1e-12:
            raise ValueError("flat: a section normal to an axis of the image")
        others = tuple(c for c in range(3) if c != a)
        layers = self._along(n)[self.mat].mean(axis=others)
        return float(layers.min()), int(np.argmin(layers))

    # -- the lower bound --

    def _weights(self, energy: float) -> np.ndarray:
        """The weight of the correction of the flow in each material: 1, less where its
        toughness is below half the effective one, 0 in the voids."""
        weight = np.minimum(self.semi.min(axis=1) / (0.5 * energy), 1.0) ** 2
        return weight / weight[self._used].max()

    def _solenoidal(self, q, weight, d, accuracy: float) -> int:
        """The flow ``q`` of the faces freed of its divergence, in place, by the least
        correction for the ``weight`` (none through the faces of the voids), to the
        ``accuracy`` (the root mean square of what is left, one voxel the unit; exact for an
        even weight). Returns the number of Poisson equations solved."""
        if np.ptp(weight[self._used]) == 0:
            _divergence(q, self._inv, d)
            _correct(q, self._poisson(d), self._inv, weight, self.mat)
            return 1
        x = np.zeros(self.shape)
        _correct(q, x, self._inv, weight, self.mat)  # (closes the faces of the voids)
        _divergence(q, self._inv, d)
        r = -d
        solid = weight[self.mat] > 0
        target = accuracy * math.sqrt(r.size)
        product = np.empty(self.shape)
        z = -self._poisson(r) * solid
        s, rz, steps = z.copy(), float(np.vdot(r, z)), 1
        while steps < 1000 and rz > 0 and math.sqrt(float(np.vdot(r, r))) > target:
            _weighted_laplacian(s, self._inv, weight, self.mat, product)
            alpha = rz / float(np.vdot(s, product))
            x += alpha * s
            r -= alpha * product
            z = -self._poisson(r) * solid
            rz, previous = float(np.vdot(r, z)), rz
            s *= rz / previous
            s += z
            steps += 1
        _correct(q, x, self._inv, weight, self.mat)
        return steps

    def _pierced(self, normal) -> bool:
        """Whether the voids alone cut the cell: no flow along ``normal`` goes through the
        solid (that closest to the uniform flow has no mean)."""
        if not self.void[self._used].any():
            return False
        q = np.empty((*self.shape, 3))
        q[...] = normal
        self._solenoidal(q, np.where(self.void, 0.0, 1.0), np.empty(self.shape), 1e-9)
        return float(q.reshape(-1, 3).mean(axis=0) @ normal) < 1e-6

    def _admissible(self, w, r, normal, energy, upper, tol, accuracy, q, d) -> tuple[float, int]:
        """A lower bound from the flow of the iterations (left in ``q``, admissible once
        divided by its excess), and the Poisson equations that it took."""
        weight = self._weights(energy)
        _gather(w, r, True, q)
        best, cost = 0.0, 0
        for _ in range(self.PASSES):
            cost += self._solenoidal(q, weight, d, accuracy * energy)
            excess, mean = _excess(q, self.mat, self.turn, self.semi, self.isotropic, self.void)
            value = float(mean @ normal)
            lower = value / excess if excess > 0 else 0.0
            gain, best = lower - best, max(best, lower)
            # the passes keep the flow and remove its excess: worth it if the flow suffices
            if upper - best <= tol * upper or value < (1.0 - tol) * upper:
                break
            if gain < 0.02 * (upper - best):
                break
            if self._scratch is None:
                self._scratch = np.empty((*self.shape, 6))
            _clip(q, self._scratch, self.mat, self.turn, self.semi, self.isotropic,
                  self.RELAXATION)  # fmt: skip
            _gather(self._scratch, self._scratch, False, q)
        return best, cost

    # -- the solver --

    @staticmethod
    def _balance(gap: float, excess: float, penalty: float) -> float:
        """The factor of the next ``penalty`` (over ``E / N``): larger when the field lags
        behind (the ``gap`` between its energy and the flow), smaller when the flow does (its
        ``excess`` over the toughness), within a band of :data:`BALANCE`."""
        ratio = gap / max(excess, 1e-7)
        if 1.0 / BALANCE <= ratio <= BALANCE:
            return 1.0
        factor = math.sqrt(ratio / BALANCE if ratio > BALANCE else ratio * BALANCE)
        factor = min(max(factor, 0.5), 2.0)
        factor = min(max(factor, 1.0 / penalty), 64.0 / penalty)
        return factor if abs(factor - 1.0) > 0.1 else 1.0

    @settings.without_blas_threads
    def solve(self, normal="x", *, tol: float = 1e-3, maxiter: int = 10000,
              fields: bool = False) -> CrackEnergy:  # fmt: skip
        """The effective crack energy along ``normal`` (an axis ``"x"``, ``"y"``, ``"z"``, or a
        vector), its bounds within ``tol`` of each other (relative). An image periodic along
        its axes takes any normal: the cracks of an oblique one go through the cell several
        times. Past ``maxiter`` iterations the bounds reached are returned
        (``converged`` False), with a warning."""
        started = time.perf_counter()
        if not 0 < tol < 1:
            raise ValueError("tol: the relative width of the bounds, between 0 and 1")
        n = _normal(normal)
        axis = int(np.argmax(np.abs(n)))
        flat = self.flat(n)[0] if abs(n[axis]) > 1.0 - 1e-12 else None
        mean = self.mean(n)
        upper = mean if flat is None else min(mean, flat)
        if upper <= 1e-14 * self.semi.max():  # a section through the voids alone
            return CrackEnergy(n, 0.0, 0.0, mean, 0.0, flat, seconds=time.perf_counter() - started)
        if self._pierced(n):
            return CrackEnergy(n, 0.0, 0.0, mean, 0.0, flat, seconds=time.perf_counter() - started)
        self._scratch = None
        voxels = 1.0 / float(np.linalg.norm(n * self._inv / np.array(self.shape)))
        tables = (self.mat, self.turn, self.semi, self.isotropic)
        # the largest flow of each material along n, G^2 n / |G n|, and a uniform field
        rho = PENALTY * upper / voxels
        along = np.maximum(self._along(n), 1e-300)[:, None]
        start = np.einsum("mai,ma->mi", self.turn, self.semi**2 * (self.turn @ n) / along)
        w, r = np.empty((*self.shape, 6)), np.empty((*self.shape, 6))
        for c in range(6):
            w[..., c] = _R2 * (start[self.mat, c % 3] + rho * n[c % 3])
            r[..., c] = _R2 * (start[self.mat, c % 3] - rho * n[c % 3])
        q, d = np.empty((*self.shape, 3)), np.empty(self.shape)
        lower, check, converged, flow, gaps = 0.0, 0, False, None, []
        even = np.ones(len(self.semi))
        accuracy = 0.01 * tol / voxels
        for iteration in range(1, maxiter + 1):
            checkpoint()
            _gather(w, r, False, q)
            _divergence(q, self._inv, d)
            sums = _update(w, r, q, self._poisson(d), rho * n, self._inv, rho, DAMPING, *tables)
            # the energy of the field, an upper bound, and the flow, which tend to each other
            energy, flux = float(sums[0]), float(sums[1:4] @ n)
            upper = min(upper, energy)
            agree = abs(energy - flux) <= 0.5 * tol * energy and iteration >= check
            if agree or iteration == maxiter:
                bound, cost = self._admissible(w, r, n, flux, energy, tol, accuracy, q, d)
                if bound > lower:
                    lower = min(bound, upper)
                    if fields:
                        flow = self._centred(q)
                log.debug("crack energy: %d iterations, %.6g to %.6g (%d Poisson equations for "
                          "the bound)", iteration, lower, energy, cost)  # fmt: skip
                if energy - lower <= tol * energy:
                    converged = True
                    break
                check = iteration + max(25, cost // 2)
            gaps.append(abs(energy - flux) / energy)
            if iteration % 25 == 0:
                _gather(w, r, True, q)
                self._solenoidal(q, even, d, 0.0)
                excess, _ = _excess(q, *tables, self.void)
                scale = max(flux, 1e-3 * upper) / voxels
                factor = self._balance(max(gaps), excess - 1.0, rho / scale)
                gaps.clear()
                if factor != 1.0:
                    _rescale(w, r, factor)
                    rho *= factor
        if not converged:
            log.warning("crack energy: bounds %.6g and %.6g after %d iterations (relative gap "
                        "%.2g, asked %.2g)", lower, upper, iteration, (upper - lower) / upper,
                        tol)  # fmt: skip
        # the field of the crack
        _gather(w, r, False, q)
        _divergence(q, self._inv, d)
        density = np.empty(self.shape, dtype=np.float32)
        sums = _density(q, self._poisson(d), r, rho * n, self._inv, rho, *tables, density)
        self._scratch = None
        area, energies = sums[0::2], sums[1::2]
        total = float(energies.sum())
        upper = min(upper, total)
        lower = min(lower, upper)  # (round-off)
        shares = {}
        for i, p in enumerate(self.phases):
            of = (self.phase == i) & ~self.edge & ~self.void
            if not of.any():
                continue
            shares[p] = {"area": float(area[of].sum()), "energy": float(energies[of].sum() / total)}
        if self.edge.any():
            shares["interfaces"] = {"area": float(area[self.edge].sum()),
                                    "energy": float(energies[self.edge].sum() / total)}  # fmt: skip
        crack = self.image.with_data(density, name="crack")
        total_area = float(area[~self.void].sum())
        return CrackEnergy(n, lower, upper, mean, total_area, flat, shares, iteration,
                           converged, time.perf_counter() - started, crack, flow)  # fmt: skip

    def _centred(self, q) -> np.ndarray:
        """The flow of the faces at the centres of the voxels, divided by its excess."""
        excess, _ = _excess(q, self.mat, self.turn, self.semi, self.isotropic, self.void)
        centred = [0.5 * (q[..., c] + np.roll(q[..., c], 1, axis=c)) for c in range(3)]
        return (np.stack(centred, axis=-1) / max(excess, 1e-300)).astype(np.float32)

    def rose(self, angles=ROSE, plane: str = "xy", **options) -> list[CrackEnergy]:
        """The crack energies of the normals at ``angles`` (degrees) in a ``plane`` of two axes,
        from the first (:data:`ROSE`: every 15 degrees; the energy is the same for ``n`` and
        ``-n``), with the options of :meth:`solve`."""
        return [self.solve(n, **options) for n in _in_plane(angles, plane).values()]


def effective_crack_energy(image, toughness, normals=None, *, interfaces=None, grains=None,
                           orientations=None, **options) -> dict[str, CrackEnergy]:  # fmt: skip
    """The effective crack energies of an image along ``normals``: axes, vectors, or a dict
    of them by name; by default the axes along which it has more than one voxel. Returns
    ``{"x": CrackEnergy, ...}``, the vectors of a list named by their number (``"n1"``...).
    See :class:`CrackEnergyProblem`, and its :meth:`~CrackEnergyProblem.solve` for the
    ``options``."""
    problem = CrackEnergyProblem(image, toughness, interfaces=interfaces, grains=grains,
                                 orientations=orientations)  # fmt: skip
    if normals is None:
        normals = [a for a, n in zip("xyz", problem.shape, strict=True) if n > 1] or ["x"]
    return {name: problem.solve(n, **options) for name, n in _named_normals(normals).items()}


# --- the property of the homogenization ----------------------------------------------------

#: The options of the property ``crack_energy`` (:func:`crack_energy_options`)
OPTIONS = ("toughness", "interfaces", "normals", "angles", "plane", "tolerance", "max_iterations")
#: Its results for each normal, and those of all of them
ENTRIES = ("energy", "lower", "upper", "mean", "area")


def _named_normals(normals) -> dict[str, np.ndarray]:
    """The unit normals by name: the axes by theirs, the vectors of a list ``n1``, ``n2``..."""
    if isinstance(normals, dict):
        return {str(name): _normal(v) for name, v in normals.items()}
    if isinstance(normals, str) or all(isinstance(v, (int, float)) for v in normals):
        normals = [normals]  # (one axis, one vector)
    return {v if isinstance(v, str) else f"n{i + 1}": _normal(v) for i, v in enumerate(normals)}


def toughness_options(options, name: str, known) -> tuple:
    """The ``toughness`` of the phases and of their ``interfaces``, as :class:`CrackEnergyProblem`
    takes them, in the options of the property ``name``, checked, whose names are ``known``."""
    if not isinstance(options, dict) or "toughness" not in options:
        raise ValueError(f"{name}: a mapping of its options, at least the 'toughness' of the "
                         "phases")  # fmt: skip
    unknown = sorted(set(options) - set(known))
    if unknown:
        raise ValueError(f"{name}: unknown options {unknown}; use {list(known)}")
    toughness = options["toughness"]
    if isinstance(toughness, dict):
        try:
            toughness = {int(p): v for p, v in toughness.items()}
        except (TypeError, ValueError):
            raise ValueError(f"{name}.toughness: by phase (integers)") from None
    values = toughness if isinstance(toughness, dict) else {0: toughness}
    for phase, value in values.items():
        _principal(value, phase)
    interfaces = options.get("interfaces")
    _interface_table(interfaces, tuple(values))
    return toughness, interfaces


def with_voids(image, toughness, voids):
    """The ``toughness`` of the phases of an image, 0 for those of ``voids`` unless given."""
    if not voids:
        return toughness
    if not isinstance(toughness, dict):
        toughness = dict.fromkeys((int(p) for p in np.unique(image.data)), toughness)
        toughness.update(dict.fromkeys(voids, 0.0))
    return {**dict.fromkeys(voids, 0.0), **toughness}


def crack_energy_options(options) -> dict:
    """The options of the property ``crack_energy`` of the homogenization, checked:
    ``toughness`` and ``interfaces`` as :class:`CrackEnergyProblem` takes them, the
    ``normals`` of the cracks (axes or vectors; default the three axes) and those at the
    ``angles`` (degrees) in the ``plane`` (default ``"xy"``) from its first axis, the
    ``tolerance`` of the bounds (relative, default 1e-3) and the ``max_iterations``."""
    toughness, interfaces = toughness_options(options, "crack_energy", OPTIONS)
    normals, angles = options.get("normals"), options.get("angles")
    if normals is None and angles is None:
        normals = ["x", "y", "z"]
    named = _named_normals(normals) if normals is not None else {}
    if angles is not None:
        plane = str(options.get("plane", "xy"))
        turned = _in_plane(np.atleast_1d(np.asarray(angles, dtype=float)), plane)
        named.update({f"{plane}{angle:g}": n for angle, n in turned.items()})
    elif "plane" in options:
        raise ValueError("crack_energy.plane: that of the 'angles' of the normals")
    tol = float(options.get("tolerance", 1e-3))
    if not 0.0 < tol < 1.0:
        raise ValueError("crack_energy.tolerance: the relative width of the bounds, in (0, 1)")
    maxiter = int(options.get("max_iterations", 10000))
    if maxiter < 1:
        raise ValueError("crack_energy.max_iterations: a positive integer")
    return {"toughness": toughness, "interfaces": interfaces, "normals": named, "tol": tol,
            "maxiter": maxiter}  # fmt: skip


def needs_grains(options) -> bool:
    """Whether a property with these options (``crack_energy``, ``crack_front``) needs the labels
    and the orientations of the grains: the toughness of a phase is anisotropic, or that of the
    grain boundaries is given."""
    toughness, interfaces = options["toughness"], options.get("interfaces")
    values = toughness.values() if isinstance(toughness, dict) else (toughness,)
    return (any(np.ptp(_principal(v, 0)[0]) > 0 for v in values)
            or (isinstance(interfaces, dict) and "grains" in interfaces))  # fmt: skip


def crack_entry_names(options) -> tuple[str, ...]:
    """The names of the scalar results of :func:`run_crack_energy` with these options:
    ``energy_x``, ``lower_x``..., ``mean``, ``anisotropy``."""
    names = crack_energy_options(options)["normals"]
    return (*(f"{entry}_{name}" for name in names for entry in ENTRIES), "energy", "anisotropy")


def run_crack_energy(image, options, *, voids=(), grains=None, orientations=None) -> dict:
    """The property ``crack_energy`` of a voxel image: the effective crack energies along the
    normals of its ``options`` (:func:`crack_energy_options`), the toughness of the phases
    ``voids`` 0 unless given. For each normal ``n``, ``energy_n`` (within ``lower_n`` and
    ``upper_n``), ``mean_n`` (the mean toughness, that of a crack that does not choose its
    way) and ``area_n``; the ``energy`` averaged over the normals and their ``anisotropy``,
    the largest over the smallest; and ``cracks``, the :class:`CrackEnergy` of each."""
    if not isinstance(image, VoxelImage):
        raise ValueError("crack_energy: a voxel image (periodic conditions)")
    chosen = crack_energy_options(options)
    toughness = with_voids(image, chosen["toughness"], voids)
    cracks = effective_crack_energy(
        image, toughness, chosen["normals"], interfaces=chosen["interfaces"], grains=grains,
        orientations=orientations, tol=chosen["tol"], maxiter=chosen["maxiter"],
    )  # fmt: skip
    out: dict = {}
    for name, crack in cracks.items():
        out.update({f"{entry}_{name}": float(getattr(crack, entry)) for entry in ENTRIES})
    energies = [crack.energy for crack in cracks.values()]
    out["energy"] = float(np.mean(energies))
    out["anisotropy"] = float(max(energies) / min(energies)) if min(energies) > 0 else math.inf
    out["cracks"] = cracks
    return out


# --- the minimal cut of a graph: an independent check --------------------------------------


def _edges(neighbours: int) -> tuple[np.ndarray, np.ndarray]:
    """The edges of a voxel to half its ``neighbours`` (6, 18 or 26), and the weights for
    which the edges that a plane cuts measure its area best in the worst direction (Boykov &
    Kolmogorov 2003: a metric of cuts)."""
    from scipy.optimize import linprog

    from morphogen.orientations import half_sphere

    reach = {6: 1, 18: 2, 26: 3}
    if neighbours not in reach:
        raise ValueError("neighbours: 6, 18 or 26")
    steps = np.array([e for e in np.ndindex(3, 3, 3)]) - 1
    edges = np.array([e for e in steps if tuple(e) > (0, 0, 0)
                      and np.abs(e).sum() <= reach[neighbours]])  # fmt: skip
    normals = np.concatenate([half_sphere(24)[0], np.eye(3),
                              edges / np.linalg.norm(edges, axis=1)[:, None]])  # fmt: skip
    kind = np.abs(edges).sum(axis=1) - 1
    kinds, kind = np.unique(kind, return_inverse=True)
    crossed = np.abs(normals @ edges.T)
    areas = np.stack([crossed[:, kind == k].sum(axis=1) for k in range(len(kinds))], axis=1)
    one = np.ones((len(normals), 1))
    found = linprog(np.append(np.zeros(len(kinds)), 1.0),
                    A_ub=np.block([[areas, -one], [-areas, -one]]),
                    b_ub=np.concatenate([one, -one]).ravel())  # fmt: skip
    return edges, found.x[:-1][kind]


def graph_cut_energy(image, toughness, axis="x", *, neighbours: int = 26) -> float:
    """The least energy of a crack normal to ``axis`` as the minimal cut of a graph (Boykov &
    Kolmogorov 2003), by the combinatorial maximum flow of SciPy: a check of
    :class:`CrackEnergyProblem` by a method that shares nothing with it, for isotropic
    phases, on small cells of cubic voxels.

    Each voxel is a node, joined to its ``neighbours`` (6, 18 or 26) by edges that cost the
    mean toughness of their ends; a plane normal to the axis costs its exact energy. The area
    of a tilted crack depends on its direction on such a graph, up to 27 %, 7 % and 4 % for 6,
    18 and 26 neighbours: its cracks prefer some directions, on any grid, which is what the
    continuous flow avoids. The crack does not leave the period centred on the best flat
    section."""
    from scipy import sparse
    from scipy.sparse.csgraph import maximum_flow

    problem = CrackEnergyProblem(image, toughness)
    if not problem.isotropic.all():
        raise ValueError("graph_cut_energy: isotropic phases")
    if np.ptp(problem.image.spacing) > 1e-9 * max(problem.image.spacing):
        raise ValueError("graph_cut_energy: cubic voxels")
    a = int(np.argmax(np.abs(_normal(axis))))
    best, layer = problem.flat(axis)
    if best == 0:
        return 0.0
    gamma = np.moveaxis(problem.semi[problem.mat, 0], a, 0)
    # one period, its first layer repeated at its end, the best flat section in the middle
    gamma = np.roll(gamma, len(gamma) // 2 - layer, axis=0)
    gamma = np.concatenate([gamma, gamma[:1]])
    layers, ny, nz = gamma.shape
    edges, weights = _edges(neighbours)
    weights = weights / (weights @ np.abs(edges[:, 0]))  # a plane normal to the axis: exact
    scale = 5e8 / (best * ny * nz)
    nodes = np.arange(gamma.size).reshape(gamma.shape)
    i, j, k = np.indices(gamma.shape)
    heads, tails, costs = [], [], []
    for (ei, ej, ek), weight in zip(edges, weights, strict=True):
        if weight <= 0:
            continue
        inside = (i + ei >= 0) & (i + ei < layers)
        target = (np.clip(i + ei, 0, layers - 1), (j + ej) % ny, (k + ek) % nz)
        heads.append(nodes[inside])
        tails.append(nodes[target][inside])
        costs.append(0.5 * weight * scale * (gamma + gamma[target])[inside])
    heads, tails = np.concatenate(heads), np.concatenate(tails)
    costs = np.concatenate(costs)
    source, sink = gamma.size, gamma.size + 1
    first, last = nodes[0].ravel(), nodes[-1].ravel()
    ends = np.full(first.size, 1e9)
    rows = np.concatenate([heads, tails, np.full(first.size, source), last])
    columns = np.concatenate([tails, heads, first, np.full(last.size, sink)])
    capacity = sparse.csr_matrix(
        (np.concatenate([costs, costs, ends, ends]), (rows, columns)), shape=(sink + 1, sink + 1)
    )
    capacity.data = np.minimum(np.rint(capacity.data), 1e9).astype(np.int32)
    return float(maximum_flow(capacity, source, sink).flow_value / scale / (ny * nz))
