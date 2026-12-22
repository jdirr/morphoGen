"""Guaranteed bounds of the effective conductivity tensor of a periodic voxel medium, by a
primal (temperature) and a dual (flux) variational principle, each evaluated exactly on a
conforming discretization.

The effective conductivity ``K*`` of a periodic cell ``Y`` of conductivity ``K(x)`` (a
symmetric positive definite tensor; ``R = K^-1`` its resistivity) and its inverse are the
minima of two energies (Hill 1963), over the periodic fluctuations ``phi`` of the
temperature and over the periodic fluxes ``q`` free of divergence of mean ``Q``:

    G . K* G = min <(G + grad phi) . K (G + grad phi)>,     Q . K*^-1 Q = min <q . R q>.

Any admissible field gives an upper bound of the first and of the second, whatever its
distance to the minimum. The voxels carry a field of each kind on which the integrals are
exact:

* **the primal field** is trilinear (Q1) on the voxels, nodal on the periodic grid of their
  corners, as in the FFT solver of voxel images (:mod:`morphogen.homogenization.fft`); the
  conductivity is constant in each voxel and the 2 x 2 x 2 Gauss points integrate the
  products of the gradients exactly. The fields ``phi_i`` of the three gradients ``G = e_i``
  give ``U_ij = <(e_i + grad phi_i) . K (e_j + grad phi_j)>``; the field ``sum G_i phi_i``
  is admissible for any ``G``, so ``K* <= U`` in the order of Loewner (``U - K*`` positive
  semidefinite).
* **the dual field** is ``q = Q + curl A``, ``A`` in the lowest-order edge space of
  Nedelec (1980) on the periodic grid: one value per edge of the voxels (the grid of Yee),
  its curl one value per face, constant over the face (``(curl A)_x`` on the face
  ``(i, j + 1/2, k + 1/2)`` is ``[A_z(i, j + 1, k + 1/2) - A_z(i, j, k + 1/2)] / h_y -
  [A_y(i, j + 1/2, k + 1) - A_y(i, j + 1/2, k)] / h_z``, and cyclically). In each voxel the
  flux is the field of Raviart & Thomas (1977) of lowest order: ``q_x`` linear in ``x``
  between its values on the two faces normal to ``x``, constant in ``y`` and ``z``. Its
  divergence is that of the discrete curl, zero identically, and its normal component is
  continuous across the faces: ``q`` is free of divergence in the whole periodic cell, and
  its mean is ``Q``, for ANY ``A``. Its complementary energy in a voxel of resistivity ``R``
  is exact: ``h_x h_y h_z [sum_a R_aa (m_a^2 + m_a p_a + p_a^2) / 3 + sum_{a != b} R_ab
  qb_a qb_b]``, ``m_a`` and ``p_a`` its values on the faces normal to ``a`` and ``qb_a =
  (m_a + p_a) / 2``. The fluxes ``q_i`` of ``Q = e_i`` give ``V_ij = <q_i . R q_j>`` and
  ``K* >= V^-1``.

Both are minimized by conjugate gradients without assembling a matrix (compiled kernels of
the periodic operators, on threads, or on the calling thread while other processes keep the
cores busy: the same result), preconditioned by the inverse of the operator of a homogeneous
medium, diagonal in Fourier space: the conductivity ``<K>`` for the primal field (the
periodic Q1 Laplacian), the resistivity ``<R>`` for the dual one (``curl^T M curl``, ``M``
the mass of the fluxes: a 3 x 3 block per frequency, singular along the discrete gradients,
the kernel of the curl, which a term ``gamma d d^H`` fills without changing its action on
the residuals, all orthogonal to that kernel). The iterations stop when an iteration lowers
the energy by less than ``tol`` times it, or after ``maxiter``; the three fields of each
principle then enter the bound through their best combination (the minimum of the energy
over the span of the computed fields, a 3 x 3 problem: never above the means ``<K>`` and
``<R>``), and the bounds are the energies of these fields, evaluated exactly: an
unconverged solve gives looser bounds, never wrong ones (up to the round-off of the sums).
After zero iterations they are the bounds of Wiener, ``<R>^-1 <= K* <= <K>``.

Refining the voxels in 2 x 2 x 2 voxels of the same conductivity (the same medium) nests
the Q1, Nedelec and Raviart-Thomas spaces: the upper bound decreases and the lower one
increases. A laminate whose layers are voxels, and a homogeneous medium, are exact for both.
A voxel of zero conductivity (a void, an insulator) admits no flux; the dual field is not
constrained to vanish in it, and the lower bound is then zero (the upper one holds).

**The true geometry, finer than the voxels.** When the true medium is finer than the
voxels (a phase image coarsened by a factor ``s``, or a model sampled at ``s^3`` points per
voxel), the inner medium gives each voxel the smallest conductivity of the phases present
in it and the outer medium the largest (:func:`inner_outer`; for anisotropic phases, a
voxel of one phase keeps its tensor and a voxel of several phases takes the extreme
principal value of them, times the identity). Pointwise ``K_in <= K <= K_out``, so ``K*_in
<= K* <= K*_out`` and ``V^-1(K_in) <= K* <= U(K_out)``: guaranteed bounds of the fine
medium, computed on the coarse grid (:func:`guaranteed_conductivity`). For the continuous
geometry of a model they hold when every phase that meets a voxel is seen by at least one
of its sub-samples (the centres of the voxels of the fine grid): a feature that slips
between them (a layer thinner than their spacing, a small particle, the tip of an inclusion
within a voxel) is not counted, and can then break them.

References: R. Hill, J. Mech. Phys. Solids 11 (1963) 357; Z. Hashin, S. Shtrikman, J.
Appl. Phys. 33 (1962) 3125; P.-A. Raviart, J.-M. Thomas, Lecture Notes in Mathematics 606
(1977) 292; J.-C. Nedelec, Numer. Math. 35 (1980) 315.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numba
import numpy as np
from scipy import fft as sfft

from morphogen import settings
from morphogen._jit import njit, prange
from morphogen._utils import as_triplet
from morphogen.homogenization import kernels
from morphogen.homogenization.amg import Pace, crowded
from morphogen.homogenization.elements import hex_element
from morphogen.homogenization.fft import FourierPreconditioner
from morphogen.homogenization.materials import Material, material_table, transport_physics
from morphogen.homogenization.solvers import dot, norm
from morphogen.image import VoxelImage
from morphogen.stopping import checkpoint

__all__ = [
    "SIDES",
    "ConductivityBounds",
    "conductivity_bounds",
    "guaranteed_conductivity",
    "inner_outer",
]

log = logging.getLogger("morphogen")

#: The bounds that :func:`conductivity_bounds` computes: both, or one of them (the other is
#: then that of Wiener, the mean of the conductivity or the inverse of that of the
#: resistivity, which costs nothing)
SIDES = ("both", "lower", "upper")

_CORNERS = kernels.CORNERS
_CORNER_INDEX = kernels.CORNER_INDEX


# -- the compiled kernels --------------------------------------------------------------------
#
# Each kernel runs its outer loop on threads, or on the calling thread alone (``threads``):
# where other processes keep the cores busy, a parallel region waits for a core for each of
# its threads, and the calling thread is then the faster by far (see
# :class:`~morphogen.homogenization.amg.Pace`). Both ways give the same result to the bit.
# The kernels hold no array expression (nor ``np.zeros``): in a kernel with parallel loops,
# each would be a parallel region of its own, even on the calling thread.


# -- the primal field: trilinear temperatures on the periodic grid of the corners ----------


@njit(inline="always")
def _q1_apply_column(n1, n2, n3, group, ktab, nonzero, iso, ref, kth, x, out, ij):
    """The nodes ``(i, j, :)`` of :func:`_q1_apply` (``ij = i n2 + j``)."""
    n_loads = x.shape[0]
    i = ij // n2
    j = ij - i * n2
    row = np.empty(8)
    node = np.empty(8, dtype=np.int64)
    acc = np.empty(n_loads)
    for k in range(n3):
        for ll in range(n_loads):
            acc[ll] = 0.0
        for a in range(2):
            ei = i - a
            if ei < 0:
                ei += n1
            for b in range(2):
                ej = j - b
                if ej < 0:
                    ej += n2
                for c in range(2):
                    ek = k - c
                    if ek < 0:
                        ek += n3
                    g = group[(ei * n2 + ej) * n3 + ek]
                    if not nonzero[g]:
                        continue
                    ln = _CORNER_INDEX[a, b, c]
                    if iso:
                        kk = ktab[g, 0, 0]
                        for q in range(8):
                            row[q] = kk * kth[ln, q]
                    else:
                        for q in range(8):
                            s = 0.0
                            for p1 in range(3):
                                for p2 in range(3):
                                    s += ktab[g, p1, p2] * ref[p1, p2, ln, q]
                            row[q] = s
                    for q in range(8):
                        qi = ei + _CORNERS[q, 0]
                        if qi == n1:
                            qi = 0
                        qj = ej + _CORNERS[q, 1]
                        if qj == n2:
                            qj = 0
                        qk = ek + _CORNERS[q, 2]
                        if qk == n3:
                            qk = 0
                        node[q] = (qi * n2 + qj) * n3 + qk
                    for ll in range(n_loads):
                        s = 0.0
                        for q in range(8):
                            s += row[q] * x[ll, node[q]]
                        acc[ll] += s
        n = (i * n2 + j) * n3 + k
        for ll in range(n_loads):
            out[ll, n] = acc[ll]


@njit(parallel=True, cache=True)
def _q1_apply(n1, n2, n3, group, ktab, nonzero, iso, ref, kth, x, out, threads):
    """``out[l] = A x[l]``: the periodic operator of the trilinear elements, assembled node by
    node (each node gathers the rows of the 8 voxels around it: no atomics). ``ktab[g]``: the
    conductivity of the voxels of ``group`` g; ``ref[p, q]``: the integrals of ``dN_a/dx_p
    dN_b/dx_q`` over a voxel, ``kth`` their trace (the element of a unit conductivity)."""
    if threads:
        for ij in prange(n1 * n2):
            _q1_apply_column(n1, n2, n3, group, ktab, nonzero, iso, ref, kth, x, out, ij)
    else:
        for ij in range(n1 * n2):
            _q1_apply_column(n1, n2, n3, group, ktab, nonzero, iso, ref, kth, x, out, ij)


@njit(inline="always")
def _q1_load_column(n1, n2, n3, group, ktab, s, grads, out, ij):
    """The nodes ``(i, j, :)`` of :func:`_q1_load`."""
    n_loads = grads.shape[0]
    i = ij // n2
    j = ij - i * n2
    acc = np.empty(n_loads)
    for k in range(n3):
        for ll in range(n_loads):
            acc[ll] = 0.0
        for a in range(2):
            ei = i - a
            if ei < 0:
                ei += n1
            for b in range(2):
                ej = j - b
                if ej < 0:
                    ej += n2
                for c in range(2):
                    ek = k - c
                    if ek < 0:
                        ek += n3
                    g = group[(ei * n2 + ej) * n3 + ek]
                    ln = _CORNER_INDEX[a, b, c]
                    for ll in range(n_loads):
                        t = 0.0
                        for p1 in range(3):
                            kg = (ktab[g, p1, 0] * grads[ll, 0] + ktab[g, p1, 1] * grads[ll, 1]
                                  + ktab[g, p1, 2] * grads[ll, 2])  # fmt: skip
                            t += kg * s[p1, ln]
                        acc[ll] -= t
        n = (i * n2 + j) * n3 + k
        for ll in range(n_loads):
            out[ll, n] = acc[ll]


@njit(parallel=True, cache=True)
def _q1_load(n1, n2, n3, group, ktab, s, grads, out, threads):
    """``out[l] = -sum_e int grad N . K_e grads[l]``: the loads of the macroscopic gradients
    (``s[p, a]``: the integral of ``dN_a/dx_p`` over a voxel)."""
    if threads:
        for ij in prange(n1 * n2):
            _q1_load_column(n1, n2, n3, group, ktab, s, grads, out, ij)
    else:
        for ij in range(n1 * n2):
            _q1_load_column(n1, n2, n3, group, ktab, s, grads, out, ij)


@njit(inline="always")
def _q1_gram_plane(n1, n2, n3, group, ktab, gg, weight, phi, macro, coef, acc, i):
    """The voxels ``(i, :, :)`` of :func:`_q1_gram`: their sums in ``acc``."""
    n_f = macro.shape[0]
    n_loads = phi.shape[0]
    for a in range(n_f):
        for b in range(n_f):
            acc[a, b] = 0.0
    vals = np.empty((n_loads, 8))
    grad = np.empty((n_loads, 3))
    f = np.empty((n_f, 3))
    kf = np.empty((n_f, 3))
    node = np.empty(8, dtype=np.int64)
    for j in range(n2):
        for k in range(n3):
            g = group[(i * n2 + j) * n3 + k]
            for q in range(8):
                qi = i + _CORNERS[q, 0]
                if qi == n1:
                    qi = 0
                qj = j + _CORNERS[q, 1]
                if qj == n2:
                    qj = 0
                qk = k + _CORNERS[q, 2]
                if qk == n3:
                    qk = 0
                node[q] = (qi * n2 + qj) * n3 + qk
            for ll in range(n_loads):
                for q in range(8):
                    vals[ll, q] = phi[ll, node[q]]
            for gp in range(8):
                for ll in range(n_loads):
                    for d in range(3):
                        s = 0.0
                        for q in range(8):
                            s += gg[gp, d, q] * vals[ll, q]
                        grad[ll, d] = s
                for a in range(n_f):
                    for d in range(3):
                        s = macro[a, d]
                        for ll in range(n_loads):
                            s += coef[a, ll] * grad[ll, d]
                        f[a, d] = s
                for a in range(n_f):
                    for d in range(3):
                        kf[a, d] = (ktab[g, d, 0] * f[a, 0] + ktab[g, d, 1] * f[a, 1]
                                    + ktab[g, d, 2] * f[a, 2])  # fmt: skip
                for a in range(n_f):
                    for b in range(a, n_f):
                        acc[a, b] += weight * (f[a, 0] * kf[b, 0] + f[a, 1] * kf[b, 1]
                                               + f[a, 2] * kf[b, 2])  # fmt: skip


@njit(cache=True)
def _symmetric_sum(partial):
    """The sum over ``i`` of the upper triangles of ``partial[i]``, in order, made
    symmetric (a kernel of its own: in a parallel kernel, an array expression is a
    parallel region, which waits for cores where they are crowded)."""
    n_f = partial.shape[1]
    out = np.empty((n_f, n_f))
    for a in range(n_f):
        for b in range(a, n_f):
            s = 0.0
            for i in range(partial.shape[0]):
                s += partial[i, a, b]
            out[a, b] = s
            out[b, a] = s
    return out


@njit(parallel=True, cache=True)
def _q1_gram(n1, n2, n3, group, ktab, gg, weight, phi, macro, coef, threads):
    """The sums over the voxels of ``int f_a . K f_b`` (exact: 2 x 2 x 2 Gauss points) for
    the gradients ``f_a = macro[a] + sum_l coef[a, l] grad phi_l`` of trilinear fields."""
    partial = np.empty((n1, macro.shape[0], macro.shape[0]))
    if threads:
        for i in prange(n1):
            _q1_gram_plane(n1, n2, n3, group, ktab, gg, weight, phi, macro, coef, partial[i], i)
    else:
        for i in range(n1):
            _q1_gram_plane(n1, n2, n3, group, ktab, gg, weight, phi, macro, coef, partial[i], i)
    return _symmetric_sum(partial)


# -- the dual field: fluxes of Raviart and Thomas, curls of edge fields of Nedelec ---------


@njit(inline="always")
def _curl_plane(n1, n2, n3, h, a, q, i):
    """The faces ``(i, :, :)`` of :func:`_curl`."""
    hx, hy, hz = h[0], h[1], h[2]
    ip = i + 1 if i + 1 < n1 else 0
    for ll in range(a.shape[0]):
        al = a[ll]
        ql = q[ll]
        for j in range(n2):
            jp = j + 1 if j + 1 < n2 else 0
            for k in range(n3):
                kp = k + 1 if k + 1 < n3 else 0
                ax, ay, az = al[0, i, j, k], al[1, i, j, k], al[2, i, j, k]
                ql[0, i, j, k] = (al[2, i, jp, k] - az) / hy - (al[1, i, j, kp] - ay) / hz
                ql[1, i, j, k] = (al[0, i, j, kp] - ax) / hz - (al[2, ip, j, k] - az) / hx
                ql[2, i, j, k] = (al[1, ip, j, k] - ay) / hx - (al[0, i, jp, k] - ax) / hy


@njit(parallel=True, cache=True)
def _curl(n1, n2, n3, h, a, q, threads):
    """``q[l] = curl a[l]``: the edge fields ``a`` (loads x 3 x n1 x n2 x n3; ``a[l, 0, i, j,
    k]`` on the edge from node (i, j, k) along x) to the face fields ``q`` (``q[l, 0, i, j,
    k]`` on the face normal to x through node (i, j, k)), by forward differences."""
    if threads:
        for i in prange(n1):
            _curl_plane(n1, n2, n3, h, a, q, i)
    else:
        for i in range(n1):
            _curl_plane(n1, n2, n3, h, a, q, i)


@njit(inline="always")
def _curl_transpose_plane(n1, n2, n3, h, f, out, i):
    """The edges ``(i, :, :)`` of :func:`_curl_transpose`."""
    hx, hy, hz = h[0], h[1], h[2]
    im = i - 1 if i > 0 else n1 - 1
    for ll in range(f.shape[0]):
        fl = f[ll]
        ol = out[ll]
        for j in range(n2):
            jm = j - 1 if j > 0 else n2 - 1
            for k in range(n3):
                km = k - 1 if k > 0 else n3 - 1
                fx, fy, fz = fl[0, i, j, k], fl[1, i, j, k], fl[2, i, j, k]
                ol[0, i, j, k] = (fz - fl[2, i, jm, k]) / hy - (fy - fl[1, i, j, km]) / hz
                ol[1, i, j, k] = (fx - fl[0, i, j, km]) / hz - (fz - fl[2, im, j, k]) / hx
                ol[2, i, j, k] = (fy - fl[1, im, j, k]) / hx - (fx - fl[0, i, jm, k]) / hy


@njit(parallel=True, cache=True)
def _curl_transpose(n1, n2, n3, h, f, out, threads):
    """``out[l] = curl^T f[l]``: the transpose of :func:`_curl` (a curl by backward
    differences), face fields to edge fields."""
    if threads:
        for i in prange(n1):
            _curl_transpose_plane(n1, n2, n3, h, f, out, i)
    else:
        for i in range(n1):
            _curl_transpose_plane(n1, n2, n3, h, f, out, i)


@njit(inline="always")
def _rt0_mass_plane(n1, n2, n3, vol, group, rtab, iso, q, f, i):
    """The faces ``(i, :, :)`` of :func:`_rt0_mass`."""
    c6 = vol / 6.0
    c2 = vol / 2.0
    im = i - 1 if i > 0 else n1 - 1
    ip = i + 1 if i + 1 < n1 else 0
    for ll in range(q.shape[0]):
        ql = q[ll]
        for j in range(n2):
            jm = j - 1 if j > 0 else n2 - 1
            jp = j + 1 if j + 1 < n2 else 0
            for k in range(n3):
                km = k - 1 if k > 0 else n3 - 1
                kp = k + 1 if k + 1 < n3 else 0
                gv = group[(i * n2 + j) * n3 + k]  # the voxel of which they are - faces
                gx = group[(im * n2 + j) * n3 + k]  # that of which the x face is the +
                gy = group[(i * n2 + jm) * n3 + k]
                gz = group[(i * n2 + j) * n3 + km]
                qx = ql[0, i, j, k]
                qy = ql[1, i, j, k]
                qz = ql[2, i, j, k]
                fx = rtab[gv, 0, 0] * (2.0 * qx + ql[0, ip, j, k])
                fx += rtab[gx, 0, 0] * (ql[0, im, j, k] + 2.0 * qx)
                fy = rtab[gv, 1, 1] * (2.0 * qy + ql[1, i, jp, k])
                fy += rtab[gy, 1, 1] * (ql[1, i, jm, k] + 2.0 * qy)
                fz = rtab[gv, 2, 2] * (2.0 * qz + ql[2, i, j, kp])
                fz += rtab[gz, 2, 2] * (ql[2, i, j, km] + 2.0 * qz)
                fx *= c6
                fy *= c6
                fz *= c6
                if not iso:
                    # the mean fluxes of the voxel (i, j, k), then of the three others
                    bx = 0.5 * (qx + ql[0, ip, j, k])
                    by = 0.5 * (qy + ql[1, i, jp, k])
                    bz = 0.5 * (qz + ql[2, i, j, kp])
                    fx += c2 * (rtab[gv, 0, 1] * by + rtab[gv, 0, 2] * bz)
                    fy += c2 * (rtab[gv, 1, 0] * bx + rtab[gv, 1, 2] * bz)
                    fz += c2 * (rtab[gv, 2, 0] * bx + rtab[gv, 2, 1] * by)
                    by = 0.5 * (ql[1, im, j, k] + ql[1, im, jp, k])
                    bz = 0.5 * (ql[2, im, j, k] + ql[2, im, j, kp])
                    fx += c2 * (rtab[gx, 0, 1] * by + rtab[gx, 0, 2] * bz)
                    bx = 0.5 * (ql[0, i, jm, k] + ql[0, ip, jm, k])
                    bz = 0.5 * (ql[2, i, jm, k] + ql[2, i, jm, kp])
                    fy += c2 * (rtab[gy, 1, 0] * bx + rtab[gy, 1, 2] * bz)
                    bx = 0.5 * (ql[0, i, j, km] + ql[0, ip, j, km])
                    by = 0.5 * (ql[1, i, j, km] + ql[1, i, jp, km])
                    fz += c2 * (rtab[gz, 2, 0] * bx + rtab[gz, 2, 1] * by)
                f[ll, 0, i, j, k] = fx
                f[ll, 1, i, j, k] = fy
                f[ll, 2, i, j, k] = fz


@njit(parallel=True, cache=True)
def _rt0_mass(n1, n2, n3, vol, group, rtab, iso, q, f, threads):
    """``f[l] = M q[l]``: the mass of the fluxes of Raviart and Thomas, ``q . M q`` the sum
    over the voxels of their complementary energies ``int q . R q`` (``rtab[g]``: the
    resistivity of the voxels of ``group`` g). Each face gathers the two voxels it bounds."""
    if threads:
        for i in prange(n1):
            _rt0_mass_plane(n1, n2, n3, vol, group, rtab, iso, q, f, i)
    else:
        for i in range(n1):
            _rt0_mass_plane(n1, n2, n3, vol, group, rtab, iso, q, f, i)


@njit(inline="always")
def _rt0_gram_plane(n1, n2, n3, vol, group, rtab, z, macro, coef, acc, i):
    """The voxels ``(i, :, :)`` of :func:`_rt0_gram`: their sums in ``acc``."""
    n_f = macro.shape[0]
    n_loads = z.shape[0]
    for a in range(n_f):
        for b in range(n_f):
            acc[a, b] = 0.0
    ip = i + 1 if i + 1 < n1 else 0
    zm = np.empty((n_loads, 3))
    zp = np.empty((n_loads, 3))
    m = np.empty((n_f, 3))
    p = np.empty((n_f, 3))
    bar = np.empty((n_f, 3))
    for j in range(n2):
        jp = j + 1 if j + 1 < n2 else 0
        for k in range(n3):
            kp = k + 1 if k + 1 < n3 else 0
            g = group[(i * n2 + j) * n3 + k]
            for ll in range(n_loads):
                zm[ll, 0] = z[ll, 0, i, j, k]
                zp[ll, 0] = z[ll, 0, ip, j, k]
                zm[ll, 1] = z[ll, 1, i, j, k]
                zp[ll, 1] = z[ll, 1, i, jp, k]
                zm[ll, 2] = z[ll, 2, i, j, k]
                zp[ll, 2] = z[ll, 2, i, j, kp]
            for a in range(n_f):
                for d in range(3):
                    sm = macro[a, d]
                    sp = macro[a, d]
                    for ll in range(n_loads):
                        sm += coef[a, ll] * zm[ll, d]
                        sp += coef[a, ll] * zp[ll, d]
                    m[a, d] = sm
                    p[a, d] = sp
                    bar[a, d] = 0.5 * (sm + sp)
            for a in range(n_f):
                for b in range(a, n_f):
                    s = 0.0
                    for d in range(3):
                        same = m[a, d] * m[b, d] + p[a, d] * p[b, d]
                        cross = 0.5 * (m[a, d] * p[b, d] + p[a, d] * m[b, d])
                        s += rtab[g, d, d] * (same + cross) / 3.0
                        for e in range(3):
                            if e != d:
                                s += rtab[g, d, e] * bar[a, d] * bar[b, e]
                    acc[a, b] += vol * s


@njit(parallel=True, cache=True)
def _rt0_gram(n1, n2, n3, vol, group, rtab, z, macro, coef, threads):
    """The sums over the voxels of ``int q_a . R q_b`` (exact) for the fluxes of Raviart and
    Thomas ``q_a = macro[a] + sum_l coef[a, l] z_l`` (``z``: face fields)."""
    partial = np.empty((n1, macro.shape[0], macro.shape[0]))
    if threads:
        for i in prange(n1):
            _rt0_gram_plane(n1, n2, n3, vol, group, rtab, z, macro, coef, partial[i], i)
    else:
        for i in range(n1):
            _rt0_gram_plane(n1, n2, n3, vol, group, rtab, z, macro, coef, partial[i], i)
    return _symmetric_sum(partial)


@njit(inline="always")
def _dual_inverse_range(n1, n2, n3, h, vol, r0, gamma, out, lo, hi):
    """The frequencies ``lo`` to ``hi`` (in C order) of :func:`_dual_inverse`."""
    n3h = n3 // 2 + 1
    d = np.empty(3, dtype=np.complex128)
    s = np.empty(3, dtype=np.complex128)
    cs = np.empty(3)
    mm = np.empty((3, 3), dtype=np.complex128)
    cc = np.empty((3, 3), dtype=np.complex128)
    for a in range(3):
        cc[a, a] = 0.0
    mc = np.empty((3, 3), dtype=np.complex128)
    pp = np.empty((3, 3), dtype=np.complex128)
    th = np.empty(3)
    for f in range(lo, hi):
        f3 = f % n3h
        f2 = (f // n3h) % n2
        f1 = f // (n2 * n3h)
        o = out[f1, f2, f3]
        if f1 == 0 and f2 == 0 and f3 == 0:
            for a in range(3):
                for b in range(3):
                    o[a, b] = 0.0
            continue
        th[0] = 2.0 * math.pi * f1 / n1
        th[1] = 2.0 * math.pi * f2 / n2
        th[2] = 2.0 * math.pi * f3 / n3
        for a in range(3):
            e = complex(math.cos(th[a]), math.sin(th[a]))
            d[a] = (e - 1.0) / h[a]
            s[a] = 0.5 * (1.0 + e)
            cs[a] = math.cos(th[a])
        for a in range(3):
            for b in range(3):
                if a == b:
                    mm[a, b] = vol * r0[a, a] * (2.0 + cs[a]) / 3.0
                else:
                    mm[a, b] = vol * r0[a, b] * s[a].conjugate() * s[b]
        # the curl: c v = d x v
        cc[0, 1] = -d[2]
        cc[0, 2] = d[1]
        cc[1, 0] = d[2]
        cc[1, 2] = -d[0]
        cc[2, 0] = -d[1]
        cc[2, 1] = d[0]
        for a in range(3):
            for b in range(3):
                t = 0.0j
                for c in range(3):
                    t += mm[a, c] * cc[c, b]
                mc[a, b] = t
        for a in range(3):
            for b in range(3):
                t = gamma * d[a] * d[b].conjugate()
                for c in range(3):
                    t += cc[c, a].conjugate() * mc[c, b]
                pp[a, b] = t
        c00 = pp[1, 1] * pp[2, 2] - pp[1, 2] * pp[2, 1]
        c01 = pp[1, 2] * pp[2, 0] - pp[1, 0] * pp[2, 2]
        c02 = pp[1, 0] * pp[2, 1] - pp[1, 1] * pp[2, 0]
        inv = 1.0 / (pp[0, 0] * c00 + pp[0, 1] * c01 + pp[0, 2] * c02)
        o[0, 0] = c00 * inv
        o[0, 1] = (pp[0, 2] * pp[2, 1] - pp[0, 1] * pp[2, 2]) * inv
        o[0, 2] = (pp[0, 1] * pp[1, 2] - pp[0, 2] * pp[1, 1]) * inv
        o[1, 0] = c01 * inv
        o[1, 1] = (pp[0, 0] * pp[2, 2] - pp[0, 2] * pp[2, 0]) * inv
        o[1, 2] = (pp[0, 2] * pp[1, 0] - pp[0, 0] * pp[1, 2]) * inv
        o[2, 0] = c02 * inv
        o[2, 1] = (pp[0, 1] * pp[2, 0] - pp[0, 0] * pp[2, 1]) * inv
        o[2, 2] = (pp[0, 0] * pp[1, 1] - pp[0, 1] * pp[1, 0]) * inv


@njit(parallel=True, cache=True)
def _dual_inverse(n1, n2, n3, h, vol, r0, gamma, out, threads):
    """The inverse of the symbol of ``curl^T M0 curl + gamma d d^H`` at the frequencies of
    the real FFT (``out``: n1 x n2 x (n3 // 2 + 1) x 3 x 3), ``M0`` the mass of a homogeneous
    resistivity ``r0`` and ``d`` the symbol of the forward differences (the discrete
    gradient, the kernel of the curl); zero at the zero frequency."""
    n_freq = n1 * n2 * (n3 // 2 + 1)
    if threads:
        n_chunks = min(n_freq, 512)
        for ch in prange(n_chunks):
            lo, hi = ch * n_freq // n_chunks, (ch + 1) * n_freq // n_chunks
            _dual_inverse_range(n1, n2, n3, h, vol, r0, gamma, out, lo, hi)
    else:
        _dual_inverse_range(n1, n2, n3, h, vol, r0, gamma, out, 0, n_freq)


@njit(inline="always")
def _apply_symbol_plane(inv, hat, out, i):
    """The frequencies ``(i, :, :)`` of :func:`_apply_symbol`."""
    for j in range(hat.shape[3]):
        for k in range(hat.shape[4]):
            o00, o01, o02 = inv[i, j, k, 0, 0], inv[i, j, k, 0, 1], inv[i, j, k, 0, 2]
            o10, o11, o12 = inv[i, j, k, 1, 0], inv[i, j, k, 1, 1], inv[i, j, k, 1, 2]
            o20, o21, o22 = inv[i, j, k, 2, 0], inv[i, j, k, 2, 1], inv[i, j, k, 2, 2]
            for ll in range(hat.shape[0]):
                v0, v1, v2 = hat[ll, 0, i, j, k], hat[ll, 1, i, j, k], hat[ll, 2, i, j, k]
                out[ll, 0, i, j, k] = o00 * v0 + o01 * v1 + o02 * v2
                out[ll, 1, i, j, k] = o10 * v0 + o11 * v1 + o12 * v2
                out[ll, 2, i, j, k] = o20 * v0 + o21 * v1 + o22 * v2


@njit(parallel=True, cache=True)
def _apply_symbol(inv, hat, out, threads):
    """``out[l, :, f] = inv[f] hat[l, :, f]`` at each frequency ``f`` (3 x 3 blocks)."""
    if threads:
        for i in prange(hat.shape[2]):
            _apply_symbol_plane(inv, hat, out, i)
    else:
        for i in range(hat.shape[2]):
            _apply_symbol_plane(inv, hat, out, i)


def _threads() -> bool:
    """Whether a kernel called once runs on threads: several of them, and cores free for
    them (:func:`~morphogen.homogenization.amg.crowded`)."""
    return numba.get_num_threads() > 1 and not crowded()


# -- conjugate gradients on independent quadratic energies --------------------------------


def _minimize(apply, precondition, rhs, energy0, volume, tol, maxiter):
    """Preconditioned conjugate gradients from zero on the loads ``rhs[l]`` (one problem
    each, run side by side: one product of the operator per iteration serves them all): the
    minimum of ``J(x) = x . A x / 2 - b . x``, whose energy ``E = E0 + 2 J / volume`` falls
    by ``alpha rho / volume`` at each iteration. A load stops when an iteration lowers its
    energy by at most ``tol`` times it, or after ``maxiter`` iterations; returns the fields,
    the iterations and whether each load met the tolerance."""
    n_loads = rhs.shape[0]
    x = np.zeros_like(rhs)
    r = rhs.copy()
    p = np.zeros_like(rhs)
    energy = np.array(energy0, dtype=float)
    iterations = np.zeros(n_loads, dtype=np.int64)
    converged = np.array([norm(rhs[ll].ravel()) == 0.0 for ll in range(n_loads)])
    active = ~converged
    if maxiter <= 0 or not active.any():
        return x, iterations, converged

    def select(a, loads):
        return a if len(loads) == n_loads else a[loads]

    rz = np.zeros(n_loads)
    loads = np.flatnonzero(active)
    z = precondition(select(r, loads))
    for idx, ll in enumerate(loads):
        p[ll] = z[idx]
        rz[ll] = dot(r[ll].ravel(), z[idx].ravel())
    for _ in range(maxiter):
        checkpoint()
        loads = np.flatnonzero(active)
        ap = apply(select(p, loads))
        for idx, ll in enumerate(loads):
            pap = dot(p[ll].ravel(), ap[idx].ravel())
            if pap <= 0.0 or rz[ll] <= 0.0:  # nothing left but round-off
                active[ll] = False
                converged[ll] = True
                continue
            alpha = rz[ll] / pap
            x[ll] += alpha * p[ll]
            r[ll] -= alpha * ap[idx]
            drop = alpha * rz[ll] / volume
            energy[ll] -= drop
            iterations[ll] += 1
            if drop <= tol * abs(energy[ll]):
                active[ll] = False
                converged[ll] = True
        if not active.any():
            break
        loads = np.flatnonzero(active)
        z = precondition(select(r, loads))
        for idx, ll in enumerate(loads):
            rz_new = dot(r[ll].ravel(), z[idx].ravel())
            p[ll] *= rz_new / rz[ll]
            p[ll] += z[idx]
            rz[ll] = rz_new
    return x, iterations, converged


def _paced(run):
    """``run(x, threads=...)``, called on threads while they are the faster, on the calling
    thread otherwise (:class:`~morphogen.homogenization.amg.Pace`)."""
    pace = Pace()
    return lambda x: pace(run, x)


def _best_combination(gram: np.ndarray) -> np.ndarray:
    """The coefficients ``C`` (3 x 3) of the fields that minimize the energy of ``e_i + sum_l
    C[l, i] f_l`` for every ``i``, from the Gram matrix (6 x 6) of the macroscopic fields and
    the fluctuations ``f_l``: ``C = -W_ff^+ W_fe``."""
    w_ff = 0.5 * (gram[3:, 3:] + gram[3:, 3:].T)
    scale = float(np.max(np.abs(np.diag(w_ff)), initial=0.0))
    if scale <= 0.0:
        return np.zeros((3, 3))
    return -np.linalg.pinv(w_ff, rcond=1e-12, hermitian=True) @ gram[3:, :3]


#: The macroscopic parts and coefficients of the six fields of the Gram matrices: the three
#: unit fields, then the three fluctuations
_MACRO6 = np.vstack([np.eye(3), np.zeros((3, 3))])
_COEF6 = np.vstack([np.zeros((3, 3)), np.eye(3)])


@dataclass
class _Medium:
    """A voxel medium: the ``group`` of each voxel (C order), the conductivity of each group
    (``table``, groups x 3 x 3) and their count, the voxel ``spacing``."""

    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    group: np.ndarray
    table: np.ndarray
    counts: np.ndarray

    @property
    def iso(self) -> bool:
        return _isotropic(self.table)

    def mean(self, table: np.ndarray) -> np.ndarray:
        """The mean over the voxels of a tensor of each group."""
        return np.einsum("g,gij->ij", self.counts, table) / self.counts.sum()

    def refined(self, refine: int) -> _Medium:
        """The same medium on voxels ``refine`` times smaller along each axis."""
        r = int(refine)
        if r < 1 or r != refine:
            raise ValueError(f"refine: a positive integer, got {refine!r}")
        if r == 1:
            return self
        g = self.group.reshape(self.shape)
        for axis in range(3):
            g = np.repeat(g, r, axis=axis)
        return _Medium(tuple(n * r for n in self.shape), tuple(h / r for h in self.spacing),
                       np.ascontiguousarray(g.ravel()), self.table, self.counts * r**3)  # fmt: skip


def _primal(medium: _Medium, tol: float, maxiter: int):
    """The upper bound ``U`` (3 x 3): the energies of the best trilinear fields."""
    n1, n2, n3 = medium.shape
    nn = n1 * n2 * n3
    el = hex_element(medium.spacing)
    gg = np.ascontiguousarray(el.g_gauss)
    ref = np.ascontiguousarray(el.weight * np.einsum("gpa,gqb->pqab", gg, gg))
    kth = np.ascontiguousarray(el.k_thermal)
    s = np.ascontiguousarray(el.volume * el.g_mean)
    volume = nn * el.volume
    table = np.ascontiguousarray(medium.table)
    nonzero = np.any(table != 0.0, axis=(1, 2))
    iso = medium.iso
    voigt = medium.mean(table)
    if maxiter == 0 or not nonzero.any():  # the energies of zero fluctuations: <K>
        return voigt, np.zeros(3, dtype=np.int64), np.full(3, not nonzero.any())
    group = medium.group
    rhs = np.empty((3, nn))
    _q1_load(n1, n2, n3, group, table, s, np.eye(3), rhs, _threads())
    reference = np.einsum("pq,pqab->ab", voigt, ref)
    inverse = FourierPreconditioner.from_element(medium.shape, reference, 1).inverse[..., 0, 0]
    workers = settings.workers()

    def apply(v, threads=True):
        out = np.empty_like(v)
        _q1_apply(n1, n2, n3, group, table, nonzero, iso, ref, kth, v, out, threads)
        return out

    def precondition(r, threads=True):
        w = workers if threads else 1
        hat = sfft.rfftn(r.reshape(-1, n1, n2, n3), axes=(1, 2, 3), workers=w)
        hat *= inverse
        out = sfft.irfftn(hat, s=medium.shape, axes=(1, 2, 3), workers=w)
        return out.reshape(r.shape)

    phi, iterations, converged = _minimize(
        _paced(apply), _paced(precondition), rhs, np.diag(voigt), volume, tol, maxiter
    )
    threads = _threads()
    gram = _q1_gram(n1, n2, n3, group, table, gg, el.weight, phi, _MACRO6, _COEF6, threads)
    c = np.ascontiguousarray(_best_combination(gram / volume).T)
    upper = _q1_gram(n1, n2, n3, group, table, gg, el.weight, phi, np.eye(3), c, threads)
    upper /= volume
    return 0.5 * (upper + upper.T), iterations, converged


def _dual(medium: _Medium, tol: float, maxiter: int):
    """The complementary energies ``V`` (3 x 3) of the best fluxes ``e_i + curl A``: an upper
    bound of the effective resistivity."""
    n1, n2, n3 = medium.shape
    h = np.array(medium.spacing, dtype=float)
    vol = float(np.prod(h))
    volume = n1 * n2 * n3 * vol
    rtab = np.linalg.inv(medium.table)
    rtab = np.ascontiguousarray(0.5 * (rtab + np.swapaxes(rtab, 1, 2)))
    iso = _isotropic(rtab)
    group = medium.group
    reuss = medium.mean(rtab)
    if maxiter == 0:  # the complementary energies of uniform fluxes: <R>
        return reuss, np.zeros(3, dtype=np.int64), np.zeros(3, dtype=bool)
    threads = _threads()
    inverse = np.empty((n1, n2, n3 // 2 + 1, 3, 3), dtype=np.complex128)
    _dual_inverse(n1, n2, n3, h, vol, reuss, vol * np.trace(reuss) / 3.0, inverse, threads)
    workers = settings.workers()
    shape = medium.shape

    def apply(v, threads=True):
        q = np.empty_like(v)
        _curl(n1, n2, n3, h, v, q, threads)
        f = np.empty_like(v)
        _rt0_mass(n1, n2, n3, vol, group, rtab, iso, q, f, threads)
        _curl_transpose(n1, n2, n3, h, f, q, threads)
        return q

    def precondition(r, threads=True):
        w = workers if threads else 1
        hat = sfft.rfftn(r, axes=(2, 3, 4), workers=w)
        out = np.empty_like(hat)
        _apply_symbol(inverse, hat, out, threads)
        return sfft.irfftn(out, s=shape, axes=(2, 3, 4), workers=w)

    unit = np.zeros((3, 3, n1, n2, n3))
    for d in range(3):
        unit[d, d] = 1.0
    f0 = np.empty_like(unit)
    _rt0_mass(n1, n2, n3, vol, group, rtab, iso, unit, f0, threads)
    rhs = np.empty_like(unit)
    _curl_transpose(n1, n2, n3, h, f0, rhs, threads)
    rhs *= -1.0
    del unit, f0
    a, iterations, converged = _minimize(
        _paced(apply), _paced(precondition), rhs, np.diag(reuss), volume, tol, maxiter
    )
    threads = _threads()
    z = np.empty_like(a)
    _curl(n1, n2, n3, h, a, z, threads)
    gram = _rt0_gram(n1, n2, n3, vol, group, rtab, z, _MACRO6, _COEF6, threads)
    c = np.ascontiguousarray(_best_combination(gram / volume).T)
    energy = _rt0_gram(n1, n2, n3, vol, group, rtab, z, np.eye(3), c, threads)
    energy /= volume
    return 0.5 * (energy + energy.T), iterations, converged


@dataclass
class ConductivityBounds:
    """Guaranteed bounds of the effective conductivity tensor of a periodic voxel medium
    (:func:`conductivity_bounds`), or of the finer medium of which the voxels hold the
    inner and outer media (:func:`guaranteed_conductivity`): ``lower <= K* <= upper`` in the
    order of Loewner (their differences with ``K*`` positive semidefinite), whatever the
    convergence of the iterations.

    ``upper`` (3 x 3) is the matrix of the energies of the trilinear temperature fields of the
    three unit gradients; ``dual_energy`` that of the complementary energies of the fluxes of
    the three unit mean fluxes, an upper bound of the effective resistivity, and ``lower``
    its inverse (zero, and ``dual_energy`` infinite, when a voxel does not conduct).
    ``voigt`` and ``reuss`` are the bounds of Wiener, the mean of the conductivity and the
    inverse of the mean of the resistivity (of the outer and inner media when they differ).
    ``iterations``: those of the conjugate gradients of each unit load, ``{"primal": (3,),
    "dual": (3,)}``; ``converged``: whether all met the tolerance. ``shape`` and
    ``spacing``: the voxels on which the bounds were computed; ``factor``: how many times
    finer the medium they bound is (1: the voxels themselves); ``refine``: how many times
    the voxels of the medium were split along each axis for the computation."""

    lower: np.ndarray
    upper: np.ndarray
    dual_energy: np.ndarray
    voigt: np.ndarray
    reuss: np.ndarray
    iterations: dict
    converged: bool
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    factor: int = 1
    refine: int = 1
    seconds: float = 0.0

    @property
    def gap(self) -> float:
        """The largest eigenvalue of ``upper - lower`` over that of ``upper``: zero when the
        bounds meet, one when the lower bound is zero."""
        top = float(np.linalg.eigvalsh(self.upper)[-1])
        if top <= 0.0:
            return 0.0
        return max(0.0, float(np.linalg.eigvalsh(self.upper - self.lower)[-1])) / top

    @property
    def energies(self) -> dict[str, np.ndarray]:
        """The energies behind the bounds: ``"primal"``, those of the trilinear temperatures
        of the unit gradients (the upper bound), and ``"dual"``, the complementary energies
        of the fluxes of the unit mean fluxes (the inverse of the lower bound)."""
        return {"primal": self.upper, "dual": self.dual_energy}

    @property
    def estimate(self) -> np.ndarray:
        """The middle of the bounds, within half their difference of ``K*``."""
        return 0.5 * (self.lower + self.upper)

    def contains(self, tensor, rtol: float = 0.0) -> bool:
        """Whether a conductivity tensor (3 x 3, or a scalar times the identity) lies between
        the bounds in the order of Loewner, within ``rtol`` times the largest eigenvalue of
        the upper bound."""
        t = np.asarray(tensor, dtype=float)
        t = t * np.eye(3) if t.ndim == 0 else t
        slack = rtol * float(np.linalg.eigvalsh(self.upper)[-1])
        low = float(np.linalg.eigvalsh(0.5 * (t + t.T) - self.lower)[0])
        high = float(np.linalg.eigvalsh(self.upper - 0.5 * (t + t.T))[0])
        return low >= -slack and high >= -slack

    def to_dict(self) -> dict:
        """The bounds and their data, JSON-able (an infinite energy as None)."""

        def matrix(m):
            return [[float(v) if np.isfinite(v) else None for v in row] for row in m]

        return {
            "lower": matrix(self.lower),
            "upper": matrix(self.upper),
            "dual_energy": matrix(self.dual_energy),
            "voigt": matrix(self.voigt),
            "reuss": matrix(self.reuss),
            "gap": self.gap,
            "iterations": {k: [int(v) for v in its] for k, its in self.iterations.items()},
            "converged": bool(self.converged),
            "shape": [int(n) for n in self.shape],
            "spacing": [float(h) for h in self.spacing],
            "factor": int(self.factor),
            "refine": int(self.refine),
            "seconds": float(self.seconds),
        }


def _as_tensor(value, name: str) -> np.ndarray:
    """A conductivity: a scalar, three principal values in the axes of the sample, or a
    symmetric positive semidefinite 3 x 3 tensor."""
    v = np.asarray(value, dtype=float)
    if v.ndim == 0:
        t = float(v) * np.eye(3)
    elif v.shape == (3,):
        t = np.diag(v)
    elif v.shape == (3, 3):
        t = v.copy()
    else:
        raise ValueError(f"{name}: a scalar, three values or a 3 x 3 tensor, got shape {v.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"{name}: not finite")
    if not np.allclose(t, t.T, rtol=1e-12, atol=1e-14 * max(1.0, float(np.abs(t).max()))):
        raise ValueError(f"{name}: a conductivity tensor is symmetric")
    t = 0.5 * (t + t.T)
    if np.linalg.eigvalsh(t)[0] < -1e-12 * max(1.0, float(np.abs(t).max())):
        raise ValueError(f"{name}: a conductivity is positive (semidefinite)")
    return t


def _compress(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The groups of the voxels of equal conductivity: ``group`` (C order) and the table
    (groups x 3 x 3) of a field of scalars (n1, n2, n3) or tensors (n1, n2, n3, 3, 3)."""
    if field.ndim == 3:
        values, group = np.unique(field.ravel(), return_inverse=True)
        table = values[:, None, None] * np.eye(3)
    else:
        values, group = np.unique(field.reshape(-1, 9), axis=0, return_inverse=True)
        table = values.reshape(-1, 3, 3)
    return np.ascontiguousarray(group.ravel(), dtype=np.int64), np.ascontiguousarray(table)


def _field_medium(conductivity, spacing) -> _Medium:
    """The medium of an array (or image) of conductivities, checked."""
    if isinstance(conductivity, VoxelImage):
        if conductivity.data.dtype.kind in "iub":
            raise ValueError(
                "conductivity: an image of conductivities; a phase image and its materials "
                "go to guaranteed_conductivity"
            )
        spacing = conductivity.spacing if spacing is None else spacing
        conductivity = conductivity.data
    k = np.asarray(conductivity, dtype=float)
    if k.ndim == 3:
        if k.size and (not np.all(np.isfinite(k)) or k.min() < 0.0):
            raise ValueError("conductivity: finite and non-negative values")
    elif k.ndim == 5 and k.shape[3:] == (3, 3):
        if not np.all(np.isfinite(k)):
            raise ValueError("conductivity: finite values")
    else:
        raise ValueError(
            "conductivity: an array (n1, n2, n3) of scalars or (n1, n2, n3, 3, 3) of tensors, "
            f"got shape {k.shape}"
        )
    if k.size == 0:
        raise ValueError("conductivity: an empty array")
    group, table = _compress(k)
    if k.ndim == 5:
        table = np.array([_as_tensor(t, "conductivity") for t in table])
    h = as_triplet(1.0 if spacing is None else spacing, "spacing", positive=True)
    counts = np.bincount(group, minlength=len(table)).astype(float)
    return _Medium(tuple(int(n) for n in k.shape[:3]), h, group, table, counts)


@dataclass
class _Side:
    """One computation: its bound, the energies behind it, its iterations and mean."""

    bound: np.ndarray
    energy: np.ndarray
    mean: np.ndarray
    iterations: tuple[int, int, int]
    converged: bool
    seconds: float


def _upper(medium: _Medium, tol: float, maxiter: int) -> _Side:
    """The upper bound of a medium (the energies of the primal fields), or ``<K>``."""
    t0 = time.perf_counter()
    upper, its, ok = _primal(medium, tol, maxiter)
    seconds = time.perf_counter() - t0
    voigt = medium.mean(medium.table)
    return _Side(upper, upper, voigt, tuple(int(i) for i in its), bool(np.all(ok)), seconds)


def _lower(medium: _Medium, tol: float, maxiter: int) -> _Side:
    """The lower bound of a medium (the inverse of the complementary energies of the dual
    fields), or ``<R>^-1``; zero when a voxel does not conduct."""
    if np.any(np.linalg.eigvalsh(medium.table)[:, 0] <= 0.0):
        zero, infinite = np.zeros((3, 3)), np.full((3, 3), np.inf)
        return _Side(zero, infinite, zero.copy(), (0, 0, 0), True, 0.0)
    t0 = time.perf_counter()
    energy, its, ok = _dual(medium, tol, maxiter)
    seconds = time.perf_counter() - t0
    lower = np.linalg.inv(energy)
    reuss = np.linalg.inv(medium.mean(np.linalg.inv(medium.table)))
    return _Side(0.5 * (lower + lower.T), energy, 0.5 * (reuss + reuss.T),
                 tuple(int(i) for i in its), bool(np.all(ok)), seconds)  # fmt: skip


def _maxiter(medium: _Medium, maxiter: int | None) -> int:
    n = 20 * max(medium.shape) + 1000 if maxiter is None else int(maxiter)
    if n < 0:
        raise ValueError(f"maxiter: non-negative, got {maxiter!r}")
    return n


def _result(low: _Side, high: _Side, medium: _Medium, factor: int, refine: int,
            maxiter: int) -> ConductivityBounds:  # fmt: skip
    converged = low.converged and high.converged
    if not converged:
        log.warning("guaranteed bounds: the iterations stopped at maxiter (%d) before the "
                    "tolerance; the bounds hold, looser", maxiter)  # fmt: skip
    log.info("guaranteed bounds on %s voxels: %s primal and %s dual iterations, %.2f s",
             medium.shape, high.iterations, low.iterations, low.seconds + high.seconds)  # fmt: skip
    return ConductivityBounds(
        lower=low.bound,
        upper=high.bound,
        dual_energy=low.energy,
        voigt=high.mean,
        reuss=low.mean,
        iterations={"primal": high.iterations, "dual": low.iterations},
        converged=converged,
        shape=medium.shape,
        spacing=medium.spacing,
        factor=factor,
        refine=refine,
        seconds=low.seconds + high.seconds,
    )


def _check_solver(tol: float, side: str) -> None:
    if side not in SIDES:
        raise ValueError(f"side: one of {SIDES}, got {side!r}")
    if not tol >= 0.0:
        raise ValueError(f"tol: non-negative, got {tol!r}")


def conductivity_bounds(
    conductivity,
    spacing=None,
    *,
    refine: int = 1,
    tol: float = 1e-8,
    maxiter: int | None = None,
    side: str = "both",
) -> ConductivityBounds:
    """Guaranteed bounds of the effective conductivity tensor of a periodic voxel medium
    (:class:`ConductivityBounds`): the energies of trilinear temperatures (upper) and of
    fluxes of Raviart and Thomas free of divergence (lower), each integrated exactly, so
    that they hold whatever the grid and whatever the convergence of the iterations.

    ``conductivity``: an array of the conductivity of each voxel, scalars (n1, n2, n3) or
    symmetric positive semidefinite tensors (n1, n2, n3, 3, 3), or an image of scalars;
    ``spacing``: the edges of the voxels (one value or three; that of the image, or 1).
    ``refine``: each voxel split into ``refine**3`` voxels of the same conductivity, the
    same medium: the bounds tighten (the spaces of the fields nest), at about ``refine**3``
    times the cost. ``tol``: the iterations of each load stop when one lowers its energy by
    less than ``tol`` times it; ``maxiter``: at most that many (by default ``20 max(shape) +
    1000``): fewer iterations give looser bounds, never wrong ones. ``side``: ``"lower"`` or
    ``"upper"`` computes only that bound, the other being that of Wiener."""
    _check_solver(tol, side)
    medium = _field_medium(conductivity, spacing).refined(refine)
    n = _maxiter(medium, maxiter)
    high = _upper(medium, tol, n if side != "lower" else 0)
    low = _lower(medium, tol, n if side != "upper" else 0)
    if side == "lower":
        high.converged = True
    elif side == "upper":
        low.converged = True
    return _result(low, high, medium, 1, int(refine), n)


def _phase_tensors(conductivities, phases_present, physics: str) -> dict[int, np.ndarray]:
    """The conductivity tensor of each phase present: from a material (zero for a void or
    an insulator), a scalar, three principal values or a tensor."""
    out = {}
    for p in phases_present:
        try:
            value = conductivities[p]
        except (KeyError, IndexError):
            raise ValueError(
                f"no conductivity for phase {p}; phases present: {list(phases_present)}"
            ) from None
        if isinstance(value, Material):
            if value.inert(physics):
                out[p] = np.zeros((3, 3))
            elif not value.has(physics):
                raise ValueError(f"phase {p}: the material has no coefficient for {physics!r}")
            else:
                out[p] = _as_tensor(value.matrix(physics), f"phase {p}")
        else:
            out[p] = _as_tensor(value, f"phase {p}")
    return out


def _isotropic(table: np.ndarray) -> bool:
    return bool(np.all(table == table[:, :1, :1] * np.eye(3)))


def _coarsen(group: np.ndarray, table: np.ndarray, shape, factor: int):
    """The inner and outer media (arrays of scalars or tensors) on the grid ``factor`` times
    coarser of a fine medium (``group`` of each fine voxel, ``table`` of conductivities)."""
    s = int(factor)
    n = tuple(int(m) // s for m in shape)
    blocks = (n[0], s, n[1], s, n[2], s)
    g = group.reshape(shape)
    if _isotropic(table):
        k = table[:, 0, 0][g].reshape(blocks)
        return k.min(axis=(1, 3, 5)), k.max(axis=(1, 3, 5))
    eig = np.linalg.eigvalsh(table)
    low = eig[g, 0].reshape(blocks).min(axis=(1, 3, 5))
    high = eig[g, 2].reshape(blocks).max(axis=(1, 3, 5))
    gb = g.reshape(blocks)
    first = gb.min(axis=(1, 3, 5))
    pure = (first == gb.max(axis=(1, 3, 5)))[..., None, None]
    inner = np.where(pure, table[first], low[..., None, None] * np.eye(3))
    outer = np.where(pure, table[first], high[..., None, None] * np.eye(3))
    return inner, outer


def _phase_image(phases) -> np.ndarray:
    data = phases.data if isinstance(phases, VoxelImage) else phases
    data = np.asarray(data)
    if data.ndim != 3 or data.dtype.kind not in "iub":
        raise ValueError(f"phases: a 3-D image of integer phases, got {data.dtype} {data.shape}")
    if data.size == 0 or data.min() < 0:
        raise ValueError("phases: a non-empty image of non-negative phases")
    return data


def _factor(factor) -> int:
    s = int(factor)
    if s < 1 or s != factor:
        raise ValueError(f"factor: a positive integer, got {factor!r}")
    return s


def _phase_groups(data: np.ndarray, conductivities, physics: str):
    """The group of each voxel of a phase image (C order) and the conductivity of each."""
    present = [int(v) for v in np.unique(data)]
    tensors = _phase_tensors(conductivities, present, physics)
    table = np.array([tensors[p] for p in present])
    lookup = np.zeros(max(present) + 1, dtype=np.int64)
    lookup[present] = np.arange(len(present))
    return lookup[data.ravel().astype(np.int64)], table


def inner_outer(phases, conductivities, factor: int, *, physics: str = "thermal"):
    """The inner and outer media of a fine phase image on the grid ``factor`` times coarser:
    each coarse voxel takes the smallest (inner) and the largest (outer) conductivity of the
    phases present in its ``factor**3`` voxels, so that ``inner <= K <= outer`` everywhere
    and ``K*_inner <= K* <= K*_outer``.

    ``phases``: an integer image (array or :class:`~morphogen.image.VoxelImage`) whose
    sides are multiples of ``factor``; ``conductivities``: the conductivity of each phase
    (a mapping or a sequence indexed by phase): a scalar, three principal values, a 3 x 3
    tensor or a :class:`~morphogen.homogenization.materials.Material` (its coefficient for
    ``physics``, zero for a void or an insulator). Returns two arrays (n1, n2, n3) of
    scalars; with anisotropic phases, (n1, n2, n3, 3, 3) of tensors, a coarse voxel of one
    phase keeping its tensor and one of several phases taking the smallest (inner) or the
    largest (outer) principal conductivity of them times the identity."""
    transport_physics(physics)
    data = _phase_image(phases)
    s = _factor(factor)
    if any(m % s for m in data.shape):
        raise ValueError(f"inner_outer: the sides {data.shape} are not multiples of {s}")
    group, table = _phase_groups(data, conductivities, physics)
    return _coarsen(group, table, data.shape, s)


def guaranteed_conductivity(
    sample,
    materials,
    *,
    factor: int = 1,
    physics: str = "thermal",
    shape=None,
    voxel_size=None,
    grains=None,
    orientations=None,
    refine: int = 1,
    tol: float = 1e-8,
    maxiter: int | None = None,
) -> ConductivityBounds:
    """Guaranteed bounds of the effective conductivity tensor of a sample
    (:class:`ConductivityBounds`), computed on its voxels coarsened ``factor`` times.

    ``sample``: a phase image (:class:`~morphogen.image.VoxelImage` or integer array of
    unit voxels; its voxels are the medium), or a realization of a model (anything with
    ``voxelize``: it is sampled at ``factor**3`` points per voxel of the grid of ``shape``
    or ``voxel_size``). ``materials``: the material of each phase (its coefficient for
    ``physics``, any transport phenomenon of
    :data:`~morphogen.homogenization.materials.TRANSPORT`; zero for a void or an insulator)
    or its conductivity (a scalar, three principal values, a tensor). The crystals of an
    image turn with the ``orientations`` of their ``grains`` (an image of the fine voxels),
    as in :func:`~morphogen.homogenization.apparent.make_problem`.

    ``factor`` 1: the bounds of the voxel medium itself. ``factor`` s > 1: the lower bound
    of the inner medium and the upper bound of the outer one on the voxels ``s`` times
    coarser (:func:`inner_outer`), which bound the fine medium; for a model, its true
    geometry, up to the features that slip between the sub-samples of a voxel. ``refine``,
    ``tol`` and ``maxiter``: those of :func:`conductivity_bounds` (for the same cost, a
    smaller factor gives tighter bounds than a refined coarse grid)."""
    transport_physics(physics)
    s = _factor(factor)
    if hasattr(sample, "voxelize") and not isinstance(sample, VoxelImage):
        from morphogen.domain import Grid

        if grains is not None or orientations is not None:
            raise ValueError("grains and orientations: those of an image, not of a model")
        coarse = sample.grid(shape, voxel_size=voxel_size)
        sample = sample.voxelize(grid=Grid(coarse.domain, tuple(n * s for n in coarse.shape)))
    elif shape is not None or voxel_size is not None:
        raise ValueError("shape and voxel_size: the grid of a model, not of an image")
    spacing = sample.spacing if isinstance(sample, VoxelImage) else (1.0, 1.0, 1.0)
    data = _phase_image(sample)
    if any(m % s for m in data.shape):
        raise ValueError(f"factor {s}: the sides of the image {data.shape} are not multiples")
    if grains is not None or orientations is not None:
        if grains is None or orientations is None:
            raise ValueError("grains and orientations go together")
        if not isinstance(materials, Mapping) or not all(
            isinstance(m, Material) for m in materials.values()
        ):
            raise ValueError("grains and orientations: a Material for each phase")
        tab = material_table(data, materials, physics, grains=grains, orientations=orientations)
        table = np.concatenate([tab.matrices, np.zeros((1, 3, 3))])
        group = np.where(tab.mat >= 0, tab.mat, len(table) - 1).astype(np.int64)
    else:
        group, table = _phase_groups(data, materials, physics)
    h = tuple(float(v) * s for v in spacing)
    if s == 1:
        inner = outer = table[group].reshape(*data.shape, 3, 3)
        if _isotropic(table):
            inner = outer = inner[..., 0, 0]
    else:
        inner, outer = _coarsen(group, table, data.shape, s)
    _check_solver(tol, "both")
    low_medium = _field_medium(inner, h).refined(refine)
    high_medium = low_medium if s == 1 else _field_medium(outer, h).refined(refine)
    n = _maxiter(low_medium, maxiter)
    low = _lower(low_medium, tol, n)
    high = _upper(high_medium, tol, n)
    return _result(low, high, low_medium, s, int(refine), n)
