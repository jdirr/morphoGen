"""Delamination of laminates: plies as solid-like shells, interfaces that open between them.

**The solid-like shell** (Parisch 1995; Remmers, Wells & de Borst 2003; Remmers 2006, §3
and appendix B). An element of eight nodes, four on the bottom face of a sublaminate and
four on its top face (counter-clockwise seen from above), its three displacements a node,
and four internal parameters ``w`` of the stretch through its thickness at the corners of
its mid-surface. With the bilinear functions ``N_c(ξ, η)`` of the corners, the mid-surface
``x₀ = Σ N_c (x_b + x_t)/2`` and the director ``d = Σ N_c (x_t − x_b)/2`` of the current
positions (``X₀``, ``D`` of the reference ones), a point ``ζ ∈ [−1, 1]`` through the
thickness has the base vectors

``g_α = x₀,α + ζ d,α``, ``g₃ = d (1 − 2 ζ w)``, ``w = Σ N_c w_c``,

those of the displacement ``u₀ + ζ u₁ + (1 − ζ²) w (D + u₁)`` less the derivatives of the
stretch and the terms of higher order in ``ζ`` (Remmers' equation 3.15), and ``G_α = X₀,α
+ ζ D,α``, ``G₃ = D`` in the reference. The Green–Lagrange strain has the covariant
components ``E_ij = ½ (g_i · g_j − G_i · G_j)`` (the products kept whole), its components
in the orthonormal frame ``l_a`` of a ply (``l₃`` normal to the shell, ``l₁`` the reference
direction of the laminate projected on its plane, turned by the angle of the ply about
``l₃``) ``E_ab = (G^i · l_a) E_ij (G^j · l_b)``. The quadratic stretch through the
thickness lets the thickness strain vary linearly across it, so that bending meets no
Poisson (thickness) locking; the transverse shears are assumed natural strains (Bathe &
Dvorkin 1986; Remmers' appendix B.4): their part constant through the thickness, ``½
(x₀,α · d − X₀,α · D)``, is interpolated from the middle of the edges (``E₁₃`` from ``ξ = 0,
η = ±1``, ``E₂₃`` from ``ξ = ±1, η = 0``), which frees thin shells from shear locking. Each
ply of the stack of an element has its own range of ``ζ`` and its 3D orthotropic
stiffness, transversely isotropic about its fibres (``E₃ = E₂``, ``ν₁₃ = ν₁₂``, ``ν₂₃ = E₂ /
(2 G₂₃) − 1``), the second Piola–Kirchhoff stress ``S = C : E`` (small strains, large
rotations), integrated on 2 × 2 points in its plane and two through each ply. The internal
forces are the derivatives of the energy ``∫ ½ E : C : E dV``; the tangent is exact: the
material part ``Bᵀ C B`` and the geometric part ``S^{ij} ∂²E_ij``.

**The interfaces** between sublaminates: elements of four node pairs, the top face of the
element below and the bottom face of the element above, their separation ``x⁺ − x⁻`` read
in the frame of their current mid-surface (normal ``n = t₁ × t₂``, ``s₁`` along ``t₁``)
and turned into tractions by the laws of :mod:`morphogen.fracture.cohesive` (bilinear, of
Xu & Needleman, trapezoidal...), integrated at the corners (Newton–Cotes, which keeps the
stiff interfaces of a sound laminate free of the oscillations of their tractions;
Schellekens & de Borst 1993) or at 2 × 2 Gauss points; the tangent neglects the turning of
the frame (Remmers' equation 3.70). Pre-existing delaminations are interfaces of lips
that only meet in compression (:class:`~morphogen.fracture.cohesive.Contact`).
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit, prange
from morphogen.fracture.cohesive import STATE, _law, _law_tangent

__all__ = [
    "DelaminationResult",
    "DelaminationSpecimen",
    "LaminatePlate",
    "bk_toughness",
    "corrected_length",
    "dcb_force",
    "double_cantilever_beam",
    "end_notched_flexure",
    "enf_compliance",
    "enf_force",
    "mixed_mode_bending",
    "mmb_lever",
    "mmb_rates",
    "penalty_of",
    "ply_stiffness",
    "rotate_stiffness",
]

#: The corners of the bilinear quadrilateral, counter-clockwise
CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_G = 1.0 / math.sqrt(3.0)
#: 2 x 2 Gauss points of the plane (ξ, η, weight)
GAUSS_2X2 = np.array([[-_G, -_G, 1.0], [_G, -_G, 1.0], [_G, _G, 1.0], [-_G, _G, 1.0]])
#: The corners as points of integration (Newton–Cotes)
NEWTON_COTES = np.array([[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])
#: Tying points of the transverse shears: E13 at (0, -1), (0, 1); E23 at (1, 0), (-1, 0)
_TIE13 = np.array([[0.0, -1.0], [0.0, 1.0]])
_TIE23 = np.array([[1.0, 0.0], [-1.0, 0.0]])
NDOF = 28  # 8 nodes x 3 + 4 stretches
#: The Voigt order (11, 22, 33, 23, 13, 12) as pairs of indices
_VA = np.array([0, 1, 2, 1, 0, 0])
_VB = np.array([0, 1, 2, 2, 2, 1])


def ply_stiffness(ply, angle: float = 0.0) -> np.ndarray:
    """The 3D stiffness (6 x 6, Voigt order 11, 22, 33, 23, 13, 12 with engineering
    shears) of a ply (:class:`~morphogen.laminates.plies.Ply`) turned by ``angle`` degrees
    about its normal, transversely isotropic about its fibres: ``E3 = E2``, ``ν13 = ν12``,
    ``G13`` and ``G23`` its own, ``ν23 = E2 / (2 G23) − 1``."""
    e1, e2, g12, g13, g23, nu12 = ply.E1, ply.E2, ply.G12, ply.G13, ply.G23, ply.nu12
    e3, nu13 = e2, nu12
    nu23 = e2 / (2.0 * g23) - 1.0
    s = np.zeros((6, 6))
    s[0, 0], s[1, 1], s[2, 2] = 1 / e1, 1 / e2, 1 / e3
    s[0, 1] = s[1, 0] = -nu12 / e1
    s[0, 2] = s[2, 0] = -nu13 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    s[3, 3], s[4, 4], s[5, 5] = 1 / g23, 1 / g13, 1 / g12
    c = np.linalg.inv(s)
    return rotate_stiffness(c, angle)


def rotate_stiffness(c: np.ndarray, angle: float) -> np.ndarray:
    """A Voigt stiffness (11, 22, 33, 23, 13, 12) given in the axes of a ply, in axes turned
    by ``-angle`` degrees about axis 3 (the axes of the laminate, the fibres at ``angle``
    from its axis 1)."""
    t = math.radians(angle)
    m, n = math.cos(t), math.sin(t)
    # the rotation of the strains (engineering shears) from the laminate to the ply axes
    r = np.array([
        [m * m, n * n, 0, 0, 0, m * n],
        [n * n, m * m, 0, 0, 0, -m * n],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, m, -n, 0],
        [0, 0, 0, n, m, 0],
        [-2 * m * n, 2 * m * n, 0, 0, 0, m * m - n * n],
    ])  # fmt: skip
    return r.T @ c @ r


# -- the solid-like shell --------------------------------------------------------------------


@njit(cache=True)
def _shape(xi, eta):
    n = np.empty(4)
    dxi = np.empty(4)
    deta = np.empty(4)
    for c in range(4):
        a, b = CORNERS[c, 0], CORNERS[c, 1]
        n[c] = 0.25 * (1.0 + a * xi) * (1.0 + b * eta)
        dxi[c] = 0.25 * a * (1.0 + b * eta)
        deta[c] = 0.25 * b * (1.0 + a * xi)
    return n, dxi, deta


@njit(cache=True)
def _cross(a, b):
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    )


@njit(cache=True)
def _surface(x, xi, eta):
    """The mid-surface quantities of the positions ``x`` (8 x 3) at ``(ξ, η)``: ``x₀,ξ``,
    ``x₀,η``, ``d``, ``d,ξ``, ``d,η`` and the shape functions."""
    n, dxi, deta = _shape(xi, eta)
    x0x = np.zeros(3)
    x0e = np.zeros(3)
    d = np.zeros(3)
    dx = np.zeros(3)
    de = np.zeros(3)
    for c in range(4):
        for a in range(3):
            s = 0.5 * (x[c, a] + x[c + 4, a])
            h = 0.5 * (x[c + 4, a] - x[c, a])
            x0x[a] += dxi[c] * s
            x0e[a] += deta[c] * s
            d[a] += n[c] * h
            dx[a] += dxi[c] * h
            de[a] += deta[c] * h
    return x0x, x0e, d, dx, de, n, dxi, deta


@njit(cache=True)
def _surface_derivatives(n, dxi, deta):
    """The derivatives of ``x₀,ξ``, ``x₀,η``, ``d``, ``d,ξ``, ``d,η`` and ``w`` by the 28
    dofs (scalars multiplying the unit vector of the dof's component): rows per dof."""
    out = np.zeros((NDOF, 6))
    for k in range(8):
        c = k % 4
        sign = 1.0 if k >= 4 else -1.0
        for a in range(3):
            m = 3 * k + a
            out[m, 0] = 0.5 * dxi[c]
            out[m, 1] = 0.5 * deta[c]
            out[m, 2] = 0.5 * sign * n[c]
            out[m, 3] = 0.5 * sign * dxi[c]
            out[m, 4] = 0.5 * sign * deta[c]
    for c in range(4):
        out[24 + c, 5] = n[c]
    return out


@njit(cache=True)
def _component(m):
    """The component (0, 1, 2) moved by the dof ``m``, or -1 for a stretch."""
    return m % 3 if m < 24 else -1


@njit(cache=True)
def _shear_tie(x, xr, tie, alpha):
    """The constant part of ``E_α3`` at the tying point and its derivatives (28) and second
    derivatives (28 x 28) by the dofs."""
    x0x, x0e, d, _, _, n, dxi, deta = _surface(x, tie[0], tie[1])
    X0x, X0e, D, _, _, _, _, _ = _surface(xr, tie[0], tie[1])
    xa = x0x if alpha == 0 else x0e
    Xa = X0x if alpha == 0 else X0e
    value = 0.5 * (xa @ d - Xa @ D)
    der = _surface_derivatives(n, dxi, deta)
    col = 0 if alpha == 0 else 1
    first = np.zeros(NDOF)
    second = np.zeros((NDOF, NDOF))
    for m in range(24):
        a = _component(m)
        first[m] = 0.5 * (der[m, col] * d[a] + xa[a] * der[m, 2])
    for m in range(24):
        for p in range(24):
            if _component(m) == _component(p):
                second[m, p] = 0.5 * (der[m, col] * der[p, 2] + der[p, col] * der[m, 2])
    return value, first, second


@njit(cache=True)
def _sls(xr, u, w, zeta, cmat, reference, tangent):
    """The internal forces (28), their tangent (28 x 28) and the energy of a solid-like
    shell element: reference positions ``xr`` (8 x 3), displacements ``u`` (8 x 3),
    stretches ``w`` (4), plies of ranges ``zeta`` (layers x 2) through the thickness and
    stiffnesses ``cmat`` (layers x 6 x 6) in the frame of the laminate, whose axis 1 is
    ``reference`` projected on the shell."""
    x = xr + u
    f = np.zeros(NDOF)
    k = np.zeros((NDOF, NDOF))
    energy = 0.0
    v13a, f13a, s13a = _shear_tie(x, xr, _TIE13[0], 0)
    v13c, f13c, s13c = _shear_tie(x, xr, _TIE13[1], 0)
    v23b, f23b, s23b = _shear_tie(x, xr, _TIE23[0], 1)
    v23d, f23d, s23d = _shear_tie(x, xr, _TIE23[1], 1)
    g = np.empty((3, 3))
    gr = np.empty((3, 3))
    dg = np.zeros((3, NDOF, 3))
    for q in range(4):
        xi, eta, wq = GAUSS_2X2[q, 0], GAUSS_2X2[q, 1], GAUSS_2X2[q, 2]
        x0x, x0e, d, dx, de, n, dxi, deta = _surface(x, xi, eta)
        X0x, X0e, D, Dx, De, _, _, _ = _surface(xr, xi, eta)
        ww = 0.0
        for c in range(4):
            ww += n[c] * w[c]
        der = _surface_derivatives(n, dxi, deta)
        # the assumed shears: interpolated constant parts, and those of the point
        a13 = 0.5 * (1.0 - eta) * v13a + 0.5 * (1.0 + eta) * v13c
        a23 = 0.5 * (1.0 + xi) * v23b + 0.5 * (1.0 - xi) * v23d
        l13 = 0.5 * (x0x @ d - X0x @ D)
        l23 = 0.5 * (x0e @ d - X0e @ D)
        f13 = 0.5 * (1.0 - eta) * f13a + 0.5 * (1.0 + eta) * f13c
        f23 = 0.5 * (1.0 + xi) * f23b + 0.5 * (1.0 - xi) * f23d
        s13 = 0.5 * (1.0 - eta) * s13a + 0.5 * (1.0 + eta) * s13c
        s23 = 0.5 * (1.0 + xi) * s23b + 0.5 * (1.0 - xi) * s23d
        g13 = np.zeros(NDOF)  # the derivatives of the local constant parts
        g23 = np.zeros(NDOF)
        for m in range(24):
            a = _component(m)
            g13[m] = 0.5 * (der[m, 0] * d[a] + x0x[a] * der[m, 2])
            g23[m] = 0.5 * (der[m, 1] * d[a] + x0e[a] * der[m, 2])
        for layer in range(zeta.shape[0]):
            z0, z1 = zeta[layer, 0], zeta[layer, 1]
            for p in range(2):
                z = 0.5 * (z0 + z1) + 0.5 * (z1 - z0) * (-_G if p == 0 else _G)
                wz = wq * 0.5 * (z1 - z0)
                for a in range(3):
                    gr[0, a] = X0x[a] + z * Dx[a]
                    gr[1, a] = X0e[a] + z * De[a]
                    gr[2, a] = D[a]
                    g[0, a] = x0x[a] + z * dx[a]
                    g[1, a] = x0e[a] + z * de[a]
                    g[2, a] = d[a] * (1.0 - 2.0 * z * ww)
                jac = gr.T.copy()  # columns G1, G2, G3
                det = np.linalg.det(jac)
                inv = np.linalg.inv(jac)  # rows: the contravariant G^i
                normal = _cross(gr[0], gr[1])
                normal /= math.sqrt(normal @ normal)
                l1 = reference - (reference @ normal) * normal
                nl1 = math.sqrt(l1 @ l1)
                if nl1 < 1e-8:
                    l1 = gr[0] - (gr[0] @ normal) * normal
                    nl1 = math.sqrt(l1 @ l1)
                l1 = l1 / nl1
                l2 = _cross(normal, l1)
                frame = np.empty((3, 3))
                for a in range(3):
                    frame[a, 0] = l1[a]
                    frame[a, 1] = l2[a]
                    frame[a, 2] = normal[a]
                amat = inv @ frame  # A_ia = G^i . l_a
                ecov = np.empty((3, 3))
                for i in range(3):
                    for j in range(3):
                        ecov[i, j] = 0.5 * (g[i] @ g[j] - gr[i] @ gr[j])
                ecov[0, 2] += a13 - l13
                ecov[2, 0] = ecov[0, 2]
                ecov[1, 2] += a23 - l23
                ecov[2, 1] = ecov[1, 2]
                eloc = amat.T @ ecov @ amat
                eps = np.array([eloc[0, 0], eloc[1, 1], eloc[2, 2], 2 * eloc[1, 2],
                                2 * eloc[0, 2], 2 * eloc[0, 1]])  # fmt: skip
                cm = cmat[layer]
                sig = cm @ eps
                dvol = det * wz
                energy += 0.5 * (eps @ sig) * dvol
                # the derivatives of the base vectors by the dofs
                for m in range(NDOF):
                    for i in range(3):
                        for a in range(3):
                            dg[i, m, a] = 0.0
                    if m < 24:
                        a = _component(m)
                        dg[0, m, a] = der[m, 0] + z * der[m, 3]
                        dg[1, m, a] = der[m, 1] + z * der[m, 4]
                        dg[2, m, a] = der[m, 2] * (1.0 - 2.0 * z * ww)
                    else:
                        for a in range(3):
                            dg[2, m, a] = -2.0 * z * d[a] * der[m, 5]
                bmat = np.zeros((6, NDOF))
                dcov = np.empty((3, 3))
                tmp = np.empty((3, 3))
                for m in range(NDOF):
                    for i in range(3):
                        for j in range(i, 3):
                            acc = 0.0
                            for a in range(3):
                                acc += dg[i, m, a] * g[j, a] + g[i, a] * dg[j, m, a]
                            dcov[i, j] = 0.5 * acc
                            dcov[j, i] = dcov[i, j]
                    dcov[0, 2] += f13[m] - g13[m]
                    dcov[2, 0] = dcov[0, 2]
                    dcov[1, 2] += f23[m] - g23[m]
                    dcov[2, 1] = dcov[1, 2]
                    for i in range(3):  # tmp = dcov A
                        for b in range(3):
                            acc = 0.0
                            for j in range(3):
                                acc += dcov[i, j] * amat[j, b]
                            tmp[i, b] = acc
                    for ab in range(6):
                        a = _VA[ab]
                        b = _VB[ab]
                        acc = 0.0
                        for i in range(3):
                            acc += amat[i, a] * tmp[i, b]
                        bmat[ab, m] = acc if ab < 3 else 2.0 * acc
                f += (bmat.T @ sig) * dvol
                if not tangent:
                    continue
                k += (bmat.T @ cm @ bmat) * dvol
                # the stress in contravariant components: S^ij = A S_loc A^T
                sl = np.array([[sig[0], sig[5], sig[4]], [sig[5], sig[1], sig[3]],
                               [sig[4], sig[3], sig[2]]])  # fmt: skip
                scov = amat @ sl @ amat.T
                sdg = np.zeros((3, NDOF, 3))  # S^ij dg_j
                for i in range(3):
                    for m in range(NDOF):
                        for a in range(3):
                            acc = 0.0
                            for j in range(3):
                                acc += scov[i, j] * dg[j, m, a]
                            sdg[i, m, a] = acc
                for m in range(NDOF):
                    for p in range(m, NDOF):
                        acc = 0.0
                        for i in range(3):
                            for a in range(3):
                                acc += dg[i, m, a] * sdg[i, p, a]
                        k[m, p] += acc * dvol
                        if p != m:
                            k[p, m] += acc * dvol
                # the second derivatives of g3 (a stretch and a node)
                for m in range(24):
                    a = _component(m)
                    for c in range(4):
                        p = 24 + c
                        sec = -2.0 * z * der[m, 2] * der[p, 5]  # along the unit vector a
                        acc = 0.0
                        for j in range(3):
                            acc += scov[2, j] * g[j, a]
                        k[m, p] += acc * sec * dvol
                        k[p, m] += acc * sec * dvol
                # the assumed shears: their second derivatives in place of the point's
                for m in range(24):
                    for p in range(24):
                        if _component(m) != _component(p):
                            continue
                        loc13 = 0.5 * (der[m, 0] * der[p, 2] + der[p, 0] * der[m, 2])
                        loc23 = 0.5 * (der[m, 1] * der[p, 2] + der[p, 1] * der[m, 2])
                        k[m, p] += 2.0 * scov[0, 2] * (s13[m, p] - loc13) * dvol
                        k[m, p] += 2.0 * scov[1, 2] * (s23[m, p] - loc23) * dvol
    return f, k, energy


# -- the interfaces --------------------------------------------------------------------------


@njit(cache=True)
def _smooth_contact(dn, stiffness, gap):
    """The traction (local) and its derivative of lips that meet in compression, the
    penalty ``K dn`` smoothed over ``|dn| < g`` by ``−K (g − dn)² / (4g)`` (continuous with
    its slope), nothing beyond ``g``."""
    t = np.zeros(3)
    if dn <= -gap:
        t[0] = stiffness * dn
        return t, stiffness
    if dn >= gap:
        return t, 0.0
    t[0] = -stiffness * (gap - dn) ** 2 / (4.0 * gap)
    return t, stiffness * (gap - dn) / (2.0 * gap)


@njit(cache=True)
def _interface(xr, um, up, kind, par, hist, hist_new, points, tangent):
    """The forces (24: the four minus nodes, then the four plus nodes), their tangent and
    the new states of the points of an interface element: reference positions ``xr`` (4 x
    3) of its node pairs, displacements of the minus and plus nodes, the law, the states
    ``hist`` (points x STATE) at the start of the step, the points of integration."""
    f = np.zeros(24)
    k = np.zeros((24, 24))
    for q in range(points.shape[0]):
        xi, eta, wq = points[q, 0], points[q, 1], points[q, 2]
        n, dxi, deta = _shape(xi, eta)
        t1r = np.zeros(3)
        t2r = np.zeros(3)
        t1 = np.zeros(3)
        t2 = np.zeros(3)
        jump = np.zeros(3)
        for c in range(4):
            for a in range(3):
                xm = xr[c, a] + 0.5 * (um[c, a] + up[c, a])
                t1r[a] += dxi[c] * xr[c, a]
                t2r[a] += deta[c] * xr[c, a]
                t1[a] += dxi[c] * xm
                t2[a] += deta[c] * xm
                jump[a] += n[c] * (up[c, a] - um[c, a])
        nr = _cross(t1r, t2r)
        area = math.sqrt(nr @ nr) * wq
        nn = _cross(t1, t2)
        nn /= math.sqrt(nn @ nn)
        s1 = t1 / math.sqrt(t1 @ t1)
        s2 = _cross(nn, s1)
        rot = np.empty((3, 3))
        for a in range(3):
            rot[0, a] = nn[a]
            rot[1, a] = s1[a]
            rot[2, a] = s2[a]
        local = rot @ jump
        if kind < 0:  # the lips of a precrack: a contact smoothed over the gap par[1]
            trac, dn_t = _smooth_contact(local[0], par[0], par[1])
            for m in range(STATE):
                hist_new[q, m] = hist[q, m]
            hist_new[q, 4] = local[0]
        else:
            trac = _law(kind, par, local, hist[q], hist_new[q])
        tg = rot.T @ trac
        for c in range(4):
            for a in range(3):
                f[3 * c + a] -= n[c] * tg[a] * area
                f[12 + 3 * c + a] += n[c] * tg[a] * area
        if tangent:
            if kind < 0:
                dl = np.zeros((3, 3))
                dl[0, 0] = dn_t
            else:
                dl = _law_tangent(kind, par, local, hist[q])
            dt = rot.T @ dl @ rot
            for c in range(4):
                for e in range(4):
                    blk = n[c] * n[e] * area
                    for a in range(3):
                        for b in range(3):
                            v = blk * dt[a, b]
                            k[12 + 3 * c + a, 12 + 3 * e + b] += v
                            k[3 * c + a, 3 * e + b] += v
                            k[12 + 3 * c + a, 3 * e + b] -= v
                            k[3 * c + a, 12 + 3 * e + b] -= v
    return f, k


@njit(cache=True, parallel=True)
def _dissipative(nodes, minus, plus, u, kind, par, hist, points, out):
    """The dissipative forces ``f − f*`` of interface elements at their committed states
    (Verhoosel et al. 2009, equations 47-49): at each point, ``t − D_t δ`` with ``D_t δ``
    the derivative of the traction along the separation itself, taken forwards (the
    loading of a point on its surface of damage; the secant elsewhere, where it is 0)."""
    for e in prange(minus.shape[0]):
        new = np.empty(STATE)
        for q in range(points.shape[0]):
            xi, eta, wq = points[q, 0], points[q, 1], points[q, 2]
            n, dxi, deta = _shape(xi, eta)
            t1r = np.zeros(3)
            t2r = np.zeros(3)
            t1 = np.zeros(3)
            t2 = np.zeros(3)
            jump = np.zeros(3)
            for c in range(4):
                for a in range(3):
                    xr = nodes[minus[e, c], a]
                    um = u[3 * minus[e, c] + a]
                    up = u[3 * plus[e, c] + a]
                    t1r[a] += dxi[c] * xr
                    t2r[a] += deta[c] * xr
                    t1[a] += dxi[c] * (xr + 0.5 * (um + up))
                    t2[a] += deta[c] * (xr + 0.5 * (um + up))
                    jump[a] += n[c] * (up - um)
            nr = _cross(t1r, t2r)
            area = math.sqrt(nr @ nr) * wq
            nn = _cross(t1, t2)
            nn /= math.sqrt(nn @ nn)
            s1 = t1 / math.sqrt(t1 @ t1)
            s2 = _cross(nn, s1)
            rot = np.empty((3, 3))
            for a in range(3):
                rot[0, a] = nn[a]
                rot[1, a] = s1[a]
                rot[2, a] = s2[a]
            local = rot @ jump
            t0 = _law(kind, par, local, hist[e, q], new)
            eps = 1e-6
            t1s = _law(kind, par, (1.0 + eps) * local, hist[e, q], new)
            q_loc = t0 - (t1s - t0) / eps
            qg = rot.T @ q_loc
            for c in range(4):
                for a in range(3):
                    out[e, 3 * c + a] -= n[c] * qg[a] * area
                    out[e, 12 + 3 * c + a] += n[c] * qg[a] * area


def _new_states(n_elements: int, n_points: int) -> np.ndarray:
    return np.zeros((n_elements, n_points, STATE))


# -- assembly ----------------------------------------------------------------------------------


@njit(cache=True, parallel=True)
def _shells(nodes, elements, stretch, signature, zeta, cmat, nlayers, u, reference, tangent,
            fe, ke):  # fmt: skip
    """The forces (elements x 28) and tangents of the shells, in parallel."""
    for e in prange(elements.shape[0]):
        xr = np.empty((8, 3))
        ue = np.empty((8, 3))
        for a in range(8):
            for b in range(3):
                xr[a, b] = nodes[elements[e, a], b]
                ue[a, b] = u[3 * elements[e, a] + b]
        w = np.empty(4)
        for c in range(4):
            w[c] = u[stretch[e, c]]
        s = signature[e]
        nl = nlayers[s]
        f, k, _ = _sls(xr, ue, w, zeta[s, :nl], cmat[s, :nl], reference, tangent)
        fe[e] = f
        if tangent:
            ke[e] = k


@njit(cache=True, parallel=True)
def _interfaces(nodes, minus, plus, u, kind, par, hist, hist_new, points, tangent, fe, ke):
    """The forces (elements x 24) and tangents of interface elements, in parallel."""
    for e in prange(minus.shape[0]):
        xr = np.empty((4, 3))
        um = np.empty((4, 3))
        up = np.empty((4, 3))
        for c in range(4):
            for b in range(3):
                xr[c, b] = nodes[minus[e, c], b]
                um[c, b] = u[3 * minus[e, c] + b]
                up[c, b] = u[3 * plus[e, c] + b]
        f, k = _interface(xr, um, up, kind, par, hist[e], hist_new[e], points, tangent)
        fe[e] = f
        if tangent:
            ke[e] = k


def _grid(value, extent: float) -> np.ndarray:
    """The node coordinates along an axis: ``value`` elements of equal size, or the
    coordinates themselves (increasing, from 0 to ``extent``)."""
    if np.ndim(value) == 0:
        count = int(value)
        if count < 1:
            raise ValueError("a positive number of elements")
        return np.linspace(0.0, float(extent), count + 1)
    x = np.asarray(value, dtype=float)
    if x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("node coordinates: increasing")
    if abs(x[0]) > 1e-12 * extent or abs(x[-1] - extent) > 1e-9 * extent:
        raise ValueError("node coordinates: from 0 to the extent")
    return x


class LaminatePlate:
    """A flat rectangular laminate of plies as solid-like shells, split into sublaminates
    by the planes where it may delaminate, whose interfaces are cohesive (see the module).

    ``length`` x ``width`` in ``x`` and ``y``; ``stack``: the plies from the bottom up,
    pairs ``(ply, angle)`` (a :class:`~morphogen.laminates.plies.Ply` and its angle in
    degrees from ``x``); ``nx``, ``ny``: the numbers of elements along ``x`` and ``y``, or
    the coordinates of their nodes; ``delaminations``: the interfaces that may open, by the
    number of plies under them (1 to ``len(stack) - 1``); ``law``: their cohesive law;
    ``bonded``: a function of the centres ``(x, y)`` of the elements of an interface and of
    its number, true where it is bonded (the rest: pre-existing delaminations, lips that
    only meet in compression, of the ``contact`` stiffness, by default a tenth of the law's
    penalty, smoothed over a hundredth of its opening at onset); ``through``: the elements
    through each sublaminate; ``integration`` of the interfaces, ``"newton_cotes"`` or
    ``"gauss"``. The plies of an element keep their own stiffness through its thickness
    (layered integration)."""

    def __init__(self, length: float, width: float, stack, nx, ny, *, delaminations=(),
                 law=None, bonded=None, through=1, integration: str = "newton_cotes",
                 contact: float | None = None, reference=(1.0, 0.0, 0.0)):  # fmt: skip
        from morphogen.fracture.cohesive import Contact

        self.length, self.width = float(length), float(width)
        self.stack = [(ply, float(angle)) for ply, angle in stack]
        if not self.stack:
            raise ValueError("stack: at least one ply")
        self.x = _grid(nx, self.length)
        self.y = _grid(ny, self.width)
        cuts = sorted({int(k) for k in delaminations})
        if any(k < 1 or k >= len(self.stack) for k in cuts):
            raise ValueError("delaminations: interfaces between plies, 1 to len(stack) - 1")
        if cuts and law is None:
            raise ValueError("delaminations: a cohesive law")
        if integration not in ("newton_cotes", "gauss"):
            raise ValueError("integration: 'newton_cotes' or 'gauss'")
        self.delaminations, self.law = cuts, law
        self.points = NEWTON_COTES if integration == "newton_cotes" else GAUSS_2X2
        self.reference = np.asarray(reference, dtype=float)
        tops = np.cumsum([ply.thickness for ply, _ in self.stack])
        self.z_plies = np.concatenate([[0.0], tops])
        self.thickness = float(tops[-1])
        groups = [0, *cuts, len(self.stack)]
        n_groups = len(groups) - 1
        through = [int(through)] * n_groups if np.ndim(through) == 0 else [int(t) for t in through]
        if len(through) != n_groups or min(through) < 1:
            raise ValueError("through: a positive number of elements per sublaminate")
        # the sheets of nodes: each sublaminate has its own, split at the delaminations
        sheets, sheet_of = [], []
        for g in range(n_groups):
            z0, z1 = self.z_plies[groups[g]], self.z_plies[groups[g + 1]]
            first = len(sheets)
            sheets.extend(np.linspace(z0, z1, through[g] + 1))
            sheet_of.append(list(range(first, first + through[g] + 1)))
        nxn, nyn = len(self.x), len(self.y)
        per = nxn * nyn
        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        self.nodes = np.vstack([np.column_stack([xx.ravel(), yy.ravel(), np.full(per, z)])
                                for z in sheets])  # fmt: skip
        self.sheets = np.array(sheets)

        def ids(sheet, i, j):
            return sheet * per + i * nyn + j

        ii, jj = np.meshgrid(np.arange(nxn - 1), np.arange(nyn - 1), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        quad = [(ii, jj), (ii + 1, jj), (ii + 1, jj + 1), (ii, jj + 1)]
        elements, signature, group_of = [], [], []
        signatures = []
        for g in range(n_groups):
            for e in range(through[g]):
                zb, zt = sheets[sheet_of[g][e]], sheets[sheet_of[g][e + 1]]
                signature.append(np.full(len(ii), len(signatures)))
                signatures.append(self._layers(zb, zt))
                bottom = [ids(sheet_of[g][e], a, b) for a, b in quad]
                top = [ids(sheet_of[g][e + 1], a, b) for a, b in quad]
                elements.append(np.column_stack(bottom + top))
                group_of.append(np.full(len(ii), g))
        self.elements = np.vstack(elements).astype(np.int64)
        self.signature = np.concatenate(signature).astype(np.int64)
        self.group = np.concatenate(group_of)
        lmax = max(len(s) for s in signatures)
        self.zeta = np.zeros((len(signatures), lmax, 2))
        self.cmat = np.zeros((len(signatures), lmax, 6, 6))
        self.nlayers = np.array([len(s) for s in signatures], dtype=np.int64)
        for k, layers in enumerate(signatures):
            for m, (z0, z1, c) in enumerate(layers):
                self.zeta[k, m] = (z0, z1)
                self.cmat[k, m] = c
        n_nodes = len(self.nodes)
        self.n_dofs = 3 * n_nodes + 4 * len(self.elements)
        self.stretch = (3 * n_nodes + np.arange(4 * len(self.elements))).reshape(-1, 4)
        # the interfaces: the top sheet of a sublaminate against the bottom one of the next
        centres = np.column_stack([0.5 * (self.x[ii] + self.x[ii + 1]),
                                   0.5 * (self.y[jj] + self.y[jj + 1])])  # fmt: skip
        minus, plus, which, bound = [], [], [], []
        for g, k in enumerate(cuts):
            below, above = sheet_of[g][-1], sheet_of[g + 1][0]
            minus.append(np.column_stack([ids(below, a, b) for a, b in quad]))
            plus.append(np.column_stack([ids(above, a, b) for a, b in quad]))
            which.append(np.full(len(ii), k))
            mask = np.ones(len(ii), dtype=bool) if bonded is None else np.asarray(
                bonded(centres[:, 0], centres[:, 1], k), dtype=bool)  # fmt: skip
            if mask.shape != (len(ii),):
                raise ValueError("bonded: one value per element of an interface")
            bound.append(mask)
        if cuts:
            self.minus = np.vstack(minus).astype(np.int64)
            self.plus = np.vstack(plus).astype(np.int64)
            self.interface = np.concatenate(which)
            self.bonded = np.concatenate(bound)
        else:
            self.minus = self.plus = np.zeros((0, 4), dtype=np.int64)
            self.interface = np.zeros(0, dtype=np.int64)
            self.bonded = np.zeros(0, dtype=bool)
        self.centres = np.tile(centres, (len(cuts), 1)) if cuts else np.zeros((0, 2))
        stiffness = contact
        if stiffness is None and law is not None:  # stiff against the arms, not as the law
            stiffness = 0.1 * penalty_of(law)
        self.contact = Contact(stiffness) if cuts else None
        #: the lips of the precracks: their penalty and the gap over which it is smoothed
        gap = 0.01 * _onset(law) if law is not None else 0.0
        self._lips = np.array([stiffness or 0.0, gap, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-9, 0.0, 0.0,
                               0.0])  # fmt: skip
        self._patterns()
        self.reset()

    def _layers(self, zb: float, zt: float) -> list:
        """The plies of an element from ``zb`` to ``zt``: ranges of ``ζ`` and stiffnesses,
        consecutive identical plies merged."""
        out = []
        for (ply, angle), z0, z1 in zip(self.stack, self.z_plies[:-1], self.z_plies[1:],
                                         strict=True):  # fmt: skip
            lo, hi = max(z0, zb), min(z1, zt)
            if hi - lo <= 1e-12 * self.thickness:
                continue
            c = ply_stiffness(ply, angle)
            a, b = 2 * (lo - zb) / (zt - zb) - 1, 2 * (hi - zb) / (zt - zb) - 1
            if out and np.array_equal(out[-1][2], c):
                out[-1] = (out[-1][0], b, c)
            else:
                out.append((a, b, c))
        return out

    def _patterns(self) -> None:
        from morphogen.fracture.pfczm import _pattern

        node_dofs = (3 * self.elements[:, :, None] + np.arange(3)).reshape(len(self.elements), 24)
        self._shell_dofs = np.hstack([node_dofs, self.stretch])
        both = np.hstack([self.minus, self.plus])
        self._interface_dofs = (3 * both[:, :, None] + np.arange(3)).reshape(len(both), 24)
        all_dofs = [self._shell_dofs]
        if len(both):
            pad = np.repeat(self._interface_dofs[:, :1], NDOF - 24, axis=1)
            all_dofs.append(np.hstack([self._interface_dofs, pad]))
        self._indptr, self._indices, _, _ = _pattern(np.vstack(all_dofs), self.n_dofs)
        self._map_shell = _pattern_map(self._indptr, self._indices, self._shell_dofs)
        self._map_interface = _pattern_map(self._indptr, self._indices, self._interface_dofs)

    # -- the state ---------------------------------------------------------------------------

    def reset(self) -> None:
        """Sound interfaces (pre-existing delaminations broken)."""
        n_points = len(self.points)
        self.state = _new_states(len(self.minus), n_points)
        self.trial = self.state.copy()

    def commit(self) -> None:
        self.state = self.trial.copy()

    def grew(self) -> bool:
        """Whether the trial grew the history of a point of an interface."""
        if not len(self.minus):
            return False
        hist, trial = self.state[..., 0], self.trial[..., 0]
        reach = 1e-12 * max(1.0, float(np.abs(hist).max(initial=0.0)))
        return bool(np.any(trial - hist > reach))

    def forces(self, u: np.ndarray, tangent: bool):
        """The internal forces of the displacement ``u`` (with the stretches of the
        elements) and their tangent, from the committed state of the interfaces (the
        new one kept as a trial)."""
        import scipy.sparse as sp

        n = self.n_dofs
        ne = len(self.elements)
        fe = np.zeros((ne, NDOF))
        ke = np.zeros((ne, NDOF, NDOF)) if tangent else np.zeros((1, NDOF, NDOF))
        _shells(self.nodes, self.elements, self.stretch, self.signature, self.zeta, self.cmat,
                self.nlayers, u, self.reference, tangent, fe, ke)  # fmt: skip
        f = np.bincount(self._shell_dofs.ravel(), fe.ravel(), minlength=n)
        data = np.zeros(len(self._indices))
        if tangent:
            np.add.at(data, self._map_shell.ravel(), ke.ravel())
        self.trial = self.state.copy()
        if len(self.minus):
            ni = len(self.minus)
            fi = np.zeros((ni, 24))
            ki = np.zeros((ni, 24, 24)) if tangent else np.zeros((1, 24, 24))
            for law, mask in ((self.law, self.bonded), (None, ~self.bonded)):
                sel = np.flatnonzero(mask)
                if not len(sel):
                    continue
                kind, par = (law.kind, law.params()) if law is not None else (-1, self._lips)
                hist = np.ascontiguousarray(self.state[sel])
                new = np.zeros_like(hist)
                fs = np.zeros((len(sel), 24))
                ks = np.zeros((len(sel), 24, 24)) if tangent else np.zeros((1, 24, 24))
                _interfaces(self.nodes, self.minus[sel], self.plus[sel], u, kind, par, hist,
                            new, self.points, tangent, fs, ks)  # fmt: skip
                fi[sel] = fs
                if tangent:
                    ki[sel] = ks
                self.trial[sel] = new
            f += np.bincount(self._interface_dofs.ravel(), fi.ravel(), minlength=n)
            if tangent:
                np.add.at(data, self._map_interface.ravel(), ki.ravel())
        if not tangent:
            return f, None
        k = sp.csr_matrix((data, self._indices, self._indptr), shape=(n, n))
        return f, k

    def dissipative_forces(self, u: np.ndarray) -> np.ndarray:
        """The dissipative forces ``f − f*`` of the committed state at ``u`` (Verhoosel et al.
        2009): the shells are elastic (``S = C E``: ``f* = f``) and the lips of the
        precracks too; at each point of the bonded interfaces, ``t − D_t δ``."""
        out = np.zeros(self.n_dofs)
        sel = np.flatnonzero(self.bonded)
        if not len(sel):
            return out
        q = np.zeros((len(sel), 24))
        _dissipative(self.nodes, self.minus[sel], self.plus[sel], u, self.law.kind,
                     self.law.params(), np.ascontiguousarray(self.state[sel]), self.points,
                     q)  # fmt: skip
        return np.bincount(self._interface_dofs[sel].ravel(), q.ravel(), minlength=self.n_dofs)

    # -- the results -------------------------------------------------------------------------

    def damage(self, state=None) -> np.ndarray:
        """The damage of the points of the interfaces (elements x points; 1 for the
        pre-existing delaminations)."""
        from morphogen.fracture.cohesive import _damage

        hist = (self.state if state is None else state)[..., 0]
        out = np.ones_like(hist)
        if self.law is not None and len(hist):
            par = self.law.params()
            vec = np.vectorize(lambda h: _damage(self.law.kind, par, h))
            out[self.bonded] = vec(hist[self.bonded])
        return out

    def delaminated_area(self, state=None, threshold: float = 0.999) -> float:
        """The area of the bonded interfaces whose points are broken (their share of each
        element)."""
        if not len(self.minus):
            return 0.0
        areas = self._interface_areas()
        broken = (self.damage(state) >= threshold).mean(axis=1)
        return float(areas[self.bonded] @ broken[self.bonded])

    def _interface_areas(self) -> np.ndarray:
        x = self.nodes[self.minus]
        a = np.cross(x[:, 1] - x[:, 0], x[:, 3] - x[:, 0])
        return np.linalg.norm(a, axis=1)

    def select(self, *, x=None, y=None, z=None, tol: float | None = None) -> np.ndarray:
        """The nodes at the given coordinates (each None for any)."""
        tol = 1e-9 * max(self.length, self.width, self.thickness) if tol is None else tol
        keep = np.ones(len(self.nodes), dtype=bool)
        for axis, value in enumerate((x, y, z)):
            if value is not None:
                keep &= np.abs(self.nodes[:, axis] - float(value)) <= tol
        return np.flatnonzero(keep)

    def dofs(self, nodes, components) -> np.ndarray:
        """The dofs of the components (0, 1, 2) of the nodes."""
        nodes = np.atleast_1d(np.asarray(nodes, dtype=np.int64))
        comps = np.atleast_1d(np.asarray(components, dtype=np.int64))
        return (3 * nodes[:, None] + comps[None, :]).ravel()


def _pattern_map(indptr, indices, dofs) -> np.ndarray:
    """The positions in the CSR data of the entries of the element blocks on ``dofs``."""
    ne, k = dofs.shape
    n = len(indptr) - 1
    keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr)) * n + indices
    rows = np.repeat(dofs, k, axis=1).astype(np.int64)
    cols = np.tile(dofs, (1, k)).astype(np.int64)
    return np.searchsorted(keys, (rows * n + cols).ravel()).reshape(ne, k, k)


def _onset(law) -> float:
    """The separation at which a cohesive law starts to soften (a scale of its openings)."""
    from morphogen.fracture.cohesive import BILINEAR, EXPONENTIAL

    par = law.params()
    if law.kind == BILINEAR:
        return float(min(par[1], par[2]) / par[0])
    if law.kind == EXPONENTIAL:
        return float(par[1] / (math.e * par[0]))
    return float(min(par[0], par[1]) * (par[3] if law.kind == 4 else 1.0))


def penalty_of(law) -> float:
    """The stiffness of a cohesive law against the interpenetration of its lips."""
    from morphogen.fracture.cohesive import BILINEAR, CONTACT, EXPONENTIAL

    par = law.params()
    if law.kind in (BILINEAR, CONTACT):
        return float(par[0])
    if law.kind == EXPONENTIAL:
        return float(par[3])
    return float(par[5])


# -- specimens -------------------------------------------------------------------------------


class DelaminationResult:
    """The path of a delamination specimen: its ``displacement`` (the opening of a double
    cantilever beam, the deflection under the load otherwise) and ``force`` at each step,
    the ``crack`` length (the precrack plus the delaminated area over the width), the energy
    each step ``dissipated``, the ``control`` of each step and the :class:`~morphogen.
    fracture.control.Path` itself."""

    def __init__(self, displacement, force, crack, path):
        self.displacement = np.asarray(displacement, dtype=float)
        self.force = np.asarray(force, dtype=float)
        self.crack = np.asarray(crack, dtype=float)
        self.path = path
        self.dissipated = path.dissipated
        self.control = path.control

    @property
    def peak(self) -> float:
        """The largest force of the path."""
        return float(self.force.max())

    def peak_before(self, crack: float) -> float:
        """The largest force while the crack is shorter than ``crack`` (that of its
        initiation, before it reaches a load or a support)."""
        return float(self.force[self.crack < crack].max())

    def rows(self) -> list[dict]:
        return [{"displacement": float(d), "force": float(f), "crack": float(a),
                 "dissipated": float(e), "control": int(c)}
                for d, f, a, e, c in zip(self.displacement, self.force, self.crack,
                                         self.dissipated, self.control, strict=True)]  # fmt: skip


def _x_grid(length: float, start: float, stop: float, size: float, coarse: float) -> np.ndarray:
    """Nodes along ``x``: elements of ``size`` from ``start`` to ``stop`` (the way of the
    delamination), of at most ``coarse`` elsewhere."""
    start, stop = max(0.0, start), min(length, stop)
    parts = [np.linspace(start, stop, max(1, round((stop - start) / size)) + 1)]
    if start > 0:
        parts.append(np.linspace(0.0, start, max(1, math.ceil(start / coarse)) + 1))
    if stop < length:
        parts.append(np.linspace(stop, length, max(1, math.ceil((length - stop) / coarse)) + 1))
    return np.unique(np.round(np.concatenate(parts), 12))


class DelaminationSpecimen:
    """A specimen of the tests of delamination: a :class:`LaminatePlate` of two arms (the
    plies of each, or one ply of the arm's thickness), split at its mid-plane beyond its
    precrack, its supports and loads. Built by :func:`double_cantilever_beam`,
    :func:`end_notched_flexure` and :func:`mixed_mode_bending`."""

    def __init__(self, kind: str, plate: LaminatePlate, prescribed, forces, measure,
                 precrack: float, width: float, **info):  # fmt: skip
        self.kind, self.plate = kind, plate
        self.prescribed, self.forces = prescribed, forces
        self._measure = measure
        self.precrack, self.width = float(precrack), float(width)
        self.info = info

    def run(self, load: float, steps: int = 40, *, control=None, tol: float = 1e-6,
            max_newton: int = 25, fields: bool = False,
            strict: bool = False) -> DelaminationResult:  # fmt: skip
        """Load the specimen to ``load`` times its unit loading (a displacement of the
        opening or the deflection; the total force of the lever of a mixed-mode bending
        test) in ``steps`` steps, past its snap-backs under a
        :class:`~morphogen.fracture.control.DissipationControl` (``measure="nonlinear"``:
        the dissipation of Verhoosel et al. 2009, which the large rotations of the arms do
        not blur). Where no step converges the path ends, ``result.path.info["stopped"]``
        saying why (``strict``: raise instead)."""
        from morphogen.fracture.control import follow_path

        self.plate.reset()
        cracks = []

        class _Tracked:  # the plate, recording the crack of each converged state
            def __init__(self, plate):
                self.plate, self.n_dofs = plate, plate.n_dofs

            def forces(self, u, tangent):
                return self.plate.forces(u, tangent)

            def grew(self):
                return self.plate.grew()

            def dissipative_forces(self, u):
                return self.plate.dissipative_forces(u)

            def commit(self):
                self.plate.commit()
                cracks.append(self.plate.delaminated_area())

        tracked = _Tracked(self.plate)
        path = follow_path(tracked, self.prescribed, load=load, steps=steps, forces=self.forces,
                           control=control, tol=tol, max_newton=max_newton, fields=True,
                           strict=strict)  # fmt: skip
        disp, force = self._measure(path)
        crack = self.precrack + np.concatenate([[0.0], cracks]) / self.width
        if not fields:
            path.fields = []
        return DelaminationResult(disp, force, crack, path)


def _arms(ply, thickness: float, layup):
    """The stack of two arms: one ply of the arm's thickness each, or the ``layup`` (angles
    from the bottom, the ply's own thickness) whose middle is the delamination."""
    if layup is None:
        arm = ply.with_thickness(0.5 * thickness)
        return [(arm, 0.0), (arm, 0.0)], 1
    angles = [float(a) for a in layup]
    if len(angles) % 2:
        raise ValueError("layup: an even number of plies (the delamination in the middle)")
    return [(ply, a) for a in angles], len(angles) // 2


def double_cantilever_beam(ply, *, length: float, width: float, thickness: float,
                           precrack: float, law, layup=None, size: float = 0.5,
                           coarse: float = 5.0, ny: int = 1, reach: float | None = None,
                           integration: str = "newton_cotes") -> DelaminationSpecimen:  # fmt: skip
    """The double cantilever beam (mode I; ASTM D5528): a beam of ``length`` x ``width``
    x ``thickness`` (both arms) of plies ``ply`` (one per arm, or the ``layup``), opened at
    its end ``x = 0`` by hinges on the faces of its precrack (``precrack`` long): the
    hinges move by ``±½`` of the opening per unit load, free to turn. Elements of ``size``
    along the way of the delamination (to ``precrack + reach``, by default half the rest of
    the beam), of ``coarse`` elsewhere, ``ny`` across. The force is that of the upper
    hinge."""
    stack, cut = _arms(ply, thickness, layup)
    reach = 0.5 * (length - precrack) if reach is None else float(reach)
    x = _x_grid(length, precrack - 2 * size, precrack + reach, size, coarse)
    plate = LaminatePlate(length, width, stack, x, ny, delaminations=[cut], law=law,
                          bonded=lambda cx, cy, k: cx > precrack,
                          integration=integration)  # fmt: skip
    mid = plate.z_plies[cut]
    end = plate.select(x=0.0)
    z = plate.nodes[end, 2]
    top, bottom = end[z > mid + 1e-9 * thickness], end[z < mid - 1e-9 * thickness]
    hinges = end[np.abs(z - mid) <= 1e-9 * thickness]
    pin = hinges[plate.nodes[hinges, 1] <= 1e-9 * width]
    prescribed = [(plate.dofs(top, 2), 0.5), (plate.dofs(bottom, 2), -0.5),
                  (plate.dofs(hinges, 0), 0.0), (plate.dofs(pin, 1), 0.0)]  # fmt: skip

    def measure(path):
        return path.loads, path.forces[:, 0]

    return DelaminationSpecimen("dcb", plate, prescribed, None, measure, precrack, width,
                                thickness=thickness)  # fmt: skip


def _three_point(ply, half_span, width, thickness, precrack, law, layup, size, coarse, ny,
                 reach, integration):  # fmt: skip
    stack, cut = _arms(ply, thickness, layup)
    length = 2.0 * half_span
    reach = half_span - precrack if reach is None else float(reach)
    x = _x_grid(length, precrack - 2 * size, precrack + reach, size, coarse)
    x = np.unique(np.concatenate([x, [half_span]]))
    plate = LaminatePlate(length, width, stack, x, ny, delaminations=[cut], law=law,
                          bonded=lambda cx, cy, k: cx > precrack,
                          integration=integration)  # fmt: skip
    left = plate.select(x=0.0, z=0.0)
    right = plate.select(x=length, z=0.0)
    middle = plate.select(x=half_span, z=plate.thickness)
    pin = left[plate.nodes[left, 1] <= 1e-9 * width]
    supports = [(plate.dofs(left, 2), 0.0), (plate.dofs(right, 2), 0.0),
                (plate.dofs(left, 0), 0.0), (plate.dofs(pin, 1), 0.0)]  # fmt: skip
    return plate, cut, supports, middle


def end_notched_flexure(ply, *, half_span: float, width: float, thickness: float,
                        precrack: float, law, layup=None, size: float = 0.5,
                        coarse: float = 5.0, ny: int = 1, reach: float | None = None,
                        integration: str = "newton_cotes") -> DelaminationSpecimen:  # fmt: skip
    """The end-notched flexure (mode II; ASTM D7905): a beam on supports ``2 half_span``
    apart (its whole length), its precrack from the support at ``x = 0``, pushed down at
    mid-span (the deflection per unit load); the lips of the precrack meet in compression.
    The force is that of the nose."""
    plate, _, supports, middle = _three_point(ply, half_span, width, thickness, precrack, law,
                                              layup, size, coarse, ny, reach,
                                              integration)  # fmt: skip
    prescribed = [(plate.dofs(middle, 2), -1.0), *supports]

    def measure(path):
        return path.loads, -path.forces[:, 0]

    return DelaminationSpecimen("enf", plate, prescribed, None, measure, precrack, width,
                                half_span=half_span, thickness=thickness)  # fmt: skip


def mixed_mode_bending(ply, *, half_span: float, width: float, thickness: float,
                       precrack: float, law, lever: float, layup=None, size: float = 0.5,
                       coarse: float = 5.0, ny: int = 1, reach: float | None = None,
                       integration: str = "newton_cotes") -> DelaminationSpecimen:  # fmt: skip
    """The mixed-mode bending test (Reeder & Crews 1990; ASTM D6671): the end-notched beam
    whose upper arm is also pulled up at its cracked end by the lever of length ``lever``
    (``c``) that pushes the mid-span down: per unit total force ``P`` of the lever, the end
    pulls ``c / L`` and the mid-span pushes ``(c + L) / L`` (``L`` the half-span), dead
    loads that grow with the load factor (the force, under the control of the dissipation
    past the peak). The displacement is the mean of the deflection of the mid-span and the
    opening of the end, weighted as the lever weighs them (that of its loading point,
    ``((c + L) δ_m + c δ_e) / L``); the force is ``P``."""
    plate, cut, supports, middle = _three_point(ply, half_span, width, thickness, precrack,
                                                law, layup, size, coarse, ny, reach,
                                                integration)  # fmt: skip
    mid = plate.z_plies[cut]
    end = plate.select(x=0.0)
    upper = end[plate.nodes[end, 2] > mid + 1e-9 * thickness]
    c, half = float(lever), float(half_span)
    forces = np.zeros(plate.n_dofs)
    forces[plate.dofs(upper, 2)] = (c / half) / len(upper)
    forces[plate.dofs(middle, 2)] = -((c + half) / half) / len(middle)
    end_dofs, middle_dofs = plate.dofs(upper, 2), plate.dofs(middle, 2)

    def measure(path):
        u = np.array(path.fields)
        opening = u[:, end_dofs].mean(axis=1)
        deflection = -u[:, middle_dofs].mean(axis=1)
        return ((c + half) * deflection + c * opening) / half, path.loads

    return DelaminationSpecimen("mmb", plate, supports, forces, measure, precrack, width,
                                half_span=half_span, thickness=thickness, lever=c)  # fmt: skip


# -- closed forms ---------------------------------------------------------------------------


def corrected_length(ply, arm: float) -> float:
    """The correction ``χ h`` of the length of the cantilevers of a double cantilever beam
    of arms of thickness ``h`` (Williams 1989): ``χ = sqrt(E11 / (11 G13) (3 − 2 (Γ / (1 +
    Γ))²))``, ``Γ = 1.18 sqrt(E11 E22) / G13``."""
    gamma = 1.18 * math.sqrt(ply.E1 * ply.E2) / ply.G13
    chi = math.sqrt(ply.E1 / (11.0 * ply.G13) * (3.0 - 2.0 * (gamma / (1.0 + gamma)) ** 2))
    return chi * arm


def dcb_force(ply, *, width: float, arm: float, crack, toughness: float):
    """The force at which a double cantilever beam of arms of thickness ``arm`` propagates
    a crack of length ``crack`` by the corrected beam theory: ``P = B sqrt(G E11 h³ / 12) /
    (a + χ h)``; and the opening there, ``δ = 2 P (a + χ h)³ / (3 E11 I)``, ``I = B h³ /
    12``."""
    a = np.asarray(crack, dtype=float) + corrected_length(ply, arm)
    inertia = width * arm**3 / 12.0
    force = width * math.sqrt(toughness * ply.E1 * arm**3 / 12.0) / a
    return force, 2.0 * force * a**3 / (3.0 * ply.E1 * inertia)


def enf_force(ply, *, width: float, arm: float, crack, toughness: float):
    """The force at which an end-notched flexure test of arms of thickness ``arm``
    propagates a crack of length ``crack`` by the beam theory (Russell & Street 1985):
    ``G_II = 9 P² a² / (16 B² E11 h³)`` (its deflection: :func:`enf_compliance`)."""
    a = np.asarray(crack, dtype=float)
    return np.sqrt(16.0 * width**2 * ply.E1 * arm**3 * toughness / (9.0 * a**2))


def enf_compliance(ply, *, width: float, arm: float, crack, half_span: float):
    """The compliance of an end-notched flexure test by the beam theory, ``(2 L³ + 3 a³) /
    (8 E11 B h³)``."""
    a = np.asarray(crack, dtype=float)
    return (2.0 * half_span**3 + 3.0 * a**3) / (8.0 * ply.E1 * width * arm**3)


def mmb_rates(ply, *, width: float, arm: float, crack: float, half_span: float, lever: float,
              force: float = 1.0) -> tuple[float, float]:  # fmt: skip
    """The energy release rates of modes I and II of a mixed-mode bending test under the
    total force ``P`` of its lever, by the beam theory (Reeder & Crews 1990): the loads of
    the modes ``P_I = P (3c − L) / (4L)``, ``P_II = P (c + L) / L``, ``G_I = 12 P_I² a² / (B² h³
    E11)``, ``G_II = 9 P_II² a² / (16 B² h³ E11)``."""
    c, half = float(lever), float(half_span)
    p1 = force * (3.0 * c - half) / (4.0 * half)
    p2 = force * (c + half) / half
    k = width**2 * arm**3 * ply.E1
    return 12.0 * p1**2 * crack**2 / k, 9.0 * p2**2 * crack**2 / (16.0 * k)


def mmb_lever(ratio: float, half_span: float) -> float:
    """The lever ``c`` of a mixed-mode bending test whose modes are in the ratio ``G_II / (G_I
    + G_II) = ratio`` (beam theory; Reeder & Crews 1990; Camanho & Dávila 2002, eq. 70):
    ``G_I / G_II = 4/3 ((3c − L)/(c + L))²``, for ``c ≥ L/3``."""
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio: G_II / G_T in (0, 1)")
    q = math.sqrt(0.75 * (1.0 - ratio) / ratio)  # (3c - L) / (c + L)
    return half_span * (1.0 + q) / (3.0 - q)


def bk_toughness(ratio, mode_I: float, mode_II: float, eta: float):
    """The mixed-mode toughness of Benzeggagh & Kenane, ``G_Ic + (G_IIc − G_Ic) (G_II /
    G_T)^η``."""
    return mode_I + (mode_II - mode_I) * np.asarray(ratio, dtype=float) ** eta
