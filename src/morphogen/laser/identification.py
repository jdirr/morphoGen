"""The flow laws and the anisotropy of metal sheets, treated ones included, from the
deformation measured over a test and its force.

:class:`PlasticSheet` is the law of a rolled sheet for the virtual fields method
(:mod:`morphogen.behaviours.virtual_fields`): isotropic elasticity (given), a flow law
(:class:`~morphogen.laser.materials.FlowLaw`: Ludwik, Voce or Swift) and a criterion, von
Mises', Hill's 1948 one by its Lankford coefficients, or Barlat's Yld2000-2d by the
quantities it was made for: the yield stresses at 45° and 90° from the rolling direction and
in equibiaxial tension over that along the rolling direction (``s45``, ``s90``, ``sb``),
the Lankford coefficients ``r0``, ``r45``, ``r90`` and the biaxial ratio ``rb``. The
eight coefficients α follow from them (Barlat et al. 2003), and nothing is lost: with the
flow law that of tension along the rolling direction, seven quantities are free, the
α themselves being one too many (all of them larger and the flow stress larger by as much
is the same sheet) and coming in pairs of sets of the same surface.

The stresses are those of the finite elements of :mod:`morphogen.laser.mechanics` (the
increment of each step in the frame of its rotation, plane stress, associated flow), with
their derivatives with respect to every parameter, exact: the equations of the return
mapping of each step, ``C⁻¹(σ − σ*) + Δp n(σ, α) = 0`` and ``σ_eq(σ, α) = σ_y(p + Δp)``,
differentiated and carried from step to step (Tortorelli & Michaleris 1994).

**Treated sheets.** A laser track and the base metal beside it are strained in the same
test: the points inside the track and those outside carry two laws, both found from one
test (one law per label of the points of the
:class:`~morphogen.behaviours.virtual_fields.FieldTest`). :func:`pattern_test` makes such
a test by finite elements, its displacements read on the grid of a camera with their
noise, to find beforehand which pattern tells the two laws apart and how fine the strain
windows must be; :func:`law_error` measures the gap between two laws. A real sheet, crossed
by a laser weld, is in :mod:`morphogen.validation.welded_sheets`. Where the treated zones lie
across the pull, :func:`strength_profile` reads the strength along the strip without any law.

Typical use::

    from morphogen.behaviours.virtual_fields import identify_fields
    from morphogen.laser.identification import PlasticSheet
    from morphogen.laser.materials import FlowLaw

    start = PlasticSheet(FlowLaw("voce", 400.0, 300.0, 15.0), young=210e3)
    fit = identify_fields([start, start], test)     # test.labels: 0 base, 1 track
    print(fit.table())
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numba import njit, prange

from morphogen.behaviours.virtual_fields import FieldTest, phase_regions
from morphogen.laser.materials import FlowLaw
from morphogen.laser.mechanics import (
    Membrane,
    _first_increment,
    _flowm,
    _kinematics,
    hill_from_r,
    tensile_test,
    yld2000_from_data,
)
from morphogen.laser.patterns import distance_to_polyline
from morphogen.laser.specimen import Specimen

#: Revision of the kernels of :mod:`morphogen.laser.mechanics` compiled into those of this
#: module (``_flowm``, ``_first_increment``, ``_kinematics``): to change with them (the
#: caches of Numba)
_KERNELS = 1

#: The parameters of the flow laws, by their kind
FLOW_NAMES = {
    "ludwik": ("sigma0", "K", "n"),
    "voce": ("sigma0", "Q", "b"),
    "swift": ("sigma0", "K", "n"),
}
#: The parameters of the criterion of Hill (1948): the Lankford coefficients
HILL_NAMES = ("r0", "r45", "r90")
#: The parameters of the criterion Yld2000-2d: the yield stresses over that along the rolling
#: direction, the Lankford coefficients and the biaxial ratio
YLD_NAMES = ("s45", "s90", "sb", "r0", "r45", "r90", "rb")


# -- kernels ---------------------------------------------------------------------------


@njit(cache=True, error_model="numpy")
def _hardening_gradient(kind, s0, a, b, p, offset, out):  # pragma: no cover - compiled
    """The derivatives of the flow stress with respect to ``s0``, ``a`` and ``b``."""
    if kind == 1:
        e = math.exp(-b * p)
        out[0], out[1], out[2] = 1.0, 1.0 - e, a * p * e
    elif kind == 0:
        q = p + offset
        out[0] = 1.0
        out[1] = q**b if q > 0.0 else 0.0
        out[2] = a * q**b * math.log(q) if q > 0.0 else 0.0
        if offset > 0.0:
            out[1] -= offset**b
            out[2] -= a * offset**b * math.log(offset)
    else:
        e0 = (s0 / a) ** (1.0 / b)
        q = e0 + p
        h = a * b * q ** (b - 1.0)
        out[0] = h * e0 / (b * s0)
        out[1] = q**b - h * e0 / (b * a)
        out[2] = a * q**b * math.log(q) - h * e0 * math.log(s0 / a) / (b * b)


@njit(cache=True, error_model="numpy")
def _hill(s, c, n, N, fc, nc, level):  # pragma: no cover - compiled
    """Hill's 1948 equivalent stress of ``s`` (11, 22, 12 in the axes of the sheet), its
    gradient ``n``, its second derivatives ``N`` (``level`` ≥ 1) and those with the
    coefficients ``c`` (F, G, H, N; ``level`` 2): ``fc``, ``nc``."""
    F, G, H, M = c[0], c[1], c[2], c[3]
    g0 = (G + H) * s[0] - H * s[1]
    g1 = (F + H) * s[1] - H * s[0]
    g2 = 2.0 * M * s[2]
    f = math.sqrt(max(s[0] * g0 + s[1] * g1 + s[2] * g2, 0.0))
    if f <= 0.0:
        n[0] = n[1] = n[2] = 0.0
        N[:] = 0.0
        fc[:] = 0.0
        nc[:] = 0.0
        return 0.0
    n[0], n[1], n[2] = g0 / f, g1 / f, g2 / f
    if level >= 1:
        N[0, 0], N[0, 1], N[0, 2] = G + H, -H, 0.0
        N[1, 0], N[1, 1], N[1, 2] = -H, F + H, 0.0
        N[2, 0], N[2, 1], N[2, 2] = 0.0, 0.0, 2.0 * M
        for i in range(3):
            for j in range(3):
                N[i, j] = (N[i, j] - n[i] * n[j]) / f
    if level >= 2:
        d = s[0] - s[1]
        nc[0, 0], nc[0, 1], nc[0, 2] = 0.0, s[1], 0.0
        nc[1, 0], nc[1, 1], nc[1, 2] = s[0], 0.0, 0.0
        nc[2, 0], nc[2, 1], nc[2, 2] = d, -d, 0.0
        nc[3, 0], nc[3, 1], nc[3, 2] = 0.0, 0.0, 2.0 * s[2]
        for k in range(4):
            fc[k] = 0.5 * (nc[k, 0] * s[0] + nc[k, 1] * s[1] + nc[k, 2] * s[2]) / f
            for i in range(3):
                nc[k, i] = (nc[k, i] - n[i] * fc[k]) / f
    return f


@njit(cache=True, error_model="numpy")
def _even(x2, e):  # pragma: no cover - compiled
    """``(x²)^e``, by products for the usual exponents 6 and 8 of Yld2000-2d."""
    if e == 2.0:
        return x2 * x2
    if e == 3.0:
        return x2 * x2 * x2
    if e == 1.0:
        return x2
    return x2**e


@njit(cache=True, error_model="numpy")
def _yld(s, c, n, N, fc, nc, level):  # pragma: no cover - compiled
    """Yld2000-2d's equivalent stress ``(φ/2)^(1/a)``, as :func:`_hill` (``c``: α1 ... α8
    and the exponent ``a``), all its derivatives in closed form. The function depends on
    five numbers linear in the stress and in the α: the difference ``x`` and the shear
    ``x2`` of ``X' = L' σ``, the sum ``S``, the difference ``y`` and the shear ``y2`` of
    ``X'' = L'' σ``."""
    a = c[8]
    e = 0.5 * a
    s0, s1, s2 = s[0], s[1], s[2]
    # x, S and y: their gradients (0, 1) with the stress
    x_0, x_1 = (2.0 * c[0] + c[1]) / 3.0, -(c[0] + 2.0 * c[1]) / 3.0
    S_0 = (2.0 * c[2] - 2.0 * c[3] + 4.0 * c[4] - c[5]) / 9.0
    S_1 = (-c[2] + 4.0 * c[3] - 2.0 * c[4] + 2.0 * c[5]) / 9.0
    y_0 = (-6.0 * c[2] + 6.0 * c[3] + 12.0 * c[4] - 3.0 * c[5]) / 9.0
    y_1 = (3.0 * c[2] - 12.0 * c[3] - 6.0 * c[4] + 6.0 * c[5]) / 9.0
    x, x2 = x_0 * s0 + x_1 * s1, c[6] * s2
    S, y, y2 = S_0 * s0 + S_1 * s1, y_0 * s0 + y_1 * s1, c[7] * s2
    q = x * x + 4.0 * x2 * x2
    D = math.sqrt(y * y + 4.0 * y2 * y2)
    u, v = 0.5 * (3.0 * S - D), 0.5 * (3.0 * S + D)
    um, vm = _even(u * u, e - 1.0), _even(v * v, e - 1.0)
    if q > 0.0:
        t1 = _even(q, e - 1.0)
        phi = t1 * q
        t2 = a * (a - 2.0) * t1 / q
        t1 *= a
    else:
        phi = 0.0
        t1 = a if a <= 2.0 + 1e-12 else 0.0
        t2 = 0.0
    phi += um * u * u + vm * v * v
    if phi <= 0.0:
        n[:] = 0.0
        N[:] = 0.0
        fc[:] = 0.0
        nc[:] = 0.0
        return 0.0
    f = (0.5 * phi) ** (1.0 / a)
    du, dv = a * um * u, a * vm * v
    ddu, ddv = a * (a - 1.0) * um, a * (a - 1.0) * vm
    gS, gSS, gSD, gDD = 1.5 * (du + dv), 2.25 * (ddu + ddv), 0.75 * (ddv - ddu), 0.25 * (ddu + ddv)
    apart = D > 1e-8 * (abs(S) + abs(y) + abs(y2) + 1e-300)
    k = 0.5 * (dv - du) / D if apart else gDD  # (the principal values meet: its limit)
    # w = x grad x + 4 x2 grad x2, z = y grad y + 4 y2 grad y2 (= D grad D)
    w0, w1, w2 = x * x_0, x * x_1, 4.0 * x2 * c[6]
    z0, z1, z2 = y * y_0, y * y_1, 4.0 * y2 * c[7]
    g0 = t1 * w0 + gS * S_0 + k * z0
    g1 = t1 * w1 + gS * S_1 + k * z1
    g2 = t1 * w2 + k * z2
    fac = f / (a * phi)
    n[0], n[1], n[2] = fac * g0, fac * g1, fac * g2
    if level < 1:
        return f
    m2 = (1.0 / a - 1.0) * fac / phi
    h1 = gSD / D if apart else 0.0
    h2 = (gDD - k) / (D * D) if apart else 0.0
    N[0, 0] = t2 * w0 * w0 + t1 * x_0 * x_0 + gSS * S_0 * S_0 + 2.0 * h1 * S_0 * z0
    N[0, 0] += h2 * z0 * z0 + k * y_0 * y_0
    N[1, 1] = t2 * w1 * w1 + t1 * x_1 * x_1 + gSS * S_1 * S_1 + 2.0 * h1 * S_1 * z1
    N[1, 1] += h2 * z1 * z1 + k * y_1 * y_1
    N[0, 1] = t2 * w0 * w1 + t1 * x_0 * x_1 + gSS * S_0 * S_1 + h1 * (S_0 * z1 + z0 * S_1)
    N[0, 1] += h2 * z0 * z1 + k * y_0 * y_1
    N[0, 2] = t2 * w0 * w2 + h1 * S_0 * z2 + h2 * z0 * z2
    N[1, 2] = t2 * w1 * w2 + h1 * S_1 * z2 + h2 * z1 * z2
    N[2, 2] = t2 * w2 * w2 + 4.0 * t1 * c[6] * c[6] + h2 * z2 * z2 + 4.0 * k * c[7] * c[7]
    N[0, 0] = fac * N[0, 0] + m2 * g0 * g0
    N[1, 1] = fac * N[1, 1] + m2 * g1 * g1
    N[2, 2] = fac * N[2, 2] + m2 * g2 * g2
    N[0, 1] = N[1, 0] = fac * N[0, 1] + m2 * g0 * g1
    N[0, 2] = N[2, 0] = fac * N[0, 2] + m2 * g0 * g2
    N[1, 2] = N[2, 1] = fac * N[1, 2] + m2 * g1 * g2
    if level < 2:
        return f
    for r in range(8):
        if r == 0 or r == 1 or r == 6:
            d0, d1 = (2.0 / 3.0, -1.0 / 3.0) if r == 0 else (1.0 / 3.0, -2.0 / 3.0)
            if r == 6:
                d0 = d1 = 0.0
            dx = d0 * s0 + d1 * s1
            dx2 = s2 if r == 6 else 0.0
            dq = x * dx + 4.0 * x2 * dx2
            fa = t1 * dq
            b0 = t2 * dq * w0 + t1 * (dx * x_0 + x * d0)
            b1 = t2 * dq * w1 + t1 * (dx * x_1 + x * d1)
            b2 = t2 * dq * w2 + (8.0 * t1 * x2 if r == 6 else 0.0)
        else:
            if r == 2:
                e0, e1, d0, d1 = 2.0 / 9.0, -1.0 / 9.0, -6.0 / 9.0, 3.0 / 9.0
            elif r == 3:
                e0, e1, d0, d1 = -2.0 / 9.0, 4.0 / 9.0, 6.0 / 9.0, -12.0 / 9.0
            elif r == 4:
                e0, e1, d0, d1 = 4.0 / 9.0, -2.0 / 9.0, 12.0 / 9.0, -6.0 / 9.0
            elif r == 5:
                e0, e1, d0, d1 = -1.0 / 9.0, 2.0 / 9.0, -3.0 / 9.0, 6.0 / 9.0
            else:
                e0 = e1 = d0 = d1 = 0.0
            dS, dy = e0 * s0 + e1 * s1, d0 * s0 + d1 * s1
            dy2 = s2 if r == 7 else 0.0
            dz = y * dy + 4.0 * y2 * dy2  # D dD
            fa = gS * dS + k * dz
            dgS = gSS * dS + h1 * dz
            dk = h1 * dS + h2 * dz
            b0 = dgS * S_0 + gS * e0 + dk * z0 + k * (dy * y_0 + y * d0)
            b1 = dgS * S_1 + gS * e1 + dk * z1 + k * (dy * y_1 + y * d1)
            b2 = dk * z2 + (8.0 * k * y2 if r == 7 else 0.0)
        fc[r] = fac * fa
        nc[r, 0] = fac * b0 + m2 * fa * g0
        nc[r, 1] = fac * b1 + m2 * fa * g1
        nc[r, 2] = fac * b2 + m2 * fa * g2
    return f


@njit(cache=True, error_model="numpy")
def _criterion(s, c, n, N, fc, nc, level):  # pragma: no cover - compiled
    if c.shape[0] == 4:
        return _hill(s, c, n, N, fc, nc, level)
    return _yld(s, c, n, N, fc, nc, level)


@njit(cache=True, error_model="numpy")
def _solve3(A, B):  # pragma: no cover - compiled
    """The inverse of a symmetric 3 x 3 matrix, in ``B``."""
    a, b, c, d, e, f = A[0, 0], A[0, 1], A[0, 2], A[1, 1], A[1, 2], A[2, 2]
    c0, c1, c2 = d * f - e * e, c * e - b * f, b * e - c * d
    det = a * c0 + b * c1 + c * c2
    B[0, 0], B[0, 1], B[0, 2] = c0 / det, c1 / det, c2 / det
    B[1, 0], B[1, 1], B[1, 2] = c1 / det, (a * f - c * c) / det, (b * c - a * e) / det
    B[2, 0], B[2, 1], B[2, 2] = c2 / det, (b * c - a * e) / det, (a * d - b * b) / det


@njit(cache=True, error_model="numpy")
def _return(tr, p, law, c, C, Ci, sig, n, N, fc, nc, W):  # pragma: no cover
    """The return of the trial stress ``tr`` (axes of the sheet) to the surface: Newton's
    method with a line search on the residual, as :func:`morphogen.laser.mechanics.
    _yld_return` with the second derivatives in closed form; the stress in ``sig``, the
    normal and its derivatives in ``n``, ``N``; returns ``(Δp, converged)``."""
    seq = _criterion(tr, c, n, N, fc, nc, 0)
    sy = _flowm(law, p)[0]
    scale = max(sy, 1.0)
    Cn, r1, Xi, Xn, st, nt = W[0], W[1], W[2:5], W[5], W[6], W[7]
    nCn = 0.0
    for i in range(3):
        Cn[i] = C[i, 0] * n[0] + C[i, 1] * n[1] + C[i, 2] * n[2]
        nCn += n[i] * Cn[i]
    dg = _first_increment(seq, nCn, law, p) if seq > sy else 0.0
    for i in range(3):
        sig[i] = tr[i] - dg * Cn[i]
    A = np.empty((3, 3))
    for _ in range(60):
        seq = _criterion(sig, c, n, N, fc, nc, 1)
        sy, h = _flowm(law, p + dg)
        err = 0.0
        for i in range(3):
            r1[i] = dg * n[i]
            for j in range(3):
                r1[i] += Ci[i, j] * (sig[j] - tr[j])
            err += (r1[i] * C[0, 0]) ** 2
        r2 = seq - sy
        err = math.sqrt(err + r2 * r2) / scale
        if err < 1e-11:
            return dg, True
        for i in range(3):
            for j in range(3):
                A[i, j] = Ci[i, j] + dg * N[i, j]
        _solve3(A, Xi)
        den = max(h, 0.0)
        num = r2
        for i in range(3):
            Xn[i] = Xi[i, 0] * n[0] + Xi[i, 1] * n[1] + Xi[i, 2] * n[2]
            den += n[i] * Xn[i]
            num -= Xn[i] * r1[i]
        ddg = num / den
        t = 1.0
        accepted = False
        for _ls in range(30):
            dgt = dg + t * ddg
            if dgt < 0.0:
                t *= 0.5
                continue
            for i in range(3):
                step = -Xn[i] * ddg
                for j in range(3):
                    step -= Xi[i, j] * r1[j]
                st[i] = sig[i] + t * step
            seqt = _criterion(st, c, nt, N, fc, nc, 0)
            syt = _flowm(law, p + dgt)[0]
            errt = 0.0
            for i in range(3):
                ri = dgt * nt[i]
                for j in range(3):
                    ri += Ci[i, j] * (st[j] - tr[j])
                errt += (ri * C[0, 0]) ** 2
            errt = math.sqrt(errt + (seqt - syt) ** 2) / scale
            if errt < (1.0 - 1e-4 * t) * err or errt < 1e-11:
                accepted = True
                break
            t *= 0.5
        if not accepted:  # at the round-off of the residual, or stuck
            return dg, err < 1e-9
        for i in range(3):
            sig[i] = st[i]
        dg = dgt
    return dg, False


@njit(cache=True, error_model="numpy")
def _turn(s, c, d, out):  # pragma: no cover - compiled
    """The stress ``s`` (11, 22, 12) in axes turned by the angle of cosine ``c`` and sine
    ``d``, in ``out``."""
    s0, s1, s2 = s[0], s[1], s[2]
    out[0] = c * c * s0 + d * d * s1 + 2.0 * c * d * s2
    out[1] = d * d * s0 + c * c * s1 - 2.0 * c * d * s2
    out[2] = c * d * (s1 - s0) + (c * c - d * d) * s2


@njit(parallel=True, cache=True, error_model="numpy")
def _history(F, law, coef, angle, E, nu, D, P, dP, bad):  # pragma: no cover
    """The first Piola-Kirchhoff stresses ``P`` ``(n, steps, 4)`` (11, 12, 21, 22) of the
    points along their gradients ``F`` ``(steps, n, 2, 2)`` and their derivatives ``dP``
    ``(n, steps, parameters, 4)``. ``law``: the flow law, as in
    :class:`~morphogen.laser.mechanics.Membrane` (one law a point); ``coef``: the criterion; ``D``
    ``(parameters, 3 + coefficients)``: the derivatives of these with the parameters."""
    ns, npt = F.shape[0], F.shape[1]
    npar = D.shape[0]
    nco = 4 if coef.shape[0] == 4 else 8
    k = E / (1.0 - nu * nu)
    C = np.zeros((3, 3))
    C[0, 0] = C[1, 1] = k
    C[0, 1] = C[1, 0] = k * nu
    C[2, 2] = 0.5 * k * (1.0 - nu)
    Ci = np.zeros((3, 3))
    Ci[0, 0] = Ci[1, 1] = 1.0 / E
    Ci[0, 1] = Ci[1, 0] = -nu / E
    Ci[2, 2] = 2.0 * (1.0 + nu) / E
    for i in prange(npt):
        sig = np.zeros(3)  # Cauchy stress in fixed axes, plastic strain, ln λ3
        dsig = np.zeros((npar, 3))
        p = 0.0
        ln3 = 0.0
        dp = np.zeros(npar)
        dln = np.zeros(npar)
        Fn = np.eye(2)
        G = np.empty((2, 2))
        old = np.empty(3)  # in the axes of the sheet, at the start of the (sub)step
        dold = np.empty((npar, 3))
        de = np.empty(3)
        tr = np.empty(3)
        new = np.empty(3)
        n = np.empty(3)
        N = np.empty((3, 3))
        A = np.empty((3, 3))
        Xi = np.empty((3, 3))
        Xn = np.empty(3)
        fc = np.zeros(8)
        nc = np.zeros((8, 3))
        hg = np.empty(3)
        W = np.empty((8, 3))
        dpt = np.empty(npar)
        dlt = np.empty(npar)
        na = np.empty(3)
        ds = np.empty(3)
        for t in range(ns):
            for a in range(2):
                for b in range(2):
                    G[a, b] = F[t, i, a, b]
            co, si, e00, e11, e01, ok = _kinematics(G, Fn)
            if not ok:
                bad[i] = True
                break
            # the rolling direction turns with the material, by the rotation of Fn
            phi = angle + math.atan2(Fn[1, 0] - Fn[0, 1], Fn[0, 0] + Fn[1, 1])
            c, s = math.cos(phi), math.sin(phi)
            de[0] = c * c * e00 + s * s * e11 + 2.0 * c * s * e01
            de[1] = s * s * e00 + c * c * e11 - 2.0 * c * s * e01
            de[2] = 2.0 * (c * s * (e11 - e00) + (c * c - s * s) * e01)
            nsub = 1
            while True:
                _turn(sig, c, s, old)
                for j in range(npar):
                    _turn(dsig[j], c, s, dold[j])
                    dpt[j], dlt[j] = dp[j], dln[j]
                pt, lt = p, ln3
                done = True
                for _sub in range(nsub):
                    for a in range(3):
                        tr[a] = old[a]
                        for b in range(3):
                            tr[a] += C[a, b] * de[b] / nsub
                    seq = _criterion(tr, coef, n, N, fc, nc, 0)
                    sy = _flowm(law, pt)[0]
                    if seq - sy <= 1e-10 * max(sy, 1.0):  # elastic
                        lt -= nu / E * (tr[0] + tr[1] - old[0] - old[1])
                        for a in range(3):
                            old[a] = tr[a]
                        continue
                    dg, done = _return(tr, pt, law, coef, C, Ci, new, n, N, fc, nc, W)
                    if not done:
                        break
                    pt += dg
                    tn = n[0] + n[1]
                    lt -= nu / E * (new[0] + new[1] - old[0] - old[1]) + dg * tn
                    if npar > 0:  # the return mapping differentiated
                        _criterion(new, coef, n, N, fc, nc, 2)
                        h = max(_flowm(law, pt)[1], 0.0)
                        _hardening_gradient(int(law[0]), law[1], law[2], law[3], pt, law[9], hg)
                        for a in range(3):
                            for b in range(3):
                                A[a, b] = Ci[a, b] + dg * N[a, b]
                        _solve3(A, Xi)
                        den = h
                        for a in range(3):
                            Xn[a] = Xi[a, 0] * n[0] + Xi[a, 1] * n[1] + Xi[a, 2] * n[2]
                            den += n[a] * Xn[a]
                        for j in range(npar):
                            r2 = h * dpt[j]
                            for a in range(3):
                                r2 += hg[a] * D[j, a]
                                na[a] = 0.0
                            for r in range(nco):
                                x = D[j, 3 + r]
                                if x != 0.0:
                                    r2 -= fc[r] * x
                                    for a in range(3):
                                        na[a] += nc[r, a] * x
                            num = -r2
                            for a in range(3):  # Ci dσ_old − Δp ∂n/∂X
                                W[0, a] = (
                                    Ci[a, 0] * dold[j, 0]
                                    + Ci[a, 1] * dold[j, 1]
                                    + Ci[a, 2] * dold[j, 2]
                                    - dg * na[a]
                                )
                                num += Xn[a] * W[0, a]
                            ddg = num / den
                            for a in range(3):
                                ds[a] = -Xn[a] * ddg
                                for b in range(3):
                                    ds[a] += Xi[a, b] * W[0, b]
                            x = na[0] + na[1]
                            for b in range(3):
                                x += (N[0, b] + N[1, b]) * ds[b]
                            dlt[j] -= (
                                nu / E * (ds[0] + ds[1] - dold[j, 0] - dold[j, 1])
                                + ddg * tn
                                + dg * x
                            )
                            dpt[j] += ddg
                            for a in range(3):
                                dold[j, a] = ds[a]
                    for a in range(3):
                        old[a] = new[a]
                if done or nsub >= 64:
                    break
                nsub *= 2
            if not done:
                bad[i] = True
                break
            # back to the fixed axes, with the rotation of the step
            cb, sb = math.cos(phi + math.atan2(si, co)), math.sin(phi + math.atan2(si, co))
            _turn(old, cb, -sb, sig)
            if not math.isfinite(sig[0] + sig[1] + sig[2] + lt):
                bad[i] = True
                break
            p, ln3 = pt, lt
            lam = math.exp(ln3)
            P[i, t, 0] = lam * (sig[0] * G[1, 1] - sig[2] * G[0, 1])
            P[i, t, 1] = lam * (sig[2] * G[0, 0] - sig[0] * G[1, 0])
            P[i, t, 2] = lam * (sig[2] * G[1, 1] - sig[1] * G[0, 1])
            P[i, t, 3] = lam * (sig[1] * G[0, 0] - sig[2] * G[1, 0])
            for j in range(npar):
                _turn(dold[j], cb, -sb, dsig[j])
                dp[j], dln[j] = dpt[j], dlt[j]
                x = dsig[j]
                dP[i, t, j, 0] = lam * (x[0] * G[1, 1] - x[2] * G[0, 1]) + P[i, t, 0] * dln[j]
                dP[i, t, j, 1] = lam * (x[2] * G[0, 0] - x[0] * G[1, 0]) + P[i, t, 1] * dln[j]
                dP[i, t, j, 2] = lam * (x[2] * G[1, 1] - x[1] * G[0, 1]) + P[i, t, 2] * dln[j]
                dP[i, t, j, 3] = lam * (x[1] * G[0, 0] - x[2] * G[1, 0]) + P[i, t, 3] * dln[j]
            for a in range(2):
                for b in range(2):
                    Fn[a, b] = G[a, b]


# -- the law ---------------------------------------------------------------------------


def _barlat_data(alpha, exponent: float, derivatives: bool = False):
    """The quantities of :data:`YLD_NAMES` of the coefficients α, after the equivalent
    stress of tension along the rolling direction (8 values), and their derivatives with
    the α ``(8, 8)``."""
    c = np.append(np.asarray(alpha, dtype=float), float(exponent))
    n, N, fc, nc = np.empty(3), np.empty((3, 3)), np.zeros(8), np.zeros((8, 3))
    value, slope = np.empty(8), np.empty((8, 8))
    for k, angle in enumerate((0.0, 45.0, 90.0)):
        t = math.radians(angle)
        co, si = math.cos(t), math.sin(t)
        f = _yld(np.array([co * co, si * si, co * si]), c, n, N, fc, nc, 2)
        value[k], slope[k] = f, fc
        width = np.array([si * si, co * co, -co * si])
        thick = -(n[0] + n[1])
        value[4 + k] = (n @ width) / thick
        slope[4 + k] = (nc @ width + value[4 + k] * (nc[:, 0] + nc[:, 1])) / thick
    value[3], slope[3] = _yld(np.array([1.0, 1.0, 0.0]), c, n, N, fc, nc, 2), fc
    value[7] = n[1] / n[0]
    slope[7] = (nc[:, 1] - value[7] * nc[:, 0]) / n[0]
    # the ratios of the yield stresses are the inverses of the equivalent stresses
    for k in (1, 2, 3):
        slope[k] *= -1.0 / value[k] ** 2
        value[k] = 1.0 / value[k]
    return (value, slope) if derivatives else value


def _barlat_alpha(data, exponent: float, guess) -> np.ndarray:
    """The coefficients α of the quantities ``data`` (:data:`YLD_NAMES`): Newton's method
    from ``guess``, else the least squares of
    :func:`~morphogen.laser.mechanics.yld2000_from_data`."""
    target = np.concatenate([[1.0], np.asarray(data, dtype=float)])
    a = np.array(guess, dtype=float)
    for _ in range(30):
        value, slope = _barlat_data(a, exponent, True)
        gap = value - target
        if not np.isfinite(gap).all():
            break
        if np.abs(gap).max() < 1e-12:
            return a
        try:
            step = np.linalg.solve(slope, gap)
        except np.linalg.LinAlgError:
            break
        size = np.abs(step).max()
        a = a - step * min(1.0, 0.3 / size if size > 0 else 1.0)
    s45, s90, sb, r0, r45, r90, rb = (float(v) for v in data)
    return np.array(yld2000_from_data(1.0, s45, s90, sb, r0, r45, r90, rb, a=exponent)[:8])


@dataclass(frozen=True)
class PlasticSheet:
    """The elastoplastic law of a sheet for the virtual fields method: the flow law
    ``flow`` (that of tension along the rolling direction), the ``anisotropy`` (none: von
    Mises; ``r0``, ``r45``, ``r90``: Hill 1948; ``s45``, ``s90``, ``sb``, ``r0``, ``r45``,
    ``r90``, ``rb``: Yld2000-2d of the ``exponent``, 6 for body-centred metals, 8 for
    face-centred ones), Young's modulus (MPa) and Poisson's ratio, held. ``free``: the
    parameters identified, all of them by default: ``sigma0``, ``K``, ``n`` (``Q``, ``b``
    of Voce's law) and those of the anisotropy."""

    flow: FlowLaw
    anisotropy: dict | None = None
    exponent: float = 6.0
    young: float = 210000.0
    poisson: float = 0.3
    free: tuple[str, ...] | None = None
    guess: tuple[float, ...] | None = None

    def __post_init__(self):
        given = {k: float(v) for k, v in dict(self.anisotropy or {}).items()}
        for names in ((), HILL_NAMES, YLD_NAMES):
            if set(given) == set(names):
                given = {k: given[k] for k in names}
                break
        else:
            raise ValueError(f"anisotropy: {HILL_NAMES} (Hill 1948) or {YLD_NAMES} (Yld2000-2d)")
        if any(not v > 0 for v in given.values()):
            raise ValueError("anisotropy: positive ratios")
        object.__setattr__(self, "anisotropy", given)
        every = (*FLOW_NAMES[self.flow.kind], *given)
        free = every if self.free is None else tuple(self.free)
        if not free or not set(free) <= set(every):
            raise ValueError(f"free: some of {every}")
        object.__setattr__(self, "free", free)
        if len(given) == len(YLD_NAMES):
            alpha = _barlat_alpha(
                list(given.values()), self.exponent, self.guess or np.ones(8)
            )  # fmt: skip
            object.__setattr__(self, "guess", tuple(float(v) for v in alpha))

    @classmethod
    def from_alpha(cls, flow: FlowLaw, alpha, exponent: float = 6.0, **options) -> PlasticSheet:
        """The sheet of the coefficients α1 ... α8 of Yld2000-2d and its flow law; if the
        equivalent stress of tension along the rolling direction is not the stress itself,
        both are written for the one that is (the same sheet)."""
        a = np.asarray(alpha, dtype=float)
        c = float(_barlat_data(a, exponent)[0])
        if flow.kind == "voce":
            law = replace(flow, sigma0=flow.sigma0 / c, a=flow.a / c, b=flow.b / c)
        else:
            law = replace(flow, sigma0=flow.sigma0 / c, a=flow.a * c ** (-1.0 - flow.b),
                          offset=flow.offset * c)  # fmt: skip
        data = _barlat_data(a / c, exponent)[1:]
        return cls(
            law, dict(zip(YLD_NAMES, data, strict=True)), exponent, guess=tuple(a / c), **options
        )

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the parameters identified."""
        return self.free

    def _every(self) -> dict[str, float]:
        law = (self.flow.sigma0, self.flow.a, self.flow.b)
        return {**dict(zip(FLOW_NAMES[self.flow.kind], law, strict=True)), **self.anisotropy}

    @property
    def values(self) -> np.ndarray:
        """Their values."""
        every = self._every()
        return np.array([every[k] for k in self.free], dtype=float)

    @property
    def scales(self) -> np.ndarray:
        """The sizes of the parameters."""
        return np.abs(self.values)

    @property
    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """The bounds of the parameters (stresses up to Young's modulus)."""
        top = self.young
        table = {"sigma0": (1e-2, top), "K": (1e-2, top), "Q": (1e-2, top),
                 "n": (0.01, 1.5), "b": (0.1, 1e4)}  # fmt: skip
        for k in ("s45", "s90", "sb"):
            table[k] = (0.4, 2.5)
        for k in ("r0", "r45", "r90", "rb"):
            table[k] = (0.05, 20.0)
        return tuple(np.array([table[k][i] for k in self.free]) for i in (0, 1))

    def with_values(self, values) -> PlasticSheet:
        """The law with other values of its parameters."""
        every = self._every()
        every.update(zip(self.free, (float(v) for v in values), strict=True))
        s0, a, b = (every[k] for k in FLOW_NAMES[self.flow.kind])
        return replace(
            self,
            flow=replace(self.flow, sigma0=s0, a=a, b=b),
            anisotropy={k: every[k] for k in self.anisotropy} or None,
        )

    @property
    def coefficients(self) -> np.ndarray:
        """The coefficients of the criterion: Hill's F, G, H, N (von Mises' among them), or
        α1 ... α8 and the exponent."""
        if len(self.anisotropy) == len(YLD_NAMES):
            return np.array([*self.guess, self.exponent])
        if self.anisotropy:
            return np.array(hill_from_r(*self.anisotropy.values())[:4])
        return np.array([0.5, 0.5, 0.5, 1.5])

    def criterion(self, angle: float = 0.0) -> tuple:
        """The anisotropy of the points of a :class:`~morphogen.laser.mechanics.Membrane`
        whose rolling direction is at ``angle`` (degrees) from its axis."""
        return (*(float(v) for v in self.coefficients), math.radians(angle))

    def _directions(self) -> np.ndarray:
        """The derivatives of the flow law and of the coefficients of the criterion with
        the free parameters, ``(parameters, 3 + coefficients)``."""
        every = [*FLOW_NAMES[self.flow.kind], *self.anisotropy]
        count = 4 if len(self.anisotropy) < len(YLD_NAMES) else 8
        D = np.zeros((len(every), 3 + count))
        D[:3, :3] = np.eye(3)
        if len(self.anisotropy) == len(YLD_NAMES):
            slope = _barlat_data(self.guess, self.exponent, True)[1]
            D[3:, 3:] = np.linalg.inv(slope)[:, 1:].T
        elif self.anisotropy:
            r0, r45, r90 = self.anisotropy.values()
            F, _, _, N = hill_from_r(r0, r45, r90)[:4]
            one = 1.0 / (1.0 + r0) ** 2
            D[3, 3:] = one / r90, -one, one, 0.5 * (1.0 + 2.0 * r45) / r90 * (1.0 - r90) * one
            D[4, 6] = 2.0 * N / (1.0 + 2.0 * r45)
            D[5, 3] = -F / r90
            D[5, 6] = -N / r90 + 0.5 * (1.0 + 2.0 * r45) / (r90 * (1.0 + r0))
        return D[[every.index(k) for k in self.free]]

    def piola(self, gradients, *, angle: float = 0.0, derivatives: bool = True):
        """The first Piola-Kirchhoff stresses ``(steps, n, 2, 2)`` (MPa) along the
        deformation ``gradients`` ``(steps, n, 2, 2)`` from the undeformed sheet, its
        rolling direction at ``angle`` (degrees) from the x axis, and their derivatives
        ``(parameters, steps, n, 2, 2)``."""
        F = np.ascontiguousarray(gradients, dtype=float)
        ns, n = F.shape[:2]
        D = self._directions() if derivatives else np.zeros((0, 3 + 8))
        P = np.zeros((n, ns, 4))
        dP = np.zeros((n, ns, len(D), 4))
        bad = np.zeros(n, dtype=np.bool_)
        law = np.zeros(11)
        law[:4] = self.flow.code, self.flow.sigma0, self.flow.a, self.flow.b
        law[9] = self.flow.offset
        _history(
            F, law, self.coefficients, math.radians(angle), float(self.young),
            float(self.poisson), np.ascontiguousarray(D), P, dP, bad,
        )  # fmt: skip
        if bad.any():
            raise ValueError(f"plastic sheet: no stresses at {int(bad.sum())} points of {n}")
        P = P.transpose(1, 0, 2).reshape(ns, n, 2, 2)
        if not derivatives:
            return P, None
        return P, dP.transpose(2, 1, 0, 3).reshape(len(D), ns, n, 2, 2)

    def profile(self, angles=(0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)) -> dict:
        """The yield stress (over that along the rolling direction) and the Lankford
        coefficient in tension at ``angles`` (degrees) from the rolling direction, and the
        yield stress in equibiaxial tension: what tells two criteria apart, rather than
        their coefficients."""
        c = self.coefficients
        n, N, fc, nc = np.empty(3), np.empty((3, 3)), np.zeros(8), np.zeros((8, 3))
        out = {"angles": [float(a) for a in angles], "stress": [], "r": []}
        for angle in out["angles"]:
            t = math.radians(angle)
            co, si = math.cos(t), math.sin(t)
            f = _criterion(np.array([co * co, si * si, co * si]), c, n, N, fc, nc, 0)
            out["stress"].append(1.0 / f)
            out["r"].append(
                -(n[0] * si * si + n[1] * co * co - n[2] * co * si) / (n[0] + n[1])
            )  # fmt: skip
        out["stress_b"] = 1.0 / _criterion(np.array([1.0, 1.0, 0.0]), c, n, N, fc, nc, 0)
        return out


def law_error(law, reference, strain: float, *, start: float = 0.001) -> float:
    """The gap between two flow laws (of :class:`PlasticSheet` or
    :class:`~morphogen.laser.materials.FlowLaw`) over the plastic strains from ``start`` to
    ``strain``: the root mean square of their stresses' ratio less one. The parameters of
    a flow law trade against each other (a larger ``K`` with a larger ``n``); its curve is
    what a test determines, over the strains it reached."""
    a, b = (getattr(v, "flow", v) for v in (law, reference))
    p = np.linspace(float(start), float(strain), 400)
    return float(np.sqrt(np.mean((a.stress(p) / b.stress(p) - 1.0) ** 2)))


# -- simulated tests of treated sheets ---------------------------------------------------


def strength_profile(test: FieldTest, strain: float, *, step: float = 1.0):
    """The strength along a strip of even width treated, welded or graded across the pull: the
    nominal stress (MPa, the force over the initial section) at which each band of the strip,
    ``step`` (mm) long, reaches the mean engineering ``strain``; not a number for a band that
    does not reach it. Every band carries the same force, so that no law is assumed: what a
    row of hardness indents suggests, in MPa. Returns the middles of the bands (mm) and the
    stresses."""
    if not strain > 0 or not step > 0:
        raise ValueError("strength_profile: a positive strain and step")
    low, high = test.ends
    count = max(round((high - low) / step), 1)
    edges = np.linspace(low, high, count + 1)
    band = np.clip(
        np.searchsorted(edges, test.points[:, test.axis], side="right") - 1, 0, count - 1
    )
    held = np.bincount(band, test.areas, count)
    if not (held > 0).all():
        raise ValueError("strength_profile: a band without points; a longer step")
    along = test.gradients[..., test.axis, test.axis] - 1.0
    mean = np.stack([np.bincount(band, test.areas * e, count) / held for e in along])
    stress = test.force / (test.areas.sum() * test.thickness / test.length)
    mean = np.vstack([np.zeros(count), np.maximum.accumulate(mean, axis=0)])
    stress = np.concatenate([[0.0], stress])
    out = np.full(count, np.nan)
    for k in np.flatnonzero(mean[-1] >= strain):
        after = int(np.argmax(mean[:, k] >= strain))
        a, b = mean[after - 1, k], mean[after, k]
        out[k] = stress[after - 1] + (strain - a) / (b - a) * (stress[after] - stress[after - 1])
    return 0.5 * (edges[1:] + edges[:-1]), out


def track_labels(path, width: float) -> Callable:
    """The phases of a sheet treated along a ``path`` (a
    :class:`~morphogen.laser.patterns.LaserPath`, or polylines ``(m, 2)``): the function
    that gives 1 to the points ``(n, 2)`` within ``width / 2`` (mm) of a track, 0 to the
    others."""
    lines = [np.asarray(getattr(t, "points", t), dtype=float) for t in path]
    if not lines or not width > 0:
        raise ValueError("track_labels: at least one track and a positive width")

    def labels(points) -> np.ndarray:
        near = np.min([distance_to_polyline(points, line) for line in lines], axis=0)
        return (near < 0.5 * width).astype(np.int64)

    return labels


@dataclass
class PatternTest:
    """The tension test of a sheet of several phases by finite elements
    (:func:`pattern_test`): its ``specimen``, the ``laws`` of its phases, the ``labels``
    of any points, the ``displacements`` of the nodes ``(steps, nodes, 2)`` (mm) and the
    ``force`` (N) at each step; ``strains``: the plastic strain that 95 % of the points of
    each phase have not exceeded at the end, over which their laws are known."""

    specimen: Specimen
    laws: tuple[PlasticSheet, ...]
    labels: Callable
    mesh: object
    displacements: np.ndarray
    force: np.ndarray
    strains: tuple[float, ...]

    def measured(
        self,
        spacing: float,
        window: float,
        *,
        order: int = 1,
        inside: bool = True,
        noise: float = 0.0,
        margin: float | None = None,
        seed: int = 0,
        angle: float = 0.0,
        **options,
    ) -> FieldTest:
        """The test as image correlation would measure it: the displacements read at the
        points of a grid of ``spacing`` (mm), a Gaussian ``noise`` (mm, one standard
        deviation) added to each, the gradients by polynomials of degree ``order`` over
        windows of ``window`` (mm) kept ``inside`` each region of a phase or not
        (:func:`~morphogen.behaviours.virtual_fields.displacement_gradient`), in the
        parallel part less ``margin`` (mm) at each end (by default half the width, where the
        grips hold the sheet)."""
        sp = self.specimen
        margin = 0.5 * sp.width if margin is None else float(margin)
        length = sp.length - 2.0 * margin
        if not length > 0:
            raise ValueError("measured: the margins leave nothing")
        nx, ny = max(round(length / spacing), 2), max(round(sp.width / spacing), 2)
        hx, hy = length / nx, sp.width / ny
        X, Y = np.meshgrid(
            margin + hx * (np.arange(nx) + 0.5), hy * (np.arange(ny) + 0.5), indexing="ij"
        )
        points = np.column_stack([X.ravel(), Y.ravel()])
        u = self._read(points)
        if noise > 0:
            u = u + float(noise) * np.random.default_rng(seed).standard_normal(u.shape)
        labels = self.labels(points)
        regions = phase_regions(points, labels, 1.5 * max(hx, hy)) if inside else None
        return FieldTest.from_displacements(
            points, u, self.force, hx * hy, sp.thickness, window=window, order=order,
            regions=regions, labels=labels, axis=0, ends=(margin, sp.length - margin),
            angle=angle, **options,
        )  # fmt: skip

    def _read(self, points) -> np.ndarray:
        """The displacements of the elements at points of the parallel part (rectangles)."""
        rows = self.mesh.shape[1] + 1
        xs = self.mesh.nodes[::rows, 0]
        i = np.clip(np.searchsorted(xs, points[:, 0]) - 1, 0, len(xs) - 2)
        h = self.specimen.width / (rows - 1)
        j = np.clip((points[:, 1] / h).astype(np.int64), 0, rows - 2)
        r = (points[:, 0] - xs[i]) / (xs[i + 1] - xs[i])
        s = points[:, 1] / h - j
        out = 0.0
        for di, wi in ((0, 1.0 - r), (1, r)):
            for dj, wj in ((0, 1.0 - s), (1, s)):
                node = (i + di) * rows + j + dj
                out = out + (wi * wj)[:, None] * self.displacements[:, node]
        return out


def pattern_test(
    specimen: Specimen,
    laws,
    labels: Callable,
    *,
    max_strain: float = 0.06,
    step: float = 0.001,
    max_step: float = 0.002,
    angle: float = 0.0,
) -> PatternTest:
    """Pull a ``specimen`` whose points follow the ``laws``, one per phase, their phase that
    of ``labels`` (a function of the points: :func:`track_labels`), up to the extensometer
    strain ``max_strain`` in steps of ``step`` to ``max_step`` (of the length); ``angle``:
    from the axis of the specimen to the rolling direction. The laws are then known, and
    :meth:`PatternTest.measured` with
    :func:`~morphogen.behaviours.virtual_fields.identify_fields` tells whether the test
    would find them: with which pattern, camera and strain windows."""
    laws = tuple(laws)
    mesh = specimen.mesh()
    points = mesh.gauss()[0]
    lab = np.asarray(labels(points.reshape(-1, 2))).reshape(points.shape[:2])
    if lab.min() < 0 or lab.max() >= len(laws):
        raise ValueError("pattern_test: one law for each label")
    if len({(law.young, law.poisson) for law in laws}) != 1:
        raise ValueError("pattern_test: the same elasticity in every phase")
    pick = lambda values: np.asarray(values, dtype=float)[lab][..., None]  # noqa: E731
    flow = [pick([getattr(law.flow, k) for law in laws]) for k in ("code", "sigma0", "a", "b")]
    criteria = [law.criterion(angle) for law in laws]
    if len({len(c) for c in criteria}) != 1:
        raise ValueError("pattern_test: criteria of the same kind")
    membrane = Membrane(
        mesh, flow, young=laws[0].young, poisson=laws[0].poisson, thickness=specimen.thickness,
        anisotropy=np.asarray(criteria)[lab][:, :, None, :],
        offset=pick([law.flow.offset for law in laws]),
    )  # fmt: skip
    states = []
    result = tensile_test(
        specimen, membrane, max_strain=max_strain, step=step, max_step=max_step,
        keep_fields=False, callback=lambda *_: states.append(membrane.u.reshape(-1, 2).copy()),
    )  # fmt: skip
    plastic = membrane.p_n[..., 0]
    return PatternTest(
        specimen=specimen,
        laws=laws,
        labels=labels,
        mesh=mesh,
        displacements=np.stack(states),
        force=np.asarray(result.force)[1:],
        strains=tuple(
            float(np.quantile(plastic[lab == k], 0.95)) if (lab == k).any() else 0.0
            for k in range(len(laws))
        ),
    )
