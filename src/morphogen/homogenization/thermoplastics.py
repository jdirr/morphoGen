"""The viscoelastic, viscoplastic law of thermoplastic polymers, with temperature: polyamide,
polypropylene, thermoplastic polyurethane (Nguyen, Lani, Pardoen, Morelle & Noels 2016; Wu
et al. 2023; Jinaga et al. 2025), integrated at all the points of a phase at once (the seam of
:mod:`morphogen.homogenization.laws`: at a material point, by finite elements, on the voxels
of the FFT solver; in finite strains, in the logarithmic strain space).

The strain is a sum of an elastic (viscoelastic) part and of a viscoplastic part, ``e = e_ve +
e_vp + alpha dT``. In finite strains it is the Hencky strain ``1/2 ln C`` and the stress that
conjugate to it (Miehe, Apel & Lambrecht 2002); the papers split the gradient, ``F = F_ve
F_vp``, with the same equations in the Hencky strain of ``F_ve``: the two are the same thing
as long as the principal axes do not turn (tension, compression, any triaxial path), and part
in shear at large strains.

* **Viscoelasticity**: an equilibrium spring beside Maxwell branches of moduli ``K_i``,
  ``G_i`` and relaxation times ``k_i``, ``g_i``. The strain ``E_i`` of the spring of a branch
  follows ``dE_i/dt + E_i / tau_i = de_ve/dt``, and its stress is ``K_i A_i tr E_i 1 + 2 G_i
  B_i dev E_i``. ``A_i = B_i = 1`` is the generalized Maxwell model of the polyamide; the
  ``scaling`` of the polypropylene and of the polyurethane makes the springs depend on their
  strain, with other coefficients in tension and in compression,

      A = f A_t(x^2) + C (1 - f) A_c(x^2),   f = 1 / (1 + exp(-xi x)),   x = tr E_i,
      A_t(s) = 1 / sqrt(a1 s + a2) + a3 (a4 + tanh(a5 s)),

  ``B`` the same of ``s = dev E_i : dev E_i``. The time is reduced by the shift factor of
  Williams, Landel & Ferry (1955), ``dt / a_T``; below the reference temperature, where the
  polymer is a glass that this law no longer holds for, by that of Arrhenius if ``arrhenius``
  is given.
* **Viscoplasticity**: ``phi`` the stress less the backstress, ``q`` its equivalent stress of
  von Mises and ``p`` its mean, the yield function is

      F = a2 q^n - a1 p - a0,   a2 = sc^-n,   a1 = 3 (m^n - 1) / ((m + 1) sc),
      a0 = (m^n + m) / (m + 1),   m = st / sc,

  which gives the yield stresses ``sc`` in compression and ``st`` in tension whatever the
  ``exponent`` ``n`` (1: Drucker and Prager; 2: the paraboloid of Tschoegl 1971). Each
  hardens with the equivalent plastic strain ``g`` on its own, ``s0 + h0 g + h1 (1 - exp(-h2
  g))``. The flow is not associated: ``de_vp/dt = lambda dP/dphi``, ``P = q^2 + beta p^2``,
  ``beta`` that of the ``plastic_poisson`` ratio, ``lambda = <F>^(1/r) / eta`` (Perzyna 1966;
  ``r`` the ``rate_exponent``; ``eta = 0``: ``F = 0`` while it flows). The backstress is
  ``k H(g) e_vp``, ``k = 1 / sqrt(1 + 2 nu_p^2)``, ``dg = k |de_vp|``.
* **Temperature**: the yield stresses, the viscosity and the backstress are multiplied by
  ``exp(-c (T - T_ref))``.
* **Mullins' softening**: unloading and reloading below the largest energy ``psi_max`` of the
  springs reached so far carry ``zeta = 1 - z (1 - psi / psi_max)`` times the stress (after
  Ogden & Roxburgh 1999).
* **Self-heating**: with a ``heat_capacity`` per unit volume (stress per kelvin), all the work
  that is not stored heats the point: the plastic work less the energy of the hardenings, the
  dissipation of Mullins' softening and that of the dashpots (``viscous_heat``, which Jinaga et
  al. leave out). The heat stays where it is made (adiabatic) and acts from the next step on.

**Integration** (backward Euler for the flow; the branches as :class:`~morphogen.
homogenization.laws.Viscoelasticity`, exact for a strain that grows linearly over the step, or
by the midpoint rule of the papers): the eight unknowns, the effective stress ``phi``, the
viscous stress and the growth of ``g``, solve::

    phi = tau(e_trial - Gamma M phi) - k H(g) (e_vp + Gamma M phi),
    F(phi, g) = (eta Gamma / dt)^r,      dg = k Gamma |M phi|,

``M phi = dP/dphi``, by Newton's method with a line search, and by small steps in the flow
where that fails. The tangent is that of the discrete equations (the implicit function
theorem on the same system); it is not symmetric.

The parameters of four materials, three published and one identified here on published tests
(polylactide), are in :data:`POLYMERS`.

Stresses use the Voigt order 11 22 33 23 31 12, strains the engineering shears; inside the
kernels the components are those of Mandel (shears times ``sqrt 2``), so that the products of
tensors are those of vectors. The state of a point is its plastic strain, ``g``, ``psi_max``,
its heating, the heating and the temperature of its last step and the strains of its branches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np
from numba import njit, prange
from scipy.optimize import brentq

#: The state of a point before the strains of its branches: the plastic strain (6), the
#: equivalent plastic strain, the largest energy, the heating, those of the last step
_EP, _GAMMA, _PSIMAX, _HEAT, _HEAT_USED, _TEMP_USED, _BRANCH = 0, 6, 7, 8, 9, 10, 11
#: The columns of a scaling: the five coefficients of the volume in tension, in compression,
#: of the deviator in tension, in compression, and the ratio of compression to tension
_ROW = 21
_ONE = (0.0, 1.0, 0.0, 0.0, 0.0)
_LINEAR = (*_ONE, *_ONE, *_ONE, *_ONE, 1.0)
#: The scalar parameters of the kernels
(_XI, _BETA, _K, _N, _R, _ETA, _SC, _HC0, _HC1, _HC2, _ST, _HT0, _HT1, _HT2, _MULLINS, _CP,
 _C1, _C2, _TREF, _CC, _CT, _CETA, _CB, _T0, _ALPHA, _MID, _VISCOUS, _ARRHENIUS, _NKIN,
 _KIN) = range(30)  # fmt: skip
_MAX_KINEMATIC = 4
_N_PAR = _KIN + _MAX_KINEMATIC
_R2 = math.sqrt(2.0)
#: From the engineering shears to Mandel's components of the strains, and from Mandel's
#: components to the stresses
_MANDEL = np.array([1.0, 1.0, 1.0, 1.0 / _R2, 1.0 / _R2, 1.0 / _R2])
#: Largest number of iterations of the local Newton method, and its tolerance
_ITERATIONS = 40
_TOLERANCE = 1e-11
#: The points a thread takes at a time; as many points or fewer are integrated on one thread
_CHUNK = 32


# -- the kernels ---------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _spring(v, at, s):
    """``A(s) = 1 / sqrt(v1 s + v2) + v3 (v4 + tanh(v5 s))`` of the coefficients ``v[at:]``,
    its derivative, and the energy ``int_0^x A(y^2) y dy`` for ``s = x^2``."""
    r2 = v[at] * s + v[at + 1]
    r = math.sqrt(r2)
    th = math.tanh(v[at + 4] * s)
    a = 1.0 / r + v[at + 2] * (v[at + 3] + th)
    da = -0.5 * v[at] / (r2 * r) + v[at + 2] * v[at + 4] * (1.0 - th * th)
    u = s / (r + math.sqrt(v[at + 1])) + 0.5 * v[at + 2] * v[at + 3] * s
    if v[at + 4] > 0.0 and v[at + 2] != 0.0:
        y = v[at + 4] * s  # log cosh y, without the overflow of cosh
        u += 0.5 * v[at + 2] / v[at + 4] * (y + math.log1p(math.exp(-2.0 * y)) - math.log(2.0))
    return a, da, u


@njit(cache=True, inline="always")
def _scales(v, xi, x, s):
    """The scales ``A(x)`` and ``B(x, s)`` of a branch, their derivatives and energies: ``A``,
    ``dA/dx``, ``B``, ``dB/dx``, ``dB/ds``, ``U``, ``dU/dx``, ``W``, ``dW/dx``."""
    y = xi * x
    f = 1.0 / (1.0 + math.exp(-y)) if y > -700.0 else 0.0
    df = xi * f * (1.0 - f)
    c = v[20]
    at, dat, ut = _spring(v, 0, x * x)
    ac, dac, uc = _spring(v, 5, x * x)
    bt, dbt, wt = _spring(v, 10, s)
    bc, dbc, wc = _spring(v, 15, s)
    g = c * (1.0 - f)
    a = f * at + g * ac
    da = 2.0 * x * (f * dat + g * dac) + df * (at - c * ac)
    b = f * bt + g * bc
    u, w = f * ut + g * uc, f * wt + g * wc
    return (a, da, b, df * (bt - c * bc), f * dbt + g * dbc, u, a * x + df * (ut - c * uc), w,
            df * (wt - c * wc))  # fmt: skip


@njit(cache=True)
def _elastic(bulk, shear, rows, xi, decay, el, el_n, branches, new, tau, tan, dpsi):
    """The stress ``tau`` of the springs (equilibrium: row 0), its derivative ``tan``, the
    energy and its derivative ``dpsi`` at the elastic strain ``el``, from the strain ``el_n``
    and the strains ``branches`` of the start of the step; ``decay``: for each branch the
    factors of its strain and of the increment, volume then deviator."""
    n = bulk.shape[0]
    tr = el[0] + el[1] + el[2]
    tr_n = el_n[0] + el_n[1] + el_n[2]
    p = dp = energy = 0.0
    dev_iso = 0.0  # the factor of the projector on the deviators
    d = np.empty(6)
    for i in range(6):
        tau[i] = 0.0
        dpsi[i] = 0.0
        for j in range(6):
            tan[i, j] = 0.0
    for b in range(n):
        if b == 0:
            x, bk, bg = tr, 1.0, 1.0
            for i in range(6):
                d[i] = el[i] - (tr / 3.0 if i < 3 else 0.0)
        else:
            at = 6 * (b - 1)
            xo = branches[at] + branches[at + 1] + branches[at + 2]
            bk, bg = decay[b, 1], decay[b, 3]
            x = decay[b, 0] * xo + bk * (tr - tr_n)
            for i in range(6):
                m = 1.0 if i < 3 else 0.0
                d[i] = (decay[b, 2] * (branches[at + i] - m * xo / 3.0)
                        + bg * (el[i] - el_n[i] - m * (tr - tr_n) / 3.0))  # fmt: skip
                new[at + i] = d[i] + m * x / 3.0
        s = 0.0
        for i in range(6):
            s += d[i] * d[i]
        a, da, bb, bx, bs, u, ux, w, wx = _scales(rows[b], xi, x, s)
        kb, gb = bulk[b], 2.0 * shear[b]
        p += kb * a * x
        dp += kb * (a + da * x) * bk
        dev_iso += gb * bb * bg
        energy += kb * u + gb * w
        ex = (kb * ux + gb * wx) * bk
        for i in range(6):
            tau[i] += gb * bb * d[i]
            dpsi[i] += gb * bb * bg * d[i] + (ex if i < 3 else 0.0)
            for j in range(3):
                tan[i, j] += gb * bk * bx * d[i]
            for j in range(6):
                tan[i, j] += 2.0 * gb * bg * bs * d[i] * d[j]
    for i in range(3):
        tau[i] += p
        for j in range(3):
            tan[i, j] += dp - dev_iso / 3.0
    for i in range(6):
        tan[i, i] += dev_iso
    return energy


@njit(cache=True, inline="always")
def _hardening(s0, h0, h1, h2, g):
    """A yield stress ``s0 + h0 g + h1 (1 - exp(-h2 g))`` and its slope."""
    e = math.exp(-h2 * g)
    return s0 + h0 * g + h1 * (1.0 - e), h0 + h1 * h2 * e


@njit(cache=True, inline="always")
def _back(par, g):
    """The modulus ``k H(g)`` of the backstress, its slope (before the temperature)."""
    h = dh = 0.0
    for i in range(int(par[_NKIN]) - 1, -1, -1):
        dh = dh * g + h
        h = h * g + par[_KIN + i]
    return par[_K] * h, par[_K] * dh


@njit(cache=True)
def _dashpots(bulk, shear, rows, xi, el, el_n, branches, new):
    """The work of the dashpots over a step (the trapezoidal rule on their stresses)."""
    work = 0.0
    dtr = el[0] + el[1] + el[2] - el_n[0] - el_n[1] - el_n[2]
    d, o = np.empty(6), np.empty(6)
    for b in range(1, bulk.shape[0]):
        at = 6 * (b - 1)
        x = new[at] + new[at + 1] + new[at + 2]
        xo = branches[at] + branches[at + 1] + branches[at + 2]
        s = so = 0.0
        for i in range(6):
            m = 1.0 if i < 3 else 0.0
            d[i] = new[at + i] - m * x / 3.0
            o[i] = branches[at + i] - m * xo / 3.0
            s += d[i] * d[i]
            so += o[i] * o[i]
        end, start = _scales(rows[b], xi, x, s), _scales(rows[b], xi, xo, so)
        work += 0.5 * bulk[b] * (end[0] * x + start[0] * xo) * (dtr - x + xo)
        for i in range(6):
            flow = el[i] - el_n[i] - (dtr / 3.0 if i < 3 else 0.0) - d[i] + o[i]
            work += shear[b] * (end[2] * d[i] + start[2] * o[i]) * flow
    return work


@njit(cache=True, inline="always")
def _stored(par, fc, fb, g, ep):
    """The energy of the hardenings at the plastic strain ``ep``: that of the backstress and
    the integral of the growth of the yield stress in compression."""
    ee = 0.0
    for i in range(6):
        ee += ep[i] * ep[i]
    h2 = par[_HC2]
    kept = 0.5 * par[_HC0] * g * g
    if h2 > 0.0:
        kept += par[_HC1] * (g + math.expm1(-h2 * g) / h2)
    return 0.5 * fb * _back(par, g)[0] * ee + fc * kept


@njit(cache=True)
def _yield(par, fc, ft, phi, g, grad):
    """The yield function ``F`` at the effective stress ``phi`` and the plastic strain ``g``,
    its gradient ``grad`` with respect to ``phi`` and its derivative with respect to ``g``."""
    sc, dsc = _hardening(par[_SC], par[_HC0], par[_HC1], par[_HC2], g)
    st, dst = _hardening(par[_ST], par[_HT0], par[_HT1], par[_HT2], g)
    sc, dsc, st, dst = fc * sc, fc * dsc, ft * st, ft * dst
    n = par[_N]
    m = st / sc
    dm = (dst - m * dsc) / sc
    mn = m**n
    a1 = 3.0 * (mn - 1.0) / ((m + 1.0) * sc)
    a0 = (mn + m) / (m + 1.0)
    dmn = n * mn / m * dm
    da1 = 3.0 * dmn / ((m + 1.0) * sc) - a1 * (dm / (m + 1.0) + dsc / sc)
    da0 = (dmn + dm - a0 * dm) / (m + 1.0)
    p = (phi[0] + phi[1] + phi[2]) / 3.0
    q2 = 0.0
    for i in range(6):
        d = phi[i] - (p if i < 3 else 0.0)
        grad[i] = d
        q2 += 1.5 * d * d
    q = math.sqrt(q2) / sc
    qn = q**n
    c = 1.5 * n * qn / q2 if q2 > 0.0 else 0.0
    for i in range(6):
        grad[i] = c * grad[i] - (a1 / 3.0 if i < 3 else 0.0)
    return qn - a1 * p - a0, -n * qn * dsc / sc - da1 * p - da0


@njit(cache=True, inline="always")
def _flow(beta, phi, q):
    """The direction of the flow ``M phi = 3 dev phi + 2 beta / 3 p 1`` and its norm."""
    p = (phi[0] + phi[1] + phi[2]) / 3.0
    s = 0.0
    for i in range(6):
        q[i] = 3.0 * phi[i] - (3.0 - 2.0 * beta / 3.0) * (p if i < 3 else 0.0)
        s += q[i] * q[i]
    return math.sqrt(s)


@njit(cache=True)
def _solve(a, b, n, m):
    """Gaussian elimination with partial pivoting of ``a x = b`` (``n`` unknowns, ``m``
    right-hand sides), in place; False: a singular matrix."""
    for k in range(n):
        piv = k
        for i in range(k + 1, n):
            if abs(a[i, k]) > abs(a[piv, k]):
                piv = i
        if not abs(a[piv, k]) > 0.0:
            return False
        if piv != k:
            for j in range(k, n):
                a[k, j], a[piv, j] = a[piv, j], a[k, j]
            for j in range(m):
                b[k, j], b[piv, j] = b[piv, j], b[k, j]
        for i in range(k + 1, n):
            f = a[i, k] / a[k, k]
            if f != 0.0:
                for j in range(k, n):
                    a[i, j] -= f * a[k, j]
                for j in range(m):
                    b[i, j] -= f * b[k, j]
    for j in range(m):
        for i in range(n - 1, -1, -1):
            s = b[i, j]
            for k in range(i + 1, n):
                s -= a[i, k] * b[k, j]
            b[i, j] = s / a[i, i]
    return True


@njit(cache=True)
def _system(par, fc, ft, fb, eta, bulk, shear, rows, decay, trial, el_n, ep_n, g_n, branches,
            dt, x, new, res, jac, tan, tau, dpsi, el, q):  # fmt: skip
    """The residual ``res`` (8) and its Jacobian ``jac`` at the unknowns ``x``: the effective
    stress (6), the viscous stress ``s = (eta Gamma / dt)^r`` (``Gamma`` itself without
    viscosity) and the growth of ``g``; returns ``Gamma``, ``dGamma/ds`` and the energy."""
    beta, k, r = par[_BETA], par[_K], par[_R]
    s = x[6]
    if eta > 0.0:
        gam = dt / eta * s ** (1.0 / r)
        dgam = gam / (r * s) if s > 0.0 else 0.0
        viscous = s
    else:
        gam, dgam, viscous = s, 1.0, 0.0
    norm = _flow(beta, x, q)
    for i in range(6):
        el[i] = trial[i] - gam * q[i]
    energy = _elastic(bulk, shear, rows, par[_XI], decay, el, el_n, branches, new, tau, tan, dpsi)
    g = g_n + x[7]
    h, dh = _back(par, g)
    h, dh = fb * h, fb * dh
    grad = np.empty(6)
    f, fg = _yield(par, fc, ft, x, g, grad)
    bulk_m = 2.0 * beta / 3.0
    for i in range(6):
        back = ep_n[i] + gam * q[i]
        res[i] = x[i] - tau[i] + h * back
        cq = 0.0
        for j in range(6):
            cq += tan[i, j] * q[j]
        jac[i, 6] = dgam * (cq + h * q[i])
        jac[i, 7] = dh * back
        # (C + h 1) Gamma M, M = 3 1 + (2 beta / 3 - 3) J, J the projector on the spheres
        mean = (tan[i, 0] + tan[i, 1] + tan[i, 2] + (h if i < 3 else 0.0)) / 3.0
        for j in range(6):
            c = tan[i, j] + (h if i == j else 0.0)
            jac[i, j] = gam * (3.0 * c + ((bulk_m - 3.0) * mean if j < 3 else 0.0))
        jac[i, i] += 1.0
        jac[6, i] = grad[i]
    res[6] = f - viscous
    jac[6, 6] = -1.0 if eta > 0.0 else 0.0
    jac[6, 7] = fg
    res[7] = x[7] - k * gam * norm
    for j in range(6):  # d|M phi| / dphi = M (M phi) / |M phi|
        p = (q[0] + q[1] + q[2]) / 3.0
        mq = 3.0 * q[j] + ((bulk_m - 3.0) * p if j < 3 else 0.0)
        jac[7, j] = -k * gam * mq / norm if norm > 0.0 else 0.0
    jac[7, 6] = -k * dgam * norm
    jac[7, 7] = 1.0
    return gam, dgam, energy


@njit(cache=True, inline="always")
def _merit(res, scale, strain):
    m = 0.0
    for i in range(6):
        m += (res[i] / scale) ** 2
    return m + res[6] ** 2 + (res[7] / strain) ** 2


@njit(cache=True)
def _newton(par, fc, ft, fb, eta, bulk, shear, rows, decay, trial, el_n, ep_n, g_n, branches,
            dt, x, new, res, jac, tan, tau, dpsi, el, q, scale, held):  # fmt: skip
    """Newton's method with a line search on the system of :func:`_system` from ``x``, in
    place; ``held``: the viscous stress stays, the seven other unknowns are solved for."""
    strain = scale / max(tan[5, 5], 1e-30)
    try_x = np.empty(8)
    rhs = np.empty((8, 1))
    out = _system(par, fc, ft, fb, eta, bulk, shear, rows, decay, trial, el_n, ep_n, g_n,
                  branches, dt, x, new, res, jac, tan, tau, dpsi, el, q)  # fmt: skip
    if held:
        res[6] = 0.0
    merit = _merit(res, scale, strain)
    for _ in range(_ITERATIONS):
        if merit < _TOLERANCE * _TOLERANCE:
            return True, out
        for i in range(8):
            rhs[i, 0] = -res[i]
        if held:
            for j in range(8):
                jac[6, j] = 1.0 if j == 6 else 0.0
        if not _solve(jac, rhs, 8, 1):
            return False, out
        step = 1.0
        if x[6] + rhs[6, 0] < 0.0:  # the viscous stress stays positive
            step = min(1.0, 0.9 * x[6] / -rhs[6, 0]) if x[6] > 0.0 else 1.0
        best = False
        for _ in range(12):
            for i in range(8):
                try_x[i] = x[i] + step * rhs[i, 0]
            try_x[6] = max(try_x[6], 0.0)
            try_x[7] = max(try_x[7], 0.0)
            out = _system(par, fc, ft, fb, eta, bulk, shear, rows, decay, trial, el_n, ep_n,
                          g_n, branches, dt, try_x, new, res, jac, tan, tau, dpsi, el,
                          q)  # fmt: skip
            if held:
                res[6] = 0.0
            m = _merit(res, scale, strain)
            if m < merit * (1.0 - 1e-4 * step) or m < _TOLERANCE * _TOLERANCE:
                best = True
                break
            step *= 0.5
        if not best:  # the round-off is reached, or the search is lost
            return merit < 1e-16, out
        merit = m
        for i in range(8):
            x[i] = try_x[i]
    return merit < 1e-16, out


@njit(cache=True, inline="always")
def _hastening(par, d):
    """``-ln a_T``, ``d`` above the reference temperature: Arrhenius' law below it, or at all
    temperatures without that of Williams, Landel and Ferry. The glass of the latter alone is
    frozen ``C2`` below the reference and under."""
    if par[_ARRHENIUS] > 0.0 and (d < 0.0 or par[_C1] == 0.0):
        return par[_ARRHENIUS] * d / (par[_TREF] * max(par[_TREF] + d, 1e-9))
    if par[_C1] == 0.0:
        return 0.0
    return par[_C1] * d / max(par[_C2] + d, 1e-9)


@njit(cache=True)
def _reduced(par, temp0, temp1, dt, share):
    """The reduced time of the last ``share`` of a step ``dt`` whose temperature goes linearly
    from ``temp0`` to ``temp1``: the integral of ``1 / a_T`` by the two-point rule of Gauss."""
    if par[_C1] == 0.0 and par[_ARRHENIUS] == 0.0:
        return share * dt
    total = 0.0
    for node in (-0.5773502691896257, 0.5773502691896257):
        at = 1.0 - share + share * 0.5 * (1.0 + node)
        d = temp0 + at * (temp1 - temp0) - par[_TREF]
        total += 0.5 * math.exp(min(_hastening(par, d), 600.0))
    return share * dt * total


@njit(cache=True)
def _point(par, bulk, shear, tk, tg, rows, e_new, e_old, old, dt, dtemp, new, stress, tangent):
    """The step of a point, in Mandel's components; False where it failed."""
    n = bulk.shape[0]
    heat = old[_HEAT]
    temp = par[_T0] + dtemp + heat
    temp_n = par[_T0] + old[_TEMP_USED]
    ref = temp - par[_TREF]
    fc, ft = math.exp(-par[_CC] * ref), math.exp(-par[_CT] * ref)
    fb, eta = math.exp(-par[_CB] * ref), par[_ETA] * math.exp(-par[_CETA] * ref)
    decay = np.empty((n, 4))
    if n > 1:
        whole = _reduced(par, temp_n, temp, dt, 1.0)
        half = _reduced(par, temp_n, temp, dt, 0.5) if par[_MID] > 0.0 else 0.0
        for b in range(1, n):
            for c in range(2):
                tau_b = tk[b] if c == 0 else tg[b]
                y = whole / tau_b
                decay[b, 2 * c] = math.exp(-y)
                if par[_MID] > 0.0:
                    decay[b, 2 * c + 1] = math.exp(-half / tau_b)
                else:
                    decay[b, 2 * c + 1] = -math.expm1(-y) / y if y > 1e-12 else 1.0
    ep_n = old[_EP:_GAMMA]
    trial, el_n, el, phi = np.empty(6), np.empty(6), np.empty(6), np.empty(6)
    for i in range(6):
        m = par[_ALPHA] if i < 3 else 0.0
        trial[i] = e_new[i] - m * heat - ep_n[i]
        el_n[i] = e_old[i] - m * old[_HEAT_USED] - ep_n[i]
        el[i] = trial[i]
    branches = old[_BRANCH:]
    out = new[_BRANCH:]
    tau, dpsi, q, tan = np.empty(6), np.empty(6), np.empty(6), np.empty((6, 6))
    energy = _elastic(bulk, shear, rows, par[_XI], decay, el, el_n, branches, out, tau, tan, dpsi)
    g_n = old[_GAMMA]
    h = fb * _back(par, g_n)[0]
    for i in range(6):
        phi[i] = tau[i] - h * ep_n[i]
        new[i] = ep_n[i]
    new[_GAMMA] = g_n
    grad = np.empty(6)
    plastic = False
    de = tan.copy()  # d tau / d strain
    dl = np.zeros((6, 6))  # d(elastic strain) / d strain
    for i in range(6):
        dl[i, i] = 1.0
    work = 0.0
    if par[_SC] > 0.0 and (dt > 0.0 or eta <= 0.0):
        f = _yield(par, fc, ft, phi, g_n, grad)[0]
        plastic = f > 1e-12
    if plastic:
        x, res = np.empty(8), np.empty(8)
        jac = np.empty((8, 8))
        scale = fc * par[_SC]
        for i in range(6):
            x[i] = phi[i]
        x[6], x[7] = 0.0, 0.0
        tenth = 0.0  # a tenth of the trial strain, a flow to start from
        for i in range(6):
            tenth += 0.1 * abs(trial[i])
        args = (par, fc, ft, fb, eta, bulk, shear, rows, decay, trial, el_n, ep_n, g_n, branches,
                dt)  # fmt: skip
        ok, end = _newton(*args, x, out, res, jac, tan, tau, dpsi, el, q, scale, False)
        if not ok:  # step by step in the flow, then Newton's method again from close by
            good = np.empty(8)
            for i in range(6):
                good[i] = phi[i]
            good[6], good[7] = 0.0, 0.0
            top = math.inf
            step = 0.5 * f if eta > 0.0 else 0.01 * tenth / scale
            for _ in range(200):
                for i in range(8):
                    x[i] = good[i]
                x[6] = good[6] + step
                ok, end = _newton(*args, x, out, res, jac, tan, tau, dpsi, el, q, scale, True)
                if not ok:
                    step *= 0.25
                    continue
                value = _yield(par, fc, ft, x, g_n + x[7], grad)[0]
                value -= x[6] if eta > 0.0 else 0.0
                if abs(value) < 1e-3 or step < 1e-9 * x[6]:
                    break
                if value > 0.0:
                    for i in range(8):
                        good[i] = x[i]
                    step = min(2.0 * step, 0.5 * (top - x[6]))
                else:
                    top = x[6]
                    step = 0.5 * (top - good[6])
            ok, end = _newton(*args, x, out, res, jac, tan, tau, dpsi, el, q, scale, False)
        if not ok:
            return False
        gam, dgam, energy = end
        rhs = np.zeros((8, 6))
        for i in range(6):
            for j in range(6):
                rhs[i, j] = tan[i, j]
        if not _solve(jac, rhs, 8, 6):
            return False
        bulk_m = 2.0 * par[_BETA] / 3.0 - 3.0
        for j in range(6):
            mean = (rhs[0, j] + rhs[1, j] + rhs[2, j]) / 3.0
            for i in range(6):
                dq = 3.0 * rhs[i, j] + (bulk_m * mean if i < 3 else 0.0)
                dl[i, j] = (1.0 if i == j else 0.0) - gam * dq - dgam * rhs[6, j] * q[i]
        for i in range(6):
            for j in range(6):
                s = 0.0
                for k in range(6):
                    s += tan[i, k] * dl[k, j]
                de[i, j] = s
            new[i] = ep_n[i] + gam * q[i]
            work += tau[i] * gam * q[i]
        new[_GAMMA] = g_n + x[7]
    # the heat, and Mullins' softening
    zeta = 1.0
    extra = 0.0
    new[_PSIMAX] = old[_PSIMAX]
    if plastic:
        work -= _stored(par, fc, fb, new[_GAMMA], new) - _stored(par, fc, fb, g_n, ep_n)
    if par[_VISCOUS] > 0.0:
        work += _dashpots(bulk, shear, rows, par[_XI], el, el_n, branches, out)
    if par[_MULLINS] > 0.0:
        if energy >= old[_PSIMAX]:
            new[_PSIMAX] = energy
            extra = 0.5 * par[_MULLINS] * (energy - old[_PSIMAX])
        else:
            z = par[_MULLINS] / old[_PSIMAX]
            zeta = 1.0 - par[_MULLINS] + z * energy
            for j in range(6):
                d = 0.0
                for k in range(6):
                    d += dpsi[k] * dl[k, j]
                grad[j] = z * d
            for i in range(6):
                for j in range(6):
                    de[i, j] = zeta * de[i, j] + tau[i] * grad[j]
    for i in range(6):
        stress[i] = zeta * tau[i]
        for j in range(6):
            tangent[i, j] = de[i, j]
    new[_HEAT] = heat + ((zeta * work + extra) / par[_CP] if par[_CP] > 0.0 else 0.0)
    new[_HEAT_USED] = heat
    new[_TEMP_USED] = dtemp + heat
    return True


@njit(cache=True)
def _range(par, bulk, shear, tk, tg, rows, e_new, e_old, old, dt, dtemp, new, stress, tangent,
           lo, hi):  # fmt: skip
    """:func:`_point` at the points ``lo`` to ``hi``; NaN where it failed."""
    for p in range(lo, hi):
        if not _point(par, bulk, shear, tk, tg, rows, e_new[p], e_old[p], old[p], dt, dtemp,
                      new[p], stress[p], tangent[p]):  # fmt: skip
            stress[p] = np.nan
            tangent[p] = np.nan
            new[p] = old[p]


@njit(cache=True, parallel=True)
def _points(par, bulk, shear, tk, tg, rows, e_new, e_old, old, dt, dtemp, new, stress, tangent):
    """:func:`_range` over all the points, by chunks on the threads."""
    n = e_new.shape[0]
    for c in prange((n + _CHUNK - 1) // _CHUNK):
        _range(par, bulk, shear, tk, tg, rows, e_new, e_old, old, dt, dtemp, new, stress, tangent,
               c * _CHUNK, min(n, (c + 1) * _CHUNK))  # fmt: skip


@njit(cache=True, nogil=True)
def _uniaxial(par, bulk, shear, tk, tg, rows, strain, times, dtemp, finite, out):
    """The tension or compression of a bar of free sides along a history of nominal strains:
    in ``out``, at each time, the nominal stress, the transverse strain, the equivalent
    plastic strain and the heating; returns the number of the times reached."""
    n_state = _BRANCH + 6 * (bulk.shape[0] - 1)
    old, new = np.zeros(n_state), np.zeros(n_state)
    e0, e1 = np.zeros(6), np.zeros(6)
    stress, tangent = np.empty(6), np.empty((6, 6))
    ratio = -0.4
    for t in range(1, strain.shape[0]):
        axial = math.log1p(strain[t]) if finite else strain[t]
        step = axial - e0[0]
        e1[0] = axial
        side = e0[1] + ratio * step
        done = False
        for _ in range(60):
            e1[1] = e1[2] = side
            if not _point(par, bulk, shear, tk, tg, rows, e1, e0, old, times[t] - times[t - 1],
                          dtemp[t], new, stress, tangent):  # fmt: skip
                return t
            slope = tangent[1, 1] + tangent[1, 2]
            if abs(stress[1]) <= 1e-9 * abs(stress[0]) + 1e-13 * abs(slope):
                done = True
                break
            side -= stress[1] / slope
        if not done:
            return t
        if step != 0.0:
            ratio = min(max((side - e0[1]) / step, -1.0), 0.5)
        out[t, 0] = stress[0] / math.exp(axial) if finite else stress[0]
        out[t, 1] = math.expm1(side) if finite else side
        out[t, 2], out[t, 3] = new[_GAMMA], new[_HEAT]
        for i in range(6):
            e0[i] = e1[i]
        for i in range(n_state):
            old[i] = new[i]
    return strain.shape[0]


# -- the parameters ------------------------------------------------------------------------


def _pairs(value, name: str) -> tuple[tuple[float, float], ...]:
    """Pairs of a modulus and a relaxation time, both positive (a zero modulus allowed)."""
    try:
        out = tuple((float(m), float(t)) for m, t in value)
    except (TypeError, ValueError):
        raise ValueError(f"thermoplastic.{name}: pairs [modulus, relaxation time]") from None
    if any(not (m >= 0.0 and t > 0.0 and math.isfinite(m + t)) for m, t in out):
        raise ValueError(f"thermoplastic.{name}: moduli >= 0 and relaxation times > 0")
    return out


def _numbers(value, name: str, low: int, high: int) -> tuple[float, ...]:
    """A list of ``low`` to ``high`` finite numbers, completed by zeros."""
    try:
        out = tuple(float(v) for v in np.atleast_1d(value))
    except (TypeError, ValueError):
        raise ValueError(f"thermoplastic.{name}: a list of numbers") from None
    if not low <= len(out) <= high or not all(map(math.isfinite, out)):
        raise ValueError(f"thermoplastic.{name}: {low} to {high} finite numbers")
    return out + (0.0,) * (high - len(out))


def _scaling_row(spec) -> tuple[float, ...]:
    """The 21 coefficients of the scaling of one spring, of its mapping: ``tension`` and
    ``compression`` (up to five coefficients ``a1 ... a5``), ``deviator_tension`` and
    ``deviator_compression`` (those of the volume by default) and the ``ratio`` ``C``."""
    if not isinstance(spec, dict):
        row = tuple(float(v) for v in spec)
        if len(row) != _ROW:
            raise ValueError(f"thermoplastic.scaling: a mapping, or {_ROW} coefficients")
    else:
        known = {"tension", "compression", "deviator_tension", "deviator_compression", "ratio"}
        unknown = sorted(set(spec) - known)
        if unknown:
            raise ValueError(f"thermoplastic.scaling: unknown keys {unknown}; allowed: "
                             f"{sorted(known)}")  # fmt: skip
        read = {k: _numbers(spec.get(k, d), f"scaling.{k}", 2, 5) for k, d in
                (("tension", _ONE), ("compression", _ONE))}  # fmt: skip
        dev = [_numbers(spec.get(f"deviator_{k}", read[k]), f"scaling.deviator_{k}", 2, 5)
               for k in ("tension", "compression")]  # fmt: skip
        row = (*read["tension"], *read["compression"], *dev[0], *dev[1],
               float(spec.get("ratio", 1.0)))  # fmt: skip
    if any(not v >= 0.0 for v in row) or any(not row[i] > 0.0 for i in (1, 6, 11, 16, 20)):
        raise ValueError("thermoplastic.scaling: coefficients >= 0, the second ones (a2) and "
                         "the ratio > 0")  # fmt: skip
    return row


@dataclass(frozen=True)
class UniaxialTest:
    """The response of a bar of free sides (:meth:`Thermoplastic.uniaxial`) at its ``times``
    and nominal ``strain``: the nominal ``stress``, the ``transverse`` strain, the equivalent
    ``plastic_strain`` and the ``heating`` (K), NaN after a step that failed."""

    times: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    transverse: np.ndarray
    plastic_strain: np.ndarray
    heating: np.ndarray


@dataclass(frozen=True)
class Thermoplastic:
    """The law of a thermoplastic polymer (see the module).

    ``young`` and ``poisson`` are those of the equilibrium spring; ``branches`` gives the
    Maxwell branches by pairs [Young's modulus, relaxation time] of the same Poisson's ratio,
    or ``shear`` and ``bulk`` give as many pairs [modulus, relaxation time] of each.
    ``scaling``: the dependence of the springs on their strain, one mapping for all of them or
    one for the equilibrium spring and one per branch (:func:`_scaling_row`); ``sharpness``
    ``xi`` of its passage from tension to compression.

    ``compression`` and ``tension``: the yield stresses ``[s0, h0, h1, h2]`` (none: no
    viscoplasticity); ``exponent`` (>= 1), ``plastic_poisson`` or ``beta``; ``viscosity``
    ``eta`` (stress x time) and ``rate_exponent``; ``kinematic``: the coefficients of ``H(g)``.

    ``temperature``: that of the material before any change (K); ``reference``: that of the
    parameters (K); ``wlf``: ``[C1, C2]`` in natural logarithms, ``ln a_T = -C1 (T - T_ref) /
    (C2 + T - T_ref)``; ``arrhenius``: the activation energy over the gas constant ``B`` (K),
    ``ln a_T = B (1 / T - 1 / T_ref)``, below the reference temperature beside ``wlf`` (a glass
    is out of equilibrium: its times hang on the temperature far less than that law says), at
    all temperatures without; ``softening``: the coefficients ``c`` (1/K) of the ``compression``,
    ``tension``, ``viscosity`` and ``kinematic`` terms. ``mullins``: ``z`` in [0, 1);
    ``heat_capacity`` per unit volume (stress / K), ``viscous_heat``: whether the dashpots heat
    too. ``convolution``: ``exact`` for a strain linear over the step, or the ``midpoint`` rule
    of the papers."""

    young: float
    poisson: float
    branches: tuple = ()
    shear: tuple = ()
    bulk: tuple = ()
    scaling: tuple | dict | None = None
    sharpness: float = 100.0
    compression: tuple | None = None
    tension: tuple | None = None
    exponent: float = 1.0
    plastic_poisson: float = 0.5
    beta: float | None = None
    viscosity: float = 0.0
    rate_exponent: float = 1.0
    kinematic: tuple = ()
    temperature: float = 296.15
    reference: float | None = None
    wlf: tuple | None = None
    arrhenius: float = 0.0
    softening: dict = field(default_factory=dict)
    mullins: float = 0.0
    heat_capacity: float | None = None
    viscous_heat: bool = True
    convolution: str = "exact"

    def __post_init__(self) -> None:
        def put(name, value):
            object.__setattr__(self, name, value)

        def number(name, low, high=math.inf, *, closed=True):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and (low <= v if closed else low < v) and v <= high):
                raise ValueError(f"thermoplastic.{name}: out of range, got {v:g}")
            put(name, v)

        number("young", 0.0, closed=False)
        if not -1.0 < float(self.poisson) < 0.5:
            raise ValueError("thermoplastic.poisson: in (-1, 0.5)")
        put("poisson", float(self.poisson))
        for name in ("branches", "shear", "bulk"):
            put(name, _pairs(getattr(self, name), name))
        if self.branches and (self.shear or self.bulk):
            raise ValueError("thermoplastic: branches, or shear and bulk")
        if len(self.shear) != len(self.bulk):
            raise ValueError("thermoplastic: as many bulk branches as shear branches "
                             "(a zero modulus for those that miss)")  # fmt: skip
        n = len(self.branches) or len(self.shear)
        if self.scaling is not None:
            if isinstance(self.scaling, dict):
                rows = (_scaling_row(self.scaling),) * (n + 1)
            else:
                rows = tuple(_scaling_row(r) for r in self.scaling)
            if len(rows) != n + 1:
                raise ValueError(f"thermoplastic.scaling: one mapping, or {n + 1} (the "
                                 "equilibrium spring, then the branches)")  # fmt: skip
            put("scaling", rows)
        number("sharpness", 0.0, closed=False)
        if (self.compression is None) != (self.tension is None):
            raise ValueError("thermoplastic: compression and tension yield stresses, or none")
        if self.compression is not None:
            for name in ("compression", "tension"):
                v = _numbers(getattr(self, name), name, 1, 4)
                if not v[0] > 0.0 or min(v) < 0.0:
                    raise ValueError(f"thermoplastic.{name}: s0 > 0, h0, h1, h2 >= 0")
                put(name, v)
        number("exponent", 1.0)
        if self.beta is not None:
            number("beta", 0.0, 4.5)
            put("plastic_poisson", (9.0 - 2.0 * self.beta) / (18.0 + 2.0 * self.beta))
        else:
            number("plastic_poisson", 0.0, 0.5)
            nu = self.plastic_poisson
            put("beta", 4.5 * (1.0 - 2.0 * nu) / (1.0 + nu))
        number("viscosity", 0.0)
        number("rate_exponent", 0.0, 1.0, closed=False)
        put("kinematic", tuple(float(v) for v in self.kinematic))
        if len(self.kinematic) > _MAX_KINEMATIC or any(not v >= 0.0 for v in self.kinematic):
            raise ValueError(f"thermoplastic.kinematic: up to {_MAX_KINEMATIC} coefficients >= 0")
        number("temperature", 0.0, closed=False)
        if self.reference is None:
            put("reference", self.temperature)
        number("reference", 0.0, closed=False)
        if self.wlf is not None:
            put("wlf", _numbers(self.wlf, "wlf", 2, 2))
            if not (self.wlf[0] >= 0.0 and self.wlf[1] > 0.0):
                raise ValueError("thermoplastic.wlf: C1 >= 0 and C2 > 0")
        number("arrhenius", 0.0)
        known = ("compression", "tension", "viscosity", "kinematic")
        soft = dict(self.softening or {})
        if set(soft) - set(known):
            raise ValueError(f"thermoplastic.softening: {', '.join(known)}")
        put("softening", {k: float(soft[k]) for k in known if k in soft})
        if not 0.0 <= float(self.mullins) < 1.0:
            raise ValueError("thermoplastic.mullins: in [0, 1)")
        put("mullins", float(self.mullins))
        if self.heat_capacity is not None:
            number("heat_capacity", 0.0, closed=False)
        put("viscous_heat", bool(self.viscous_heat))
        if self.convolution not in ("exact", "midpoint"):
            raise ValueError("thermoplastic.convolution: exact or midpoint")

    # -- configurations -----------------------------------------------------------------

    @classmethod
    def from_config(cls, spec) -> Thermoplastic:
        """A law, the name of one of :data:`POLYMERS`, or a mapping of its parameters, that may
        start from one of them: ``{polymer: pa12_vertical, temperature: 318.15}``."""
        if isinstance(spec, cls):
            return spec
        if isinstance(spec, str):
            spec = {"polymer": spec}
        if not isinstance(spec, dict):
            raise ValueError("thermoplastic: the name of a polymer or a mapping of parameters")
        spec = dict(spec)
        name = spec.pop("polymer", None)
        if name is not None:
            if name not in POLYMERS:
                raise ValueError(f"thermoplastic.polymer: one of {', '.join(POLYMERS)}, "
                                 f"got {name!r}")  # fmt: skip
            base = dict(POLYMERS[name])
            for one, other in (("beta", "plastic_poisson"), ("plastic_poisson", "beta")):
                if one in spec:
                    base.pop(other, None)
            spec = {**base, **spec}
        allowed = [f.name for f in fields(cls)]
        unknown = sorted(set(spec) - set(allowed))
        if unknown:
            raise ValueError(f"thermoplastic: unknown keys {unknown}; allowed: {allowed}")
        return cls(**spec)

    def to_config(self) -> dict:
        out = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "plastic_poisson" or value is None:
                continue  # beta gives it
            if f.name not in ("young", "poisson", "beta") and value in ((), {}, f.default):
                continue
            if isinstance(value, tuple):
                value = [list(v) if isinstance(v, tuple) else v for v in value]
            out[f.name] = dict(value) if isinstance(value, dict) else value
        return out

    # -- the law ------------------------------------------------------------------------

    def springs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The bulk and shear moduli of the springs (the equilibrium one first) and the
        relaxation times of the volume and of the deviator of their branches (infinite for
        the equilibrium spring), at zero strain before their scaling."""
        nu = self.poisson
        k = [self.young / (3.0 * (1.0 - 2.0 * nu))]
        g = [self.young / (2.0 * (1.0 + nu))]
        tk, tg = [math.inf], [math.inf]
        for e, t in self.branches:
            k.append(e / (3.0 * (1.0 - 2.0 * nu)))
            g.append(e / (2.0 * (1.0 + nu)))
            tk.append(t)
            tg.append(t)
        for (ki, t1), (gi, t2) in zip(self.bulk, self.shear, strict=True):
            k.append(ki)
            g.append(gi)
            tk.append(t1)
            tg.append(t2)
        return np.array(k), np.array(g), np.array(tk), np.array(tg)

    def initial_moduli(self) -> tuple[float, float]:
        """The instantaneous bulk and shear moduli at zero strain (those of the linear
        problems): the springs all together, half way between tension and compression."""
        k, g, _, _ = self.springs()
        fk, fg = self._scales()
        return float(k @ fk), float(g @ fg)

    def _scales(self) -> tuple[np.ndarray, np.ndarray]:
        """The scales of the bulk and shear moduli of the springs at zero strain."""
        n = 1 + (len(self.branches) or len(self.shear))
        rows = np.array(self.scaling if self.scaling is not None else [_LINEAR] * n)

        def half(at):
            t, c = (1.0 / np.sqrt(rows[:, i + 1]) + rows[:, i + 2] * rows[:, i + 3]
                    for i in (at, at + 5))  # fmt: skip
            return 0.5 * (t + rows[:, 20] * c)

        return half(0), half(10)

    def yield_stresses(self, strain=0.0, temperature: float | None = None):
        """The yield stresses in compression and in tension at the equivalent plastic
        ``strain`` and the ``temperature`` (K; that of the material by default)."""
        if self.compression is None:
            raise ValueError("thermoplastic: no yield stresses")
        x = np.asarray(strain, dtype=float)
        d = (self.temperature if temperature is None else float(temperature)) - self.reference
        return tuple(
            math.exp(-self.softening.get(name, 0.0) * d)
            * (v[0] + v[1] * x + v[2] * -np.expm1(-v[3] * x))
            for name, v in (("compression", self.compression), ("tension", self.tension))
        )

    def shift(self, temperature) -> np.ndarray:
        """The shift factor ``a_T`` of the relaxation times at a temperature (K); infinite
        (nothing relaxes) where the law of Williams, Landel and Ferry ends, ``C2`` below the
        reference temperature, unless ``arrhenius`` takes over there."""
        t = np.asarray(temperature, dtype=float) - self.reference
        log = np.zeros_like(t)
        if self.wlf is not None:
            room = self.wlf[1] + t
            with np.errstate(divide="ignore", invalid="ignore"):
                log = np.where(room > 0.0, -self.wlf[0] * t / room, np.inf)
        if self.arrhenius:
            glass = -self.arrhenius * t / (self.reference * (self.reference + t))
            log = glass if self.wlf is None else np.where(t < 0.0, glass, log)
        with np.errstate(over="ignore"):
            return np.exp(log)

    def flow_stress(self, rate: float, *, strain: float | None = None, sense: str = "compression",
                    temperature: float | None = None) -> float:  # fmt: skip
        """The true stress (its magnitude) at which a bar flows at a plastic ``rate``, in
        ``"compression"`` or ``"tension"``, at a ``temperature`` (K; that of the material by
        default) and after an equivalent plastic ``strain`` (by default once the hardening has
        saturated; to be given to a law with a linear hardening ``h0``): the root of
        ``F = (eta rate / |dP / d sigma|)^r``. ``inf`` without yield stresses. The backstress is
        left out, and nothing says that the bar gets there: a rubber reaches no such stress at
        small strains."""
        if sense not in ("compression", "tension"):
            raise ValueError("flow_stress: sense 'compression' or 'tension'")
        if not (np.isfinite(rate) and rate > 0.0):
            raise ValueError("flow_stress: a positive rate")
        if self.compression is None:
            return math.inf
        change = (self.temperature if temperature is None else float(temperature)) - self.reference
        values = []
        for name in ("compression", "tension"):
            s0, h0, h1, h2 = getattr(self, name)
            if strain is None and h0 != 0.0:
                raise ValueError("flow_stress: this law hardens without end: give the strain")
            g = math.inf if strain is None else float(strain)
            hard = (h0 * g if h0 else 0.0) + h1 * (1.0 - math.exp(-h2 * g) if h2 else 0.0)
            values.append((s0 + hard) * math.exp(-self.softening.get(name, 0.0) * change))
        (sc, st), n = values, self.exponent
        m = st / sc
        a0, a1 = (m**n + m) / (m + 1.0), 3.0 * (m**n - 1.0) / ((m + 1.0) * sc)
        side = -1.0 if sense == "compression" else 1.0
        eta = self.viscosity * math.exp(-self.softening.get("viscosity", 0.0) * change)
        gradient = 2.0 * (1.0 + self.beta / 9.0)  # of the potential, over the stress

        def excess(s):
            over = (eta * rate / (gradient * s)) ** self.rate_exponent if eta else 0.0
            return (s / sc) ** n - a1 * side * s / 3.0 - a0 - over

        low = sc if sense == "compression" else st
        if not eta:
            return float(low)
        high = 2.0 * low
        while excess(high) < 0.0:
            high *= 2.0
        return float(brentq(excess, low, high, xtol=1e-12 * low, rtol=1e-12))

    def relaxation(self, times, temperature: float | None = None):
        """The bulk and shear relaxation moduli ``K(t)``, ``G(t)`` at small strains and at a
        temperature (K; that of the material by default)."""
        k, g, tk, tg = self.springs()
        fk, fg = self._scales()
        a = float(self.shift(self.temperature if temperature is None else temperature))
        t = np.asarray(times, dtype=float)[..., None] / a
        return (fk * k * np.exp(-t / tk)).sum(-1), (fg * g * np.exp(-t / tg)).sum(-1)

    def uniaxial(self, strain, times, *, finite: bool = True, temperature=None,
                 expansion: float = 0.0) -> UniaxialTest:  # fmt: skip
        """The tension (or compression) of a bar of free sides along a history of nominal
        strains at increasing ``times``, both from zero; ``temperature``: that imposed at each
        time (K; that of the material by default), ``expansion`` its coefficient of thermal
        expansion. ``finite``: large strains (nominal stress, logarithmic strains in the
        law). The steps are those given: a coarse history is a coarse integration."""
        e, t = np.asarray(strain, dtype=float), np.asarray(times, dtype=float)
        if e.ndim != 1 or e.shape != t.shape or e.size < 2 or e[0] != 0.0 or t[0] != 0.0:
            raise ValueError("uniaxial: strains and times of the same length, from zero")
        if not (np.isfinite(e).all() and np.isfinite(t).all() and np.all(np.diff(t) >= 0)):
            raise ValueError("uniaxial: finite strains and increasing times")
        if finite and e.min() <= -1.0:
            raise ValueError("uniaxial: nominal strains above -1")
        change = np.zeros_like(e)
        if temperature is not None:
            change = np.broadcast_to(np.asarray(temperature, float), e.shape) - self.temperature
        if change[0] != 0.0:
            raise ValueError("uniaxial: the temperatures start from that of the material")
        law = self.law_of(expansion)
        out = np.full((e.size, 4), np.nan)
        out[0] = 0.0
        free = np.log1p(e) if finite else e  # the law sees the mechanical strains
        free = free - expansion * change
        seen = np.expm1(free) if finite else free
        _uniaxial(law.par, *law.moduli, law.rows, np.ascontiguousarray(seen), t,
                  np.ascontiguousarray(change), bool(finite), out)  # fmt: skip
        if expansion and np.any(change):
            if finite:
                growth = np.exp(expansion * change)
                out[:, 0], out[:, 1] = out[:, 0] / growth, (1.0 + out[:, 1]) * growth - 1.0
            else:
                out[:, 1] += expansion * change
        return UniaxialTest(t, e, *out.T)

    def law_of(self, expansion: float = 0.0) -> _ThermoplasticLaw:
        """The integration of the law at the points of a material; ``expansion``: the
        coefficient of thermal expansion of the heat that the points make (that of the
        changes of temperature of a path is taken out by the solvers)."""
        return _ThermoplasticLaw(self, expansion)


class _ThermoplasticLaw:
    """The integration of a :class:`Thermoplastic` at the points of a material (see the
    module), in small strains."""

    kind = "thermoplastic"
    symmetric = False
    thermal = True

    def __init__(self, spec: Thermoplastic, expansion: float = 0.0):
        self.spec = spec
        k, g, tk, tg = spec.springs()
        self.moduli = tuple(np.ascontiguousarray(a) for a in (k, g, tk, tg))
        rows = spec.scaling if spec.scaling is not None else (_LINEAR,) * len(k)
        self.rows = np.ascontiguousarray(rows, dtype=float)
        self.n_state = _BRANCH + 6 * (len(k) - 1)
        par = np.zeros(_N_PAR)
        nu = spec.plastic_poisson
        par[_XI], par[_BETA], par[_K] = spec.sharpness, spec.beta, 1 / math.sqrt(1 + 2 * nu**2)
        par[_N], par[_R], par[_ETA] = spec.exponent, spec.rate_exponent, spec.viscosity
        if spec.compression is not None:
            par[_SC : _HC2 + 1] = spec.compression
            par[_ST : _HT2 + 1] = spec.tension
        par[_MULLINS], par[_CP] = spec.mullins, spec.heat_capacity or 0.0
        if spec.wlf is not None:
            par[_C1], par[_C2] = spec.wlf
        par[_ARRHENIUS] = spec.arrhenius
        par[_TREF], par[_T0], par[_ALPHA] = spec.reference, spec.temperature, float(expansion)
        for at, name in ((_CC, "compression"), (_CT, "tension"), (_CETA, "viscosity"),
                         (_CB, "kinematic")):  # fmt: skip
            par[at] = spec.softening.get(name, 0.0)
        par[_MID] = float(spec.convolution == "midpoint")
        par[_VISCOUS] = float(spec.viscous_heat and spec.heat_capacity is not None)
        par[_NKIN] = len(spec.kinematic)
        par[_KIN : _KIN + len(spec.kinematic)] = spec.kinematic
        self.par = par

    def scalar(self, h) -> np.ndarray:
        """The equivalent plastic strain of the points (the variable ``p`` of the outputs)."""
        return np.asarray(h)[:, _GAMMA]

    def plastic_strain(self, h) -> np.ndarray:
        """The plastic strain of the points (tensor components)."""
        out = np.array(h)[:, _EP:_GAMMA]
        out[:, 3:] /= _R2
        return out

    def heating(self, h) -> np.ndarray:
        """The rise of the temperature of the points by their own dissipation (K)."""
        return np.asarray(h)[:, _HEAT]

    def step(self, e_new, e_old, h_old, dt, dtemp: float = 0.0):
        e1 = np.ascontiguousarray(e_new, dtype=float) * _MANDEL
        e0 = np.ascontiguousarray(e_old, dtype=float) * _MANDEL
        old = np.ascontiguousarray(h_old, dtype=float)
        n = e1.shape[0]
        new = np.empty((n, self.n_state))
        stress, tangent = np.empty((n, 6)), np.empty((n, 6, 6))
        args = (self.par, *self.moduli, self.rows, e1, e0, old, max(float(dt), 0.0),
                float(dtemp), new, stress, tangent)  # fmt: skip
        if n <= _CHUNK:
            _range(*args, 0, n)
        else:
            _points(*args)
        return stress * _MANDEL, tangent * _MANDEL[:, None] * _MANDEL, new


# -- published materials -------------------------------------------------------------------

#: The Young's moduli (MPa) of the 27 branches of the polypropylene, one per decade of time
#: from 1e-15 s at 20 C, and of the polyurethane, from 0.1 s at -30 C
_PP_MODULI = (
    127.01, 124.37, 119.87, 116.21, 112.21, 108.64, 103.33, 107.52, 100.9, 91.83, 83.582,
    79.566, 71.59, 67.222, 67.158, 67.66, 72.826, 78.687, 82.522, 86.727, 85.049, 85.997,
    80.589, 85.688, 69.0, 50.0, 218.56,
)  # fmt: skip
_TPU_MODULI = (
    237.97, 91.121, 75.296, 56.982, 44.099, 33.961, 26.551, 21.094, 17.111, 14.127, 11.942,
    10.167, 8.7719, 7.7437, 6.8576, 5.9778, 5.3304, 4.7286, 4.2352, 3.8626, 3.4947, 3.1872,
    3.0166, 2.7892, 2.7253, 2.4773, 3.0768,
)  # fmt: skip


def _decades(moduli, first: float, ratio: float) -> list[list[float]]:
    """Branches one decade apart, from the relaxation time ``first`` of the first."""
    return [[m, first * ratio**i] for i, m in enumerate(moduli)]


def _polypropylene_scaling() -> list[dict]:
    """The scaling of the springs of the polypropylene: the coefficients of its 27 branches
    are linear in their number over the first 14 and over the last 13 of them."""

    def line(first, middle, last):
        return np.interp(range(27), (0, 13, 14, 26), (first, middle, middle, last)).tolist()

    tension = zip(line(5000.0, 1e4, 1500.0), line(0.5, 0.5, 0.75), line(0, 0, 0.05), strict=True)
    compression = zip(line(4e4, 8500.0, 4500.0), line(1.5, 1.25, 1.35), line(1.0, 0.1, 0.05),
                      strict=True)  # fmt: skip
    branches = [
        {"tension": [*t, 1.0], "compression": [*c, 1.0], "ratio": r}
        for t, c, r in zip(tension, compression, line(5.0, 1.8, 1.8), strict=True)
    ]
    return [{"tension": [1000.0, 1.5], "compression": [2000.0, 1.35], "ratio": 1.8}, *branches]


#: Published materials (MPa, s, K), the parameters that ``polymer`` names. The polyamide 12 of
#: laser sintering, loaded along the building direction (``pa12_vertical``) and across it
#: (``pa12_horizontal``): the most probable parameters of the Bayesian inference of Wu et al.
#: (2023), at room temperature. The ``polypropylene`` BJ380MO (moulded) and the thermoplastic
#: ``polyurethane`` 1301 (laser-sintered): Jinaga et al. (2025); the softening ``mullins`` of
#: the polypropylene is that of 23 C, 0.6 at -10 C and 0.95 at 70 C. The ``polylactide`` of
#: fused filaments, 25 to 80 C, glass and rubber: identified here (theory notes, §481) on the
#: tensions of Luo et al. (2022), 25 to 45 C and 1.7e-4 to 300 /s, and on the yields in
#: compression and the glass transition of Slavkovic et al. (2024). In compression at room
#: temperature the cubes of two other printers yield at 53 and 79 MPa where it gives 94: scale
#: ``compression`` by a test of one's own
POLYMERS: dict[str, dict] = {
    "pa12_vertical": {
        "young": 1366.7, "poisson": 0.278,
        "shear": _decades((0.33, 27.23, 18.55, 1.62, 21.66, 9.91, 1722.24, 6.13), 7.36, 0.1),
        "bulk": _decades((28281.49, 0.30, 747.17, 467.82, 0.51, 7874.44, 39.13, 2422.40),
                         9.12, 0.1),
        "compression": [30.04, 7.85e-3, 14.41, 296.38],
        "tension": [0.80 * 30.04, 146.34, 5.24e-4, 9955.79],
        "exponent": 3.63, "beta": 0.18, "viscosity": 1.33e5, "rate_exponent": 0.18,
    },
    "pa12_horizontal": {
        "young": 1195.14, "poisson": 0.276,
        "shear": _decades((26.75, 71.53, 8.26, 10.73, 145.03, 6.00, 1655.17, 4.61), 2.83, 0.1),
        "bulk": _decades((1134.86, 1.25, 265.16, 58.64, 2605.61, 26.10, 3849.62, 2469.14),
                         14.09, 0.1),
        "compression": [35.95, 0.55, 0.30, 6938.03],
        "tension": [0.29 * 35.95, 0.032, 0.0195, 590.01],
        "exponent": 1.82, "beta": 0.076, "viscosity": 3037.09, "rate_exponent": 0.115,
    },
    "polypropylene": {
        "young": 380.0, "poisson": 0.33, "branches": _decades(_PP_MODULI, 1e-15, 10.0),
        "scaling": _polypropylene_scaling(), "sharpness": 1000.0,
        "compression": [28.9, 5.188, 5.188, 30.0], "tension": [9.43, 0.0, 5.128, 15.0],
        "exponent": 1.5, "beta": 0.64, "viscosity": 5388.03, "rate_exponent": 0.21,
        "reference": 293.15, "wlf": [112.947, 176.443],
        "softening": {"compression": 0.012282, "tension": 0.0084196, "viscosity": 0.020548},
        "mullins": 0.5, "heat_capacity": 1.7195,
    },
    "polyurethane": {
        "young": 29.491, "poisson": 0.4, "branches": _decades(_TPU_MODULI, 0.1, 10.0),
        "scaling": {"tension": [1500.0, 0.75, 8.5, 0.028, 0.75],
                    "compression": [1500.0, 0.75, 0.15, 1.0],
                    "deviator_tension": [150.0, 0.75, 8.5, 0.028, 0.075],
                    "deviator_compression": [150.0, 0.75, 0.15, 1.0]},
        "sharpness": 100.0,
        "compression": [4.5, 5.0, 5.0, 5.0], "tension": [4.5, 5.0, 7.5, 12.5],
        "exponent": 3.5, "beta": 0.64, "viscosity": 1000.0, "rate_exponent": 0.21,
        "kinematic": [20.0, 25.0], "reference": 243.15, "wlf": [524.397, 699.768],
        "mullins": 0.99, "heat_capacity": 2.0535,
    },
    "polylactide": {
        "young": 3.6, "poisson": 0.49979,  # the rubber: 1.2 MPa in shear, a bulk modulus of 2.9 GPa
        "shear": _decades((1.5, 4.1, 4.1, 7.4, 37.6, 85.6, 101.0, 208.0, 759.0), 1e-6, 10.0),
        "bulk": _decades((0.0,) * 9, 1e-6, 10.0),
        "compression": [11.9, 0.0, 9.81, 100.0], "tension": [9.88, 0.0, 4.72, 100.0],
        "viscosity": 1e5, "rate_exponent": 0.11,
        "temperature": 298.15, "reference": 328.8, "wlf": [52.15, 51.6], "arrhenius": 19100.0,
        "softening": {"compression": 0.0203, "tension": 0.0203},
    },
}  # fmt: skip
