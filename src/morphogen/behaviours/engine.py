"""Compiled integration of the behaviours assembled from bricks (:mod:`morphogen.behaviours.
bricks`): the points of a solver, and the material points of the tests.

A behaviour is a sum of branches in parallel, which all see the total strain and whose
stresses add. A branch is a *chain* (an elasticity in series with inelastic mechanisms and
Kelvin units, the strain split as ``eps = eps_e + sum_I eps_p^I + sum_k eps_v^k + eps_th``)
or a *dashpot* (a stress proportional to the strain rate). Each mechanism ``I`` has a
criterion ``f_I(sigma - X_I)``, an initial size ``R0_I``, isotropic terms ``R_I(p_I)`` of
its cumulated strain ``p_I``, backstresses ``X_I = sum_k X_Ik`` with their evolution laws,
and a flow, the rate ``dp_I/dt`` as a function of the overstress ``f_I - R0_I - R_I``
(zero overstress for rate-independent plasticity).

The step of a chain is integrated by the implicit Euler method (Besson et al. 2010,
*Non-linear mechanics of materials*, chapter 6) on the unknowns ``y = (d eps_e, d p_I,
d X_Ik, d eps_v^k)``: the residuals are the split of the strain increment, the condition
``f_I - R0_I - R_I(p_I) - sigma_v(dp_I / dt) = 0`` of each active mechanism (``sigma_v``:
the inverse of its flow; ``dp_I = 0`` for the others), the implicit evolution of each
backstress and of each Kelvin strain. Newton's method solves them with the exact Jacobian
of the residuals, computed by the complex step (``dR/dy_j = Im R(y + i h e_j) / h``,
Squire & Trapp 1998; Tanaka et al. 2014 for constitutive updates): every brick only
gives its equations, written for complex numbers. The active mechanisms are those whose
criterion is exceeded by the elastic trial, corrected until every active one has a
positive increment and no inactive one is exceeded (the active set of multisurface
plasticity, Simo & Hughes 1998). The consistent tangent follows from the same Jacobian:
``d sigma / d eps = C (J^-1)_ee``.

Conventions of the kernels: Voigt components ``(11, 22, 33, 23, 31, 12)``, stresses and
backstresses by their tensor components, strains with engineering shears. The equations
are written relative to a stress scale (the largest diagonal stiffness of the chain), so
that all residuals are dimensionless.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from morphogen._jit import njit, prange
from morphogen.homogenization.tensors import gauss_solve

# -- codes of the bricks -----------------------------------------------------------------

#: Branches
CHAIN = 0
DASHPOT = 1
#: Criteria
MISES = 0
HILL = 1
DRUCKER_PRAGER = 2
#: Flows (the rate of the cumulated strain as a function of the overstress)
PLASTIC = 0
NORTON = 1
GAROFALO = 2
DOUBLE_NORTON = 3
NORTON_EXP = 4
STRAIN_HARDENING = 5
DRAG_HARDENING = 6
#: Isotropic hardening terms
LINEAR = 0
VOCE = 1
POWER = 2
TABLE = 3
#: Kinematic hardening terms (Prager: Armstrong-Frederick with D = 0)
ARMSTRONG_FREDERICK = 0
OHNO_WANG = 1
BURLET_CAILLETAUD = 2
EVOLVING_RECOVERY = 3

#: Columns of the tables: branches, mechanisms, isotropic terms, kinematic terms, Kelvin units
BRANCH_COLS = 7  # kind, mech start, mech count, kelvin start, kelvin count, state, par
MECH_COLS = 8  # criterion, flow, iso start, iso count, kin start, kin count, par, state
ISO_COLS = 3  # code, par, number of points (tables)
KIN_COLS = 3  # code, par, state
KELVIN_COLS = 2  # par, state
#: Parameters of a mechanism: R0, six of its criterion, six of its flow
MECH_PAR = 13
#: Parameters of a kinematic term: C, D, its third and fourth (m of Ohno-Wang, eta of
#: Burlet-Cailletaud, phi_inf and omega of an evolving recovery), the static recovery M and
#: its exponent
KIN_PAR = 6
#: Parameters of a Kelvin unit: its modulus, viscosity and Poisson's ratio
KELVIN_PAR = 3
#: Parameters of a branch: its 6 x 6 stiffness (chain) or its viscosities (dashpot)
BRANCH_PAR = 36
#: The global parameters: the thermal expansion (engineering Voigt components)
GLOBAL_PAR = 6
#: The global state: the total strain at the end of the last step
GLOBAL_STATE = 6
#: Internal variables of a mechanism: its strain (6) and its cumulated strain
MECH_STATE = 7

#: Tolerance of the residuals (dimensionless), iterations of Newton's method, corrections
#: of the active set
TOL = 1e-12
MAX_NEWTON = 60
MAX_ACTIVE = 6
#: The complex step
_H = 1e-30


# -- small helpers ---------------------------------------------------------------------


@njit(cache=True, inline="always", error_model="numpy")
def _contract(a, b):
    """``a : b`` of two symmetric tensors by their stress-like Voigt components."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + 2.0 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5])


@njit(cache=True, error_model="numpy")
def _criterion(code, sig, x, par, mp, n_eng, n_t):
    """The value of the criterion of a mechanism at the stress ``sig`` and backstress ``x``
    (complex), and its normal: ``n_eng`` (the direction of the inelastic strain, engineering
    shears: the gradient of the potential with respect to the Voigt components of the
    stress) and ``n_t`` (its tensor components, which drive the backstresses)."""
    s = np.empty(6, dtype=np.complex128)
    tr = (sig[0] - x[0] + sig[1] - x[1] + sig[2] - x[2]) / 3.0
    for i in range(3):
        s[i] = sig[i] - x[i] - tr
    for i in range(3, 6):
        s[i] = sig[i] - x[i]
    if code == HILL:
        h = par[mp + 1 : mp + 7]
        hs = h[0] * s[0] + h[1] * s[1] + h[2] * s[2]
        j2 = 1.5 * (h[0] * s[0] * s[0] + h[1] * s[1] * s[1] + h[2] * s[2] * s[2])
        j2 += 3.0 * (h[3] * s[3] * s[3] + h[4] * s[4] * s[4] + h[5] * s[5] * s[5])
        if j2.real == 0.0 and j2.imag == 0.0:
            for i in range(6):
                n_t[i] = 0j
                n_eng[i] = 0j
            return 0j
        j = cmath.sqrt(j2)
        for i in range(3):  # d(J^2)/d sigma_k = 3 h_k s_k - sum_i h_i s_i
            n_eng[i] = (3.0 * h[i] * s[i] - hs) / (2.0 * j)
            n_t[i] = n_eng[i]
        for i in range(3, 6):
            n_eng[i] = 3.0 * h[i] * s[i] / j
            n_t[i] = 0.5 * n_eng[i]
        return j
    j2 = 1.5 * _contract(s, s)
    if j2.real == 0.0 and j2.imag == 0.0:  # no deviator: no direction of flow
        for i in range(6):
            n_t[i] = 0j
            n_eng[i] = 0j
        if code == DRUCKER_PRAGER:
            return par[mp + 1] * (sig[0] + sig[1] + sig[2])
        return 0j
    j = cmath.sqrt(j2)
    for i in range(3):
        n_t[i] = 1.5 * s[i] / j
        n_eng[i] = n_t[i]
    for i in range(3, 6):
        n_t[i] = 1.5 * s[i] / j
        n_eng[i] = 2.0 * n_t[i]
    if code == DRUCKER_PRAGER:  # f = J + alpha tr(sigma); the flow dilates by beta
        alpha, beta = par[mp + 1], par[mp + 2]
        for i in range(3):
            n_eng[i] += beta
        return j + alpha * (sig[0] + sig[1] + sig[2])
    return j


@njit(cache=True, error_model="numpy")
def _isotropic(iiso, start, count, par, p):
    """The isotropic hardening ``R(p)`` (beyond R0) of the terms of a mechanism."""
    r = 0j
    for t in range(start, start + count):
        code, q = iiso[t, 0], iiso[t, 1]
        if code == LINEAR:
            r += par[q] * p
        elif code == VOCE:
            r += par[q] * (1.0 - cmath.exp(-par[q + 1] * p))
        elif code == POWER:  # K ((e0 + p)^n - e0^n), Swift; Ludwik for a small e0
            e0 = par[q + 2]
            r += par[q] * ((e0 + p) ** par[q + 1] - e0 ** par[q + 1])
        else:  # TABLE: piecewise linear (p_i, R_i), constant after its last point
            m = iiso[t, 2]
            if p.real >= par[q + 2 * (m - 1)]:
                r += par[q + 2 * (m - 1) + 1]
                continue
            k = 0
            while k < m - 2 and p.real > par[q + 2 * (k + 1)]:
                k += 1
            p0, r0 = par[q + 2 * k], par[q + 2 * k + 1]
            p1, r1 = par[q + 2 * k + 2], par[q + 2 * k + 3]
            r += r0 + (r1 - r0) / (p1 - p0) * (p - p0)
    return r


@njit(cache=True, error_model="numpy")
def _overstress(code, par, mp, rate, p):
    """The viscous stress ``sigma_v`` of the flow at the rate ``rate`` of the cumulated
    strain ``p``: the inverse of the flow ``rate = phi(sigma_v, p)``; zero for
    rate-independent plasticity."""
    f = mp + 7
    if code == PLASTIC:
        return 0j
    if code == NORTON:  # rate = (s / K)^n
        return par[f] * rate ** (1.0 / par[f + 1])
    if code == GAROFALO:  # rate = rate0 sinh((s / K)^q)^n
        u = cmath.asinh((rate / par[f + 2]) ** (1.0 / par[f + 1]))
        return par[f] * u ** (1.0 / par[f + 3])
    if code == STRAIN_HARDENING:  # rate = (s / K)^n (p + v0)^m
        return par[f] * (rate / (p + par[f + 3]) ** par[f + 2]) ** (1.0 / par[f + 1])
    if code == DRAG_HARDENING:  # rate = u^n exp(alpha u^(n+1)), u = s / K, K = K0 + Q (1-e^-bp)
        if rate.real <= 0.0:
            return 0j
        k0, qk, bk, n, alpha = par[f], par[f + 1], par[f + 2], par[f + 3], par[f + 4]
        w = cmath.log(rate) / n  # w = ln u: n w + alpha e^((n+1) w) = ln rate, convex in w
        for _ in range(100):
            ew = alpha * cmath.exp((n + 1.0) * w)
            dw = (n * w + ew - cmath.log(rate)) / (n + (n + 1.0) * ew)
            w -= dw
            if abs(dw) <= 1e-15 * (1.0 + abs(w)):
                break
        return (k0 + qk * (1.0 - cmath.exp(-bk * p))) * cmath.exp(w)
    if code == DOUBLE_NORTON:  # rate = (s / K1)^n1 + (s / K2)^n2
        k1, n1, k2, n2 = par[f], par[f + 1], par[f + 2], par[f + 3]
        x = min(k1 * rate.real ** (1.0 / n1), k2 * rate.real ** (1.0 / n2)) + 0j
        for _ in range(100):
            a, b = (x / k1) ** n1, (x / k2) ** n2
            g = a + b - rate
            dx = g / (n1 * a / x + n2 * b / x)
            x -= dx
            if x.real <= 0.0:
                x = 1e-3 * (x + dx)
            if abs(dx) <= 1e-15 * abs(x):
                break
        return x
    # NORTON_EXP: rate = (s / K)^n exp(alpha (s / K)^(n + 1)) (Lemaitre & Chaboche)
    k, n, alpha = par[f], par[f + 1], par[f + 2]
    u = rate ** (1.0 / n) + 0j
    for _ in range(100):  # u = s / K: n ln u + alpha u^(n+1) = ln rate
        g = n * cmath.log(u) + alpha * u ** (n + 1.0) - cmath.log(rate)
        du = g / (n / u + alpha * (n + 1.0) * u**n)
        u -= du
        if u.real <= 0.0:
            u = 1e-3 * (u + du)
        if abs(du) <= 1e-15 * abs(u):
            break
    return k * u


# -- one chain ---------------------------------------------------------------------------


@njit(cache=True, error_model="numpy")
def _chain_size(b, ibr, ime):
    """The number of unknowns of the chain ``b``."""
    n = 6
    for m in range(ibr[b, 1], ibr[b, 1] + ibr[b, 2]):
        n += 1 + 6 * ime[m, 5]
    return n + 6 * ibr[b, 4]


@njit(cache=True, error_model="numpy")
def _residual(y, r, b, ibr, ime, iiso, ikin, ikv, par, old, de, dt, active, scale):
    """The residuals ``r`` (complex) of the chain ``b`` at the unknowns ``y`` (complex):
    ``de`` the increment of the mechanical strain, ``old`` the state at the start of the
    step, ``active`` the active mechanisms."""
    m0, mc, k0, kc, so, po = ibr[b, 1], ibr[b, 2], ibr[b, 3], ibr[b, 4], ibr[b, 5], ibr[b, 6]
    sig = np.empty(6, dtype=np.complex128)
    for i in range(6):
        acc = 0j
        for j in range(6):
            acc += par[po + 6 * i + j] * (old[so + j] + y[j])
        sig[i] = acc
    for i in range(6):
        r[i] = y[i] - de[i]
    x = np.empty(6, dtype=np.complex128)
    xk = np.empty(6, dtype=np.complex128)
    n_eng = np.empty(6, dtype=np.complex128)
    n_t = np.empty(6, dtype=np.complex128)
    pos = 6
    for m in range(m0, m0 + mc):
        crit, flow, is0, isc = ime[m, 0], ime[m, 1], ime[m, 2], ime[m, 3]
        ks0, ksc, mp, ms = ime[m, 4], ime[m, 5], ime[m, 6], ime[m, 7]
        dp = y[pos]
        for i in range(6):
            x[i] = 0j
        for k in range(ksc):
            ko = ikin[ks0 + k, 2]
            for i in range(6):
                x[i] += old[ko + i] + y[pos + 1 + 6 * k + i]
        if active[m]:
            f = _criterion(crit, sig, x, par, mp, n_eng, n_t)
            p = old[ms + 6] + dp
            hard = par[mp] + _isotropic(iiso, is0, isc, par, p)
            r[pos] = (f - hard - _overstress(flow, par, mp, dp / dt, p)) / scale
            for i in range(6):
                r[i] += dp * n_eng[i]
        else:
            r[pos] = dp
        for k in range(ksc):
            t = ks0 + k
            code, kp, ko = ikin[t, 0], ikin[t, 1], ikin[t, 2]
            c, d, third, fourth = par[kp], par[kp + 1], par[kp + 2], par[kp + 3]
            rec, rexp = par[kp + 4], par[kp + 5]
            q = pos + 1 + 6 * k
            for i in range(6):
                xk[i] = old[ko + i] + y[q + i]
            for i in range(6):
                r[q + i] = y[q + i]
            if active[m]:
                if code == OHNO_WANG:  # recovery D (J(X) / (C / D))^m X
                    jx2 = 1.5 * _contract(xk, xk)
                    if jx2.real > 0.0 and d > 0.0:
                        fade = d * (cmath.sqrt(jx2) * d / c) ** third
                    else:
                        fade = 0j
                    for i in range(6):
                        r[q + i] -= 2.0 / 3.0 * c * dp * n_t[i] - fade * xk[i] * dp
                elif code == BURLET_CAILLETAUD:  # D (eta X + (1 - eta) 2/3 (X : n) n)
                    xn = 2.0 / 3.0 * _contract(xk, n_t)
                    for i in range(6):
                        fade = d * (third * xk[i] + (1.0 - third) * xn * n_t[i])
                        r[q + i] -= 2.0 / 3.0 * c * dp * n_t[i] - fade * dp
                elif code == EVOLVING_RECOVERY:  # a recovery D phi(p) X, phi(p) = phi_inf
                    # + (1 - phi_inf) e^(-omega p): phi_inf the third parameter, omega the fourth
                    phi = third + (1.0 - third) * cmath.exp(-fourth * (old[ms + 6] + dp))
                    for i in range(6):
                        r[q + i] -= 2.0 / 3.0 * c * dp * n_t[i] - d * phi * xk[i] * dp
                else:
                    for i in range(6):
                        r[q + i] -= 2.0 / 3.0 * c * dp * n_t[i] - d * xk[i] * dp
            if rec > 0.0:  # static recovery: dX = - C (J(X) / M)^m X / J(X) dt
                jx2 = 1.5 * _contract(xk, xk)
                if jx2.real > 0.0:
                    jx = cmath.sqrt(jx2)
                    w = dt * c * (jx / rec) ** rexp / jx
                    for i in range(6):
                        r[q + i] += w * xk[i]
            for i in range(6):
                r[q + i] /= scale
        pos += 1 + 6 * ksc
    trs = sig[0] + sig[1] + sig[2]
    for k in range(k0, k0 + kc):
        kp, ko = ikv[k, 0], ikv[k, 1]
        e, eta, nu = par[kp], par[kp + 1], par[kp + 2]
        for i in range(6):
            ev = old[ko + i] + y[pos + i]
            # eta deps_v/dt = S sigma - E eps_v, S the compliance of a unit modulus
            if i < 3:
                load = (1.0 + nu) * sig[i] - nu * trs
            else:  # engineering shears
                load = 2.0 * (1.0 + nu) * sig[i]
            r[pos + i] = y[pos + i] - dt * (load - e * ev) / eta
            r[i] += y[pos + i]
        pos += 6


@njit(cache=True, error_model="numpy")
def _jacobian(y, b, ibr, ime, iiso, ikin, ikv, par, old, de, dt, active, scale, r, jac):
    """The residuals ``r`` and their exact Jacobian ``jac`` at ``y`` by the complex step."""
    n = y.size
    yc = np.empty(n, dtype=np.complex128)
    rc = np.empty(n, dtype=np.complex128)
    for j in range(n):
        for i in range(n):
            yc[i] = y[i]
        yc[j] += 1j * _H
        _residual(yc, rc, b, ibr, ime, iiso, ikin, ikv, par, old, de, dt, active, scale)
        for i in range(n):
            jac[i, j] = rc[i].imag / _H
            if j == 0:
                r[i] = rc[i].real


@njit(cache=True, error_model="numpy")
def _trial(m, sig, ime, iiso, ikin, par, old):
    """The overstress ``f - R0 - R(p)`` of the mechanism ``m`` at the stress ``sig`` and
    its backstresses at the start of the step (real)."""
    crit, is0, isc, ks0, ksc, mp, ms = (ime[m, 0], ime[m, 2], ime[m, 3], ime[m, 4], ime[m, 5],
                                        ime[m, 6], ime[m, 7])  # fmt: skip
    x = np.zeros(6, dtype=np.complex128)
    for k in range(ksc):
        ko = ikin[ks0 + k, 2]
        for i in range(6):
            x[i] += old[ko + i]
    n_eng = np.empty(6, dtype=np.complex128)
    n_t = np.empty(6, dtype=np.complex128)
    f = _criterion(crit, sig, x, par, mp, n_eng, n_t)
    hard = par[mp] + _isotropic(iiso, is0, isc, par, old[ms + 6] + 0j)
    return (f - hard).real


@njit(cache=True, error_model="numpy")
def _chain_step(b, ibr, ime, iiso, ikin, ikv, par, old, new, de, dt, stress, tangent):
    """Integrate the chain ``b`` over a step: its stress is added to ``stress``, its
    tangent to ``tangent`` and its internal variables written in ``new``. Returns 0, or 1
    if Newton's method failed."""
    m0, mc, k0, kc, so, po = ibr[b, 1], ibr[b, 2], ibr[b, 3], ibr[b, 4], ibr[b, 5], ibr[b, 6]
    n = _chain_size(b, ibr, ime)
    stiff = np.empty((6, 6))
    scale = 0.0
    for i in range(6):
        for j in range(6):
            stiff[i, j] = par[po + 6 * i + j]
        scale = max(scale, abs(stiff[i, i]))
    if scale == 0.0:
        scale = 1.0
    # the elastic trial
    sig = np.empty(6, dtype=np.complex128)
    for i in range(6):
        acc = 0.0
        for j in range(6):
            acc += stiff[i, j] * (old[so + j] + de[j])
        sig[i] = acc
    n_mech = ime.shape[0]
    active = np.zeros(max(n_mech, 1), dtype=np.bool_)
    any_active = False
    for m in range(m0, m0 + mc):
        if _trial(m, sig, ime, iiso, ikin, par, old) > TOL * scale:
            active[m] = True
            any_active = True
    # static recoveries evolve without flow
    recovers = False
    for m in range(m0, m0 + mc):
        for k in range(ime[m, 4], ime[m, 4] + ime[m, 5]):
            if par[ikin[k, 1] + 4] > 0.0:
                recovers = True
    y = np.zeros(n)
    for i in range(6):
        y[i] = de[i]
    r = np.empty(n)
    jac = np.empty((n, n))
    if any_active or kc > 0 or recovers:
        shear = max(abs(stiff[3, 3]), 1e-300)
        converged = False
        for _attempt in range(MAX_ACTIVE):
            # starting increments of the active mechanisms: a share of the radial return
            for i in range(n):
                y[i] = 0.0
            for i in range(6):
                y[i] = de[i]
            pos = 6
            for m in range(m0, m0 + mc):
                if active[m]:
                    over = _trial(m, sig, ime, iiso, ikin, par, old)
                    y[pos] = max(0.5 * over / (3.0 * shear), 1e-14)
                pos += 1 + 6 * ime[m, 5]
            ok = False
            for _it in range(MAX_NEWTON):
                _jacobian(y, b, ibr, ime, iiso, ikin, ikv, par, old, de, dt, active, scale, r, jac)
                big = 0.0
                for i in range(n):
                    if not math.isfinite(r[i]):
                        big = math.inf
                        break
                    big = max(big, abs(r[i]))
                if big < TOL:
                    ok = True
                    break
                if not math.isfinite(big):
                    break
                dy = np.empty((n, 1))
                for i in range(n):
                    dy[i, 0] = -r[i]
                a = jac.copy()
                if gauss_solve(a, dy, n, 1):
                    break
                # viscous mechanisms keep a positive increment (their flows need it)
                pos = 6
                step = 1.0
                for m in range(m0, m0 + mc):
                    if active[m] and ime[m, 1] != PLASTIC:
                        if y[pos] + step * dy[pos, 0] <= 0.0:
                            step = min(step, 0.9 * y[pos] / -dy[pos, 0])
                    pos += 1 + 6 * ime[m, 5]
                for i in range(n):
                    y[i] += step * dy[i, 0]
            if not ok:
                break
            # the active set: active mechanisms flow forward, inactive ones are not exceeded
            changed = False
            pos = 6
            for i in range(6):
                acc = 0.0
                for j in range(6):
                    acc += stiff[i, j] * (old[so + j] + y[j])
                sig[i] = acc
            for m in range(m0, m0 + mc):
                if active[m] and y[pos] < 0.0:
                    active[m] = False
                    changed = True
                elif not active[m]:
                    # the backstresses of the end of the step (static recovery)
                    newer = old.copy()
                    for k in range(ime[m, 5]):
                        ko = ikin[ime[m, 4] + k, 2]
                        for i in range(6):
                            newer[ko + i] += y[pos + 1 + 6 * k + i]
                    if _trial(m, sig, ime, iiso, ikin, par, newer) > 1e-9 * scale:
                        active[m] = True
                        changed = True
                pos += 1 + 6 * ime[m, 5]
            if not changed:
                converged = True
                break
        if not converged:
            return 1
        # the consistent tangent: d sigma / d eps = C (J^-1)_ee
        z = np.zeros((n, 6))
        for i in range(6):
            z[i, i] = 1.0
        a = jac.copy()
        if gauss_solve(a, z, n, 6):
            return 1
        for i in range(6):
            for j in range(6):
                acc = 0.0
                for k in range(6):
                    acc += stiff[i, k] * z[k, j]
                tangent[i, j] += acc
    else:
        for i in range(6):
            for j in range(6):
                tangent[i, j] += stiff[i, j]
    # the internal variables at the end of the step
    for i in range(6):
        new[so + i] = old[so + i] + y[i]
    for i in range(6):
        acc = 0.0
        for j in range(6):
            acc += stiff[i, j] * new[so + j]
        stress[i] += acc
        sig[i] = acc
    pos = 6
    n_eng = np.empty(6, dtype=np.complex128)
    n_t = np.empty(6, dtype=np.complex128)
    x = np.empty(6, dtype=np.complex128)
    for m in range(m0, m0 + mc):
        ms, ks0, ksc = ime[m, 7], ime[m, 4], ime[m, 5]
        for i in range(6):
            x[i] = 0j
        for k in range(ksc):
            ko = ikin[ks0 + k, 2]
            for i in range(6):
                new[ko + i] = old[ko + i] + y[pos + 1 + 6 * k + i]
                x[i] += new[ko + i]
        dp = y[pos] if active[m] else 0.0
        new[ms + 6] = old[ms + 6] + dp
        if dp != 0.0:
            _criterion(ime[m, 0], sig, x, par, ime[m, 6], n_eng, n_t)
            for i in range(6):
                new[ms + i] = old[ms + i] + dp * n_eng[i].real
        else:
            for i in range(6):
                new[ms + i] = old[ms + i]
        pos += 1 + 6 * ksc
    for k in range(k0, k0 + kc):
        ko = ikv[k, 1]
        for i in range(6):
            new[ko + i] = old[ko + i] + y[pos + i]
        pos += 6
    return 0


@njit(cache=True, error_model="numpy")
def point_step(ibr, ime, iiso, ikin, ikv, par, old, new, strain, dt, dtemp, stress, tangent):
    """Integrate one point from the state ``old`` (its first six values: the total strain
    at the start of the step) to the total strain ``strain`` over ``dt`` with the change
    of temperature ``dtemp``: its stress, tangent and state ``new``. Returns 0, or 1 if
    the integration failed."""
    de = np.empty(6)
    for i in range(6):
        de[i] = strain[i] - old[i] - par[i] * dtemp  # the mechanical strain increment
        new[i] = strain[i]
    for i in range(6):
        stress[i] = 0.0
        for j in range(6):
            tangent[i, j] = 0.0
    for b in range(ibr.shape[0]):
        if ibr[b, 0] == DASHPOT:  # s = 2 eta dev(deps) / dt + kappa tr(deps) / dt
            po = ibr[b, 6]
            eta, kappa = par[po], par[po + 1]
            tr = de[0] + de[1] + de[2]
            for i in range(3):
                stress[i] += (2.0 * eta * (de[i] - tr / 3.0) + kappa * tr) / dt
                for j in range(3):
                    tangent[i, j] += (kappa - 2.0 * eta / 3.0) / dt
                tangent[i, i] += 2.0 * eta / dt
            for i in range(3, 6):
                stress[i] += eta * de[i] / dt
                tangent[i, i] += eta / dt
        elif _chain_step(b, ibr, ime, iiso, ikin, ikv, par, old, new, de, dt, stress, tangent):
            return 1
    return 0


@njit(parallel=True, cache=True, error_model="numpy")
def integrate_points(ibr, ime, iiso, ikin, ikv, par, old, strain, dt, dtemp, new, stress,
                     tangent, status):  # fmt: skip
    """The step of all the points of a solver: ``old`` (points x state), ``strain`` (points
    x 6, the total strain at the end of the step); writes ``new``, ``stress``, ``tangent``
    and ``status`` (0, or 1 where the integration failed: the stress is then NaN)."""
    for p in prange(strain.shape[0]):
        status[p] = point_step(ibr, ime, iiso, ikin, ikv, par, old[p], new[p], strain[p], dt,
                               dtemp, stress[p], tangent[p])  # fmt: skip
        if status[p]:
            for i in range(6):
                stress[p, i] = math.nan


# -- the material point of the tests ---------------------------------------------------


@njit(cache=True, error_model="numpy")
def _mixed_step(ibr, ime, iiso, ikin, ikv, par, old, new, strain, target, controls, dt,
                dtemp, stress, tangent, tol, max_iter):  # fmt: skip
    """One step of a material point whose components ``controls`` (True: the strain) are
    prescribed by ``target``, the others as stresses: ``strain`` holds the starting guess
    of the strains and receives the solution. Returns 0, or 1 if it failed."""
    unknown = np.empty(6, dtype=np.int64)
    nu = 0
    for i in range(6):
        if controls[i]:
            strain[i] = target[i]
        else:
            unknown[nu] = i
            nu += 1
    for _it in range(max_iter):
        if point_step(ibr, ime, iiso, ikin, ikv, par, old, new, strain, dt, dtemp, stress, tangent):
            return 1
        if nu == 0:
            return 0
        big = 0.0
        ref = 0.0
        stiff = 0.0
        size = 0.0
        for i in range(6):
            ref = max(ref, abs(stress[i]), abs(target[i]))
            stiff = max(stiff, abs(tangent[i, i]))
            size = max(size, abs(old[i]))
        # a floor for unloadings to zero stress: the stress of a microstrain, or the
        # rounding of the stresses of the strain at the start of the step (not that of the
        # iterate: it would accept a divergence beyond a limit load)
        ref = max(ref, stiff * max(1e-6, 1e-5 * size))
        for k in range(nu):
            big = max(big, abs(stress[unknown[k]] - target[unknown[k]]))
        if not math.isfinite(big):
            return 1
        if big <= tol * max(ref, 1e-30) or big == 0.0:
            return 0
        a = np.empty((nu, nu))
        d = np.empty((nu, 1))
        for k in range(nu):
            d[k, 0] = target[unknown[k]] - stress[unknown[k]]
            for m in range(nu):
                a[k, m] = tangent[unknown[k], unknown[m]]
        if gauss_solve(a, d, nu, 1):
            return 1
        for k in range(nu):
            strain[unknown[k]] += d[k, 0]
    return 1


@njit(parallel=True, cache=True, error_model="numpy")
def drive(ibr, ime, iiso, ikin, ikv, pars, n_state, times, targets, controls, temps, substeps,
          tol, max_iter, max_cuts, strains, stresses, states, status):  # fmt: skip
    """The responses of material points to a loading path, one per row of parameters
    ``pars``: the path passes through ``times`` with the ``targets`` (the strains of the
    components ``controls``, the stresses of the others) and the temperatures ``temps``,
    each of its segments in ``substeps`` steps (cut in halves, ``max_cuts`` times at most,
    where a step fails). Writes the strains, stresses and states at the end of each step
    (row 0: the start) and ``status`` (0, or the index of the step that failed + 1)."""
    n_sets = pars.shape[0]
    for s in prange(n_sets):
        par = pars[s]
        state = np.zeros(n_state)
        new = np.zeros(n_state)
        strain = np.zeros(6)
        trial = np.zeros(6)
        stress = np.zeros(6)
        tangent = np.zeros((6, 6))
        status[s] = 0
        row = 0
        strains[s, 0] = strain
        stresses[s, 0] = stress
        states[s, 0] = state
        for g in range(times.shape[0] - 1):
            nsub = substeps[g]
            for k in range(nsub):
                if status[s]:
                    break
                a0, a1 = k / nsub, (k + 1) / nsub
                t_start = times[g] + a0 * (times[g + 1] - times[g])
                t_end = times[g] + a1 * (times[g + 1] - times[g])
                tg_start = targets[g] + a0 * (targets[g + 1] - targets[g])
                tg_end = targets[g] + a1 * (targets[g + 1] - targets[g])
                temp_start = temps[g] + a0 * (temps[g + 1] - temps[g])
                temp_end = temps[g] + a1 * (temps[g + 1] - temps[g])
                # the step, cut in halves where it fails: intervals (u0, u1) of [0, 1]
                u0 = 0.0
                h = 1.0
                cuts = 0
                while u0 < 1.0 - 1e-14:
                    u1 = min(1.0, u0 + h)
                    tg = tg_start + u1 * (tg_end - tg_start)
                    dt = (t_end - t_start) * (u1 - u0)
                    dtemp = (temp_end - temp_start) * (u1 - u0)
                    for i in range(6):
                        trial[i] = strain[i]
                    failed = _mixed_step(ibr, ime, iiso, ikin, ikv, par, state, new, trial, tg,
                                         controls, max(dt, 1e-300), dtemp, stress, tangent, tol,
                                         max_iter)  # fmt: skip
                    if failed:
                        cuts += 1
                        if cuts > max_cuts:
                            status[s] = row + 1
                            break
                        h *= 0.5
                        continue
                    for i in range(6):
                        strain[i] = trial[i]
                    for i in range(n_state):
                        state[i] = new[i]
                    u0 = u1
                    h = min(2.0 * h, 1.0 - u0) if u0 < 1.0 else h
                if status[s]:
                    break
                row += 1
                strains[s, row] = strain
                stresses[s, row] = stress
                states[s, row] = state
        if status[s]:
            for r in range(row + 1, strains.shape[1]):
                for i in range(6):
                    strains[s, r, i] = math.nan
                    stresses[s, r, i] = math.nan
