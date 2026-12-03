"""The periodic two-phase laminate in single slip (Forest 2006, table 2.4; Forest & Sedláček
2003; Cordero, Gaubert, Forest, Busso, Gallerneau & Kruch 2010): closed-form solutions of
the generalized continuum crystal plasticity models and their size effects.

**The problem.** A soft channel ``|x| < s/2`` (elastic-perfectly plastic single crystal,
critical resolved shear stress ``τ_c``) between hard elastic layers of width ``h``, period
``l = s + h``, soft fraction ``f_s = s / l``; the slip direction ``e₁`` normal to the
interfaces, the slip plane normal ``e₂``; the mean simple glide ``u₁ = γ̄ x₂``, ``u₂(x)``
periodic; every field depends on ``x``. The classical crystal slips uniformly once
``Σ₁₂ = τ_c``; the generalized continua add an energy of the gradient of the slip (the
density of geometrically necessary dislocations), which makes the slip parabolic in the
channel and the macroscopic response a linear kinematic hardening ``Σ₁₂ = τ_c + H <γ>``
whose modulus ``H`` depends on the size ``l``.

**Cosserat crystal** (:func:`cosserat_laminate`; Cordero et al. 2010, section 2, their signs
corrected): ``σ₁₂ = τ_c`` in the channel, ``σ₂₁ = Σ`` uniform, the balance of moments ``2β
Φ'' = σ₁₂ - σ₂₁`` makes ``Φ = a x² + d`` in the channel and ``Φ = a_h cosh(ω_h (x - l/2)) +
d_h`` in the hard layer (``ω_h² = 2 μ μ_c / (β_h (μ + μ_c))``), with ``Σ = τ_c - 4 β_s
a_s = 2 μ_h (γ̄ + d_h)``; continuity of ``Φ`` and ``m₃₁ = 2β Φ'`` and the periodicity of
``u₂`` close the system.

**Micromorphic slip** (:func:`micromorphic_laminate`; the microcurl model of Cordero et
al., section 4, which coincides here with the micromorphic slip of
:mod:`morphogen.continua.plasticity`): the micromorphic variable ``χ = a x² + c`` in the
channel, ``a_h cosh(ω_h (x - l/2))`` in the hard layer (``ω_h² = H_χʰ / Aʰ``), the slip
``γ = χ - (A / H_χ) χ''`` and ``Σ = τ_c - 2 A_s a_s``. For large ``H_χ`` it tends to the
gradient plasticity of Aifantis (curl ``Hᵖ`` of Gurtin): ``Σ = τ_c + 12 A <γ> / (f_s³
l²)``.

**Dislocations** (:func:`dislocation_laminate`; Forest & Sedláček 2003, section 2): the
isostress solution of the bowing of dislocations of line tension ``T`` in the channel,
``λ² γ'' = -τ̄ / μ`` with ``λ = (T / (μ ρ_m b²))^½``, the Orowan stress ``1.5 μ b / s``.

The characteristic lengths of the four models are those of the table: ``λ``, ``(β /
μ_c)^½``, ``l_p`` and ``(A / H_χ)^½`` (``(c / τ_c)^½`` for the gradient of internal
variable).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _cosh_ratio(a, b):
    """``cosh(a) / cosh(b)`` without overflow."""
    b = np.abs(b)
    a = np.minimum(np.abs(a), b)  # inside the hard layer |a| <= b (outside: unused values)
    return np.exp(a - b) * (1 + np.exp(-2 * a)) / (1 + np.exp(-2 * b))


@dataclass
class LaminateSolution:
    """A solution of the laminate: the macroscopic stress ``stress`` (``Σ₁₂``), the mean slip
    ``mean_slip`` (``<γ>`` over the period), the hardening modulus ``hardening`` (``H`` of
    ``Σ = τ_c + H <γ>``), and the profiles of the slip, of the microrotation (Cosserat) or
    of the micromorphic variable as functions of ``x`` (:meth:`slip`, :meth:`field`); in
    ``coefficients``, ``a_h`` is the value of the cosh part at the interface."""

    model: str
    stress: float
    mean_slip: float
    hardening: float
    s: float
    h: float
    coefficients: dict

    def field(self, x) -> np.ndarray:
        """The microrotation (Cosserat) or the micromorphic variable at ``x`` (one period
        about the centre of the channel)."""
        c = self.coefficients
        x = np.asarray(x, dtype=float)
        l = self.s + self.h
        xx = (x + 0.5 * l) % l - 0.5 * l  # in (-l/2, l/2)
        soft = np.abs(xx) <= 0.5 * self.s
        w = c["omega_h"]
        hard_val = c["a_h"] * _cosh_ratio(w * (np.abs(xx) - 0.5 * l), w * self.h / 2) + c.get(
            "d_h", 0.0
        )
        return np.where(soft, c["a_s"] * xx**2 + c["d_s"], hard_val)

    def slip(self, x) -> np.ndarray:
        """The plastic slip at ``x`` (zero in the hard layers)."""
        c = self.coefficients
        x = np.asarray(x, dtype=float)
        l = self.s + self.h
        xx = (x + 0.5 * l) % l - 0.5 * l
        soft = np.abs(xx) <= 0.5 * self.s
        return np.where(soft, c["a_s"] * xx**2 + c["slip_offset"], 0.0)


def cosserat_laminate(mean_shear: float, s: float, h: float, tau_c: float, mu: float,
                      mu_c: float, beta_s: float, beta_h: float, *, mu_h: float | None = None,
                      mu_c_h: float | None = None) -> LaminateSolution:  # fmt: skip
    """The Cosserat crystal laminate (see the module), the channel entirely plastic, its
    curvature moduli ``beta`` those of ``m₃₁ = 2β Φ,₁`` (``β = γ`` of the isotropic law),
    ``mu_h`` and ``mu_c_h`` the moduli of the hard layer (those of the channel by
    default)."""
    mus, mcs = mu, mu_c
    muh = mu if mu_h is None else mu_h
    mch = mu_c if mu_c_h is None else mu_c_h
    l = s + h
    w = np.sqrt(2 * muh * mch / (beta_h * (muh + mch)))
    # unknowns: a_s, d_s, a_h, d_h, Sigma
    m = np.zeros((5, 5))
    r = np.zeros(5)
    t = np.tanh(w * h / 2)  # the cosh part written with its value at the interface
    m[0] = [s**2 / 4, 1.0, -1.0, -1.0, 0.0]  # Phi continuous
    m[1] = [beta_s * s, 0.0, beta_h * w * t, 0.0, 0.0]  # m31 continuous
    m[2] = [4 * beta_s, 0.0, 0.0, 0.0, 1.0]  # Sigma = tau_c - 4 beta_s a_s
    r[2] = tau_c
    m[3] = [0.0, 0.0, 0.0, -2 * muh, 1.0]  # Sigma = 2 mu_h (gamma + d_h)
    r[3] = 2 * muh * mean_shear
    # periodicity of u2: the integral of u2' over the period vanishes
    # channel: u2' = (tau_c + S)/(4 mu) - (tau_c - S)/(4 mu_c) + a_s x² + d_s
    # hard: u2' = (S - mu gamma + mu_c gamma + 2 mu_c Phi) / (mu + mu_c)
    k_h = 2 * mch / (muh + mch)
    m[4] = [s**3 / 12, s, k_h * 2 * t / w, k_h * h,
            s * (1 / (4 * mus) + 1 / (4 * mcs)) + h / (muh + mch)]  # fmt: skip
    r[4] = -(
        s * (tau_c / (4 * mus) - tau_c / (4 * mcs)) + h * (mch - muh) * mean_shear / (muh + mch)
    )
    a_s, d_s, a_h, d_h, sigma = np.linalg.solve(m, r)
    ee12 = (tau_c + sigma) / (4 * mus) + (tau_c - sigma) / (4 * mcs)
    offset = mean_shear + d_s - ee12  # gamma = mean_shear + Phi - e^e_12
    mean_slip = (a_s * s**3 / 12 + offset * s) / l
    hardening = 24 * beta_s * l / (s**3 + 6 * s**2 * beta_s / (beta_h * w) / np.tanh(w * h / 2)
                                   + 6 * s * beta_s * (mus + mcs) / (mus * mcs))  # fmt: skip
    coef = {"a_s": a_s, "d_s": d_s, "a_h": a_h, "d_h": d_h, "omega_h": w, "slip_offset": offset}
    return LaminateSolution(
        "cosserat", float(sigma), float(mean_slip), float(hardening), s, h, coef
    )


def micromorphic_laminate(mean_shear: float, s: float, h: float, tau_c: float, mu: float,
                          h_chi: float, a_s: float, a_h: float, *,
                          h_chi_h: float | None = None) -> LaminateSolution:  # fmt: skip
    """The micromorphic slip (microcurl) laminate (see the module), the channel entirely
    plastic: ``h_chi`` the coupling modulus (``h_chi_h`` in the hard layer, the same by
    default), ``a_s``, ``a_h`` the moduli of the gradient of the micromorphic variable."""
    hc_s = h_chi
    hc_h = h_chi if h_chi_h is None else h_chi_h
    l = s + h
    w = np.sqrt(hc_h / a_h)
    # unknowns: a (channel), c, a_h, Sigma
    m = np.zeros((4, 4))
    r = np.zeros(4)
    t = np.tanh(w * h / 2)  # the cosh part written with its value at the interface
    m[0] = [s**2 / 4, 1.0, -1.0, 0.0]  # chi continuous
    m[1] = [a_s * s, 0.0, a_h * w * t, 0.0]  # b = A chi' continuous
    m[2] = [2 * a_s, 0.0, 0.0, 1.0]  # Sigma = tau_c - 2 A_s a
    r[2] = tau_c
    # periodicity: (Sigma / mu - gamma) l + integral of the slip over the channel = 0
    m[3] = [s**3 / 12 - 2 * a_s * s / hc_s, s, 0.0, l / mu]
    r[3] = mean_shear * l
    a, c, ah, sigma = np.linalg.solve(m, r)
    offset = c - 2 * a_s * a / hc_s  # gamma = a x² + c - 2 A a / H_chi
    mean_slip = (a * s**3 / 12 + offset * s) / l
    hardening = 12 * a_s * l / (s**3 + 6 * s**2 * a_s / (a_h * w) / np.tanh(w * h / 2)
                                + 12 * s * a_s / hc_s)  # fmt: skip
    coef = {"a_s": a, "d_s": c, "a_h": ah, "d_h": 0.0, "omega_h": w, "slip_offset": offset}
    return LaminateSolution(
        "micromorphic", float(sigma), float(mean_slip), float(hardening), s, h, coef
    )


def gradient_plasticity_hardening(a: float, s: float, h: float) -> float:
    """The hardening modulus of the gradient plasticity of the slip in the channel, the
    slip and its double traction zero at the interfaces (the limit of large ``H_χ`` of the
    micromorphic slip; curl ``Hᵖ`` of Gurtin): ``12 A / (f_s³ l²)``."""
    l = s + h
    return 12.0 * a / ((s / l) ** 3 * l**2)


def dislocation_laminate(mean_shear: float, s: float, h: float, mu: float, length: float,
                         burgers: float) -> dict:  # fmt: skip
    """The isostress solution of the dislocation model (see the module), below the Orowan
    stress: the macroscopic stress ``μ γ̄ / (1 + s³ / (12 λ² l))``, the Orowan stress ``1.5
    μ b / s``, and the parabolic slip ``τ̄ (s²/4 - x²) / (2 μ λ²)`` (``length`` is ``λ``)."""
    l = s + h
    tau = mu * mean_shear / (1.0 + s**3 / (12.0 * length**2 * l))
    return {"stress": tau, "orowan": 1.5 * mu * burgers / s,
            "slip_centre": tau * s**2 / (8.0 * mu * length**2)}  # fmt: skip


def size_effect(hardening, lengths, slip: float = 0.002, tau_c: float = 0.0):
    """The flow stress ``τ_c + slip H(l)`` at the mean slip ``slip`` (0.2 % by default) over
    the periods ``lengths``, the transition length (the inflection point of ``log Σ`` versus
    ``log l``) and the scaling exponent there (its slope), as Cordero et al. (2010, section
    5) define them: ``hardening`` a function of the period."""
    lengths = np.asarray(lengths, dtype=float)
    stress = tau_c + slip * np.array([hardening(v) for v in lengths])
    x, y = np.log(lengths), np.log(stress)
    dy = np.gradient(y, x)
    d2y = np.gradient(dy, x)
    k = int(np.argmin(np.abs(d2y[2:-2]))) + 2
    sign = np.sign(d2y)
    flips = np.flatnonzero(sign[1:-1] * sign[2:] < 0) + 1
    if len(flips):
        k = int(flips[np.argmin(dy[flips])])
        t = d2y[k] / (d2y[k] - d2y[k + 1])  # linear interpolation of the inflection
        lc = float(np.exp(x[k] + t * (x[k + 1] - x[k])))
        n = float(dy[k] + t * (dy[k + 1] - dy[k]))
    else:
        lc, n = float(lengths[k]), float(dy[k])
    return stress, lc, n


__all__ = ["LaminateSolution", "cosserat_laminate", "dislocation_laminate",
           "gradient_plasticity_hardening", "micromorphic_laminate", "size_effect"]  # fmt: skip
