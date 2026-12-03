"""Variational bounds and self-consistent estimates of the effective laws of generalized
continua (the dotted arrows of Forest 2006, figure 5.1), for material lengths of the order
of the structure: the scaling in which the cell problems of the force stresses and of the
gradients decouple (:func:`~morphogen.continua.homogenization.generalized_cell` with
``method="asymptotic"``; Forest 2002).

**Voigt and Reuss bounds** (:func:`voigt_reuss`). Each of the two cell problems minimizes
an energy over periodic fluctuations: the uniform field is admissible (the mean of the
primary matrices of the phases bounds the effective one from above, Voigt), and the uniform
generalized stress is admissible in the complementary energy (the harmonic mean bounds it
from below, Reuss), block by block, in the order of quadratic forms.

**The gradient of a scalar generalized degree of freedom** (the microrotation of the plane
Cosserat continuum, ``m_3j = (β + γ) Φ₃,j``; the micromorphic variable of the slip, ``b = A
∇χ``) is homogenized as a conductivity: its effective modulus obeys the bounds of Hashin &
Shtrikman (1962), is given by the self-consistent estimate of Bruggeman (1935) for
disordered mixtures and by that of Mori & Tanaka (1973) for inclusions in a matrix, and
equals ``(k₁ k₂)^½`` for any plane mixture of two phases of equal fractions whose phases
play symmetric roles, the checkerboard among them (Keller 1964, Dykhne 1971).
"""

from __future__ import annotations

import numpy as np


def _restricted_inverse(h: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return basis @ np.linalg.inv(basis.T @ h @ basis) @ basis.T


def voigt_reuss(laws: list, fractions, dimension: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """The Voigt (upper) and Reuss (lower) bounds of the primary matrix of the effective
    law of a mixture of laws of one theory in the decoupled scaling (see the module): the
    means ``Σ f H`` and ``(Σ f H⁺)⁺`` of their primary matrices, block by block (the force
    stresses: ``∇u`` and ``φ``; the gradients ``∇φ``), the inverses taken on the range
    common to the phases (the rigid motions excluded)."""
    f = np.asarray(fractions, dtype=float)
    f = f / f.sum()
    hs = [law.primary_matrix(dimension) for law in laws]
    t = laws[0].theory
    head = dimension * dimension + t.n_g(dimension)
    upper = sum(fi * h for fi, h in zip(f, hs, strict=True))
    lower = np.zeros_like(upper)
    for block in (slice(0, head), slice(head, None)):
        sub = [h[block, block] for h in hs]
        u, s, _ = np.linalg.svd(sum(sub), full_matrices=False)
        basis = u[:, s > 1e-12 * max(s.max(), 1e-300)]
        if not basis.shape[1]:
            continue
        compliance = sum(fi * _restricted_inverse(h, basis) for fi, h in zip(f, sub, strict=True))
        lower[block, block] = _restricted_inverse(compliance, basis)
    return upper, lower


def hashin_shtrikman(k1: float, k2: float, f2: float, dimension: int = 2) -> tuple[float, float]:
    """The bounds of Hashin & Shtrikman of the effective conductivity of an isotropic
    mixture of the phases ``k1`` (fraction ``1 - f2``) and ``k2`` (fraction ``f2``), in the
    plane (``dimension=2``) or in space: lower, upper."""
    f1 = 1.0 - f2
    d = dimension
    lo, hi = sorted((k1, k2))
    f_lo, f_hi = (f1, f2) if k1 <= k2 else (f2, f1)

    def bound(ref, other, f_ref, f_other):
        return ref + f_other / (1.0 / (other - ref) + f_ref / (d * ref)) if other != ref else ref

    return bound(lo, hi, f_lo, f_hi), bound(hi, lo, f_hi, f_lo)


def self_consistent(k1: float, k2: float, f2: float, dimension: int = 2) -> float:
    """Bruggeman's self-consistent estimate of the effective conductivity of a disordered
    isotropic mixture: ``Σ f_r (k_r - k) / (k_r + (d - 1) k) = 0``."""
    d = dimension
    f1 = 1.0 - f2
    # the root of a quadratic: (d - 1) k² + b k - k1 k2 = 0 with b from the fractions
    b = (d * f1 - 1.0) * k1 + (d * f2 - 1.0) * k2
    return float((b + np.sqrt(b * b + 4.0 * (d - 1) * k1 * k2)) / (2.0 * (d - 1)))


def mori_tanaka(
    k_matrix: float, k_inclusion: float, f_inclusion: float, dimension: int = 2
) -> float:
    """The estimate of Mori & Tanaka for spherical (circular) inclusions in a matrix: the
    lower bound of Hashin & Shtrikman when the inclusions are stiffer, the upper when
    softer (Maxwell-Garnett)."""
    d = dimension
    km, ki, f = k_matrix, k_inclusion, f_inclusion
    return float(km + f * (ki - km) * d * km / (d * km + (1.0 - f) * (ki - km)))


def dykhne(k1: float, k2: float) -> float:
    """``(k1 k2)^½``: the effective conductivity of a plane mixture of two phases of equal
    fractions that play symmetric roles (Keller 1964; Dykhne 1971), the checkerboard."""
    return float(np.sqrt(k1 * k2))


__all__ = ["dykhne", "hashin_shtrikman", "mori_tanaka", "self_consistent", "voigt_reuss"]
