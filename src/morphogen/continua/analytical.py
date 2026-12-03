"""Closed-form solutions of generalized continua, the references of the finite elements.

**Sheared layer.** A layer ``0 < y < h``, infinite along ``x``, its walls moved by ``u₁(0) =
0``, ``u₁(h) = Γ h``, ``u₂ = 0``: the classical solution is the uniform shear ``Γ``.

* Cosserat continuum (:class:`~morphogen.continua.elasticity.CosseratElasticity`), the
  microrotation held at the walls (``Φ₃ = 0``): ``σ₁₂ = (μ + μ_c) u' + 2μ_c Φ = τ`` is
  uniform and the balance of moments ``(β + γ) Φ'' = σ₁₂ - σ₂₁ = 2μ_c (u' + 2Φ)`` gives
  ``Φ = -τ/(2μ) (1 - cosh(ω (y - h/2)) / cosh(ω h/2))`` with ``ω² = 4 μ μ_c / ((μ + μ_c) (β
  + γ))``; the apparent shear modulus ``τ / Γ = μ / (1 - 2 N² tanh(ω h/2) / (ω h))``
  (``N² = μ_c / (μ + μ_c)``) grows from ``μ`` (thick layers) to ``μ + μ_c`` (thin ones).
* Second gradient continuum (:class:`~morphogen.continua.elasticity.
  SecondGradientElasticity`): the energy of the layer is ``½ μ u'² + ¼ (a3 + 2 a4 + a5)
  u''²``, so that ``u'' - ℓ² u'''' = 0`` with ``ℓ² = (a3 + 2 a4 + a5) / (2μ)``; with the
  strain held at the walls (``ε₁₂ = 0``, the double traction free otherwise), ``u' = B (1 -
  cosh((y - h/2)/ℓ) / cosh(h/(2ℓ)))``, the shear force ``μ (u' - ℓ² u''') = μ B`` and the
  apparent modulus ``μ / (1 - (2ℓ/h) tanh(h/(2ℓ)))``, which grows as ``12 μ ℓ² / h²`` for
  thin layers. With free double tractions, the uniform shear is the solution.

**Circular hole** of radius ``a`` in a Cosserat plate under uniaxial tension, plane strain
(Kaloni & Ariman 1967; Mindlin 1963 for couple stresses): the hoop stress at the hole is
``(3 + F) / (1 + F)`` times the applied one, ``F = 8 (1 - ν) N² / (4 + c² + 2c K₀(c) /
K₁(c))``, ``c = a N / ℓ``, ``ℓ² = (β + γ) / (4μ)`` the length of the plane couple stresses
and ``N`` the coupling number; ``3`` for large holes or ``N → 0``, Mindlin's formula of
couple stresses for ``N → 1``.

**Torsion of a circular cylinder** of radius ``r`` (Gauthier & Jahsman 1975, as written by
Lakes 1995, his eq. 35, the bracket balanced): the torsional rigidity over its classical
value ``μ π r⁴ / 2`` is ``Ω = 1 + 6 (ℓ_t / r)² (1 - 4Ψχ/3) / (1 - Ψχ)``, ``ℓ_t² = β / μ``,
``Ψ = 2β / (α + 2β)``, ``χ = I₁(pr) / (pr I₀(pr))``, ``p² = 4μ_c / (α + 2β)`` (the constants
of Lakes mapped to those of Forest: ``κ = 2μ_c``, ``μ_L = μ - μ_c``, ``β_L = β - γ``, ``γ_L =
β + γ``), the microrotation twisted with the cylinder.

**Layers of any theory** (:func:`layer_solution`): the exact fields of a homogeneous layer
whose fields depend on one coordinate, by a Chebyshev collocation of the equations of the
theory (spectral, machine precision).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen.continua.elasticity import CosseratElasticity, SecondGradientElasticity


def cosserat_shear_layer(law: CosseratElasticity, height: float, shear: float, y=None):
    """The sheared Cosserat layer (see the module): the apparent shear modulus ``τ / Γ``,
    and with ``y`` the displacement ``u₁(y)`` and the microrotation ``Φ₃(y)``."""
    mu, mc = law.mu, law.mu_c
    h = float(height)
    omega = 1.0 / law.shear_layer_length
    n2 = mc / (mu + mc)
    x = 0.5 * omega * h
    modulus = mu / (1.0 - 2.0 * n2 * np.tanh(x) / (omega * h))
    if y is None:
        return modulus
    y = np.asarray(y, dtype=float)
    tau = modulus * shear
    phi = -tau / (2 * mu) * (1.0 - np.cosh(omega * (y - h / 2)) / np.cosh(x))
    integral = -tau / (2 * mu) * (y - (np.sinh(omega * (y - h / 2)) + np.sinh(x))
                                  / (omega * np.cosh(x)))  # fmt: skip
    u = (tau * y - 2 * mc * integral) / (mu + mc)
    return modulus, u, phi


def second_gradient_shear_layer(law: SecondGradientElasticity, height: float, shear: float,
                                y=None):  # fmt: skip
    """The sheared second gradient layer, its strain held at the walls (see the module):
    the apparent shear modulus, and with ``y`` the displacement ``u₁(y)`` and the shear
    strain ``ε₁₂(y)``."""
    mu = law.mu
    ell = law.shear_length
    h = float(height)
    x = h / (2 * ell)
    b = shear / (1.0 - np.tanh(x) / x)
    modulus = mu * b / shear
    if y is None:
        return modulus
    y = np.asarray(y, dtype=float)
    c = -b / np.cosh(x)
    u = b * y + c * ell * (np.sinh((y - h / 2) / ell) + np.sinh(x))
    du = b + c * np.cosh((y - h / 2) / ell)
    return modulus, u, 0.5 * du


def cosserat_hole_concentration(law: CosseratElasticity, radius: float) -> float:
    """The stress concentration at a circular hole of a Cosserat plate under uniaxial
    tension, in plane strain (see the module)."""
    from scipy.special import k0e, k1e

    nu = law.lam / (2.0 * (law.lam + law.mu))
    n2 = law.coupling_number**2
    if n2 == 0.0 or law.beta + law.gamma == 0.0:
        return 3.0
    c = radius * np.sqrt(n2) / law.plane_length
    f = 8.0 * (1.0 - nu) * n2 / (4.0 + c**2 + 2.0 * c * k0e(c) / k1e(c))  # scaled: no underflow
    return float((3.0 + f) / (1.0 + f))


def cosserat_torsion_rigidity(law: CosseratElasticity, radius: float) -> float:
    """The torsional rigidity of a Cosserat cylinder over its classical value (see the
    module)."""
    from scipy.special import ive

    a2b = law.alpha + 2.0 * law.beta
    psi = 2.0 * law.beta / a2b
    x = np.sqrt(4.0 * law.mu_c / a2b) * radius
    chi = 0.5 if x < 1e-8 else ive(1, x) / (x * ive(0, x))  # scaled: the ratio is the same
    lt2 = law.beta / law.mu
    return float(1.0 + 6.0 * lt2 / radius**2 * (1.0 - 4.0 * psi * chi / 3.0) / (1.0 - psi * chi))


def _chebyshev(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The Chebyshev points ``cos(π j / n)`` and the differentiation matrix (Trefethen
    2000, ``cheb``)."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2.0, np.ones(n - 1), 2.0]) * (-1.0) ** np.arange(n + 1)
    dx = x[:, None] - x[None, :]
    d = np.outer(c, 1.0 / c) / (dx + np.eye(n + 1))
    d -= np.diag(d.sum(axis=1))
    return x, d


@dataclass
class LayerSolution:
    """The fields ``q = (u, φ)`` of a layer at the Chebyshev points ``y`` (points x
    components), the generalized tractions ``A q' + B q`` on the planes ``y`` and the
    values at any points by polynomial interpolation (:meth:`at`)."""

    y: np.ndarray
    q: np.ndarray
    tractions: np.ndarray
    height: float

    def at(self, y) -> np.ndarray:
        """The fields (points x components) at heights ``y`` (barycentric interpolation of
        the Chebyshev points)."""
        y = np.atleast_1d(np.asarray(y, dtype=float))
        n = len(self.y) - 1
        w = (-1.0) ** np.arange(n + 1)
        w[0] *= 0.5
        w[-1] *= 0.5
        diff = y[:, None] - self.y[None, :]
        exact = np.isclose(diff, 0.0, atol=1e-14 * self.height)
        diff[exact] = 1.0
        k = w[None, :] / diff
        out = (k @ self.q) / k.sum(axis=1)[:, None]
        rows, cols = np.nonzero(exact)
        out[rows] = self.q[cols]
        return out


def layer_solution(law, height: float, bottom: dict, top: dict, *, dimension: int = 2,
                   axis: int = 1, points: int = 64, loads=None) -> LayerSolution:  # fmt: skip
    """The exact fields of a homogeneous layer ``0 < x_axis < height`` of any theory whose
    fields depend on ``x_axis`` only, to the precision of a Chebyshev collocation of
    ``points`` intervals (spectral: machine precision for smooth solutions).

    The unknowns ``q = (u, φ)`` (``d + n_g`` components of the theory in its dimension);
    the energy ``½ G · H · G`` of the primary gradients ``G = P q' + Q q`` gives the
    equations ``A q'' + (B - Bᵀ) q' - C q = 0`` (``A = Pᵀ H P``, ``B = Pᵀ H Q``, ``C = Qᵀ
    H Q``) and the generalized tractions ``A q' + B q`` on the planes of the layer.
    ``bottom`` and ``top``: prescribed components ``{component: value}``; the others take
    the tractions of ``loads`` (``{"bottom": {component: value}, "top": ...}``, outward
    normals: ``-e_axis`` at the bottom), zero by default."""
    t = law.theory
    d = dimension
    g = t.n_g(d)
    nq = d + g
    h_mat = law.primary_matrix(d)
    n_prim = t.n_primary(d)
    p = np.zeros((n_prim, nq))
    q_mat = np.zeros((n_prim, nq))
    for i in range(d):
        p[d * i + axis, i] = 1.0
    for k in range(g):
        q_mat[d * d + k, d + k] = 1.0
        p[d * d + g + d * k + axis, d + k] = 1.0
    a = p.T @ h_mat @ p
    b = p.T @ h_mat @ q_mat
    c = q_mat.T @ h_mat @ q_mat
    n = int(points)
    x, dx = _chebyshev(n)
    h = float(height)
    y = 0.5 * h * (1.0 - x)
    dy = -(2.0 / h) * dx
    d2 = dy @ dy
    big = np.kron(d2, a) + np.kron(dy, b - b.T) - np.kron(np.eye(n + 1), c)
    rhs = np.zeros((n + 1) * nq)
    trac = np.kron(dy, a) + np.kron(np.eye(n + 1), b)  # A q' + B q at every point
    loads = loads or {}
    for j, fixed, sign, name in ((0, bottom, -1.0, "bottom"), (n, top, 1.0, "top")):
        applied = loads.get(name, {})
        for comp in range(nq):
            row = j * nq + comp
            if comp in fixed:
                big[row] = 0.0
                big[row, row] = 1.0
                rhs[row] = float(fixed[comp])
            else:
                big[row] = sign * trac[row]
                rhs[row] = float(applied.get(comp, 0.0))
    sol = np.linalg.solve(big, rhs).reshape(n + 1, nq)
    tractions = (trac @ sol.ravel()).reshape(n + 1, nq)
    return LayerSolution(y, sol, tractions, h)


__all__ = [
    "LayerSolution",
    "cosserat_hole_concentration",
    "cosserat_shear_layer",
    "cosserat_torsion_rigidity",
    "layer_solution",
    "second_gradient_shear_layer",
]
