"""Linear elasticity of generalized continua: the energy of each theory as a quadratic form
of its measures (:mod:`morphogen.continua.theories`), its moduli ``D`` (``W = ½ M · D ·
M``) and the conjugate stresses ``D M``.

Each law is written as its energy density, term by term as in the sources, and its matrix
is the Hessian of that energy, computed exactly by polarization (``D_ab = W(e_a + e_b) -
W(e_a) - W(e_b)`` for a quadratic ``W``): the stresses are the derivatives of the energy
whatever the index conventions of the sources. The energies of the isotropic laws (Forest
2006, tables 2.1 to 2.3, whose index misprints are corrected here):

* Cosserat: ``W = ½ λ (tr e)² + μ {e} : {e} + μ_c }e{ : }e{ + ½ α (tr κ)² + β {κ} : {κ}
  + γ }κ{ : }κ{`` (``{.}`` and ``}.{`` the symmetric and skew parts), so that ``σ = λ (tr
  e) 1 + 2μ {e} + 2μ_c }e{``, ``σ_ij = λ e_kk δ_ij + (μ + μ_c) e_ij + (μ - μ_c) e_ji``, and
  ``m_ij = α κ_kk δ_ij + (β + γ) κ_ij + (β - γ) κ_ji``;
* microstretch (Eringen 1990, without his null-Lagrangian coupling ``b0``): the Cosserat
  energy plus ``λ0 ξ tr e + ½ λ1 ξ² + ½ a0 ∇ξ · ∇ξ``;
* micromorphic (Mindlin 1964, eighteen constants): ``W = ½ λ ε_ii ε_jj + μ ε_ij ε_ij +
  ½ b1 e_ii e_jj + ½ b2 e_ij e_ij + ½ b3 e_ij e_ji + g1 ε_ii e_jj + g2 ε_ij (e_ij + e_ji) +
  A1 K_iik K_kjj + A2 K_iik K_jkj + ½ A3 K_iik K_jjk + ½ A4 K_ijj K_ikk + A5 K_ijj K_kik +
  ½ A8 K_iji K_kjk + ½ A10 K_ijk K_ijk + A11 K_ijk K_jki + ½ A13 K_ijk K_ikj + ½ A14 K_ijk
  K_jik + ½ A15 K_ijk K_kji`` (the table prints ``K_kkj`` in the first term of ``K``: its
  double stress is the derivative of ``K_iik K_kjj``);
* second gradient (Mindlin 1964, form II; ``K_ijk = ε_ij,k``): ``W = ½ λ ε_ii ε_jj + μ
  ε_ij ε_ij + a1 K_kii K_jjk + a2 K_jji K_kki + a3 K_kii K_kjj + a4 K_kji K_kji + a5 K_kji
  K_ijk``; the double stress of the table, ``S_ijk``, is Mindlin's with the index of the
  gradient first (``τ_ijk = S_jki``), and its terms in ``a4`` and ``a5`` read ``2 a4
  K_kji`` and ``a5 (K_ijk + K_ikj)``.

The microstrain law (Forest & Sievert 2006) takes the energy of the strain gradient for the
gradient of its microstrain and an isotropic stiffness of the relative strain. Any other
law, anisotropic, is a symmetric matrix of the measures (:class:`GeneralElasticity`).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from typing import ClassVar

import numpy as np

from morphogen.continua.theories import Theory, theory

#: Kronecker's delta
I3 = np.eye(3)


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def _skew(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a - np.swapaxes(a, -1, -2))


def _tr(a: np.ndarray) -> np.ndarray:
    return np.trace(a, axis1=-2, axis2=-1)


def _contract(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """``a`` and ``b`` ``(..., *shape)`` contracted on their ``n`` trailing axes."""
    return np.sum(a * b, axis=tuple(range(-n, 0)))


def polarize(energy, size: int) -> np.ndarray:
    """The matrix ``D`` of a quadratic form ``energy`` (a function of (..., size) vectors,
    ``W(x) = ½ x · D · x``), exactly: ``D_ab = W(e_a + e_b) - W(e_a) - W(e_b)``."""
    eye = np.eye(size)
    single = np.asarray(energy(eye), dtype=float)
    pairs = np.asarray(energy(eye[:, None, :] + eye[None, :, :]), dtype=float)
    d = pairs - single[:, None] - single[None, :]
    d[np.diag_indices(size)] = 2.0 * single
    return 0.5 * (d + d.T)


def second_gradient_energy(k: np.ndarray, a1, a2, a3, a4, a5) -> np.ndarray:
    """``a1 K_kii K_jjk + a2 K_jji K_kki + a3 K_kii K_kjj + a4 K_kji K_kji + a5 K_kji
    K_ijk`` of gradients ``K`` (..., 3, 3, 3), ``K_ijk = ε_ij,k``, symmetrized in ``ij``
    first (Mindlin's form II; Forest 2006, table 2.3)."""
    k = 0.5 * (k + np.swapaxes(k, -3, -2))
    div = np.einsum("...kii->...k", k)  # K_kii
    grad_tr = np.einsum("...jjk->...k", k)  # K_jjk
    return (a1 * _contract(div, grad_tr, 1) + a2 * _contract(grad_tr, grad_tr, 1)
            + a3 * _contract(div, div, 1) + a4 * _contract(k, k, 3)
            + a5 * np.einsum("...kji,...ijk->...", k, k))  # fmt: skip


def second_gradient_stress(k: np.ndarray, a1, a2, a3, a4, a5) -> np.ndarray:
    """The double stress ``S_pqr = ∂W/∂K_pqr`` of the energy of
    :func:`second_gradient_energy` for gradients symmetric in ``pq``: ``a1 (K_rii δ_pq + ½
    (K_jjp δ_qr + K_jjq δ_pr)) + 2 a2 K_jjr δ_pq + a3 (K_pii δ_qr + K_qii δ_pr) + 2 a4
    K_pqr + a5 (K_rqp + K_rpq)``."""
    k = 0.5 * (k + np.swapaxes(k, -3, -2))
    div = np.einsum("...kii->...k", k)
    grad_tr = np.einsum("...jjk->...k", k)
    d = I3
    s = a1 * (np.einsum("...r,pq->...pqr", div, d)
              + 0.5 * (np.einsum("...p,qr->...pqr", grad_tr, d)
                       + np.einsum("...q,pr->...pqr", grad_tr, d)))  # fmt: skip
    s = s + 2 * a2 * np.einsum("...r,pq->...pqr", grad_tr, d)
    s = s + a3 * (np.einsum("...p,qr->...pqr", div, d) + np.einsum("...q,pr->...pqr", div, d))
    s = s + 2 * a4 * k
    s = s + a5 * (np.einsum("...rqp->...pqr", k) + np.einsum("...rpq->...pqr", k))
    return s


def second_gradient_matrix_2d(a1, a2, a3, a4, a5) -> np.ndarray:
    """The plane matrix ``[A]`` of Forest (2006, table 2.3): the double stresses
    ``(S111, S112, S221, S222, S121, S122)`` of the gradients ``(K111, K112, K221, K222,
    K121, K122)`` (``K121 = K211``, ``K122 = K212``)."""
    a = a1 + a2 + a3 + a4 + a5
    a345 = a3 + 2 * a4 + a5
    return np.array([
        [2 * a, 0, a1 + 2 * a2, 0, 0, a1 + 2 * a3],
        [0, 2 * (a2 + a4), 0, a1 + 2 * a2, a1 + 2 * a5, 0],
        [a1 + 2 * a2, 0, 2 * (a2 + a4), 0, 0, a1 + 2 * a5],
        [0, a1 + 2 * a2, 0, 2 * a, a1 + 2 * a3, 0],
        [0, 0.5 * a1 + a5, 0, 0.5 * a1 + a3, a345, 0],
        [0.5 * a1 + a3, 0, 0.5 * a1 + a5, 0, 0, a345],
    ])  # fmt: skip


class Elasticity:
    """A linear law of a theory: subclasses give ``theory`` (a name) and ``_energy(blocks)``,
    the energy density of the blocks of measures (dict of arrays ``(..., *shape)``)."""

    theory_name: ClassVar[str] = "cauchy"

    @property
    def theory(self) -> Theory:
        return theory(self.theory_name)

    def _energy(self, blocks: dict) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def energy(self, measures: np.ndarray) -> np.ndarray:
        """The energy density of measures (..., n_measures)."""
        return self._energy(self.theory.unpack(measures))

    @cached_property
    def matrix(self) -> np.ndarray:
        """``D`` (n_measures x n_measures): ``W = ½ M · D · M``, the stresses ``D M``."""
        return polarize(self.energy, self.theory.n_measures)

    def stress(self, measures: np.ndarray) -> np.ndarray:
        """The stresses (..., n_measures) conjugate to measures (..., n_measures)."""
        return np.asarray(measures) @ self.matrix.T

    def stresses(self, measures: np.ndarray) -> dict[str, np.ndarray]:
        """The named blocks of the stresses of measures."""
        t = self.theory
        return t.unpack(self.stress(measures), names=list(t.stresses))

    def primary_matrix(self, dimension: int = 3) -> np.ndarray:
        """``H = Tᵀ D T``: the energy ``½ G · H · G`` of the primary gradients."""
        t = self.theory.operator(dimension)
        return t.T @ self.matrix @ t

    def eigenvalues(self, dimension: int = 3) -> np.ndarray:
        """The eigenvalues of the energy on the measures that the theory can produce (the
        range of its operator): all positive for a stable law."""
        t = self.theory.operator(dimension)
        u, s, _ = np.linalg.svd(t, full_matrices=False)
        basis = u[:, s > 1e-10 * s.max()]
        return np.linalg.eigvalsh(basis.T @ self.matrix @ basis)

    def is_positive(self, dimension: int = 3) -> bool:
        ev = self.eigenvalues(dimension)
        return bool(ev.min() > 1e-12 * max(abs(ev).max(), 1e-300))

    def relaxed_strains(self, dimension: int = 3) -> int:
        """The generalized degrees of freedom of a point, the first ones, that stand for the
        strain and are tied to it by Lagrange multipliers in the finite elements
        (:mod:`morphogen.continua.problem`): none, but for the second gradient without
        penalty."""
        return 0

    def parameters(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]


@dataclass(frozen=True, eq=False)
class CauchyElasticity(Elasticity):
    """Classical elasticity: the 6 x 6 matrix ``stiffness`` (Voigt order 11, 22, 33, 23,
    31, 12, engineering shears), of any symmetry."""

    stiffness: np.ndarray
    theory_name = "cauchy"

    @classmethod
    def isotropic(cls, lam: float, mu: float) -> CauchyElasticity:
        from morphogen.homogenization.materials import isotropic_matrix

        return cls(isotropic_matrix(lam, mu))

    @classmethod
    def from_material(cls, material, euler=None) -> CauchyElasticity:
        """The elasticity of a :class:`~morphogen.homogenization.materials.Material`
        (turned by the Bunge angles ``euler`` for a crystal)."""
        return cls(np.asarray(material.matrix("elastic", euler), dtype=float))

    def _energy(self, blocks):
        from morphogen.homogenization.materials import voigt_to_tensor4

        c = voigt_to_tensor4(np.asarray(self.stiffness, dtype=float))
        eps = _sym(blocks["strain"])
        return 0.5 * np.einsum("...ij,ijkl,...kl->...", eps, c, eps)


@dataclass(frozen=True, eq=False)
class CosseratElasticity(Elasticity):
    """Isotropic Cosserat elasticity (Forest 2006, table 2.1): ``λ``, ``μ``, the couple
    modulus ``μ_c`` and the curvature moduli ``α``, ``β``, ``γ`` (stress / length²...:
    a stress times a length squared)."""

    lam: float
    mu: float
    mu_c: float
    alpha: float
    beta: float
    gamma: float
    theory_name = "cosserat"

    def _energy(self, blocks):
        e, k = blocks["deformation"], blocks["curvature"]
        es, ek = _sym(e), _skew(e)
        ks, kk = _sym(k), _skew(k)
        return (0.5 * self.lam * _tr(e) ** 2 + self.mu * _contract(es, es, 2)
                + self.mu_c * _contract(ek, ek, 2) + 0.5 * self.alpha * _tr(k) ** 2
                + self.beta * _contract(ks, ks, 2) + self.gamma * _contract(kk, kk, 2))  # fmt: skip

    @property
    def coupling_number(self) -> float:
        """``N = (μ_c / (μ + μ_c))^½``: 0 for the classical medium, 1 for couple stresses."""
        return float(np.sqrt(self.mu_c / (self.mu + self.mu_c)))

    @property
    def plane_length(self) -> float:
        """``ℓ = ((β + γ) / (4 μ))^½``: the length of the couple stresses of plane strain
        (``m_3j = (β + γ) Φ₃,j``)."""
        return float(np.sqrt((self.beta + self.gamma) / (4.0 * self.mu)))

    @property
    def shear_layer_length(self) -> float:
        """The length of the boundary layers of a sheared layer, ``((β + γ) (μ + μ_c) / (4
        μ μ_c))^½`` (:func:`morphogen.continua.analytical.cosserat_shear_layer`)."""
        return float(np.sqrt((self.beta + self.gamma) * (self.mu + self.mu_c)
                             / (4.0 * self.mu * self.mu_c)))  # fmt: skip


@dataclass(frozen=True, eq=False)
class MicrostretchElasticity(Elasticity):
    """Isotropic microstretch elasticity: the Cosserat moduli, the coupling ``lam0`` of the
    microdilatation to the volume change, its stiffness ``lam1`` and the modulus ``a0`` of
    its gradient (Eringen 1990, without the null-Lagrangian coupling ``b0``)."""

    lam: float
    mu: float
    mu_c: float
    alpha: float
    beta: float
    gamma: float
    lam0: float
    lam1: float
    a0: float
    theory_name = "microstretch"

    def _energy(self, blocks):
        cos = CosseratElasticity(self.lam, self.mu, self.mu_c, self.alpha, self.beta,
                                 self.gamma)._energy(blocks)  # fmt: skip
        xi = blocks["microdilatation"][..., 0]
        g = blocks["microdilatation gradient"]
        return (cos + self.lam0 * xi * _tr(blocks["deformation"]) + 0.5 * self.lam1 * xi**2
                + 0.5 * self.a0 * _contract(g, g, 1))  # fmt: skip


@dataclass(frozen=True, eq=False)
class MicromorphicElasticity(Elasticity):
    """Mindlin's isotropic micromorphic elasticity, eighteen constants (see the module and
    Forest 2006, table 2.2): ``lam``, ``mu`` of the strain, ``b1``, ``b2``, ``b3`` of the
    relative deformation, the couplings ``g1``, ``g2``, and the eleven ``A`` of the
    microdeformation gradient."""

    lam: float
    mu: float
    b1: float
    b2: float
    b3: float
    g1: float = 0.0
    g2: float = 0.0
    A1: float = 0.0
    A2: float = 0.0
    A3: float = 0.0
    A4: float = 0.0
    A5: float = 0.0
    A8: float = 0.0
    A10: float = 0.0
    A11: float = 0.0
    A13: float = 0.0
    A14: float = 0.0
    A15: float = 0.0
    theory_name = "micromorphic"

    @classmethod
    def simplified(cls, lam: float, mu: float, lam_s: float, mu_s: float, mu_c: float,
                   a_lam: float, a_mu: float) -> MicromorphicElasticity:  # fmt: skip
        """The law of Forest's micromorphic models (:mod:`morphogen.micromorphic`): ``s =
        λ_s (tr e) 1 + 2μ_s {e} + 2μ_c }e{`` and ``S_ijk = a_λ δ_ij K_llk + 2 a_μ K_ijk``
        (``b1 = λ_s``, ``b2 = μ_s + μ_c``, ``b3 = μ_s - μ_c``, ``A3 = a_λ``, ``A10 = 2
        a_μ``)."""
        return cls(lam, mu, b1=lam_s, b2=mu_s + mu_c, b3=mu_s - mu_c, A3=a_lam, A10=2 * a_mu)

    def _energy(self, blocks):
        eps = _sym(blocks["strain"])
        e = blocks["relative deformation"]
        k = blocks["microdeformation gradient"]
        w = (0.5 * self.lam * _tr(eps) ** 2 + self.mu * _contract(eps, eps, 2)
             + 0.5 * self.b1 * _tr(e) ** 2 + 0.5 * self.b2 * _contract(e, e, 2)
             + 0.5 * self.b3 * _contract(e, np.swapaxes(e, -1, -2), 2)
             + self.g1 * _tr(eps) * _tr(e)
             + self.g2 * _contract(eps, e + np.swapaxes(e, -1, -2), 2))  # fmt: skip
        kiik = np.einsum("...iik->...k", k)  # K_iik
        kkjj = np.einsum("...kjj->...k", k)  # K_kjj
        kjkj = np.einsum("...jkj->...k", k)  # K_jkj
        kiji = np.einsum("...iji->...j", k)  # K_iji
        w = w + (self.A1 * _contract(kiik, kkjj, 1) + self.A2 * _contract(kiik, kjkj, 1)
                 + 0.5 * self.A3 * _contract(kiik, kiik, 1)
                 + 0.5 * self.A4 * _contract(kkjj, kkjj, 1)
                 + self.A5 * _contract(kkjj, kjkj, 1) + 0.5 * self.A8 * _contract(kiji, kiji, 1)
                 + 0.5 * self.A10 * _contract(k, k, 3)
                 + self.A11 * np.einsum("...ijk,...jki->...", k, k)
                 + 0.5 * self.A13 * np.einsum("...ijk,...ikj->...", k, k)
                 + 0.5 * self.A14 * np.einsum("...ijk,...jik->...", k, k)
                 + 0.5 * self.A15 * np.einsum("...ijk,...kji->...", k, k))  # fmt: skip
        return w


@dataclass(frozen=True, eq=False)
class MicrostrainElasticity(Elasticity):
    """Isotropic microstrain elasticity: ``λ``, ``μ`` of the strain, ``h_lam``, ``h_mu``
    of the relative strain (``s = h_λ (tr e) 1 + 2 h_μ e``) and the five moduli ``a1`` to
    ``a5`` of the gradient of the microstrain (the energy of the strain gradient of
    :class:`SecondGradientElasticity`)."""

    lam: float
    mu: float
    h_lam: float
    h_mu: float
    a1: float = 0.0
    a2: float = 0.0
    a3: float = 0.0
    a4: float = 0.0
    a5: float = 0.0
    theory_name = "microstrain"

    @property
    def gradient_moduli(self) -> tuple[float, float, float, float, float]:
        return (self.a1, self.a2, self.a3, self.a4, self.a5)

    def _energy(self, blocks):
        eps = _sym(blocks["strain"])
        e = _sym(blocks["relative strain"])
        k = blocks["microstrain gradient"]
        return (0.5 * self.lam * _tr(eps) ** 2 + self.mu * _contract(eps, eps, 2)
                + 0.5 * self.h_lam * _tr(e) ** 2 + self.h_mu * _contract(e, e, 2)
                + second_gradient_energy(k, *self.gradient_moduli))  # fmt: skip


@dataclass(frozen=True, eq=False)
class SecondGradientElasticity(Elasticity):
    """Mindlin's isotropic strain gradient elasticity (form II, five moduli ``a1`` to
    ``a5``; Forest 2006, table 2.3). ``penalty``: with relaxed strains held to the strain by
    a penalty (:mod:`morphogen.continua.theories`), the factor of the Cauchy stiffness that
    penalizes their difference (``penalty (½ λ (tr e)² + μ e : e)``); ``0`` for the
    Lagrange multipliers."""

    lam: float
    mu: float
    a1: float = 0.0
    a2: float = 0.0
    a3: float = 0.0
    a4: float = 0.0
    a5: float = 0.0
    penalty: float = 0.0
    theory_name = "second_gradient"

    @classmethod
    def simplified(
        cls, lam: float, mu: float, length: float, **options
    ) -> SecondGradientElasticity:
        """The simplified theory of one length (Altan & Aifantis 1997; Gao & Park 2007):
        ``W = ½ λ (tr ε)² + μ ε : ε + ℓ² (½ λ ∇tr ε · ∇tr ε + μ ∇ε ⋮ ∇ε)``, that is ``a2 =
        λ ℓ² / 2``, ``a4 = μ ℓ²``."""
        return cls(lam, mu, a2=0.5 * lam * length**2, a4=mu * length**2, **options)

    @property
    def gradient_moduli(self) -> tuple[float, float, float, float, float]:
        return (self.a1, self.a2, self.a3, self.a4, self.a5)

    def relaxed_strains(self, dimension: int = 3) -> int:
        """The relaxed strain ``ψ`` (all the generalized degrees of freedom) is tied to the
        strain by multipliers without penalty, by the penalty otherwise (none tied)."""
        return 0 if self.penalty else self.theory.n_g(dimension)

    def matrix_2d(self) -> np.ndarray:
        """The plane matrix ``[A]`` of the strain gradient (Forest 2006, table 2.3)."""
        return second_gradient_matrix_2d(*self.gradient_moduli)

    @property
    def shear_length(self) -> float:
        """``ℓ = ((a3 + 2 a4 + a5) / (2 μ))^½``: the length of the boundary layers of
        shear (:func:`morphogen.continua.analytical.second_gradient_shear_layer`)."""
        return float(np.sqrt((self.a3 + 2 * self.a4 + self.a5) / (2.0 * self.mu)))

    def _energy(self, blocks):
        eps = _sym(blocks["strain"])
        w = 0.5 * self.lam * _tr(eps) ** 2 + self.mu * _contract(eps, eps, 2)
        w = w + second_gradient_energy(blocks["strain gradient"], *self.gradient_moduli)
        if self.penalty:
            e = _sym(blocks["relative strain"])
            w = w + self.penalty * (0.5 * self.lam * _tr(e) ** 2 + self.mu * _contract(e, e, 2))
        return w


@dataclass(frozen=True, eq=False)
class GeneralElasticity(Elasticity):
    """A law of any symmetry: the symmetric matrix ``stiffness`` of the measures of the
    theory ``kind`` (full tensor components, :meth:`Theory.slices`)."""

    kind: str
    stiffness: np.ndarray

    @property
    def theory(self) -> Theory:
        return theory(self.kind)

    def __post_init__(self):
        d = np.asarray(self.stiffness, dtype=float)
        n = self.theory.n_measures
        if d.shape != (n, n):
            raise ValueError(f"{self.kind}: a {n} x {n} matrix of the measures")
        if not np.allclose(d, d.T, atol=1e-12 * max(abs(d).max(), 1e-300)):
            raise ValueError("the matrix of an elastic law is symmetric")

    @cached_property
    def matrix(self) -> np.ndarray:
        return np.asarray(self.stiffness, dtype=float)

    def _energy(self, blocks):
        values = np.concatenate([b.reshape(*b.shape[: b.ndim - len(s)], -1)
                                 for b, (_, s) in zip(blocks.values(), self.theory.blocks,
                                                      strict=True)], axis=-1)  # fmt: skip
        return 0.5 * np.einsum("...a,ab,...b->...", values, self.matrix, values)


__all__ = ["CauchyElasticity", "CosseratElasticity", "Elasticity", "GeneralElasticity",
           "MicromorphicElasticity", "MicrostrainElasticity", "MicrostretchElasticity",
           "SecondGradientElasticity", "polarize", "second_gradient_energy",
           "second_gradient_matrix_2d", "second_gradient_stress"]  # fmt: skip
