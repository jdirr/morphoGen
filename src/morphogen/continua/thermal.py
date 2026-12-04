"""Thermoelasticity of generalized continua: thermal eigen-measures of every theory, chiral
(hemitropic) Cosserat media that heating twists, second grade thermoelasticity, the
gradient of entropy (hypertemperature) and its micromorphic temperature, their closed forms
and the thermal coupling tensors of periodic cells (theory.md §189).

**Thermal eigen-measures** (:class:`ThermalExpansion`). A change of temperature ``ΔT`` and
its gradient ``∇T`` make the eigen-measures ``M* = a ΔT + b ∇T`` of a theory
(:mod:`morphogen.continua.theories`), and the energy ``½ (M - M*) · D · (M - M*)``
(:meth:`~morphogen.continua.problem.GeneralizedProblem.solve`, ``eigen=``). The isotropic
expansions (:meth:`ThermalExpansion.isotropic`) are compatible: a free body under a linear
temperature stays free of stress, of couple stress and of double stress. The strain (or
the Cosserat deformation) ``α ΔT 1``; the Cosserat curvature ``α ε · ∇T`` (``κ*_ik = α
ε_ijk T,j``, the gradient of the rotation of that strain); the microdeformation of the
microstrain and micromorphic media, and the microdilatation, ``α_χ ΔT`` (``α_χ = α`` by
default: no relative eigenstrain), its gradient ``α_χ 1 ⊗ ∇T`` (with that of the rotation,
``α (δ_ik T,j - δ_jk T,i)``, for the full microdeformation); the strain gradient of the
second gradient medium ``α 1 ⊗ ∇T`` (Cardona, Forest & Sievert 1999, their eqs. 7 and 8:
the eigenstrain and its gradient).

**Chiral Cosserat media.** A centrosymmetric isotropic medium has no thermal couple stress:
the curvature is a pseudo-tensor, and ``m ∝ ΔT 1`` needs a pseudo-scalar coefficient. A
hemitropic medium (isotropic, not invariant under inversion: chiral lattices, Lakes &
Benedict 1982; Lakes 2001) may have one: the eigen-curvature ``κ* = α_κ ΔT 1`` (``chiral``
of :meth:`ThermalExpansion.isotropic`), the thermal couple stress ``m = -χ ΔT 1``, ``χ = (3α
+ 2β) α_κ`` (Nowacki 1986), and the couplings of the deformation and the curvature of
:class:`HemitropicCosseratElasticity`. Heating twists such a medium:

* a free layer ``0 < y < h`` (in space) turns its microstructure about its normal, ``Φ₂ =
  χ ΔT sinh(ω (y - h/2)) / ((α + 2β) ω cosh(ω h/2))``, ``ω² = 4 μ_c / (α + 2β)``: opposite
  rotations of the faces in boundary layers (:func:`chiral_layer`);
* a free cylinder of radius ``R`` twists by ``θ = 2 χ ΔT Ψ X / (Ω μ R² (1 - Ψ X))`` per unit
  length (:func:`chiral_twist`), ``Ψ = 2β / (α + 2β)``, ``X = I₁(pR) / (pR I₀(pR))``, ``p =
  ω``, ``Ω`` the ratio of the torsional rigidity of Gauthier & Jahsman: ``α_κ ΔT`` for thin
  cylinders (the eigen-curvature freely taken), ``2 χ ΔT Ψ / (p μ R³)`` for thick ones,
  whose radial microrotation relaxes the couple in a boundary layer.

**Gradient of entropy** (:class:`HypertemperatureElasticity`; Forest & Amestoy 2008). The
internal energy depends on the entropy and its gradient, ``ρ ε = ½ ε : C : ε + (T₀ / 2C)
(χ - β₀ tr ε)² + ½ A ∇χ · ∇χ``, ``χ = ρ (η - η₀)`` the entropy per unit volume, ``β₀ = (3λ
+ 2μ) α``, ``C`` the heat capacity at constant strain; ``b = A ∇χ`` is the hypertemperature
vector. At a given temperature field ``θ = T - T₀`` (Fourier's law still holds: ``θ`` is that
of classical conduction in a steady state) the fields minimize ``∫ ρε - θ χ``: the
``scalar`` theory with ``θ`` as the generalized body force of ``χ``
(:meth:`~morphogen.continua.problem.GeneralizedProblem.body_load`). The stress ``σ = C :
(ε - α θ_χ 1)`` follows the micromorphic temperature ``θ_χ = (T₀ / C) (χ - β₀ tr ε)``, a
smoothed temperature, ``θ_χ - (A C / T₀) Δθ_χ = θ`` in a rigid conductor, whose gradient
vanishes at free surfaces: thermal boundary layers of the length ``l_η = (A C / T₀)^½``
(their eq. 26). In a plate of thickness ``h`` under the gradient ``g`` of temperature the
curvature falls below the classical one (:func:`hypertemperature_plate`): ``κ / κ_c = (1 -
F) / (1 + ζ F)``, ``F = 12 (ℓ/h)² - 24 (ℓ/h)³ tanh(h / 2ℓ)``, ``ℓ² = A (C / T₀ + β₀² / M)``,
``ζ = b'² / (E' (C / T₀ + β₀² / M))``, ``b' = 2μ β₀ / M``, ``M = λ + 2μ``: as ``h² / (10
ℓ² (1 + ζ))`` in thin plates. The heat equation of their eq. 26, ``C θ̇_χ = k Δ(θ_χ - l_η² Δθ_χ)``,
damps a mode of wave number ``q`` at the rate ``(k / C) q² (1 + l_η² q²)``; its first-order
truncation in ``A`` (their eq. 30, the gradient of temperature model) at ``k q² / (C - T₀
A_T q²)``, which turns negative (ill-posed) for ``q > 1 / l_η`` (:func:`hypertemperature_rates`).

**Cells.** :func:`effective_thermal_expansion` gives the effective (Cauchy) thermal stresses
of a cell of any theory by Levin's mutual energy (no thermal cell problem: ``β*_a = <σ⁽ᵃ⁾ ·
a>``, ``σ⁽ᵃ⁾`` the stresses of the unit strain ``a``), exact like Levin's formula for two
phases (``β* = β₁ + (C* - C₁) (C₂ - C₁)⁻¹ (β₂ - β₁)``) whenever a uniform strain equalizes
the thermal stresses of the phases: Cauchy, centrosymmetric Cosserat and second gradient
phases; :func:`generalized_thermal_cell` the generalized thermal stresses of a cell of a
generalized theory (the thermal couple stresses of chiral cells) for the schemes of
:func:`~morphogen.continua.homogenization.generalized_cell`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen.continua.elasticity import (
    CosseratElasticity,
    Elasticity,
    SecondGradientElasticity,
    _contract,
    _skew,
    _sym,
    _tr,
    second_gradient_stress,
)
from morphogen.continua.theories import LEVI_CIVITA, theory

I3 = np.eye(3)


# -- laws ------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class HemitropicCosseratElasticity(Elasticity):
    """Isotropic but chiral (hemitropic) Cosserat elasticity: the energy of
    :class:`~morphogen.continua.elasticity.CosseratElasticity` plus the couplings of the
    deformation and the curvature ``c1 tr e tr κ + c2 {e} : {κ} + c3 }e{ : }κ{``, allowed
    because the curvature is a pseudo-tensor and the medium has no centre of symmetry
    (Lakes & Benedict 1982); they change sign with the handedness."""

    lam: float
    mu: float
    mu_c: float
    alpha: float
    beta: float
    gamma: float
    c1: float = 0.0
    c2: float = 0.0
    c3: float = 0.0
    theory_name = "cosserat"

    def _energy(self, blocks):
        e, k = blocks["deformation"], blocks["curvature"]
        w = CosseratElasticity(self.lam, self.mu, self.mu_c, self.alpha, self.beta,
                               self.gamma)._energy(blocks)  # fmt: skip
        return (w + self.c1 * _tr(e) * _tr(k) + self.c2 * _contract(_sym(e), _sym(k), 2)
                + self.c3 * _contract(_skew(e), _skew(k), 2))  # fmt: skip


@dataclass(frozen=True, eq=False)
class HypertemperatureElasticity(Elasticity):
    """The gradient of entropy of Forest & Amestoy (2008) in an isotropic thermoelastic
    solid (see the module; theory ``scalar``, the generalized degree of freedom ``χ`` the
    entropy per unit volume): the isothermal moduli ``lam``, ``mu``, the thermal expansion
    ``alpha``, the heat capacity at constant strain per unit volume ``capacity``, the
    reference temperature ``temperature`` and the modulus ``modulus`` (``A``) of the
    gradient of the entropy. Its generalized body force is the temperature ``T - T₀``."""

    lam: float
    mu: float
    alpha: float
    capacity: float
    temperature: float
    modulus: float
    theory_name = "scalar"

    @property
    def thermal_stress(self) -> float:
        """``β₀ = (3λ + 2μ) α``."""
        return (3 * self.lam + 2 * self.mu) * self.alpha

    @property
    def length(self) -> float:
        """``l_η = (A C / T₀)^½``: the length of the heat equation of a rigid conductor
        (Forest & Amestoy 2008, eq. 26)."""
        return float(np.sqrt(self.modulus * self.capacity / self.temperature))

    def entropy_temperature(self, measures) -> np.ndarray:
        """The micromorphic temperature ``θ_χ = (T₀ / C) (χ - β₀ tr ε)`` of measures
        (..., n_measures): the temperature that the local entropy would have."""
        blocks = self.theory.unpack(np.asarray(measures, dtype=float))
        chi = blocks["micromorphic variable"][..., 0]
        return self.temperature / self.capacity * (chi - self.thermal_stress *
                                                   _tr(blocks["strain"]))  # fmt: skip

    def _energy(self, blocks):
        eps = _sym(blocks["strain"])
        chi = blocks["micromorphic variable"][..., 0]
        g = blocks["micromorphic gradient"]
        theta = chi - self.thermal_stress * _tr(eps)
        return (0.5 * self.lam * _tr(eps) ** 2 + self.mu * _contract(eps, eps, 2)
                + 0.5 * self.temperature / self.capacity * theta**2
                + 0.5 * self.modulus * _contract(g, g, 1))  # fmt: skip


# -- thermal eigen-measures ------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ThermalExpansion:
    """The thermal eigen-measures of a theory: ``M* = values ΔT + gradients · ∇T``
    (``values`` (n_measures,), ``gradients`` (n_measures, 3); the full components of the
    measures, :meth:`~morphogen.continua.theories.Theory.slices`)."""

    kind: str
    values: np.ndarray
    gradients: np.ndarray

    @property
    def theory(self):
        return theory(self.kind)

    @classmethod
    def isotropic(cls, kind, alpha: float, *, micro: float | None = None,
                  chiral: float = 0.0) -> ThermalExpansion:  # fmt: skip
        """The isotropic expansion of a theory (see the module): ``alpha`` that of the
        strain, ``micro`` (``alpha`` by default) that of the microdeformation, the
        microdilatation and the relaxed strain, whose gradients follow, and ``chiral`` the
        eigen-curvature per kelvin of a hemitropic Cosserat or microstretch medium."""
        t = theory(kind)
        micro = float(alpha if micro is None else micro)
        slices = t.slices()
        values = np.zeros(t.n_measures)
        gradients = np.zeros((t.n_measures, 3))
        delta = I3.ravel()
        gradient = np.einsum("ij,kl->ijkl", I3, I3).reshape(27, 3)  # δ_ij ∂_k T
        # the rotation of the thermal strain α T 1: ω_i,k = α ε_ijk T,j
        curl = np.einsum("ijk->ikj", LEVI_CIVITA).reshape(9, 3)
        twist = (np.einsum("ik,jl->ijkl", I3, I3) - np.einsum("jk,il->ijkl", I3, I3)).reshape(
            27, 3
        )  # δ_ik T,j - δ_jk T,i
        for name, _ in t.blocks:
            part = slices[name]
            if name in ("strain", "deformation"):
                values[part] = alpha * delta
            elif name in ("relative strain", "relative deformation"):
                values[part] = (alpha - micro) * delta
            elif name == "curvature":
                values[part] = chiral * delta
                gradients[part] = alpha * curl
            elif name == "microdilatation":
                values[part] = micro
            elif name == "microdilatation gradient":
                gradients[part] = micro * I3
            elif name in ("strain gradient", "microstrain gradient"):
                gradients[part] = micro * gradient
            elif name == "microdeformation gradient":
                gradients[part] = micro * gradient + alpha * twist
        return cls(t.name, values, gradients)

    def eigen(self, temperature, gradient=None) -> np.ndarray:
        """The eigen-measures (..., n_measures) of a change of temperature (...,) and its
        gradient (..., 3 or fewer components)."""
        t = np.asarray(temperature, dtype=float)
        out = t[..., None] * self.values
        if gradient is not None:
            g = np.asarray(gradient, dtype=float)
            full = np.zeros((*g.shape[:-1], 3))
            full[..., : g.shape[-1]] = g
            out = out + full @ self.gradients.T
        return out


def _expansions(problem, expansions) -> dict:
    if isinstance(expansions, ThermalExpansion) or expansions is None:
        return {int(p): expansions for p in np.unique(problem.mesh.phase)}
    return {int(k): v for k, v in dict(expansions).items()}


def temperature_at_points(problem, nodal) -> tuple[np.ndarray, np.ndarray]:
    """The values (m, q) and gradients (m, q, d) at the integration points of a problem of
    a field given at the nodes of its (quadratic) mesh (the temperature of
    :mod:`morphogen.continua.transport`)."""
    from morphogen.continua.problem import _quadratic_values

    space = problem.space
    nodal = np.asarray(nodal, dtype=float)
    el = space.elements
    grads, _, _, _ = space.shape()
    nq = _quadratic_values(space.points[0], space.edges)
    values = np.einsum("qa,ma->mq", nq, nodal[el])
    gradients = np.einsum("mqad,ma->mqd", grads, nodal[el])
    return values, gradients


def thermal_eigen(problem, expansions, temperature, gradient=None) -> np.ndarray:
    """The eigen-measures (m, q, n_measures) of a field of temperature at the integration
    points of a :class:`~morphogen.continua.problem.GeneralizedProblem`: ``expansions`` a
    :class:`ThermalExpansion` (every phase) or a dict of the phases (``None``: no
    expansion), ``temperature`` the change of temperature, a number, its values at the
    nodes of the mesh, or a function of the points (m, q, d) returning (m, q) (then
    ``gradient``, a function returning (m, q, d), gives its gradient; zero by default)."""
    space = problem.space
    x = space.point_positions()
    m, q, d = x.shape
    if callable(temperature):
        t = np.asarray(temperature(x), dtype=float).reshape(m, q)
        g = np.zeros((m, q, d)) if gradient is None else np.asarray(gradient(x), float)
    elif np.ndim(temperature) == 0:
        t = np.full((m, q), float(temperature))
        g = np.zeros((m, q, d))
    else:
        t, g = temperature_at_points(problem, temperature)
    out = np.zeros((m, q, problem.theory.n_measures))
    for phase, expansion in _expansions(problem, expansions).items():
        if expansion is None:
            continue
        if expansion.theory.name != problem.theory.name:
            raise ValueError(f"the expansion of phase {phase} is of the theory "
                             f"{expansion.theory.name}, the problem "
                             f"{problem.theory.name}")  # fmt: skip
        mask = problem.mesh.phase == phase
        out[mask] = expansion.eigen(t[mask], g[mask])
    return out


# -- closed forms ----------------------------------------------------------------------


def chiral_layer(law: CosseratElasticity, chiral: float, height: float, temperature: float,
                 y=None):  # fmt: skip
    """The microrotation ``Φ₂`` about the normal of a free Cosserat layer ``0 < y < h``
    heated by ``ΔT`` (see the module; the law centrosymmetric, the eigen-curvature
    ``chiral ΔT 1``): its value at the face ``y = h``, and with ``y`` its profile."""
    a2b = law.alpha + 2 * law.beta
    couple = (3 * law.alpha + 2 * law.beta) * chiral * temperature
    omega = np.sqrt(4 * law.mu_c / a2b)
    h = float(height)
    amplitude = couple / (a2b * omega)
    if y is None:
        return float(amplitude * np.tanh(omega * h / 2))
    y = np.asarray(y, dtype=float)
    return amplitude * np.sinh(omega * (y - h / 2)) / np.cosh(omega * h / 2)


def chiral_twist(law: CosseratElasticity, chiral: float, radius: float,
                 temperature: float) -> float:  # fmt: skip
    """The twist per unit length of a free Cosserat cylinder of radius ``radius`` heated by
    ``ΔT``, its eigen-curvature ``chiral ΔT 1`` (see the module; the law
    centrosymmetric)."""
    from scipy.special import ive

    from morphogen.continua.analytical import cosserat_torsion_rigidity

    a2b = law.alpha + 2 * law.beta
    psi = 2 * law.beta / a2b
    x = np.sqrt(4 * law.mu_c / a2b) * radius
    ratio = 0.5 if x < 1e-8 else ive(1, x) / (x * ive(0, x))
    couple = (3 * law.alpha + 2 * law.beta) * chiral * temperature
    omega = cosserat_torsion_rigidity(law, radius)
    return float(2 * couple * psi * ratio / (omega * law.mu * radius**2 * (1 - psi * ratio)))


def second_gradient_film(law: SecondGradientElasticity, alpha: float, height: float,
                         gradient: float, y=None):  # fmt: skip
    """A film ``0 < y < h`` between rigid walls that hold its displacement and its strain,
    its in-plane strains zero, under the temperature ``g (y - h/2)`` (second grade
    thermoelasticity, the eigenstrain ``α θ 1`` and its gradient): the strain ``ε₂₂ = (N α
    g / M) (s - (h/2) sinh(s/ℓ) / sinh(h/2ℓ))`` (``s = y - h/2``, ``N = 3λ + 2μ``, ``M = λ +
    2μ``, ``ℓ² = p / M`` with ``p`` the modulus of ``K₂₂₂``) and the double traction
    ``S₂₂₂ = p ε₂₂' - q α g`` (``q`` the double stress ``S₂₂₂`` of the unit gradient ``δ_ij
    δ_k2``). Returns the double traction at the face ``y = h`` and, with ``y``, the
    strain profile. A free film (or a free body under any linear temperature) has neither
    stress nor double stress."""
    m = law.lam + 2 * law.mu
    n = 3 * law.lam + 2 * law.mu
    unit = np.zeros((3, 3, 3))
    unit[1, 1, 1] = 1.0
    p = second_gradient_stress(unit, *law.gradient_moduli)[1, 1, 1]
    unit = np.einsum("ij,k->ijk", I3, I3[1])
    q = second_gradient_stress(unit, *law.gradient_moduli)[1, 1, 1]
    ell = np.sqrt(p / m)
    h = float(height)
    amp = n * alpha * gradient / m
    b = -amp * (h / 2) / np.sinh(h / (2 * ell))
    wall = p * (amp + b * np.cosh(h / (2 * ell)) / ell) - q * alpha * gradient
    if y is None:
        return float(wall)
    s = np.asarray(y, dtype=float) - h / 2
    return float(wall), amp * s + b * np.sinh(s / ell)


def hypertemperature_plate(law: HypertemperatureElasticity, thickness: float) -> dict:
    """The free plate of thickness ``h`` in plane strain under a linear temperature across
    it, the entropy free at its faces (zero hypertemperature flux, see the module): the
    curvature over the classical one ``ratio``, the length ``length`` (``ℓ``), ``F``,
    ``zeta``, the classical curvature per unit gradient of temperature ``classical``
    (``-(1 + ν) α``, the hot face lengthening), and ``profile(y, gradient, curvature)``: the
    micromorphic temperature ``θ_χ - θ̄`` across the plate (``y`` from its mid-plane)."""
    lam, mu = law.lam, law.mu
    m = lam + 2 * mu
    beta0 = law.thermal_stress
    cs = law.capacity / law.temperature + beta0**2 / m
    ell = float(np.sqrt(law.modulus * cs))
    h = float(thickness)
    e_plate = 4 * mu * (lam + mu) / m
    b_p = 2 * mu * beta0 / m
    zeta = b_p**2 / (e_plate * cs)
    if ell > 0:
        f = 12 * (ell / h) ** 2 - 24 * (ell / h) ** 3 * np.tanh(h / (2 * ell))
    else:
        f = 0.0
    ratio = (1 - f) / (1 + zeta * f)
    k_e = 2 * mu * beta0 / (m * cs)

    def profile(y, gradient, curvature):
        y = np.asarray(y, dtype=float)
        if ell == 0:
            return gradient * y
        b = ell * (k_e * curvature - gradient) / np.cosh(h / (2 * ell))
        return gradient * y + b * np.sinh(y / ell)

    return {"ratio": float(ratio), "length": ell, "F": float(f), "zeta": float(zeta),
            "classical": float(-b_p / e_plate), "profile": profile}  # fmt: skip


def hypertemperature_rates(law: HypertemperatureElasticity, conductivity: float,
                           wavenumber) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The damping rates of the modes of wave number ``q`` of a rigid conductor (see the
    module): that of the gradient of entropy (Forest & Amestoy 2008, eq. 26), ``(k / C)
    q² (1 + l_η² q²)``, and that of its truncation, the gradient of temperature (their eq.
    30), ``k q² / (C - C l_η² q²)``: negative (growing modes, ill-posed) beyond ``q = 1 /
    l_η``."""
    q2 = np.asarray(wavenumber, dtype=float) ** 2
    c, k, ell2 = law.capacity, conductivity, law.length**2
    entropy = k / c * q2 * (1 + ell2 * q2)
    with np.errstate(divide="ignore"):
        temperature = k * q2 / (c * (1 - ell2 * q2))
    return entropy, temperature


# -- cells -----------------------------------------------------------------------------


def _mutual(problem, solutions, eigen, matrices=None) -> np.ndarray:
    """``∫ M(U_a) · D · M*`` over the cell, per unit size, for the columns ``U_a`` of
    ``solutions`` (the stresses of each unit loading against the eigen-measures)."""
    w = problem.weights()
    d = problem._d[problem._mat] if matrices is None else matrices
    s = np.einsum("mab,mqb->mqa", d, eigen)
    out = np.empty(solutions.shape[1])
    for a in range(solutions.shape[1]):
        out[a] = np.einsum("mq,mqa,mqa->", w, problem.measures(solutions[:, a]), s)
    return out / problem.size()


@dataclass
class ThermalCell:
    """The effective thermoelastic law of a cell (:func:`effective_thermal_expansion`):
    ``Σ = C* (E - α* ΔT)``, the stiffness ``stiffness`` (Voigt, engineering shears; plane
    strain 11, 22, 12 or space), the thermal stresses ``stress`` (``β* = C* α*``, per
    kelvin) and the expansion ``expansion`` (``α*``, engineering strains: in plane strain
    the free strain of the plane, ``(1 + ν) α`` for an isotropic phase)."""

    stiffness: np.ndarray
    stress: np.ndarray
    expansion: np.ndarray


def effective_thermal_expansion(mesh, materials, expansions) -> ThermalCell:
    """The effective thermal expansion of a periodic cell of any theory, its global medium
    a Cauchy one (the scheme of
    :func:`~morphogen.continua.homogenization.effective_stiffness`), by Levin's mutual
    energy (see the module): ``expansions`` the :class:`ThermalExpansion` of the phases (or
    one for all)."""
    from morphogen.continua.homogenization import _strain_solutions

    problem, u = _strain_solutions(mesh, materials)
    stiffness = (u.T @ (problem.stiffness() @ u)) / problem.size()
    stiffness = 0.5 * (stiffness + stiffness.T)
    beta = _mutual(problem, u, thermal_eigen(problem, expansions, 1.0))
    return ThermalCell(stiffness, beta, np.linalg.solve(stiffness, beta))


@dataclass
class ThermalEffectiveLaw:
    """The effective law of a cell of a generalized theory with its thermal coupling
    (:func:`generalized_thermal_cell`): ``law`` the
    :class:`~morphogen.continua.homogenization.EffectiveLaw` (``W = ½ G · H · G``) and
    ``thermal`` the generalized thermal stresses per kelvin (``W = ½ (G - G*) · H · (G - G*)``,
    ``thermal = H G*``: the stresses conjugate to the macroscopic primary gradients at ``G =
    0`` are ``-thermal ΔT``)."""

    law: object
    thermal: np.ndarray

    def eigen(self) -> np.ndarray:
        """The effective eigen primary gradients ``G*`` per kelvin (on the range of
        ``H``)."""
        return np.linalg.pinv(self.law.primary, rcond=1e-10) @ self.thermal


def generalized_thermal_cell(mesh, materials, expansions, *,
                             method: str = "periodic") -> ThermalEffectiveLaw:  # fmt: skip
    """The effective law of a periodic cell of a generalized theory (the schemes of
    :func:`~morphogen.continua.homogenization.generalized_cell`) and its generalized
    thermal stresses (the thermal stress and, for chiral phases, the thermal couple
    stress), by Levin's mutual energy of the unit loadings with the eigen-measures of a
    uniform heating (for the gradients of the asymptotic scheme, the energy of the
    gradients alone)."""
    from morphogen.continua.homogenization import EffectiveLaw, _generalized_solutions

    problem, blocks = _generalized_solutions(mesh, materials, method)
    d = problem.dimension
    t_op = problem.theory.operator(d)
    n_p = problem.theory.n_primary(d)
    size = problem.size()
    eigen = thermal_eigen(problem, expansions, 1.0)
    primary = np.zeros((n_p, n_p))
    thermal = np.zeros(n_p)
    for part, u, k in blocks:
        primary[part, part] = (u.T @ (k @ u)) / size
        if part.start == 0:
            thermal[part] = _mutual(problem, u, eigen)
        else:  # the gradients alone: the energy of their block, its eigen primary part
            h = problem._h[problem._mat]
            star = np.einsum("pa,mqa->mqp", np.linalg.pinv(t_op), eigen)
            mask = np.zeros(n_p, dtype=bool)
            mask[part] = True
            hb = h * (mask[:, None] & mask[None, :])
            w = problem.weights()
            s = np.einsum("mab,mqb->mqa", hb, star)
            for j, a in enumerate(range(part.start, part.stop)):
                g = problem.primary(u[:, j])
                thermal[a] = np.einsum("mq,mqa,mqa->", w, g, s) / size
    law = EffectiveLaw(problem.theory.name, d, 0.5 * (primary + primary.T), method)
    return ThermalEffectiveLaw(law, thermal)


__all__ = [
    "HemitropicCosseratElasticity",
    "HypertemperatureElasticity",
    "ThermalCell",
    "ThermalEffectiveLaw",
    "ThermalExpansion",
    "chiral_layer",
    "chiral_twist",
    "effective_thermal_expansion",
    "generalized_thermal_cell",
    "hypertemperature_plate",
    "hypertemperature_rates",
    "second_gradient_film",
    "temperature_at_points",
    "thermal_eigen",
]
