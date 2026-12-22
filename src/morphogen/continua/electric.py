"""Electromechanics of generalized continua: piezoelectric and flexoelectric media, their
closed forms and the apparent piezoelectricity of their periodic cells (theory.md
§190).

**Law** (the electric enthalpy of the direct flexoelectric coupling; Tagantsev 1986;
Maranganti, Sharma & Sharma 2006; Abdollahi et al. 2014). With the potential gradient
``g = ∇V = -E`` as a measure (:func:`~morphogen.continua.theories.electric_theory`), the enthalpy
density of the ``flexoelectric`` theory is::

    H(ε, K, g) = W(ε, K) - ½ g · κ · g + g · (e : ε) + g_l f_lijk K_ijk

``W`` the energy of the strain gradient elasticity of Mindlin (``K_ijk = ε_ij,k``, the
moduli ``a1`` to ``a5``), ``κ`` the permittivity, ``e`` the piezoelectric tensor (stress-
charge form, zero in a centrosymmetric solid) and ``f`` the flexoelectric tensor. Its
derivatives: the stress ``σ = C : ε + eᵀ · g``, the double stress ``S = A ⋮ K + fᵀ · g``
and the electric displacement ``D = ∂H/∂g = κ E + e : ε + f ⋮ K``: the polarization of a
strain gradient (the direct effect), and the stress ``div(f · E)`` of a non-uniform field
(the converse effect, from the same term). The balance of momentum and Gauss's law ``div D
= 0`` are the stationarity of ``∫ H``: a saddle point (minimum in the displacement,
maximum in the potential), which the elements solve as it is (sparse LU). In the
polarization form of Maranganti, Sharma & Sharma (``½ P · a · P + P · f_P ⋮ K`` in the
internal energy), eliminating ``P`` gives this form with ``κ = ε₀ + a⁻¹``, ``f = -a⁻¹
f_P`` and the strain gradient energy lowered by ``½ (f_P ⋮ K) · a⁻¹ · (f_P ⋮ K)``.

The flexoelectric tensor of a cubic crystal in its axes has three constants (the notation
of Zubko, Catalan & Tagantsev 2013, ``P_i = μ_klij ε_kl,j``): longitudinal ``f11 =
f_1111``, transverse ``f12 = f_2211`` (the polarization along a gradient of a strain normal
to it) and shear ``f44``; an isotropic solid has ``f11 = f12 + 2 f44``
(:func:`flexoelectric_tensor`).

**The bent plate** (:func:`flexoelectric_plate`; plane strain, thickness ``h`` along ``y``,
the strain ``ε₁₁ = e₀ - κ y`` of the curvature ``κ``). The transverse strain ``w = ε₂₂``
obeys ``w - ℓₑ² w'' = -ν' ε₁₁`` (``ν' = λ / (λ + 2μ)``, ``ℓₑ² = (g₂₂ + f_L² / κ) / (λ +
2μ)``: the flexoelectric coupling stiffens the strain gradient), with the double tractions
free at the faces; ``g₁₁, g₁₂, g₂₂`` are the moduli of ``K₁₁₂`` and ``K₂₂₂`` and ``f_T =
f12``, ``f_L = f11`` the flexoelectric constants. With ``μ_eff = f_T - ν' f_L``, ``t =
tanh(h / (2ℓₑ))``, ``τ = 2t / ((λ + 2μ) ℓₑ)``, ``Λ = 1 - τ f_L² / (κ h)``, ``δ = g₁₂ - ν'
g₂₂``:

* electrodes short-circuited: the charge ``D₂ = -μ_app κ``, ``μ_app = μ_eff - τ δ f_L /
  (h Λ)`` (``μ_eff`` for the simplified strain gradient of one length, ``δ = 0``);
* open circuit: the voltage ``V(h/2) - V(-h/2) = -Λ μ_app κ h / κ``, which ``Λ`` lowers in
  thin plates;
* converse: a free plate under the voltage ``ΔV`` bends with ``κ = μ_app ΔV / B``, ``B =
  E' h³ / 12 + g_b h - τ δ² / Λ`` its bending stiffness (``E' = 4μ (λ + μ) / (λ + 2μ)``,
  ``g_b = g₁₁ - 2ν' g₁₂ + ν'² g₂₂``).

The apparent piezoelectric coefficient of the bending, the charge over the strain of the
faces ``κ h / 2``, is ``2 μ_app / h``: it vanishes as the plate thickens (Majdoub, Sharma &
Cagin 2008).

**Cells** (:func:`electromechanical_cell`). A periodic cell under a macroscopic strain ``E``
and potential gradient ``G`` (``u = E y + w``, ``V = G · y + φ``, ``w``, ``φ`` and the
relaxed strain periodic): the effective enthalpy ``½ E C* E + G e* E - ½ G κ* G`` from the
energies of the unit loadings. A cell of a non-piezoelectric flexoelectric solid whose
geometry has no centre of symmetry (triangular holes or inclusions) is piezoelectric:
the strain gradients that a uniform strain makes about its heterogeneities polarize it
(Sharma, Maranganti & Sharma 2007; Mocci et al. 2021). The apparent ``e*`` scales as the
flexoelectric constants over the size of the cell: it vanishes as the cell grows.
:func:`flexoelectric_laminate` gives it exactly for laminates of several layers along their
normal, whose stacking breaks the symmetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from morphogen._utils import as_tensor
from morphogen.continua.elasticity import (
    Elasticity,
    SecondGradientElasticity,
    _sym,
    second_gradient_matrix_2d,
)
from morphogen.continua.theories import VOIGT


def flexoelectric_tensor(f11: float, f12: float, f44: float) -> np.ndarray:
    """The flexoelectric tensor ``f_lijk`` (3, 3, 3, 3; ``P_l = f_lijk ε_ij,k``, symmetric in
    ``ij``) of a cubic solid in its axes: ``f_llll = f11``, ``f_liil = f12`` (``i ≠ l``),
    ``f_liil`` and ``f_lili`` (the shears) ``f44``; isotropic when ``f11 = f12 + 2 f44``."""
    f = np.zeros((3, 3, 3, 3))
    for i in range(3):
        f[i, i, i, i] = f11
        for j in range(3):
            if j != i:
                f[i, j, j, i] = f12  # P_i from the gradient along i of the strain jj
                f[i, i, j, j] = f44  # P_i from the gradient along j of the shear ij
                f[i, j, i, j] = f44
    return f


def _voigt_piezo(e) -> np.ndarray:
    """The piezoelectric tensor ``e_lij`` (3, 3, 3) of its 3 x 6 Voigt matrix (stress-charge
    form, engineering shears: ``D_l = e_lJ γ_J``, ``σ_J = e_lJ E_l``: ``e_l12 = e_l21 =
    e_l6``)."""
    e = np.asarray(e, dtype=float).reshape(3, 6)
    out = np.zeros((3, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        out[:, i, j] = out[:, j, i] = e[:, a]
    return out


def _permittivity(kappa) -> np.ndarray:
    return as_tensor(kappa, "permittivity", sign="non-negative")


@dataclass(frozen=True, eq=False)
class FlexoelectricElasticity(Elasticity):
    """A flexoelectric solid (theory ``flexoelectric``; see the module): Mindlin's isotropic
    strain gradient elasticity (``lam``, ``mu``, ``a1`` to ``a5``, ``penalty`` as in
    :class:`~morphogen.continua.elasticity.SecondGradientElasticity`), the permittivity
    ``permittivity`` (a number, three principal values or a symmetric 3 x 3 tensor), the
    flexoelectric tensor ``flexo`` (``f_lijk``, 3 x 3 x 3 x 3; :func:`flexoelectric_tensor`)
    and the piezoelectric matrix ``piezo`` (3 x 6, stress-charge form; none by default)."""

    lam: float
    mu: float
    permittivity: object
    flexo: np.ndarray | None = None
    a1: float = 0.0
    a2: float = 0.0
    a3: float = 0.0
    a4: float = 0.0
    a5: float = 0.0
    penalty: float = 0.0
    piezo: np.ndarray | None = None
    theory_name = "flexoelectric"

    @classmethod
    def isotropic(cls, lam: float, mu: float, permittivity: float, transverse: float,
                  shear: float, length: float = 0.0,
                  **options) -> FlexoelectricElasticity:  # fmt: skip
        """An isotropic flexoelectric solid: the transverse and shear constants (the
        longitudinal one ``transverse + 2 shear``) and the strain gradient elasticity of one
        length (``a2 = λ ℓ² / 2``, ``a4 = μ ℓ²``)."""
        f = flexoelectric_tensor(transverse + 2 * shear, transverse, shear)
        return cls(lam, mu, permittivity, f, a2=0.5 * lam * length**2, a4=mu * length**2,
                   **options)  # fmt: skip

    @property
    def mechanical(self) -> SecondGradientElasticity:
        """The strain gradient elasticity of the solid."""
        return SecondGradientElasticity(self.lam, self.mu, self.a1, self.a2, self.a3, self.a4,
                                        self.a5, self.penalty)  # fmt: skip

    @property
    def flexo_tensor(self) -> np.ndarray:
        f = np.zeros((3, 3, 3, 3)) if self.flexo is None else np.asarray(self.flexo, float)
        return 0.5 * (f + np.swapaxes(f, 1, 2))

    @property
    def piezo_tensor(self) -> np.ndarray:
        return np.zeros((3, 3, 3)) if self.piezo is None else _voigt_piezo(self.piezo)

    def relaxed_strains(self, dimension: int = 3) -> int:
        return 0 if self.penalty else self.mechanical.theory.n_g(dimension)

    def _energy(self, blocks):
        w = self.mechanical._energy(blocks)
        g = blocks["potential gradient"]
        k = blocks["strain gradient"]
        eps = _sym(blocks["strain"])
        kappa = _permittivity(self.permittivity)
        return (w - 0.5 * np.einsum("...i,ij,...j->...", g, kappa, g)
                + np.einsum("...l,lijk,...ijk->...", g, self.flexo_tensor, k)
                + np.einsum("...l,lij,...ij->...", g, self.piezo_tensor, eps))  # fmt: skip


@dataclass(frozen=True, eq=False)
class PiezoelectricElasticity(Elasticity):
    """A piezoelectric solid (theory ``piezoelectric``): the enthalpy ``½ ε : C : ε - ½ g ·
    κ · g + g · (e : ε)`` of the stiffness ``stiffness`` (6 x 6 Voigt, engineering
    shears), the piezoelectric matrix ``piezo`` (3 x 6, stress-charge form) and the
    permittivity (a number, three principal values or a symmetric 3 x 3 tensor)."""

    stiffness: np.ndarray
    piezo: np.ndarray
    permittivity: object
    theory_name = "piezoelectric"

    def _energy(self, blocks):
        from morphogen.homogenization.materials import voigt_to_tensor4

        c = voigt_to_tensor4(np.asarray(self.stiffness, dtype=float))
        eps = _sym(blocks["strain"])
        g = blocks["potential gradient"]
        kappa = _permittivity(self.permittivity)
        return (0.5 * np.einsum("...ij,ijkl,...kl->...", eps, c, eps)
                - 0.5 * np.einsum("...i,ij,...j->...", g, kappa, g)
                + np.einsum("...l,lij,...ij->...", g, _voigt_piezo(self.piezo), eps))  # fmt: skip


# -- the bent plate --------------------------------------------------------------------


def _plate_constants(law: FlexoelectricElasticity) -> dict:
    """The constants of the plane bending of a flexoelectric plate (see the module)."""
    lam, mu = law.lam, law.mu
    m = lam + 2 * mu
    a = second_gradient_matrix_2d(law.a1, law.a2, law.a3, law.a4, law.a5)
    g11, g12, g22 = a[1, 1], a[1, 3], a[3, 3]  # the moduli of K112 and K222
    f = law.flexo_tensor
    f_t, f_l = f[1, 0, 0, 1], f[1, 1, 1, 1]  # P2 of K112 and of K222
    kappa = _permittivity(law.permittivity)[1, 1]
    nu = lam / m
    return {"M": m, "E'": 4 * mu * (lam + mu) / m, "nu'": nu, "g11": g11, "g12": g12,
            "g22": g22, "f_T": f_t, "f_L": f_l, "kappa": kappa,
            "length": float(np.sqrt((g22 + f_l**2 / kappa) / m))}  # fmt: skip


def flexoelectric_plate(law: FlexoelectricElasticity, thickness: float) -> dict:
    """The bending of a flexoelectric plate of thickness ``thickness`` in plane strain, in
    closed form (see the module): ``coefficient`` (``μ_app``: the charge per unit
    curvature of the short-circuited plate is ``-μ_app``), ``voltage`` (the open-circuit
    voltage per unit curvature), ``stiffness`` (the bending stiffness ``B`` of the
    short-circuited plate, per unit width), ``curvature`` (the curvature of the free plate
    per unit voltage), ``apparent_piezoelectric`` (``2 μ_app / h``), ``length`` (``ℓₑ``) and
    ``effective`` (``μ_eff = f_T - ν' f_L``)."""
    c = _plate_constants(law)
    h = float(thickness)
    m, ell, nu = c["M"], c["length"], c["nu'"]
    t = np.tanh(h / (2 * ell)) if ell > 0 else 1.0
    tau = 2 * t / (m * ell) if ell > 0 else 0.0
    lam_factor = 1.0 - tau * c["f_L"] ** 2 / (c["kappa"] * h)
    delta = c["g12"] - nu * c["g22"]
    mu_eff = c["f_T"] - nu * c["f_L"]
    mu_app = mu_eff - tau * delta * c["f_L"] / (h * lam_factor)
    g_b = c["g11"] - 2 * nu * c["g12"] + nu**2 * c["g22"]
    stiffness = c["E'"] * h**3 / 12 + g_b * h - tau * delta**2 / lam_factor
    return {"coefficient": float(mu_app), "voltage": float(-lam_factor * mu_app * h / c["kappa"]),
            "stiffness": float(stiffness), "curvature": float(mu_app / stiffness),
            "apparent_piezoelectric": float(2 * mu_app / h), "length": ell,
            "effective": float(mu_eff)}  # fmt: skip


# -- laminates -------------------------------------------------------------------------


def flexoelectric_laminate(laws, thicknesses) -> dict:
    """The exact effective coefficients of a periodic laminate of flexoelectric layers
    (normal ``y``; ``laws`` the :class:`FlexoelectricElasticity` of the layers in their order,
    ``thicknesses`` theirs), loaded along its normal: ``stiffness`` ``C*₂₂₂₂``,
    ``piezoelectric`` ``e*₂₂₂`` (the electric displacement of a unit normal strain at zero
    potential gradient) and ``permittivity`` ``κ*₂₂``, the in-plane strains zero.

    In each layer the normal strain is ``w = Σ / M + P e^(-s/ℓₑ) + Q e^(-(t-s)/ℓₑ)`` (the force
    ``Σ = σ₂₂ - S₂₂₂'`` and ``D₂`` uniform; ``s`` from the bottom of the layer, ``t`` its
    thickness), the strain and the double traction ``S₂₂₂ = M ℓₑ² w' - f_L D / κ``
    continuous across the interfaces, the mean strain and the mean field prescribed: a
    linear system of ``2 n + 2`` unknowns. Two layers make no piezoelectricity (the cell is
    centrosymmetric); three layers of different flexoelectric constants do."""
    laws = list(laws)
    t = np.asarray(thicknesses, dtype=float)
    n = len(laws)
    cs = [_plate_constants(law) for law in laws]
    period = float(t.sum())
    decay = [np.exp(-ti / c["length"]) for ti, c in zip(t, cs, strict=True)]

    def solve(strain, gradient):
        # unknowns: P_i, Q_i (2n), Sigma, D
        size = 2 * n + 2
        a = np.zeros((size, size))
        b = np.zeros(size)
        row = 0
        for i in range(n):
            j = (i + 1) % n
            ci, cj = cs[i], cs[j]
            ei, ej = decay[i], decay[j]
            # w continuous: w_i(t_i) = w_j(0)
            a[row, 2 * i] += ei
            a[row, 2 * i + 1] += 1.0
            a[row, 2 * n] += 1.0 / ci["M"]
            a[row, 2 * j] -= 1.0
            a[row, 2 * j + 1] -= ej
            a[row, 2 * n] -= 1.0 / cj["M"]
            row += 1
            # S222 continuous: M l w'-part (M l² w') - f_L D / kappa
            ki, kj = ci["M"] * ci["length"], cj["M"] * cj["length"]
            a[row, 2 * i] += -ki * ei
            a[row, 2 * i + 1] += ki
            a[row, 2 * n + 1] += -ci["f_L"] / ci["kappa"]
            a[row, 2 * j] -= -kj
            a[row, 2 * j + 1] -= kj * ej
            a[row, 2 * n + 1] -= -cj["f_L"] / cj["kappa"]
            row += 1
        # the mean strain: the sum of the integrals of w
        for i in range(n):
            li = cs[i]["length"]
            a[row, 2 * i] = li * (1.0 - decay[i])
            a[row, 2 * i + 1] = li * (1.0 - decay[i])
            a[row, 2 * n] += t[i] / cs[i]["M"]
        b[row] = strain * period
        row += 1
        # the mean field: the integral of E = (D - f_L w') / kappa is -gradient * period
        for i in range(n):
            ci = cs[i]
            jump = 1.0 - decay[i]  # w(t) - w(0) = (Q - P)(1 - e^(-t/l))
            a[row, 2 * i] = ci["f_L"] / ci["kappa"] * jump
            a[row, 2 * i + 1] = -ci["f_L"] / ci["kappa"] * jump
            a[row, 2 * n + 1] += t[i] / ci["kappa"]
        b[row] = -gradient * period
        sol = np.linalg.solve(a, b)
        return sol[2 * n], sol[2 * n + 1]

    s1, d1 = solve(1.0, 0.0)
    s2, d2 = solve(0.0, 1.0)
    return {"stiffness": float(s1), "piezoelectric": float(d1), "permittivity": float(-d2),
            "coupling": float(s2)}  # fmt: skip


# -- cells -----------------------------------------------------------------------------


@dataclass
class ElectromechanicalLaw:
    """The effective law of a cell (:func:`electromechanical_cell`): the stiffness ``C*``
    (Voigt, engineering shears; plane strain 11, 22, 12 or space), the piezoelectric matrix
    ``e*`` (d x strains, stress-charge form: ``D = e* E + κ* Ē``) and the permittivity
    ``κ*``, in the dimension of the cell; ``enthalpy`` the whole matrix of the strains and
    the potential gradients."""

    stiffness: np.ndarray
    piezoelectric: np.ndarray
    permittivity: np.ndarray
    dimension: int
    enthalpy: np.ndarray = field(repr=False)


def electromechanical_cell(mesh, materials) -> ElectromechanicalLaw:
    """The effective electromechanical law of a periodic cell of flexoelectric or
    piezoelectric phases (see the module): unit macroscopic strains and potential
    gradients, the fluctuations of the displacement, of the potential (held at one node)
    and of the relaxed strain periodic."""
    from morphogen.continua.homogenization import PAIRS, _centre, _laws, _unit_strain
    from morphogen.continua.problem import GeneralizedProblem

    laws = _laws(mesh, materials)
    if any("electric" not in law.theory.name for law in laws.values()):
        raise ValueError("electromechanical_cell: phases of an electric theory")
    problem = GeneralizedProblem(mesh, laws)
    d = problem.dimension
    space = problem.space
    g = space.n_g
    y = problem.mesh.nodes[:, :d] - _centre(problem)
    n_e = len(PAIRS[d])
    columns = []
    for a in range(n_e):
        columns.append(space.vector(displacement=y @ _unit_strain(d, a).T))
    for r in range(d):
        phi = np.zeros((problem.mesh.n_nodes, g))
        phi[:, g - 1] = y[:, r]
        columns.append(space.vector(generalized=phi))
    macros = np.column_stack(columns)
    held = np.zeros(space.n_dofs, dtype=bool)
    first = int(space.corners[0])
    held[space.dofs([first], np.arange(d)).ravel()] = True
    held[space.dofs([first], [d + g - 1]).ravel()] = True
    u = problem.periodic_solutions(macros, held=held)
    h = (u.T @ (problem.stiffness() @ u)) / problem.size()
    h = 0.5 * (h + h.T)
    return ElectromechanicalLaw(h[:n_e, :n_e], h[n_e:, :n_e], -h[n_e:, n_e:], d, h)


__all__ = [
    "ElectromechanicalLaw",
    "FlexoelectricElasticity",
    "PiezoelectricElasticity",
    "electromechanical_cell",
    "flexoelectric_laminate",
    "flexoelectric_plate",
    "flexoelectric_tensor",
]
