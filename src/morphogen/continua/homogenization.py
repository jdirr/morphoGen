"""Homogenization towards and from generalized continua: the schemes of Forest (2006,
figure 5.1) that link a local medium (Cauchy, gradient, Cosserat, micromorphic) to a
global one, on periodic cells of :mod:`morphogen.continua.problem`.

**Generalized local media, Cauchy global medium** (:func:`effective_stiffness`). A cell of
any theory under ``u = E x + w``, ``w`` and the generalized degrees of freedom periodic
(their means free): the effective stiffness ``C`` from the energy, ``½ E : C : E = <W>``.
It depends on the ratio of the material lengths to the size of the cell, the scaling of
Forest, Pradel & Sab (2001) in which the lengths of the constituents and the cell are
commensurate; small lengths give back the classical homogenization of the Cauchy parts.

**Cauchy local medium, second gradient global medium** (:func:`strain_gradient`). The
asymptotic expansion ``u = U + N¹ : ∇U + N² ⋮ ∇∇U`` (Bakhvalov & Panasenko 1984; Boutin
1996; Smyshlyaev & Cherednichenko 2000), its correctors periodic:

* ``N¹`` (one per strain): ``div(C : (I + ∇N¹)) = 0``, ``C^h = <C : (I + ∇N¹)>``, of zero
  mean ``<N¹> = 0`` (``U`` is the mean of ``u``): a translation of ``N¹`` leaves ``C^h``
  unchanged but enters the problems of ``N²``, so the correctors are not held at a node;
* ``N²`` (one per component of the strain gradient ``K_ijk = ε_ij,k``):
  ``div(C : (∇N² + N¹ ⊗ e_r)) + σ⁽ᵏˡ⁾ · e_r - C^h · e_r = 0`` contracted with ``K_klr``, a
  periodic problem with the prestress ``C : (N¹ ⋅ K)`` and the body force ``(σ⁽ᵏˡ⁾_ir -
  C^h_irkl) K_klr`` (``σ⁽ᵏˡ⁾`` the stress of the unit strain ``kl``), which vanish in a
  homogeneous cell.

The micro strain of a macroscopic strain varying linearly over the cell, ``Ē(y) = E + K
y``, is then ``ε = Σ ε⁽ᵃ⁾ Ē_a(y) + {N¹ ⋅ K} + ε(N² K)``, and the energy of the cell, less
that of the homogenized medium under the same macroscopic field, is ``½ E : C^h : E + E ⋮
B ⋮ K + ½ K ⋮ A ⋮ K``: the coupling ``B`` (zero for a cell centred on a centre of symmetry)
and the strain gradient tensor ``A`` (zero for a homogeneous cell, unlike quadratic
boundary conditions alone, which leave ``C ⟨y y⟩`` in it: Forest & Trinh 2011; Yvonnet,
Auffray & Monchiet 2020). The origin of the moments matters only through the coupling
(none in a centrosymmetric cell), but ``A`` depends on the choice of the cell among those
that tile the same medium (Auffray, Bouchet & Bréchet 2010): a laminate gives ``A =
(M^h)² ⟨y²/M⟩ - M^h ⟨y²⟩`` along its normal (``M = λ + 2μ``), positive when the soft
layers sit at the edges of the cell, negative when they sit at its centre. The cell is
part of the definition of the moduli.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from morphogen.continua.elasticity import (
    CauchyElasticity,
    Elasticity,
    second_gradient_matrix_2d,
)
from morphogen.continua.problem import GeneralizedProblem
from morphogen.continua.theories import VOIGT

#: The Voigt pairs of plane strain (11, 22, 12) and of space (11, 22, 33, 23, 31, 12)
PAIRS = {2: ((0, 0), (1, 1), (0, 1)), 3: VOIGT}
#: The components of the strain gradient ``K_ijk = ε_ij,k`` (``ij`` a Voigt pair, ``k``
#: the direction of the gradient): in plane strain in the order of Forest (2006, table
#: 2.3), K111, K112, K221, K222, K121, K122
GRADIENTS = {
    2: ((0, 0, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1), (0, 1, 0), (0, 1, 1)),
    3: tuple((i, j, k) for i, j in VOIGT for k in range(3)),
}

#: The schemes of figure 5.1 of Forest (2006): (local, global, method) -> how morphoGen
#: computes it, or ``None`` when it does not
SCHEMES = {
    ("cauchy", "cauchy", "asymptotic"): "effective_stiffness",
    ("cosserat", "cauchy", "asymptotic"): "effective_stiffness",
    ("micromorphic", "cauchy", "asymptotic"): "effective_stiffness",
    ("gradient", "cauchy", "asymptotic"): "effective_stiffness",
    ("cauchy", "gradient", "asymptotic"): "strain_gradient",
    ("cauchy", "gradient", "polynomial"): "strain_gradient",
}


def _laws(mesh, materials) -> dict[int, Elasticity]:
    """The laws of the phases: those of :mod:`morphogen.continua.elasticity`, or the
    :class:`~morphogen.homogenization.materials.Material` of morphoGen as Cauchy laws."""
    if isinstance(materials, Elasticity):
        return {int(p): materials for p in np.unique(mesh.phase)}
    out = {}
    for phase, law in dict(materials).items():
        out[int(phase)] = (
            law if isinstance(law, Elasticity) else CauchyElasticity.from_material(law)
        )
    return out


def _unit_strain(dimension: int, a: int) -> np.ndarray:
    """The unit strain of the Voigt component ``a`` (engineering shears: ``E_ij = E_ji =
    1/2`` for a shear), d x d."""
    i, j = PAIRS[dimension][a]
    e = np.zeros((dimension, dimension))
    e[i, j] = e[j, i] = 1.0 if i == j else 0.5
    return e


def _centre(problem) -> np.ndarray:
    m = problem.mesh
    d = problem.dimension
    return 0.5 * (np.asarray(m.lower, dtype=float)[:d] + np.asarray(m.upper, dtype=float)[:d])


def _strain_solutions(mesh, materials) -> tuple[GeneralizedProblem, np.ndarray]:
    """The problem of a cell and its solutions (n_dofs x strains) under the unit
    macroscopic strains, every fluctuation periodic (:func:`effective_stiffness`)."""
    problem = GeneralizedProblem(mesh, _laws(mesh, materials))
    d = problem.dimension
    space = problem.space
    y = problem.mesh.nodes[:, :d] - _centre(problem)
    n = len(PAIRS[d])
    macros = np.column_stack([space.vector(displacement=y @ _unit_strain(d, a).T)
                              for a in range(n)])  # fmt: skip
    return problem, problem.periodic_solutions(macros)


def effective_stiffness(mesh, materials) -> np.ndarray:
    """The effective (Cauchy) stiffness of a periodic cell of any theory (see the module):
    the Voigt matrix (engineering shears) of plane strain (11, 22, 12) or of space."""
    problem, u = _strain_solutions(mesh, materials)
    return (u.T @ (problem.stiffness() @ u)) / problem.size()


@dataclass
class StrainGradientTensors:
    """The effective tensors of a cell (:func:`strain_gradient`): the stiffness ``C``
    (Voigt, engineering shears), the coupling ``B`` (strains x gradients) and the energy
    matrix ``A`` of the strain gradients (``W = ½ E·C·E + E·B·K + ½ K·A·K``, the gradient
    components of :data:`GRADIENTS`), the origin of the cell and its dimension."""

    stiffness: np.ndarray
    coupling: np.ndarray
    gradient: np.ndarray
    origin: np.ndarray
    dimension: int
    correctors: dict = field(default_factory=dict, repr=False)

    @property
    def components(self) -> tuple:
        return GRADIENTS[self.dimension]

    def table(self) -> np.ndarray:
        """The plane matrix ``[A]`` of Forest (2006, table 2.3): the double stresses
        ``(S111, S112, S221, S222, S121, S122)`` of the gradients (the shears ``K121 =
        K211``, ``K122 = K212`` count twice in the energy)."""
        if self.dimension != 2:
            raise ValueError("the matrix [A] of table 2.3 is that of the plane")
        return np.diag([1.0, 1.0, 1.0, 1.0, 0.5, 0.5]) @ self.gradient

    def isotropic_fit(self) -> tuple[np.ndarray, float]:
        """The moduli ``a1`` to ``a5`` of the isotropic strain gradient law closest to
        ``A`` (least squares on its entries), and the relative distance of ``A`` to it."""
        if self.dimension == 2:
            weight = np.diag([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
            basis = [weight @ second_gradient_matrix_2d(*np.eye(5)[k]) for k in range(5)]
        else:
            from morphogen.continua.elasticity import polarize, second_gradient_energy

            comps = GRADIENTS[3]
            basis = []
            for k in range(5):

                def energy(v, k=k):
                    full = np.zeros((*v.shape[:-1], 3, 3, 3))
                    for c, (i, j, l) in enumerate(comps):
                        full[..., i, j, l] = v[..., c]
                        full[..., j, i, l] = v[..., c]
                    return second_gradient_energy(full, *np.eye(5)[k])

                basis.append(polarize(energy, len(comps)))
        m = np.stack([b.ravel() for b in basis], axis=1)
        coef, *_ = np.linalg.lstsq(m, self.gradient.ravel(), rcond=None)
        fit = (m @ coef).reshape(self.gradient.shape)
        scale = max(float(np.linalg.norm(self.gradient)), 1e-300)
        return coef, float(np.linalg.norm(self.gradient - fit) / scale)


def strain_gradient(mesh, materials, origin=None, *, keep: bool = False) -> StrainGradientTensors:
    """Cauchy to second gradient (see the module): the stiffness, the coupling and the
    strain gradient tensor of a periodic cell of Cauchy materials (laws of
    :mod:`morphogen.continua.elasticity` or morphoGen's
    :class:`~morphogen.homogenization.materials.Material`), the moments taken about
    ``origin`` (the centre of the box by default). ``keep``: the correctors (degrees of
    freedom of ``N¹`` and ``N²``) in ``correctors``."""
    laws = _laws(mesh, materials)
    if any(law.theory.name != "cauchy" for law in laws.values()):
        raise ValueError("strain_gradient: a cell of Cauchy materials")
    problem = GeneralizedProblem(mesh, laws)
    d = problem.dimension
    space = problem.space
    o = _centre(problem) if origin is None else np.asarray(origin, dtype=float)[:d]
    pairs = PAIRS[d]
    n_e = len(pairs)
    comps = GRADIENTS[d]
    n_k = len(comps)
    size = problem.size()
    k_mat = problem.stiffness()
    # first order
    y_nodes = problem.mesh.nodes[:, :d] - o
    units = [_unit_strain(d, a) for a in range(n_e)]
    macros = np.column_stack([space.vector(displacement=y_nodes @ e.T) for e in units])
    u1 = problem.periodic_solutions(macros)
    # the correctors of zero mean: the solver holds a node, and the translation it leaves
    # would enter the problems of the second order
    n_nodes = len(problem.mesh.nodes)
    mean = np.stack([problem.mean_weights(c) for c in range(d)]) @ (u1 - macros) / size
    for c in range(d):
        translation = space.vector(displacement=np.tile(np.eye(d)[c], (n_nodes, 1)))
        u1 -= np.outer(translation, mean[c])
    stiffness = (u1.T @ (k_mat @ u1)) / size
    weights = problem.weights()
    dmat = problem._d[problem._mat]  # (m, 9, 9) on full strain components
    eps1 = [problem.measures(u1[:, a])[..., :9] for a in range(n_e)]  # (m, q, 9)
    sig1 = [np.einsum("mab,mqb->mqa", dmat, e) for e in eps1]
    ch = np.stack([np.einsum("mq,mqa->a", weights, s) / size for s in sig1], axis=-1)  # (9, n_e)
    w1 = [problem.point_values(u1[:, a] - macros[:, a])[..., :d] for a in range(n_e)]
    y = space.point_positions() - o  # (m, q, d)
    loads = []
    kv_all = []
    for i, j, k in comps:
        kk = np.zeros((3, 3, 3))
        kk[i, j, k] = kk[j, i, k] = 1.0
        kv = np.array([kk[a, b, :d] * (1.0 if a == b else 2.0) for a, b in pairs])  # (n_e, d)
        kv_all.append(kv)
        x = np.zeros((*y.shape[:2], 3, 3))
        for a in range(n_e):
            x[..., :d, :d] += w1[a][..., :, None] * kv[a][None, None, None, :]
        xs = 0.5 * (x + np.swapaxes(x, -1, -2))
        pre = np.einsum("mab,mqb->mqa", dmat, xs.reshape(*xs.shape[:2], 9)).reshape(*xs.shape)
        force = np.zeros((*y.shape[:2], d))
        for a in range(n_e):
            s = sig1[a].reshape(*y.shape[:2], 3, 3)[..., :d, :d] - ch[:, a].reshape(3, 3)[:d, :d]
            force += np.einsum("mqir,r->mqi", s, kv[a])
        primary = pre[..., :d, :d].reshape(*y.shape[:2], d * d)
        loads.append(problem.point_load(primary=primary, force=force))
    u2 = problem.periodic_solutions(np.zeros((space.n_dofs, n_k)), np.column_stack(loads))
    # the micro strains of the macroscopic strain gradients
    strains = []
    for c in range(n_k):
        kv = kv_all[c]
        ebar = np.einsum("mqr,ar->mqa", y, kv)  # Voigt components of K y at the points
        e = problem.measures(u2[:, c])[..., :9].copy()
        x = np.zeros((*y.shape[:2], 3, 3))
        for a in range(n_e):
            e += eps1[a] * ebar[..., a, None]
            x[..., :d, :d] += w1[a][..., :, None] * kv[a][None, None, None, :]
        e += (0.5 * (x + np.swapaxes(x, -1, -2))).reshape(*y.shape[:2], 9)
        strains.append(e)
    # the homogenized medium under the same macroscopic fields: moments of y over the box
    lo = np.asarray(problem.mesh.lower, dtype=float)[:d] - o
    hi = np.asarray(problem.mesh.upper, dtype=float)[:d] - o
    m1 = 0.5 * (hi**2 - lo**2) / (hi - lo)  # <y>
    m2 = np.outer(m1, m1)
    m2[np.diag_indices(d)] = (hi**3 - lo**3) / (3 * (hi - lo))  # <y y>

    def macro_energy(kv1, kv2):
        """``∫ (K1 y) : C^h : (K2 y)`` per unit volume: the Voigt fields ``kv y``."""
        return float(np.einsum("ar,bs,rs,ab->", kv1, kv2, m2, stiffness))

    gradient = np.zeros((n_k, n_k))
    for c1 in range(n_k):
        for c2 in range(c1, n_k):
            micro = np.einsum("mq,mqa,mab,mqb->", weights, strains[c1], dmat, strains[c2]) / size
            gradient[c1, c2] = gradient[c2, c1] = micro - macro_energy(kv_all[c1], kv_all[c2])
    coupling = np.zeros((n_e, n_k))
    for a in range(n_e):
        for c in range(n_k):
            micro = np.einsum("mq,mqa,mab,mqb->", weights, eps1[a], dmat, strains[c]) / size
            coupling[a, c] = micro - float(np.einsum("b,br,r->", stiffness[a], kv_all[c], m1))
    out = StrainGradientTensors(stiffness, coupling, gradient, o, d)
    if keep:
        out.correctors = {"first": u1 - macros, "second": u2}
    return out


@dataclass
class EffectiveLaw:
    """The effective law of a cell of a theory with generalized degrees of freedom
    (:func:`generalized_cell`): its energy ``½ G · H · G`` of the macroscopic primary
    gradients ``G = (∇U, φ̄, ∇φ̄)`` (:mod:`morphogen.continua.theories`), in the dimension
    of the cell."""

    theory_name: str
    dimension: int
    primary: np.ndarray
    method: str

    @property
    def theory(self):
        from morphogen.continua.theories import theory

        return theory(self.theory_name)

    def law(self):
        """The law on the measures of the theory (:class:`GeneralElasticity`) whose energy
        is ``H`` on the measures that the primary gradients of the dimension of the cell
        produce (for a plane cell: a law of plane strain)."""
        from morphogen.continua.elasticity import GeneralElasticity

        t = self.theory.operator(self.dimension)
        pinv = np.linalg.pinv(t, rcond=1e-12)
        d = pinv.T @ self.primary @ pinv
        return GeneralElasticity(self.theory_name, 0.5 * (d + d.T))

    def cosserat_moduli(self) -> dict:
        """For a plane Cosserat cell: ``D_1111``, ``D_1122``, ``D_2222``, ``D_1212``,
        ``D_1221``, ``D_2121`` (the force stresses of the deformation ``e = ∇U`` with no
        microrotation at the origin), ``C_3131``, ``C_3232`` (the couple stresses of the
        curvature) and the length ``l = (C_3131 / (2 μ))^½``, ``μ = (D_1212 + D_1221) / 2``
        (Forest, Dendievel & Canova 1999, their eq. 28)."""
        if self.theory_name != "cosserat" or self.dimension != 2:
            raise ValueError("cosserat_moduli: a plane Cosserat cell")
        h = self.primary  # u1,1 u1,2 u2,1 u2,2 Phi3 Phi3,1 Phi3,2
        mu = 0.5 * (h[1, 1] + h[1, 2])
        return {"D1111": h[0, 0], "D1122": h[0, 3], "D2222": h[3, 3], "D1212": h[1, 1],
                "D1221": h[1, 2], "D2121": h[2, 2], "C3131": h[5, 5], "C3232": h[6, 6],
                "length": float(np.sqrt(h[5, 5] / (2 * mu)))}  # fmt: skip


def _gradient_block(law, dimension: int) -> np.ndarray:
    """The part of the primary matrix of a law that acts on the gradients of the
    generalized degrees of freedom only."""
    h = law.primary_matrix(dimension)
    t = law.theory
    start = dimension * dimension + t.n_g(dimension)
    out = np.zeros_like(h)
    out[start:, start:] = h[start:, start:]
    return out


def generalized_cell(mesh, materials, *, method: str = "periodic") -> EffectiveLaw:
    """The effective law of a periodic cell of a theory with generalized degrees of freedom
    (Cosserat, microstretch, microstrain, micromorphic), in the same theory.

    ``method="periodic"`` (Forest, Dendievel & Canova 1999, for material lengths of the
    order of the cell): ``u = ∇U · x + v``, ``φ = φ̄ + ∇φ̄ · x + ψ``, the fluctuations
    ``v`` and ``ψ`` periodic, ``v`` held at one node and ``ψ`` of zero mean (so that
    ``φ̄`` is the mean of ``φ``: holding ``ψ`` at one node, as the article does, leaves the
    relative rotation free in the limit of fine meshes, a point constraint on a field of the
    plane), the origin at the centre of the box; the energy of the cell is
    ``½ G · H · G`` of the macroscopic primary gradients, which contains the averaging rules
    of the force and couple stresses (``M = <μ + (ε σ) ⊗ x>`` for Cosserat cells) and their
    couplings (none in a centrosymmetric cell).

    ``method="asymptotic"`` (Forest 2002, for material lengths of the order of the structure,
    his scheme HS2 of micromorphic constituents, here for all the theories): two decoupled
    cell problems, the displacement fluctuation under ``∇U`` and ``φ̄`` with the
    generalized degrees of freedom uniform, then the fluctuation of the generalized degrees
    of freedom under ``∇φ̄`` with the energy of their gradients alone; the effective law has
    no coupling between the gradients and the other measures."""
    problem, blocks = _generalized_solutions(mesh, materials, method)
    n_p = problem.theory.n_primary(problem.dimension)
    primary = np.zeros((n_p, n_p))
    size = problem.size()
    for part, u, k in blocks:
        primary[part, part] = (u.T @ (k @ u)) / size
    return EffectiveLaw(problem.theory.name, problem.dimension, 0.5 * (primary + primary.T),
                        method)  # fmt: skip


def _generalized_solutions(mesh, materials, method: str):
    """The problem of a cell of a generalized theory and the blocks ``(part, U, K)`` of
    :func:`generalized_cell`: the macroscopic primary gradients ``part`` (a slice), their
    unit solutions ``U`` (n_dofs x the size of ``part``) and the matrix ``K`` of the energy
    that they minimize (the whole stiffness, or that of the gradients alone)."""
    laws = _laws(mesh, materials)
    problem = GeneralizedProblem(mesh, laws)
    theory_ = problem.theory
    d = problem.dimension
    space = problem.space
    g = space.n_g
    if not g:
        raise ValueError("generalized_cell: a theory with generalized degrees of freedom")
    y = problem.mesh.nodes[:, :d] - _centre(problem)
    n_p = theory_.n_primary(d)

    def macro(column):
        grad_u = column[: d * d].reshape(d, d)
        phi = column[d * d : d * d + g]
        grad_phi = column[d * d + g :].reshape(g, d)
        return space.vector(displacement=y @ grad_u.T, generalized=phi[None, :] + y @ grad_phi.T)

    basis = np.eye(n_p)
    translation = np.zeros(space.n_dofs, dtype=bool)
    translation[space.dofs([0], np.arange(d)).ravel()] = True
    means = tuple(range(d, d + g))
    if method == "periodic":
        macros = np.column_stack([macro(c) for c in basis])
        u = problem.periodic_solutions(macros, held=translation, means=means)
        return problem, [(slice(0, n_p), u, problem.stiffness())]
    if method == "asymptotic":
        generalized = np.zeros(space.n_dofs, dtype=bool)
        corners = space.corners
        generalized[space.dofs(corners, d + np.arange(g)).ravel()] = True
        head = d * d + g
        macros = np.column_stack([macro(c) for c in basis[:head]])
        u1 = problem.periodic_solutions(macros, held=generalized | translation)
        phases = sorted(laws)
        k_grad = problem.assemble_with([_gradient_block(laws[p], d) for p in phases])
        macros = np.column_stack([macro(c) for c in basis[head:]])
        displacement = np.zeros(space.n_dofs, dtype=bool)
        displacement[space.offset[:-1, None] + np.arange(d)] = True
        u2 = problem.periodic_solutions(macros, held=displacement, stiffness=k_grad, means=means)
        return problem, [(slice(0, head), u1, problem.stiffness()),
                         (slice(head, n_p), u2, k_grad)]  # fmt: skip
    raise ValueError("method: 'periodic' or 'asymptotic'")


SCHEMES.update(
    {
        ("cosserat", "cosserat", "polynomial"): "generalized_cell(method='periodic')",
        ("micromorphic", "micromorphic", "polynomial"): "generalized_cell(method='periodic')",
        ("cosserat", "cosserat", "asymptotic"): "generalized_cell(method='asymptotic')",
        ("micromorphic", "micromorphic", "asymptotic"): "generalized_cell(method='asymptotic')",
    }
)


__all__ = ["GRADIENTS", "PAIRS", "SCHEMES", "EffectiveLaw", "StrainGradientTensors",
           "effective_stiffness", "generalized_cell", "strain_gradient"]  # fmt: skip
