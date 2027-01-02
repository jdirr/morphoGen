"""The analysis of a lattice structure as a frame of beams: each strut a straight beam of
circular section (Timoshenko by default) with its stiffened joints, the frame of the whole
structure under its boundary conditions and loads, its displacements, reactions, forces and
stresses, the sensitivities of its compliance to the radii, and the effective stiffness of a
periodic cell.

**A strut.** A strut of length ``L`` and radius ``r`` is the chain of up to three beams of
its joints (:mod:`morphogen.lattices.joints`): its ends ``[0, a₁]`` and ``[L - a₂, L]``
(penalized: of radius ``f r``; rigid; or none) and its middle. Its stiffness is that of the
chain, exact for beams loaded at their ends: the flexibility of the strut clamped at its
first node and loaded at its second by the forces and moments ``P`` (local axes, ``x``
along the strut) is the integral of its complementary energy,

    F = ∫₀ᴸ Bᵀ(x) D⁻¹(x) B(x) dx,    D = diag(EA, κGA, κGA, GJ, EI, EI),

``B(x) P`` the axial and shear forces, torque and bending moments of the section at ``x``
(``M_y = P_θy - (L - x) P_z``, ``M_z = P_θz + (L - x) P_y``), ``D`` constant on each beam
(no compliance on a rigid end; ``κGA`` infinite for Euler–Bernoulli beams); its stiffness
``Hᵀ F⁻¹ H``, ``H`` the motion of the second node relative to the rigid motion of the first.
For a uniform strut it is the exact two-node Timoshenko beam (``Φ = 12 EI / κGA L²``) of
:func:`morphogen.homogenization.frames.space_beam_matrices`, and the end loads ``P`` give
the forces and moments of every section. The shear coefficient is Cowper's, ``κ = 6(1 +
ν)/(7 + 6ν)``, by default.

**Sensitivities.** The compliance ``J = fᵀu - ūᵀr̄`` (the work of the forces ``f`` minus
that of the reactions ``r̄`` of the prescribed displacements ``ū``: ``fᵀu`` under forces)
is self-adjoint: ``dJ/dρ = -uᵀ (∂K/∂ρ) u = Σ_struts Pᵀ (∂F/∂ρ) P``. For any other linear
function of the displacements the adjoint state ``λ`` gives ``dJ/dρ = -λᵀ (∂K/∂ρ) u``. The
flexibility depends on the radius of the strut (``∂D⁻¹/∂r = -p D⁻¹ / r``, ``p = 2`` for
``EA`` and ``κGA``, 4 for ``GJ`` and ``EI``) and on the lengths of its ends (the integrands
of the two beams on either side of each boundary), themselves set by the radii of the
struts beside it (:func:`~morphogen.lattices.joints.length_derivatives`).

**Periodic cells.** The effective stiffness of a periodic cell (:func:`effective_stiffness`)
is that of the frame whose nodes move by ``E x + w`` and turn by ``θ``, ``w`` and ``θ``
periodic: the nodes of the faces of the cell identified with their images, each strut once
(the struts of the faces of a cell are those of its neighbours), the macroscopic strains of
morphoGen's Voigt order ``11, 22, 33, 23, 31, 12`` with engineering shears, ``C_IJ = (1/V)
Σ u_Iᵀ K_e u_J``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from morphogen._sparse import spd_lu
from morphogen.lattices.conditions import loads_of
from morphogen.lattices.joints import (
    END_FRACTION,
    JOINTS,
    PENALTY_FACTOR,
    Joints,
    end_factor,
    joint_lengths,
    length_derivatives,
)

#: The powers of the radius in the stiffness of a circular section (EA, κGA, κGA, GJ, EI, EI)
POWERS = np.array([2.0, 2.0, 2.0, 4.0, 4.0, 4.0])
#: The shear models of the beams: Timoshenko with Cowper's coefficient, or Euler–Bernoulli
SHEARS = ("cowper", "none")
#: The default material of the struts (dimensionless)
DEFAULT_MATERIAL = {"young": 1.0, "poisson": 0.3, "density": 1.0}
#: The solvers of the linear systems
SOLVERS = ("direct", "cg")
#: Morphogen's Voigt pairs of the strains (engineering shears)
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


# -- materials -------------------------------------------------------------------------------


def material_values(spec=None, units=None) -> tuple[float, float, float]:
    """``(young, poisson, density)`` of a material: None (``young`` 1, ``poisson`` 0.3,
    ``density`` 1), the name of a material of the library (in ``units``), a mapping of
    ``young``, ``poisson`` and ``density`` (or of ``library`` and changes), or a
    :class:`~morphogen.homogenization.Material`."""
    if spec is None:
        spec = DEFAULT_MATERIAL
    if isinstance(spec, str) or (isinstance(spec, dict) and "library" in spec):
        from morphogen.library import from_reference

        spec = from_reference(spec, units)
    if isinstance(spec, dict):
        unknown = sorted(set(spec) - {"young", "poisson", "density", "name"})
        if unknown:
            raise ValueError(f"material: unknown keys {unknown} (young, poisson, density)")
        young = spec.get("young")
        poisson = spec.get("poisson", 0.3)
        density = spec.get("density", 1.0)
    else:
        young = getattr(spec, "young", None)
        poisson = getattr(spec, "poisson", None)
        density = getattr(spec, "density", None)
    if young is None or poisson is None:
        raise ValueError("material: an isotropic material (young and poisson)")
    young, poisson = float(young), float(poisson)
    density = 1.0 if density is None else float(density)
    if not young > 0 or not -1.0 < poisson < 0.5 or not density >= 0:
        raise ValueError("material: young > 0, poisson in (-1, 0.5), density >= 0")
    return young, poisson, density


def strut_materials(indices, materials=(), material=None, units=None):
    """The Young's modulus, Poisson's ratio and density of each strut of material
    ``indices``: ``material`` (one material for all, or a list of them by index) if given,
    else the ``materials`` of the structure, else :data:`DEFAULT_MATERIAL`."""
    indices = np.asarray(indices, dtype=np.int64)
    if material is not None:
        table = material if isinstance(material, (list, tuple)) else [material]
    elif materials:
        table = list(materials)
    else:
        table = [None]
    if len(table) == 1:
        values = np.array([material_values(table[0], units)])
        rows = np.zeros(len(indices), dtype=np.int64)
    else:
        values = np.array([material_values(t, units) for t in table])
        if len(indices) and (indices.min() < 0 or indices.max() >= len(table)):
            raise ValueError(f"material: the struts use indices beyond the {len(table)} given")
        rows = indices
    return values[rows, 0], values[rows, 1], values[rows, 2]


def shear_coefficients(shear, poisson) -> np.ndarray | None:
    """The shear coefficient ``κ`` of each strut: Cowper's (``"cowper"``), a value, or
    None (``"none"``: Euler–Bernoulli beams)."""
    if shear is None or (isinstance(shear, str) and shear == "none"):
        return None
    nu = np.asarray(poisson, dtype=float)
    if isinstance(shear, str):
        if shear != "cowper":
            raise ValueError(f"shear: one of {', '.join(SHEARS)} or a coefficient")
        return 6.0 * (1.0 + nu) / (7.0 + 6.0 * nu)
    kappa = float(shear)
    if not kappa > 0:
        raise ValueError("shear: a positive coefficient")
    return np.full(nu.shape, kappa)


# -- the struts --------------------------------------------------------------------------------


def local_axes(vectors) -> tuple[np.ndarray, np.ndarray]:
    """The local axes of struts of ``vectors`` (m x 3 x 3, rows ``e_x`` along the strut,
    ``e_y``, ``e_z``; those of :func:`morphogen.homogenization.frames.space_beam_matrices`)
    and their lengths."""
    d = np.asarray(vectors, dtype=float).reshape(-1, 3)
    length = np.linalg.norm(d, axis=1)
    if np.any(length <= 0):
        raise ValueError("a strut of zero length")
    ex = d / length[:, None]
    helper = np.where((np.abs(ex[:, 2]) < 0.9)[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    ey = np.cross(helper, ex)
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    ez = np.cross(ex, ey)
    return np.stack([ex, ey, ez], axis=1), length


def section_compliances(radii, young, poisson, kappa=None) -> np.ndarray:
    """The compliances of circular sections (m x 6): ``1/EA``, ``1/κGA`` (twice: 0 for
    Euler–Bernoulli beams, ``kappa`` None), ``1/GJ``, ``1/EI`` (twice)."""
    r = np.asarray(radii, dtype=float)
    e = np.asarray(young, dtype=float)
    g = e / (2.0 * (1.0 + np.asarray(poisson, dtype=float)))
    area = np.pi * r**2
    inertia = np.pi * r**4 / 4.0
    out = np.empty((len(r), 6))
    out[:, 0] = 1.0 / (e * area)
    out[:, 1] = out[:, 2] = 0.0 if kappa is None else 1.0 / (kappa * g * area)
    out[:, 3] = 1.0 / (g * 2.0 * inertia)
    out[:, 4] = out[:, 5] = 1.0 / (e * inertia)
    return out


def _quadratic(c, i0, i1, i2) -> np.ndarray:
    """``∫ Bᵀ D⁻¹ B`` of a beam of compliances ``c`` (m x 6) from the moments ``∫ 1``,
    ``∫ s`` and ``∫ s²`` of ``s = L - x`` over it (m x 6 x 6)."""
    m = len(c)
    f = np.zeros((m, 6, 6))
    f[:, 0, 0] = c[:, 0] * i0
    f[:, 1, 1] = c[:, 1] * i0 + c[:, 5] * i2
    f[:, 2, 2] = c[:, 2] * i0 + c[:, 4] * i2
    f[:, 3, 3] = c[:, 3] * i0
    f[:, 4, 4] = c[:, 4] * i0
    f[:, 5, 5] = c[:, 5] * i0
    f[:, 1, 5] = f[:, 5, 1] = c[:, 5] * i1
    f[:, 2, 4] = f[:, 4, 2] = -c[:, 4] * i1
    return f


def _beam(c, length, start, end) -> np.ndarray:
    """The flexibility of the beam ``[start, end]`` of struts of ``length`` (m x 6 x 6)."""
    sa, sb = length - start, length - end
    return _quadratic(c, end - start, 0.5 * (sa**2 - sb**2), (sa**3 - sb**3) / 3.0)


def integrand(c, s) -> np.ndarray:
    """``Bᵀ D⁻¹ B`` at the section ``s = L - x`` (m x 6 x 6)."""
    one = np.ones_like(s)
    return _quadratic(c, one, s, s**2)


def flexibility(lengths, ends, middle, end_compliances) -> np.ndarray:
    """The flexibility of struts (m x 6 x 6) clamped at their first node: ``middle`` the
    compliances of their middle beams, ``end_compliances`` those of their ends (m x 2 x 6)
    of lengths ``ends`` (m x 2)."""
    a1, a2 = ends[:, 0], ends[:, 1]
    zero = np.zeros_like(lengths)
    out = _beam(middle, lengths, a1, lengths - a2)
    if np.any(a1 > 0):
        out += _beam(end_compliances[:, 0], lengths, zero, a1)
    if np.any(a2 > 0):
        out += _beam(end_compliances[:, 1], lengths, lengths - a2, lengths)
    return out


def relative_motion(lengths) -> np.ndarray:
    """``H`` (m x 6 x 12, local axes): the motion of the second end of each strut relative
    to the rigid motion of its first, ``q₂ - (u₁ + θ₁ × L e_x, θ₁)``."""
    m = len(lengths)
    h = np.zeros((m, 6, 12))
    eye = np.eye(3)
    h[:, 0:3, 0:3] = -eye
    h[:, 3:6, 3:6] = -eye
    h[:, 1, 5] = -lengths  # θ × L e_x = L (0, θz, -θy)
    h[:, 2, 4] = lengths
    h[:, :, 6:12] = np.eye(6)
    return h


@dataclass
class Elements:
    """The struts of a frame at given radii: their ``radii``, ``joints``, compliances
    (``middle`` m x 6, ``ends`` m x 2 x 6), flexibility ``F`` and its inverse ``K_tip``
    (m x 6 x 6), and ``B`` (m x 6 x 12): the relative motion ``H`` of the second end in
    the local axes from the global dofs of both nodes; the stiffness of a strut is ``Bᵀ
    K_tip B`` and its end loads ``P = K_tip B u_e``."""

    radii: np.ndarray
    joints: Joints
    middle: np.ndarray
    ends: np.ndarray
    F: np.ndarray
    K_tip: np.ndarray
    B: np.ndarray

    def matrices(self) -> np.ndarray:
        """The stiffness of each strut in the global axes (m x 12 x 12)."""
        return np.einsum("mia,mij,mjb->mab", self.B, self.K_tip, self.B)


# -- the frame ---------------------------------------------------------------------------------


class BeamModel:
    """The frame of beams of a set of struts (see the module): their ``nodes``, ``struts``
    (node pairs), ``vectors`` (from the first node to the second; across the faces of a
    periodic cell), ``radii`` by default, materials (``young``, ``poisson``, ``density``
    per strut), the ``shear`` model and the ``joints`` (kind, ``rule``, ``factor``,
    ``fraction``: :func:`~morphogen.lattices.joints.joint_lengths`).
    :meth:`from_structure` builds that of a lattice structure."""

    def __init__(
        self,
        nodes,
        struts,
        radii,
        *,
        vectors=None,
        young=1.0,
        poisson=0.3,
        density=1.0,
        shear="cowper",
        joints: str = "penalized",
        rule="angle",
        factor=PENALTY_FACTOR,
        fraction: float = END_FRACTION,
        structure=None,
        groups=None,
    ):
        if joints not in JOINTS:
            raise ValueError(f"joints: one of {', '.join(JOINTS)}, got {joints!r}")
        self.nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
        self.struts = np.asarray(struts, dtype=np.int64).reshape(-1, 2)
        m = len(self.struts)
        self.vectors = (
            self.nodes[self.struts[:, 1]] - self.nodes[self.struts[:, 0]]
            if vectors is None
            else np.asarray(vectors, dtype=float).reshape(m, 3)
        )
        self.radii = np.broadcast_to(np.asarray(radii, dtype=float), (m,)).copy()
        self.young = np.broadcast_to(np.asarray(young, dtype=float), (m,)).copy()
        self.poisson = np.broadcast_to(np.asarray(poisson, dtype=float), (m,)).copy()
        self.density = np.broadcast_to(np.asarray(density, dtype=float), (m,)).copy()
        self.shear = shear
        self.kappa = shear_coefficients(shear, self.poisson)
        self.joints_kind = joints
        self.rule = rule
        self.factor = end_factor(factor, m)
        self.fraction = float(fraction)
        self.structure = structure
        #: The classes of the nodes whose struts meet at the same joint (a periodic cell)
        self.groups = None if groups is None else np.asarray(groups, dtype=np.int64)
        self.axes, self.lengths = local_axes(self.vectors)
        dofs = 6 * self.struts[:, :, None] + np.arange(6)
        self.dofs = dofs.reshape(m, 12)
        self._rows = np.repeat(self.dofs, 12, axis=1).ravel()
        self._cols = np.tile(self.dofs, (1, 12)).ravel()

    @classmethod
    def from_structure(
        cls,
        structure,
        material=None,
        *,
        units=None,
        shear="cowper",
        joints: str = "penalized",
        rule="angle",
        factor=PENALTY_FACTOR,
        fraction: float = END_FRACTION,
    ) -> BeamModel:
        """The frame of a :class:`~morphogen.lattices.structure.LatticeStructure`: its
        struts and their radii, the materials of their cells (``material``: one for all,
        or a list by index, instead of those of the structure; names of the library in
        ``units``)."""
        young, poisson, density = strut_materials(
            structure.material, structure.materials, material, units
        )
        return cls(
            structure.nodes,
            structure.struts,
            structure.radii,
            young=young,
            poisson=poisson,
            density=density,
            shear=shear,
            joints=joints,
            rule=rule,
            factor=factor,
            fraction=fraction,
            structure=structure,
        )

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_struts(self) -> int:
        return len(self.struts)

    @property
    def n_dofs(self) -> int:
        return 6 * self.n_nodes

    def _radii(self, radii) -> np.ndarray:
        if radii is None:
            return self.radii
        r = np.broadcast_to(np.asarray(radii, dtype=float), (self.n_struts,))
        if not np.all(np.isfinite(r)) or np.any(r <= 0):
            raise ValueError("radii: positive, one per strut")
        return np.array(r)

    def joints(self, radii=None) -> Joints:
        """The joints of the struts at ``radii``."""
        return joint_lengths(
            self.nodes,
            self.struts,
            self._radii(radii),
            kind=self.joints_kind,
            rule=self.rule,
            factor=self.factor,
            fraction=self.fraction,
            groups=self.groups,
            vectors=self.vectors,
        )

    def _end_compliances(self, middle) -> np.ndarray:
        m = len(middle)
        if self.joints_kind == "penalized":
            scaled = middle * np.asarray(self.factor)[..., None] ** (-POWERS)
            return np.repeat(scaled[:, None, :], 2, axis=1)
        return (
            np.zeros((m, 2, 6))
            if self.joints_kind == "rigid"
            else np.repeat(middle[:, None, :], 2, axis=1)
        )

    def elements(self, radii=None) -> Elements:
        """The struts at ``radii`` (by default those of the model)."""
        r = self._radii(radii)
        joints = self.joints(r)
        middle = section_compliances(r, self.young, self.poisson, self.kappa)
        ends = self._end_compliances(middle)
        f = flexibility(self.lengths, joints.lengths, middle, ends)
        k_tip = np.linalg.inv(f)
        b = np.einsum("mij,mjk->mik", relative_motion(self.lengths), self._rotation())
        return Elements(r, joints, middle, ends, f, k_tip, b)

    def _rotation(self) -> np.ndarray:
        """``T`` (m x 12 x 12): the global dofs of both nodes in the local axes."""
        m = self.n_struts
        t = np.zeros((m, 12, 12))
        for k in range(4):
            t[:, 3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = self.axes
        return t

    def stiffness(self, radii=None, elements: Elements | None = None) -> sp.csr_matrix:
        """The stiffness of the frame (6n x 6n, dofs ``x y z rx ry rz`` of each node)."""
        e = elements if elements is not None else self.elements(radii)
        values = e.matrices().ravel()
        n = self.n_dofs
        return sp.csr_matrix((values, (self._rows, self._cols)), shape=(n, n))

    def tip_loads(self, u, elements: Elements) -> np.ndarray:
        """The end loads ``P`` of each strut (m x 6, local axes): the forces and moments on
        its second end, ``N, V_y, V_z, T, M_y, M_z`` there."""
        ue = np.asarray(u, dtype=float).reshape(-1)[self.dofs]
        return np.einsum("mij,mjk,mk->mi", elements.K_tip, elements.B, ue)

    def gradient(self, loads, adjoint=None, elements: Elements | None = None) -> np.ndarray:
        """The derivatives ``Σ Qᵀ (∂F/∂r_s) P`` with respect to the radius of each strut
        ``s`` (see the module): ``loads`` the end loads ``P`` of the solution, ``adjoint``
        those ``Q`` of the adjoint state (``P``: the derivative of the compliance). Where
        several neighbours set the length of a joint at once (equal radii), that length
        is not differentiable: its derivative is shared equally among them (the mean of
        theirs, exact along a change of their radii together)."""
        e = elements if elements is not None else self.elements()
        p = np.asarray(loads, dtype=float)
        q = p if adjoint is None else np.asarray(adjoint, dtype=float)
        r = e.radii
        scale = -POWERS[None, :] / r[:, None]
        d_f = flexibility(
            self.lengths, e.joints.lengths, e.middle * scale, e.ends * scale[:, None, :]
        )
        g = np.einsum("mi,mij,mj->m", q, d_f, p)
        if self.joints_kind == "none" or not np.any(e.joints.raw > 0):
            return g
        lengths = self.lengths
        a = e.joints.lengths
        d1 = integrand(e.ends[:, 0], lengths - a[:, 0]) - integrand(e.middle, lengths - a[:, 0])
        d2 = integrand(e.ends[:, 1], a[:, 1]) - integrand(e.middle, a[:, 1])
        q_l = np.stack(
            [np.einsum("mi,mij,mj->m", q, d1, p), np.einsum("mi,mij,mj->m", q, d2, p)], axis=1
        )
        same, other = length_derivatives(e.joints, lengths)
        d_raw = q_l * same + q_l[:, ::-1] * other
        if isinstance(self.rule, str):  # raw = r_neighbour / tan(γ/2), shared at ties
            end, neighbour, share = e.joints.ties
            np.add.at(g, neighbour, d_raw.ravel()[end] * share)
        else:  # raw = c r
            g += (d_raw * e.joints.raw).sum(axis=1) / r
        return g

    def volume(self, radii=None) -> np.ndarray:
        """The volume of each strut as a cylinder, ``π r² L``."""
        return np.pi * self._radii(radii) ** 2 * self.lengths

    def weight_gradient(self, conditions, w, radii=None) -> np.ndarray:
        """``wᵀ ∂f/∂r_s`` for each strut ``s``: the loads of the weight of the struts
        (gravity) depend on their radii, ``∂f/∂r = ρ π r L g`` at each of its nodes."""
        from morphogen.lattices.conditions import loads_of

        g = np.zeros(3)
        for load in loads_of(conditions):
            if load.kind == "gravity":
                g += np.asarray(load.value, dtype=float)
        if not np.any(g):
            return np.zeros(self.n_struts)
        w = np.nan_to_num(np.asarray(w, dtype=float).reshape(-1, 6)[:, :3])
        ends = w[self.struts[:, 0]] + w[self.struts[:, 1]]
        return self.density * np.pi * self._radii(radii) * self.lengths * (ends @ g)

    # -- static analysis ---------------------------------------------------------------------

    def solve(
        self, conditions, *, radii=None, solver: str = "direct", tol: float = 1e-10, adjoint=None
    ) -> BeamResult:
        """The static analysis of the frame (of a structure) under ``conditions``
        (:mod:`morphogen.lattices.conditions`: :class:`~morphogen.lattices.conditions.Load`
        or their mappings) at ``radii``; ``solver``: ``direct`` (sparse LU) or ``cg``
        (conjugate gradients preconditioned by the blocks of the nodes). With ``adjoint``
        (a load vector of 6n values: the derivative of an objective with respect to the
        displacements), its adjoint state too (:attr:`BeamResult.adjoint`)."""
        if self.structure is None:
            raise ValueError("solve: the frame of a lattice structure (from_structure)")
        if solver not in SOLVERS:
            raise ValueError(f"solver: one of {', '.join(SOLVERS)}")
        t0 = time.perf_counter()
        e = self.elements(radii)
        k = self.stiffness(elements=e)
        f, values = self.loads(conditions, e.radii)
        n = self.n_dofs
        prescribed = np.zeros(n, dtype=bool)
        dofs = np.fromiter(values, dtype=np.int64, count=len(values))
        prescribed[dofs] = True
        ubar = np.zeros(n)
        ubar[dofs] = [values[d] for d in dofs]
        used = np.zeros(self.n_nodes, dtype=bool)
        used[self.struts.ravel()] = True
        active = np.repeat(used, 6)
        free = np.flatnonzero(active & ~prescribed)
        self._check_supported(prescribed)
        kff = k[free][:, free].tocsc()
        rhs = f[free] - k[free] @ ubar
        t1 = time.perf_counter()
        solve = _factorize(kff, solver, tol)
        u = ubar.copy()
        u[free] = solve(rhs)
        t2 = time.perf_counter()
        reactions = k @ u - f
        reactions[~prescribed] = 0.0
        lam = None
        if adjoint is not None:
            a = np.asarray(adjoint, dtype=float).reshape(n)
            lam = np.zeros(n)
            lam[free] = solve(a[free])
        result = BeamResult(
            model=self,
            elements=e,
            u=u.reshape(-1, 6),
            forces=f.reshape(-1, 6),
            reactions=reactions.reshape(-1, 6),
            prescribed=prescribed,
            conditions=loads_of(conditions),
            adjoint=lam,
        )
        result.info = {
            "dofs": len(free),
            "solver": solver,
            "assembly_s": t1 - t0,
            "solve_s": t2 - t1,
        }
        return result

    def loads(self, conditions, radii=None) -> tuple[np.ndarray, dict[int, float]]:
        """The applied loads (6n) and the prescribed dofs and values of ``conditions``."""
        structure = self.structure
        r = self._radii(radii)
        f = np.zeros(self.n_dofs)
        values: dict[int, float] = {}
        for load in loads_of(conditions):
            if load.kind == "gravity":
                g = np.asarray(load.value, dtype=float)
                weight = (self.density * np.pi * r**2 * self.lengths)[:, None] * g[None, :]
                for end in (0, 1):
                    np.add.at(f, (6 * self.struts[:, end])[:, None] + np.arange(3), 0.5 * weight)
                continue
            nodes = load.where.select(structure)
            if not len(nodes):
                raise ValueError(f"{load.label}: selects no node ({load.where.describe()})")
            if load.kind in ("fixed", "displacement"):
                for c, v in load.prescribed().items():
                    for d in 6 * nodes + c:
                        values[int(d)] = v
                continue
            share = 1.0 if load.per_node else 1.0 / len(nodes)
            offset = 0 if load.kind == "force" else 3
            vec = np.asarray(load.value, dtype=float) * share
            np.add.at(
                f,
                (6 * nodes)[:, None] + offset + np.arange(3),
                np.broadcast_to(vec, (len(nodes), 3)),
            )
        if not values:
            raise ValueError("conditions: at least one fixed or prescribed displacement")
        return f, values

    def _check_supported(self, prescribed: np.ndarray) -> None:
        """Every connected part of the frame needs supports (or it moves freely)."""
        n = self.n_nodes
        graph = sp.coo_matrix(
            (np.ones(self.n_struts), (self.struts[:, 0], self.struts[:, 1])), shape=(n, n)
        )
        count, label = connected_components(graph, directed=False)
        used = np.zeros(n, dtype=bool)
        used[self.struts.ravel()] = True
        held = np.zeros(count, dtype=np.int64)
        np.add.at(held, label, prescribed.reshape(n, 6)[:, :3].sum(axis=1))
        parts = np.unique(label[used])
        loose = [int(p) for p in parts if held[p] == 0]
        if loose:
            raise ValueError(
                f"conditions: {len(loose)} connected part(s) of the structure "
                "have no fixed node and would move freely"
            )


def _factorize(matrix, solver: str, tol: float):
    """A solver of ``matrix x = b`` (sparse LU with the pivots on the diagonal, or conjugate
    gradients preconditioned by the 6 x 6 blocks of the nodes)."""
    n = matrix.shape[0]
    if n == 0:
        return lambda b: np.zeros(0)
    if solver == "direct":
        try:
            lu = spd_lu(matrix)
        except RuntimeError as exc:
            raise ValueError(
                "the frame is a mechanism under these conditions: hold more components"
            ) from exc

        def solve(b):
            x = lu.solve(np.asarray(b, dtype=float))
            if not np.all(np.isfinite(x)):
                raise ValueError("the frame is a mechanism under these conditions")
            return x

        return solve
    csr = matrix.tocsr()
    diag = csr.diagonal()
    inv = 1.0 / np.where(diag > 0, diag, 1.0)

    def solve(b):
        b = np.asarray(b, dtype=float)
        x, info = spla.cg(
            csr,
            b,
            rtol=tol,
            maxiter=20 * n,
            M=spla.LinearOperator((n, n), matvec=lambda v: inv * v),
        )
        if info != 0:
            raise ValueError("cg: no convergence (the frame may be a mechanism)")
        return x

    return solve


# -- the results -------------------------------------------------------------------------------


@dataclass
class BeamResult:
    """The static analysis of a frame: its ``model`` and ``elements``, the displacements
    and rotations ``u`` of the nodes (n x 6), the applied ``forces`` (n x 6), the
    ``reactions`` of the prescribed dofs, the mask of those (6n), the ``conditions``, the
    ``adjoint`` state of an objective (6n) and ``info``."""

    model: BeamModel
    elements: Elements
    u: np.ndarray
    forces: np.ndarray
    reactions: np.ndarray
    prescribed: np.ndarray
    conditions: list = field(default_factory=list)
    adjoint: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def displacements(self) -> np.ndarray:
        return self.u[:, :3]

    @property
    def rotations(self) -> np.ndarray:
        return self.u[:, 3:]

    @property
    def tips(self) -> np.ndarray:
        """The end loads of the struts (m x 6, local axes: ``N, V_y, V_z, T, M_y, M_z`` at
        their second end)."""
        if not hasattr(self, "_tips"):
            self._tips = self.model.tip_loads(self.u, self.elements)
        return self._tips

    @property
    def axial_force(self) -> np.ndarray:
        """The axial force of each strut (positive in tension)."""
        return self.tips[:, 0]

    @property
    def torque(self) -> np.ndarray:
        return self.tips[:, 3]

    @property
    def shear_force(self) -> np.ndarray:
        """The magnitude of the shear force of each strut (constant along it)."""
        return np.hypot(self.tips[:, 1], self.tips[:, 2])

    def moments(self, x) -> np.ndarray:
        """The bending moments ``(M_y, M_z)`` of the sections at distances ``x`` from the
        first node of each strut (m values, or m x k: m x 2 or m x k x 2)."""
        p = self.tips
        x = np.asarray(x, dtype=float)
        lengths = self.model.lengths.reshape((-1,) + (1,) * (x.ndim - 1))
        s = lengths - x

        def part(k):
            return p[:, k].reshape(lengths.shape)

        return np.stack([part(4) - s * part(2), part(5) + s * part(1)], axis=-1)

    def stress(self) -> np.ndarray:
        """The largest von Mises stress of each strut, ``√(σ² + 3τ²)`` with ``σ = |N|/A +
        |M| r / I`` and ``τ = |T| r / J`` (transverse shear left out), over its sections at
        its nodes and at the boundaries of its joints (the flexible part only for rigid
        ends)."""
        model, e = self.model, self.elements
        r = e.radii
        a = e.joints.lengths
        lengths = model.lengths
        kind = model.joints_kind
        f = model.factor if kind == "penalized" else 1.0
        places = [
            (np.zeros_like(lengths), np.where(a[:, 0] > 0, f, 1.0) * r),
            (lengths, np.where(a[:, 1] > 0, f, 1.0) * r),
            (a[:, 0], r),
            (lengths - a[:, 1], r),
        ]
        if kind == "rigid":
            places = places[2:]
        p = self.tips
        out = np.zeros(len(r))
        for x, radius in places:
            m = self.moments(x)
            bending = np.hypot(m[:, 0], m[:, 1])
            area, inertia = np.pi * radius**2, np.pi * radius**4 / 4.0
            sigma = np.abs(p[:, 0]) / area + bending * radius / inertia
            tau = np.abs(p[:, 3]) * radius / (2.0 * inertia)
            out = np.maximum(out, np.sqrt(sigma**2 + 3.0 * tau**2))
        return out

    @property
    def compliance(self) -> float:
        """``fᵀu - ūᵀr̄``: the work of the applied forces minus that of the reactions of the
        prescribed displacements (``fᵀu`` under forces, ``-ūᵀr̄`` under displacements)."""
        u = self.u.ravel()
        f = self.forces.ravel()
        return float(f @ u - (self.reactions.ravel() @ np.where(self.prescribed, u, 0.0)))

    @property
    def energy(self) -> float:
        """The strain energy ``½ Σ Pᵀ F P`` of the struts."""
        p = self.tips
        return float(0.5 * np.einsum("mi,mij,mj->", p, self.elements.F, p))

    def gradient(self, adjoint=None) -> np.ndarray:
        """The derivative of the compliance (``-uᵀ (∂K/∂r) u + 2 uᵀ ∂f/∂r``) or, with the
        ``adjoint`` state ``λ`` of an objective (6n values), of that objective (``λᵀ (∂f/∂r -
        (∂K/∂r) u)``) with respect to the radius of each strut; the loads depend on the
        radii through the weight of the struts alone."""
        model, e = self.model, self.elements
        if adjoint is None:
            weight = 2.0 * model.weight_gradient(self.conditions, self.u, e.radii)
            return model.gradient(self.tips, None, e) + weight
        q = model.tip_loads(adjoint, e)
        return model.gradient(self.tips, q, e) + model.weight_gradient(
            self.conditions, adjoint, e.radii
        )

    def reaction_total(self) -> np.ndarray:
        """The sum of the reactions (forces and moments about the origin), 6 values."""
        r = self.reactions
        moment = r[:, 3:].sum(axis=0) + np.cross(self.model.nodes, r[:, :3]).sum(axis=0)
        return np.concatenate([r[:, :3].sum(axis=0), moment])

    def supports(self) -> list[dict]:
        """For each fixed or prescribed condition, its nodes, the mean displacement of
        their prescribed components and the sum of their reactions (forces and moments)."""
        structure = self.model.structure
        out = []
        for load in self.conditions:
            if load.kind not in ("fixed", "displacement"):
                continue
            nodes = load.where.select(structure)
            out.append(
                {
                    "name": load.label,
                    "nodes": len(nodes),
                    "force": self.reactions[nodes, :3].sum(axis=0).tolist(),
                    "moment": self.reactions[nodes, 3:].sum(axis=0).tolist(),
                    "displacement": self.u[nodes, :3].mean(axis=0).tolist(),
                }
            )
        return out

    def summary(self) -> dict:
        d = np.linalg.norm(self.displacements, axis=1)
        out = {
            "nodes": int(self.model.n_nodes),
            "struts": int(self.model.n_struts),
            "joints": self.elements.joints.summary(),
            "shear": "euler-bernoulli" if self.model.kappa is None else "timoshenko",
            "compliance": self.compliance,
            "energy": self.energy,
            "max_displacement": float(d.max()) if len(d) else 0.0,
            "max_stress": float(self.stress().max()) if self.model.n_struts else 0.0,
            "supports": self.supports(),
        }
        out.update(self.info)
        return out

    def write_vtu(self, path, *, scale: float = 0.0):
        """The struts as lines for ParaView (VTU): the displacements, rotations, applied
        forces and reactions of the nodes, the radius, family, material, cell, axial force,
        shear force, torque, von Mises stress and joint lengths of the struts; their nodes
        moved by ``scale`` times the displacements if asked."""
        from morphogen.io.vtk import write_vtu

        model = self.model
        points = model.nodes + scale * self.displacements
        cells = {
            "radius": self.elements.radii,
            "axial_force": self.axial_force,
            "shear_force": self.shear_force,
            "torque": self.torque,
            "von_mises": self.stress(),
            "joint_lengths": self.elements.joints.lengths,
        }
        s = model.structure
        if s is not None:
            cells.update(
                family=s.family.astype(np.int32),
                material=s.material.astype(np.int32),
                cell=s.owner.astype(np.int32),
            )
        point_data = {
            "displacement": self.displacements,
            "rotation": self.rotations,
            "force": self.forces[:, :3],
            "reaction": self.reactions[:, :3],
            "reaction_moment": self.reactions[:, 3:],
        }
        return write_vtu(path, points, model.struts, 3, cells, point_data=point_data)

    def plot(self, ax=None, *, scale: float | None = None, color: str = "stress", **options):
        """The deformed struts (Matplotlib), coloured by their ``stress``, ``axial`` force,
        ``displacement`` or ``radius``; ``scale`` of the displacements (by default a tenth
        of the size of the structure over the largest displacement)."""
        s = self.model.structure
        d = self.displacements
        if scale is None:
            span = float(np.ptp(self.model.nodes, axis=0).max())
            top = float(np.abs(d).max())
            scale = 0.1 * span / top if top > 0 else 1.0
        values = {
            "stress": self.stress(),
            "axial": self.axial_force,
            "radius": self.elements.radii,
            "displacement": np.linalg.norm(d, axis=1)[self.model.struts].mean(axis=1),
        }.get(color)
        if values is None:
            raise ValueError("plot: color stress, axial, displacement or radius")
        return s.plot(ax, values=values, displacement=d, scale=scale, **options)


def analyze(
    structure,
    conditions,
    material=None,
    *,
    units=None,
    shear="cowper",
    joints: str = "penalized",
    rule="angle",
    factor=PENALTY_FACTOR,
    fraction: float = END_FRACTION,
    solver: str = "direct",
) -> BeamResult:
    """The static analysis of a lattice structure as a frame of beams (see the module):
    ``conditions`` (:mod:`morphogen.lattices.conditions`), ``material`` (one for all, or a
    list by index; those of the structure by default), ``shear`` (``"cowper"``: Timoshenko
    beams, ``"none"``: Euler–Bernoulli, or a coefficient), ``joints`` (``penalized``,
    ``rigid`` or ``none``) and their ``rule``, ``factor`` (one, or one per strut) and
    ``fraction``."""
    model = BeamModel.from_structure(
        structure,
        material,
        units=units,
        shear=shear,
        joints=joints,
        rule=rule,
        factor=factor,
        fraction=fraction,
    )
    return model.solve(conditions, solver=solver)


# -- periodic cells ----------------------------------------------------------------------------


@dataclass
class PeriodicCell:
    """The periodic cell of a lattice structure: its distinct ``nodes`` (those of the faces
    identified with their images), its distinct ``struts`` (node pairs), their ``vectors``
    and ``shifts`` (periods between their ends), the edges of the cell (``periods``) and,
    for each strut, the strut of the structure it stands for (``source``)."""

    nodes: np.ndarray
    struts: np.ndarray
    vectors: np.ndarray
    shifts: np.ndarray
    periods: np.ndarray
    source: np.ndarray

    @property
    def volume(self) -> float:
        return float(np.prod(self.periods))


def periodic_groups(structure, tol: float | None = None):
    """The classes of the nodes of a structure repeated along the three axes (those of its
    upper faces with their images on the lower faces, those beyond its faces with their images
    inside): the class of each node, the position of each class and the periods from the class
    to each node (n x 3 integers). Raises if the structure is not periodic (a node of an upper
    face without its image on the lower face)."""
    from morphogen.lattices.structure import MERGE_TOLERANCE, merge_points

    lower, upper = structure.lower, structure.upper
    periods = upper - lower
    if tol is None:
        tol = MERGE_TOLERANCE * float(min(np.diff(e).min() for e in structure.edges))
    p = structure.nodes.copy()
    shift = np.zeros((len(p), 3), dtype=np.int64)
    for a in range(3):
        shift[:, a] = np.floor((p[:, a] - lower[a] + tol) / periods[a])
        p[:, a] -= shift[:, a] * periods[a]
    unique, group = merge_points(p, tol)
    upper_only = np.zeros(len(unique), dtype=bool)
    lower_hit = np.zeros(len(unique), dtype=bool)
    for a in range(3):
        on_upper = np.abs(structure.nodes[:, a] - upper[a]) <= tol
        on_lower = np.abs(structure.nodes[:, a] - lower[a]) <= tol
        upper_only[group[on_upper]] = True
        lower_hit[group[on_lower]] = True
    if np.any(upper_only & ~lower_hit):
        raise ValueError(
            "periodic_cell: the structure is not periodic (a node of an upper face has no "
            "image on the lower face)"
        )
    return group, unique, shift


def periodic_cell(structure, tol: float | None = None) -> PeriodicCell:
    """The periodic cell of a structure (its block of cells repeated along the three axes):
    its nodes on the upper faces identified with those of the lower faces
    (:func:`periodic_groups`), and each strut once (the radius that of its first
    occurrence). Raises if the structure is not periodic."""
    periods = structure.upper - structure.lower
    group, unique, shift = periodic_groups(structure, tol)
    i, j = group[structure.struts[:, 0]], group[structure.struts[:, 1]]
    s = shift[structure.struts[:, 1]] - shift[structure.struts[:, 0]]
    # a strut and its image: the same pair of classes and shift, or the reversed pair; a
    # strut from a node to its own image has its shift positive (first non-zero component)
    sign = np.sign(s[:, 0])
    sign = np.where(sign == 0, np.sign(s[:, 1]), sign)
    sign = np.where(sign == 0, np.sign(s[:, 2]), sign)
    flip = (i > j) | ((i == j) & (sign < 0))
    a_, b_ = np.where(flip, j, i), np.where(flip, i, j)
    s_ = np.where(flip[:, None], -s, s)
    key = np.concatenate([np.stack([a_, b_], axis=1), s_], axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)
    struts = np.stack([a_[first], b_[first]], axis=1)
    shifts = s_[first]
    vectors = unique[struts[:, 1]] + shifts * periods - unique[struts[:, 0]]
    return PeriodicCell(unique, struts, vectors, shifts, periods, first)


@dataclass
class Homogenized:
    """The effective stiffness of a periodic cell (6 x 6, morphoGen's Voigt order with
    engineering shears), the volume of the cell, the first-order volume of its struts and
    the solutions (fluctuations of the six unit strains, 6n' x 6); the ``affine`` stiffness,
    that of the same frame whose nodes follow the mean strain without turning: an upper
    estimate, never below the former."""

    stiffness: np.ndarray
    volume: float
    strut_volume: float
    fluctuations: np.ndarray
    model: BeamModel
    elements: Elements
    affine: np.ndarray | None = None

    def modes(self):
        """The soft and stiff modes of the stiffness (:class:`~morphogen.homogenization.
        elastic_modes.ElasticModes`); ``modes().ratios(self.affine)`` says along which of them
        the nodes leave the mean strain, and by how much the affine estimate is too stiff."""
        from morphogen.homogenization.elastic_modes import elastic_modes

        return elastic_modes(self.stiffness)

    @property
    def compliance(self) -> np.ndarray:
        return np.linalg.inv(self.stiffness)

    def engineering_constants(self) -> dict:
        """Young's moduli, Poisson's ratios and shear moduli of the cell."""
        s = self.compliance
        return {
            "E1": 1 / s[0, 0],
            "E2": 1 / s[1, 1],
            "E3": 1 / s[2, 2],
            "G23": 1 / s[3, 3],
            "G31": 1 / s[4, 4],
            "G12": 1 / s[5, 5],
            "nu12": -s[0, 1] / s[0, 0],
            "nu13": -s[0, 2] / s[0, 0],
            "nu23": -s[1, 2] / s[1, 1],
        }

    def directional_modulus(self, directions) -> np.ndarray:
        """The Young's modulus along unit ``directions`` (k x 3): ``1 / (vᵀ S v)``, ``v =
        (n₁², n₂², n₃², n₂n₃, n₃n₁, n₁n₂)``."""
        n = np.asarray(directions, dtype=float).reshape(-1, 3)
        n = n / np.linalg.norm(n, axis=1)[:, None]
        v = np.stack(
            [
                n[:, 0] ** 2,
                n[:, 1] ** 2,
                n[:, 2] ** 2,
                n[:, 1] * n[:, 2],
                n[:, 2] * n[:, 0],
                n[:, 0] * n[:, 1],
            ],
            axis=1,
        )
        return 1.0 / np.einsum("ki,ij,kj->k", v, self.compliance, v)


def effective_stiffness(
    structure,
    material=None,
    *,
    units=None,
    shear="cowper",
    joints: str = "penalized",
    rule="angle",
    factor=PENALTY_FACTOR,
    fraction: float = END_FRACTION,
    radii=None,
) -> Homogenized:
    """The effective stiffness of a lattice structure as the periodic cell of a frame (see
    the module), its struts with their joints (as :func:`analyze`), at the ``radii`` of its
    struts (those of the structure by default; one per strut of the structure)."""
    cell = periodic_cell(structure)
    young, poisson, density = strut_materials(
        structure.material[cell.source], structure.materials, material, units
    )
    r = structure.radii if radii is None else np.asarray(radii, dtype=float)
    model = BeamModel(
        cell.nodes,
        cell.struts,
        r[cell.source],
        vectors=cell.vectors,
        young=young,
        poisson=poisson,
        density=density,
        shear=shear,
        joints=joints,
        rule=rule,
        factor=factor if np.ndim(factor) == 0 else np.asarray(factor)[cell.source],
        fraction=fraction,
    )
    e = model.elements()
    k = model.stiffness(elements=e)
    n = model.n_dofs
    # the affine part of each unit strain: the second end moves by E d
    affine = np.zeros((model.n_struts, 12, 6))
    for col, (i, j) in enumerate(VOIGT):
        strain = np.zeros((3, 3))
        strain[i, j] = strain[j, i] = 1.0 if i == j else 0.5
        affine[:, 6:9, col] = model.vectors @ strain.T
    ke = e.matrices()
    rhs = np.zeros((n, 6))
    np.add.at(rhs, model.dofs, -np.einsum("mab,mbc->mac", ke, affine))
    free = np.arange(3, n)  # the translations of the first node held
    lu = spd_lu(k[free][:, free])
    w = np.zeros((n, 6))
    w[free] = lu.solve(rhs[free])
    ue = w[model.dofs] + affine  # m x 12 x 6
    c = np.einsum("mai,mab,mbj->ij", ue, ke, ue) / cell.volume
    c = 0.5 * (c + c.T)
    upper = np.einsum("mai,mab,mbj->ij", affine, ke, affine) / cell.volume
    upper = 0.5 * (upper + upper.T)
    return Homogenized(c, cell.volume, float(model.volume().sum()), w, model, e, upper)


def affine_stiffness(structure, material=None, *, units=None) -> np.ndarray:
    """The affine estimate of the stiffness of a lattice structure as a periodic cell (6 x 6,
    morphoGen's Voigt order): ``Σ E A L (n ⊗ n) ⊗ (n ⊗ n) / V`` over its struts, as if its nodes
    followed the mean strain and its struts only stretched. Without a system to solve, a
    quick screen of cells; an upper estimate for the lattice of pin-jointed bars, close to the
    truth for the cells whose struts stretch (octet) and many times too stiff along the modes
    that bend them (:meth:`Homogenized.modes`)."""
    cell = periodic_cell(structure)
    young, _, _ = strut_materials(
        structure.material[cell.source], structure.materials, material, units
    )
    length = np.linalg.norm(cell.vectors, axis=1)
    n = cell.vectors / length[:, None]
    v = np.stack([n[:, i] * n[:, j] for i, j in VOIGT], axis=1)
    weight = young * np.pi * structure.radii[cell.source] ** 2 * length
    return np.einsum("m,mi,mj->ij", weight, v, v) / cell.volume
