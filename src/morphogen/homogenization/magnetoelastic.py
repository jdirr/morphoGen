"""Magnetoelastic coupling at finite strains: the magnetostriction of magnetorheological
elastomers and their stiffening in a field (theory.md §136).

A point of the reference configuration (the mesh) has a deformation gradient ``F`` and a
Lagrangian magnetic field ``ℍ = Fᵀ h`` (``h`` the field where the point has gone; without
currents both are gradients, of the displacement and of a scalar potential), and the
energy per unit reference volume

    Ω(F, ℍ) = W(F) - J ψ*(F⁻ᵀ ℍ),

``W`` its strain energy (its ``hyperelasticity``, or the neo-Hookean energy of its elastic
moduli; a viscoelastic phase relaxed), ``ψ*(h) = μ0 (|h|²/2 + ∫ m)`` the coenergy of its
magnetization per unit current volume (a linear permeability, ``μ|h|²/2``, or a saturating
magnetization, :class:`~morphogen.homogenization.magnetics.Magnetization`; the
permeability of vacuum for a phase without either). Its derivatives are the total first
Piola-Kirchhoff stress ``P = ∂Ω/∂F``, the mechanical stress and Maxwell's together (its
Cauchy stress ``σ = W'(F) Fᵀ / J + h⊗b - ψ* I``), and the Lagrangian induction
``B = -∂Ω/∂ℍ = J F⁻¹ b`` (Dorfmann & Ogden 2004; Kankanala & Triantafyllidis 2004).

The periodic cell has the mean gradient ``F̄`` (upper triangular: every gradient is one of
them up to a rotation, which leaves ``Ω`` unchanged) and the mean field ``ℍ̄``, with
periodic fluctuations of the displacement and of the potential; ``Ω`` is convex in ``F``
(stable phases) and concave in ``ℍ``, the fluctuations its saddle point (Newton's method
on both at once, by finite elements on the tetrahedral mesh of the cell), and the means of
``P`` and ``B`` the derivatives of the effective energy ``Ω̄(F̄, ℍ̄)`` (Hill-Mandel). Each
of the nine macroscopic components (``F̄``: 11, 22, 33, 23, 13, 12; ``ℍ̄``) is prescribed,
or its conjugate (``P̄``, ``B̄``), or both obey the conditions of a specimen:

* a long rod along the applied field ``H0`` (the third axis): the field inside is ``H0``,
  its sides pressed by Maxwell's stress of the field outside, ``σ̄11 = σ̄22 = -μ0 h̄²/2``,
  and its section pulled by the field that its ends send back, ``σ̄33 = h̄ b̄ - μ0 h̄²/2``;
* a film across it: the induction inside is ``μ0 H0``, ``σ̄33 = b̄²/(2 μ0)`` on its faces
  and ``σ̄11 = σ̄22 = b̄²/(2 μ0) - b̄ h̄`` across its sections (the field of its edges);

``σ̄33 - σ̄11 = h̄ b̄`` for both: without particles, Maxwell's stress of the field alone, and
no strain. Their strains in the field are the magnetostriction of the material
(:func:`magnetostriction`); their incremental moduli under the field, its stiffening
(:func:`field_stiffening`: the film bonded between the plates of a rheometer and sheared,
or the rod stretched along the field).

Exact references: layers, whose fields are uniform in each layer, the jumps of the
traction ``P N`` and of the normal induction ``B·N`` zero (:func:`magnetoelastic_laminate`);
the derivatives of the energy of a point (finite differences); the homogeneous phase,
whose strains in the field are those of its Cauchy stresses.

References: A. Dorfmann, R. W. Ogden, Q. J. Mech. Appl. Math. 57 (2004) 599; S. V.
Kankanala, N. Triantafyllidis, J. Mech. Phys. Solids 52 (2004) 2869; P. Ponte Castañeda,
E. Galipeau, J. Mech. Phys. Solids 59 (2011) 194; M.-A. Keip, M. Rambausek, Int. J. Numer.
Meth. Eng. 107 (2016) 338; K. Danas, J. Mech. Phys. Solids 105 (2017) 25; V. Lefèvre,
K. Danas, O. Lopez-Pamies, J. Mech. Phys. Solids 107 (2017) 343.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from morphogen import stopping
from morphogen._jit import njit
from morphogen.homogenization.fe import _geometry, _point_gradients
from morphogen.homogenization.magnetics import MU0, Magnetization
from morphogen.mesh.tetra import TetMesh
from morphogen.stopping import checkpoint

#: The six components of the mean displacement gradient ``F̄ - I`` (upper triangular),
#: in the order of Voigt: 11, 22, 33, 23, 13, 12
UPPER = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
#: The specimens of :func:`magnetostriction`
SPECIMENS = ("rod", "film")
#: The tests of :func:`field_stiffening`
TESTS = ("shear", "tension")
_FLAT = np.array([3 * i + j for i, j in UPPER])
#: The places of the nine macroscopic unknowns among the twelve gradients of a point
_MACRO = np.concatenate([_FLAT, [9, 10, 11]])
#: ``R = S dΠ/dM / V``: the stresses and the inductions (``B = -dΩ/dℍ``)
_SIGN = np.array([1.0] * 6 + [-1.0] * 3)
_CHUNK = 4096
#: The elements of a chunk of the evaluations of the cell
_ELEMENTS = 8192
#: The time step of the relaxed response of viscoelastic phases
_RELAXED = 1e300


# -- the laws of the points -------------------------------------------------------------


@dataclass(frozen=True)
class _Phase:
    """The law of a phase: its strain energy (a law of
    :mod:`morphogen.homogenization.laws` of the Green-Lagrange strain) and its
    magnetization (a permeability, or a :class:`Magnetization`)."""

    mechanics: object
    magnetic: object
    viscous: bool


def _phase(material, vacuum: float) -> _Phase:
    """The law of the points of ``material`` in the coupled problem."""
    from morphogen.homogenization.laws import Hyperelasticity, _Hyperelastic, analytic_model

    if material.void:
        raise ValueError("magnetoelastic: no voids (their deformation is undefined): mesh "
                         "the pores as a very soft phase")  # fmt: skip
    if (material.plastic or material.crystal_plastic or material.porous
            or material.mfront is not None or material.learned is not None
            or material.damage is not None):  # fmt: skip
        raise ValueError("magnetoelastic: elastic, hyperelastic or viscoelastic phases")
    if not material.isotropic:
        raise ValueError("magnetoelastic: isotropic phases")
    if material.hyperelasticity is not None or material.viscoelasticity is not None:
        mechanics = analytic_model(material, finite=True)
    else:
        bulk, shear = material.moduli()
        mechanics = _Hyperelastic(Hyperelasticity("neo_hookean"), bulk, shear,
                                  bulk - 2.0 * shear / 3.0)  # fmt: skip
    if getattr(material, "magnetization", None) is not None:
        magnetic = Magnetization.from_config(material.magnetization)
    elif material.permeability is not None:
        mu = np.asarray(material.matrix("magnetic"), dtype=float)
        if not np.allclose(mu, mu[0, 0] * np.eye(3), rtol=1e-12, atol=0.0):
            raise ValueError("magnetoelastic: isotropic permeabilities")
        magnetic = float(mu[0, 0])
    else:  # (not magnetic)
        magnetic = float(vacuum)
    return _Phase(mechanics, magnetic, material.viscoelasticity is not None)


def _coenergy(magnetic, h: np.ndarray, vacuum: float):
    """The coenergy per unit current volume of the field magnitudes ``h``, the secant
    susceptibility ``m / h`` and ``m' - m / h`` (zero at no field)."""
    if isinstance(magnetic, Magnetization):
        m, slope, integral = magnetic.magnitude(h)
        secant = np.where(h > 0, m / np.where(h > 0, h, 1.0), magnetic.susceptibility)
        return vacuum * (0.5 * h * h + integral), secant, slope - secant
    chi = magnetic / vacuum - 1.0
    return 0.5 * magnetic * h * h, np.full_like(h, chi), np.zeros_like(h)


def _respond(phase: _Phase, hg: np.ndarray, field: np.ndarray, vacuum: float):
    """The energy ``Ω`` (n), the total stress ``P`` (n, 9; row by row), the induction ``B``
    (n, 3) and the Hessian ``D`` (n, 12, 12) of ``Ω`` with respect to ``F`` (row by row)
    and ``ℍ`` of points of a phase: displacement gradients ``hg = F - I`` (n, 3, 3;
    the strains from them, without the round-off of ``F``), Lagrangian
    fields ``field`` (n, 3), SI units. The second derivatives of the coenergy are those of
    ``J ψ*(s)``, ``s = ℍ·C⁻¹ℍ`` (``ψ*' = μ0 (1 + m/h) / 2``, ``4 ψ*'' = μ0 (m' - m/h) / h²``)."""
    from morphogen.learning.behaviour import finite_stress
    from morphogen.learning.data import _voigt

    n = hg.shape[0]
    f = np.eye(3) + hg
    green = 0.5 * (hg + np.swapaxes(hg, 1, 2) + np.einsum("nki,nkj->nij", hg, hg))
    e = _voigt(green, engineering=True)
    state = np.zeros((n, phase.mechanics.n_state))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        s, c, _ = phase.mechanics.step(e, np.zeros_like(e), state, _RELAXED)
    stress, tangent = finite_stress(f, s, c)
    if hasattr(phase.mechanics, "energy") and not phase.viscous:
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            strain_energy = phase.mechanics.energy(e)
    else:
        strain_energy = np.full(n, np.nan)
    j = np.linalg.det(f)
    bad = ~(j > 0)
    inv = np.linalg.inv(np.where(bad[:, None, None], np.eye(3), f))
    inv_t = np.swapaxes(inv, 1, 2)
    h = np.einsum("nji,nj->ni", inv, field)  # h = F⁻ᵀ ℍ
    g = np.einsum("nij,nj->ni", inv, h)  # C⁻¹ ℍ
    cinv = np.einsum("nik,njk->nij", inv, inv)
    hm = np.linalg.norm(h, axis=1)
    psi, secant, d = _coenergy(phase.magnetic, hm, vacuum)
    over = np.where(hm > 0, 1.0 / np.where(hm > 0, hm, 1.0), 0.0)
    u, v = h * over[:, None], g * over[:, None]
    jf, jf1, jd = j * psi, 0.5 * vacuum * j * (1.0 + secant), vacuum * j * d
    hgo = h[:, :, None] * g[:, None, :]
    uv = u[:, :, None] * v[:, None, :]
    q = jf[:, None, None] * inv_t - 2.0 * jf1[:, None, None] * hgo  # ∂(Jψ*)/∂F
    b = 2.0 * jf1[:, None] * g
    w = lambda x: x[:, None, None, None, None]  # noqa: E731
    t_ff = w(jf) * (np.einsum("nkl,npq->nklpq", inv_t, inv_t)
                    - np.einsum("nlp,nqk->nklpq", inv, inv))  # fmt: skip
    t_ff -= w(2.0 * jf1) * (np.einsum("npq,nkl->nklpq", hgo, inv_t)
                            + np.einsum("npq,nkl->nklpq", inv_t, hgo))  # fmt: skip
    t_ff += w(jd * hm * hm) * np.einsum("nkl,npq->nklpq", uv, uv)
    t_ff += w(2.0 * jf1) * (np.einsum("np,nqk,nl->nklpq", h, inv, g)
                            + np.einsum("nk,nlp,nq->nklpq", h, inv, g)
                            + np.einsum("nk,np,nlq->nklpq", h, h, cinv))  # fmt: skip
    x3 = lambda x: x[:, None, None, None]  # noqa: E731
    t_fh = x3(2.0 * jf1) * np.einsum("nm,nkl->nklm", g, inv_t)
    t_fh -= x3(jd * hm) * np.einsum("nm,nkl->nklm", v, uv)
    t_fh -= x3(2.0 * jf1) * (np.einsum("nmk,nl->nklm", inv, g)
                             + np.einsum("nk,nlm->nklm", h, cinv))  # fmt: skip
    t_hh = jd[:, None, None] * v[:, :, None] * v[:, None, :] + 2.0 * jf1[:, None, None] * cinv
    hessian = np.empty((n, 12, 12))
    hessian[:, :9, :9] = tangent - t_ff.reshape(n, 9, 9)
    hessian[:, :9, 9:] = -t_fh.reshape(n, 9, 3)
    hessian[:, 9:, :9] = -np.swapaxes(t_fh.reshape(n, 9, 3), 1, 2)
    hessian[:, 9:, 9:] = -t_hh
    energy = strain_energy - jf
    pk1 = stress - q.reshape(n, 9)
    if bad.any():  # (an element turned inside out: a failed point)
        for array in (energy, pk1, b, hessian):
            array[bad] = np.nan
    return energy, pk1, b, hessian


# -- the finite elements -----------------------------------------------------------------


@njit(cache=True)
def _gradients(nodes, elements, order, w, gp, gw):
    """The gradients of the displacements (9, row by row) and of the potential (3) of the
    nodal values ``w`` (n, 4) at the points of the elements, and the weights of the points."""
    n_el, nn = elements.shape
    ng = gp.shape[0]
    out = np.zeros((n_el, ng, 12))
    weights = np.zeros((n_el, ng))
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    for e in range(n_el):
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        for g in range(ng):
            ratio = _point_gradients(order, curved, gl, dev, gp[g], grad)
            weights[e, g] = gw[g] * vol * ratio
            for a in range(nn):
                node = elements[e, a]
                for i in range(4):
                    value = w[node, i]
                    for k in range(3):
                        out[e, g, 3 * i + k] += value * grad[a, k]
    return out, weights


@njit(cache=True)
def _forces(nodes, elements, order, flux, weights, gp, n_nodes, absolute=False):
    """``r_ai = sum_points w ∂_J N_a P_iJ`` and ``r_a3 = sum_points w ∂_J N_a B_J`` of the
    stresses and inductions ``flux`` (n_el, n_points, 12) at the points; with
    ``absolute``, the sums of the magnitudes of their terms."""
    n_el, nn = elements.shape
    out = np.zeros((n_nodes, 4))
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    for e in range(n_el):
        _, curved = _geometry(nodes, elements, e, x, gl, dev)
        for g in range(gp.shape[0]):
            _point_gradients(order, curved, gl, dev, gp[g], grad)
            w = weights[e, g]
            for a in range(nn):
                node = elements[e, a]
                for i in range(4):
                    s = 0.0
                    for k in range(3):
                        term = grad[a, k] * flux[e, g, 3 * i + k]
                        s += abs(term) if absolute else term
                    out[node, i] += w * s
    return out


@njit(cache=True)
def _stiffness(nodes, elements, order, tangent, weights, gp, indptr_n, indices_n, data,
               coupling):  # fmt: skip
    """The tangent ``sum_points w Bᵀ D B`` into the CSR values of the pattern of the nodes
    with four unknowns each (the displacements, the potential), and its coupling with the
    twelve mean gradients, ``sum_points w Bᵀ D`` (n_nodes, 4, 12); ``B`` maps the unknowns
    to the gradients of the points (``ℍ = -grad φ``). Serial: the elements share rows."""
    n_el, nn = elements.shape
    nd = 4
    size = nn * nd
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    ke = np.empty((size, size))
    db = np.empty((12, size))
    pos = np.empty((nn, nn), dtype=np.int64)
    for e in range(n_el):
        _, curved = _geometry(nodes, elements, e, x, gl, dev)
        ke[:, :] = 0.0
        for g in range(gp.shape[0]):
            _point_gradients(order, curved, gl, dev, gp[g], grad)
            w = weights[e, g]
            d = tangent[e, g]
            for a in range(nn):  # D B
                for i in range(4):
                    sign = -1.0 if i == 3 else 1.0
                    for p in range(12):
                        s = 0.0
                        for k in range(3):
                            s += d[p, 3 * i + k] * grad[a, k]
                        db[p, nd * a + i] = sign * s
            for a in range(nn):
                node = elements[e, a]
                for i in range(4):
                    sign = -1.0 if i == 3 else 1.0
                    row = nd * a + i
                    for col in range(size):
                        s = 0.0
                        for k in range(3):
                            s += grad[a, k] * db[3 * i + k, col]
                        ke[row, col] += w * sign * s
                    for c in range(12):
                        s = 0.0
                        for k in range(3):
                            s += grad[a, k] * d[3 * i + k, c]
                        coupling[node, i, c] += w * sign * s
        for a in range(nn):
            na = elements[e, a]
            lo = indptr_n[na]
            hi = indptr_n[na + 1]
            for b in range(nn):
                nb = elements[e, b]
                left, right = lo, hi
                while left < right:
                    mid = (left + right) // 2
                    if indices_n[mid] < nb:
                        left = mid + 1
                    else:
                        right = mid
                pos[a, b] = left - lo
        for a in range(nn):
            na = elements[e, a]
            length = indptr_n[na + 1] - indptr_n[na]
            for c in range(nd):
                start = nd * nd * indptr_n[na] + c * nd * length
                for b in range(nn):
                    p = pos[a, b]
                    for c2 in range(nd):
                        data[start + p * nd + c2] += ke[nd * a + c, nd * b + c2]


# -- the cell ----------------------------------------------------------------------------


@dataclass
class _Evaluation:
    """The state of the cell at its unknowns: its residual (reduced), the mean responses
    ``R = (P̄ upper, B̄)`` and the means of their magnitudes, the mean of all of ``P``, the
    energy; with the tangent, the reduced matrix and its couplings."""

    residual: np.ndarray
    sizes: tuple
    responses: np.ndarray
    magnitudes: np.ndarray
    stress: np.ndarray
    energy: float
    failed: bool
    matrix: sp.csr_matrix | None = None
    coupling: np.ndarray | None = None
    macro: np.ndarray | None = None


class _Cell:
    """The periodic cell of a tetrahedral mesh and the laws of its phases, in units where
    the smallest shear modulus is 1 and the field ``sqrt(G / μ0)`` is 1."""

    def __init__(self, mesh: TetMesh, materials: dict, vacuum: float):
        from morphogen.homogenization.fe import GAUSS, _expand_columns, node_pattern, periodic_map

        if not isinstance(mesh, TetMesh):
            raise TypeError("magnetoelastic: the TetMesh of a periodic cell")
        phases = np.unique(mesh.phase)
        missing = [int(p) for p in phases if int(p) not in materials]
        if missing:
            raise ValueError(f"no material for phase(s) {missing}")
        covered = float(np.abs(mesh.volumes()).sum()) / mesh.box_volume
        if covered < 1.0 - 1e-9:
            raise ValueError("magnetoelastic: a mesh of the whole box (mesh the pores as a "
                             "very soft phase)")  # fmt: skip
        self.vacuum = float(vacuum)
        self.laws = {int(p): _phase(materials[int(p)], self.vacuum) for p in phases}
        shears = [materials[int(p)].moduli()[1] for p in phases]
        self.stress_unit = float(min(shears))
        self.field_unit = math.sqrt(self.stress_unit / self.vacuum)
        self.mesh = mesh
        self.nodes = np.ascontiguousarray(mesh.nodes, dtype=float)
        self.elements = np.ascontiguousarray(mesh.elements, dtype=np.int64)
        self.order = int(mesh.order)
        self.gp, self.gw = GAUSS[self.order]
        self.n_nodes = int(mesh.n_nodes)
        self.volume = float(mesh.box_volume)
        self.phase = np.asarray(mesh.phase)
        self.groups = {p: np.flatnonzero(self.phase == p) for p in self.laws}
        t_nodes, _, counts = periodic_map(mesh)
        if counts["interpolated"]:
            raise ValueError("magnetoelastic: a periodic mesh whose opposite faces match "
                             "(conforming_mesh(..., periodic=True))")  # fmt: skip
        t = sp.kron(t_nodes, sp.identity(4), format="csr")
        self.t = t[:, 4:].tocsr()  # (the translations and the constant of the potential)
        self.potential = np.arange(self.t.shape[1]) % 4 == 3  # (its rows of the potential)
        self.indptr_n, self.indices_n = node_pattern(self.elements, self.n_nodes)
        self.indices = _expand_columns(self.indptr_n, self.indices_n, 4)
        lengths = np.repeat(np.diff(self.indptr_n) * 4, 4)
        self.indptr = np.zeros(4 * self.n_nodes + 1, dtype=np.int64)
        np.cumsum(lengths, out=self.indptr[1:])
        # the round-off of the forces: the stresses of the laws, from C = I + 2E, are within
        # about the epsilon of the machine times their shear moduli
        modulus = np.zeros((mesh.n_elements, self.gp.shape[0], 12))
        for p, rows in self.groups.items():
            modulus[rows, :, :9] = materials[p].moduli()[1] / self.stress_unit
        _, weights = _gradients(self.nodes, self.elements, self.order,
                                np.zeros((self.n_nodes, 4)), self.gp, self.gw)  # fmt: skip
        floor = _forces(self.nodes, self.elements, self.order, modulus, weights, self.gp,
                        self.n_nodes, True)  # fmt: skip
        floor = self.t.T @ floor.ravel()
        self.floor = 1e3 * np.finfo(float).eps * float(np.linalg.norm(floor[~self.potential]))
        # and of the mean stresses (that of their points, over the cell)
        mean = float((modulus[:, :, 0] * weights).sum()) / self.volume
        self.response_floor = np.concatenate([np.full(6, 1e3 * np.finfo(float).eps * mean),
                                              np.zeros(3)])  # fmt: skip

    @property
    def size(self) -> int:
        return int(self.t.shape[1])

    def physical(self, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mean gradient ``F̄`` and field ``ℍ̄`` (SI) of the macroscopic unknowns."""
        f = np.eye(3)
        for c, (i, j) in enumerate(UPPER):
            f[i, j] += m[c]
        return f, self.field_unit * np.asarray(m[6:], dtype=float)

    def evaluate(self, x: np.ndarray, m: np.ndarray, tangent: bool) -> _Evaluation:
        """The cell at the reduced unknowns ``x`` (the fluctuations of the displacements and
        of the potential) and the macroscopic ones ``m`` (``F̄ - I`` upper, ``ℍ̄``); its
        elements by chunks (the Hessians of their points are not all kept)."""
        w = np.ascontiguousarray((self.t @ x).reshape(self.n_nodes, 4))
        mean = np.zeros(12)
        mean[_FLAT] = m[:6]
        mean[9:] = -np.asarray(m[6:])  # (ℍ = ℍ̄ - grad φ: the sign of the potential's part)
        gs, hs = self.stress_unit, self.field_unit
        scale = np.concatenate([np.full(9, 1.0 / gs), np.full(3, hs / gs)])
        square = scale[:, None] * scale[None, :] * gs
        forces = np.zeros((self.n_nodes, 4))
        magnitude = np.zeros((self.n_nodes, 4))
        sums, absolute, energy, failed = np.zeros(12), np.zeros(12), 0.0, False
        if tangent:
            data = np.zeros(16 * self.indptr_n[-1])
            coupling = np.zeros((self.n_nodes, 4, 12))
            macro = np.zeros((12, 12))
        n_el = self.elements.shape[0]
        for lo in range(0, n_el, _ELEMENTS):
            chunk = slice(lo, min(lo + _ELEMENTS, n_el))
            elements = self.elements[chunk]
            grads, weights = _gradients(self.nodes, elements, self.order, w, self.gp, self.gw)
            grads += mean
            ne, ng = weights.shape
            flux = np.zeros((ne, ng, 12))
            hessian = np.zeros((ne, ng, 12, 12)) if tangent else None
            phase = self.phase[chunk]
            for p, law in self.laws.items():
                rows = np.flatnonzero(phase == p)
                if not rows.size:
                    continue
                g = grads[rows].reshape(-1, 12)
                wts = weights[rows].ravel()
                out_flux = np.empty((g.shape[0], 12))
                out_tan = np.empty((g.shape[0], 12, 12)) if tangent else None
                for a in range(0, g.shape[0], _CHUNK):
                    sl = slice(a, min(a + _CHUNK, g.shape[0]))
                    omega, pk1, b, d = _respond(law, g[sl, :9].reshape(-1, 3, 3),
                                                -hs * g[sl, 9:], self.vacuum)  # fmt: skip
                    energy += float(wts[sl] @ omega) / gs
                    out_flux[sl, :9] = pk1
                    out_flux[sl, 9:] = b
                    if tangent:
                        out_tan[sl] = d * square
                flux[rows] = (out_flux * scale).reshape(rows.size, ng, 12)
                if tangent:
                    hessian[rows] = out_tan.reshape(rows.size, ng, 12, 12)
            if not np.all(np.isfinite(flux)) or (tangent and not np.all(np.isfinite(hessian))):
                failed = True
                break
            args = (self.nodes, elements, self.order, flux, weights, self.gp, self.n_nodes)
            forces += _forces(*args)
            magnitude += _forces(*args, True)
            sums += (flux * weights[:, :, None]).sum(axis=(0, 1))
            absolute += (np.abs(flux) * weights[:, :, None]).sum(axis=(0, 1))
            if tangent:
                _stiffness(self.nodes, elements, self.order, hessian, weights, self.gp,
                           self.indptr_n, self.indices_n, data, coupling)  # fmt: skip
                macro += (hessian * weights[:, :, None, None]).sum(axis=(0, 1))
        reduced = self.t.T @ forces.ravel()
        size_red = self.t.T @ magnitude.ravel()
        kind = self.potential
        sizes = (float(np.linalg.norm(size_red[~kind])), float(np.linalg.norm(size_red[kind])),
                 kind)  # fmt: skip
        sums /= self.volume
        absolute /= self.volume
        out = _Evaluation(reduced, sizes, np.concatenate([sums[_FLAT], sums[9:]]),
                          np.concatenate([absolute[_FLAT], absolute[9:]]), sums[:9].copy(),
                          energy / self.volume, failed)  # fmt: skip
        if tangent and not failed:
            n = 4 * self.n_nodes
            matrix = sp.csr_matrix((data, self.indices, self.indptr), shape=(n, n))
            out.matrix = (self.t.T @ matrix @ self.t).tocsr()
            out.coupling = np.asarray(self.t.T @ coupling.reshape(n, 12)[:, _MACRO])
            out.macro = macro[np.ix_(_MACRO, _MACRO)]
        return out


class _Linear:
    """The solves with a reduced tangent of the cell: its factorization (the ordering of
    the minimum degree of its symmetric pattern)."""

    def __init__(self, matrix):
        self.lu = spla.splu(sp.csc_matrix(matrix), permc_spec="MMD_AT_PLUS_A",
                            options={"SymmetricMode": True})  # fmt: skip

    def solve(self, rhs) -> np.ndarray:
        return self.lu.solve(np.asarray(rhs, dtype=float))


# -- the macroscopic equations -----------------------------------------------------------


class _Controls:
    """Each macroscopic component prescribed (``kinematic``: ``F̄ - I``, ``ℍ̄``) or its
    conjugate (``P̄``, ``B̄``): the equations ``M_c - load_c`` or ``R_c - load_c``."""

    def __init__(self, kinematic):
        self.kinematic = np.asarray(kinematic, dtype=bool)

    def __call__(self, load):
        load = np.asarray(load, dtype=float)

        def equations(m, r):
            return np.where(self.kinematic, m, r) - load

        return equations


class _Specimen:
    """A free specimen in the applied field ``load[0]`` along the third axis (a rod along
    it or a film across it), plus the Cauchy stresses ``load[1:7]`` (11, 22, 33, 23, 13, 12)
    of a mechanical load, those of the components ``held`` replaced by their gradients
    (``load[7:]``); in the units of the cell, where ``μ0 = 1`` (``B̂ = B / (μ0 H_u)``)."""

    def __init__(self, kind: str, held=()):
        if kind not in SPECIMENS:
            raise ValueError(f"specimen: one of {SPECIMENS}, got {kind!r}")
        self.kind = kind
        self.held = tuple(int(c) for c in held)

    def __call__(self, load):
        load = np.asarray(load, dtype=float)
        applied, extra = load[0], load[1:7]
        held = load[7:]

        def equations(m, r):
            f = np.eye(3)
            for c, (i, j) in enumerate(UPPER):
                f[i, j] += m[c]
            field, flux = m[6:], r[6:]
            jac = f[0, 0] * f[1, 1] * f[2, 2]
            h3 = field[2] / f[2, 2]  # (F̄⁻ᵀ is lower triangular)
            b3 = f[2, 2] * flux[2] / jac
            if self.kind == "rod":
                across = -0.5 * h3 * h3
                along = h3 * b3 - 0.5 * h3 * h3
                magnetic = field[2] - applied * f[2, 2]
            else:
                across = 0.5 * b3 * b3 - b3 * h3
                along = 0.5 * b3 * b3
                magnetic = flux[2] - applied * f[0, 0] * f[1, 1]
            sigma = np.diag([across, across, along]) + _symmetric(extra)
            target = jac * sigma @ np.linalg.inv(f).T  # (the nominal stress)
            out = np.empty(9)
            for c, (i, j) in enumerate(UPPER):
                out[c] = r[c] - target[i, j]
            for k, c in enumerate(self.held):
                out[c] = m[c] - held[k]
            out[6], out[7], out[8] = field[0], field[1], magnetic
            return out

        return equations


def _symmetric(v) -> np.ndarray:
    """The symmetric tensor of six components 11, 22, 33, 23, 13, 12."""
    a, b, c, d, e, f = (float(x) for x in v)
    return np.array([[a, f, e], [f, b, d], [e, d, c]])


def _turned(mesh: TetMesh, axis: int) -> TetMesh:
    """The mesh in the axes turned (a cyclic permutation, a rotation) so that ``axis``
    becomes the third."""
    if axis not in (0, 1, 2):
        raise ValueError(f"axis: 0, 1 or 2, got {axis!r}")
    if axis == 2:
        return mesh
    order = [(axis + 1) % 3, (axis + 2) % 3, axis]
    return dataclasses.replace(mesh, nodes=mesh.nodes[:, order], lower=mesh.lower[order],
                               upper=mesh.upper[order])  # fmt: skip


def _jacobians(equations, m, r) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The equations at ``(m, r)`` and their derivatives with respect to both (central
    differences: the equations are rational functions of a few numbers)."""
    g = np.asarray(equations(m, r), dtype=float)
    out = []
    for x, other, first in ((m, r, True), (r, m, False)):
        jac = np.empty((g.size, x.size))
        for k in range(x.size):
            step = 1e-6 * (1.0 + abs(x[k]))
            up, down = x.copy(), x.copy()
            up[k] += step
            down[k] -= step
            gu = equations(up, other) if first else equations(other, up)
            gd = equations(down, other) if first else equations(other, down)
            jac[:, k] = (np.asarray(gu) - np.asarray(gd)) / (2.0 * step)
        out.append(jac)
    return g, out[0], out[1]


# -- Newton's method ---------------------------------------------------------------------


@dataclass
class _State:
    """A converged state of the cell: its unknowns, its load, its evaluation (with the
    tangent), a factorization of a tangent near it (that of the state itself once the
    Hessian of the effective energy is computed) and that Hessian."""

    x: np.ndarray
    m: np.ndarray
    load: np.ndarray
    evaluation: _Evaluation
    iterations: int = 0
    linear: _Linear | None = None
    hessian: np.ndarray | None = None


def _merit(ev: _Evaluation, g: np.ndarray, scales) -> float:
    su, sp_, size_g, kind = scales
    r = ev.residual
    out = (np.linalg.norm(r[~kind]) / su) ** 2 if su > 0 else 0.0
    out += (np.linalg.norm(r[kind]) / sp_) ** 2 if sp_ > 0 else 0.0
    return float(out + np.sum((g / size_g) ** 2))


def _converged(ev: _Evaluation, g: np.ndarray, scales, tol: float, floor: float,
               g_floor: np.ndarray) -> bool:  # fmt: skip
    """Whether the residuals are ``tol`` times the sizes of their parts, or within the
    round-off of the stresses (``floor``, ``g_floor``)."""
    su, sp_, size_g, kind = scales
    r = ev.residual
    return bool(np.linalg.norm(r[~kind]) <= tol * su + floor
                and np.linalg.norm(r[kind]) <= tol * sp_
                and np.all(np.abs(g) <= tol * size_g + g_floor))  # fmt: skip


def _newton(cell: _Cell, equations, state: _State, load, tol: float, maxiter: int):
    """Newton's method on the fluctuations and the macroscopic unknowns at once, from
    ``state``, for the equations of ``load``; None where it fails (an element turned
    inside out, a step that does not lower the residual, no convergence). The macroscopic
    unknowns by the Schur complement of the fluctuations. A factorization serves while
    the residual falls fast (a chord method: that of the state, then of the iterates
    where the residual falls by less than five times per iteration)."""
    x, m = state.x.copy(), state.m.copy()
    ev = state.evaluation
    if ev.matrix is None:
        ev = cell.evaluate(x, m, True)
    if ev.failed:
        return None
    linear, fresh = state.linear, False
    weight = _SIGN / cell.volume
    g, gm, gr = _jacobians(equations, m, ev.responses)
    for it in range(maxiter + 1):
        # (the sizes of the parts of the residuals at this iterate)
        size_g = np.abs(gm) @ np.abs(m) + np.abs(gr) @ ev.magnitudes + 1e-14
        scales = (ev.sizes[0], ev.sizes[1], size_g, ev.sizes[2])
        if _converged(ev, g, scales, tol, cell.floor, np.abs(gr) @ cell.response_floor):
            return _State(x, m, np.asarray(load, dtype=float), ev, it, linear)
        if it == maxiter:
            return None
        start = _merit(ev, g, scales)
        while True:
            try:
                if linear is None:
                    linear, fresh = _Linear(ev.matrix), True
                z = linear.solve(ev.residual)
                columns = linear.solve(ev.coupling)
                schur = ev.macro - ev.coupling.T @ columns
                a = gm + gr @ (weight[:, None] * schur)
                dm = np.linalg.solve(a, -g + gr @ (weight * (ev.coupling.T @ z)))
            except (RuntimeError, np.linalg.LinAlgError):  # (a singular tangent)
                return None
            dx = -z - columns @ dm
            alpha = 1.0
            while alpha >= 1e-3:
                trial = cell.evaluate(x + alpha * dx, m + alpha * dm, False)
                if not trial.failed:
                    gt = np.asarray(equations(m + alpha * dm, trial.responses))
                    merit = _merit(trial, gt, scales)
                    if merit <= (1.0 - 1e-4 * alpha) * start:
                        break
                alpha *= 0.5
            if alpha >= 1e-3:
                break
            if fresh:
                return None
            linear = None  # (the factorization of an earlier tangent: that of this one)
        x, m = x + alpha * dx, m + alpha * dm
        ev = cell.evaluate(x, m, True)
        if ev.failed:
            return None
        g, gm, gr = _jacobians(equations, m, ev.responses)
        if merit > start / 25.0:  # (the residual falls by less than five times)
            linear = None
        fresh = False
    return None


def _advance(cell, make, state: _State, load, tol, maxiter, depth: int = 0) -> _State:
    """The state at ``load`` from ``state``, the step divided in two where Newton's method
    fails."""
    checkpoint()
    out = _newton(cell, make(load), state, load, tol, maxiter)
    if out is not None:
        return out
    if depth >= 12:
        raise RuntimeError("magnetoelastic: Newton's method did not converge (an instability "
                           "of the cell, or a load beyond its reach)")  # fmt: skip
    middle = 0.5 * (state.load + np.asarray(load, dtype=float))
    half = _advance(cell, make, state, middle, tol, maxiter, depth + 1)
    return _advance(cell, make, half, load, tol, maxiter, depth + 1)


def _hessian(cell: _Cell, state: _State) -> np.ndarray:
    """The Hessian (9 x 9, the units of the cell) of the effective energy at a state: the
    Schur complement of the fluctuations in that of the cell, over its volume (kept in
    the state, with the factorization of its tangent, for the next step)."""
    if state.hessian is None:
        ev = state.evaluation
        if ev.matrix is None:
            ev = state.evaluation = cell.evaluate(state.x, state.m, True)
        state.linear = _Linear(ev.matrix)
        schur = ev.macro - ev.coupling.T @ state.linear.solve(ev.coupling)
        state.hessian = 0.5 * (schur + schur.T) / cell.volume
    return state.hessian


# -- the paths ---------------------------------------------------------------------------


@dataclass
class MagnetoelasticPath:
    """The responses of a periodic cell along a magnetoelastic loading (SI units): at
    each step, the mean ``gradients`` ``F̄`` (n, 3, 3; upper triangular), the mean total
    first Piola-Kirchhoff ``stresses`` ``P̄`` (n, 3, 3), the mean Lagrangian ``fields``
    ``ℍ̄`` and ``inductions`` ``B̄`` (n, 3), the effective ``energies`` ``Ω̄`` (n; NaN with
    viscoelastic phases), and the derivatives of the effective energy: the ``stiffness``
    ``∂P̄/∂F̄`` at a fixed field (n, 6, 6; the components 11, 22, 33, 23, 13, 12), the
    ``coupling`` ``∂P̄/∂ℍ̄ = -∂B̄/∂F̄`` (n, 6, 3) and the ``permeability`` ``∂B̄/∂ℍ̄`` at a
    fixed gradient (n, 3, 3); ``applied``: the applied fields of a specimen, the Newton
    ``iterations`` of each step."""

    gradients: np.ndarray
    stresses: np.ndarray
    fields: np.ndarray
    inductions: np.ndarray
    energies: np.ndarray
    stiffness: np.ndarray
    coupling: np.ndarray
    permeability: np.ndarray
    iterations: np.ndarray
    applied: np.ndarray | None = None
    vacuum: float = MU0

    @property
    def jacobians(self) -> np.ndarray:
        return np.linalg.det(self.gradients)

    @property
    def cauchy(self) -> np.ndarray:
        """The mean total Cauchy stresses ``P̄ F̄ᵀ / J̄`` (n, 3, 3)."""
        return self.stresses @ np.swapaxes(self.gradients, 1, 2) / self.jacobians[:, None, None]

    @property
    def eulerian_fields(self) -> np.ndarray:
        """The mean fields ``h̄ = F̄⁻ᵀ ℍ̄`` where the cell has gone (n, 3)."""
        return np.einsum("nji,nj->ni", np.linalg.inv(self.gradients), self.fields)

    @property
    def eulerian_inductions(self) -> np.ndarray:
        """The mean inductions ``b̄ = F̄ B̄ / J̄`` (n, 3)."""
        return np.einsum("nij,nj->ni", self.gradients, self.inductions) / self.jacobians[:, None]

    @property
    def magnetizations(self) -> np.ndarray:
        """``b̄ / μ0 - h̄`` (n, 3)."""
        return self.eulerian_inductions / self.vacuum - self.eulerian_fields

    @property
    def stretches(self) -> np.ndarray:
        """The stretches of the cell along its axes, the diagonal of ``F̄`` (n, 3)."""
        return np.einsum("nii->ni", self.gradients)

    def entries(self) -> dict[str, float]:
        """Scalar entries of the path of a specimen (:func:`entry_names`), the fields
        numbered from 1: the strains along the field and across it (the stretches minus
        one, the mean of the two across) and the magnetization along the field."""
        if self.applied is None:
            raise ValueError("entries: those of the path of a specimen (magnetostriction)")
        stretch, out = self.stretches, {}
        for k in range(len(stretch)):
            out[f"strain_along_{k + 1}"] = float(stretch[k, 2] - 1.0)
            out[f"strain_across_{k + 1}"] = float(0.5 * (stretch[k, 0] + stretch[k, 1]) - 1.0)
            out[f"magnetization_{k + 1}"] = float(self.magnetizations[k, 2])
        return out

    def to_dict(self) -> dict:
        out = {name: np.asarray(getattr(self, name)).tolist()
               for name in ("gradients", "stresses", "fields", "inductions", "energies",
                            "stiffness", "coupling", "permeability", "iterations")}  # fmt: skip
        if self.applied is not None:
            out["applied"] = np.asarray(self.applied).tolist()
            out.update(self.entries())
        return out


def _run(cell: _Cell, make, loads, tol: float, maxiter: int):
    """The states of the cell at the loads in turn, from the natural state."""
    loads = np.atleast_2d(np.asarray(loads, dtype=float))
    zero = np.zeros(cell.size)
    m0 = np.zeros(9)
    state = _State(zero, m0, np.zeros(loads.shape[1]), cell.evaluate(zero, m0, True))
    states = []
    for k, load in enumerate(loads):
        stopping.step(k / len(loads), f"step {k + 1} of {len(loads)}")
        state = _advance(cell, make, state, load, tol, maxiter)
        _hessian(cell, state)  # (and the factorization of its tangent for the next step)
        states.append(state)
    return states


def _path(cell: _Cell, states, applied=None) -> MagnetoelasticPath:
    n = len(states)
    gs, hs, mu0 = cell.stress_unit, cell.field_unit, cell.vacuum
    grads, stresses = np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    fields, flux, energies = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
    stiffness, coupling = np.zeros((n, 6, 6)), np.zeros((n, 6, 3))
    permeability = np.zeros((n, 3, 3))
    iterations = np.zeros(n, dtype=int)
    for k, state in enumerate(states):
        f, field = cell.physical(state.m)
        grads[k], fields[k] = f, field
        stresses[k] = gs * state.evaluation.stress.reshape(3, 3)
        flux[k] = mu0 * hs * state.evaluation.responses[6:]
        energies[k] = gs * state.evaluation.energy
        h = _hessian(cell, state)
        stiffness[k] = gs * h[:6, :6]
        coupling[k] = gs / hs * h[:6, 6:]
        permeability[k] = -gs / hs**2 * h[6:, 6:]
        iterations[k] = state.iterations
    values = None if applied is None else np.asarray(applied, dtype=float)
    return MagnetoelasticPath(grads, stresses, fields, flux, energies, stiffness, coupling,
                              permeability, iterations, values, mu0)  # fmt: skip


def magnetoelastic_response(mesh: TetMesh, materials: dict, gradients, fields, *,
                            stresses=None, inductions=None, vacuum: float = MU0,
                            tol: float = 1e-9,
                            maxiter: int = 25) -> MagnetoelasticPath:  # fmt: skip
    """The responses of the periodic cell of a tetrahedral mesh (its elements over the
    whole box) to the steps of a magnetoelastic loading, in turn from the natural state:
    ``gradients`` (n x 6), the components 11, 22, 33, 23, 13, 12 of the mean displacement
    gradient ``F̄ - I`` (upper triangular), NaN where the nominal stress is prescribed
    instead (``stresses``, n x 6, zero by default), and ``fields`` (n x 3), the mean
    Lagrangian field ``ℍ̄`` (A/m), NaN where the induction is prescribed instead
    (``inductions``, n x 3, zero by default); each component of the same kind at every
    step. The phases: elastic, hyperelastic or viscoelastic (relaxed), linearly magnetic
    (``permeability``; nonmagnetic: vacuum) or saturating (``magnetization``). Newton's
    method on the saddle point of the cell, the steps divided where it fails, until the
    residuals are ``tol`` times the size of their parts (the factorizations of the
    tangents of the cell). :class:`MagnetoelasticPath`."""
    cell = _Cell(mesh, materials, vacuum)
    grads = np.atleast_2d(np.asarray(gradients, dtype=float))
    field = np.atleast_2d(np.asarray(fields, dtype=float))
    if grads.shape[1] != 6 or field.shape[1] != 3 or len(grads) != len(field):
        raise ValueError("gradients (n x 6) and fields (n x 3): one row of each per step")
    stress = np.zeros_like(grads) if stresses is None else np.atleast_2d(stresses).astype(float)
    flux = np.zeros_like(field) if inductions is None else np.atleast_2d(inductions).astype(float)
    if stress.shape != grads.shape or flux.shape != field.shape:
        raise ValueError("stresses (n x 6) and inductions (n x 3): one row of each per step")
    kinematic = np.concatenate([~np.isnan(grads), ~np.isnan(field)], axis=1)
    if np.any(kinematic != kinematic[0]):
        raise ValueError("each component prescribed (or free) at every step")
    gs, hs = cell.stress_unit, cell.field_unit
    loads = np.where(kinematic, np.concatenate([grads, field / hs], axis=1),
                     np.concatenate([stress / gs, flux / (cell.vacuum * hs)], axis=1))  # fmt: skip
    states = _run(cell, _Controls(kinematic[0]), loads, tol, maxiter)
    return _path(cell, states)


def magnetostriction(mesh: TetMesh, materials: dict, applied, *, specimen: str = "rod",
                     axis: int = 2, vacuum: float = MU0, tol: float = 1e-9,
                     maxiter: int = 25) -> MagnetoelasticPath:  # fmt: skip
    """The magnetostriction of the material of a periodic cell: the strains of a free
    ``specimen`` of it in the ``applied`` fields (n, A/m, in turn from none) along its
    ``axis``: a long ``"rod"`` along the field (the field inside that applied) or a
    ``"film"`` across it (the induction inside ``μ0 H0``), loaded by the field alone (the
    module). :class:`MagnetoelasticPath` (its ``stretches``, the magnetostriction), in the
    axes of the cell turned so that the field is along the third (a cyclic permutation:
    ``axis`` 0 puts x, y, z at z, x, y)."""
    cell = _Cell(_turned(mesh, axis), materials, vacuum)
    values = np.asarray(applied, dtype=float).ravel()
    loads = np.zeros((values.size, 7))
    loads[:, 0] = values / cell.field_unit
    states = _run(cell, _Specimen(specimen), loads, tol, maxiter)
    return _path(cell, states, values)


@dataclass
class FieldStiffening:
    """The stiffening of a material in the ``applied`` fields (A/m): the incremental
    ``modulus`` of its ``test`` at each (the shear modulus of the film bonded between the
    plates of a rheometer and sheared, ``dσ̄13/dγ``; Young's modulus of the free rod
    stretched along the field, ``dσ̄33/d ln λ``), the ``normal`` stresses on the plates
    (``σ̄33``, shear) or the stretches of the rod (tension), and the :class:`MagnetoelasticPath`
    of its states. ``relative``: the modulus over that without a field, minus one (the
    magnetorheological effect)."""

    test: str
    applied: np.ndarray
    modulus: np.ndarray
    natural: float
    path: MagnetoelasticPath

    @property
    def relative(self) -> np.ndarray:
        return self.modulus / self.natural - 1.0

    def entries(self) -> dict[str, float]:
        """Scalar entries (:func:`entry_names`): the modulus without a field
        (``shear_modulus``, or ``youngs_modulus`` of the tension) and, the fields numbered
        from 1, the modulus, its relative change and the normal stress on the plates
        (shear) or the stretch of the rod (tension)."""
        name = "shear_modulus" if self.test == "shear" else "youngs_modulus"
        out = {name: float(self.natural)}
        for k in range(len(self.applied)):
            out[f"{name}_{k + 1}"] = float(self.modulus[k])
            out[f"relative_{k + 1}"] = float(self.relative[k])
            if self.test == "shear":
                out[f"normal_stress_{k + 1}"] = float(self.path.cauchy[k, 2, 2])
            else:
                out[f"stretch_{k + 1}"] = float(self.path.stretches[k, 2])
        return out

    def to_dict(self) -> dict:
        return {"test": self.test, "applied": self.applied.tolist(),
                "modulus": self.modulus.tolist(), "relative": self.relative.tolist(),
                **self.entries()}  # fmt: skip


def entry_names(prop: str, count: int, test: str = "shear") -> tuple[str, ...]:
    """The names of the scalar entries of the property ``prop`` (``magnetostriction``,
    ``field_stiffening`` of the ``test``) at ``count`` applied fields."""
    names = []
    if prop == "magnetostriction":
        for k in range(1, int(count) + 1):
            names += [f"strain_along_{k}", f"strain_across_{k}", f"magnetization_{k}"]
        return tuple(names)
    if prop != "field_stiffening":
        raise ValueError(f"entry_names: magnetostriction or field_stiffening, got {prop!r}")
    name = "shear_modulus" if test == "shear" else "youngs_modulus"
    last = "normal_stress" if test == "shear" else "stretch"
    names.append(name)
    for k in range(1, int(count) + 1):
        names += [f"{name}_{k}", f"relative_{k}", f"{last}_{k}"]
    return tuple(names)


def field_axis(fields) -> tuple[int, np.ndarray]:
    """The axis of applied fields (n x 3) all along the same axis, and their components
    along it."""
    fields = np.atleast_2d(np.asarray(fields, dtype=float))
    if fields.ndim != 2 or fields.shape[1] != 3 or not len(fields):
        raise ValueError("applied fields: vectors of three components")
    along = np.abs(fields) > 0
    axes = {int(np.flatnonzero(row)[0]) for row in along if row.sum() == 1}
    if len(axes) != 1 or np.any(along.sum(axis=1) != 1):
        raise ValueError("magnetostriction and field_stiffening: applied fields along one axis "
                         "of the cell (x, y or z), not zero")  # fmt: skip
    axis = axes.pop()
    return axis, fields[:, axis].copy()


def _incremental(cell: _Cell, make, state: _State, unit: int, output) -> float:
    """The derivative of ``output(m, r)`` with respect to the component ``unit`` of the
    load, at a state (the linearized equations of the cell and of the load)."""
    hessian = _hessian(cell, state) * cell.volume
    m, r = state.m, state.evaluation.responses
    load = state.load
    equations = make(load)
    _, gm, gr = _jacobians(equations, m, r)
    step = 1e-6 * (1.0 + abs(load[unit]))
    up, down = load.copy(), load.copy()
    up[unit] += step
    down[unit] -= step
    dg = (np.asarray(make(up)(m, r)) - np.asarray(make(down)(m, r))) / (2.0 * step)
    weight = _SIGN / cell.volume
    a = gm + gr @ (weight[:, None] * hessian)
    dm = np.linalg.solve(a, -dg)
    dr = weight * (hessian @ dm)
    _, om, orr = _jacobians(lambda mm, rr: np.atleast_1d(output(mm, rr)), m, r)
    return float((om @ dm + orr @ dr)[0])


def field_stiffening(mesh: TetMesh, materials: dict, applied, *, test: str = "shear",
                     axis: int = 2, vacuum: float = MU0, tol: float = 1e-9,
                     maxiter: int = 25) -> FieldStiffening:  # fmt: skip
    """The stiffening of the material of a periodic cell in the ``applied`` fields (n,
    A/m, in turn from none) along its ``axis``, by the ``test``: ``"shear"``, the film
    bonded between the plates of a rheometer (``F̄ = I``, the induction ``μ0 H0`` across
    it), the modulus ``dσ̄13/dγ`` of a simple shear in its plane (the axes turned as by
    :func:`magnetostriction`: the field along the third); ``"tension"``, the free rod along
    the field, the modulus ``dσ̄33/d ln λ`` of a stretch along it (its sides and the field
    held). :class:`FieldStiffening`."""
    if test not in TESTS:
        raise ValueError(f"test: one of {TESTS}, got {test!r}")
    cell = _Cell(_turned(mesh, axis), materials, vacuum)
    values = np.asarray(applied, dtype=float).ravel()
    gs, hs = cell.stress_unit, cell.field_unit
    if test == "shear":
        kinematic = np.array([True] * 8 + [False])
        make = _Controls(kinematic)
        loads = np.zeros((values.size, 9))
        loads[:, 8] = values / hs  # (B̄3 = μ0 H0: the units of the cell, μ0 H_u)
        unit = 4  # (γ = H̄13)

        def output(m, r):
            return r[4]  # (P̄13 = σ̄13 at F̄ = I)

    else:
        make = _Specimen("rod")
        loads = np.zeros((values.size, 7))
        loads[:, 0] = values / hs
        unit = 3  # (an axial Cauchy stress over the free rod)

        def output(m, r):
            return math.log(1.0 + m[2])

    states = _run(cell, make, loads, tol, maxiter)
    path = _path(cell, states, values)
    natural_state = _run(cell, make, np.zeros((1, loads.shape[1])), tol, maxiter)[0]
    if test == "shear":
        moduli = np.array([gs * _incremental(cell, make, s, unit, output) for s in states])
        natural = gs * _incremental(cell, make, natural_state, unit, output)
        modulus = moduli
    else:
        moduli = np.array([gs / _incremental(cell, make, s, unit, output) for s in states])
        natural = gs / _incremental(cell, make, natural_state, unit, output)
        modulus = moduli
    return FieldStiffening(test, values, modulus, float(natural), path)


# -- layers ------------------------------------------------------------------------------


def magnetoelastic_laminate(materials, fractions, gradient, field, *, normal: int = 2,
                            vacuum: float = MU0, tol: float = 1e-14) -> tuple:  # fmt: skip
    """The exact response of layers of ``materials`` (two, a list of
    :class:`~morphogen.homogenization.materials.Material`) of volume ``fractions`` normal
    to the axis ``normal``, at the mean gradient ``gradient`` (3 x 3) and Lagrangian field
    ``field`` (3, A/m): each layer uniform, ``F_r = F̄ + a_r ⊗ N`` and ``ℍ_r = ℍ̄ - c_r N``
    (the means of ``a_r`` and ``c_r`` zero), the traction ``P N`` and the normal induction
    ``B·N`` the same in both (Newton's method on ``a_1``, ``c_1``). Returns the mean total
    stress ``P̄`` (3 x 3) and induction ``B̄`` (3)."""
    laws = [_phase(m, vacuum) for m in materials]
    f1, f2 = (float(x) for x in fractions)
    if len(laws) != 2 or not math.isclose(f1 + f2, 1.0, rel_tol=1e-12):
        raise ValueError("magnetoelastic_laminate: two materials whose fractions sum to 1")
    fbar = np.asarray(gradient, dtype=float).reshape(3, 3)
    hbar_grad = fbar - np.eye(3)
    hbar = np.asarray(field, dtype=float).reshape(3)
    nvec = np.eye(3)[normal]
    scale_p = max(float(min(m.moduli()[1] for m in materials)), 1e-300)
    scale_h = math.sqrt(scale_p / vacuum)
    unknown = np.zeros(4)  # (a_1 per unit gradient, c_1 per unit field)

    def layers(x):
        a1, c1 = x[:3], x[3] * scale_h
        out = []
        for law, sign in ((laws[0], 1.0), (laws[1], -f1 / f2)):
            hg = hbar_grad + sign * np.outer(a1, nvec)
            h = hbar - sign * c1 * nvec
            _, p, b, d = _respond(law, hg[None], h[None], vacuum)
            out.append((p[0].reshape(3, 3), b[0], d[0]))
        return out

    def residuals(x):
        (p1, b1, d1), (p2, b2, d2) = layers(x)
        residual = np.concatenate([(p1 - p2) @ nvec / scale_p,
                                   [(b1 - b2) @ nvec / (vacuum * scale_h)]])  # fmt: skip
        size = max((np.abs(p1).max() + np.abs(p2).max()) / scale_p,
                   (np.abs(b1).max() + np.abs(b2).max()) / (vacuum * scale_h))  # fmt: skip
        return residual, size, d1, d2

    residual, size, d1, d2 = residuals(unknown)
    for _ in range(100):
        if np.all(np.abs(residual) <= tol * size):
            break
        jac = np.zeros((4, 4))
        for d, sign, sign_out in ((d1, 1.0, 1.0), (d2, -f1 / f2, -1.0)):
            dff = d[:9, :9].reshape(3, 3, 3, 3)
            dfh = d[:9, 9:].reshape(3, 3, 3)
            dhh = d[9:, 9:]
            # dF = sign da ⊗ N, dℍ = -sign dc N (dc in units of scale_h)
            across = np.einsum("ijm,j,m->i", dfh, nvec, nvec)
            jac[:3, :3] += sign_out * sign * np.einsum("ijkl,j,l->ik", dff, nvec, nvec) / scale_p
            jac[:3, 3] -= sign_out * sign * scale_h * across / scale_p
            # B = -dΩ/dℍ: dB = -(dhf dF + dhh dℍ)
            jac[3, :3] -= sign_out * sign * across / (vacuum * scale_h)
            jac[3, 3] += sign_out * sign * (nvec @ dhh @ nvec) / vacuum
        step = np.linalg.solve(jac, residual)
        alpha = 1.0
        while True:  # (a line search on the residual)
            trial = residuals(unknown - alpha * step)
            if np.linalg.norm(trial[0]) < np.linalg.norm(residual) or alpha < 1e-4:
                break
            alpha *= 0.5
        unknown = unknown - alpha * step
        residual, size, d1, d2 = trial
        if np.abs(alpha * step).max() <= 1e-15 * (1.0 + np.abs(unknown).max()):
            break  # (no change left but the round-off)
    else:
        raise RuntimeError("magnetoelastic_laminate: Newton's method did not converge")
    (p1, b1, _), (p2, b2, _) = layers(unknown)
    return f1 * p1 + f2 * p2, f1 * b1 + f2 * b2
