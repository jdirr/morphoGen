"""The linear elastic static analysis of a part (:class:`StructuralProblem`): its
tetrahedral mesh (:func:`morphogen.io.cad.mesh_cad`), the homogenized behaviour of each of
its solids (:class:`~morphogen.structures.material.EffectiveMaterial`) and its conditions
(:mod:`morphogen.structures.conditions`).

**Equations.** The displacement ``u`` minimizes ``½ uᵀ K u - fᵀ u`` over the fields that
take the values prescribed: ``K`` the stiffness of the 4-node or 10-node tetrahedra with
the stiffness of each solid in the axes of the part (:func:`morphogen.homogenization.fe.
assemble`, curved 10-node elements isoparametric), ``f`` the consistent nodal loads of the
pressures and tractions (the shape functions of the 3-node or 6-node faces integrated by
the rule of Radon, exact to the degree 5, on the curved faces too: ``∫ N_a t dA``, a
pressure ``-p ∫ N_a n dA``) and of gravity (``ρ g ∫ N_a dV``, by a conical product rule
of degree 5 with the Jacobian of the curved elements). The forces that act away from the
faces and the masses that the part carries come through connections that add no stiffness
(:mod:`morphogen.structures.connections`). The prescribed degrees of freedom
are eliminated, and the free ones solved by sparse LU or by the conjugate gradient
preconditioned by algebraic multigrid (two levels for 10-node elements;
:mod:`morphogen.homogenization.solvers`); the conditions must hold the six rigid motions.

**Thermal strains** (``temperature``): a change of temperature ``ΔT = T - T_ref`` from
the temperature ``reference`` at which the part is free of stress (a uniform temperature,
one per node, a function of the positions, or the temperature of a conduction of heat,
:class:`~morphogen.structures.thermal.ThermalResult`) strains each solid by ``α ΔT``,
``α`` its thermal expansion in the axes of the part. The stress is ``σ = C (ε - α ΔT)``,
``ΔT`` interpolated from the nodes by the shape functions of the elements, and the thermal
strains load the part by ``∫ Bᵀ C α ΔT dV`` (the same points of integration as the
stiffness): a free part under a temperature linear in the positions expands without
stress, which the 10-node elements reproduce exactly.

**Results** (:class:`StructuralResult`): the displacements of the nodes; in each element
the mean of the macroscopic strain (tensor components) and stress (Voigt order 11, 22, 33,
23, 31, 12), their von Mises stress and strain energy density; the stresses at the nodes
as CalculiX and Abaqus give them (those of the integration points extrapolated to the
corners of each element, the middle of an edge the mean of its ends, averaged over the
elements of each node, or over those of some solids where the stress jumps between them:
:meth:`StructuralResult.nodal_stresses`); the compliance ``fᵀ u`` (the work of the loads)
and the strain energy (``½ uᵀ K u`` without thermal strains,
``½ ∫ (ε - α ΔT) : C (ε - α ΔT) dV`` with them); the reaction ``K u - f`` summed over the
nodes of each condition that holds displacements, and the resultant of each load; and the
local stresses in the architecture at the most loaded points: in the elements of the
largest macroscopic von Mises stress, the cell of the architecture under the macroscopic
strain of the element (:meth:`~morphogen.structures.material.EffectiveMaterial.local`),
the largest stress of its solid, its 99th percentile and its mean, and their ratio to the
macroscopic stress.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from morphogen.homogenization.fe import _geometry, _point_gradients, _product, _strain_of
from morphogen.structures.conditions import NO_LOADS, Condition
from morphogen.structures.connections import Connection, connect
from morphogen.structures.material import EffectiveMaterial, von_mises

#: The rule of Radon on the triangle (degree 5), its barycentric coordinates and weights
#: (fractions of the area)
_A1, _B1 = 0.0597158717897698, 0.4701420641051151
_A2, _B2 = 0.7974269853530873, 0.1012865073234563
TRIANGLE_POINTS = np.array([[1 / 3, 1 / 3, 1 / 3], [_A1, _B1, _B1], [_B1, _A1, _B1],
                            [_B1, _B1, _A1], [_A2, _B2, _B2], [_B2, _A2, _B2],
                            [_B2, _B2, _A2]])  # fmt: skip
TRIANGLE_WEIGHTS = np.array([0.225] + [0.1323941527885062] * 3 + [0.1259391805448271] * 3)
#: The elements of the largest von Mises stress tried for the local stresses, by default
CANDIDATES = 64


def _tetrahedron_rule(points: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """A conical product rule of the tetrahedron (Stroud): ``points`` Gauss-Jacobi points
    along each collapsed coordinate, exact to the degree ``2 points - 1``; barycentric
    coordinates (q x 4) and weights (fractions of the volume)."""
    from scipy.special import roots_jacobi

    x1, w1 = roots_jacobi(points, 2.0, 0.0)  # weight (1 - x)^2
    x2, w2 = roots_jacobi(points, 1.0, 0.0)
    x3, w3 = roots_jacobi(points, 0.0, 0.0)
    a, b, c = 0.5 * (1 + x1), 0.5 * (1 + x2), 0.5 * (1 + x3)
    wa, wb, wc = w1 / 8.0, w2 / 4.0, w3 / 2.0
    bary, weights = [], []
    for i in range(points):
        for j in range(points):
            for k in range(points):
                x = a[i]
                y = b[j] * (1 - a[i])
                z = c[k] * (1 - a[i]) * (1 - b[j])
                bary.append([1 - x - y - z, x, y, z])
                weights.append(wa[i] * wb[j] * wc[k])
    weights = np.asarray(weights)
    return np.asarray(bary), weights / weights.sum()


TET_POINTS, TET_WEIGHTS = _tetrahedron_rule()


def _triangle_shapes(order: int, bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The shape functions (q x n) of 3-node or 6-node triangles (corners, then the middles
    of the edges 0-1, 1-2, 2-0) at barycentric points, and their derivatives (q x n x 2)
    along the coordinates ``(l1, l2)`` (``l0 = 1 - l1 - l2``)."""
    l0, l1, l2 = bary[:, 0], bary[:, 1], bary[:, 2]
    q = len(bary)
    if order == 1:
        values = bary.copy()
        d = np.zeros((q, 3, 2))
        d[:, 0] = -1.0
        d[:, 1, 0] = 1.0
        d[:, 2, 1] = 1.0
        return values, d
    values = np.stack([l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1),
                       4 * l0 * l1, 4 * l1 * l2, 4 * l2 * l0], axis=1)  # fmt: skip
    d = np.zeros((q, 6, 2))
    d[:, 0, 0] = d[:, 0, 1] = -(4 * l0 - 1)
    d[:, 1, 0] = 4 * l1 - 1
    d[:, 2, 1] = 4 * l2 - 1
    d[:, 3, 0] = 4 * (l0 - l1)
    d[:, 3, 1] = -4 * l1
    d[:, 4, 0] = 4 * l2
    d[:, 4, 1] = 4 * l1
    d[:, 5, 0] = -4 * l2
    d[:, 5, 1] = 4 * (l0 - l2)
    return values, d


def face_integrals(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For faces of 3 or 6 nodes (k x n, outward): the shape functions at the points of
    the rule (q x n) and the vector areas of the points (k x q x 3: the outward normal
    times the area that the point stands for), so that ``∫ N_a t dA = Σ_q N_qa |A_kq| t``
    and ``∫ N_a n dA = Σ_q N_qa A_kq``."""
    faces = np.asarray(faces, dtype=np.int64)
    order = 1 if faces.shape[1] == 3 else 2
    values, d = _triangle_shapes(order, TRIANGLE_POINTS)
    x = nodes[faces]  # (k, n, 3)
    t1 = np.einsum("qn,knd->kqd", d[:, :, 0], x)
    t2 = np.einsum("qn,knd->kqd", d[:, :, 1], x)
    areas = 0.5 * np.cross(t1, t2) * TRIANGLE_WEIGHTS[None, :, None]
    return values, areas


def body_integrals(mesh) -> np.ndarray:
    """The integrals of the shape functions over the elements, ``∫ N_a dV`` (elements x
    nodes of an element), curved 10-node elements included."""
    from morphogen.mesh.tetra import TET_EDGES, corner_gradients, jacobian_ratios, tet_volumes

    el = mesh.elements
    volume = np.abs(tet_volumes(mesh.nodes, el))
    lam = TET_POINTS
    if mesh.order == 1:
        values = lam
    else:
        cols = [lam[:, k] * (2 * lam[:, k] - 1) for k in range(4)]
        cols += [4 * lam[:, a] * lam[:, b] for a, b in TET_EDGES]
        values = np.stack(cols, axis=1)
    out = np.empty((len(el), el.shape[1]))
    chunk = 20000
    for start in range(0, len(el), chunk):
        part = slice(start, min(start + chunk, len(el)))
        ratio = np.ones((len(el[part]), len(lam)))
        if mesh.order == 2:
            dev = mesh.nodes[el[part, 4:]] - 0.5 * (
                mesh.nodes[el[part][:, TET_EDGES[:, 0]]] + mesh.nodes[el[part][:, TET_EDGES[:, 1]]]
            )
            bent = np.flatnonzero(np.abs(dev).max(axis=(1, 2)) > 0.0)
            if len(bent):
                grads = corner_gradients(mesh.nodes, el[part][bent])
                ratio[bent] = jacobian_ratios(grads, dev[bent], lam)
        out[part] = volume[part, None] * np.einsum("q,eq,qa->ea", TET_WEIGHTS, ratio, values)
    return out


def shape_values(order: int, bary) -> np.ndarray:
    """The shape functions (q x n) of 4-node or 10-node tetrahedra (corners, then the
    middles of the edges of :data:`~morphogen.mesh.tetra.TET_EDGES`) at barycentric
    points (q x 4)."""
    from morphogen.mesh.tetra import TET_EDGES

    lam = np.asarray(bary, dtype=float)
    if order == 1:
        return np.ascontiguousarray(lam)
    cols = [lam[:, k] * (2 * lam[:, k] - 1) for k in range(4)]
    cols += [4 * lam[:, a] * lam[:, b] for a, b in TET_EDGES]
    return np.ascontiguousarray(np.stack(cols, axis=1))


def mass_matrix(mesh, values) -> sp.csr_matrix:
    """The consistent matrix ``∫ v N_a N_b dV`` of the nodes of a mesh, ``v`` one value
    per element (the heat capacity per unit volume, a density): the conical product rule
    of degree 5, exact on straight elements, with the Jacobian of the curved ones."""
    from morphogen.mesh.tetra import TET_EDGES, corner_gradients, jacobian_ratios, tet_volumes

    el = mesh.elements
    nn = el.shape[1]
    v = np.broadcast_to(np.asarray(values, dtype=float), (len(el),))
    volume = np.abs(tet_volumes(mesh.nodes, el))
    lam = TET_POINTS
    shapes = shape_values(mesh.order, lam)
    data = np.empty((len(el), nn, nn))
    chunk = 20000
    for start in range(0, len(el), chunk):
        part = slice(start, min(start + chunk, len(el)))
        ratio = np.ones((len(el[part]), len(lam)))
        if mesh.order == 2:
            dev = mesh.nodes[el[part, 4:]] - 0.5 * (
                mesh.nodes[el[part][:, TET_EDGES[:, 0]]] + mesh.nodes[el[part][:, TET_EDGES[:, 1]]]
            )
            bent = np.flatnonzero(np.abs(dev).max(axis=(1, 2)) > 0.0)
            if len(bent):
                grads = corner_gradients(mesh.nodes, el[part][bent])
                ratio[bent] = jacobian_ratios(grads, dev[bent], lam)
        w = (volume[part] * v[part])[:, None] * TET_WEIGHTS[None, :] * ratio
        data[part] = np.einsum("eq,qa,qb->eab", w, shapes, shapes, optimize=True)
    rows = np.repeat(el, nn, axis=1).ravel()
    cols = np.tile(el, (1, nn)).ravel()
    n = mesh.n_nodes
    return sp.coo_matrix((data.ravel(), (rows, cols)), shape=(n, n)).tocsr()


@njit(cache=True)
def _temperature_loads(nodes, elements, order, mat, matrices, eigen, dtn, gp, gw, shapes):
    """The nodal forces of the thermal strains, ``Σ_e ∫ Bᵀ D α ΔT dV``, ``ΔT`` interpolated
    from its values at the nodes ``dtn`` by the shape functions at the points
    (``shapes``: points x nodes of an element)."""
    n_el, nn = elements.shape
    out = np.zeros(3 * nodes.shape[0])
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    sig = np.empty(6)
    for e in range(n_el):
        a = eigen[mat[e]]
        if a[0] == 0.0 and a[1] == 0.0 and a[2] == 0.0 and a[3] == 0.0 and a[4] == 0.0:
            if a[5] == 0.0:
                continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        _product(matrices[mat[e]], a, sig)
        for g in range(gp.shape[0]):
            change = 0.0
            for b in range(nn):
                change += shapes[g, b] * dtn[elements[e, b]]
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad) * change
            for b in range(nn):
                k = elements[e, b]
                gx, gy, gz = grad[b, 0], grad[b, 1], grad[b, 2]
                out[3 * k] += w * (gx * sig[0] + gz * sig[4] + gy * sig[5])
                out[3 * k + 1] += w * (gy * sig[1] + gz * sig[3] + gx * sig[5])
                out[3 * k + 2] += w * (gz * sig[2] + gy * sig[3] + gx * sig[4])
    return out


@njit(parallel=True, cache=True)
def _thermoelastic_fields(nodes, elements, order, mat, matrices, eigen, dtn, u, gp, gw, shapes):
    """Element means of the strain (tensor components), the stress ``D (ε - α ΔT)`` and
    the density ``σ : (ε - α ΔT)``, and the volume of each element by the same points."""
    n_el, nn = elements.shape
    strain = np.empty((n_el, 6))
    stress = np.empty((n_el, 6))
    energy = np.empty(n_el)
    measure = np.empty(n_el)
    for e in prange(n_el):
        x = np.empty((4, 3))
        gl = np.empty((4, 3))
        dev = np.empty((6, 3))
        grad = np.empty((nn, 3))
        eps = np.empty(6)
        mech = np.empty(6)
        sig = np.empty(6)
        for r in range(6):
            strain[e, r] = 0.0
            stress[e, r] = 0.0
        energy[e] = 0.0
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        total = 0.0
        for g in range(gp.shape[0]):
            w = gw[g] * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _strain_of(grad, elements, e, u, eps)
            change = 0.0
            for b in range(nn):
                change += shapes[g, b] * dtn[elements[e, b]]
            for r in range(6):
                mech[r] = eps[r] - change * eigen[mat[e], r]
            _product(dm, mech, sig)
            total += w
            for r in range(6):
                strain[e, r] += w * (eps[r] if r < 3 else 0.5 * eps[r])
                stress[e, r] += w * sig[r]
                energy[e] += w * sig[r] * mech[r]
        for r in range(6):
            strain[e, r] /= total
            stress[e, r] /= total
        energy[e] /= total
        measure[e] = total * vol
    return strain, stress, energy, measure


def rigid_modes(points: np.ndarray) -> np.ndarray:
    """The six rigid motions of points (n x 3) as columns (3 n x 6): the translations,
    then the rotations about the centre of the points, scaled by their extent."""
    x = points - points.mean(axis=0)
    scale = max(float(np.abs(x).max()), 1e-300)
    x = x / scale
    n = len(points)
    modes = np.zeros((n, 3, 6))
    for c in range(3):
        modes[:, c, c] = 1.0
    for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        modes[:, a, 3 + k] = -x[:, b]
        modes[:, b, 3 + k] = x[:, a]
    return modes.reshape(3 * n, 6)


@dataclass
class StructuralResult:
    """The solution of a :class:`StructuralProblem` (see the module): ``displacement``
    (nodes x 3), the element means of the ``strain`` (tensor components) and ``stress``
    (Voigt order), their ``von_mises`` stress and ``energy`` density, the ``compliance``
    (the work of the loads) and the ``strain_energy``, the ``reactions`` of the conditions
    that hold displacements and the resultants of the ``loads``, by the names of the
    conditions, the ``local`` stresses of the architecture at the most loaded points, and
    the solver's ``info``."""

    problem: StructuralProblem = field(repr=False)
    displacement: np.ndarray = field(repr=False)
    strain: np.ndarray = field(repr=False)
    stress: np.ndarray = field(repr=False)
    von_mises: np.ndarray = field(repr=False)
    energy: np.ndarray = field(repr=False)
    compliance: float = 0.0
    strain_energy: float = 0.0
    reactions: dict = field(default_factory=dict)
    loads: dict = field(default_factory=dict)
    local: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def mesh(self):
        return self.problem.mesh

    @property
    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.displacement, axis=1).max())

    @property
    def max_von_mises(self) -> float:
        return float(self.von_mises.max())

    def strains(self, engineering: bool = True) -> np.ndarray:
        """The element strains in Voigt order, with engineering shears (or the tensor
        components)."""
        out = self.strain.copy()
        if engineering:
            out[:, 3:] *= 2.0
        return out

    def nodal_stresses(self, solids=None) -> np.ndarray:
        """The stresses at the nodes (nodes x 6, Voigt order) as CalculiX and Abaqus give
        them: in each element, the stresses of its integration points extrapolated to its
        corners (the constant of a 4-node element, the linear function through the four
        points of a 10-node one), the middle of an edge given the mean of its ends, and at
        each node the mean over the elements that hold it. Where the stress is smooth they
        converge to it, and at a free surface (a hole, a notch) they give the peak stress
        that the element means miss.

        ``solids``: the solids whose elements are averaged (their indices in the solids of
        the part, ``body.solids``, or their names; all of them by default), as Abaqus and
        CalculiX average within a section. Where two solids of different materials meet,
        a stress that jumps across their interface is averaged on each side apart, rather
        than into a mean of the two that neither side has; the nodes that no element of
        these solids holds are NaN."""
        chosen = _solid_indices(self.problem.cad, solids)
        cache = self.__dict__.setdefault("_nodal_stresses", {})
        if chosen in cache:
            return cache[chosen]
        from morphogen.homogenization.fe import GAUSS, _point_stresses
        from morphogen.mesh.tetra import TET_EDGES

        mesh = self.problem.mesh
        elements = mesh.elements
        phase = np.ascontiguousarray(self.problem.regions, dtype=np.int64)
        if chosen is not None:  # the elements of the solids chosen
            keep = np.isin(mesh.phase, chosen)
            elements, phase = np.ascontiguousarray(elements[keep]), phase[keep]
        gp, _ = GAUSS[mesh.order]
        matrices = self.problem.region_stiffnesses()
        u = np.ascontiguousarray(self.displacement.reshape(-1))
        points = _point_stresses(mesh.nodes, elements, mesh.order, phase, matrices, u, gp)
        dt = self.problem.temperature_change()
        if dt is not None:  # less the stresses of the thermal strains at the points
            at_points = dt[elements] @ shape_values(mesh.order, gp).T  # (elements, points)
            thermal = np.einsum("mij,mj->mi", matrices, self.problem._expansions())
            points = points - at_points[:, :, None] * thermal[phase][:, None, :]
        if mesh.order == 1:
            values = np.repeat(points, 4, axis=1)
        else:
            corners = np.einsum("cg,egr->ecr", np.linalg.inv(gp), points)
            mids = 0.5 * (corners[:, TET_EDGES[:, 0]] + corners[:, TET_EDGES[:, 1]])
            values = np.concatenate([corners, mids], axis=1)
        nodes = elements.ravel()
        if self.problem.jumps:  # within each region; at a node of several, the highest
            out = _highest_means(nodes, np.repeat(phase, elements.shape[1]),
                                 values.reshape(-1, 6), mesh.n_nodes)  # fmt: skip
            cache[chosen] = out
            return out
        count = np.bincount(nodes, minlength=mesh.n_nodes).astype(float)
        flat = values.reshape(-1, 6)
        out = np.stack([np.bincount(nodes, weights=flat[:, r], minlength=mesh.n_nodes)
                        for r in range(6)], axis=1)  # fmt: skip
        if chosen is None:
            out /= np.maximum(count, 1.0)[:, None]
        else:
            held = count > 0
            out[held] /= count[held, None]
            out[~held] = np.nan
        cache[chosen] = out
        return out

    def nodal_von_mises(self) -> np.ndarray:
        """The von Mises stress of the stresses at the nodes (:meth:`nodal_stresses`)."""
        return von_mises(self.nodal_stresses())

    def summary(self) -> dict:
        """The results in a mapping of plain values (JSON)."""
        nodes = self.problem.mesh.nodes
        k = int(np.argmax(np.linalg.norm(self.displacement, axis=1)))
        e = int(np.argmax(self.von_mises))
        centre = nodes[self.problem.mesh.elements[e, :4]].mean(axis=0)
        nodal = self.nodal_von_mises()
        n = int(np.argmax(nodal))
        return {
            "max_displacement": self.max_displacement,
            "max_displacement_at": nodes[k].tolist(),
            "max_displacement_vector": self.displacement[k].tolist(),
            "max_von_mises": self.max_von_mises,
            "max_von_mises_at": centre.tolist(),
            "max_nodal_von_mises": float(nodal[n]),
            "max_nodal_von_mises_at": nodes[n].tolist(),
            "compliance": self.compliance,
            "strain_energy": self.strain_energy,
            "reactions": {k: np.asarray(v).tolist() for k, v in self.reactions.items()},
            "loads": {k: np.asarray(v).tolist() for k, v in self.loads.items()},
            "local": self.local,
            "solver": self.info,
        }

    def write_vtu(self, path):
        """The mesh and the fields of the solution for ParaView (``.vtu``; see
        :func:`morphogen.structures.exports.write_fields`)."""
        from morphogen.structures.exports import write_fields

        return write_fields(path, self)

    def write_xdmf(self, path):
        """The mesh and the fields of the solution as XDMF (``.xdmf`` and raw binary
        files)."""
        from morphogen.structures.exports import write_fields

        return write_fields(path, self)


def _highest_means(nodes, regions, values, n_nodes: int) -> np.ndarray:
    """The means at each node of ``values`` (stresses) over the elements of each region that
    hold it: at a node of several regions, that of the largest von Mises stress."""
    key = nodes.astype(np.int64) * (int(regions.max()) + 1) + regions
    pairs, inverse, count = np.unique(key, return_inverse=True, return_counts=True)
    means = np.stack([np.bincount(inverse, weights=values[:, r]) for r in range(6)], axis=1)
    means /= count[:, None]
    node = pairs // (int(regions.max()) + 1)
    order = np.lexsort((von_mises(means), node))
    last = np.flatnonzero(np.append(node[order][1:] != node[order][:-1], True))
    out = np.full((n_nodes, 6), np.nan)
    out[node[order][last]] = means[order][last]
    return out


def solid_materials(cad, materials) -> list[EffectiveMaterial]:
    """The material of each solid of a part (:class:`~morphogen.io.cad.CadMesh`): one for
    all (an :class:`~morphogen.structures.material.EffectiveMaterial` or a
    :class:`~morphogen.homogenization.Material`), a list in the order of the solids, or a
    mapping of their names or indices."""
    from morphogen.homogenization.materials import Material

    solids = cad.body.solids
    n = len(solids)

    def as_effective(m):
        if isinstance(m, EffectiveMaterial):
            return m
        if isinstance(m, Material):
            return EffectiveMaterial.from_material(m)
        raise TypeError("a material: an EffectiveMaterial or a Material")

    if isinstance(materials, (EffectiveMaterial, Material)):
        return [as_effective(materials)] * n
    if isinstance(materials, dict):
        out = []
        for k, solid in enumerate(solids):
            m = materials.get(solid.name, materials.get(k, materials.get(str(k))))
            if m is None:
                raise ValueError(f"no material for the solid {solid.name!r} (index {k})")
            out.append(as_effective(m))
        return out
    materials = list(materials)
    if len(materials) != n:
        raise ValueError(f"materials: one per solid ({n}), got {len(materials)}")
    return [as_effective(m) for m in materials]


def _solid_indices(cad, solids) -> tuple[int, ...] | None:
    """The indices of the solids of a part (in ``cad.body.solids``) given by their indices
    or names (a name, all the solids of that name); None for all of them."""
    if solids is None:
        return None
    names = [s.name for s in cad.body.solids]
    items = [solids] if isinstance(solids, (str, int, np.integer)) else list(solids)
    out = set()
    for item in items:
        if isinstance(item, str):
            found = [k for k, name in enumerate(names) if name == item]
            if not found:
                raise ValueError(f"solids: no solid named {item!r} (the solids: {names})")
            out.update(found)
        elif isinstance(item, (int, np.integer)) and 0 <= int(item) < len(names):
            out.add(int(item))
        else:
            raise ValueError(f"solids: the indices (0 to {len(names) - 1}) or names of "
                             f"solids of the part, got {item!r}")  # fmt: skip
    if not out:
        raise ValueError("solids: one solid at least")
    return tuple(sorted(out))


def nodal_field(cad, value, name: str = "temperature") -> np.ndarray:
    """A scalar field at the nodes of a part: a number (uniform), one value per node, a
    function of the positions of the nodes (n x 3 -> n), or the last temperature of a
    :class:`~morphogen.structures.thermal.ThermalResult`."""
    nodes = cad.mesh.nodes
    if hasattr(value, "final") and hasattr(value, "times"):
        if value.problem.mesh.n_nodes != len(nodes):
            raise ValueError(f"{name}: the conduction of another mesh")
        out = np.asarray(value.final, dtype=float)
    elif callable(value):
        out = np.asarray(value(nodes.copy()), dtype=float).reshape(-1)
    else:
        out = np.asarray(value, dtype=float)
        if out.ndim == 0:
            out = np.full(len(nodes), float(out))
    if out.shape != (len(nodes),) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: a finite value at each of the {len(nodes)} nodes")
    return out


class StructuralProblem:
    """The linear elastic static analysis of a part (see the module): ``mesh`` its
    :class:`~morphogen.io.cad.CadMesh`; ``materials`` the behaviour of its solids: one
    for all (an :class:`~morphogen.structures.material.EffectiveMaterial` or a
    :class:`~morphogen.homogenization.Material`), a list in the order of the solids, or a
    mapping of their names or indices; ``conditions`` its boundary conditions and loads
    (:class:`~morphogen.structures.conditions.Condition` or their mappings);
    ``integration``: ``"full"``, or ``"bbar"`` for nearly incompressible materials
    (10-node elements: the volume change of each element as its mean); ``temperature``
    the temperature of the part (a number, one per node, a function of the positions or
    a :class:`~morphogen.structures.thermal.ThermalResult`), strained from the
    ``reference`` temperature at which it is free of stress by the thermal expansion of
    its materials (see the module)."""

    #: The stresses at the nodes averaged within each region alone (across the boundary of
    #: two regions the stress jumps)
    jumps = False

    def __init__(self, mesh, materials, conditions=(), *, integration: str = "full",
                 temperature=None, reference: float = 0.0):  # fmt: skip
        self.cad = mesh
        self.mesh = mesh.mesh
        self.integration = integration
        self.materials = self._materials(materials)
        self.reference = float(reference)
        self.temperature = None
        if temperature is not None:
            if integration != "full":
                raise ValueError("temperature: with the full integration")
            if all(m.expansion is None for m in self.materials):
                raise ValueError("temperature: no material of the part has a thermal "
                                 "expansion (EffectiveMaterial.expansion)")  # fmt: skip
            self.temperature = nodal_field(mesh, temperature)
        self.conditions = []
        for k, spec in enumerate(conditions):  # unnamed ones named by their kind and rank
            c = Condition.from_config(spec, k)
            if not c.name:
                c = dataclasses.replace(c, name=f"{c.kind}_{k + 1}")
            self.conditions.append(c)
        names = [c.label for c in self.conditions]
        if len(set(names)) != len(names):
            raise ValueError(f"conditions: names given twice in {names}")
        self._k = None
        self._connections: dict = {}

    def _materials(self, materials) -> list[EffectiveMaterial]:
        return solid_materials(self.cad, materials)

    @property
    def n_dofs(self) -> int:
        return 3 * self.mesh.n_nodes

    def temperature_change(self) -> np.ndarray | None:
        """The change of temperature from the reference at the nodes (None without a
        temperature)."""
        return None if self.temperature is None else self.temperature - self.reference

    @property
    def regions(self) -> np.ndarray:
        """The region of each element, whose material it has: its solid (its grain in a part
        made of grains, :class:`~morphogen.structures.resolved.GrainProblem`)."""
        return self.mesh.phase

    def sections(self) -> list[tuple[str, str, np.ndarray, EffectiveMaterial]]:
        """The groups of elements of one material that the inputs of the solvers write: the
        name of each, a title, its elements and its material (here the solids)."""
        return [(f"SOLID_{k + 1}", f"solid {k + 1}: {solid.name}",
                 np.flatnonzero(self.mesh.phase == k), material)
                for k, (solid, material) in enumerate(
                    zip(self.cad.body.solids, self.materials, strict=True))]  # fmt: skip

    def region_stiffnesses(self) -> np.ndarray:
        """The stiffness of the material of each region, in the axes of the part."""
        return np.array([m.part_stiffness for m in self.materials])

    def _expansions(self) -> np.ndarray:
        """The thermal strain of a unit change of temperature of each material (Voigt,
        engineering shears, in the axes of the part)."""
        return np.array([m.thermal_strain for m in self.materials])

    def thermal_loads(self) -> np.ndarray:
        """The nodal loads of the thermal strains, ``∫ Bᵀ C α ΔT dV`` (zero without a
        temperature)."""
        dt = self.temperature_change()
        if dt is None:
            return np.zeros(self.n_dofs)
        from morphogen.homogenization.fe import GAUSS

        gp, gw = GAUSS[self.mesh.order]
        matrices = self.region_stiffnesses()
        return _temperature_loads(self.mesh.nodes, self.mesh.elements, self.mesh.order,
                                  np.ascontiguousarray(self.regions, dtype=np.int64),
                                  matrices, self._expansions(), dt, gp, gw,
                                  shape_values(self.mesh.order, gp))  # fmt: skip

    def stiffness(self) -> sp.csr_matrix:
        """The stiffness matrix of the displacements of the nodes."""
        from morphogen.homogenization.fe import assemble

        if self._k is None:
            matrices = self.region_stiffnesses()
            self._k = assemble(self.mesh, 3, self.regions, matrices, self.integration)
        return self._k

    def _area_of(self, mask) -> float:
        _, areas = face_integrals(self.mesh.nodes, self.cad.faces[mask])
        return float(np.linalg.norm(areas, axis=2).sum())

    def prescribed(self) -> tuple[np.ndarray, dict]:
        """The values of the degrees of freedom held (NaN where free; the last condition
        wins where several hold one) and the degrees of freedom of each condition."""
        values = np.full(self.n_dofs, np.nan)
        held = {}
        for c in self.conditions:
            if c.kind not in ("fixed", "displacement"):
                continue
            nodes = c.where.nodes(self.cad)
            comps = np.asarray(c.components)
            dofs = (3 * nodes[:, None] + comps[None, :]).ravel()
            vals = np.zeros((len(nodes), len(comps)))
            if c.kind == "displacement":
                vals[:] = np.asarray(c.value)[None, :]
            values[dofs] = vals.ravel()
            held[c.label] = dofs
        return values, held

    def densities(self, label: str = "density") -> np.ndarray:
        """The density of each element (an error that begins with ``label`` when the density
        of a material is not known)."""
        density = []
        for k, m in enumerate(self.materials):
            if m.density is None:
                raise ValueError(f"{label}: the density of the material of the solid "
                                 f"{self.cad.body.solids[k].name!r} is not known")  # fmt: skip
            density.append(float(m.density))
        return np.asarray(density)[self.mesh.phase]

    def connection(self, condition: Condition) -> Connection:
        """The connection of the point ``at`` of a condition to its faces (kept by what it joins,
        not by the name of the condition: loads given apart from the problem may share one)."""
        key = repr((condition.where, condition.at))
        if key not in self._connections:
            faces = self.cad.faces[condition.where.triangles(self.cad)]
            shapes, areas = face_integrals(self.mesh.nodes, faces)
            areas = np.linalg.norm(areas, axis=2)
            self._connections[key] = connect(self.mesh.nodes, faces, shapes, areas, condition.at)
        return self._connections[key]

    def carried(self) -> list[tuple[Condition, Connection]]:
        """The masses that the part carries and their connections."""
        return [(c, self.connection(c)) for c in self.conditions if c.kind == "mass"]

    @property
    def loaded(self) -> bool:
        """Whether something strains the part: a load, a prescribed displacement other than
        zero, or its temperature."""
        moved = any(c.kind == "displacement" and np.any(np.asarray(c.value) != 0.0)
                    for c in self.conditions)  # fmt: skip
        return moved or self.temperature is not None or any(c.kind not in NO_LOADS
                                                            for c in self.conditions)  # fmt: skip

    def condition_loads(self, condition: Condition) -> np.ndarray:
        """The nodal loads (degrees of freedom) of one load of the problem (zero for a
        condition that holds displacements, and for a carried mass: gravity loads it)."""
        c = condition
        part = np.zeros(self.n_dofs)
        nodes = self.mesh.nodes
        if c.kind in NO_LOADS:
            return part
        if c.kind in ("gravity", "centrifugal"):
            rho = self.densities(c.label)

            def acceleration(x):  # at the points x (n x 3)
                if c.kind == "gravity":
                    return np.broadcast_to(np.asarray(c.value), x.shape)
                axis = np.asarray(c.value["axis"])
                r = x - np.asarray(c.value["center"])
                return c.value["speed"] ** 2 * (r - np.outer(r @ axis, axis))

            if c.kind == "centrifugal":  # ρ ω² r, r linear in the positions of the nodes
                part += (mass_matrix(self.mesh, rho) @ acceleration(nodes)).ravel()
            else:
                integrals = body_integrals(self.mesh)
                g = np.asarray(c.value)
                el = self.mesh.elements
                for d in range(3):
                    np.add.at(part, 3 * el + d, rho[:, None] * integrals * g[d])
            for m, link in self.carried():
                force = float(m.value) * acceleration(link.point[None])[0]
                part += link.loads(force, self.mesh.n_nodes).ravel()
        elif c.at is not None:  # a force at a point away from the faces
            part += self.connection(c).loads(c.value, self.mesh.n_nodes).ravel()
        elif c.where.point is not None:  # a force at a node
            (node,) = c.where.nodes(self.cad)
            part[3 * node : 3 * node + 3] = np.asarray(c.value)
        else:
            mask = c.where.triangles(self.cad)
            faces = self.cad.faces[mask]
            values, areas = face_integrals(nodes, faces)
            if c.kind == "pressure":
                forces = -float(c.value) * np.einsum("qa,kqd->kad", values, areas)
            else:
                magnitude = np.linalg.norm(areas, axis=2)
                t = np.asarray(c.value, dtype=float)
                if c.kind == "force":
                    t = t / float(magnitude.sum())
                forces = np.einsum("qa,kq,d->kad", values, magnitude, t)
            for d in range(3):
                np.add.at(part, 3 * faces + d, forces[:, :, d])
        return part

    def load_vector(self) -> tuple[np.ndarray, dict]:
        """The nodal loads and the resultant of each load (by the names of the
        conditions)."""
        f = np.zeros(self.n_dofs)
        resultants = {}
        for c in self.conditions:
            if c.kind in NO_LOADS:
                continue
            part = self.condition_loads(c)
            f += part
            resultants[c.label] = part.reshape(-1, 3).sum(axis=0)
        return f, resultants

    def _check_rigid(self, held: np.ndarray) -> None:
        """An error when the degrees of freedom held leave a rigid motion free."""
        modes = rigid_modes(self.mesh.nodes)[held]
        rank = 0
        if len(modes):
            s = np.linalg.svd(modes, compute_uv=False)
            rank = int(np.sum(s > 1e-9 * s[0]))
        if rank < 6:
            raise ValueError(
                f"the conditions hold {rank} of the 6 rigid motions of the part: fix more "
                "components (a face, or points) so that it cannot move as a rigid body"
            )

    def _displacements(self, held, values, f, solver, tolerance: float):
        """The displacements under nodal loads ``f``, the components ``held`` at their
        ``values``, the internal forces ``K u`` and the course of the solution."""
        if solver == "feti" or not isinstance(solver, str):
            from morphogen.structures.domains import Domains, solve_by_domains

            options = Domains() if solver == "feti" else solver
            if not isinstance(options, Domains):
                raise ValueError(f"solver: the name of a solver or Domains, got {solver!r}")
            return solve_by_domains(self, held, values, f, options, float(tolerance))
        t0 = time.perf_counter()
        k = self.stiffness()
        u = np.zeros(self.n_dofs)
        u[held] = values[held]
        free = np.flatnonzero(~held)
        rhs = f[free] - k[free][:, np.flatnonzero(held)] @ u[held]
        kff = k[free][:, free].tocsr()
        assembled = time.perf_counter()
        x, info = self._solver(kff, free, solver, tolerance).solve(rhs)
        u[free] = x
        return u, k @ u, {**info.to_dict(), "assembly_s": assembled - t0}

    def _solver(self, kff, free: np.ndarray, method: str, tolerance: float):
        from morphogen.homogenization.fe import linear_interpolation
        from morphogen.homogenization.solvers import LinearSolver, choose_method

        method = choose_method(method, kff.shape[0])
        near_null = rigid_modes(self.mesh.nodes)[free]
        coarse = None
        if method == "amg" and self.mesh.order == 2:
            p_nodes, corners = linear_interpolation(self.mesh)
            p_full = sp.kron(p_nodes, sp.identity(3), format="csr")
            corner_dofs = (corners[:, None] * 3 + np.arange(3)).ravel()
            column = np.full(self.n_dofs, -1, dtype=np.int64)
            column[corner_dofs] = np.arange(len(corner_dofs))
            on_corner = column[free] >= 0
            keep = column[free[on_corner]]
            p = p_full[free][:, keep].tocsr()
            p.eliminate_zeros()
            coarse = (p, near_null[on_corner], free[on_corner])
        return LinearSolver(kff, method=method, tol=tolerance, near_null=near_null,
                            coarse=coarse, dofs=free)  # fmt: skip

    def solve(self, *, solver: str = "auto", tolerance: float = 1e-10, local: bool = True,
              points: int = 3, candidates: int = CANDIDATES,
              strength: float | None = None) -> StructuralResult:  # fmt: skip
        """The solution (:class:`StructuralResult`): ``solver`` among ``auto``,
        ``direct``, ``amg`` and ``cg`` (:mod:`morphogen.homogenization.solvers`), or ``feti``
        and the :class:`~morphogen.structures.domains.Domains` that set it (the subdomains of
        :mod:`morphogen.structures.domains`, on the threads of a machine or the ranks of a
        cluster), and its relative ``tolerance``; ``local``: the local stresses of the
        architecture at the ``points`` most loaded points (of the ``candidates`` elements of
        the largest von Mises stress), against the ``strength`` of its solid (by default the
        yield stress of its plasticity, when it has one)."""
        from morphogen.homogenization.fe import GAUSS, _elastic_fields

        t0 = time.perf_counter()
        values, held_by = self.prescribed()
        held = ~np.isnan(values)
        self._check_rigid(np.flatnonzero(held))
        loads, resultants = self.load_vector()
        f = loads + self.thermal_loads()
        started = time.perf_counter()
        u, internal, info = self._displacements(held, values, f, solver, tolerance)
        residual = internal - f
        reactions = {}
        for c in self.conditions:
            if c.label in held_by:
                part = np.zeros(self.n_dofs)
                dofs = held_by[c.label]
                part[dofs] = residual[dofs]
                reactions[c.label] = part.reshape(-1, 3).sum(axis=0)
        matrices = self.region_stiffnesses()
        gp, gw = GAUSS[self.mesh.order]
        dt = self.temperature_change()
        if dt is None:
            eigen = np.zeros((len(matrices), 6))
            strain, stress, work = _elastic_fields(self.mesh.nodes, self.mesh.elements,
                                                   self.mesh.order, self.regions, matrices,
                                                   eigen, 0.0, u, gp, gw)  # fmt: skip
            strain_energy = 0.5 * float(u @ internal)
        else:
            strain, stress, work, measure = _thermoelastic_fields(
                self.mesh.nodes,
                self.mesh.elements,
                self.mesh.order,
                np.ascontiguousarray(self.regions, dtype=np.int64),
                matrices,
                self._expansions(),
                dt,
                u,
                gp,
                gw,
                shape_values(self.mesh.order, gp),
            )
            strain_energy = 0.5 * float(work @ measure)
        vm = von_mises(stress)
        solved = time.perf_counter()
        result = StructuralResult(
            problem=self,
            displacement=u.reshape(-1, 3),
            strain=strain,
            stress=stress,
            von_mises=vm,
            energy=0.5 * work,
            compliance=float(loads @ u),
            strain_energy=strain_energy,
            reactions=reactions,
            loads=resultants,
            info={
                **info,
                "assembly_s": round(started - t0 + info.get("assembly_s", 0.0), 4),
                "total_s": round(solved - t0, 4),
            },
        )
        if dt is not None:
            result.info["temperature"] = {"reference": self.reference,
                                          "min": float(self.temperature.min()),
                                          "max": float(self.temperature.max())}  # fmt: skip
        if local:
            result.local = self.local_stresses(result, points=points, candidates=candidates,
                                               strength=strength)  # fmt: skip
        return result

    def element_changes(self) -> np.ndarray | None:
        """The mean change of temperature in each element (None without a temperature)."""
        dt = self.temperature_change()
        if dt is None:
            return None
        integrals = body_integrals(self.mesh)
        return (integrals * dt[self.mesh.elements]).sum(axis=1) / integrals.sum(axis=1)

    def local_stresses(
        self,
        result: StructuralResult,
        *,
        points: int = 3,
        candidates: int = CANDIDATES,
        strength: float | None = None,
    ) -> list:
        """The local stresses of the architecture at the most loaded points (see the
        module): for the solids whose material has the fields of its cell, among the
        ``candidates`` elements of the largest macroscopic von Mises stress, the ``points``
        of the largest local stress, a twentieth of the diagonal of the part apart at
        least."""  # fmt: skip
        mesh = self.mesh
        centres = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)
        diagonal = float(np.linalg.norm(mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0)))
        strains = result.strains(engineering=True)
        changes = self.element_changes()
        out = []
        for p, material in enumerate(self.materials):
            if material.cell is None:
                continue
            own = np.flatnonzero(mesh.phase == p)
            if not len(own):
                continue
            top = own[np.argsort(result.von_mises[own])[::-1][: int(candidates)]]
            peaks = material.local(strains[top], None if changes is None else changes[top])
            limit = strength
            solid = material.solid
            if limit is None and solid is not None and getattr(solid, "plasticity", None):
                limit = float(solid.plasticity.yield_stress)
            chosen: list[int] = []
            for k in np.argsort(peaks["peak"])[::-1]:
                if all(np.linalg.norm(centres[top[k]] - centres[top[j]]) > diagonal / 20
                       for j in chosen):  # fmt: skip
                    chosen.append(int(k))
                if len(chosen) == int(points):
                    break
            for k in chosen:
                e = int(top[k])
                macro = float(result.von_mises[e])
                record = {
                    "solid": self.cad.body.solids[p].name,
                    "element": e,
                    "position": centres[e].tolist(),
                    "macro_stress": result.stress[e].tolist(),
                    "macro_von_mises": macro,
                    "local_peak": float(peaks["peak"][k]),
                    "local_p99": float(peaks["p99"][k]),
                    "local_mean": float(peaks["mean"][k]),
                    "concentration": float(peaks["peak"][k]) / macro if macro > 0 else None,
                }
                if limit:
                    record["strength"] = float(limit)
                    record["safety_factor"] = float(limit) / float(peaks["peak"][k])
                out.append(record)
        out.sort(key=lambda r: -r["local_peak"])
        return out


def analyze(mesh, materials, conditions, **options) -> StructuralResult:
    """:class:`StructuralProblem` of a mesh, its materials and conditions, solved
    (``options``: those of :meth:`StructuralProblem.solve`, and ``integration``,
    ``temperature`` and ``reference``)."""
    setup = {k: options.pop(k) for k in ("integration", "temperature", "reference")
             if k in options}  # fmt: skip
    return StructuralProblem(mesh, materials, conditions, **setup).solve(**options)


__all__ = [
    "CANDIDATES",
    "StructuralProblem",
    "StructuralResult",
    "analyze",
    "body_integrals",
    "face_integrals",
    "mass_matrix",
    "nodal_field",
    "rigid_modes",
    "shape_values",
    "solid_materials",
]
