"""Beams: the stiffness of a beam whose structure is periodic along its axis, or the same in
every section (a prismatic beam: its cross-section), by the finite elements of its cell
(homogenization of beams).

The cell of a beam along the axis ``a`` (``x``, ``y`` or ``z``: ``axis`` 0, 1 or 2), of
length ``L``, its section in the plane of the two other axes, ``y`` and ``z`` in cyclic order
(``axis`` 0: ``y``, ``z``; 1: ``z``, ``x``; 2: ``x``, ``y``), measured from the reference axis of
the beam (the centre of the box of the cell, unless ``reference`` gives it). Under the
generalized strains of a beam (:data:`GENERALIZED`), the extension ``e``, the twist
``k1`` (the rate of rotation of the sections about the axis) and the curvatures ``k2``
and ``k3`` (about ``y`` and ``z``), the displacement is that of the theory of beams plus a
fluctuation ``w`` periodic along the axis, the faces along ``y`` and ``z`` free::

    u_a = (e + z k2 - y k3) x + w_a,
    u_y = -k1 z x + 1/2 k3 x^2 + w_y,
    u_z =  k1 y x - 1/2 k2 x^2 + w_z,

``x`` along the axis from the middle of the cell. The strain of the first part is ``e + z
k2 - y k3`` along the axis and the shears ``-k1 z / 2``, ``k1 y / 2`` of a twist (those of
Saint-Venant): the fluctuation adds the warping of the sections and their changes in their
plane (Poisson's effect), whatever the materials and the shape. The resultants per unit
length, the axial force ``N``, the torque ``M1`` and the bending moments ``M2``, ``M3``,

    N  = <s_aa>,  M1 = <y s_az - z s_ay>,  M2 = <z s_aa>,  M3 = -<y s_aa>

(``<.>`` the integral over the cell divided by ``L``: the integral over the section of a
prismatic beam), follow the generalized strains linearly, ``(N, M1, M2, M3) = S (e, k1, k2,
k3)``, the stiffness of the beam of Euler and Bernoulli with its torsion (Saint-Venant),
symmetric and positive: ``EA``, ``GJ``, ``EI2``, ``EI3`` on its diagonal for a homogeneous
beam about its centroid, its couplings those of the materials and the shape (the
extension-twist of a twisted or anisotropic beam, the extension-bending of a beam about
another point than its tension centre). The generalized strains and their order are those
of the beam models of the mechanics of structure genome (Yu et al. 2012).

**Method.** As for plates (:mod:`morphogen.homogenization.plates`), but the strains of the
theory of beams of the four unit generalized strains, linear in ``y`` and ``z``, are taken at
the points of integration (their energies, and the loads ``int B^T C e_j`` of the
fluctuations), exactly on 4-node tetrahedra as on 10-node ones (the displacements above,
quadratic along the axis, are not held by 4-node tetrahedra). The fluctuations are periodic
along the axis (:func:`~morphogen.homogenization.fe.periodic_map` with that axis alone); the
stiffness is the energy of the unit strains per unit length. A fluctuation periodic along
the axis alone has four motions of no energy: the three translations, and the rotation
about the axis (those about ``y`` and ``z`` are not periodic). Where the material is one
piece they are held at three degrees of freedom of one node and one of another, which
changes no strain. A cross-section (a :class:`~morphogen.mesh.triangles.TriMesh`) is the
cell of one layer of tetrahedra across its plane (:meth:`~morphogen.mesh.triangles.TriMesh.
layer`), the nodes of each line along the axis tied (``prismatic``): the fluctuations of a
prismatic beam do not vary along it, and those of the layer are then those of the 3- or
6-node triangles exactly, whatever its thickness (:func:`section_stiffness`).

**Centres.** The tension centre is the point of the section where an axial force stretches
the beam without bending it; the bending stiffness about it, rotated to its principal axes,
is diagonal. The shear centre is the point where a shear force bends the beam without
twisting it, from the compliance of Timoshenko's beam.

**Transverse shear** (``shear=True``, Timoshenko's beam). A bending moment that varies along
the axis, ``M2(x) = M2 + R2 x``, ``M3(x) = M3 + R3 x``, carries the shear forces ``Q3 = R2``,
``Q2 = -R3``. Its stress ``s^(M)(x)`` (that of the theory of beams for the moments of the
section) is out of equilibrium by the body force ``f_i = s^(M_k)_ia R_k``: the column of the
axis of the stresses of the unit moments, that the shear stresses balance. For each unit
gradient the cell solves ``div s^(R) + f = 0``, ``s^(R) = C : grad^s u^(R)``, ``u^(R)``
periodic along the axis, with the prestrain ``sym(W (x) e_a)`` of the fluctuation ``W`` of
the unit moment, and the energy of these stresses per unit length gives the compliance of
the gradients (2 x 2), that of the shear forces ``Q2``, ``Q3``. The stress of a gradient
carries its shear force, a torque and, in an anisotropic section, an axial force and moments
of its own: under the resultants ``(N, Q2, Q3, M1, M2, M3)`` the states of Euler and Bernoulli
carry the rest, and the energy of the whole, with the energy that the two kinds of states
share (:meth:`BeamProblem.cross_compliance`), is the compliance of Timoshenko's beam. Its
inverse, 6 x 6 in ``(e, g12, g13, k1, k2, k3)`` (the order of the mechanics of structure
genome, ``g12`` and ``g13`` the transverse shear strains), is Timoshenko's stiffness:
``5/6 G A`` for a rectangle of Poisson's ratio zero (its shear stress the parabola of
Zhuravskii), ``1/2 G A`` for a thin circular tube, the couplings of an anisotropic section
those of the mechanics of structure genome (OpenSG's, on the same triangles).

**Heat and mass.** A change of temperature adds the resultants of the beam held straight,
the work of its thermal stress on the strains of the unit generalized strains (Levin's
formula); a free beam stretches, twists and bends by ``-S^-1`` of them. The mass per unit
length, its centre and its moments of inertia come from the densities of the materials
(:meth:`BeamProblem.mass_matrix`).

References: V. L. Berdichevsky, Variational-asymptotic method of constructing a theory of
shells, J. Appl. Math. Mech. 43 (1979) 711; W. Yu, D. H. Hodges, J. C. Ho, Variational
asymptotic beam sectional analysis - an updated version, Int. J. Eng. Sci. 59 (2012) 40;
G. R. Cowper, The shear coefficient in Timoshenko's beam theory, J. Appl. Mech. 33 (1966)
335; S. P. Timoshenko, J. N. Goodier, Theory of Elasticity (3rd ed., 1970) ch. 10-12; A.
Lebee, K. Sab, Int. J. Solids Struct. 48 (2011) 2878 (the gradient of the moments).
Theory notes: §305.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from morphogen._jit import njit
from morphogen.homogenization.fe import (
    GAUSS,
    FEElasticProblem,
    _geometry,
    _point_gradients,
    _product,
    _strain_of,
    _thermal_forces,
    periodic_map,
)
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plates import _shape_values
from morphogen.mesh.tetra import _CUBIC_RULE, TetMesh
from morphogen.settings import without_blas_threads

__all__ = [
    "GENERALIZED",
    "TIMOSHENKO",
    "BeamProblem",
    "beam_displacements",
    "beam_stiffness",
    "section_stiffness",
]

#: The generalized strains of the beam of Euler and Bernoulli: the extension, the twist and
#: the curvatures about the two axes of the section (those of the mechanics of structure
#: genome); its resultants are the axial force, the torque and the two bending moments
GENERALIZED = ("e", "k1", "k2", "k3")
#: Those of Timoshenko's beam: the transverse shear strains after the extension
TIMOSHENKO = ("e", "g12", "g13", "k1", "k2", "k3")


def _axes(axis: int) -> tuple[int, int, int]:
    """The axis of a beam and the two of its section in cyclic order."""
    if axis not in (0, 1, 2):
        raise ValueError(f"axis: 0, 1 or 2, got {axis!r}")
    return axis, (axis + 1) % 3, (axis + 2) % 3


def beam_displacements(nodes, axis: int, along: float, reference) -> np.ndarray:
    """The displacements of the four unit generalized strains of a beam along ``axis``
    (:data:`GENERALIZED`) at ``nodes``: ``x`` along the axis from ``along``, ``y`` and ``z``
    from the point ``reference`` of the section (its two coordinates in cyclic order):
    ``(4, n, 3)``."""
    a, b, c = _axes(axis)
    nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
    x = nodes[:, a] - float(along)
    y = nodes[:, b] - float(reference[0])
    z = nodes[:, c] - float(reference[1])
    out = np.zeros((4, len(nodes), 3))
    out[0, :, a] = x  # extension
    out[1, :, b], out[1, :, c] = -z * x, y * x  # twist
    out[2, :, a], out[2, :, c] = z * x, -0.5 * x * x  # curvature about y
    out[3, :, a], out[3, :, b] = -y * x, 0.5 * x * x  # curvature about z
    return out


#: The components (Voigt, 11 22 33 23 13 12) of the column ``j`` of a stress tensor
_COLUMN = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]], dtype=np.int64)


def _quintic_rule() -> tuple[np.ndarray, np.ndarray]:
    """A rule of the tetrahedron exact to degree 5 with positive weights (14 points,
    barycentric coordinates, weights of sum 1): the energy of the prestrains of the
    quadratic fluctuations of ten-node tetrahedra is of degree 4."""
    points, weights = [], []
    for a, w in ((0.0927352503108912, 0.01224884051939366),
                 (0.3108859192633006, 0.01878132095300264)):  # fmt: skip
        for k in range(4):
            p = np.full(4, a)
            p[k] = 1.0 - 3.0 * a
            points.append(p)
            weights.append(6.0 * w)
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        p = np.full(4, 0.0455037041256496)
        p[[i, j]] = 0.4544962958743504
        points.append(p)
        weights.append(6.0 * 0.007091003462846911)
    return np.array(points), np.array(weights)


_QUINTIC_RULE = _quintic_rule()


@njit(cache=True, inline="always")
def _section_point(shape, nodes, elements, e, axis, ref_y, ref_z):
    """The coordinates ``y``, ``z`` from the reference of a point of the element ``e`` (its
    shape functions ``shape``)."""
    b = (axis + 1) % 3
    c = (axis + 2) % 3
    y = -ref_y
    z = -ref_z
    for a in range(elements.shape[1]):
        y += shape[a] * nodes[elements[e, a], b]
        z += shape[a] * nodes[elements[e, a], c]
    return y, z


@njit(cache=True, inline="always")
def _add_lift_strain(strains, v, y, z, axis, out):
    """Add to ``out`` (Voigt, engineering shears) the strain of the theory of beams of the
    generalized strains ``strains[v]`` (``e, k1, k2, k3``) at the point ``y``, ``z`` of the
    section: ``e + z k2 - y k3`` along the axis, the shears ``-k1 z``, ``k1 y`` (the strain
    of the displacements of :func:`beam_displacements`, exactly)."""
    b = (axis + 1) % 3
    c = (axis + 2) % 3
    k1 = strains[v, 1]
    out[_COLUMN[axis, axis]] += strains[v, 0] + z * strains[v, 2] - y * strains[v, 3]
    out[_COLUMN[axis, b]] -= k1 * z
    out[_COLUMN[axis, c]] += k1 * y


@njit(cache=True)
def _lift_loads(nodes, elements, order, mat, matrices, eigen, axis, ref_y, ref_z, gp, gw):
    """The loads of the four unit generalized strains, their strains those of the theory of
    beams at the points of integration: the nodal forces ``sum_e int B^T C e_j`` (``3 n x
    4``), their energies ``int e_i : C : e_j`` (4 x 4) and their works on the thermal stress
    of a unit change of temperature ``int e_j : C : a`` (4)."""
    n_el, nn = elements.shape
    out = np.zeros((3 * nodes.shape[0], 4))
    gram = np.zeros((4, 4))
    thermal = np.zeros(4)
    unit = np.eye(4)
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    lift = np.empty((4, 6))
    sig = np.empty((4, 6))
    hot = np.empty(6)
    for e in range(n_el):
        if mat[e] < 0:
            continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        _product(dm, eigen[mat[e]], hot)
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            y, z = _section_point(shape, nodes, elements, e, axis, ref_y, ref_z)
            for v in range(4):
                for r in range(6):
                    lift[v, r] = 0.0
                _add_lift_strain(unit, v, y, z, axis, lift[v])
                _product(dm, lift[v], sig[v])
            for v in range(4):
                acc = 0.0
                for r in range(6):
                    acc += lift[v, r] * hot[r]
                thermal[v] += w * acc
                for u in range(4):
                    acc = 0.0
                    for r in range(6):
                        acc += lift[u, r] * sig[v, r]
                    gram[u, v] += w * acc
            for a in range(nn):
                node = elements[e, a]
                gx, gy, gz = grad[a, 0], grad[a, 1], grad[a, 2]
                for v in range(4):
                    s = sig[v]
                    out[3 * node, v] += w * (gx * s[0] + gz * s[4] + gy * s[5])
                    out[3 * node + 1, v] += w * (gy * s[1] + gz * s[3] + gx * s[5])
                    out[3 * node + 2, v] += w * (gz * s[2] + gy * s[3] + gx * s[4])
    return out, gram, thermal


@njit(cache=True)
def _column_forces(nodes, elements, order, mat, matrices, states, strains, axis, ref_y, ref_z,
                   gp, gw):  # fmt: skip
    """The nodal forces of the gradients along ``axis`` of the states of the fluctuations
    ``states`` (``3 n x k``) and the generalized strains ``strains`` (``k x 4``, their
    strains those of the theory of beams): the column of that axis of their stresses times
    the shape functions (``sum_e int N s_.a dV``), and the integrals of the shape
    functions."""
    n_el, nn = elements.shape
    k = states.shape[1]
    out = np.zeros((states.shape[0], k))
    mass = np.zeros(nodes.shape[0])
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    eps = np.empty(6)
    sig = np.empty((k, 6))
    column = np.zeros(states.shape[0])
    for e in range(n_el):
        if mat[e] < 0:
            continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            y, z = _section_point(shape, nodes, elements, e, axis, ref_y, ref_z)
            for v in range(k):
                for a in range(nn):
                    node = elements[e, a]
                    for d in range(3):
                        column[3 * node + d] = states[3 * node + d, v]
                _strain_of(grad, elements, e, column, eps)
                _add_lift_strain(strains, v, y, z, axis, eps)
                _product(dm, eps, sig[v])
            for a in range(nn):
                node = elements[e, a]
                wa = w * shape[a]
                mass[node] += wa
                for v in range(k):
                    for d in range(3):
                        out[3 * node + d, v] += wa * sig[v, _COLUMN[axis, d]]
    return out, mass


@njit(cache=True, inline="always")
def _prestrain(shape, elements, e, extra, v, axis, out):
    """The strain ``sym(W (x) e_a)`` (Voigt, engineering shears) of the field ``W`` (the
    column ``v`` of ``extra``, ``3 n x k``) at a point of the shape functions ``shape``: the
    strain that a fluctuation scaled by a quantity varying along the axis adds."""
    for r in range(6):
        out[r] = 0.0
    for d in range(3):
        value = 0.0
        for a in range(elements.shape[1]):
            value += shape[a] * extra[3 * elements[e, a] + d, v]
        out[_COLUMN[axis, d]] += value


@njit(cache=True)
def _prestrain_forces(nodes, elements, order, mat, matrices, extra, axis, gp, gw):
    """The nodal forces ``sum_e int B^T C e*`` of the prestrains ``e* = sym(W (x) e_a)`` of
    the fields ``extra`` (``3 n x k``), and their energies ``int e*_k : C : e*_l`` (k x k)."""
    n_el, nn = elements.shape
    k = extra.shape[1]
    out = np.zeros((extra.shape[0], k))
    gram = np.zeros((k, k))
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    pre = np.empty((k, 6))
    sig = np.empty((k, 6))
    for e in range(n_el):
        if mat[e] < 0:
            continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            for v in range(k):
                _prestrain(shape, elements, e, extra, v, axis, pre[v])
                _product(dm, pre[v], sig[v])
            for v in range(k):
                for u in range(k):
                    acc = 0.0
                    for r in range(6):
                        acc += pre[u, r] * sig[v, r]
                    gram[u, v] += w * acc
            for a in range(nn):
                node = elements[e, a]
                gx, gy, gz = grad[a, 0], grad[a, 1], grad[a, 2]
                for v in range(k):
                    s = sig[v]
                    out[3 * node, v] += w * (gx * s[0] + gz * s[4] + gy * s[5])
                    out[3 * node + 1, v] += w * (gy * s[1] + gz * s[3] + gx * s[5])
                    out[3 * node + 2, v] += w * (gz * s[2] + gy * s[3] + gx * s[4])
    return out, gram


@njit(cache=True)
def _resultant_integrals(nodes, elements, order, mat, matrices, states, strains, extra, axis,
                         ref_y, ref_z, gp, gw):  # fmt: skip
    """The integrals over the cell of the stresses of the states (the fluctuations ``states``,
    ``3 n x k``, and the generalized strains ``strains``, ``k x 4``; with the prestrains of
    ``extra``, of the same shape as ``states``, or none when it has no column) that make the
    resultants of a beam: ``s_aa``, ``y s_az - z s_ay``, ``z s_aa``, ``-y s_aa``, ``s_ay``,
    ``s_az`` (k x 6)."""
    n_el, nn = elements.shape
    k = states.shape[1]
    out = np.zeros((k, 6))
    b = (axis + 1) % 3
    c = (axis + 2) % 3
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    eps = np.empty(6)
    pre = np.empty(6)
    sig = np.empty(6)
    column = np.zeros(states.shape[0])
    for e in range(n_el):
        if mat[e] < 0:
            continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            y, z = _section_point(shape, nodes, elements, e, axis, ref_y, ref_z)
            for v in range(k):
                for a in range(nn):
                    node = elements[e, a]
                    for d in range(3):
                        column[3 * node + d] = states[3 * node + d, v]
                _strain_of(grad, elements, e, column, eps)
                _add_lift_strain(strains, v, y, z, axis, eps)
                if extra.shape[1] > v:
                    _prestrain(shape, elements, e, extra, v, axis, pre)
                    for r in range(6):
                        eps[r] += pre[r]
                _product(dm, eps, sig)
                saa = sig[_COLUMN[axis, axis]]
                say = sig[_COLUMN[axis, b]]
                saz = sig[_COLUMN[axis, c]]
                out[v, 0] += w * saa
                out[v, 1] += w * (y * saz - z * say)
                out[v, 2] += w * z * saa
                out[v, 3] -= w * y * saa
                out[v, 4] += w * say
                out[v, 5] += w * saz
    return out


@njit(cache=True)
def _element_fields(nodes, elements, order, mat, matrices, eigen, dt, u, strains, extra, axis,
                    ref_y, ref_z, gp, gw):  # fmt: skip
    """The element means of the strain (tensor components in Voigt order: that of the
    fluctuation ``u``, of the generalized strains ``strains`` (``1 x 4``) and of the
    prestrain of ``extra``, ``3 n x 1`` or none), of the stress (with the thermal strain of
    ``dt``) and of the energy density ``1/2 s : (e - e_th)``."""
    n_el, nn = elements.shape
    strain = np.zeros((n_el, 6))
    stress = np.zeros((n_el, 6))
    energy = np.zeros(n_el)
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    eps = np.empty(6)
    pre = np.empty(6)
    sig = np.empty(6)
    mech = np.empty(6)
    for e in range(n_el):
        if mat[e] < 0:
            continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        total = 0.0
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            _strain_of(grad, elements, e, u, eps)
            y, z = _section_point(shape, nodes, elements, e, axis, ref_y, ref_z)
            _add_lift_strain(strains, 0, y, z, axis, eps)
            if extra.shape[1] > 0:
                _prestrain(shape, elements, e, extra, 0, axis, pre)
                for r in range(6):
                    eps[r] += pre[r]
            for r in range(6):
                mech[r] = eps[r] - dt * eigen[mat[e], r]
            _product(dm, mech, sig)
            dens = 0.0
            for r in range(6):
                dens += 0.5 * mech[r] * sig[r]
                strain[e, r] += w * (eps[r] if r < 3 else 0.5 * eps[r])
                stress[e, r] += w * sig[r]
            energy[e] += w * dens
            total += w
        for r in range(6):
            strain[e, r] /= total
            stress[e, r] /= total
        energy[e] /= total
    return strain, stress, energy


@njit(cache=True)
def _section_moments(nodes, elements, order, density, axis, ref_y, ref_z, gp, gw):
    """The integrals of ``rho``, ``rho y``, ``rho z``, ``rho y^2``, ``rho z^2`` and ``rho y
    z`` over the elements (``density`` per element), ``y`` and ``z`` from the reference."""
    n_el, nn = elements.shape
    out = np.zeros(6)
    b = (axis + 1) % 3
    c = (axis + 2) % 3
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    for e in range(n_el):
        if density[e] == 0.0:
            continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad) * density[e]
            _shape_values(order, gp[g], shape)
            y = -ref_y
            z = -ref_z
            for a in range(nn):
                y += shape[a] * nodes[elements[e, a], b]
                z += shape[a] * nodes[elements[e, a], c]
            out[0] += w
            out[1] += w * y
            out[2] += w * z
            out[3] += w * y * y
            out[4] += w * z * z
            out[5] += w * y * z
    return out


class BeamProblem(FEElasticProblem):
    """The cell of a beam along ``axis`` on a tetrahedral mesh: periodic along the axis,
    free on its other faces (see the module); ``reference``: the point of the section from
    which ``y`` and ``z`` are measured (its two coordinates in cyclic order; the centre of the
    box of the cell by default). The void phases and the parts of the box left out of the
    mesh are holes or the outside of the section. ``prismatic``: the fluctuations the same
    in every section (the nodes on a line along the axis tied), those of a prismatic beam
    (the cell of a cross-section, :func:`section_stiffness`)."""

    def __init__(self, mesh: TetMesh, materials: dict[int, Material], *, axis: int = 0,
                 reference=None, prismatic: bool = False, solver: str = "auto",
                 tol: float = 1e-8, maxiter: int | None = None, regularization: float = 1e-12,
                 integration: str = "full") -> None:  # fmt: skip
        if not isinstance(mesh, TetMesh):
            raise TypeError("the cell of a beam is a TetMesh (a TriMesh: section_stiffness)")
        if mesh.whole:
            raise ValueError("whole periodic cells are periodic along the three axes: mesh "
                             "the cell of the beam in its box (cells='box')")  # fmt: skip
        self.axis, self._b, self._c = _axes(int(axis))
        self.prismatic = bool(prismatic)
        super().__init__(mesh, materials, "periodic", solver=solver, tol=tol, maxiter=maxiter,
                         regularization=regularization, integration=integration)  # fmt: skip
        self.lower = np.asarray(mesh.lower, dtype=float)
        self.upper = np.asarray(mesh.upper, dtype=float)
        a, b, c = self.axis, self._b, self._c
        self.length = float(self.upper[a] - self.lower[a])
        self.along = 0.5 * float(self.lower[a] + self.upper[a])
        centre = 0.5 * (self.lower + self.upper)
        self.reference = (
            np.array([centre[b], centre[c]])
            if reference is None
            else np.asarray(reference, dtype=float).reshape(2)
        )
        self._fluctuations = None
        self._loads = None
        self._single = None
        self._gradients = None
        self.infos: list = []

    # -- the reduced unknowns: periodic along the axis, the motions of no energy held -----

    def _reduction(self, key):
        if key[0] != "beam":
            return super()._reduction(key)
        if self.prismatic:
            t_nodes, masters = self._lines()
        else:
            t_nodes, masters, counts = periodic_map(self.mesh, (self.axis,))
            if counts["interpolated"]:
                import logging

                logging.getLogger("morphogen").warning(
                    "beam: periodic conditions on non-matching end faces: %d nodes "
                    "interpolated; the results are approximate",
                    counts["interpolated"])  # fmt: skip
        t = sp.kron(t_nodes, sp.identity(3), format="csr")
        rep = (masters[:, None] * 3 + np.arange(3)).ravel()
        fixed = np.zeros(t.shape[1], dtype=bool)
        if self._connected():
            # the translations at the first master node, and the rotation about the axis at
            # one degree of freedom of the master node farthest from it in the section
            nodes = self.mesh.nodes[masters]
            fixed[:3] = True
            d = nodes[:, [self._b, self._c]] - nodes[0, [self._b, self._c]]
            far = int(np.argmax(np.einsum("ij,ij->i", d, d)))
            # (the rotation moves it by (-dz, dy) in the section: the larger component)
            component = self._b if abs(d[far, 1]) >= abs(d[far, 0]) else self._c
            fixed[3 * far + component] = far > 0
        keep = np.flatnonzero(~fixed)
        return t[:, keep].tocsr(), rep[keep]

    def _lines(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """The nodes of each line along the axis (the same point of the section, to 1e-9 of
        the size of the mesh) sharing their displacement: T (nodes x lines) and the first
        node of each line. In a layer of ten-node tetrahedra over six-node triangles, the
        nodes at mid-height are on the lines of the nodes of the triangles, so that the tied
        fluctuations are those of the triangles exactly."""
        nodes = self.mesh.nodes
        span = float(np.ptp(nodes, axis=0).max()) or 1.0
        keys = np.round(nodes[:, [self._b, self._c]] / (1e-9 * span)).astype(np.int64)
        _, first, line = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        n = len(nodes)
        t = sp.csr_matrix((np.ones(n), (np.arange(n), line.ravel())), shape=(n, first.size))
        return t, first

    def _reduce(self, key, k, t, rep) -> sp.csr_matrix:
        if key[0] != "beam":
            return super()._reduce(key, k, t, rep)
        reduced = (t.T @ k @ t).tocsr()
        # its motions of no energy held, a cell of one piece needs no shift (which would
        # change the shear stiffness by ~1e-7 of a section of stiff and soft phases)
        return reduced if self._connected() else self._regularized(reduced)

    def _connected(self) -> bool:
        """Whether the material of the cell is one piece (its elements joined by their
        nodes), the motions of no energy of its fluctuations then held at four degrees of
        freedom; else a shift of the diagonal (``regularization``) holds them."""
        if self._single is None:
            self._single = bool(self.empty or self.mesh.components()[1] == 1)
        return self._single

    def _near_null(self, t):
        modes = super()._near_null(t)
        x = self.mesh.nodes - self.mesh.nodes.mean(axis=0)
        r = np.zeros_like(self.mesh.nodes)
        r[:, self._b], r[:, self._c] = -x[:, self._c], x[:, self._b]
        tt = (t.T @ t).diagonal()
        rotation = (t.T @ r.ravel()) / np.where(tt > 0, tt, 1.0)
        return np.column_stack([modes, rotation])

    # -- the stiffness of Euler and Bernoulli ---------------------------------------------

    def _lifts(self) -> np.ndarray:
        return beam_displacements(self.mesh.nodes, self.axis, self.along, self.reference)

    def _lift_loads(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The loads of the four unit generalized strains (their strains those of the theory
        of beams at the points of integration): nodal forces (``3 n x 4``), energies (4 x 4)
        and works on the thermal stress (4)."""
        if self._loads is None:
            m = self.mesh
            eigen = self.table.eigen
            if eigen is None:
                eigen = np.zeros((len(self.table.matrices), 6))
            gp, gw = _CUBIC_RULE
            self._loads = _lift_loads(m.nodes, m.elements, m.order, self.mat,
                                      self.table.matrices, np.ascontiguousarray(eigen, float),
                                      self.axis, float(self.reference[0]),
                                      float(self.reference[1]), gp, gw)  # fmt: skip
        return self._loads

    def fluctuations(self) -> np.ndarray:
        """The fluctuations of the four unit generalized strains, ``(3 n, 4)`` (the columns
        in the order of :data:`GENERALIZED`): periodic along the axis, they balance the
        stresses of the strains of the theory of beams (see the module)."""
        if self._fluctuations is None:
            forces = self._lift_loads()[0]
            columns = []
            for j in range(4):
                w, info = self._solve(("beam",), -forces[:, j])
                columns.append(w)
                self.infos.append(info)
            self._fluctuations = np.stack(columns, axis=1)
        return self._fluctuations

    def unit_displacements(self) -> np.ndarray:
        """The displacements of the four unit generalized strains, ``(3 n, 4)``: those of the
        theory of beams at the nodes (:func:`beam_displacements`) plus the
        :meth:`fluctuations`."""
        lifts = np.stack([lift.ravel() for lift in self._lifts()], axis=1)
        return lifts + self.fluctuations()

    def stiffness(self) -> np.ndarray:
        """The stiffness of the beam of Euler and Bernoulli (4 x 4, :data:`GENERALIZED`):
        ``(N, M1, M2, M3) = S (e, k1, k2, k3)`` per unit length."""
        if self.empty:
            return np.zeros((4, 4))
        w = self.fluctuations()
        forces, gram, _ = self._lift_loads()
        s = gram + forces.T @ w + w.T @ forces + w.T @ (self._stiffness() @ w)
        s /= self.length
        return 0.5 * (s + s.T)

    def resultants(self, states: np.ndarray, strains=None, extra=None) -> np.ndarray:
        """The resultants per unit length ``(N, M1, M2, M3, Q2, Q3)`` about the reference
        axis (``k x 6``) of the stresses of fluctuations (``3 n x k``) with the strains of
        the theory of beams of the generalized strains ``strains`` (``k x 4``; none if not
        given) and the prestrains ``sym(W (x) e_a)`` of the fields ``extra`` (``3 n x k``)
        if given."""
        m = self.mesh
        states = np.ascontiguousarray(np.asarray(states, dtype=float).reshape(3 * m.n_nodes, -1))
        k = states.shape[1]
        if strains is None:
            strains = np.zeros((k, 4))
        strains = np.ascontiguousarray(np.asarray(strains, dtype=float).reshape(k, 4))
        if extra is None:
            extra = np.zeros((3 * m.n_nodes, 0))
        extra = np.ascontiguousarray(np.asarray(extra, dtype=float).reshape(3 * m.n_nodes, -1))
        gp, gw = _CUBIC_RULE
        out = _resultant_integrals(m.nodes, m.elements, m.order, self.mat, self.table.matrices,
                                   states, strains, extra, self.axis, float(self.reference[0]),
                                   float(self.reference[1]), gp, gw)  # fmt: skip
        return out / self.length

    def tension_centre(self) -> np.ndarray:
        """The point of the section (its two coordinates, as the reference) where an axial
        force stretches the beam without bending it."""
        compliance = np.linalg.inv(self.stiffness())
        # a force N at (y, z) adds the moments M2 = z N, M3 = -y N: no curvature
        lhs = np.array([[-compliance[2, 3], compliance[2, 2]],
                        [-compliance[3, 3], compliance[3, 2]]])  # fmt: skip
        return self.reference + np.linalg.solve(lhs, -compliance[2:4, 0])

    # -- Timoshenko's transverse shear ----------------------------------------------------

    def gradient_displacements(self) -> np.ndarray:
        """The displacements of the two unit gradients of the bending moments ``M2``, ``M3``
        along the axis, ``(3 n, 2)``, periodic along it, their rotation about it held: those
        that balance the body forces of the stresses of the unit moments and the prestrains
        of their fluctuations (see the module)."""
        if self._gradients is None:
            compliance = np.linalg.inv(self.stiffness())
            # the states of the unit resultants N, M1, M2, M3: their generalized strains
            # and fluctuations (those of the moments vary along the axis with them)
            strains = np.ascontiguousarray(compliance.T)
            states = np.ascontiguousarray(self.fluctuations() @ compliance)
            warps = np.ascontiguousarray(states[:, 2:])
            m = self.mesh
            gp, gw = _CUBIC_RULE
            forces, mass = _column_forces(m.nodes, m.elements, m.order, self.mat,
                                          self.table.matrices, states, strains, self.axis,
                                          float(self.reference[0]), float(self.reference[1]),
                                          gp, gw)  # fmt: skip
            # without resultant (the unit torque and moments carry no axial or shear force):
            # the round-off of their solutions taken out
            total = forces[:, 1:].reshape(-1, 3, 3).sum(axis=0)
            forces[:, 1:] -= (mass[:, None, None] * total[None] / mass.sum()).reshape(-1, 3)
            prestrain, gram = _prestrain_forces(m.nodes, m.elements, m.order, self.mat,
                                                self.table.matrices, warps, self.axis,
                                                *_QUINTIC_RULE)  # fmt: skip
            columns = []
            for j in range(2):
                w, info = self._solve(("beam",), forces[:, 2 + j] - prestrain[:, j])
                columns.append(w)
                self.infos.append(info)
            self._gradients = np.stack(columns, axis=1)
            self._warps, self._prestrain, self._gram = warps, prestrain, gram
            # the work of the stresses of the unit resultants on the prestrains of the
            # gradients: int s^(i) : sym(W_k (x) e_a) = W_k . (the column forces of s^(i))
            self._cross = forces.T @ warps
        return self._gradients

    def cross_compliance(self) -> np.ndarray:
        """The energy per unit length shared by the stresses of the unit resultants ``N``,
        ``M1``, ``M2``, ``M3`` and those of the two unit gradients of the moments (4 x 2):
        zero for a section symmetric about the two axes, the couplings of the shear forces
        with the extension, the twist and the bending of an anisotropic one."""
        self.gradient_displacements()
        return self._cross / self.length

    def gradient_resultants(self) -> np.ndarray:
        """The resultants ``(N, M1, M2, M3, Q2, Q3)`` of the stresses of the two unit
        gradients of the moments (2 x 6): the shear forces ``Q3 = 1`` and ``Q2 = -1``, the
        torque of these about the reference axis, and the axial force and the moments that
        an anisotropic section adds."""
        return self.resultants(self.gradient_displacements(), extra=self._warps)

    def gradient_compliance(self) -> np.ndarray:
        """The energy of the stresses of the two unit gradients of the moments per unit
        length (2 x 2, gradients of ``M2`` and ``M3``), their prestrains included."""
        v = self.gradient_displacements()
        f = v.T @ (self._stiffness() @ v) + v.T @ self._prestrain + self._prestrain.T @ v
        f = (f + self._gram) / self.length
        return 0.5 * (f + f.T)

    def shear_compliance(self) -> np.ndarray:
        """The compliance of the transverse shear forces ``(Q2, Q3)`` (2 x 2): ``Q3 = M2'``,
        ``Q2 = -M3'``."""
        t = np.array([[0.0, 1.0], [-1.0, 0.0]])  # (M2', M3') = t (Q2, Q3)
        return t.T @ self.gradient_compliance() @ t

    def shear_centre(self) -> np.ndarray:
        """The point of the section (its two coordinates, as the reference) where a shear
        force bends the beam without twisting it: from the twist of the compliance of
        Timoshenko's beam under the shear forces and the torque about the reference axis
        (the same whatever motion of no energy the fluctuations take)."""
        c = np.linalg.inv(self.timoshenko())
        # the twist of a force (Q2, Q3) at (ys, zs), whose torque is ys Q3 - zs Q2: none
        ys = -c[3, 2] / c[3, 3]
        zs = c[3, 1] / c[3, 3]
        return self.reference + np.array([ys, zs])

    def timoshenko(self) -> np.ndarray:
        """The stiffness of Timoshenko's beam about the reference axis (6 x 6,
        :data:`TIMOSHENKO`): the inverse of the compliance of the energy of the stresses of
        the resultants ``(N, Q2, Q3, M1, M2, M3)``, those of the gradients of the moments
        that carry the shear forces plus those of Euler and Bernoulli of the rest of the
        resultants (the torque about the shear centre...), with the energy that they share
        (:meth:`cross_compliance`)."""
        ce = np.linalg.inv(self.stiffness())
        # (N, Q2, Q3, M1, M2, M3) -> the gradients (M2', M3') = (Q3, -Q2) ...
        t = np.zeros((2, 6))
        t[0, 2], t[1, 1] = 1.0, -1.0
        # ... and the resultants left to the states of Euler and Bernoulli
        p = np.zeros((4, 6))
        p[0, 0] = p[1, 3] = p[2, 4] = p[3, 5] = 1.0
        p -= self.gradient_resultants()[:, :4].T @ t
        cross = p.T @ self.cross_compliance() @ t
        compliance = p.T @ ce @ p + cross + cross.T + t.T @ self.gradient_compliance() @ t
        stiffness = np.linalg.inv(0.5 * (compliance + compliance.T))
        return 0.5 * (stiffness + stiffness.T)

    # -- heat and mass --------------------------------------------------------------------

    def thermal_resultants(self) -> np.ndarray | None:
        """The resultants ``(N, M1, M2, M3)`` of a unit change of temperature of the beam
        held straight (4), or None when no phase expands."""
        if self.empty or self.table.eigen is None or not np.any(self.table.eigen):
            return None
        m = self.mesh
        gp, gw = GAUSS[m.order]
        forces, _ = _thermal_forces(m.nodes, m.elements, m.order, np.ascontiguousarray(self.mat),
                                    self.table.matrices, self.table.eigen, gp, gw)  # fmt: skip
        # Levin: the work of the thermal stress on the strains of the unit generalized
        # strains, their fluctuations and the theory of beams
        return -(self.fluctuations().T @ forces + self._lift_loads()[2]) / self.length

    def mass_matrix(self, materials: dict[int, Material]) -> np.ndarray | None:
        """The mass of the beam per unit length and its inertia (6 x 6, the order of
        :data:`TIMOSHENKO`'s resultants: the translations along the axis, ``y``, ``z``, then
        the rotations about them), about the reference axis; None when a phase that carries
        the beam has no density."""
        if self.empty:
            return None
        m = self.mesh
        phases = np.unique(m.phase)
        if any(materials[int(p)].density is None for p in phases):
            return None
        lookup = {int(p): float(materials[int(p)].density) for p in phases}
        density = np.array([lookup[int(p)] for p in m.phase], dtype=float)
        gp, gw = _CUBIC_RULE
        mu, my, mz, iyy, izz, iyz = _section_moments(
            m.nodes, m.elements, m.order, density, self.axis, float(self.reference[0]),
            float(self.reference[1]), gp, gw) / self.length  # fmt: skip
        out = np.zeros((6, 6))
        out[0, 0] = out[1, 1] = out[2, 2] = mu
        # the moments of a translation about the reference: r x v
        offsets = np.array([[0.0, mz, -my], [-mz, 0.0, 0.0], [my, 0.0, 0.0]])
        out[3:, :3] = offsets
        out[:3, 3:] = offsets.T
        out[3:, 3:] = np.array([[iyy + izz, 0.0, 0.0], [0.0, izz, -iyz], [0.0, -iyz, iyy]])
        return out

    # -- the local fields -----------------------------------------------------------------

    def fields(self, strains=None, *, resultants=None, shear=None, temperature: float = 0.0):
        """The strains and stresses of the elements of the cell (element means, tensor
        components in Voigt order) for given generalized strains ``(e, k1, k2, k3)`` (those
        of the resultants ``S (e, k1, k2, k3)``), or for given ``resultants`` ``(N, M1, M2,
        M3)``, with the shear forces ``shear`` ``(Q2, Q3)`` through the reference axis (the
        stresses of the gradients of the moments that carry them, the states of Euler and
        Bernoulli the rest of the resultants) and a change of ``temperature``: the
        displacement (3 n), and the element means of strain, stress and energy density (the
        dehomogenization of the beam at its reference section)."""
        if (strains is None) == (resultants is None):
            raise ValueError("fields: the generalized strains or the resultants, one of them")
        stiffness = self.stiffness()
        thermal = self.thermal_resultants() if temperature else None
        if resultants is not None:
            given = np.asarray(resultants, dtype=float).reshape(4)
            if thermal is not None:
                given = given - temperature * thermal
            strains = np.linalg.solve(stiffness, given)
        strains = np.asarray(strains, dtype=float).reshape(4)
        m = self.mesh
        extra = np.zeros((3 * m.n_nodes, 0))
        gradient = np.zeros(3 * m.n_nodes)
        if shear is not None:
            q2, q3 = np.asarray(shear, dtype=float).reshape(2)
            gradients = np.array([q3, -q2])
            gradient = self.gradient_displacements() @ gradients
            extra = np.ascontiguousarray((self._warps @ gradients)[:, None])
            # the axial force, torque and moments that the gradients carry, taken from those
            # of the states of Euler and Bernoulli
            carried = gradients @ self.gradient_resultants()[:, :4]
            strains = strains - np.linalg.solve(stiffness, carried)
        w = self.fluctuations() @ strains + gradient
        gp, gw = GAUSS[m.order]
        eigen = self.table.eigen
        if eigen is None:
            eigen = np.zeros((len(self.table.matrices), 6))
        strain, stress, energy = _element_fields(
            m.nodes, m.elements, m.order, self.mat, self.table.matrices,
            np.ascontiguousarray(eigen, dtype=float), float(temperature),
            np.ascontiguousarray(w), np.ascontiguousarray(strains[None, :]), extra, self.axis,
            float(self.reference[0]), float(self.reference[1]), gp, gw)  # fmt: skip
        lifts = np.stack([lift.ravel() for lift in self._lifts()], axis=1)
        return {"displacement": lifts @ strains + w, "strain": strain, "stress": stress,
                "energy": energy}  # fmt: skip


def _entries(problem: BeamProblem, shear: bool, materials) -> dict:
    """The outputs of a beam problem (see :func:`beam_stiffness`)."""
    stiffness = problem.stiffness()
    out = {
        "stiffness": stiffness,
        "compliance": np.linalg.inv(stiffness),
        "names": GENERALIZED,
        "axis": problem.axis,
        "reference": problem.reference.copy(),
        "length": problem.length,
        "tension_centre": problem.tension_centre(),
    }
    thermal = problem.thermal_resultants()
    if thermal is not None:
        out["thermal_resultants"] = thermal
        out["thermal_strains"] = -np.linalg.solve(stiffness, thermal)
    mass = problem.mass_matrix(materials)
    if mass is not None:
        out["mass"] = mass
    if shear:
        out["shear_compliance"] = problem.shear_compliance()
        out["shear_centre"] = problem.shear_centre()
        out["timoshenko"] = problem.timoshenko()
        out["timoshenko_names"] = TIMOSHENKO
    return out


@without_blas_threads
def beam_stiffness(mesh: TetMesh, materials: dict[int, Material], *, axis: int = 0,
                   shear: bool = False, reference=None, **options) -> dict:  # fmt: skip
    """The stiffness of a beam from the cell of its structure periodic along ``axis`` (a
    :class:`~morphogen.mesh.tetra.TetMesh` of its box, the ends matching; see the module):
    ``stiffness`` (4 x 4, Euler and Bernoulli with Saint-Venant's torsion,
    :data:`GENERALIZED`), its ``compliance``, the ``tension_centre``, and when the materials
    give them the ``thermal_resultants`` of a unit change of temperature and the free
    ``thermal_strains``, the ``mass`` matrix per unit length; with ``shear``, Timoshenko's
    ``timoshenko`` stiffness (6 x 6, :data:`TIMOSHENKO`), the ``shear_compliance`` of the
    shear forces and the ``shear_centre``. ``reference``: the point of the section from
    which the moments are taken (two coordinates in cyclic order; the centre of the box).
    ``options``: those of :class:`BeamProblem` (``solver``, ``tol``...)."""
    t0 = time.perf_counter()
    problem = BeamProblem(mesh, materials, axis=axis, reference=reference, **options)
    out = _entries(problem, shear, materials)
    out["time_s"] = round(time.perf_counter() - t0, 4)
    return out


def section_stiffness(section, materials: dict[int, Material], *, shear: bool = False,
                      reference=None, **options) -> dict:  # fmt: skip
    """The stiffness of a prismatic beam from its cross-section, a
    :class:`~morphogen.mesh.triangles.TriMesh` in the plane ``x``-``y`` (holes and the
    outside of the section left out of the mesh): the beam along ``z``, its section
    coordinates ``x`` and ``y`` (``reference``: the point of the section from which the
    moments are taken, the centre of the rectangle of the mesh by default). The cell is one
    layer of tetrahedra across the plane (:meth:`~morphogen.mesh.triangles.TriMesh.layer`),
    whose fields do not vary along the beam, exact for a prismatic beam; the outputs are
    those of :func:`beam_stiffness` (solved by LU unless ``solver`` says otherwise)."""
    layer = section.layer()
    options.setdefault("solver", "direct")  # (a layer: the sparsity of a plane problem)
    options.setdefault("prismatic", True)
    if reference is None:
        lower, upper = np.asarray(section.lower, float), np.asarray(section.upper, float)
        reference = 0.5 * (lower[:2] + upper[:2])
    return beam_stiffness(layer, materials, axis=2, shear=shear, reference=reference, **options)
