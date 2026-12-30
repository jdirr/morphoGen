"""Periodic plates: the stiffness of a plate whose structure is periodic in its plane, by the
finite elements of its cell through its whole thickness (Kirchhoff–Love homogenization).

A plate normal to ``z``, periodic along ``x`` and ``y``, its cell ``Y = ω × (z0, z1)``
through its whole thickness ``h``: under the membrane strains ``E`` and the curvatures ``K``
of its reference plane ``z = zr`` (its middle, unless given), the displacement is

    u_a = (E_ab + (z - zr) K_ab) x_b + w_a,   u_3 = -1/2 K_ab x_a x_b + w_3,

the fluctuation ``w`` periodic along ``x`` and ``y``, the faces ``z0`` and ``z1`` free. The
strain of the first part is ``E + (z - zr) K`` in the plane and nothing across it: the
strain of Kirchhoff and Love. The resultants per unit area of the plate,

    N_ab = h <s_ab>,   M_ab = h <(z - zr) s_ab>

(``<.>`` the mean over the cell, the pores included), follow the generalized strains
linearly,

    [N]   [A    B] [E]
    [M] = [B^T  D] [K],

in the notation of laminates (components 11, 22, 12 and the engineering shears ``2 E12``,
``2 K12``): the stiffness of the plate, symmetric and positive, its energy per unit area
``1/2 (E.A.E + 2 E.B.K + K.D.K)``. ``B`` couples the stretching and the bending: zero for a
cell symmetric about its reference plane, symmetric for a laminate, any 3 x 3 matrix for
other cells. A change of temperature ``dT`` adds the thermal resultants ``dT (N^T, M^T)``;
a free plate stretches and bends by ``-dT [[A, B], [B^T, D]]^-1 (N^T, M^T)`` — the
curvature of a bimetallic strip (Timoshenko). The swelling of phases that absorb a species
(moisture, a solvent) does the same per unit content: the curvatures of hygromorphs.

**Method.** The strains of Kirchhoff and Love of the six unit generalized strains, ``e_j =
E_j + (z - zr) K_j`` in the plane, are taken at the points of integration (exactly on 4-node
tetrahedra as on 10-node ones; the displacements above, quadratic, are not held by 4-node
tetrahedra, whose interpolation of them would add transverse shears): their energies
``G_ij = int e_i : C : e_j`` and the nodal forces ``f_j = int B^T C e_j`` that the
fluctuations ``w_j`` balance, ``K w_j = -f_j``, periodic along ``x`` and ``y``
(:func:`~morphogen.homogenization.fe.periodic_map` with ``axes=(0, 1)``), the faces along
``z`` left free. The stiffness is ``(G_ij + f_i.w_j + w_i.f_j + w_i.K.w_j) / |w|`` and the
thermal resultants the work of the thermal stress on the strains of the unit states,
``-(w_j.f^T + int e_j : C : alpha) / |w|``, ``K`` the stiffness of the mesh, ``f^T`` the
forces of a unit change of temperature and ``|w|`` the area of the cell (Levin's formula,
without another solution). On straight 10-node tetrahedra, which hold the displacements,
the same as their energies to round-off. A cell extruded from a mesh of its section (the
same along ``x`` or ``y``) ties the nodes of each line along that axis (``prismatic``): its
fluctuations are those of the triangles. A plate of homogeneous layers, a laminate, has a
fluctuation along ``z`` only, quadratic in each layer: on a mesh whose faces follow the
layers the 10-node tetrahedra give the stiffness of the classical theory of laminates
(``A = sum Q_k h_k``, ``B`` and ``D`` the moments of the reduced stiffnesses ``Q_k`` of the
layers) to round-off.

References: D. Caillerie, Math. Methods Appl. Sci. 6 (1984) 159; R. V. Kohn, M. Vogelius,
Int. J. Solids Struct. 20 (1984) 333; T. Lewinski, J. J. Telega, Plates, Laminates and
Shells: Asymptotic Analysis and Homogenization (2000); A. Lebee, K. Sab, Int. J. Solids
Struct. 48 (2011) 2878; S. Timoshenko, J. Opt. Soc. Am. 11 (1925) 233.

**Transverse shear** (``plate_stiffness(..., shear=True)``): the theory of the gradient of
the bending moment of Lebee and Sab, its static unknowns the six components of
``R_abc = M_ab,c`` (:data:`BENDING_GRADIENT`), of which the shear forces are
``Q_a = M_ab,b``. A moment that varies along the plane, ``M = R.y``, leaves its stress
``s^(M)(y) : M(y)`` (that of Kirchhoff and Love for the moment of the point) out of
equilibrium by the body force ``f_i = s^(M)_icba R_abc``: the columns of the stresses of
the unit moments, that the shear stress balances. For each unit gradient, the cell solves

    div s^(R) + f = 0,   s^(R) = C : grad^s u^(R),   u^(R) periodic along x and y,

its faces free; the compliance of the bending gradient is the energy of these stresses per
unit area of the cell, ``f = u_i.K.u_j / |w|`` (the energy ``1/2 R.f.R``: a 6 x 6 matrix in
the six gradients ``M11,1 M22,1 M12,1 M11,2 M22,2 M12,2``; Lebee and Sab's Voigt form has
``sqrt 2`` on the third and sixth). Reissner and Mindlin keep its part of the shear forces,
the gradients ``R = 2/3 i.Q``: their shear compliance, its inverse the shear stiffness ``F``
(``Q = F gamma``: Abaqus' transverse shear stiffness ``K11, K12, K22`` of a general shell
section), ``5/6 G h`` for a homogeneous plate (Reissner). The rest, the gradients that the
shear forces leave out, self-balanced (warping), weighs ``||f - f^RM|| / ||f||`` in the
compliance (``warping``): zero for homogeneous plates and laminates of plies of equal
Poisson's ratios, the plate is then one of Reissner and Mindlin; a few per cent for most
others. The loads are integrated exactly on straight 10-node tetrahedra, whose stresses are
linear; a laminate's compliance follows its closed form (Lebee and Sab 2011, Part I eq. 42)
as the fourth power of the size of the elements across its layers.

References (transverse shear): E. Reissner, J. Appl. Mech. 12 (1945) A69; A. Lebee, K. Sab,
Int. J. Solids Struct. 48 (2011) 2878 and 2889 (parts I and II); A. Lebee, K. Sab, Int. J.
Solids Struct. 49 (2012) 2778 (periodic plates); A. Cecchi, K. Sab, Int. J. Solids Struct.
44 (2007) 6055; S. Kelsey, R. A. Gellatly, B. W. Clark, Aircr. Eng. 30 (1958) 294.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from morphogen.homogenization.fe import (
    EDGES,
    GAUSS,
    FEElasticProblem,
    FEThermalProblem,
    _geometry,
    _point_gradients,
    _product,
    _strain_of,
    _thermal_forces,
    periodic_map,
)
from morphogen.homogenization.materials import TRANSPORT, Material, material_table
from morphogen.mesh.tetra import _CUBIC_RULE, TetMesh
from morphogen.settings import without_blas_threads

__all__ = [
    "BENDING_GRADIENT",
    "BOWING",
    "BOWING_ENTRIES",
    "CONDUCTANCE_ENTRIES",
    "GENERALIZED",
    "INERTANCE_ENTRIES",
    "LAMINATE",
    "PERMEANCE_ENTRIES",
    "SHEAR_ENTRIES",
    "SHEAR_KEYS",
    "SOUND_BANDS",
    "SOUND_ENTRIES",
    "PlateConduction",
    "PlateProblem",
    "bowing_entries",
    "conductance_entries",
    "inertance_entries",
    "panel_parameters",
    "panel_sound",
    "permeance_entries",
    "plate_bowing",
    "plate_cell",
    "plate_conductance",
    "plate_displacements",
    "plate_entries",
    "plate_entry_names",
    "plate_inertance",
    "plate_permeance",
    "plate_plane",
    "plate_stiffness",
    "plate_waves",
    "shear_entries",
    "sound_entries",
    "transmission_parameters",
    "write_cell_fields",
]

#: the generalized strains of a plate: membrane strains and curvatures (engineering shears)
GENERALIZED = ("E11", "E22", "E12", "K11", "K22", "K12")
#: the gradients of the bending moment, ``R_abc = M_ab,c`` (Lebee and Sab's order): those
#: along x, then those along y
BENDING_GRADIENT = ("R111", "R221", "R121", "R112", "R222", "R122")
#: the gradients of the part of Reissner and Mindlin of the shear forces, ``R = 2/3 i.Q``
#: (6 x 2): ``R111 = 2/3 Q1``, ``R121 = 1/3 Q2``, ``R222 = 2/3 Q2``, ``R122 = 1/3 Q1``
_SHEAR_FORCES = np.array([[2, 0], [0, 0], [0, 1], [0, 0], [0, 2], [1, 0]]) / 3.0
#: the Voigt form of Lebee and Sab (an orthonormal basis of the third-order tensors)
_MANDEL = np.array([1.0, 1.0, np.sqrt(2.0), 1.0, 1.0, np.sqrt(2.0)])


def plate_displacements(nodes, lower, upper, reference: float | None = None) -> np.ndarray:
    """The displacements of the six unit generalized strains of a plate normal to ``z``
    (:data:`GENERALIZED`: ``E11``, ``E22``, ``2 E12``, ``K11``, ``K22``, ``2 K12``) at
    ``nodes``, the in-plane coordinates from the centre of the box ``lower``-``upper`` and
    ``z`` from the reference plane (its middle by default): ``(6, n, 3)``."""
    nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    zr = 0.5 * (lower[2] + upper[2]) if reference is None else float(reference)
    x = nodes[:, 0] - 0.5 * (lower[0] + upper[0])
    y = nodes[:, 1] - 0.5 * (lower[1] + upper[1])
    z = nodes[:, 2] - zr
    out = np.zeros((6, len(nodes), 3))
    out[0, :, 0] = x
    out[1, :, 1] = y
    out[2, :, 0], out[2, :, 1] = 0.5 * y, 0.5 * x
    out[3, :, 0], out[3, :, 2] = z * x, -0.5 * x * x
    out[4, :, 1], out[4, :, 2] = z * y, -0.5 * y * y
    out[5, :, 0], out[5, :, 1], out[5, :, 2] = 0.5 * z * y, 0.5 * z * x, -0.5 * x * y
    return out


def write_cell_fields(path, mesh: TetMesh, fields: dict):
    """A VTK unstructured grid (``.vtu``) of the local fields of a cell (those of
    :meth:`PlateProblem.fields` or :meth:`~morphogen.homogenization.beam_sections.
    BeamProblem.fields`): its phases, the displacement at the nodes, the strain and stress of
    each element (``strain_11``...: tensor components), the von Mises stress and the energy
    density."""
    from morphogen.io.meshes import write_vtu_tet

    names = ("11", "22", "33", "23", "13", "12")
    stress = np.asarray(fields["stress"], dtype=float)
    data = {}
    for key in ("strain", "stress"):
        for r, name in enumerate(names):
            data[f"{key}_{name}"] = np.asarray(fields[key], dtype=float)[:, r]
    s = stress
    data["von_mises"] = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2
                                       + (s[:, 2] - s[:, 0]) ** 2)
                                + 3.0 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))  # fmt: skip
    data["energy"] = np.asarray(fields["energy"], dtype=float)
    points = {"displacement": np.asarray(fields["displacement"], dtype=float).reshape(-1, 3)}
    return write_vtu_tet(path, mesh, data, points)


@njit(cache=True, inline="always")
def _shape_values(order, bary, out):
    """The shape functions of an element at a point of barycentric coordinates."""
    if order == 1:
        for a in range(4):
            out[a] = bary[a]
        return
    for a in range(4):
        out[a] = bary[a] * (2.0 * bary[a] - 1.0)
    for k in range(6):
        out[4 + k] = 4.0 * bary[EDGES[k, 0]] * bary[EDGES[k, 1]]


@njit(cache=True, inline="always")
def _plate_height(shape, nodes, elements, e, reference):
    """The height ``z - zr`` above the reference plane of a point of the element ``e`` (its
    shape functions ``shape``)."""
    z = -reference
    for a in range(elements.shape[1]):
        z += shape[a] * nodes[elements[e, a], 2]
    return z


@njit(cache=True, inline="always")
def _add_plate_strain(strains, v, z, out):
    """Add to ``out`` (Voigt, engineering shears) the strain of Kirchhoff and Love of the
    generalized strains ``strains[v]`` (``E11, E22, 2 E12, K11, K22, 2 K12``) at the height
    ``z`` above the reference plane: ``E + z K`` in the plane, nothing across it (the strain
    of the displacements of :func:`plate_displacements`, exactly)."""
    out[0] += strains[v, 0] + z * strains[v, 3]
    out[1] += strains[v, 1] + z * strains[v, 4]
    out[5] += strains[v, 2] + z * strains[v, 5]


@njit(cache=True)
def _lift_loads(nodes, elements, order, mat, matrices, reference, gp, gw):
    """The loads of the six unit generalized strains, their strains those of Kirchhoff and
    Love at the points of integration: the nodal forces ``sum_e int B^T C e_j`` (``3 n x
    6``) and their energies ``int e_i : C : e_j`` (6 x 6)."""
    n_el, nn = elements.shape
    out = np.zeros((3 * nodes.shape[0], 6))
    gram = np.zeros((6, 6))
    unit = np.eye(6)
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    lift = np.empty((6, 6))
    sig = np.empty((6, 6))
    for e in range(n_el):
        if mat[e] < 0:
            continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            z = _plate_height(shape, nodes, elements, e, reference)
            for v in range(6):
                for r in range(6):
                    lift[v, r] = 0.0
                _add_plate_strain(unit, v, z, lift[v])
                _product(dm, lift[v], sig[v])
            for v in range(6):
                for u in range(6):
                    acc = 0.0
                    for r in range(6):
                        acc += lift[u, r] * sig[v, r]
                    gram[u, v] += w * acc
            for a in range(nn):
                node = elements[e, a]
                gx, gy, gz = grad[a, 0], grad[a, 1], grad[a, 2]
                for v in range(6):
                    s = sig[v]
                    out[3 * node, v] += w * (gx * s[0] + gz * s[4] + gy * s[5])
                    out[3 * node + 1, v] += w * (gy * s[1] + gz * s[3] + gx * s[5])
                    out[3 * node + 2, v] += w * (gz * s[2] + gy * s[3] + gx * s[4])
    return out, gram


@njit(cache=True)
def _lift_work(nodes, elements, order, mat, matrices, eigen, field, reference, gp, gw):
    """The works ``int e_j : C : a T`` of the strains of Kirchhoff and Love of the six unit
    generalized strains on the stresses of the eigenstrains ``a = eigen[mat_e]`` times a
    nodal field ``T`` (the temperature of each point; 1 everywhere when ``field`` is
    empty): 6."""
    n_el, nn = elements.shape
    out = np.zeros(6)
    unit = np.eye(6)
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    lift = np.empty(6)
    hot = np.empty(6)
    uniform = field.shape[0] == 0
    for e in range(n_el):
        if mat[e] < 0:
            continue
        a = eigen[mat[e]]
        if a[0] == 0.0 and a[1] == 0.0 and a[2] == 0.0 and a[3] == 0.0 and a[4] == 0.0:
            if a[5] == 0.0:
                continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        _product(matrices[mat[e]], a, hot)
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            if not uniform:
                t = 0.0
                for b in range(nn):
                    t += shape[b] * field[elements[e, b]]
                w *= t
            z = _plate_height(shape, nodes, elements, e, reference)
            for v in range(6):
                for r in range(6):
                    lift[r] = 0.0
                _add_plate_strain(unit, v, z, lift)
                acc = 0.0
                for r in range(6):
                    acc += lift[r] * hot[r]
                out[v] += w * acc
    return out


@njit(cache=True)
def _gradient_forces(nodes, elements, order, mat, matrices, states, strains, reference, gp,
                     gw):  # fmt: skip
    """The nodal forces of the six unit gradients of the bending moment (``3 n x 6``, in the
    order of :data:`BENDING_GRADIENT`) from the states of the three unit moments (M11, M22,
    M12): their fluctuations ``states`` (``3 n x 3``) and their generalized strains
    ``strains`` (3 x 6, their strains those of Kirchhoff and Love at the points of
    integration). The gradient along ``c`` of the moment ``ab`` loads the cell with the
    column ``c`` of the stress of the unit moment ``ab``. Returns them with the integrals of
    the shape functions (``n``)."""
    n_el, nn = elements.shape
    out = np.zeros((states.shape[0], 6))
    mass = np.zeros(nodes.shape[0])
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    eps = np.empty(6)
    sig = np.empty((3, 6))
    column = np.zeros(states.shape[0])
    for e in range(n_el):
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            z = _plate_height(shape, nodes, elements, e, reference)
            for v in range(3):
                for a in range(nn):
                    k = elements[e, a]
                    for d in range(3):
                        column[3 * k + d] = states[3 * k + d, v]
                _strain_of(grad, elements, e, column, eps)
                _add_plate_strain(strains, v, z, eps)
                _product(dm, eps, sig[v])
            for a in range(nn):
                k = elements[e, a]
                wa = w * shape[a]
                mass[k] += wa
                for v in range(3):
                    s = sig[v]  # (11, 22, 33, 23, 13, 12)
                    out[3 * k, v] += wa * s[0]  # along x: s11, s12, s13
                    out[3 * k + 1, v] += wa * s[5]
                    out[3 * k + 2, v] += wa * s[4]
                    out[3 * k, 3 + v] += wa * s[5]  # along y: s12, s22, s23
                    out[3 * k + 1, 3 + v] += wa * s[1]
                    out[3 * k + 2, 3 + v] += wa * s[3]
    return out, mass


@njit(cache=True)
def _field_forces(nodes, elements, order, mat, matrices, eigen, field, gp, gw):
    """The nodal forces of the eigenstrains ``eigen[mat_e]`` times a nodal field (the
    temperature of each point), ``sum_e int B^T D eigen T dV``."""
    n_el, nn = elements.shape
    out = np.zeros(3 * nodes.shape[0])
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    shape = np.empty(nn)
    sig = np.empty(6)
    for e in range(n_el):
        if mat[e] < 0:
            continue
        a = eigen[mat[e]]
        if a[0] == 0.0 and a[1] == 0.0 and a[2] == 0.0 and a[3] == 0.0 and a[4] == 0.0:
            if a[5] == 0.0:
                continue
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        _product(matrices[mat[e]], a, sig)
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            t = 0.0
            for b in range(nn):
                t += shape[b] * field[elements[e, b]]
            w *= t
            for b in range(nn):
                k = elements[e, b]
                gx, gy, gz = grad[b, 0], grad[b, 1], grad[b, 2]
                out[3 * k] += w * (gx * sig[0] + gz * sig[4] + gy * sig[5])
                out[3 * k + 1] += w * (gy * sig[1] + gz * sig[3] + gx * sig[5])
                out[3 * k + 2] += w * (gz * sig[2] + gy * sig[3] + gx * sig[4])
    return out


@njit(parallel=True, cache=True)
def _plate_fields(nodes, elements, order, mat, matrices, eigen, dt, u, strains, reference, gp,
                  gw):  # fmt: skip
    """The element means of the strain (tensor components in Voigt order: that of the
    fluctuation ``u`` plus that of Kirchhoff and Love of the generalized strains ``strains``,
    1 x 6), of the stress (with the thermal strain of ``dt``) and of the energy density
    ``1/2 s : (e - e_th)``."""
    n_el, nn = elements.shape
    strain = np.zeros((n_el, 6))
    stress = np.zeros((n_el, 6))
    energy = np.zeros(n_el)
    for e in prange(n_el):
        if mat[e] < 0:
            continue
        x = np.empty((4, 3))
        gl = np.empty((4, 3))
        dev = np.empty((6, 3))
        grad = np.empty((nn, 3))
        shape = np.empty(nn)
        eps = np.empty(6)
        mech = np.empty(6)
        sig = np.empty(6)
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        total = 0.0
        for g in range(gp.shape[0]):
            w = gw[g] * vol * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _shape_values(order, gp[g], shape)
            _strain_of(grad, elements, e, u, eps)
            _add_plate_strain(strains, 0, _plate_height(shape, nodes, elements, e, reference),
                              eps)  # fmt: skip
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
def _mass_moments(nodes, elements, order, density, reference, gp, gw):
    """The integrals of ``rho``, ``rho (z - zr)`` and ``rho (z - zr)^2`` over the
    elements (``density`` per element)."""
    n_el, nn = elements.shape
    out = np.zeros(3)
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
            z = -reference
            for a in range(nn):
                z += shape[a] * nodes[elements[e, a], 2]
            out[0] += w
            out[1] += w * z
            out[2] += w * z * z
    return out


class PlateProblem(FEElasticProblem):
    """The cell of a plate normal to ``z`` on a tetrahedral mesh of its box: periodic along
    ``x`` and ``y``, free on its faces along ``z`` (see the module). The void phases and the
    parts of the box left out of the mesh are holes or the empty cells of a core.
    ``prismatic``: the axis (0: ``x``, 1: ``y``) along which the plate is the same in every
    section, the nodes of each line along it tied (the fluctuations then do not vary along
    it): the cell of a plate extruded from a mesh of its section (a 2-D structure genome,
    :meth:`~morphogen.io.opensg.StructureGenome.plate_cell`), whose fluctuations are then
    those of its triangles exactly; None by default."""

    def __init__(self, mesh: TetMesh, materials: dict[int, Material], *,
                 reference: float | None = None, prismatic: int | None = None,
                 solver: str = "auto", tol: float = 1e-8, maxiter: int | None = None,
                 regularization: float = 1e-12, integration: str = "full") -> None:  # fmt: skip
        if not isinstance(mesh, TetMesh):
            raise TypeError("the cell of a plate is a TetMesh (see morphogen.mesh.conforming)")
        if mesh.whole:
            raise ValueError("whole periodic cells are periodic along the three axes: mesh "
                             "the cell of the plate in its box (cells='box')")  # fmt: skip
        if isinstance(prismatic, bool) or prismatic not in (None, 0, 1):
            raise ValueError(f"prismatic: None, 0 (x) or 1 (y), got {prismatic!r}")
        self.prismatic = None if prismatic is None else int(prismatic)
        super().__init__(mesh, materials, "periodic", solver=solver, tol=tol, maxiter=maxiter,
                         regularization=regularization, integration=integration)  # fmt: skip
        self.lower = np.asarray(mesh.lower, dtype=float)
        self.upper = np.asarray(mesh.upper, dtype=float)
        size = self.upper - self.lower
        self.thickness = float(size[2])
        self.area = float(size[0] * size[1])
        middle = 0.5 * (self.lower[2] + self.upper[2])
        self.reference = middle if reference is None else float(reference)
        self._fluctuations = None
        self._loads = None
        self._single = None
        self._gradients = None
        self.infos: list = []

    # -- the reduced unknowns: periodic along x and y, the translations held --------------

    def _reduction(self, key):
        if key[0] != "plate":
            return super()._reduction(key)
        t_nodes, masters, counts = periodic_map(self.mesh, (0, 1))
        if counts["interpolated"]:
            import logging

            logging.getLogger("morphogen").warning(
                "plate: periodic conditions on non-matching faces: %d nodes interpolated; "
                "the results are approximate", counts["interpolated"])  # fmt: skip
        if self.prismatic is not None:
            t_nodes, masters = self._lines(t_nodes, masters)
        t = sp.kron(t_nodes, sp.identity(3), format="csr")
        rep = (masters[:, None] * 3 + np.arange(3)).ravel()
        fixed = np.zeros(t.shape[1], dtype=bool)
        if self._connected():
            fixed[:3] = True  # the translations: the fluctuation zero at one master node
        keep = np.flatnonzero(~fixed)
        return t[:, keep].tocsr(), rep[keep]

    def _lines(self, t_nodes, masters) -> tuple[sp.csr_matrix, np.ndarray]:
        """The periodic map ``t_nodes`` (nodes x masters) with the masters on each line along
        the axis ``prismatic`` (the same point of the section, to 1e-9 of the size of the
        mesh) sharing their displacement, and the first master of each line. In a layer of
        ten-node tetrahedra over six-node triangles, the nodes halfway across it are on the
        lines of the nodes of the triangles, so that the tied fluctuations are those of the
        triangles exactly."""
        nodes = self.mesh.nodes[masters]
        across = [1, 2] if self.prismatic == 0 else [0, 2]
        span = float(np.ptp(self.mesh.nodes, axis=0).max()) or 1.0
        keys = np.round(nodes[:, across] / (1e-9 * span)).astype(np.int64)
        _, first, line = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        m = len(masters)
        tie = sp.csr_matrix((np.ones(m), (np.arange(m), line.ravel())), shape=(m, first.size))
        return (t_nodes @ tie).tocsr(), masters[first]

    def _reduce(self, key, k, t, rep) -> sp.csr_matrix:
        if key[0] != "plate":
            return super()._reduce(key, k, t, rep)
        reduced = (t.T @ k @ t).tocsr()
        # its translations held, a cell of one piece needs no shift of the diagonal (which
        # would change the bending stiffness of a cell of stiff and soft phases by ~1e-7)
        return reduced if self._connected() else self._regularized(reduced)

    def _connected(self) -> bool:
        """Whether the material of the cell is one piece (its elements joined by their
        nodes), its translations then held at one node; else a shift of the diagonal
        (``regularization``) holds them."""
        if self._single is None:
            self._single = bool(self.empty or self.mesh.components()[1] == 1)
        return self._single

    # -- the stiffness of Kirchhoff and Love ----------------------------------------------

    def _lifts(self) -> np.ndarray:
        """The displacements of the six unit generalized strains at the nodes
        (:func:`plate_displacements`), ``(3 n, 6)``."""
        lifts = plate_displacements(self.mesh.nodes, self.lower, self.upper, self.reference)
        return np.stack([lift.ravel() for lift in lifts], axis=1)

    def _lift_loads(self) -> tuple[np.ndarray, np.ndarray]:
        """The loads of the six unit generalized strains, their strains those of Kirchhoff
        and Love at the points of integration: the nodal forces (``3 n x 6``) and their
        energies (6 x 6). With ``integration="bbar"``, those of their displacements at the
        nodes, ``K L`` and ``L^T K L`` (the volume change of the mean dilatation of the
        matrix; exact on straight 10-node tetrahedra, which hold the displacements)."""
        if self._loads is None:
            if self.integration == "bbar" and self.mesh.order == 2:
                lifts = self._lifts()
                forces = self._stiffness() @ lifts
                self._loads = (np.ascontiguousarray(forces), lifts.T @ forces)
            else:
                m = self.mesh
                gp, gw = _CUBIC_RULE  # (exact for the strains, linear, times the gradients)
                self._loads = _lift_loads(m.nodes, m.elements, m.order, self.mat,
                                          self.table.matrices, self.reference, gp,
                                          gw)  # fmt: skip
        return self._loads

    def _lift_work(self, mat, matrices, eigen, field=None) -> np.ndarray:
        """The works of the strains of Kirchhoff and Love of the six unit generalized strains
        on the stresses of the eigenstrains ``eigen`` of the materials (``mat``, ``matrices``:
        those of a material table of the mesh), times a nodal ``field`` if given (6)."""
        m = self.mesh
        field = np.zeros(0) if field is None else np.ascontiguousarray(field, dtype=float)
        gp, gw = _CUBIC_RULE  # (exact for a quadratic field on straight 10-node elements)
        return _lift_work(m.nodes, m.elements, m.order, np.ascontiguousarray(mat),
                          np.ascontiguousarray(matrices, dtype=float),
                          np.ascontiguousarray(eigen, dtype=float), field, self.reference, gp,
                          gw)  # fmt: skip

    def fluctuations(self) -> np.ndarray:
        """The fluctuations of the six unit generalized strains, ``(3 n, 6)`` (the columns
        in the order of :data:`GENERALIZED`): periodic along ``x`` and ``y``, they balance
        the stresses of the strains of Kirchhoff and Love (see the module)."""
        if self._fluctuations is None:
            forces = self._lift_loads()[0]
            columns = []
            for j in range(6):
                w, info = self._solve(("plate",), -forces[:, j])
                columns.append(w)
                self.infos.append(info)
            self._fluctuations = np.stack(columns, axis=1)
        return self._fluctuations

    def unit_displacements(self) -> np.ndarray:
        """The displacements of the six unit generalized strains, ``(3 n, 6)`` (the columns
        in the order of :data:`GENERALIZED`): those of Kirchhoff and Love at the nodes
        (:func:`plate_displacements`) plus the :meth:`fluctuations` — for display: the
        strains of the cell are those of the fluctuations plus those of Kirchhoff and Love at
        each point, which 4-node tetrahedra do not interpolate."""
        return self._lifts() + self.fluctuations()

    def stiffness(self) -> np.ndarray:
        """The stiffness ``[[A, B], [B^T, D]]`` of the plate (6 x 6)."""
        if self.empty:
            return np.zeros((6, 6))
        w = self.fluctuations()
        forces, gram = self._lift_loads()
        abd = (gram + forces.T @ w + w.T @ forces + w.T @ (self._stiffness() @ w)) / self.area
        return 0.5 * (abd + abd.T)

    # -- the transverse shear: the gradient of the bending moment -------------------------

    def gradient_displacements(self) -> np.ndarray:
        """The displacements of the six unit gradients of the bending moment,
        ``(3 n, 6)`` (:data:`BENDING_GRADIENT`), periodic along ``x`` and ``y``: those that
        balance the body forces of the stresses of the unit moments (see the module)."""
        if self._gradients is None:
            compliance = np.linalg.inv(self.stiffness())
            # the states of the unit moments (N = 0): their generalized strains and their
            # fluctuations
            strains = np.ascontiguousarray(compliance[:, 3:].T)
            states = np.ascontiguousarray(self.fluctuations() @ compliance[:, 3:])
            m = self.mesh
            gp, gw = _CUBIC_RULE  # exact for the stresses (linear) times the shapes
            forces, mass = _gradient_forces(m.nodes, m.elements, m.order, self.mat,
                                            self.table.matrices, states, strains,
                                            self.reference, gp, gw)  # fmt: skip
            # without resultant (the unit moments stretch nothing and shear no section):
            # the round-off of the solutions of the moments taken out
            total = forces.reshape(-1, 3, 6).sum(axis=0)
            forces -= (mass[:, None, None] * total[None] / mass.sum()).reshape(-1, 6)
            columns = []
            for j in range(6):
                w, info = self._solve(("plate",), forces[:, j])
                columns.append(w)
                self.infos.append(info)
            self._gradients = np.stack(columns, axis=1)
        return self._gradients

    def bending_gradient(self) -> np.ndarray:
        """The compliance of the bending gradient (6 x 6, :data:`BENDING_GRADIENT`): the
        energy of the stresses of its unit gradients per unit area of the cell."""
        if self.empty:
            return np.zeros((6, 6))
        u = self.gradient_displacements()
        f = u.T @ (self._stiffness() @ u) / self.area
        return 0.5 * (f + f.T)

    # -- heat, swelling and mass ----------------------------------------------------------

    def _eigen_resultants(self, mat, matrices, eigen, forces=None, field=None) -> np.ndarray:
        """The resultants of the plate held flat (6) under the eigenstrains ``eigen`` of the
        materials of a material table of its mesh (``mat``, ``matrices``), times a nodal
        ``field`` if given (Levin's relation): the work of their stresses on the strains of
        the unit generalized strains, those of their fluctuations (``forces``: the nodal
        forces of the eigenstrains, computed if not given) and those of Kirchhoff and
        Love."""
        m = self.mesh
        if forces is None:
            if field is None:
                gp, gw = GAUSS[m.order]
                forces, _ = _thermal_forces(m.nodes, m.elements, m.order,
                                            np.ascontiguousarray(mat), matrices, eigen, gp,
                                            gw)  # fmt: skip
            else:
                gp, gw = _CUBIC_RULE  # (exact for a quadratic field on straight elements)
                forces = _field_forces(m.nodes, m.elements, m.order, np.ascontiguousarray(mat),
                                       matrices, eigen, np.ascontiguousarray(field, dtype=float),
                                       gp, gw)  # fmt: skip
        work = self.fluctuations().T @ forces + self._lift_work(mat, matrices, eigen, field)
        return -work / self.area

    def _resultants(self, table) -> np.ndarray | None:
        """The resultants of the plate held flat (6) under the eigenstrains of a material
        table (those of its unit change), or None without any."""
        if self.empty or table.eigen is None or not np.any(table.eigen):
            return None
        return self._eigen_resultants(table.mat, table.matrices, table.eigen)

    def field_resultants(self, field: np.ndarray, table=None) -> np.ndarray:
        """The resultants of the plate held flat (6) under the eigenstrains of a material
        table (by default those of a unit change of temperature) times a nodal ``field``
        of the mesh of the problem (the temperature of each point), Levin's relation."""
        if self.empty:
            return np.zeros(6)
        table = self.table if table is None else table
        m = self.mesh
        if table.eigen is None or not np.any(table.eigen):
            return np.zeros(6)
        field = np.ascontiguousarray(field, dtype=float)
        if field.shape != (m.n_nodes,):
            raise ValueError(f"the field: one value per node of the plate ({m.n_nodes})")
        return self._eigen_resultants(table.mat, table.matrices, table.eigen, field=field)

    def mass_moments(self, materials: dict[int, Material]) -> np.ndarray | None:
        """The mass of the plate per unit area and its first and second moments about the
        reference plane (3: ``int rho``, ``int rho (z - zr)``, ``int rho (z - zr)^2`` over
        the cell, per unit area), from the densities of the materials; None when a phase
        that carries the plate has none."""
        if self.empty:
            return None
        m = self.mesh
        phases = np.unique(m.phase)
        if any(materials[int(p)].density is None for p in phases):
            return None
        lookup = {int(p): float(materials[int(p)].density) for p in phases}
        density = np.array([lookup[int(p)] for p in m.phase], dtype=float)
        gp, gw = _CUBIC_RULE  # (exact for (z - zr)^2 on straight elements)
        return _mass_moments(m.nodes, m.elements, m.order, density, self.reference, gp,
                             gw) / self.area  # fmt: skip

    def thermal_resultants(self) -> np.ndarray | None:
        """The resultants ``(N^T, M^T)`` of a unit change of temperature of the plate held
        flat (6), or None when no phase expands."""
        return None if self.empty else self._resultants(self.table)

    def fields(self, strains=None, *, resultants=None, shear=None, temperature: float = 0.0):
        """The strains and stresses of the elements of the cell (element means, tensor
        components in Voigt order) for given generalized strains (6, :data:`GENERALIZED`)
        or given ``resultants`` ``(N11, N22, N12, M11, M22, M12)``, with the transverse
        shear forces ``shear`` ``(Q1, Q2)`` (the gradients of the bending moment of
        Reissner and Mindlin, ``R = 2/3 i.Q``: those of :meth:`gradient_displacements`) and
        a change of ``temperature``: the local fields of the plate at its reference point
        (its dehomogenization). Returns the displacement (``3 n``), and the element means of
        the ``strain``, the ``stress`` and the ``energy`` density ``1/2 s : (e - e_th)``."""
        if (strains is None) == (resultants is None):
            raise ValueError("fields: the generalized strains or the resultants, one of them")
        if resultants is not None:
            given = np.asarray(resultants, dtype=float).reshape(6)
            thermal = self.thermal_resultants() if temperature else None
            if thermal is not None:
                given = given - temperature * thermal
            strains = np.linalg.solve(self.stiffness(), given)
        strains = np.asarray(strains, dtype=float).reshape(6)
        w = self.fluctuations() @ strains
        if shear is not None:
            gradients = _SHEAR_FORCES @ np.asarray(shear, dtype=float).reshape(2)
            w = w + self.gradient_displacements() @ gradients
        m = self.mesh
        gp, gw = GAUSS[m.order]
        eigen = self.table.eigen
        if eigen is None:
            eigen = np.zeros((len(self.table.matrices), 6))
        strain, stress, energy = _plate_fields(
            m.nodes, m.elements, m.order, np.ascontiguousarray(self.mat), self.table.matrices,
            np.ascontiguousarray(eigen, dtype=float), float(temperature), np.ascontiguousarray(w),
            np.ascontiguousarray(strains[None, :]), self.reference, gp, gw)  # fmt: skip
        return {"displacement": self._lifts() @ strains + w, "strain": strain, "stress": stress,
                "energy": energy}  # fmt: skip

    def swelling_resultants(self, materials: dict[int, Material]) -> np.ndarray | None:
        """The resultants of a unit content of an absorbed species, the plate held flat (6),
        each material swelling by its ``swelling``; None when none swells."""
        if self.empty or not any(m.swelling is not None for m in materials.values()):
            return None
        from morphogen.homogenization.poroelastic import swelling_materials

        m = self.mesh
        table = material_table(m.phase, swelling_materials(materials), self.physics,
                               grains=m.cell, orientations=m.orientations)  # fmt: skip
        return self._resultants(table)


class PlateConduction(FEThermalProblem):
    """The cell of a plate normal to ``z`` for a transport phenomenon (heat, or ``physics``
    any other of :data:`~morphogen.homogenization.materials.TRANSPORT`), periodic along
    ``x`` and ``y``: its faces along ``z`` insulated under the gradients of its plane (its
    sheet conductance), or at the potentials 0 and 1 across it, the fluctuation zero on them
    (its conductance across). The phases that do not conduct are left out as pores."""

    def __init__(self, mesh: TetMesh, materials: dict[int, Material], *,
                 physics: str = "thermal", solver: str = "auto", tol: float = 1e-8,
                 maxiter: int | None = None, regularization: float = 1e-12) -> None:  # fmt: skip
        if not isinstance(mesh, TetMesh):
            raise TypeError("the cell of a plate is a TetMesh (see morphogen.mesh.conforming)")
        if mesh.whole:
            raise ValueError("whole periodic cells are periodic along the three axes: mesh "
                             "the cell of the plate in its box (cells='box')")  # fmt: skip
        super().__init__(mesh, materials, "periodic", solver=solver, tol=tol, maxiter=maxiter,
                         regularization=regularization, physics=physics)  # fmt: skip
        self.lower = np.asarray(mesh.lower, dtype=float)
        self.upper = np.asarray(mesh.upper, dtype=float)
        size = self.upper - self.lower
        self.thickness = float(size[2])
        self.area = float(size[0] * size[1])
        self._across = None

    def _reduction(self, key):
        if key[0] != "plate_across":
            return super()._reduction(key)
        t, masters, _ = periodic_map(self.mesh, (0, 1))
        faces = np.union1d(self.mesh.face_nodes(2, 0), self.mesh.face_nodes(2, 1))
        keep = np.flatnonzero(~np.isin(masters, faces))  # (the potentials of the faces held)
        return t[:, keep].tocsr(), masters[keep]

    def _reduce(self, key, k, t, rep):
        if key[0] == "plate_across":
            return self._regularized((t.T @ k @ t).tocsr())
        return super()._reduce(key, k, t, rep)

    def sheet(self) -> np.ndarray:
        """The sheet conductance (2 x 2): the potential's gradients along ``x`` and ``y`` to
        the flux through a unit width of the plate, its faces insulated."""
        if self.empty:
            return np.zeros((2, 2))
        k = self._stiffness()
        x = self.mesh.nodes - 0.5 * (self.lower + self.upper)
        columns = []
        for axis in (0, 1):
            lift = x[:, axis].copy()
            w, _ = self._solve(("plate",), -(k @ lift))
            columns.append(lift + w)
        u = np.stack(columns, axis=1)
        sheet = u.T @ (k @ u) / self.area
        return 0.5 * (sheet + sheet.T)

    def across_field(self) -> np.ndarray:
        """The potential of a unit difference between the faces of the plate, 0 on its
        lower face and 1 on its upper one, at the nodes of its mesh."""
        if self._across is None:
            k = self._stiffness()
            lift = (self.mesh.nodes[:, 2] - self.lower[2]) / self.thickness
            w, _ = self._solve(("plate_across",), -(k @ lift))
            self._across = lift + w
        return self._across

    def across(self) -> float:
        """The conductance across per unit area: the flux of a unit difference of potential
        between the faces of the plate."""
        if self.empty:
            return 0.0
        u = self.across_field()
        return float(u @ (self._stiffness() @ u) / self.area)


def plate_conductance(mesh: TetMesh, materials: dict[int, Material], *,
                      physics: str = "thermal", solver: str = "auto", tol: float = 1e-8,
                      maxiter: int | None = None) -> dict:  # fmt: skip
    """The conductance of a plate periodic in its plane from the mesh of its cell through its
    whole thickness (normal to ``z``; heat, or ``physics`` another transport phenomenon,
    with the coefficients of the materials for it).

    Returns ``sheet`` (2 x 2: its sheet conductance, faces insulated: a conductivity times
    a length), ``in_plane`` (its mean conductivity along its plane, ``sheet / h``),
    ``across`` (its conductance across per unit area, faces at given potentials: a
    conductivity over a length), ``conductivity_across`` (``across h``), ``resistance``
    (``1 / across``), ``thickness``, ``area`` and ``physics``. Layers have the sheet
    conductance ``sum k_i h_i`` and the resistance ``sum h_i / k_i``; rods through the
    plate, as thermal vias, the conductivity across of their volume fractions."""
    start = time.perf_counter()
    problem = PlateConduction(mesh, materials, physics=physics, solver=solver, tol=tol,
                              maxiter=maxiter)  # fmt: skip
    sheet, across = problem.sheet(), problem.across()
    h = problem.thickness
    return {"sheet": sheet, "in_plane": sheet / h, "across": across,
            "conductivity_across": across * h,
            "resistance": 1.0 / across if across > 0 else float("inf"),
            "thickness": h, "area": problem.area, "physics": problem.physics,
            "seconds": time.perf_counter() - start}  # fmt: skip


def conductance_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the conductance of a plate (:func:`plate_conductance`):
    ``K11, K12, K22`` (its sheet conductance), ``k11, k12, k22`` (its conductivity along its
    plane), ``G`` (its conductance across per unit area), ``k33`` (its conductivity across)
    and ``R`` (its resistance across)."""
    out: dict[str, float] = {}
    for name, key in (("K", "sheet"), ("k", "in_plane")):
        m = np.asarray(result[key], dtype=float)
        out.update({f"{name}{i + 1}{j + 1}": float(m[i, j]) for i in range(2) for j in range(i, 2)})
    for name, key in (("G", "across"), ("k33", "conductivity_across"), ("R", "resistance"),
                      ("thickness", "thickness")):  # fmt: skip
        out[name] = float(result[key])
    return out


#: the entries of the conductance of a plate
#: the scalar entries of the bowing of a plate (:func:`bowing_entries`)
BOWING_ENTRIES = (*(f"{p}{c}" for p in ("N", "M", "alpha", "kappa") for c in ("1", "2", "6")),
                  "G", "thickness")  # fmt: skip
#: the transport phenomena that bow a plate, and the eigenstrains of their potential
BOWING = {"thermal": "expansion", "diffusion": "swelling"}


def plate_bowing(mesh: TetMesh, materials: dict[int, Material], *, physics: str = "thermal",
                 reference: float | None = None, solver: str = "auto", tol: float = 1e-8,
                 maxiter: int | None = None,
                 problem: PlateProblem | None = None) -> dict:  # fmt: skip
    """The bowing of a plate periodic in its plane under a unit difference of temperature
    between its faces, their mean unchanged (the upper face the warmer): the temperature of
    the conduction across the cell (:meth:`PlateConduction.across_field`, its faces at
    -1/2 and +1/2, the conductivities of the materials) expands its phases, and Levin's
    relation on the cell of the plate held flat gives its resultants. With ``physics=
    "diffusion"``, the content of an absorbed species across the plate (the diffusivities;
    a humid face and a dry one) swells its phases (``Material(swelling=...)``): the cupping
    of panels, hygromorphs in a gradient.

    Returns ``resultants`` (``N`` and ``M`` of the plate held flat per unit difference, 6),
    ``strains`` and ``curvatures`` (3 each, engineering shears: those of the free plate per
    unit difference), ``conductance`` (across, per unit area), ``thickness``,
    ``reference`` and ``physics``. A homogeneous plate curves by ``alpha / h`` without
    stretching; a laminate has the temperature of its layers in series. ``problem``: a
    :class:`PlateProblem` of the same mesh and materials whose solutions are taken (those
    of :func:`plate_stiffness`); by default a new one."""
    if physics not in BOWING:
        raise ValueError(f"physics: one of {list(BOWING)} (the temperature or the content of an "
                         "absorbed species across the plate)")  # fmt: skip
    from scipy.spatial import cKDTree

    start = time.perf_counter()
    conduction = PlateConduction(mesh, materials, physics=physics, solver=solver, tol=tol,
                                 maxiter=maxiter)  # fmt: skip
    if problem is None:
        problem = PlateProblem(mesh, materials, reference=reference, solver=solver, tol=tol,
                               maxiter=maxiter)  # fmt: skip
    out = {"thickness": problem.thickness, "reference": problem.reference, "physics": physics}
    if problem.empty or conduction.empty:
        raise ValueError("the bowing of a plate: its phases carry it and conduct across it")
    potential = conduction.across_field() - 0.5  # (the faces at -1/2 and +1/2)
    m = problem.mesh
    distance, index = cKDTree(conduction.mesh.nodes).query(m.nodes)
    if distance.max() > 1e-9 * float(np.max(m.upper - m.lower)):
        raise ValueError("the phases that carry the plate conduct across it too (their "
                         f"{TRANSPORT[physics]}: not zero)")  # fmt: skip
    table = None
    if physics == "diffusion":
        from morphogen.homogenization.poroelastic import swelling_materials

        table = material_table(m.phase, swelling_materials(materials), problem.physics,
                               grains=m.cell, orientations=m.orientations)  # fmt: skip
    resultants = problem.field_resultants(potential[index], table)
    free = -np.linalg.solve(problem.stiffness(), resultants)
    out.update({"resultants": resultants, "strains": free[:3], "curvatures": free[3:],
                "conductance": conduction.across(),
                "seconds": time.perf_counter() - start})  # fmt: skip
    return out


def bowing_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the bowing of a plate (:func:`plate_bowing`) per unit
    difference between its faces: ``N1``, ``N2``, ``N6`` and ``M1``... (the plate held
    flat), ``alpha1``... and ``kappa1``... (the strains and curvatures of the free plate,
    engineering shears 6), ``G`` (its conductance across) and ``thickness``."""
    values = np.concatenate([result["resultants"], result["strains"], result["curvatures"]])
    out = dict(zip(BOWING_ENTRIES[:12], (float(v) for v in values), strict=True))
    out["G"] = float(result["conductance"])
    out["thickness"] = float(result["thickness"])
    return out


CONDUCTANCE_ENTRIES = ("K11", "K12", "K22", "k11", "k12", "k22", "G", "k33", "R", "thickness")


def _ladder(length: float, first: float, ratio: float, cap: float = np.inf) -> np.ndarray:
    """The thicknesses of layers filling ``length``, from ``first``, each ``ratio`` times
    the one before up to ``cap`` (a last one thinner than half the one before merged into
    it), scaled to fill ``length`` exactly."""
    steps: list[float] = []
    while sum(steps) < length * (1.0 - 1e-12):
        steps.append(min(first * ratio ** len(steps), cap))
    out = np.asarray(steps)
    if len(out) > 1 and out[-1] < 0.5 * out[-2]:
        out = np.concatenate([out[:-2], [out[-2] + out[-1]]])
    return out * (length / out.sum())


def _hole_sizes(plane, void: np.ndarray) -> tuple[float, float]:
    """The median length of the sides of the triangles at the edges of the holes (the
    triangles of ``void``), and of those of the triangles in them."""
    lin = plane.linear()
    tri = np.asarray(lin.elements)
    void = np.asarray(void, dtype=bool)
    sides = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(tri)), 3)
    keys, inverse, counts = np.unique(sides, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    voids_on = np.bincount(inverse, weights=void[owner].astype(float), minlength=len(keys))
    edge = (counts == 2) & (voids_on == 1.0)  # a void triangle on one side, a solid on the other
    length = np.linalg.norm(lin.nodes[keys[:, 0]] - lin.nodes[keys[:, 1]], axis=1)
    within = float(np.median(length[np.unique(inverse[void[owner]])]))
    return (float(np.median(length[edge])) if edge.any() else within), within


def _open_area(plane, void: np.ndarray) -> float:
    """The fraction of the plane in the triangles of ``void`` (curved as they are)."""
    areas = np.abs(plane.areas())
    return float(areas[np.asarray(void, dtype=bool)].sum() / areas.sum())


def _hole_perimeter(plane, void: np.ndarray) -> float:
    """The length of the edges of the holes (the sides between a triangle of ``void`` and
    one of a solid phase; curved, through their middle nodes) per unit area of the
    plane."""
    tri = np.asarray(plane.elements)
    void = np.asarray(void, dtype=bool)
    middles = (3, 4, 5) if plane.order == 2 else (None, None, None)
    pairs = [(a, b, m) for (a, b), m in zip(((0, 1), (1, 2), (2, 0)), middles, strict=True)]
    ends = np.concatenate([np.sort(tri[:, [a, b]], axis=1) for a, b, _ in pairs])
    owner = np.tile(np.arange(len(tri)), 3)
    keys, inverse, counts = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    voids_on = np.bincount(inverse, weights=void[owner].astype(float), minlength=len(keys))
    wall = ((counts == 2) & (voids_on == 1.0))[inverse] & void[owner]  # once, on its void side
    xy = plane.nodes
    total = 0.0
    for k, (a, b, m) in enumerate(pairs):
        rows = wall[k * len(tri) : (k + 1) * len(tri)]
        chords = [(a, b)] if m is None else [(a, m), (m, b)]  # (curved: through the middle)
        for i, j in chords:
            total += float(np.linalg.norm(xy[tri[rows, i]] - xy[tri[rows, j]], axis=1).sum())
    area = float(np.prod(np.asarray(plane.upper) - np.asarray(plane.lower)))
    return float(total) / area


def plate_plane(mesh: TetMesh):
    """The mesh of the plane under the cell of a plate stacked over it
    (:func:`plate_cell`): the lower faces of the elements of its first layer of the phases
    of the plane (of its first layer, if each is of one phase), their phases and grains
    those of the elements; six-node triangles under ten-node tetrahedra, curved as they
    are."""
    from morphogen.mesh.triangles import TriMesh

    meta = mesh.metadata.get("plate_cell")
    if meta is None:
        raise ValueError("plate_plane: the cell of a plate stacked over a mesh of its plane "
                         "(plate_cell)")  # fmt: skip
    heights = list(meta["heights"])
    layers = len(heights) - 1
    phases = meta.get("phases") or [None] * layers
    k = next((i for i, value in enumerate(phases) if value is None), 0)  # (else: as in layer 0)
    per = mesh.n_elements // layers  # (three tetrahedra per prism, layer after layer)
    first = np.arange(k * per, (k + 1) * per, 3)  # the first of each prism: its face 012 below
    corners = [0, 1, 2, 4, 5, 6] if mesh.order == 2 else [0, 1, 2]  # (the edges 01, 12, 02)
    elements = mesh.elements[first][:, corners]
    used, inverse = np.unique(elements, return_inverse=True)
    return TriMesh(mesh.nodes[used, :2], inverse.reshape(elements.shape), mesh.phase[first],
                   mesh.lower[:2], mesh.upper[:2], periodic=mesh.periodic,
                   cell=None if mesh.cell is None else mesh.cell[first],
                   orientations=mesh.orientations, z=float(heights[k]),
                   thickness=float(heights[k + 1] - heights[k]))  # fmt: skip


def _stack(mesh: TetMesh) -> list[tuple[float, np.ndarray]]:
    """The layers of the cell of a plate (:func:`plate_cell`), their thicknesses and the
    phases of the triangles of the plane in each (read from its elements, the first of each
    prism), the neighbouring layers of elements of the same phases merged."""
    heights = np.asarray(mesh.metadata["plate_cell"]["heights"], dtype=float)
    layers = len(heights) - 1
    per = mesh.n_elements // layers
    out: list[list] = []
    for k in range(layers):
        phases = np.asarray(mesh.phase[k * per : (k + 1) * per : 3], dtype=np.int64)
        if out and np.array_equal(out[-1][1], phases):
            out[-1][0] += heights[k + 1] - heights[k]
        else:
            out.append([heights[k + 1] - heights[k], phases])
    return [(float(t), phases) for t, phases in out]


def _fluid_stack(mesh: TetMesh, materials: dict[int, Material], fluid, step, ratio,
                 name: str) -> dict:  # fmt: skip
    """The stack of the plate of the cell ``mesh`` between two layers of fluid ``fluid``
    thick (by default half the longest side of the cell), periodic along ``z``, its layers
    of elements ``step`` thick at the faces of its layers (by default the sides of the
    triangles at the edges of the holes), each ``ratio`` times thicker away from them: the
    flows through the holes of :func:`plate_permeance` and :func:`plate_inertance`."""
    if not isinstance(mesh, TetMesh) or "plate_cell" not in mesh.metadata:
        raise TypeError(f"{name}: the cell of a plate stacked over a mesh of its plane "
                        "(plate_cell)")  # fmt: skip
    plane = plate_plane(mesh)
    void_phases = {int(q) for q in np.unique(mesh.phase) if materials[int(q)].void}
    if not void_phases:
        raise ValueError(f"{name}: the plate has no holes (no void phase)")
    layers = _stack(mesh)
    screens = []  # the masks of the holes of the layers that are not all fluid
    for k, (_, phases) in enumerate(layers):
        void = np.isin(phases, list(void_phases))
        if not void.any():
            solid = sorted({int(q) for q in phases})
            raise ValueError(f"{name}: the layer {k} of the solid phases {solid} stops the "
                             "flow (the layers: with holes, or of a void phase)")  # fmt: skip
        if not void.all():
            screens.append(void)
    if not screens:
        raise ValueError(f"{name}: the plate has no holes (its layers all fluid)")
    side = float(np.max(np.asarray(plane.upper) - np.asarray(plane.lower)))
    f = 0.5 * side if fluid is None else float(fluid)
    if not f > 0.0:
        raise ValueError(f"{name}: layers of fluid of a positive thickness")
    if not ratio >= 1.0:
        raise ValueError(f"{name}: a ratio of the layers of at least 1")
    sizes = [_hole_sizes(plane, void) for void in screens]
    at_edges, within = min(a for a, _ in sizes), min(w for _, w in sizes)
    first = at_edges if step is None else float(step)
    if not first > 0.0:
        raise ValueError(f"{name}: a positive step")
    open_area = _open_area(plane, screens[0])
    perimeter = _hole_perimeter(plane, screens[0])
    # across the screens, up to the size of the triangles in the holes, or half their
    # viscous length 2 A / P (the radius of round ones) in long holes, where the flow is
    # that of their tubes
    cap = max(within, first, open_area / perimeter if perimeter > 0.0 else 0.0)
    fluid_phase = min(void_phases)
    steps, phases_of = [], []
    for t, phases in layers:  # each layer finer toward its faces
        gap = bool(np.isin(phases, list(void_phases)).all())
        half = _ladder(0.5 * t, first, ratio, cap=np.inf if gap else cap)
        steps.append(np.concatenate([half, half[::-1]]))
        phases_of += [fluid_phase if gap else phases] * (2 * len(half))
    across = np.concatenate(steps)
    out = _ladder(f, first, ratio)  # (finer toward the plate)
    heights = np.concatenate([[0.0], np.cumsum(np.concatenate([out[::-1], across, out]))])
    phases_of = [fluid_phase] * len(out) + phases_of + [fluid_phase] * len(out)
    return {"cell": plate_cell(plane, heights, phases_of), "plane": plane,
            "voids": sorted(void_phases), "period": float(heights[-1]), "fluid": f,
            "thickness": float(sum(t for t, _ in layers)),
            "open_area": open_area, "perimeter": perimeter,
            "layers": {"plate": len(across), "fluid": len(out)}, "step": first}  # fmt: skip


def _stack_entries(stack: dict) -> dict:
    """The description of a stack of :func:`_fluid_stack` in the results."""
    keys = ("period", "fluid", "thickness", "open_area", "perimeter", "layers", "step")
    return {k: stack[k] for k in keys}


#: the scalar entries of the permeance of a plate (:func:`permeance_entries`)
PERMEANCE_ENTRIES = ("permeance", "resistance", "open_area", "thickness")


def permeance_entries(result: dict) -> dict[str, float]:
    """The scalar results of :func:`plate_permeance` (:data:`PERMEANCE_ENTRIES`): the
    permeance for its viscosity, the resistance of the plate (``1 / (viscosity P)``, a
    reciprocal length, of the plate alone whatever the fluid), the open area and the
    thickness."""
    return {name: float(result[name]) for name in PERMEANCE_ENTRIES}


def plate_permeance(mesh: TetMesh, materials: dict[int, Material], *,
                    fluid: float | None = None, step: float | None = None,
                    ratio: float = 1.5, viscosity: float = 1.0, solver: str = "auto",
                    tol: float = 1e-6) -> dict:  # fmt: skip
    """The permeance of a plate with holes through it (a sieve, a filter, a membrane, a
    perforated panel): the flux of a fluid of viscosity ``viscosity`` through a unit area
    of the plate for a unit difference of pressure across it, ``P = Q / (A dp)``.

    The plate is the cell of a plate stacked over a mesh of its plane (``mesh``:
    :func:`plate_cell`), its holes the void phases of the ``materials``: its layers of the
    plane (screens) and of a void phase (gaps of fluid between them; a layer of a solid
    phase would stop the flow) lie between two layers of fluid ``fluid`` thick (by default
    half the longest side of the cell), stacked periodically along ``z``. The Stokes flow
    of a unit force along ``z`` (:func:`~morphogen.homogenization.mesh_flow.
    mesh_permeability`) gives the permeability ``k33`` of the stack, whose period ``H`` loses
    its pressure across the plate alone once the fluid has room to converge toward the
    holes and spread from them: ``P = k33 / (viscosity H)``. The flow is singular at the
    edges of the holes, where the faces of the layers meet their walls: the layers of
    elements are ``step`` thick at the faces of the layers (by default the length of the
    sides of the triangles at the edges of the holes), each ``ratio`` times thicker than the
    one before away from them, across the screens up to the size of the triangles in the
    holes or half their viscous length ``2 A / P`` (half the radius of round ones: in long
    holes, the flow of their tubes), and across the fluid. ``tol``: the relative residual of
    MINRES (the permeance within a few 1e-4 of its limit at 1e-6, against the percent of
    its discretization).

    Returns ``permeance``, ``resistance`` (``1 / (viscosity P)``, of the plate whatever the
    fluid), the ``k33`` of the stack (the flow along ``z`` alone), its ``period``, ``fluid``,
    ``thickness``, ``open_area`` (the fraction of the plane in the holes), the ``layers``
    of elements (``plate``, ``fluid``: on each side), the ``step`` and the ``unknowns`` of
    the flow. A single hole of radius ``r`` in a thin plate passes
    ``Q = dp r^3 / (3 viscosity)`` (Sampson); a hole through a thicker one adds the
    resistance of its tube (Dagan, Weinbaum and Pfeffer)."""
    from morphogen.homogenization.mesh_flow import mesh_permeability

    stack = _fluid_stack(mesh, materials, fluid, step, ratio, "plate_permeance")
    flow = mesh_permeability(stack["cell"], materials, viscosity=viscosity, solver=solver,
                             tol=tol, axes=(2,))  # fmt: skip
    k33 = float(flow["tensor"][2, 2])
    permeance = k33 / (viscosity * stack["period"])
    return {"permeance": permeance, "resistance": 1.0 / (viscosity * permeance), "k33": k33,
            **_stack_entries(stack), "unknowns": flow.get("unknowns"),
            "seconds": flow.get("time_s")}  # fmt: skip


#: the scalar entries of the inertance of a plate (:func:`inertance_entries`)
INERTANCE_ENTRIES = ("length", "conductivity", "tortuosity", "end_correction", "open_area",
                     "thickness")  # fmt: skip


def inertance_entries(result: dict) -> dict[str, float]:
    """The scalar results of :func:`plate_inertance` (:data:`INERTANCE_ENTRIES`)."""
    return {name: float(result[name]) for name in INERTANCE_ENTRIES}


def plate_inertance(mesh: TetMesh, materials: dict[int, Material], *,
                    fluid: float | None = None, step: float | None = None,
                    ratio: float = 1.5, solver: str = "auto",
                    tol: float = 1e-8) -> dict:  # fmt: skip
    """The inertance of the holes of a plate: the potential flow of an ideal fluid through
    them, which sound drives once the viscous layers are thin against the holes (perforated
    panels, the mass of their transfer impedance), on the stack of :func:`plate_permeance`
    (the cell of the plate ``mesh`` between two layers of fluid, its layers of elements
    graded toward the faces of its layers).

    The velocity is the gradient of a potential, harmonic in the fluid, its flux zero
    through the walls: the conduction of the fluid between insulating walls. With ``k33``
    the conductivity of the stack for a unit one of the fluid and ``H`` its period, the
    ``length`` ``H / k33 - 2 fluid`` is that of the column of fluid at the mean velocity
    across the plate of the same kinetic energy, beyond the layers of fluid: a fluid of
    density ``rho`` moves the mass ``rho length`` per unit area of the plate (the reactance
    ``omega rho length`` of its transfer impedance). Returns ``length``, ``conductivity``
    (its reciprocal: Rayleigh's conductivity of the openings per unit area, ``2 r`` for a
    round hole in a thin plate), ``tortuosity`` (``open_area length / thickness``: that of
    the plate as a layer of an equivalent fluid) and ``end_correction`` (``(open_area length
    - thickness) / 2``: the length a straight hole gains at each of its ends, ``0.82 r`` for
    a long round hole alone), with ``k33``, ``tensor`` (along ``z``) and the stack as
    :func:`plate_permeance` does."""
    from morphogen.homogenization.core import Loading
    from morphogen.homogenization.fe import FEThermalProblem

    start = time.perf_counter()
    stack = _fluid_stack(mesh, materials, fluid, step, ratio, "plate_inertance")
    ideal = {p: Material(young=1.0, poisson=0.3, conductivity=1.0) if m.void
             else Material(void=True) for p, m in materials.items()}  # fmt: skip
    problem = FEThermalProblem(stack["cell"], ideal, bc="periodic", solver=solver, tol=tol)
    flux = problem.solve(Loading.gradient([0.0, 0.0, 1.0], physics="thermal")).stress
    k33 = -float(np.asarray(flux)[2])
    length = stack["period"] / k33 - 2.0 * stack["fluid"]
    phi, t = stack["open_area"], stack["thickness"]
    return {"length": length, "conductivity": 1.0 / length, "tortuosity": phi * length / t,
            "end_correction": 0.5 * (phi * length - t), "k33": k33,
            "tensor": -np.asarray(flux, dtype=float), **_stack_entries(stack),
            "unknowns": int(stack["cell"].n_nodes),
            "seconds": time.perf_counter() - start}  # fmt: skip


def panel_parameters(permeance: dict, inertance: dict, *, unit: float = 1.0) -> dict:
    """The parameters of a perforated plate as a layer of the equivalent fluid of its holes
    (:func:`~morphogen.homogenization.acoustics.perforated_panel`), in SI units, from the
    flows through its cell (:func:`plate_permeance`, :func:`plate_inertance`; ``unit``: the
    metres of a unit of length of the cell): ``thickness``, ``porosity`` (its open area),
    ``permeability`` (``t / resistance``: the static flow resistance of the layer that of
    the plate, the ends of its holes included), ``tortuosity`` (``phi l / t``: its
    inertance, the ends included) and ``viscous_length`` and ``thermal_length`` (``2 A /
    P``, ``A`` and ``P`` the area and the perimeter of the sections of its holes: their
    radius for round ones)."""
    unit = float(unit)
    if not unit > 0.0:
        raise ValueError("unit: positive (metres per unit of length)")
    t = float(permeance["thickness"])
    length = 2.0 * float(permeance["open_area"]) / float(permeance["perimeter"])
    return {"thickness": t * unit, "porosity": float(permeance["open_area"]),
            "permeability": t / float(permeance["resistance"]) * unit**2,
            "tortuosity": max(float(inertance["tortuosity"]), 1.0),
            "viscous_length": length * unit, "thermal_length": length * unit}  # fmt: skip


def transmission_parameters(stiffness: dict, *, unit: float = 1.0, stress_unit: float = 1.0,
                            density_unit: float = 1.0) -> dict:  # fmt: skip
    """The arguments of :func:`~morphogen.homogenization.acoustics.panel_transmission` (SI
    units) from the stiffness of a plate (:func:`plate_stiffness`, with ``shear`` for its
    transverse shear, its materials with densities for its mass), ``unit`` the metres of
    its unit of length, ``stress_unit`` the pascals of its moduli and ``density_unit`` the
    kilograms per cubic metre of its densities (millimetres and gigapascals: 1e-3 and
    1e9; then ``D`` in GPa mm^3 is in N m): ``mass`` (kg/m^2), ``bending`` (N m),
    ``shear`` (N/m), ``inertia`` (kg, about the middle of the plate) and, for an
    unsymmetric plate (``B`` beyond a thousandth of ``h A``), ``membrane`` (N/m) and
    ``coupling`` (N)."""
    if "mass" not in stiffness:
        raise ValueError("the mass of the plate: the densities of its materials")
    h = float(stiffness["thickness"])
    out = {"mass": float(stiffness["mass"]) * density_unit * unit,
           "bending": np.asarray(stiffness["D"], dtype=float) * stress_unit * unit**3,
           "inertia": float(stiffness["rotary_inertia"]) * density_unit * unit**3}  # fmt: skip
    if "shear_stiffness" in stiffness:
        out["shear"] = np.asarray(stiffness["shear_stiffness"], dtype=float) * stress_unit * unit
    b = np.asarray(stiffness["B"], dtype=float)
    a = np.asarray(stiffness["A"], dtype=float)
    if np.abs(b).max() > 1e-3 * np.abs(a).max() * h:  # (beyond the asymmetry of a mesh)
        out["membrane"] = a * stress_unit * unit
        out["coupling"] = b * stress_unit * unit**2
    return out


#: the nominal centres of the bands of a third of an octave of ISO 717-1 (Hz)
SOUND_BANDS = (100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
               2500, 3150)  # fmt: skip
#: the scalar entries of the sound of a panel (:func:`sound_entries`)
SOUND_ENTRIES = ("mass", "critical1", "critical2", "Rw", *(f"TL{b}" for b in SOUND_BANDS))


def panel_sound(stiffness: dict, *, unit: float = 1.0, stress_unit: float = 1.0,
                density_unit: float = 1.0, loss=0.01, limit: float | None = None,
                faces=None) -> dict:  # fmt: skip
    """The plate as a panel between two rooms, from its stiffness (:func:`plate_stiffness`
    with the densities of its materials, and ``shear`` for its transverse shear; the units
    of :func:`transmission_parameters`): its transmission loss in a diffuse field up to
    ``limit`` (radians; by default 78 degrees, the field incidence) in the bands of a
    third of an octave from 100 Hz to 3150 Hz
    (:func:`~morphogen.homogenization.acoustics.band_loss`), its weighted sound reduction
    index ``Rw`` (ISO 717-1) and its critical frequencies along x and y; ``loss``: its loss
    factor (or two: bending, shear); ``faces``: the bending of its faces about their own
    middles (N m: thick faces, with the shear). Returns ``mass`` (kg/m^2), ``inertia``,
    ``critical`` (Hz), ``bands`` (dB), ``Rw``, ``reference`` (the reference curve moved)
    and ``parameters`` (those of the transmission)."""
    from morphogen.homogenization.acoustics import (
        band_loss,
        panel_transmission,
        weighted_reduction,
    )

    si = transmission_parameters(stiffness, unit=unit, stress_unit=stress_unit,
                                 density_unit=density_unit)  # fmt: skip
    if faces is not None and "shear" in si:
        si["faces"] = faces
    top = np.radians(78.0) if limit is None else float(limit)
    field = {"loss": loss, "incidence": "diffuse", "limit": top}
    bands = band_loss(lambda f: panel_transmission(f, **si, **field)["transmission"])
    rw, curve = weighted_reduction(bands)
    critical = panel_transmission([1000.0], **si)["critical"]
    return {"mass": si["mass"], "inertia": si["inertia"], "critical": critical,
            "bands": bands, "Rw": rw, "reference": curve, "parameters": si}  # fmt: skip


def sound_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the sound of a panel (:func:`panel_sound`): ``mass``
    (kg/m^2), ``critical1`` and ``critical2`` (its critical frequencies along x and y,
    Hz), ``Rw`` and ``TL100`` ... ``TL3150`` (its transmission loss in the bands, dB)."""
    out = {"mass": float(result["mass"]), "critical1": float(result["critical"][0]),
           "critical2": float(result["critical"][1]), "Rw": float(result["Rw"])}  # fmt: skip
    out.update({f"TL{b}": float(v) for b, v in zip(SOUND_BANDS, result["bands"], strict=True)})
    return out


def _wave_operator(k, shear: bool) -> np.ndarray:
    """The generalized strains of a plane wave of the plate of wave vector ``k`` (its
    membrane strains and curvatures, engineering shears, and with ``shear`` its shear
    strains ``gamma_a = w_,a + theta_a``) per unit amplitude of its unknowns ``(U1, U2, W,
    theta1, theta2)``, or ``(U1, U2, W)`` without shear (``theta = -grad W``)."""
    k1, k2 = float(k[0]), float(k[1])
    if shear:
        g = np.zeros((8, 5), dtype=complex)
        g[0, 0], g[1, 1], g[2, 0], g[2, 1] = 1j * k1, 1j * k2, 1j * k2, 1j * k1
        g[3, 3], g[4, 4], g[5, 3], g[5, 4] = 1j * k1, 1j * k2, 1j * k2, 1j * k1
        g[6, 2], g[6, 3], g[7, 2], g[7, 4] = 1j * k1, 1.0, 1j * k2, 1.0
        return g
    g = np.zeros((6, 3), dtype=complex)
    g[0, 0], g[1, 1], g[2, 0], g[2, 1] = 1j * k1, 1j * k2, 1j * k2, 1j * k1
    g[3, 2], g[4, 2], g[5, 2] = k1 * k1, k2 * k2, 2.0 * k1 * k2
    return g


def _wave_mass(moments, k, shear: bool) -> np.ndarray:
    """The mass of a plane wave of the plate: its kinetic energy ``1/2 int rho |U + (z -
    zr) theta|^2 + |W|^2`` per unit area and ``omega^2``, from the mass, its first moment
    and the rotary inertia about the reference plane."""
    m, first, inertia = (float(v) for v in moments)
    if shear:
        out = np.diag([m, m, m, inertia, inertia]).astype(complex)
        out[0, 3] = out[3, 0] = out[1, 4] = out[4, 1] = first
        return out
    k1, k2 = float(k[0]), float(k[1])
    out = np.zeros((3, 3), dtype=complex)
    out[0, 0] = out[1, 1] = m
    out[2, 2] = m + inertia * (k1 * k1 + k2 * k2)
    out[0, 2], out[1, 2] = -1j * first * k1, -1j * first * k2
    out[2, 0], out[2, 1] = 1j * first * k1, 1j * first * k2
    return out


@without_blas_threads  # (small dense problems, many of them)
def plate_waves(stiffness: dict, wavevectors, *, shear: bool = True, periods=None,
                bands: int | None = None, resultants=None, temperature: float | None = None,
                content: float | None = None, held=None) -> np.ndarray:  # fmt: skip
    """The angular frequencies of the free waves of the homogenized plate at wave vectors
    of its plane (n x 2 or n x 3), increasing: ``stiffness`` the result of
    :func:`plate_stiffness` with the densities of its phases (its ``mass_moments``), and
    with its transverse shear (``shear=True``). With the shear stiffness ``F`` of Reissner
    and Mindlin, five waves at each wave vector: at long wavelengths the flexural wave
    (``A0``, ``omega = sqrt(D / m) k²``), the shear and longitudinal waves of the plane
    (``SH0``, ``S0``: ``sqrt(A / m) k``), then the two waves of thickness shear, their
    cutoffs at ``k = 0`` those of ``F`` over the rotary inertia; without (``shear=False``,
    or a plate without ``shear_stiffness``), the three of Kirchhoff and Love with the rotary
    inertia. The coupling ``B`` and the first moment of the mass about the reference plane
    couple the waves of an unsymmetric plate. ``periods``: the edges ``(Lx, Ly)`` of the
    cell, the waves folded into its Brillouin zone (those at ``k + G`` for its reciprocal
    vectors ``G``), the lowest ``bands`` (12 by default): the long-wavelength limit of the
    bands of :func:`~morphogen.homogenization.bloch.plate_band_structure` of the cell.
    Prestressed by membrane ``resultants`` and the changes of ``temperature`` and of
    ``content``, its strains ``held`` (as for :func:`~morphogen.homogenization.
    plate_buckling.homogenized_buckling`), the membrane forces ``N`` that it takes load its
    deflection, ``N:k⊗k`` added to its stiffness: Kirchhoff's flexural wave ``omega² = (D k⁴
    + N:k⊗k) / (m + I k²)``, zero at the load factor of its global buckling (the unstable
    waves clipped to zero). In the units of the cell, ``omega² = stress / (density x
    length²)``."""
    from morphogen.homogenization.bloch import _folded
    from morphogen.homogenization.plate_buckling import _homogenized_forces, _prestress_loading

    if stiffness.get("mass_moments") is None:
        raise ValueError("plate_waves: the mass of the plate (plate_stiffness with the densities "
                         "of its phases)")  # fmt: skip
    shear = bool(shear) and stiffness.get("shear_stiffness") is not None
    abd = np.asarray(stiffness["tensor"], dtype=float)
    c = abd
    if shear:
        c = np.zeros((8, 8))
        c[:6, :6] = abd
        c[6:, 6:] = np.asarray(stiffness["shear_stiffness"], dtype=float)
    moments = np.asarray(stiffness["mass_moments"], dtype=float)
    loading = _prestress_loading(resultants, temperature, content, held)
    forces = np.zeros(3) if loading is None else _homogenized_forces(stiffness, *loading)[:3]

    def at(k):
        g = _wave_operator(k, shear)
        k_matrix = g.conj().T @ c @ g
        k1, k2 = float(k[0]), float(k[1])
        k_matrix[2, 2] += forces[0] * k1 * k1 + forces[1] * k2 * k2 + 2.0 * forces[2] * k1 * k2
        values = np.linalg.eigvalsh(_hermitian_pencil(0.5 * (k_matrix + k_matrix.conj().T),
                                                      _wave_mass(moments, k, shear)))  # fmt: skip
        return np.sqrt(np.clip(np.sort(values), 0.0, None))

    ks = np.atleast_2d(np.asarray(wavevectors, dtype=float))
    if ks.shape[1] not in (2, 3) or (ks.shape[1] == 3 and np.any(ks[:, 2] != 0.0)):
        raise ValueError("plate_waves: wave vectors of the plane (n x 2, or n x 3 with no "
                         "component along z)")  # fmt: skip
    if periods is not None:
        return _folded(at, ks, periods, 12 if bands is None else int(bands))
    return np.array([at(k) for k in ks])


def _hermitian_pencil(k: np.ndarray, m: np.ndarray) -> np.ndarray:
    """``L^-1 K L^-H`` for the Cholesky factor ``L`` of ``M``: the eigenvalues of the
    pencil ``(K, M)``, Hermitian and positive definite."""
    lower = np.linalg.cholesky(m)
    inverse = np.linalg.inv(lower)
    out = inverse @ k @ inverse.conj().T
    return 0.5 * (out + out.conj().T)


def plate_cell(plane, heights, phases=None, orientations=None) -> TetMesh:
    """The cell of a plate stacked over a mesh of its plane (a
    :class:`~morphogen.mesh.triangles.TriMesh`): the prisms over its triangles between the
    increasing levels ``heights`` along ``z`` (:meth:`~morphogen.mesh.triangles.TriMesh.
    extruded`), each layer of the phases of the plane or of one phase, ``phases[k]`` that of
    the layer ``k`` (None: those of the plane) — the skins of a sandwich over the cells of
    its core, the layers of a laminate, a plate with holes through it, a layer of a pattern
    on another; or a map of the phases of the plane (``{plane phase: phase}``, the others
    kept: the cells of a core filled in a layer, screens whose holes are staggered, a pattern
    inverted), or the phases of its triangles (an array). ``orientations``: those of the
    crystals of each layer (its plies), None (those of the grains of the plane), an angle
    about ``z`` in degrees (Bunge's angles ``(angle, 0, 0)``: a ply whose fibres are its
    first axis, turned by ``angle``) or three Bunge angles (``(90 + angle, 90, 0)``: a tow
    whose fibres are its third axis, such as those of
    :func:`~morphogen.homogenization.unidirectional.composite_cylinders`). Ten-node
    tetrahedra over six-node triangles, curved over their curved edges; the faces of all
    the layers follow each other, so that their interfaces are those of the elements."""
    from morphogen.mesh.triangles import TriMesh

    if not isinstance(plane, TriMesh):
        raise TypeError("plate_cell: a mesh of the plane (TriMesh)")
    lin = plane.linear()
    mesh = lin.extruded(heights=heights)
    layers = len(np.asarray(heights).reshape(-1)) - 1
    phase = mesh.phase.copy()
    stored = None
    if phases is not None:
        phases = list(phases)
        if len(phases) != layers:
            raise ValueError(f"phases: one per layer ({layers}), got {len(phases)}")
        per = 3 * lin.n_elements  # (the elements of the layers one after the other)
        stored = []
        for k, value in enumerate(phases):
            block = slice(k * per, (k + 1) * per)
            if value is None:
                stored.append(None)
            elif isinstance(value, dict):  # a map of the phases of the plane
                mapping = {int(a): int(b) for a, b in value.items()}
                phase[block] = [mapping.get(int(q), int(q)) for q in phase[block]]
                stored.append({"map": sorted([a, b] for a, b in mapping.items())})
            elif np.ndim(value) == 1:  # the phases of the triangles
                values = np.asarray(value, dtype=np.int64)
                if len(values) != lin.n_elements:
                    raise ValueError(f"phases[{k}]: one per triangle of the plane "
                                     f"({lin.n_elements}), got {len(values)}")  # fmt: skip
                phase[block] = np.repeat(values, 3)  # (three tetrahedra per prism)
                stored.append({"triangles": True})
            else:
                phase[block] = int(value)
                stored.append(int(value))
    cell, euler = mesh.cell, mesh.orientations
    if orientations is not None:
        orientations = list(orientations)
        if len(orientations) != layers:
            raise ValueError(f"orientations: one per layer ({layers}), got {len(orientations)}")
        per = 3 * lin.n_elements
        angles = [] if euler is None else [tuple(map(float, e)) for e in euler]
        if cell is None:  # the layers without orientations: the axes of the box
            cell, angles = np.zeros(len(phase), dtype=np.int64), [(0.0, 0.0, 0.0)]
        cell = cell.copy()
        for k, value in enumerate(orientations):
            if value is None:
                continue
            e = np.atleast_1d(np.asarray(value, dtype=float))
            if e.size == 1:
                e = np.array([e[0], 0.0, 0.0])
            if e.size != 3:
                raise ValueError("orientations: an angle about z, or three Bunge angles")
            cell[k * per : (k + 1) * per] = len(angles)
            angles.append(tuple(map(float, e)))
        euler = np.asarray(angles, dtype=float)
    meta = {
        **mesh.metadata,
        "plate_cell": {
            "heights": [float(h) for h in np.asarray(heights).reshape(-1)],
            "phases": stored,
        },
    }
    mesh = TetMesh(mesh.nodes, mesh.elements, phase, mesh.lower, mesh.upper,
                   periodic=mesh.periodic, metadata=meta, cell=cell,
                   orientations=euler)  # fmt: skip
    if plane.order == 1:
        return mesh
    mesh = mesh.quadratic()
    return plane._curved_layer(mesh, lin.n_nodes) if plane.curved else mesh


def _constants(compliance: np.ndarray, h: float) -> dict:
    """The engineering moduli of a block of the compliance of a plate, membrane (``h``) or
    bending (``h^3 / 12``): those of the homogeneous plate of the same stiffness."""
    c = np.asarray(compliance, dtype=float)
    return {"E1": 1.0 / (h * c[0, 0]), "E2": 1.0 / (h * c[1, 1]), "G12": 1.0 / (h * c[2, 2]),
            "nu12": -c[0, 1] / c[0, 0], "nu21": -c[0, 1] / c[1, 1]}  # fmt: skip


#: the forces of the shear of the gradients, ``Q = i.R`` (2 x 6): ``Q1 = R111 + R122``,
#: ``Q2 = R121 + R222``
_FORCES = np.array([[1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 1, 0]], dtype=float)
#: the results of the transverse shear of a plate (:func:`plate_stiffness` with ``shear``)
SHEAR_KEYS = ("bending_gradient", "shear_compliance", "shear_stiffness", "warping",
              "shear_moduli")  # fmt: skip


def _shear(compliance: np.ndarray, h: float) -> dict:
    """The transverse shear of a plate of thickness ``h`` from the compliance of its bending
    gradient (:meth:`PlateProblem.bending_gradient`): the compliance and the stiffness of
    Reissner and Mindlin (its part of the shear forces), the share of the warping in the
    compliance, and the shear moduli of the homogeneous plate of the same stiffness."""
    f = np.asarray(compliance, dtype=float)
    shear_compliance = _SHEAR_FORCES.T @ f @ _SHEAR_FORCES
    stiffness = np.linalg.inv(shear_compliance)
    tensor = f / np.outer(_MANDEL, _MANDEL)  # Lebee and Sab's Voigt form
    project = (_MANDEL[:, None] * (_SHEAR_FORCES @ _FORCES)) / _MANDEL[None, :]
    total = np.linalg.norm(tensor)
    warping = np.linalg.norm(tensor - project @ tensor @ project.T) / total if total else 0.0
    return {"bending_gradient": f, "shear_compliance": shear_compliance,
            "shear_stiffness": stiffness, "warping": float(warping),
            "shear_moduli": {"G13": 1.2 * stiffness[0, 0] / h,
                             "G23": 1.2 * stiffness[1, 1] / h}}  # fmt: skip


def plate_stiffness(mesh: TetMesh, materials: dict[int, Material], *,
                    reference: float | None = None, shear: bool = False, solver: str = "auto",
                    tol: float = 1e-8, maxiter: int | None = None, integration: str = "full",
                    problem: PlateProblem | None = None) -> dict:  # fmt: skip
    """The stiffness of a plate periodic in its plane from the mesh of its cell through its
    whole thickness (normal to ``z``; see the module).

    Returns ``A``, ``B`` and ``D`` (3 x 3, the notation of laminates: 11, 22, 12 with the
    engineering shears), ``tensor`` (the 6 x 6 ``[[A, B], [B^T, D]]``), its ``compliance``,
    ``membrane`` and ``bending`` (the moduli ``E1``, ``E2``, ``G12``, ``nu12``, ``nu21`` of
    the homogeneous plate of the thickness ``h`` with the same membrane compliance, the
    curvatures free, or the same bending compliance, the membrane strains free),
    ``thickness``, ``reference`` (the ``z`` of the reference plane) and ``area`` (of the
    cell); when a phase expands, ``thermal_resultants`` (``N^T``, ``M^T`` of a unit change of
    temperature, the plate held flat), and the ``thermal_strains`` and
    ``thermal_curvatures`` of the free plate per unit change of temperature; when a phase
    swells (``Material(swelling=...)``), the same of a unit content of an absorbed species,
    ``swelling_resultants``, ``swelling_strains`` and ``swelling_curvatures`` (hygromorphs:
    moisture, a solvent), the unit solutions shared. When the materials have densities,
    ``mass`` (per unit area) and ``mass_moments`` (``int rho``, ``int rho (z - zr)`` and
    ``int rho (z - zr)^2`` per unit area: the mass, its first moment and the rotary
    inertia about the reference plane) and ``rotary_inertia`` (about the middle).

    With ``shear``, its transverse shear by the theory of the bending gradient of Lebee and
    Sab (see the module; six more solutions of the cell, of the same matrix):
    ``bending_gradient``, the compliance of the gradient of the bending moment (6 x 6, in
    the order of :data:`BENDING_GRADIENT`, the energy per unit area ``1/2 R.f.R``);
    ``shear_compliance`` and ``shear_stiffness``, those of Reissner and Mindlin (2 x 2:
    ``Q = F gamma``, ``Q`` the shear forces per unit length, ``gamma`` the shear strains
    ``2 e13`` and ``2 e23`` of the plate), ``5/6 G h`` for a homogeneous plate;
    ``shear_moduli``, ``G13`` and ``G23`` of the homogeneous plate of the thickness ``h``
    with the same shear stiffness (``F / (5/6 h)``); and ``warping``, the share of the
    compliance that the shear forces leave out (Lebee and Sab's distance between the plate
    of the bending gradient and that of Reissner and Mindlin, 0 to 1).

    ``problem``: a :class:`PlateProblem` of the same mesh and materials whose solutions the
    stiffness takes (and keeps, for :func:`plate_bowing`); by default a new one."""
    start = time.perf_counter()
    if problem is None:
        problem = PlateProblem(mesh, materials, reference=reference, solver=solver, tol=tol,
                               maxiter=maxiter, integration=integration)  # fmt: skip
    abd = problem.stiffness()
    h = problem.thickness
    out = {"A": abd[:3, :3].copy(), "B": abd[:3, 3:].copy(), "D": abd[3:, 3:].copy(),
           "tensor": abd, "thickness": h, "reference": problem.reference,
           "area": problem.area, "generalized": GENERALIZED}  # fmt: skip
    if problem.empty:  # (nothing carries a load: no stiffness, no shear)
        if shear:
            out.update({"bending_gradient": np.zeros((6, 6)), "shear_stiffness": np.zeros((2, 2)),
                        "warping": 0.0, "shear_moduli": {"G13": 0.0, "G23": 0.0}})  # fmt: skip
        return out
    compliance = np.linalg.inv(abd)
    out["compliance"] = compliance
    out["membrane"] = _constants(compliance[:3, :3], h)
    out["bending"] = _constants(compliance[3:, 3:], h**3 / 12.0)
    thermal = problem.thermal_resultants()
    if thermal is not None:
        free = -compliance @ thermal
        out["thermal_resultants"] = thermal
        out["thermal_strains"], out["thermal_curvatures"] = free[:3], free[3:]
    swelling = problem.swelling_resultants(materials)
    if swelling is not None:
        free = -compliance @ swelling
        out["swelling_resultants"] = swelling
        out["swelling_strains"], out["swelling_curvatures"] = free[:3], free[3:]
    if shear:
        out.update(_shear(problem.bending_gradient(), h))
    moments = problem.mass_moments(materials)
    if moments is not None:
        out["mass"], out["mass_moments"] = float(moments[0]), moments
        s = problem.reference - 0.5 * (problem.lower[2] + problem.upper[2])  # (zr - middle)
        out["rotary_inertia"] = float(moments[2] + 2.0 * s * moments[1] + s * s * moments[0])
    out["unknowns"] = int(problem.fluctuations().shape[0])
    out["seconds"] = time.perf_counter() - start
    return out


#: the indices of the components of a plate in the notation of laminates
LAMINATE = ("1", "2", "6")
#: the scalar entries of the transverse shear of a plate (:func:`shear_entries`)
SHEAR_ENTRIES = ("F11", "F12", "F22", "G13", "G23", "warping", "thickness")


def shear_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the transverse shear of a plate (:func:`plate_stiffness` with
    ``shear``): ``F11``, ``F12`` and ``F22``, its shear stiffness of Reissner and Mindlin
    (``Q1 = F11 gamma1 + F12 gamma2``; Abaqus' ``K11``, ``K12``, ``K22``), ``G13`` and
    ``G23``, the shear moduli of the homogeneous plate of the same thickness and stiffness,
    ``warping`` (see :func:`plate_stiffness`) and ``thickness``."""
    f = np.asarray(result["shear_stiffness"], dtype=float)
    out = {"F11": float(f[0, 0]), "F12": float(f[0, 1]), "F22": float(f[1, 1])}
    out.update({k: float(v) for k, v in result["shear_moduli"].items()})
    out["warping"] = float(result["warping"])
    out["thickness"] = float(result["thickness"])
    return out


def plate_entry_names(thermal: bool = False, swelling: bool = False) -> tuple[str, ...]:
    """The names of the scalar entries of :func:`plate_entries`: those of the stiffness and
    of the moduli, and those of a change of temperature (``thermal``) and of a unit content
    of an absorbed species (``swelling``) when the phases expand or swell."""
    out = [f"{m}{LAMINATE[i]}{LAMINATE[j]}" for m in "AD" for i in range(3) for j in range(i, 3)]
    out += [f"B{a}{b}" for a in LAMINATE for b in LAMINATE]
    out += [f"{part}_{k}" for part in ("membrane", "bending")
            for k in ("E1", "E2", "G12", "nu12", "nu21")]  # fmt: skip
    swells = ("swelling_N", "swelling_M", "swelling_beta", "swelling_kappa")
    for wanted, prefixes in ((thermal, ("NT", "MT", "alpha", "kappa")), (swelling, swells)):
        if wanted:
            out += [f"{p}{c}" for p in prefixes for c in LAMINATE]
    return (*out, "thickness", "reference")


def plate_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the stiffness of a plate (:func:`plate_stiffness`) by their
    names in the notation of laminates: ``A11, A12, A16, A22, A26, A66``, the nine of ``B``
    (``B16``: the membrane force ``N11`` of a unit twist ``2 K12``), those of ``D``, the
    moduli ``membrane_E1``... and ``bending_E1``..., and with a phase that expands
    ``NT1``... and ``MT1``... (the thermal resultants), ``alpha1``... (the membrane strains
    of the free plate) and ``kappa1``... (its curvatures) per unit change of temperature,
    and with a phase that swells ``swelling_N1``..., ``swelling_M1``..., ``swelling_beta1``...
    and ``swelling_kappa1``... per unit content."""
    out: dict[str, float] = {}
    for name in ("A", "D"):
        m = np.asarray(result[name], dtype=float)
        out.update({f"{name}{LAMINATE[i]}{LAMINATE[j]}": float(m[i, j])
                    for i in range(3) for j in range(i, 3)})  # fmt: skip
    b = np.asarray(result["B"], dtype=float)
    out.update({f"B{LAMINATE[i]}{LAMINATE[j]}": float(b[i, j]) for i in range(3) for j in range(3)})
    for part in ("membrane", "bending"):
        out.update({f"{part}_{k}": float(v) for k, v in result.get(part, {}).items()})
    for key, prefix in (("thermal_resultants", ("NT", "MT")), ("thermal_strains", ("alpha",)),
                        ("thermal_curvatures", ("kappa",)),
                        ("swelling_resultants", ("swelling_N", "swelling_M")),
                        ("swelling_strains", ("swelling_beta",)),
                        ("swelling_curvatures", ("swelling_kappa",))):  # fmt: skip
        if key in result:
            values = np.asarray(result[key], dtype=float).reshape(-1, 3)
            for row, name in zip(values, prefix, strict=True):
                out.update({f"{name}{c}": float(v) for c, v in zip(LAMINATE, row, strict=True)})
    for key in ("thickness", "reference"):
        out[key] = float(result[key])
    return out
