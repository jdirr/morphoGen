"""The periodic element: a mesh of any shape of one cell of a periodic microstructure,
with the macroscopic gradient (or its dual) among its degrees of freedom.

**The element.** In a periodic microstructure loaded by a macroscopic gradient ``E``,
the field is ``u = E x + w``, the fluctuation ``w`` periodic: it takes the same value at
the nodes that are translates of each other by the periods (the links of
:mod:`morphogen.mesh.periodic`). The strain of an element (the gradient of a potential)
is ``Z = E + B w``, ``B`` the operator of its shape functions: besides the fluctuations
of its nodes, the element has the components of ``E`` for degrees of freedom of its own,
shared by all the elements of the mesh. For the displacements ``u`` of the nodes, the
same relation is the multi-point constraint of each slave node and its master, ``u_s -
u_m = E (x_s - x_m)``, ``x_s - x_m`` a combination of the periods with integer
coefficients: whatever the shape of the cell (a box, a parallelogram of an oblique
lattice, the union of whole grains of a polycrystal), the fluctuation is periodic and
the macroscopic gradient is the mean of the gradient over the cell.

The energy of the cell, ``1/2 int Z . L Z - int Z . lambda dT`` (the law ``S = L Z -
lambda dT`` of each element: a stiffness and the thermal stress ``C alpha``, a
conductivity, a coupled law of :mod:`morphogen.homogenization.coupled` and its thermal
fluxes), is stationary for the bordered system

    [ K_ww  K_wE ] [ w ]   [ f_w dT         ]
    [ K_Ew  K_EE ] [ E ] = [ V S + f_E dT   ]

with ``K_ww = int B^T L B``, ``K_wE = int B^T L``, ``K_EE = int L``, ``f_w = int B^T
lambda``, ``f_E = int lambda``, and ``V`` the measure of the cell (``|det A|`` of its
periods, the pores included): the second row says that the mean flux ``S = (1/V) int (L
Z - lambda dT)`` (zero in the pores) is the dual of ``E``, its reaction. Each component
of ``E`` is prescribed (a strain, a gradient: its row is removed, its column goes to the
right-hand side) or free with its dual prescribed (a stress, a flux; zero when nothing
is said): any mixed loading, a uniaxial stress, a thermal expansion under zero stress.
The fluctuation is defined up to a constant: one node of each connected piece of the
mesh is held, and the pieces that touch no other cell (no link) are left out with a
warning (they carry nothing); a node of a field that no element carries (the
displacement of a dielectric pore) is held too.

**Solving.** The rows of the fluctuations are those of a periodic problem whose matrix
``K_ww`` does not depend on the loading: it is factorized once (or preconditioned by
algebraic multigrid for large problems), the fluctuations of the unit gradients and of
the change of temperature are solved once, ``X = K_ww^-1 K_wE`` and ``X_T = K_ww^-1
f_w``, and the system reduces exactly to the effective law ``L* = (K_EE - K_Ew X) / V``,
``lambda* = (f_E - K_Ew X_T) / V`` of the macroscopic degrees of freedom (a static
condensation of the element on its own degrees of freedom): every loading, strain,
stress or mixed, is then a small dense system, its fluctuation ``w = X_T dT - X E``.
:meth:`PeriodicElement.bordered_system` gives the bordered matrix itself, for a choice
of the prescribed components, and ``solve(..., bordered=True)`` solves it as it is.

**Meshes of the plane** (:class:`~morphogen.mesh.triangles.TriMesh`; the fields do not
vary across the plane, ``d/dx3 = 0``): ``plane="strain"`` (default) has the in-plane
displacements for unknowns and the components 11, 22, 12 of the strain for macroscopic
degrees of freedom, the components across the plane zero (and the in-plane gradient of
a potential, its component 3 zero); ``plane="stress"`` the same unknowns, the components
33, 23, 31 of the stress zero at each point (and the normal flux of a potential), the
law condensed at each point on the others (``L_aa - L_ac L_cc^-1 L_ca``, ``lambda_a -
L_ac L_cc^-1 lambda_c``; a nonlinear law by a Newton iteration on the strains across
the plane at each point); ``plane="generalized"`` the three displacements for unknowns
(the anti-plane one gives the shears 23 and 31) and the six components of the strain
(the three of a gradient) for macroscopic degrees of freedom.

**Physics.** ``"elastic"`` (the strain ``E11 ... E12``, Voigt order 11 22 33 23 31 12,
engineering shears, and the stress ``S11 ... S12``), every transport of a scalar
potential (:data:`~morphogen.homogenization.materials.TRANSPORT`: the gradient ``G1 G2
G3`` and the flux ``Q1 Q2 Q3``, ``Q = -K G``) and every coupling of
:data:`~morphogen.homogenization.coupled.COUPLINGS`, their fields solved together with
their macroscopic degrees of freedom: piezoelectric (``E``, the gradient ``G`` of the
electric potential, ``S`` and the electric displacement ``D``), piezomagnetic (``E``,
``G`` of the magnetic potential, ``S``, ``B``), magnetoelectroelastic (``E``, ``G``,
``H`` the gradient of the magnetic potential; ``S``, ``D``, ``B``), magnetoelectric
(``G``, ``H``; ``D``, ``B``) and thermoelectric (``G`` of the electric potential, ``H``
of the temperature; the current ``J`` and the heat flux ``Q``). A loading prescribes
any of these names, ``"E11=0.01 S22=0 G3=-1e5 dT=10"``.

**Nonlinear paths** (:meth:`PeriodicElement.path`): the elastic problems along a
:class:`~morphogen.homogenization.paths.LoadingPath`, the materials elastic or with a
behaviour of :mod:`morphogen.homogenization.laws` (bricks of
:mod:`morphogen.behaviours`, viscoelasticity, damage, flow stresses) integrated at the
points; the unknowns, the fluctuations and the free macroscopic components, by Newton's
method on the same bordered system with the consistent tangents of the points, the
steps divided where it does not converge.
"""

from __future__ import annotations

import functools
import logging
import math
import time
from dataclasses import dataclass, field
from itertools import product
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from morphogen._jit import njit
from morphogen._utils import as_number
from morphogen.homogenization.connections import (
    among,
    basis,
    bears,
    condensed,
    held_by_elements,
    projected,
)
from morphogen.homogenization.coupled import COUPLINGS, coupled_entries, coupled_law, split_law
from morphogen.homogenization.materials import Material, material_table, transport_physics
from morphogen.homogenization.postprocess import unit_strains
from morphogen.homogenization.solvers import LinearSolver, choose_method
from morphogen.mesh.periodic import (
    PeriodicLinks,
    as_periods,
    boundary_nodes,
    cell_measure,
    mesh_periods,
    periodic_links,
)
from morphogen.mesh.tetra import TET_EDGES, TetMesh
from morphogen.mesh.triangles import TriMesh

log = logging.getLogger("morphogen")

#: The hypotheses of the meshes of the plane
PLANES = ("strain", "stress", "generalized")
#: Entries of the work arrays of a chunk of elements (their operators in memory at once)
_BUDGET = 4_000_000
#: The unknowns up to which ``solver="auto"`` factorizes a problem of the plane
_PLANE_DIRECT_LIMIT = 1_500_000
#: The unknowns from which a coupled (indefinite) problem is reported as large for a
#: direct factorization, the only solver of the indefinite matrices
_COUPLED_LARGE = 2_000_000

# -- the fields and their components --------------------------------------------------------

#: The operator of the generalized gradient of each kind of field: (row of the gradient,
#: component of the field at the nodes, derivative) of each of its entries
_OPERATOR = {
    "displacement": (
        (0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 1, 2), (3, 2, 1),
        (4, 2, 0), (4, 0, 2), (5, 0, 1), (5, 1, 0),
    ),
    "potential": ((0, 0, 0), (1, 0, 1), (2, 0, 2)),
}  # fmt: skip
#: The rows of the gradient of a field in the plane of a mesh of the plane, and across it
_IN_PLANE = {"displacement": (0, 1, 5), "potential": (0, 1)}
_ACROSS = {"displacement": (2, 3, 4), "potential": (2,)}
#: The components of a field at the nodes and of its gradient
_SIZES = {"displacement": (3, 6), "potential": (1, 3)}
_SUFFIX = {"displacement": ("11", "22", "33", "23", "31", "12"), "potential": ("1", "2", "3")}
_ALIASES = {"32": "23", "13": "31", "21": "12"}
#: The letters of the gradients and of the fluxes of the fields of each physics, and the
#: factor of each physical flux on the generalized flux ``S = L Z`` (None: ``-T0``)
_LETTERS = {
    "elastic": (("E",), ("S",), (1.0,)),
    "piezoelectric": (("E", "G"), ("S", "D"), (1.0, 1.0)),
    "piezomagnetic": (("E", "G"), ("S", "B"), (1.0, 1.0)),
    "magnetoelectroelastic": (("E", "G", "H"), ("S", "D", "B"), (1.0, 1.0, 1.0)),
    "magnetoelectric": (("G", "H"), ("D", "B"), (-1.0, -1.0)),
    "thermoelectric": (("G", "H"), ("J", "Q"), (-1.0, None)),
}
_TRANSPORT_LETTERS = (("G",), ("Q",), (-1.0,))


def _layout_fields(physics: str) -> tuple[str, ...]:
    if physics == "elastic":
        return ("displacement",)
    if physics in COUPLINGS:
        return COUPLINGS[physics]
    if transport_physics(physics):
        return ("potential",)
    from morphogen.homogenization.materials import PHYSICS

    raise ValueError(
        f"physics: 'elastic', a transport phenomenon {PHYSICS[1:]} or a coupling "
        f"{tuple(COUPLINGS)}, got {physics!r}"
    )


@dataclass(frozen=True)
class Layout:
    """The unknowns and the macroscopic components of a periodic element.

    ``fields``: the fields of the physics (displacement, potentials); ``nd``: the
    unknowns of a node; ``names`` and ``duals``: the names of all the components of the
    generalized gradient and of their fluxes; ``active``: the components that are
    macroscopic degrees of freedom; ``condensed``: those whose flux is zero at each point
    (plane stress); ``zero``: those that are zero (plane strain); ``factors``: the
    physical flux of each component on the generalized one; ``entries``: (active row,
    unknown of the node, derivative) of the operator ``B``."""

    physics: str
    dim: int
    plane: str | None
    fields: tuple[str, ...]
    nd: int
    names: tuple[str, ...]
    duals: tuple[str, ...]
    factors: tuple[float, ...]
    active: tuple[int, ...]
    condensed: tuple[int, ...]
    zero: tuple[int, ...]
    entries: tuple[tuple[int, int, int], ...]
    #: the field of each unknown of a node, and of each component
    dof_field: tuple[int, ...]
    row_field: tuple[int, ...]

    @property
    def nz(self) -> int:
        return len(self.names)

    @property
    def n_active(self) -> int:
        return len(self.active)

    @property
    def active_names(self) -> tuple[str, ...]:
        return tuple(self.names[i] for i in self.active)

    @property
    def active_duals(self) -> tuple[str, ...]:
        return tuple(self.duals[i] for i in self.active)

    @property
    def elastic(self) -> bool:
        return self.fields == ("displacement",)


def layout_of(physics: str, dim: int = 3, plane: str | None = None, *,
              temperature: float = 300.0) -> Layout:  # fmt: skip
    """The :class:`Layout` of a physics in space (``dim`` 3) or in the plane (``dim`` 2,
    ``plane`` among :data:`PLANES`); ``temperature``: the mean temperature of a
    thermoelectric law (the factor of its heat flux)."""
    fields = _layout_fields(physics)
    if dim == 3:
        if plane is not None:
            raise ValueError("plane: the hypothesis of a mesh of the plane (TriMesh)")
    elif dim == 2:
        plane = "strain" if plane is None else str(plane)
        if plane not in PLANES:
            raise ValueError(f"plane: one of {PLANES}, got {plane!r}")
    else:
        raise ValueError("dim: 2 or 3")
    letters, duals, factors = _LETTERS.get(physics, _TRANSPORT_LETTERS)
    names, dual_names, factor_list, active, condensed, zero = [], [], [], [], [], []
    entries, dof_field, row_field = [], [], []
    dof, comp = 0, 0
    for k, kind in enumerate(fields):
        n_nodal, n_comp = _SIZES[kind]
        if dim == 2 and plane != "generalized":
            n_nodal = min(n_nodal, 2)
        factor = factors[k] if factors[k] is not None else -float(temperature)
        names += [letters[k] + s for s in _SUFFIX[kind]]
        dual_names += [duals[k] + s for s in _SUFFIX[kind]]
        factor_list += [factor] * n_comp
        rows = range(n_comp) if dim == 3 or plane == "generalized" else _IN_PLANE[kind]
        active += [comp + r for r in sorted(rows)]
        if dim == 2 and plane == "stress":
            condensed += [comp + r for r in _ACROSS[kind]]
        if dim == 2 and plane == "strain":
            zero += [comp + r for r in _ACROSS[kind]]
        dof_field += [k] * n_nodal
        row_field += [k] * n_comp
        for row, c, d in _OPERATOR[kind]:
            if c < n_nodal and d < dim and comp + row in active:
                entries.append((active.index(comp + row), dof + c, d))
        dof, comp = dof + n_nodal, comp + n_comp
    return Layout(physics, dim, plane, fields, dof, tuple(names), tuple(dual_names),
                  tuple(factor_list), tuple(active), tuple(condensed), tuple(zero),
                  tuple(entries), tuple(dof_field), tuple(row_field))  # fmt: skip


# -- the geometry of the elements -----------------------------------------------------------

_A, _B = 0.5854101966249685, 0.1381966011250105
#: Gauss points (barycentric coordinates) and weights (of the volume) of the tetrahedra
_TET_GAUSS = {
    1: (np.array([[0.25, 0.25, 0.25, 0.25]]), np.array([1.0])),
    2: (np.array([[_A, _B, _B, _B], [_B, _A, _B, _B], [_B, _B, _A, _B], [_B, _B, _B, _A]]),
        np.full(4, 0.25)),
}  # fmt: skip
_EDGES = np.asarray(TET_EDGES, dtype=np.int64)


def _tet_gradients(nodes: np.ndarray, elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The gradients of the shape functions of tetrahedra at their Gauss points, ``(m, q,
    n, 3)``, and the weights of the points, ``(m, q)``: those of :mod:`morphogen.
    homogenization.fe` (curved 10-node elements: the gradients of the straight element
    times ``F^-1``, the weights times ``det F``)."""
    order = 1 if elements.shape[1] == 4 else 2
    x = nodes[elements[:, :4]]
    j = x[:, 1:] - x[:, :1]  # rows: the edges from the first corner
    det = np.linalg.det(j)
    gl = np.empty((len(elements), 4, 3))
    gl[:, 1:] = np.swapaxes(np.linalg.inv(j), 1, 2)
    gl[:, 0] = -gl[:, 1:].sum(axis=1)
    vol = np.abs(det) / 6.0
    points, weights = _TET_GAUSS[order]
    if order == 1:
        return gl[:, None], vol[:, None] * weights[None]
    grads = np.empty((len(elements), len(points), 10, 3))
    for q, lam in enumerate(points):
        grads[:, q, :4] = (4.0 * lam[None, :, None] - 1.0) * gl
        for k, (a, b) in enumerate(TET_EDGES):
            grads[:, q, 4 + k] = 4.0 * (lam[a] * gl[:, b] + lam[b] * gl[:, a])
    w = vol[:, None] * weights[None]
    dev = nodes[elements[:, 4:]] - 0.5 * (x[:, _EDGES[:, 0]] + x[:, _EDGES[:, 1]])
    length2 = np.sum((x[:, _EDGES[:, 1]] - x[:, _EDGES[:, 0]]) ** 2, axis=2)
    bent = np.flatnonzero((np.sum(dev * dev, axis=2) > 1e-20 * length2).any(axis=1))
    for q in range(len(points) if len(bent) else 0):
        f = np.eye(3)[None] + np.einsum("bki,bkj->bij", dev[bent], grads[bent, q, 4:])
        grads[bent, q] = np.einsum("bnj,bji->bni", grads[bent, q], np.linalg.inv(f))
        w[bent, q] *= np.linalg.det(f)
    return grads, w


def _gradients(mesh, elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The gradients and weights of the Gauss points of some elements of a mesh."""
    if isinstance(mesh, TetMesh):
        return _tet_gradients(mesh.nodes, elements)
    from morphogen.homogenization.plane import _gradients as plane_gradients

    order = 1 if elements.shape[1] == 3 else 2
    part = SimpleNamespace(nodes=mesh.nodes, elements=elements, order=order)
    grads, weights = plane_gradients(part)
    return grads, np.abs(weights)


def _operator(layout: Layout, grads: np.ndarray) -> np.ndarray:
    """The operator ``B`` of the active components on the unknowns of the nodes of the
    elements, ``(m, q, a, n nd)`` (columns: node by node)."""
    m, q, n, _ = grads.shape
    b = np.zeros((m, q, layout.n_active, n, layout.nd))
    for row, dof, d in layout.entries:
        b[:, :, row, :, dof] += grads[..., d]
    return b.reshape(m, q, layout.n_active, n * layout.nd)


@njit(cache=True)
def _scatter(elements, nd, ke, indptr_n, indices_n, data):
    """Add the element matrices ``ke`` (unknowns node by node) into the values of a CSR
    matrix of the node pattern ``indptr_n``, ``indices_n`` (nodes of an element may
    repeat: the masters of linked nodes)."""
    m, nn = elements.shape
    pos = np.empty((nn, nn), dtype=np.int64)
    for e in range(m):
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
                        data[start + p * nd + c2] += ke[e, nd * a + c, nd * b + c2]


class _Pattern:
    """The sparse matrix of the unknowns of the master nodes of a mesh, filled element by
    element."""

    def __init__(self, mapped: np.ndarray, n_nodes: int, nd: int):
        from morphogen.homogenization.fe import _expand_columns, node_pattern

        self.mapped = np.ascontiguousarray(mapped, dtype=np.int64)
        self.nd = nd
        self.indptr_n, self.indices_n = node_pattern(self.mapped, n_nodes)
        indices = _expand_columns(self.indptr_n, self.indices_n, nd)
        lengths = np.repeat(np.diff(self.indptr_n) * nd, nd)
        indptr = np.zeros(nd * n_nodes + 1, dtype=np.int64)
        np.cumsum(lengths, out=indptr[1:])
        self.indices, self.indptr = indices, indptr
        self.shape = (nd * n_nodes, nd * n_nodes)

    def zeros(self) -> np.ndarray:
        return np.zeros(self.indices.size)

    def add(self, data: np.ndarray, part: slice, ke: np.ndarray) -> None:
        _scatter(self.mapped[part], self.nd, np.ascontiguousarray(ke), self.indptr_n,
                 self.indices_n, data)  # fmt: skip

    def matrix(self, data: np.ndarray) -> sp.csr_matrix:
        return sp.csr_matrix((data, self.indices, self.indptr), shape=self.shape)


# -- the laws of the elements ---------------------------------------------------------------


def _inert(material: Material, physics: str) -> bool:
    """Whether a material carries nothing for a physics: a void (and, for a transport
    phenomenon, an insulator)."""
    if physics in COUPLINGS:
        return bool(material.void)
    return material.inert(physics)


def _oriented(material: Material) -> bool:
    from morphogen.homogenization.coupled import _oriented as oriented

    return oriented(material)


def element_laws(mesh, materials: dict[int, Material], physics: str, *,
                 temperature: float = 300.0):  # fmt: skip
    """The laws of the elements of a mesh for a physics: the material of each element
    (``-1`` for the inert ones), the laws ``L`` (one per material, ``(k, nz, nz)``) and
    their thermal fluxes ``lambda`` (``(k, nz)``) of ``S = L Z - lambda dT``, and the
    thermal strains of the elastic ones (``(k, 6)``, None otherwise). The crystals are
    turned by the orientations of their grains (``mesh.cell``, ``mesh.orientations``)."""
    phase = np.asarray(mesh.phase, dtype=np.int64)
    grains, orientations = mesh.cell, mesh.orientations
    if physics in COUPLINGS:
        present = [int(p) for p in np.unique(phase)]
        oriented = grains is not None and orientations is not None
        mat = np.full(phase.size, -1, dtype=np.int64)
        laws, eigen = [], []
        for p in present:
            m = materials[p]
            if m.void:
                continue
            sel = np.flatnonzero(phase == p)
            try:
                if oriented and _oriented(m):
                    ids, inverse = np.unique(grains[sel], return_inverse=True)
                    mat[sel] = len(laws) + inverse
                    for g in ids:
                        law, lam = coupled_law(m, physics, np.asarray(orientations, float)[g],
                                               temperature=temperature)  # fmt: skip
                        laws.append(law)
                        eigen.append(lam)
                    continue
                law, lam = coupled_law(m, physics, temperature=temperature)
            except ValueError as exc:
                raise ValueError(f"phase {p}: {exc}") from None
            mat[sel] = len(laws)
            laws.append(law)
            eigen.append(lam)
        nz = sum(_SIZES[f][1] for f in COUPLINGS[physics])
        return mat, np.array(laws).reshape(-1, nz, nz), np.array(eigen).reshape(-1, nz), None
    table = material_table(phase, materials, physics, grains=grains, orientations=orientations)
    laws = np.asarray(table.matrices, dtype=float)
    if physics == "elastic":
        strains = np.asarray(table.eigen, dtype=float)
        return table.mat, laws, np.einsum("kab,kb->ka", laws, strains), strains
    return table.mat, laws, np.zeros(laws.shape[:2]), None


def _condensed_laws(laws: np.ndarray, eigen: np.ndarray, layout: Layout):
    """The laws on the active components: the plane strain ones, or those of plane stress
    condensed at the points (``L_aa - L_ac L_cc^-1 L_ca``), and the matrices that give the
    condensed components, ``Z_c = R (lambda_c dT) - R L_ca Z_a`` (``R = L_cc^-1``; a
    pseudo-inverse where a field has no stiffness)."""
    a = np.asarray(layout.active)
    la = laws[:, a][:, :, a]
    lam = eigen[:, a]
    if not layout.condensed:
        return la, lam, None
    c = np.asarray(layout.condensed)
    lcc = laws[:, c][:, :, c]
    # scaled by its diagonal (the blocks of a coupled law differ by twenty orders of
    # magnitude), a component without stiffness left out by the pseudo-inverse
    diag = np.abs(np.diagonal(lcc, axis1=1, axis2=2))
    d = np.where(diag > 0, 1.0 / np.sqrt(np.where(diag > 0, diag, 1.0)), 0.0)
    scaled = d[:, :, None] * lcc * d[:, None, :]
    r = d[:, :, None] * np.linalg.pinv(scaled, rcond=1e-12) * d[:, None, :]
    lac, lca = laws[:, a][:, :, c], laws[:, c][:, :, a]
    la = la - lac @ r @ lca
    lam = lam - np.einsum("kac,kc->ka", lac @ r, eigen[:, c])
    return 0.5 * (la + np.swapaxes(la, 1, 2)), lam, (r, lca, eigen[:, c])


# -- the results --------------------------------------------------------------------------


@dataclass
class PeriodicSolution:
    """The response of a periodic element to a loading: the mean ``gradient`` of the cell
    (all the components of the layout: the macroscopic degrees of freedom; zero in plane
    strain; in plane stress, the mean over the material of the components condensed at
    the points) and the mean physical ``flux`` (zero in the pores), with their ``names``
    and ``duals``; ``temperature``: the change of temperature; ``controls``: which
    active components were prescribed as gradients; ``phases``: for each phase, its mean
    ``gradient`` and ``flux`` and its ``fraction`` of the cell; ``fields``: with
    ``fields=True``, the total field ``u = E x + w`` at the nodes (``nodal``), the
    fluctuation (``fluctuation``) and the means of the elements (``gradient``,
    ``flux``)."""

    physics: str
    names: tuple[str, ...]
    duals: tuple[str, ...]
    gradient: np.ndarray
    flux: np.ndarray
    temperature: float
    controls: dict
    phases: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict, repr=False)

    def components(self) -> dict[str, float]:
        """The mean gradients and fluxes by their names (``E11``, ``S11``, ``G3``...)."""
        out = {n: float(v) for n, v in zip(self.names, self.gradient, strict=True)}
        out.update({n: float(v) for n, v in zip(self.duals, self.flux, strict=True)})
        return out

    def __getitem__(self, name: str) -> float:
        values = self.components()
        key = _canonical(name)
        if key not in values:
            raise KeyError(f"{name!r}: one of {tuple(values)}")
        return values[key]

    def to_dict(self) -> dict:
        out = {"physics": self.physics, "temperature": self.temperature}
        out.update(self.components())
        out["phases"] = {
            str(p): {"fraction": v["fraction"],
                     **{n: float(x) for n, x in zip(self.names, v["gradient"], strict=True)},
                     **{n: float(x) for n, x in zip(self.duals, v["flux"], strict=True)}}
            for p, v in self.phases.items()
        }  # fmt: skip
        out["info"] = dict(self.info)
        return out


@dataclass
class EffectiveLaw:
    """The effective law of a periodic element: ``S = L* Z - lambda* dT`` on its
    macroscopic degrees of freedom (``names``, their fluxes ``duals``; generalized
    fluxes ``S``, the physical ones ``factors * S``), with ``matrix`` ``L*`` and
    ``eigen`` ``lambda*``, exactly zero along the components that nothing holds.
    :meth:`tensors` gives the tensors of the physics, as
    :func:`~morphogen.homogenization.coupled.split_law` does for the couplings."""

    physics: str
    plane: str | None
    names: tuple[str, ...]
    duals: tuple[str, ...]
    factors: tuple[float, ...]
    matrix: np.ndarray
    eigen: np.ndarray
    temperature: float = 300.0
    info: dict = field(default_factory=dict)

    def tensors(self) -> dict:
        """The tensors of the law: ``stiffness`` and ``compliance``, ``thermal_stress``
        and ``thermal_expansion`` (elasticity; in the plane, those of its hypothesis on
        the components 11, 22, 12, or the six of generalized plane strain);
        ``conductivity`` (a transport phenomenon: ``Q = -K G``); those of
        :func:`~morphogen.homogenization.coupled.split_law` for a coupling whose six
        strain and three gradient components are all macroscopic (in space, or in
        generalized plane strain), the law ``tensor`` otherwise. NaN for the strains along the
        stresses that the cell does not bear (across layers that void separates)."""
        if self.physics == "elastic":
            c = self.matrix
            out = {"stiffness": c, "thermal_stress": self.eigen}
            comp, borne = unit_strains(c)
            if borne.any():
                comp_s = np.where(borne & borne[:, None], 0.5 * (comp + comp.T), np.nan)
                expansion = np.where(borne, comp @ self.eigen, np.nan)
                out.update(compliance=comp_s, thermal_expansion=expansion)
            return out
        if self.physics not in COUPLINGS:
            return {"conductivity": self.matrix}
        nz = sum(_SIZES[f][1] for f in COUPLINGS[self.physics])
        if len(self.names) == nz:
            return split_law(self.matrix, self.physics, temperature=self.temperature)
        return {"tensor": self.matrix}

    def entries(self) -> dict[str, float]:
        """The entries of the law as the columns of a table of results: ``C11`` ...
        (elasticity, Voigt numbering 1 to 6), ``K11`` ... (a transport), those of
        :func:`~morphogen.homogenization.coupled.coupled_entries` for a full coupled
        law, ``L[E11,G3]`` ... otherwise."""
        out: dict[str, float] = {}
        if self.physics == "elastic" or self.physics not in COUPLINGS:
            letter = "C" if self.physics == "elastic" else "K"
            index = [_number(n) for n in self.names]
            for i in range(len(self.names)):
                for j in range(i, len(self.names)):
                    out[f"{letter}{index[i]}{index[j]}"] = float(self.matrix[i, j])
            return out
        tensors = self.tensors()
        if "stiffness" in tensors or "permittivity" in tensors or "seebeck" in tensors:
            return coupled_entries(tensors)
        for i, a in enumerate(self.names):
            for j in range(i, len(self.names)):
                out[f"L[{a},{self.names[j]}]"] = float(self.matrix[i, j])
        return out

    def to_dict(self) -> dict:
        return {
            "physics": self.physics,
            "plane": self.plane,
            "names": list(self.names),
            "duals": list(self.duals),
            "matrix": self.matrix.tolist(),
            "eigen": self.eigen.tolist(),
            "entries": self.entries(),
            "info": dict(self.info),
        }


def _number(name: str) -> str:
    """The Voigt number (1 to 6) of a strain component, or the index of a gradient."""
    suffix = name[1:]
    if suffix in _SUFFIX["displacement"]:
        return str(_SUFFIX["displacement"].index(suffix) + 1)
    return suffix


def _canonical(name: str) -> str:
    """A component name with its alias of shear written in the Voigt order (``E21`` ->
    ``E12``)."""
    name = str(name).strip()
    letter, suffix = name[:1], name[1:]
    return letter + _ALIASES.get(suffix, suffix)


# -- the element -----------------------------------------------------------------------------


class PeriodicElement:
    """The periodic element of a mesh (see the module): a :class:`~morphogen.mesh.tetra.
    TetMesh` (space) or a :class:`~morphogen.mesh.triangles.TriMesh` (the plane, with the
    hypothesis ``plane``) of one cell of a periodic microstructure, of any shape, with
    the materials of its phases, for ``physics`` (``"elastic"``, a transport phenomenon
    or a coupling).

    ``periods``: the periods of the lattice (rows; default those recorded by the mesher,
    or the sides of the box of a periodic mesh); ``link_tolerance``: the distance within
    which two positions are translates (default: :data:`~morphogen.mesh.periodic.
    TOLERANCE` times the longest period); ``temperature``: the mean temperature of a
    thermoelectric law (K); ``solver``: ``"auto"``, ``"direct"``, ``"amg"`` or ``"cg"``
    for the fluctuations (the coupled problems, indefinite, are factorized);
    ``regularization``: the relative shift of the diagonal of porous problems (the
    pieces that their links let turn)."""

    def __init__(self, mesh, materials: dict[int, Material], physics: str = "elastic", *,
                 plane: str | None = None, periods=None, link_tolerance: float | None = None,
                 temperature: float = 300.0, solver: str = "auto", tol: float = 1e-8,
                 maxiter: int | None = None, regularization: float = 1e-12):  # fmt: skip
        if isinstance(mesh, TetMesh):
            dim = 3
        elif isinstance(mesh, TriMesh):
            dim = 2
        else:
            raise TypeError("the periodic element needs a TetMesh or a TriMesh")
        self.physics = str(physics)
        self.temperature = float(temperature)
        self.layout = layout_of(self.physics, dim, plane, temperature=self.temperature)
        self.plane = self.layout.plane
        a = mesh_periods(mesh) if periods is None else as_periods(periods, dim)
        if a.shape[0] != dim:
            raise ValueError(f"periods: {dim} vectors, a lattice of the cell of the mesh")
        self.periods = a
        self.volume = cell_measure(a)
        self.solver_method = solver
        self.tol = float(tol)
        self.maxiter = maxiter
        self.link_tolerance = link_tolerance
        phases = [int(p) for p in np.unique(mesh.phase)]
        missing = [p for p in phases if p not in materials]
        if missing:
            raise ValueError(f"no material for phase(s) {missing}; phases present: {phases}")
        self.materials = materials
        voids = [p for p in phases if _inert(materials[p], self.physics)]
        solid = [p for p in phases if p not in voids]
        if not solid:
            raise ValueError(f"no phase of the mesh carries the {self.physics} problem")
        covered = float(np.abs(_measures(mesh)).sum()) / self.volume
        if covered > 1.0 + 1e-6:
            raise ValueError(
                f"the mesh covers {covered:.6g} times the cell of its periods: give the "
                "periods of the lattice of the mesh (its elements, one cell)"
            )
        self.has_voids = bool(voids) or covered < 1.0 - 1e-9
        self.regularization = float(regularization) if self.has_voids else 0.0
        if voids:
            mesh = mesh.subset(solid)
        self.floating_fraction = 0.0
        links = self._links(mesh)
        #: the nodes of the boundary without a translate, None for a mesh of an unknown shape
        self.unlinked = self._check_links(mesh, links)
        if len(self.layout.fields) == 1:
            mesh, links = self._drop_floating(mesh, links)
        self.mesh = mesh
        self.links = links
        self.mat, laws, eigen, strains = element_laws(mesh, materials, self.physics,
                                                      temperature=self.temperature)  # fmt: skip
        self.laws_full, self.eigen_full, self.thermal_strains = laws, eigen, strains
        self.laws, self.eigen, self.recovery = _condensed_laws(laws, eigen, self.layout)
        phase = np.asarray(mesh.phase)
        self.phases = tuple(int(p) for p in np.unique(phase))
        self.stat = np.searchsorted(self.phases, phase)
        self._dofs()
        self._assembled = None
        self._solver = None
        self._influence = None
        self._coarse = None  # (whether with near-null modes, the coarse space)
        self._geometry: list | None = None

    # -- the mesh and its links -----------------------------------------------------------

    def _links(self, mesh) -> PeriodicLinks:
        return periodic_links(mesh.nodes, self.periods, candidates=boundary_nodes(mesh),
                              tol=self.link_tolerance)  # fmt: skip

    def _graph(self, mesh, links) -> sp.csr_matrix:
        """The graph of the nodes of the elements, joined by their links."""
        e = mesh.elements
        rows = np.concatenate([np.repeat(e[:, 0], e.shape[1] - 1), links.slave])
        cols = np.concatenate([e[:, 1:].ravel(), links.master])
        n = mesh.n_nodes
        return sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()

    def _drop_floating(self, mesh, links):
        """Leave out the pieces of the mesh that touch no other cell (no link): they carry
        nothing, and their rigid motions would be free."""
        n_comp, labels = connected_components(self._graph(mesh, links), directed=False)
        if n_comp == 1 and len(links):
            return mesh, links
        linked = np.zeros(n_comp, dtype=bool)
        linked[labels[links.slave]] = True
        keep = linked[labels[mesh.elements[:, 0]]]
        if keep.all():
            return mesh, links
        if not keep.any():
            raise ValueError("no piece of the mesh is linked to its translates: no cell to load")
        vol = np.abs(_measures(mesh))
        self.floating_fraction = float(vol[~keep].sum() / vol.sum())
        log.warning("periodic element: %.3g%% of the material in pieces that touch no "
                    "other cell, left out (they carry nothing)",
                    100 * self.floating_fraction)  # fmt: skip
        mesh = mesh.select(keep)
        return mesh, self._links(mesh)

    def _check_links(self, mesh, links) -> int | None:
        """Every node of the boundary of a cell without pores is linked, and with pores every node
        of the faces of its box that an element of the next cell faces: otherwise the faces of the
        cell do not match (the periodic element needs translates)."""
        outer, box = _outer_nodes(mesh)
        if outer is None:
            return None
        alone = np.setdiff1d(outer, np.concatenate([links.slave, links.master]))
        amiss = alone.size
        if self.has_voids:  # (the others are on the surface of a pore)
            amiss = _facing_elements(mesh, alone) if box else 0
        if amiss:
            raise ValueError(
                f"{amiss} nodes of the boundary of the cell have no translate: the "
                "periodic element needs a mesh whose opposite faces match (a periodic mesh, "
                "or whole cells), with the periods of its lattice"
            )
        if alone.size:
            log.info("periodic element: %d nodes of the boundary of the cell without a "
                     "translate (on the surfaces of the pores)", alone.size)  # fmt: skip
        return int(alone.size)

    # -- the unknowns ------------------------------------------------------------------

    def _dofs(self) -> None:
        """The unknowns: the components of the fluctuation at the master nodes, those of
        one node of each piece (and of the nodes of a field that no element carries) held
        at zero."""
        lay, mesh = self.layout, self.mesh
        masters = self.links.masters(mesh.n_nodes)
        heads, index = np.unique(masters, return_inverse=True)
        self.heads = heads
        self.node_index = index  # the master of each node, numbered among the masters
        self.mapped = index[mesh.elements]
        n = len(heads)
        nd = lay.nd
        held = np.zeros(n * nd, dtype=bool)
        for k, _ in enumerate(lay.fields):
            dofs = [d for d in range(nd) if lay.dof_field[d] == k]
            carries = self._carries(k)
            touched = np.zeros(n, dtype=bool)
            touched[np.unique(self.mapped[carries])] = True
            for d in dofs:
                held[np.flatnonzero(~touched) * nd + d] = True
            if not carries.any():
                continue
            corners = self.mapped[carries]
            graph = sp.coo_matrix(
                (np.ones(corners.size - len(corners)),
                 (np.repeat(corners[:, 0], corners.shape[1] - 1), corners[:, 1:].ravel())),
                shape=(n, n),
            )  # fmt: skip
            _, labels = connected_components(graph, directed=False)
            nodes = np.flatnonzero(touched)
            first = np.full(labels.max() + 1, -1)
            first[labels[nodes[::-1]]] = nodes[::-1]  # the first node of each piece
            heads_of_pieces = first[np.unique(labels[nodes])]
            for d in dofs:
                held[heads_of_pieces * nd + d] = True
        self.free = np.flatnonzero(~held)
        self.n_free = len(self.free)

    def _carries(self, k: int) -> np.ndarray:
        """The elements whose material has the block of the field ``k`` in its law."""
        rows = [i for i in range(self.layout.nz) if self.layout.row_field[i] == k]
        return np.append(self.laws_full[:, rows, rows].any(axis=1), False)[self.mat]

    @functools.cached_property
    def held(self) -> np.ndarray:
        """The projector on the macroscopic components that the cell holds, field by field: by the
        elements that carry it (:mod:`morphogen.homogenization.connections`)."""
        lay, mesh = self.layout, self.mesh
        field_of, active = np.asarray(lay.row_field), np.asarray(lay.active)
        same, out = self.links.masters(mesh.n_nodes), np.eye(active.size)
        for k, kind in enumerate(lay.fields):
            carries = self._carries(k)
            if carries.all() and not self.has_voids:
                continue
            held = held_by_elements(mesh.nodes, mesh.elements[carries], same=same,
                                    periods=self.periods,
                                    elastic=kind == "displacement")  # fmt: skip
            mine = np.flatnonzero(field_of[active] == k)
            first = np.flatnonzero(field_of == k)[0]
            out[np.ix_(mine, mine)] = among(held, active[mine] - first)
        return out

    # -- assembly ------------------------------------------------------------------------

    def _chunks(self):
        """The chunks of elements, the gradients and weights of their points (computed
        once)."""
        if self._geometry is None:
            mesh = self.mesh
            n_el, nn = mesh.elements.shape
            q = len(_TET_GAUSS[mesh.order][1]) if self.layout.dim == 3 else (1 if nn == 3 else 3)
            per = max(256, _BUDGET // max(1, q * self.layout.n_active * nn * self.layout.nd))
            out = []
            for start in range(0, n_el, per):
                part = slice(start, min(start + per, n_el))
                grads, weights = _gradients(mesh, mesh.elements[part])
                out.append((part, grads, weights))
            self._geometry = out
        return self._geometry

    def _assemble(self):
        """``K_ww`` (on all the unknowns of the masters), ``K_wE`` (dense), ``K_EE``,
        ``f_w`` and ``f_E``."""
        if self._assembled is not None:
            return self._assembled
        lay = self.layout
        pattern = _Pattern(self.mapped, len(self.heads), lay.nd)
        data = pattern.zeros()
        n_dof = len(self.heads) * lay.nd
        k_we = np.zeros((n_dof, lay.n_active))
        f_w = np.zeros(n_dof)
        k_ee = np.zeros((lay.n_active, lay.n_active))
        f_e = np.zeros(lay.n_active)
        for part, grads, weights in self._chunks():
            mat = self.mat[part]
            ok = mat >= 0
            law = self.laws[np.maximum(mat, 0)]
            lam = self.eigen[np.maximum(mat, 0)]
            law[~ok] = 0.0
            lam[~ok] = 0.0
            b = _operator(lay, grads)
            ke = np.einsum("mq,mqai,mab,mqbj->mij", weights, b, law, b, optimize=True)
            pattern.add(data, part, ke)
            dofs = self._element_dofs(part)
            kw = np.einsum("mq,mqai,mab->mib", weights, b, law, optimize=True)
            np.add.at(k_we, dofs.ravel(), kw.reshape(-1, lay.n_active))
            fw = np.einsum("mq,mqai,ma->mi", weights, b, lam, optimize=True)
            np.add.at(f_w, dofs.ravel(), fw.ravel())
            vol = weights.sum(axis=1)
            k_ee += np.einsum("m,mab->ab", vol, law)
            f_e += vol @ lam
        k_ww = pattern.matrix(data)
        self._assembled = (k_ww, k_we, 0.5 * (k_ee + k_ee.T), f_w, f_e)
        return self._assembled

    def _element_dofs(self, part: slice) -> np.ndarray:
        """The unknowns of the nodes of some elements, ``(m, n nd)``, node by node."""
        nd = self.layout.nd
        mapped = self.mapped[part]
        return (mapped[:, :, None] * nd + np.arange(nd)).reshape(len(mapped), -1)

    def _reduced(self, k_ww: sp.csr_matrix) -> sp.csr_matrix:
        """``K_ww`` on the free unknowns, regularized for porous media."""
        k = k_ww[self.free][:, self.free].tocsr()
        if self.regularization > 0 and k.shape[0]:
            diag = k.diagonal()
            shift = np.zeros(diag.size)
            dof_field = np.asarray(self.layout.dof_field)[self.free % self.layout.nd]
            for f in np.unique(dof_field):
                sel = dof_field == f
                shift[sel] = self.regularization * float(np.mean(diag[sel]))
            k = (k + sp.diags(shift)).tocsr()
        return k

    def _scaling(self, k: sp.csr_matrix) -> np.ndarray | None:
        """The scaling of the unknowns of a problem of several fields by the diagonal of
        its matrix (None for one field)."""
        if len(self.layout.fields) == 1 or not k.shape[0]:
            return None
        diag = np.abs(k.diagonal())
        return 1.0 / np.sqrt(np.where(diag > 0, diag, 1.0))

    def _linear_solver(self, k: sp.csr_matrix, symmetric: bool = True) -> LinearSolver:
        """The solver of the matrix of the fluctuations (``k`` on the free unknowns)."""
        n = k.shape[0]
        definite = self.physics not in COUPLINGS or self.physics in (
            "magnetoelectric", "thermoelectric")  # fmt: skip
        method = self.solver_method
        if not definite:
            if method not in ("auto", "direct"):
                log.warning("periodic element: the %s problem is indefinite, factorized",
                            self.physics)  # fmt: skip
            if n > _COUPLED_LARGE:
                log.warning("periodic element: a direct factorization of %d unknowns", n)
            method = "direct"
        elif method == "auto" and self.layout.dim == 2:
            method = "direct" if n <= _PLANE_DIRECT_LIMIT else "amg"
        method = choose_method(method, n)
        near_null, dofs, coarse = None, None, None
        if method == "amg" and self.layout.elastic and self.layout.nd == 3:
            dofs = self.free
            modes = np.zeros((len(self.heads) * 3, 3))
            for c in range(3):
                modes[c::3, c] = 1.0
            near_null = modes[self.free]
        if (method == "amg" and isinstance(self.mesh, TetMesh) and self.mesh.order == 2
                and len(self.layout.fields) == 1):  # fmt: skip
            coarse = self._coarse_space(near_null)
        return LinearSolver(k, method=method, tol=self.tol, maxiter=self.maxiter,
                            near_null=near_null, coarse=coarse, symmetric=symmetric,
                            dofs=dofs)  # fmt: skip

    def _coarse_space(self, near_null: np.ndarray | None) -> tuple:
        """The coarse space of the two-level multigrid of the 10-node tetrahedra, as in
        :mod:`morphogen.homogenization.fe`: the unknowns of the masters of the corner
        nodes, interpolated linearly into those of all the masters (a mid-edge node takes
        the mean of the ends of its edge, whose classes carry their values), with their
        near-null modes and their degrees of freedom."""
        from morphogen.homogenization.fe import linear_interpolation

        key = near_null is not None
        if self._coarse is not None and self._coarse[0] == key:  # (the same at each tangent)
            return self._coarse[1]
        nd = self.layout.nd
        n = len(self.heads)
        p_nodes, corners = linear_interpolation(self.mesh)  # (nodes x corner nodes)
        classes = sp.csr_matrix((np.ones(corners.size), (np.arange(corners.size),
                                 self.node_index[corners])), shape=(corners.size, n))  # fmt: skip
        by_master = (p_nodes[self.heads] @ classes).tocsr()  # (masters x masters)
        full = sp.kron(by_master, sp.identity(nd), format="csr")
        on_corner = np.zeros(n, dtype=bool)
        on_corner[self.node_index[corners]] = True
        position = np.full(n * nd, -1)
        position[self.free] = np.arange(self.n_free)
        cols = self.free[np.repeat(on_corner, nd)[self.free]]  # free unknowns of corners
        p = full[self.free][:, cols].tocsr()
        p.eliminate_zeros()
        coarse_null = None if near_null is None else near_null[position[cols]]
        space = (p, coarse_null, cols if nd == 3 else None)
        self._coarse = (key, space)
        return space

    def _solve_columns(self, solver: LinearSolver, rhs: np.ndarray) -> tuple[np.ndarray, list]:
        """Solutions of several right-hand sides (columns)."""
        if rhs.shape[1] == 0:
            return np.zeros((solver.matrix.shape[0], 0)), []
        if solver.method == "direct":
            x, info = solver.solve(rhs)
            x = np.asarray(x)
            return (x.reshape(rhs.shape) if x.size == rhs.size else np.zeros(rhs.shape)), [info]
        cols, infos = [], []
        for j in range(rhs.shape[1]):
            x, info = solver.solve(rhs[:, j])
            cols.append(x)
            infos.append(info)
        return np.column_stack(cols), infos

    def _condensation(self):
        """The fluctuations of the unit macroscopic components and of the unit change of
        temperature, and the effective law (the exact condensation of the element on its
        macroscopic degrees of freedom)."""
        if self._influence is not None:
            return self._influence
        t0 = time.perf_counter()
        k_ww, k_we, k_ee, f_w, f_e = self._assemble()
        t_assembly = time.perf_counter() - t0
        k = self._reduced(k_ww)
        d = self._scaling(k)
        scaled = k if d is None else (sp.diags(d) @ k @ sp.diags(d)).tocsr()
        self._solver = self._linear_solver(scaled)
        rhs = np.column_stack([k_we[self.free], f_w[self.free]])
        scale = np.sqrt(np.sum(rhs * rhs, axis=0))
        t1 = time.perf_counter()
        if d is None:
            x, infos = self._solve_columns(self._solver, rhs)
        else:
            x, infos = self._solve_columns(self._solver, d[:, None] * rhs)
            x = d[:, None] * x
        x[:, scale == 0] = 0.0
        coupling = k_we[self.free].T
        law = (k_ee - coupling @ x[:, :-1]) / self.volume
        law = projected(0.5 * (law + law.T), self.held)
        eigen = self.held @ (f_e - coupling @ x[:, -1]) / self.volume
        info = {
            "solver": self._solver.method,
            "n_dofs": int(self.n_free),
            "n_macroscopic": int(self.layout.n_active),
            "iterations": int(sum(i.iterations for i in infos)),
            "residual": float(max((i.residual for i in infos), default=0.0)),
            "assembly_s": round(t_assembly, 4),
            "setup_s": round(self._solver.setup_s, 4),
            "solve_s": round(time.perf_counter() - t1, 4),
            "links": len(self.links),
            "link_classes": self.links.classes(),
            "unlinked": self.unlinked,
            "floating_fraction": self.floating_fraction,
            "volume": self.volume,
        }
        self._influence = (x[:, :-1], x[:, -1], law, eigen, info)
        return self._influence

    # -- the linear problems ------------------------------------------------------------

    def effective(self) -> EffectiveLaw:
        """The effective law of the cell on its macroscopic degrees of freedom."""
        _, _, law, eigen, info = self._condensation()
        lay = self.layout
        factors = tuple(lay.factors[i] for i in lay.active)
        return EffectiveLaw(self.physics, self.plane, lay.active_names, lay.active_duals,
                            factors, law, eigen, self.temperature, dict(info))  # fmt: skip

    def parse(self, loading=None, **values) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """The prescriptions of a loading: a text ``"E11=0.01 S22=0 dT=10"``, a mapping
        of the same names, or a :class:`~morphogen.homogenization.core.Loading`, and
        keyword values. Returns, for each active component, whether its gradient is
        prescribed, its gradient and its generalized flux (one of the two prescribed;
        the flux zero when nothing is said), and the change of temperature."""
        spec = _loading_spec(loading, self.layout)
        spec.update({_canonical(k) if k not in ("dT", "temperature") else "dT": v
                     for k, v in values.items()})  # fmt: skip
        lay = self.layout
        dt = spec.pop("dT", spec.pop("temperature", 0.0))
        dt = 0.0 if dt is None else as_number(dt, "dT")
        controls = np.zeros(lay.n_active, dtype=bool)
        gradient = np.zeros(lay.n_active)
        flux = np.zeros(lay.n_active)
        given = set()
        for name, value in spec.items():
            value = as_number(value, name)
            if not math.isfinite(value):
                raise ValueError(f"{name}: a finite value")
            if name in lay.names:
                i, kinematic = lay.names.index(name), True
            elif name in lay.duals:
                i, kinematic = lay.duals.index(name), False
            else:
                raise ValueError(
                    f"loading: unknown component {name!r} of the {self.physics} problem; "
                    f"gradients {lay.names}, fluxes {lay.duals}, dT"
                )
            if i not in lay.active:
                if value != 0.0:
                    hypothesis = "strain" if i in lay.zero else "stress"
                    raise ValueError(
                        f"{name}: not a degree of freedom of plane {hypothesis} (zero "
                        f"{'gradient' if i in lay.zero else 'flux'} across the plane)"
                    )
                continue
            if i in given:
                raise ValueError(f"loading: component {lay.names[i]} given twice")
            given.add(i)
            a = lay.active.index(i)
            if kinematic:
                controls[a] = True
                gradient[a] = value
            else:
                flux[a] = value / lay.factors[i]
        if dt and not np.any(self.eigen):
            log.info("periodic element: no material has a thermal flux (dT has no effect)")
        return controls, gradient, flux, dt

    def solve(self, loading=None, *, fields: bool = False, bordered: bool = False,
              **values) -> PeriodicSolution:  # fmt: skip
        """The response of the cell to a loading (:meth:`parse`): its macroscopic
        gradients and mean fluxes, those of its phases and, with ``fields``, the fields.
        ``bordered``: solve the bordered system itself (:meth:`bordered_system`) rather
        than its condensation (the same solution)."""
        controls, gradient, flux, dt = self.parse(loading, **values)
        u = ~controls
        held = among(self.held, u)
        if not bears(held, flux[u]):
            raise ValueError("the prescribed fluxes cannot be carried: the effective law is "
                             "singular on the free components (a phase that does not percolate, "
                             "or parts that void separates)")  # fmt: skip
        if bordered:
            t0 = time.perf_counter()
            m, w_free = self._solve_bordered(controls, gradient, flux, dt)
            info = {"solver": "bordered", "n_dofs": int(self.n_free + (~controls).sum()),
                    "solve_s": round(time.perf_counter() - t0, 4),
                    "volume": self.volume}  # fmt: skip
        else:
            x, x_t, law, eigen, info = self._condensation()
            info = dict(info)
            m = gradient.copy()
            if u.any():
                rhs = flux[u] + eigen[u] * dt - law[np.ix_(u, controls)] @ gradient[controls]
                m[u] = condensed(law[np.ix_(u, u)], rhs, flux[u], held)
            w_free = x_t * dt - x @ m
        return self._response(m, w_free, dt, controls, info, fields)

    def bordered_system(self, controls) -> sp.csr_matrix:
        """The bordered matrix of the element on its unknowns: the free fluctuations and
        the macroscopic components whose flux is prescribed (``controls``: for each
        active component, true where its gradient is prescribed)."""
        controls = np.asarray(controls, dtype=bool)
        k_ww, k_we, k_ee, _, _ = self._assemble()
        u = ~controls
        k = self._reduced(k_ww)
        side = sp.csr_matrix(k_we[self.free][:, u])
        corner = sp.csr_matrix(k_ee[np.ix_(u, u)])
        return sp.bmat([[k, side], [side.T, corner]], format="csr")

    def _solve_bordered(self, controls, gradient, flux, dt):
        from scipy.sparse.linalg import spsolve

        _, k_we, k_ee, f_w, f_e = self._assemble()
        u = ~controls
        a = self.bordered_system(controls)
        known = gradient[controls]
        rhs_w = f_w[self.free] * dt - k_we[self.free][:, controls] @ known
        rhs_e = self.volume * flux[u] + f_e[u] * dt - k_ee[np.ix_(u, controls)] @ known
        rhs = np.concatenate([rhs_w, rhs_e])
        # (what nothing holds stays at zero, where the regularization alone would hold it)
        b = sp.block_diag([sp.identity(self.n_free), basis(among(self.held, u))], format="csr")
        a, rhs = (b.T @ a @ b).tocsr(), b.T @ rhs
        # the unknowns scaled by the diagonal (the blocks of a coupled law differ by twenty
        # orders of magnitude)
        diag = np.abs(a.diagonal())
        d = 1.0 / np.sqrt(np.where(diag > 0, diag, 1.0))
        scaled = (sp.diags(d) @ a @ sp.diags(d)).tocsc()
        sol = b @ (d * spsolve(scaled, d * rhs))
        m = gradient.copy()
        m[u] = sol[self.n_free :]
        return m, sol[: self.n_free]

    def _response(self, m, w_free, dt, controls, info, fields) -> PeriodicSolution:
        """The means of the cell and of its phases for the macroscopic components ``m``
        and the free fluctuations ``w_free``."""
        lay = self.layout
        w = np.zeros(len(self.heads) * lay.nd)
        w[self.free] = w_free
        z_sum = np.zeros((len(self.phases), lay.nz))
        s_sum = np.zeros((len(self.phases), lay.nz))
        v_sum = np.zeros(len(self.phases))
        element_z, element_s = [], []
        m_full = np.zeros(lay.nz)
        m_full[list(lay.active)] = m
        for part, grads, weights in self._chunks():
            mat = self.mat[part]
            ok = mat >= 0
            k = np.maximum(mat, 0)
            b = _operator(lay, grads)
            local = w[self._element_dofs(part)]
            z = np.zeros((*weights.shape, lay.nz))
            z[..., list(lay.active)] = m + np.einsum("mqai,mi->mqa", b, local)
            law_full = self.laws_full[k]
            if self.recovery is not None:  # the components condensed at the points
                r, lca, lam_c = (v[k] for v in self.recovery)
                za = z[..., list(lay.active)]
                zc = np.einsum("mcd,md->mc", r, lam_c * dt)[:, None] - np.einsum(
                    "mcd,mde,mqe->mqc", r, lca, za)  # fmt: skip
                z[..., list(lay.condensed)] = zc
            s = np.einsum("mab,mqb->mqa", law_full, z) - self.eigen_full[k][:, None] * dt
            s[~ok] = 0.0
            stat = self.stat[part]
            np.add.at(z_sum, stat, np.einsum("mq,mqa->ma", weights, z))
            np.add.at(s_sum, stat, np.einsum("mq,mqa->ma", weights, s))
            np.add.at(v_sum, stat, weights.sum(axis=1))
            if fields:
                vol = weights.sum(axis=1)[:, None]
                element_z.append(np.einsum("mq,mqa->ma", weights, z) / vol)
                element_s.append(np.einsum("mq,mqa->ma", weights, s) / vol)
        factors = np.asarray(lay.factors)
        gradient = np.zeros(lay.nz)
        gradient[list(lay.active)] = m
        if lay.condensed:
            solid = max(v_sum.sum(), 1e-300)
            gradient[list(lay.condensed)] = z_sum.sum(axis=0)[list(lay.condensed)] / solid
        flux = factors * s_sum.sum(axis=0) / self.volume
        phases = {}
        for g, p in enumerate(self.phases):
            if v_sum[g] <= 0:
                continue
            phases[p] = {
                "gradient": z_sum[g] / v_sum[g],
                "flux": factors * s_sum[g] / v_sum[g],
                "fraction": float(v_sum[g] / self.volume),
            }
        out = PeriodicSolution(
            self.physics, lay.names, lay.duals, gradient, flux, float(dt),
            {lay.names[i]: bool(c) for i, c in zip(lay.active, controls, strict=True)},
            phases, info,
        )  # fmt: skip
        if fields:
            out.fields = self._fields(m_full, w, element_z, element_s, factors)
        return out

    def _fields(self, m_full, w, element_z, element_s, factors) -> dict:
        """The total field at the nodes (``E x + w``), the fluctuation and the means of
        the elements."""
        lay, mesh = self.layout, self.mesh
        fluct = w.reshape(-1, lay.nd)[self.node_index]
        x = np.zeros((mesh.n_nodes, 3))
        x[:, : lay.dim] = mesh.nodes
        total = fluct.copy()
        dof, comp = 0, 0
        for k, kind in enumerate(lay.fields):
            n_nodal = sum(1 for f in lay.dof_field if f == k)
            if kind == "displacement":
                e = m_full[comp : comp + 6]
                tensor = np.array([[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2],
                                   [e[4] / 2, e[3] / 2, e[2]]])  # fmt: skip
                total[:, dof : dof + n_nodal] += (x @ tensor.T)[:, :n_nodal]
            else:
                total[:, dof] += x @ m_full[comp : comp + 3]
            dof, comp = dof + n_nodal, comp + _SIZES[kind][1]
        return {
            "nodal": total,
            "fluctuation": fluct,
            "gradient": np.concatenate(element_z) if element_z else np.zeros((0, lay.nz)),
            "flux": (np.concatenate(element_s) * factors if element_s
                     else np.zeros((0, lay.nz))),
        }  # fmt: skip

    # -- the nonlinear paths --------------------------------------------------------------

    def path(self, path, *, name: str = "path", newton_tol: float = 1e-6, max_newton: int = 25,
             max_cuts: int = 8, fields=None):  # fmt: skip
        """The response of the cell along a :class:`~morphogen.homogenization.paths.
        LoadingPath` (its components prescribed as strains or stresses, the change of
        temperature) in small strains: a :class:`~morphogen.homogenization.paths.PathResult`
        of the mean strains and stresses of the cell and of its phases at each converged
        step. The materials have any behaviour of the solvers of paths (elasticity, von
        Mises and Hill plasticity, porous and crystal plasticity, MFront behaviours,
        learned laws, viscoelasticity, damage, the bricks of :mod:`morphogen.behaviours`),
        integrated by the same kernels as :class:`~morphogen.homogenization.nonlinear.
        NonlinearFEProblem`; the steps are predicted, divided and grown back as there.
        In plane stress the strains across the plane are found at each point such that
        its stresses across the plane vanish. ``newton_tol``: the relative residual of the
        equilibrium of the fluctuations and of the prescribed macroscopic stresses;
        ``fields``: times at which the element means of the strains, stresses and plastic
        strains are recorded (``True``: every step). ``path``: a :class:`~morphogen.
        homogenization.paths.LoadingPath`, its mapping, or its text (``"t=0,1 n=10
        E11=0,0.01"``)."""
        from morphogen.homogenization.paths import LoadingPath

        if not self.layout.elastic:
            raise ValueError("loading paths: the elastic problems (physics='elastic')")
        path = LoadingPath.parse(path) if isinstance(path, str) else LoadingPath.from_spec(path)
        return _PathRun(self, path, newton_tol, max_newton,
                        max_cuts).run(name, fields)  # fmt: skip


def _measures(mesh) -> np.ndarray:
    return mesh.volumes() if isinstance(mesh, TetMesh) else mesh.areas()


def _facing_elements(mesh, nodes: np.ndarray) -> int:
    """How many of the ``nodes`` of the faces of a box have an element before them on the opposite
    face, rather than a pore of the next cell: at less than a quarter of the distance between the
    nodes of the longest edge of the nearest one."""
    from morphogen.homogenization.fe import _distance_to_triangles

    x, dim, close = mesh.nodes, mesh.nodes.shape[1], 0.25 / mesh.order
    nodes_of, faces_of = ((mesh.face_nodes, mesh.boundary_faces) if dim == 3
                          else (mesh.side_nodes, mesh.side_edges))  # fmt: skip
    facing = np.zeros(len(nodes), dtype=bool)
    for axis, side in product(range(dim), (0, 1)):
        on, faces = np.flatnonzero(np.isin(nodes, nodes_of(axis, side))), faces_of(axis, 1 - side)
        if not on.size or not len(faces):
            continue
        others = [d for d in range(dim) if d != axis]
        at, corners = x[nodes[on]][:, others], x[faces[:, :dim]][:, :, others]
        if dim == 2:
            low, high = corners.min(axis=1).T, corners.max(axis=1).T
            gap = np.maximum(low - at, at - high)
            facing[on] |= np.any(gap <= close * (high - low), axis=1)
            continue
        near = cKDTree(corners.mean(axis=1)).query(at, k=min(12, len(faces)))[1]
        gap, edge = _distance_to_triangles(at, corners[near.reshape(len(on), -1)])
        facing[on] |= gap <= close * edge
    return int(facing.sum())


def _outer_nodes(mesh) -> tuple[np.ndarray | None, bool]:
    """The nodes of the outer boundary of a cell whose shape is known (None for a mesh of
    another shape), and whether they are on the faces of its box: otherwise, those of the
    outer faces of whole cells."""
    if isinstance(mesh, TetMesh):
        if mesh.whole:
            return mesh.boundary_nodes(), False
        if mesh.periodic and not (mesh.metadata or {}).get("periods"):
            return mesh.boundary_nodes(), True
        return None, False
    meta = mesh.metadata or {}
    if meta.get("whole"):
        return boundary_nodes(mesh), False
    if mesh.periodic and not meta.get("periods"):
        on = np.zeros(mesh.n_nodes, dtype=bool)
        for axis in (0, 1):
            for side in (0, 1):
                on[mesh.side_nodes(axis, side)] = True
        return np.flatnonzero(on), True
    return None, False


def _loading_spec(loading, layout: Layout) -> dict:
    """The prescriptions of a loading by the names of its components."""
    from morphogen.homogenization.core import Loading

    if loading is None:
        return {}
    if isinstance(loading, str):
        spec = {}
        for item in loading.replace(";", " ").replace(",", " ").split():
            key, sep, value = item.partition("=")
            if not sep or not value:
                raise ValueError(f"loading: expected NAME=VALUE, got {item!r}")
            key = "dT" if key.lower() in ("dt", "temperature") else _canonical(key)
            spec[key] = float(value)
        return spec
    if isinstance(loading, Loading):
        n = len(loading.value)
        letters, duals, _ = _LETTERS.get(layout.physics, _TRANSPORT_LETTERS)
        if (n == 6 and layout.fields[0] != "displacement") or (
            n == 3 and layout.physics == "elastic"
        ):
            raise ValueError(f"a loading of {n} components for the {layout.physics} problem")
        suffix = _SUFFIX["displacement" if n == 6 else "potential"]
        k_letter = letters[0]
        d_letter = duals[0]
        if loading.kind == "mixed":
            controls = loading.controls
        else:
            controls = (loading.kind in ("strain", "gradient"),) * n
        spec = {(k_letter if c else d_letter) + s: v
                for s, v, c in zip(suffix, loading.value, controls, strict=True)}  # fmt: skip
        if loading.temperature:
            spec["dT"] = loading.temperature
        return spec
    if isinstance(loading, dict):
        return {("dT" if str(k).lower() in ("dt", "temperature") else _canonical(k)): float(v)
                for k, v in loading.items()}  # fmt: skip
    raise TypeError("loading: a text 'E11=0.01 S22=0', a mapping of names, or a Loading")


# -- the paths ---------------------------------------------------------------------------------


#: The Voigt components in the plane and across it
_PLANE_V = np.array([0, 1, 5])
_CROSS_V = np.array([2, 3, 4])


class _PathRun:
    """Newton's method on the bordered system of a periodic element along a path; the
    points integrated by the kernels of the solvers of paths
    (:func:`morphogen.homogenization.nonlinear.behaviour_table`: elasticity, von Mises and
    Hill plasticity, porous plasticity, crystal plasticity) and by the laws integrated
    outside them (MFront behaviours, learned laws, the laws of :mod:`morphogen.
    homogenization.laws` and the bricks of :mod:`morphogen.behaviours`)."""

    def __init__(self, element: PeriodicElement, path, tol: float, max_newton: int,
                 max_cuts: int):  # fmt: skip
        from morphogen.homogenization.nonlinear import behaviour_table, external_points

        self.el = element
        self.path = path
        self.tol = float(tol)
        self.max_newton = int(max_newton)
        self.max_cuts = int(max_cuts)
        lay = element.layout
        self.active = np.asarray(lay.active)
        chunks = element._chunks()
        self.weights = np.concatenate([w for _, _, w in chunks])  # (m, q)
        m, q = self.weights.shape
        self.q = q
        mesh = element.mesh
        table = material_table(mesh.phase, element.materials, "elastic", grains=mesh.cell,
                               orientations=mesh.orientations)  # fmt: skip
        beh = behaviour_table(mesh.phase, element.materials, table, finite=False)
        self.data = beh.data
        self.kind = np.ascontiguousarray(np.repeat(beh.kind, q))
        self.pmat = np.ascontiguousarray(np.repeat(beh.pmat, q))
        self.point_mat = np.ascontiguousarray(np.repeat(table.mat, q))
        self.symmetric = bool(beh.symmetric)
        self.external = external_points(beh.mfront, self.kind, self.pmat, self.point_mat,
                                        table.rotations, False,
                                        symmetric=self.symmetric)  # fmt: skip
        n_pts = m * q
        self.old = np.zeros((n_pts, beh.width))
        self.new = np.zeros((n_pts, beh.width))
        self.across = np.zeros((n_pts, 3))  # the strains across a plane of stress
        self.trial_across = None  # (those of the last iterate)
        self.solver = None
        self.columns = None  # (unknown components, their fluctuations) of the last solve
        self.pattern = _Pattern(element.mapped, len(element.heads), lay.nd)
        self.n_dof = len(element.heads) * lay.nd
        # the macroscopic components of the path and of the layout
        if lay.dim == 3 or lay.plane == "generalized":
            self.voigt = np.arange(6)
        else:
            self.voigt = _PLANE_V
            if np.any(np.asarray(path.values)[:, _CROSS_V] != 0):
                raise ValueError(
                    f"plane {lay.plane}: the components 33, 23, 31 of the path follow from "
                    "the hypothesis (give them zero, or leave them out)"
                )
        # the sizes below which a residual is round-off: the forces of the elements under a
        # unit stress, and a stress of a strain of 1e-8
        self.stiffness = float(np.abs(element.laws_full).max(initial=0.0)) or 1.0
        unit = 0.0
        for _, grads, weights in chunks:
            b = _operator(lay, grads)
            fe = np.einsum("mq,mqai->mi", weights, b, optimize=True)
            unit += float(np.sum(fe * fe))
        self.unit_forces = math.sqrt(unit)

    # -- the points -------------------------------------------------------------------

    def _strains(self, m, w):
        """The strains of the points (``(m q, 6)``, Voigt, engineering shears): the
        macroscopic part and that of the fluctuation (zero across the plane of a mesh of
        the plane but for generalized plane strain)."""
        lay = self.el.layout
        out = np.zeros((len(self.weights) * self.q, 6))
        start = 0
        for part, grads, _ in self.el._chunks():
            b = _operator(lay, grads)
            local = w[self.el._element_dofs(part)]
            z = m[None, None] + np.einsum("mqai,mi->mqa", b, local)
            n = z.shape[0] * z.shape[1]
            out[start : start + n][:, self.active] = z.reshape(n, -1)
            start += n
        return out

    def _points(self, strain, dtemp, dt, guess, ratio, stress, tangent) -> bool:
        """Integration of the behaviours of all the points over the step, into ``self.new``
        (``guess``, ``ratio``: the starting point of the kernels, see
        :func:`~morphogen.homogenization.nonlinear._update`); whether it succeeded."""
        from morphogen.homogenization.nonlinear import _update

        failed = _update(False, self.kind, self.point_mat, self.pmat, self.data, strain, dtemp,
                         dt, self.old, self.new, stress, tangent, guess, ratio,
                         self.symmetric)  # fmt: skip
        if self.external is not None:
            failed += self.external.integrate(strain, dtemp, dt, self.old, self.new, stress,
                                              tangent)  # fmt: skip
        return not failed and bool(np.all(np.isfinite(stress)) and np.all(np.isfinite(tangent)))

    def _integrate(self, strain, dtemp, dt, guess, ratio):
        """The stresses and tangents of all the points on the active components (condensed
        on them in plane stress, the strains across the plane found such that the
        stresses across it vanish at each point), and their full stresses; None where the
        integration fails. In plane stress the strains across the plane start from those
        of the last iterate (``guess`` 1) or of the last converged step."""
        n = strain.shape[0]
        stress = np.zeros((n, 6))
        tangent = np.zeros((n, 6, 6))
        if self.el.layout.plane != "stress":
            if not self._points(strain, dtemp, dt, guess, ratio, stress, tangent):
                return None
            a = self.active
            return stress[:, a], tangent[:, a][:, :, a], stress
        start = self.trial_across if guess == 1 and self.trial_across is not None else self.across
        across = start.copy()
        strain = strain.copy()
        floor = 1e-8 * self.stiffness
        for it in range(40):
            strain[:, _CROSS_V] = across
            if not self._points(strain, dtemp, dt, guess if it == 0 else 1,
                                ratio if it == 0 else 1.0, stress, tangent):  # fmt: skip
                return None
            r = stress[:, _CROSS_V]
            scale = np.maximum(np.abs(stress).max(axis=1), floor)
            bad = np.abs(r).max(axis=1) > 1e-10 * scale
            if not bad.any():
                break
            cc = tangent[bad][:, _CROSS_V][:, :, _CROSS_V]
            try:
                across[bad] -= np.linalg.solve(cc, r[bad][..., None])[..., 0]
            except np.linalg.LinAlgError:
                return None
        else:
            return None
        self.trial_across = across
        cc = tangent[:, _CROSS_V][:, :, _CROSS_V]
        ca = tangent[:, _CROSS_V][:, :, _PLANE_V]
        ac = tangent[:, _PLANE_V][:, :, _CROSS_V]
        try:
            condensed = tangent[:, _PLANE_V][:, :, _PLANE_V] - ac @ np.linalg.solve(cc, ca)
        except np.linalg.LinAlgError:
            return None
        return stress[:, _PLANE_V], condensed, stress

    def _forces(self, stress):
        """The internal forces at the unknowns, the integral of the stresses and the size
        of the forces of the elements before they sum."""
        lay = self.el.layout
        f = np.zeros(self.n_dof)
        total = np.zeros(lay.n_active)
        size = 0.0
        start = 0
        for part, grads, weights in self.el._chunks():
            m, q = weights.shape
            s = stress[start : start + m * q].reshape(m, q, -1)
            start += m * q
            b = _operator(lay, grads)
            fe = np.einsum("mq,mqai,mqa->mi", weights, b, s, optimize=True)
            np.add.at(f, self.el._element_dofs(part).ravel(), fe.ravel())
            total += np.einsum("mq,mqa->a", weights, s)
            size += float(np.sum(fe * fe))
        return f, total, math.sqrt(size)

    def _tangent(self, tangent):
        """``K_ww``, ``K_wE`` and ``K_EE`` of the tangents of the points."""
        lay = self.el.layout
        data = self.pattern.zeros()
        k_we = np.zeros((self.n_dof, lay.n_active))
        k_ee = np.zeros((lay.n_active, lay.n_active))
        start = 0
        for part, grads, weights in self.el._chunks():
            m, q = weights.shape
            c = tangent[start : start + m * q].reshape(m, q, lay.n_active, lay.n_active)
            start += m * q
            b = _operator(lay, grads)
            ke = np.einsum("mq,mqai,mqab,mqbj->mij", weights, b, c, b, optimize=True)
            self.pattern.add(data, part, ke)
            kw = np.einsum("mq,mqai,mqab->mib", weights, b, c, optimize=True)
            np.add.at(k_we, self.el._element_dofs(part).ravel(), kw.reshape(-1, lay.n_active))
            k_ee += np.einsum("mq,mqab->ab", weights, c)
        return self.pattern.matrix(data), k_we, k_ee

    # -- the steps ----------------------------------------------------------------------

    def _target(self, t):
        values, dtemp = self.path.at(t)
        controls = np.asarray(self.path.controls)[self.voigt]
        return controls, values[self.voigt], float(dtemp)

    def _evaluate(self, m, w, dtemp, dt, flux, u, guess, ratio):
        """The residuals of a trial state ``(m, w)``: those of the equilibrium of the
        fluctuations and of the prescribed macroscopic fluxes, their scales (the size of
        the forces of the elements before they sum, the integral of the size of the
        stresses), and the stresses and tangents of the points; None where the
        integration fails."""
        out = self._integrate(self._strains(m, w), dtemp, dt, guess, ratio)
        if out is None:
            return None
        stress, tangent, full = out
        f, total, size = self._forces(stress)
        el = self.el
        floor = 1e-8 * self.stiffness  # a stress of round-off
        r_w = f[el.free]
        r_u = total[u] - el.volume * flux
        fscale = max(size, floor * self.unit_forces)
        escale = float(np.sum(np.abs(self.weights.ravel()) * np.sqrt(np.einsum(
            "ij,ij->i", full, full))))  # fmt: skip
        escale = max(escale + el.volume * float(np.abs(flux).max(initial=0.0)),
                     floor * el.volume)  # fmt: skip
        return r_w, r_u, fscale, escale, (stress, tangent, full)

    def _correction(self, res, u, first: bool = True):
        """Newton's correction of the fluctuation and of the unknown macroscopic
        components (the macroscopic block condensed: ``K_EE - K_Ew K_ww^-1 K_wE``). A
        multigrid preconditioner is kept while it serves, as in the nonlinear solver: its
        sweeps take the values of each tangent, and it is built again at the start of a
        step once it is worn (a factorization is made for each tangent). Solved by it, the
        iterations are inexact Newton ones, as in the nonlinear solver: the correction to
        the relative residual of the forcing term (an error below the residual that it
        leaves), the fluctuations of the unknown components to ``_MACRO_TOL`` from those
        of the last iteration (the residuals decide the convergence)."""
        from morphogen.homogenization.nonlinear import _MACRO_TOL, _MAX_FORCING

        el = self.el
        r_w, r_u, fscale, _, (_, tangent, _) = res
        k_ww, k_we, k_ee = self._tangent(tangent)
        k = el._reduced(k_ww)
        if self.solver is None or (first and self.solver.worn()):
            self.solver = el._linear_solver(k, symmetric=self.symmetric)
        else:
            self.solver = self.solver.updated(k, self.symmetric)
        side = k_we[el.free][:, u]
        if self.solver.method == "direct":
            rhs = np.column_stack([r_w, side]) if u.any() else r_w[:, None]
            x, _ = el._solve_columns(self.solver, rhs)
            y, xu = x[:, 0], x[:, 1:]
        else:
            ratio = float(np.linalg.norm(r_w)) / max(fscale, 1e-300)
            eta = min(_MAX_FORCING, max(el.tol, ratio, 0.1 * self.tol / max(ratio, 1e-300)))
            y, _ = self.solver.solve(r_w, tol=eta)
            kept = self.columns
            if kept is not None and not np.array_equal(kept[0], u):
                kept = None
            xu = np.zeros((len(r_w), side.shape[1]))
            for j in range(side.shape[1]):
                start = None if kept is None else kept[1][:, j]
                xu[:, j], _ = self.solver.solve(side[:, j], start, tol=max(el.tol, _MACRO_TOL))
            self.columns = (u.copy(), xu)
        if not u.any():
            return -y, np.zeros(0)
        # (the integral of the stress increments of the fluctuations, K_Ew, is K_wE^T for
        # symmetric tangents)
        schur = k_ee[np.ix_(u, u)] - side.T @ xu
        try:
            dm = np.linalg.solve(schur, -r_u + side.T @ y)
        except np.linalg.LinAlgError:
            return None, None
        return -y - xu @ dm, dm

    def _newton(self, m, w, values, controls, dtemp, dt, guess, ratio):
        """Newton's iterations of a step from the predicted ``(m, w)``, with a line search
        on the merit of the residuals: the converged unknowns, the evaluation of the
        converged state and the iterations, or None."""
        from morphogen.homogenization.nonlinear import _fe_merit, _line_search

        el = self.el
        u = ~controls
        flux = values[u]
        free = el.free
        n_free = len(free)
        moving = np.concatenate([np.arange(n_free), n_free + np.flatnonzero(u)])
        res = self._evaluate(m, w, dtemp, dt, flux, u, guess, ratio)

        def merit(out):
            return _fe_merit(out[:4])

        def trial(x):
            m_t = x[n_free:]
            w_t = w.copy()
            w_t[free] = x[:n_free]
            return self._evaluate(m_t, w_t, dtemp, dt, flux, u, 1, 1.0)

        for its in range(self.max_newton + 1):
            if res is None:
                return None
            r_w, r_u, fscale, escale, _ = res
            if (np.linalg.norm(r_w) <= self.tol * fscale
                    and np.all(np.abs(r_u) <= self.tol * escale)):  # fmt: skip
                return m, w, res, its
            if its == self.max_newton:
                return None
            dw, dm = self._correction(res, u, first=its == 0)
            if dw is None or not (np.all(np.isfinite(dw)) and np.all(np.isfinite(dm))):
                return None
            dx = np.zeros(n_free + len(m))
            dx[:n_free] = dw
            dx[n_free:][u] = dm
            x0 = np.concatenate([w[free], m])
            x, res = _line_search(trial, x0, moving, dx[moving], merit(res), merit)
            if res is None:
                return None
            m = x[n_free:].copy()
            w = w.copy()
            w[free] = x[:n_free]
        return None

    def run(self, name: str, fields):
        from morphogen.homogenization.behaviours import STATE_P
        from morphogen.homogenization.nonlinear import _predicted, _second_order, _Steps
        from morphogen.homogenization.paths import PathResult

        el, path = self.el, self.path
        lay = el.layout
        m = np.zeros(lay.n_active)
        w = np.zeros(self.n_dof)
        times = [path.times[0]]
        strains = [np.zeros(6)]
        stresses = [np.zeros(6)]
        temps = [0.0]
        plastic = [0.0]
        phases = {p: {"stress": [np.zeros(6)], "strain": [np.zeros(6)], "plastic": [0.0]}
                  for p in el.phases}  # fmt: skip
        iterations = []
        recorded: dict = {}
        record_all = fields is True
        field_times = () if fields in (None, False, True) else tuple(float(t) for t in fields)
        point_phase = np.repeat(el.stat, self.q)
        wts = self.weights.ravel()
        free = el.free
        steps = _Steps(path, self.max_cuts)
        history = None  # (segment, dt, dw, dm) of the last converged step
        earlier = None  # of the step before it
        second = False  # whether the next step is predicted at the second order
        t0 = time.perf_counter()
        while not steps.done:
            t_new = steps.next()
            dt = t_new - steps.t
            controls, values, dtemp = self._target(t_new)
            u = ~controls
            seg = steps.segment(t_new)
            m_try = m.copy()
            m_try[controls] = values[controls]
            w_try = w.copy()
            same = history is not None and history[0] == seg
            if same:  # the unknowns extrapolated along the segment
                dw, dm = _predicted(dt, history, earlier if second else None)
                w_try[free] += dw
                m_try[u] += dm
            guess, ratio = (2, dt / history[1]) if same else (0, 1.0)
            out = self._newton(m_try, w_try, values, controls, dtemp, dt, guess, ratio)
            if out is None:
                log.info("periodic element: the step to t = %.6g is divided", t_new)
                steps.reject()
                history, earlier, second = None, None, False
                self.trial_across = None
                continue
            m_new, w_new, res, its = out
            step = (seg, dt, w_new[free] - w[free], m_new[u] - m[u])
            second = _second_order(step, history, earlier)
            history, earlier = step, history
            m, w = m_new, w_new
            self.old, self.new = self.new, self.old
            full = res[4][2]
            strain = self._strains(m, w)
            if lay.plane == "stress":
                self.across = self.trial_across
                strain[:, _CROSS_V] = self.across
            self.trial_across = None
            steps.accept(t_new)
            t = t_new
            iterations.append(its)
            # the means of the cell and of its phases
            mean_e = np.zeros(6)
            mean_e[self.voigt] = m
            if lay.plane == "stress":  # (over the material)
                mean_e[_CROSS_V] = wts @ strain[:, _CROSS_V] / wts.sum()
            p_points = self.old[:, STATE_P]
            times.append(t)
            strains.append(mean_e)
            stresses.append(wts @ full / el.volume)
            temps.append(dtemp)
            plastic.append(float(wts @ p_points / wts.sum()))
            for k, p in enumerate(el.phases):
                sel = point_phase == k
                vol = wts[sel].sum()
                phases[p]["stress"].append(wts[sel] @ full[sel] / vol)
                phases[p]["strain"].append(wts[sel] @ strain[sel] / vol)
                phases[p]["plastic"].append(float(wts[sel] @ p_points[sel] / vol))
            if record_all or any(abs(t - ft) <= 1e-9 * max(1.0, abs(ft)) for ft in field_times):
                m_el, q = self.weights.shape
                wq = self.weights[..., None]
                recorded[float(t)] = {
                    "stress": (full.reshape(m_el, q, 6) * wq).sum(1) / wq.sum(1),
                    "strain": (strain.reshape(m_el, q, 6) * wq).sum(1) / wq.sum(1),
                    "plastic": (p_points.reshape(m_el, q) * self.weights).sum(1)
                    / self.weights.sum(1),
                }
        info = {
            "solver": "periodic element",
            "plane": lay.plane,
            "steps": len(iterations),
            "cuts": steps.cuts,
            "newton": int(sum(iterations)),
            "seconds": round(time.perf_counter() - t0, 3),
            "volume": el.volume,
        }
        return PathResult(
            name=name, bc="periodic", path=path, times=np.asarray(times),
            strain=np.asarray(strains), stress=np.asarray(stresses),
            temperature=np.asarray(temps), plastic=np.asarray(plastic),
            phases={int(p): {k: np.asarray(v) for k, v in d.items()} for p, d in phases.items()},
            iterations=np.asarray(iterations, dtype=int), info=info, fields=recorded,
            support=el.mesh,
        )  # fmt: skip


def periodic_element(mesh, materials: dict[int, Material], physics: str = "elastic",
                     **options) -> PeriodicElement:  # fmt: skip
    """The :class:`PeriodicElement` of a mesh (see the class for the options)."""
    return PeriodicElement(mesh, materials, physics, **options)
