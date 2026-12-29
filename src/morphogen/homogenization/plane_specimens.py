"""Finite specimens of plane structures between two grips, and the Poisson's ratio between marks.

A sheet of cells in a testing machine is a few cells between two grips, not a periodic medium: its
free sides are whole walls, its ends are held, and a camera reads its Poisson's ratio between a few
marks. This module pulls such a specimen in plane stress and reads the ratio where the camera does,
beside the ratio of the periodic structure.

**The specimen** (:class:`PlaneSpecimen`). A triangular mesh of the plane (:class:`~morphogen.mesh.
triangles.TriMesh`: the section of a piece of a lattice, :func:`~morphogen.models.ribs.rib_piece`,
or of any structure whose box ends at the grips), a stiffness in the plane for each element (three
components: 11, 22, 12, engineering shear), and the direction ``pull``. The nodes of the two sides
of the box across ``pull`` are the grips: one stays, the other moves by the elongation, ``clamped``
(no motion along the grips) or ``sliding``. The displacements are small, or large (``large=True``):

    E = (H + H^T + H^T H) / 2,   S = C : E,   int S : dE dA = 0,   H = grad u,

the total Lagrangian form with the law of Saint Venant and Kirchhoff, solved by Newton's method
along the elongations. It follows the turning of the walls exactly and keeps the material linear:
right for cells of thin or flexible walls as long as the strain in the walls stays small, which
:meth:`SpecimenResponse.largest_strain` tells.

**The ratio between marks** (:meth:`SpecimenResponse.poisson`). For the lengths between two marks
across the specimen and two along it,

    nu = - (relative change of the length across) / (relative change of the length along).

The value depends on the marks. In a bow-tie cell, with marks at the corners and at the apexes, the
length along is the distance between the two apexes: it takes most of the elongation of the lattice
on a part of its height. The homogenized ratio relates the periods of the lattice, which are longer.
It is larger by the ratio of the two lengths times the share of the elongation that the apexes take,
and neither is an error.

**The periodic cell** (:class:`PlaneCell`). The same elements under periodic conditions: ``u = E x +
w``, ``w`` periodic. It gives the homogenized moduli of plane stress and the ratio between the same
marks in the infinite lattice, the limit of the inner cells of a large specimen.

**The stiffness in the plane** (:func:`plane_stiffness`): the 6 x 6 tensor of a material condensed
to plane stress, ``C_ab - C_ao C_oo^-1 C_ob`` (``o`` the components 33, 23, 31, free of stress), or
cut to plane strain. Walls lined with fibres give one tensor for each point of the elements
(:mod:`morphogen.printing.lined_walls`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from morphogen.homogenization.materials import Material, material_table
from morphogen.homogenization.plane import GAUSS, _gradients
from morphogen.homogenization.solvers import LinearSolver
from morphogen.mesh.triangles import TriMesh

log = logging.getLogger("morphogen")

#: The Voigt components of the plane (11, 22, 12), and the others (33, 23, 31)
_IN, _OUT = np.array([0, 1, 5]), np.array([2, 3, 4])
#: The conditions of the grips
GRIPS = ("clamped", "sliding")
#: Newton's method: the residual over the largest force of the grips, the iterations of a step and
#: the halvings of a step that does not converge
TOLERANCE, ITERATIONS, HALVINGS = 1e-8, 20, 8


def plane_stiffness(stiffness, plane: str = "stress") -> np.ndarray:
    """The stiffness in the plane (11, 22, 12, engineering shear; ``(..., 3, 3)``) of tensors of
    space in the Voigt order 11, 22, 33, 23, 31, 12 (``(..., 6, 6)``), or of a
    :class:`~morphogen.homogenization.materials.Material`: free of stress across the plane
    (``plane="stress"``), or of strain (``"strain"``)."""
    if isinstance(stiffness, Material):
        stiffness = stiffness.matrix("elastic")
    c = np.asarray(stiffness, dtype=float)
    if c.shape[-2:] != (6, 6):
        raise ValueError("plane_stiffness: a 6 x 6 stiffness, or a Material")
    if plane not in ("stress", "strain"):
        raise ValueError("plane: 'stress' or 'strain'")
    inner = c[..., _IN[:, None], _IN]
    if plane == "strain":
        return inner.copy()
    side = c[..., _OUT[:, None], _IN]
    return inner - np.swapaxes(side, -1, -2) @ np.linalg.solve(c[..., _OUT[:, None], _OUT], side)


def element_stiffness(mesh: TriMesh, materials, plane: str = "stress") -> np.ndarray:
    """The stiffness in the plane of each element of a mesh (``(m, 3, 3)``): ``materials`` one
    :class:`~morphogen.homogenization.materials.Material`, or one for each phase (crystals
    turned by the orientations of the grains)."""
    if isinstance(materials, Material):
        materials = {int(p): materials for p in np.unique(mesh.phase)}
    missing = [int(p) for p in np.unique(mesh.phase) if p not in materials]
    if missing:
        raise ValueError(f"no material for phase(s) {missing}")
    table = material_table(mesh.phase, materials, "elastic", grains=mesh.cell,
                           orientations=mesh.orientations)  # fmt: skip
    if np.any(table.mat < 0):
        raise ValueError("element_stiffness: mesh the solid alone (phases='solid')")
    return plane_stiffness(table.matrices, plane)[table.mat]


def _shapes(lam: np.ndarray, order: int) -> np.ndarray:
    """The shape functions at barycentric coordinates ``(p, 3)``."""
    if order == 1:
        return lam
    pairs = ((0, 1), (1, 2), (2, 0))
    return np.column_stack([lam * (2.0 * lam - 1.0),
                            *(4.0 * lam[:, a] * lam[:, b] for a, b in pairs)])  # fmt: skip


def integration_points(mesh: TriMesh) -> tuple[np.ndarray, np.ndarray]:
    """The integration points of the elements of a mesh, ``(m, q, 2)``, and their shares of its
    area, ``(m, q)``: the points where a stiffness may vary within the elements."""
    shapes = _shapes(GAUSS[mesh.order][0], mesh.order)
    return np.einsum("qn,mni->mqi", shapes, mesh.nodes[mesh.elements]), _gradients(mesh)[1]


class _Body:
    """The elements of a plane body and their stiffness (one for each element or for each of
    their integration points)."""

    def __init__(self, mesh: TriMesh, stiffness, *, plane: str = "stress",
                 thickness: float | None = None) -> None:  # fmt: skip
        if not isinstance(mesh, TriMesh):
            raise TypeError("a mesh of the plane (morphogen.mesh.triangles.TriMesh)")
        if not mesh.n_elements:
            raise ValueError("an empty mesh")
        used = np.unique(mesh.elements)
        if len(used) != mesh.n_nodes:
            raise ValueError("nodes out of the elements: keep the solid with TriMesh.subset")
        self.mesh = mesh
        self.thickness = float(mesh.thickness if thickness is None else thickness)
        if not self.thickness > 0.0:
            raise ValueError("thickness: positive")
        self.grads, self.weights = _gradients(mesh)
        points = self.weights.shape
        if isinstance(stiffness, (Material, Mapping)):
            stiffness = element_stiffness(mesh, stiffness, plane)
        c = np.asarray(stiffness, dtype=float)
        if c.shape == (3, 3):
            c = np.broadcast_to(c, (points[0], 3, 3))
        if c.shape == (points[0], 3, 3):
            c = np.broadcast_to(c[:, None], (*points, 3, 3))
        if c.shape != (*points, 3, 3):
            raise ValueError("stiffness: a material, one for each phase, or 3 x 3 matrices of the "
                             "elements or of their integration points")  # fmt: skip
        self.stiffness = c
        e = mesh.elements
        self.dofs = (e[:, :, None] * 2 + np.arange(2)).reshape(len(e), -1)
        self.size = 2 * mesh.n_nodes
        n = self.dofs.shape[1]
        rows, cols = np.repeat(self.dofs, n, axis=1), np.tile(self.dofs, (1, n))
        key = rows.ravel() * self.size + cols.ravel()
        self._keys, self._place = np.unique(key, return_inverse=True)
        self._tree = None

    @property
    def area(self) -> float:
        """The area of the solid."""
        return float(self.weights.sum())

    # -- the system ----------------------------------------------------------------------

    def _operator(self, h: np.ndarray | None) -> np.ndarray:
        """The strains (engineering shear) of the nodal displacements, ``(m, q, 3, 2 n)``, about
        the displacement gradient ``h`` (None: small displacements)."""
        g = self.grads
        m, q, n, _ = g.shape
        b = np.zeros((m, q, 3, n, 2))
        f = np.eye(2) if h is None else h + np.eye(2)
        f = np.broadcast_to(f, (m, q, 2, 2))
        for i in range(2):
            b[:, :, 0, :, i] = f[..., i, 0, None] * g[..., 0]
            b[:, :, 1, :, i] = f[..., i, 1, None] * g[..., 1]
            b[:, :, 2, :, i] = f[..., i, 0, None] * g[..., 1] + f[..., i, 1, None] * g[..., 0]
        return b.reshape(m, q, 3, 2 * n)

    def _gradient(self, u: np.ndarray) -> np.ndarray:
        """The displacement gradient ``H_ij = du_i / dx_j`` at the points, ``(m, q, 2, 2)``."""
        return np.einsum("mni,mqnj->mqij", u[self.mesh.elements], self.grads)

    def strain(self, u, large: bool = False) -> np.ndarray:
        """The strains (11, 22, 12, engineering shear) at the points of the elements, ``(m, q,
        3)``: small, or of Green and Lagrange."""
        h = self._gradient(np.asarray(u, dtype=float).reshape(-1, 2))
        e = h + np.swapaxes(h, -1, -2)
        if large:
            e = e + np.swapaxes(h, -1, -2) @ h
        return np.stack([0.5 * e[..., 0, 0], 0.5 * e[..., 1, 1], e[..., 0, 1]], axis=-1)

    def _system(self, u: np.ndarray | None):
        """The tangent matrix and the internal forces, per unit thickness (``u`` None: the
        matrix of small displacements)."""
        h = None if u is None else self._gradient(u)
        b = self._operator(h)
        k = np.einsum("mq,mqai,mqab,mqbj->mij", self.weights, b, self.stiffness, b, optimize=True)
        r = None
        if u is not None:
            s = np.einsum("mqab,mqb->mqa", self.stiffness, self.strain(u, large=True))
            r = np.bincount(self.dofs.ravel(), np.einsum("mq,mqai,mqa->mi", self.weights, b, s,
                                                         optimize=True).ravel(),
                            self.size)  # fmt: skip
            full = s[..., [0, 2, 2, 1]].reshape(*s.shape[:2], 2, 2)
            geo = np.einsum("mq,mqni,mqij,mqkj->mnk", self.weights, self.grads, full, self.grads,
                            optimize=True)  # fmt: skip
            k[:, 0::2, 0::2] += geo
            k[:, 1::2, 1::2] += geo
        data = np.bincount(self._place.ravel(), k.ravel(), len(self._keys))
        rows, cols = np.divmod(self._keys, self.size)
        return sp.csr_matrix((data, (rows, cols)), shape=(self.size, self.size)), r

    # -- points --------------------------------------------------------------------------

    def interpolate(self, field, points) -> np.ndarray:
        """A field of the nodes (``(..., n, c)``) at ``points`` (``(p, 2)``) of the solid."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        corners = self.mesh.nodes[self.mesh.elements[:, :3]]
        if self._tree is None:
            self._tree = cKDTree(corners.mean(axis=1))
        near = self._tree.query(points, k=min(24, len(corners)))[1].reshape(len(points), -1)
        base = corners[near]  # (p, k, 3, 2)
        edges = np.stack([base[:, :, 1] - base[:, :, 0], base[:, :, 2] - base[:, :, 0]], axis=-1)
        lam = np.linalg.solve(edges, (points[:, None] - base[:, :, 0])[..., None])[..., 0]
        lam = np.concatenate([1.0 - lam.sum(axis=2, keepdims=True), lam], axis=2)
        depth = lam.min(axis=2)
        best = depth.argmax(axis=1)
        row = np.arange(len(points))
        # (a curved edge leaves its straight triangle by a small part of it)
        out = depth[row, best] < -0.1
        if out.any():
            x, y = points[np.flatnonzero(out)[0]]
            raise ValueError(f"the point ({x:g}, {y:g}) is out of the solid")
        shapes = _shapes(lam[row, best], self.mesh.order)
        nodes = self.mesh.elements[near[row, best]]
        return np.einsum("pn,...pnc->...pc", shapes, np.asarray(field)[..., nodes, :])


def _pairs(marks) -> np.ndarray:
    marks = np.asarray(marks, dtype=float)
    if marks.shape[-2:] != (2, 2) or marks.ndim not in (2, 3):
        raise ValueError("marks: two points, or a list of pairs of points")
    return marks.reshape(-1, 2, 2)


class PlaneSpecimen(_Body):
    """A plane structure held by two grips and pulled apart (see the module).

    ``mesh``: the mesh of its solid, whose box ends at the grips along ``pull`` (0 or 1).
    ``stiffness``: a :class:`~morphogen.homogenization.materials.Material`, one for each phase, or
    the 3 x 3 matrices of the elements or of their integration points (``plane``: ``"stress"`` or
    ``"strain"``, for materials). ``thickness``: that of the sheet (default: that of the mesh).
    """

    def __init__(self, mesh: TriMesh, stiffness, *, pull: int = 1, plane: str = "stress",
                 thickness: float | None = None) -> None:  # fmt: skip
        super().__init__(mesh, stiffness, plane=plane, thickness=thickness)
        if pull not in (0, 1):
            raise ValueError("pull: 0 or 1")
        self.pull = int(pull)
        self.grips = (mesh.side_nodes(pull, 0), mesh.side_nodes(pull, 1))
        if min(len(g) for g in self.grips) < 2:
            raise ValueError("the solid does not reach the two grips (the sides of the box of the "
                             "mesh along the pull)")  # fmt: skip
        part = _components(mesh)
        if len(part):
            held = np.isin(part, part[self.grips[0]]) & np.isin(part, part[self.grips[1]])
            if not held.all():
                raise ValueError("a part of the solid does not join the two grips")

    @property
    def length(self) -> float:
        """The distance between the grips."""
        return float(self.mesh.size[self.pull])

    def elongate(self, elongations, *, large: bool = False,
                 grips: str = "clamped") -> SpecimenResponse:  # fmt: skip
        """The response to the ``elongations`` (the displacements of a grip from the other, one or
        several, in the unit of the mesh), with small or ``large`` displacements, the grips
        ``"clamped"`` or ``"sliding"`` along themselves."""
        if grips not in GRIPS:
            raise ValueError(f"grips: one of {GRIPS}")
        goal = np.atleast_1d(np.asarray(elongations, dtype=float))
        if goal.ndim != 1 or not np.all(np.isfinite(goal)) or not np.all(goal != 0.0):
            raise ValueError("elongations: numbers other than 0")
        bottom, top = self.grips
        moved = 2 * top + self.pull
        held = [2 * bottom + self.pull, moved]
        across = 1 - self.pull
        if grips == "clamped":
            held += [2 * bottom + across, 2 * top + across]
        else:  # one node holds the translation
            held.append(np.array([2 * bottom[0] + across]))
        held = np.unique(np.concatenate(held))
        free = np.setdiff1d(np.arange(self.size), held)
        unit = np.zeros(self.size)
        unit[moved] = 1.0
        if not large:
            k, _ = self._system(None)
            rhs = -(k[free] @ unit)
            u = unit.copy()
            u[free] = LinearSolver(k[free][:, free], method="direct").solve(rhs)[0]
            force = float((k[moved] @ u).sum())
            shape = u.reshape(-1, 2)
            return SpecimenResponse(self, goal, goal * force * self.thickness,
                                    goal[:, None, None] * shape, False)  # fmt: skip
        fields, forces = [], []
        u, at = np.zeros(self.size), 0.0
        for target in goal:
            step = target - at
            least = abs(step) / 2.0**HALVINGS
            while abs(target - at) > 1e-12 * abs(target):
                step = np.sign(step) * min(abs(step), abs(target - at))
                found = self._newton(u, step * unit, free, moved)
                if found is None:
                    step *= 0.5
                    if abs(step) < least:
                        raise RuntimeError(f"no equilibrium found beyond an elongation of {at:.4g}")
                    continue
                u, force = found
                at += step
                step *= 2.0  # (the steps that were halved grow again)
            fields.append(u.reshape(-1, 2).copy())
            forces.append(force * self.thickness)
        return SpecimenResponse(self, goal, np.array(forces), np.array(fields), True)

    def _newton(self, start, push, free, moved):
        """The equilibrium after the displacements ``push`` of the grips, and the force; None
        without convergence."""
        u = start.copy()
        for iteration in range(ITERATIONS):
            k, r = self._system(u.reshape(-1, 2))
            scale = max(float(np.abs(r).max()), 1e-300)
            if iteration and float(np.abs(r[free]).max()) <= TOLERANCE * scale:
                return u, float(r[moved].sum())
            du = push.copy() if iteration == 0 else np.zeros(self.size)
            rhs = -(r + k @ du)[free]
            du[free] = LinearSolver(k[free][:, free], method="direct").solve(rhs)[0]
            if not np.all(np.isfinite(du)) or np.abs(du).max() > 10.0 * float(self.mesh.size.max()):
                return None
            u += du
        return None


def _components(mesh: TriMesh) -> np.ndarray:
    """The part of the solid of each node."""
    c = mesh.elements
    rows = np.repeat(c[:, 0], c.shape[1] - 1)
    cols = c[:, 1:].ravel()
    n = mesh.n_nodes
    graph = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return sp.csgraph.connected_components(graph, directed=False)[1]


@dataclass(frozen=True)
class SpecimenResponse:
    """The equilibria of a :class:`PlaneSpecimen`: its ``elongations``, the ``forces`` of the
    grips, the ``displacements`` of its nodes (``(k, n, 2)``), and whether they are ``large``."""

    specimen: PlaneSpecimen
    elongations: np.ndarray
    forces: np.ndarray
    displacements: np.ndarray
    large: bool

    @property
    def stiffness(self) -> np.ndarray:
        """The force over the elongation of each equilibrium."""
        return self.forces / self.elongations

    def displacement(self, points) -> np.ndarray:
        """The displacements of ``points`` of the solid at each equilibrium, ``(k, p, 2)``."""
        return self.specimen.interpolate(self.displacements, points)

    def extension(self, marks) -> np.ndarray:
        """The relative change of the length between two marks (``((x1, y1), (x2, y2))``) at each
        equilibrium; for several pairs, that of the sum of their lengths."""
        pairs = _pairs(marks)
        u = self.displacement(pairs.reshape(-1, 2)).reshape(-1, len(pairs), 2, 2)
        line = pairs[:, 1] - pairs[:, 0]
        length = np.linalg.norm(line, axis=1)
        moved = u[:, :, 1] - u[:, :, 0]
        if self.large:
            change = np.linalg.norm(line + moved, axis=2) - length
        else:
            change = np.einsum("kpi,pi->kp", moved, line / length[:, None])
        return change.sum(axis=1) / length.sum()

    def poisson(self, across, along) -> np.ndarray:
        """The Poisson's ratio between marks at each equilibrium: ``-extension(across) /
        extension(along)``."""
        return -self.extension(across) / self.extension(along)

    def strain(self, index: int = -1) -> np.ndarray:
        """The strains at the integration points of the elements at an equilibrium, ``(m, q, 3)``
        (11, 22, 12, engineering shear; of Green and Lagrange for large displacements)."""
        return self.specimen.strain(self.displacements[index], self.large)

    def stress(self, index: int = -1) -> np.ndarray:
        """The stresses there (the second tensor of Piola and Kirchhoff for large
        displacements)."""
        return np.einsum("mqab,mqb->mqa", self.specimen.stiffness, self.strain(index))

    def largest_strain(self, part: float = 0.99) -> np.ndarray:
        """The principal strain, in absolute value, that a ``part`` of the area of the solid does
        not exceed, at each equilibrium."""
        weights = self.specimen.weights.ravel()
        out = []
        for k in range(len(self.displacements)):
            e = self.strain(k)
            mean = 0.5 * (e[..., 0] + e[..., 1])
            radius = np.hypot(0.5 * (e[..., 0] - e[..., 1]), 0.5 * e[..., 2])
            top = (np.abs(mean) + radius).ravel()
            order = np.argsort(top)
            below = np.cumsum(weights[order]) / weights.sum()
            out.append(top[order][min(np.searchsorted(below, part), len(order) - 1)])
        return np.array(out)


class PlaneCell(_Body):
    """The periodic cell of a plane structure, its homogenized stiffness ``stiffness_tensor`` (3 x
    3: 11, 22, 12, engineering shear, over the whole cell) and the ratio between marks in the
    infinite structure. The arguments are those of :class:`PlaneSpecimen`."""

    def __init__(self, mesh: TriMesh, stiffness, *, plane: str = "stress",
                 thickness: float | None = None) -> None:  # fmt: skip
        super().__init__(mesh, stiffness, plane=plane, thickness=thickness)
        master = np.arange(mesh.n_nodes)
        for axis in (0, 1):
            pairs = mesh.periodic_pairs(axis)
            sides = {len(mesh.side_nodes(axis, s)) for s in (0, 1)}
            if sides != {len(pairs)}:
                raise ValueError("a periodic cell needs a mesh whose opposite sides match")
            master[pairs[:, 1]] = pairs[:, 0]
        for _ in range(4):
            master = master[master]
        heads, index = np.unique(master, return_inverse=True)
        n = mesh.n_nodes
        ties = sp.csr_matrix((np.ones(n), (np.arange(n), index)), shape=(n, len(heads)))
        ties = sp.kron(ties, sp.identity(2), format="csr")
        graph = ties.T @ self._joined() @ ties
        if sp.csgraph.connected_components(graph, directed=False)[0] > 1:
            raise ValueError("a periodic cell in one piece")
        ties = ties[:, 2:]  # the translations: zero at one node
        k, _ = self._system(None)
        b = self._operator(None)
        load = np.einsum("mq,mqai,mqab->mib", self.weights, b, self.stiffness, optimize=True)
        rhs = np.stack([np.bincount(self.dofs.ravel(), load[..., j].ravel(), self.size)
                        for j in range(3)], axis=1)  # fmt: skip
        solver = LinearSolver((ties.T @ k @ ties).tocsr(), method="direct")
        w = np.stack([ties @ solver.solve(-(ties.T @ rhs[:, j]))[0] for j in range(3)], axis=1)
        mean = np.einsum("mq,mqab->ab", self.weights, self.stiffness)
        c = (mean + rhs.T @ w) / mesh.box_area()
        self.stiffness_tensor = 0.5 * (c + c.T)
        self._fluctuations = w.reshape(-1, 2, 3)

    def _joined(self) -> sp.csr_matrix:
        ones = np.ones(len(self._keys))
        rows, cols = np.divmod(self._keys, self.size)
        joined = sp.csr_matrix((ones, (rows, cols)), shape=(self.size, self.size))
        return joined

    @property
    def fraction(self) -> float:
        """The solid fraction of the cell."""
        return self.area / self.mesh.box_area()

    def moduli(self) -> dict[str, float]:
        """The moduli of the homogenized sheet: ``E1``, ``E2``, ``nu12`` (the contraction along 2
        under a stress along 1), ``nu21`` and ``G12``."""
        s = np.linalg.inv(self.stiffness_tensor)
        out = {"E1": 1.0 / s[0, 0], "E2": 1.0 / s[1, 1], "nu12": -s[1, 0] / s[0, 0],
               "nu21": -s[0, 1] / s[1, 1], "G12": 1.0 / s[2, 2]}  # fmt: skip
        return {name: float(value) for name, value in out.items()}

    def displacement(self, points, strain) -> np.ndarray:
        """The displacements of ``points`` of the infinite structure (``(p, 2)``) under a mean
        ``strain`` (11, 22, 12, engineering shear)."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        e = np.asarray(strain, dtype=float).reshape(3)
        lower, size = self.mesh.lower, self.mesh.size
        home = lower + np.mod(points - lower, size)
        w = self.interpolate(self._fluctuations @ e, home)
        tensor = np.array([[e[0], 0.5 * e[2]], [0.5 * e[2], e[1]]])
        return points @ tensor + w

    def poisson(self, across, along, *, pull: int = 1) -> float:
        """The Poisson's ratio between marks of the infinite structure under a stress along
        ``pull`` (see :meth:`SpecimenResponse.poisson`)."""
        if pull not in (0, 1):
            raise ValueError("pull: 0 or 1")
        strain = np.linalg.inv(self.stiffness_tensor)[:, pull]
        change = []
        for marks in (across, along):
            pairs = _pairs(marks)
            u = self.displacement(pairs.reshape(-1, 2), strain).reshape(-1, 2, 2)
            line = pairs[:, 1] - pairs[:, 0]
            length = np.linalg.norm(line, axis=1)
            moved = np.einsum("pi,pi->p", u[:, 1] - u[:, 0], line / length[:, None])
            change.append(moved.sum() / length.sum())
        return float(-change[0] / change[1])


__all__ = ["GRIPS", "PlaneCell", "PlaneSpecimen", "SpecimenResponse", "element_stiffness",
           "integration_points", "plane_stiffness"]  # fmt: skip
