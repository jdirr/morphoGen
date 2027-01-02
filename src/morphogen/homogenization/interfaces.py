"""Imperfect interfaces in linear homogenization: phases tied by springs, that slide, or that
a contact resistance keeps apart (theory notes, §473).

The phases of a composite are bonded in homogenization: the displacement and the temperature
go through their interfaces without a jump. :class:`Interface` lets them jump, in proportion
to what goes through:

* the traction ``t = k_n [u_n] n + k_t [u_t]``, of a ``normal`` and a ``tangential`` stiffness
  per area (a stress per length: MPa/mm): a soft layer much thinner than the phases, of
  moduli ``E`` and ``G`` and thickness ``e``, is about ``k_n = E (1 - nu) / ((1 + nu) (1 - 2
  nu) e)`` and ``k_t = G / e``; ``tangential=0``, phases that slide on each other without
  friction;
* the flux ``q_n = [T] / R`` of a ``resistance`` (of Kapitza, or of the contact: a length over a
  conductivity), and likewise the electrical contact resistance or any transport.

The jumps are those of a mesh whose nodes are double along the interfaces
(:func:`~morphogen.fracture.periodic.open_cell`), which cross the faces of a periodic cell::

    mesh = conforming_mesh(micro, size=0.1)
    weak = Interface(normal=2000.0, tangential=200.0)     # MPa/mm, a cell in mm
    homogenize(mesh, materials, properties=["stiffness"], interfaces=weak)
    homogenize(mesh, materials, properties=["conductivity"],
               interfaces={"0-1": {"resistance": 1e-3}})  # by pairs of phases

The stiffness of the composite goes from that of the phases alone, without stiffness at their
interfaces, to that of the bonded composite (:mod:`morphogen.homogenization.interaction`).
Springs work in both directions: phases pressed on each other by a soft interface overlap a
little, and no interface opens under tension alone. Interfaces that break, close and rub along a
loading path are those of :class:`~morphogen.fracture.periodic.CohesiveCell`."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from morphogen.homogenization.core import Loading, Solution
from morphogen.homogenization.elements import voigt_to_tensor
from morphogen.homogenization.fe import FEElasticProblem, FEThermalProblem
from morphogen.homogenization.materials import Material
from morphogen.mesh.tetra import TetMesh

log = logging.getLogger("morphogen")

__all__ = [
    "INTERFACE_KEYS",
    "Interface",
    "InterfaceElasticProblem",
    "InterfaceThermalProblem",
    "interface_laws",
]

#: The parameters of an :class:`Interface`, as a mapping gives them
INTERFACE_KEYS = ("normal", "tangential", "resistance")
#: A component of the jump is held at the nodes, rather than by a spring, where its stiffness is
#: infinite or above this many times the largest modulus of the phases over the size of the
#: elements: the jump would be below a thousandth of the strain over an element
_TIED = 1e3
#: The normals of the faces around a node are those of one smooth surface where the second
#: eigenvalue of the mean of ``n n`` is below this share (an edge sharper than about 45° holds
#: the jumps of both of its faces)
_EDGE = 0.15
#: The share of the mean diagonal added to the matrix where the interfaces leave parts free
_FREE = 1e-10


@dataclass(frozen=True)
class Interface:
    """An imperfect interface: its stiffnesses per area, ``normal`` and ``tangential`` (infinite:
    no jump of that component), and its ``resistance`` to transport (zero: no jump)."""

    normal: float = np.inf
    tangential: float = np.inf
    resistance: float = 0.0

    def __post_init__(self) -> None:
        for name in INTERFACE_KEYS:
            value = getattr(self, name)
            if value is None or isinstance(value, str):
                value = {None: Interface.__dataclass_fields__[name].default}.get(value, value)
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"interface: {name} is a number, got {value!r}") from None
            if not value >= 0.0:
                raise ValueError(f"interface: {name} is zero or more, got {value:g}")
            object.__setattr__(self, name, value)

    @classmethod
    def layer(cls, thickness: float, material: Material) -> Interface:
        """The interface that stands for a soft layer of a ``material``, much thinner than the
        phases: its moduli in a strain that the phases block in their plane, and its
        conductivity, over its ``thickness``."""
        if not thickness > 0.0:
            raise ValueError(f"interface: the thickness of the layer is positive, got {thickness}")
        out = {}
        if material.elastic:
            lam, mu = material.lame
            out = {"normal": (lam + 2.0 * mu) / thickness, "tangential": mu / thickness}
        if material.thermal:
            k = material.mean_conductivity()
            out["resistance"] = thickness / k if k > 0.0 else np.inf
        return cls(**out)

    def perfect(self, elastic: bool) -> bool:
        """Whether the interface lets nothing jump, in elasticity or in a transport."""
        if elastic:
            return bool(np.isinf(self.normal) and np.isinf(self.tangential))
        return self.resistance == 0.0


def _pair(key) -> tuple[int, int]:
    """Two phases, in order, of a key ``"0-1"`` or ``(0, 1)``."""
    try:
        pair = tuple(sorted(int(p) for p in (key.split("-") if isinstance(key, str) else key)))
    except (TypeError, ValueError):
        pair = ()
    if len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError(f"interfaces: a pair of two phases ('0-1'), got {key!r}")
    return pair


def interface_laws(interfaces) -> Interface | dict[tuple[int, int], Interface]:
    """One :class:`Interface` for all the phases, from a mapping of its parameters, or those of
    pairs of phases, from a mapping of the pairs (``"0-1"`` or ``(0, 1)``)."""
    if isinstance(interfaces, Interface):
        return interfaces
    if not isinstance(interfaces, dict) or not interfaces:
        raise ValueError("interfaces: an Interface, a mapping of its parameters, or a mapping of "
                         "pairs of phases to them")  # fmt: skip
    if set(interfaces) <= set(INTERFACE_KEYS):
        return Interface(**interfaces)
    named = [k for k in interfaces if isinstance(k, str) and "-" not in k]
    if named:
        raise ValueError(f"interfaces: unknown {sorted(named)}; the parameters are "
                         f"{list(INTERFACE_KEYS)}, or pairs of phases ('0-1')")  # fmt: skip
    out = {}
    for key, value in interfaces.items():
        if not isinstance(value, (Interface, dict)):
            raise ValueError(f"interfaces: the parameters of the pair {key}, a mapping")
        if isinstance(value, dict) and set(value) - set(INTERFACE_KEYS):
            unknown = sorted(set(value) - set(INTERFACE_KEYS))
            raise ValueError(f"interfaces: unknown {unknown}; use {list(INTERFACE_KEYS)}")
        out[_pair(key)] = value if isinstance(value, Interface) else Interface(**value)
    return out


def _node_normals(x: np.ndarray) -> np.ndarray:
    """The normals of the interface elements at their nodes (elements x nodes x 3)."""
    from morphogen.fracture.cohesive import _shape6

    if x.shape[1] == 3:
        normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])[:, None].repeat(3, axis=1)
    else:
        shape, dxi, deta = np.empty(6), np.empty((6, 6)), np.empty((6, 6))
        places = [(0, 0), (1, 0), (0, 1), (0.5, 0), (0.5, 0.5), (0, 0.5)]
        for i, (a, b) in enumerate(places):
            _shape6(float(a), float(b), shape, dxi[i], deta[i])
        normal = np.cross(np.einsum("gi,eic->egc", dxi, x), np.einsum("gi,eic->egc", deta, x))
    return normal / np.linalg.norm(normal, axis=2, keepdims=True)


def _independent(rows: np.ndarray):
    """Solve the constraints ``rows @ x = 0`` for as many unknowns as they hold, by Gauss's
    elimination with the largest pivots: the unknowns that follow from the others, and the
    matrix that gives them."""
    a = rows.copy()
    held, lines = [], []
    left = np.ones(len(a), dtype=bool)
    for _ in range(min(a.shape)):
        size = np.abs(a) * left[:, None]
        i, j = np.unravel_index(int(np.argmax(size)), a.shape)
        if size[i, j] < 1e-9:
            break
        a[i] /= a[i, j]
        others = np.arange(len(a)) != i
        a[others] -= np.outer(a[others, j], a[i])
        left[i] = False
        held.append(int(j))
        lines.append(int(i))
    return held, -a[lines]


def _eliminate(c: sp.csr_matrix, t: sp.csr_matrix, rep: np.ndarray):
    """The reduced unknowns ``(t, rep)`` of a problem under the constraints ``c @ u = 0``: the
    unknowns that the constraints give are written by those that remain, which stay the values
    of the degrees of freedom ``rep``."""
    a = (c @ t).tocsr()
    a.data[np.abs(a.data) < 1e-12] = 0.0
    a.eliminate_zeros()
    n = a.shape[1]
    both = sp.bmat([[None, a], [a.T, None]], format="csr")
    _, label = connected_components(both, directed=False)
    used = np.flatnonzero(np.diff(a.indptr))
    by = used[np.argsort(label[used], kind="stable")]
    rows, cols, values, held = [], [], [], np.zeros(n, dtype=bool)
    for group in np.split(by, np.flatnonzero(np.diff(label[by])) + 1) if by.size else []:
        sub = a[group]
        unknowns = np.unique(sub.indices)
        dense = np.zeros((len(group), unknowns.size))
        place = np.repeat(np.arange(len(group)), np.diff(sub.indptr))
        dense[place, np.searchsorted(unknowns, sub.indices)] = sub.data
        mine, given = _independent(dense)
        free = np.setdiff1d(np.arange(unknowns.size), mine)
        held[unknowns[mine]] = True
        rows.append(np.repeat(unknowns[mine], free.size))
        cols.append(np.tile(unknowns[free], len(mine)))
        values.append(given[:, free].ravel())
    keep = np.flatnonzero(~held)
    if keep.size == n:
        return t, rep
    rows, cols, values = (np.concatenate(v) for v in (rows, cols, values))
    known = sp.csr_matrix((values, (rows, cols)), shape=(n, n))
    known = (known + sp.diags(np.where(held, 0.0, 1.0))).tocsr()[:, keep]
    return (t @ known).tocsr(), rep[keep]


def _points(mesh: TetMesh, side: np.ndarray):
    """The functions of the nodes of the interface elements at their integration points (points
    x nodes), the areas of the points and the normals there (elements x points, x 3)."""
    from morphogen.fracture.cohesive import _GAUSS, _GAUSS6, _shape6

    x = mesh.nodes[side]
    if side.shape[1] == 3:
        shapes = np.array([[1.0 - a - b, a, b] for a, b in _GAUSS])
        normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        twice = np.linalg.norm(normal, axis=1)
        normals = np.repeat((normal / twice[:, None])[:, None], len(shapes), axis=1)
        return shapes, np.repeat((twice / 6.0)[:, None], len(shapes), axis=1), normals
    n = len(_GAUSS6)
    shapes, dxi, deta = np.empty((n, 6)), np.empty((n, 6)), np.empty((n, 6))
    for g, (a, b, _) in enumerate(_GAUSS6):
        _shape6(a, b, shapes[g], dxi[g], deta[g])
    normal = np.cross(np.einsum("gi,eic->egc", dxi, x), np.einsum("gi,eic->egc", deta, x))
    twice = np.linalg.norm(normal, axis=2)
    return shapes, 0.5 * twice * _GAUSS6[:, 2], normal / twice[..., None]


class _Opened:
    """The part of a linear problem with imperfect interfaces that its physics share: the mesh
    whose nodes are double along the interfaces that jump, and the matrix of the jumps."""

    def __init__(self, mesh, materials, bc="periodic", *, interfaces, physics=None, **options):
        from morphogen.fracture.periodic import open_cell

        if not isinstance(mesh, TetMesh):
            raise ValueError("interfaces: those of the phases of a conforming mesh (finite "
                             "elements), not of a voxel image or a level set")  # fmt: skip
        if bc == "antipodal" or mesh.whole:
            raise ValueError("interfaces: the mesh of a box, under periodic, kubc, mixed or subc "
                             "conditions")  # fmt: skip
        elastic = self.nd == 3
        kind = "elastic" if elastic else (physics or "thermal")
        #: The interfaces of the pairs of phases (or one for all)
        self.laws = interface_laws(interfaces)
        # the phases without voids first, as the problem without interfaces has them
        solid = [p for p in np.unique(mesh.phase)
                 if int(p) in materials and not materials[int(p)].inert(kind)]  # fmt: skip
        if solid and len(solid) < len(np.unique(mesh.phase)):
            mesh = mesh.subset([int(p) for p in solid])
        if isinstance(self.laws, Interface):
            perfect = self.laws.perfect(elastic)
            faces = None if perfect or len(solid) < 2 else "phases"
        else:
            present = {int(p) for p in solid}
            faces = [pair for pair, law in self.laws.items()
                     if not law.perfect(elastic) and set(pair) <= present] or None  # fmt: skip
        self.interfaces = None
        self._links_kept = False
        floating = 0.0
        periodic = bc == "periodic"
        if faces is not None:
            size = float(np.cbrt(6.0 * np.abs(mesh.volumes()).mean()))
            # the parts that no face of the box holds are those of the bonded phases
            mesh = self._held(mesh)
            floating = self.floating_fraction
            mesh, self.interfaces, _ = open_cell(mesh, faces, periodic=periodic)
            self._links_kept = periodic
        arguments = {} if physics is None else {"physics": physics}
        super().__init__(mesh, materials, bc, **arguments, **options)
        self.floating_fraction = max(self.floating_fraction, floating)
        self._jumps = self._ties = None
        if self.interfaces is not None and not self.empty:
            self._jumps, loose = self._jump_matrix(size)
            if loose:  # parts that slide or come apart: nothing holds some of their motions
                self.regularization = max(self.regularization, _FREE)

    def _held(self, mesh) -> TetMesh:
        """The mesh without the parts that touch no face of the box, before it is opened."""
        self.floating_fraction = 0.0
        covered = float(np.abs(mesh.volumes()).sum()) / mesh.box_volume
        return mesh if covered > 1.0 - 1e-9 else super()._drop_floating(mesh)

    def _drop_floating(self, mesh):
        # a phase held by its interfaces alone is not floating
        return mesh if self.interfaces is not None else super()._drop_floating(mesh)

    def _jump_matrix(self, size: float):
        """The matrix of the energy of the jumps that springs resist; whether a component of
        the jumps is free. The components that are held make the constraints ``_ties``."""
        nd, mesh, both = self.nd, self.mesh, self.interfaces
        shapes, areas, normals = _points(mesh, both.minus)
        values = np.empty((both.n_elements, 2 if nd == 3 else 1))
        order = np.sort(both.phases, axis=1)
        one = isinstance(self.laws, Interface)
        for pair, law in {None: self.laws}.items() if one else self.laws.items():
            conductance = np.inf if law.resistance == 0.0 else 1.0 / law.resistance
            mine = slice(None) if one else (order[:, 0] == pair[0]) & (order[:, 1] == pair[1])
            values[mine] = (law.normal, law.tangential) if nd == 3 else (conductance,)
        largest = max(float(np.linalg.eigvalsh(m)[-1]) for m in self.table.matrices)
        held = values > _TIED * largest / size
        if held.any():
            self._ties = self._held_jumps(held)
            values = np.where(held, 0.0, values)
        if nd == 3:
            nn = np.einsum("egi,egj->egij", normals, normals)
            local = values[:, None, None, None, 1:] * np.eye(3)[None, None, :, :, None]
            tensor = local[..., 0] + (values[:, 0] - values[:, 1])[:, None, None, None] * nn
        else:
            tensor = values[:, None, None, :] * np.ones((1, areas.shape[1], 1, 1))
        n = both.minus.shape[1]
        block = np.einsum("eg,gi,gj,egcd->eicjd", areas, shapes, shapes, tensor, optimize=True)
        block = block.reshape(-1, n * nd, n * nd)
        sides = [(s[:, :, None] * nd + np.arange(nd)).reshape(len(s), -1)
                 for s in (both.minus, both.plus)]  # fmt: skip
        dofs = np.concatenate(sides, axis=1)
        whole = np.block([[block, -block], [-block, block]])
        rows = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
        cols = np.tile(dofs, (1, dofs.shape[1])).ravel()
        size_ = nd * mesh.n_nodes
        matrix = sp.csr_matrix((whole.ravel(), (rows, cols)), shape=(size_, size_))
        self._points_of = (shapes, areas, normals)
        return matrix, bool(np.any((values == 0.0) & ~held))

    def _masters(self) -> np.ndarray:
        """The node that stands for each node: the first of its translates, those of its own
        lip, in a periodic cell."""
        target = np.arange(self.mesh.n_nodes)
        if self._links_kept:
            slave, master, _ = self.mesh.periodic_links()
            target[slave] = master
        return target

    def _held_jumps(self, held: np.ndarray) -> sp.csr_matrix:
        """The constraints of the nodes of the interfaces whose jump is held (``held``: along
        the normal and the tangents of each interface element): along the mean normal of the
        faces around the node, or its tangents; on the edges, along the normals of both faces."""
        nd, both, n = self.nd, self.interfaces, self.mesh.n_nodes
        some = held.any(axis=1)
        target = self._masters()
        minus, plus = target[both.minus[some]], target[both.plus[some]]
        pairs, index = np.unique(minus.ravel() * n + plus.ravel(), return_inverse=True)
        pairs = np.stack([pairs // n, pairs % n], axis=1)
        if nd == 1:
            directions, which = np.ones((len(pairs), 1)), np.arange(len(pairs))
        else:
            normal = _node_normals(self.mesh.nodes[both.minus[some]]).reshape(-1, 3)
            weight = np.repeat(both.areas(self.mesh)[some], minus.shape[1])
            mean = np.zeros((len(pairs), 3, 3))
            np.add.at(mean, index, weight[:, None, None] * normal[:, :, None] * normal[:, None])
            mean /= np.bincount(index, weight)[:, None, None]
            along = np.zeros((len(pairs), 2), dtype=bool)
            for c in range(2):
                np.logical_or.at(along[:, c], index, np.repeat(held[some, c], minus.shape[1]))
            value, vector = np.linalg.eigh(mean)  # (the mean normal last)
            smooth = value[:, 1] < _EDGE
            take = along[:, :1] & (value > _EDGE)
            take[:, 2] |= along[:, 0]
            take[:, :2] |= along[:, 1:]
            take[:, 2] |= along[:, 1] & ~smooth
            which, mode = np.nonzero(take)
            directions = vector[which, :, mode]
        rows = np.repeat(np.arange(len(which)), 2 * nd)
        cols = (pairs[which][:, :, None] * nd + np.arange(nd)).ravel()
        signs = np.concatenate([-directions, directions], axis=1).ravel()
        return sp.csr_matrix((signs, (rows, cols)), shape=(len(which), nd * n))

    def _reduction(self, key):
        t, rep = self._links_reduction(key)
        return (t, rep) if self._ties is None else _eliminate(self._ties, t, rep)

    def _linear_solver(self, reduced, t, rep, symmetric: bool = True):
        self._rep = rep
        return super()._linear_solver(reduced, t, rep, symmetric)

    def _near_null(self, t):
        # each reduced unknown is the value of a degree of freedom
        return super()._near_null(sp.identity(t.shape[0], format="csr"))[self._rep]

    def _links_reduction(self, key):
        if key[0] != "periodic" or not self._links_kept:
            return super()._reduction(key)
        n, nd = self.mesh.n_nodes, self.nd
        target = self._masters()
        masters = np.flatnonzero(target == np.arange(n))
        position = np.full(n, -1)
        position[masters] = np.arange(masters.size)
        t_nodes = sp.csr_matrix(
            (np.ones(n), (np.arange(n), position[target])), shape=(n, masters.size)
        )
        t = sp.kron(t_nodes, sp.identity(nd), format="csr")
        rep = (masters[:, None] * nd + np.arange(nd)).ravel()
        keep = np.arange(0 if self.has_voids else nd, t.shape[1])  # translations: a node held
        return t[:, keep].tocsr(), rep[keep]

    def _reduce(self, key, k, t, rep):
        # the jumps are those of the fluctuation, also across the faces of a periodic cell
        if self._jumps is not None:
            k = k + self._jumps
        if self._ties is None:
            return super()._reduce(key, k, t, rep)
        return self._regularized((t.T @ k @ t).tocsr())

    def _jump_energy(self, field: np.ndarray, affine: np.ndarray) -> float:
        """Twice the energy of the jumps, over the volume of the box."""
        if self._jumps is None:
            return 0.0
        w = field - affine
        return float(w @ (self._jumps @ w)) / self.box_volume

    def _separation(self, field: np.ndarray) -> np.ndarray:
        """The mean of ``[v] n`` over the interfaces, per volume of the box: the strain (the
        gradient) that the jumps add to that of the phases."""
        shapes, areas, normals = self._points_of
        v = field.reshape(self.mesh.n_nodes, self.nd)
        jump = np.einsum("gi,eic->egc", shapes, v[self.interfaces.plus] - v[self.interfaces.minus])
        return np.einsum("eg,egc,egd->cd", areas, jump, normals) / self.box_volume

    def interface_area(self) -> float:
        """The area of the interfaces that may jump, per volume of the box."""
        if self.interfaces is None:
            return 0.0
        return float(self._points_of[1].sum()) / self.box_volume


class InterfaceElasticProblem(_Opened, FEElasticProblem):
    """Linear elasticity of a mesh whose phases are tied by springs along their
    ``interfaces`` (an :class:`Interface`, or those of pairs of phases); the other arguments are
    those of :class:`~morphogen.homogenization.fe.FEElasticProblem`. The energies of its
    solutions hold that of the jumps."""

    def _dual(self, u, x, dt):
        out = super()._dual(u, x, dt)
        if self.native == "stress" and self._jumps is not None:
            jump = self._separation(u)
            sym = 0.5 * (jump + jump.T)
            out = out + np.array([sym[0, 0], sym[1, 1], sym[2, 2],
                                  2 * sym[1, 2], 2 * sym[0, 2], 2 * sym[0, 1]])  # fmt: skip
        return out

    def _evaluate(self, loading: Loading, u, x, dt, info, fields, t0) -> Solution:
        solution = super()._evaluate(loading, u, x, dt, info, fields, t0)
        if self._jumps is None:
            return solution
        affine = np.zeros_like(u)
        if self.native == "strain":
            affine = (self.mesh.nodes @ voigt_to_tensor(x, strain=True).T).ravel()
        else:
            jump = self._separation(u)
            solution.strain = solution.strain + 0.5 * (jump + jump.T)
        solution.energy += self._jump_energy(u, affine)
        return solution


class InterfaceThermalProblem(_Opened, FEThermalProblem):
    """Conduction, or another transport, in a mesh whose phases are kept apart by a contact
    resistance along their ``interfaces`` (an :class:`Interface`, or those of pairs of
    phases); the other arguments are those of :class:`~morphogen.homogenization.fe.
    FEThermalProblem`."""

    def _dual(self, temp, x, dt: float = 0.0):
        out = super()._dual(temp, x, dt)
        if self.native == "flux" and self._jumps is not None:
            out = out + self._separation(temp)[0]
        return out

    def _evaluate(self, loading: Loading, temp, x, dt, info, fields, t0) -> Solution:
        solution = super()._evaluate(loading, temp, x, dt, info, fields, t0)
        if self._jumps is None:
            return solution
        affine = np.zeros_like(temp)
        if self.native == "gradient":
            affine = self.mesh.nodes @ np.asarray(x, dtype=float)
        else:
            solution.strain = solution.strain + self._separation(temp)[0]
        solution.energy += self._jump_energy(temp, affine)
        return solution
