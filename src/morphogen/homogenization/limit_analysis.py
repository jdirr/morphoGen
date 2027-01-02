"""Limit analysis of periodic cells: the domain of strength of a heterogeneous medium
between a static and a kinematic bound, by second-order cone programs.

The phases of a cell are rigid and perfectly plastic, each with a convex domain of strength
``G`` (von Mises's criterion, Drucker and Prager's, or none: a pore). The macroscopic domain
of strength of the cell (Suquet 1983; de Buhan 1986) gathers the mean stresses of the
periodic stress fields in equilibrium that the phases can carry,

    G_hom = { <s> : div s = 0 in Y, s n antiperiodic, s(y) in G(y) },

and its support function, the macroscopic dissipation, is the least mean power that the
phases dissipate in a velocity ``D y + v`` of mean strain rate ``D``, ``v`` periodic,

    pi_hom(D) = inf_v < pi(D + sym grad v) >,        pi(d) = sup {s : d, s in G}.

Along a direction ``S`` of macroscopic stress (the components given, or some of them left
free), the limit factor ``lambda* = max {lambda : lambda S in G_hom} = inf {pi_hom(D) :
S . D = 1, D = 0 on the free components}`` is bounded on a mesh of simplices from below
and from above:

* **the static bound**: the stress is linear in each element and discontinuous between
  them, in equilibrium in each element (``div s = 0``, exact for a linear field), its
  tractions continuous at the vertices of every face (hence on the whole face) and across
  the faces of the cell that are periodic images of each other, zero on the free surfaces
  and on the faces of the pores; the criterion holds at the vertices of every element,
  hence everywhere in it, the domain being convex. The field is admissible: its mean is in
  ``G_hom``, and ``lambda- <= lambda*`` (Sloan 1988; Makrodimopoulos & Martin 2006).
* **the kinematic bound**: the fluctuation ``v`` is periodic, continuous and quadratic in
  each element (6-node triangles, 10-node tetrahedra), so that the strain rate is linear
  in each element: the flow rule of the criterion (no change of volume for von Mises's,
  the dilatancy of Drucker and Prager's) holds everywhere when it holds at the vertices,
  and the power dissipated in an element, the integral of a convex function of a linear
  field, is at most the mean of its values at the vertices times the measure of the
  element. The velocity is admissible and its power is overestimated: ``lambda+ >=
  lambda*`` (Makrodimopoulos & Martin 2007).

The bounds are rigorous for the meshed geometry (a voxel image is its own geometry), and
they close on the exact value as the mesh is refined. Both are second-order cone programs
(Krabbenhøft, Lyamin & Sloan 2007), solved by the interior point method of Clarabel
(Goulart & Chen 2024; the optional dependency ``conic``: ``pip install morphogen[conic]``).

Cells (:class:`LimitCell`): an image of the phases (pixels cut into four triangles by
their centre, or two; voxels into the six tetrahedra of their Kuhn triangulation), or a
mesh of triangles or tetrahedra whose opposite faces have matching nodes, periodic along
all their axes or along some (the faces normal to the others are free). Kinds of
analysis (``kind``):

``"strain"``, ``"stress"``
    a 2D cell in plane strain (``d33 = 0``, ``s33`` free) or in plane stress
    (``s33 = 0``); macroscopic components ``11``, ``22``, ``12``;
``"3d"``
    a 3D cell periodic along its three axes; components ``11``, ``22``, ``33``, ``23``,
    ``31``, ``12``;
``"plate"``
    the cell of the whole thickness of a plate normal to ``z``, periodic along ``x`` and
    ``y``, its faces free, under the membrane strain rates ``E`` and the rates of curvature
    ``K`` of its reference plane ``z = zr`` (the strain rate ``E + (z - zr) K`` in the
    plane, as in :mod:`~morphogen.homogenization.plates`): the domain of strength of the
    plate in its resultants per unit area ``N_ab = <int s_ab dz>`` and ``M_ab = <int (z -
    zr) s_ab dz>`` (Bleyer & de Buhan 2014), components ``N11``, ``N22``,
    ``N12``, ``M11``, ``M22``, ``M12``;
``"beam"``
    the cell of a beam periodic along one axis ``x1``, its other faces free, under the rates of
    extension ``e``, of twist ``k1`` and of curvature ``k2``, ``k3`` about the axis through the
    ``reference`` point of its section (those of
    :mod:`~morphogen.homogenization.beam_sections`; the axial rate ``e + x3 k2 - x2 k3``, the
    shear rates of the twist ``-x3 k1`` and ``x2 k1``): the domain of strength of the beam in its
    axial force, its torque and its bending moments ``N``, ``M1``, ``M2``, ``M3``, the means along
    the axis of ``int s11``, ``int (x2 s13 - x3 s12)``, ``int x3 s11`` and ``- int x2 s11`` over
    the sections (theory notes, §522).

The strain rates are in Voigt's notation with engineering shears (``2 D12``, ``2 E12``,
``2 K12``), so that ``S . D`` is the power of the stresses.

Typical use::

    import numpy as np
    from morphogen.homogenization import limit_analysis as la

    image = np.zeros((32, 32), dtype=int)
    image[8:24, 8:24] = 1                               # a square pore in a matrix
    cell = la.LimitCell.from_image(image)
    analysis = la.LimitAnalysis(cell, {0: la.VonMises(1.0), 1: None}, kind="strain")
    load = analysis.strength({"11": 1.0})               # uniaxial, the others zero
    load.lower, load.upper                              # the two bounds of the limit
    analysis.domain(("11", "22"), points=12)            # rays in a plane of two components
"""

from __future__ import annotations

import copy
import itertools
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components

__all__ = [
    "COMPONENTS",
    "KINDS",
    "DruckerPrager",
    "FrameLimitAnalysis",
    "LimitAnalysis",
    "LimitCell",
    "LimitLoad",
    "StrengthDomain",
    "VonMises",
    "disk_interaction",
]

_SQ2 = math.sqrt(2.0)
_SQ3 = math.sqrt(3.0)

#: the kinds of analysis
KINDS = ("strain", "stress", "3d", "plate", "beam")
#: the macroscopic components of each kind (stresses; resultants for plates and beams)
COMPONENTS = {
    "strain": ("11", "22", "12"),
    "stress": ("11", "22", "12"),
    "3d": ("11", "22", "33", "23", "31", "12"),
    "plate": ("N11", "N22", "N12", "M11", "M22", "M12"),
    "beam": ("N", "M1", "M2", "M3"),
}
#: the components of the stress carried at each vertex of an element (tensor components)
_STRESS = {
    "strain": ("11", "22", "12", "33"),
    "stress": ("11", "22", "12"),
    "3d": ("11", "22", "33", "23", "31", "12"),
    "plate": ("11", "22", "33", "23", "31", "12"),
    "beam": ("11", "22", "33", "23", "31", "12"),
}
#: the components of the strain rate at a vertex (tensor components; plane strain: d33 = 0)
_RATE = {
    "strain": ("11", "22", "12"),
    "stress": ("11", "22", "12"),
    "3d": ("11", "22", "33", "23", "31", "12"),
    "plate": ("11", "22", "33", "23", "31", "12"),
    "beam": ("11", "22", "33", "23", "31", "12"),
}
_PAIRS = {
    "11": (0, 0), "22": (1, 1), "33": (2, 2), "23": (1, 2), "31": (2, 0), "12": (0, 1),
}  # fmt: skip


def _index(names: tuple[str, ...]) -> dict[tuple[int, int], int]:
    """The index of the tensor component ``(a, b)`` (both orders) among ``names``."""
    out = {}
    for i, name in enumerate(names):
        a, b = _PAIRS[name]
        out[(a, b)] = out[(b, a)] = i
    return out


# --- criteria ------------------------------------------------------------------------------


@dataclass(frozen=True)
class VonMises:
    """Von Mises's criterion, ``sqrt(3/2 s : s) <= strength`` (``s`` the deviator of the
    stress): the yield stress in tension ``strength``. Its dissipation is
    ``strength sqrt(2/3 d : d)`` for isochoric strain rates, infinite for the others."""

    strength: float

    def __post_init__(self):
        if not self.strength > 0:
            raise ValueError(f"VonMises: a positive strength, got {self.strength}")


@dataclass(frozen=True)
class DruckerPrager:
    """Drucker and Prager's criterion, ``sqrt(J2) + alpha tr(s) <= k`` (``J2 = s : s / 2``
    of the deviator ``s``): ``alpha > 0`` the friction, ``k > 0`` the cohesion; its
    strength in isotropic tension is ``k / (3 alpha)``. Its dissipation is ``k tr(d) / (3
    alpha)`` for the strain rates of dilatancy ``tr(d) >= 3 sqrt(2) alpha |dev d|``,
    infinite for the others (``alpha = 0``: von Mises's criterion of strength ``sqrt(3)
    k``). Plane strain and 3D cells only."""

    k: float
    alpha: float

    def __post_init__(self):
        if not self.k > 0 or not self.alpha >= 0:
            raise ValueError(f"DruckerPrager: k > 0 and alpha >= 0, got {self.k}, {self.alpha}")


def _criterion(value):
    """A criterion from its description: a criterion, a positive number (von Mises's
    strength), or ``None`` / ``0`` for a pore."""
    if value is None:
        return None
    if isinstance(value, VonMises | DruckerPrager):
        if isinstance(value, DruckerPrager) and value.alpha == 0:
            return VonMises(_SQ3 * value.k)
        return value
    strength = float(value)
    if strength == 0:
        return None
    return VonMises(strength)


def _deviator(kind: str) -> np.ndarray:
    """The rows that give the Mandel components of the deviator of the stress components
    of ``kind`` (plane strain: those of ``(s11, s22, s12, s33)``)."""
    if kind == "strain":
        return np.array([[2, -1, 0, -1], [-1, 2, 0, -1], [-1, -1, 0, 2], [0, 0, 3 * _SQ2, 0]]) / 3
    p = np.zeros((6, 6))
    p[:3, :3] = np.eye(3) - 1.0 / 3.0
    p[3, 3] = p[4, 4] = p[5, 5] = _SQ2
    return p


def _static_cone(criterion, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """``(G, h)``: the stress components ``s`` of a vertex are admissible when ``h + G s``
    lies in a second-order cone."""
    if isinstance(criterion, VonMises):
        if kind == "stress":  # s11^2 - s11 s22 + s22^2 + 3 s12^2 <= strength^2
            g = np.array([[1.0, -0.5, 0.0], [0.0, _SQ3 / 2, 0.0], [0.0, 0.0, _SQ3]])
            return np.vstack([np.zeros(3), g]), np.r_[criterion.strength, np.zeros(3)]
        g = _deviator(kind)
        h = np.zeros(len(g) + 1)
        h[0] = math.sqrt(2.0 / 3.0) * criterion.strength
        return np.vstack([np.zeros(g.shape[1]), g]), h
    if kind == "stress":
        raise ValueError("DruckerPrager: plane strain or 3D cells, not plane stress")
    g = _deviator(kind) / _SQ2
    trace = np.array([1.0, 1.0, 0.0, 1.0]) if kind == "strain" else np.r_[1.0, 1.0, 1.0, 0, 0, 0]
    h = np.zeros(len(g) + 1)
    h[0] = criterion.k
    return np.vstack([-criterion.alpha * trace, g]), h


def _kinematic_cone(criterion, kind: str):
    """``(trace, M, scale)`` of the dissipation of a strain rate ``d`` (the components of
    :data:`_RATE`): von Mises's ``pi = scale |M d|`` (``trace`` the rows of the isochoric
    flow, ``trace d = 0``, none in plane stress); Drucker and Prager's ``pi = scale trace
    d`` with ``(trace d / (3 sqrt(2) alpha), M d)`` in a second-order cone."""
    if isinstance(criterion, VonMises):
        c = math.sqrt(2.0 / 3.0) * criterion.strength
        if kind == "strain":
            return np.array([[1.0, 1.0, 0.0]]), np.diag([1.0, 1.0, _SQ2]), c
        if kind == "stress":  # d33 = -(d11 + d22)
            m = _SQ2 * np.array([[1.0, 0.5, 0.0], [0.0, _SQ3 / 2, 0.0], [0.0, 0.0, 1.0]])
            return np.zeros((0, 3)), m, c
        return np.r_[1.0, 1.0, 1.0, 0, 0, 0][None, :], np.diag([1, 1, 1, _SQ2, _SQ2, _SQ2]), c
    if kind == "strain":  # d33 = 0
        trace = np.array([[1.0, 1.0, 0.0]])
        dev = np.array([[2, -1, 0], [-1, 2, 0], [-1, -1, 0], [0, 0, 3 * _SQ2]]) / 3
    else:
        trace = np.r_[1.0, 1.0, 1.0, 0, 0, 0][None, :]
        dev = _deviator(kind)
    return trace, dev, criterion.k / (3.0 * criterion.alpha)


# --- cells ---------------------------------------------------------------------------------


def _kuhn() -> np.ndarray:
    """The six tetrahedra of the Kuhn triangulation of the unit cube (corner offsets)."""
    tets = []
    for perm in itertools.permutations(range(3)):
        corner = np.zeros(3, dtype=int)
        tet = [corner.copy()]
        for a in perm:
            corner[a] = 1
            tet.append(corner.copy())
        tets.append(tet)
    return np.array(tets)


@dataclass
class LimitCell:
    """A cell meshed by simplices for limit analysis: the coordinates of the vertices of
    each element (``corners``, ``(n, d + 1, d)``, unwrapped: an element across a periodic
    face keeps its own coordinates), the index of each vertex among the vertices of the cell
    (``vertices``, ``(n, d + 1)``; the periodic images of a vertex share it), their
    positions in the cell (``points``), the phase of each element, the box (``lower``,
    ``size``) and the axes along which the cell is periodic (the faces normal to the others
    are free).

    :meth:`from_image` and :meth:`from_mesh` make them."""

    corners: np.ndarray
    vertices: np.ndarray
    phase: np.ndarray
    points: np.ndarray
    size: np.ndarray
    periodic: tuple[bool, ...]
    lower: np.ndarray = None

    def __post_init__(self):
        self.corners = np.ascontiguousarray(self.corners, dtype=float)
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.int64)
        self.phase = np.ascontiguousarray(self.phase, dtype=np.int64).reshape(-1)
        self.points = np.ascontiguousarray(self.points, dtype=float)
        n, k1, d = self.corners.shape
        if d not in (2, 3) or k1 != d + 1:
            raise ValueError(f"LimitCell: triangles or tetrahedra, got {self.corners.shape}")
        if self.vertices.shape != (n, k1) or self.phase.shape != (n,):
            raise ValueError("LimitCell: vertices (n, d + 1) and a phase per element")
        if self.points.ndim != 2 or self.points.shape[1] != d:
            raise ValueError("LimitCell: the points of the vertices, (m, d)")
        self.size = np.broadcast_to(np.asarray(self.size, dtype=float), (d,)).copy()
        self.lower = np.zeros(d) if self.lower is None else np.asarray(self.lower, dtype=float)
        self.periodic = tuple(bool(p) for p in np.broadcast_to(self.periodic, (d,)))
        if np.any(self.size <= 0):
            raise ValueError("LimitCell: a positive size")

    @property
    def dim(self) -> int:
        return self.corners.shape[2]

    @property
    def n_elements(self) -> int:
        return len(self.corners)

    @property
    def measure(self) -> float:
        """The area or the volume of the box, pores included."""
        return float(np.prod(self.size))

    @classmethod
    def from_image(cls, image, size=1.0, *, periodic=True, split: str | None = None,
                   refine: int = 1, lower=None) -> LimitCell:  # fmt: skip
        """The cell of an image of phases (``(n1, n2)`` or ``(n1, n2, n3)``, the first index
        along ``x``) in a box of ``size`` (one length, or one per axis): each pixel cut into
        four triangles by its centre (``split="crossed"``, the default) or into two by a
        diagonal (``"diagonal"``), each voxel into the six tetrahedra of the Kuhn
        triangulation of the cube (``"kuhn"``), after each pixel or voxel has been cut into
        ``refine`` along each axis (the same geometry, a finer mesh). ``periodic``: along
        all axes, or one flag per axis (a plate: ``(True, True, False)``)."""
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]
        if int(refine) != refine or refine < 1:
            raise ValueError(f"from_image: refine, a positive integer, got {refine}")
        for axis in range(image.ndim):
            image = np.repeat(image, int(refine), axis=axis)
        d = image.ndim
        if d not in (2, 3):
            raise ValueError(f"from_image: a 2D or 3D image, got shape {image.shape}")
        if not np.issubdtype(image.dtype, np.integer):
            if not np.all(image == np.rint(image)):
                raise ValueError("from_image: an image of integer phases")
            image = image.astype(np.int64)
        shape = np.array(image.shape)
        size = np.broadcast_to(np.asarray(size, dtype=float), (d,)).copy()
        h = size / shape
        per = np.array(np.broadcast_to(periodic, (d,)), dtype=bool)
        lower = np.zeros(d) if lower is None else np.asarray(lower, dtype=float)
        grid = np.where(per, shape, shape + 1)  # the vertices of the grid along each axis
        idx = np.indices(image.shape).reshape(d, -1).T  # the pixels, (m, d)

        def node(ijk):  # the index of the grid vertex ijk (wrapped along periodic axes)
            ijk = np.where(per, ijk % shape, ijk)
            return np.ravel_multi_index(tuple(ijk.T), tuple(grid))

        gpoints = lower + np.indices(tuple(grid)).reshape(d, -1).T * h
        phase_px = image.reshape(-1)
        if d == 2:
            split = split or "crossed"
            square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
            if split == "crossed":
                tris = [(4, 0, 1), (4, 1, 2), (4, 2, 3), (4, 3, 0)]
                centres = len(gpoints) + np.arange(len(idx))
                points = np.vstack([gpoints, lower + (idx + 0.5) * h])
            elif split == "diagonal":
                tris = [(0, 1, 2), (0, 2, 3)]
                points = gpoints
            else:
                raise ValueError(f"from_image: split 'crossed' or 'diagonal' in 2D, got {split!r}")
            ids = np.stack([node(idx + square[c]) for c in range(4)], axis=1)
            xs = lower + (idx[:, None, :] + square[None, :, :]) * h
            if split == "crossed":
                ids = np.column_stack([ids, centres])
                xs = np.concatenate([xs, (lower + (idx + 0.5) * h)[:, None, :]], axis=1)
            tri = np.array(tris)
            vertices = ids[:, tri].reshape(-1, 3)
            corners = xs[:, tri, :].reshape(-1, 3, 2)
            phase = np.repeat(phase_px, len(tris))
        else:
            split = split or "kuhn"
            if split != "kuhn":
                raise ValueError(f"from_image: split 'kuhn' in 3D, got {split!r}")
            kuhn = _kuhn()  # (6, 4, 3)
            vertices = np.stack([node(idx + kuhn[t, c]) for t in range(6) for c in range(4)],
                                axis=1).reshape(-1, 4)  # fmt: skip
            corners = (lower + (idx[:, None, None, :] + kuhn[None]) * h).reshape(-1, 4, 3)
            phase = np.repeat(phase_px, 6)
            points = gpoints
        return cls(corners, vertices, phase, points, size, tuple(per), lower)

    @classmethod
    def from_mesh(cls, mesh, *, periodic=True, tol: float = 1e-8) -> LimitCell:
        """The cell of a mesh of triangles (:class:`~morphogen.mesh.triangles.TriMesh`, in
        its plane) or of tetrahedra (:class:`~morphogen.mesh.tetra.TetMesh`), their corner
        nodes, their phases and their box; its opposite faces have matching nodes along the
        periodic axes (their images within ``tol`` of the size of the box)."""
        nodes = np.asarray(mesh.nodes, dtype=float)
        elements = np.asarray(mesh.elements)
        lower = np.asarray(mesh.lower, dtype=float)
        upper = np.asarray(mesh.upper, dtype=float)
        if elements.shape[1] in (3, 6):
            d, k1 = 2, 3
        elif elements.shape[1] in (4, 10):
            d, k1 = 3, 4
        else:
            raise ValueError(f"from_mesh: triangles or tetrahedra, got {elements.shape[1]} nodes")
        nodes, lower, upper = nodes[:, :d], lower[:d], upper[:d]
        size = upper - lower
        per = np.array(np.broadcast_to(periodic, (d,)), dtype=bool)
        corners_idx = elements[:, :k1]
        # the class of each node: the first node at its place modulo the periods
        rel = (nodes - lower) / size
        wrapped = np.where(per, lower + (rel - np.floor(rel + tol)) * size, nodes)
        key = np.rint((wrapped - lower) / (tol * size.max())).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        canon = first[inverse.reshape(-1)]
        used = np.unique(corners_idx)
        relabel = -np.ones(len(nodes), dtype=np.int64)
        classes = np.unique(canon[used])
        relabel[classes] = np.arange(len(classes))
        vertices = relabel[canon[corners_idx]]
        points = wrapped[classes]
        corners = nodes[corners_idx]
        return cls(corners, vertices, np.asarray(mesh.phase), points, size, tuple(per), lower)


# --- the topology of a cell ----------------------------------------------------------------


def _geometry(corners: np.ndarray):
    """The gradients of the barycentric coordinates of simplices, ``(n, d + 1, d)``, and
    their measures."""
    d = corners.shape[2]
    jac = corners[:, 1:, :] - corners[:, :1, :]  # rows x_i - x_0
    det = np.linalg.det(jac)
    if np.any(np.abs(det) <= 1e-14 * np.abs(jac).max() ** d):
        raise ValueError("LimitCell: degenerate elements")
    inv = np.linalg.inv(np.swapaxes(jac, 1, 2))  # grad of lambda_i (i >= 1): row i - 1
    grad = np.concatenate([-inv.sum(axis=1, keepdims=True), inv], axis=1)
    return grad, np.abs(det) / math.factorial(d)


def _offsets(cell: LimitCell) -> np.ndarray:
    """The periods between the corners of each element and the points of their vertices
    (integers, zero along the axes that are not periodic)."""
    rel = (cell.corners - cell.points[cell.vertices]) / cell.size
    m = np.rint(rel)
    if np.abs(rel - m).max() > 1e-6:
        raise ValueError("LimitCell: corners off the points of their vertices by a non-period")
    m[..., ~np.array(cell.periodic)] = 0
    return m.astype(np.int64)


def _groups(keys: np.ndarray):
    """The members of the groups of equal rows: those of two members (pairs), of one, and
    whether any group has more."""
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    two = np.flatnonzero(counts == 2)
    one = np.flatnonzero(counts == 1)
    pairs = np.column_stack([order[starts[two]], order[starts[two] + 1]])
    return pairs, order[starts[one]], inverse, bool(np.any(counts > 2))


@dataclass
class _Topology:
    """The faces and the edges of the elements of a cell, periodic images identified."""

    grad: np.ndarray
    volume: np.ndarray
    pair: np.ndarray  # (p, 2) elements on both sides of a face
    pair_vertices: np.ndarray  # (p, 2, d) their local vertices, in the same order
    pair_normal: np.ndarray  # (p, d) out of the first
    free: np.ndarray  # (b,) elements of the faces with one side
    free_vertices: np.ndarray  # (b, d)
    free_normal: np.ndarray  # (b, d) outward
    edges: np.ndarray  # (n, d (d + 1) / 2) index of the edge of each local pair of vertices
    n_edges: int


def _topology(cell: LimitCell) -> _Topology:
    n, k1, d = cell.corners.shape
    grad, volume = _geometry(cell.corners)
    off = _offsets(cell)
    faces = np.array([[j for j in range(k1) if j != k] for k in range(k1)])  # face k omits k
    ids = cell.vertices[:, faces]  # (n, k1, d)
    order = np.argsort(ids, axis=2, kind="stable")
    ids_s = np.take_along_axis(ids, order, axis=2)
    loc = np.take_along_axis(np.broadcast_to(faces, ids.shape), order, axis=2)
    o = np.take_along_axis(off[:, faces, :], order[..., None], axis=2)
    rel = o - o[:, :, :1, :]
    keys = np.concatenate([ids_s.reshape(n * k1, d), rel.reshape(n * k1, d * d)], axis=1)
    pairs, ones, _, more = _groups(keys)
    if more:
        raise ValueError("LimitCell: a face shared by more than two elements")
    loc = loc.reshape(n * k1, d)

    def normals(flat):
        e, k = flat // k1, flat % k1
        x = cell.corners[e[:, None], loc[flat]]  # (m, d, d)
        if d == 2:
            t = x[:, 1] - x[:, 0]
            nrm = np.column_stack([t[:, 1], -t[:, 0]])
        else:
            nrm = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        away = cell.corners[e, k] - x[:, 0]
        nrm[np.einsum("ij,ij->i", nrm, away) > 0] *= -1.0
        return nrm

    a, b = pairs[:, 0], pairs[:, 1]
    pair = np.column_stack([a // k1, b // k1])
    pair_vertices = np.stack([loc[a], loc[b]], axis=1)
    pair_normal = normals(a) if len(a) else np.zeros((0, d))
    free_normal = normals(ones) if len(ones) else np.zeros((0, d))
    # edges of the quadratic velocity
    local = np.array(list(itertools.combinations(range(k1), 2)))  # (q, 2)
    eid = cell.vertices[:, local]  # (n, q, 2)
    swap = eid[..., 0] > eid[..., 1]
    eo = off[:, local, :]  # (n, q, 2, d)
    lo = np.where(swap, eid[..., 1], eid[..., 0])
    hi = np.where(swap, eid[..., 0], eid[..., 1])
    shift = np.where(swap[..., None], eo[:, :, 0] - eo[:, :, 1], eo[:, :, 1] - eo[:, :, 0])
    ekeys = np.concatenate([lo.reshape(-1, 1), hi.reshape(-1, 1), shift.reshape(-1, d)], axis=1)
    _, einv = np.unique(ekeys, axis=0, return_inverse=True)
    edges = einv.reshape(n, len(local))
    return _Topology(grad, volume, pair, pair_vertices, pair_normal, ones // k1,
                     loc[ones], free_normal, edges, int(edges.max()) + 1)  # fmt: skip


def _independent_rows(rows: sp.csr_matrix, vertex: np.ndarray, rtol: float = 1e-10):
    """The rows of tractions without those that depend on the others: the rows at a vertex
    of the cell involve the stresses at that vertex alone, so that their dependencies (at the
    vertices where the faces lie on two lines in 2D, at the corners of free faces) are found
    vertex by vertex, by a QR factorization with pivoting of their block."""
    from scipy.linalg import qr

    order = np.argsort(vertex, kind="stable")
    rows = rows.tocsr()[order]
    rows.sort_indices()
    v = vertex[order]
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    ends = np.r_[starts[1:], len(v)]
    ptr, ind, dat = rows.indptr, rows.indices, rows.data
    keep = np.zeros(len(v), dtype=bool)
    for lo, hi in zip(starts, ends, strict=True):
        if hi - lo <= 1:
            keep[lo:hi] = True
            continue
        a, b = ptr[lo], ptr[hi]
        cols, local = np.unique(ind[a:b], return_inverse=True)
        block = np.zeros((hi - lo, len(cols)))
        block[np.repeat(np.arange(hi - lo), np.diff(ptr[lo : hi + 1])), local] = dat[a:b]
        _, r, piv = qr(block.T, mode="economic", pivoting=True, check_finite=False)
        diag = np.abs(np.diag(r))
        rank = int(np.sum(diag > rtol * diag[0])) if len(diag) and diag[0] > 0 else 0
        keep[lo + piv[:rank]] = True
    return rows[np.flatnonzero(keep)]


def _percolating(cell: LimitCell, top: _Topology, solid: np.ndarray):
    """The solid elements of the parts of the solid joined to their own periodic images
    (through a chain of faces whose periods do not add up to zero), and the number of the
    other parts: islands, held by nothing but pores, whose stresses (free of tractions all
    around) average to zero and whose velocities are free; they are left out as pores."""
    pair = top.pair
    both = solid[pair[:, 0]] & solid[pair[:, 1]]
    e, f = pair[both, 0], pair[both, 1]
    off = _offsets(cell)
    # the image of f next to e is f moved by these periods
    shift = off[e, top.pair_vertices[both, 0, 0]] - off[f, top.pair_vertices[both, 1, 0]]
    n = cell.n_elements
    graph = sp.csr_matrix((np.ones(len(e)), (e, f)), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    a, b = np.r_[e, f], np.r_[f, e]
    s = np.vstack([shift, -shift])
    key = a * n + b
    order = np.argsort(key)
    key, s = key[order], s[order]
    image = np.zeros((n, cell.dim), dtype=np.int64)
    roots = np.unique(label[solid], return_index=True)[1]
    roots = np.flatnonzero(solid)[roots]
    for root in roots:
        nodes, pred = breadth_first_order(graph, root, directed=False, return_predecessors=True)
        parents = pred[nodes[1:]]
        where = np.searchsorted(key, parents * n + nodes[1:])
        step = s[where]
        for node, parent, st in zip(nodes[1:], parents, step, strict=True):
            image[node] = image[parent] + st
    mismatch = np.any(image[f] - image[e] - shift != 0, axis=1)
    spans = np.zeros(count, dtype=bool)
    spans[label[e[mismatch]]] = True
    keep = solid & spans[label]
    islands = len(np.unique(label[solid & ~keep]))
    return keep, islands


# --- results -------------------------------------------------------------------------------


@dataclass
class LimitLoad:
    """The limit of a cell along a direction of macroscopic stress: the factors of the
    static (``lower``) and kinematic (``upper``) bounds of ``lambda* S`` in the domain of
    strength, their macroscopic stresses (``stress``: the static field's mean, every
    component, the free ones included; ``inf`` if unbounded) and the macroscopic strain
    rate of the mechanism (``rate``, scaled to ``S . rate = 1``), the components'
    ``names``, and the solver's report (``info``: statuses, iterations, times, sizes)."""

    names: tuple[str, ...]
    direction: np.ndarray
    lower: float = math.nan
    upper: float = math.nan
    stress: np.ndarray = None
    rate: np.ndarray = None
    info: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict, repr=False)

    @property
    def gap(self) -> float:
        """``(upper - lower) / upper``: the relative width of the bracket."""
        if not (np.isfinite(self.lower) and np.isfinite(self.upper)) or self.upper == 0:
            return math.nan
        return (self.upper - self.lower) / self.upper

    @property
    def estimate(self) -> float:
        """The middle of the bracket."""
        return 0.5 * (self.lower + self.upper)

    def to_dict(self) -> dict:
        return {
            "names": list(self.names),
            "direction": [float(v) for v in self.direction],
            "lower": float(self.lower),
            "upper": float(self.upper),
            "gap": float(self.gap),
        }


@dataclass
class StrengthDomain:
    """The boundary of the domain of strength in the plane of two components (the others
    zero): along ``angles`` (radians from the first component), the points of the static
    bound (``lower``, inside the domain, their convex hull too) and of the kinematic bound
    (``upper``, outside or on its boundary), ``(n, 2)``, and the limits along each ray."""

    names: tuple[str, str]
    angles: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    loads: list = field(default_factory=list, repr=False)


# --- the analysis --------------------------------------------------------------------------


def _clarabel():
    try:
        import clarabel
    except ImportError as exc:  # pragma: no cover - the optional dependency
        raise ImportError(
            "limit analysis needs the conic solver Clarabel: pip install morphogen[conic] "
            "(or pip install clarabel)"
        ) from exc
    return clarabel


def _relative(values: np.ndarray) -> tuple[np.ndarray, float]:
    """``values`` over the size of the largest, and that size (1 if they are all zero)."""
    size = float(np.abs(values).max()) or 1.0
    return values / size, size


def _kron_rows(block: np.ndarray, rows: sp.spmatrix, size: int) -> sp.csr_matrix:
    """``kron(I, block) @ rows``: the rows ``block @ r`` of every group of ``size``
    consecutive rows ``r`` of ``rows``."""
    count = rows.shape[0] // size
    blocks = sp.kron(sp.identity(count, format="csr"), sp.csr_matrix(block), format="csr")
    return (blocks @ rows).tocsr()


def _interleave(heads: sp.spmatrix, bodies: sp.spmatrix, width: int) -> sp.csr_matrix:
    """The rows of the cones of ``count`` points, each its head row then its ``width``
    rows."""
    count = heads.shape[0]
    stacked = sp.vstack([heads, bodies], format="csr")
    order = np.empty(count * (width + 1), dtype=np.int64)
    order[0 :: width + 1] = np.arange(count)
    for j in range(width):
        order[j + 1 :: width + 1] = count + np.arange(count) * width + j
    return stacked[order]


def _accepted(status: str, a, b, x, n_zero: int, n_lin: int, dims, info: dict,
              tol: float = 1e-6) -> str:  # fmt: skip
    """The status of a solution, ``"Solved"`` also when the solver stopped short of its
    tolerances (``AlmostSolved``, ``InsufficientProgress``, ``MaxIterations``: a gap of
    optimality that stalls) with a solution that is feasible, within ``tol`` of its
    equalities and of its cones (the bounds are those of the fields found, admissible to
    that tolerance); the residuals in ``info``."""
    if "Infeasible" in status or not len(x) or not np.all(np.isfinite(x)):
        return status
    r = np.asarray(b, float) - a @ x
    eq = float(np.abs(r[:n_zero]).max()) if n_zero else 0.0
    lin = float(np.maximum(-r[n_zero : n_zero + n_lin], 0.0).max()) if n_lin else 0.0
    c = r[n_zero + n_lin :]
    cone = 0.0
    if len(dims):
        widths = np.asarray(dims)
        starts = np.r_[0, np.cumsum(widths)[:-1]]
        head = c[starts]
        rest = np.sqrt(np.maximum(np.add.reduceat(c * c, starts) - head * head, 0.0))
        cone = float(np.maximum(rest - head, 0.0).max())
    info["residuals"] = {"equalities": eq, "inequalities": lin, "cones": cone}
    info["feasible"] = max(eq, lin, cone) <= tol
    return "Solved" if info["feasible"] else status


def _largest_factor(solve, q, a: sp.csc_matrix, *cones):
    """The solution of ``solve(q, a, *cones)``, a static program whose last unknown is the
    factor of the direction, itself in the last column of ``a``. The tolerances of the solver
    being absolute, a small factor is sought again with the direction times its square root,
    which gives both the same size, and kept if it is larger and its field in equilibrium to
    1e-4 of it."""
    x, status, info = solve(q, a, *cones)
    if status == "Solved" and 0 < x[-1] < 1e-3:
        size = math.sqrt(x[-1])
        a.data[a.indptr[-2] :] *= size
        y, again, report = solve(q, a, *cones)
        if again == "Solved" and report["residuals"]["equalities"] < 1e-4 * size * y[-1]:
            y[-1] *= size
            if y[-1] > x[-1]:
                return y, again, report
    return x, status, info


class LimitAnalysis:
    """The limit analysis of a cell (:class:`LimitCell`) whose phases are rigid and
    perfectly plastic: ``phases`` maps each phase of the cell to its criterion
    (:class:`VonMises`, :class:`DruckerPrager`, a number: von Mises's strength, or ``None``
    for a pore). ``kind``: ``"strain"`` (default for 2D cells) or ``"stress"`` for 2D cells,
    ``"3d"`` (default for 3D cells periodic along all axes), ``"plate"`` (default for 3D
    cells free along ``z``), with ``zr`` the reference plane of a plate (its middle by
    default), or ``"beam"`` (default for 3D cells periodic along one axis), with ``reference`` the
    point of the section from which the moments are taken (its two coordinates in cyclic order;
    the centre of the box by default). ``tol``: the tolerances of the solver (Clarabel's gaps and
    feasibility), ``threads``: those of its factorizations (faer's; 0: all the cores).

    Strengths more than 100 times apart are solved twice, in two units of stress, and the better
    of each bound is kept; more than 10,000 times apart, a warning says that the bounds may be
    far from the limit."""

    def __init__(self, cell: LimitCell, phases: dict, *, kind: str | None = None,
                 zr: float | None = None, tol: float = 1e-8, threads: int = 1,
                 max_iter: int = 200, reference=None):  # fmt: skip
        d = cell.dim
        per = cell.periodic
        if kind is None:
            if d == 2:
                kind = "strain"
            elif all(per):
                kind = "3d"
            else:
                kind = "beam" if sum(per) == 1 else "plate"
        if kind not in KINDS:
            raise ValueError(f"kind: one of {KINDS}, got {kind!r}")
        if (d == 2) != (kind in ("strain", "stress")):
            raise ValueError(f"kind {kind!r} for a {d}D cell")
        if kind == "plate" and tuple(per) != (True, True, False):
            raise ValueError("a plate: a cell periodic along x and y, free along z")
        if kind == "beam" and sum(per) != 1:
            raise ValueError("a beam: a cell periodic along one axis, free along the two others")
        if kind not in ("plate", "beam") and not all(per):
            raise ValueError(f"kind {kind!r}: a cell periodic along all its axes")
        self.cell, self.kind = cell, kind
        crit = {}
        for p in np.unique(cell.phase):
            if int(p) not in phases:
                raise ValueError(f"phases: no criterion for the phase {int(p)} of the cell")
            crit[int(p)] = _criterion(phases[int(p)])
        self.criteria = crit
        solid = np.array([crit[int(p)] is not None for p in cell.phase])
        if not solid.any():
            raise ValueError("phases: every element is a pore")
        self.solid = solid
        self.zr = (cell.lower[2] + 0.5 * cell.size[2]) if (kind == "plate" and zr is None) else zr
        self._beam = None
        if kind == "beam":  # its axis, the two of its section and the point of reference
            a = per.index(True)
            b, c = (a + 1) % 3, (a + 2) % 3
            centre = cell.lower + 0.5 * cell.size
            ref = (centre[b], centre[c]) if reference is None else reference
            self._beam = (a, b, c)
            self.reference = np.asarray(ref, dtype=float).reshape(2)
        elif reference is not None:
            raise ValueError("reference: the point of the section of a beam")
        self.tol, self.threads, self.max_iter = float(tol), int(threads), int(max_iter)
        self.names = COMPONENTS[kind]
        self.topology = _topology(cell)
        self.solid, self.islands = _percolating(cell, self.topology, solid)
        if self.islands:
            warnings.warn(f"limit analysis: {self.islands} parts of the solid held by no other "
                          "part nor by their own images left out as pores (they carry no "
                          "mean stress)", stacklevel=2)  # fmt: skip
        if not self.solid.any():
            raise ValueError("the solid of the cell does not percolate: its strength is zero")
        self._static = None
        self._kinematic = None
        ref = [c.strength if isinstance(c, VonMises) else c.k for c in crit.values() if c]
        self._scale = max(ref)  # the stresses of the programs are relative to it
        # and their lengths to the thickness of a plate, to the longest side of the section of a
        # beam or of another cell: the units of the macroscopic components are 1, for a plate that
        # length for N, its square for M, for a beam its square and its cube
        self._length = float(cell.size[2] if kind == "plate" else
                             cell.size[list(self._beam[1:])].max() if kind == "beam" else
                             cell.size.max())  # fmt: skip
        powers = [{"N": 1, "M": 2}.get(name[0], 0) + (kind == "beam") for name in self.names]
        self._units = self._length ** np.array(powers)
        # the measure of the means: the box; the length of a beam times the unit of a section
        self._measure = (float(cell.size[self._beam[0]]) * self._length**2 if kind == "beam"
                         else cell.measure)  # fmt: skip
        # the tolerances of the solver are absolute: with strengths more than 100 times apart, the
        # stresses of a second solution are relative to the geometric mean of the two extremes
        self._contrast = max(ref) / min(ref)
        self._again = math.sqrt(max(ref) * min(ref)) if self._contrast > 100.0 else None

    def _levers(self, es) -> list[tuple[int, str, np.ndarray]]:
        """What the rates of a beam do in its elements ``es``: the index of each rate (of
        :data:`COMPONENTS`), the component of the strain rate (engineering shears) and its value at
        the vertices over the unit of length; the same levers give the resultants of the
        stresses."""
        a, b, c = self._beam
        x = self.cell.corners[es]
        y = (x[:, :, b] - self.reference[0]) / self._length
        z = (x[:, :, c] - self.reference[1]) / self._length
        index = {pair: name for name, pair in _PAIRS.items()}
        index.update({pair[::-1]: name for name, pair in _PAIRS.items()})
        along, ab, ac = index[a, a], index[a, b], index[a, c]
        return [(0, along, np.ones_like(y)), (1, ab, -z), (1, ac, y), (2, along, z),
                (3, along, -y)]  # fmt: skip

    # -- the macroscopic means of the static field -------------------------------------

    def _means(self) -> sp.csr_matrix:
        """The rows of the macroscopic components (:data:`COMPONENTS`, then ``33`` in plane
        strain), over their units, as means of the stresses at the vertices of the solid
        elements."""
        cell, kind, top = self.cell, self.kind, self.topology
        es = np.flatnonzero(self.solid)
        k1, nc = cell.dim + 1, len(_STRESS[kind])
        base = (np.arange(len(es))[:, None] * k1 + np.arange(k1)) * nc  # (ns, k1)
        vol = top.volume[es]
        names = list(self.names) + (["33"] if kind == "strain" else [])
        rows, cols, vals = [], [], []
        if kind == "plate":
            z = (cell.corners[es, :, 2] - self.zr) / self._length
            wn = np.repeat(vol[:, None] / (k1 * cell.measure), k1, axis=1)
            wm = vol[:, None] * (z.sum(axis=1, keepdims=True) + z) / (k1 * (k1 + 1) * cell.measure)
            index = _index(_STRESS[kind])
            for r, name in enumerate(names):
                comp = index[_PAIRS[name[1:]]]
                w = wn if name[0] == "N" else wm
                rows.append(np.full(w.size, r))
                cols.append((base + comp).reshape(-1))
                vals.append(w.reshape(-1))
        elif kind == "beam":
            index = _index(_STRESS[kind])
            for r, name, lever in self._levers(es):
                w = (vol[:, None] * (lever.sum(axis=1, keepdims=True) + lever)
                     / (k1 * (k1 + 1) * self._measure))  # fmt: skip
                rows.append(np.full(w.size, r))
                cols.append((base + index[_PAIRS[name]]).reshape(-1))
                vals.append(w.reshape(-1))
        else:
            index = _index(_STRESS[kind])
            w = np.repeat(vol[:, None] / (k1 * cell.measure), k1, axis=1)
            for r, name in enumerate(names):
                comp = index[_PAIRS[name]]
                rows.append(np.full(w.size, r))
                cols.append((base + comp).reshape(-1))
                vals.append(w.reshape(-1))
        n = len(es) * k1 * nc
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(names), n))  # fmt: skip

    # -- the static program ------------------------------------------------------------

    def _static_program(self):
        """The constraints of the static field that do not depend on the loading: the
        equalities (equilibrium, continuity, free faces) and the cones of the criteria, with
        the macroscopic means."""
        if self._static is not None:
            return self._static
        cell, kind, top, solid = self.cell, self.kind, self.topology, self.solid
        d, k1 = cell.dim, cell.dim + 1
        comps = _STRESS[kind]
        nc = len(comps)
        index = _index(comps)
        es = np.flatnonzero(solid)
        ns = len(es)
        sidx = -np.ones(cell.n_elements, dtype=np.int64)
        sidx[es] = np.arange(ns)

        def col(e, k, a, b):  # the column of s_ab at the local vertex k of element e
            return (sidx[e] * k1 + k) * nc + index[(a, b)]

        blocks = []  # (rows, cols, vals, count)
        # equilibrium in each solid element, d rows; one element of each connected part of
        # the solid dropped (its equilibrium follows from the others and the faces)
        pair = top.pair
        both = solid[pair[:, 0]] & solid[pair[:, 1]]
        graph = sp.coo_matrix((np.ones(both.sum()), (sidx[pair[both, 0]], sidx[pair[both, 1]])),
                              shape=(ns, ns))  # fmt: skip
        parts, label = connected_components(graph, directed=False)
        keep = np.ones(ns, dtype=bool)
        _, first = np.unique(label, return_index=True)
        keep[first] = False
        ek = es[keep]
        h = top.volume[ek] ** (1.0 / d)
        rows, cols, vals = [], [], []
        for a in range(d):
            for b in range(d):
                for k in range(k1):
                    rows.append(np.arange(len(ek)) * d + a)
                    cols.append(col(ek, k, a, b))
                    vals.append(top.grad[ek, k, b] * h)
        blocks.append((np.concatenate(rows), np.concatenate(cols), np.concatenate(vals),
                       len(ek) * d))  # fmt: skip
        # the tractions at the vertices of the faces: continuous across the faces between solid
        # elements, zero on the free faces (one side, or a pore on the other)
        e, f = pair[both, 0], pair[both, 1]
        ve, vf = top.pair_vertices[both, 0], top.pair_vertices[both, 1]
        nrm = top.pair_normal[both]
        one = solid[pair[:, 0]] != solid[pair[:, 1]]
        first_solid = solid[pair[one, 0]]
        fe = np.where(first_solid, pair[one, 0], pair[one, 1])
        fv = np.where(first_solid[:, None], top.pair_vertices[one, 0], top.pair_vertices[one, 1])
        fn = np.where(first_solid[:, None], top.pair_normal[one], -top.pair_normal[one])
        sel = solid[top.free]
        fe = np.r_[fe, top.free[sel]]
        fv = np.vstack([fv, top.free_vertices[sel]]).astype(np.int64)
        fn = np.vstack([fn, top.free_normal[sel]])
        rows, cols, vals = [], [], []
        m, mf = len(e), len(fe)
        vertex = np.empty((m + mf) * d * d, dtype=np.int64)  # the vertex of each row
        for j in range(d):
            for a in range(d):
                r = (np.arange(m) * d + j) * d + a
                rf = m * d * d + (np.arange(mf) * d + j) * d + a
                vertex[r] = cell.vertices[e, ve[:, j]]
                vertex[rf] = cell.vertices[fe, fv[:, j]]
                for b in range(d):
                    rows += [r, r, rf]
                    cols += [col(e, ve[:, j], a, b), col(f, vf[:, j], a, b),
                             col(fe, fv[:, j], a, b)]  # fmt: skip
                    vals += [nrm[:, b], -nrm[:, b], fn[:, b]]
        traction = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=((m + mf) * d * d, ns * k1 * nc),
        )
        traction = _independent_rows(traction, vertex).tocoo()
        blocks.append((traction.row, traction.col, traction.data, traction.shape[0]))
        n = ns * k1 * nc
        offset, rr, cc, vv = 0, [], [], []
        for r, c, v, count in blocks:
            rr.append(r + offset)
            cc.append(c)
            vv.append(v)
            offset += count
        eq = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                           shape=(offset, n))  # fmt: skip
        eq.eliminate_zeros()
        # the cones of the criteria, a cone at each vertex of each solid element
        cones, rhs, dims = [], [], []
        for p, criterion in self.criteria.items():
            if criterion is None:
                continue
            sel = np.flatnonzero(cell.phase[es] == p)
            if not len(sel):
                continue
            g, hh = _static_cone(criterion, kind)
            width = g.shape[0]
            points = (sel[:, None] * k1 + np.arange(k1)).reshape(-1)
            cols = points[:, None] * nc + np.arange(nc)  # (np, nc)
            cnt = len(points)
            r = np.repeat(np.arange(cnt) * width, width * nc) + np.tile(
                np.repeat(np.arange(width), nc), cnt)  # fmt: skip
            c = np.repeat(cols, width, axis=0).reshape(-1)
            v = np.tile(-g.reshape(-1), cnt)
            cones.append(sp.csr_matrix((v, (r, c)), shape=(cnt * width, n)))
            rhs.append(np.tile(hh, cnt))
            dims += [width] * cnt
        cone = sp.vstack(cones, format="csr")
        cone.eliminate_zeros()
        self._static = {"eq": eq, "cone": cone, "h": np.concatenate(rhs), "dims": dims,
                        "means": self._means(), "n": n, "solid_parts": parts}  # fmt: skip
        return self._static

    def _solve(self, q, a, b, n_zero, dims):
        clarabel = _clarabel()
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_gap_rel = self.tol
        settings.tol_feas = self.tol
        settings.max_iter = self.max_iter
        settings.direct_solve_method = "faer"  # supernodal: faster in 3D than QDLDL
        settings.max_threads = self.threads
        cones = [clarabel.ZeroConeT(n_zero)] if n_zero else []
        cones += [clarabel.SecondOrderConeT(w) for w in dims]
        n = len(q)
        start = time.perf_counter()
        p = sp.csc_matrix((n, n))
        q, b = np.asarray(q, float), np.asarray(b, float)
        solver = clarabel.DefaultSolver(p, q, sp.csc_matrix(a), b, cones, settings)
        sol = solver.solve()
        status = str(sol.status)
        x = np.asarray(sol.x)
        info = {"status": status, "iterations": int(sol.iterations),
                "time": time.perf_counter() - start, "variables": n,
                "constraints": int(a.shape[0]), "cones": len(dims)}  # fmt: skip
        return x, _accepted(status, a, b, x, n_zero, 0, dims, info), info

    def _direction(self, direction, free):
        names = self.names
        if isinstance(direction, dict):
            unknown = sorted(set(direction) - set(names))
            if unknown:
                raise ValueError(f"direction: components among {names}, got {unknown}")
            s = np.array([float(direction.get(nm, 0.0)) for nm in names])
        else:
            s = np.asarray(direction, dtype=float).reshape(-1)
            if len(s) != len(names):
                raise ValueError(f"direction: {len(names)} components {names}, got {len(s)}")
        free = tuple(free)
        unknown = sorted(set(free) - set(names))
        if unknown:
            raise ValueError(f"free: components among {names}, got {unknown}")
        mask = np.array([nm in free for nm in names])
        if np.any(s[mask] != 0):
            raise ValueError("free: components whose stress is free have no direction")
        if not np.any(s):
            raise ValueError("direction: not zero")
        return s, mask

    def _static_limit(self, s, free):
        prog = self._static_program()
        n = prog["n"]
        means = prog["means"][: len(self.names)]
        ctrl = np.flatnonzero(~free)
        macro = sp.hstack([means[ctrl], sp.csr_matrix(-s[ctrl][:, None])], format="csr")
        eq = sp.vstack([sp.hstack([prog["eq"], sp.csr_matrix((prog["eq"].shape[0], 1))]), macro],
                       format="csr")  # fmt: skip
        cone = sp.hstack([prog["cone"], sp.csr_matrix((prog["cone"].shape[0], 1))], format="csr")
        a = sp.vstack([eq, cone], format="csc")
        b = np.r_[np.zeros(eq.shape[0]), prog["h"] / self._scale]
        q = np.zeros(n + 1)
        q[-1] = -1.0
        return _largest_factor(self._solve, q, a, b, eq.shape[0], prog["dims"])

    # -- the kinematic program ---------------------------------------------------------

    def _kinematic_program(self):
        """The strain rates at the vertices of the solid elements as rows over the
        unknowns of the velocity (quadratic, periodic) and the macroscopic rates, and the
        cones and equalities of the criteria."""
        if self._kinematic is not None:
            return self._kinematic
        cell, kind, top, solid = self.cell, self.kind, self.topology, self.solid
        d, k1 = cell.dim, cell.dim + 1
        es = np.flatnonzero(solid)
        ns = len(es)
        nvert = int(cell.vertices.max()) + 1
        local = np.array(list(itertools.combinations(range(k1), 2)))
        nodes = np.concatenate([cell.vertices[es], nvert + top.edges[es]], axis=1)  # (ns, k1+q)
        used, nodes = np.unique(nodes, return_inverse=True)
        nodes = nodes.reshape(ns, -1)
        nn = len(used)
        # one node fixed in each part of the solid connected through its nodes
        owner = np.repeat(np.arange(ns), nodes.shape[1])
        inc = sp.csr_matrix((np.ones(nodes.size), (owner, nodes.reshape(-1))), shape=(ns, nn))
        _, label = connected_components(inc @ inc.T, directed=False)
        _, first = np.unique(label, return_index=True)
        fixed = np.unique(nodes[first, 0])
        held = np.zeros((nn, d), dtype=bool)
        held[fixed] = True
        if kind == "beam":  # and its turn about the axis, by the farthest vertex of its section
            _, b, c = self._beam
            at = np.zeros((nn, 2))
            at[nodes[:, :k1]] = cell.corners[es][:, :, [b, c]]
            corner = np.zeros(nn, dtype=bool)
            corner[nodes[:, :k1]] = True
            for part, node in zip(label[first], nodes[first, 0], strict=True):
                away = at - at[node]
                away[~corner] = 0.0
                away[np.setdiff1d(np.arange(nn), nodes[label == part])] = 0.0
                far = int(np.argmax(np.einsum("ij,ij->i", away, away)))
                held[far, c if abs(away[far, 0]) >= abs(away[far, 1]) else b] = True
        dof = -np.ones((nn, d), dtype=np.int64)
        nv = int(np.count_nonzero(~held))
        dof[~held] = np.arange(nv)
        nd = len(self.names)
        # gradients of the quadratic shape functions at the vertices: (ns, k1 vertex, n_local, d)
        g = top.grad[es] * self._length  # (ns, k1, d)
        nl = k1 + len(local)
        dn = np.zeros((ns, k1, nl, d))
        for k in range(k1):
            for i in range(k1):
                dn[:, k, i] = (4.0 * (i == k) - 1.0) * g[:, i]
            for q, (i, j) in enumerate(local):
                dn[:, k, k1 + q] = 4.0 * ((j == k) * g[:, i] + (i == k) * g[:, j])
        rates = _RATE[kind]
        nr = len(rates)
        rows, cols, vals = [], [], []
        point = np.arange(ns)[:, None] * k1 + np.arange(k1)  # (ns, k1)
        for c, name in enumerate(rates):
            a, b = _PAIRS[name]
            r = point * nr + c  # (ns, k1)
            for loc_n in range(nl):
                node = dof[nodes[:, loc_n]]  # (ns, d)
                for comp, deriv, factor in ((a, b, 1.0), (b, a, 1.0)):
                    if comp >= d or deriv >= d:
                        continue
                    w = 0.5 * factor * dn[:, :, loc_n, deriv]  # (ns, k1)
                    cc = np.repeat(node[:, comp][:, None], k1, axis=1)
                    ok = cc >= 0
                    rows.append(r[ok])
                    cols.append(cc[ok])
                    vals.append(w[ok])
        # the macroscopic rates (Voigt, engineering shears)
        if kind == "plate":
            z = (cell.corners[es, :, 2] - self.zr) / self._length  # (ns, k1)
            for c, name in enumerate(rates):
                if name not in ("11", "22", "12"):
                    continue
                m = {"11": 0, "22": 1, "12": 2}[name]
                half = 0.5 if name == "12" else 1.0
                r = (point * nr + c).reshape(-1)
                rows += [r, r]
                cols += [np.full(r.size, nv + m), np.full(r.size, nv + 3 + m)]
                vals += [np.full(r.size, half), (half * z).reshape(-1)]
        elif kind == "beam":
            for m, name, lever in self._levers(es):
                r = (point * nr + rates.index(name)).reshape(-1)
                rows.append(r)
                cols.append(np.full(r.size, nv + m))
                vals.append((lever if name[0] == name[1] else 0.5 * lever).reshape(-1))
        else:
            for c, name in enumerate(rates):
                m = self.names.index(name)
                half = 0.5 if name[0] != name[1] else 1.0
                r = (point * nr + c).reshape(-1)
                rows.append(r)
                cols.append(np.full(r.size, nv + m))
                vals.append(np.full(r.size, half))
        rate = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(ns * k1 * nr, nv + nd))  # fmt: skip
        rate.sum_duplicates()
        # weights of the vertices: the measure of their element over (d + 1), per unit
        # measure of the cell
        weight = np.repeat(top.volume[es] / (k1 * self._measure), k1)
        self._kinematic = {"rate": rate, "weight": weight, "nv": nv, "nd": nd, "dof": dof,
                           "used": used, "nodes": nodes, "es": es}  # fmt: skip
        return self._kinematic

    def _kinematic_limit(self, s, free, fixed_rate=None):
        """The least power over the velocities: with ``fixed_rate`` the macroscopic rate
        given (the support function), else along ``s`` (``s . D = 1``, ``D = 0`` on the free
        components)."""
        prog = self._kinematic_program()
        cell, kind = self.cell, self.kind
        k1, nr = cell.dim + 1, len(_RATE[kind])
        rate, weight, nv, nd, es = prog["rate"], prog["weight"], prog["nv"], prog["nd"], prog["es"]
        nvd = nv + nd
        groups, nt = [], 0
        for p, criterion in self.criteria.items():
            sel = np.flatnonzero(cell.phase[es] == p) if criterion is not None else []
            if not len(sel):
                continue
            points = (sel[:, None] * k1 + np.arange(k1)).reshape(-1)
            sub = rate[(points[:, None] * nr + np.arange(nr)).reshape(-1)]
            groups.append((points, criterion, sub))
            nt += len(points) if isinstance(criterion, VonMises) else 0
        n = nvd + nt

        def pad(m):
            return sp.hstack([m, sp.csr_matrix((m.shape[0], nt))], format="csr")

        eqs, rhs, cones, dims = [], [], [], []
        q = np.zeros(n)
        t0 = nvd
        for points, criterion, sub in groups:
            trace, m, scale = _kinematic_cone(criterion, kind)
            scale /= self._scale
            cnt, width = len(points), m.shape[0]
            body = pad(_kron_rows(m, sub, nr))
            if isinstance(criterion, VonMises):  # (t, scale M d) in the cone, the power t
                if len(trace):
                    eqs.append(pad(_kron_rows(trace, sub, nr)))
                    rhs.append(np.zeros(eqs[-1].shape[0]))
                head = sp.csr_matrix((np.ones(cnt), (np.arange(cnt), t0 + np.arange(cnt))),
                                     shape=(cnt, n))  # fmt: skip
                cones.append(-_interleave(head, scale * body, width))
                q[t0 : t0 + cnt] = weight[points]
                t0 += cnt
            else:  # (trace d / (3 sqrt(2) alpha), M d) in the cone, the power scale trace d
                tr = _kron_rows(trace, sub, nr)
                cones.append(-_interleave(pad(tr / (3.0 * _SQ2 * criterion.alpha)), body, width))
                q[:nvd] += scale * np.asarray(tr.T @ weight[points]).reshape(-1)
            dims += [width + 1] * cnt
        if fixed_rate is not None:
            eqs.append(sp.csr_matrix((np.ones(nd), (np.arange(nd), nv + np.arange(nd))),
                                     shape=(nd, n)))  # fmt: skip
            rhs.append(np.asarray(fixed_rate, dtype=float))
        else:
            row = np.zeros(n)
            row[nv:nvd] = s
            eqs.append(sp.csr_matrix(row[None, :]))
            rhs.append(np.ones(1))
            fr = np.flatnonzero(free)
            if len(fr):
                eqs.append(sp.csr_matrix((np.ones(len(fr)), (np.arange(len(fr)), nv + fr)),
                                         shape=(len(fr), n)))  # fmt: skip
                rhs.append(np.zeros(len(fr)))
        eq = sp.vstack(eqs, format="csr")
        cone = sp.vstack(cones, format="csr")
        a = sp.vstack([eq, cone], format="csc")
        b = np.r_[np.concatenate(rhs), np.zeros(cone.shape[0])]
        x, status, info = self._solve(q, a, b, eq.shape[0], dims)
        return x, status, info, nv, nd

    # -- the public methods ------------------------------------------------------------

    def _solutions(self):
        """This analysis, then, if it has a second scale of the stresses, its copy with that one:
        made after the first is used, the copy has the programs that the first keeps."""
        yield self
        if self._again is not None:
            other = copy.copy(self)
            other._scale = self._again
            yield other

    def _warn_contrast(self):
        if self._contrast > 1e4:
            warnings.warn(
                f"limit analysis: strengths {self._contrast:.2g} times apart, the two bounds may "
                "be far from the limit",
                RuntimeWarning,
                stacklevel=3,
            )

    def strength(self, direction, *, free=(), bounds: str = "both") -> LimitLoad:
        """The limit factor of the cell along a direction of macroscopic stress
        (``{"11": 1.0}`` or one value per component of :data:`COMPONENTS`; the components
        not given are held at zero, those in ``free`` are left free): its static and
        kinematic bounds (``bounds``: ``"both"``, ``"static"`` or ``"kinematic"``),
        ``inf`` where the direction is unbounded (a dense cell of von Mises's phases under
        a mean pressure), as a :class:`LimitLoad` (its stresses in the units of the
        strengths; resultants per unit length for plates, those of its sections for a beam)."""
        if bounds not in ("both", "static", "kinematic"):
            raise ValueError(f"bounds: 'both', 'static' or 'kinematic', got {bounds!r}")
        s, free = self._direction(direction, free)
        self._warn_contrast()
        loads = [one._strength(s, free, bounds) for one in self._solutions()]
        # the better of each bound (nan: none), with its fields and its report
        low = max(loads, key=lambda one: (not math.isnan(one.lower), one.lower))
        up = min(loads, key=lambda one: (math.isnan(one.upper), one.upper))
        load = LimitLoad(self.names, s.copy(), low.lower, up.upper, low.stress, up.rate)
        for name, one, bound in (("static", low, low.lower), ("kinematic", up, up.upper)):
            if name in one.fields:
                load.fields[name] = one.fields[name]
            if name in one.info:
                load.info[name] = one.info[name]
                if math.isnan(bound):
                    status = one.info[name]["status"]
                    warnings.warn(f"limit analysis: the {name} program ended {status}",
                                  stacklevel=2)  # fmt: skip
        return load

    def _strength(self, s, free, bounds) -> LimitLoad:
        """:meth:`strength` with one scale of the stresses; nan if a program ended without it."""
        load = LimitLoad(self.names, s)
        s, size = _relative(s / self._units)
        if bounds in ("both", "static"):
            x, status, info = self._static_limit(s, free)
            load.info["static"] = info
            if status == "Solved" or status == "AlmostSolved":
                prog = self._static_program()
                load.lower = float(x[-1] * self._scale / size)
                load.stress = np.asarray(prog["means"] @ x[:-1]).reshape(-1) * self._scale
                load.stress[: len(self._units)] *= self._units
                load.fields["static"] = x[:-1] * self._scale
            elif "DualInfeasible" in status:
                load.lower = math.inf
                load.stress = np.where(s != 0, math.inf, 0.0)
        if bounds in ("both", "kinematic"):
            x, status, info, nv, nd = self._kinematic_limit(s, free)
            load.info["kinematic"] = info
            if status == "Solved" or status == "AlmostSolved":
                load.upper = float(self._power(x, nv, nd) * self._scale / size)
                load.rate = x[nv : nv + nd] / (size * self._units)
                load.fields["kinematic"] = x[:nv] * self._length / (size * self._units[0])
            elif "PrimalInfeasible" in status:
                load.upper = math.inf
        return load

    def _power(self, x, nv, nd) -> float:
        """The objective of a kinematic solution (relative to the scale of the strengths)."""
        prog = self._kinematic_program()
        cell, kind = self.cell, self.kind
        k1, nr = cell.dim + 1, len(_RATE[kind])
        es = prog["es"]
        rates = (prog["rate"] @ x[: nv + nd]).reshape(-1, nr)
        total = 0.0
        for p, criterion in self.criteria.items():
            if criterion is None:
                continue
            sel = np.flatnonzero(cell.phase[es] == p)
            if not len(sel):
                continue
            points = (sel[:, None] * k1 + np.arange(k1)).reshape(-1)
            trace, m, scale = _kinematic_cone(criterion, kind)
            r = rates[points]
            if isinstance(criterion, VonMises):
                pi = scale * np.linalg.norm(r @ m.T, axis=1)
            else:
                pi = scale * (r @ trace.T).reshape(-1)
            total += float(prog["weight"][points] @ pi)
        return total / self._scale

    def support(self, rate, *, bounds: str = "both") -> tuple[float, float]:
        """The macroscopic dissipation ``pi_hom(D)`` of a strain rate (Voigt, engineering
        shears; membrane rates and curvatures for plates; extension, twist and curvatures for
        beams): ``(lower, upper)``, the largest
        power ``S . D`` of the static fields and the least power of the velocities of
        mean rate ``D``. The domain lies in the half-space ``S . D <= upper``."""
        d_rate = np.asarray(
            [rate.get(nm, 0.0) for nm in self.names] if isinstance(rate, dict) else rate,
            dtype=float,
        ).reshape(-1)
        if len(d_rate) != len(self.names):
            raise ValueError(f"rate: {len(self.names)} components {self.names}")
        self._warn_contrast()
        found = [one._support(d_rate, bounds) for one in self._solutions()]
        lower, upper = zip(*found, strict=True)
        return float(np.fmax.reduce(lower)), float(np.fmin.reduce(upper))

    def _support(self, d_rate, bounds) -> tuple[float, float]:
        """:meth:`support` with one scale of the stresses; nan if a program ended without it."""
        d_rate, size = _relative(d_rate * self._units)
        lower = upper = math.nan
        if bounds in ("both", "static"):
            prog = self._static_program()
            means = prog["means"][: len(self.names)]
            a = sp.vstack([prog["eq"], prog["cone"]], format="csc")
            b = np.r_[np.zeros(prog["eq"].shape[0]), prog["h"] / self._scale]
            q = -np.asarray(means.T @ d_rate).reshape(-1)
            x, status, _ = self._solve(q, a, b, prog["eq"].shape[0], prog["dims"])
            if status in ("Solved", "AlmostSolved"):
                lower = float(-(q @ x) * self._scale * size)
            elif "DualInfeasible" in status:
                lower = math.inf
        if bounds in ("both", "kinematic"):
            x, status, _, nv, nd = self._kinematic_limit(None, None, fixed_rate=d_rate)
            if status in ("Solved", "AlmostSolved"):
                upper = float(self._power(x, nv, nd) * self._scale * size)
            elif "PrimalInfeasible" in status:
                upper = math.inf
        return lower, upper

    def domain(self, names=None, *, points: int = 12, bounds: str = "both") -> StrengthDomain:
        """The domain of strength in the plane of two components (``names``, the first two
        of :data:`COMPONENTS` by default; the others zero): its static and kinematic
        bounds along ``points`` rays evenly spaced over the full turn."""
        names = tuple(names) if names is not None else self.names[:2]
        if len(names) != 2 or len(set(names)) != 2 or not set(names) <= set(self.names):
            raise ValueError(f"names: two components among {self.names}, got {names}")
        angles = np.linspace(0.0, 2.0 * math.pi, int(points), endpoint=False)
        lower = np.full((len(angles), 2), math.nan)
        upper = np.full((len(angles), 2), math.nan)
        loads = []
        for i, a in enumerate(angles):
            u = np.array([math.cos(a), math.sin(a)])
            u[np.abs(u) < 1e-14] = 0.0
            load = self.strength({names[0]: u[0], names[1]: u[1]}, bounds=bounds)
            lower[i] = load.lower * u
            upper[i] = load.upper * u
            loads.append(load)
        return StrengthDomain(names, angles, lower, upper, loads)


# --- frames of struts ----------------------------------------------------------------------


def disk_interaction(points: int = 24):
    """The axial force and the bending moment that a solid circular section of a perfectly
    plastic material carries together, in ``n = N / Np`` and ``m = |M| / Mp`` (``Np = s pi
    r²``, ``Mp = 4 s r³ / 3``, ``s`` the yield stress): the plastic neutral axis at ``c r``
    from the centre (``c`` in [-1, 1]) bounds the domain at ``n = (2 (acos c - c sqrt(1 -
    c²)) - pi) / pi``, ``m = (1 - c²)^(3/2)``, its outward normal ``(-pi c, 4/3)``.
    Returns ``(inner, outer)``, two lists of facets ``(a, b, c)`` (``a n + b m <= c``): the
    polygon through ``points + 1`` points of the boundary (inside the domain, which is
    convex) and the tangents at the same points (outside it), with ``|n| <= 1``."""
    c = -np.cos(np.pi * np.arange(points + 1) / points)  # from tension (c = -1) to compression
    n = (2.0 * (np.arccos(c) - c * np.sqrt(1.0 - c * c)) - np.pi) / np.pi
    m = (1.0 - c * c) ** 1.5
    inner = []
    for k in range(points):
        a, b = m[k + 1] - m[k], -(n[k + 1] - n[k])
        if b < 0:
            a, b = -a, -b
        inner.append((a, b, a * n[k] + b * m[k]))
    outer = [(-np.pi * ck, 4.0 / 3.0, -np.pi * ck * nk + 4.0 / 3.0 * mk)
             for ck, nk, mk in zip(c[1:-1], n[1:-1], m[1:-1], strict=True)]  # fmt: skip
    outer += [(1.0, 0.0, 1.0), (-1.0, 0.0, 1.0)]
    return [tuple(map(float, f)) for f in inner], [tuple(map(float, f)) for f in outer]


class FrameLimitAnalysis:
    """The limit analysis of a periodic frame of struts (:class:`~morphogen.homogenization.
    frames.Frame` in the plane, :class:`~morphogen.homogenization.frames.SpaceFrame` in
    space) whose struts are rigid and perfectly plastic of yield stress ``strength`` (one
    value, or one per strut).

    Without loads along them, a strut carries a constant axial force ``N`` (and torque
    ``T`` in space) and a moment linear along it, so that the convex domain of its section
    holds along the whole strut when it holds at its two ends: the static program over the
    forces of the struts in equilibrium at every node (periodic) is exact for the frame,
    its macroscopic stress the virial ``(1/|Y|) sum sym(F ⊗ l)`` of the forces ``F``
    transmitted along the struts ``l``. The bounds come from the domain of the section:

    * ``section="rectangular"`` (walls of the plane, :meth:`Frame.lattice_of`, their
      thickness from ``EI`` and ``EA``): the domain ``(N/Np)² + |M|/Mp <= 1`` (``Np = s
      A``, ``Mp = s A t / 4``) is exact and a second-order cone: ``lower = upper``;
    * ``section="circular"`` (rods, :meth:`Frame.from_framework`, and the struts of space
      frames, of radius ``sqrt(A / pi)``): the domain of ``N`` and ``|M|`` of the disk
      (:func:`disk_interaction`) is bracketed by two polygons of ``points`` sides, and the
      torque ``|T| <= Tp = 2 pi r³ s / (3 sqrt 3)`` joins it inside by the convex hull
      ``(n, m) in (1 - |t|) G`` (the static bound, ``lower``) and outside by ``|t| <= 1``
      (the static program over the larger domain, ``upper``).

    Shear forces do not enter the domain (slender struts)."""

    def __init__(self, frame, strength, *, section: str | None = None, points: int = 24,
                 tol: float = 1e-8, threads: int = 1, max_iter: int = 200):  # fmt: skip
        d = frame.nodes.shape[1]
        if d not in (2, 3):
            raise ValueError("FrameLimitAnalysis: a frame of the plane or of space")
        self.frame, self.dim = frame, d
        section = section or ("rectangular" if d == 2 else "circular")
        if section not in ("rectangular", "circular") or (d == 3 and section != "circular"):
            raise ValueError("section: 'rectangular' (plane frames) or 'circular'")
        self.section = section
        m = len(frame.beams)
        self.yield_stress = np.broadcast_to(np.asarray(strength, dtype=float), (m,)).copy()
        if np.any(self.yield_stress <= 0):
            raise ValueError("strength: positive yield stresses")
        if frame.area is None:
            raise ValueError("FrameLimitAnalysis: a frame with the areas of its struts")
        area = np.asarray(frame.area, dtype=float)
        young = np.asarray(frame.axial, dtype=float) / area
        inertia = np.asarray(frame.bending, dtype=float) / young
        self.np_ = self.yield_stress * area
        if section == "rectangular":
            t = np.sqrt(12.0 * inertia / area)
            self.mp = self.yield_stress * area * t / 4.0
            self.tp = None
        else:
            r = np.sqrt(area / np.pi)
            self.mp = 4.0 / 3.0 * self.yield_stress * r**3
            self.tp = 2.0 * np.pi * r**3 * self.yield_stress / (3.0 * _SQ3)
        self.points = int(points)
        self.tol, self.threads, self.max_iter = float(tol), int(threads), int(max_iter)
        self.names = COMPONENTS["strain"] if d == 2 else COMPONENTS["3d"]
        # the lengths of the programs are relative to the longest period, their forces to the
        # largest axial strength; the unit of the macroscopic stress follows
        self._length = float(np.linalg.norm(frame.lattice, axis=0).max())
        self._force = float(self.np_.max())
        self._scale = self._force / self._length ** (d - 1)
        self._equalities = None

    _solve = LimitAnalysis._solve
    _direction = LimitAnalysis._direction

    def _frames(self):
        """The unit vector of each strut and an orthonormal basis of its section."""
        vec = self.frame.vectors() / self._length
        length = np.linalg.norm(vec, axis=1)
        t = vec / length[:, None]
        if self.dim == 2:
            return t, np.column_stack([-t[:, 1], t[:, 0]]), None, length
        helper = np.where(np.abs(t[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        e1 = np.cross(t, helper)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(t, e1)
        return t, e1, e2, length

    def _equality_rows(self):
        """The equilibrium of the nodes (forces then moments; the forces of one node of each
        connected part of the frame dropped, they follow from the others) and the rows of
        the macroscopic stress, over the unknowns of the struts: ``(N, Mb, Ma)`` in the
        plane, ``(N, V1, V2, Cb)`` in space."""
        if self._equalities is not None:
            return self._equalities
        frame, d = self.frame, self.dim
        t, e1, e2, length = self._frames()
        m = len(frame.beams)
        a_end, b_end = frame.beams[:, 0], frame.beams[:, 1]
        nn = len(frame.nodes)
        rows, cols, vals = [], [], []
        k = np.arange(m)
        volume = abs(np.linalg.det(frame.lattice / self._length))
        if d == 2:
            nu = 3  # N, Mb, Ma; V = -(Ma + Mb) / L, F_b = N t + V n
            n_vec = e1
            for comp in range(2):
                for node, sign in ((b_end, 1.0), (a_end, -1.0)):
                    r = node * 3 + comp
                    rows += [r, r, r]
                    cols += [k * nu, k * nu + 1, k * nu + 2]
                    vals += [sign * t[:, comp], -sign * n_vec[:, comp] / length,
                             -sign * n_vec[:, comp] / length]  # fmt: skip
            rows += [a_end * 3 + 2, b_end * 3 + 2]
            cols += [k * nu + 2, k * nu + 1]
            vals += [np.ones(m), np.ones(m)]
            macro = []
            for i, j in ((0, 0), (1, 1), (0, 1)):
                coef_n = length * t[:, i] * t[:, j] / volume
                coef_v = length * 0.5 * (n_vec[:, i] * t[:, j] + n_vec[:, j] * t[:, i]) / volume
                row = np.zeros(nu * m)
                row[k * nu] = coef_n
                row[k * nu + 1] = -coef_v / length
                row[k * nu + 2] = -coef_v / length
                macro.append(row)
            per_node = 3
        else:
            nu = 6  # N, V1, V2, Cb (3); F_b = N t + V1 e1 + V2 e2, C_a = -C_b - l x F_b
            for comp in range(3):
                for node, sign in ((b_end, 1.0), (a_end, -1.0)):
                    r = node * 6 + comp
                    rows += [r, r, r]
                    cols += [k * nu, k * nu + 1, k * nu + 2]
                    vals += [sign * t[:, comp], sign * e1[:, comp], sign * e2[:, comp]]
                # moments: + C_b at b, + C_a = -C_b - L (V1 e2 - V2 e1) at a
                rows += [b_end * 6 + 3 + comp, a_end * 6 + 3 + comp]
                cols += [k * nu + 3 + comp, k * nu + 3 + comp]
                vals += [np.ones(m), -np.ones(m)]
                rows += [a_end * 6 + 3 + comp, a_end * 6 + 3 + comp]
                cols += [k * nu + 1, k * nu + 2]
                vals += [-length * e2[:, comp], length * e1[:, comp]]
            macro = []
            for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)):
                row = np.zeros(nu * m)
                row[k * nu] = length * t[:, i] * t[:, j] / volume
                row[k * nu + 1] = length * 0.5 * (e1[:, i] * t[:, j] + e1[:, j] * t[:, i]) / volume
                row[k * nu + 2] = length * 0.5 * (e2[:, i] * t[:, j] + e2[:, j] * t[:, i]) / volume
                macro.append(row)
            per_node = 6
        eq = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(nn * per_node, nu * m))  # fmt: skip
        # the forces of one node of each connected part follow from the others
        graph = sp.csr_matrix((np.ones(m), (a_end, b_end)), shape=(nn, nn))
        _, label = connected_components(graph, directed=False)
        _, first = np.unique(label, return_index=True)
        drop = (first[:, None] * per_node + np.arange(d)).reshape(-1)
        keep = np.setdiff1d(np.arange(nn * per_node), drop)
        self._equalities = {"eq": eq[keep], "macro": np.array(macro), "nu": nu, "t": t,
                            "e1": e1, "e2": e2, "length": length}  # fmt: skip
        return self._equalities

    def _cones(self, which: str, n_var: int):
        """The rows ``s = b - A x`` of the domains of the sections at both ends of every
        strut (``which``: ``"lower"``, the inner domain, or ``"upper"``, the outer one):
        ``(A, b)`` of the nonnegative rows, then of the three-dimensional cones, a cone of
        each facet of the domain at each end of each strut."""
        eqs = self._equality_rows()
        frame, d, nu = self.frame, self.dim, eqs["nu"]
        m = len(frame.beams)
        k = np.arange(m)
        np_, mp = self.np_ / self._force, self.mp / (self._force * self._length)
        lin_rows, lin_b, cones, cone_b = [], [], [], []

        def row(entries):  # a row per strut from (columns, values) pairs
            rr = np.concatenate([k for _ in entries])
            cc = np.concatenate([np.asarray(c) for c, _ in entries])
            vv = np.concatenate([np.broadcast_to(np.asarray(v, float), (m,)) for _, v in entries])
            return sp.csr_matrix((vv, (rr, cc)), shape=(m, n_var))

        def cone(head, h, body1, body2):  # the cone (b0 - A0 x, -A1 x, -A2 x) of each strut
            cones.append(_cone3(row(head), row(body1), row(body2)))
            cone_b.append(np.column_stack([np.full(m, h), np.zeros(m), np.zeros(m)]).reshape(-1))

        if d == 2:
            n_col, ends = k * nu, (k * nu + 1, k * nu + 2)
            if self.section == "rectangular":  # n² <= 1 - s m: (2 - s m, 2 n, -s m) in the cone
                for mcol in ends:
                    for sign in (1.0, -1.0):
                        cone([(mcol, sign / mp)], 2.0, [(n_col, -2.0 / np_)], [(mcol, sign / mp)])
            else:
                inner, outer = disk_interaction(self.points)
                for mcol in ends:
                    for a, b, c in inner if which == "lower" else outer:
                        for sign in (1.0, -1.0) if b > 0 else (1.0,):
                            lin_rows.append(row([(n_col, a / np_), (mcol, sign * b / mp)]))
                            lin_b.append(np.full(m, c))
        else:
            n_col = k * nu
            inner, outer = disk_interaction(self.points)
            tp = self.tp / (self._force * self._length)
            t, e1, e2, length = eqs["t"], eqs["e1"], eqs["e2"], eqs["length"]
            cb = [k * nu + 3 + i for i in range(3)]
            v1, v2 = k * nu + 1, k * nu + 2

            def moment(end, axis, factor):  # the bending moment of an end about e1 or e2
                e = e1 if axis == 0 else e2
                out = [(cb[i], factor * e[:, i]) for i in range(3)]
                if end == "b":
                    return out
                out = [(c, -v) for c, v in out]  # M_a = -M_b + (L V2, -L V1)
                return out + ([(v2, factor * length)] if axis == 0 else [(v1, -factor * length)])

            torque = [(cb[i], t[:, i] / tp) for i in range(3)]
            minus = [(c, -v) for c, v in torque]
            if which == "lower":  # |T| / Tp <= tau <= 1, (n, |m|) in (1 - tau) G_inner
                tau = n_var - m + k
                lin_rows += [row([*torque, (tau, -1.0)]), row([*minus, (tau, -1.0)]),
                             row([(tau, 1.0)])]  # fmt: skip
                lin_b += [np.zeros(m), np.zeros(m), np.ones(m)]
                for a, b, c in inner:
                    for end in ("a", "b"):
                        head = [(n_col, a / np_), (tau, c)]
                        if b == 0:
                            lin_rows.append(row(head))
                            lin_b.append(np.full(m, c))
                        else:
                            cone(head, c, moment(end, 0, -b / mp), moment(end, 1, -b / mp))
            else:  # |T| <= Tp, (n, |m|) in G_outer
                lin_rows += [row(torque), row(minus)]
                lin_b += [np.ones(m), np.ones(m)]
                for a, b, c in outer:
                    for end in ("a", "b"):
                        head = [(n_col, a / np_)]
                        if b == 0:
                            lin_rows.append(row(head))
                            lin_b.append(np.full(m, c))
                        else:
                            cone(head, c, moment(end, 0, -b / mp), moment(end, 1, -b / mp))
        lin = sp.vstack(lin_rows, format="csr") if lin_rows else sp.csr_matrix((0, n_var))
        lb = np.concatenate(lin_b) if lin_b else np.zeros(0)
        soc = sp.vstack(cones, format="csr") if cones else sp.csr_matrix((0, n_var))
        sb = np.concatenate(cone_b) if cone_b else np.zeros(0)
        return lin, lb, soc, sb, [3] * (soc.shape[0] // 3)

    def strength(self, direction, *, free=()) -> LimitLoad:
        """The limit factor of the frame along a direction of macroscopic stress (as
        :meth:`LimitAnalysis.strength`): ``lower`` the static program over the inner domain
        of the sections, ``upper`` over the outer one (the same for rectangular walls)."""
        s, free = self._direction(direction, free)
        eqs = self._equality_rows()
        m, nu = len(self.frame.beams), eqs["nu"]
        load = LimitLoad(self.names, s.copy())
        s, size = _relative(s)
        whiches = ("lower",) if self.section == "rectangular" else ("lower", "upper")
        for which in whiches:
            extra = m if (which == "lower" and self.dim == 3) else 0  # the torques' tau
            n_var = nu * m + extra + 1
            ctrl = np.flatnonzero(~free)
            pad = sp.csr_matrix((eqs["eq"].shape[0], extra + 1))
            eq = sp.hstack([eqs["eq"], pad], format="csr")
            macro = np.hstack([eqs["macro"][ctrl], np.zeros((len(ctrl), extra)),
                               -s[ctrl][:, None]])  # fmt: skip
            eq = sp.vstack([eq, sp.csr_matrix(macro)], format="csr")
            lin, lb, soc, sb, dims = self._cones(which, n_var - 1)
            lin = sp.hstack([lin, sp.csr_matrix((lin.shape[0], 1))], format="csr")
            soc = sp.hstack([soc, sp.csr_matrix((soc.shape[0], 1))], format="csr")
            a = sp.vstack([eq, lin, soc], format="csc")
            b = np.r_[np.zeros(eq.shape[0]), lb, sb]
            q = np.zeros(n_var)
            q[-1] = -1.0
            x, status, info = _largest_factor(self._solve_frame, q, a, b, eq.shape[0],
                                              lin.shape[0], dims)  # fmt: skip
            load.info[which] = info
            if status in ("Solved", "AlmostSolved"):
                value = float(x[-1] * self._scale / size)
                stress = eqs["macro"] @ x[: nu * m] * self._scale
            elif "DualInfeasible" in status:
                value, stress = math.inf, np.where(s != 0, math.inf, 0.0)
            else:
                warnings.warn(f"frame limit analysis: the program ended {status}", stacklevel=2)
                value, stress = math.nan, None
            if which == "lower":
                load.lower, load.stress = value, stress
                load.fields["forces"] = x[: nu * m].reshape(m, nu) * self._force
                load.fields["forces"][:, 2 * self.dim - 3 :] *= self._length  # the moments
            else:
                load.upper = value
        if self.section == "rectangular":
            load.upper = load.lower
        return load

    def _solve_frame(self, q, a, b, n_zero, n_lin, dims):
        clarabel = _clarabel()
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = self.tol
        settings.max_iter = self.max_iter
        settings.direct_solve_method = "faer"
        settings.max_threads = self.threads
        cones = [clarabel.ZeroConeT(n_zero)] if n_zero else []
        if n_lin:
            cones.append(clarabel.NonnegativeConeT(n_lin))
        cones += [clarabel.SecondOrderConeT(w) for w in dims]
        n = len(q)
        start = time.perf_counter()
        p = sp.csc_matrix((n, n))
        q, b = np.asarray(q, float), np.asarray(b, float)
        sol = clarabel.DefaultSolver(p, q, sp.csc_matrix(a), b, cones, settings).solve()
        status, x = str(sol.status), np.asarray(sol.x)
        info = {"status": status, "iterations": int(sol.iterations),
                "time": time.perf_counter() - start}  # fmt: skip
        return x, _accepted(status, a, b, x, n_zero, n_lin, dims, info), info

    def domain(self, names=None, *, points: int = 12) -> StrengthDomain:
        """The domain of strength in the plane of two components, as
        :meth:`LimitAnalysis.domain`."""
        names = tuple(names) if names is not None else self.names[:2]
        if len(names) != 2 or len(set(names)) != 2 or not set(names) <= set(self.names):
            raise ValueError(f"names: two components among {self.names}, got {names}")
        angles = np.linspace(0.0, 2.0 * math.pi, int(points), endpoint=False)
        lower = np.full((len(angles), 2), math.nan)
        upper = np.full((len(angles), 2), math.nan)
        loads = []
        for i, a in enumerate(angles):
            u = np.array([math.cos(a), math.sin(a)])
            u[np.abs(u) < 1e-14] = 0.0
            load = self.strength({names[0]: u[0], names[1]: u[1]})
            lower[i], upper[i] = load.lower * u, load.upper * u
            loads.append(load)
        return StrengthDomain(names, angles, lower, upper, loads)


def _cone3(head: sp.csr_matrix, r1: sp.csr_matrix, r2: sp.csr_matrix) -> sp.csr_matrix:
    """The rows of three-dimensional cones, one per strut: its head row, then its two."""
    m = head.shape[0]
    stacked = sp.vstack([head, r1, r2], format="csr")
    order = (np.arange(3)[None, :] * m + np.arange(m)[:, None]).reshape(-1)
    return stacked[order]
