"""A soft sheet with holes: its rubber, its quadratic triangles, the edges that touch and
the rigid rods that press on it (theory notes, §422 and §423).

:class:`Rubber` is the neo-Hookean solid of the sheet, by its Young's modulus and Poisson's
ratio, in one of three states across the thickness (:data:`PLANES`):

* ``"stress"``: a thin sheet, free across its thickness, exactly incompressible,
  ``psi = mu/2 (I + 1/J² - 3)``, ``I = F:F`` and ``J = det F`` in the plane;
* ``"strain"``: a thick slab, held across its thickness, nearly incompressible,
  ``psi = mu/2 (J^(-2/3) (I + 1) - 3) + K/2 (J - 1)²``;
* ``"generalized"``: a thick slab whose faces stay plane and are free of any resultant: one
  stretch across the thickness, the same everywhere, is an unknown of the problem.

:class:`SoftSheet` is the sheet: six-node triangles on a mesh of
:func:`morphogen.kirigami.mesh.mesh_sheet` (or any triangles), curved along the circles of
its holes, each triangle cut in three at its centroid for a nearly incompressible solid
(on such meshes quadratic displacements do not lock: Arnold & Qin 1992, Scott & Vogelius
1985), its boundary as closed rings of edges, its :class:`Rod` rods. With ``touch``
(:class:`Touch`) the edges of a ring press on each other where they meet: a hole that
closes carries a load.

Lengths in mm, stresses in MPa; the energies and forces are those of the thickness of the
rubber (N, mJ), or per mm of thickness with the default of 1 mm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.snapping import kernels

__all__ = ["PLANES", "Rod", "Rubber", "SoftSheet", "Touch"]

#: The states of a sheet across its thickness
PLANES = ("stress", "strain", "generalized")

# The rule of degree 2 inside the triangle: exact for the stiffness of straight quadratic
# triangles, whose gradients are linear
_QP = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
_QW = np.full(3, 1.0 / 3.0)
_LOCAL = np.array([[1, 2], [2, 0], [0, 1]])  # the edge opposite to each vertex


@dataclass(frozen=True)
class Rubber:
    """The neo-Hookean rubber of a sheet: Young's modulus ``young`` (MPa) and Poisson's
    ratio ``poisson`` at rest, the state across the thickness ``plane`` (:data:`PLANES`) and
    the ``thickness`` (mm). In plane stress the solid is incompressible (``poisson`` 1/2);
    otherwise its bulk modulus is ``young / 3 (1 - 2 poisson)`` (0.499 by default, that of
    the simulations of Florijn et al. 2016)."""

    young: float = 0.22
    poisson: float | None = None
    plane: str = "strain"
    thickness: float = 1.0

    def __post_init__(self) -> None:
        if self.plane not in PLANES:
            raise ValueError(f"plane: one of {', '.join(PLANES)}")
        if self.young <= 0.0 or self.thickness <= 0.0:
            raise ValueError("a rubber needs a positive modulus and a positive thickness")
        nu = self.poisson
        if self.plane == "stress":
            if nu is not None and nu != 0.5:
                raise ValueError("the plane-stress rubber is incompressible: poisson = 0.5")
        elif nu is not None and not 0.0 <= nu < 0.5:
            raise ValueError("0 <= poisson < 1/2 in plane strain (0.499: nearly incompressible)")

    @property
    def ratio(self) -> float:
        """Poisson's ratio."""
        if self.poisson is not None:
            return float(self.poisson)
        return 0.5 if self.plane == "stress" else 0.499

    @property
    def shear(self) -> float:
        """The shear modulus at rest (MPa)."""
        return self.young / (2.0 * (1.0 + self.ratio))

    @property
    def bulk(self) -> float:
        """The bulk modulus (MPa; infinite in plane stress)."""
        nu = self.ratio
        return math.inf if nu >= 0.5 else self.young / (3.0 * (1.0 - 2.0 * nu))


@dataclass(frozen=True)
class Touch:
    """The contact of the edges of a hole (or of the outline) with one another, without
    friction: two edges press on each other below the distance ``skin`` (mm), with the
    pressure ``stiffness`` (MPa/mm; by default 20 times Young's modulus over the skin) times
    their approach, reached smoothly over half the skin. ``apart``: the distance along the
    edge at rest (mm) within which two places of it do not see each other (four skins by
    default; nor do two segments of the mesh side by side): an edge pressed along itself,
    as at the ends of a hole that closes, folds into a crease, which closes to that distance
    from its tip."""

    skin: float = 0.05
    stiffness: float | None = None
    apart: float | None = None

    def __post_init__(self) -> None:
        if self.skin <= 0.0 or (self.stiffness is not None and self.stiffness <= 0.0):
            raise ValueError("touch: a positive skin and a positive stiffness")
        if self.apart is not None and self.apart <= self.skin:
            raise ValueError("touch: apart must exceed the skin")

    def pressure(self, young: float) -> float:
        """The stiffness (MPa/mm) on a rubber of Young's modulus ``young``."""
        return 20.0 * young / self.skin if self.stiffness is None else float(self.stiffness)


@dataclass(frozen=True)
class Rod:
    """A rigid rod across the sheet, a circle of ``diameter`` (mm) at ``centre`` at rest,
    that presses without friction on the edges that it meets, by the law of the edges that
    touch (``skin``, mm; ``stiffness``, MPa/mm). Its two displacements are degrees of
    freedom of the sheet (:meth:`SoftSheet.rod_dofs`), held, moved or free; ``glued``: tied
    to the point of the edge that it faces at rest by a spring of that many N/mm per mm of
    thickness, along the edge as across it."""

    centre: tuple[float, float]
    diameter: float = 1.2
    skin: float = 0.05
    stiffness: float = 100.0
    glued: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < 2.0 * self.skin < self.diameter or self.stiffness <= 0.0:
            raise ValueError("a rod: a diameter above two skins and a positive stiffness")


@dataclass(eq=False)
class _Quadratic:
    """The six-node triangles of a mesh: ``coords`` (vertices, then middles of the edges),
    ``tri`` (``m x 6``), the vertices ``n``, the pairs of vertices of the ``edges``."""

    coords: np.ndarray
    tri: np.ndarray
    n: int
    edges: np.ndarray
    lookup: dict = field(repr=False, default_factory=dict)


def _quadratic(nodes: np.ndarray, tris: np.ndarray) -> _Quadratic:
    p = nodes[tris]
    cross = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (
        p[:, 2, 0] - p[:, 0, 0]
    )
    tris = np.where((cross < 0.0)[:, None], tris[:, [0, 2, 1]], tris)
    n, m = len(nodes), len(tris)
    pairs = np.sort(tris[:, _LOCAL].reshape(-1, 2), axis=1)
    keys = pairs[:, 0] * n + pairs[:, 1]
    unique, inverse = np.unique(keys, return_inverse=True)
    edges = np.column_stack([unique // n, unique % n])
    tri = np.concatenate([tris, n + inverse.reshape(m, 3)], axis=1)
    coords = np.concatenate([nodes, 0.5 * (nodes[edges[:, 0]] + nodes[edges[:, 1]])])
    return _Quadratic(coords, tri, n, edges, {int(k): n + i for i, k in enumerate(unique)})


def _split_at_centroids(nodes: np.ndarray, tris: np.ndarray):
    """Each triangle cut in three at its centroid."""
    centres = nodes[tris].mean(axis=1)
    c = len(nodes) + np.arange(len(tris))
    parts = [np.column_stack([tris[:, a], tris[:, b], c]) for a, b in ((0, 1), (1, 2), (2, 0))]
    return np.concatenate([nodes, centres]), np.concatenate(parts)


def _blocks(q: _Quadratic, whole: int) -> np.ndarray:
    """The ten nodes of each triangle that was cut at its centroid (the vertices from
    ``whole`` on): the six of its sides, then the four inside (``m x 10``)."""
    third = len(q.tri) // 3
    nodes = np.sort(np.concatenate([q.tri[k * third : (k + 1) * third] for k in range(3)], 1), 1)
    first = np.column_stack([np.ones(third, bool), nodes[:, 1:] != nodes[:, :-1]])
    nodes = nodes[first].reshape(third, 10)
    inner = np.zeros(len(q.coords), bool)
    inner[whole : q.n] = True
    inner[q.n :] = q.edges[:, 1] >= whole
    return np.take_along_axis(nodes, np.argsort(inner[nodes], axis=1, kind="stable"), axis=1)


def _gradients(coords: np.ndarray, tri: np.ndarray):
    """The gradients of the six functions at the points of the rule (``m x 3 x 6 x 2``) and
    the weights (``m x 3``) of triangles whose edges may be curved."""
    dn = np.zeros((len(_QP), 6, 2))  # in the barycentric coordinates 1 and 2
    dl = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    for q, b in enumerate(_QP):
        for i in range(3):
            dn[q, i] = (4.0 * b[i] - 1.0) * dl[i]
        for k, (i, j) in enumerate(_LOCAL):
            dn[q, 3 + k] = 4.0 * (b[i] * dl[j] + b[j] * dl[i])
    jac = np.einsum("mai,qaj->mqij", coords[tri], dn)
    det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    if np.any(det <= 0.0):
        raise ValueError("a triangle of the sheet is folded by its curved edge: a finer mesh")
    grads = np.einsum("qaj,mqji->mqai", dn, np.linalg.inv(jac))
    return grads, 0.5 * det * _QW


def _rings(edges: np.ndarray, tris: np.ndarray) -> list[np.ndarray]:
    """The closed rings of the boundary: their vertices in turn, the material on the left."""
    directed = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    n = int(tris.max()) + 1
    keys = directed[:, 0] * n + directed[:, 1]
    back = directed[:, 1] * n + directed[:, 0]
    free = directed[~np.isin(keys, back)]
    after: dict[int, list[int]] = {}
    for a, b in free:
        after.setdefault(int(a), []).append(int(b))
    if any(len(v) > 1 for v in after.values()):
        raise ValueError("two edges of the sheet meet at one point: separate them")
    rings, left = [], {a: v[0] for a, v in after.items()}
    while left:
        first = min(left)
        ring, a = [first], left.pop(first)
        while a != first:
            ring.append(a)
            a = left.pop(a)
        rings.append(np.array(ring))
    return rings


class SoftSheet:
    """A soft sheet (see the module): ``mesh`` a
    :class:`~morphogen.kirigami.mesh.SheetMesh`, or a pair of the vertices (``n x 2``, mm)
    and the triangles (``m x 3``); ``rubber`` its :class:`Rubber`; ``circles`` the circles
    ``(x, y, radius)`` whose edges are curved; ``touch`` the contact of the edges with one
    another (:class:`Touch`; True: its defaults; None: the edges pass through each other,
    which :meth:`crossings` counts); ``rods`` its :class:`Rod` rods; ``split``: each triangle
    cut in three (by default for the nearly incompressible solids).

    Its degrees of freedom: the displacements of the nodes along x, then along y, those of
    the rods (x and y of each), and the strain across the thickness of a sheet in
    generalized plane strain."""

    def __init__(self, mesh, rubber: Rubber | None = None, *, circles=(), touch=True, rods=(),
                 split: bool | None = None):  # fmt: skip
        self.rubber = rubber = Rubber() if rubber is None else rubber
        if hasattr(mesh, "triangles"):
            nodes, tris = np.asarray(mesh.nodes, float), np.asarray(mesh.triangles, np.int64)
        else:
            nodes, tris = np.asarray(mesh[0], float), np.asarray(mesh[1], np.int64)
        if split is None:
            split = rubber.ratio > 0.45 and rubber.plane != "stress"
        on = []  # the edges along each circle: their vertices, brought onto it
        nodes = nodes.copy()
        for x, y, radius in circles:
            # the vertices on the circle, or on a chord of it that the mesh divided
            ray = nodes - (x, y)
            away = np.hypot(*ray.T) / radius
            on.append((away < 1.0 + 1e-6) & (away > 0.95))
            nodes[on[-1]] = (x, y) + ray[on[-1]] * (radius / np.hypot(*ray[on[-1]].T))[:, None]
        whole = len(nodes)
        if split:
            nodes, tris = _split_at_centroids(nodes, tris)
        q = _quadratic(nodes, tris)
        #: the nodes of each triangle cut in three: the six of its sides, then the four inside
        self.blocks = _blocks(q, whole) if split else None
        self.n_vertices, self.triangles, self.coords = q.n, q.tri, q.coords
        rings = _rings(q.edges, q.tri[:, :3])
        for ring in rings:  # the middles of these edges
            nxt = np.roll(ring, -1)
            mid = np.array([q.lookup[int(min(a, b)) * q.n + int(max(a, b))]
                            for a, b in zip(ring, nxt, strict=True)])  # fmt: skip
            for (x, y, radius), chosen in zip(circles, on, strict=True):
                inside = ring < len(chosen)
                here = np.where(inside, chosen[np.minimum(ring, len(chosen) - 1)], False)
                k = mid[here & np.roll(here, -1)]
                ray = q.coords[k] - (x, y)
                q.coords[k] = (x, y) + ray * (radius / np.hypot(*ray.T))[:, None]
        #: the rings of the boundary: the nodes of each in turn (vertices and middles)
        self.rings = []
        for ring in rings:
            nxt = np.roll(ring, -1)
            mid = [q.lookup[int(min(a, b)) * q.n + int(max(a, b))]
                   for a, b in zip(ring, nxt, strict=True)]  # fmt: skip
            self.rings.append(np.column_stack([ring, mid]).ravel().astype(np.int64))
        self._ring = np.concatenate(self.rings)
        self._start = np.cumsum([0] + [len(r) for r in self.rings]).astype(np.int64)
        arcs = []
        for ring in self.rings:
            step = np.hypot(*(q.coords[np.roll(ring, -1)] - q.coords[ring]).T)
            arcs.append(np.concatenate([[0.0], np.cumsum(step)]))
        self._arc = np.concatenate(arcs)
        self.n = len(q.coords)
        self.grads, self.weights = _gradients(q.coords, q.tri)
        self.weights = self.weights * rubber.thickness
        self.rods = tuple(rods)
        self.touch = Touch() if touch is True else (touch or None)
        self.n_dofs = 2 * self.n + 2 * len(self.rods) + (rubber.plane == "generalized")
        self._kind = PLANES.index(rubber.plane)
        self._bulk = rubber.bulk if rubber.plane != "stress" else 0.0
        self._glue = [self._faced(rod) if rod.glued > 0.0 else -1 for rod in self.rods]
        if self.touch is not None:
            self._check_touch()

    # -- the geometry ------------------------------------------------------------------------

    @property
    def area(self) -> float:
        """The area of the sheet at rest (mm²)."""
        return float(self.weights.sum() / self.rubber.thickness)

    def nodes(self, where) -> np.ndarray:
        """The nodes of the boundary where ``where(x, y)`` is true (at rest, mm)."""
        x, y = self.coords[self._ring].T
        found = np.broadcast_to(np.asarray(where(x, y), dtype=bool), x.shape)
        return np.unique(self._ring[found])

    def bottom(self) -> np.ndarray:
        """The nodes of the lower side."""
        low = self.coords[:, 1].min()
        return self.nodes(lambda x, y: y <= low + 1e-9 * max(1.0, abs(low)))

    def top(self) -> np.ndarray:
        """The nodes of the upper side."""
        high = self.coords[:, 1].max()
        return self.nodes(lambda x, y: y >= high - 1e-9 * max(1.0, abs(high)))

    def ring_at(self, x: float, y: float) -> int:
        """The hole (the index of its ring) around the point ``(x, y)`` at rest: that of the
        smallest ring that holds it; -1 if none does."""
        best, area = -1, math.inf
        for k, ring in enumerate(self.rings):
            p = self.coords[ring] - (x, y)
            q = np.roll(p, -1, axis=0)
            cross = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
            turn = np.arctan2(cross, np.einsum("ij,ij->i", p, q)).sum()
            size = abs(0.5 * cross.sum())
            if abs(turn) > math.pi and size < area:
                best, area = k, size
        return best

    def rod_dofs(self, rod: int) -> tuple[int, int]:
        """The degrees of freedom of a rod: its displacements along x and y."""
        first = 2 * self.n + 2 * int(rod)
        return first, first + 1

    def _faced(self, rod: Rod) -> int:
        """The node of the edges that a rod faces at rest: the nearest."""
        d = np.hypot(*(self.coords[self._ring] - np.asarray(rod.centre)).T)
        return int(self._ring[np.argmin(d)])

    def _apart(self) -> float:
        t = self.touch
        return 4.0 * t.skin if t.apart is None else float(t.apart)

    def _check_touch(self) -> None:
        near = np.zeros(1)
        x, y = self.coords.T.copy()
        skin = self.touch.skin
        pairs = kernels.facing_pairs(x, y, self._ring, self._start, self._arc, skin,
                                     self._apart(), near)  # fmt: skip
        if len(pairs):
            raise ValueError(
                f"touch: two edges of the sheet lie {near[0]:.3g} mm apart at rest, within "
                f"the skin ({skin:g} mm): a thinner skin, or a longer distance `apart`"
            )

    def positions(self, u: np.ndarray) -> np.ndarray:
        """The positions of the nodes (``n x 2``, mm) under the displacements ``u``."""
        return self.coords + np.column_stack([u[: self.n], u[self.n : 2 * self.n]])

    def crossings(self, u: np.ndarray) -> int:
        """How many times the edges of the sheet cross one another (the tips of the creases,
        within the distance ``apart`` of the contact, left out)."""
        x, y = np.ascontiguousarray(self.positions(u).T)
        apart = 0.0 if self.touch is None else self._apart()
        return int(kernels.crossings(x, y, self._ring, self._start, self._arc, apart))

    # -- the forces --------------------------------------------------------------------------

    def forces(self, u: np.ndarray, layout=None):
        """The stored energy, the internal forces on the degrees of freedom and, with a
        ``layout`` (:class:`_Layout`), the tangent on its unknowns (:class:`_Stiffness`); the
        energy is infinite, the rest None, where a triangle is inverted."""
        n, nd = self.n, self.n_dofs
        rub, h = self.rubber, self.rubber.thickness
        f = np.zeros(2 * n)
        tangent = layout is not None
        data = np.zeros(layout.nnz) if tangent else np.zeros(1)
        slot = layout.slot if tangent else np.zeros((1, 144), np.int64)
        scale = layout.scale if tangent else np.zeros((1, 12))
        lam = 1.0 + (u[-1] if rub.plane == "generalized" else 0.0)
        across, across_k = np.zeros(2 * n + 1), np.zeros(1)
        if lam <= 0.0:
            return math.inf, None, None
        energy = kernels.rubber_forces(
            u[: 2 * n], self.triangles, self.grads, self.weights, self._kind, rub.shear,
            self._bulk, lam, tangent, slot, scale, data, f, across, across_k)  # fmt: skip
        if not math.isfinite(energy):
            return math.inf, None, None
        out = np.zeros(nd)
        blocks = []  # (dofs, dofs, stiffnesses) of the contacts
        if rub.plane == "generalized":
            out[-1] = across[2 * n]
        x, y = np.ascontiguousarray(self.positions(u).T)
        if self.touch is not None:
            t, near = self.touch, np.zeros(1)
            pairs = kernels.facing_pairs(x, y, self._ring, self._start, self._arc, t.skin,
                                         self._apart(), near)  # fmt: skip
            if len(pairs):
                nodes = np.zeros((len(pairs), 4), np.int64)
                ke = np.zeros((len(pairs) if tangent else 1, 8, 8))
                part = kernels.touching_forces(
                    x, y, self._ring, self._start, self._arc, pairs, t.skin, 0.5 * t.skin,
                    t.pressure(rub.young) * h, tangent, f, nodes, ke)  # fmt: skip
                if not math.isfinite(part):
                    return math.inf, None, None
                energy += part
                if tangent:
                    dofs = np.concatenate([nodes, n + nodes], axis=1)
                    blocks.append((np.repeat(dofs, 8, axis=1).ravel(),
                                   np.tile(dofs, (1, 8)).ravel(), ke.ravel()))  # fmt: skip
        out[: 2 * n] += f
        for k, rod in enumerate(self.rods):
            ix, iy = self.rod_dofs(k)
            cx, cy = rod.centre[0] + u[ix], rod.centre[1] + u[iy]
            part, nodes, fe, ke = kernels.rod_forces(
                x, y, self._ring, self._start, self._arc, -1, cx, cy, 0.5 * rod.diameter,
                rod.skin, 0.5 * rod.skin, rod.stiffness * h, tangent)  # fmt: skip
            energy += part
            if len(nodes):
                m = len(nodes)
                dofs = np.column_stack([nodes, np.full(m, ix), n + nodes, np.full(m, iy)])
                np.add.at(out, dofs, fe)
                if tangent:
                    blocks.append((np.repeat(dofs, 6, axis=1).ravel(),
                                   np.tile(dofs, (1, 6)).ravel(), ke.ravel()))  # fmt: skip
            if self._glue[k] >= 0:
                a, s = self._glue[k], rod.glued * h
                for i, j in ((a, ix), (n + a, iy)):
                    gap = u[j] - u[i]
                    energy += 0.5 * s * gap * gap
                    out[j] += s * gap
                    out[i] -= s * gap
                    if tangent:
                        blocks.append((np.array([i, j, i, j]), np.array([i, j, j, i]),
                                       np.array([s, s, -s, -s])))  # fmt: skip
        if not tangent:
            return energy, out, None
        strain = (across[:-1], float(across_k[0])) if rub.plane == "generalized" else None
        return energy, out, _Stiffness(layout, data, blocks, strain)

    def energy(self, u: np.ndarray) -> float:
        """The stored energy (mJ) under the displacements ``u`` (infinite where a triangle
        is inverted)."""
        return float(self.forces(u)[0])

    def contact_force(self, u: np.ndarray) -> float:
        """The load that the touching edges carry: the integral of their pressure along the
        edges (N; zero while no hole closes)."""
        if self.touch is None:
            return 0.0
        t, near = self.touch, np.zeros(1)
        x, y = np.ascontiguousarray(self.positions(u).T)
        pairs = kernels.facing_pairs(x, y, self._ring, self._start, self._arc, t.skin,
                                     self._apart(), near)  # fmt: skip
        total = 0.0
        for k in range(len(pairs)):
            f = np.zeros(2 * self.n)
            nodes = np.zeros((1, 4), np.int64)
            kernels.touching_forces(
                x, y, self._ring, self._start, self._arc, pairs[k : k + 1], t.skin,
                0.5 * t.skin, t.pressure(self.rubber.young) * self.rubber.thickness, False, f,
                nodes, np.zeros((1, 8, 8)))  # fmt: skip
            a, b = nodes[0, :2]
            push = math.hypot(f[a] + f[b], f[self.n + a] + f[self.n + b])
            total += push if pairs[k, 3] == 0 else -push
        return total

    # -- the fields --------------------------------------------------------------------------

    def stretches(self, u: np.ndarray) -> np.ndarray:
        """The principal stretches in the plane at the points of the triangles (``m x 3 x
        2``, the larger first)."""
        ue = np.stack([u[self.triangles], u[self.n + self.triangles]], axis=1)
        f = np.eye(2) + np.einsum("mia,mqaj->mqij", ue, self.grads)
        return np.linalg.svd(f, compute_uv=False)

    def ellipse(self, u: np.ndarray, ring: int) -> tuple[float, float, float]:
        """The ellipse of a deformed hole, of the same moments of area: its larger and
        smaller axes (mm) and the angle of the larger from x (radians, in (-pi/2, pi/2])."""
        p = self.positions(u)[self.rings[int(ring)]]
        q = np.roll(p, -1, axis=0)
        cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        area = 0.5 * cross.sum()
        centre = ((p + q) * cross[:, None]).sum(axis=0) / (6.0 * area)
        p, q = p - centre, q - centre
        cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        xx = (cross * (p[:, 0] ** 2 + p[:, 0] * q[:, 0] + q[:, 0] ** 2)).sum() / 12.0
        yy = (cross * (p[:, 1] ** 2 + p[:, 1] * q[:, 1] + q[:, 1] ** 2)).sum() / 12.0
        xy = (cross * (p[:, 0] * q[:, 1] + 2 * p[:, 0] * p[:, 1] + 2 * q[:, 0] * q[:, 1]
                       + q[:, 0] * p[:, 1])).sum() / 24.0  # fmt: skip
        m = np.array([[xx, xy], [xy, yy]]) / area
        values, vectors = np.linalg.eigh(m)
        small, large = 4.0 * np.sqrt(np.maximum(values, 0.0))
        vx, vy = vectors[:, 1]
        angle = math.atan2(vy, vx)
        if angle <= -0.5 * math.pi:
            angle += math.pi
        elif angle > 0.5 * math.pi:
            angle -= math.pi
        return float(large), float(small), angle

    def write(self, path, u: np.ndarray, fields: dict | None = None):
        """Write the deformed sheet as a VTK file (quadratic triangles) for ParaView: the
        displacements at the nodes, the largest and smallest principal stretches in the plane
        of each triangle, and ``fields`` (one value per triangle)."""
        from morphogen.io.vtk import write_vtu

        u = np.asarray(u, dtype=float)
        points = np.column_stack([self.positions(u), np.zeros(self.n)])
        moved = np.column_stack([u[: self.n], u[self.n : 2 * self.n], np.zeros(self.n)])
        lam = self.stretches(u)
        cells = self.triangles[:, [0, 1, 2, 5, 3, 4]]  # (the middles in the order of VTK)
        data = {"largest_stretch": lam[:, :, 0].max(axis=1),
                "smallest_stretch": lam[:, :, 1].min(axis=1), **(fields or {})}  # fmt: skip
        return write_vtu(path, points, cells, 22, data, point_data={"displacement": moved})


# -- the unknowns ----------------------------------------------------------------------------


class _Layout:
    """The unknowns of a step: ``column[d]`` the unknown that carries the degree of freedom
    ``d`` (-1: held) and ``factor[d]`` its weight, for ``size`` unknowns; the sparse pattern
    of the tangent on them and, for a sheet whose triangles are cut in three, where the
    unknowns inside each triangle stand in it, to be eliminated triangle by triangle."""

    def __init__(self, sheet: SoftSheet, column: np.ndarray, factor: np.ndarray, size: int):
        self.column, self.factor, self.size = column, factor, int(size)
        self.n = sheet.n
        dofs = np.concatenate([sheet.triangles, sheet.n + sheet.triangles], axis=1)
        col = column[dofs]
        self.scale = np.where(col >= 0, factor[dofs], 0.0)
        rows, cols = np.repeat(col, 12, axis=1).ravel(), np.tile(col, (1, 12)).ravel()
        self.keys, self.slot = _pattern(rows, cols, self.size)
        self.slot = self.slot.reshape(len(dofs), 144)
        self.nnz = len(self.keys)
        self.inside = None
        if sheet.blocks is not None:
            self._find_inside(sheet)

    def _find_inside(self, sheet: SoftSheet) -> None:
        n, b = sheet.n, sheet.blocks
        inner = np.concatenate([b[:, 6:], n + b[:, 6:]], axis=1)
        self.inside_dofs = inner
        self.inside = inner = self.column[inner]  # free nodes: one unknown each
        side = np.sort(self.column[np.concatenate([b[:, :6], n + b[:, :6]], axis=1)], axis=1)
        side[:, 1:][side[:, 1:] == side[:, :-1]] = -1  # nodes moved together: one unknown
        self.side = side
        outer = np.ones(self.size, bool)
        outer[inner.ravel()] = False
        self.outer = np.flatnonzero(outer)
        self.rank = np.cumsum(outer) - 1
        self.rank[~outer] = -1
        # where the stiffnesses inside, and between inside and sides, stand in the pattern
        self.at_inside = self._at(np.repeat(inner, 8, axis=1), np.tile(inner, (1, 8)))
        self.at_side = self._at(np.repeat(inner, 12, axis=1), np.tile(side, (1, 8)))
        side = np.where(side >= 0, self.rank[side], -1)
        rows, cols = np.repeat(side, 12, axis=1).ravel(), np.tile(side, (1, 12)).ravel()
        size = len(self.outer)
        self.outer_keys, self.outer_slot = _pattern(rows, cols, size)
        rows, cols = self.keys % self.size, self.keys // self.size
        self.kept = np.flatnonzero(outer[rows] & outer[cols])
        self.kept_at = np.searchsorted(
            self.outer_keys,
            self.rank[cols[self.kept]] * size + self.rank[rows[self.kept]])  # fmt: skip

    def _at(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        keys = np.where(cols >= 0, cols * self.size + rows, -1)
        found = np.minimum(np.searchsorted(self.keys, keys), self.nnz - 1)
        return np.where(self.keys[found] == keys, found, self.nnz)  # (one past the last: zero)

    def reduce(self, f: np.ndarray) -> np.ndarray:
        """The forces on the unknowns."""
        on = self.column >= 0
        return np.bincount(self.column[on], weights=f[on] * self.factor[on], minlength=self.size)


def _pattern(rows: np.ndarray, cols: np.ndarray, size: int):
    """The entries of a sparse matrix, by columns, as sorted keys ``column x size + row``,
    and where each pair stands among them (-1 where one of the two is held)."""
    keep = (rows >= 0) & (cols >= 0)
    keys, inverse = np.unique(cols[keep] * size + rows[keep], return_inverse=True)
    slot = np.full(len(rows), -1, dtype=np.int64)
    slot[keep] = inverse
    return keys, slot


def _sparse(keys: np.ndarray, data: np.ndarray, size: int):
    import scipy.sparse as sp

    counts = np.bincount(keys // size, minlength=size)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return sp.csc_matrix((data, (keys % size).astype(np.int32), starts), shape=(size, size))


class _Stiffness:
    """The tangent stiffness on the unknowns of a layout: ``data`` on its pattern, the
    ``blocks`` of the contacts, the coupling with the ``strain`` across the thickness (on
    the displacements, and its own stiffness). It is factorized when first needed, the
    unknowns inside the triangles cut in three eliminated first; ``shift`` is added to its
    diagonal."""

    def __init__(self, layout: _Layout, data, blocks, strain, shift: float = 0.0):
        self.layout, self.data, self.blocks, self.strain = layout, data, blocks, strain
        self.shift = float(shift)
        self._factors = None

    def shifted(self, shift: float) -> _Stiffness:
        """The same stiffness with ``shift`` added to its diagonal."""
        return _Stiffness(self.layout, self.data, self.blocks, self.strain, shift)

    def _loose_blocks(self, rank, size: int):
        """The contacts and the strain across the thickness, on the unknowns ``rank``."""
        import scipy.sparse as sp

        lay = self.layout
        rows, cols, values = [], [], []
        for a, b, v in self.blocks:
            rows.append(a)
            cols.append(b)
            values.append(v)
        if self.strain is not None:
            a, own = self.strain
            all_, last = np.arange(len(a)), np.full(len(a), len(lay.column) - 1)
            rows += [all_, last, last[:1]]
            cols += [last, all_, last[:1]]
            values += [a, a, [own]]
        if not rows:
            return None
        rows, cols, values = (np.concatenate(v) for v in (rows, cols, values))
        values = values * lay.factor[rows] * lay.factor[cols]
        rows, cols = lay.column[rows], lay.column[cols]
        keep = (rows >= 0) & (cols >= 0) & (values != 0.0)
        rows, cols, values = rank[rows[keep]], rank[cols[keep]], values[keep]
        keep = (rows >= 0) & (cols >= 0)
        return sp.csc_matrix((values[keep], (rows[keep], cols[keep])), shape=(size, size))

    @property
    def diagonal(self) -> np.ndarray:
        """The diagonal of the stiffness of the triangles."""
        lay = self.layout
        steps = np.arange(lay.size) * (lay.size + 1)
        at = np.minimum(np.searchsorted(lay.keys, steps), lay.nnz - 1)
        return np.where(lay.keys[at] == steps, self.data[at], 0.0)

    @property
    def matrix(self):
        """The whole matrix (CSC)."""
        import scipy.sparse as sp

        lay = self.layout
        k = _sparse(lay.keys, self.data, lay.size)
        more = self._loose_blocks(np.arange(lay.size), lay.size)
        k = k if more is None else k + more
        return k + self.shift * sp.identity(lay.size, format="csc") if self.shift else k

    def _factorize(self) -> None:
        import scipy.sparse as sp

        from morphogen._sparse import SymmetricFactors

        lay = self.layout
        if lay.inside is None:
            self._factors = SymmetricFactors(self.matrix)
            return
        data = np.append(self.data, 0.0)
        m = len(lay.inside)
        kii = data[lay.at_inside].reshape(m, 8, 8)
        if self.shift:
            kii = kii + self.shift * np.eye(8)
        kis = data[lay.at_side].reshape(m, 8, 12)
        if self.strain is not None:  # the strain across: one more side of every triangle
            kis = np.concatenate([kis, self.strain[0][lay.inside_dofs][:, :, None]], axis=2)
        self._inverse = np.linalg.inv(kii)
        self._kii, self._kis, self._lift = kii, kis, self._inverse @ kis
        less = np.einsum("mik,mil->mkl", kis, self._lift, optimize=True)
        size = len(lay.outer)
        on = lay.outer_slot >= 0
        out = -np.bincount(lay.outer_slot[on], weights=less[:, :12, :12].reshape(-1)[on],
                           minlength=len(lay.outer_keys))  # fmt: skip
        out[lay.kept_at] += self.data[lay.kept]
        k = _sparse(lay.outer_keys, out, size)
        more = self._loose_blocks(lay.rank, size)
        k = k if more is None else k + more
        if self.strain is not None:
            last = lay.rank[lay.column[-1]]
            side = np.where(lay.side >= 0, lay.rank[lay.side], size)
            row = np.bincount(side.ravel(), weights=less[:, :12, 12].ravel(), minlength=size + 1)
            at = np.flatnonzero(row[:size])
            own = np.full(len(at), last)
            k = k - sp.csc_matrix(
                (np.concatenate([row[at], row[at], [less[:, 12, 12].sum()]]),
                 (np.concatenate([at, own, [last]]), np.concatenate([own, at, [last]]))),
                shape=(size, size))  # fmt: skip
        if self.shift:
            k = k + self.shift * sp.identity(size, format="csc")
        self._factors = SymmetricFactors(k)

    def solve(self, b: np.ndarray) -> np.ndarray:
        """The solution of ``K x = b`` (a ``RuntimeError`` if it is singular)."""
        if self._factors is None:
            try:
                self._factorize()
            except np.linalg.LinAlgError as error:
                raise RuntimeError("singular") from error
        lay = self.layout
        if lay.inside is None:
            return self._factors.solve(b)
        bi = b[lay.inside]
        less = np.einsum("mis,mi->ms", self._lift, bi)
        side = np.where(lay.side >= 0, lay.rank[lay.side], len(lay.outer))
        if self.strain is not None:
            strain = np.full((len(side), 1), lay.rank[lay.column[-1]])
            side = np.concatenate([side, strain], axis=1)
        rhs = b[lay.outer] - np.bincount(side.ravel(), weights=less.ravel(),
                                         minlength=len(lay.outer) + 1)[:-1]  # fmt: skip
        xo = self._factors.solve(rhs)
        x = np.empty(lay.size)
        x[lay.outer] = xo
        x[lay.inside] = np.einsum("mij,mj->mi", self._inverse, bi) - np.einsum(
            "mis,ms->mi", self._lift, np.append(xo, 0.0)[side])  # fmt: skip
        return x

    @property
    def negative(self) -> int:
        """The number of its negative eigenvalues."""
        if self._factors is None:
            self._factorize()
        inside = 0
        if self.layout.inside is not None:
            try:
                np.linalg.cholesky(self._kii)
            except np.linalg.LinAlgError:
                inside = int((np.linalg.eigvalsh(self._kii) < 0.0).sum())
        return inside + self._factors.negative
