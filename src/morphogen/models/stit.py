"""STIT tessellations: the tessellations stable under iteration of Nagel & Weiss (2005), and
the mosaics of their cells (Jeulin 2021, §7.9 and §8.6).

**Construction.** A STIT is made in a window ``W`` by dividing cells (Nagel & Weiss 2005;
Jeulin 2021, §7.9, construction ii): each cell ``C``, born at a time ``β``, lives an
exponential time of rate ``Λ([C])``, the measure of the planes that hit it, and is then cut
in two by a plane drawn from that measure, which starts the lives of its two halves; the
cells alive at time 1 are the tessellation. With the measure of planes ``Λ(d(r, u)) = γ dr
φ(du)`` (``φ`` the law of the normals, ``r`` the offset), ``Λ([C]) = γ E_φ w_u(C)``, ``w_u``
the width of ``C`` along ``u``: ``γ`` times its mean width ``b(C) = Σ_e l_e (π - α_e) / 4π``
for isotropic normals (§7.9, Eqs 7.41–7.42). The plane that divides ``C`` has a normal of
law ``φ(du) w_u(C) / E_φ w_u(C)`` and an offset uniform over the projection of ``C`` on it.
The tessellation of the window is that of the whole space seen through the window (Nagel &
Weiss 2005), so that a realization needs no margin, and its cells cut by the faces of the
window are those the window cuts; ``γ`` is its surface density ``S_V``, the area of the
faces of its cells per unit volume (Nagel & Weiss 2008).

**What it shares with Poisson planes** (``γ``, ``φ`` the same, §7.9, §8.6): every cell is
a Poisson polyhedron, its typical cell has the law of the typical cell of the Poisson plane
tessellation (Nagel & Weiss 2003, 2005), and a line meets the faces at the points of a
Poisson process of intensity ``λ(v) = γ E_φ|u . v|`` (Theorem 7.7). A convex set ``K`` lies
in one cell with the probability ``exp(-γ E_φ w_u(K))`` (``exp(-γ b(K))`` isotropic; the
first division of ``K`` comes at the rate ``Λ([K])``), as for Poisson planes (Eq. 7.16), so
that the mosaic has the same covariance ``p^2 + p q exp(-λ(h) |h|)``, the same lineal path
functions and third order functions (Eqs 8.24–8.25, 8.28–8.29), and the same mean number of
cells meeting a box (:func:`~morphogen.models.poisson_mosaic.expected_cells`). The typical
cell, a polyhedron, has 6 faces, 12 edges and 8 vertices on average, the mean volume ``6 /
(γ^3 ζ3)``, area ``12 / (γ^2 ζ3)`` and mean width ``3 ζ2 / (2 γ ζ3)`` (Eq. 7.31: ``48 / π
γ^3``, ``96 / π γ^2`` and ``3 / γ`` isotropic), with ``ζ2 = E|u1 x u2|`` and ``ζ3 =
E|det(u1, u2, u3)|`` over independent normals (``π/4`` and ``π/8`` isotropic).

**What differs.** The cells are not face to face: a face of a cell is divided among
several cells beyond it, and nodes and edges lie inside the faces. Per unit volume
(Nagel & Weiss 2008, Eqs 5–10, valid for any law ``φ``): ``N0 = γ^3 ζ3`` nodes (6 times as
many as Poisson planes'), ``N1 = 2 γ^3 ζ3`` edges, ``N2 = 7 γ^3 ζ3 / 6`` faces of the
tessellation (each the intersection of two cells), ``N3 = γ^3 ζ3 / 6`` cells (as many), the
edge length ``L_V = γ^2 ζ2`` (twice); on the boundary of the typical cell, 24 nodes, 36
edges and 14 faces (8, 12 and 6 for Poisson planes); a face has ``36/7`` edges and the mean
area ``6 / (7 γ^2 ζ3)``, an edge the mean length ``ζ2 / (2 γ ζ3)``; 4 edges, 6 faces and 4
cells meet at a node. In the plane (the sections of a STIT are STIT, of edge length
``L_A``, ``ζ = E|sin∠(u1, u2)|``, ``2/π`` isotropic; Nagel & Weiss 2008): ``N0 = L_A^2 ζ``
nodes, all T-shaped, ``N2 = L_A^2 ζ / 2`` cells, each with 6 nodes and edges on its
boundary for 4 corners. The STIT is the only tessellation stable under iteration: nested
in the cells of a STIT, independent STITs scaled down make a STIT again (Nagel & Weiss
2005).

**Realizations.** The divisions make a binary tree, each internal node a plane, each leaf
a cell with a random 64-bit key that draws its phase (:mod:`morphogen.kernels.stit`): any
point, alone or among the voxels of any grid, descends to its cell. The cells are convex
polyhedra kept exactly (their vertices and the planes active at each), which gives their
statistics (:meth:`StitStructure.cell_statistics`) and the faces shared by neighbours
(:meth:`StitStructure.contacts`). Walls of a phase along the faces (``boundary_thickness``)
make a network of cracks; a point is out of the walls with the probability ``exp(-γ t)``,
the ball of radius ``t/2`` about it lying in one cell.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import stit as _kernels
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.poisson_mosaic import Hyperplanes, PoissonMosaic, _keys, _Law
from morphogen.seeding import SeedLike, make_rng

#: The most cells a realization makes (beyond, give a smaller box or fewer cells)
MAX_CELLS = 2_000_000
#: Points evaluated at once
_CHUNK = 1 << 20


# ----------------------------------------------------------------------------------
# Mean values (Nagel & Weiss 2008)


def mean_values(surface_density: float, zeta2: float = math.pi / 4.0,
                zeta3: float = math.pi / 8.0) -> dict[str, float]:  # fmt: skip
    """The mean values of a spatial STIT of surface density ``S_V`` and law of normals
    with ``ζ2 = E|u1 x u2|``, ``ζ3 = E|det(u1, u2, u3)|`` (isotropic by default), after
    Nagel & Weiss (2008, Eqs 5–10 and the formulas of Mecke 1984 that follow): the
    intensities of nodes ``N0``, edges ``N1``, faces ``N2`` and cells ``N3``, the edge
    length ``L_V``; the typical cell's volume ``V3``, area ``A3``, mean width ``B3`` and
    total length of the edges of the tessellation on its boundary ``U3``; the typical
    face's area ``A2`` and perimeter ``U2``, the typical edge's length ``U1``; and the
    numbers ``Nij`` of ``j``-faces meeting a typical ``i``-face."""
    s = float(surface_density)
    c = s**3 * zeta3
    return {
        "N0": c, "N1": 2.0 * c, "N2": 7.0 * c / 6.0, "N3": c / 6.0, "L_V": s * s * zeta2,
        "V3": 6.0 / c, "A3": 12.0 / (s * s * zeta3), "B3": 1.5 * zeta2 / (s * zeta3),
        "U3": 18.0 * zeta2 / (s * zeta3), "A2": 6.0 / (7.0 * s * s * zeta3),
        "U2": 18.0 * zeta2 / (7.0 * s * zeta3), "U1": 0.5 * zeta2 / (s * zeta3),
        "N01": 4.0, "N02": 6.0, "N03": 4.0, "N12": 3.0, "N13": 3.0, "N20": 36.0 / 7.0,
        "N21": 36.0 / 7.0, "N30": 24.0, "N31": 36.0, "N32": 14.0,
    }  # fmt: skip


def planar_mean_values(length_density: float, zeta: float = 2.0 / math.pi) -> dict[str, float]:
    """The mean values of a planar STIT of edge length ``L_A`` per unit area and law of
    directions with ``ζ = E|sin∠(u1, u2)|`` (``2/π`` isotropic; Nagel & Weiss 2008, and
    their corrigendum of 2015 for ``U1``): ``N0 = L_A^2 ζ`` nodes (all T-shaped), ``N1 = 3
    L_A^2 ζ / 2`` edges, ``N2 = L_A^2 ζ / 2`` cells; the typical edge's length ``U1 = 2 /
    (3 L_A ζ)``, two thirds of that of Poisson lines of the same ``L_A``, the typical
    cell's perimeter ``U2 = 4 / (L_A ζ)`` and area ``A2 = 2 / (L_A^2 ζ)``; 3 edges and
    cells at a node, 6 nodes and edges on the boundary of a cell (4 corners)."""
    a = float(length_density)
    c = a * a * zeta
    return {"N0": c, "N1": 1.5 * c, "N2": 0.5 * c, "U1": 2.0 / (3.0 * a * zeta),
            "U2": 4.0 / (a * zeta), "A2": 2.0 / c, "N01": 3.0, "N02": 3.0, "N20": 6.0,
            "N21": 6.0, "corners": 4.0}  # fmt: skip


def edge_corrected_mean(statistics: dict, key: str) -> float:
    """The mean of ``statistics[key]`` over the cells inside the window, weighted by the
    edge correction of Miles and Lantuéjoul (:meth:`StitStructure.cell_statistics`), an
    estimate of the mean over the typical cell (León et al. 2020)."""
    w = np.asarray(statistics["weight"], dtype=float)
    v = np.asarray(statistics[key], dtype=float)
    keep = w > 0
    if not np.any(keep):
        raise ValueError("no cell lies inside the window")
    return float(np.sum(w[keep] * v[keep]) / np.sum(w[keep]))


# ----------------------------------------------------------------------------------
# Convex polyhedra by their planes and vertices


@dataclass
class Cell:
    """A convex polyhedron ``{x: n_i . x <= b_i}``: its planes (unit outward ``normals``,
    ``offsets``, ``ids``: ``-1`` to ``-6`` the faces of the window, otherwise the node of
    the tree whose plane it is), its ``vertices`` and the three planes ``active`` at each
    (indices of the planes)."""

    normals: np.ndarray
    offsets: np.ndarray
    ids: np.ndarray
    vertices: np.ndarray
    active: np.ndarray

    @classmethod
    def box(cls, lower, upper) -> Cell:
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        normals = np.concatenate([-np.eye(3), np.eye(3)])
        offsets = np.concatenate([-lower, upper])
        corners, active = [], []
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    corners.append([(lower, upper)[i][0], (lower, upper)[j][1],
                                    (lower, upper)[k][2]])  # fmt: skip
                    active.append([3 * i + 0, 3 * j + 1, 3 * k + 2])
        ids = np.array([-1, -2, -3, -4, -5, -6])
        return cls(normals, offsets, ids, np.asarray(corners, dtype=float),
                   np.sort(np.asarray(active), axis=1))  # fmt: skip

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of vertices joined by an edge (two common planes) and these planes."""
        a = self.active
        common = (a[:, None, :, None] == a[None, :, None, :]).sum(axis=(2, 3))
        i, j = np.nonzero(np.triu(common == 2, 1))
        shared = (a[i][:, :, None] == a[j][:, None, :]).any(axis=2)
        return np.stack([i, j], axis=1), a[i][shared].reshape(-1, 2)

    def clip(self, normal, offset: float, ident: int) -> Cell | None:
        """The part ``normal . x <= offset`` (None if empty)."""
        normal = np.asarray(normal, dtype=float)
        s = self.vertices @ normal - float(offset)
        keep = s <= 0.0
        if np.all(keep):
            return self
        if not np.any(keep):
            return None
        pairs, planes = self.edges()
        si, sj = s[pairs[:, 0]], s[pairs[:, 1]]
        cross = (si <= 0.0) != (sj <= 0.0)
        p, q = pairs[cross, 0], pairs[cross, 1]
        t = (s[p] / (s[p] - s[q]))[:, None]
        new = self.vertices[p] + t * (self.vertices[q] - self.vertices[p])
        m = len(self.offsets)
        normals = np.concatenate([self.normals, normal[None, :]])
        offsets = np.concatenate([self.offsets, [float(offset)]])
        ids = np.concatenate([self.ids, [int(ident)]])
        vertices = np.concatenate([self.vertices[keep], new])
        active = np.concatenate([self.active[keep],
                                 np.column_stack([planes[cross], np.full(len(p), m)])])  # fmt: skip
        used = np.zeros(m + 1, dtype=bool)
        used[active.reshape(-1)] = True
        index = np.cumsum(used) - 1
        return Cell(normals[used], offsets[used], ids[used], vertices,
                    np.sort(index[active], axis=1))  # fmt: skip

    def widths(self, directions) -> np.ndarray:
        """The widths of the cell along unit vectors (rows of ``directions``)."""
        proj = self.vertices @ np.asarray(directions, dtype=float).T
        return proj.max(axis=0) - proj.min(axis=0)

    def mean_width(self) -> float:
        """``Σ_e l_e (π - α_e) / 4π`` over the edges (``π - α_e`` the angle of the outward
        normals of the two faces of edge ``e``)."""
        pairs, planes = self.edges()
        lengths = np.linalg.norm(self.vertices[pairs[:, 0]] - self.vertices[pairs[:, 1]], axis=1)
        cosine = np.einsum("ij,ij->i", self.normals[planes[:, 0]], self.normals[planes[:, 1]])
        return float(np.sum(lengths * np.arccos(np.clip(cosine, -1.0, 1.0)))) / (4.0 * math.pi)

    def facets(self) -> list[tuple[int, np.ndarray]]:
        """The faces: the index of each plane with its vertices in order around it."""
        out = []
        for k in range(len(self.offsets)):
            idx = np.flatnonzero(np.any(self.active == k, axis=1))
            if len(idx) < 3:
                continue
            q = self.vertices[idx]
            c = q.mean(axis=0)
            e1, e2 = _basis(self.normals[k])
            angle = np.arctan2((q - c) @ e2, (q - c) @ e1)
            out.append((k, idx[np.argsort(angle)]))
        return out

    def volume_area(self) -> tuple[float, float]:
        """The volume and the surface area, from the faces."""
        volume = area = 0.0
        for k, loop in self.facets():
            q = self.vertices[loop]
            vec = 0.5 * np.cross(q - q[0], np.roll(q, -1, axis=0) - q[0]).sum(axis=0)
            a = float(abs(vec @ self.normals[k]))
            area += a
            volume += a * float(self.offsets[k]) / 3.0  # the cone from the origin
        return volume, area


def _basis(normal) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=float)
    helper = np.eye(3)[int(np.argmin(np.abs(n)))]
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


# ----------------------------------------------------------------------------------
# The division of cells


class _Measure:
    """The measure of the planes ``γ dr φ(du)``: the rate ``Λ([C])`` of a cell and the plane
    that divides it; or the rules of the modified STIT of León et al. (2020): the offset of
    the plane a Gaussian about the middle of the projection of the cell (``division:
    gaussian``, of standard deviation ``spread`` times its width), the rate the volume of the
    cell times ``volume_rate`` (``lifetime: volume``)."""

    def __init__(self, gamma: float, law: _Law, *, division: str = "uniform",
                 spread: float = 0.1, lifetime: str = "width",
                 volume_rate: float = 1.0):  # fmt: skip
        self.gamma = float(gamma)
        self.law = law
        self.division = division
        self.spread = float(spread)
        self.lifetime = lifetime
        self.volume_rate = float(volume_rate)
        if not law.isotropic:
            self.directions, self.weights = law.rule()

    def rate(self, cell: Cell) -> float:
        if self.lifetime == "volume":
            return self.volume_rate * cell.volume_area()[0]
        if self.law.isotropic:
            return self.gamma * cell.mean_width()
        return self.gamma * float(np.dot(self.weights, cell.widths(self.directions)))

    def plane(self, cell: Cell, rng) -> tuple[np.ndarray, float]:
        """A plane of the measure restricted to those hitting ``cell``: a normal of law
        ``φ(du) w_u(C)``, by rejection (or exactly over a discrete law), then an offset
        uniform over the projection of the cell (or a Gaussian about its middle,
        truncated to it)."""
        if self.law.discrete:
            w = self.weights * cell.widths(self.directions)
            u = self.directions[rng.choice(len(w), p=w / w.sum())]
        else:
            radius = float(np.max(np.linalg.norm(cell.vertices - cell.vertices.mean(axis=0),
                                                 axis=1)))  # fmt: skip
            while True:
                u = self.law.sample(rng, 1).reshape(3)
                if rng.uniform(0.0, 2.0 * radius) < float(cell.widths(u[None, :])[0]):
                    break
        proj = cell.vertices @ u
        lo, hi = float(proj.min()), float(proj.max())
        if self.division == "gaussian":
            while True:
                r = float(rng.normal(0.5 * (lo + hi), self.spread * (hi - lo)))
                if lo < r < hi:
                    return u, r
        return u, float(rng.uniform(lo, hi))


def simulate(lower, upper, surface_density: float, rng, *, normals=None, axes=None,
             limit: int = MAX_CELLS, initial: str = "none", initial_density: float = 0.0,
             division: str = "uniform", spread: float = 0.1, lifetime: str = "width",
             volume_rate: float = 1.0, record: bool = False,
             frozen_boundary: bool = False):  # fmt: skip
    """A STIT of surface density ``γ`` in the box ``[lower, upper]`` by the division of
    its cells (module docstring), started from the window or from the cells of an initial
    tessellation (``initial``: ``poisson``, Poisson planes of ``initial_density``; ``stit``,
    a STIT of that density; Jeulin 2021, Remark 7.2), the clocks set back to 0 for the
    divisions; with the modified rules of León et al. (2020) (:class:`_Measure`), which
    divide only the cells of the initial tessellation that the faces of the window do not
    cut with ``frozen_boundary`` (theirs: the cells at the boundary keep their shapes). Returns
    the tree, ``(normals, offsets, children)`` of its nodes (``children[i] = (-1, -1)`` for a
    leaf), and the cells of its leaves in the order of the nodes; with ``record``, also the
    times of birth and of division (1 for the leaves alive at the end; the initial phase
    before 0) of every node."""
    law = (_Law(3, np.eye(3), np.asarray(axes, dtype=float)) if axes is not None
           else _Law(3, normals))  # fmt: skip
    measure = _Measure(surface_density, law, division=division, spread=spread,
                       lifetime=lifetime, volume_rate=volume_rate)  # fmt: skip
    root = Cell.box(lower, upper)
    cells = {0: root}
    plane_normals = [np.zeros(3)]
    plane_offsets = [0.0]
    children = [[-1, -1]]
    born = [0.0]
    died = [1.0]

    def split(node, u, r, time) -> bool:
        cell = cells[node]
        below, above = cell.clip(u, r, node), cell.clip(-u, -r, node)
        if below is None or above is None:
            return False
        del cells[node]
        plane_normals[node], plane_offsets[node] = u, r
        children[node] = [len(children), len(children) + 1]
        died[node] = time
        for part in (below, above):
            cells[len(children)] = part
            children.append([-1, -1])
            plane_normals.append(np.zeros(3))
            plane_offsets.append(0.0)
            born.append(time)
            died.append(1.0)
        if len(cells) > limit:
            raise ValueError(f"stit_tessellation: more than {limit} cells; give a smaller box "
                             "or a lower intensity")  # fmt: skip
        return True

    def divide(m: _Measure, offset: float, frozen: bool = False) -> None:
        """The divisions of the cells alive until time 1, their clocks started at 0 (with
        ``frozen``, not those of the cells that a face of the window cuts: ids -1 to -6)."""
        heap = [(float(rng.exponential(1.0 / m.rate(c))), k) for k, c in cells.items()
                if not (frozen and np.any((c.ids < 0) & (c.ids >= -6)))]  # fmt: skip
        heapq.heapify(heap)
        while heap:
            time, node = heapq.heappop(heap)
            if time > 1.0:
                break
            u, r = m.plane(cells[node], rng)
            if not split(node, u, r, time + offset):  # a degenerate plane: it lives on
                heapq.heappush(heap, (time + float(rng.exponential(1.0 / m.rate(cells[node]))),
                                      node))  # fmt: skip
                continue
            for child in children[node]:
                heapq.heappush(heap, (time + float(rng.exponential(1.0 / m.rate(cells[child]))),
                                      child))  # fmt: skip

    if initial == "poisson" and initial_density > 0.0:  # Poisson planes hitting the window
        first = _Measure(initial_density, law)
        for _ in range(int(rng.poisson(first.rate(root)))):
            u, r = first.plane(root, rng)
            for node in [k for k, c in cells.items()
                         if (c.vertices @ u).min() < r < (c.vertices @ u).max()]:  # fmt: skip
                split(node, u, r, -1.0)
    elif initial == "stit" and initial_density > 0.0:
        divide(_Measure(initial_density, law), -1.0)
    divide(measure, 0.0, frozen=frozen_boundary)
    leaves = [cells[k] for k in sorted(cells)]
    out = (np.asarray(plane_normals, dtype=float), np.asarray(plane_offsets, dtype=float),
           np.asarray(children, dtype=np.int64), leaves)  # fmt: skip
    if record:
        return (*out, np.asarray(born, dtype=float), np.asarray(died, dtype=float))
    return out


def _replay(lower, upper, normals, offsets, children, *, every: bool = False) -> list[Cell]:
    """The cells of the leaves of a tree (``every``: of all its nodes, in their order), cut
    again from the window."""
    cells = {0: Cell.box(lower, upper)}
    leaves = {}
    for node in range(len(children)):
        cell = cells.pop(node)
        a, b = children[node]
        if a < 0 or every:
            leaves[node] = cell
        if a < 0:
            continue
        u, r = normals[node], float(offsets[node])
        cells[int(a)] = cell.clip(u, r, node)
        cells[int(b)] = cell.clip(-u, -r, node)
    return [leaves[k] for k in sorted(leaves)]


# ----------------------------------------------------------------------------------
# The realization


def _polygon_area(points) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip_polygon(subject, clip) -> np.ndarray:
    """The intersection of two convex polygons of the plane (counterclockwise)."""
    out = subject
    n = len(clip)
    for i in range(n):
        if len(out) == 0:
            break
        a, b = clip[i], clip[(i + 1) % n]
        edge = b - a
        side = edge[0] * (out[:, 1] - a[1]) - edge[1] * (out[:, 0] - a[0])
        nxt = np.roll(out, -1, axis=0)
        snext = np.roll(side, -1)
        pts = []
        for k in range(len(out)):
            if side[k] >= 0.0:
                pts.append(out[k])
            if (side[k] >= 0.0) != (snext[k] >= 0.0):
                t = side[k] / (side[k] - snext[k])
                pts.append(out[k] + t * (nxt[k] - out[k]))
        out = np.asarray(pts).reshape(-1, 2)
    return out


def _ccw(points) -> np.ndarray:
    c = points.mean(axis=0)
    return points[np.argsort(np.arctan2(points[:, 1] - c[1], points[:, 0] - c[0]))]


@register_kind
class StitStructure(Microstructure):
    """The cells of a STIT in a box, by its tree of divisions, of the phases drawn by the
    keys of its leaves, with walls of a phase along their faces (``boundary_thickness``)."""

    kind = "stit_tessellation"
    pointwise = True
    has_labels = True
    lipschitz = 1.0

    def __init__(self, domain: Domain, normals, offsets, children, keys, fractions=(0.5, 0.5),
                 boundary_thickness: float = 0.0, boundary_phase: int = 0,
                 cells: list[Cell] | None = None, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.normals = np.ascontiguousarray(normals, dtype=float).reshape(-1, 3)
        self.offsets = np.ascontiguousarray(offsets, dtype=float).reshape(-1)
        self.children = np.ascontiguousarray(children, dtype=np.int64).reshape(-1, 2)
        is_leaf = self.children[:, 0] < 0
        self.leaf = np.where(is_leaf, np.cumsum(is_leaf) - 1, -1).astype(np.int64)
        self.keys = np.ascontiguousarray(keys, dtype=np.uint64).reshape(-1)
        if len(self.keys) != int(is_leaf.sum()):
            raise ValueError("stit: one key per leaf")
        self.fractions = tuple(float(p) for p in fractions)
        self.cum = Hyperplanes.cumulated(self.fractions)
        self.boundary_thickness = float(boundary_thickness)
        self.boundary_phase = int(boundary_phase)
        self._cells = cells
        self._facets = None

    # -- cells and phases -----------------------------------------------------------

    @property
    def n_cells(self) -> int:
        return len(self.keys)

    @property
    def walls(self) -> bool:
        return self.boundary_thickness > 0.0

    @property
    def cells(self) -> list[Cell]:
        """The polyhedra of the cells, in the order of their labels."""
        if self._cells is None:
            self._cells = _replay(self.domain.lower, self.domain.upper, self.normals,
                                  self.offsets, self.children)  # fmt: skip
        return self._cells

    def implicit_phases(self) -> list[int]:
        phases = {k for k, p in enumerate(self.fractions) if p > 0}
        if self.walls:
            phases.add(self.boundary_phase)
        return sorted(phases)

    @property
    def phase_names(self) -> dict[int, str]:
        names = {k: f"phase {k}" for k in self.implicit_phases()}
        if self.walls:
            names[self.boundary_phase] = "walls"
        return names

    def _locate(self, points) -> tuple[np.ndarray, np.ndarray]:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        cells = np.empty(len(pts), dtype=np.int64)
        nearest = np.empty(len(pts))
        _kernels.locate(pts, self.normals, self.offsets, self.children, self.leaf, cells, nearest)
        return cells, nearest

    def cells_at(self, points) -> np.ndarray:
        """The label of the cell of each point (its leaf)."""
        return self._locate(points)[0]

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point."""
        cells, nearest = self._locate(points)
        phase = np.empty(len(cells), dtype=np.uint8)
        _kernels.phases(cells, self.keys, self.cum, phase)
        if self.walls:
            phase[nearest < 0.5 * self.boundary_thickness] = self.boundary_phase
        return phase

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def _sample(self, grid: Grid, values_of, dtype) -> np.ndarray:
        nx, ny, nz = grid.shape
        out = np.empty(grid.shape, dtype=dtype)
        step = max(1, _CHUNK // max(1, nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            out[:, :, k0:k1] = values_of(grid.center_points(k0, k1)).reshape(nx, ny, k1 - k0)
        return out

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the cell labels (int32), the leaves of the tree, the same on every
        grid."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._sample(grid, self.cells_at, np.int32)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._sample(grid, self.phases_at, np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._sample(fine, self.phases_at, np.uint8) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    # -- implicit functions ---------------------------------------------------------

    def _band(self, reach: float) -> float:
        if np.isfinite(reach):
            return float(reach)
        return float(np.sum(self.domain.lengths)) / max(1, len(self.keys)) ** (1.0 / 3.0)

    def _functions(self, points, band: float) -> dict[int, np.ndarray]:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        half = 0.5 * self.boundary_thickness
        out = np.empty((len(pts), len(self.cum)))
        nearest = np.empty(len(pts))
        step = 1e-9 * float(np.max(self.domain.lengths))
        _kernels.functions(pts, self.normals, self.offsets, self.children, self.leaf, self.keys,
                           self.cum, float(band + half), step, out, nearest)  # fmt: skip
        funcs = {k: np.clip(out[:, k], -band, band)
                 for k in range(len(self.fractions)) if self.fractions[k] > 0}  # fmt: skip
        if self.walls:
            wall = np.clip(nearest - half, -band, band)
            for k in list(funcs):
                funcs[k] = np.maximum(funcs[k], -wall)
            k = self.boundary_phase
            funcs[k] = np.minimum(funcs[k], wall) if k in funcs else wall
        return {k: funcs[k] for k in self.implicit_phases()}

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases (:func:`morphogen.kernels.stit.functions`):
        within ``reach`` of a face across which the phase changes, the distance to its
        plane, of the sign of the phase; and to the walls."""
        return self._functions(points, self._band(reach))

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        funcs = self.phase_level_sets_at(points, reach)
        if 1 not in funcs:
            raise NotImplementedError("this mosaic has no phase 1")
        return funcs[1]

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(np.max(grid.spacing))
        data = self._sample(grid, lambda p: self._functions(p, band)[phase], np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if 1 not in self.implicit_phases():
            raise NotImplementedError("this mosaic has no phase 1")
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    # -- the geometry of the cells ----------------------------------------------------

    def cell_statistics(self) -> dict:
        """The geometry of each cell, exactly: its ``volume``, surface ``area``, numbers of
        ``faces``, ``edges`` and ``vertices`` (as a polyhedron), the total length of its
        edges (``edge_length``) and its ``mean_width``; ``inside``: the cells that no face
        of the window cuts (the others: NaN or 0). ``weight``: the edge correction of Miles
        and Lantuéjoul that León et al. (2020) apply, ``1 / Π_i (a_i - w_i)`` for a cell
        inside the box of sides ``a_i``, ``w_i`` its widths along the axes (the inverse of
        the measure of the translations of the cell that keep it inside): the weighted means
        of the cells inside (:func:`edge_corrected_mean`) estimate those of the typical cell
        without the bias towards small cells (0 for the cells cut)."""
        n = self.n_cells
        out = {"inside": np.zeros(n, dtype=bool), "weight": np.zeros(n)}
        sides = np.asarray(self.domain.lengths, dtype=float)
        for key in ("volume", "area", "edge_length", "mean_width"):
            out[key] = np.full(n, np.nan)
        for key in ("faces", "edges", "vertices"):
            out[key] = np.zeros(n, dtype=np.int64)
        for i, cell in enumerate(self.cells):
            if np.any(cell.ids < 0):
                continue
            pairs, _ = cell.edges()
            volume, area = cell.volume_area()
            out["inside"][i] = True
            out["volume"][i], out["area"][i] = volume, area
            out["faces"][i] = len(cell.offsets)
            out["edges"][i] = len(pairs)
            out["vertices"][i] = len(cell.vertices)
            out["edge_length"][i] = float(np.linalg.norm(
                cell.vertices[pairs[:, 0]] - cell.vertices[pairs[:, 1]], axis=1).sum())  # fmt: skip
            out["mean_width"][i] = cell.mean_width()
            room = sides - np.ptp(cell.vertices, axis=0)
            out["weight"][i] = 1.0 / float(np.prod(room)) if np.all(room > 0) else 0.0
        return out

    def _plane_facets(self) -> dict:
        """The faces of the cells on the plane of each division, the two sides apart: for
        each node, its plane basis and origin, and the cells below and above it with their
        faces as counterclockwise polygons of the plane."""
        if self._facets is None:
            sides: dict[int, tuple[list, list]] = {}
            for i, cell in enumerate(self.cells):
                for k, loop in cell.facets():
                    node = int(cell.ids[k])
                    if node < 0:
                        continue
                    below = float(cell.normals[k] @ self.normals[node]) > 0.0
                    sides.setdefault(node, ([], []))[0 if below else 1].append(
                        (i, cell.vertices[loop])
                    )
            out = {}
            for node, groups in sides.items():
                e1, e2 = _basis(self.normals[node])
                flat = [[(i, _ccw(np.column_stack([q @ e1, q @ e2]))) for i, q in group]
                        for group in groups]  # fmt: skip
                out[node] = (e1, e2, self.normals[node] * self.offsets[node], flat)
            self._facets = out
        return self._facets

    def contacts(self) -> dict[str, np.ndarray]:
        """The faces of the tessellation, each the intersection of two cells (their
        faces on the plane of a division, of positive area): the labels ``a``, ``b`` of the
        two cells, the ``area`` and the ``centroid`` of each."""
        a, b, areas, centroids = [], [], [], []
        tiny = 1e-12 * float(np.max(self.domain.lengths)) ** 2
        for e1, e2, origin, (lower, upper) in self._plane_facets().values():
            boxes = [np.array([[*q.min(axis=0), *q.max(axis=0)] for _, q in g]).reshape(-1, 4)
                     for g in (lower, upper)]  # fmt: skip
            for (i, p), box in zip(lower, boxes[0], strict=True):
                other = boxes[1]
                hit = np.flatnonzero((other[:, 0] < box[2]) & (other[:, 2] > box[0])
                                     & (other[:, 1] < box[3]) & (other[:, 3] > box[1]))  # fmt: skip
                for j in hit.tolist():
                    k, q = upper[j]
                    common = _clip_polygon(p, q)
                    if len(common) < 3:
                        continue
                    area = _polygon_area(common)
                    if area <= tiny:
                        continue
                    c = common.mean(axis=0)
                    a.append(i)
                    b.append(k)
                    areas.append(area)
                    centroids.append(origin + c[0] * e1 + c[1] * e2)
        return {"a": np.asarray(a, dtype=np.int64), "b": np.asarray(b, dtype=np.int64),
                "area": np.asarray(areas, dtype=float),
                "centroid": np.asarray(centroids, dtype=float).reshape(-1, 3)}  # fmt: skip

    def _unique(self, pts) -> np.ndarray:
        """The points of ``pts`` once each (within a billionth of the box)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        if len(pts) < 2:
            return pts
        pairs = cKDTree(pts).query_pairs(1e-9 * float(np.max(self.domain.lengths)),
                                         output_type="ndarray")  # fmt: skip
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                           shape=(len(pts), len(pts)))  # fmt: skip
        _, which = connected_components(graph, directed=False)
        _, first = np.unique(which, return_index=True)
        return pts[np.sort(first)]

    def nodes(self) -> dict[str, np.ndarray]:
        """The nodes of the tessellation, each once, but those on the faces of the window
        (Nagel & Weiss 2008): the ``vertices`` of its cells, and the ``crossings`` of
        edges in its faces, where the traces of the cells on the two sides of the plane
        of a division cross (a vertex of no cell, met by four)."""
        pts = [c.vertices[~np.any(c.ids[c.active] < 0, axis=1)] for c in self.cells]
        vertices = self._unique(np.concatenate(pts) if pts else np.zeros((0, 3)))
        crossings = []
        for e1, e2, origin, (lower, upper) in self._plane_facets().values():
            segs = [np.concatenate([np.stack([q, np.roll(q, -1, axis=0)], axis=1)
                                    for _, q in g]) if g else np.zeros((0, 2, 2))
                    for g in (lower, upper)]  # fmt: skip
            p, r = segs[0][:, 0][:, None, :], (segs[0][:, 1] - segs[0][:, 0])[:, None, :]
            q, v = segs[1][:, 0][None, :, :], (segs[1][:, 1] - segs[1][:, 0])[None, :, :]
            det = r[..., 0] * v[..., 1] - r[..., 1] * v[..., 0]
            qp = q - p
            safe = np.where(np.abs(det) > 1e-300, det, 1.0)
            t = (qp[..., 0] * v[..., 1] - qp[..., 1] * v[..., 0]) / safe
            u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / safe
            eps = 1e-9
            norms = np.linalg.norm(r, axis=-1) * np.linalg.norm(v, axis=-1)
            hit = ((np.abs(det) > 1e-9 * norms) & (t > eps) & (t < 1.0 - eps) & (u > eps)
                   & (u < 1.0 - eps))  # fmt: skip
            i, j = np.nonzero(hit)
            flat = segs[0][i, 0] + t[i, j][:, None] * (segs[0][i, 1] - segs[0][i, 0])
            crossings.append(origin + flat[:, :1] * e1 + flat[:, 1:] * e2)
        crossings = self._unique(np.concatenate(crossings) if crossings else np.zeros((0, 3)))
        return {"vertices": vertices, "crossings": crossings}

    def incidences(self) -> tuple[np.ndarray, np.ndarray]:
        """The nodes (:meth:`nodes`, the vertices then the crossings) and the pairs ``(cell,
        node)`` of the nodes lying on the boundary of each cell."""
        from scipy.spatial import cKDTree

        found = self.nodes()
        pts = np.concatenate([found["vertices"], found["crossings"]])
        tree = cKDTree(pts)
        tol = 1e-7 * float(np.max(self.domain.lengths))
        pairs = []
        for i, cell in enumerate(self.cells):
            centre = cell.vertices.mean(axis=0)
            radius = float(np.max(np.linalg.norm(cell.vertices - centre, axis=1))) + tol
            near = np.asarray(tree.query_ball_point(centre, radius), dtype=np.int64)
            gap = pts[near] @ cell.normals.T - cell.offsets
            on = np.all(gap <= tol, axis=1) & np.any(np.abs(gap) <= tol, axis=1)
            pairs.append(np.column_stack([np.full(int(on.sum()), i), near[on]]))
        return pts, np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64)

    def boundary_nodes(self) -> np.ndarray:
        """The number of nodes on the boundary of each cell (its vertices, the vertices of
        its neighbours on its faces and the crossings on them)."""
        _, pairs = self.incidences()
        return np.bincount(pairs[:, 0], minlength=self.n_cells)

    # -- description ----------------------------------------------------------------

    def cell_count(self) -> int:
        return self.n_cells

    def summary(self) -> dict:
        return {"n_cells": self.n_cells, "n_divisions": int(np.count_nonzero(self.leaf < 0))}

    def _geometry(self) -> dict:
        geo = {"normals": self.normals.tolist(), "offsets": self.offsets.tolist(),
               "children": self.children.tolist(), "keys": [f"{int(k):016x}" for k in self.keys],
               "fractions": list(self.fractions)}  # fmt: skip
        if self.walls:
            geo["boundary_thickness"] = self.boundary_thickness
            geo["boundary_phase"] = self.boundary_phase
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        keys = np.array([int(k, 16) for k in geometry["keys"]], dtype=np.uint64)
        return cls(domain, geometry["normals"], geometry["offsets"], geometry["children"], keys,
                   geometry.get("fractions", (0.5, 0.5)),
                   boundary_thickness=geometry.get("boundary_thickness", 0.0),
                   boundary_phase=geometry.get("boundary_phase", 0), **kwargs)  # fmt: skip


#: Initial tessellations whose classes each hold an independent STIT (Remark 7.2)
CELL_INITIALS = ("voronoi", "dead_leaves")


def _class_boxes(initial, domain: Domain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each class of an initial tessellation, a box that holds its part in the domain
    (``lower``, ``upper``; empty when it does not meet the domain) and whether it meets a
    face of the window: the convex pieces of the cells of a Voronoi tessellation, exactly;
    the box of each leaf of the dead leaves, cut by the window."""
    from morphogen.models.tessellation import Tessellation

    lo_dom, hi_dom = np.asarray(domain.lower, float), np.asarray(domain.upper, float)
    if isinstance(initial, Tessellation):
        cx = initial.cell_complex()
        n = initial.n_cells
        lower, upper = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        touch = np.zeros(n, dtype=bool)
        for piece, facets in enumerate(cx.piece_facets):
            k = int(cx.piece_cell[piece])
            idx = np.unique(np.concatenate([np.asarray(cx.facets[int(f)]) for f in facets]))
            v = cx.vertices[idx]
            lower[k] = np.minimum(lower[k], v.min(axis=0))
            upper[k] = np.maximum(upper[k], v.max(axis=0))
            touch[k] |= bool(np.any(np.asarray(cx.facet_box)[np.asarray(facets)] > 0))
        return lower, upper, touch
    reach = (np.asarray(initial.radii, float) * max(1.0, float(initial.aspect)))[:, None]
    centres = np.asarray(initial.centers, float)
    lower = np.maximum(centres - reach, lo_dom)
    upper = np.minimum(centres + reach, hi_dom)
    touch = np.any(centres - reach <= lo_dom, axis=1) | np.any(centres + reach >= hi_dom, axis=1)
    return lower, upper, touch


@register_kind
class StitCellsStructure(Microstructure):
    """A STIT in each class of an initial tessellation (Jeulin 2021, Remark 7.2): the classes
    of a Voronoi tessellation, or of dead leaves (not convex, nor connected), each divided
    by its own STIT, independent of the others, made in a box that holds the class and seen
    through it. A point lies in the cell of the leaf of the tree of its class that it
    reaches; the phases are drawn by the keys of the leaves."""

    kind = "stit_of_cells"
    has_labels = True

    def __init__(self, domain: Domain, initial, trees, keys, fractions=(0.5, 0.5),
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.initial = initial
        self.trees = [(np.ascontiguousarray(n, dtype=float).reshape(-1, 3),
                       np.ascontiguousarray(o, dtype=float).reshape(-1),
                       np.ascontiguousarray(c, dtype=np.int64).reshape(-1, 2))
                      for n, o, c in trees]  # fmt: skip
        self.leaves = []
        counts = []
        for _, _, c in self.trees:
            is_leaf = c[:, 0] < 0
            self.leaves.append(np.where(is_leaf, np.cumsum(is_leaf) - 1, -1).astype(np.int64))
            counts.append(int(is_leaf.sum()))
        self.first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.keys = np.ascontiguousarray(keys, dtype=np.uint64).reshape(-1)
        if len(self.keys) != int(self.first[-1]):
            raise ValueError("stit of cells: one key per leaf")
        self.fractions = tuple(float(f) for f in fractions)
        self.cum = Hyperplanes.cumulated(self.fractions)

    @property
    def n_cells(self) -> int:
        return len(self.keys)

    @property
    def n_classes(self) -> int:
        return len(self.trees)

    def implicit_phases(self) -> list[int]:
        return [k for k, f in enumerate(self.fractions) if f > 0]

    def _classes_at(self, pts: np.ndarray) -> np.ndarray:
        from morphogen.models.tessellation import Tessellation

        if isinstance(self.initial, Tessellation):
            return np.asarray(self.initial.cell_of(pts), dtype=np.int64)
        return np.asarray(self.initial.leaf_of(pts), dtype=np.int64)

    def classes_at(self, points) -> np.ndarray:
        """The class of the initial tessellation of each point."""
        return self._classes_at(np.ascontiguousarray(points, dtype=float).reshape(-1, 3))

    def cells_at(self, points) -> np.ndarray:
        """The label of the cell of each point: the leaves of the trees of the classes,
        numbered class after class."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        classes = self._classes_at(pts)
        out = np.empty(len(pts), dtype=np.int64)
        order = np.argsort(classes, kind="stable")
        values, starts = np.unique(classes[order], return_index=True)
        ends = np.append(starts[1:], len(order))
        for k, a, b in zip(values, starts, ends, strict=True):
            idx = order[a:b]
            if not 0 <= k < len(self.trees):  # beyond the classes (none): one cell
                out[idx] = self.first[-1] - 1 if len(self.keys) else 0
                continue
            normals, offsets, children = self.trees[int(k)]
            cells = np.empty(len(idx), dtype=np.int64)
            nearest = np.empty(len(idx))
            _kernels.locate(np.ascontiguousarray(pts[idx]), normals, offsets, children,
                            self.leaves[int(k)], cells, nearest)  # fmt: skip
            out[idx] = self.first[int(k)] + cells
        return out

    def phases_at(self, points) -> np.ndarray:
        cells = self.cells_at(points)
        phase = np.empty(len(cells), dtype=np.uint8)
        _kernels.phases(cells, self.keys, self.cum, phase)
        return phase

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    _sample = StitStructure._sample

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the cell labels (int32), the same on every grid."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._sample(grid, self.cells_at, np.int32)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._sample(grid, self.phases_at, np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._sample(fine, self.phases_at, np.uint8) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def summary(self) -> dict:
        return {"n_cells": self.n_cells, "n_classes": self.n_classes}

    def _geometry(self) -> dict:
        return {"initial": {"kind": self.initial.kind, "geometry": self.initial._geometry()},
                "trees": [{"normals": n.tolist(), "offsets": o.tolist(),
                           "children": c.tolist()} for n, o, c in self.trees],
                "keys": [f"{int(k):016x}" for k in self.keys],
                "fractions": list(self.fractions)}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        from morphogen.models.base import _KINDS

        init = geometry["initial"]
        initial = _KINDS[init["kind"]]._from_geometry(domain, init["geometry"])
        trees = [(t["normals"], t["offsets"], t["children"]) for t in geometry["trees"]]
        keys = np.array([int(k, 16) for k in geometry["keys"]], dtype=np.uint64)
        return cls(domain, initial, trees, keys, geometry.get("fractions", (0.5, 0.5)),
                   **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------
# The model


@register
@dataclass(frozen=True)
class StitTessellation(PoissonMosaic):
    """STIT tessellation (Nagel & Weiss 2005; Jeulin 2021, §7.9): cells divided at random
    times by random planes until time 1, the only tessellation stable under iteration,
    whose cells are Poisson polyhedra not face to face (a model of crack networks); each
    cell of a phase drawn independently (the STIT mosaic, §8.6), with walls of a phase
    along the faces. The normals of the planes follow a law (isotropic by default; in a
    plane: prisms of a planar STIT), or are the axes (``axes``). Made in the box itself (not
    periodic): the STIT of the space seen through it.

    Variants (no longer STITs but for the first): the divisions started from the cells of an
    initial tessellation (``initial``: Poisson planes or a STIT of ``initial_density``; the
    cells of a Poisson-Voronoi tessellation of ``initial_intensity``, or the classes, not
    convex nor connected, of dead leaves of spheres of ``initial_radius``, each divided by
    its own STIT; Jeulin 2021, Remark 7.2); the plane of a division at a Gaussian offset
    about the middle of the cell (``division: gaussian``, ``spread``), and lives of the cells
    set by their volumes (``lifetime: volume``), the modified STITs of León et al. (2020),
    who divide only the cells of the initial tessellation that the window does not cut
    (``boundary_cells: keep``)."""

    name = "stit_tessellation"
    family = "Tessellations and polycrystals"

    initial: str = param(
        "none", doc="Tessellation at time 0: none (the window), poisson (Poisson planes) or "
        "stit (a STIT) of initial_density, voronoi (Poisson-Voronoi cells of "
        "initial_intensity) or dead_leaves (dead leaves of spheres of initial_radius)",
        kind="str",
    )  # fmt: skip
    initial_density: float = param(
        0.0, doc="Surface density of the initial tessellation", unit="1/length"
    )
    initial_intensity: float = param(
        0.0, doc="Initial voronoi: germs per unit volume", unit="1/length^3"
    )
    initial_radius: float = param(
        0.0, doc="Initial dead_leaves: radius of the spherical leaves", unit="length"
    )
    boundary_cells: str = param(
        "divide", doc="The cells of the initial tessellation that the faces of the window "
        "cut: divide, or keep undivided (León et al. 2020)", kind="str",
    )  # fmt: skip
    division: str = param(
        "uniform", doc="Offset of a dividing plane: uniform over the projection of the cell "
        "(a STIT) or gaussian about its middle (León et al. 2020)", kind="str",
    )  # fmt: skip
    spread: float = param(
        0.1, doc="Division gaussian: standard deviation of the offset over the width of the "
        "cell along the normal",
    )  # fmt: skip
    lifetime: str = param(
        "width", doc="Rate of division of a cell: width (γ times its mean width, a STIT) or "
        "volume (N_V times its volume, N_V the cells per unit volume of the STIT of the same "
        "γ; León et al. 2020)", kind="str",
    )  # fmt: skip

    def _validate(self) -> None:
        super()._validate()
        if self.initial not in ("none", "poisson", "stit", *CELL_INITIALS):
            raise ValueError("initial: none, poisson, stit, voronoi or dead_leaves, got "
                             f"{self.initial!r}")  # fmt: skip
        check_positive(self.initial_density, "initial_density", allow_zero=True)
        check_positive(self.initial_intensity, "initial_intensity", allow_zero=True)
        check_positive(self.initial_radius, "initial_radius", allow_zero=True)
        if self.initial in ("poisson", "stit") and not self.initial_density > 0:
            raise ValueError("initial_density: the surface density of the initial tessellation")
        if self.initial == "voronoi" and not self.initial_intensity > 0:
            raise ValueError("initial_intensity: the germs per unit volume of the Voronoi cells")
        if self.initial == "dead_leaves" and not self.initial_radius > 0:
            raise ValueError("initial_radius: the radius of the leaves")
        if self.initial in CELL_INITIALS and self.boundary_thickness > 0:
            raise ValueError("boundary_thickness: walls for the STITs of the window, not of "
                             "the classes of an initial tessellation")  # fmt: skip
        if self.boundary_cells not in ("divide", "keep"):
            raise ValueError(f"boundary_cells: divide or keep, got {self.boundary_cells!r}")
        if self.boundary_cells == "keep" and self.initial == "none":
            raise ValueError("boundary_cells keep: the cells of an initial tessellation")
        if self.division not in ("uniform", "gaussian"):
            raise ValueError(f"division: uniform or gaussian, got {self.division!r}")
        check_positive(self.spread, "spread")
        if self.lifetime not in ("width", "volume"):
            raise ValueError(f"lifetime: width or volume, got {self.lifetime!r}")

    @property
    def is_stit(self) -> bool:
        """Whether the rules are those of a STIT (the initial tessellation aside)."""
        return self.division == "uniform" and self.lifetime == "width"

    def _rules(self, domain: Domain) -> dict:
        gamma = self.gamma(domain)
        rate = 1.0
        if self.lifetime == "volume":
            rate = mean_values(gamma, *self.zetas())["N3"] if self.bounded_cells() else 1.0
        window = self.initial in ("none", "poisson", "stit")
        return dict(normals=None if self.axes is not None else self.normals, axes=self.axes,
                    initial=self.initial if window else "none",
                    initial_density=float(self.initial_density) if window else 0.0,
                    division=self.division, spread=float(self.spread), lifetime=self.lifetime,
                    volume_rate=rate,
                    frozen_boundary=window and self.boundary_cells == "keep")  # fmt: skip

    @property
    def has_level_set(self) -> bool:
        return self.initial not in CELL_INITIALS and super().has_level_set

    def initial_model(self) -> Model:
        """The model of the initial tessellation whose classes hold a STIT each: the
        Poisson-Voronoi tessellation, or the dead leaves of spheres (complete coverage)."""
        if self.initial == "voronoi":
            from morphogen.models.tessellation import Voronoi

            return Voronoi(intensity=float(self.initial_intensity))
        if self.initial == "dead_leaves":
            from morphogen.distributions import Constant
            from morphogen.models.deadleaves import DeadLeavesModel

            return DeadLeavesModel(radius=Constant(float(self.initial_radius)))
        raise ValueError("the initial tessellation of classes: voronoi or dead_leaves")

    def _generate_in_classes(self, domain: Domain, rng, seed_info) -> StitCellsStructure:
        initial = self.initial_model().generate(domain, int(rng.integers(0, 2**63 - 1)))
        lower, upper, touch = _class_boxes(initial, domain)
        rules = self._rules(domain)
        gamma = self.gamma(domain)
        trees = []
        for k in range(len(lower)):
            frozen = self.boundary_cells == "keep" and bool(touch[k])
            if frozen or not np.all(upper[k] > lower[k]):  # undivided, or out of the window
                trees.append((np.zeros((1, 3)), np.zeros(1), np.array([[-1, -1]])))
                continue
            normals, offsets, children, _ = simulate(lower[k], upper[k], gamma, rng, **rules)
            trees.append((normals, offsets, children))
        count = sum(int(np.sum(np.asarray(c)[:, 0] < 0)) for _, _, c in trees)
        return StitCellsStructure(domain, initial, trees, _keys(rng, count),
                                  self.phase_fractions, model=self, seed=seed_info)  # fmt: skip

    def _check_domain(self, domain: Domain) -> None:
        if domain.periodic:
            raise ValueError(
                "model stit_tessellation: the cells of a STIT are cut inside its window and "
                "do not wrap around a periodic box; use a non-periodic domain (periodic: false)"
            )

    def generate(self, domain: Domain, seed: SeedLike = None):
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        if self.initial in CELL_INITIALS:
            return self._generate_in_classes(domain, rng, seed_info)
        normals, offsets, children, cells = simulate(
            domain.lower, domain.upper, self.gamma(domain), rng, **self._rules(domain)
        )
        return StitStructure(
            domain, normals, offsets, children, _keys(rng, len(cells)), self.phase_fractions,
            boundary_thickness=self.boundary_thickness, boundary_phase=self.wall_phase or 0,
            cells=cells, model=self, seed=seed_info,
        )  # fmt: skip

    def _equivalent(self, domain: Domain | None = None) -> StitTessellation:
        """The STIT of the summed surface density ``γ + γ_0``, whose one-cell probabilities,
        typical cell, covariance and openings the divisions of an initial Poisson or STIT
        tessellation share: a set ``K`` lies in one cell when no initial plane and no later
        division meets it, ``exp(-(γ_0 + γ) b(K))`` (the STIT in a cell is that of space seen
        through it). Started from a STIT it is that STIT (stability under iteration)."""
        extra = float(self.initial_density) if self.initial != "none" else 0.0
        return replace(self, surface_density=self.gamma(domain) + extra, intensity=None,
                       n_cells=None, initial="none", initial_density=0.0)  # fmt: skip

    def _require_stit(self, what: str) -> None:
        if not self.is_stit:
            raise NotImplementedError(f"{what}: for the rules of a STIT (division uniform, "
                                      "lifetime width)")  # fmt: skip

    def same_class(self, h, direction=None, *, domain: Domain | None = None) -> np.ndarray:
        """Started from the classes of a Voronoi tessellation or of dead leaves: the
        probability that two points ``h`` apart lie in one cell, that they lie in one class
        times that no division of its STIT separates them, ``P_0(h) exp(-λ(h) |h|)``
        (Remark 7.2: the STIT of a class is that of space seen through it, independent of
        the class); ``P_0`` that of Gilbert for the Voronoi cells
        (:func:`~morphogen.models.superposition.voronoi_same_cell`), ``r / (2 - r)`` for
        the leaves (:meth:`~morphogen.models.deadleaves.DeadLeavesModel.same_leaf_probability`)."""
        if self.initial not in CELL_INITIALS:
            raise ValueError("same_class: for the initial classes voronoi or dead_leaves")
        self._require_stit("the probability of one cell")
        h = np.abs(np.asarray(h, dtype=float))
        v = np.array([1.0, 0.0, 0.0]) if direction is None else np.asarray(direction, float)
        stit = np.exp(-self.chord_intensity(v, domain) * h)
        if self.initial == "voronoi":
            from morphogen.models.superposition import voronoi_same_cell

            first = voronoi_same_cell(h, float(self.initial_intensity), 3)
        else:
            first = self.initial_model().same_leaf_probability(h)
        return np.reshape(np.asarray(first, dtype=float), h.shape) * stit

    def cell_intensity(self, domain: Domain | None = None) -> float:
        """Started from Poisson-Voronoi cells (isotropic normals): the cells per unit
        volume, ``θ E N(C)`` over the typical Voronoi cell ``C``, ``E N(K) = 1 + γ b(K) +
        π γ^2 S(K) / 32 + π γ^3 V(K) / 48`` the mean number of the cells of a STIT (those of
        Poisson planes) that meet a convex ``K``: the planes, lines and nodes of the planes
        that meet it; with the means of the Voronoi cell (Meijering 1953) ``E V = 1/θ``,
        ``E S = 5.8209 θ^(-2/3)`` and ``E b = L_V / 4θ = 1.4580 θ^(-1/3)``: ``N_V = θ +
        1.4580 γ θ^(2/3) + 0.57147 γ^2 θ^(1/3) + π γ^3 / 48``."""
        if self.initial != "voronoi" or not self.law().isotropic:
            raise NotImplementedError("cell_intensity: from Poisson-Voronoi cells, isotropic")
        self._require_stit("the cells per unit volume")
        theta, gamma = float(self.initial_intensity), self.gamma(domain)
        width = (16.0 / 15.0) * (0.75 ** (1.0 / 3.0)) * math.pi ** (5.0 / 3.0) * math.gamma(
            4.0 / 3.0) / 4.0  # fmt: skip
        area = (256.0 * math.pi / 3.0) ** (1.0 / 3.0) * math.gamma(5.0 / 3.0)
        return (theta + gamma * width * theta ** (2.0 / 3.0)
                + math.pi * gamma**2 * area / 32.0 * theta ** (1.0 / 3.0)
                + math.pi * gamma**3 / 48.0)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The mean number of cells meeting the box, that of Poisson planes: the typical
        cells are the same (:func:`~morphogen.models.poisson_mosaic.expected_cells`). With
        lives set by the volumes, each division adds a cell at the rate ``N_V`` times the
        volume of the box, whatever the cells: ``E N = E N_0 + N_V V``, exactly."""
        self._check_domain(domain)
        if self.initial in CELL_INITIALS:  # the cells per unit volume (without the edges)
            if self.initial == "voronoi" and self.is_stit and self.law().isotropic:
                return self.cell_intensity(domain) * domain.volume
            return None
        if self.lifetime == "volume":
            first = 1.0
            if self.initial != "none":
                first = replace(self, surface_density=float(self.initial_density),
                                intensity=None, n_cells=None, initial="none",
                                initial_density=0.0, division="uniform",
                                lifetime="width").expected_count(domain)  # fmt: skip
            return first + self._rules(domain)["volume_rate"] * domain.volume
        self._require_stit("the mean number of cells")
        if self.initial != "none":
            return self._equivalent(domain).expected_count(domain)
        return super().expected_count(domain)

    def covariance(self, h, direction=None, *, phase: int = 1, domain: Domain | None = None):
        """``C(h) = p^2 + p q exp(-λ(h) |h|)``, that of the Poisson mosaic (§8.6); without
        walls. Started from Poisson planes or a STIT: that of the summed density."""
        if self.boundary_thickness > 0:
            raise NotImplementedError("covariance of a STIT mosaic: without walls")
        self._require_stit("the covariance")
        if self.initial in CELL_INITIALS:  # the phases drawn per cell: p^2 + p q P(h)
            f = float(self.phase_fractions[phase])
            return f * f + f * (1.0 - f) * self.same_class(h, direction, domain=domain)
        if self.initial != "none":
            return self._equivalent(domain).covariance(h, direction, phase=phase, domain=domain)
        return super().covariance(h, direction, phase=phase, domain=domain)

    def opening_density(self, domain: Domain | None = None) -> float:
        self._require_stit("the opening size distribution")
        if self.initial in CELL_INITIALS:
            raise NotImplementedError("openings: the cells of a STIT (none, poisson or stit)")
        return self.gamma(domain) + (float(self.initial_density) if self.initial != "none"
                                     else 0.0)  # fmt: skip

    def zetas(self) -> tuple[float, float]:
        """``ζ2 = E|u1 x u2|`` and ``ζ3 = E|det(u1, u2, u3)|`` over independent normals."""
        law = self.law()
        return law.mean_spanned(2), law.mean_minor(range(3))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        if self.initial in CELL_INITIALS:  # the fractions, and the cells per unit volume
            out = {f"volume_fraction_{k}": float(f) for k, f in enumerate(self.phase_fractions)}
            if len(self.phase_fractions) >= 2:
                out["volume_fraction"] = float(self.phase_fractions[1])
            if (self.initial == "voronoi" and self.is_stit and self.law().isotropic
                    and (domain is not None or self.surface_density is not None)):  # fmt: skip
                out["cell_intensity"] = self.cell_intensity(domain)
            return out
        if not self.is_stit:  # a modified STIT: the fractions, and the cells of a box
            out = {f"volume_fraction_{k}": float(f) for k, f in enumerate(self.phase_fractions)}
            if len(self.phase_fractions) >= 2:
                out["volume_fraction"] = float(self.phase_fractions[1])
            if self.lifetime == "volume" and domain is not None:
                out["expected_cells"] = self.expected_count(domain)
            return out
        if self.initial == "stit":  # a STIT again, of the summed density
            return self._equivalent(domain).theory(domain)
        if self.initial == "poisson":  # Poisson cells of the summed density, not face to face
            out = PoissonMosaic.theory(self._equivalent(domain), domain)
            for key in [k for k in out if k.startswith(("euler_density", "edge_density"))]:
                del out[key]
            return out
        out = super().theory(domain)
        if self.surface_density is None and self.intensity is None and domain is None:
            return out
        for key in [k for k in out if k.startswith("euler_density")]:
            del out[key]  # the mosaic's Euler characteristic needs faces shared face to face
        gamma = self.gamma(domain)
        zeta2, zeta3 = self.zetas()
        out["edge_density"] = gamma * gamma * zeta2  # twice that of Poisson planes
        if not self.bounded_cells() and zeta2 > 0.0:  # normals in a plane: prisms
            nw = planar_mean_values(gamma, zeta2)
            out.update(edge_density=0.0, planar_node_intensity=nw["N0"],
                       planar_cell_intensity=nw["N2"], planar_mean_cell_area=nw["A2"],
                       planar_mean_edge_length=nw["U1"],
                       planar_mean_cell_contacts=nw["N20"])  # fmt: skip
        if self.bounded_cells():
            nw = mean_values(gamma, zeta2, zeta3)
            out.update(node_intensity=nw["N0"], face_intensity=nw["N2"],
                       mean_cell_width=nw["B3"], mean_face_area=nw["A2"],
                       mean_edge_length=nw["U1"], mean_cell_nodes=nw["N30"],
                       mean_cell_contacts=nw["N32"],
                       mean_cell_tessellation_edges=nw["N31"])  # fmt: skip
        return out


@register
@dataclass(frozen=True)
class StitTree(Model):
    """Random trees of the divisions of a STIT (Jeulin 2021, Remark 7.2): the cells of the
    STIT of a window, divided until time 1, are the nodes of a binary tree, each division a
    node and its two halves its children, the lives of the cells (exponential, of rate
    ``Λ([C])``) the lengths of the branches in time: a Markov branching process whose
    rates fall as the cells shrink (§5.9.2). The tree is embedded in the cells: its root
    at the centre of the window, each other node at a point of its cell (uniform, or the
    centre of its vertices), a branch from the node of a cell to those of its halves,
    inside the cell (it is convex); the branches are tubes whose radius tapers by
    generations. The book leaves the embedding open: this is one."""

    name = "stit_tree"
    family = "Tessellations and polycrystals"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "tree"}

    surface_density: float = param(
        1.0, doc="Surface density of the STIT whose divisions make the tree", unit="1/length"
    )
    radius: float = param(0.1, doc="Radius of the branches from the root", unit="length")
    taper: float = param(0.85, doc="Factor of the radius from a generation to the next")
    node: str = param(
        "uniform", doc="The point of a cell: uniform (at random in it) or centroid (the centre "
        "of its vertices)", kind="str",
    )  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.surface_density, "surface_density")
        check_positive(self.radius, "radius")
        if not 0.0 < float(self.taper) <= 1.0:
            raise ValueError("taper: in (0, 1]")
        if self.node not in ("uniform", "centroid"):
            raise ValueError(f"node: uniform or centroid, got {self.node!r}")

    @property
    def supports_periodic(self) -> bool:
        return False

    def tree(self, domain: Domain, rng) -> dict:
        """The tree of a realization: for each node, its cell, parent (-1 for the root),
        generation, point, birth and division times (1 for the leaves)."""
        if domain.periodic:
            raise ValueError("model stit_tree: the divisions of a STIT are made in a window, "
                             "not in a periodic box")  # fmt: skip
        normals, offsets, children, _, born, died = simulate(
            domain.lower, domain.upper, float(self.surface_density), rng, record=True
        )
        cells = _replay(domain.lower, domain.upper, normals, offsets, children, every=True)
        n = len(children)
        parent = np.full(n, -1, dtype=np.int64)
        generation = np.zeros(n, dtype=np.int64)
        for k in range(n):  # the children come after their parent
            for c in children[k]:
                if c >= 0:
                    parent[c] = k
                    generation[c] = generation[k] + 1
        points = np.empty((n, 3))
        points[0] = 0.5 * (np.asarray(domain.lower) + np.asarray(domain.upper))
        for k in range(1, n):
            points[k] = _point_in(cells[k], rng) if self.node == "uniform" else (
                cells[k].vertices.mean(axis=0))  # fmt: skip
        return dict(cells=cells, parent=parent, generation=generation, points=points,
                    born=born, died=died, leaves=int(np.sum(children[:, 0] < 0)))  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None):
        from morphogen.models.union import PrimitiveUnion
        from morphogen.primitives import Segments

        rng, seed_info = make_rng(seed)
        t = self.tree(domain, rng)
        k = np.flatnonzero(t["parent"] >= 0)
        start, end = t["points"][t["parent"][k]], t["points"][k]
        radii = float(self.radius) * float(self.taper) ** (t["generation"][k] - 1.0)
        micro = PrimitiveUnion(domain, segments=Segments(start, end, radii, round_caps=True),
                               model=self, seed=seed_info)  # fmt: skip
        life = t["died"][1:] - t["born"][1:]
        micro.metadata["summary"] = {
            "branches": len(k), "leaves": t["leaves"],
            "deepest_generation": int(t["generation"].max(initial=0)),
            "mean_branch_time": float(life.mean()) if len(life) else 0.0,
        }  # fmt: skip
        return micro

    def expected_count(self, domain: Domain) -> float:
        """The mean number of leaves, the cells of the STIT of the window."""
        return StitTessellation(surface_density=float(self.surface_density)).expected_count(domain)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {"surface_density": float(self.surface_density)}
        if domain is not None:
            leaves = self.expected_count(domain)
            out.update(expected_leaves=leaves, expected_branches=2.0 * (leaves - 1.0),
                       root_division_rate=float(self.surface_density)
                       * Cell.box(domain.lower, domain.upper).mean_width())  # fmt: skip
        return out


def _point_in(cell: Cell, rng, tries: int = 2000) -> np.ndarray:
    """A point uniform in a convex cell (rejection in its bounding box; the centre of its
    vertices for a cell too thin to be hit)."""
    lo, hi = cell.vertices.min(axis=0), cell.vertices.max(axis=0)
    for _ in range(max(1, tries // 64)):
        x = lo + rng.random((64, 3)) * (hi - lo)
        inside = np.all(x @ cell.normals.T <= cell.offsets, axis=1)
        if inside.any():
            return x[int(np.argmax(inside))]
    return cell.vertices.mean(axis=0)


__all__ = [
    "CELL_INITIALS",
    "MAX_CELLS",
    "Cell",
    "StitCellsStructure",
    "StitStructure",
    "StitTessellation",
    "StitTree",
    "edge_corrected_mean",
    "mean_values",
    "planar_mean_values",
    "simulate",
]
