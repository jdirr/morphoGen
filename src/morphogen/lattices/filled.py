"""Plane lattices of walls whose cells are filled with a soft solid, compressed along their columns:
their buckling, their path in large rotations, and the share of the load that the fill bears
(theory.md §496).

A foam, an elastomer or a composite grown in place between the walls of a lattice is a thousand
times softer than them, and bears little by itself; but it holds them sideways, which a slender
wall asks for. :class:`FilledLattice` takes a plane frame of flat struts
(:class:`~morphogen.lattices.buckling.StrutFrame`: the walls, their depth along z) and a
:class:`Fill`:

* **walls**: plane Timoshenko beams in large rotations, elastic, or elastic and plastic over the
  thickness (``strength``, ``hardening``), which may break at a strain of their surface
  (``rupture``);
* **fill**: a compressible neo-Hookean solid in plane stress or plane strain, on triangles of six
  nodes that follow the walls, bonded to them;
* **platens**: the ends of the columns as in :func:`~morphogen.lattices.stayed.platens`, and the
  fill against them ``bonded``, ``sliding`` without friction, or not touching them (``none``).

:meth:`FilledLattice.buckling` gives the linear critical loads, :meth:`FilledLattice.press` the
path, whose every state is a stable equilibrium (no negative pivot of its tangent). Without a fill
the same class follows the bare lattice, with walls that yield or break (:func:`press`).

Left out: the contact of the walls with each other and the fill that comes off the walls or cracks;
the fill goes on under the thickness of the walls (a few per cent of it), and its depth is that of
the deepest walls even where the stays are shallower.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import scipy.sparse as sp

from morphogen._sparse import SymmetricFactors
from morphogen.lattices.buckling import StrutFrame, _eigen, end_faces, section_stiffness
from morphogen.lattices.stayed import ENDS, wavy_shape

__all__ = [
    "FILL_ENDS",
    "PLANES",
    "Fill",
    "FilledBuckling",
    "FilledLattice",
    "FilledPath",
    "press",
]

#: The state of the fill over the depth: free faces, or held ones
PLANES = ("stress", "strain")
#: The fill against the platens: bonded, sliding without friction, or not touching them
FILL_ENDS = ("bonded", "sliding", "none")
#: The Gauss points over the thickness of a wall that yields
LAYERS = 10
#: What a broken beam keeps of its stiffness
RESIDUAL = 1e-6


@dataclass(frozen=True)
class Fill:
    """The solid between the walls: its Young's modulus and Poisson's ratio at small strains, its
    ``density``, its state over the depth (``plane``, :data:`PLANES`) and its ``depth`` (by
    default that of the deepest walls)."""

    young: float
    poisson: float = 0.3
    density: float = 0.0
    plane: str = "stress"
    depth: float | None = None

    def __post_init__(self):
        if not self.young > 0:
            raise ValueError("fill: a positive Young's modulus (no fill: None)")
        if not -1.0 < self.poisson < 0.5:
            raise ValueError("fill: a Poisson's ratio in (-1, 0.5)")
        if self.plane not in PLANES:
            raise ValueError(f"fill: plane one of {', '.join(PLANES)}, got {self.plane!r}")
        if self.density < 0 or (self.depth is not None and not self.depth > 0):
            raise ValueError("fill: a density of 0 or more, a positive depth")

    @property
    def lame(self) -> tuple[float, float]:
        """Lamé's coefficients ``λ`` and ``μ``."""
        mu = self.young / 2.0 / (1.0 + self.poisson)
        return 2.0 * mu * self.poisson / (1.0 - 2.0 * self.poisson), mu

    def response(self, f: np.ndarray, tangent: bool = True):
        """The energy, the first Piola-Kirchhoff stress (m x 2 x 2) and its tangent ``∂P_iJ /
        ∂F_kL`` (m x 2 x 2 x 2 x 2; None if not asked for) of the deformation gradients ``f``
        (m x 2 x 2) of the plane; None if an element is turned inside out."""
        lam, mu = self.lame
        jac = f[:, 0, 0] * f[:, 1, 1] - f[:, 0, 1] * f[:, 1, 0]
        if not np.all(jac > 1e-6):
            return None
        inv = np.empty_like(f)  # the transpose of the inverse
        inv[:, 0, 0], inv[:, 1, 1] = f[:, 1, 1] / jac, f[:, 0, 0] / jac
        inv[:, 0, 1], inv[:, 1, 0] = -f[:, 1, 0] / jac, -f[:, 0, 1] / jac
        logs = np.log(jac)
        square = np.ones_like(jac)  # the stretch of the depth, squared
        if self.plane == "stress":  # no stress across: μ (s - 1) + λ (ln J + ln(s) / 2) = 0
            square = np.exp(-2.0 * lam * logs / (lam + 2.0 * mu))
            for _ in range(50):
                step = (mu * (square - 1.0) + lam * (logs + 0.5 * np.log(square))) / (
                    mu + 0.5 * lam / square
                )
                square = np.maximum(square - step, 0.1 * square)
                if np.abs(step).max() <= 1e-14:
                    break
        volume = logs + 0.5 * np.log(square)
        energy = 0.5 * mu * ((f**2).sum(axis=(1, 2)) + square - 3.0) - mu * volume
        energy += 0.5 * lam * volume**2
        pull = mu - lam * volume  # μ s in plane stress
        stress = mu * f - pull[:, None, None] * inv
        if not tangent:
            return energy, stress, None
        k = pull[:, None, None, None, None] * np.einsum("mkJ,miL->miJkL", inv, inv)
        k += mu * np.einsum("ik,JL->iJkL", np.eye(2), np.eye(2))
        through = np.full_like(jac, lam)
        if self.plane == "stress":
            through = 2.0 * mu * square * lam / (lam + 2.0 * mu * square)
        k += through[:, None, None, None, None] * np.einsum("miJ,mkL->miJkL", inv, inv)
        return energy, stress, k


@dataclass
class FilledBuckling:
    """The linear buckling of a :class:`FilledLattice`: the critical ``loads`` (ascending), the
    ``modes`` (the translations of the nodes, modes x nodes x 2, their largest 1), and before it the
    ``stiffness`` and the ``fill_share`` of the load that the fill bears."""

    loads: np.ndarray
    modes: np.ndarray
    stiffness: float
    fill_share: float


@dataclass
class FilledPath:
    """A :class:`FilledLattice` pressed between its platens: at each step the ``shortening``, the
    ``force``, the part that the fill bears (``fill_force``, a mean over the height), the largest
    strain of tension at the surface of the walls (``strain``) and plastic strain (``plastic``);
    the ``displacements`` (steps x degrees of freedom), the ``fractures`` (the shortening and the
    struts that break) and ``info``. A step with fractures comes twice, before and after them."""

    lattice: FilledLattice
    shortening: np.ndarray
    force: np.ndarray
    fill_force: np.ndarray
    strain: np.ndarray
    plastic: np.ndarray
    displacements: np.ndarray
    fractures: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def peak(self) -> float:
        """The largest force of the path."""
        return float(self.force.max())

    @property
    def at_peak(self) -> float:
        """The shortening at the largest force."""
        return float(self.shortening[int(np.argmax(self.force))])

    @property
    def first_peak(self) -> float:
        """The first maximum of the force that it falls from by more than 1 % (else the largest
        force)."""
        top = self.force[0]
        for value in self.force[1:]:
            if value < 0.99 * top:
                break
            top = max(top, value)
        return float(top)

    @property
    def stiffness(self) -> float:
        """The stiffness of the first step."""
        return float(self.force[1] / self.shortening[1])

    @property
    def fill_share(self) -> float:
        """The share of the largest force that the fill bears."""
        k = int(np.argmax(self.force))
        return float(self.fill_force[k] / self.force[k])

    def force_at(self, shortening) -> np.ndarray:
        """The force at a shortening, between the steps (after the fractures of a step); nan
        beyond the end of the path."""
        last = np.r_[np.diff(self.shortening) > 0, True]
        return np.interp(shortening, self.shortening[last], self.force[last], right=np.nan)

    def moved(self, step: int = -1) -> np.ndarray:
        """The places of the nodes at a step (n x 2)."""
        lattice = self.lattice
        return lattice.X + self.displacements[step][: 2 * lattice.n_nodes].reshape(-1, 2)


def _outline(points: np.ndarray, outline) -> np.ndarray:
    """The corners (counter-clockwise) of the convex outline of the fill."""
    from scipy.spatial import ConvexHull

    if isinstance(outline, str):
        if outline == "hull":
            corners = points
        elif outline == "box":
            (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
            corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        else:
            raise ValueError("outline: 'hull', 'box' or the corners of a convex polygon")
        return corners[ConvexHull(corners).vertices]
    corners = np.asarray(outline, dtype=float)
    if corners.ndim != 2 or corners.shape[1] != 2 or len(corners) < 3:
        raise ValueError("outline: 'hull', 'box' or the corners (n x 2) of a convex polygon")
    hull = ConvexHull(corners).vertices
    if len(hull) != len(corners):
        raise ValueError("outline: a convex polygon")
    size = np.ptp(corners, axis=0).max()
    both = ConvexHull(np.vstack([corners, points]))
    if both.volume > ConvexHull(corners).volume + 1e-9 * size**2:
        raise ValueError("outline: it holds all the walls")
    return corners[hull]


def _crossing(points: np.ndarray, struts: np.ndarray) -> np.ndarray:
    """The pairs of struts that cross or touch elsewhere than at a node that they share."""
    a, b = points[struts[:, 0]], points[struts[:, 1]]
    i, j = np.triu_indices(len(struts), 1)
    shared = (struts[i][:, :, None] == struts[j][:, None, :]).any(axis=(1, 2))

    def side(p, q, r):
        u, v = q - p, r - p
        return (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.linalg.norm(u, axis=1)

    tol = 1e-9 * np.ptp(points, axis=0).max()
    d1, d2 = side(a[i], b[i], a[j]), side(a[i], b[i], b[j])
    d3, d4 = side(a[j], b[j], a[i]), side(a[j], b[j], b[i])
    meet = (np.minimum(d1, d2) < tol) & (np.maximum(d1, d2) > -tol)
    meet &= (np.minimum(d3, d4) < tol) & (np.maximum(d3, d4) > -tol)
    line = np.maximum(np.abs(d1), np.abs(d2)) < tol  # on one line: do they overlap?
    along = (b[i] - a[i]) / np.linalg.norm(b[i] - a[i], axis=1)[:, None]
    s0, s1 = ((a[j] - a[i]) * along).sum(axis=1), ((b[j] - a[i]) * along).sum(axis=1)
    length = np.linalg.norm(b[i] - a[i], axis=1)
    overlap = np.minimum(length, np.maximum(s0, s1)) - np.maximum(0.0, np.minimum(s0, s1)) > tol
    bad = np.where(line, overlap, meet & ~shared)
    return np.column_stack([i[bad], j[bad]])


class FilledLattice:
    """A plane lattice of walls with its fill, meshed (see the module): ``frame``, of flat struts in
    the plane x y whose depth is along z; ``fill``, or None; ``outline`` of the fill: the convex
    ``hull`` of the nodes of the frame, their ``box``, or the corners of a convex polygon that holds
    them; ``size`` of the triangles (by default a fifth of the longest strut, and no more than a
    third of the shortest); ``elements``: the beams of a strut at least; ``shear``: ``cowper`` or
    ``none``.

    ``X`` holds the nodes (n x 2), those of the walls first, the nodes of the frame the very first
    (``n_wall`` of them have a rotation); ``beams`` the pairs of nodes, ``strut`` the strut of each;
    ``triangles`` the six nodes of each triangle. The degrees of freedom: two translations per node,
    then the rotations of the nodes of the walls."""

    def __init__(self, frame: StrutFrame, fill: Fill | None = None, *, outline="hull",
                 size: float | None = None, elements: int = 6, shear="cowper"):  # fmt: skip
        if frame.flats is None or not frame.flat.all():
            raise ValueError("filled lattice: a frame of flat struts (flats)")
        if np.ptp(frame.nodes[:, 2]) > 1e-9 * np.ptp(frame.nodes, axis=0).max():
            raise ValueError("filled lattice: a plane frame, of constant z")
        if np.abs(frame.across[:, :2]).max() > 1e-9 * np.abs(frame.across).max():
            raise ValueError("filled lattice: walls whose depth is along z")
        self.frame, self.fill = frame, fill
        points = frame.nodes[:, :2]
        used = np.unique(frame.struts)
        if len(used) != len(points):
            raise ValueError("filled lattice: every node of the frame on a strut")
        cross = _crossing(points, frame.struts)
        if fill is not None and len(cross):
            raise ValueError(
                f"filled lattice: struts {cross[0].tolist()} cross or overlap away from a node "
                "that they share"
            )
        length = frame.lengths()
        if size is None:
            size = min(length.max() / 5.0, length.min() / 3.0)
        if not size > 0:
            raise ValueError("size: a positive size of the triangles")
        self.size = float(size)
        pieces = np.maximum(int(elements), 1) * np.ones(len(length), dtype=int)
        if fill is not None:  # two beams along the side of a triangle
            pieces = 2 * np.maximum(np.ceil(length / size - 1e-9), np.ceil(pieces / 2)).astype(int)
        self._walls(points, pieces)
        self.triangles = np.zeros((0, 6), dtype=np.int64)
        self.outline = None
        if fill is not None:
            self.outline = _outline(points, outline)
            self._triangulate(pieces)
        self.young = frame.young[self.strut]
        self.thickness, self.depth = frame.flats[self.strut].T
        sections = section_stiffness(0.5 * self.thickness, 0.0, self.young,
                                     frame.poisson[self.strut], shear,
                                     frame.flats[self.strut])  # fmt: skip
        self.EA, self.EI, self.kGA = sections[0], sections[1][:, 1], sections[3]
        bottom, top = frame.metadata.get("bottom"), frame.metadata.get("top")
        if bottom is None or top is None:
            bottom, top = end_faces(frame.nodes, used, "y")
        self.bottom, self.top = np.asarray(bottom), np.asarray(top)
        self.low, self.height = float(points[self.bottom, 1].mean()), 0.0
        self.height = float(points[self.top, 1].mean()) - self.low
        # the nodes of the fill on the platens (elsewhere than at the ends of the columns)
        y, tol = self.X[:, 1], 1e-9 * self.height
        ends = np.r_[self.bottom, self.top]
        self.fill_bottom = np.setdiff1d(np.flatnonzero(y <= self.low + tol), ends)
        self.fill_top = np.setdiff1d(np.flatnonzero(y >= self.low + self.height - tol), ends)
        self._geometry()

    # -- the mesh -----------------------------------------------------------------------------

    def _walls(self, points, pieces) -> None:
        """The nodes and the beams of the struts, ``pieces`` beams each."""
        nodes, beams, strut, chains = [points], [], [], []
        count = len(points)
        for k, (a, b) in enumerate(self.frame.struts):
            n = int(pieces[k])
            s = np.arange(1, n)[:, None] / n
            nodes.append((1.0 - s) * points[a] + s * points[b])
            chain = np.r_[a, np.arange(count, count + n - 1), b]
            count += n - 1
            beams.append(np.column_stack([chain[:-1], chain[1:]]))
            strut.append(np.full(n, k))
            chains.append(chain)
        self.X = np.vstack(nodes)
        self.beams, self.strut = np.vstack(beams), np.concatenate(strut)
        self.chains, self.n_wall = chains, count

    def _triangulate(self, pieces) -> None:
        """The triangles of six nodes of the fill, between the walls and the outline."""
        from scipy.spatial import cKDTree

        from morphogen.mesh.polycrystal import _triangulate_pslg

        h = self.size
        tol = 1e-9 * np.ptp(self.outline, axis=0).max()
        corners = [int(c) for chain in self.chains for c in chain[::2]]
        corners = np.unique(corners)  # of the nodes of the walls, those at the corners
        pts = self.X[corners]
        number = {int(c): k for k, c in enumerate(corners)}
        sides = {
            tuple(sorted((number[int(a)], number[int(b)])))
            for chain in self.chains
            for a, b in zip(chain[:-2:2], chain[2::2], strict=True)
        }
        extra, count = [], len(pts)
        # the outline, cut at the nodes of the walls on it and into sides of about h
        vertex = {}
        for k, corner in enumerate(self.outline):
            d = np.linalg.norm(pts - corner, axis=1)
            if d.min() <= tol:
                vertex[k] = int(np.argmin(d))
            else:
                vertex[k] = count
                extra.append(corner[None])
                count += 1
        for k, corner in enumerate(self.outline):
            last = (k + 1) % len(self.outline)
            along = self.outline[last] - corner
            length = float(np.linalg.norm(along))
            s = (pts - corner) @ along / length**2
            off = np.abs((pts - corner) @ np.array([-along[1], along[0]])) / length
            on = np.flatnonzero((off <= tol) & (s > tol / length) & (s < 1.0 - tol / length))
            on = on[np.argsort(s[on])]
            stops = [(0.0, vertex[k]), *((float(s[i]), int(i)) for i in on), (1.0, vertex[last])]
            for (s0, a), (s1, b) in pairwise(stops):
                if tuple(sorted((a, b))) in sides:
                    continue  # along a wall
                n = max(1, int(np.ceil((s1 - s0) * length / h - 1e-9)))
                inner = s0 + (s1 - s0) * np.arange(1, n) / n
                extra.append(corner + inner[:, None] * along)
                ring = [a, *range(count, count + n - 1), b]
                count += n - 1
                sides.update(tuple(sorted(e)) for e in pairwise(ring))
        edge = np.vstack([pts, *extra])
        # inside: a hexagonal grid, away from the walls and the outline
        x0, x1 = edge.min(axis=0), edge.max(axis=0)
        rows = np.arange(x0[1], x1[1], h * np.sqrt(0.75))
        grid = np.vstack([np.column_stack([np.arange(x0[0] + 0.5 * h * (i % 2), x1[0], h),
                                           np.full(len(np.arange(x0[0] + 0.5 * h * (i % 2), x1[0],
                                                                 h)), y)])
                          for i, y in enumerate(rows)])  # fmt: skip
        ring = self.outline
        inside = np.ones(len(grid), dtype=bool)
        for k, corner in enumerate(ring):
            along = ring[(k + 1) % len(ring)] - corner
            normal = np.array([-along[1], along[0]]) / np.linalg.norm(along)
            inside &= (grid - corner) @ normal > 0.55 * h
        grid = grid[inside]
        grid = grid[cKDTree(edge).query(grid)[0] > 0.72 * h]
        all_pts = np.vstack([edge, grid])
        for sweep in range(4):  # smoothed: the inner nodes at the middle of their neighbours
            tri = _triangulate_pslg(all_pts, sorted(sides))
            if sweep == 3 or not len(grid):
                break
            total, weight = np.zeros_like(all_pts), np.zeros(len(all_pts))
            for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
                np.add.at(total, tri[:, a], all_pts[tri[:, b]])
                np.add.at(weight, tri[:, a], 1.0)
            all_pts[len(edge) :] = total[len(edge) :] / weight[len(edge) :, None]
        p = all_pts[tri]
        d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        tri = tri[area > 1e-6 * h**2]  # (flat ones, along a side of the outline)
        # the middles of the sides: those of the walls are their nodes, the others are new
        middle = {}
        for chain in self.chains:
            for k in range(0, len(chain) - 1, 2):
                a, b = number[int(chain[k])], number[int(chain[k + 2])]
                middle[(min(a, b), max(a, b))] = int(chain[k + 1])
        where = np.r_[corners, np.arange(self.n_wall, self.n_wall + len(all_pts) - len(corners))]
        new = [self.X, all_pts[len(corners) :]]
        count = self.n_wall + len(all_pts) - len(corners)
        six = np.empty((len(tri), 6), dtype=np.int64)
        six[:, :3] = where[tri]
        for m, t in enumerate(tri.tolist()):
            for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
                key = (min(t[a], t[b]), max(t[a], t[b]))
                if key not in middle:
                    middle[key] = count
                    new.append(0.5 * (all_pts[t[a]] + all_pts[t[b]])[None])
                    count += 1
                six[m, 3 + k] = middle[key]
        self.X = np.vstack(new)
        self.triangles = six

    def _geometry(self) -> None:
        """What the reference places of the nodes give: the chords of the beams, the gradients of
        the functions of the triangles, the numbers of the degrees of freedom."""
        from morphogen.mesh.triangles import TRI_GAUSS

        d = self.X[self.beams[:, 1]] - self.X[self.beams[:, 0]]
        self.L0, self.angle = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
        # the shear of a beam with one point of integration, and the bending that it misses
        soft = self.L0**2 / (12.0 * self.EI)
        self.shear = 1.0 / (soft + (0.0 if self.kGA is None else 1.0 / self.kGA))
        self._keep = np.ones(len(d))  # what is left of each beam (RESIDUAL once broken)
        n = len(self.X)
        a, b = self.beams.T
        self._beam_dofs = np.column_stack(
            [2 * a, 2 * a + 1, 2 * n + a, 2 * b, 2 * b + 1, 2 * n + b]
        )
        t = self.triangles
        self._fill_dofs = np.stack([2 * t, 2 * t + 1], axis=2).reshape(len(t), 12)
        grads, weights = [], []
        depth = (
            0.0 if self.fill is None else (self.fill.depth or float(self.frame.flats[:, 1].max()))
        )
        for l0, l1, l2 in TRI_GAUSS:
            dn = np.array([[4 * l0 - 1, 0, 0, 4 * l1, 0, 4 * l2],
                           [0, 4 * l1 - 1, 0, 4 * l0, 4 * l2, 0],
                           [0, 0, 4 * l2 - 1, 0, 4 * l1, 4 * l0]])  # fmt: skip
            dn = np.stack(
                [dn[1] - dn[0], dn[2] - dn[0]]
            )  # along the two sides from the first corner
            jac = np.einsum("ra,mai->mir", dn, self.X[t])
            det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
            if len(t) and det.min() <= 0:
                raise ValueError("filled lattice: an imperfection too large for the triangles")
            grads.append(np.einsum("mri,ra->mai", np.linalg.inv(jac), dn))
            weights.append(det / 6.0 * depth)
        self._grads, self._weights = np.array(grads), np.array(weights)
        self.fill_depth = depth

    @property
    def n_nodes(self) -> int:
        return len(self.X)

    @property
    def n_dofs(self) -> int:
        return 2 * self.n_nodes + self.n_wall

    def masses(self) -> tuple[float, float]:
        """The masses of the walls, and of the fill around them."""
        walls = float((self.frame.density * self.frame.areas() * self.frame.lengths()).sum())
        if self.fill is None:
            return walls, 0.0
        x, y = self.outline.T
        area = 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))
        volume = area * self.fill_depth - self.frame.volume()
        return walls, volume * self.fill.density

    # -- energies, forces and tangents ----------------------------------------------------------

    def _section(self, stretch, curvature, law, tangent: bool):
        """The energy, the force and the moment of the sections and their tangent (four arrays),
        per length; ``law``: None for elastic walls, else (strength, hardening, plastic strains,
        their cumulated values)."""
        keep = self._keep
        if law is None:
            n, m = keep * self.EA * stretch, keep * self.EI * curvature
            return 0.5 * (n * stretch + m * curvature), n, m, (keep * self.EA, 0.0, keep * self.EI)
        strength, hardening, plastic, cumulated = law
        xi, weight = np.polynomial.legendre.leggauss(LAYERS)
        y = 0.5 * self.thickness[:, None] * xi
        w = 0.5 * weight * (keep * self.thickness * self.depth)[:, None]
        young = self.young[:, None]
        trial = young * (stretch[:, None] + y * curvature[:, None] - plastic)
        over = np.abs(trial) - strength - hardening * cumulated
        flow = np.maximum(over, 0.0) / (young + hardening)
        stress = trial - young * flow * np.sign(trial)
        energy = 0.5 * stress**2 / young + strength * flow
        energy += 0.5 * hardening * ((cumulated + flow) ** 2 - cumulated**2)
        slope = np.where(over > 0.0, young * hardening / (young + hardening), young)
        stiff = tuple((w * slope * y**p).sum(axis=1) for p in (0, 1, 2)) if tangent else None
        return (
            (w * energy).sum(axis=1),
            (w * stress).sum(axis=1),
            (w * stress * y).sum(axis=1),
            stiff,
        )

    def _natural(self, u):
        """The chords of the beams, their stretches, curvatures and shears."""
        n = self.n_nodes
        x = self.X + u[: 2 * n].reshape(-1, 2)
        turn = u[2 * n :]
        a, b = self.beams.T
        d = x[b] - x[a]
        length = np.hypot(*d.T)
        angle = np.arctan2(d[:, 1], d[:, 0]) - self.angle
        t1 = np.mod(turn[a] - angle + np.pi, 2 * np.pi) - np.pi
        t2 = np.mod(turn[b] - angle + np.pi, 2 * np.pi) - np.pi
        return d, length, (length - self.L0) / self.L0, (t2 - t1) / self.L0, 0.5 * (t1 + t2)

    def _beam_terms(self, u, law, tangent: bool):
        d, length, stretch, curvature, slide = self._natural(u)
        energy, n, m, stiff = self._section(stretch, curvature, law, tangent)
        shear = self._keep * self.shear
        q = shear * slide
        energy = float((self.L0 * (energy + 0.5 * q * slide)).sum())
        c, s = d[:, 0] / length, d[:, 1] / length
        zero, one = np.zeros_like(c), np.ones_like(c)
        r = np.column_stack([-c, -s, zero, c, s, zero])
        z = np.column_stack([s, -c, zero, -s, c, zero])
        bend = np.column_stack([zero, zero, -one, zero, zero, one])  # times L0: of the curvature
        mean = np.column_stack([zero, zero, one, zero, zero, one]) * 0.5 - z / length[:, None]
        q0 = q * self.L0
        force = n[:, None] * r + m[:, None] * bend + q0[:, None] * mean
        if not tangent:
            return energy, force, None

        def outer(w, p, o):
            return np.einsum("m,mi,mj->mij", w * np.ones_like(length), p, o)

        k = outer(stiff[0] / self.L0, r, r) + outer(stiff[2] / self.L0, bend, bend)
        if np.any(stiff[1]):
            k += outer(stiff[1] / self.L0, r, bend) + outer(stiff[1] / self.L0, bend, r)
        k += outer(shear * self.L0, mean, mean) + outer(n / length, z, z)
        k += outer(q0 / length**2, r, z) + outer(q0 / length**2, z, r)
        return energy, force, k

    def _fill_terms(self, u, tangent: bool):
        moved = u[: 2 * self.n_nodes].reshape(-1, 2)[self.triangles]
        energy, force = 0.0, np.zeros((len(self.triangles), 6, 2))
        k = np.zeros((len(self.triangles), 12, 12)) if tangent else None
        for g, w in zip(self._grads, self._weights, strict=True):
            f = np.einsum("mai,maJ->miJ", moved, g)
            f[:, 0, 0] += 1.0
            f[:, 1, 1] += 1.0
            got = self.fill.response(f, tangent)
            if got is None:
                return None
            energy += float(w @ got[0])
            force += np.einsum("m,miJ,maJ->mai", w, got[1], g)
            if tangent:
                half = np.einsum("m,miJkL,mbL->miJbk", w, got[2], g)
                k += np.einsum("maJ,miJbk->maibk", g, half).reshape(-1, 12, 12)
        return energy, force.reshape(-1, 12), k

    def evaluate(self, u, law=None, tangent: bool = True):
        """The energy, the forces of the walls and of the fill on the degrees of freedom, and the
        tangent (None if not asked for) at the displacements ``u``; None where the fill is turned
        inside out. ``law``: see :meth:`press` (None: elastic walls)."""
        energy, fb, kb = self._beam_terms(u, law, tangent)
        size = self.n_dofs
        walls = np.bincount(self._beam_dofs.ravel(), fb.ravel(), size)
        fill = np.zeros(size)
        rows, cols, values = [], [], []
        if tangent:
            rows.append(np.repeat(self._beam_dofs, 6, axis=1).ravel())
            cols.append(np.tile(self._beam_dofs, (1, 6)).ravel())
            values.append(kb.ravel())
        if self.fill is not None:
            got = self._fill_terms(u, tangent)
            if got is None:
                return None
            energy += got[0]
            fill = np.bincount(self._fill_dofs.ravel(), got[1].ravel(), size)
            if tangent:
                rows.append(np.repeat(self._fill_dofs, 12, axis=1).ravel())
                cols.append(np.tile(self._fill_dofs, (1, 12)).ravel())
                values.append(got[2].ravel())
        if not tangent:
            return energy, walls, fill, None
        where = (np.concatenate(rows), np.concatenate(cols))
        k = sp.coo_matrix((np.concatenate(values), where), shape=(size, size)).tocsr()
        return energy, walls, fill, k

    # -- the platens ----------------------------------------------------------------------------

    def _platens(self, ends: str, fill_ends: str):
        """The degrees of freedom held by the platens (a mask), and the unit motion of the upper
        one."""
        if ends not in ENDS:
            raise ValueError(f"ends: one of {', '.join(ENDS)}, got {ends!r}")
        if fill_ends not in FILL_ENDS:
            raise ValueError(f"fill_ends: one of {', '.join(FILL_ENDS)}, got {fill_ends!r}")
        held, drive = np.zeros(self.n_dofs, dtype=bool), np.zeros(self.n_dofs)
        walls = np.r_[self.bottom, self.top]
        held[2 * walls] = held[2 * walls + 1] = True
        if ends == "clamped":
            held[2 * self.n_nodes + walls] = True
        drive[2 * self.top + 1] = -1.0
        if fill_ends != "none":
            touch = np.r_[self.fill_bottom, self.fill_top]
            held[2 * touch + 1] = True
            if fill_ends == "bonded":
                held[2 * touch] = True
            drive[2 * self.fill_top + 1] = -1.0
        return held, drive

    def _mean(self, forces) -> float:
        """The compression that nodal ``forces`` make, a mean over the height (the work of a
        uniform shortening of 1)."""
        y = (self.X[:, 1] - self.low) / self.height
        return -float(forces[1 : 2 * self.n_nodes : 2] @ y)

    def buckling(self, modes: int = 4, *, ends: str = "pinned",
                 fill_ends: str = "bonded") -> FilledBuckling:  # fmt: skip
        """The linear critical loads of the lattice pressed between two platens, elastic, from the
        geometric stiffness of the walls under their axial forces and of the fill under its
        stresses."""
        held, drive = self._platens(ends, fill_ends)
        free = np.flatnonzero(~held)
        k = self.evaluate(np.zeros(self.n_dofs))[3]
        factors = SymmetricFactors(k[free][:, free].tocsc())
        u = drive.copy()
        u[free] = factors.solve(-(k[free] @ drive))
        # the tangent along this motion changes by K_g, to the first order in the forces alone
        geometric = self._geometric(u)
        values, vectors = _eigen(
            k[free][:, free].tocsc(), geometric[free][:, free].tocsc(), int(modes)
        )
        reaction = k @ u
        stiffness = float(reaction @ drive)
        fill = 0.0
        if self.fill is not None:
            small = 1e-6 * self.height
            fill = self._mean(self.evaluate(small * u, tangent=False)[2]) / small / stiffness
        shapes = np.zeros((len(values), self.n_dofs))
        shapes[:, free] = vectors.T
        shapes = shapes[:, : 2 * self.n_nodes].reshape(len(values), -1, 2)
        largest = np.linalg.norm(shapes, axis=2).max(axis=1) if len(values) else np.ones(0)
        return FilledBuckling(values * stiffness, shapes / largest[:, None, None], stiffness, fill)

    def _geometric(self, u):
        """The geometric stiffness of the walls and of the fill under the stresses of the small
        displacements ``u``."""
        from morphogen.homogenization.frames import beam_matrices

        chord = self.X[self.beams[:, 1]] - self.X[self.beams[:, 0]]
        ends = u[self._beam_dofs]
        pull = ((ends[:, 3:5] - ends[:, :2]) * chord).sum(axis=1) / self.L0**2 * self.EA
        kg = np.array([beam_matrices(chord[m], self.EA[m], self.EI[m], pull[m],
                                     None if self.kGA is None else self.kGA[m])[1]
                       for m in range(len(chord))])  # fmt: skip
        size = self.n_dofs
        rows = [np.repeat(self._beam_dofs, 6, axis=1).ravel()]
        cols, values = [np.tile(self._beam_dofs, (1, 6)).ravel()], [kg.ravel()]
        if self.fill is not None:
            lam, mu = self.fill.lame
            if self.fill.plane == "stress":
                lam = 2.0 * lam * mu / (lam + 2.0 * mu)
            moved = u[: 2 * self.n_nodes].reshape(-1, 2)[self.triangles]
            kf = np.zeros((len(self.triangles), 6, 2, 6, 2))
            for g, w in zip(self._grads, self._weights, strict=True):
                h = np.einsum("mai,maJ->miJ", moved, g)
                strain = 0.5 * (h + h.transpose(0, 2, 1))
                stress = 2.0 * mu * strain
                trace = lam * (strain[:, 0, 0] + strain[:, 1, 1])
                stress[:, 0, 0] += trace
                stress[:, 1, 1] += trace
                part = np.einsum("m,maI,mIJ,mbJ->mab", w, g, stress, g)
                kf[:, :, 0, :, 0] += part
                kf[:, :, 1, :, 1] += part
            rows.append(np.repeat(self._fill_dofs, 12, axis=1).ravel())
            cols.append(np.tile(self._fill_dofs, (1, 12)).ravel())
            values.append(kf.ravel())
        where = (np.concatenate(rows), np.concatenate(cols))
        return sp.coo_matrix((np.concatenate(values), where), shape=(size, size)).tocsr()

    # -- the path -------------------------------------------------------------------------------

    def imperfect(self, shift) -> FilledLattice:
        """The same lattice, its walls moved by ``shift`` (the translations of their nodes, n x 2
        or n x 3, or a function that gives them from their places, n x 3) and the fill with them,
        as an elastic solid would follow: the places at rest of the path."""
        place = np.column_stack([self.X[: self.n_wall], np.zeros(self.n_wall)])
        moved = np.asarray(shift(place) if callable(shift) else shift, dtype=float)
        if moved.ndim != 2 or len(moved) != self.n_wall or moved.shape[1] not in (2, 3):
            raise ValueError(f"imperfection: the translations of the {self.n_wall} nodes of walls")
        out = object.__new__(FilledLattice)
        out.__dict__.update(self.__dict__)
        full = np.zeros(2 * self.n_nodes)
        full[: 2 * self.n_wall] = moved[:, :2].ravel()
        if self.fill is not None:
            k = self._fill_terms(np.zeros(self.n_dofs), True)[2]
            size = 2 * self.n_nodes
            where = (np.repeat(self._fill_dofs, 12, axis=1).ravel(),
                     np.tile(self._fill_dofs, (1, 12)).ravel())  # fmt: skip
            k = sp.coo_matrix((k.ravel(), where), shape=(size, size)).tocsr()
            held = np.zeros(size, dtype=bool)
            held[: 2 * self.n_wall] = True
            held[2 * np.r_[self.fill_bottom, self.fill_top] + 1] = True
            free = np.flatnonzero(~held)
            full[free] = SymmetricFactors(k[free][:, free].tocsc()).solve(-(k[free] @ full))
        out.X = self.X + full.reshape(-1, 2)
        out._geometry()
        return out

    def wavy(self, share: float = 1e-3, seed: int = 0) -> np.ndarray:
        """The imperfection of :func:`~morphogen.lattices.stayed.wavy_shape` on the nodes of the
        walls: each strut bows by ``share`` of its length to a side drawn at random, the whole
        by as much of its height."""
        place = np.column_stack([self.X[: self.n_wall], np.zeros(self.n_wall)])
        return wavy_shape(place, self.chains, share, seed)

    def _newton(self, u, free, law, tol: float, most: int):
        """Newton's iterations from a trial state to a stable equilibrium: whether they converged,
        the state, its terms (:meth:`evaluate`) and their number. Where the tangent has negative
        pivots, it is shifted until it has none, so that each correction lowers the energy."""
        got = self.evaluate(u, law)
        if got is None:
            return False, u, None, 0
        last, nudged = np.inf, False
        scale = 1e-300
        reach = 0.25 * min(float(self.thickness.min()), self.size)
        for it in range(1, most + 1):
            energy, walls, fill, k = got
            total = walls + fill
            scale = max(scale, float(np.abs(walls[: 2 * self.n_nodes]).max()))
            left = total[free]
            kff = k[free][:, free].tocsc()
            factors = SymmetricFactors(kff)
            unstable = factors.negative > 0
            if it > 1 and np.abs(left).max() <= tol * scale and last <= reach:
                if not unstable:
                    return True, u, got, it
                if nudged:
                    return False, u, None, it
                # a saddle: leave it along a direction in which the tangent is negative
                way = np.random.default_rng(0).standard_normal(len(free))
                for _ in range(8):
                    way = factors.solve(way)
                    way /= np.linalg.norm(way)
                nudged, step = True, 1e-2 * reach / np.abs(way).max() * way
                u = u.copy()
                u[free] += step
                got = self.evaluate(u, law)
                continue
            shift = 0.0
            diagonal = sp.diags(np.abs(kff.diagonal()))
            while unstable:
                shift = 1e-6 if shift == 0.0 else 10.0 * shift
                if shift > 1e3:
                    return False, u, None, it
                factors = SymmetricFactors((kff + shift * diagonal).tocsc())
                unstable = factors.negative > 0
            step = factors.solve(-left)
            slope = float(left @ step)
            moves = np.abs(step[free < 2 * self.n_nodes]).max()
            alpha = min(1.0, 4.0 * reach / max(moves, 1e-300))
            for _ in range(14):
                trial = u.copy()
                trial[free] += alpha * step
                new = self.evaluate(trial, law, tangent=False)
                if new is not None and new[0] <= energy + 1e-4 * alpha * slope + 1e-11 * abs(
                    energy
                ):
                    break
                alpha *= 0.5
            else:
                return False, u, None, it
            u, last = trial, alpha * moves
            got = self.evaluate(u, law)
        return False, u, None, most

    def press(self, shortening: float, *, ends: str = "pinned", fill_ends: str = "bonded",
              imperfection=None, strength: float | None = None, hardening: float = 0.0,
              rupture: float | None = None, steps: int = 40, tol: float = 1e-6,
              max_newton: int = 25, max_cuts: int = 10, grow: float = 2.0,
              stop=None) -> FilledPath:  # fmt: skip
        """The path of the lattice pressed by ``shortening`` between two platens, in ``steps`` steps
        at first (up to ``grow`` times longer where it is easy, shorter where it is not).

        ``imperfection``: as in :meth:`imperfect`, by default :meth:`wavy`.
        ``strength``, ``hardening``: the stress at which the walls yield, in tension as in
        compression, and the slope of the stress along their plastic strain (None: elastic).
        ``rupture``: the strain of tension at the surface of a wall at which it breaks; the
        lattice then finds its equilibrium again at the same shortening, and the path ends if it
        finds none (``info["collapsed"]``). ``stop(shortening, force)`` may end it. It also ends
        where ``max_cuts`` shorter steps in a row find no stable state: ``info["complete"]`` says
        whether it reached ``shortening``; with more ``steps`` it may go further."""
        began = time.perf_counter()
        if not shortening > 0:
            raise ValueError("press: a positive shortening")
        if strength is not None and (not strength > 0 or hardening < 0):
            raise ValueError("press: a positive strength, a hardening of 0 or more")
        if rupture is not None and not rupture > 0:
            raise ValueError("press: a positive strain of rupture")
        rest = self.imperfect(self.wavy() if imperfection is None else imperfection)
        held, drive = rest._platens(ends, fill_ends)
        free = np.flatnonzero(~held)
        plastic = np.zeros((len(rest.L0), LAYERS))
        cumulated = np.zeros_like(plastic)

        def law():
            return None if strength is None else (strength, hardening, plastic, cumulated)

        u = np.zeros(rest.n_dofs)
        out = {key: [0.0] for key in ("shortening", "force", "fill", "strain", "plastic")}
        states, fractures = [u.copy()], []

        def record(at, u, got):
            walls, fill = got[1], got[2]
            _, _, stretch, curvature, _ = rest._natural(u)
            surface = stretch + 0.5 * rest.thickness * np.abs(curvature)
            out["shortening"].append(at)
            out["force"].append(float((walls + fill) @ drive))
            out["fill"].append(rest._mean(fill))
            out["strain"].append(float(surface[rest._keep == 1.0].max(initial=0.0)))
            out["plastic"].append(float(cumulated.max()))
            states.append(u.copy())
            return surface

        at, step = 0.0, shortening / steps
        cuts, failed, easy, total, collapsed = 0, 0, 0, 0, False
        tangent = rest.evaluate(u, law())[3]
        while at < shortening * (1.0 - 1e-12):
            target = min(shortening, at + step)
            trial = u + (target - at) * drive
            guess = SymmetricFactors(tangent[free][:, free].tocsc())
            ahead = guess.solve(-(tangent[free] @ (trial - u)))
            if np.all(np.isfinite(ahead)) and np.abs(ahead).max() < rest.height:
                trial[free] += ahead
            done, new, got, it = rest._newton(trial, free, law(), tol, max_newton)
            total += it
            if not done:
                cuts, failed, easy = cuts + 1, failed + 1, 0
                step *= 0.5
                if failed > max_cuts:
                    break
                continue
            u, at, tangent, failed = new, target, got[3], 0
            if strength is not None:
                plastic, cumulated = rest._flow(u, strength, hardening, plastic, cumulated)
            surface = record(at, u, got)
            while rupture is not None:
                breaking = (surface >= rupture) & (rest._keep == 1.0)
                if not breaking.any():
                    break
                rest._keep = np.where(breaking, RESIDUAL, rest._keep)
                fractures.append((at, sorted(set(rest.strut[breaking].tolist()))))
                done, new, got, it = rest._newton(u, free, law(), tol, 4 * max_newton)
                total += it
                if not done:
                    collapsed = True
                    break
                u, tangent = new, got[3]
                if strength is not None:
                    plastic, cumulated = rest._flow(u, strength, hardening, plastic, cumulated)
                surface = record(at, u, got)
            if collapsed:
                break
            easy = easy + 1 if it <= 6 else 0
            if easy >= 2:
                step, easy = min(1.5 * step, grow * shortening / steps), 0
            if stop is not None and stop(at, out["force"][-1]):
                break
        info = {"seconds": round(time.perf_counter() - began, 2), "cuts": cuts, "iterations": total,
                "dofs": rest.n_dofs, "collapsed": collapsed,
                "complete": bool(out["shortening"][-1] >= shortening * (1.0 - 1e-9))}  # fmt: skip
        return FilledPath(rest, *(np.array(out[key]) for key in out), np.array(states), fractures,
                          info)  # fmt: skip

    def _flow(self, u, strength, hardening, plastic, cumulated):
        """The plastic strains of the layers and their cumulated values after a step."""
        _, _, stretch, curvature, _ = self._natural(u)
        y = 0.5 * self.thickness[:, None] * np.polynomial.legendre.leggauss(LAYERS)[0]
        young = self.young[:, None]
        trial = young * (stretch[:, None] + y * curvature[:, None] - plastic)
        over = np.maximum(np.abs(trial) - strength - hardening * cumulated, 0.0)
        flow = over / (young + hardening)
        return plastic + flow * np.sign(trial), cumulated + flow


def press(frame: StrutFrame, shortening: float, *, elements: int = 6, shear="cowper",
          **options) -> FilledPath:  # fmt: skip
    """A plane lattice of walls without a fill pressed by ``shortening`` between two platens, in
    large rotations: :meth:`FilledLattice.press` (its ``options``: the ends, the imperfection, the
    strength of the walls, the steps) of ``FilledLattice(frame)``."""
    return FilledLattice(frame, elements=elements, shear=shear).press(shortening, **options)
