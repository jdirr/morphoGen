"""Wires of accumulative drawing and bundling: filaments in channels of copper, bundled
again and again (the conductors of Cu-Nb nanocomposite wires; Thilly et al. 2002; Dubois
2010; Gu et al. 2017a, 2019).

A rod of the filament metal (niobium) in a tube of the matrix metal (copper) is drawn, cut
into ``N_e`` hexagonal elements (85: a hexagonal patch of five rings without its six
corners), stacked into a new tube of copper and drawn again; ``n`` stages of bundling give
``N_e^n`` filaments in a hierarchy of copper channels: ``Cu-0`` between the filaments (the
first tubes), ``Cu-k`` between the bundles of stage ``k`` (the tubes of that stage), the
last tube ``Cu-n`` the jacket of the wire. A co-cylindrical wire starts from a copper rod
in a niobium tube: each filament is a tube around a core of copper (``Cu-f``).

**The geometry** is that of the stacking, each element keeping its shape: the cross-section
of the wire, a disc of diameter ``D``, holds a hexagonal patch of ``N_e`` hexagons of the
last stage in its jacket; each hexagon of stage ``k`` (width ``w_k`` across its flats) holds
the patch of ``N_e`` hexagons of stage ``k - 1`` in its channel ``Cu-k``; each hexagon of
stage 0 holds a filament, a disc of diameter ``d_0`` (with its core of diameter ``d_c``) in
its channel ``Cu-0``. The volume fractions ``f`` of the filaments and of the channels
``Cu-0`` ... ``Cu-n`` fix the sizes: the patch of the wire covers ``1 - f_Cu-n`` of the disc,

    N_e (sqrt 3 / 2) w_(n-1)^2 = (1 - f_Cu-n) pi D^2 / 4,    w_(k-1) = w_k sqrt(phi_k / N_e),
    d_0 = w_0 sqrt(2 sqrt 3 phi_0 / pi),    d_c = d_0 sqrt(c),

``phi_k = F_k / F_(k+1)`` the share of its inner patch in an element of stage ``k`` (``F_k``
the fraction of the filaments and of the channels inside, ``Cu-0`` to ``Cu-(k-1)``), ``c``
the share of the core in the filament. The patch of a stage is turned in its hexagon by 0
or 30 degrees, whichever fits it the better (30 for 85 and 91 elements, 0 for 55); a patch
that does not fit (its share above that of the closest stacking) is refused. The mean width
of the channels ``Cu-k`` between two patches, ``(1 - phi_k) w_k / 2``, and the thickness
``(D / 2) (1 - sqrt(1 - f_Cu-n))`` of the jacket are those of the size effects
(:mod:`morphogen.homogenization.coextrusion`).

A point of the section finds its element of each stage from the last one down: the hexagon
of a lattice that holds it is the nearest node of the lattice (rounded in cube coordinates),
a node outside the patch puts the point in the channel of that stage.

**Twisted wires.** Twisted before it is bundled again, or at its final size, a wire turns its
filaments into helices (the twisted multifilamentary conductors; the rotational printing of
filaments): ``twist`` gives the lay lengths ``L``, the wire first, over which the patch of
each stage turns once about the axis of the element that holds it — the patch of the last
stage about the axis of the wire, each patch below about the centre of its hexagon. The
section at ``z`` along the axis is that of the straight wire with each patch turned by
``2 pi z / L`` (right-handed for ``L > 0``): the filaments follow nested helices, of helix
angle ``atan(2 pi r / L)`` at the distance ``r`` from the axis of their patch, and the
volume fractions are those of the straight wire. A twisted patch must fit in the circle
inscribed in its hexagon: a share of ``N_e / (4 R^2)`` of the hexagon at most, ``R`` the
radius of the patch in widths of its hexagons (0.81 for 85 elements, 0.75 for 7, 19, 37).

**Implicit functions.** The phases are described by distances in the section: to the outline
of the patch that the element of the stage above holds (:func:`patch_outline`), or to the disc
of the filament, exact near the interfaces and, away from them, no less than the distance to
the sides of that element plus the narrowest channel, beyond which the patches of the other
elements lie (lower bounds of the distances); a channel is the hexagons of its stage less
those of the stage below. Those of a twisted wire turn with its patches.

Phases: 0 outside the wire, 1 the filaments (the niobium tubes of a co-cylindrical wire),
``2 + k`` the channels ``Cu-k`` (``k = 0 ... n``, the last the jacket), ``n + 3`` the cores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import axis_centres, pixel_centres, plane_axes
from morphogen.seeding import SeedLike, make_rng

OUTSIDE, FILAMENTS = 0, 1
_SQ3 = math.sqrt(3.0)


def _rings(elements: int) -> tuple[int, bool]:
    """The rings ``R`` of the hexagonal patch of ``elements`` hexagons, and whether its six
    corners are left out: ``3 R (R + 1) + 1`` or that less 6."""
    n = int(elements)
    for r in range(0, 200):
        full = 3 * r * (r + 1) + 1
        if full == n:
            return r, False
        if r >= 2 and full - 6 == n:
            return r, True
        if full - 6 > n:
            break
    raise ValueError(
        f"elements: a hexagonal patch, 3 R (R + 1) + 1 hexagons or that less its 6 corners "
        f"(7, 13, 19, 31, 37, 55, 61, 85, 91, ...), got {elements!r}"
    )


def patch_nodes(elements: int) -> np.ndarray:
    """The nodes ``(i, j)`` of the lattice (``i a_1 + j a_2``, ``a_1``, ``a_2`` at 60
    degrees) of a patch of ``elements`` hexagons (n x 2 integers)."""
    rings, corners = _rings(elements)
    i, j = np.meshgrid(np.arange(-rings, rings + 1), np.arange(-rings, rings + 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    cube = np.abs(np.stack([i, j, i + j]))
    keep = cube.max(axis=0) <= rings
    if corners and rings > 0:
        keep &= np.count_nonzero(cube == rings, axis=0) < 2
    return np.stack([i[keep], j[keep]], axis=1)


def _turn(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def _lattice(theta: float, width: float) -> np.ndarray:
    """The vectors of a triangular lattice (columns) of spacing ``width`` turned by
    ``theta``: its Voronoi cells, hexagons of width ``width`` across their flats."""
    return _turn(theta) @ np.array([[width, 0.5 * width], [0.0, 0.5 * _SQ3 * width]])


def _hexagon_vertices(theta: float, width: float) -> np.ndarray:
    """The six vertices of the cell of a lattice turned by ``theta`` (flats normal to its
    vectors)."""
    angles = theta + np.pi / 6.0 + np.arange(6) * np.pi / 3.0
    return (width / _SQ3) * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def patch_share(elements: int, turn: float, container: str = "hexagon") -> float:
    """The largest share of a hexagon (``container="hexagon"``) or of a disc (``"disc"``)
    that a patch of ``elements`` hexagons, its lattice turned by ``turn`` radians from the
    flats of the hexagon, can cover inside it."""
    nodes = patch_nodes(elements)
    centres = nodes @ _lattice(turn, 1.0).T
    corners = (centres[:, None, :] + _hexagon_vertices(turn, 1.0)[None]).reshape(-1, 3 - 1)
    area = len(nodes) * 0.5 * _SQ3
    if container == "disc":
        radius = float(np.hypot(corners[:, 0], corners[:, 1]).max())
        return area / (math.pi * radius**2)
    normals = np.stack([np.cos(np.arange(6) * np.pi / 3.0), np.sin(np.arange(6) * np.pi / 3.0)],
                       axis=1)  # fmt: skip
    apothem = float((corners @ normals.T).max())
    return area / (0.5 * _SQ3 * (2.0 * apothem) ** 2)


def best_turn(elements: int) -> float:
    """The turn (0 or 30 degrees, in radians) of a patch in its hexagon that lets it cover
    the most."""
    return max((0.0, math.pi / 6.0), key=lambda t: patch_share(elements, t))


def patch_radius(elements: int) -> float:
    """The radius of the circle about a patch of ``elements`` hexagons of width 1 (the
    farthest of their corners from its centre): a twisted patch turns within it."""
    nodes = patch_nodes(elements)
    centres = nodes @ _lattice(0.0, 1.0).T
    corners = (centres[:, None, :] + _hexagon_vertices(0.0, 1.0)[None]).reshape(-1, 2)
    return float(np.hypot(corners[:, 0], corners[:, 1]).max())


def patch_outline(elements: int, turn: float = 0.0, width: float = 1.0):
    """The outline of a patch of ``elements`` hexagons of width ``width``, its lattice turned
    by ``turn`` radians, about its centre: the sides of its hexagons that face no other
    hexagon of the patch, as the ends of these segments (two arrays of n x 2)."""
    nodes = patch_nodes(elements)
    present = {(int(i), int(j)) for i, j in nodes}
    centres = nodes @ _lattice(turn, width).T
    steps = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))  # at turn + 60 s degrees
    radius = width / _SQ3
    starts, ends = [], []
    for (i, j), centre in zip(nodes.tolist(), centres, strict=True):
        for s, (di, dj) in enumerate(steps):
            if (i + di, j + dj) not in present:  # the side facing the neighbour s
                beta = turn + s * math.pi / 3.0
                a, b = beta - math.pi / 6.0, beta + math.pi / 6.0
                starts.append(centre + radius * np.array([math.cos(a), math.sin(a)]))
                ends.append(centre + radius * np.array([math.cos(b), math.sin(b)]))
    return np.array(starts), np.array(ends)


def _segments_distance(points: np.ndarray, starts: np.ndarray, ends: np.ndarray,
                       chunk: int = 4096) -> np.ndarray:  # fmt: skip
    """The distance of each point (n x 2) to the nearest of the segments."""
    sx, sy = starts[:, 0], starts[:, 1]
    ex, ey = ends[:, 0] - sx, ends[:, 1] - sy
    length2 = ex * ex + ey * ey
    out = np.empty(len(points))
    for s in range(0, len(points), chunk):
        qx = points[s : s + chunk, 0, None] - sx
        qy = points[s : s + chunk, 1, None] - sy
        t = np.clip((qx * ex + qy * ey) / length2, 0.0, 1.0)
        qx -= t * ex
        qy -= t * ey
        out[s : s + chunk] = np.sqrt(np.min(qx * qx + qy * qy, axis=1))
    return out


def _sides(p: np.ndarray, turn: float, width: float) -> np.ndarray:
    """The distance of points of a hexagon of a lattice turned by ``turn`` (coordinates from
    its centre) to its sides."""
    angles = turn + np.arange(3) * np.pi / 3.0
    normals = np.stack([np.cos(angles), np.sin(angles)])
    return 0.5 * width - np.max(np.abs(p @ normals), axis=1)


@dataclass(frozen=True)
class WireSizes:
    """The sizes of the stacking of a wire (see the module): ``elements`` the widths
    ``w_0 ... w_(n-1)`` across the flats of the hexagons of each stage, ``filament`` and
    ``core`` the diameters ``d_0``, ``d_c``, ``channels`` the mean widths of the channels
    ``Cu-0 ... Cu-n`` (the last the thickness of the jacket), ``shares`` the shares
    ``phi_0 ... phi_(n-1)`` of their inner patch (or filament) in the hexagons."""

    diameter: float
    elements: tuple[float, ...]
    filament: float
    core: float
    channels: tuple[float, ...]
    shares: tuple[float, ...]

    @property
    def tube(self) -> float:
        """The wall of the filaments around their cores (half the difference of their
        diameters)."""
        return 0.5 * (self.filament - self.core)

    def to_dict(self) -> dict:
        return {"diameter": self.diameter, "elements": list(self.elements),
                "filament": self.filament, "core": self.core, "tube": self.tube,
                "channels": list(self.channels), "shares": list(self.shares)}  # fmt: skip


def wire_sizes(diameter: float, stages: int, fractions, elements: int = 85,
               core: float = 0.0) -> WireSizes:  # fmt: skip
    """The sizes of a wire of ``diameter`` of ``stages`` stages of bundling of ``elements``
    hexagons, the volume fractions ``fractions`` of its filaments and of its channels
    ``Cu-0 ... Cu-n`` (normalized), ``core`` the share of the core in the filaments (see the
    module); ValueError if a patch does not fit in its hexagon or in the wire."""
    n = int(stages)
    f = np.asarray(fractions, dtype=float)
    if n < 1:
        raise ValueError(f"stages: at least 1, got {stages!r}")
    if f.shape != (n + 2,) or np.any(f <= 0.0):
        raise ValueError(f"fractions: {n + 2} positive values (the filaments, then the "
                         f"channels Cu-0 to Cu-{n})")  # fmt: skip
    f = f / f.sum()
    cumulative = np.cumsum(f)  # F_1 = f_fil + f_0, ..., F_(n+1) = 1
    inner = np.concatenate([[f[0]], cumulative[1:]])  # F_0 ... F_(n+1)
    shares = inner[:-2] / inner[1:-1]  # phi_0 ... phi_(n-1)
    count = int(elements)
    _rings(count)
    wire_share = inner[-2]  # the share of the patch of the last stage in the disc
    limit = patch_share(count, 0.0, "disc")
    if wire_share > limit:
        raise ValueError(f"fractions: the jacket Cu-{n} too thin for the patch of {count} "
                         f"hexagons (at least {1.0 - limit:.3g} of the wire)")  # fmt: skip
    hexagon = patch_share(count, best_turn(count))
    for k in range(1, n):
        if shares[k] > hexagon:
            raise ValueError(f"fractions: the channels Cu-{k} too thin for the patch of {count} "
                             f"hexagons (at least {1.0 - hexagon:.3g} of a hexagon of stage "
                             f"{k})")  # fmt: skip
    if shares[0] > math.pi / (2.0 * _SQ3):
        raise ValueError("fractions: the channels Cu-0 too thin (the filaments overlap)")
    d = float(diameter)
    check_positive(d, "diameter")
    widths = [0.0] * n
    widths[n - 1] = d * math.sqrt(wire_share * math.pi / (2.0 * _SQ3 * count))
    for k in range(n - 1, 0, -1):
        widths[k - 1] = widths[k] * math.sqrt(shares[k] / count)
    filament = widths[0] * math.sqrt(2.0 * _SQ3 * shares[0] / math.pi)
    channels = [float(0.5 * (1.0 - shares[k]) * widths[k]) for k in range(n)]
    channels.append(float(0.5 * d * (1.0 - math.sqrt(1.0 - f[-1]))))
    core = float(core)
    if not 0.0 <= core < 1.0:
        raise ValueError(f"core: a share in [0, 1), got {core!r}")
    return WireSizes(d, tuple(widths), filament, filament * math.sqrt(float(core)),
                     tuple(channels), tuple(float(x) for x in shares))  # fmt: skip


def _nearest(points: np.ndarray, theta: float, width: float) -> np.ndarray:
    """The node ``(i, j)`` of the lattice nearest to each point (its hexagon)."""
    basis = _lattice(theta, width)
    ij = np.linalg.solve(basis, points.T).T
    x, z = ij[:, 0], ij[:, 1]
    y = -x - z
    rx, ry, rz = np.round(x), np.round(y), np.round(z)
    dx, dy, dz = np.abs(rx - x), np.abs(ry - y), np.abs(rz - z)
    fix_x = (dx > dy) & (dx > dz)
    fix_z = ~fix_x & (dz >= dy)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(fix_z, -rx - ry, rz)
    return np.stack([rx, rz], axis=1).astype(np.int64)


@register_kind
class CoextrudedStructure(Microstructure):
    """A wire of accumulative drawing and bundling along ``axis``: its centre in the
    cross-section, its sizes (:class:`WireSizes`), the number of elements of a bundle, the
    turns of the lattices of its stages (radians, the last stage first) and the lay lengths
    of their twists (the last stage first; 0: straight)."""

    kind = "coextrusion"
    pointwise = True

    def __init__(self, domain, axis, center, sizes, elements, turns, pitches=(), **kwargs):
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.center = np.asarray(center, dtype=float).reshape(2)
        self.sizes = sizes if isinstance(sizes, WireSizes) else WireSizes(
            float(sizes["diameter"]), tuple(sizes["elements"]), float(sizes["filament"]),
            float(sizes["core"]), tuple(sizes["channels"]), tuple(sizes["shares"]))  # fmt: skip
        self.elements = int(elements)
        self.turns = tuple(float(t) for t in turns)
        pitches = tuple(float(x) for x in pitches)
        self.pitches = pitches + (0.0,) * (len(self.turns) - len(pitches))
        nodes = patch_nodes(self.elements)
        span = int(np.abs(nodes).max()) + 1
        self._patch = np.zeros((2 * span + 1, 2 * span + 1), dtype=bool)
        self._patch[nodes[:, 0] + span, nodes[:, 1] + span] = True
        self._span = span
        self._outlines: dict = {}
        self._fields = None

    @property
    def stages(self) -> int:
        return len(self.sizes.elements)

    @property
    def n_filaments(self) -> int:
        return self.elements**self.stages

    @property
    def twisted(self) -> bool:
        return any(x != 0.0 for x in self.pitches)

    @property
    def phase_names(self) -> dict[int, str]:
        if self.model is not None:
            return self.model.active_phases()
        return {OUTSIDE: "outside", FILAMENTS: "filaments"}

    def _in_patch(self, nodes: np.ndarray) -> np.ndarray:
        s = self._span
        ok = np.all(np.abs(nodes) <= s, axis=1)
        out = np.zeros(len(nodes), dtype=bool)
        out[ok] = self._patch[nodes[ok, 0] + s, nodes[ok, 1] + s]
        return out

    def _heights(self, along, count: int) -> np.ndarray | None:
        """The coordinates along the axis of ``count`` points (twisted wires; None for a
        straight one)."""
        if not self.twisted:
            return None
        if along is None:
            return np.zeros(count)
        return np.broadcast_to(np.asarray(along, dtype=float).reshape(-1), (count,))

    def _untwist(self, p: np.ndarray, z, level: int) -> np.ndarray:
        """The points ``p`` of an element (coordinates from its centre) at the heights ``z``
        turned back by the turn of the patch of the hexagons of stage ``level`` it holds."""
        pitch = self.pitches[self.stages - 1 - level]
        if pitch == 0.0:
            return p
        # the turns about the axis are right-handed: (b, c) = (x, z) about y turns the other way
        hand = -1.0 if self.axis == 1 else 1.0
        angle = hand * 2.0 * np.pi * z / pitch
        c, s = np.cos(angle), np.sin(angle)
        return np.column_stack([c * p[:, 0] + s * p[:, 1], c * p[:, 1] - s * p[:, 0]])

    def _phases(self, plane: np.ndarray, along=None) -> np.ndarray:
        """The phase of each point of the cross-section (see the module), at the coordinates
        ``along`` the axis (twisted wires)."""
        n = self.stages
        local = np.asarray(plane, dtype=float).reshape(-1, 2) - self.center
        out = np.full(len(local), OUTSIDE, dtype=np.uint8)
        alive = np.flatnonzero(np.hypot(local[:, 0], local[:, 1]) <= 0.5 * self.sizes.diameter)
        p = local[alive]
        z = self._heights(along, len(local))
        if z is not None:
            z = z[alive]
        for level in range(n - 1, -1, -1):  # the hexagons of stage `level`
            theta, width = self.turns[n - 1 - level], self.sizes.elements[level]
            p = self._untwist(p, z, level)  # the patch turned by 2 pi z / L: the point back
            nodes = _nearest(p, theta, width)
            inside = self._in_patch(nodes)
            out[alive[~inside]] = 2 + level + 1  # the channel of the stage above
            alive, p, nodes = alive[inside], p[inside], nodes[inside]
            if z is not None:
                z = z[inside]
            p = p - nodes @ _lattice(theta, width).T
        rho = np.hypot(p[:, 0], p[:, 1])
        phase = np.where(rho <= 0.5 * self.sizes.filament, FILAMENTS, 2)
        if self.sizes.core > 0.0:
            phase = np.where(rho <= 0.5 * self.sizes.core, n + 3, phase)
        out[alive] = phase
        return out

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the filaments (phase 1)."""
        return self.phases_at(points) == FILAMENTS

    def _points(self, points) -> np.ndarray:
        """Points of space (rows), brought back into the box of a periodic domain."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return self.domain.wrap(pts) if self.domain.periodic else pts

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point of space (rows of ``points``)."""
        pts = self._points(points)
        return self._phases(pts[:, list(plane_axes(self.axis))], pts[:, self.axis])

    def _section(self, grid: Grid):
        """The centres of the pixels of the cross-section of a grid, their image's shape and
        the coordinates of its slices along the axis (brought back into a periodic box)."""
        axes = plane_axes(self.axis)
        plane, shape = pixel_centres(grid, axes)
        levels = axis_centres(grid, self.axis)
        if self.domain.periodic:
            lower, lengths = self.domain.lower, self.domain.lengths
            plane = lower[list(axes)] + np.mod(plane - lower[list(axes)], lengths[list(axes)])
            levels = lower[self.axis] + np.mod(levels - lower[self.axis], lengths[self.axis])
        return plane, shape, levels

    def _image(self, grid: Grid) -> np.ndarray:
        plane, shape, levels = self._section(grid)
        if not self.twisted:  # a prism along the axis
            image = self._phases(plane).reshape(shape)
            out = np.broadcast_to(image[:, :, None], (*shape, grid.shape[self.axis]))
        else:  # slice by slice
            out = np.empty((*shape, len(levels)), dtype=np.uint8)
            for i, z in enumerate(levels):
                out[:, :, i] = self._phases(plane, z).reshape(shape)
        return np.ascontiguousarray(np.moveaxis(out, 2, self.axis))

    # -- implicit functions ----------------------------------------------------------------

    def implicit_phases(self) -> list[int]:
        n = self.stages
        return [OUTSIDE, FILAMENTS, *range(2, 3 + n)] + ([n + 3] if self.sizes.core > 0.0
                                                          else [])  # fmt: skip

    def _outline(self, level: int):
        """The outline of the patch of the hexagons of stage ``level`` about the centre of
        the element that holds it (:func:`patch_outline`)."""
        if level not in self._outlines:
            turn = self.turns[self.stages - 1 - level]
            self._outlines[level] = patch_outline(self.elements, turn, self.sizes.elements[level])
        return self._outlines[level]

    def _gap(self, level: int) -> float:
        """The narrowest channel between the sides of a hexagon of stage ``level >= 1`` and
        the patch it holds (its outline's farthest corner from them; for a twisted patch,
        from its circle: whatever its turn), a lower bound of their distance."""
        s, inner = self.sizes, level - 1
        if self.pitches[self.stages - 1 - inner] != 0.0:
            return 0.5 * s.elements[level] - patch_radius(self.elements) * s.elements[inner]
        corners = np.vstack(self._outline(inner))
        reach = 0.5 * s.elements[level] - _sides(corners, self.turns[self.stages - 1 - level],
                                                 s.elements[level])  # fmt: skip
        return 0.5 * s.elements[level] - float(reach.max())

    def _sets(self, plane: np.ndarray, along=None) -> dict:
        """The signed functions of the nested sets of the cross-section at its points
        (negative inside): ``"wire"`` the disc of the wire; ``k`` the hexagons of stage
        ``k`` (the patch of the wire for the last stage; below, the patches in the hexagons
        of stage ``k + 1``); ``"filaments"`` and ``"cores"`` the discs in the hexagons of
        stage 0. The distance in the section to the outline of the patch, or to the disc,
        in the element of the stage above that holds the point; within an element, no less
        than its distance to the sides of the element plus the narrowest channel
        (:meth:`_gap`), beyond which the patches of the other elements lie, and outside
        them, the function of the elements plus that channel: exact signed distances near
        the boundaries of the sets, lower bounds of the distances away from them, and
        continuous."""
        n, s = self.stages, self.sizes
        local = np.asarray(plane, dtype=float).reshape(-1, 2) - self.center
        sets: dict = {"wire": np.hypot(local[:, 0], local[:, 1]) - 0.5 * s.diameter}
        z = self._heights(along, len(local))
        alive = np.arange(len(local))
        p, sides = local, None
        for level in range(n - 1, -1, -1):  # the hexagons of stage `level`
            theta, width = self.turns[n - 1 - level], s.elements[level]
            g = np.empty(len(local))
            if sides is not None:  # outside the hexagons of the stage above
                g[:] = sets[level + 1] + self._gap(level + 1)
            p = self._untwist(p, z, level)
            nodes = _nearest(p, theta, width)
            inside = self._in_patch(nodes)
            dist = _segments_distance(p, *self._outline(level))
            signed = np.where(inside, -dist, dist)
            g[alive] = signed if sides is None else np.minimum(
                signed, sides + self._gap(level + 1))  # fmt: skip
            sets[level] = g
            alive, p, nodes = alive[inside], p[inside], nodes[inside]
            if z is not None:
                z = z[inside]
            p = p - nodes @ _lattice(theta, width).T
            sides = _sides(p, theta, width)
        rho = np.hypot(p[:, 0], p[:, 1])
        for key, diameter in (("filaments", s.filament), ("cores", s.core)):
            gap = 0.5 * (s.elements[0] - diameter)
            g = sets[0] + gap
            g[alive] = np.minimum(rho - 0.5 * diameter, sides + gap)
            sets[key] = g
        return sets

    def _combine(self, sets: dict, phases) -> dict[int, np.ndarray]:
        """The implicit functions of ``phases`` from those of the nested sets
        (:meth:`_sets`): the channels ``Cu-k``, the hexagons of stage ``k`` (the disc of
        the wire for the jacket) less those of stage ``k - 1`` (less the filaments for
        ``Cu-0``): the larger of the two functions, the second turned over."""
        n = self.stages
        out = {}
        for phase in phases:
            if phase == OUTSIDE:
                out[phase] = -sets["wire"]
            elif phase == FILAMENTS:
                out[phase] = sets["filaments"] if self.sizes.core <= 0.0 else np.maximum(
                    sets["filaments"], -sets["cores"])  # fmt: skip
            elif phase == n + 3:
                out[phase] = sets["cores"]
            elif phase == 2:
                out[phase] = np.maximum(sets[0], -sets["filaments"])
            else:
                k = phase - 2
                out[phase] = np.maximum(sets["wire"] if k == n else sets[k], -sets[k - 1])
        return out

    def _check_phase(self, phase) -> int:
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        return phase

    def _grid_functions(self, grid: Grid) -> dict[int, np.ndarray]:
        """The functions of all the phases on the cross-section of a grid (one section for a
        straight wire, one a slice for a twisted one), clipped to its band (kept for the
        grid last asked)."""
        from morphogen.models.implicit import band_of, grid_key

        key = grid_key(grid)
        if self._fields is not None and self._fields[0] == key:
            return self._fields[1]
        band = band_of(grid)
        plane, shape, levels = self._section(grid)
        phases = self.implicit_phases()

        def section(z=None):
            values = self._combine(self._sets(plane, z), phases)
            return {k: np.clip(v, -band, band).astype(np.float32).reshape(shape)
                    for k, v in values.items()}  # fmt: skip

        if not self.twisted:
            fields = section()
        else:
            fields = {k: np.empty((*shape, len(levels)), dtype=np.float32) for k in phases}
            for i, z in enumerate(levels):
                for k, v in section(z).items():
                    fields[k][:, :, i] = v
        self._fields = (key, fields)
        return fields

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The implicit function of a phase (see :meth:`Microstructure.phase_level_set`):
        the signed distance in the cross-section to the phase (:meth:`_sets`), clipped to
        the band of the grid; the same along the axis of a straight wire."""
        phase = self._check_phase(phase)
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        field = self._grid_functions(grid)[phase]
        if not self.twisted:
            field = np.broadcast_to(field[:, :, None], (*field.shape, grid.shape[self.axis]))
        data = np.ascontiguousarray(np.moveaxis(field, 2, self.axis))
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The implicit function of the filaments (phase 1)."""
        return self.phase_level_set(FILAMENTS, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of all the phases at points (:meth:`_sets`), clipped to
        ``reach``: signed distances in the cross-section at the height of each point."""
        pts = self._points(points)
        sets = self._sets(pts[:, list(plane_axes(self.axis))], pts[:, self.axis])
        reach = float(reach)
        return {k: np.clip(v, -reach, reach)
                for k, v in self._combine(sets, self.implicit_phases()).items()}  # fmt: skip

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of the filaments (phase 1) at points."""
        return self.phase_level_sets_at(points, reach)[FILAMENTS]

    @property
    def lipschitz(self) -> float:
        """1 for a straight wire (signed distances in its section). The functions of a
        twisted one turn with its patches along the axis, at most at the speed ``v``, the
        sum over its twisted stages of ``2 pi / |L|`` times the farthest point from the axis
        of the turn (the corners of the box about the wire, those of the hexagons below):
        ``sqrt(1 + v^2)``."""
        if not self.twisted:
            return 1.0
        n, s = self.stages, self.sizes
        axes = list(plane_axes(self.axis))
        lower, upper = self.domain.lower[axes] - self.center, self.domain.upper[axes] - self.center
        far = float(np.hypot(*np.maximum(np.abs(lower), np.abs(upper))))
        speed = 0.0
        for level in range(n):
            pitch = self.pitches[n - 1 - level]
            if pitch != 0.0:
                arm = far if level == n - 1 else s.elements[level + 1] / _SQ3
                speed += 2.0 * math.pi / abs(pitch) * arm
        return math.sqrt(1.0 + speed * speed)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._image(grid)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._image(fine) == FILAMENTS).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def summary(self) -> dict:
        s = self.sizes
        out = {"n_filaments": self.n_filaments, "stages": self.stages,
               "filament_diameter": s.filament, "core_diameter": s.core,
               **{f"channel_width_{k}": w for k, w in enumerate(s.channels)}}  # fmt: skip
        if self.twisted:  # the helix angles at the rims of the twisted patches (degrees)
            radius = patch_radius(self.elements)
            for j, pitch in enumerate(self.pitches):
                r = radius * s.elements[self.stages - 1 - j]
                angle = math.degrees(math.atan(2.0 * math.pi * r / abs(pitch))) if pitch else 0.0
                out[f"helix_angle_{j}"] = angle
        return out

    def _geometry(self) -> dict:
        return {"axis": self.axis, "center": self.center.tolist(),
                "sizes": self.sizes.to_dict(), "elements": self.elements,
                "turns": list(self.turns), "pitches": list(self.pitches)}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, geometry["axis"], geometry["center"], geometry["sizes"],
                   geometry["elements"], geometry["turns"], geometry.get("pitches", ()),
                   **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class Coextrusion(Model):
    """A wire of ``stages`` stages of accumulative drawing and bundling of ``elements``
    hexagons (``elements^stages`` filaments): its filaments and channels at the volume
    fractions ``fractions`` (the filaments, then the channels ``Cu-0`` to ``Cu-n``, the
    last the jacket), the filaments tubes around cores of a share ``core`` (co-cylindrical
    wires), along ``axis`` (deterministic: the seed does not matter)."""

    name = "coextrusion"
    family = "Fibres and layers"
    phases: ClassVar[dict[int, str]] = {
        OUTSIDE: "outside the wire",
        FILAMENTS: "filaments (Nb)",
        2: "channels Cu-0 between the filaments",
        3: "channels Cu-1 between the bundles of the first stage (or the jacket)",
    }
    has_level_set = False
    count_label = "filaments"

    stages: int = param(2, doc="Stages of bundling n (elements^n filaments)", kind="int")
    elements: int = param(
        85, doc="Hexagonal elements in a bundle (a hexagonal patch: 7, 19, 37, 55, 61, 85, 91...)",
        kind="int")  # fmt: skip
    fractions: tuple = param(
        (0.447, 0.152, 0.175, 0.226),
        doc="Volume fractions of the filaments, then of the channels Cu-0 to Cu-n (the last "
        "the jacket); normalized", kind="floats")  # fmt: skip
    core: float = param(
        0.0, doc="Share of the filaments that is their core (co-cylindrical wires; 0: none)",
        kind="fraction")  # fmt: skip
    diameter: float | None = param(
        None, doc="Diameter of the wire (default: the smallest side of the box across the "
        "axis)", unit="length")  # fmt: skip
    center: tuple | None = param(
        None, doc="Centre of the wire in the cross-section (default: that of the box)",
        kind="floats", unit="length")  # fmt: skip
    turn: float = param(0.0, doc="Turn of the bundles of the last stage (degrees)")
    twist: float | tuple | None = param(
        None, doc="Lay lengths of the twists, the wire first: each patch turns once about the "
        "axis of its element over its length (a number: the wire alone; 0: straight; "
        "negative: left-handed)", kind="vector", unit="length")  # fmt: skip
    axis: int = param(2, doc="Axis of the wire (0: x, 1: y, 2: z)", kind="int")

    def _validate(self) -> None:
        if self.stages < 1:
            raise ValueError("stages: at least 1")
        _rings(self.elements)
        if len(self.fractions) != self.stages + 2:
            raise ValueError(f"fractions: {self.stages + 2} values (the filaments, then the "
                             f"channels Cu-0 to Cu-{self.stages})")  # fmt: skip
        if any(not (math.isfinite(x) and x > 0.0) for x in self.fractions):
            raise ValueError("fractions: positive values")
        if not 0.0 <= self.core < 1.0:
            raise ValueError(f"core: a share in [0, 1), got {self.core!r}")
        if self.diameter is not None:
            check_positive(self.diameter, "diameter")
        if self.center is not None and len(self.center) != 2:
            raise ValueError("center: two coordinates in the cross-section")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        sizes = wire_sizes(1.0, self.stages, self.fractions, self.elements, self.core)
        pitches = self.pitches()
        radius = patch_radius(self.elements)
        for k in range(1, self.stages):  # the patch in the hexagon of stage k, turning
            if pitches[self.stages - k] != 0.0 and radius * sizes.elements[k - 1] > (
                    0.5 * sizes.elements[k] * (1.0 + 1e-12)):  # fmt: skip
                raise ValueError(
                    f"twist: the patch of {self.elements} hexagons turning in a hexagon of "
                    f"stage {k} crosses its sides (the channels Cu-{k} too thin: its share "
                    f"at most {self.elements / (4.0 * radius**2):.3g})"
                )

    def pitches(self) -> tuple[float, ...]:
        """The lay lengths of the twists of the stages (the wire first; 0: straight)."""
        if self.twist is None:
            return (0.0,) * self.stages
        values = (self.twist,) if np.ndim(self.twist) == 0 else tuple(self.twist)
        if len(values) > self.stages or any(not math.isfinite(float(x)) for x in values):
            raise ValueError(f"twist: at most {self.stages} finite lay lengths, the wire first")
        return tuple(float(x) for x in values) + (0.0,) * (self.stages - len(values))

    def active_phases(self) -> dict[int, str]:
        n = self.stages
        out = {OUTSIDE: "outside the wire",
               FILAMENTS: "filaments (Nb tubes)" if self.core > 0.0 else "filaments (Nb)",
               2: "channels Cu-0 between the filaments"}  # fmt: skip
        for k in range(1, n):
            out[2 + k] = f"channels Cu-{k} between the bundles of stage {k}"
        out[2 + n] = f"jacket Cu-{n}"
        if self.core > 0.0:
            out[n + 3] = "cores of the filaments (Cu-f)"
        return out

    def wire_diameter(self, domain: Domain) -> float:
        """The diameter of the wire in ``domain``."""
        b, c = plane_axes(self.axis)
        if self.diameter is not None:
            return float(self.diameter)
        return float(min(domain.lengths[b], domain.lengths[c]))

    def sizes(self, domain: Domain) -> WireSizes:
        """The sizes of the stacking of the wire in ``domain`` (:func:`wire_sizes`)."""
        return wire_sizes(self.wire_diameter(domain), self.stages, self.fractions,
                          self.elements, self.core)  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None) -> CoextrudedStructure:
        _, seed_info = make_rng(seed)
        b, c = plane_axes(self.axis)
        sizes = self.sizes(domain)
        lower, upper = domain.lower[[b, c]], domain.upper[[b, c]]
        center = 0.5 * (lower + upper) if self.center is None else np.asarray(self.center)
        radius = 0.5 * sizes.diameter
        tol = 1e-9 * radius
        if np.any(center - radius < lower - tol) or np.any(center + radius > upper + tol):
            raise ValueError("coextrusion: the wire does not fit in the box across its axis")
        turn = best_turn(self.elements)
        turns = [math.radians(self.turn) + k * turn for k in range(self.stages)]
        return CoextrudedStructure(domain, self.axis, center, sizes, self.elements, turns,
                                   self.pitches(), model=self, seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The number of filaments of the wire."""
        return float(self.elements**self.stages)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        f = np.asarray(self.fractions, dtype=float)
        f = f / f.sum()
        share = 1.0
        if domain is not None:
            b, c = plane_axes(self.axis)
            d = self.wire_diameter(domain)
            share = math.pi * d * d / 4.0 / float(domain.lengths[b] * domain.lengths[c])
        n = self.stages
        filament = f[0] * (1.0 - self.core)
        out = {"filaments": float(self.elements**n), "volume_fraction_0": 1.0 - share,
               "volume_fraction_1": share * filament}  # fmt: skip
        for k in range(n + 1):
            out[f"volume_fraction_{2 + k}"] = share * float(f[1 + k])
        if self.core > 0.0:
            out[f"volume_fraction_{n + 3}"] = share * f[0] * self.core
        return out
