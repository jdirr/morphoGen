"""Walls lined with continuous fibres: strips of filament that follow the walls of a printed sheet.

Printers of continuous fibres lay a filament of long fibres in a polymer along the contours of a
part, a few strips wide, in some of its layers, and fill the rest with the plain polymer. In a sheet
of cells with thin walls there is room for one path along each side of a wall. The fibres are then
where the bending of the walls needs them, turned along every wall.

**The strips** (:class:`Lining`). At a point of the sheet, ``s`` is the distance to the nearest wall
surface and the direction of the strip is that of the contour at the distance ``s``: at right angles
to the line from the point to the foot on the surface, also around the corners. The strips cover
``offset <= s <= offset + strips width``; the ``offset`` is what the printer lays first along the
surface, the beads of plain polymer of its perimeters. They are in a ``share`` of the layers.

**The stiffness** (:meth:`LinedWalls.stiffness`). The layers stretch together (the sheet bends in
its plane, not out of it): the stiffness at a point is the mean over the layers of the laminate
theory,

    C = (1 - share) C_m + share [cover Q(direction) + (1 - cover) C_m],

``C_m`` the plain polymer in plane stress, ``Q`` the filament turned to the direction of the strip,
``cover`` the part of the neighbourhood of an integration point within the strips (0 or 1 but at
their edges, so that the strips need not follow the edges of the elements). It goes into
:class:`~morphogen.homogenization.plane_specimens.PlaneSpecimen` and :class:`~morphogen.
homogenization.plane_specimens.PlaneCell`.

**The straight wall** (:meth:`Lining.wall_moduli`). A wall of thickness ``t`` lined on its two sides
has, along it, two moduli, for stretching and for bending,

    E_s = E_m + share (E_f - E_m) 2 n w / t,
    E_b = E_m + share (E_f - E_m) [(t/2 - o)^3 - (t/2 - o - n w)^3] / (t/2)^3

(``o`` the offset, ``n w`` the width of the strips). Cells of thin walls bend: their stiffness
follows ``E_b``, which falls fast with the offset.

**Compression** (:meth:`LinedWalls.kinking`). Fibres that a soft polymer holds kink when the stress
along them reaches the shear modulus of the composite (Rosen 1965). Large displacements meet this
on the inner side of the bends; an elastic computation past it means little.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from morphogen.homogenization.materials import Material
from morphogen.homogenization.plane_specimens import integration_points, plane_stiffness
from morphogen.laminates.plies import Ply
from morphogen.mesh.triangles import TRI6_EDGES, TriMesh


@dataclass(frozen=True)
class Lining:
    """Strips of filament along the two sides of the walls of a sheet: the ``width`` of a strip,
    the ``strips`` side by side, the ``offset`` of the first one from the surface, and the
    ``share`` of the layers of the sheet that carry them."""

    width: float
    offset: float = 0.0
    strips: int = 1
    share: float = 1.0

    def __post_init__(self) -> None:
        if not self.width > 0.0 or not self.offset >= 0.0:
            raise ValueError("lining: a positive width, an offset of at least 0")
        if int(self.strips) != self.strips or self.strips < 1:
            raise ValueError("strips: a whole number, at least 1")
        if not 0.0 < self.share <= 1.0:
            raise ValueError("share: the part of the layers that carry the strips, in (0, 1]")

    @property
    def reach(self) -> float:
        """The distance from the surface to the inner edge of the last strip."""
        return self.offset + self.strips * self.width

    def cover(self, distance, blur=0.0) -> np.ndarray:
        """The part of the neighbourhood (of size ``blur``) of points at ``distance`` from the
        surface that lies in the strips."""
        distance, blur = np.broadcast_arrays(np.asarray(distance, dtype=float), blur)
        out = np.ones(distance.shape)
        # (the neighbourhood does not leave the solid: no blur across the surface)
        for edge, sign, h in ((self.offset, 1.0, np.minimum(blur, 2.0 * self.offset)),
                              (self.reach, -1.0, blur)):  # fmt: skip
            sharp = h <= 0.0
            past = sign * (distance - edge)
            step = np.clip(past / np.where(sharp, 1.0, h) + 0.5, 0.0, 1.0)
            out *= np.where(sharp, past >= 0.0, step)
        return out

    def wall_moduli(self, thickness: float, along: float, matrix: float) -> tuple[float, float]:
        """The moduli along a straight wall of ``thickness`` lined on its two sides, for
        stretching and for bending in the plane of the sheet: ``along`` the Young's modulus of the
        filament along its fibres, ``matrix`` that of the plain polymer. Strips that would pass the
        middle of the wall stop there."""
        half = 0.5 * float(thickness)
        if not half > 0.0:
            raise ValueError("thickness: positive")
        outer = max(half - self.offset, 0.0)
        inner = max(half - self.reach, 0.0)
        more = self.share * (float(along) - float(matrix))
        return (matrix + more * (outer - inner) / half,
                matrix + more * (outer**3 - inner**3) / half**3)  # fmt: skip


def wall_frames(mesh: TriMesh, points, *, pull: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """The distance from points of a plane solid to its surface, and the direction of the surface
    at the nearest point (unit vectors): the boundary of the mesh but for the two sides of its box
    along ``pull`` (0 or 1), the grips of a specimen, or for its four sides if it is the cell of a
    periodic structure."""
    if pull not in (0, 1):
        raise ValueError("pull: 0 or 1")
    points = np.asarray(points, dtype=float)
    flat = points.reshape(-1, 2)
    start, end = _surface(mesh, (0, 1) if mesh.periodic else (pull,))
    if not len(start):
        raise ValueError("wall_frames: a solid without a free surface")
    vectors = end - start
    lengths = np.linalg.norm(vectors, axis=1)
    # marks along the segments: the nearest marks name the segments to measure
    step = max(0.25 * float(np.median(lengths)), 1e-3 * float(lengths.max()))
    counts = np.maximum(np.ceil(lengths / step).astype(int), 1)
    owner = np.repeat(np.arange(len(start)), counts)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    t = (np.arange(len(owner)) - first[owner] + 0.5) / counts[owner]
    marks = start[owner] + t[:, None] * vectors[owner]
    near = cKDTree(marks).query(flat, k=min(4, len(marks)))[1].reshape(len(flat), -1)
    seg = owner[near]
    rel = flat[:, None] - start[seg]
    along = np.einsum("pki,pki->pk", rel, vectors[seg]) / lengths[seg] ** 2
    gap = rel - np.clip(along, 0.0, 1.0)[..., None] * vectors[seg]
    distance = np.linalg.norm(gap, axis=2)
    best = distance.argmin(axis=1)
    row = np.arange(len(flat))
    distance, gap = distance[row, best], gap[row, best]
    direction = vectors[seg[row, best]] / lengths[seg[row, best]][:, None]
    away = distance > 1e-9 * float(lengths.max())
    normal = gap[away] / distance[away][:, None]
    direction[away] = np.column_stack([-normal[:, 1], normal[:, 0]])
    return distance.reshape(points.shape[:-1]), direction.reshape(points.shape)


def _surface(mesh: TriMesh, cuts) -> tuple[np.ndarray, np.ndarray]:
    """The free edges of the solid, by their two ends (the halves of the curved ones), without
    the sides of the box along the axes ``cuts``, with their images around a periodic cell."""
    c = mesh.elements[:, :3]
    pairs = np.concatenate([c[:, [a, b]] for a, b in TRI6_EDGES])
    _, inverse, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True,
                                   return_counts=True)  # fmt: skip
    free = counts[inverse.ravel()] == 1
    ends = [pairs[:, 0], pairs[:, 1]]
    if mesh.order == 2:
        ends.insert(1, np.concatenate([mesh.elements[:, 3 + k] for k in range(3)]))
    for axis, side in itertools.product(cuts, (0, 1)):
        on = np.zeros(mesh.n_nodes, dtype=bool)
        on[mesh.side_nodes(axis, side)] = True
        free &= ~(on[pairs[:, 0]] & on[pairs[:, 1]])
    start = np.concatenate([mesh.nodes[a[free]] for a in ends[:-1]])
    end = np.concatenate([mesh.nodes[b[free]] for b in ends[1:]])
    if mesh.periodic:
        shifts = np.array(list(itertools.product((-1, 0, 1), repeat=2))) * mesh.size
        start = (start[None] + shifts[:, None]).reshape(-1, 2)
        end = (end[None] + shifts[:, None]).reshape(-1, 2)
    return start, end


def turned(stiffness, direction) -> np.ndarray:
    """A 3 x 3 stiffness in the plane (along, across, engineering shear) turned so that its first
    axis lies along ``direction`` (unit vectors, ``(..., 2)``)."""
    q = np.asarray(stiffness, dtype=float).reshape(3, 3)
    d = np.asarray(direction, dtype=float)
    c, s = d[..., 0], d[..., 1]
    r = np.stack([np.stack([c * c, s * s, c * s], axis=-1),
                  np.stack([s * s, c * c, -c * s], axis=-1),
                  np.stack([-2.0 * c * s, 2.0 * c * s, c * c - s * s], axis=-1)],
                 axis=-2)  # fmt: skip
    return np.swapaxes(r, -1, -2) @ q @ r


def _in_plane(material) -> np.ndarray:
    """The 3 x 3 stiffness in the plane of a ply, of a material or of an array."""
    if isinstance(material, Ply):
        return material.Q()
    if isinstance(material, Material):
        return plane_stiffness(material)
    return np.asarray(material, dtype=float).reshape(3, 3)


class LinedWalls:
    """The strips of a :class:`Lining` on the mesh of a sheet: at the integration points of its
    elements, the ``distance`` to the surface, the ``direction`` of the strips and their ``cover``
    (see the module). ``pull``: the axis of the grips, whose sides are no surface."""

    def __init__(self, mesh: TriMesh, lining: Lining, *, pull: int = 1) -> None:
        self.mesh, self.lining = mesh, lining
        points, weights = integration_points(mesh)
        self.weights = weights
        self.distance, self.direction = wall_frames(mesh, points, pull=pull)
        self.cover = lining.cover(self.distance, np.sqrt(weights))

    def stiffness(self, filament, matrix) -> np.ndarray:
        """The stiffness in the plane at the integration points, ``(m, q, 3, 3)``: ``filament`` a
        :class:`~morphogen.laminates.plies.Ply` (its direction 1 along the fibres) or its 3 x 3
        stiffness, ``matrix`` the plain polymer, a
        :class:`~morphogen.homogenization.materials.Material` or its 3 x 3 stiffness."""
        plain = _in_plane(matrix)
        strips = turned(_in_plane(filament), self.direction)
        part = (self.lining.share * self.cover)[..., None, None]
        return plain + part * (strips - plain)

    def length(self) -> float:
        """The length of the paths in one layer: the area of the strips over their width."""
        return float((self.weights * self.cover).sum()) / self.lining.width

    def volume(self, thickness: float | None = None) -> float:
        """The volume of filament in a sheet of ``thickness`` (default: that of the mesh)."""
        thickness = self.mesh.thickness if thickness is None else float(thickness)
        return self.length() * self.lining.width * self.lining.share * thickness

    def fibre_strain(self, response, index: int = -1) -> np.ndarray:
        """The strain along the fibres at the integration points of a specimen
        (:class:`~morphogen.homogenization.plane_specimens.SpecimenResponse`) at one of its
        equilibria, NaN out of the strips."""
        e = response.strain(index)
        c, s = self.direction[..., 0], self.direction[..., 1]
        along = c * c * e[..., 0] + s * s * e[..., 1] + c * s * e[..., 2]
        return np.where(self.cover > 0.5, along, math.nan)

    def kinking(self, response, index: int = -1) -> np.ndarray:
        """The compressive stress along the fibres over the shear modulus of the lined walls along
        them, at the integration points of a specimen at one of its equilibria (negative under
        tension, NaN out of the strips). At 1 the fibres of a composite kink (Rosen 1965): beyond,
        the equations lose their ellipticity and an equilibrium in large displacements depends
        on the mesh, or is not found."""
        c, s = self.direction[..., 0], self.direction[..., 1]
        pull = np.stack([c * c, s * s, 2.0 * c * s], axis=-1)
        slide = np.stack([-c * s, c * s, c * c - s * s], axis=-1)
        stress = np.einsum("mqa,mqa->mq", pull, response.stress(index))
        shear = np.einsum("mqa,mqab,mqb->mq", slide, response.specimen.stiffness, slide)
        return np.where(self.cover > 0.5, -stress / shear, math.nan)


__all__ = ["LinedWalls", "Lining", "turned", "wall_frames"]
