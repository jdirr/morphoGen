"""The body of a design (:mod:`morphogen.optimization.solid_parts`): a smooth part in the
place of its voxels, meshed by tetrahedra fitted to its shape and solved again.

**The shape** is a function of the points of space, negative in the part (:class:`DesignBody`).
Away from the zones, a distance to the boundary known at the centres of the voxels and interpolated
between them. The filtered densities give it: a filter of radius ``R`` turns the edge of a solid
into a slope ``1/R``, so that a density ``δ`` away from the level of the design is ``R δ`` away from
its boundary. Each voxel keeps its side, at 0.35 to 0.7 of a voxel from the boundary
(:data:`NEAR`), which then crosses between a third and two thirds of the way from one centre to
the next: smoother than the faces of the voxels, and a web of a single voxel stays a web. The level
of this distance is the one that gives the part the volume of the design, moved by half the least
distance at most: every voxel stays on its side, even where the bores are much smaller or larger
than their voxels. The zones have their own shapes, not those of their voxels: a bore is a cylinder
again.

**The mesh** (:meth:`DesignBody.mesh`), of 10-node tetrahedra, follows this function and the sharp
edges where the zones meet the design and one another
(:func:`morphogen.mesh.conforming.conforming_mesh`, with MMG), its smallest elements half a voxel
and its first look in cells of one voxel (:attr:`DesignBody.sampling`), whatever the largest:
coarser ones would drill holes in the webs of a single voxel. Without MMG, it is that of the
isosurface stuffing (:mod:`morphogen.mesh.stuffing`), whose elements all have one size, a voxel by
default: twice as large, they lose the webs of a single voxel. It cuts the sharp edges at this size,
and a condition by a ``normal`` misses the slanted triangles along them: 42 % of the floor of a seat
one voxel deep and two wide. A voxel is measured by its shortest edge, without the thickness of a
plate of one layer (:attr:`SolidPart.edges`). The mesh has every piece of the design that the
supports hold. The faces of the zones keep their names; a solid zone gives its name to its faces on
the box as well, and to those of the design that cover it by less than half a voxel.

**The check** (:meth:`DesignBody.check`) solves the cases and the modes on this mesh
(:mod:`morphogen.structures`): other elements, another geometry and another solver than those of the
optimization. Each condition acts on the triangles that draw the faces of the voxels on which it
acts: those that are wholly inside a box are too few when they are as large as its patch.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from morphogen.models.base import Microstructure
from morphogen.optimization.solid_parts.part import STEP, WITHIN
from morphogen.structures.conditions import Selection

__all__ = ["DesignBody"]

log = logging.getLogger("morphogen")

#: The least and the largest distance of the centre of a voxel to the boundary of the design, in
#: voxels, as the shape sees it
NEAR = (0.35, 0.7)


@dataclass(frozen=True)
class _Drawn(Selection):
    """A selection of the faces of a part, with those that it takes on the mesh of a body."""

    mask: np.ndarray | None = field(default=None, repr=False, compare=False)

    def _faces(self, cad) -> np.ndarray:
        return self.mask


def _before(points, corners, slack: float = 0.25) -> np.ndarray:
    """Which triangles (``corners``, ... x 3 x 3) hold the points (... x 3) in front of them or
    behind, less than 0.75 away, and at most ``slack`` beyond their edges."""
    a, b, c = np.moveaxis(corners, -2, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-300)
    out = np.abs(np.sum((points - a) * normal, axis=-1)) < 0.75
    for p, q in ((a, b), (b, c), (c, a)):
        inward = np.cross(normal, q - p)
        inward /= np.maximum(np.linalg.norm(inward, axis=-1, keepdims=True), 1e-300)
        out &= np.sum((points - p) * inward, axis=-1) > -slack
    return out


class DesignBody(Microstructure):
    """The smooth body of a ``design`` (:class:`~morphogen.optimization.solid_parts.
    SolidPartDesign`; see the module)."""

    kind = "solid_part_design"

    def __init__(self, design):
        from morphogen.domain import Domain

        part = design.part
        super().__init__(Domain(size=part.size, origin=part.origin, periodic=False))
        self.design, self.part = design, part
        inside, layout = part.inside, design.layout
        edge, _ = part.edges
        away = design.optimization.filter_radius * np.abs(design.filtered - design.level)
        field = np.where(layout, 1.0, -1.0) * np.clip(away, NEAR[0] * edge, NEAR[1] * edge)
        # the voids of the zones, which have their own shapes: the values around them; no material
        # in the other voxels out of the part (beyond a band of finer voxels, or in a pocket)
        if not inside.all():
            place = ndimage.distance_transform_edt(~inside, return_distances=False,
                                                   return_indices=True)  # fmt: skip
            field = field[tuple(place)]
            voids = [k for k, z in enumerate(part.zones) if not z.material]
            field[~inside & ~np.isin(part.zone, voids)] = -NEAR[1] * edge
        self._field = field
        most = 0.5 * NEAR[0] * edge  # so that the centre of every voxel stays on its side
        self._level = float(np.clip(self._fitted(), -most, most))

    @property
    def sampling(self) -> np.ndarray:
        """Voxels, in parts as long as they are wide: a web may have a single one."""
        spacing = np.asarray(self.part.spacing)
        return spacing / np.ceil(spacing / self.part.edges[0] - 1e-9)

    # -- the function ------------------------------------------------------------------------

    def _sampled(self, function):
        """The function of a CAD file, known on a grid of the box, at any points: on the sides of
        the box and beyond, that just inside them, which a solid drawn flush with a side holds."""
        part, count = self.part, 2 * np.asarray(self.part.shape) + 1
        first = np.asarray(part.origin) + WITHIN * np.asarray(part.spacing)
        step = (0.5 - WITHIN / np.asarray(part.shape)) * part.spacing
        axes = [first[a] + np.arange(count[a]) * step[a] for a in range(3)]
        values = function(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1))
        return lambda x: ndimage.map_coordinates(values, ((x - first) / step).T, order=1,
                                                 mode="nearest")  # fmt: skip

    @cached_property
    def _shapes(self) -> list:
        """The zones that cut the box: their index, and their sides that do."""
        part = self.part
        lower, size = np.asarray(part.origin), np.asarray(part.size)
        corners = lower + size * np.array(list(itertools.product((0.0, 1.0), repeat=3)))
        slack = 1e-6 * float(size.max())
        out = []
        for k, zone in enumerate(part.zones):
            sides, away = {}, False
            for name, function in zone.sides().items():
                if zone.drawn:
                    sides[name] = self._sampled(function)
                    continue
                flat = name in ("from", "to") or "box" in zone.shape or "beyond" in zone.shape
                values = function(corners)
                if flat and values.max() <= slack:
                    continue  # the whole box is on its inner side
                away |= flat and values.min() >= -slack
                sides[name] = function
            if not away:
                out.append((k, sides))
        return out

    def implicit_tree(self, depth: float = 0.0):
        """The design and the sides of the zones, whose edges the mesh follows (:mod:`
        morphogen.models.trees`)."""
        from morphogen.models.trees import Tree

        out = Tree.leaf("design", lambda x, band: self._own(x), 1.0)
        for k, sides in self._shapes:
            leaves = [Tree.leaf(f"{k}/{name}", lambda x, band, f=side: f(x))
                      for name, side in sides.items()]  # fmt: skip
            if not leaves:  # it holds the whole box
                leaves = [Tree.leaf(f"{k}/", lambda x, band: np.full(len(x), -band))]
            zone = Tree.combine("max", leaves)
            if self.part.zones[k].material:
                out = Tree.combine("min", [out, zone])
            else:
                out = Tree.combine("max", [out, zone.negated()])
        return out

    def _zone(self, sides: dict, points) -> np.ndarray:
        if not sides:  # it holds the whole box
            return np.full(len(points), -np.inf)
        return np.max([f(points) for f in sides.values()], axis=0)

    def _last(self, points) -> np.ndarray:
        """The zone that decides at each point, the last that holds it (-1: none)."""
        out = np.full(len(points), -1)
        for k, sides in self._shapes:
            out[self._zone(sides, points) <= 0.0] = k
        return out

    def _own(self, points) -> np.ndarray:
        """The function of the design away from the zones."""
        return self._level - self._designed(points)

    def _designed(self, points) -> np.ndarray:
        part = self.part
        index = (points - np.asarray(part.origin)) / np.asarray(part.spacing) - 0.5
        return ndimage.map_coordinates(self._field, index.T, order=1, mode="nearest")

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        out = self._own(points)
        for k, sides in self._shapes:
            d = self._zone(sides, points)
            out = np.minimum(out, d) if self.part.zones[k].material else np.maximum(out, -d)
        return np.clip(out, -reach, reach)

    def _fitted(self) -> float:
        """The level that gives the part the volume of the design, counted at 64 points per voxel:
        those that the zones do not decide are in the part when their value is over the level."""
        part = self.part
        axes = [o + (np.arange(4 * n) + 0.5) * h / 4.0
                for n, h, o in zip(part.shape, part.spacing, part.origin, strict=True)]  # fmt: skip
        count, values = 64 * int(self.design.layout.sum()), []
        for first in range(0, len(axes[0]), 4):  # a layer of voxels at a time
            points = np.stack(np.meshgrid(axes[0][first : first + 4], *axes[1:], indexing="ij"),
                              axis=-1).reshape(-1, 3)  # fmt: skip
            zone = np.zeros(len(points), dtype=np.int8)
            for k, sides in self._shapes:
                zone[self._zone(sides, points) < 0.0] = 1 if part.zones[k].material else -1
            count -= int((zone == 1).sum())
            values.append(self._designed(points[zone == 0]))
        values = np.sort(np.concatenate(values))[::-1]
        if not 0 < count < len(values):
            return 0.0
        return 0.5 * float(values[count - 1] + values[count])

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points) < 0.0

    def voxelize(self, shape=None, *, voxel_size=None, grid=None, supersampling: int = 1):
        from morphogen.image import VoxelImage

        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        axes = [o + (np.arange(n) + 0.5) * h
                for n, h, o in zip(grid.shape, grid.spacing, grid.origin, strict=True)]  # fmt: skip
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        if supersampling != 1:
            raise ValueError("supersampling: 1 for the body of a design")
        data = self.contains(points).reshape(grid.shape).astype(np.uint8)
        return VoxelImage.from_grid(data, grid, name="phase")

    def _geometry(self) -> dict:
        raise NotImplementedError("the body of a design is written as a mesh (write)")

    @classmethod
    def _from_geometry(cls, *args, **kwargs):
        raise NotImplementedError("the body of a design is read back from its mesh")

    # -- the mesh ----------------------------------------------------------------------------

    def mesh(self, size: float | None = None, order: int = 2, *, mesher: str = "auto"):
        """The :class:`~morphogen.io.cad.CadMesh` of the body, of tetrahedra of about ``size`` at
        most (by default two voxels with MMG, one with the isosurface stuffing), its faces named by
        the zones; ``mesher``: ``"mmg"``, ``"stuffing"``, or the first when it is installed (see the
        module)."""
        from morphogen.mesh.conforming import conforming_mesh, has_mmg
        from morphogen.mesh.stuffing import stuffed_mesh

        if mesher not in ("auto", "mmg", "stuffing"):
            raise ValueError("mesher: auto, mmg or stuffing")
        edge, _ = self.part.edges
        if mesher == "mmg" or (mesher == "auto" and has_mmg()):
            size = 2.0 * edge if size is None else float(size)
            edge = min(edge, size)  # fine enough for a web of one voxel, whatever the largest
            mesh = conforming_mesh(self, size=size, min_size=0.5 * edge, hausdorff=0.2 * edge,
                                   phases="solid", order=order, periodic=False)  # fmt: skip
        else:
            if mesher == "auto":
                log.warning("the body of the design is meshed without MMG: the edges of the bores "
                            "are cut at the size of the elements")  # fmt: skip
            size = edge if size is None else float(size)
            mesh = stuffed_mesh(self, size=size, phases=[1], order=order)
        return self._named(self._held(mesh), size)

    def _named(self, mesh, size: float):
        """The :class:`~morphogen.io.cad.CadMesh` of a mesh of the body, its faces named by the
        zones; ``size``: that of its elements, of which the corners of a face may be a fifth away
        from the boundary of its zone."""
        from morphogen.io.cad import CadBody, CadMesh, CadSolid, _faces_of_triangles
        from morphogen.mesh.surface import SurfaceMesh

        element, side = np.nonzero(mesh._free_mask())
        faces = mesh.free_faces()
        ids = self._owners(mesh, faces[:, :3], size)
        seen, beside, *_ = self._seen(mesh.nodes, faces[:, :3], ids)
        ids = np.where((ids == 0) & (seen >= 0), beside[:, 0] + 1, ids)
        used, corners = np.unique(faces[:, :3], return_inverse=True)
        triangles = corners.reshape(-1, 3)
        points = mesh.nodes[used]
        names = {k + 1: z.name for k, z in enumerate(self.part.zones)}
        found = _faces_of_triangles(points, triangles, ids, {}, {}, names)
        volume = float(np.abs(mesh.volumes()).sum())
        solid = CadSolid(1, "design", volume, sum(f.area for f in found.values()),
                         tuple(sorted(found)))  # fmt: skip
        surface = SurfaceMesh(points, triangles)
        body = CadBody(path=Path("design"), unit="", file_unit=None, solids=[solid], faces=found,
                       surface=surface, face_ids=ids, kind="mesh")  # fmt: skip
        return CadMesh(mesh=mesh, faces=faces, face_ids=ids, elements=element, sides=side,
                       body=body)  # fmt: skip

    def _held(self, mesh):
        """The pieces of a ``mesh`` whose voxels of the design the supports hold, as those of a
        design in several pieces, or else the largest: the crumbs that a level leaves apart are
        dropped, with a warning when they are more than a voxel."""
        import dataclasses

        from morphogen.kernels.meshes import surface_parity

        label, count = mesh.components()
        if count > 1:
            part, layout = self.part, self.design.layout
            places = (mesh.nodes - np.asarray(part.origin)) / np.asarray(part.spacing) - 0.5
            faces, own = mesh.free_faces()[:, :3], label[np.nonzero(mesh._free_mask())[0]]
            inside = [surface_parity(places, faces[own == k], part.shape) for k in range(count)]
            held = np.array([part.joined(layout & (voxels > 0)).any() for voxels in inside])
            volumes = np.bincount(label, np.abs(mesh.volumes()))
            kept = held if held.any() else volumes == volumes.max()
            lost = float(volumes[~kept].sum())
            if lost > part.voxel:
                log.warning("%.2g %% of the body of the design, apart from the rest, is left out: "
                            "no support holds it", 100.0 * lost / volumes.sum())  # fmt: skip
            mesh = mesh.select(kept[label])
        return dataclasses.replace(mesh, phase=np.zeros(mesh.n_elements, dtype=np.int64))

    def _seen(self, nodes, faces, ids) -> tuple:
        """What each face of the surface of a mesh of the body draws: the face of the voxels of the
        part that is the nearest and looks the same way, less than a voxel away, and in its plane on
        a side of the box (-1: none, the design ends there), or less than a step before it on the
        surface of a zone, the crest of a crown; and the zones beside it (-1: none), the solid one
        behind it, up to half a voxel, by its own shape, and the void one before the face that it
        draws. Then the views from which they are found, a centre in voxels and a normal: those of
        these faces and those of the voxels. A face on the surface of a zone (``ids``, from 1; 0:
        none) with void ones before it always draws the nearest of those that these leave: the wall
        of a bore may be far from them, in voxels longer than wide. So does one on a side of the box
        where a void holds what is just inside: a cut too shallow for the mesh. The others there
        draw the flat faces of the voxels; where a cut leaves only a rim narrower than half a voxel,
        the faces of this cut, which does not hold them."""
        part, spacing = self.part, np.asarray(self.part.spacing)
        x = nodes[faces] / spacing
        n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        low = np.asarray(part.origin) / spacing
        flat = ((np.abs(x - low).max(axis=1) < 1e-4) | (np.abs(x - low - part.shape).max(axis=1)
                                                        < 1e-4)).any(axis=1)  # fmt: skip
        x = x.mean(axis=1)
        views = np.hstack([x, n])
        voxels = np.hstack([part.nodes[part.faces].mean(axis=1) / spacing, part._normals])
        side = part._sides() & (part._behind < 0)
        seen = cKDTree(voxels).query(views)[1]
        away, normals = x - voxels[seen, :3], part._normals[seen]
        ahead = np.abs(np.einsum("ij,ij->i", away, normals))
        there = (np.abs(away).max(axis=1) < 0.75) & (np.einsum("ij,ij->i", n, normals) > 0.3)
        there &= (ahead < np.where(ids > 0, STEP, 1e-4)) | ~side[seen]
        step = n / spacing
        step *= 0.25 * part.edges[0] / np.linalg.norm(step, axis=1, keepdims=True)
        solid = np.array([*(z.material for z in part.zones), False])
        ahead = np.clip(x * spacing + step, (low + WITHIN) * spacing,
                        (low + part.shape - WITHIN) * spacing)  # fmt: skip
        under, half = (self._last(p) for p in (x * spacing - step, (x - 0.5 * n) * spacing))
        behind = np.where(solid[under], under, np.where(solid[half], half, -1))
        front, nearest = np.zeros((len(part.zones), len(x)), dtype=bool), np.full(len(x), np.inf)
        for k, sides in self._shapes:  # the void zones before each: a solid one fills them
            held = self._zone(sides, ahead) <= 0.0
            if solid[k]:
                front[:, held] = False
            else:
                front[k] = held
        cut = front.any(axis=0)
        for k, held in enumerate(front):
            own, at = np.flatnonzero(part._behind == k), np.flatnonzero((flat | (ids > 0)) & held)
            if own.size and at.size:
                gap, face = cKDTree(voxels[own]).query(views[at])
                gap -= 0.5 * (ids[at] == k + 1)  # (first those of the zone that it bounds)
                at, face, gap = (v[gap < nearest[at]] for v in (at, face, gap))
                seen[at], there[at], nearest[at] = own[face], True, gap
        if (at := np.flatnonzero(flat & ~cut)).size and side.any():
            own = np.flatnonzero(side)
            gap, k = cKDTree(voxels[own]).query(views[at])
            at, k = at[gap < 0.75], k[gap < 0.75]
            seen[at], there[at] = own[k], True
        before = np.where(flat & ~cut & ~part._goes_on[seen], -1, part._behind[seen])
        return np.where(there, seen, -1), np.stack([behind, before], axis=1), views, voxels

    def _owners(self, mesh, faces, size: float) -> np.ndarray:
        """The zone of each boundary face, from 1 (0: the design, or the box): the leaf of the
        tree that it was cut from, or else the zone whose boundary holds its corners."""
        if mesh.leaf_names is not None:
            if not len(mesh.faces):  # nothing was cut in the box
                return np.zeros(len(faces), dtype=np.int64)
            zones = np.array([int(n.split("/")[0]) + 1 if "/" in n else 0 for n in mesh.leaf_names])
            n = mesh.n_nodes
            weights = np.array([n * n, n, 1], dtype=np.int64)
            keys = np.sort(mesh.faces[:, :3], axis=1).astype(np.int64) @ weights
            order = np.argsort(keys)
            wanted = np.sort(faces, axis=1).astype(np.int64) @ weights
            place = np.minimum(np.searchsorted(keys[order], wanted), len(keys) - 1)
            found = keys[order][place] == wanted
            return np.where(found, zones[mesh.face_leaves[order][place]], 0)
        points = mesh.nodes[faces].reshape(-1, 3)
        out = np.zeros(len(faces), dtype=np.int64)
        best = np.full(len(faces), 0.2 * size)
        for k, sides in self._shapes:
            far = np.abs(self._zone(sides, points)).reshape(-1, 3).max(axis=1)
            out = np.where(far < best, k + 1, out)
            best = np.minimum(best, far)
        return out

    # -- the check ---------------------------------------------------------------------------

    def _placed(self, mesh, conditions) -> list:
        """Some conditions of the part with the faces that they take on a mesh of the body
        (:meth:`_taken`). A load per area keeps its total on a patch that a box or a sphere cuts in
        plane faces. What would hold the part where the design has no material is left out."""
        from morphogen.structures.problem import face_integrals

        part, out = self.part, []
        drawn = self._seen(mesh.mesh.nodes, mesh.faces[:, :3], mesh.face_ids)
        for c in conditions:
            if c.where is None:
                out.append(c)
                continue
            mask, label = self._taken(c, mesh, *drawn), f"{c.label} ({c.where.describe()})"
            if not mask.any():
                if c.kind != "fixed":
                    raise ValueError(f"{label}: the body has no material where it acts")
                log.warning("%s does not hold the body, which has no material there", label)
                continue
            if c.kind in ("pressure", "traction"):
                on, areas = part._selected(c), face_integrals(mesh.mesh.nodes, mesh.faces[mask])[1]
                plane = not np.ptp(part._normals[on], axis=0).any()
                if plane:  # as the voxels see them, along their only normal
                    areas = areas @ part._normals[on][0]
                ratio = float(np.abs(areas).sum() / part._areas[on].sum())  # of their projections
                if (c.where.box or c.where.sphere) and plane:
                    c = replace(c, value=np.divide(c.value, ratio))
                elif abs(ratio - 1.0) > 0.05:
                    log.warning("%s: projected along the axes, its faces on the body have %.2f "
                                "times the area of those of the voxels", label, ratio)  # fmt: skip
            out.append(replace(c, where=_Drawn(**vars(c.where), mask=mask)))
        return out

    def _taken(self, c, mesh, seen, beside, views, voxels) -> np.ndarray:
        """Which faces of a mesh of the body a condition takes, from what they draw (:meth:`_seen`):
        those that draw the faces of the voxels on which it acts, by their own normals and by the
        true shapes of the zones that it names, or those that hold a patch smaller than they are and
        look the same way the most; none where the design has no material."""
        part, near = self.part, np.flatnonzero(seen >= 0)
        mask = np.zeros(len(seen), dtype=bool)
        there = part._selected(c) & self.design.layout[tuple(part.face_cells.T)]
        if not there.any() or not near.size:
            return mask
        mask[near] = part._within(c.where)[seen[near]]
        if c.where.names is not None:
            own = [k for k, z in enumerate(part.zones) if z.name in c.where.names]
            mask &= np.isin(beside, own).any(axis=1)
        if c.where.normal is not None:
            n = views[:, 3:] / part.spacing
            least = np.cos(np.radians(c.where.angle)) * np.linalg.norm(c.where.normal)
            mask &= n @ c.where.normal >= least * np.linalg.norm(n, axis=1)
        if not mask.any():
            x, n = np.hsplit(voxels[there], 2)
            near = near[cKDTree(views[near]).query(voxels[there], k=min(12, len(near)))[1]]
            near = near.reshape(len(x), -1)
            held = _before(x[:, None], mesh.mesh.nodes[mesh.faces[near, :3]] / part.spacing)
            alike = np.where(held, np.einsum("ikj,ij->ik", views[near, 3:], n), 0.0)
            best = alike.max(axis=1, keepdims=True)
            mask[near[alike > np.maximum(0.3, best - 0.3)]] = True
        return mask

    def problem(self, case: str | None = None, *, size: float | None = None, order: int = 2,
                mesh=None):  # fmt: skip
        """The :class:`~morphogen.structures.problem.StructuralProblem` of a case (without its
        name, what holds the part and what it carries) on the ``mesh`` given, or on one of
        ``size``."""
        from morphogen.structures.material import EffectiveMaterial
        from morphogen.structures.problem import StructuralProblem

        part = self.part
        mesh = self.mesh(size, order) if mesh is None else mesh
        solid = EffectiveMaterial.isotropic(part.young, part.poisson, density=part.density or None)
        lasting = [c for c in part.conditions if c.kind in ("fixed", "mass")]
        return StructuralProblem(mesh, solid, self._placed(mesh, [*lasting, *self._loads(case)]))

    def _loads(self, case: str | None) -> list:
        """The loads of a case: its own, and those that act in all of them."""
        if case is None:
            return []
        common = [c for c in self.part.conditions if c.kind not in ("fixed", "mass")]
        return [*common, *self.part.cases.get(case, [])]

    def check(self, *, size: float | None = None, order: int = 2, mesh=None,
              solver: str = "auto", path=None, buckling: bool = False) -> dict:  # fmt: skip
        """The body solved on its mesh: its ``mass`` (its volume without a density), the
        ``frequencies`` when the design follows them, the ``compliances`` of the cases, the largest
        von Mises ``stresses`` at the nodes farther than ``apart`` (an option of the design) from
        what is held, along whose edges they grow without end with the refinement, and the
        ``excess`` of the worst of the limits, relative; its fields in the file ``path`` (.vtu).
        ``buckling``: by how much the loads of each case can grow before the body buckles
        (:mod:`morphogen.structures.buckling`), as they are (``critical``) and ``reversed``."""
        mesh = self.mesh(size, order) if mesh is None else mesh
        out, fields, _ = self._solved(mesh, solver, buckling)
        if path is not None:
            from morphogen.io.meshes import write_vtu_tet

            write_vtu_tet(path, mesh.mesh, point_data=fields)
        return out

    def _solved(self, mesh, solver: str = "auto",
                buckling: bool = False) -> tuple[dict, dict, np.ndarray]:  # fmt: skip
        """The body solved on a ``mesh``: what :meth:`check` gives, the fields at the nodes and
        whether the stresses of each count."""
        from morphogen.structures.buckling import buckling_factors
        from morphogen.structures.material import von_mises
        from morphogen.structures.problem import StructuralResult
        from morphogen.structures.vibration import natural_modes

        part, optimization = self.part, self.design.optimization
        volume = float(np.abs(mesh.mesh.volumes()).sum())
        out = {"mass" if part.density > 0 else "volume": volume * (part.density or 1.0),
               "nodes": mesh.mesh.n_nodes, "elements": mesh.mesh.n_elements, "compliances": {},
               "stresses": {}, "frequencies": []}  # fmt: skip
        amount = volume / (part.voxel * float(part.inside.sum()))
        missed = [] if optimization.fraction is None else [amount / optimization.fraction - 1.0]
        fields = {}
        model = self.problem(mesh=mesh)  # one factorization for the cases and the modes
        values, _ = model.prescribed()
        nodes = mesh.mesh.nodes
        held = nodes[~np.isnan(values).reshape(-1, 3).all(axis=1)]
        counted = cKDTree(held).query(nodes)[0] > optimization.apart
        free = np.flatnonzero(np.isnan(values))
        factor = model._solver(model.stiffness()[free][:, free], free, solver, 1e-9)
        loads = {name: self._placed(mesh, self._loads(name)) for name in part.case_names}
        for name in part.case_names:
            load = sum(np.asarray(model.condition_loads(c)).ravel() for c in loads[name])
            u = np.zeros(model.n_dofs)
            u[free] = factor.solve(load[free])[0]
            result = StructuralResult(problem=model, displacement=u.reshape(-1, 3), strain=None,
                                      stress=None, von_mises=None, energy=None)  # fmt: skip
            nodal = von_mises(result.nodal_stresses())
            out["compliances"][name] = float(load @ u)
            out["stresses"][name] = float(nodal[counted].max())
            fields[f"displacement_{name}"], fields[f"von_mises_{name}"] = result.displacement, nodal
        for name, cap in optimization.limits.get("compliance", {}).items():
            missed.append(out["compliances"][name] / cap - 1.0)
        for name, cap in optimization.limits.get("stress", {}).items():
            missed.append(out["stresses"][name] / cap - 1.0)
        if optimization.vibrates:
            modes = natural_modes(model, optimization.modes, solver=solver, factor=factor)
            out["frequencies"] = np.asarray(modes.frequencies).tolist()
            fields.update(modes.point_data())
            if "frequency" in optimization.limits:
                missed.append(optimization.limits["frequency"] / out["frequencies"][0] - 1.0)
        if buckling:
            if not part.case_names:
                raise ValueError("buckling: a part with loads")
            out["buckling"] = {}
            for name in part.case_names:
                found = buckling_factors(model, 2, loads=loads[name], factor=factor)
                out["buckling"][name] = {"critical": found.critical, "reversed": found.reversed,
                                         "factors": found.factors.tolist(),
                                         "places": found.places.tolist()}  # fmt: skip
                fields[f"buckling_{name}"] = found.shapes[0]
        out["excess"] = float(max(missed))
        return out, fields, counted

    # -- files -------------------------------------------------------------------------------

    def write(self, path, *, size: float | None = None, mesh=None,
              unit: str = "millimeter") -> Path:  # fmt: skip
        """The surface of the body in a file: STL, with the numbers of the design, or STEP (solids
        of plane triangles), in millimetres, those of a design whose lengths are in ``unit``
        (:data:`morphogen.io.cad.UNITS`)."""
        from morphogen.io.cad import UNITS, unit_name
        from morphogen.io.meshes import write_stl
        from morphogen.io.printing import write_step
        from morphogen.mesh.surface import SurfaceMesh

        path, scale = Path(path), UNITS[unit_name(unit)]
        mesh = self.mesh(size, 1) if mesh is None else mesh
        surface = mesh.body.surface
        if path.suffix.lower() == ".stl":
            write_stl(path, surface)
        elif path.suffix.lower() in (".step", ".stp"):
            write_step(path, [SurfaceMesh(scale * surface.vertices, surface.faces)])
        else:
            raise ValueError(f"{path.name}: .stl or .step")
        return path
