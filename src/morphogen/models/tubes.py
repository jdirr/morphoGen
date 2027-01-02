"""Tubes whose wall is a cell of the plane wrapped around an axis: re-entrant and hexagonal
columns, stars, chiral rings, rotating units or slotted sheets, in whole cells around and in layers
along the tube, between solid end rings.

**The wrapped sheet.** The cell of the plane has a function ``f(u, v)``, negative in the solid. At
the radius ``r``, the angle ``θ`` and the height ``z`` the tube has that of the sheet unrolled at
the radius ``R`` (``reference_radius``)::

    f(u, v),  u = R θ,  v = z,  between the radii r_i and r_o

so that its walls are radial: they are as thick as drawn at ``R``, ``r / R`` times that elsewhere
around the tube. ``around`` whole cells close the circumference ``2π R``, which sets the scale of
the cell (all its lengths, its thickness too): ``2π R / (around p)``, ``p`` the period that goes
around.
A wrapped tube keeps the solid fraction of its cell: ``∫ f r dr dθ / R`` over the wall is the
fraction of the sheet times the volume of the tube.

``layers`` whole cells are stacked along the axis, closed by the ``rings``, solid rings of the same
wall at its two ends. :meth:`WrappedTube.tube_domain` gives the box of the whole tube.

**Meshes.** One cell of the sheet, its four sides matching, is meshed in the plane
(:func:`~morphogen.mesh.triangles.plane_mesh`), extruded through the wall and wrapped, its copies
joined node to node: :meth:`TubeStructure.cell_mesh` is one layer of the tube, its two ends
matching — the cell of a beam periodic along its axis, of
:func:`~morphogen.homogenization.beam_sections.beam_stiffness` and of
:func:`~morphogen.homogenization.beam_buckling.beam_buckling` —, :meth:`TubeStructure.tube_mesh` the
whole tube with its rings, and :meth:`TubeStructure.surface` its closed surface, for STL and STEP
files (``write_stl``, ``write_step``). Theory notes: §520.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.shapes import ShapeStructure, ShapeTable
from morphogen.seeding import SeedLike, make_rng

__all__ = ["LOST", "TubeStructure", "WrappedTube"]

log = logging.getLogger("morphogen")

#: The share of the solid that the mesh of a tube may miss (or add) before it is told: a size of
#: the order of the thickness of the ribs loses some of them
LOST = 0.05


class _Sheet(Microstructure):
    """The unrolled wall of a tube, for the meshes of its plane: the cell in the box ``[0, pu] x
    [low, high]``, solid beyond the ``band`` of its layers (the rings) if one is given."""

    kind = "wrapped_sheet"

    def __init__(self, domain: Domain, tube: TubeStructure, band=None) -> None:
        super().__init__(domain)
        self.tube, self.band = tube, band
        self.lipschitz = tube.table.lipschitz

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        value = self.tube.sheet_at(p[:, 0], p[:, 1], reach)
        if self.band is not None:
            value = np.minimum(value, np.minimum(p[:, 1] - self.band[0], self.band[1] - p[:, 1]))
        return value

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self.level_set_at(grid.center_points()).reshape(grid.shape)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set")

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        image = self.level_set(shape, voxel_size=voxel_size, grid=grid)
        return image.with_data((np.asarray(image.data) <= 0.0).astype(np.uint8))

    def _geometry(self) -> dict:  # pragma: no cover - not saved
        raise NotImplementedError("the sheet of a tube: save the tube")

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):  # pragma: no cover - not saved
        raise NotImplementedError("the sheet of a tube: read the tube")


@register_kind
class TubeStructure(Microstructure):
    """A tube of wrapped plane cells (see the module): the ``table`` of the shapes of the cell, the
    ``scale`` of its lengths, its axis along the tube (``along``: 0 or 1), its ``shift`` along it in
    periods, the cells ``around`` and the ``layers``, the radii, the heights of the ``rings`` and
    the ``axis`` of the tube, through the centre of the domain."""

    kind = "wrapped_tube"

    def __init__(self, domain, table: ShapeTable, *, around: int, layers: int, radius: float,
                 inner_radius: float, reference_radius: float, along: int = 1, shift: float = 0.0,
                 rings=(0.0, 0.0), axis: int = 2, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.table = table
        self.around, self.layers = int(around), int(layers)
        self.radius, self.inner_radius = float(radius), float(inner_radius)
        self.reference_radius = float(reference_radius)
        self.along, self.shift = int(along), float(shift)
        self.rings = tuple(float(h) for h in rings)
        self.axis = int(axis)
        pitch = 2.0 * math.pi * self.reference_radius / self.around
        self.scale = pitch / float(table.period[1 - self.along])
        # the periods of the sheet: around the tube (at the reference radius), and along it
        self.pitch = pitch
        self.layer_height = self.scale * float(table.period[self.along])
        # lengths around the tube at a radius r are r / R times those of the sheet
        self.lipschitz = table.lipschitz * max(1.0, self.reference_radius / self.inner_radius)

    # -- dimensions ----------------------------------------------------------------------------

    @property
    def height(self) -> float:
        """The height of the tube, its rings included."""
        return self.layers * self.layer_height + sum(self.rings)

    @property
    def base(self) -> float:
        """The height of the foot of the tube along its axis: the tube is centred in its domain."""
        return float(self.domain.center[self.axis]) - 0.5 * self.height

    def layer_bounds(self) -> np.ndarray:
        """The heights of the ends of the layers along the axis (layers + 1)."""
        return self.base + self.rings[0] + self.layer_height * np.arange(self.layers + 1)

    def wall_volume(self) -> float:
        """The volume between the two radii over the height."""
        return math.pi * (self.radius**2 - self.inner_radius**2) * self.height

    # -- the function --------------------------------------------------------------------------

    def sheet_at(self, u, v, reach: float = np.inf) -> np.ndarray:
        """The function of the sheet without its rings at the lengths ``u`` around the tube (at the
        reference radius) and ``v`` along it from the foot of the layers, in the lengths of the
        sheet."""
        points = np.empty((np.size(u), 2))
        points[:, 1 - self.along] = np.asarray(u, dtype=float).ravel() / self.scale
        points[:, self.along] = (np.asarray(v, dtype=float).ravel() / self.scale
                                 + self.shift * self.table.period[self.along])  # fmt: skip
        cap = 0.25 * float(self.table.period.min())
        near = cap if not np.isfinite(reach) else min(float(reach) / self.scale, cap)
        return self.scale * self.table.evaluate(points, near)

    def _polar(self, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        b, c = (self.axis + 1) % 3, (self.axis + 2) % 3
        centre = self.domain.center
        x, y = p[:, b] - centre[b], p[:, c] - centre[c]
        return np.hypot(x, y), np.arctan2(y, x), p[:, self.axis] - self.base - self.rings[0]

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        r, theta, v = self._polar(points)
        top = self.layers * self.layer_height
        value = self.sheet_at(self.reference_radius * theta, v, reach)
        # the rings: solid below the first layer and above the last
        value = np.minimum(value, np.minimum(v, top - v))
        wall = np.maximum(r - self.radius, self.inner_radius - r)
        ends = np.maximum(-self.rings[0] - v, v - top - self.rings[1])
        return np.maximum(value, np.maximum(wall, ends))

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points) <= 0.0

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of the tube at the centres of the voxels."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self.level_set_at(grid.center_points()).reshape(grid.shape)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = np.asarray(self.level_set(grid=fine).data) <= 0.0
        meta = self.image_metadata()
        if ss == 1:
            return VoxelImage.from_grid(inside.astype(np.uint8), grid, name="phase", metadata=meta)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=meta)

    # -- the meshes ----------------------------------------------------------------------------

    def _plane(self, size: float, whole: bool, **options):
        """The triangles of one cell around the tube: of one layer, or over the whole height."""
        from morphogen.mesh.triangles import plane_mesh

        low, high, band = 0.0, self.layer_height, None
        if whole:
            band = (0.0, self.layers * self.layer_height)
            low, high = -self.rings[0], band[1] + self.rings[1]
            if not any(self.rings):
                band = None
        box = Domain((self.pitch, high - low, 0.25 * self.pitch), origin=(0.0, low, 0.0),
                     periodic=True)  # fmt: skip
        wall = _Sheet(box, self, band)
        # thin ribs bend as the cube of their thickness: their functions on a grid finer than the
        # default of the sections, for a solid within 1 % of its area
        options = {"background": 0.25 * size, **options}
        mesh = plane_mesh(wall, size=size, phases=(1,), **options)
        # a mesh too coarse for the ribs loses them, and the tube its stiffness
        points = [low + (np.arange(300) + 0.5) / 300 * (high - low) for low, high in
                  zip(box.origin[:2], box.upper[:2], strict=True)]  # fmt: skip
        u, v = (x.ravel() for x in np.meshgrid(*points))
        solid = float(np.mean(wall.level_set_at(np.column_stack([u, v, np.zeros(u.size)])) < 0.0))
        found = float(np.sum(mesh.areas())) / (self.pitch * (high - low))
        if abs(found - solid) > LOST * solid:
            log.warning("mesh of a tube: the solid of the sheet is %.3g of its area, %.3g in the "
                        "mesh; take a smaller size than %.3g", solid, found, size)  # fmt: skip
        pairs = mesh.periodic_pairs(0)
        sides = [len(mesh.side_nodes(0, side)) for side in (0, 1)]
        if len(pairs) != sides[0] or len(pairs) != sides[1]:
            raise RuntimeError("the two sides of the mesh of the cell do not match")
        return mesh, pairs

    def _wrapped(self, size: float, radial: int, whole: bool, order: int, **options):
        """The tetrahedra of the tube over the triangles of :meth:`_plane`."""
        from morphogen.mesh.tetra import TetMesh

        if not float(size) > 0.0:
            raise ValueError("size: positive")
        if int(radial) < 1:
            raise ValueError("radial: one element at least through the wall")
        if int(order) not in (1, 2):
            raise ValueError("order: 1 or 2")
        sheet, pairs = self._plane(float(size), whole, **options)
        n = sheet.n_nodes
        master = np.arange(n)
        master[pairs[:, 1]] = pairs[:, 0]  # the right side of a cell is the left side of the next
        own = np.flatnonzero(master == np.arange(n))
        rank = np.empty(n, dtype=np.int64)
        rank[own] = np.arange(own.size)
        cells = np.arange(self.around)
        right = np.zeros(n, dtype=np.int64)
        right[pairs[:, 1]] = 1
        # the numbers of the nodes of each copy of the sheet on the closed wall
        number = ((cells[:, None] + right) % self.around) * own.size + rank[master]
        tri = number[:, sheet.elements].reshape(-1, 3)
        u = (cells[:, None] * self.pitch + sheet.nodes[own, 0]).ravel()
        v = np.tile(sheet.nodes[own, 1], self.around)
        flat = u.size
        # the copies are cut alike, and the two ends of a layer: a node counts as its first image
        image = np.arange(n)
        if not whole:
            ends = sheet.periodic_pairs(1)
            image[ends[:, 1]] = ends[:, 0]
        key = np.tile(rank[master[image[own]]], self.around)
        # each prism is cut into three tetrahedra from the least of its nodes (TriMesh.extruded)
        rows = np.arange(len(tri))[:, None]
        tri = tri[rows, np.lexsort((tri, key[tri]), axis=1)]
        a, b, c = tri.T
        one = np.stack([np.column_stack(t) for t in (
            (a, b, c, c + flat), (a, b, c + flat, b + flat), (a, b + flat, c + flat, a + flat)
        )], axis=1).reshape(-1, 4)  # fmt: skip
        tets = np.concatenate([one + k * flat for k in range(int(radial))])
        radii = np.linspace(self.inner_radius, self.radius, int(radial) + 1)
        theta = u / self.reference_radius
        base = self.base + self.rings[0]
        centre = np.asarray(self.domain.center, dtype=float)
        ia, ib, ic = self.axis, (self.axis + 1) % 3, (self.axis + 2) % 3
        nodes = np.empty((flat * len(radii), 3))
        nodes[:, ia] = np.tile(base + v, len(radii))
        nodes[:, ib] = centre[ib] + np.concatenate([r * np.cos(theta) for r in radii])
        nodes[:, ic] = centre[ic] + np.concatenate([r * np.sin(theta) for r in radii])
        lower, upper = centre - self.radius, centre + self.radius
        lower[ia] = self.base if whole else base
        upper[ia] = self.base + self.height if whole else base + self.layer_height
        for side, value in ((sheet.lower[1], lower[ia]), (sheet.upper[1], upper[ia])):
            nodes[np.tile(np.abs(v - side) <= 1e-9 * self.height, len(radii)), ia] = value
        p = nodes[tets]
        turned = np.linalg.det(p[:, 1:] - p[:, :1]) < 0.0
        tets[turned] = tets[turned][:, [0, 2, 1, 3]]
        meta = {"mesher": "wrapped sheet", "size": float(size), "radial": int(radial),
                "around": self.around, "layers": self.layers if whole else 1}  # fmt: skip
        mesh = TetMesh(nodes, tets, np.ones(len(tets), dtype=np.int64), lower, upper,
                       periodic=not whole, metadata=meta)  # fmt: skip
        return mesh.quadratic() if int(order) == 2 else mesh

    def cell_mesh(self, *, size: float, radial: int = 2, order: int = 1, **options):
        """The tetrahedra of one layer of the tube, its two ends matching along the axis
        (:class:`~morphogen.mesh.tetra.TetMesh`, its solid the phase 1): elements of ``size`` in the
        sheet, ``radial`` of them through the wall; ``options``: those of
        :func:`~morphogen.mesh.triangles.plane_mesh` (``background``, the grid on which the
        functions of the ribs are sampled, ``size / 4`` by default)."""
        return self._wrapped(size, radial, False, order, **options)

    def tube_mesh(self, *, size: float, radial: int = 2, order: int = 1, **options):
        """The tetrahedra of the whole tube, its rings included (as :meth:`cell_mesh`)."""
        return self._wrapped(size, radial, True, order, **options)

    def surface(self, *, size: float, radial: int = 1, **options):
        """The closed surface of the tube (:class:`~morphogen.mesh.surface.SurfaceMesh`), its
        edges sharp, for STL and STEP files: that of :meth:`tube_mesh`."""
        from morphogen.mesh.surface import SurfaceMesh

        mesh = self.tube_mesh(size=size, radial=radial, **options)
        faces = mesh.free_faces()
        used, inverse = np.unique(faces, return_inverse=True)
        return SurfaceMesh(mesh.nodes[used], inverse.reshape(faces.shape))

    # -- description ---------------------------------------------------------------------------

    def summary(self) -> dict:
        return {"around": self.around, "layers": self.layers, "height": self.height,
                "layer_height": self.layer_height, "radius": self.radius,
                "inner_radius": self.inner_radius, "scale": self.scale}  # fmt: skip

    def _geometry(self) -> dict:
        return {"table": self.table.to_dict(), "around": self.around, "layers": self.layers,
                "radius": self.radius, "inner_radius": self.inner_radius,
                "reference_radius": self.reference_radius, "along": self.along,
                "shift": self.shift, "rings": list(self.rings), "axis": self.axis}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        data = dict(geometry)
        return cls(domain, ShapeTable.from_dict(data.pop("table")), **data, **kwargs)


@register
@dataclass(frozen=True)
class WrappedTube(Model):
    """A tube whose wall is a cell of the plane wrapped around its axis, ``around`` whole cells
    closing its circumference and ``layers`` of them stacked along it between two solid end
    ``rings`` (see the module). ``cell``: a model of a periodic cell of the plane
    (:class:`~morphogen.models.auxetics.AuxeticLattice` — re-entrant, hybrid, stiffened, hexagonal
    with a positive angle, stars, chiral rings —, :class:`~morphogen.models.auxetics.RotatingUnits`
    or :class:`~morphogen.models.auxetics.PerforatedAuxetic`); only its proportions count, the
    number of cells around the tube sets their size. ``along``: the axis of the cell, 1 or 2, that
    goes along the tube: 1 puts the columns of the re-entrant cells along it."""

    name = "wrapped_tube"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    supports_periodic: ClassVar[bool] = False
    count_label = "cells"

    cell: Model | None = param(
        None,
        doc="The model of the cell of the plane (a mapping with a 'type' key): auxetic_lattice, "
        "rotating_units or perforated_auxetic",
        kind="model",
    )
    around: int = param(8, doc="Cells around the tube", kind="int")
    layers: int | None = param(
        None,
        doc="Cells along the tube (default: as many as the domain holds between the rings)",
        kind="int",
    )
    radius: float | None = param(
        None, doc="Outer radius of the tube (default: inscribed in the domain)", unit="length"
    )
    inner_radius: float | None = param(
        None, doc="Inner radius of the tube (default: 0.6 of the outer one)", unit="length"
    )
    reference_radius: float | None = param(
        None,
        doc="Radius at which the cell has its own proportions (default: the mean of the two)",
        unit="length",
    )
    rings: tuple[float, ...] | None = param(
        None,
        doc="Heights of the solid rings at the foot and at the top of the tube (default: none)",
        kind="floats",
        unit="length",
    )
    along: int = param(
        2, doc="Axis of the cell that goes along the tube: 1 or 2 (the other goes around it)",
        kind="int",
    )  # fmt: skip
    shift: float = param(
        0.0, doc="Where the layers cut the cell along the tube, in periods of the cell"
    )
    axis: int = param(2, doc="Axis of the tube: 0, 1 or 2", kind="int")

    def _validate(self) -> None:
        if self.cell is None:
            raise ValueError("cell: the model of the cell of the plane")
        if not hasattr(self.cell, "cell_domain") or self.cell.dimension != 2:
            raise ValueError(
                f"cell: a periodic cell of the plane (auxetic_lattice, rotating_units, "
                f"perforated_auxetic), not {self.cell.name}"
            )
        if int(self.around) < 3:
            raise ValueError("around: three cells at least around the tube")
        if self.layers is not None and int(self.layers) < 1:
            raise ValueError("layers: one at least")
        if self.along not in (1, 2):
            raise ValueError("along: 1 or 2, the axis of the cell along the tube")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        for name in ("radius", "inner_radius", "reference_radius"):
            if getattr(self, name) is not None:
                check_positive(getattr(self, name), name)
        if self.rings is not None:
            if len(self.rings) != 2:
                raise ValueError("rings: the heights of those at the foot and at the top")
            for h in self.rings:
                check_positive(h, "rings", allow_zero=True)
        if self.radius is not None:
            self._radii(self.radius)

    def _radii(self, radius: float) -> tuple[float, float, float]:
        """The outer, inner and reference radii of a tube."""
        inner = 0.6 * radius if self.inner_radius is None else float(self.inner_radius)
        if not inner < radius:
            raise ValueError("inner_radius: smaller than the radius")
        mean = self.reference_radius
        mean = 0.5 * (radius + inner) if mean is None else float(mean)
        if not inner <= mean <= radius:
            raise ValueError("reference_radius: between the two radii")
        return float(radius), inner, mean

    def _layer_height(self, reference: float) -> float:
        period = self.cell.period
        j = self.along - 1
        return 2.0 * math.pi * reference / int(self.around) * float(period[j] / period[1 - j])

    def tube_domain(self, margin: float = 0.0, origin=(0.0, 0.0, 0.0)) -> Domain:
        """The box of a tube of a given ``radius`` and number of ``layers``, with a ``margin``
        about it."""
        if self.radius is None or self.layers is None:
            raise ValueError("tube_domain: a tube with its radius and its layers")
        radius, _, mean = self._radii(self.radius)
        size = np.full(3, 2.0 * (radius + float(margin)))
        size[self.axis] = (int(self.layers) * self._layer_height(mean) + sum(self.rings or (0.0,))
                           + 2.0 * float(margin))  # fmt: skip
        return Domain(tuple(size), origin=origin, periodic=False)

    def generate(self, domain: Domain, seed: SeedLike = None) -> TubeStructure:
        self._check_domain(domain)
        _, seed_info = make_rng(seed)
        lengths = np.asarray(domain.lengths, dtype=float)
        across = float(np.delete(lengths, self.axis).min())
        radius, inner, mean = self._radii(0.5 * across if self.radius is None else self.radius)
        if 2.0 * radius > across * (1.0 + 1e-9):
            raise ValueError(f"radius: a tube {2.0 * radius:.6g} wide in a domain of {across:.6g}")
        rings = tuple(self.rings or (0.0, 0.0))
        height, room = self._layer_height(mean), float(lengths[self.axis]) - sum(rings)
        layers = math.floor(room / height * (1.0 + 1e-9)) if self.layers is None else self.layers
        if layers < 1 or layers * height > room * (1.0 + 1e-9):
            need = max(int(layers), 1) * height + sum(rings)
            raise ValueError(f"layers: the tube is {need:.6g} high, its domain "
                             f"{lengths[self.axis]:.6g} along its axis")  # fmt: skip
        cell = self.cell.generate(self.cell.cell_domain(1), seed=0)
        if not isinstance(cell, ShapeStructure):  # pragma: no cover - the cells of the plane
            raise TypeError("cell: a structure of shapes")
        return TubeStructure(domain, cell.table, around=self.around, layers=layers, radius=radius,
                             inner_radius=inner, reference_radius=mean, along=self.along - 1,
                             shift=self.shift, rings=rings, axis=self.axis, model=self,
                             seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The number of cells of the plane in the tube."""
        tube = self.generate(domain)
        return float(tube.around * tube.layers)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The height of a layer over the outer radius, and, in a domain, the height of the tube,
        its number of layers and the solid fraction of the domain to first order in the thickness
        of the ribs, where its cell gives one."""
        radius, _, mean = self._radii(1.0 if self.radius is None else self.radius)
        out = {"layer_height_over_radius": self._layer_height(mean) / radius}
        if domain is None:
            return out
        tube = self.generate(domain)
        out.update({"height": tube.height, "layers": float(tube.layers)})
        plane = self.cell.theory().get("volume_fraction_first_order")
        if plane is not None:
            solid = plane * tube.layers * tube.layer_height + sum(tube.rings)
            out["volume_fraction_first_order"] = (solid / tube.height * tube.wall_volume()
                                                  / float(np.prod(domain.lengths)))  # fmt: skip
        return out
