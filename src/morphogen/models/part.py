"""Parts ready to print: an architecture filling a shape, with walls, skins and supports.

A part is the solid

    (infill U shell U skins U supports)  inside the shape,

the shape a box (the domain), a cylinder or a tube about an axis (between the faces of the
domain along it), a sphere, or any closed triangle surface read from a file (STL, OBJ,
PLY...; the part to fill), and

* the infill any model with a level set of its phase 1 (a TPMS, a strut or plate
  lattice, a spinodoid, a hybrid...), generated in the domain;
* the shell a solid wall of thickness ``shell`` along the boundary of the shape, inside it;
* the skins the face sheets of a sandwich panel: solid plates of thicknesses
  ``(lower, upper)`` at the faces of the domain along ``skin_axis``;
* the supports the solid blocks at the ends of a beam: thicknesses ``(lower, upper)`` at
  the faces of the domain along ``support_axis``.

With ``s`` the signed distance to the shape (negative inside) and ``phi`` the function of
the infill, the function of the part is

    max(s, min(phi, -s - shell, skins, supports)),

an intersection and unions of signed distances, exact where theirs are: those of the box,
the cylinder, the tube and the sphere are exact; that of a surface is exact within a band
of nodes about it and interpolated trilinearly between the nodes of a grid
(:mod:`morphogen.mesh.distance`).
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
from morphogen.seeding import SeedLike, make_rng, seed_from_description

SHAPES = ("box", "cylinder", "tube", "sphere", "mesh")
#: Nodes along the longest edge of the grid of the distance to a surface.
MESH_RESOLUTION = 128


def _box_distance(p, lower, upper) -> np.ndarray:
    """The signed distance to an axis-aligned box."""
    centre, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    q = np.abs(p - centre) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    return outside + np.minimum(q.max(axis=1), 0.0)


def _capped(radial, axial) -> np.ndarray:
    """The signed distance of the intersection of a radial and an axial condition (a
    capped cylinder): exact where both are distances in orthogonal directions."""
    outside = np.hypot(np.maximum(radial, 0.0), np.maximum(axial, 0.0))
    return outside + np.minimum(np.maximum(radial, axial), 0.0)


@register_kind
class PartStructure(Microstructure):
    """An infill in a shape, with its shell, skins and supports (see the module)."""

    kind = "part"

    def __init__(
        self,
        domain,
        infill,
        shape,
        *,
        axis=2,
        radius=0.0,
        inner_radius=0.0,
        center=None,
        surface=None,
        resolution=MESH_RESOLUTION,
        shell=0.0,
        skins=None,
        skin_axis=2,
        supports=None,
        support_axis=0,
        **kwargs,
    ):
        super().__init__(domain, **kwargs)
        if shape not in SHAPES:
            raise ValueError(f"shape: one of {', '.join(SHAPES)}")
        self.infill = infill
        self.shape = shape
        self.axis = int(axis)
        self.radius = float(radius)
        self.inner_radius = float(inner_radius)
        self.center = domain.center if center is None else np.asarray(center, dtype=float)
        self.surface = surface
        self.resolution = int(resolution)
        self.shell = float(shell)
        self.skins = None if skins is None else tuple(float(t) for t in skins)
        self.skin_axis = int(skin_axis)
        self.supports = None if supports is None else tuple(float(t) for t in supports)
        self.support_axis = int(support_axis)
        self._sdf = None

    # -- the shape -----------------------------------------------------------------------------

    def _mesh_grid(self) -> tuple[Grid, np.ndarray]:
        """The grid of the distance to the surface and its values (computed once)."""
        if self._sdf is None:
            from morphogen.mesh.distance import BAND, signed_distance_grid

            lengths = self.domain.lengths
            h = float(lengths.max()) / self.resolution
            margin = 2.0 * h
            lower = self.domain.lower - margin
            size = lengths + 2.0 * margin
            n = tuple(math.ceil(s / h) for s in size)
            grid = Grid(Domain(size=tuple(n_ * h for n_ in n), origin=tuple(lower),
                               periodic=False), n)  # fmt: skip
            band = max(BAND, math.ceil(self.shell / h) + 2)
            self._sdf = (grid, signed_distance_grid(self.surface, grid, band))
        return self._sdf

    def shape_distance(self, points) -> np.ndarray:
        """``s``: the signed distance of the points to the shape (negative inside)."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        lower, upper = self.domain.lower, self.domain.upper
        if self.shape == "box":
            return _box_distance(p, lower, upper)
        if self.shape == "mesh":
            from morphogen.mesh.distance import interpolate

            grid, values = self._mesh_grid()
            return interpolate(values, grid, p)
        a = self.axis
        d = p - self.center
        if self.shape == "sphere":
            return np.linalg.norm(d, axis=1) - self.radius
        d[:, a] = 0.0
        r = np.linalg.norm(d, axis=1)
        radial = r - self.radius
        if self.shape == "tube":
            radial = np.maximum(radial, self.inner_radius - r)
        axial = np.abs(p[:, a] - 0.5 * (lower[a] + upper[a])) - 0.5 * (upper[a] - lower[a])
        return _capped(radial, axial)

    def _plates(self, p, thicknesses, axis) -> np.ndarray | None:
        """The signed distance to the plates at the faces of the domain along an axis."""
        if thicknesses is None:
            return None
        lo, hi = self.domain.lower[axis], self.domain.upper[axis]
        out = np.full(len(p), np.inf)
        if thicknesses[0] > 0.0:
            out = np.minimum(out, p[:, axis] - (lo + thicknesses[0]))
        if thicknesses[1] > 0.0:
            out = np.minimum(out, (hi - thicknesses[1]) - p[:, axis])
        return out

    def _combine(self, p, s, phi) -> np.ndarray:
        solid = phi
        if self.shell > 0.0:
            solid = np.minimum(solid, -s - self.shell)
        for plates in (
            self._plates(p, self.skins, self.skin_axis),
            self._plates(p, self.supports, self.support_axis),
        ):
            if plates is not None:
                solid = np.minimum(solid, plates)
        return np.maximum(s, solid)

    # -- the functions ---------------------------------------------------------------------------

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        return self._combine(p, self.shape_distance(p), self.infill.level_set_at(p, reach))

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of the part at the voxel centres."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        p = grid.center_points()
        try:
            phi = self.infill.level_set_at(p, np.inf)
        except NotImplementedError:
            phi = self.infill.level_set(grid=grid).data.astype(float).ravel()
        data = self._combine(p, self.shape_distance(p), phi).reshape(grid.shape)
        return VoxelImage.from_grid(
            data.astype(np.float32), grid, name="level_set", metadata=self.image_metadata()
        )

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self.level_set(grid=fine).data <= 0.0
        if ss == 1:
            data = inside.astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points) <= 0.0

    def implicit_tree(self, depth: float = 0.0):
        """The tree of the part (:mod:`morphogen.models.trees`): the shape (its surface
        ``shape``, the bore ``bore`` of a tube; nothing for the box, which is the domain),
        then the infill (the leaves ``infill/...`` of :func:`~morphogen.models.trees.tree_of`)
        in a union with the walls of the shell (``shell``, the shell of the bore of a tube
        ``shell bore``, the walls at the faces of the domain ``shell x0`` ... ``shell z1``,
        those at the ends of a cylinder or a tube, but where a skin or a support at least as
        thick holds them), the skins (``skin z0``, ``skin z1`` along ``skin_axis``) and the
        supports (``support x0``, ``support x1``): the same phase as :meth:`level_set_at`
        in the domain. None when the infill has no point-wise function."""
        from morphogen.models.trees import AXES, Tree, plane, tree_of

        infill = tree_of(self.infill, depth, "infill")
        if infill is None:
            return None
        lower = np.asarray(self.domain.lower, dtype=float)
        upper = np.asarray(self.domain.upper, dtype=float)
        a, centre = self.axis, np.asarray(self.center, dtype=float)

        def radius(points):
            d = np.asarray(points, dtype=float) - centre
            if self.shape != "sphere":
                d[:, a] = 0.0
            return np.linalg.norm(d, axis=1)

        def offset_of(value, sign):
            # ``sign * (r - value)``: the surface of a cylinder or a sphere of radius value
            return lambda points, band: sign * (radius(points) - value)

        def covered(axis: int, side: int) -> bool:
            # a skin or a support at least as thick as the shell at that face of the domain
            return any(
                thick is not None and along == axis and thick[side] >= self.shell
                for thick, along in (
                    (self.skins, self.skin_axis),
                    (self.supports, self.support_axis),
                )
            )

        def end_walls(axis: int) -> list:
            # the walls of the shell at the faces of the domain along an axis (those that a
            # skin or a support holds are left out: the same solid)
            out = []
            if not covered(axis, 0):
                out.append(
                    Tree.leaf(f"shell {AXES[axis]}0", plane(axis, lower[axis] + self.shell, 1))
                )
            if not covered(axis, 1):
                out.append(
                    Tree.leaf(f"shell {AXES[axis]}1", plane(axis, upper[axis] - self.shell, -1))
                )
            return out

        shape = None
        walls = []
        if self.shape == "box":
            if self.shell > 0.0:
                for d in range(3):
                    walls.extend(end_walls(d))
        elif self.shape == "mesh":
            shape = Tree.leaf("shape", lambda points, band: self.shape_distance(points))
            if self.shell > 0.0:
                walls.append(Tree.leaf(
                    "shell", lambda points, band: -self.shape_distance(points) - self.shell
                ))  # fmt: skip
        else:
            shape = Tree.leaf("shape", offset_of(self.radius, 1.0))
            if self.shape == "tube":
                bore = Tree.leaf("bore", offset_of(self.inner_radius, -1.0))
                shape = Tree.combine("max", [shape, bore])
            if self.shell > 0.0:
                walls.append(Tree.leaf("shell", offset_of(self.radius - self.shell, -1.0)))
                if self.shape == "tube":
                    walls.append(
                        Tree.leaf("shell bore", offset_of(self.inner_radius + self.shell, 1.0))
                    )
                if self.shape != "sphere":  # the walls at the ends, on the faces of the domain
                    walls.extend(end_walls(a))
        for kind, thicknesses, axis in (
            ("skin", self.skins, self.skin_axis),
            ("support", self.supports, self.support_axis),
        ):
            if thicknesses is None:
                continue
            if thicknesses[0] > 0.0:
                walls.append(
                    Tree.leaf(f"{kind} {AXES[axis]}0", plane(axis, lower[axis] + thicknesses[0], 1))
                )
            if thicknesses[1] > 0.0:
                walls.append(
                    Tree.leaf(
                        f"{kind} {AXES[axis]}1", plane(axis, upper[axis] - thicknesses[1], -1)
                    )
                )
        solid = Tree.combine("min", [infill, *walls])
        return solid if shape is None else Tree.combine("max", [shape, solid])

    @property
    def lipschitz(self) -> float:
        """The slopes of the distances (1) and of the function of the infill."""
        return max(1.0, float(getattr(self.infill, "lipschitz", 1.0) or 1.0))

    def shape_volume(self) -> float:
        """The volume of the shape within the domain: exact for the box, the cylinder,
        the tube and the sphere inside the domain; counted on the grid of a surface."""
        lengths = self.domain.lengths
        if self.shape == "box":
            return self.domain.volume
        if self.shape == "mesh":
            grid, values = self._mesh_grid()
            inside = self.domain.contains(grid.center_points()) & (values.ravel() <= 0.0)
            return float(inside.sum() * np.prod(grid.spacing))
        if self.shape == "sphere":
            return 4.0 / 3.0 * math.pi * self.radius**3
        area = math.pi * (self.radius**2 - (self.inner_radius**2 if self.shape == "tube" else 0))
        return area * float(lengths[self.axis])

    # -- description ---------------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"shape": self.shape}
        out.update({f"infill_{k}": v for k, v in self.infill.summary().items()})
        return out

    def _geometry(self) -> dict:
        out = {
            "infill": self.infill.to_dict(),
            "shape": self.shape,
            "axis": self.axis,
            "radius": self.radius,
            "inner_radius": self.inner_radius,
            "center": np.asarray(self.center).tolist(),
            "resolution": self.resolution,
            "shell": self.shell,
            "skins": None if self.skins is None else list(self.skins),
            "skin_axis": self.skin_axis,
            "supports": None if self.supports is None else list(self.supports),
            "support_axis": self.support_axis,
        }
        if self.surface is not None:
            out["surface"] = {
                "vertices": np.asarray(self.surface.vertices).tolist(),
                "faces": np.asarray(self.surface.faces).tolist(),
            }
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        surface = geometry.get("surface")
        if surface is not None:
            from morphogen.mesh.surface import SurfaceMesh

            surface = SurfaceMesh(
                np.asarray(surface["vertices"], dtype=float),
                np.asarray(surface["faces"], dtype=np.int64),
            )
        return cls(
            domain,
            Microstructure.from_dict(geometry["infill"]),
            geometry["shape"],
            axis=geometry["axis"],
            radius=geometry["radius"],
            inner_radius=geometry["inner_radius"],
            center=geometry["center"],
            surface=surface,
            resolution=geometry["resolution"],
            shell=geometry["shell"],
            skins=geometry["skins"],
            skin_axis=geometry["skin_axis"],
            supports=geometry["supports"],
            support_axis=geometry["support_axis"],
            **kwargs,
        )


@register
@dataclass(frozen=True)
class Part(Model):
    """A part ready to print: an infill model in a shape (a box, a cylinder, a tube, a
    sphere or a closed surface from a file), with a shell along its boundary, the skins of
    a sandwich and the supports of a beam (see the module)."""

    name = "part"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    supports_periodic: ClassVar[bool] = False
    path_parameters: ClassVar[tuple[str, ...]] = ("mesh",)

    infill: Model | None = param(
        None, doc="The model filling the shape (a mapping with a 'type' key)", kind="model"
    )
    shape: str = param("box", doc="box, cylinder, tube, sphere or mesh", kind="str")
    axis: int = param(2, doc="Axis of the cylinder or the tube: 0, 1 or 2", kind="int")
    radius: float | None = param(
        None,
        doc="Radius of the cylinder, tube or sphere (default: inscribed in the domain)",
        unit="length",
    )
    inner_radius: float | None = param(
        None, doc="Inner radius of the tube (default: half the radius)", unit="length"
    )
    center: tuple[float, ...] | None = param(
        None,
        doc="Centre of the cylinder, tube or sphere (default: the centre of the domain)",
        kind="floats",
        unit="length",
    )
    mesh: str | None = param(
        None, doc="The closed surface of the part (STL, or OBJ, PLY... by meshio)", kind="str"
    )
    fit: bool = param(
        False,
        doc="Scale and centre the surface into the domain (its largest extent 96 % of the "
        "domain's along that axis)",
        kind="bool",
    )
    resolution: int = param(
        MESH_RESOLUTION,
        doc="Nodes along the longest edge of the grid of the distance to the surface",
        kind="int",
    )
    shell: float = param(
        0.0, doc="Thickness of the solid wall along the boundary of the shape", unit="length"
    )
    skins: tuple[float, ...] | None = param(
        None,
        doc="Thicknesses of the solid plates at the lower and upper faces of the domain along "
        "skin_axis (the face sheets of a sandwich)",
        kind="floats",
        unit="length",
    )
    skin_axis: int = param(2, doc="Axis across the skins: 0, 1 or 2", kind="int")
    supports: tuple[float, ...] | None = param(
        None,
        doc="Thicknesses of the solid blocks at the lower and upper faces of the domain along "
        "support_axis (the supports of a beam)",
        kind="floats",
        unit="length",
    )
    support_axis: int = param(0, doc="Axis of the supports: 0, 1 or 2", kind="int")

    def _validate(self) -> None:
        if self.infill is None:
            raise ValueError("infill: the model filling the part")
        if not self.infill.has_level_set:
            raise ValueError(
                f"infill: {self.infill.name} has no level set of its phase 1 (several "
                "phases); fill the part with a two-phase model"
            )
        if self.shape not in SHAPES:
            raise ValueError(f"shape: one of {', '.join(SHAPES)}")
        for name in ("axis", "skin_axis", "support_axis"):
            if getattr(self, name) not in (0, 1, 2):
                raise ValueError(f"{name}: 0, 1 or 2")
        if self.radius is not None:
            check_positive(self.radius, "radius")
        if self.inner_radius is not None:
            check_positive(self.inner_radius, "inner_radius")
            if self.radius is not None and self.inner_radius >= self.radius:
                raise ValueError("inner_radius: smaller than the radius")
        if self.center is not None and len(self.center) != 3:
            raise ValueError("center: three coordinates")
        if self.shape == "mesh" and not self.mesh:
            raise ValueError("mesh: the file of the surface of the part")
        if self.resolution < 8:
            raise ValueError("resolution: at least 8 nodes")
        check_positive(self.shell, "shell", allow_zero=True)
        for name in ("skins", "supports"):
            value = getattr(self, name)
            if value is not None:
                if len(value) != 2:
                    raise ValueError(f"{name}: the thicknesses at the lower and upper faces")
                for t in value:
                    check_positive(t, name, allow_zero=True)

    def _dimensions(self, domain: Domain) -> tuple[float, float]:
        """The radius and inner radius of the shape in a domain (their defaults)."""
        if self.radius is not None:
            radius = float(self.radius)
        elif self.shape == "sphere":
            radius = 0.5 * float(domain.lengths.min())
        else:
            radius = 0.5 * float(np.delete(domain.lengths, self.axis).min())
        inner = 0.5 * radius if self.inner_radius is None else float(self.inner_radius)
        if self.shape == "tube" and inner >= radius:
            raise ValueError("inner_radius: smaller than the radius")
        return radius, inner

    def surface(self, domain: Domain | None = None):
        """The surface of the part read from its file (fitted into the domain): a
        :class:`~morphogen.mesh.surface.SurfaceMesh`, or None for the other shapes."""
        if self.shape != "mesh":
            return None
        from morphogen.mesh.distance import fitted, read_surface

        surface = read_surface(self.mesh)
        if self.fit:
            if domain is None:
                raise ValueError("fit: the surface is fitted into a domain")
            surface = fitted(surface, domain.lower, domain.upper)
        return surface

    def generate(self, domain: Domain, seed: SeedLike = None) -> PartStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        child = seed_from_description(seed_info).spawn(1)[0] if seed_info else rng.spawn(1)[0]
        infill = self.infill.generate(domain, child)
        radius, inner = self._dimensions(domain)
        return PartStructure(
            domain,
            infill,
            self.shape,
            axis=self.axis,
            radius=radius,
            inner_radius=inner,
            center=None if self.center is None else self.center,
            surface=self.surface(domain),
            resolution=self.resolution,
            shell=self.shell,
            skins=self.skins,
            skin_axis=self.skin_axis,
            supports=self.supports,
            support_axis=self.support_axis,
            model=self,
            seed=seed_info,
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """None in closed form (the infill cut by the shape, with walls)."""
        return {}
