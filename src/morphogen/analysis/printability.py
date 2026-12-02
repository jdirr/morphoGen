"""Printability of a part by additive manufacturing (powder-bed and vat processes): the
checks that a slicer or a process engineer makes before printing, on the voxels and the
surface of a realization or of an image.

* **Walls and holes.** The local thickness of the solid (the diameter of the largest ball
  inside it that covers each point; Hildebrand & Rüegsegger 1997) against the thinnest
  wall the process builds (``min_wall``), and that of the void against the narrowest
  channel through which powder or resin drains (``min_hole``): the fractions of the solid
  and of the void below them, the thinnest walls and holes (the first percentile of the
  thickness over their volume, which the slivers left by the faces of the box do not
  set) and the median ones. A voxel image resolves a thickness of three voxels at least:
  thinner walls are flagged as under-resolved.
* **Overhangs.** A face of the surface whose outward normal points down, at an angle from
  the horizontal smaller than the self-supporting angle (``overhang_angle``, 45 degrees by
  default: ``-n . b > cos(angle)``, ``b`` the build direction), needs supports; the faces
  that lie on the build plate (the lower face of the box) do not. The area of the
  overhangs, and its share of the area of the surface off the plate, for the six
  directions of the axes: the best of them to build along.
* **Islands.** The components of the solid (connected by their faces) that do not reach
  the build plate grow on nothing.
* **Trapped powder.** The components of the void (connected by their faces) that do not
  reach a face of the box are closed cavities from which powder or resin cannot drain.

The part is printable when it has no island, no trapped void and its thin walls are less
than ``tolerance`` of its solid (0.01); it needs supports when its overhangs exceed
``tolerance`` of its surface.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage

from morphogen.analysis.morphology import local_thickness
from morphogen.image import VoxelImage
from morphogen.mesh.surface import SurfaceMesh, surface_mesh

#: The six build directions: the axis and its sense.
DIRECTIONS = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1),
              "-z": (2, -1)}  # fmt: skip
#: Voxels across the thinnest wall that a voxel image resolves.
RESOLVED = 3


@dataclass
class Printability:
    """The checks of a part (see the module); lengths in the units of the image."""

    build: str
    voxel_size: float
    min_wall: float | None
    min_hole: float | None
    overhang_angle: float
    solid_fraction: float
    wall_min: float
    wall_median: float
    thin_fraction: float | None
    hole_min: float | None
    hole_median: float | None
    narrow_fraction: float | None
    surface_area: float
    overhang_area: float
    overhang_fraction: float
    orientations: dict[str, float]
    best_build: str
    components: int
    islands: int
    island_fraction: float
    trapped_voids: int
    trapped_fraction: float
    under_resolved: bool
    printable: bool
    needs_supports: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        """The verdict and its reasons, in a few lines."""
        verdict = "printable" if self.printable else "not printable as it is"
        lines = [f"{verdict}, built along {self.build}"
                 + (" (with supports)" if self.needs_supports else "")]  # fmt: skip
        lines += [f"  {w}" for w in self.warnings]
        lines.append(f"  best direction: {self.best_build} "
                     f"(overhangs {100 * self.orientations[self.best_build]:.1f} %)")  # fmt: skip
        return "\n".join(lines)


def _overhangs(surface: SurfaceMesh, axis: int, sense: int, plate: float, angle: float, tol):
    """The area of the overhanging faces and the area off the plate, for a direction."""
    v = surface.vertices[surface.faces]
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(2.0 * area, 1e-300)[:, None]
    on_plate = np.all(np.abs(v[:, :, axis] - plate) <= tol, axis=1)
    down = -sense * normal[:, axis]
    overhang = (down > math.cos(math.radians(angle))) & ~on_plate
    off = float(area[~on_plate].sum())
    return float(area[overhang].sum()), off


def _smooth_distance(solid: np.ndarray, image: VoxelImage) -> VoxelImage:
    """The signed distance to the boundary of the solid voxels (negative inside, the
    boundary half a voxel from the centres), smoothed over a voxel: a surface without the
    terraces of a voxel image, whose normals are those of the shape (the overhangs of a
    terraced surface are half of the true ones)."""
    h = np.asarray(image.spacing, dtype=float)
    half = 0.5 * float(h.min())
    inner = ndimage.distance_transform_edt(solid, sampling=h) - half
    outer = ndimage.distance_transform_edt(~solid, sampling=h) - half
    d = ndimage.gaussian_filter(np.where(solid, -inner, outer), 1.0, mode="nearest")
    return VoxelImage.from_grid(d.astype(np.float32), image.grid(), name="level_set")


def _touching(labels: np.ndarray, n: int, faces) -> np.ndarray:
    """Whether each label (1 to n) reaches one of the faces of the array given as
    ``(axis, index)``."""
    hit = np.zeros(n + 1, dtype=bool)
    for axis, index in faces:
        hit[np.unique(np.take(labels, index, axis=axis))] = True
    hit[0] = False
    return hit


def printability(
    source,
    *,
    shape=None,
    voxel_size=None,
    build: str = "+z",
    min_wall: float | None = None,
    min_hole: float | None = None,
    overhang_angle: float = 45.0,
    tolerance: float = 0.01,
) -> Printability:
    """The checks of the printability of a realization (phase 1 the solid; voxelized at
    ``shape`` or ``voxel_size``, its surface from its implicit function) or of a voxel
    image (phase 1 the solid), built along ``build`` (``+z``: from the lower face of the
    box up; ``-x`` ...) — see the module."""
    if build not in DIRECTIONS:
        raise ValueError(f"build: one of {', '.join(DIRECTIONS)}")
    if not 0.0 < overhang_angle < 90.0:
        raise ValueError("overhang_angle: between 0 and 90 degrees")
    if isinstance(source, VoxelImage):
        image = source
        solid = image.data == 1 if image.data.dtype.kind in "iub" else image.data >= 0.5
        surface = surface_mesh(_smooth_distance(solid, image), closed=True)
    else:
        if shape is None and voxel_size is None:
            shape = 128
        image = source.voxelize(shape=shape, voxel_size=voxel_size)
        solid = image.data == 1
        try:
            field_ = source.level_set(grid=image.grid())
        except NotImplementedError:
            field_ = _smooth_distance(solid, image)
        surface = surface_mesh(field_, closed=True)
    h = np.asarray(image.spacing, dtype=float)
    hmin = float(h.min())
    warnings = []
    fraction = float(solid.mean())

    # walls and holes
    walls = local_thickness(VoxelImage.from_grid(solid.astype(np.uint8), image.grid()), 1,
                            periodic=False)[solid]  # fmt: skip
    wall_min = float(np.percentile(walls, 1.0)) if walls.size else 0.0
    wall_median = float(np.median(walls)) if walls.size else 0.0
    thin = None if min_wall is None else float(np.mean(walls < min_wall)) if walls.size else 0.0
    under = wall_min < RESOLVED * hmin
    if under:
        warnings.append(f"walls of {wall_min:.4g} resolved by fewer than {RESOLVED} voxels of "
                        f"{hmin:.4g}: refine the voxels")  # fmt: skip
    if thin:
        warnings.append(f"{100 * thin:.1f} % of the solid thinner than the walls of "
                        f"{min_wall:g} the process builds")  # fmt: skip
    hole_min = hole_median = narrow = None
    if (~solid).any():
        voids = local_thickness(VoxelImage.from_grid((~solid).astype(np.uint8), image.grid()),
                                1, periodic=False)[~solid]  # fmt: skip
        hole_min, hole_median = float(np.percentile(voids, 1.0)), float(np.median(voids))
        if min_hole is not None:
            narrow = float(np.mean(voids < min_hole))
            if narrow:
                warnings.append(f"{100 * narrow:.1f} % of the void narrower than the holes of "
                                f"{min_hole:g} that drain")  # fmt: skip

    # overhangs, for the six directions
    lower = np.asarray(image.origin, dtype=float)
    upper = lower + h * np.array(image.shape)
    tol = 1e-6 * float(np.max(upper - lower))
    orientations, area_off = {}, {}
    for name, (axis, sense) in DIRECTIONS.items():
        plate = lower[axis] if sense > 0 else upper[axis]
        over, off = _overhangs(surface, axis, sense, plate, overhang_angle, tol)
        orientations[name] = over / off if off > 0 else 0.0
        area_off[name] = (over, off)
    overhang_area, off = area_off[build]
    overhang_fraction = orientations[build]
    best = min(orientations, key=orientations.get)
    if overhang_fraction > tolerance:
        tilt = 90 - overhang_angle
        warnings.append(f"{100 * overhang_fraction:.1f} % of the surface overhangs by more "
                        f"than {tilt:g} degrees from the vertical: supports")  # fmt: skip

    # islands and trapped voids
    axis, sense = DIRECTIONS[build]
    structure = ndimage.generate_binary_structure(3, 1)
    labels, n = ndimage.label(solid, structure=structure)
    plate_index = 0 if sense > 0 else solid.shape[axis] - 1
    grounded = _touching(labels, n, [(axis, plate_index)])
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    islands = int(n - grounded[1:].sum())
    island_fraction = float(sizes[1:][~grounded[1:]].sum() / max(sizes[1:].sum(), 1))
    if islands:
        warnings.append(f"{islands} island(s) of the solid not reaching the build plate "
                        f"({100 * island_fraction:.2g} % of the solid)")  # fmt: skip
    voids, m = ndimage.label(~solid, structure=structure)
    faces = [(a, i) for a in range(3) for i in (0, solid.shape[a] - 1)]
    open_ = _touching(voids, m, faces)
    void_sizes = np.bincount(voids.ravel(), minlength=m + 1)
    trapped = int(m - open_[1:].sum())
    trapped_fraction = float(void_sizes[1:][~open_[1:]].sum() / max(void_sizes[1:].sum(), 1))
    if trapped:
        warnings.append(f"{trapped} closed cavit{'y' if trapped == 1 else 'ies'} trapping powder "
                        f"or resin ({100 * trapped_fraction:.2g} % of the void)")  # fmt: skip
    printable = islands == 0 and trapped == 0 and (thin or 0.0) <= tolerance
    return Printability(
        build=build,
        voxel_size=hmin,
        min_wall=min_wall,
        min_hole=min_hole,
        overhang_angle=float(overhang_angle),
        solid_fraction=fraction,
        wall_min=wall_min,
        wall_median=wall_median,
        thin_fraction=thin,
        hole_min=hole_min,
        hole_median=hole_median,
        narrow_fraction=narrow,
        surface_area=float(surface.area()),
        overhang_area=overhang_area,
        overhang_fraction=overhang_fraction,
        orientations=orientations,
        best_build=best,
        components=int(n),
        islands=islands,
        island_fraction=island_fraction,
        trapped_voids=trapped,
        trapped_fraction=trapped_fraction,
        under_resolved=bool(under),
        printable=bool(printable),
        needs_supports=bool(overhang_fraction > tolerance),
        warnings=warnings,
    )
