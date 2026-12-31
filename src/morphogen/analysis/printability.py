"""Printability of a part by additive manufacturing: the checks that a slicer or a process
engineer makes before printing, on the voxels and the surface of a realization or of an
image, as measures against thresholds that one gives or as the verdict of a process
(:mod:`morphogen.printing.processes`: its limits, each with its references); and the part
made printable.

**Measures** (:func:`printability` without a process, or with ``measures=True``):

* *Walls and holes.* The local thickness of the solid (the diameter of the largest ball
  inside it that covers each point; Hildebrand & Rüegsegger 1997) against the thinnest
  wall the process builds (``min_wall``), and that of the void against the narrowest
  channel through which powder or resin drains (``min_hole``): the fractions of the solid
  and of the void below them, the thinnest walls and holes (the first percentile of the
  thickness over their volume, which the slivers left by the faces of the box do not
  set) and the median ones. A voxel image resolves a thickness of three voxels at least:
  thinner walls are flagged as under-resolved.
* *Overhangs.* A face of the surface whose outward normal points down, at an angle from
  the horizontal smaller than the self-supporting angle (``overhang_angle``, 45 degrees by
  default: ``-n . b > cos(angle)``, ``b`` the build direction), needs supports; the faces
  that lie on the build plate (the lower face of the box) do not. The area of the
  overhangs, and its share of the area of the surface off the plate, for the six
  directions of the axes: the best of them to build along.
* *Islands.* The components of the solid (connected by their faces) that do not reach
  the build plate grow on nothing.
* *Trapped powder.* The components of the void (connected by their faces) that do not
  reach a face of the box are closed cavities from which powder or resin cannot drain.

Without a process, the part is printable when it has no island, no trapped void and its
thin walls are less than ``tolerance`` of its solid (0.01); it needs supports when its
overhangs exceed ``tolerance`` of its surface.

**Checks of a process** (:func:`printability` with ``process``): the findings
(:class:`Finding`) of the checks :data:`CHECKS` against the limits of the process, and a
map of the voxels at fault (:data:`LABELS`). The solid is the phase 1 by default (the
struts, plates or walls of the architected materials; ``solid`` names others), the rest
the voids that the process fills with powder or resin until the part is cleaned. The part
is the box of the domain (a periodic cell is printed as one cell; a sample of several
cells is a non-periodic domain of their size), built along ``build`` from the opposite
face, on the build plate.

``size``
    the part against the build volume of the process;
``resolution``
    the voxels against the smallest limit of the process (information);
``walls``
    the solid thinner than ``min_wall``: the voxels that the opening of the solid by a
    ball of diameter ``min_wall`` removes (Matheron 1975, Serra 1982), which no ball of
    that diameter inside the solid covers (their local thickness is below it), but for
    the convex edges and corners of the solid, which balls do not reach;
``pores``
    the voids narrower than ``gap`` (``min_hole`` for a process that gives no gap), the
    same way: the slots, and the corners where struts meet, in which two surfaces so close
    fuse (the powder sinters, the resin cures);
``trapped``
    the voids enclosed in the solid, which no path joins to the faces of the part: closed
    cavities, which keep the powder or the resin of the process (escape holes of at least
    ``drain`` let it out);
``drainage``
    the voids that a ball of diameter ``gap`` cannot reach from the outside through the
    voids (the voids opened by that ball, kept where they join the faces: the drainage of
    pore morphology, Hilpert and Miller 2001): the voids cut off by channels that the
    process fuses, where the powder or the resin stays (an error); and, a warning, those
    that a ball of diameter ``min_hole`` cannot reach: behind channels narrower than the
    narrowest hole of the process, slow to clear;
``islands``
    the solid that no path through the solid joins to the build plate: loose pieces,
    which float in the powder or fall in the resin;
``overhangs``
    the solid that the layers below do not support: each layer of voxels is supported
    where it lies within ``layer / tan(overhang)`` of the supported solid of the layer
    below (the self-supporting angle measured from the plate), from the plate up
    (Langelaar 2016, 2017; the first layer lies on the plate). The angle is that of the
    struts (``strut_overhang``) for strut lattices, of surfaces otherwise. A process that
    needs no supports (a powder bed that carries the part) or that supports every overhang
    (material jetting) skips the check; with a ``bridge`` span, the unsupported regions of
    a layer that stretch at most that far and rest on supported solid at two places at
    least (its two ends, or all around) are bridges, built without support (extrusion);
``struts``
    the struts of strut lattices (spherocylinders, :class:`~morphogen.models.union.
    PrimitiveUnion`), exactly: their diameters against ``min_strut``, their inclination
    on the plate against the self-supporting angle of struts (the struts more horizontal
    than it, unless they are horizontal, within a layer, and no longer than a bridge),
    their slenderness.

With a process, the part is printable when no check fails with an error (a share of the
solid or of the voids at fault above :data:`ERROR_SHARE`; below it, a warning); it needs
supports when the process supports its overhangs and some solid is not self-supporting.
A check that fails cites what the peer-reviewed literature reports on its limits for the
process (:mod:`morphogen.printing.literature`, the criteria of :data:`CHECK_CRITERIA`): the
values built, failed and recommended, with their materials and sources.
The thresholds of the process are in its units, the lengths of a realization and of its
images in the unit of its domain (``Domain.unit``, ``unit=`` otherwise, millimetres by
default, as STL and 3MF files are read); the voxels are fine enough to see its smallest
limit (a sixth of it by default, with at most ``max_voxels`` voxels; coarser voxels are
noted in the report). The measures, slow on such fine voxels, are then left out unless
``measures=True``.

:func:`build_directions` ranks the six axes as build directions of a part for a process
(the body diagonals of a bcc cell rise at 35.3° along every axis; an octet cell has struts
in the plane normal to every axis, flat whatever the axis, unless the lattice is turned).

:func:`make_printable` removes faults from the voxels of a part, in the order of
:data:`FIXES`:

``walls``
    the solid thinner than ``min_wall`` is thickened to it: the balls of diameter
    ``min_wall`` centred on the medial axis of the thin parts (the ridges of their
    distance to the voids) are added to the solid;
``pores``
    the voids narrower than ``gap`` (``min_hole`` for a process that gives no gap) are
    filled: the closing of the solid by a ball of that diameter, what the process closes
    anyway;
``trapped``
    the closed cavities are filled (the part is solid there, as it is printed and cannot
    be emptied);
``unsupported``
    the solid that the layers below do not support is removed: the part as it is built
    without supports (:func:`self_supported`);
``islands``
    the pieces of solid joined to neither the build plate nor the part are removed.

The image it returns has the phase 1 for the solid and 0 for the voids, and says in its
metadata the volume each fix added (removed, negative).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
from scipy import ndimage

from morphogen.analysis.morphology import local_thickness
from morphogen.image import VoxelImage, _part_unit
from morphogen.mesh.surface import SurfaceMesh, surface_mesh

#: The six build directions: the axis and its sense (``x``, ``y`` and ``z`` are read as
#: ``+x``, ``+y`` and ``+z``).
DIRECTIONS = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1),
              "-z": (2, -1)}  # fmt: skip
#: Voxels across the thinnest wall that a voxel image resolves.
RESOLVED = 3
#: The checks of a process, in their order in the reports.
CHECKS = ("size", "resolution", "walls", "pores", "trapped", "drainage", "islands",
          "overhangs", "struts")  # fmt: skip
#: The labels of the map of the faults (:attr:`Printability.map`).
LABELS = {
    0: "void",
    1: "solid",
    2: "thin wall",
    3: "unsupported",
    4: "island",
    5: "narrow pore",
    6: "trapped void",
    7: "undrained void",
}
#: The fixes of :func:`make_printable`, in the order they are applied.
FIXES = ("walls", "pores", "trapped", "unsupported", "islands")
#: The criteria of the literature (:mod:`morphogen.printing.literature`) that a check that
#: fails cites.
CHECK_CRITERIA = {
    "walls": ("min_wall",),
    "pores": ("gap", "min_hole"),
    "trapped": ("drain",),
    "drainage": ("gap", "min_hole", "drain"),
    "overhangs": ("overhang", "cantilever", "hole_overhang"),
    "struts": ("min_strut", "strut_overhang", "slenderness"),
}
#: The results of the literature that a check that fails cites, at most.
CITED = 3
#: The voxels of a realization per smallest limit of a process (by default).
VOXELS_PER_LIMIT = 6
#: The share of the solid (or of the voids) at fault above which a check of a process
#: fails with an error; below it, a warning.
ERROR_SHARE = 1e-3


def build_direction(build: str) -> str:
    """A build direction as a key of :data:`DIRECTIONS` (``z`` read as ``+z``)."""
    key = str(build).strip().lower()
    if key in ("x", "y", "z"):
        key = "+" + key
    if key not in DIRECTIONS:
        raise ValueError(f"build: one of {', '.join(DIRECTIONS)}")
    return key


@dataclass
class Finding:
    """One check of a process: its name, whether the part passes it, its ``severity``
    (``error``: the process cannot build the part as it is; ``warning``: it builds it
    with defects or extra work; ``info``), the measured ``value`` and the ``limit`` of the
    process (lengths in the unit of the report, angles in degrees, shares as fractions),
    and what it means; when it fails, what the literature reports on its limits for the
    process (``literature``, a line per result)."""

    check: str
    passed: bool
    severity: str
    message: str
    value: float | None = None
    limit: float | None = None
    details: dict = field(default_factory=dict)
    literature: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        out = {"check": self.check, "passed": self.passed, "severity": self.severity,
               "message": self.message}  # fmt: skip
        if self.value is not None:
            out["value"] = self.value
        if self.limit is not None:
            out["limit"] = self.limit
        if self.details:
            out["details"] = self.details
        if self.literature:
            out["literature"] = list(self.literature)
        return out


@dataclass
class Printability:
    """The printability of a part (see the module): its measures (None where they were not
    taken), and with a process, the findings of its checks and the map of the voxels at
    fault; lengths in the units of the image."""

    build: str
    voxel_size: float
    min_wall: float | None
    min_hole: float | None
    overhang_angle: float
    solid_fraction: float
    wall_min: float | None
    wall_median: float | None
    thin_fraction: float | None
    hole_min: float | None
    hole_median: float | None
    narrow_fraction: float | None
    surface_area: float | None
    overhang_area: float | None
    overhang_fraction: float | None
    orientations: dict[str, float]
    best_build: str | None
    components: int
    islands: int
    island_fraction: float
    trapped_voids: int
    trapped_fraction: float
    under_resolved: bool | None
    printable: bool
    needs_supports: bool
    warnings: list[str] = field(default_factory=list)
    process: object | None = None
    unit: str | None = None
    findings: list[Finding] = field(default_factory=list)
    map: VoxelImage | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        """The measures and verdicts (the process and its findings when there is one;
        never the map)."""
        out = {f.name: getattr(self, f.name) for f in fields(self)
               if f.name not in ("process", "findings", "map")}  # fmt: skip
        out["orientations"] = dict(self.orientations)
        out["warnings"] = list(self.warnings)
        if self.process is not None:
            out["process"] = self.process.to_dict(self.unit or "m")
            out["findings"] = [f.to_dict() for f in self.findings]
        return out

    def finding(self, check: str) -> Finding | None:
        """The finding of a check of the process (None if it did not run)."""
        for f in self.findings:
            if f.check == check:
                return f
        return None

    def record(self) -> dict:
        """One flat record: the process, whether the part is printable, and the value of
        each check (``<check>`` and ``<check>_passed``)."""
        out: dict = {"process": getattr(self.process, "name", None),
                     "printable": self.printable, "unit": self.unit,
                     "voxel_size": self.voxel_size}  # fmt: skip
        for f in self.findings:
            out[f"{f.check}_passed"] = f.passed
            if f.value is not None:
                out[f.check] = f.value
        return out

    def summary(self) -> str:
        """The verdict and its reasons, in a few lines."""
        by = f" by {self.process.title}" if self.process is not None else ""
        verdict = ("printable" if self.printable else "not printable as it is") + by
        lines = [f"{verdict}, built along {self.build}"
                 + (" (with supports)" if self.needs_supports else "")]  # fmt: skip
        lines += [f"  {w}" for w in self.warnings]
        lines += [f"  {f.check}: {f.message}" for f in self.findings if not f.passed]
        if self.best_build is not None:
            share = 100 * self.orientations[self.best_build]
            lines.append(f"  best direction: {self.best_build} (overhangs {share:.1f} %)")
        return "\n".join(lines)

    def report(self) -> str:
        """The report as text: the verdict of the process and each of its checks, or the
        summary of the measures without a process."""
        if self.process is None:
            return self.summary()
        p = self.process
        verdict = "printable" if self.printable else "NOT printable"
        voxels = f"  voxels {self.voxel_size:.4g} {self.unit}, built along {self.build}"
        lines = [f"Printability by {p.title} ({p.category}): {verdict}", voxels]
        for f in self.findings:
            mark = "ok " if f.passed else ("ERR" if f.severity == "error" else "warn")
            lines.append(f"  [{mark:4}] {f.check:10} {f.message}")
            lines += [f"{'':20}literature: {line}" for line in f.literature]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.report()

    def write(self, path) -> Path:
        """The report as JSON (``.json``) or as text (any other suffix)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".json":
            path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        else:
            path.write_text(self.report() + "\n", encoding="utf-8")
        return path


# -- the voxels and the surface of the part ---------------------------------------------------


def _voxels(source, solid, shape, voxel_size, process, unit, max_voxels):
    """The voxel image of the part and its solid: ``source`` itself, or a realization
    voxelized at ``shape`` or ``voxel_size``, by default at 128 voxels along its longest
    edge without a process, finely enough for the smallest limit of a process (a sixth of
    it) with one, at most ``max_voxels`` voxels."""
    if isinstance(source, VoxelImage):
        image = source
    elif hasattr(source, "voxelize"):
        if shape is None and voxel_size is None:
            if process is None:
                shape = 128
            else:
                from morphogen.printing.processes import length_unit

                limits = [v for v in (process.min_wall, process.min_hole, process.min_strut,
                                      process.gap) if v]  # fmt: skip
                lengths = np.asarray(source.domain.lengths, dtype=float)
                target = (min(limits) / length_unit(unit) / VOXELS_PER_LIMIT if limits
                          else float(lengths.min()) / 64)  # fmt: skip
                voxel_size = max(target, (float(np.prod(lengths)) / max_voxels) ** (1 / 3))
        image = source.voxelize(shape=shape, voxel_size=voxel_size)
    else:
        raise TypeError("printability: a realization or a voxel image")
    data = np.asarray(image.data)
    mask = data >= 0.5 if data.dtype.kind == "f" else np.isin(data, np.atleast_1d(solid))
    return image, mask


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


def _surface(source, image: VoxelImage, mask: np.ndarray, solid) -> SurfaceMesh:
    """The closed surface of the solid: the zero level set of the implicit function of the
    realization on the grid of the image, or the smoothed distance to its voxels."""
    if not isinstance(source, VoxelImage):
        try:
            phase = int(np.atleast_1d(solid)[0])
            if np.size(solid) == 1 and phase == 1:
                field_ = source.level_set(grid=image.grid())
            elif np.size(solid) == 1:
                field_ = source.phase_level_set(phase, grid=image.grid())
            else:
                raise NotImplementedError
            return surface_mesh(field_, closed=True)
        except (NotImplementedError, AttributeError):
            pass
    return surface_mesh(_smooth_distance(mask, image), closed=True)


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


def _touching(labels: np.ndarray, n: int, faces) -> np.ndarray:
    """Whether each label (1 to n) reaches one of the faces of the array given as
    ``(axis, index)``."""
    hit = np.zeros(n + 1, dtype=bool)
    for axis, index in faces:
        hit[np.unique(np.take(labels, index, axis=axis))] = True
    hit[0] = False
    return hit


def _measures(source, image, mask, solid, build, min_wall, min_hole, angle, tolerance,
              warnings) -> dict:  # fmt: skip
    """The walls, holes and overhangs of the measures (see the module)."""
    h = np.asarray(image.spacing, dtype=float)
    hmin = float(h.min())
    walls = local_thickness(VoxelImage.from_grid(mask.astype(np.uint8), image.grid()), 1,
                            periodic=False)[mask]  # fmt: skip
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
    if (~mask).any():
        voids = local_thickness(VoxelImage.from_grid((~mask).astype(np.uint8), image.grid()),
                                1, periodic=False)[~mask]  # fmt: skip
        hole_min, hole_median = float(np.percentile(voids, 1.0)), float(np.median(voids))
        if min_hole is not None:
            narrow = float(np.mean(voids < min_hole))
            if narrow:
                warnings.append(f"{100 * narrow:.1f} % of the void narrower than the holes of "
                                f"{min_hole:g} that drain")  # fmt: skip

    # overhangs, for the six directions
    surface = _surface(source, image, mask, solid)
    lower = np.asarray(image.origin, dtype=float)
    upper = lower + h * np.array(image.shape)
    tol = 1e-6 * float(np.max(upper - lower))
    orientations, area_off = {}, {}
    for name, (axis, sense) in DIRECTIONS.items():
        plate = lower[axis] if sense > 0 else upper[axis]
        over, off = _overhangs(surface, axis, sense, plate, angle, tol)
        orientations[name] = over / off if off > 0 else 0.0
        area_off[name] = (over, off)
    overhang_area = area_off[build][0]
    overhang_fraction = orientations[build]
    if overhang_fraction > tolerance:
        warnings.append(f"{100 * overhang_fraction:.1f} % of the surface overhangs by more "
                        f"than {90 - angle:g} degrees from the vertical: supports")  # fmt: skip
    return {"wall_min": wall_min, "wall_median": wall_median, "thin_fraction": thin,
            "hole_min": hole_min, "hole_median": hole_median, "narrow_fraction": narrow,
            "surface_area": float(surface.area()), "overhang_area": overhang_area,
            "overhang_fraction": overhang_fraction, "orientations": orientations,
            "best_build": min(orientations, key=orientations.get),
            "under_resolved": bool(under)}  # fmt: skip


#: The measures of a report that are not taken.
_NO_MEASURES = {"wall_min": None, "wall_median": None, "thin_fraction": None,
                "hole_min": None, "hole_median": None, "narrow_fraction": None,
                "surface_area": None, "overhang_area": None, "overhang_fraction": None,
                "orientations": {}, "best_build": None, "under_resolved": None}  # fmt: skip


def printability(
    source,
    process=None,
    *,
    shape=None,
    voxel_size=None,
    build: str = "+z",
    min_wall: float | None = None,
    min_hole: float | None = None,
    overhang_angle: float | None = None,
    tolerance: float = 0.01,
    unit: str | None = None,
    solid=1,
    checks=CHECKS,
    measures: bool | None = None,
    max_voxels: int = 256**3,
    **limits,
) -> Printability:
    """The printability of a realization or of a voxel image (``solid``: its phase or
    phases printed, 1 by default), built along ``build`` (``+z``: from the lower face of the
    box up; ``-x``...; ``z`` is ``+z``), voxelized at ``shape`` or ``voxel_size`` (see the
    module).

    Without ``process``: its measures against ``min_wall``, ``min_hole`` and
    ``overhang_angle`` (45 degrees by default). With ``process`` (a name of
    :func:`~morphogen.printing.processes.list_processes` or a
    :class:`~morphogen.printing.processes.Process`; ``limits`` replace some of its values,
    with their units or in those of the part): the findings of its ``checks`` and the map of
    the voxels at fault, the thresholds of the measures (when ``measures=True``) taken from
    the process unless they are given."""
    build = build_direction(build)
    if limits and process is None:
        raise TypeError(f"printability: unexpected options {sorted(limits)} (the limits of a "
                        "process go with a process)")  # fmt: skip
    unknown = sorted(set(checks) - set(CHECKS))
    if unknown:
        raise ValueError(f"checks: unknown {unknown}; the checks are {list(CHECKS)}")
    unit = _part_unit(source, unit, None)
    proc = None
    if process is not None:
        from morphogen.printing.processes import resolve_process

        unit = unit or "mm"
        given = {"min_wall": min_wall, "min_hole": min_hole, "overhang": overhang_angle}
        for key, value in given.items():  # the thresholds given replace those of the process
            if value is not None:
                limits.setdefault(key, value)
        proc = resolve_process(process, unit, **limits)
        lim = proc.lengths(unit)
        min_wall, min_hole, overhang_angle = lim["min_wall"], lim["min_hole"], proc.overhang
    overhang_angle = 45.0 if overhang_angle is None else float(overhang_angle)
    if not 0.0 < overhang_angle < 90.0:
        raise ValueError("overhang_angle: between 0 and 90 degrees")
    if measures is None:
        measures = proc is None
    image, mask = _voxels(source, solid, shape, voxel_size, proc, unit, max_voxels)
    hmin = float(np.min(image.spacing))
    warnings: list[str] = []
    taken = (_measures(source, image, mask, solid, build, min_wall, min_hole, overhang_angle,
                       tolerance, warnings) if measures else dict(_NO_MEASURES))  # fmt: skip

    # islands and trapped voids
    axis, sense = DIRECTIONS[build]
    structure = ndimage.generate_binary_structure(3, 1)
    labels, n = ndimage.label(mask, structure=structure)
    plate_index = 0 if sense > 0 else mask.shape[axis] - 1
    grounded = _touching(labels, n, [(axis, plate_index)])
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    islands = int(n - grounded[1:].sum())
    island_fraction = float(sizes[1:][~grounded[1:]].sum() / max(sizes[1:].sum(), 1))
    if islands:
        warnings.append(f"{islands} island(s) of the solid not reaching the build plate "
                        f"({100 * island_fraction:.2g} % of the solid)")  # fmt: skip
    voids, m = ndimage.label(~mask, structure=structure)
    faces = [(a, i) for a in range(3) for i in (0, mask.shape[a] - 1)]
    open_ = _touching(voids, m, faces)
    void_sizes = np.bincount(voids.ravel(), minlength=m + 1)
    trapped = int(m - open_[1:].sum())
    trapped_fraction = float(void_sizes[1:][~open_[1:]].sum() / max(void_sizes[1:].sum(), 1))
    if trapped:
        warnings.append(f"{trapped} closed cavit{'y' if trapped == 1 else 'ies'} trapping powder "
                        f"or resin ({100 * trapped_fraction:.2g} % of the void)")  # fmt: skip

    findings: list[Finding] = []
    fault_map = None
    if proc is None:
        thin = taken["thin_fraction"]
        printable = islands == 0 and trapped == 0 and (thin or 0.0) <= tolerance
        over = taken["overhang_fraction"]
        needs_supports = over is not None and over > tolerance
    else:
        findings, faults = _process_checks(source, image, mask, proc, unit, build, checks)
        _cite(findings, proc, unit)
        fault_map = image.with_data(faults) if hasattr(image, "with_data") else None
        if fault_map is not None:
            fault_map.metadata["labels"] = {str(k): v for k, v in LABELS.items()}
        printable = not any(f.severity == "error" and not f.passed for f in findings)
        unsupported = next((f for f in findings if f.check == "overhangs"), None)
        needs_supports = bool(proc.supports and unsupported is not None and not unsupported.passed)
    return Printability(
        build=build,
        voxel_size=hmin,
        min_wall=min_wall,
        min_hole=min_hole,
        overhang_angle=overhang_angle,
        solid_fraction=float(mask.mean()),
        components=int(n),
        islands=islands,
        island_fraction=island_fraction,
        trapped_voids=trapped,
        trapped_fraction=trapped_fraction,
        printable=bool(printable),
        needs_supports=bool(needs_supports),
        warnings=warnings,
        process=proc,
        unit=unit,
        findings=findings,
        map=fault_map,
        **taken,
    )


def _cite(findings: list[Finding], proc, unit: str) -> None:
    """The results of the literature on the limits of each check that fails, for the
    process (none for a process of one's own): those read with a high confidence first."""
    from morphogen.printing.literature import evidence

    for f in findings:
        if f.passed or f.check not in CHECK_CRITERIA:
            continue
        criteria = CHECK_CRITERIA[f.check]
        if f.check == "struts":  # those of the faults found
            faults = (("min_strut", "thin"), ("strut_overhang", "flat"), ("slenderness", "slender"))
            criteria = tuple(c for c, key in faults if f.details.get(key)) or criteria
        found = [e for e in evidence(proc, criteria) if e.kind != "law"]
        found.sort(key=lambda e: e.confidence != "high")
        f.literature = [e.describe(unit) for e in found[:CITED]]


# -- morphology of the voxels ---------------------------------------------------------------


def _depth(mask: np.ndarray, spacing, outside: bool, pad: int = 1) -> np.ndarray:
    """The distance from the centre of each voxel of ``mask``, padded by ``pad`` voxels of
    ``outside`` (whether the outside of the box belongs to the mask), to the boundary of
    the mask: the distance to the nearest voxel outside it less half a voxel."""
    spacing = np.asarray(spacing, dtype=float)
    padded = np.pad(mask, pad, constant_values=outside)
    if padded.all():
        return np.full(padded.shape, np.inf)
    return ndimage.distance_transform_edt(padded, sampling=spacing) - 0.5 * float(spacing.min())


def _within(mask: np.ndarray, distance: float, spacing) -> np.ndarray:
    """The voxels at most ``distance`` from the voxels of ``mask``."""
    if not mask.any():
        return np.zeros_like(mask)
    return ndimage.distance_transform_edt(~mask, sampling=spacing) <= distance * (1 + 1e-9)


def _near_the_outside(shape, spacing, distance: float) -> bool:
    """Whether every voxel of a box in voids is at most ``distance`` from the balls around it:
    those of any radius cover the first or the second layer of voxels beyond each face."""
    layers = (np.asarray(shape) + 1) // 2 + 1
    return bool(np.min(layers * np.asarray(spacing, dtype=float)) <= distance)


def _ball_opening(mask: np.ndarray, radius: float, spacing, outside: bool = False,
                  tolerance: float | None = None) -> np.ndarray:  # fmt: skip
    """The union of the balls of ``radius`` inside ``mask`` (``outside``: whether the
    outside of the box belongs to the mask, then enough of it to hold the balls): the
    voxels at most ``radius`` from the centre of a voxel at least ``radius`` from the
    boundary of the mask, with the voxels of the mask within ``tolerance`` of them
    (``(√3 - 1) radius`` and the diagonal of a voxel by default): the convex edges and
    corners of the mask, which balls do not reach (a right angle within ``(√2 - 1)
    radius``, the corner of a cube within ``(√3 - 1) radius``, and up to 1.4 voxels more on
    a grid of voxels), are not thin parts, nor the ends of narrow parts within the
    tolerance of wide ones. A wall of the voxels is thinner than ``2 radius`` within a
    voxel: the voxels should be a few times finer."""
    spacing = np.asarray(spacing, dtype=float)
    if radius <= 0:
        return mask.copy()
    if tolerance is None:
        tolerance = (math.sqrt(3.0) - 1.0) * radius + float(np.linalg.norm(spacing))
    if outside and _near_the_outside(mask.shape, spacing, tolerance):
        return mask.copy()  # without a margin of the radius, many times the box in fine voxels
    pad = math.ceil(radius / float(spacing.min())) + 1 if outside else 1
    centres = _depth(mask, spacing, outside, pad) >= radius
    covered = _within(centres, radius, spacing)
    covered = _within(covered, tolerance, spacing)
    crop = tuple(slice(pad, -pad) for _ in range(3))
    return mask & covered[crop]


def _undrained(void: np.ndarray, closed: np.ndarray, size: float, spacing) -> np.ndarray:
    """The voids that a ball of diameter ``size`` cannot reach from the outside through
    the voids (pore morphology, Hilpert and Miller 2001), but for the closed cavities and
    the channels narrower than the ball themselves: the pockets behind those channels."""
    radius = 0.5 * size
    # the balls, and the corners of the cavities they reach (as in _ball_opening)
    corners = max(radius, (math.sqrt(3.0) - 1.0) * radius + float(np.linalg.norm(spacing)))
    if _near_the_outside(void.shape, spacing, corners):
        return np.zeros_like(void)
    six = ndimage.generate_binary_structure(3, 1)
    pad = math.ceil(radius / float(np.min(spacing))) + 1  # the outside: void
    centres = _depth(void, spacing, True, pad) >= radius
    clabels, _ = ndimage.label(centres, structure=six)
    outside = np.unique(np.concatenate([
        np.unique(np.take(clabels, i, axis=a)) for a in range(3) for i in (0, -1)
    ]))  # fmt: skip
    reached = np.isin(clabels, outside[outside > 0])
    crop = tuple(slice(pad, -pad) for _ in range(3))
    drained = _within(_within(reached, radius, spacing), corners, spacing)[crop] & void
    narrow = void & ~_ball_opening(void, radius, spacing, outside=True)
    return void & ~drained & ~closed & ~narrow


def _touching_faces(labels: np.ndarray, axes=(0, 1, 2)) -> np.ndarray:
    """The labels that meet a face of the box (along ``axes``)."""
    seen = [np.unique(np.take(labels, i, axis=a)) for a in axes for i in (0, -1)]
    out = np.unique(np.concatenate(seen))
    return out[out > 0]


def _layers(mask: np.ndarray, axis: int, sign: int) -> np.ndarray:
    """The image turned so that the build direction is the last axis, upward."""
    out = np.moveaxis(mask, axis, -1)
    return out[..., ::-1] if sign < 0 else out


def _unlayers(layers: np.ndarray, axis: int, sign: int) -> np.ndarray:
    out = layers[..., ::-1] if sign < 0 else layers
    return np.moveaxis(out, -1, axis)


def self_supported(
    solid: np.ndarray, spacing, axis: int = 2, sign: int = 1, angle: float = 45.0
) -> np.ndarray:
    """The solid that a layer-by-layer process builds without supports along ``axis``
    (``sign``: upward or downward): the first layer of voxels lies on the plate; each
    other layer is built where it lies within ``h / tan(angle)`` of the supported solid
    of the layer below (``h`` the voxels along the axis, ``angle`` the self-supporting
    overhang angle from the plate, degrees): the overhangs more horizontal than the angle
    are not supported, nor what lies on them (Langelaar 2016)."""
    spacing = np.asarray(spacing, dtype=float)
    layers = _layers(solid.astype(bool), axis, sign)
    plane = [i for i in range(3) if i != axis]
    h = float(spacing[axis])
    reach = h / math.tan(math.radians(angle))
    sx, sy = float(spacing[plane[0]]), float(spacing[plane[1]])
    nx, ny = math.floor(reach / sx + 1e-9), math.floor(reach / sy + 1e-9)
    gx, gy = np.meshgrid(np.arange(-nx, nx + 1) * sx, np.arange(-ny, ny + 1) * sy, indexing="ij")
    disc = gx**2 + gy**2 <= reach**2 * (1 + 1e-9)
    out = np.zeros_like(layers)
    out[..., 0] = layers[..., 0]
    for k in range(1, layers.shape[-1]):
        below = out[..., k - 1]
        if not below.any():
            break
        under = ndimage.binary_dilation(below, structure=disc) if disc.size > 1 else below
        out[..., k] = layers[..., k] & under
    return _unlayers(out, axis, sign)


def _bridges(unsupported: np.ndarray, supported: np.ndarray, spacing, axis, sign, span):
    """The unsupported regions of each layer (8-connected in its plane) that stretch at
    most ``span`` (their bounding box in the plane) and rest on supported solid of that
    layer at two places at least, or all around: bridges between supported solid. A
    region that touches it along one edge only (the overhang of an inclined wall or strut)
    is a cantilever, not a bridge."""
    un = _layers(unsupported, axis, sign)
    sup = _layers(supported, axis, sign)
    plane = [i for i in range(3) if i != axis]
    h = np.asarray(spacing, dtype=float)[plane]
    out = np.zeros_like(un)
    eight = np.ones((3, 3), dtype=bool)
    for k in range(un.shape[-1]):
        if not un[..., k].any():
            continue
        labels, _ = ndimage.label(un[..., k], structure=eight)
        grown = ndimage.binary_dilation(sup[..., k], structure=eight)
        for j, box in enumerate(ndimage.find_objects(labels), start=1):
            extent = np.array([(s.stop - s.start) for s in box]) * h
            region = labels[box] == j
            if float(extent.max()) > span:
                continue
            contact = grown[box] & region
            if not contact.any():
                continue
            _, anchors = ndimage.label(contact, structure=eight)
            # all around: the contact encloses part of the region (a roof over a hole),
            # not the supported solid (the overhang around a core)
            around = np.any(ndimage.binary_fill_holes(contact) & region & ~contact)
            if anchors >= 2 or around:
                out[box][region] = True
    return _unlayers(out, axis, sign)


# -- the checks of a process ----------------------------------------------------------------


def _process_checks(source, image, mask, proc, unit: str, build: str, checks):
    """The findings of the ``checks`` of a process on the solid ``mask`` of the image of a
    part, and the labels of the map of its faults."""
    from morphogen.printing.processes import length_unit

    scale = length_unit(unit)  # metres per unit of the part
    spacing = np.asarray(image.spacing, dtype=float)
    h = float(spacing.max())
    axis, sign = DIRECTIONS[build]
    labels = np.where(mask, 1, 0).astype(np.uint8)
    findings: list[Finding] = []
    lim = proc.lengths(unit)  # the limits of the process in the unit of the part
    solid_volume = max(int(mask.sum()), 1)
    void = ~mask
    void_volume = max(int(void.sum()), 1)

    def share(n, total):
        return float(n) / float(total)

    if "size" in checks:
        size = np.asarray(image.shape) * spacing
        if proc.build_volume is not None:
            room = np.asarray(proc.build_volume) / scale
            fits = bool(np.all(np.sort(size) <= np.sort(room) * (1 + 1e-9)))
            findings.append(Finding(
                "size", fits, "error",
                f"part {_lengths(size, unit)} in the build volume {_lengths(room, unit)}"
                if fits else
                f"part {_lengths(size, unit)} larger than the build volume {_lengths(room, unit)}",
                value=float(size.max()), limit=float(room.max()),
            ))  # fmt: skip
    if "resolution" in checks:
        finest = min((v for v in (lim["min_wall"], lim["min_hole"], lim["min_strut"],
                                  lim["gap"]) if v), default=None)  # fmt: skip
        if finest is not None:
            fine = h <= 0.5 * finest
            findings.append(Finding(
                "resolution", fine, "info",
                f"voxels of {h:.4g} {unit}, {finest / h:.3g} per smallest limit "
                + ("" if fine else "(coarse: the thin features are seen within a voxel)"),
                value=h, limit=0.5 * finest,
            ))  # fmt: skip
    if "walls" in checks and lim["min_wall"]:
        thin = mask & ~_ball_opening(mask, 0.5 * lim["min_wall"], spacing)
        n = int(thin.sum())
        labels[thin] = 2
        ok = share(n, solid_volume) <= ERROR_SHARE
        findings.append(Finding(
            "walls", n == 0, "error" if not ok else "warning",
            f"{100 * share(n, solid_volume):.3g} % of the solid thinner than "
            f"{lim['min_wall']:.4g} {unit}",
            value=share(n, solid_volume), limit=lim["min_wall"],
        ))  # fmt: skip
    pore = lim["gap"] or lim["min_hole"]
    if "pores" in checks and pore:
        narrow = void & ~_ball_opening(void, 0.5 * pore, spacing, outside=True)
        n = int(narrow.sum())
        labels[narrow & (labels == 0)] = 5
        findings.append(Finding(
            "pores", n == 0, "warning",
            f"{100 * share(n, void_volume):.3g} % of the voids narrower than "
            f"{pore:.4g} {unit} (fused by the process)",
            value=share(n, void_volume), limit=pore,
        ))  # fmt: skip
    if "trapped" in checks or "drainage" in checks:
        six = ndimage.generate_binary_structure(3, 1)
        vlabels, nv = ndimage.label(void, structure=six)
        open_ = _touching_faces(vlabels)
        closed = void & ~np.isin(vlabels, open_)
        n = int(closed.sum())
        if "trapped" in checks:
            labels[closed] = 6
            what = proc.trapped or "air"
            count = int(nv - len(open_))
            hint = (f"; escape holes of at least {lim['drain']:.4g} {unit} let it out"
                    if n and proc.trapped and lim["drain"] else "")  # fmt: skip
            findings.append(Finding(
                "trapped", n == 0, "error" if proc.trapped else "warning",
                f"{count} closed cavities, {100 * share(n, void_volume):.3g} % of the voids "
                f"(full of {what}){hint}" if n else "no closed cavity",
                value=share(n, void_volume), details={"cavities": count},
            ))  # fmt: skip
        fused, hole = lim["gap"] or lim["min_hole"], lim["min_hole"]
        if "drainage" in checks and fused and proc.trapped:
            stuck = _undrained(void, closed, fused, spacing)
            m = int(stuck.sum())
            labels[stuck & (labels == 0)] = 7
            slow = 0
            if not m and hole and hole > fused:
                slow = int(_undrained(void, closed, hole, spacing).sum())
            if m:
                findings.append(Finding(
                    "drainage", False,
                    "error" if share(m, void_volume) > ERROR_SHARE else "warning",
                    f"{100 * share(m, void_volume):.3g} % of the voids cut off from the "
                    f"outside by channels narrower than {fused:.4g} {unit}, which fuse "
                    f"({proc.trapped} left in them)",
                    value=share(m, void_volume), limit=fused,
                ))  # fmt: skip
            elif slow:
                findings.append(Finding(
                    "drainage", False, "warning",
                    f"{100 * share(slow, void_volume):.3g} % of the voids reached from the "
                    f"outside through channels narrower than {hole:.4g} {unit} only, the "
                    f"narrowest hole of the process: slow to clear of {proc.trapped}",
                    value=share(slow, void_volume), limit=hole,
                ))  # fmt: skip
            else:
                findings.append(Finding(
                    "drainage", True, "error",
                    f"the voids open to the outside through channels of {hole or fused:.4g} "
                    f"{unit} at least", value=0.0, limit=hole or fused,
                ))  # fmt: skip
    if "islands" in checks:
        six = ndimage.generate_binary_structure(3, 1)
        slabels, ns = ndimage.label(mask, structure=six)
        plate = np.take(slabels, 0 if sign > 0 else -1, axis=axis)
        anchored = np.unique(plate[plate > 0])
        loose = mask & ~np.isin(slabels, anchored)
        n = int(loose.sum())
        labels[loose] = 4
        count = int(ns - len(anchored))
        findings.append(Finding(
            "islands", n == 0, "error",
            f"{count} pieces of solid ({100 * share(n, solid_volume):.3g} %) joined to "
            "neither the plate nor the part" if n else "the solid is one with the plate",
            value=share(n, solid_volume), details={"pieces": count, "parts": len(anchored)},
        ))  # fmt: skip
    if "overhangs" in checks:
        struts = _is_strut_lattice(source)
        angle = proc.strut_angle if struts else proc.overhang
        if not proc.supports or angle is None:
            findings.append(Finding(
                "overhangs", True, "info",
                f"no supports: the {proc.carrier or 'process'} carries the overhangs"
                if not proc.supports else
                f"every overhang is built on {proc.carrier or 'supports'}",
            ))  # fmt: skip
        else:
            built = self_supported(mask, spacing, axis, sign, angle)
            unsupported = mask & ~built
            if lim["bridge"]:
                unsupported &= ~_bridges(unsupported, built, spacing, axis, sign, lim["bridge"])
            n = int(unsupported.sum())
            labels[unsupported & (labels == 1)] = 3
            ok = share(n, solid_volume) <= ERROR_SHARE
            what = ", the angle of struts" if struts else ""
            findings.append(Finding(
                "overhangs", n == 0, "error" if not ok else "warning",
                f"{100 * share(n, solid_volume):.3g} % of the solid over overhangs more "
                f"horizontal than {angle:g}°{what}: supports needed" if n else
                f"self-supporting at {angle:g}°{what}",
                value=share(n, solid_volume), limit=angle,
            ))  # fmt: skip
    if "struts" in checks:
        f = _strut_finding(source, proc, lim, unit, axis, sign)
        if f is not None:
            findings.append(f)
    return findings, labels


def build_directions(source, process="pbf_lb_m", *, directions=tuple(DIRECTIONS), **options):
    """The reports of a part built along each of ``directions`` (the six axes by default),
    from the most printable by ``process``: the fewest errors, then the least unsupported
    solid, then the fewest flat struts (the options are those of :func:`printability`,
    which checks the overhangs, the struts and the islands of each)."""
    options.setdefault("checks", ("islands", "overhangs", "struts"))
    reports = [printability(source, process, build=d, **options) for d in directions]

    def rank(report: Printability):
        errors = sum(f.severity == "error" and not f.passed for f in report.findings)
        overhang = report.finding("overhangs")
        struts = report.finding("struts")
        return (errors, (overhang.value or 0.0) if overhang else 0.0,
                struts.value if struts else 0.0)  # fmt: skip

    return sorted(reports, key=rank)


def _lengths(v, unit: str) -> str:
    return " x ".join(f"{x:.4g}" for x in np.asarray(v, dtype=float)) + f" {unit}"


def _is_strut_lattice(obj) -> bool:
    """Whether the part is a union of spherocylinders (the struts of a strut lattice)."""
    segments = getattr(obj, "segments", None)
    return segments is not None and len(getattr(segments, "radii", ())) > 0


def _strut_finding(obj, proc, lim: dict, unit: str, axis: int, sign: int):
    """The struts of a union of spherocylinders, exactly (None for other parts)."""
    segments = getattr(obj, "segments", None)
    if segments is None or not len(getattr(segments, "radii", ())):
        return None
    start, end = np.asarray(segments.start), np.asarray(segments.end)
    radii = np.asarray(segments.radii, dtype=float)
    d = end - start
    length = np.linalg.norm(d, axis=1)
    keep = length > 0
    d, length, radii = d[keep], length[keep], radii[keep]
    build = np.zeros(3)
    build[axis] = sign
    rise = np.degrees(np.arcsin(np.clip(np.abs(d @ build) / length, 0.0, 1.0)))
    thin = 2 * radii < lim["min_strut"] if lim["min_strut"] else np.zeros(len(radii), bool)
    flat = np.zeros(len(radii), bool)
    angle = proc.strut_angle
    if proc.supports and angle is not None:
        flat = rise < angle - 1e-9
        if lim["bridge"]:
            # a bridge: a horizontal strut (its ends within a layer) between two nodes
            within = np.abs(d @ build) <= (lim["layer"] or 0.0) + 1e-9 * length
            flat &= ~(within & (length <= lim["bridge"] * (1 + 1e-9)))
    slender = np.zeros(len(radii), bool)
    if proc.slenderness:
        slender = length / (2 * radii) > proc.slenderness
    bad = thin | flat | slender
    parts = []
    if thin.any():
        parts.append(f"{int(thin.sum())} thinner than {lim['min_strut']:.4g} {unit}")
    if flat.any():
        parts.append(f"{int(flat.sum())} below {angle:g}° from the plate")
    if slender.any():
        parts.append(f"{int(slender.sum())} more slender than {proc.slenderness:g}")
    message = (f"{len(radii)} struts: " + ("; ".join(parts) if parts else "all buildable")
               + f" (inclinations {rise.min():.3g}° to {rise.max():.3g}°)")  # fmt: skip
    return Finding(
        "struts", not bad.any(), "error" if (thin.any() or flat.any()) else "warning",
        message, value=float(bad.mean()),
        details={"struts": len(radii), "thin": int(thin.sum()), "flat": int(flat.sum()),
                 "slender": int(slender.sum()), "min_diameter": float(2 * radii.min()),
                 "min_inclination": float(rise.min())},
    )  # fmt: skip


# -- the part made printable ----------------------------------------------------------------


def thickened(mask: np.ndarray, width: float, spacing) -> np.ndarray:
    """The solid ``mask`` with its parts thinner than ``width`` thickened to it: balls of
    diameter ``width`` and half a voxel, centred on the ridges of the thin parts (their
    voxels farthest from the boundary), moved into the box where a ridge lies nearer to
    one of its faces than half the width (a strut cut by a face is thickened inward)."""
    spacing = np.asarray(spacing, dtype=float)
    radius = 0.5 * width
    thin = mask & ~_ball_opening(mask, radius, spacing)
    if not thin.any():
        return mask
    dist = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    top = ndimage.maximum_filter(dist, size=3, mode="constant")
    ridge = np.argwhere(thin & (dist >= top - 1e-9 * float(np.min(spacing))))
    shape = np.asarray(mask.shape)
    inner = np.ceil(radius / spacing - 0.5).astype(int)  # the voxels a radius from a face
    middle = (shape - 1) // 2
    lo, hi = np.minimum(inner, middle), np.maximum(shape - 1 - inner, middle)
    centres = np.zeros_like(mask)
    centres[tuple(np.clip(ridge, lo, hi).T)] = True
    reach = ndimage.distance_transform_edt(~centres, sampling=spacing)
    return mask | (reach <= radius + 0.5 * float(spacing.max()))


def make_printable(
    source,
    process="pbf_lb_m",
    *,
    fixes=("islands", "trapped"),
    unit: str | None = None,
    voxel_size: float | None = None,
    build: str = "+z",
    solid=1,
    max_voxels: int = 256**3,
    **limits,
) -> VoxelImage:
    """The voxels of a part (a realization or a voxel image) with the faults of ``fixes``
    removed for ``process`` (see the module; ``limits`` replace some of its values, as in
    :func:`printability`)."""
    from morphogen.printing.processes import resolve_process

    unknown = sorted(set(fixes) - set(FIXES))
    if unknown:
        raise ValueError(f"fixes: unknown {unknown}; the fixes are {list(FIXES)}")
    build = build_direction(build)
    unit = _part_unit(source, unit)
    proc = resolve_process(process, unit, **limits)
    image, mask = _voxels(source, solid, None, voxel_size, proc, unit, max_voxels)
    spacing = np.asarray(image.spacing, dtype=float)
    lim = proc.lengths(unit)
    axis, sign = DIRECTIONS[build]
    six = ndimage.generate_binary_structure(3, 1)
    angle = proc.strut_angle if _is_strut_lattice(source) else proc.overhang
    changes: dict[str, float] = {}
    voxel = float(np.prod(spacing))
    for fix in FIXES:
        if fix not in fixes:
            continue
        before = int(mask.sum())
        if fix == "walls" and lim["min_wall"]:
            mask = thickened(mask, lim["min_wall"], spacing)
        elif fix == "pores" and (lim["gap"] or lim["min_hole"]):
            pore = lim["gap"] or lim["min_hole"]
            mask = ~_ball_opening(~mask, 0.5 * pore, spacing, outside=True)
        elif fix == "trapped":
            labels, _ = ndimage.label(~mask, structure=six)
            mask = mask | ((labels > 0) & ~np.isin(labels, _touching_faces(labels)))
        elif fix == "unsupported" and proc.supports and angle is not None:
            mask = self_supported(mask, spacing, axis, sign, angle)
        elif fix == "islands":
            labels, _ = ndimage.label(mask, structure=six)
            plate = np.take(labels, 0 if sign > 0 else -1, axis=axis)
            mask = np.isin(labels, np.unique(plate[plate > 0]))
        changes[fix] = (int(mask.sum()) - before) * voxel
    out = image.with_data(mask.astype(np.uint8))
    out.metadata["printable"] = {"process": proc.name, "fixes": list(fixes),
                                 "volume_changes": changes, "unit": unit}  # fmt: skip
    return out
