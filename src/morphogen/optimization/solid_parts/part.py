"""The parts designed for their stiffness (:mod:`morphogen.optimization.solid_parts`): a box cut
into voxels, where the material may go, must go or may not go, what holds the part, the loads
of its cases and the masses that it carries.

**The grid** (:class:`SolidPart`): bricks of 8 nodes with incompatible modes, of an
isotropic solid (:mod:`morphogen.optimization.multigrid`). A layer of one voxel already bends
as a beam, but a voxel is a coarse drawing of a bore or of an oblique face: the design ends on
a finer mesh of its own shape.

**The zones** (:class:`Zone`) say what the design may not change. A ``solid`` one is always
material (the boss of a bolt, a pad), a ``void`` one never is (a bore, an obstacle, the way of a
tool). A voxel belongs to a zone when its centre does, and to the last one that holds it. Their
shapes: a ``box``, a ``sphere``, a ``cylinder`` (with an ``inner`` radius, a tube; from one
distance to another along its axis), what lies beyond a plane (``beyond``), the solids of a CAD
``file``, or all that is ``outside`` of them (a void one then leaves the design the volume that the
file draws).

**The conditions** are those of :mod:`morphogen.structures.conditions`, on the faces of the voxels
between the part and what is not it: selected by a ``plane``, a ``box``, a ``sphere``, a
``normal``, or by the ``names`` of zones (the faces that a void zone leaves in the part, up to the
sides of the box, or those of a solid zone). ``fixed`` holds; ``force``, ``traction``, ``pressure``
and ``gravity`` load; ``mass`` is carried, joined as in :mod:`morphogen.structures.connections`. A
``traction`` acts on the area of the bore or of the oblique face that a zone draws, not on that of
its stairs of voxels (of a ``mask``, which draws none, these stairs are all that is known). The
voxels that bear a load or a mass are kept solid: there would be nothing to load otherwise. The
loads may come in several ``cases``, each solved apart; those among the conditions act in all of
them. Voxels that nothing joins to the supports, such as a pocket that an obstacle cuts off, are
left out of the part (:attr:`SolidPart.loose` counts them).

**Units.** Any consistent ones: with MPa, mm and t/mm³, forces are in newtons, masses in tonnes
and frequencies in hertz.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from morphogen.homogenization.eigen import lowest_modes
from morphogen.optimization.multigrid import CORNERS, GridStiffness, _energies, brick_stiffness
from morphogen.settings import without_blas_threads
from morphogen.structures.conditions import PLANE_TOLERANCE, Condition, _in_box, _on_plane
from morphogen.structures.connections import connect

__all__ = ["SolidPart", "SolidPartState", "Zone"]

log = logging.getLogger("morphogen")

#: The ratio of the sides of the voxels over which a cycle of the multigrid is too far from the
#: inverse to tell the error of the modes
FLAT = 4.0

#: How far inside a side of the box a zone is asked whether it holds it, in voxels: one drawn flush
#: with it does, one that stops there from outside does not
WITHIN = 1e-3

#: The angle from which a surface that turns has an edge, in degrees
EDGE = 8.0
#: The angle up to which a surface is flat, and the one up to which what goes on from a flat face is
#: still this face, not a rounded edge, in degrees
LEVEL, LEAN = 0.02, 3.5
#: The depth from which a surface that goes down has a step, in voxels
STEP = 0.02
#: The looks at a side of the box along an edge of each voxel, to find the steps and the edges of
#: the zones that cut it (an odd number: its centre is one)
LOOKS = 3

#: The keys of the shapes of a zone (one of them)
SHAPES = ("box", "sphere", "cylinder", "beyond", "file", "outside", "solid")
#: The conditions that a grid takes
KINDS = ("fixed", "force", "traction", "pressure", "gravity", "mass")


@njit(cache=True, parallel=True)
def _multiply_mass(shape, scale, element, x, out):
    """``out = M x`` (n, 3) for elements of the matrices ``scale[e] element`` (8 x 8), the same
    for the three components."""
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                node = i * sx + j * sy + k
                s0 = s1 = s2 = 0.0
                for a in range(8):
                    ei, ej, ek = i - (a >> 2), j - ((a >> 1) & 1), k - (a & 1)
                    if ei < 0 or ej < 0 or ek < 0 or ei >= nx or ej >= ny or ek >= nz:
                        continue
                    s = scale[(ei * ny + ej) * nz + ek]
                    if s == 0.0:
                        continue
                    first = ei * sx + ej * sy + ek
                    for b in range(8):
                        other = first + (b >> 2) * sx + ((b >> 1) & 1) * sy + (b & 1)
                        w = s * element[a, b]
                        s0 += w * x[other, 0]
                        s1 += w * x[other, 1]
                        s2 += w * x[other, 2]
                out[node, 0], out[node, 1], out[node, 2] = s0, s1, s2


# -- the zones ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Zone:
    """What the design may not change (see the module): ``material``, whether it is solid or
    void there; its ``shape``, a mapping of one of the keys of :data:`SHAPES`; a ``name``, by
    which the conditions select its faces::

        {"box": [[0, 0, 0], [10, 10, 2]]}
        {"sphere": {"center": [0, 0, 0], "radius": 5}}
        {"cylinder": {"center": [8, 8, 0], "axis": "z", "radius": 4, "inner": 2, "from": 0,
                      "to": 6}}
        {"cylinder": {"center": [8, 8, 0], "axis": "z", "radius": 6, "from": 6, "round": 1}}
        {"beyond": {"point": [0, 0, 0], "normal": [0, 0, -1]}}     # where the normal points
        {"file": "obstacles.step", "unit": "millimeter"}
        {"outside": "space.step"}

    ``round``: the radius of the edges at the ends of a cylinder, as those of the tool that cuts a
    seat: a fillet is left around it. ``within``: the lowest and the highest corners of the box of
    its part, which gives them, a hair inside it: the faces of a CAD file in the sides of this box,
    or beyond them, are no boundaries.
    """

    material: bool
    shape: dict
    name: str = ""
    within: tuple | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_config(cls, spec, base=None) -> Zone:
        """A zone of a mapping: ``type`` (``solid`` or ``void``), ``name`` and its shape, the
        path of a file relative to the folder ``base``."""
        if isinstance(spec, Zone):
            return spec
        spec = dict(spec)
        kind, name = spec.pop("type", None), str(spec.pop("name", "") or "")
        if kind not in ("solid", "void"):
            raise ValueError(f"zone {name}: type, solid or void")
        for key in ("file", "outside"):
            if key in spec and base is not None and not Path(spec[key]).is_absolute():
                spec[key] = str(Path(base) / spec[key])
        return cls(kind == "solid", spec, name)

    def __post_init__(self):
        given = [k for k in SHAPES if k in self.shape]
        extra = set(self.shape) - set(given) - ({"unit"} if self.drawn else set())
        if len(given) != 1 or extra:
            raise ValueError(f"zone {self.name}: a shape among {', '.join(SHAPES)}, got "
                             f"{', '.join(sorted(self.shape)) or 'none'}")  # fmt: skip
        if given == ["box"]:  # from its lowest corner, whichever two are given
            corners = np.asarray(self.shape["box"], dtype=float)
            if corners.shape != (2, 3) or not np.isfinite(corners).all():
                raise ValueError(f"zone {self.name}: box, two corners [[x, y, z], [x, y, z]] of "
                                 "finite numbers")  # fmt: skip
            object.__setattr__(self, "shape", {"box": np.sort(corners, axis=0).tolist()})
        elif given[0] in ("sphere", "cylinder"):  # (and a cylinder from its lower end)
            spec = {k: v for k, v in self.shape[given[0]].items() if v is not None}
            numbers = {k: np.asarray(v, dtype=float) for k, v in spec.items() if k != "axis"}
            radius, inner = (float(numbers.get(k, 0.0)) for k in ("radius", "inner"))
            if not (0.0 <= inner < radius and all(np.isfinite(v).all() for v in numbers.values())):
                raise ValueError(f"zone {self.name}: {given[0]}: a radius above 0 and above the "
                                 "inner one, and finite numbers")  # fmt: skip
            if "from" in spec and "to" in spec:
                spec["from"], spec["to"] = sorted((spec["from"], spec["to"]), key=float)
            object.__setattr__(self, "shape", {given[0]: spec})
        elif given == ["beyond"]:
            point = np.asarray(self.shape["beyond"].get("point"), dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError(f"zone {self.name}: beyond, a point [x, y, z] and a normal")

    @property
    def drawn(self) -> bool:
        """Whether its shape is that of the solids of a CAD file."""
        return any(k in self.shape for k in ("file", "outside", "solid"))

    def sides(self) -> dict:
        """The smooth surfaces that bound it: functions of points (... x 3), negative inside, whose
        largest is its own, by the names of its sides."""
        from morphogen.structures.conditions import _direction

        kind = next(k for k in SHAPES if k in self.shape)
        spec = self.shape[kind]

        def plane(normal, point):
            normal, point = np.asarray(normal, dtype=float), np.asarray(point, dtype=float)
            return lambda x: (x - point) @ normal

        if kind == "box":
            low, high = np.asarray(spec, dtype=float)
            unit = np.eye(3)
            return {**{f"{'xyz'[a]}0": plane(-unit[a], low) for a in range(3)},
                    **{f"{'xyz'[a]}1": plane(unit[a], high) for a in range(3)}}  # fmt: skip
        if kind == "sphere":
            centre, radius = np.asarray(spec["center"], dtype=float), float(spec["radius"])
            return {"": lambda x: np.linalg.norm(x - centre, axis=-1) - radius}
        if kind == "beyond":
            normal = np.asarray(_direction(spec["normal"], "beyond"))
            return {"": plane(-normal, spec["point"])}
        if kind == "outside":
            return {"": lambda x: -self._solid_distance(x)}
        if kind != "cylinder":
            return {"": self._solid_distance}
        if extra := set(spec) - {"center", "axis", "radius", "inner", "from", "to", "round"}:
            raise ValueError(f"zone {self.name}: cylinder: unknown keys {sorted(extra)}")
        axis = np.asarray(_direction(spec.get("axis", "z"), "cylinder"))
        centre = np.asarray(spec["center"], dtype=float)

        def radial(x):
            y = x - centre
            return np.linalg.norm(y - (y @ axis)[..., None] * axis, axis=-1)

        out = {"": lambda x: radial(x) - float(spec["radius"])}
        if spec.get("inner"):
            out["inner"] = lambda x: float(spec["inner"]) - radial(x)
        if spec.get("from") is not None:
            out["from"] = plane(-axis, centre + float(spec["from"]) * axis)
        if spec.get("to") is not None:
            out["to"] = plane(axis, centre + float(spec["to"]) * axis)
        if spec.get("round") and len(out) > 1:
            r, wall = float(spec["round"]), out.pop("")
            if not 0 < r <= float(spec["radius"]) or "inner" in out:
                raise ValueError(f"zone {self.name}: cylinder: round, from 0 to the radius, of a "
                                 "cylinder without inner")  # fmt: skip
            ends = list(out.values())

            def rounded(x):
                a, b = wall(x) + r, np.max([f(x) for f in ends], axis=0) + r
                out = np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0))
                return out + np.minimum(np.maximum(a, b), 0.0) - r

            return {"": rounded}
        return out

    def distance(self, points) -> np.ndarray:
        """The signed distance of points (... x 3) to its boundary, negative inside; exact near the
        boundary, and a lower bound beyond the edges of a cylinder or of a box (for a CAD file, the
        points of a regular grid, nx x ny x nz x 3)."""
        x = np.asarray(points, dtype=float)
        return np.max([side(x) for side in self.sides().values()], axis=0)

    @cached_property
    def _surfaces(self) -> list:
        """The closed triangles of each solid of its CAD file (they may overlap)."""
        if "solid" in self.shape:
            return [self.shape["solid"]]
        from morphogen.io.cad import _solid_surfaces

        path = self.shape.get("file") or self.shape["outside"]
        return _solid_surfaces(path, self.shape.get("unit", "millimeter"))

    @cached_property
    def _walls(self) -> list:
        """The triangles of these solids that bound them in the box of the part, not those in its
        sides or beyond one."""
        if self.within is None:
            return [s.faces for s in self._surfaces]
        low, high = np.asarray(self.within, dtype=float)
        corners = [s.vertices[s.faces] for s in self._surfaces]  # (n x corner x axis)
        beyond = [(x < low).all(axis=1) | (x > high).all(axis=1) for x in corners]
        return [s.faces[~b.any(axis=1)] for s, b in zip(self._surfaces, beyond, strict=True)]

    def _placed(self, within: tuple) -> Zone:
        """The same in the box of a part, with what was read of its CAD file."""
        if not self.drawn or self.within == within:
            return self
        out = replace(self, within=within)
        if "_surfaces" in vars(self):
            vars(out)["_surfaces"] = self._surfaces
        return out

    def _solid_distance(self, x) -> np.ndarray:
        """That to the solids of a CAD file, for the points of a regular grid (nx x ny x nz x
        3)."""
        from morphogen.domain import Domain, Grid
        from morphogen.mesh.distance import signed_distance_grid

        if x.ndim != 4 or min(x.shape[:3]) < 2:
            raise ValueError(f"zone {self.name}: the distance to a CAD file, at the points of a "
                             "grid")  # fmt: skip
        spacing = np.array([x[1, 0, 0, 0] - x[0, 0, 0, 0], x[0, 1, 0, 1] - x[0, 0, 0, 1],
                            x[0, 0, 1, 2] - x[0, 0, 0, 2]])  # fmt: skip
        shape = x.shape[:3]
        box = Domain(size=tuple(spacing * shape), origin=tuple(x[0, 0, 0] - 0.5 * spacing),
                     periodic=False)  # fmt: skip
        grid = Grid(box, shape)
        return np.min([signed_distance_grid(s, grid, faces=walls)
                       for s, walls in zip(self._surfaces, self._walls, strict=True)],
                      axis=0)  # fmt: skip

    def to_dict(self) -> dict:
        shape = {k: v for k, v in self.shape.items() if k != "solid"}
        return {"type": "solid" if self.material else "void", "name": self.name, **shape}


# -- the part -------------------------------------------------------------------------------------


@dataclass
class SolidPartState:
    """A part solved (:meth:`SolidPart.solve`): the ``displacements`` of its cases (n x 3 x
    c), their ``compliances`` (the work of the loads), the ``frequencies`` and the ``shapes``
    of its lowest modes (n x 3 x m, of unit mass); the ``iterations`` of the solutions."""

    part: SolidPart = field(repr=False)
    loads: np.ndarray = field(repr=False)
    displacements: np.ndarray = field(repr=False)
    compliances: np.ndarray
    frequencies: np.ndarray
    shapes: np.ndarray = field(repr=False)
    iterations: dict = field(default_factory=dict)


class SolidPart:
    """A box of edges ``size`` from its lower corner ``origin``, cut into ``shape`` voxels of a
    solid of ``young`` modulus, ``poisson`` ratio and ``density`` (see the module), with its
    ``zones`` (:class:`Zone` or their mappings), its ``conditions`` and the ``cases`` of its
    loads (a mapping of names to lists of loads; without it, the loads among the conditions
    make one case). ``mask``: the voxels that belong to the part (all by default)."""

    def __init__(self, size, shape, conditions, *, young: float, poisson: float,
                 density: float = 0.0, cases=None, zones=(), origin=(0.0, 0.0, 0.0),
                 mask=None):  # fmt: skip
        self.size = tuple(float(v) for v in size)
        self.shape = tuple(int(n) for n in shape)
        self.origin = tuple(float(v) for v in origin)
        if len(self.size) != 3 or len(self.shape) != 3 or not min(self.size) > 0:
            raise ValueError("size and shape: three positive edges and their voxels")
        if min(self.shape) < 1:
            raise ValueError("shape: one voxel at least along each axis")
        if not young > 0 or not -1.0 < poisson < 0.5 or density < 0:
            raise ValueError("young > 0, -1 < poisson < 1/2, density >= 0")
        self.young, self.poisson, self.density = float(young), float(poisson), float(density)
        self.spacing = tuple(s / n for s, n in zip(self.size, self.shape, strict=True))
        self.voxel = float(np.prod(self.spacing))
        # (nearer to the sides than where a zone is asked what it holds)
        hair = np.multiply(0.9 * WITHIN, self.spacing)
        box = (np.add(self.origin, hair), np.add(self.origin, self.size) - hair)
        box = tuple(tuple(corner.tolist()) for corner in box)
        self.zones = tuple(Zone.from_config(z)._placed(box) for z in zones)
        names = [z.name for z in self.zones if z.name]
        if len(set(names)) != len(names):
            raise ValueError("zones: names of their own")
        self._mask = None if mask is None else np.array(mask) > 0
        #: The band to which it is limited (:meth:`refined`), and the voxels that this leaves out
        self._band, self._cut = None, np.zeros(self.shape, dtype=bool)
        self._mark(mask)
        self._boundary()
        self.conditions = [Condition.from_config(c, k) for k, c in enumerate(conditions)]
        given = {} if cases is None else dict(cases)
        self.cases = {str(name): [Condition.from_config(c, k) for k, c in enumerate(loads)]
                      for name, loads in given.items()}  # fmt: skip
        self._apply()
        #: The number of voxels left out because nothing joins them to the supports
        self.loose = 0
        self._drop_loose()

    # -- the grid ----------------------------------------------------------------------------

    @property
    def edges(self) -> tuple[float, float]:
        """The shortest and the longest edge of a voxel, along the axes of more than one (a plate of
        one layer of voxels is as thick as they are)."""
        along = [h for h, n in zip(self.spacing, self.shape, strict=True) if n > 1]
        return min(along, default=max(self.spacing)), max(along, default=max(self.spacing))

    @property
    def n_elements(self) -> int:
        return int(np.prod(self.shape))

    @property
    def n_nodes(self) -> int:
        return int(np.prod(np.array(self.shape) + 1))

    def refined(self, times: int, within=None) -> SolidPart:
        """The same part on voxels ``times`` smaller; ``within``: the voxels of this one (an image
        of its grid) to which it is limited, apart from its solid zones and from what bears a load
        or a mass. No condition acts on the faces where this cuts it."""
        times = int(times)
        if times < 1:
            raise ValueError("refined: a number, one or more")
        band = self._band
        if within is not None:
            within = np.asarray(within) > 0
            if within.shape != self.shape:
                raise ValueError("within: an image of the shape of the grid")
            band = within if band is None else band & within
        mask, band = (None if m is None else m.repeat(times, 0).repeat(times, 1).repeat(times, 2)
                      for m in (self._mask, band))  # fmt: skip
        out = SolidPart(self.size, tuple(times * n for n in self.shape), self.conditions,
                        young=self.young, poisson=self.poisson, density=self.density,
                        cases=self.cases or None, zones=self.zones, origin=self.origin,
                        mask=mask)  # fmt: skip
        if band is not None:
            out._limit(band)
        return out

    def _limit(self, band) -> None:
        """Leave out the voxels beyond a ``band``, but for those of the solid zones and those that
        bear a load or a mass."""
        self._band, self._cut = band, self.inside & (self.zone < 0) & ~band & ~self.solid
        self._leave_out(self._cut, "the band leaves out")
        self._drop_loose()

    def _around(self, axis: int | None = None, depth: float = WITHIN,
                looks: int = 1) -> np.ndarray:  # fmt: skip
        """The centres of the voxels and of one more layer of them around the box, those across an
        ``axis`` moved to the two sides of the box, a ``depth`` (in voxels) inside; or those of the
        parts of these voxels, of which each edge has ``looks``."""
        axes = [o + ((np.arange((n + 2) * looks) + 0.5) / looks - 1.0) * h
                for n, h, o in zip(self.shape, self.spacing, self.origin, strict=True)]  # fmt: skip
        if axis is not None:
            depth *= self.spacing[axis]
            axes[axis] = self.origin[axis] + np.array([depth, self.size[axis] - depth])
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def centres(self) -> np.ndarray:
        """The centres of the voxels (nx x ny x nz x 3)."""
        return self._around()[1:-1, 1:-1, 1:-1]

    @cached_property
    def nodes(self) -> np.ndarray:
        axes = [o + np.arange(n + 1) * h
                for n, h, o in zip(self.shape, self.spacing, self.origin, strict=True)]  # fmt: skip
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def _mark(self, mask) -> None:
        """The voxels of the part (``inside``), those always ``solid``, and the ``zone`` of each
        (-1: none); around them (``_zones``), the void zone that holds each side of the box, whose
        surface is less than half a voxel below, and where this surface goes on from the side
        (``_smooth``)."""
        self.inside = np.ones(self.shape, dtype=bool) if mask is None else np.array(mask) > 0
        if self.inside.shape != self.shape:
            raise ValueError("mask: an image of the shape of the grid")
        self.solid = np.zeros(self.shape, dtype=bool)
        self._zones = np.full(np.add(self.shape, 2), -1, dtype=np.int64)
        self._smooth = np.zeros(self._zones.shape, dtype=bool)
        self.zone = self._zones[1:-1, 1:-1, 1:-1]
        x, half = self._around(), 0.5 * np.array(self.spacing)
        slack = PLANE_TOLERANCE * self.edges[1]  # (centres on the surface of a zone are in it)
        for k, z in enumerate(self.zones):
            distance = z.distance(x)[1:-1, 1:-1, 1:-1]
            own, away = distance <= slack, float(distance.min())
            if away > slack:
                # (no fault of a void one beside the box: the way of a tool, an obstacle)
                beside = np.isclose(away, half, atol=0.0).any() or (
                    np.linalg.norm(half) < away < max(self.size)
                )
                log.log(logging.INFO if beside and not z.material else logging.WARNING,
                        "zone %s holds the centre of no voxel (out of the box, or thinner than a "
                        "voxel?): the design does not know of it", z.name or k + 1)  # fmt: skip
            self.zone[own] = k
            self.solid[own], self.inside[own] = z.material, z.material
        if not self.inside.any():
            raise ValueError("a part with a voxel at least")
        for axis in range(3):
            sides = (slice(None),) * axis + ([0, -1],)
            self._zones[sides], self._smooth[sides] = self._cut_sides(axis, slack)

    def _cut_sides(self, axis: int, slack: float) -> tuple[np.ndarray, np.ndarray]:
        """The void zone that cuts each voxel on the two sides of the box across an ``axis`` (-1:
        none), the deepest of several, and where the surface that the zones leave goes on from the
        side (see ``_depths``)."""

        def there(zone, depth):  # (the two sides first)
            return np.moveaxis(zone.distance(self._around(axis, depth)), axis, 0) < slack

        def floor(zone, depth):  # (beside a wall, the distance is that to this wall)
            for d in (0.1, 0.2, 0.3, 0.4):
                least = np.minimum(depth, d * self.spacing[axis])
                depth = np.where(there(zone, d), depth, least)
            return depth

        voxels = np.pad(np.moveaxis(self.inside, axis, 0)[[0, -1]], ((0, 0), (1, 1), (1, 1)))
        zones, deep = np.full(voxels.shape, -1, dtype=np.int64), np.zeros(voxels.shape)
        smooth, measured = np.zeros(voxels.shape, dtype=bool), set()
        for k, z in enumerate(self.zones):
            held = there(z, WITHIN)
            cut = voxels & (zones >= 0 if z.material else held)
            if not cut.any():
                continue
            depth, goes_on = self._depths(z, axis, cut, slack)
            if z.material:  # it fills what those before it cut, from its own surface on
                on = (zones >= 0) & (depth < deep)
                deep[on], smooth[on] = np.maximum(depth[on], 0.0), goes_on[on]
                zones[held] = -1
                continue
            met = set(zones[voxels & (depth > -np.inf)].tolist()) - {-1}
            if met:  # (the floors of those of which the deepest counts)
                for j in met - measured:
                    deep = np.where(zones == j, floor(self.zones[j], deep), deep)
                measured |= met | {k}
                depth = floor(z, depth)
            on = depth > deep - slack
            zones[on], deep[on], smooth[on] = k, depth[on], goes_on[on]
        return np.moveaxis(zones, 0, axis), np.moveaxis(smooth, 0, axis)

    def _depths(self, zone: Zone, axis: int, cut, slack: float) -> tuple[np.ndarray, np.ndarray]:
        """How deep the surface of a ``zone`` is under the two sides of the box across an ``axis``
        at the centres of the voxels (-inf: a void one is not there, a solid one goes through the
        side), on the sides with voxels that are ``cut``; and where it goes on from the side
        without a step (:data:`STEP`) nor an edge (:data:`EDGE`), as that of a crown or of an end
        that hardly leans. Beside a flat face in the side, one that a CAD file leaves there among
        them, only what hardly leans (:data:`LEAN`) from it on does, not a rounded edge."""
        near, further = (np.moveaxis(zone.distance(self._around(axis, d, LOOKS)), axis, 0)
                         for d in (WITHIN, 2 * WITHIN))  # fmt: skip
        # its distance grows with the depth by the cosine of the angle of its surface to the side;
        # it holds the side up to where they meet: the crest of a crown, the foot of a slope
        step, sign = WITHIN * self.spacing[axis], -1 if zone.material else 1
        cosine = np.clip(sign * (further - near) / step, 0.01, 1.0)
        depth, lean = step - sign * near / cosine, np.arccos(cosine)
        held = cut.any(axis=(1, 2), keepdims=True) & (cosine > 0.5) | (sign * near < slack)
        held &= depth > -slack
        depth, lean, faces = np.where(held, depth, 0.0), np.where(held, lean, 0.0), held.copy()
        if zone.drawn:  # (with the flat faces that it leaves in the side of the box)
            faces[:, LOOKS:-LOOKS, LOOKS:-LOOKS] = True
        # from one look to the next, a surface without a step goes down by its slope at most
        flat, hardly, edge = np.radians([LEVEL, LEAN, EDGE])
        most, spacing = STEP * min(self.spacing), np.delete(self.spacing, axis) / LOOKS
        number, slope = np.arange(near.size).reshape(near.shape), np.tan(lean)
        touches, pairs, steepest = depth < most, [], []
        for a, h in enumerate(spacing, 1):
            (one, two), (f1, f2), (d1, d2), (l1, l2), (s1, s2) = (
                (v[:-1], v[1:])
                for v in (np.moveaxis(w, a, 0) for w in (number, faces, depth, lean, slope))
            )
            same = np.abs(d1 - d2) < np.maximum(s1, s2) * h + most
            same &= f1 & f2 & (np.abs(l1 - l2) < edge)
            # (one look further up its slope, it is at the side)
            there = same & (np.minimum(d1, d2) - np.abs(d1 - d2) < most)
            touches.flat[np.where(d1 < d2, one, two)[there]] = True
            pairs.append(np.stack([one, two])[:, same])
            steepest.append(np.maximum(l1, l2)[same])
        pairs, steepest = np.concatenate(pairs, axis=1), np.concatenate(steepest)

        def pieces(pairs):
            graph = coo_array((np.ones(len(pairs[0])), tuple(pairs)), shape=(near.size,) * 2)
            return connected_components(graph, directed=False)[1].reshape(near.shape)

        # (where two chamfers meet, one look alone may lean by less than an edge)
        gentle = pairs[:, steepest < edge]
        calm = np.isin(number, gentle)
        whole = pieces(pairs)
        goes_on = np.isin(whole, whole[held & touches & calm])
        # a flat face is more than two fifths of what goes on around it up to the angle of an
        # edge; the crest of a crown, or the middle one of its facets in a CAD file, is not
        level = faces & (lean < flat) & touches
        if level.any():
            around = pieces(gentle)
            share = np.bincount(around.ravel(), level.ravel()) / np.bincount(around.ravel())
            level &= share[around] > 0.42
            close = pieces(pairs[:, steepest < hardly])
            beside = np.isin(close, close[level]) & (lean < hardly)
            goes_on = np.where(np.isin(whole, whole[level]), beside, goes_on)
        depth = np.where(held, depth, -np.inf)
        return tuple(v[:, LOOKS // 2 :: LOOKS, LOOKS // 2 :: LOOKS] for v in (depth, goes_on))

    def _boundary(self) -> None:
        """The faces of the voxels between the part and what is not it: their nodes (k x 4), the
        voxel and the zone behind each (see ``_mark``), their normals and areas. Those where a band
        cuts the part are not among them."""
        strides = np.array([(self.shape[1] + 1) * (self.shape[2] + 1), self.shape[2] + 1, 1])
        padded = np.pad(self.inside | self._cut, 1)
        inner = (slice(1, -1),) * 3
        faces, cells, behind, smooth, normals, areas = [], [], [], [], [], []
        across = np.array(list(itertools.product((0, 1), repeat=2)))
        for axis in range(3):
            others = [a for a in range(3) if a != axis]
            for side in (0, 1):
                beyond = np.roll(padded, 1 - 2 * side, axis=axis)[inner]
                own = np.argwhere(self.inside & ~beyond)
                offsets = np.zeros((4, 3), dtype=np.int64)
                offsets[:, axis] = side
                offsets[:, others] = across
                faces.append((own[:, None, :] + offsets[None]) @ strides)
                cells.append(own)
                for out, known in ((behind, self._zones), (smooth, self._smooth)):
                    out.append(np.roll(known, 1 - 2 * side, axis=axis)[inner][tuple(own.T)])
                normal = np.zeros(3)
                normal[axis] = 2 * side - 1
                normals.append(np.broadcast_to(normal, own.shape))
                areas.append(np.full(len(own), self.voxel / self.spacing[axis]))
        self.faces, self.face_cells = np.concatenate(faces), np.concatenate(cells)
        self._behind, self._normals = np.concatenate(behind), np.concatenate(normals)
        self._goes_on, self._areas = np.concatenate(smooth), np.concatenate(areas)

    def _sides(self, chosen=slice(None)) -> np.ndarray:
        """Which of some faces are on the sides of the box."""
        beyond = self.face_cells[chosen] + self._normals[chosen]
        return np.any((beyond < 0) | (beyond >= self.shape), axis=1)

    def _selected(self, condition: Condition) -> np.ndarray:
        """The faces that a condition acts on."""
        where, label = condition.where, condition.label
        spec = {k for k, v in where.to_dict().items() if v is not None}
        if extra := spec - {"names", "plane", "box", "sphere", "normal", "angle"}:
            raise ValueError(
                f"{label}: a grid selects its faces by the names of zones, plane, box, sphere and "
                f"normal, not by {', '.join(sorted(extra))}"
            )
        mask = self._within(where)
        if where.names is not None:
            known = {z.name: k for k, z in enumerate(self.zones) if z.name}
            if missing := sorted(set(where.names) - set(known)):
                raise ValueError(f"{label}: no zone named {', '.join(missing)}")
            own = [known[n] for n in where.names]
            mask &= (np.isin(self._behind, own)
                     | np.isin(self.zone[tuple(self.face_cells.T)], own))  # fmt: skip
        if where.normal is not None:
            direction = np.asarray(where.normal) / np.linalg.norm(where.normal)
            mask &= self._normals @ direction >= np.cos(np.radians(where.angle))
        # (a support that a design leaves alone has no face left in the band around it)
        if not mask.any() and not (condition.kind == "fixed" and self._cut.any()):
            raise ValueError(f"{label}: the selection ({where.describe()}) holds no face of the "
                             "part (whole faces of its voxels)")  # fmt: skip
        return mask

    def _within(self, where) -> np.ndarray:
        """The faces in the plane, the box and the sphere of a selection. A plane alone takes, on a
        side of the box, its flat faces and those of a zone that go on from it without a step nor an
        edge, not the floor of a recess of less than half a voxel nor a rounded edge; all of them
        when it has none of these."""
        lower = np.asarray(self.origin)
        upper = lower + np.asarray(self.size)
        slack = PLANE_TOLERANCE * float(np.linalg.norm(upper - lower))
        points = self.nodes[self.faces]
        mask = np.ones(len(points), dtype=bool)
        if where.box is not None:
            mask &= np.all(_in_box(points, where.box, slack), axis=1)
        if where.sphere is not None:
            gap = np.linalg.norm(points - np.asarray(where.sphere["center"]), axis=2)
            mask &= np.all(gap <= float(where.sphere["radius"]) + slack, axis=1)
        if where.plane is not None:
            mask &= np.all(_on_plane(points, where.plane, lower, upper, slack), axis=1)
            flat = ~self._sides() | (self._behind < 0) | self._goes_on
            if where.names is None and (mask & flat).any():
                mask &= flat
        return mask

    def _drawn_areas(self, chosen) -> np.ndarray:
        """The areas of the surfaces that faces stand for, which those of stairs pass: each times
        the product of its normal with that of the surface, by which the distance to the side of
        the zone between its two voxels changes from one to the other. Those that no zone draws
        (the sides of the box, and the faces of a ``mask``) keep their areas."""
        cells, normals = self.face_cells[chosen] + 1, self._normals[chosen].astype(int)
        beyond, own = cells + normals, self._zones[tuple(cells.T)]  # (around the box too)
        # the zone whose side is between two voxels is the last that holds one of them
        edge = self._sides(chosen)
        last = np.maximum(np.where(edge, -1, own), self._behind[chosen])
        x, out = self._around(), self._areas[chosen].copy()

        def change(far, near):  # (of several sides, the one that leaves the other voxel out most)
            return (far - near)[far.argmax(axis=0), np.arange(far.shape[1])]

        for k in np.unique(last[last >= 0]):
            sides = list(self.zones[k].sides().values())
            at = np.flatnonzero((last == k) & ~edge)
            if at.size:
                held = (own[at] == k)[:, None]
                there = tuple(np.where(held, cells[at], beyond[at]).T)
                away = tuple(np.where(held, beyond[at], cells[at]).T)
                far, near = np.moveaxis([(d[away], d[there]) for d in (f(x) for f in sides)], 1, 0)
                out[at] *= change(far, near) / (np.abs(normals[at]) @ self.spacing)
            for axis in range(3):  # a void zone that may end at the side of the box
                at = np.flatnonzero((last == k) & edge & (normals[:, axis] != 0))
                if at.size:
                    p = cells[at].copy()
                    p[:, axis] = normals[at, axis] > 0
                    far, near = (np.array([f(self._around(axis, d))[tuple(p.T)] for f in sides])
                                 for d in (0.49, 0.45))  # fmt: skip
                    out[at] *= change(far, near) / (0.04 * self.spacing[axis])
        return out

    # -- the conditions ----------------------------------------------------------------------

    def _connection(self, condition: Condition, chosen):
        points = 0.5 + np.array(list(itertools.product((-1, 1), repeat=2))) / (2.0 * np.sqrt(3.0))
        corners = np.array(list(itertools.product((0, 1), repeat=2)))
        shapes = np.prod(np.where(corners[None] == 1, points[:, None], 1.0 - points[:, None]),
                         axis=2)  # fmt: skip
        areas = np.repeat(self._areas[chosen][:, None] / 4.0, 4, axis=1)
        return connect(self.nodes, self.faces[chosen], shapes, areas, condition.at)

    def _apply(self) -> None:
        """What is held, what is carried and the loads of the cases."""
        n = self.n_nodes
        held = np.zeros((n, 3), dtype=bool)
        self.carried, self._bearing, common = [], [], []
        for c in [*self.conditions, *(c for loads in self.cases.values() for c in loads)]:
            if c.kind not in KINDS:
                raise ValueError(f"{c.label}: a grid takes {', '.join(KINDS)}, not {c.kind}")
        for name, loads in self.cases.items():
            if bad := [c.label for c in loads if c.kind in ("fixed", "mass")]:
                raise ValueError(f"case {name}: {', '.join(bad)}: among the conditions, which hold "
                                 "for all the cases")  # fmt: skip
        for c in self.conditions:
            if c.kind == "fixed":
                nodes = self.faces[self._selected(c)]
                for axis in c.components:
                    held[nodes, axis] = True
            elif c.kind == "mass":
                chosen = self._selected(c)
                self._keep(c, chosen)
                self.carried.append((float(c.value), self._connection(c, chosen)))
            else:
                common.append(c)
        if not held.any():
            raise ValueError("a part held: a condition fixed")
        self.held = held
        cases = self.cases if self.cases else ({"loads": []} if common else {})
        self.case_names = tuple(cases)
        #: The nodal forces of each case that do not depend on the design (n x 3 x c), and
        #: the acceleration of its weight (3 x c)
        self.forces = np.zeros((n, 3, len(cases)))
        self.accelerations = np.zeros((3, len(cases)))
        for k, loads in enumerate(cases.values()):
            for c in [*common, *loads]:
                self._load(c, k)
        if np.any(self.accelerations) and not (self.density > 0 or self.carried):
            raise ValueError("gravity: a density, or a carried mass")

    def _drop_loose(self) -> None:
        """Leave out the voxels that nothing joins to the supports, such as a pocket that an
        obstacle cuts off: they would move freely, and the design has nothing to gain there."""
        firm = self.joined(self.inside)
        loose = self.inside & ~firm
        if not firm.any() or not loose.any():  # (see _check_held for a part that nothing holds)
            return
        self._leave_out(loose, "nothing joins to the supports")
        self.loose += int(loose.sum())
        log.warning("%d voxels of the part that nothing joins to the supports are left out",
                    loose.sum())  # fmt: skip

    def _leave_out(self, voxels, why: str) -> None:
        """Take ``voxels`` from the part, and apply its conditions to the faces left."""
        for c, cells in self._bearing:
            lost = voxels[tuple(cells.T)]
            # a force or a mass keeps its total on the faces left; a pressure would lose some
            if lost.all() or (lost.any() and c.kind in ("pressure", "traction")):
                raise ValueError(f"{c.label}: acts on voxels that {why}")
        self.inside, self.solid = self.inside & ~voxels, self.solid & ~voxels
        self._boundary()
        self._apply()

    def joined(self, layout) -> np.ndarray:
        """The voxels of a layout that their faces join in pieces that the supports hold: against
        their six motions as rigid bodies, those of a part held in one direction included."""
        pieces, count = ndimage.label(layout)
        return self._firm(pieces, count)[pieces]

    def _firm(self, pieces, count: int) -> np.ndarray:
        """Which of ``count`` pieces, an image of their numbers from 1 (0: none), the supports
        hold."""
        held = np.flatnonzero(self.held.any(axis=1))
        motions = self._motions(held)
        own = np.einsum("nia,ni,nib->nab", motions, self.held[held].astype(float), motions,
                        optimize=True)  # fmt: skip
        stops = np.zeros((count + 1, 6, 6))
        at = np.stack(np.unravel_index(held, np.array(self.shape) + 1), axis=1)
        for corner in CORNERS.astype(int):  # the voxels around each node
            cell = at - corner
            there = np.all((cell >= 0) & (cell < self.shape), axis=1)
            np.add.at(stops, pieces[tuple(cell[there].T)], own[there])
        values = np.linalg.eigvalsh(stops)
        firm = values[:, 0] > 1e-10 * np.maximum(values[:, -1], 1e-300)
        firm[0] = False
        return firm

    def _motions(self, nodes) -> np.ndarray:
        """Three translations and three rotations of nodes (n x 3 x 6), ``u = t + w x r``."""
        x = self.nodes[nodes] - np.asarray(self.origin) - 0.5 * np.asarray(self.size)
        x = x / max(self.size)
        motions = np.zeros((len(x), 3, 6))
        motions[:, [0, 1, 2], [0, 1, 2]] = 1.0
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            motions[:, i, 3 + j], motions[:, i, 3 + k] = x[:, k], -x[:, j]
        return motions

    @cached_property
    def free_motions(self) -> np.ndarray:
        """The motions as a rigid body that the supports leave free (6 x m: three translations and
        three rotations for each)."""
        nodes = np.flatnonzero(self.held.any(axis=1))
        held = self._motions(nodes) * self.held[nodes][..., None]
        values, ways = np.linalg.eigh(np.einsum("nia,nib->ab", held, held))
        return ways[:, values <= 1e-10 * values[-1]]

    def _check_held(self, loads) -> None:
        """Refuse the loads (n x 3 x cases) that push the part as a rigid body where its supports
        leave it free: nothing balances them."""
        if self.free_motions.size:
            pushed = np.einsum("nia,nic->ac", self._motions(slice(None)) @ self.free_motions, loads)
            if np.any(np.abs(pushed) > 1e-9 * np.abs(loads).sum(axis=(0, 1))):
                raise ValueError("the loads push the part where its supports leave it free: hold "
                                 "it along x, y and z, and against rotations")  # fmt: skip

    def _keep(self, condition: Condition, chosen) -> None:
        """The voxels behind the faces that bear a load or a mass, kept solid."""
        self.solid[tuple(self.face_cells[chosen].T)] = True
        self._bearing.append((condition, self.face_cells[chosen]))

    def _load(self, c: Condition, case: int) -> None:
        if c.kind == "gravity":
            a = np.asarray(c.value)
            self.accelerations[:, case] += a
            for value, link in self.carried:
                self.forces[..., case] += link.loads(value * a, self.n_nodes)
            return
        chosen = self._selected(c)
        self._keep(c, chosen)
        nodes, areas = self.faces[chosen], self._areas[chosen]
        if c.kind == "force" and c.at is not None:
            link = self._connection(c, chosen)
            self.forces[..., case] += link.loads(np.asarray(c.value), self.n_nodes)
            return
        if c.kind == "pressure":
            traction = -c.value * self._normals[chosen]
        else:
            traction = np.broadcast_to(np.asarray(c.value, dtype=float), (len(nodes), 3))
            if c.kind == "force":
                traction = traction / float(areas.sum())
            else:
                areas = self._drawn_areas(chosen)
        share = np.repeat((traction * areas[:, None] / 4.0)[:, None, :], 4, axis=1)
        np.add.at(self.forces[..., case], nodes, share)

    # -- the finite elements -----------------------------------------------------------------

    @cached_property
    def stiffness(self) -> GridStiffness:
        """The multigrid of its elements, of a factor to set (:meth:`solve` does)."""
        element = brick_stiffness(self.spacing, self.poisson, self.young)
        return GridStiffness(self.shape, element, self.held)

    @cached_property
    def element_mass(self) -> np.ndarray:
        """The consistent mass matrix of a voxel of the solid (8 x 8, for each component)."""
        line = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
        return self.density * self.voxel * np.kron(np.kron(line, line), line)

    def loads(self, weights) -> np.ndarray:
        """The nodal forces of the cases (n x 3 x c) for voxels of the density ``weights``
        (fractions of that of the solid)."""
        out = self.forces.copy()
        if self.density > 0 and np.any(self.accelerations):
            nodal = self.gather(np.asarray(weights, dtype=float)) * self.density * self.voxel
            out += nodal[:, None, None] * self.accelerations[None]
        return out

    def gather(self, values) -> np.ndarray:
        """The sum over the voxels around each node of an eighth of their ``values``."""
        grid = np.zeros(np.array(self.shape) + 1)
        values = np.asarray(values, dtype=float).reshape(self.shape) / 8.0
        for corner in CORNERS:
            place = tuple(slice(c, n + c) for c, n in zip(corner, self.shape, strict=True))
            grid[place] += values
        return grid.ravel()

    def spread(self, values) -> np.ndarray:
        """The mean over the nodes of each voxel of nodal ``values`` (the transpose of
        :meth:`gather`)."""
        grid = np.asarray(values, dtype=float).reshape(np.array(self.shape) + 1)
        out = np.zeros(self.shape)
        for corner in CORNERS:
            out += grid[tuple(slice(c, n + c) for c, n in zip(corner, self.shape, strict=True))]
        return (out / 8.0).ravel()

    def mass_product(self, weights, x) -> np.ndarray:
        """``M x`` (n x 3) for voxels of the density ``weights``, the carried masses
        included."""
        out = np.empty_like(x)
        _multiply_mass(self.shape, np.ascontiguousarray(weights, dtype=float).ravel(),
                       self.element_mass, x, out)  # fmt: skip
        for value, link in self.carried:
            out += link.loads(value * link.motion(x), self.n_nodes)
        return out

    @without_blas_threads
    def solve(self, scale, weights, *, modes: int = 0, start: SolidPartState | None = None,
              tolerance: float = 1e-8, mode_tolerance: float = 1e-8) -> SolidPartState:  # fmt: skip
        """The cases and the ``modes`` lowest modes of the part, whose voxels have ``scale``
        times the stiffness of the solid (or the matrices ``scale``, N x 24 x 24) and ``weights``
        times its density; ``start``: a :class:`SolidPartState` close to it, from which the
        iterations go on."""
        scale = np.asarray(scale, dtype=float)
        own = scale.shape == (self.n_elements, 24, 24)
        k = self.stiffness.update(scale if own else scale.ravel())
        weights = np.asarray(weights, dtype=float).ravel()
        if modes and not self.density > 0:
            raise ValueError("modes: the density of the part, also under a carried mass")
        if start is not None:  # nothing moves where there is no material
            there = k.stiff
            start = replace(start, displacements=start.displacements * there[:, None, None],
                            shapes=start.shapes * there[:, None, None])  # fmt: skip
        loads = np.where(self.held[..., None], 0.0, self.loads(weights))
        self._check_held(loads)
        u = np.zeros_like(loads)
        counts = []
        for c in range(loads.shape[2]):
            first = None if start is None else start.displacements[..., c]
            u[..., c] = k.solve(loads[..., c], first, tolerance=tolerance)
            counts.append(k.iterations)
        frequencies, shapes = np.zeros(0), np.zeros((self.n_nodes, 3, 0))
        info = {"cases": counts}
        if modes:
            frequencies, shapes, course = self._modes(k, weights, int(modes), start,
                                                      mode_tolerance)  # fmt: skip
            info["modes"] = course["iterations"]
        return SolidPartState(self, loads, u, np.einsum("nic,nic->c", loads, u), frequencies,
                              shapes, info)  # fmt: skip

    def _modes(self, k: GridStiffness, weights, count: int, start, tolerance: float):
        n = self.n_nodes
        free = k.free
        bare = free.any(axis=1) & ~k.stiff
        if any(bare[link.nodes].any() for _, link in self.carried):
            raise RuntimeError(
                "a mass on nodes without stiffness: does the material reach it? (in a "
                "design: more iterations, a finer grid, or a longer filter_radius)"
            )
        flat = max(self.spacing) / min(self.spacing)
        if flat <= FLAT or not k.factorize():
            tolerance /= min(flat, FLAT) ** 2  # (the cycles tell errors about that much too small)
            if flat > FLAT and start is None:  # (told once in a design)
                log.warning("the modes of voxels %.0f times wider than thick, on a grid too large "
                            "for its factors: their errors can be far larger than told",
                            flat)  # fmt: skip

        def columns(function, x):
            return np.stack([function(np.ascontiguousarray(c).reshape(n, 3)).ravel()
                             for c in x.T], axis=1)  # fmt: skip

        def mass(x):
            return columns(lambda c: np.where(free, self.mass_product(weights, c), 0.0), x)

        if start is not None and start.shapes.shape[2]:
            first = start.shapes.reshape(3 * n, -1)
        else:  # the answers to forces drawn on the nodes
            rng = np.random.default_rng(0)
            first = columns(k.precondition, mass(rng.standard_normal((3 * n, count + 2))))
        values, x, info = lowest_modes(lambda v: columns(k.product, v), mass, count,
                                       lambda r: k.precondition(r.reshape(n, 3)).ravel(),
                                       start=first, guard=2, tolerance=tolerance)  # fmt: skip
        return np.sqrt(np.maximum(values, 0.0)) / (2.0 * np.pi), x.reshape(n, 3, -1), info

    # -- the sensitivities -------------------------------------------------------------------

    def strain_energies(self, u, v=None) -> np.ndarray:
        """``uᵀ K_e v`` of each voxel of the solid (N, or N x m for n x 3 x m)."""
        return self.stiffness.energies(u, v)

    def mass_energies(self, u) -> np.ndarray:
        """``uᵀ M_e u`` of each voxel of the solid, for m fields (n x 3 x m -> N x m)."""
        out = np.empty((self.n_elements, u.shape[2]))
        element = np.kron(self.element_mass, np.eye(3))
        u = np.ascontiguousarray(u)
        _energies(self.shape, element, u, u, out)
        return out

    def image(self, values, name: str = "density"):
        """A field of the voxels as an image of the grid."""
        from morphogen.image import VoxelImage

        data = np.asarray(values, dtype=np.float32).reshape(self.shape)
        return VoxelImage(data, self.spacing, self.origin, name=name)
