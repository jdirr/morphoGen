"""The brackets of the Text-to-Structure Design Challenge of NASA Goddard
(https://github.com/nasa/T2S): their problems read (:func:`read_problem`) and designs
checked against the requirements that the rules can decide from a CAD file
(:func:`check_design`, ``morphogen t2s``).

A **problem** (``problem.json``, the Text-to-Structure format, its lengths in millimetres,
masses in kilograms and accelerations in g) gives the bolts that fix the bracket, the
components that it carries, each a point mass at its centre of gravity on a few bolts, the
material, the load factors, the limits and the volumes to keep out of (``obstacles.step``).
A bolt has a ``location``, the direction ``install_vector`` from its head to its thread and
a ``mount_type``: ``threaded``, the bracket is on the thread side of the location;
``clearance``, on the head side.

The **analysis** follows the conventions of the challenge (:mod:`morphogen.structures`, in
MPa, mm and tonnes, so that frequencies are in hertz): 10-node tetrahedra, no larger than
0.15 hole diameters around the bores of the fixed bolts; these bores held; each component
joined to the bores of its bolts by a connection that adds no stiffness
(:mod:`morphogen.structures.connections`); a static case per axis, the load factor acting on
the components and on the bracket; the natural frequencies with the same supports and masses.
The von Mises stress is that at the nodes, averaged over their elements, left out within 0.15
hole diameters of a fixed bore, where it grows with the refinement for ever.

The **requirements** checked, by their numbers in the rules:

``M1``
    the largest von Mises stress of each case times the safety factor below the yield
    strength;
``M2``, ``M3``
    the first natural frequency above its floor, the mass below its limit, where the problem
    gives them;
``M4``
    no material in the obstacles, nor behind a mounting slab (a prism 10 mm thick on whose
    face a bolt stands) within its outline: the volume of their intersections with the design,
    by the CAD kernel;
``M5``
    one solid, with a bore for every bolt: a cylinder on its axis at its location, between its
    nominal diameter and a loose fit;
``M6``
    the material of the problem: the one computed with;
``M8``
    a thread of 1.5 nominal diameters all around in a threaded bore, measured from where the
    bolt has entered the bracket on its whole turn; on a clearance bore a flat seat for the
    head of a socket head cap screw, square to the bolt, and nothing of the bracket in the way
    of the head and of its tool, straight above it (above the mating part for a threaded bore).

``M7``, that the part can be made by the method named, is left to the designer, and so is what
the rules ask of the design beside the bracket. The organizers check each submission with their
own model: a design with a margin smaller than the difference between two meshes or two codes
is at their mercy.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The acceleration of gravity of the challenge (mm/s²)
GRAVITY = 9806.65
#: The largest elements at the bores of the fixed bolts, and the distance to them within
#: which the stress is left out, in hole diameters
HOLE_SHARE = 0.15
#: The thickness of the slabs that stand for the mating surfaces (mm)
SLAB = 10.0
#: The length of full thread that a threaded bore needs, in nominal diameters
THREAD = 1.5
#: The volume of a design inside a zone to keep out of that is counted as contact (mm³)
TOUCH = 1e-2
_INCH = 25.4
#: The bolts, by size: the nominal diameter, the least holes of a normal and of a loose fit
#: (ASME B18.2.8) and the largest head of a socket head cap screw (ASME B18.3, ISO 4762), in mm;
#: None for those that these standards do not give (#12)
BOLTS = {
    **{size: tuple(None if d is None else round(d * _INCH, 6) for d in inches)
       for size, inches in {
           "#0": (0.060, 0.076, 0.094, 0.096),
           "#2": (0.086, 0.102, 0.116, 0.140),
           "#4": (0.112, 0.128, 0.144, 0.183),
           "#5": (0.125, 0.156, 0.172, 0.205),
           "#6": (0.138, 0.170, 0.185, 0.226),
           "#8": (0.164, 0.196, 0.213, 0.270),
           "#10": (0.190, 0.221, 0.238, 0.312),
           "#12": (0.216, None, None, None),
           "1/4": (0.250, 0.281, 0.297, 0.375),
           "5/16": (0.3125, 0.344, 0.359, 0.469),
           "3/8": (0.375, 0.406, 0.422, 0.562),
           "7/16": (0.4375, 0.469, 0.484, 0.656),
           "1/2": (0.500, 0.562, 0.609, 0.750),
       }.items()},
    "M2": (2.0, 2.4, 2.6, 3.8),
    "M2.5": (2.5, 2.9, 3.1, 4.5),
    "M3": (3.0, 3.4, 3.6, 5.5),
    "M4": (4.0, 4.5, 4.8, 7.0),
    "M5": (5.0, 5.5, 5.8, 8.5),
    "M6": (6.0, 6.6, 7.0, 10.0),
    "M8": (8.0, 9.0, 10.0, 13.0),
    "M10": (10.0, 11.0, 12.0, 16.0),
    "M12": (12.0, 13.5, 14.5, 18.0),
}  # fmt: skip


@dataclass(frozen=True)
class Fastener:
    """A bolt of a problem: its ``name``, its ``location``, the unit vector ``direction``
    from its head to its thread, whether it is ``threaded`` in the bracket (it passes
    through the bracket otherwise) and its ``size``."""

    name: str
    location: np.ndarray
    direction: np.ndarray
    threaded: bool
    size: str

    @property
    def nominal(self) -> float:
        return BOLTS[self.size][0]

    @property
    def hole(self) -> float:
        """The diameter of its hole in the bracket: nominal for a thread, a normal fit for a
        clearance."""
        return BOLTS[self.size][0 if self.threaded else 1]

    @property
    def head(self) -> float | None:
        """The diameter of its head (None for a size whose head is not known)."""
        return BOLTS[self.size][3]

    @property
    def side(self) -> np.ndarray:
        """The unit vector from its location into the bracket."""
        return self.direction if self.threaded else -self.direction


@dataclass(frozen=True)
class Component:
    """What a bracket carries: its ``name``, its ``mass`` (kg), its centre of gravity
    (``position``) and the ``fasteners`` that hold it."""

    name: str
    mass: float
    position: np.ndarray
    fasteners: tuple[Fastener, ...]


@dataclass(frozen=True)
class BracketProblem:
    """A problem of the challenge (:func:`read_problem`; lengths in mm, masses in kg,
    stresses in MPa): the bolts that fix the bracket (``fixed``), the ``components`` that it
    carries, the ``material`` (``young``, ``poisson``, ``density`` in kg/m³, ``strength``), the
    load ``factors`` along x, y and z (g), the ``safety`` factor, the floor of the first
    frequency (``min_frequency``, Hz) and the largest mass (``max_mass``), None without one,
    the ``objective`` and the file of the ``obstacles`` (None without one)."""

    id: str
    version: str
    fixed: tuple[Fastener, ...]
    components: tuple[Component, ...]
    material: dict
    factors: np.ndarray
    safety: float
    min_frequency: float | None
    max_mass: float | None
    objective: str
    obstacles: Path | None

    @property
    def fasteners(self) -> tuple[Fastener, ...]:
        """All the bolts, those that fix the bracket first."""
        return self.fixed + tuple(f for c in self.components for f in c.fasteners)

    @property
    def allowed_stress(self) -> float:
        return self.material["strength"] / self.safety

    def effective_material(self):
        """Its material in the units of the analysis (MPa, t/mm³)."""
        from morphogen.structures.material import EffectiveMaterial

        m = self.material
        return EffectiveMaterial.isotropic(m["young"], m["poisson"], name=m["name"],
                                           density=m["density"] * 1e-12)  # fmt: skip

    def summary(self) -> dict:
        def bolt(f):
            return {"name": f.name, "size": f.size, "threaded": f.threaded, "hole": f.hole,
                    "location": f.location.tolist(), "side": f.side.tolist()}  # fmt: skip

        return {
            "id": self.id,
            "version": self.version,
            "objective": self.objective,
            "material": dict(self.material),
            "load_factors": self.factors.tolist(),
            "allowed_stress": self.allowed_stress,
            "min_frequency": self.min_frequency,
            "max_mass": self.max_mass,
            "fixed": [bolt(f) for f in self.fixed],
            "components": [{"name": c.name, "mass": c.mass, "position": c.position.tolist(),
                            "fasteners": [bolt(f) for f in c.fasteners]}
                           for c in self.components],
            "obstacles": None if self.obstacles is None else str(self.obstacles),
        }  # fmt: skip


def _vector(spec, where: str) -> np.ndarray:
    try:
        v = np.array([float(spec[k]) for k in "xyz"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{where}: its x, y and z") from None
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{where}: finite numbers")
    return v


def _fastener(spec: dict) -> Fastener:
    name = str(spec.get("name", ""))
    direction = _vector(spec.get("install_vector"), f"{name}: install_vector")
    length = float(np.linalg.norm(direction))
    size = str((spec.get("bolt_spec") or {}).get("size", "")).strip()
    if not length > 0.0:
        raise ValueError(f"{name}: install_vector: a nonzero vector")
    if size not in BOLTS:
        raise ValueError(f"{name}: a bolt of size {', '.join(BOLTS)}, not {size!r}")
    if spec.get("mount_type") not in ("threaded", "clearance"):
        raise ValueError(f"{name}: mount_type threaded or clearance")
    if spec["mount_type"] == "clearance" and BOLTS[size][1] is None:
        raise ValueError(f"{name}: no clearance hole is known for a bolt of size {size}")
    return Fastener(name, _vector(spec.get("location (mm)"), f"{name}: location (mm)"),
                    direction / length, spec["mount_type"] == "threaded", size)  # fmt: skip


def read_problem(path) -> BracketProblem:
    """A problem of the challenge (see the module) from its ``problem.json``, or from the
    folder that holds it."""
    path = Path(path)
    if path.is_dir():
        path = path / "problem.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        geometry, given = data["geometry"], data["material"]
        limits = data.get("design_constraints") or {}
        fixed = tuple(_fastener(f) for f in geometry["fixed_fasteners"])
        components = tuple(
            Component(str(c.get("load_name", "")), float(c["load_mass (kg)"]),
                      _vector(c["load_location (mm)"], "load_location (mm)"),
                      tuple(_fastener(f) for f in c["load_fasteners"]))
            for c in geometry["loading_interfaces"])  # fmt: skip
        material = {
            "name": str(given.get("name", "material")),
            "young": float(given["modulus_of_elasticity (MPa)"]),
            "poisson": float(given["poisson_ratio"]),
            "density": float(given["density (kg/m^3)"]),
            "strength": float(given["yield_strength (MPa)"]),
        }
        factors = _vector(data["load_factors (g)"], "load_factors (g)")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: not a problem of the challenge ({exc!r} missing)") from None
    files = [o["file"] for o in geometry.get("obstacles") or [] if o.get("type") == "step"]
    if len(files) > 1 or any(o.get("type") != "step" for o in geometry.get("obstacles") or []):
        raise ValueError(f"{path}: obstacles: one STEP file")
    if not fixed or not components:
        raise ValueError(f"{path}: bolts that fix the bracket, and a component that it carries")

    def limit(key):
        return None if limits.get(key) is None else float(limits[key])

    return BracketProblem(
        id=str(data.get("bracket_id", path.parent.name)),
        version=str(data.get("schema_version", "")),
        fixed=fixed,
        components=components,
        material=material,
        factors=factors,
        safety=float(limits.get("safety_factor", 1.0)),
        min_frequency=limit("min_natural_frequency (Hz)"),
        max_mass=limit("max_mass (kg)"),
        objective=str(data.get("optimization_criteria", "")),
        obstacles=path.parent / files[0] if files else None,
    )


# -- the bores of a design ------------------------------------------------------------------------


@dataclass
class Bore:
    """The hole of a design on the axis of a bolt: its ``diameter``, its CAD ``faces`` and,
    at angles around the axis, where it begins and ends along it (``start``, ``stop``: the
    distances from the location of the bolt into the bracket) and the length of its wall
    between the last beginning and the first end (``wall``)."""

    diameter: float
    faces: tuple[int, ...]
    start: np.ndarray = field(repr=False)
    stop: np.ndarray = field(repr=False)
    wall: np.ndarray = field(repr=False)

    @property
    def depth(self) -> float:
        """The length along which its wall is whole all around."""
        return float(self.wall.min())


def _generators(angle: np.ndarray, along: np.ndarray, count: int = 90) -> tuple:
    """The parts of ``count`` generators of a cylinder that lie in its triangles, given by
    the angles and the positions along the axis of their corners (m x 3): their bounds
    (m x count), NaN where a generator misses a triangle."""
    turn = 2.0 * np.pi
    first = angle[:, :1]
    angle = first + (angle - first + np.pi) % turn - np.pi  # each triangle in one piece
    low = angle.min(axis=1, keepdims=True)
    at = low + (turn * (np.arange(count) + 0.377) / count - low) % turn  # (m x count)
    bounds = np.full((2, *at.shape), np.nan)
    for i in range(3):
        a, b = angle[:, i, None], angle[:, (i + 1) % 3, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (at - a) / (b - a)
            s = along[:, i, None] + t * (along[:, (i + 1) % 3] - along[:, i])[:, None]
        s = np.where((t >= 0.0) & (t <= 1.0), s, np.nan)
        bounds[0], bounds[1] = np.fmin(bounds[0], s), np.fmax(bounds[1], s)
    return bounds[0], bounds[1]


def _whole_length(low: np.ndarray, high: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """The length of the union of intervals (m x count) between two bounds, for each of the
    ``count`` generators."""
    out = np.zeros(low.shape[1])
    for k in range(low.shape[1]):
        own = ~np.isnan(low[:, k])
        a = np.clip(low[own, k], lower, upper)
        b = np.clip(high[own, k], lower, upper)
        order = np.argsort(a)
        reached = lower
        for i in order:
            out[k] += max(b[i] - max(a[i], reached), 0.0)
            reached = max(reached, b[i])
    return out


def find_bore(body, fastener: Fastener) -> Bore | None:
    """The bore of a design (:class:`~morphogen.io.cad.CadBody`, in millimetres) for a bolt:
    the faces of a cylinder on its axis, hollow, between its nominal diameter and a loose fit,
    nearest to its location (within five diameters); None without one."""
    v = np.asarray(body.surface.vertices)[np.asarray(body.surface.faces)] - fastener.location
    axis = fastener.side
    along = v @ axis
    radial = v - along[..., None] * axis
    radius = np.linalg.norm(radial, axis=2)
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    outward = np.einsum("ij,ij->i", normal, radial.mean(axis=1))
    nominal, _, loose, _ = BOLTS[fastener.size]
    loose = loose or nominal
    # of each face: its mean radius, the largest distance to it, and whether it is hollow
    ids, which = np.unique(body.face_ids, return_inverse=True)
    mean = np.bincount(which, radius.mean(axis=1)) / np.bincount(which)
    away = np.zeros(len(ids))
    np.maximum.at(away, which, np.abs(radius - mean[which, None]).max(axis=1))
    round_ = (away <= 2e-3 * mean + 1e-3) & (np.bincount(which, outward) < 0.0)
    fits = (0.995 * nominal <= 2.0 * mean) & (2.0 * mean <= 1.01 * loose)
    near = []
    for k in np.flatnonzero(round_ & fits & np.isin(ids, body.boundary_faces)):
        own = which == k
        low, high = float(along[own].min()), float(along[own].max())
        near.append((max(low, -high, 0.0), low, high, float(mean[k]), int(ids[k])))
    if not near or min(near)[0] > 5.0 * nominal:
        return None
    _, low, high, r, face = min(near)
    faces, slack = {face}, 0.05 * nominal
    grown = True
    while grown:  # the other faces of the same cylinder that touch it
        grown = False
        for _, a, b, other, k in near:
            if k not in faces and abs(other - r) <= 2e-3 * r and a <= high + slack and (
                b >= low - slack
            ):  # fmt: skip
                faces.add(k)
                low, high, grown = min(low, a), max(high, b), True
    own = np.isin(body.face_ids, list(faces))
    e1 = np.linalg.svd(axis[None])[2][1]
    angle = np.arctan2(radial[own] @ np.cross(axis, e1), radial[own] @ e1)
    lows, highs = _generators(angle, along[own])
    if np.any(np.all(np.isnan(lows), axis=0)):  # not closed around the bolt: a notch
        return None
    start, stop = np.nanmin(lows, axis=0), np.nanmax(highs, axis=0)
    wall = _whole_length(lows, highs, float(start.max()), float(stop.min()))
    return Bore(2.0 * r, tuple(sorted(faces)), start, stop, wall)


# -- what a design touches ------------------------------------------------------------------------


def _slab_faces(gmsh, solids, fasteners) -> list[tuple[int, int, np.ndarray]]:
    """The mounting slabs among the obstacles (prisms :data:`SLAB` thick on whose face a bolt
    stands): the solid, that face and the unit vector from it into the slab."""
    occ, out, seen = gmsh.model.occ, [], set()
    for _, solid in solids:
        volume = occ.getMass(3, solid)
        planes = []
        for _, s in gmsh.model.getBoundary([(3, solid)], oriented=False):
            if gmsh.model.getType(2, s) == "Plane":
                low, _ = gmsh.model.getParametrizationBounds(2, s)
                normal = np.asarray(gmsh.model.getNormal(s, low))
                planes.append((s, occ.getMass(2, s), np.array(occ.getCenterOfMass(2, s)), normal))
        for s, area, centre, normal in planes:
            if s in seen or abs(volume - area * SLAB) > 1e-4 * volume:
                continue
            for f in fasteners:
                back = -f.side
                above = float((f.location - centre) @ back)  # 0 on the face, > 0 in the slab
                if abs(normal @ back) < 1.0 - 1e-6 or not -0.5 <= above < 0.5 * SLAB:
                    continue
                far = any(abs((c - centre) @ back - SLAB) < 1e-3 and abs(a - area) < 1e-4 * area
                          for _, a, c, _ in planes)  # fmt: skip
                if far and gmsh.model.isInside(2, s, (f.location - above * back).tolist()):
                    out.append((solid, s, back))
                    seen.add(s)
                    break
    return out


def _contacts(problem: BracketProblem, body, bores: dict) -> dict:
    """The volumes of the design in each obstacle (``obstacles``), behind each slab
    (``behind``) and in the way of each bolt (``path``), and the share of the seat of the head
    of each clearance bolt on flat material (``seat``)."""
    from morphogen.io.cad import _import, _open_cad, _session

    out = {"obstacles": [], "behind": [], "path": {}, "seat": {}}
    with _session("morphogen_t2s") as session:
        gmsh = session.gmsh
        occ = gmsh.model.occ
        if _open_cad(session, body.path, "millimeter", body.options["file_unit"])["scale"] != 1.0:
            raise ValueError("a design written in millimetres")
        part = gmsh.model.getEntities(3)
        lower, upper = body.bounds
        reach = float(np.linalg.norm(upper - lower))

        def common(tools, keep=False) -> float:
            shared, _ = occ.intersect(part, tools, removeObject=False, removeTool=not keep)
            # (what is shared stays in the session, where nothing meets it: to take it out, its
            # faces and edges are looked for in all of the design, minutes for thousands of faces)
            return float(sum(occ.getMass(*e) for e in shared if e[0] == 3))

        def cylinder(f, radius, start, stop):
            base = f.location + start * f.side
            return [(3, occ.addCylinder(*base, *((stop - start) * f.side), radius))]

        if problem.obstacles is not None:
            solids = [e for e in _import(session, problem.obstacles, "MM") if e[0] == 3]
            occ.synchronize()
            slabs = _slab_faces(gmsh, solids, problem.fasteners)
            for solid in solids:
                out["obstacles"].append(common([solid], keep=True))
            for solid, face, back in slabs:
                made = occ.extrude(occ.copy([(2, face)]), *((SLAB + reach) * back))
                inside = common([e for e in made if e[0] == 3])
                own = out["obstacles"][solids.index((3, solid))]
                out["behind"].append(max(inside - own, 0.0))
        for f in problem.fasteners:
            bore = bores.get(f.name)
            if bore is None or f.head is None:
                continue
            if f.threaded:  # the head comes through the mating part
                out["path"][f.name] = common(cylinder(f, 0.5 * f.head, -reach, -f.nominal))
                continue
            seat, layer = float(bore.stop.min()), 0.02 * f.nominal
            out["path"][f.name] = common(cylinder(f, 0.5 * f.head, seat, seat + reach))
            under = common(cylinder(f, 0.5 * f.head, seat - layer, seat))
            ring = 0.25 * np.pi * (f.head**2 - bore.diameter**2) * layer
            out["seat"][f.name] = under / ring
    return out


# -- the part to design ---------------------------------------------------------------------------


def _lengths(bolts, depth) -> dict:
    """The length of the boss of each bolt: ``depth`` (a number, or a mapping of some names), or 3
    nominal diameters."""
    given = depth if isinstance(depth, dict) else {}
    if unknown := sorted(set(given) - {f.name for f in bolts}):
        raise ValueError(f"depth: no bolt named {', '.join(unknown)}")
    return {f.name: float(given.get(f.name, 3.0 * f.nominal if depth is None or given else depth))
            for f in bolts}  # fmt: skip


def bolt_forces(problem: BracketProblem, depth=None) -> dict[str, dict[str, np.ndarray]]:
    """The force (N) that each bolt of the components puts on its bore in each load case, by the
    names of the cases and of the bolts: the share that the connection of the rules gives it, which
    depends on the places and the lengths of the bores (``depth``, as :func:`design_part`) and not
    on the shape of the bracket. The moment about the middle of a bore is left out: it is that of
    the force times a few hundredths of a millimetre when the bolts are far apart."""
    long = _lengths(problem.fasteners, depth)
    out: dict = {}
    for a, (name, factor) in enumerate(zip("xyz", problem.factors, strict=True)):
        if not factor:
            continue
        found = out[name] = {}
        for c in problem.components:
            radius = np.array([0.5 * f.hole for f in c.fasteners])
            length = np.array([long[f.name] for f in c.fasteners])
            axes = np.array([f.side for f in c.fasteners])
            area = radius * length
            middle = np.array([f.location for f in c.fasteners]) + 0.5 * length[:, None] * axes
            centre = area @ middle / area.sum()
            arm = middle - centre
            across = 0.5 * radius**2 + length**2 / 12.0  # the inertia of a cylinder, by its area
            own = across + (arm**2).sum(axis=1)
            inertia = (area @ own) * np.eye(3) - np.einsum("k,ki,kj->ij", area, arm, arm)
            inertia += np.einsum("k,ki,kj->ij", area * (radius**2 - across), axes, axes)
            force = c.mass * factor * GRAVITY * 1e-3 * np.eye(3)[a]
            turn = np.linalg.solve(inertia, np.cross(c.position - centre, force))
            shares = area[:, None] * (force / area.sum() + np.cross(turn, arm))
            for f, share in zip(c.fasteners, shares, strict=True):
                found[f.name] = found.get(f.name, 0.0) + share
    return out


def design_part(
    problem: BracketProblem,
    voxel: float,
    *,
    margin: float = 10.0,
    lower=None,
    upper=None,
    depth=None,
    wall: float = 0.4,
    thread_wall: float | None = None,
    runout: float = 0.0,
    fillet: float = 0.0,
    loads: bool = True,
    only=None,
    zones=(),
):
    """The part to design for a problem (:class:`~morphogen.optimization.stiffness_parts.
    StiffnessPart`, in MPa, mm and t/mm³): a box of voxels of about ``voxel``, that holds the
    bolts with a ``margin`` around them, up to the planes on which they are mounted (or from the
    corner ``lower`` to ``upper``, None for the axes left to it).

    Each bolt has its boss, always solid, of the radius of its head plus ``wall``, over a length
    ``depth`` from its location (a number, or a mapping of the names of the bolts; by default 3
    nominal diameters), and its bore, never solid; the way of the heads and of their tools beyond
    the bosses of the bolts that pass through, the ``obstacles`` and what lies behind the planes of
    the bolts are not to design either; ``zones`` adds others. The bores of the bolts that fix it
    are held, each component is a mass on its own bolts, and the three load cases (x, y, z) are
    its weight times the factors of the problem (left out when ``loads`` is false).
    ``thread_wall``: the least thickness around a threaded bore, in the place of the width of its
    head; ``runout``: how much deeper than its boss its bore goes, for the end of the tap.
    ``fillet``: the radius of the one left around the seat of each head, by a way wider by as
    much, whose edge is round.

    ``only``, the names of some of the bolts: the part of the bracket that joins these alone, such
    as a tab between a screw and a bore of the component beside it. Its loads are the forces that
    the bores bear (:func:`bolt_forces`, whose shares follow the ``depth`` of all of them), and it
    carries no mass: a limit on its frequency would mean nothing."""
    from morphogen.optimization.stiffness_parts import StiffnessPart

    bolts = problem.fasteners
    long_of = _lengths(bolts, depth)
    if only is not None:
        if unknown := sorted(set(only) - {f.name for f in bolts}):
            raise ValueError(f"only: no bolt named {', '.join(unknown)}")
        if not loads:
            raise ValueError("only: with the loads, the forces that its bores bear")
        bolts = [f for f in bolts if f.name in only]
        if not any(f in problem.fixed for f in bolts) or all(f in problem.fixed for f in bolts):
            raise ValueError("only: a bolt that fixes the bracket and one of a component at least")
    places = np.array([f.location for f in bolts])
    low, high = places.min(axis=0) - margin, places.max(axis=0) + margin
    planes = []
    for f in bolts:  # the bracket is on one side of the plane on which each is mounted
        axis = int(np.argmax(np.abs(f.side)))
        if abs(f.side[axis]) < 1.0 - 1e-9:
            planes.append({"type": "void", "beyond": {"point": f.location.tolist(),
                                                      "normal": (-f.side).tolist()}})  # fmt: skip
        elif f.side[axis] > 0:
            low[axis] = max(low[axis], f.location[axis])
        else:
            high[axis] = min(high[axis], f.location[axis])
    for given, corner in ((lower, low), (upper, high)):
        if given is not None:
            for a, value in enumerate(given):
                corner[a] = corner[a] if value is None else float(value)
    if not np.all(high - low > 0):
        raise ValueError(f"the planes of the bolts leave no box from {low.tolist()} to "
                         f"{high.tolist()} (mm): give its corners, lower and upper")  # fmt: skip
    reach = float(np.linalg.norm(high - low)) + 1.0
    solid, void = [], []
    for f in bolts:
        long = long_of[f.name]
        # (the largest heads of these screws are 1.5 diameters wide)
        axis = {"center": f.location.tolist(), "axis": f.side.tolist()}
        wide = {**axis, "radius": 0.5 * (f.head or 1.5 * f.nominal) + wall}
        if f.threaded and thread_wall is not None:
            wide["radius"] = 0.5 * f.hole + thread_wall
        solid.append({"type": "solid", "name": f"boss {f.name}",
                      "cylinder": {**wide, "from": 0.0, "to": long}})  # fmt: skip
        if not f.threaded:
            way = {**wide, "from": long}
            if fillet:
                way.update(radius=wide["radius"] + float(fillet), round=float(fillet))
            else:
                way["to"] = long + reach
            void.append({"type": "void", "name": f"path {f.name}", "cylinder": way})
        void.append({"type": "void", "name": f.name,
                     "cylinder": {**axis, "radius": 0.5 * f.hole, "from": -reach,
                                  "to": long + (runout if f.threaded else 0.0)}})  # fmt: skip
    if problem.obstacles is not None:
        void.insert(0, {"type": "void", "name": "obstacles", "file": str(problem.obstacles)})
    held = [f.name for f in problem.fixed if f in bolts]
    conditions = [{"type": "fixed", "name": "bolts", "names": held}]
    for c in problem.components if only is None else ():
        own = [f.name for f in c.fasteners]
        conditions.append({"type": "mass", "name": c.name, "value": c.mass * 1e-3,
                           "at": c.position.tolist(), "names": own})  # fmt: skip
    cases = {name: [{"type": "gravity", "value": (GRAVITY * factor * np.eye(3)[a]).tolist()}]
             for a, (name, factor) in enumerate(zip("xyz", problem.factors, strict=True))
             if factor}  # fmt: skip
    if only is not None:
        for name, forces in bolt_forces(problem, depth).items():
            cases[name] += [{"type": "force", "name": k, "names": [k], "value": v.tolist()}
                            for k, v in forces.items() if k in only]  # fmt: skip
    m = problem.material
    size = high - low
    shape = np.maximum(np.round(size / float(voxel)), 1).astype(int)
    return StiffnessPart(size, shape, conditions, young=m["young"], poisson=m["poisson"],
                         density=m["density"] * 1e-12, cases=cases if loads else None,
                         zones=[*zones, *solid, *planes, *void], origin=low)  # fmt: skip


# -- the check of a design ------------------------------------------------------------------------


@dataclass
class DesignCheck:
    """A design checked against a problem (:func:`check_design`): the ``requirements`` (by
    their numbers in the rules: ``passed``, None for what was not checked, and ``text``, the
    numbers behind it), its ``mass`` (kg), its natural ``frequencies`` (Hz), the largest von
    Mises ``stresses`` of the load cases (MPa, by axis), the points where they are
    (``places``), the ``bores`` of the bolts, the ``contacts`` with what is around it and the
    course of the computation (``info``). ``modes`` and ``fields`` (the displacements and the
    von Mises stresses at the nodes, by load case) are the fields of the analysis."""

    problem: BracketProblem
    path: Path
    requirements: dict
    mass: float
    frequencies: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stresses: dict = field(default_factory=dict)
    places: dict = field(default_factory=dict)
    bores: dict = field(default_factory=dict)
    contacts: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    modes: object = field(default=None, repr=False)
    fields: dict = field(default_factory=dict, repr=False)

    @property
    def passed(self) -> bool:
        """Whether every requirement that was checked is met."""
        return all(r["passed"] is not False for r in self.requirements.values())

    @property
    def score(self) -> float:
        """What the problem ranks by: the mass (kg, lower is better) or the first frequency
        (Hz, higher is better)."""
        if self.problem.objective == "maximize_stiffness":
            return float(self.frequencies[0]) if len(self.frequencies) else float("nan")
        return self.mass

    def summary(self) -> dict:
        return {
            "problem": self.problem.id,
            "version": self.problem.version,
            "design": str(self.path),
            "passed": self.passed,
            "requirements": self.requirements,
            "objective": self.problem.objective,
            "mass": self.mass,
            "frequencies": np.asarray(self.frequencies).tolist(),
            "stresses": self.stresses,
            "places": self.places,
            "bores": {k: None if b is None else {
                "diameter": b.diameter, "depth": b.depth, "faces": list(b.faces),
                "start": [float(b.start.min()), float(b.start.max())],
                "stop": [float(b.stop.min()), float(b.stop.max())]}
                for k, b in self.bores.items()},
            "contacts": self.contacts,
            "info": self.info,
        }  # fmt: skip

    def write(self, directory, **submission) -> list[Path]:
        """The files of the check in a folder: ``check.json`` (:meth:`summary`) and, with the
        analysis, ``results.json`` (:meth:`results`, given ``submission``) and ``fields.vtu``
        for ParaView (the mesh, the displacements and von Mises stresses of the load cases,
        the modes)."""
        from morphogen.io.meshes import write_vtu_tet

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        contents = {"check.json": self.summary()}
        if self.modes is not None:
            contents["results.json"] = self.results(**submission)
        paths = []
        for name, data in contents.items():
            paths.append(directory / name)
            text = json.dumps(data, indent=2, ensure_ascii=False)
            paths[-1].write_text(text + "\n", encoding="utf-8")
        if self.modes is not None:
            data = {**self.fields, **self.modes.point_data()}
            mesh = self.modes.problem.mesh
            paths.append(write_vtu_tet(directory / "fields.vtu", mesh, point_data=data))
        return paths

    def results(self, *, team: str = "", method: str = "", category: str = "",
                tool: str = "morphoGen") -> dict:  # fmt: skip
        """The ``results.json`` of a submission: the numbers of the check, and the ``team``,
        the manufacturing ``method`` and the ``category`` of the method of design, which the
        rules ask for."""
        return {
            "case": self.problem.id,
            "dataset_version": f"v{self.problem.version}",
            "team": team,
            "geometry_file": Path(self.path).name,
            "mass (kg)": round(self.mass, 6),
            "first_natural_frequency (Hz)": round(float(self.frequencies[0]), 2),
            "max_von_mises (MPa)": {k: round(v, 2) for k, v in self.stresses.items()},
            "manufacturing_method": method,
            "method_category": category,
            "tool_or_model": tool,
            "verified": False,
        }


def bracket_model(problem: BracketProblem, body, bores: dict, *, size: float | None = None,
                  order: int = 2, loading_size: float | None = None):  # fmt: skip
    """The :class:`~morphogen.structures.problem.StructuralProblem` of a design with the
    conventions of the challenge: its mesh (``size``: the largest elements, by default a
    fifteenth of the diagonal of its box; at the fixed bores :data:`HOLE_SHARE` hole
    diameters, at the others ``loading_size`` diameters, by default the same), the bores of
    the fixed bolts held and the components on the bores of their bolts."""
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed, mass
    from morphogen.structures.problem import StructuralProblem

    held = {f.name for f in problem.fixed}
    share = HOLE_SHARE if loading_size is None else float(loading_size)
    sizes = [(b.faces, (HOLE_SHARE if name in held else share) * b.diameter)
             for name, b in bores.items()]  # fmt: skip
    if size is None:
        size = float(np.linalg.norm(body.size)) / 15.0
    cad = mesh_cad(body, size=size, order=order, sizes=sizes)
    supports = sorted({k for f in problem.fixed for k in bores[f.name].faces})
    conditions = [fixed({"faces": supports}, name="fixed bolts")]
    for i, c in enumerate(problem.components):
        faces = sorted({k for f in c.fasteners for k in bores[f.name].faces})
        conditions.append(mass({"faces": faces}, c.mass * 1e-3, c.position.tolist(),
                               name=f"component {i + 1}"))  # fmt: skip
    return StructuralProblem(cad, problem.effective_material(), conditions)


def _static_cases(problem: BracketProblem, model, bores: dict, solver: str) -> tuple:
    """The largest stresses of the load cases, their places and their fields, and the
    solver of the stiffness (for the modes)."""
    from morphogen.structures.conditions import gravity
    from morphogen.structures.material import von_mises
    from morphogen.structures.problem import StructuralResult

    values, _ = model.prescribed()
    free = np.flatnonzero(np.isnan(values))
    factor = model._solver(model.stiffness()[free][:, free], free, solver, 1e-9)
    nodes = model.mesh.nodes
    counted = np.ones(len(nodes), dtype=bool)
    for f in problem.fixed:  # not within a share of the diameter of a fixed bore
        bore = bores[f.name]
        x = nodes - f.location
        along = x @ f.side
        radial = np.linalg.norm(x - along[:, None] * f.side, axis=1) - 0.5 * bore.diameter
        beyond = np.maximum(np.maximum(bore.start.min() - along, along - bore.stop.max()), 0.0)
        counted &= np.hypot(radial, beyond) > HOLE_SHARE * bore.diameter * (1.0 + 1e-9)
    stresses, places, fields = {}, {}, {}
    for k, axis in enumerate("xyz"):
        if problem.factors[k] == 0.0:
            continue
        load = model.condition_loads(
            gravity((problem.factors[k] * GRAVITY * np.eye(3)[k]).tolist())
        )
        u = np.zeros(model.n_dofs)
        u[free] = factor.solve(np.asarray(load).ravel()[free])[0]
        result = StructuralResult(problem=model, displacement=u.reshape(-1, 3), strain=None,
                                  stress=None, von_mises=None, energy=None)  # fmt: skip
        nodal = von_mises(result.nodal_stresses())
        fields[f"displacement_{axis}"], fields[f"von_mises_{axis}"] = result.displacement, nodal
        nodal = np.where(counted, nodal, 0.0)
        stresses[axis] = float(nodal.max())
        places[axis] = nodes[int(nodal.argmax())].tolist()
    return stresses, places, fields, factor


def _requirement(passed, text: str) -> dict:
    return {"passed": None if passed is None else bool(passed), "text": text}


def _geometry_requirements(problem, body, bores, contacts) -> dict:
    """M4, M5 and M8 from the bores and the volumes."""
    out = {}
    inside, behind = sum(contacts["obstacles"]), sum(contacts["behind"])
    text = f"{inside:.3g} mm³ in the obstacles, {behind:.3g} mm³ behind the mounting slabs"
    if problem.obstacles is None:
        out["M4"] = _requirement(None, "no obstacle in the problem")
    else:
        out["M4"] = _requirement(max(inside, behind) <= TOUCH, text)
    missing = [f.name for f in problem.fasteners if bores[f.name] is None]
    solids = len(body.solids)
    text = "a bore for each bolt" if not missing else f"no bore for {', '.join(missing)}"
    text += ", in one solid" if solids == 1 else f", {solids} solids"
    out["M5"] = _requirement(not missing and solids == 1, text)
    faults, unknown = [], []
    for f in problem.fasteners:
        bore = bores[f.name]
        if bore is None:
            faults.append(f"{f.name}: no bore")
            continue
        if f.threaded and bore.depth < THREAD * f.nominal * (1.0 - 1e-3):
            faults.append(f"{f.name}: {bore.depth:.2f} mm of thread, "
                          f"{THREAD * f.nominal:.2f} needed")  # fmt: skip
        if f.head is None:
            unknown.append(f.name)
            continue
        if not f.threaded and contacts["seat"][f.name] < 0.99:
            faults.append(f"{f.name}: a flat seat under {contacts['seat'][f.name]:.0%} of the head")
        if contacts["path"][f.name] > TOUCH:
            faults.append(f"{f.name}: {contacts['path'][f.name]:.3g} mm³ in the way of the head")
    text = "; ".join(faults) if faults else "threads long enough, heads seated and free to enter"
    if unknown:
        text += f"; the way of the heads not checked for {', '.join(unknown)}"
    out["M8"] = _requirement(not faults, text)
    return out


def check_design(problem, design, *, size: float | None = None, order: int = 2,
                 loading_size: float | None = None, solver: str = "auto",
                 modes: int = 3, analysis: bool = True) -> DesignCheck:  # fmt: skip
    """A design (a STEP file in the frame of the problem, or the
    :class:`~morphogen.io.cad.CadBody` of one) checked against a ``problem``
    (:class:`BracketProblem`, or its file; see the module): a :class:`DesignCheck`.
    ``size``, ``order`` and ``loading_size`` set the mesh (:func:`bracket_model`), ``solver``
    the linear solver, ``modes`` the number of natural frequencies; ``analysis``: false for
    the geometry and the mass only."""
    from morphogen.io.cad import CadBody, read_cad
    from morphogen.structures.vibration import natural_modes

    started = time.perf_counter()
    if not isinstance(problem, BracketProblem):
        problem = read_problem(problem)
    body = design if isinstance(design, CadBody) else read_cad(design, unit="millimeter")
    if body.unit != "millimeter" or body.kind != "brep":
        raise ValueError("a design in millimetres, from a STEP, IGES or BREP file")
    bores = {f.name: find_bore(body, f) for f in problem.fasteners}
    if len(bores) != len(problem.fasteners):
        raise ValueError("bolts of one name")
    contacts = _contacts(problem, body, bores)
    found = _geometry_requirements(problem, body, bores, contacts)
    weight = body.volume * problem.material["density"] * 1e-9
    out = DesignCheck(problem=problem, path=Path(body.source or body.path), requirements={},
                      mass=weight, bores=bores, contacts=contacts,
                      info={"geometry_s": round(time.perf_counter() - started, 3)})  # fmt: skip
    if problem.max_mass is not None:
        found["M3"] = _requirement(weight <= problem.max_mass,
                                   f"{weight:.4g} kg for at most {problem.max_mass:g}")  # fmt: skip
    if analysis and found["M5"]["passed"]:
        model = bracket_model(problem, body, bores, size=size, order=order,
                              loading_size=loading_size)  # fmt: skip
        stresses, places, fields, factor = _static_cases(problem, model, bores, solver)
        natural = natural_modes(model, modes, factor=factor)
        out.stresses, out.places, out.fields = stresses, places, fields
        out.modes, out.frequencies = natural, natural.frequencies
        out.info.update(nodes=model.mesh.n_nodes, elements=model.mesh.n_elements,
                        solver=factor.method,
                        total_s=round(time.perf_counter() - started, 3))  # fmt: skip
        worst = max(stresses.values(), default=0.0)
        found["M1"] = _requirement(
            worst < problem.allowed_stress,
            f"{worst:.4g} MPa ({', '.join(f'{k} {v:.4g}' for k, v in stresses.items())}) "
            f"below {problem.allowed_stress:.4g}")  # fmt: skip
        first = float(natural.frequencies[0])
        floor = problem.min_frequency
        found["M2"] = (_requirement(None, f"{first:.4g} Hz, no floor") if floor is None else
                       _requirement(first >= floor, f"{first:.4g} Hz above {floor:g}"))  # fmt: skip
        found["M6"] = _requirement(True, problem.material["name"])
    else:
        text = "not computed" if not analysis else "not computed: a bore is missing"
        for key in ("M1", "M2"):
            found[key] = _requirement(None, text)
    out.requirements = {k: found[k] for k in sorted(found)}
    return out


__all__ = [
    "BOLTS",
    "GRAVITY",
    "HOLE_SHARE",
    "SLAB",
    "THREAD",
    "TOUCH",
    "Bore",
    "BracketProblem",
    "Component",
    "DesignCheck",
    "Fastener",
    "bolt_forces",
    "bracket_model",
    "check_design",
    "design_part",
    "find_bore",
    "read_problem",
]
