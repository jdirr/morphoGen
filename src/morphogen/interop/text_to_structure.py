"""The brackets of the Text-to-Structure Design Challenge of NASA Goddard
(https://github.com/nasa/T2S): their problems read (:func:`read_problem`) and designs
checked against the requirements that the rules can decide from a CAD file
(:func:`check_design`, ``morphogen text-to-structure``).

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
    one solid, with a bore for every bolt: a cylinder on its axis, between its nominal diameter
    and a loose fit, that begins at its location within 0.05 mm, or the flat face around it where
    its edge is broken: the bracket is neither away from its mount nor on the other side of it;
``M6``
    the material of the problem: the one computed with;
``M8``
    a thread of 1.5 nominal diameters all around in a threaded bore, a cylinder of the nominal
    diameter (a wider one is a relief, or a clearance hole), measured from where the bolt has
    entered the bracket on its whole turn; on a clearance bore a flat seat for the
    head of a socket head cap screw, square to the bolt, past the edge of the bore where it is
    broken (which may take half of the seat at most), and nothing of the bracket in the way
    of the head and of its tool, straight above it (above the mating part for a threaded bore).

``M7``, that the part can be made by the method named, is left to the designer, and so is what
the rules ask of the design beside the bracket. The organizers check each submission with their
own model: a design with a margin smaller than the difference between two meshes or two codes
is at their mercy.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("morphogen")

#: The acceleration of gravity of the challenge (mm/s²)
GRAVITY = 9806.65
#: The largest elements at the bores of the fixed bolts, and the distance to them within
#: which the stress is left out, in hole diameters
HOLE_SHARE = 0.15
#: The thickness of the slabs that stand for the mating surfaces (mm)
SLAB = 10.0
#: The buckling factor that the rules give credit for
BUCKLING = 2.0
#: The volume of a design inside a zone to keep out of that is counted as contact (mm³)
TOUCH = 1e-2
#: How far from the location of a bolt the bracket may begin on its axis (mm)
PLACE = 0.05
#: The least share of the seat of a head that the broken edge of its bore may leave
SEAT = 0.5


@dataclass(frozen=True)
class BracketProblem:
    """A problem of the challenge (:func:`read_problem`; lengths in mm, masses in kg,
    stresses in MPa): the bolts that fix the bracket (``fixed``:
    :class:`~morphogen.optimization.solid_parts.bolts.Fastener`), the ``components`` that it
    carries (:class:`~morphogen.optimization.solid_parts.bolts.Component`), the ``material``
    (``young``, ``poisson``, ``density`` in kg/m³, ``strength``), the
    load ``factors`` along x, y and z (g), the ``safety`` factor, the floor of the first
    frequency (``min_frequency``, Hz) and the largest mass (``max_mass``), None without one,
    the ``objective`` and the file of the ``obstacles`` (None without one)."""

    id: str
    version: str
    fixed: tuple
    components: tuple
    material: dict
    factors: np.ndarray
    safety: float
    min_frequency: float | None
    max_mass: float | None
    objective: str
    obstacles: Path | None

    @property
    def fasteners(self) -> tuple:
        """All the bolts, those that fix the bracket first."""
        return self.fixed + tuple(f for c in self.components for f in c.fasteners)

    @property
    def allowed_stress(self) -> float:
        return self.material["strength"] / self.safety

    @property
    def cases(self) -> dict[str, np.ndarray]:
        """The accelerations (mm/s²) of its load cases, by axis."""
        return {name: GRAVITY * factor * np.eye(3)[a]
                for a, (name, factor) in enumerate(zip("xyz", self.factors, strict=True))
                if factor}  # fmt: skip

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


def _fastener(spec: dict):
    from morphogen.optimization.solid_parts.bolts import BOLTS, Fastener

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
    return Fastener(name, _vector(spec.get("location (mm)"), f"{name}: location (mm)"),
                    direction / length, spec["mount_type"] == "threaded", size)  # fmt: skip


def read_problem(path) -> BracketProblem:
    """A problem of the challenge (see the module) from its ``problem.json``, or from the
    folder that holds it."""
    from morphogen.optimization.solid_parts.bolts import Component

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
        value = limits.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float, type(None))):
            raise ValueError(f"{path}: {key}: a number, not {value!r}")
        return None if value is None else float(value)

    safety = limit("safety_factor")
    if safety is None:
        log.warning("%s: no safety_factor: 1, the stresses up to the yield strength", path)
        safety = 1.0
    if not 0.0 < safety < np.inf:
        raise ValueError(f"{path}: safety_factor: a number above zero, not {safety:g}")
    return BracketProblem(
        id=str(data.get("bracket_id", path.parent.name)),
        version=str(data.get("schema_version", "")),
        fixed=fixed,
        components=components,
        material=material,
        factors=factors,
        safety=safety,
        min_frequency=limit("min_natural_frequency (Hz)"),
        max_mass=limit("max_mass (kg)"),
        objective=str(data.get("optimization_criteria", "")),
        obstacles=path.parent / files[0] if files else None,
    )


# -- the bores of a design ------------------------------------------------------------------------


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


def _left(fastener, bore) -> float:
    """The share of the seat of a head that the edge of its bore leaves, 1 when it is sharp."""
    return (fastener.head**2 - bore.mouth**2) / (fastener.head**2 - bore.diameter**2)


def _contacts(problem: BracketProblem, body, bores: dict) -> dict:
    """The volumes of the design in each obstacle (``obstacles``), behind each slab
    (``behind``) and in the way of each bolt (``path``), and the share of the seat of the head
    of each clearance bolt on flat material (``seat``)."""
    from morphogen.io.cad import _import, _open_cad, _session

    out = {"obstacles": [], "behind": [], "path": {}, "seat": {}}
    with _session("morphogen_text_to_structure") as session:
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
            if _left(f, bore) <= 0.0:  # no flat face under the head: a cone wider than it
                out["seat"][f.name] = 0.0
                continue
            seat, layer = bore.seat, 0.02 * f.nominal
            out["path"][f.name] = common(cylinder(f, 0.5 * f.head, seat, seat + reach))
            # (a direction given with three decimals lifts one side of the head by less than this)
            seat = seat - 1e-3 * f.head
            under = common(cylinder(f, 0.5 * f.head, seat - layer, seat))
            ring = 0.25 * np.pi * (f.head**2 - bore.diameter**2) * layer
            out["seat"][f.name] = min(under / ring, _left(f, bore))
    return out


# -- the part to design ---------------------------------------------------------------------------


def design_part(problem: BracketProblem, voxel: float, *, loads: bool = True, **options):
    """The part to design for a problem: :func:`~morphogen.optimization.solid_parts.bolts.
    bolted_part` with its bolts, its components, its material, its obstacles and its three load
    cases (x, y, z: the weight times the factors of the problem; left out when ``loads`` is
    false). ``options``: those of that function (``margin``, ``depth``, ``only``...)."""
    from morphogen.optimization.solid_parts.bolts import bolted_part

    return bolted_part(problem.fixed, problem.components, problem.material,
                       problem.cases if loads else None, voxel, obstacles=problem.obstacles,
                       **options)  # fmt: skip


# -- the check of a design ------------------------------------------------------------------------


@dataclass
class DesignCheck:
    """A design checked against a problem (:func:`check_design`): the ``requirements`` (by
    their numbers in the rules: ``passed``, None for what was not checked, and ``text``, the
    numbers behind it), its ``mass`` (kg), its natural ``frequencies`` (Hz), the largest von
    Mises ``stresses`` of the load cases (MPa, by axis), the points where they are
    (``places``), the ``bores`` of the bolts, the ``contacts`` with what is around it and the
    course of the computation (``info``). ``modes`` and ``fields`` (the displacements and the
    von Mises stresses at the nodes, by load case) are the fields of the analysis, and
    ``buckling`` its buckling by load case, when it is asked for."""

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
    buckling: dict = field(default_factory=dict, repr=False)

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

    @property
    def buckling_factor(self) -> float | None:
        """The least factor by which the loads of the cases, as they are or reversed, can grow
        before the design buckles (None when it is not computed)."""
        return min((float(np.abs(b.factors).min()) for b in self.buckling.values()), default=None)

    def summary(self) -> dict:
        bent = {} if not self.buckling else {"buckling": {
            "factor": self.buckling_factor, "extra_credit": self.buckling_factor >= BUCKLING,
            "cases": {k: b.summary() for k, b in self.buckling.items()}}}  # fmt: skip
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
            **bent,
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
            data = {**self.fields, **self.modes.point_data(),
                    **{f"buckling_{k}": b.shapes[0] for k, b in self.buckling.items()}}  # fmt: skip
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
    from morphogen.optimization.solid_parts.bolts import THREAD

    out = {}
    inside, behind = sum(contacts["obstacles"]), sum(contacts["behind"])
    text = f"{inside:.3g} mm³ in the obstacles, {behind:.3g} mm³ behind the mounting slabs"
    if problem.obstacles is None:
        out["M4"] = _requirement(None, "no obstacle in the problem")
    else:
        out["M4"] = _requirement(max(inside, behind) <= TOUCH, text)
    missing = [f.name for f in problem.fasteners if bores[f.name] is None]
    away = [f"{k} ({b.off:.2f} mm)" for k, b in bores.items() if b is not None and b.off > PLACE]
    solids = len(body.solids)
    text = "a bore for each bolt" if not missing else f"no bore for {', '.join(missing)}"
    text += f", away from its location for {', '.join(away)}" if away else ""
    text += ", in one solid" if solids == 1 else f", {solids} solids"
    out["M5"] = _requirement(not missing and not away and solids == 1, text)
    faults, unknown = [], []
    for f in problem.fasteners:
        bore = bores[f.name]
        if bore is None:
            faults.append(f"{f.name}: no bore")
            continue
        if f.threaded and bore.diameter > 1.01 * f.hole:
            faults.append(f"{f.name}: a clearance hole of {bore.diameter:.2f} mm where a thread "
                          "is asked")  # fmt: skip
        elif f.threaded and bore.depth < THREAD * f.nominal * (1.0 - 1e-3):
            faults.append(f"{f.name}: {bore.depth:.2f} mm of thread, "
                          f"{THREAD * f.nominal:.2f} needed")  # fmt: skip
        if f.head is None:
            unknown.append(f.name)
            continue
        if not f.threaded and contacts["seat"][f.name] < 0.99 * max(_left(f, bore), SEAT):
            faults.append(f"{f.name}: a flat seat under {contacts['seat'][f.name]:.0%} of the head")
        if contacts["path"].get(f.name, 0.0) > TOUCH:
            faults.append(f"{f.name}: {contacts['path'][f.name]:.3g} mm³ in the way of the head")
    text = "; ".join(faults) if faults else "threads long enough, heads seated and free to enter"
    if unknown:
        text += f"; the way of the heads not checked for {', '.join(unknown)}"
    out["M8"] = _requirement(not faults, text)
    return out


def check_design(problem, design, *, size: float | None = None, order: int = 2,
                 loading_size: float | None = None, solver: str = "auto",
                 modes: int = 3, analysis: bool = True,
                 buckling: bool = False) -> DesignCheck:  # fmt: skip
    """A design (a STEP file in the frame of the problem, or the
    :class:`~morphogen.io.cad.CadBody` of one) checked against a ``problem``
    (:class:`BracketProblem`, or its file; see the module): a :class:`DesignCheck`.
    ``size``, ``order`` and ``loading_size`` set the mesh (:func:`bracket_model`), ``solver``
    the linear solver, ``modes`` the number of natural frequencies; ``analysis``: false for
    the geometry and the mass only; ``buckling``: the buckling factors of the load cases too, which
    no requirement asks for, but the rules give credit for one of :data:`BUCKLING` at least."""
    from morphogen.io.cad import CadBody, read_cad
    from morphogen.optimization.solid_parts.bolts import find_bore
    from morphogen.structures.buckling import buckling_factors
    from morphogen.structures.conditions import gravity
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
        if buckling:
            out.buckling = {name: buckling_factors(model, 2, loads=[gravity(a.tolist())],
                                                   factor=factor)
                            for name, a in problem.cases.items()}  # fmt: skip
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
        text = "not computed" if not analysis else "not computed: M5 is not met"
        for key in ("M1", "M2"):
            found[key] = _requirement(None, text)
    out.requirements = {k: found[k] for k in sorted(found)}
    return out


__all__ = [
    "BUCKLING",
    "GRAVITY",
    "HOLE_SHARE",
    "PLACE",
    "SEAT",
    "SLAB",
    "TOUCH",
    "BracketProblem",
    "DesignCheck",
    "bracket_model",
    "check_design",
    "design_part",
    "read_problem",
]
