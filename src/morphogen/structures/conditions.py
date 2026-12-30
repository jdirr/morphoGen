"""The boundary conditions and loads of a part: what they act on (:class:`Selection`: CAD
faces by their numbers or names, or a geometric selection of the faces of the boundary),
and what they prescribe (:class:`Condition`).

**Selections.** ``faces`` (the numbers of CAD faces, :class:`~morphogen.io.cad.CadFace`),
``names`` (faces or solids named in the file), ``plane`` (the boundary faces lying on a
plane ``{x: value}``, ``value`` a coordinate or ``min``/``max``, the faces of the box of
the part), ``box`` (the faces inside a box ``[[x0, y0, z0], [x1, y1, z1]]``), ``sphere``
(``{center, radius}``), ``cylinder`` (the faces lying on a cylinder ``{center, axis,
radius}``: a bore, a bolt hole; ``center`` a point of its axis), ``normal`` (the faces
whose outward normal is within ``angle`` degrees of a direction, 5 by default) and
``point`` (the node nearest to a point: a support, a point load). Several keys select the
faces that meet all of them.

``line`` selects nodes, not faces: the nodes of the faces that the other keys select (of
the whole boundary when there are none) that lie on its ``plane`` and in its ``box`` (a
mapping of one or both): the line where a face meets a plane, an edge of the part, a knife
edge (a box flat in two directions). The mesh has nodes there when the line is an edge of
the CAD geometry (a solid split along the plane, the edge between two faces). A line holds
displacements (``fixed``, ``displacement``), and bears no load.

**Conditions** (Voigt order and units of the part: lengths of its unit, stresses of the
units of its material, forces of their product):

``fixed``
    the displacement held at zero on the selection, all components or ``components``
    (``x``, ``y``, ``z``): a clamp, or a plane of symmetry (the component across it);
``displacement``
    prescribed components of the displacement (``value``: a vector, or a mapping
    ``{x: ...}`` of some components);
``pressure``
    a pressure ``value`` on the faces, along their inward normal (``t = -p n``);
``traction``
    a force per unit area ``value`` (a vector) on the faces;
``force``
    a total force ``value`` (a vector) spread over the faces by their area (a uniform
    traction ``F / A``), or shared equally by the nodes of a point; with ``at``, a point
    away from the faces, the force acts there and the faces bear its moment too
    (:mod:`morphogen.structures.connections`: a connection that adds no stiffness);
``mass``
    a component that the part carries: a point mass ``value`` at the point ``at``, joined
    to the faces by the same connection. ``gravity`` and ``centrifugal`` act on it, and it
    lowers the natural frequencies (:mod:`morphogen.structures.vibration`); alone it is no
    load. A body too large to be a point is given as several masses on the same faces;
``gravity``
    the acceleration ``value`` (a vector) acting on the mass of the part (the density of
    its materials) and on the masses that it carries, selecting nothing;
``centrifugal``
    the part turning at the speed ``value`` (radians per unit of time) about an ``axis``
    through the point ``center`` (the origin by default): the force ``ρ ω² r`` per unit of
    volume, ``r`` the vector from the axis, selecting nothing. ``value`` may be a mapping
    ``{speed: 100, axis: z, center: [0, 0, 0]}``, or ``{rpm: 3000, axis: z}`` in turns per
    minute when the unit of time is the second.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The kinds of conditions
KINDS = ("fixed", "displacement", "pressure", "traction", "force", "gravity",
         "centrifugal", "mass")  # fmt: skip
#: The kinds that are no loads: supports, and the masses that the part carries
NO_LOADS = ("fixed", "displacement", "mass")
#: The keys of a selection
SELECTION_KEYS = ("faces", "names", "plane", "box", "sphere", "cylinder", "normal", "angle",
                  "point", "line")  # fmt: skip
#: The keys of the nodes of a line (``line``)
LINE_KEYS = ("plane", "box")
#: The tolerance of the plane selections, relative to the diagonal of the box of the part
PLANE_TOLERANCE = 1e-6
#: The tolerance of the cylinder selections, relative to their radius (the holes of a STEP
#: file are written to a few digits)
CYLINDER_TOLERANCE = 1e-3
_AXES = {"x": 0, "y": 1, "z": 2}


def _axis(name) -> int:
    key = str(name).lower()
    if key in ("0", "1", "2"):
        return int(key)
    if key not in _AXES:
        raise ValueError(f"axis: x, y or z, got {name!r}")
    return _AXES[key]


def _plane(spec, where: str) -> dict:
    """A plane ``{x: value}`` (a coordinate, ``min`` or ``max``)."""
    plane = dict(spec)
    if len(plane) != 1:
        raise ValueError(f"{where}: one coordinate, {{x: value}}")
    ((key, value),) = plane.items()
    _axis(key)
    if not (value in ("min", "max") or np.isfinite(float(value))):
        raise ValueError(f"{where}: a coordinate, min or max")
    return {str(key).lower(): value if value in ("min", "max") else float(value)}


def _box(spec, where: str) -> tuple:
    box = np.asarray(spec, dtype=float)
    if box.shape != (2, 3):
        raise ValueError(f"{where}: [[x0, y0, z0], [x1, y1, z1]]")
    return tuple(map(tuple, box.tolist()))


def _direction(axis, where: str) -> tuple:
    """The unit vector of an axis (``x``, ``y``, ``z`` or a nonzero vector)."""
    vector = np.eye(3)[_axis(axis)] if isinstance(axis, str) else np.asarray(axis, dtype=float)
    if vector.shape != (3,) or not np.linalg.norm(vector) > 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{where}: x, y, z or a nonzero vector")
    return tuple((vector / np.linalg.norm(vector)).tolist())


def _cylinder(spec) -> dict:
    given = dict(spec)
    if set(given) != {"center", "axis", "radius"}:
        raise ValueError("selection.cylinder: {center: [x, y, z], axis: z, radius: r}")
    centre, radius = np.asarray(given["center"], dtype=float), float(given["radius"])
    if centre.shape != (3,) or not radius > 0:
        raise ValueError("selection.cylinder: a point of its axis and a positive radius")
    return {"center": tuple(centre.tolist()), "radius": radius,
            "axis": _direction(given["axis"], "selection.cylinder.axis")}  # fmt: skip


def _on_plane(points: np.ndarray, plane: dict, lower, upper, tolerance: float) -> np.ndarray:
    """The mask of the points (... x 3) on a plane ``{x: value}`` of :func:`_plane`."""
    ((key, value),) = plane.items()
    a = _axis(key)
    target = lower[a] if value == "min" else upper[a] if value == "max" else float(value)
    return np.abs(points[..., a] - target) <= tolerance


def _in_box(points: np.ndarray, box, slack: float) -> np.ndarray:
    lo, hi = np.asarray(box[0]), np.asarray(box[1])
    return np.all((points >= lo - slack) & (points <= hi + slack), axis=-1)


@dataclass(frozen=True)
class Selection:
    """What a condition acts on (see the module): the boundary faces that meet every key
    given, the node nearest to ``point``, or the nodes of the faces on a ``line``."""

    faces: tuple[int, ...] | None = None
    names: tuple[str, ...] | None = None
    plane: dict | None = None
    box: tuple | None = None
    sphere: dict | None = None
    cylinder: dict | None = None
    normal: tuple[float, ...] | None = None
    angle: float = 5.0
    point: tuple[float, ...] | None = None
    line: dict | None = None

    @classmethod
    def from_config(cls, spec) -> Selection:
        """A selection of a mapping of the keys of :data:`SELECTION_KEYS` (a number or a
        list of numbers is a list of faces)."""
        if isinstance(spec, Selection):
            return spec
        if isinstance(spec, (int, np.integer)) or (
            isinstance(spec, (list, tuple)) and all(isinstance(v, (int, np.integer)) for v in spec)
        ):
            return cls(faces=tuple(int(v) for v in np.atleast_1d(spec)))
        if not isinstance(spec, dict):
            raise ValueError(f"a selection is a mapping of {', '.join(SELECTION_KEYS)}")
        unknown = sorted(set(spec) - set(SELECTION_KEYS))
        if unknown:
            raise ValueError(f"selection: unknown keys {unknown}; allowed: {list(SELECTION_KEYS)}")
        out = {}
        if spec.get("faces") is not None:
            out["faces"] = tuple(int(v) for v in np.atleast_1d(spec["faces"]))
        if spec.get("names") is not None:
            names = spec["names"]
            out["names"] = (names,) if isinstance(names, str) else tuple(str(n) for n in names)
        if spec.get("plane") is not None:
            out["plane"] = _plane(spec["plane"], "selection.plane")
        if spec.get("box") is not None:
            out["box"] = _box(spec["box"], "selection.box")
        if spec.get("sphere") is not None:
            sphere = dict(spec["sphere"])
            if set(sphere) != {"center", "radius"}:
                raise ValueError("selection.sphere: {center: [x, y, z], radius: r}")
            out["sphere"] = {"center": tuple(float(v) for v in sphere["center"]),
                             "radius": float(sphere["radius"])}  # fmt: skip
        if spec.get("cylinder") is not None:
            out["cylinder"] = _cylinder(spec["cylinder"])
        if spec.get("normal") is not None:
            normal = np.asarray(spec["normal"], dtype=float)
            if normal.shape != (3,) or not np.linalg.norm(normal) > 0:
                raise ValueError("selection.normal: a nonzero vector")
            out["normal"] = tuple(normal.tolist())
        if spec.get("angle") is not None:
            out["angle"] = float(spec["angle"])
        if spec.get("point") is not None:
            point = np.asarray(spec["point"], dtype=float)
            if point.shape != (3,):
                raise ValueError("selection.point: three coordinates")
            if len(out) - ("angle" in out) or spec.get("line") is not None:
                raise ValueError("selection.point: alone (the node nearest to it)")
            out["point"] = tuple(point.tolist())
        if spec.get("line") is not None:
            line = spec["line"]
            if not isinstance(line, dict) or not line or set(line) - set(LINE_KEYS):
                raise ValueError("selection.line: a mapping of plane and box (the nodes "
                                 "of the faces on them)")  # fmt: skip
            out["line"] = {}
            if line.get("plane") is not None:
                out["line"]["plane"] = _plane(line["plane"], "selection.line.plane")
            if line.get("box") is not None:
                out["line"]["box"] = _box(line["box"], "selection.line.box")
            if not out["line"]:
                raise ValueError("selection.line: a plane or a box")
        if not out or set(out) == {"angle"}:
            raise ValueError(f"a selection needs one of {', '.join(SELECTION_KEYS)}")
        return cls(**out)

    def to_dict(self) -> dict:
        out = {}
        for key in SELECTION_KEYS:
            value = getattr(self, key)
            if key == "angle":
                if self.normal is not None:
                    out[key] = value
                continue
            if key == "line" and value is not None:
                out[key] = {k: [list(c) for c in v] if k == "box" else v
                            for k, v in value.items()}  # fmt: skip
            elif value is not None:
                out[key] = list(value) if isinstance(value, tuple) else value
        return out

    def describe(self) -> str:
        """The selection in a few words."""
        parts = []
        for key, value in self.to_dict().items():
            parts.append(f"{key} {value}")
        return ", ".join(parts)

    @property
    def selects_nodes(self) -> bool:
        """Whether the selection selects nodes (a point or a line), not faces."""
        return self.point is not None or self.line is not None

    def triangles(self, cad) -> np.ndarray:
        """The mask of the boundary faces of the mesh of a part (:class:`~morphogen.io.cad.
        CadMesh`) that this selection selects; an error when none."""
        if self.point is not None:
            raise ValueError("a point selects a node, not faces")
        if self.line is not None:
            raise ValueError("a line selects nodes, not faces")
        return self._faces(cad)

    def _faces(self, cad) -> np.ndarray:
        """The mask of the faces that the keys of faces select (all when there are none)."""
        corners = cad.mesh.nodes[cad.faces[:, :3]]  # (k, 3, 3)
        mask = np.ones(len(cad.faces), dtype=bool)
        lower, upper = cad.mesh.nodes.min(axis=0), cad.mesh.nodes.max(axis=0)
        diagonal = float(np.linalg.norm(upper - lower))
        if self.faces is not None:
            known = set(np.unique(cad.face_ids).tolist())
            missing = sorted(set(self.faces) - known)
            if missing:
                raise ValueError(f"faces {missing}: not faces of the boundary of the part "
                                 f"(its faces: {sorted(known)})")  # fmt: skip
            mask &= cad.triangles(self.faces)
        if self.names is not None:
            ids = [k for n in self.names for k in cad.body.face_named(n)]
            mask &= cad.triangles(ids)
        if self.plane is not None:
            on = _on_plane(corners, self.plane, lower, upper, PLANE_TOLERANCE * diagonal)
            mask &= np.all(on, axis=1)
        if self.box is not None:
            mask &= np.all(_in_box(corners, self.box, PLANE_TOLERANCE * diagonal), axis=1)
        if self.sphere is not None:
            centre = np.asarray(self.sphere["center"])
            radius = float(self.sphere["radius"])
            distance = np.linalg.norm(corners - centre, axis=2)
            mask &= np.all(distance <= radius * (1 + 1e-9) + PLANE_TOLERANCE * diagonal, axis=1)
        if self.cylinder is not None or self.normal is not None:
            n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        if self.cylinder is not None:
            axis, radius = np.asarray(self.cylinder["axis"]), float(self.cylinder["radius"])
            r = corners - np.asarray(self.cylinder["center"])
            distance = np.linalg.norm(r - (r @ axis)[..., None] * axis, axis=2)
            slack = max(CYLINDER_TOLERANCE * radius, PLANE_TOLERANCE * diagonal)
            mask &= np.all(np.abs(distance - radius) <= slack, axis=1)
            mask &= np.abs(n @ axis) < 0.5  # (not a facet of an end face between three nodes
            # of its rim)
        if self.normal is not None:
            direction = np.asarray(self.normal) / np.linalg.norm(self.normal)
            mask &= n @ direction >= np.cos(np.radians(self.angle))
        if not mask.any():
            raise ValueError(f"the selection ({self.describe()}) holds no face of the part")
        return mask

    def nodes(self, cad) -> np.ndarray:
        """The nodes that this selection selects: those of its faces, the node nearest to
        its point, or the nodes of its faces on its line."""
        if self.point is not None:
            d = np.linalg.norm(cad.mesh.nodes - np.asarray(self.point), axis=1)
            return np.array([int(np.argmin(d))])
        if self.line is None:
            return cad.nodes_of(self.triangles(cad))
        nodes = cad.nodes_of(self._faces(cad))
        x = cad.mesh.nodes[nodes]
        lower, upper = cad.mesh.nodes.min(axis=0), cad.mesh.nodes.max(axis=0)
        tolerance = PLANE_TOLERANCE * float(np.linalg.norm(upper - lower))
        keep = np.ones(len(nodes), dtype=bool)
        if "plane" in self.line:
            keep &= _on_plane(x, self.line["plane"], lower, upper, tolerance)
        if "box" in self.line:
            keep &= _in_box(x, self.line["box"], tolerance)
        if not keep.any():
            raise ValueError(f"the selection ({self.describe()}) holds no node of the part: "
                             "a line holds the nodes of an edge of the geometry")  # fmt: skip
        return nodes[keep]


def _rotation_of(value) -> dict:
    """The speed (radians per unit of time), the unit axis and the centre of a rotation."""
    if not isinstance(value, dict):
        raise ValueError("centrifugal: a mapping {speed: ..., axis: ..., center: ...}")
    given = dict(value)
    speed, rpm = given.pop("speed", None), given.pop("rpm", None)
    axis, center = given.pop("axis", None), given.pop("center", (0.0, 0.0, 0.0))
    if given:
        raise ValueError(f"centrifugal: unknown keys {sorted(given)}")
    if (speed is None) == (rpm is None):
        raise ValueError("centrifugal: speed (radians per unit of time) or rpm")
    if axis is None:
        raise ValueError("centrifugal: its axis (x, y, z or a vector)")
    speed = float(speed) if rpm is None else float(rpm) * np.pi / 30.0
    unit = _direction(axis, "centrifugal: an axis")
    centre = np.asarray(center, dtype=float)
    if centre.shape != (3,):
        raise ValueError("centrifugal: a center of three coordinates")
    if not np.isfinite(speed) or not np.all(np.isfinite(centre)):
        raise ValueError("centrifugal: finite values")
    return {"speed": speed, "axis": unit, "center": tuple(centre.tolist())}


@dataclass(frozen=True)
class Condition:
    """A boundary condition or a load (see the module): its ``kind`` among
    :data:`KINDS`, its ``value``, the ``components`` that a ``fixed`` or ``displacement``
    condition holds (``(0, 1, 2)`` by default), what it acts on (``where``), a ``name``
    that the results give it, and the point ``at`` where a ``mass`` stands or a ``force``
    away from its faces acts."""

    kind: str
    value: object = None
    where: Selection | None = None
    components: tuple[int, ...] = (0, 1, 2)
    name: str = ""
    at: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"condition: one of {', '.join(KINDS)}, got {self.kind!r}")
        if self.kind in ("gravity", "centrifugal"):
            if self.where is not None:
                raise ValueError(f"{self.kind}: acts on the whole part (no selection)")
        elif self.where is None:
            raise ValueError(f"{self.kind}: what it acts on (faces, plane, box, point...)")
        comps = tuple(sorted({int(c) for c in self.components}))
        if not comps or any(c not in (0, 1, 2) for c in comps):
            raise ValueError("components: among x, y and z")
        object.__setattr__(self, "components", comps)
        self._check_at()
        value = self.value
        if self.kind == "fixed":
            object.__setattr__(self, "value", None)
        elif self.kind == "displacement":
            if isinstance(value, dict):
                values = {_axis(k): float(v) for k, v in value.items()}
                object.__setattr__(self, "components", tuple(sorted(values)))
                object.__setattr__(self, "value", tuple(values[c] for c in sorted(values)))
            else:
                vector = np.asarray(value, dtype=float).ravel()
                if vector.shape == (len(self.components),):  # the values of its components
                    object.__setattr__(self, "value", tuple(vector.tolist()))
                elif vector.shape == (3,):
                    object.__setattr__(self, "value",
                                       tuple(vector[list(self.components)].tolist()))  # fmt: skip
                else:
                    raise ValueError("displacement: a vector, the values of its components, "
                                     "or a mapping {x: ...}")  # fmt: skip
        elif self.kind == "pressure":
            object.__setattr__(self, "value", float(value))
        elif self.kind == "mass":
            if value is None or not 0.0 < float(value) < np.inf:
                raise ValueError("mass: a positive mass")
            object.__setattr__(self, "value", float(value))
        elif self.kind == "centrifugal":
            object.__setattr__(self, "value", _rotation_of(value))
        else:
            vector = np.asarray(value, dtype=float).ravel()
            if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                raise ValueError(f"{self.kind}: a vector of three components")
            object.__setattr__(self, "value", tuple(vector.tolist()))
        if (
            self.where is not None
            and self.where.point is not None
            and self.kind in ("pressure", "traction")
        ):
            raise ValueError(f"{self.kind}: on faces, not at a point")
        line = self.where is not None and self.where.line is not None
        if line and self.kind not in ("fixed", "displacement"):
            raise ValueError(f"{self.kind}: on faces or at a point, not on a line of nodes")

    def _check_at(self) -> None:
        """The point of a mass or of a force away from its faces."""
        if self.at is None:
            if self.kind == "mass":
                raise ValueError("mass: at, the point where it stands")
            return
        if self.kind not in ("mass", "force"):
            raise ValueError(f"{self.kind}: no point at (a mass or a force has one)")
        point = np.asarray(self.at, dtype=float).ravel()
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(f"{self.kind}: at, three coordinates")
        if self.where.selects_nodes:
            raise ValueError(f"{self.kind}: on faces, which the connection from at joins")
        object.__setattr__(self, "at", tuple(point.tolist()))

    @property
    def label(self) -> str:
        return self.name or self.kind

    @classmethod
    def from_config(cls, spec, index: int = 0) -> Condition:
        """A condition of a mapping: ``type`` (:data:`KINDS`), ``value``, ``components``,
        ``name``, ``at`` and the keys of its selection (:class:`Selection`), or ``where``
        holding them."""
        if isinstance(spec, Condition):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("a condition is a mapping with its type")
        spec = dict(spec)
        kind = spec.pop("type", None)
        if kind is None:
            raise ValueError(f"conditions[{index}]: its type ({', '.join(KINDS)})")
        name = str(spec.pop("name", "") or f"{kind}_{index + 1}")
        value = spec.pop("value", None)
        components, at = spec.pop("components", None), spec.pop("at", None)
        where = spec.pop("where", None)
        selection_keys = {k: spec.pop(k) for k in list(spec) if k in SELECTION_KEYS}
        if spec:
            raise ValueError(f"conditions[{index}]: unknown keys {sorted(spec)}")
        if where is not None and selection_keys:
            raise ValueError(f"conditions[{index}]: the selection in where, or beside it")
        if where is None and selection_keys:
            where = selection_keys
        try:
            selection = None if where is None else Selection.from_config(where)
            comps = (0, 1, 2)
            if components is not None:
                comps = tuple(_axis(c) for c in np.atleast_1d(components))
            return cls(str(kind), value, selection, comps, name, at)
        except ValueError as exc:
            raise ValueError(f"conditions[{index}] ({name}): {exc}") from None

    def to_dict(self) -> dict:
        out = {"type": self.kind, "name": self.label}
        if self.value is not None:
            out["value"] = list(self.value) if isinstance(self.value, tuple) else self.value
            if self.kind == "centrifugal":
                out["value"] = {k: list(v) if isinstance(v, tuple) else v
                                for k, v in self.value.items()}  # fmt: skip
        if self.at is not None:
            out["at"] = list(self.at)
        if self.kind in ("fixed", "displacement"):
            out["components"] = ["xyz"[c] for c in self.components]
        if self.where is not None:
            out["where"] = self.where.to_dict()
        return out


def fixed(where, components="xyz", name: str = "") -> Condition:
    """The displacement held at zero on ``where`` (a :class:`Selection` or its mapping),
    its ``components`` (a string or a list of axes)."""
    comps = tuple(_axis(c) for c in components)
    return Condition("fixed", None, Selection.from_config(where), comps, name)


def displacement(where, value, name: str = "") -> Condition:
    """Prescribed components of the displacement (a vector, or a mapping ``{x: ...}``)."""
    return Condition("displacement", value, Selection.from_config(where), name=name)


def pressure(where, value: float, name: str = "") -> Condition:
    """A pressure on faces (along their inward normal)."""
    return Condition("pressure", value, Selection.from_config(where), name=name)


def traction(where, value, name: str = "") -> Condition:
    """A force per unit area on faces."""
    return Condition("traction", value, Selection.from_config(where), name=name)


def force(where, value, name: str = "", at=None) -> Condition:
    """A total force spread over faces by their area, or shared by the nodes of a point; or
    acting at the point ``at`` away from the faces, which bear its moment too."""
    return Condition("force", value, Selection.from_config(where), name=name, at=at)


def mass(where, value: float, at, name: str = "") -> Condition:
    """A mass that the part carries at the point ``at``, joined to faces."""
    return Condition("mass", value, Selection.from_config(where), name=name, at=at)


def gravity(value, name: str = "") -> Condition:
    """The acceleration of gravity acting on the mass of the part and of what it carries."""
    return Condition("gravity", value, None, name=name)


def centrifugal(speed: float, axis="z", center=(0.0, 0.0, 0.0), name: str = "") -> Condition:
    """The part turning at ``speed`` (radians per unit of time) about an ``axis`` (``x``,
    ``y``, ``z`` or a vector) through ``center``."""
    value = {"speed": speed, "axis": axis, "center": center}
    return Condition("centrifugal", value, None, name=name)


__all__ = [
    "CYLINDER_TOLERANCE",
    "KINDS",
    "LINE_KEYS",
    "NO_LOADS",
    "SELECTION_KEYS",
    "Condition",
    "Selection",
    "centrifugal",
    "displacement",
    "fixed",
    "force",
    "gravity",
    "mass",
    "pressure",
    "traction",
]
