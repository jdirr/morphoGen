"""The boundary conditions and loads of a part: what they act on (:class:`Selection`: CAD
faces by their numbers or names, or a geometric selection of the faces of the boundary),
and what they prescribe (:class:`Condition`).

**Selections.** ``faces`` (the numbers of CAD faces, :class:`~morphogen.io.cad.CadFace`),
``names`` (faces or solids named in the file), ``plane`` (the boundary faces lying on a
plane ``{x: value}``, ``value`` a coordinate or ``min``/``max``, the faces of the box of
the part), ``box`` (the faces inside a box ``[[x0, y0, z0], [x1, y1, z1]]``), ``sphere``
(``{center, radius}``), ``normal`` (the faces whose outward normal is within ``angle``
degrees of a direction, 5 by default) and ``point`` (the node nearest to a point: a
support, a point load). Several keys select the faces that meet all of them.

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
    traction ``F / A``), or shared equally by the nodes of a point;
``gravity``
    the acceleration ``value`` (a vector) acting on the mass of the part (the density of
    its materials), selecting nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen._utils import (
    as_axis,
    as_integer,
    as_number,
    as_numbers,
    check_keys,
    is_list,
)

#: The kinds of conditions
KINDS = ("fixed", "displacement", "pressure", "traction", "force", "gravity")
#: The keys of a selection
SELECTION_KEYS = ("faces", "names", "plane", "box", "sphere", "normal", "angle", "point", "line")
#: The keys of the nodes of a line (``line``)
LINE_KEYS = ("plane", "box")
#: The tolerance of the plane selections, relative to the diagonal of the box of the part
PLANE_TOLERANCE = 1e-6


def _plane(spec, where: str) -> dict:
    """A plane ``{x: value}`` (a coordinate, ``min`` or ``max``)."""
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"{where}: one coordinate, {{x: value}}, got {spec!r}")
    ((key, value),) = spec.items()
    as_axis(key)
    if not (value in ("min", "max") or np.isfinite(as_number(value, where))):
        raise ValueError(f"{where}: a coordinate, min or max")
    return {str(key).lower(): value if value in ("min", "max") else float(value)}


def _box(spec, where: str) -> tuple:
    box = as_numbers(spec, where)
    if box.shape != (2, 3):
        raise ValueError(f"{where}: [[x0, y0, z0], [x1, y1, z1]]")
    return tuple(map(tuple, box.tolist()))


def _on_plane(points: np.ndarray, plane: dict, lower, upper, tolerance: float) -> np.ndarray:
    """The mask of the points (... x 3) on a plane ``{x: value}`` of :func:`_plane`."""
    ((key, value),) = plane.items()
    a = as_axis(key)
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
        faces = list(spec) if is_list(spec) else [spec]
        if all(isinstance(v, (int, np.integer)) for v in faces):
            return cls(faces=tuple(as_integer(v, "selection") for v in faces))
        if not isinstance(spec, dict):
            raise ValueError(f"a selection is a mapping of {', '.join(SELECTION_KEYS)}")
        check_keys("selection", spec, SELECTION_KEYS)
        out = {}
        if spec.get("faces") is not None:
            faces = spec["faces"] if is_list(spec["faces"]) else [spec["faces"]]
            out["faces"] = tuple(as_integer(v, "selection.faces") for v in faces)
        if spec.get("names") is not None:
            names = spec["names"] if is_list(spec["names"]) else [spec["names"]]
            if any(isinstance(n, bool) or not isinstance(n, (str, int)) for n in names):
                raise ValueError(f"selection.names: expected names, got {spec['names']!r}")
            out["names"] = tuple(str(n) for n in names)
        if spec.get("plane") is not None:
            out["plane"] = _plane(spec["plane"], "selection.plane")
        if spec.get("box") is not None:
            out["box"] = _box(spec["box"], "selection.box")
        if spec.get("sphere") is not None:
            sphere = spec["sphere"]
            if not isinstance(sphere, dict) or set(sphere) != {"center", "radius"}:
                raise ValueError(
                    f"selection.sphere: {{center: [x, y, z], radius: r}}, got {sphere!r}"
                )
            center = as_numbers(sphere["center"], "selection.sphere.center")
            if center.shape != (3,):
                raise ValueError("selection.sphere.center: three coordinates")
            out["sphere"] = {"center": tuple(center.tolist()),
                             "radius": as_number(sphere["radius"],
                                                 "selection.sphere.radius")}  # fmt: skip
        if spec.get("normal") is not None:
            normal = as_numbers(spec["normal"], "selection.normal")
            if normal.shape != (3,) or not np.linalg.norm(normal) > 0:
                raise ValueError("selection.normal: a nonzero vector")
            out["normal"] = tuple(normal.tolist())
        if spec.get("angle") is not None:
            out["angle"] = as_number(spec["angle"], "selection.angle")
        if spec.get("point") is not None:
            point = as_numbers(spec["point"], "selection.point")
            if point.shape != (3,):
                raise ValueError("selection.point: three coordinates")
            if len(out) - ("angle" in out) or spec.get("line") is not None:
                raise ValueError("selection.point: alone (the node nearest to it)")
            out["point"] = tuple(point.tolist())
        if spec.get("line") is not None:
            line = spec["line"]
            if not isinstance(line, dict) or not line:
                raise ValueError("selection.line: a mapping of plane and box (the nodes "
                                 "of the faces on them)")  # fmt: skip
            check_keys("selection.line", line, LINE_KEYS)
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
        if self.normal is not None:
            direction = np.asarray(self.normal) / np.linalg.norm(self.normal)
            n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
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


@dataclass(frozen=True)
class Condition:
    """A boundary condition or a load (see the module): its ``kind`` among
    :data:`KINDS`, its ``value``, the ``components`` that a ``fixed`` or ``displacement``
    condition holds (``(0, 1, 2)`` by default), what it acts on (``where``) and a
    ``name`` that the results give it."""

    kind: str
    value: object = None
    where: Selection | None = None
    components: tuple[int, ...] = (0, 1, 2)
    name: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"condition: one of {', '.join(KINDS)}, got {self.kind!r}")
        if self.kind == "gravity":
            if self.where is not None:
                raise ValueError("gravity: acts on the whole part (no selection)")
        elif self.where is None:
            raise ValueError(f"{self.kind}: what it acts on (faces, plane, box, point...)")
        comps = tuple(sorted({int(c) for c in self.components}))
        if not comps or any(c not in (0, 1, 2) for c in comps):
            raise ValueError("components: among x, y and z")
        object.__setattr__(self, "components", comps)
        value = self.value
        if value is None and self.kind != "fixed":
            raise ValueError(f"{self.kind}: its value")
        if self.kind == "fixed":
            object.__setattr__(self, "value", None)
        elif self.kind == "displacement":
            if isinstance(value, dict):
                values = {as_axis(k): as_number(v, f"displacement.{k}") for k, v in value.items()}
                object.__setattr__(self, "components", tuple(sorted(values)))
                object.__setattr__(self, "value", tuple(values[c] for c in sorted(values)))
            else:
                vector = as_numbers(value, "displacement").ravel()
                if vector.shape == (len(self.components),):  # the values of its components
                    object.__setattr__(self, "value", tuple(vector.tolist()))
                elif vector.shape == (3,):
                    object.__setattr__(self, "value",
                                       tuple(vector[list(self.components)].tolist()))  # fmt: skip
                else:
                    raise ValueError("displacement: a vector, the values of its components, "
                                     "or a mapping {x: ...}")  # fmt: skip
        elif self.kind == "pressure":
            object.__setattr__(self, "value", as_number(value, "pressure"))
        else:
            vector = as_numbers(value, self.kind).ravel()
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

    @property
    def label(self) -> str:
        return self.name or self.kind

    @classmethod
    def from_config(cls, spec, index: int = 0) -> Condition:
        """A condition of a mapping: ``type`` (:data:`KINDS`), ``value``, ``components``,
        ``name`` and the keys of its selection (:class:`Selection`), or ``where`` holding
        them."""
        if isinstance(spec, Condition):
            return spec
        if not isinstance(spec, dict):
            raise ValueError(f"conditions[{index}]: a mapping with its type")
        kind = spec.get("type")
        if kind is None:
            raise ValueError(f"conditions[{index}]: its type ({', '.join(KINDS)})")
        check_keys(f"conditions[{index}]", spec,
                   ("type", "name", "value", "components", "where", *SELECTION_KEYS))  # fmt: skip
        name = str(spec.get("name") or f"{kind}_{index + 1}")
        value, components, where = (spec.get(k) for k in ("value", "components", "where"))
        selection_keys = {k: spec[k] for k in SELECTION_KEYS if spec.get(k) is not None}
        if where is not None and selection_keys:
            raise ValueError(f"conditions[{index}]: the selection in where, or beside it")
        if where is None and selection_keys:
            where = selection_keys
        try:
            selection = None if where is None else Selection.from_config(where)
            comps = (0, 1, 2)
            if components is not None:
                components = components if is_list(components) else [components]
                comps = tuple(as_axis(c, "components") for c in components)
            return cls(str(kind), value, selection, comps, name)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"conditions[{index}] ({name}): {exc}") from None

    def to_dict(self) -> dict:
        out = {"type": self.kind, "name": self.label}
        if self.value is not None:
            out["value"] = list(self.value) if isinstance(self.value, tuple) else self.value
        if self.kind in ("fixed", "displacement"):
            out["components"] = ["xyz"[c] for c in self.components]
        if self.where is not None:
            out["where"] = self.where.to_dict()
        return out


def fixed(where, components="xyz", name: str = "") -> Condition:
    """The displacement held at zero on ``where`` (a :class:`Selection` or its mapping),
    its ``components`` (a string or a list of axes)."""
    comps = tuple(as_axis(c) for c in components)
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


def force(where, value, name: str = "") -> Condition:
    """A total force spread over faces by their area, or shared by the nodes of a point."""
    return Condition("force", value, Selection.from_config(where), name=name)


def gravity(value, name: str = "") -> Condition:
    """The acceleration of gravity acting on the mass of the part."""
    return Condition("gravity", value, None, name=name)


__all__ = [
    "KINDS",
    "LINE_KEYS",
    "SELECTION_KEYS",
    "Condition",
    "Selection",
    "displacement",
    "fixed",
    "force",
    "gravity",
    "pressure",
    "traction",
]
