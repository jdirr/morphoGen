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

#: The kinds of conditions
KINDS = ("fixed", "displacement", "pressure", "traction", "force", "gravity")
#: The keys of a selection
SELECTION_KEYS = ("faces", "names", "plane", "box", "sphere", "normal", "angle", "point")
#: The tolerance of the plane selections, relative to the diagonal of the box of the part
PLANE_TOLERANCE = 1e-6
_AXES = {"x": 0, "y": 1, "z": 2}


def _axis(name) -> int:
    key = str(name).lower()
    if key in ("0", "1", "2"):
        return int(key)
    if key not in _AXES:
        raise ValueError(f"axis: x, y or z, got {name!r}")
    return _AXES[key]


@dataclass(frozen=True)
class Selection:
    """What a condition acts on (see the module): the boundary faces that meet every key
    given, or the node nearest to ``point``."""

    faces: tuple[int, ...] | None = None
    names: tuple[str, ...] | None = None
    plane: dict | None = None
    box: tuple | None = None
    sphere: dict | None = None
    normal: tuple[float, ...] | None = None
    angle: float = 5.0
    point: tuple[float, ...] | None = None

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
            plane = dict(spec["plane"])
            if len(plane) != 1:
                raise ValueError("selection.plane: one coordinate, {x: value}")
            ((key, value),) = plane.items()
            _axis(key)
            if not (value in ("min", "max") or np.isfinite(float(value))):
                raise ValueError("selection.plane: a coordinate, min or max")
            out["plane"] = {str(key).lower(): value if value in ("min", "max") else float(value)}
        if spec.get("box") is not None:
            box = np.asarray(spec["box"], dtype=float)
            if box.shape != (2, 3):
                raise ValueError("selection.box: [[x0, y0, z0], [x1, y1, z1]]")
            out["box"] = tuple(map(tuple, box.tolist()))
        if spec.get("sphere") is not None:
            sphere = dict(spec["sphere"])
            if set(sphere) != {"center", "radius"}:
                raise ValueError("selection.sphere: {center: [x, y, z], radius: r}")
            out["sphere"] = {"center": tuple(float(v) for v in sphere["center"]),
                             "radius": float(sphere["radius"])}  # fmt: skip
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
            if len(out) - ("angle" in out):
                raise ValueError("selection.point: alone (the node nearest to it)")
            out["point"] = tuple(point.tolist())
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
            if value is not None:
                out[key] = list(value) if isinstance(value, tuple) else value
        return out

    def describe(self) -> str:
        """The selection in a few words."""
        parts = []
        for key, value in self.to_dict().items():
            parts.append(f"{key} {value}")
        return ", ".join(parts)

    def triangles(self, cad) -> np.ndarray:
        """The mask of the boundary faces of the mesh of a part (:class:`~morphogen.io.cad.
        CadMesh`) that this selection selects; an error when none."""
        if self.point is not None:
            raise ValueError("a point selects a node, not faces")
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
            ((key, value),) = self.plane.items()
            a = _axis(key)
            target = lower[a] if value == "min" else upper[a] if value == "max" else float(value)
            tolerance = PLANE_TOLERANCE * diagonal
            mask &= np.all(np.abs(corners[:, :, a] - target) <= tolerance, axis=1)
        if self.box is not None:
            lo, hi = np.asarray(self.box[0]), np.asarray(self.box[1])
            slack = PLANE_TOLERANCE * diagonal
            inside = np.all((corners >= lo - slack) & (corners <= hi + slack), axis=2)
            mask &= np.all(inside, axis=1)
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
        """The nodes that this selection selects: those of its faces, or the node nearest
        to its point."""
        if self.point is not None:
            d = np.linalg.norm(cad.mesh.nodes - np.asarray(self.point), axis=1)
            return np.array([int(np.argmin(d))])
        return cad.nodes_of(self.triangles(cad))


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
        if self.kind == "fixed":
            object.__setattr__(self, "value", None)
        elif self.kind == "displacement":
            if isinstance(value, dict):
                values = {_axis(k): float(v) for k, v in value.items()}
                object.__setattr__(self, "components", tuple(sorted(values)))
                object.__setattr__(self, "value", tuple(values[c] for c in sorted(values)))
            else:
                vector = np.asarray(value, dtype=float).ravel()
                if vector.shape != (3,):
                    raise ValueError("displacement: a vector, or a mapping {x: ...}")
                object.__setattr__(self, "value", tuple(vector[list(self.components)].tolist()))
        elif self.kind == "pressure":
            object.__setattr__(self, "value", float(value))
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
            raise ValueError("a condition is a mapping with its type")
        spec = dict(spec)
        kind = spec.pop("type", None)
        if kind is None:
            raise ValueError(f"conditions[{index}]: its type ({', '.join(KINDS)})")
        name = str(spec.pop("name", "") or f"{kind}_{index + 1}")
        value = spec.pop("value", None)
        components = spec.pop("components", None)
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
            return cls(str(kind), value, selection, comps, name)
        except ValueError as exc:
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


def force(where, value, name: str = "") -> Condition:
    """A total force spread over faces by their area, or shared by the nodes of a point."""
    return Condition("force", value, Selection.from_config(where), name=name)


def gravity(value, name: str = "") -> Condition:
    """The acceleration of gravity acting on the mass of the part."""
    return Condition("gravity", value, None, name=name)


__all__ = [
    "KINDS",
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
