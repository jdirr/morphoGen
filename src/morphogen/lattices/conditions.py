"""The boundary conditions and loads of a lattice structure of beams: what they act on (the
nodes of a :class:`NodeSelection`), and what they prescribe (:class:`Load`).

**Selections.** ``plane`` (the nodes on a plane ``{x: value}``, ``value`` a coordinate or
``min``/``max``, the faces of the box of the nodes), ``box`` (the nodes inside a box
``[[x0, y0, z0], [x1, y1, z1]]``), ``sphere`` (``{center, radius}``), ``point`` (the node
nearest to a point), ``nodes`` (their indices) and ``cells`` (the nodes of the struts of
some cells: indices of the cells); several keys select the nodes that meet all of them.

**Conditions.** A node carries six degrees of freedom, the components ``x, y, z`` of its
displacement and ``rx, ry, rz`` of its rotation:

``fixed``
    the components held at zero (``components``: all six by default, a clamp; ``xyz``, a
    pin; ``x``, a plane of symmetry or a roller);
``displacement``
    prescribed components (``value``: a mapping ``{x: ..., rz: ...}`` of some, or a vector
    of three displacements or six components);
``force``
    a force ``value`` (a vector), shared equally by the nodes selected (``per_node``:
    each node bears it whole);
``moment``
    a moment ``value`` (a vector), shared as a force;
``gravity``
    the acceleration ``value`` (a vector) acting on the mass of the struts (the density of
    their material), half of each strut at each of its nodes; it selects nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen._utils import as_integer, as_number, as_numbers

#: The degrees of freedom of a node
COMPONENTS = ("x", "y", "z", "rx", "ry", "rz")
#: The kinds of conditions
KINDS = ("fixed", "displacement", "force", "moment", "gravity")
#: The keys of a selection
SELECTION_KEYS = ("plane", "box", "sphere", "point", "nodes", "cells")
#: The tolerance of the plane selections, relative to the diagonal of the box of the nodes
PLANE_TOLERANCE = 1e-6


def _axis(name) -> int:
    key = str(name).lower()
    if key in ("0", "1", "2"):
        return int(key)
    if key not in ("x", "y", "z"):
        raise ValueError(f"axis: x, y or z, got {name!r}")
    return "xyz".index(key)


def components_of(spec) -> tuple[int, ...]:
    """The indices of the components of ``spec``: ``"all"``, ``"xyz"`` (the translations),
    ``"rxryrz"`` or ``"rotations"``, a list of names of :data:`COMPONENTS`."""
    if spec is None or (isinstance(spec, str) and spec.lower() in ("all", "")):
        return tuple(range(6))
    if isinstance(spec, str):
        key = spec.lower().replace(" ", "").replace(",", "")
        if key in ("translations", "xyz"):
            return (0, 1, 2)
        if key in ("rotations", "rxryrz"):
            return (3, 4, 5)
        out, i = [], 0
        while i < len(key):
            name = key[i : i + 2] if key[i] == "r" else key[i]
            if name not in COMPONENTS:
                raise ValueError(f"components: names of {', '.join(COMPONENTS)}, got {spec!r}")
            out.append(COMPONENTS.index(name))
            i += len(name)
        return tuple(sorted(set(out)))
    out = []
    for c in spec:
        name = str(c).lower()
        if name not in COMPONENTS:
            raise ValueError(f"components: names of {', '.join(COMPONENTS)}, got {c!r}")
        out.append(COMPONENTS.index(name))
    return tuple(sorted(set(out)))


@dataclass(frozen=True)
class NodeSelection:
    """The nodes a condition acts on (see the module)."""

    plane: tuple | None = None
    box: tuple | None = None
    sphere: tuple | None = None
    point: tuple | None = None
    nodes: tuple | None = None
    cells: tuple | None = None

    @classmethod
    def from_config(cls, spec) -> NodeSelection:
        if isinstance(spec, NodeSelection):
            return spec
        if not isinstance(spec, dict) or not spec:
            raise ValueError(f"a selection is a mapping of {', '.join(SELECTION_KEYS)}")
        unknown = sorted(set(spec) - set(SELECTION_KEYS))
        if unknown:
            raise ValueError(f"selection: unknown keys {unknown}; allowed: {SELECTION_KEYS}")
        out = {}
        if "plane" in spec:
            plane = spec["plane"]
            if not isinstance(plane, dict) or len(plane) != 1:
                raise ValueError("selection.plane: one axis and its value, {x: min}")
            ((axis, value),) = plane.items()
            if isinstance(value, str) and value.lower() not in ("min", "max"):
                raise ValueError("selection.plane: a coordinate, min or max")
            value = value.lower() if isinstance(value, str) else as_number(value, "selection.plane")
            out["plane"] = (_axis(axis), value)
        if "box" in spec:
            box = as_numbers(spec["box"], "selection.box")
            if box.shape != (2, 3):
                raise ValueError("selection.box: [[x0, y0, z0], [x1, y1, z1]]")
            out["box"] = tuple(map(tuple, box))
        if "sphere" in spec:
            s = spec["sphere"]
            if not isinstance(s, dict) or set(s) != {"center", "radius"}:
                raise ValueError(f"selection.sphere: {{center: [x, y, z], radius: r}}, got {s!r}")
            center = as_numbers(s["center"], "selection.sphere.center").reshape(-1)
            if center.shape != (3,):
                raise ValueError("selection.sphere.center: [x, y, z]")
            radius = as_number(s["radius"], "selection.sphere.radius")
            out["sphere"] = (tuple(center.tolist()), radius)
        if "point" in spec:
            p = as_numbers(spec["point"], "selection.point").reshape(-1)
            if p.shape != (3,):
                raise ValueError("selection.point: [x, y, z]")
            out["point"] = tuple(p)
        for key in ("nodes", "cells"):
            if key in spec:
                numbers = as_numbers(spec[key], f"selection.{key}")
                out[key] = tuple(as_integer(v, f"selection.{key}") for v in np.ravel(numbers))
        return cls(**out)

    def to_dict(self) -> dict:
        out = {}
        if self.plane is not None:
            out["plane"] = {"xyz"[self.plane[0]]: self.plane[1]}
        if self.box is not None:
            out["box"] = [list(c) for c in self.box]
        if self.sphere is not None:
            out["sphere"] = {"center": list(self.sphere[0]), "radius": self.sphere[1]}
        if self.point is not None:
            out["point"] = list(self.point)
        for key in ("nodes", "cells"):
            if getattr(self, key) is not None:
                out[key] = list(getattr(self, key))
        return out

    def describe(self) -> str:
        return ", ".join(f"{k} {v}" for k, v in self.to_dict().items())

    def select(self, structure) -> np.ndarray:
        """The indices of the nodes of ``structure`` (a
        :class:`~morphogen.lattices.structure.LatticeStructure`) it selects."""
        p = structure.nodes
        n = len(p)
        mask = np.ones(n, dtype=bool)
        used = np.zeros(n, dtype=bool)
        used[structure.struts.ravel()] = True
        lo, hi = (p[used].min(axis=0), p[used].max(axis=0)) if used.any() else (p.min(0), p.max(0))
        tol = PLANE_TOLERANCE * max(float(np.linalg.norm(hi - lo)), 1e-300)
        if self.plane is not None:
            a, value = self.plane
            target = lo[a] if value == "min" else hi[a] if value == "max" else float(value)
            mask &= np.abs(p[:, a] - target) <= tol
        if self.box is not None:
            b = np.asarray(self.box)
            mask &= np.all((p >= b[0] - tol) & (p <= b[1] + tol), axis=1)
        if self.sphere is not None:
            c, r = self.sphere
            mask &= np.linalg.norm(p - np.asarray(c), axis=1) <= r + tol
        if self.nodes is not None:
            idx = np.asarray(self.nodes, dtype=np.int64)
            if np.any((idx < 0) | (idx >= n)):
                raise ValueError(f"selection.nodes: indices from 0 to {n - 1}")
            chosen = np.zeros(n, dtype=bool)
            chosen[idx] = True
            mask &= chosen
        if self.cells is not None:
            cells = np.asarray(self.cells, dtype=np.int64)
            hit = np.isin(structure.sharing, cells).any(axis=1)
            chosen = np.zeros(n, dtype=bool)
            chosen[structure.struts[hit].ravel()] = True
            mask &= chosen
        mask &= used
        if self.point is not None:
            candidates = np.flatnonzero(mask)
            if len(candidates):
                d = np.linalg.norm(p[candidates] - np.asarray(self.point), axis=1)
                return candidates[[int(np.argmin(d))]]
        return np.flatnonzero(mask)


@dataclass(frozen=True)
class Load:
    """A condition (see the module): its ``kind`` (:data:`KINDS`), the nodes it acts on
    (``where``, None for gravity), its ``value`` (a vector, or a mapping of components),
    its ``components`` (fixed), whether each node bears a force or moment whole
    (``per_node``) and its ``name``."""

    kind: str
    where: NodeSelection | None = None
    value: object = None
    components: tuple = (0, 1, 2, 3, 4, 5)
    per_node: bool = False
    name: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"condition: one of {', '.join(KINDS)}, got {self.kind!r}")
        if self.kind == "gravity":
            if self.where is not None:
                raise ValueError("gravity: acts on every strut, it selects nothing")
        elif self.where is None:
            raise ValueError(f"{self.kind}: the nodes it acts on ('where')")
        if self.kind in ("force", "moment", "gravity"):
            v = as_numbers(self.value, self.kind).reshape(-1)
            if v.shape != (3,) or not np.all(np.isfinite(v)):
                raise ValueError(f"{self.kind}: a vector of three finite values")
        if self.kind == "displacement":
            self.prescribed()

    @property
    def label(self) -> str:
        return self.name or self.kind

    def prescribed(self) -> dict[int, float]:
        """The prescribed components and their values (fixed and displacement)."""
        if self.kind == "fixed":
            return {c: 0.0 for c in self.components}
        if self.kind != "displacement":
            return {}
        if isinstance(self.value, dict):
            out = {}
            for key, v in self.value.items():
                name = str(key).lower()
                if name not in COMPONENTS:
                    raise ValueError(f"displacement: components of {', '.join(COMPONENTS)}")
                out[COMPONENTS.index(name)] = float(v)
            if not out:
                raise ValueError("displacement: at least one component")
            return out
        v = np.asarray(self.value, dtype=float).reshape(-1)
        if v.shape not in ((3,), (6,)) or not np.all(np.isfinite(v)):
            raise ValueError("displacement: a mapping of components, or 3 or 6 values")
        return {i: float(x) for i, x in enumerate(v)}

    @classmethod
    def from_config(cls, spec, index: int = 0) -> Load:
        if isinstance(spec, Load):
            return spec
        if not isinstance(spec, dict) or "type" not in spec:
            raise ValueError(
                f"condition {index}: a mapping with its type ({', '.join(KINDS)}, pinned)"
            )
        allowed = {"type", "where", "value", "components", "per_node", "name"}
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise ValueError(
                f"condition {index}: unknown keys {unknown}; allowed: {sorted(allowed)}"
            )
        kind = spec["type"]
        where = spec.get("where")
        components = spec.get("components", "all")
        if kind == "pinned":  # the translations held, the rotations free
            kind, components = "fixed", spec.get("components", "xyz")
        return cls(
            kind=kind,
            where=None if where is None else NodeSelection.from_config(where),
            value=spec.get("value"),
            components=components_of(components),
            per_node=bool(spec.get("per_node", False)),
            name=str(spec.get("name", "")),
        )

    def to_dict(self) -> dict:
        out = {"type": self.kind}
        if self.where is not None:
            out["where"] = self.where.to_dict()
        if self.value is not None:
            out["value"] = (
                dict(self.value)
                if isinstance(self.value, dict)
                else np.asarray(self.value, dtype=float).tolist()
            )
        if self.kind == "fixed":
            out["components"] = [COMPONENTS[c] for c in self.components]
        if self.per_node:
            out["per_node"] = True
        if self.name:
            out["name"] = self.name
        return out


def _where(where) -> NodeSelection:
    return NodeSelection.from_config(where)


def fixed(where, components="all", name: str = "") -> Load:
    """The ``components`` of the nodes held at zero (all six: a clamp)."""
    return Load("fixed", _where(where), components=components_of(components), name=name)


def pinned(where, name: str = "") -> Load:
    """The translations of the nodes held at zero, their rotations free."""
    return fixed(where, "xyz", name)


def displacement(where, value, name: str = "") -> Load:
    """Prescribed components of the nodes (a mapping ``{x: ...}``, or 3 or 6 values)."""
    return Load("displacement", _where(where), value=value, name=name)


def force(where, value, *, per_node: bool = False, name: str = "") -> Load:
    """A force shared equally by the nodes (each bears it whole with ``per_node``)."""
    return Load("force", _where(where), value=tuple(np.ravel(value)), per_node=per_node, name=name)


def moment(where, value, *, per_node: bool = False, name: str = "") -> Load:
    """A moment shared equally by the nodes (each bears it whole with ``per_node``)."""
    return Load("moment", _where(where), value=tuple(np.ravel(value)), per_node=per_node, name=name)


def gravity(value, name: str = "") -> Load:
    """The weight of the struts under the acceleration ``value``."""
    return Load("gravity", None, value=tuple(np.ravel(value)), name=name)


def loads_of(specs) -> list[Load]:
    """The conditions of a list of :class:`Load` or of their mappings."""
    if specs is None:
        return []
    if isinstance(specs, (Load, dict)):
        specs = [specs]
    return [Load.from_config(s, i) for i, s in enumerate(specs)]
