"""The gradients of a lattice structure and the expressions of its mappings.

**Gradients.** A gradient varies a property of the cells across the lattice: the
``radius`` of their struts (of all their families or of some), the size of the cells
along an axis (``cell_size``), or their ``material``. Each is a factor of the base value
(the material: the index of a material) along a reduced coordinate ``t`` from 0 to 1:
the position of the centre of each cell along an axis (``x``, ``y``, ``z``) between the
lower and upper faces of the lattice, or its distance to an axis (``radial``) over the
largest such distance; for the size of the cells, the index of the cell along its axis,
``t = (i + 1/2) / n``. The profiles are those of the graded models
(:func:`morphogen.models.graded.profile_values`): ``linear``, ``power``,
``exponential``, ``steps``, ``sigmoid``, and two that rise to the middle and come back:

* ``parabolic``: ``P0 + (P1 - P0) 4t(1 - t)``, ``P1`` at the middle;
* ``sine``: ``P0 + (P1 - P0) sin(pi t)``.

Several gradients multiply their factors (a radius graded along ``x`` and along ``z``).

**Expressions.** The mappings of configuration files (a surface ``z + f(x, y)``, any
mapping of the coordinates) are written as arithmetic expressions of ``x``, ``y``, ``z``
(and ``r``, ``theta`` about the ``z`` axis), the constants ``pi`` and ``e``, the
operators ``+ - * / **`` and the functions of :data:`FUNCTIONS`: they are read by the
abstract syntax tree of Python and evaluated by NumPy, nothing else run.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass

import numpy as np

from morphogen._utils import as_numbers, read_options
from morphogen.models.graded import PROFILES as _GRADED_PROFILES
from morphogen.models.graded import profile_values

#: The properties of the cells that a gradient varies
PROPERTIES = ("radius", "cell_size", "material")
#: The profiles of a gradient
PROFILES = (*_GRADED_PROFILES, "parabolic", "sine")
#: The coordinates of a gradient
ALONG = ("x", "y", "z", "radial")
_AXES = {"x": 0, "y": 1, "z": 2}


def axis_index(name) -> int:
    """The index of an axis given as ``x``, ``y``, ``z`` or 0, 1, 2."""
    key = str(name).lower()
    if key in ("0", "1", "2"):
        return int(key)
    if key not in _AXES:
        raise ValueError(f"axis: x, y or z, got {name!r}")
    return _AXES[key]


@dataclass(frozen=True)
class Gradient:
    """A gradient of a ``property`` of the cells (:data:`PROPERTIES`) ``along`` a
    coordinate (:data:`ALONG`; ``radial``: the distance to the axis ``axis`` through
    ``center``, by default the centre of the lattice), by a ``profile`` (:data:`PROFILES`)
    between the factors ``values`` at ``t = 0`` and ``t = 1`` (``steps``: the factor of each
    step; for the material, the indices of the materials of the steps), with the
    ``exponent`` of ``power``, the ``centre`` and ``width`` of ``sigmoid``; a radius
    gradient applies to the ``families`` named (indices or names; all by default)."""

    property: str = "radius"
    along: str = "x"
    profile: str = "linear"
    values: tuple[float, ...] = (1.0, 2.0)
    exponent: float = 2.0
    centre: float = 0.5
    width: float = 0.1
    axis: str = "z"
    center: tuple[float, float, float] | None = None
    families: tuple | None = None

    def __post_init__(self) -> None:
        if self.property not in PROPERTIES:
            raise ValueError(f"gradient.property: one of {', '.join(PROPERTIES)}")
        along = str(self.along).lower()
        if along in ("0", "1", "2"):
            along = "xyz"[int(along)]
        object.__setattr__(self, "along", along)
        if along not in ALONG:
            raise ValueError(f"gradient.along: one of {', '.join(ALONG)}")
        if self.property == "cell_size" and along == "radial":
            raise ValueError("gradient: the size of the cells varies along x, y or z")
        if self.property == "material" and self.profile != "steps":
            object.__setattr__(self, "profile", "steps")
        if self.profile not in PROFILES:
            raise ValueError(f"gradient.profile: one of {', '.join(PROFILES)}")
        values = tuple(np.atleast_1d(as_numbers(self.values, "gradient.values")).tolist())
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError("gradient.values: finite numbers")
        if self.profile != "steps" and len(values) != 2:
            raise ValueError(f"gradient.values: the factors at t = 0 and t = 1 ({self.profile})")
        if self.property == "material":
            if any(v < 0 or v != int(v) for v in values):
                raise ValueError("gradient.values: the indices of the materials of the steps")
        elif any(v <= 0 for v in values):
            raise ValueError("gradient.values: positive factors")
        object.__setattr__(self, "values", values)
        axis_index(self.axis)
        if self.center is not None:
            c = tuple(np.ravel(as_numbers(self.center, "gradient.center")).tolist())
            if len(c) != 3:
                raise ValueError("gradient.center: three coordinates")
            object.__setattr__(self, "center", c)
        if self.families is not None:
            fam = self.families
            fam = (fam,) if isinstance(fam, (str, int)) else tuple(fam)
            object.__setattr__(self, "families", fam)

    @classmethod
    def from_config(cls, spec) -> Gradient:
        """A gradient of a mapping of its fields."""
        if isinstance(spec, Gradient):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("a gradient is a mapping {property, along, profile, values, ...}")
        return cls(**read_options("gradient", spec, cls))

    def factor(self, t) -> np.ndarray:
        """The factor (the material index) at the reduced coordinates ``t``."""
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
        p0, p1 = self.values[0], self.values[-1]
        if self.profile == "parabolic":
            return p0 + (p1 - p0) * 4.0 * t * (1.0 - t)
        if self.profile == "sine":
            return p0 + (p1 - p0) * np.sin(np.pi * t)
        return profile_values(
            self.profile,
            self.values,
            t,
            exponent=self.exponent,
            centre=self.centre,
            width=self.width,
        )

    def reduced(self, centres: np.ndarray, lower, upper) -> np.ndarray:
        """The reduced coordinate ``t`` of points (the centres of the cells) in the box of
        the lattice ``[lower, upper]``."""
        p = np.asarray(centres, dtype=float).reshape(-1, 3)
        lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if self.along != "radial":
            a = _AXES[self.along]
            return (p[:, a] - lo[a]) / max(hi[a] - lo[a], 1e-300)
        a = axis_index(self.axis)
        c = 0.5 * (lo + hi) if self.center is None else np.asarray(self.center)
        d = p - c
        d[:, a] = 0.0
        r = np.linalg.norm(d, axis=1)
        top = float(r.max()) if len(r) else 0.0
        return r / top if top > 0 else np.zeros(len(r))


def gradients_of(specs) -> tuple[Gradient, ...]:
    """The gradients of a list of specifications (or of one)."""
    if specs is None:
        return ()
    if isinstance(specs, (Gradient, dict)):
        specs = [specs]
    if not isinstance(specs, (list, tuple)):
        raise ValueError(f"gradients: a gradient, or a list of them, got {specs!r}")
    return tuple(Gradient.from_config(s) for s in specs)


# -- expressions --------------------------------------------------------------------------

#: The functions of the expressions
FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "tanh": np.tanh,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "arctan2": np.arctan2,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "sign": np.sign,
    "floor": np.floor,
    "where": np.where,
}
#: The constants of the expressions
CONSTANTS = {"pi": math.pi, "e": math.e}
#: The variables of the expressions
VARIABLES = ("x", "y", "z", "r", "theta")
_BINARY = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Pow: np.power,
    ast.Mod: np.mod,
}
_COMPARE = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal}


class Expression:
    """An arithmetic expression of the coordinates (see the module), parsed once."""

    def __init__(self, text: str):
        self.text = str(text)
        try:
            self._tree = ast.parse(self.text.strip(), mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"expression {text!r}: not an expression ({exc.msg})") from exc
        self._check(self._tree)

    def _check(self, node) -> None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"expression {self.text!r}: numbers only")
        elif isinstance(node, ast.Name):
            if node.id not in VARIABLES and node.id not in CONSTANTS:
                raise ValueError(
                    f"expression {self.text!r}: unknown name {node.id!r} "
                    f"(variables {', '.join(VARIABLES)}; pi, e)"
                )
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY:
                raise ValueError(f"expression {self.text!r}: operators + - * / ** %")
            self._check(node.left)
            self._check(node.right)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                raise ValueError(f"expression {self.text!r}: unary + and - only")
            self._check(node.operand)
        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1 or type(node.ops[0]) not in _COMPARE:
                raise ValueError(f"expression {self.text!r}: one comparison < <= > >=")
            self._check(node.left)
            self._check(node.comparators[0])
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                raise ValueError(
                    f"expression {self.text!r}: functions {', '.join(sorted(FUNCTIONS))}"
                )
            if node.keywords:
                raise ValueError(f"expression {self.text!r}: no keyword arguments")
            for a in node.args:
                self._check(a)
        else:
            raise ValueError(f"expression {self.text!r}: {type(node).__name__} not allowed")

    def __call__(self, points) -> np.ndarray:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        names = {
            "x": p[:, 0],
            "y": p[:, 1],
            "z": p[:, 2],
            "r": np.hypot(p[:, 0], p[:, 1]),
            "theta": np.arctan2(p[:, 1], p[:, 0]),
        }
        names.update(CONSTANTS)
        out = self._eval(self._tree, names)
        return np.broadcast_to(np.asarray(out, dtype=float), (len(p),)).copy()

    def _eval(self, node, names):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](
                self._eval(node.left, names), self._eval(node.right, names)
            )
        if isinstance(node, ast.UnaryOp):
            value = self._eval(node.operand, names)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Compare):
            op = _COMPARE[type(node.ops[0])]
            return op(self._eval(node.left, names), self._eval(node.comparators[0], names)).astype(
                float
            )
        return FUNCTIONS[node.func.id](*(self._eval(a, names) for a in node.args))

    def __repr__(self) -> str:
        return f"Expression({self.text!r})"
