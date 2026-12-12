"""The stiffness of a plate varying over a panel: graded architectures, plies of variable
angle and thickness, any field.

A field of a plate gives, at points ``(x, y)`` of a panel (its corner at the origin), the
entries of :func:`~morphogen.homogenization.plates.plate_stiffness` there, arrays over the
points: ``tensor`` (the stiffness ``[[A, B], [Bᵀ, D]]``, ``(n, 6, 6)``), and when known
``shear_stiffness`` (the transverse shear ``F``, ``(n, 2, 2)``), ``mass_moments`` (``∫ρ``,
``∫ρz`` and ``∫ρz²`` about the reference plane, ``(n, 3)``), ``thermal_resultants`` and
``swelling_resultants`` (the resultants of the plate held flat under a unit change of
temperature or of content, ``(n, 6)``) and ``thickness`` (``(n,)``). Its ``breaks`` are the
lines ``x = const`` and ``y = const`` where it may have a kink, where the quadratures of the
panel split their intervals.

* :class:`UniformPlate`: the homogenized plate of one cell everywhere (a dict of
  :func:`~morphogen.homogenization.plates.plate_stiffness`).
* :class:`GradedPlate`: a family of homogenized plates computed at a few values of a
  parameter of their cell (a relative density, a thickness of struts or of a sheet, an
  angle), interpolated in it (monotone cubic, or linear) where a field of the parameter
  takes it: the panel of a graded architecture, whose cell changes from point to point
  while staying periodic around each (the separation of scales).
* :class:`LaminatePlate`: plies of variable angle and thickness (:class:`~morphogen.
  shells.materials.Layer`), the classical theory of laminates at each point: ``A``,
  ``B``, ``D`` of the reduced stiffnesses of the plies turned by their angles, the
  transverse shear ``k Σ G t`` (``k = 5/6``), the moments of the mass and the resultants of
  their expansions, about the middle, the bottom or the top of the laminate. A laminate
  laid on a flat tool and thicker where its tows are sheared is flat on its bottom face:
  described about that face (``reference="bottom"``), its stiffness couples membrane and
  bending wherever it thickens.
* :class:`FunctionPlate`: any function of the points giving these entries.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from morphogen.shells.materials import Layer, plane_rotation
from morphogen.shells.paths import breaks_of, evaluate

__all__ = ["FunctionPlate", "GradedPlate", "LaminatePlate", "PlateField", "UniformPlate",
           "plate_field"]  # fmt: skip

#: The entries of a field of a plate and the shapes of their values at one point
ENTRIES = {
    "tensor": (6, 6),
    "shear_stiffness": (2, 2),
    "mass_moments": (3,),
    "thermal_resultants": (6,),
    "swelling_resultants": (6,),
    "thickness": (),
}
#: The reference planes of a laminate
REFERENCES = ("middle", "bottom", "top")


class PlateField:
    """A field of the stiffness of a plate over a panel (see the module)."""

    #: the lines where the field may have a kink: ``{"x": (...), "y": (...)}``
    breaks: dict = {}  # noqa: RUF012
    #: the entries the field gives (beyond ``tensor``)
    keys: tuple = ("tensor",)

    def at(self, x, y) -> dict:  # pragma: no cover - overridden
        """The entries of the plate at the points ``(x, y)`` (arrays of one shape)."""
        raise NotImplementedError

    def has(self, key: str) -> bool:
        return key in self.keys


def _check_entries(entries: dict, n: int, where: str) -> dict:
    out = {}
    if "tensor" not in entries:
        raise ValueError(f"{where}: the entry 'tensor' (the stiffness [[A, B], [B, D]])")
    for key, shape in ENTRIES.items():
        value = entries.get(key)
        if value is None:
            continue
        array = np.asarray(value, dtype=float)
        if array.shape == shape:
            array = np.broadcast_to(array, (n, *shape))
        if array.shape != (n, *shape) or not np.all(np.isfinite(array)):
            raise ValueError(f"{where}: {key} of the shape {(n, *shape)}, finite")
        out[key] = np.array(array)
    return out


class UniformPlate(PlateField):
    """The homogenized plate of one cell over the whole panel: ``stiffness``, a dict of
    :func:`~morphogen.homogenization.plates.plate_stiffness` (or any dict with its
    entries)."""

    def __init__(self, stiffness: dict) -> None:
        self.stiffness = _check_entries(dict(stiffness), 1, "the plate")
        self.keys = tuple(self.stiffness)
        self.breaks = {}

    def at(self, x, y) -> dict:
        n = np.size(x)
        return {key: np.broadcast_to(value[0], (n, *value.shape[1:])).copy()
                for key, value in self.stiffness.items()}  # fmt: skip


class FunctionPlate(PlateField):
    """A plate given by a ``function`` of the points: ``function(x, y)`` (arrays of one
    shape) returns a dict of the entries (see the module), each of the shape of one point
    (uniform) or of the points; ``keys``: the entries it gives beyond ``tensor``;
    ``breaks``: its kinks."""

    def __init__(self, function: Callable, *, keys=(), breaks=None) -> None:
        if not callable(function):
            raise ValueError("FunctionPlate: a function of the points")
        self.function = function
        self.keys = ("tensor", *(str(k) for k in keys if k != "tensor"))
        self.breaks = {str(k): tuple(float(v) for v in vs) for k, vs in dict(breaks or {}).items()}

    def at(self, x, y) -> dict:
        x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
        out = _check_entries(dict(self.function(x, y)), x.size, "FunctionPlate")
        missing = [key for key in self.keys if key not in out]
        if missing:
            raise ValueError(f"FunctionPlate: the function gives no {', '.join(missing)}")
        return out


class GradedPlate(PlateField):
    """A graded architecture: the homogenized plates ``stiffnesses`` (dicts of
    :func:`~morphogen.homogenization.plates.plate_stiffness`) of its cell at the increasing
    ``values`` of one of its parameters, interpolated (``kind``: ``"pchip"``, monotone
    cubic, or ``"linear"``) where the ``parameter`` (a number, a function of the points or
    a :class:`~morphogen.shells.paths.Field`) takes its value; within the range of the
    values. The entries are those all the plates give."""

    def __init__(self, values, stiffnesses, parameter, *, kind: str = "pchip") -> None:
        from scipy.interpolate import PchipInterpolator

        values = np.asarray(values, dtype=float).reshape(-1)
        stiffnesses = list(stiffnesses)
        if len(values) != len(stiffnesses) or len(values) < 2:
            raise ValueError("GradedPlate: two values of the parameter at least, one plate each")
        if np.any(np.diff(values) <= 0.0):
            raise ValueError("GradedPlate: the values of the parameter increasing")
        if kind not in ("pchip", "linear"):
            raise ValueError("GradedPlate: kind 'pchip' or 'linear'")
        tables = [_check_entries(dict(s), 1, "GradedPlate") for s in stiffnesses]
        self.keys = tuple(key for key in ENTRIES if all(key in t for t in tables))
        self.values, self.kind, self.parameter = values, kind, parameter
        self._data = {key: np.stack([t[key][0] for t in tables]) for key in self.keys}
        if kind == "pchip":
            self._interpolants = {key: PchipInterpolator(values, data, axis=0)
                                  for key, data in self._data.items()}  # fmt: skip
        self.breaks = breaks_of(parameter)

    def at(self, x, y) -> dict:
        x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
        p = evaluate(self.parameter, x, y)
        low, high = self.values[0], self.values[-1]
        span = high - low
        if np.any(p < low - 1e-9 * span) or np.any(p > high + 1e-9 * span):
            raise ValueError(f"GradedPlate: the parameter leaves [{low:g}, {high:g}], the range "
                             "of the plates computed")  # fmt: skip
        p = np.clip(p, low, high)
        out = {}
        for key in self.keys:
            if self.kind == "pchip":
                out[key] = np.asarray(self._interpolants[key](p))
            else:
                data = self._data[key].reshape(len(self.values), -1)
                columns = [np.interp(p, self.values, data[:, k]) for k in range(data.shape[1])]
                out[key] = np.stack(columns, axis=-1).reshape(p.size, *ENTRIES[key])
        out["tensor"] = 0.5 * (out["tensor"] + np.swapaxes(out["tensor"], -1, -2))
        return out


class LaminatePlate(PlateField):
    """Plies of variable angle and thickness (``layers``: :class:`~morphogen.shells.
    materials.Layer`, from the bottom up; their thickness and angle numbers, functions of
    ``(x, y)`` or fields), the classical theory of laminates at each point (see the
    module) about the ``reference`` plane: the ``"middle"`` of the laminate, its
    ``"bottom"`` or its ``"top"`` face; ``shear_factor``: the factor ``k`` of the
    transverse shear ``k Σ G t``."""

    def __init__(
        self, layers, *, reference: str = "middle", shear_factor: float = 5.0 / 6.0
    ) -> None:
        layers = [layer if isinstance(layer, Layer) else Layer(*layer) for layer in layers]
        if not layers:
            raise ValueError("LaminatePlate: one ply at least")
        if reference not in REFERENCES:
            raise ValueError(f"LaminatePlate: reference one of {', '.join(REFERENCES)}")
        if not float(shear_factor) > 0.0:
            raise ValueError("LaminatePlate: a positive shear factor")
        self.layers, self.reference, self.shear_factor = layers, reference, float(shear_factor)
        self._q = [layer.material.reduced() for layer in layers]
        self._g = [layer.material.shear() for layer in layers]
        self._alpha = [layer.material.plane_expansion() for layer in layers]
        self._rho = [layer.material.density for layer in layers]
        keys = ["tensor", "shear_stiffness", "thickness"]
        if any(r > 0.0 for r in self._rho):
            keys.append("mass_moments")
        if any(np.any(a != 0.0) for a in self._alpha):
            keys.append("thermal_resultants")
        self.keys = tuple(keys)
        fields = [layer.thickness for layer in layers] + [layer.angle for layer in layers]
        self.breaks = {k: v for k, v in breaks_of(*fields).items() if k in ("x", "y")}

    def at(self, x, y) -> dict:
        x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
        n = x.size
        t = np.stack([evaluate(layer.thickness, x, y) for layer in self.layers])
        if np.any(t <= 0.0):
            raise ValueError("LaminatePlate: a ply of zero or negative thickness")
        h = t.sum(axis=0)
        start = {"middle": -0.5 * h, "bottom": np.zeros(n), "top": -h}[self.reference]
        z = start + np.concatenate([np.zeros((1, n)), np.cumsum(t, axis=0)])
        a, b, d = np.zeros((n, 3, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
        f, nt, mt = np.zeros((n, 2, 2)), np.zeros((n, 3)), np.zeros((n, 3))
        mass = np.zeros((n, 3))
        for k, layer in enumerate(self.layers):
            stress, strain, vector = plane_rotation(evaluate(layer.angle, x, y))
            q = stress @ self._q[k] @ np.swapaxes(stress, -1, -2)
            g = vector @ self._g[k] @ np.swapaxes(vector, -1, -2)
            z0, z1 = z[k], z[k + 1]
            m1, m2, m3 = z1 - z0, 0.5 * (z1**2 - z0**2), (z1**3 - z0**3) / 3.0
            a += q * m1[:, None, None]
            b += q * m2[:, None, None]
            d += q * m3[:, None, None]
            f += g * m1[:, None, None]
            alpha = strain @ self._alpha[k]
            qa = np.einsum("nij,nj->ni", q, alpha)
            nt -= qa * m1[:, None]
            mt -= qa * m2[:, None]
            mass += self._rho[k] * np.stack([m1, m2, m3], axis=1)
        tensor = np.zeros((n, 6, 6))
        tensor[:, :3, :3], tensor[:, :3, 3:], tensor[:, 3:, :3], tensor[:, 3:, 3:] = (
            a, b, np.swapaxes(b, -1, -2), d)  # fmt: skip
        out = {"tensor": tensor, "shear_stiffness": self.shear_factor * f, "thickness": h}
        if "mass_moments" in self.keys:
            out["mass_moments"] = mass
        if "thermal_resultants" in self.keys:
            out["thermal_resultants"] = np.concatenate([nt, mt], axis=1)
        return out


def plate_field(value) -> PlateField:
    """A field of a plate from what describes it: a :class:`PlateField` as it is, a dict of
    :func:`~morphogen.homogenization.plates.plate_stiffness` (uniform), a function of the
    points (:class:`FunctionPlate`) or a sequence of :class:`~morphogen.shells.materials.
    Layer` (a laminate about its middle)."""
    if isinstance(value, PlateField):
        return value
    if isinstance(value, dict):
        return UniformPlate(value)
    if callable(value):
        return FunctionPlate(value)
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, Layer) for v in value):
        return LaminatePlate(value)
    raise ValueError("plate: a field of a plate, a dict of plate_stiffness, a function of the "
                     "points or a list of layers")  # fmt: skip
