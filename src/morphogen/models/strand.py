"""Stranded structures: wires laid in helices about an axis, layer upon layer (spiral
strands, the strands of cords and of electrical conductors), and strands laid about a
core (wire ropes, cables of strands).

* **Layers.** A strand is a sequence of layers from its axis out (:class:`Layer`): the
  layer ``k`` holds ``n_k`` wires of radius ``r_k`` whose centrelines are helices of
  radius ``R_k`` about the axis and of lay length ``p_k`` (the length along the axis of
  one turn), right-handed (Z lay) or left-handed (S lay), equally spaced in angle: the
  wire ``j`` passes at the angle ``φ_k + 2π j / n_k ± 2π z / p_k`` at the height ``z``. A
  first layer of one wire is the straight core. The lay angle ``α_k`` between a wire and
  the axis has ``tan α_k = 2π R_k / p_k``; across the axis the section of a wire is about
  an ellipse of half axes ``r_k`` and ``r_k / cos α_k`` (Costello 1990).
* **Radii.** Unless it is given (``helix_radius``), a layer lies on the layers below it: the
  smallest ``R_k`` at which its wires enter neither the wires below nor each other. Two
  helices on coaxial cylinders are nowhere closer than the difference of their radii, and
  helices of different lay lengths or directions cross, where they are that close: a wire
  of a crossing layer lies on the envelope of the layer below (``R_k = R_j + r_j + r_k``).
  Helices of the same lay (equal lay: the parallel-lay strands of Seale, Warrington,
  filler wires) keep their distance along the strand, and a wire sinks into the valley
  between two wires below, to the radius where it touches them. The wires of a layer touch
  each other side by side (a closed layer) at the radius where the distance between two
  neighbouring helices, ``2π / n_k`` apart, is ``2 r_k``. The distance between two
  helices of one lay, of radii ``R_a`` and ``R_b`` and of the angle ``δ`` apart, is that of
  the screw symmetry they share: the least, over the shift ``u`` along the axis, of
  ``R_a² + R_b² - 2 R_a R_b cos(δ + 2π u / p) + u²``.
* **Period.** A layer is invariant under the screw motion of a translation ``p_k / n_k``
  along the axis and a turn of ``2π / n_k`` about it, its cross-section under the
  translation alone: in a cell periodic along the axis, of length ``L``, the lay length of
  each group of layers of one lay is made ``g L / m`` (``g`` the greatest common divisor of
  their numbers of wires, ``m`` the nearest whole number), within ``tolerance`` of the one
  asked for; the wires that leave the cell at one end enter it at the other as other wires
  of their layer. :func:`cell_length` gives the shortest cell within a tolerance.
* **Wires.** Each wire is a polyline along its centreline, its nodes close enough for its
  sag to stay below a thousandth of its radius, and its tube the union of the capsules of
  its segments (:mod:`morphogen.kernels.strand`): the signed distance to it is exact. The
  phase of a wire is that of its layer (the core 1, the layers next 2, 3...; ``merge``: all
  of them 1; ``phase`` per layer), the matrix around them the phase 0. Each segment is a
  label of its own, the axis 3 of its material along it and the axis 1 toward the axis of
  the strand, so that anisotropic wires (the fibres of synthetic ropes) are turned along
  them.

The volume of a wire is that of its tube, ``π r²`` times its length, the lengths of the
helices ``1 / cos α_k`` times that of the axis: per unit length of the strand, the area of
its metal ``Σ n_k π r_k² / cos α_k``, which the volume fraction of a cell divides by the
area of its cross-section (:meth:`Strand.theory`).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from morphogen._utils import as_number
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import strand as kernel
from morphogen.models.base import Microstructure, Model, param, register, register_kind

#: The directions of lay: right-handed (Z) and left-handed (S) helices
DIRECTIONS = {"Z": 1, "S": -1}
#: The largest relative change of a lay length that makes a strand periodic in its cell
TOLERANCE = 0.1
#: The largest sag of the polylines of the wires, relative to their radius
SAG = 1e-3
#: The most nodes along a wire in a cell
MAX_NODES = 20_000
_MAX_CELLS_PER_AXIS = 256
_MAX_CELLS = 2**22


@dataclass(frozen=True)
class Layer:
    """One layer of a strand (see the module): its number of wires, their radius, their lay
    length (``inf``: straight) and direction (1: Z, right-handed; -1: S), the radius of
    their helices (None: on the layers below), the angle of its first wire at the height 0
    (radians), its phase (None: its rank, the core 1) and, instead of the lay length, the
    lay angle (radians) that gives it from the radius of the helices."""

    wires: int
    radius: float
    lay_length: float = math.inf
    direction: int = 1
    helix_radius: float | None = None
    offset: float = 0.0
    phase: int | None = None
    lay_angle: float | None = None

    @property
    def pitch(self) -> float:
        """The signed reduced pitch ``c = ±p / 2π`` of the helices (``inf``: straight)."""
        if not math.isfinite(self.lay_length):
            return math.inf
        return self.direction * self.lay_length / (2.0 * math.pi)

    def to_dict(self) -> dict:
        out = {"wires": self.wires, "radius": self.radius,
               "direction": "Z" if self.direction > 0 else "S"}  # fmt: skip
        if math.isfinite(self.lay_length):
            out["lay_length"] = self.lay_length
        for key in ("helix_radius", "phase"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.offset:
            out["offset"] = math.degrees(self.offset)
        return out


_LAYER_KEYS = {"wires", "radius", "diameter", "lay_length", "lay_angle", "direction",
               "helix_radius", "offset", "phase"}  # fmt: skip


def layers_from_config(spec) -> list[Layer]:
    """The layers of a configuration: mappings of ``wires``, ``radius`` (or
    ``diameter``), ``lay_length`` (or ``lay_angle``, degrees), ``direction`` (``Z`` or
    ``S``), and optionally ``helix_radius``, ``offset`` (degrees) and ``phase``."""
    if isinstance(spec, dict) or not isinstance(spec, (list, tuple)) or not spec:
        raise ValueError("layers: a list of layers (mappings of wires, radius, lay_length...)")
    out = []
    for k, item in enumerate(spec):
        if isinstance(item, Layer):
            out.append(item)
            continue
        if not isinstance(item, dict):
            raise ValueError(f"layers[{k}]: a mapping of wires, radius, lay_length...")
        unknown = sorted(set(item) - _LAYER_KEYS)
        if unknown:
            raise ValueError(f"layers[{k}]: unknown keys {unknown}; valid keys: "
                             f"{', '.join(sorted(_LAYER_KEYS))}")  # fmt: skip
        wires = item.get("wires", 1)
        number = as_number(wires, f"layers[{k}].wires")
        if isinstance(wires, bool) or not number.is_integer() or number < 1:
            raise ValueError(f"layers[{k}].wires: a whole number of wires, at least 1")
        if ("radius" in item) == ("diameter" in item):
            raise ValueError(f"layers[{k}]: give the radius or the diameter of its wires")
        size = "radius" if "radius" in item else "diameter"
        radius = as_number(item[size], f"layers[{k}].{size}")
        radius = radius if size == "radius" else 0.5 * radius
        if not radius > 0.0:
            raise ValueError(f"layers[{k}]: the radius of its wires must be positive")
        direction = item.get("direction", "Z")
        if isinstance(direction, str):
            if direction.upper() not in DIRECTIONS:
                raise ValueError(f"layers[{k}].direction: Z (right-handed) or S (left-handed)")
            direction = DIRECTIONS[direction.upper()]
        elif direction not in (1, -1):
            raise ValueError(f"layers[{k}].direction: Z (right-handed) or S (left-handed)")
        if "lay_length" in item and "lay_angle" in item:
            raise ValueError(f"layers[{k}]: give the lay length or the lay angle, not both")
        lay, angle = math.inf, None
        if item.get("lay_length") is not None:
            lay = as_number(item["lay_length"], f"layers[{k}].lay_length")
            if not lay > 0.0:
                raise ValueError(f"layers[{k}].lay_length: positive (or none: straight)")
        elif item.get("lay_angle") is not None:
            deg = as_number(item["lay_angle"], f"layers[{k}].lay_angle")
            if not 0.0 <= deg < 90.0:
                raise ValueError(f"layers[{k}].lay_angle: from 0 to 90 degrees")
            angle = math.radians(deg)
            lay = math.inf if deg == 0.0 else lay
        helix = item.get("helix_radius")
        if helix is not None:
            helix = float(helix)
            if helix < 0.0:
                raise ValueError(f"layers[{k}].helix_radius: zero or positive")
        phase = item.get("phase")
        if phase is not None:
            if isinstance(phase, bool) or int(phase) != phase or not 1 <= int(phase) <= 255:
                raise ValueError(f"layers[{k}].phase: a whole number from 1 to 255")
            phase = int(phase)
        out.append(Layer(int(wires), radius, lay, int(direction), helix,
                         math.radians(float(item.get("offset", 0.0))), phase, angle))  # fmt: skip
    return out


# -- distances between helices -----------------------------------------------------------


def same_lay_distance(ra: float, rb: float, c: float, deltas) -> np.ndarray:
    """The least distance between two coaxial helices of one lay (the reduced pitch ``c``,
    ``inf`` for straight lines), of radii ``ra`` and ``rb``, the second ``δ`` ahead in
    angle at each height (one value per angle of ``deltas``): the least, over the shift
    ``u`` along the axis, of ``ra² + rb² - 2 ra rb cos(δ + u / c) + u²``, sampled over
    ``|u| <= ra + rb`` (beyond, ``u²`` alone exceeds its value at ``u = 0``) and refined by
    Newton's method."""
    deltas = np.atleast_1d(np.asarray(deltas, dtype=float))
    base = ra * ra + rb * rb
    if not math.isfinite(c) or ra == 0.0 or rb == 0.0:
        return np.sqrt(np.maximum(base - 2.0 * ra * rb * np.cos(deltas), 0.0))
    span = ra + rb
    u = np.linspace(-span, span, 2001)
    f = base - 2.0 * ra * rb * np.cos(deltas[:, None] + u[None, :] / c) + u[None, :] ** 2
    i = np.argmin(f, axis=1)
    best = f[np.arange(len(deltas)), i]
    x = u[i].copy()
    h = u[1] - u[0]
    k = ra * rb / c
    for _ in range(8):  # the half derivative and its slope
        g = k * np.sin(deltas + x / c) + x
        dg = (k / c) * np.cos(deltas + x / c) + 1.0
        step = np.where(dg > 0.0, g / np.where(dg > 0.0, dg, 1.0), 0.0)
        x = np.clip(x - step, u[i] - h, u[i] + h)
    refined = base - 2.0 * ra * rb * np.cos(deltas + x / c) + x * x
    return np.sqrt(np.maximum(np.minimum(best, refined), 0.0))


def closure_radius(wires: int, radius: float, pitch: float) -> float:
    """The radius of the helices at which ``wires`` wires of one layer, of radius
    ``radius`` and of the reduced pitch ``pitch``, touch side by side (``r / sin(π / n)``
    for straight wires); 0 for a single wire."""
    if wires < 2:
        return 0.0
    delta = 2.0 * math.pi / wires
    lo = radius / math.sin(math.pi / wires)
    if not math.isfinite(pitch):
        return lo

    def gap(r):
        return float(same_lay_distance(r, r, pitch, [delta])[0]) - 2.0 * radius

    if gap(lo) >= 0.0:
        return lo
    hi = 2.0 * lo
    while gap(hi) < 0.0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if gap(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
    return hi


def _same_lay(a: Layer, b: Layer) -> bool:
    ca, cb = a.pitch, b.pitch
    if not math.isfinite(ca) or not math.isfinite(cb):
        return not math.isfinite(ca) and not math.isfinite(cb)
    return abs(ca - cb) <= 1e-9 * max(abs(ca), abs(cb))


def _angles(layer: Layer) -> np.ndarray:
    return layer.offset + 2.0 * math.pi * np.arange(layer.wires) / layer.wires


# -- the geometry of a strand --------------------------------------------------------------


@dataclass(frozen=True)
class StrandGeometry:
    """The solved geometry of a strand: its layers (each with the radius of its helices and
    its lay length, as made periodic), how each lies (``core``, ``closed``: touching side by
    side, ``on layer j`` or ``in the valleys of layer j``, ``given``), the depth by which
    its wires enter others (0 when none), the relative change of each lay length, and the
    length of its cell (None: not periodic)."""

    layers: tuple[Layer, ...]
    status: tuple[str, ...]
    overlaps: tuple[float, ...]
    changes: tuple[float, ...]
    length: float | None

    @property
    def radii(self) -> np.ndarray:
        return np.array([layer.helix_radius for layer in self.layers], dtype=float)

    @property
    def outer_radius(self) -> float:
        """The radius of the envelope of the strand."""
        return float(max(layer.helix_radius + layer.radius for layer in self.layers))

    @property
    def lay_angles(self) -> np.ndarray:
        """The lay angle of each layer (radians)."""
        out = []
        for layer in self.layers:
            c = layer.pitch
            out.append(0.0 if not math.isfinite(c) or layer.helix_radius == 0.0
                       else math.atan(layer.helix_radius / abs(c)))  # fmt: skip
        return np.array(out)

    @property
    def n_wires(self) -> int:
        return int(sum(layer.wires for layer in self.layers))

    @property
    def metal_area(self) -> float:
        """The area of the wires across the axis: per unit length, ``Σ n π r² / cos α``."""
        return float(
            sum(
                layer.wires * math.pi * layer.radius**2 / math.cos(a)
                for layer, a in zip(self.layers, self.lay_angles, strict=True)
            )
        )

    @property
    def surface_length(self) -> float:
        """The area of the surfaces of the wires per unit length of the strand."""
        return float(
            sum(
                layer.wires * 2.0 * math.pi * layer.radius / math.cos(a)
                for layer, a in zip(self.layers, self.lay_angles, strict=True)
            )
        )

    def wires(self) -> list[HelicalWire]:
        """The wires, layer by layer."""
        out = []
        for k, layer in enumerate(self.layers):
            for j, angle in enumerate(_angles(layer)):
                out.append(HelicalWire(layer.radius, layer.helix_radius, layer.pitch,
                                       float(angle), k, j))  # fmt: skip
        return out

    def summary(self) -> dict:
        return {
            "wires": self.n_wires,
            "outer_diameter": 2.0 * self.outer_radius,
            "metal_area": self.metal_area,
            "fill_factor": self.metal_area / (math.pi * self.outer_radius**2),
            "helix_radii": self.radii.tolist(),
            "lay_lengths": [
                layer.lay_length if math.isfinite(layer.lay_length) else None
                for layer in self.layers
            ],
            "lay_angles": np.degrees(self.lay_angles).tolist(),
            "status": list(self.status),
            "overlap": float(max(self.overlaps)) if self.overlaps else 0.0,
            "lay_changes": list(self.changes),
            "cell_length": self.length,
        }


def _with_lay_angles(layers: list[Layer], radii) -> list[Layer]:
    """The lay length of the layers given by their lay angle, at the radii of their
    helices."""
    out = []
    for layer, r in zip(layers, radii, strict=True):
        if layer.lay_angle is not None and layer.lay_angle > 0.0 and r > 0.0:
            layer = replace(layer, lay_length=2.0 * math.pi * r / math.tan(layer.lay_angle))
        out.append(layer)
    return out


def _groups(layers: list[Layer]) -> list[list[int]]:
    """The groups of the helical layers of one lay."""
    groups: list[list[int]] = []
    for k, layer in enumerate(layers):
        if not math.isfinite(layer.lay_length) or (k == 0 and layer.wires == 1):
            continue
        for g in groups:
            if _same_lay(layers[g[0]], layer):
                g.append(k)
                break
        else:
            groups.append([k])
    return groups


def _group_period(layers: list[Layer], group: list[int]) -> tuple[float, int]:
    g = 0
    for k in group:
        g = math.gcd(g, layers[k].wires)
    return layers[group[0]].lay_length / g, g


def _periodic(layers: list[Layer], length: float, tolerance: float):
    """The lay lengths made periodic over ``length`` and their relative changes."""
    out = list(layers)
    changes = [0.0] * len(layers)
    for group in _groups(layers):
        period, g = _group_period(layers, group)
        m = max(1, round(length / period))
        lay = g * length / m
        change = abs(lay - layers[group[0]].lay_length) / layers[group[0]].lay_length
        if change > tolerance:
            raise ValueError(
                f"a cell of length {length:g} changes the lay length of layer {group[0]} by "
                f"{100 * change:.1f} % (more than {100 * tolerance:g} %); give the cell a "
                f"length from cell_length(), e.g. {cell_length(layers, tolerance):g}"
            )
        for k in group:
            out[k] = replace(layers[k], lay_length=lay, lay_angle=None)
            changes[k] = change
    return out, changes


def cell_length(layers, tolerance: float = 0.01, multiples: int = 120) -> float:
    """The shortest length of a cell periodic along the axis of a strand whose lay lengths
    change by at most ``tolerance`` (relative): a multiple of the period of the outermost
    group of layers of one lay (``p / g``) that is within ``tolerance`` of a multiple of the
    periods of the others (the best of the first ``multiples`` multiples if none is)."""
    if isinstance(layers, StrandGeometry):
        layers = list(layers.layers)
    else:
        layers = layers_from_config(list(layers))
        layers = _with_lay_angles(layers, _radii(layers)[0])
    groups = _groups(layers)
    if not groups:
        return float(2.0 * max(layer.radius for layer in layers))
    periods = [_group_period(layers, g)[0] for g in groups]
    ref = periods[-1]
    best, best_change = ref, math.inf
    for m in range(1, multiples + 1):
        length = m * ref
        change = max(abs(length / max(1, round(length / p)) - p) / p for p in periods)
        if change <= tolerance:
            return float(length)
        if change < best_change:
            best, best_change = length, change
    return float(best)


def _radii(layers: list[Layer]) -> tuple[list[float], list[str], list[float]]:
    """The radius of the helices of each layer, how it lies and the depth by which its
    wires enter the others (see the module)."""
    radii: list[float] = []
    status: list[str] = []
    overlaps: list[float] = []
    for k, layer in enumerate(layers):
        r, n, c = layer.radius, layer.wires, layer.pitch
        lower, why = 0.0, "free"
        same = []
        for j in range(k):
            below, rj = layers[j], radii[j]
            if rj == 0.0 and below.wires == 1:
                bound = below.radius + r
                if bound > lower:
                    lower, why = bound, f"on layer {j}"
            elif _same_lay(layer, below):
                same.append(j)
            else:
                bound = rj + below.radius + r
                if bound > lower:
                    lower, why = bound, f"on layer {j}"

        def margin(R, k=k, layer=layer, same=same, r=r, n=n, c=c):
            """The least gap of the wires of the layer at the radius R (and its cause)."""
            out, cause = math.inf, None
            mine = _angles(layer)
            for j in same:
                theirs = _angles(layers[j])
                deltas = (theirs[None, :] - mine[:, None]).ravel()
                d = float(np.min(same_lay_distance(R, radii[j], c, deltas)))
                gap = d - (r + layers[j].radius)
                if gap < out:
                    out, cause = gap, f"in the valleys of layer {j}"
            if n >= 2:
                gap = float(same_lay_distance(R, R, c, [2.0 * math.pi / n])[0]) - 2.0 * r
                if gap < out:
                    out, cause = gap, "closed"
            return out, cause

        if k == 0 and n == 1 and not layer.helix_radius:
            radii.append(0.0)
            status.append("core")
            overlaps.append(0.0)
            continue
        if layer.helix_radius is not None:
            R = float(layer.helix_radius)
            gaps = [margin(R)[0]]
            for j in range(k):
                if j not in same:
                    rj = radii[j]
                    gaps.append(R - rj - layers[j].radius - r if rj > 0.0 or
                                layers[j].wires > 1 else R - layers[j].radius - r)  # fmt: skip
            radii.append(R)
            status.append("given")
            overlaps.append(max(0.0, -min(gaps)))
            continue
        scale = max(r, 1e-300)
        gap, cause = margin(lower)
        if gap >= -1e-9 * scale:
            radii.append(lower)
            status.append(why if why != "free" or cause is None else cause)
            overlaps.append(0.0)
            continue
        lo = lower
        hi = max(lower, max((radii[j] + layers[j].radius + r for j in same), default=0.0),
                 closure_radius(n, r, c)) + scale  # fmt: skip
        while margin(hi)[0] < 0.0:
            hi = 2.0 * hi + scale
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if margin(mid)[0] >= 0.0:
                hi = mid
            else:
                lo = mid
        radii.append(hi)
        status.append(margin(hi)[1] or why)
        overlaps.append(0.0)
    return radii, status, overlaps


def solve_strand(layers, length: float | None = None, tolerance: float = TOLERANCE
                 ) -> StrandGeometry:  # fmt: skip
    """The geometry of a strand (see the module): the radii of the helices of its layers
    and, in a cell of ``length`` periodic along the axis, its lay lengths made periodic
    within ``tolerance``."""
    layers = layers_from_config(list(layers))
    radii, status, overlaps = _radii(layers)
    work = _with_lay_angles(layers, radii)
    changes = [0.0] * len(layers)
    for _ in range(12):  # the lay lengths of lay angles depend on the radii, and these on them
        if length is not None:
            work, changes = _periodic(work, float(length), tolerance)
        radii, status, overlaps = _radii(work)
        again = _with_lay_angles(
            [replace(w, lay_angle=layer.lay_angle) for w, layer in zip(work, layers, strict=True)],
            radii,
        )
        if length is None and all(
            a.lay_length == b.lay_length for a, b in zip(again, work, strict=True)
        ):
            break
        if length is not None and all(layer.lay_angle is None for layer in layers):
            break
        work = again
    final = [replace(w, helix_radius=float(r), lay_angle=None)
             for w, r in zip(work, radii, strict=True)]  # fmt: skip
    return StrandGeometry(tuple(final), tuple(status), tuple(overlaps), tuple(changes),
                          None if length is None else float(length))  # fmt: skip


# -- the wires -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class HelicalWire:
    """A wire whose centreline is a helix about the axis of the strand (the axis ``z``):
    of radius ``radius``, the helix of radius ``R`` and reduced pitch ``c`` (``inf``:
    straight), at the angle ``offset`` at the height 0; its layer and rank in it."""

    radius: float
    R: float
    c: float
    offset: float
    layer: int
    rank: int

    @property
    def straight(self) -> bool:
        return self.R == 0.0 or not math.isfinite(self.c)

    @property
    def curvature(self) -> float:
        if self.straight:
            return 0.0
        return self.R / (self.R**2 + self.c**2)

    @property
    def stretch(self) -> float:
        """The length of the wire per unit length of the axis, ``1 / cos α``."""
        if self.straight:
            return 1.0
        return math.sqrt(1.0 + (self.R / self.c) ** 2)

    def frames(self, z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The points of the centreline at the heights ``z``, the unit tangents there and the
        unit normals toward the axis (the principal normals of the helix; the axis ``x``
        for a straight wire on the axis)."""
        z = np.asarray(z, dtype=float)
        if self.straight:
            theta = np.full_like(z, self.offset)
            pos = np.stack([self.R * np.cos(theta), self.R * np.sin(theta), z], axis=1)
            tangent = np.tile([0.0, 0.0, 1.0], (len(z), 1))
            if self.R == 0.0:
                normal = np.tile([1.0, 0.0, 0.0], (len(z), 1))
            else:
                normal = np.stack([-np.cos(theta), -np.sin(theta), np.zeros_like(z)], axis=1)
            return pos, tangent, normal
        theta = self.offset + z / self.c
        cos, sin = np.cos(theta), np.sin(theta)
        pos = np.stack([self.R * cos, self.R * sin, z], axis=1)
        tangent = np.stack([-self.R * sin / self.c, self.R * cos / self.c, np.ones_like(z)],
                           axis=1) / self.stretch  # fmt: skip
        normal = np.stack([-cos, -sin, np.zeros_like(z)], axis=1)
        return pos, tangent, normal

    def heights(self, lower: float, upper: float, sag: float = SAG) -> np.ndarray:
        """The heights of the nodes of its polyline from ``lower`` to ``upper``: the sag of
        each chord at most ``sag`` times the radius of the wire."""
        if self.straight:
            return np.array([lower, upper], dtype=float)
        step = math.sqrt(8.0 * sag * self.radius / self.curvature) / self.stretch
        n = int(min(MAX_NODES, max(2, math.ceil((upper - lower) / step) + 1)))
        return np.linspace(lower, upper, n)


@dataclass(frozen=True)
class NestedWire:
    """A wire of a strand laid in a rope: the axis of its strand a helix about the axis of
    the rope (radius ``Rs``, reduced pitch ``cs``, angle ``phis`` at the height 0; on the
    axis when ``Rs`` is 0), the wire a helix about the axis of its strand in its Frenet
    frame (radius ``R``, reduced pitch ``c`` per unit length of the axis of the strand,
    angle ``offset`` at the height 0): ``W = S + R (cos ψ N + sin ψ B)``, ``ψ = offset + σ /
    c``, ``σ`` the arc length of the axis of the strand; its layer (of the phases of the
    rope), its strand and its rank in its layer."""

    radius: float
    Rs: float
    cs: float
    phis: float
    R: float
    c: float
    offset: float
    layer: int
    strand: int
    rank: int

    @property
    def _laid(self) -> bool:
        return self.Rs > 0.0 and math.isfinite(self.cs)

    def _axis(self, z):
        """The axis of the strand, its derivative and its Frenet frame (T, N, B) and their
        derivatives in the height."""
        z = np.asarray(z, dtype=float)
        one, zero = np.ones_like(z), np.zeros_like(z)
        if not self._laid:
            s = np.stack([zero, zero, z], axis=1)
            ds = np.stack([zero, zero, one], axis=1)
            n = np.stack([one, zero, zero], axis=1)
            b = np.stack([zero, one, zero], axis=1)
            return s, ds, n, b, np.zeros_like(n), np.zeros_like(b), 1.0
        th = self.phis + z / self.cs
        cos, sin = np.cos(th), np.sin(th)
        ca = 1.0 / math.sqrt(1.0 + (self.Rs / self.cs) ** 2)
        s = np.stack([self.Rs * cos, self.Rs * sin, z], axis=1)
        ds = np.stack([-self.Rs * sin / self.cs, self.Rs * cos / self.cs, one], axis=1)
        n = np.stack([-cos, -sin, zero], axis=1)
        b = ca * np.stack([sin, -cos, np.full_like(z, self.Rs / self.cs)], axis=1)
        dn = np.stack([sin, -cos, zero], axis=1) / self.cs
        db = ca * np.stack([cos, sin, zero], axis=1) / self.cs
        return s, ds, n, b, dn, db, ca

    def frames(self, z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The points of the centreline at the heights ``z``, the unit tangents and the unit
        normals toward the axis of the strand (those of the strand for its core wire)."""
        z = np.asarray(z, dtype=float)
        s, ds, n, b, dn, db, ca = self._axis(z)
        if self.R == 0.0:
            t = ds / np.linalg.norm(ds, axis=1, keepdims=True)
            return s, t, n
        psi = self.offset + z / (self.c * ca) if math.isfinite(self.c) else np.full_like(
            z, self.offset)  # fmt: skip
        dpsi = 1.0 / (self.c * ca) if math.isfinite(self.c) else 0.0
        cp, sp = np.cos(psi)[:, None], np.sin(psi)[:, None]
        w = s + self.R * (cp * n + sp * b)
        dw = ds + self.R * (dpsi * (-sp * n + cp * b) + cp * dn + sp * db)
        t = dw / np.linalg.norm(dw, axis=1, keepdims=True)
        toward = s - w
        toward -= np.einsum("kj,kj->k", toward, t)[:, None] * t
        toward /= np.linalg.norm(toward, axis=1, keepdims=True)
        return w, t, toward

    @property
    def stretch(self) -> float:
        """The mean length of the wire per unit length of the axis of the rope."""
        period = self._period()
        z = np.linspace(0.0, period, 257)
        w = self.frames(z)[0]
        return float(np.sum(np.linalg.norm(np.diff(w, axis=0), axis=1)) / period)

    def _period(self) -> float:
        lengths = [abs(2.0 * math.pi * c) for c in (self.cs, self.c) if math.isfinite(c)]
        return float(min(lengths)) if lengths else 1.0

    @property
    def curvature(self) -> float:
        """The largest curvature of the centreline (sampled over a period)."""
        if self.R == 0.0 and not self._laid:
            return 0.0
        z = np.linspace(0.0, self._period(), 513)
        w = self.frames(z)[0]
        h = z[1] - z[0]
        d1 = np.gradient(w, h, axis=0)
        d2 = np.gradient(d1, h, axis=0)
        k = np.linalg.norm(np.cross(d1, d2), axis=1) / np.linalg.norm(d1, axis=1) ** 3
        return float(np.max(k[2:-2]))

    def heights(self, lower: float, upper: float, sag: float = SAG) -> np.ndarray:
        """The heights of the nodes of its polyline (as :meth:`HelicalWire.heights`)."""
        kappa = self.curvature
        if kappa == 0.0:
            return np.array([lower, upper], dtype=float)
        step = math.sqrt(8.0 * sag * self.radius / kappa) / self.stretch
        n = int(min(MAX_NODES, max(2, math.ceil((upper - lower) / step) + 1)))
        return np.linspace(lower, upper, n)


@dataclass(frozen=True)
class RopeGeometry:
    """The solved geometry of a rope: its core strand (None: no core) on the axis, its
    ``strands`` outer strands laid in helices of radius ``helix_radius`` and lay length
    ``lay_length`` (signed by the direction: Z positive), how the strands lie (``on the
    core``, ``closed``: touching side by side, ``given``), and the length of its cell. The
    phases of the layers: those of the core strand first, then those of the outer strands
    (:attr:`layers`)."""

    core: StrandGeometry | None
    strand: StrandGeometry
    strands: int
    helix_radius: float
    lay_length: float
    status: str
    length: float | None

    @property
    def layers(self) -> tuple[Layer, ...]:
        return (self.core.layers if self.core is not None else ()) + self.strand.layers

    @property
    def outer_radius(self) -> float:
        return float(self.helix_radius + self.strand.outer_radius)

    @property
    def lay_angle(self) -> float:
        if self.helix_radius == 0.0:
            return 0.0
        return math.atan(2.0 * math.pi * self.helix_radius / abs(self.lay_length))

    @property
    def n_wires(self) -> int:
        return int((self.core.n_wires if self.core is not None else 0)
                   + self.strands * self.strand.n_wires)  # fmt: skip

    def wires(self) -> list[NestedWire]:
        """The wires: those of the core strand (straight strand on the axis), then those of
        each outer strand."""
        out = []
        offset = 0
        if self.core is not None:
            for w in self.core.wires():
                out.append(NestedWire(w.radius, 0.0, math.inf, 0.0, w.R, w.c, w.offset, w.layer,
                                      -1, w.rank))  # fmt: skip
            offset = len(self.core.layers)
        cs = self.lay_length / (2.0 * math.pi)
        for k in range(self.strands):
            phis = 2.0 * math.pi * k / self.strands
            for w in self.strand.wires():
                out.append(NestedWire(w.radius, self.helix_radius, cs, phis, w.R, w.c,
                                      w.offset, offset + w.layer, k, w.rank))  # fmt: skip
        return out

    @property
    def metal_area(self) -> float:
        """The area of the wires across the axis of the rope (per unit length): the volumes
        of their tubes, ``π r²`` times the lengths of their nested helices per unit length
        of the rope (by quadrature: the frame of the strand turns about its axis, so that a
        wire is not the product of its two lay angles)."""
        return float(sum(math.pi * w.radius**2 * w.stretch for w in self.wires()))

    @property
    def surface_length(self) -> float:
        return float(sum(2.0 * math.pi * w.radius * w.stretch for w in self.wires()))

    def summary(self) -> dict:
        return {
            "wires": self.n_wires,
            "strands": self.strands,
            "outer_diameter": 2.0 * self.outer_radius,
            "metal_area": self.metal_area,
            "fill_factor": self.metal_area / (math.pi * self.outer_radius**2),
            "strand_helix_radius": self.helix_radius,
            "lay_length": self.lay_length,
            "lay_angle": math.degrees(self.lay_angle),
            "status": self.status,
            "strand": self.strand.summary(),
            "core": None if self.core is None else self.core.summary(),
            "cell_length": self.length,
        }


def solve_rope(strand, strands: int, lay_length: float, direction: int = 1, core=None,
               helix_radius: float | None = None, length: float | None = None,
               tolerance: float = TOLERANCE) -> RopeGeometry:  # fmt: skip
    """The geometry of a rope (see :class:`RopeGeometry`): its core strand of the layers
    ``core`` (None: none) and its ``strands`` strands of the layers ``strand`` laid at
    ``lay_length`` in ``direction``, on the core (or closed side by side, or at
    ``helix_radius``); in a cell of ``length`` periodic along its axis, its lay length,
    those of its core and those of the layers of its strands made periodic: after the
    period of the rope each strand is the next, the same in its own frame (the lay lengths
    of its layers along its axis, ``n_k (L / cos α) / m``, whole numbers of their periods
    in the length of its axis in the cell)."""
    if int(strands) < 1:
        raise ValueError("strands: one or more")
    if not lay_length > 0.0:
        raise ValueError("lay_length: positive")
    straight = solve_strand(strand)
    core_g = solve_strand(core, length, tolerance) if core is not None else None
    rho_s = straight.outer_radius
    rho_c = core_g.outer_radius if core_g is not None else 0.0
    lay = float(lay_length)
    changes = 0.0
    if length is not None:
        period = lay / strands
        m = max(1, round(length / period))
        new = strands * length / m
        changes = abs(new - lay) / lay
        if changes > tolerance:
            raise ValueError(
                f"a cell of length {length:g} changes the lay length of the rope "
                f"by {100 * changes:.1f} % (more than {100 * tolerance:g} %)"
            )
        lay = new
    cs = direction * lay / (2.0 * math.pi)
    if helix_radius is not None:
        radius, status = float(helix_radius), "given"
    elif strands == 1:
        radius, status = 0.0, "on the axis"
    else:
        rest = rho_c + rho_s if core_g is not None else 0.0
        closed = closure_radius(strands, rho_s, cs)
        radius, status = (rest, "on the core") if rest >= closed else (closed, "closed")
    strand_g = straight
    if length is not None:
        alpha = math.atan(2.0 * math.pi * radius / lay) if radius > 0.0 else 0.0
        strand_g = solve_strand(strand, length / math.cos(alpha), tolerance)
    return RopeGeometry(core_g, strand_g, int(strands), float(radius), float(cs * 2.0 * math.pi),
                        status, None if length is None else float(length))  # fmt: skip


# -- the structure -------------------------------------------------------------------------------


class _Accelerator:
    """The segments of the wires (and their periodic images) in a grid of cells."""

    def __init__(self, micro: StrandStructure, band: float) -> None:
        from morphogen.kernels.raster import build_cells

        domain = micro.domain
        start, end, radius, phase, label = micro.segments()
        reach = radius + float(band)
        lo = np.minimum(start, end) - reach[:, None]
        hi = np.maximum(start, end) + reach[:, None]
        if domain.periodic:
            lengths = domain.lengths
            span = np.max((hi - lo) / lengths) if len(lo) else 0.0
            m = int(np.ceil(span)) + 1
            lower, upper = domain.lower - band, domain.upper + band
            pieces, shifts = [], []
            for shift in itertools.product(range(-m, m + 1), repeat=3):
                s = np.array(shift, dtype=float) * lengths
                keep = np.flatnonzero(np.all((hi + s >= lower) & (lo + s <= upper), axis=1))
                if len(keep):
                    pieces.append(keep)
                    shifts.append(np.repeat(s[None], len(keep), axis=0))
            index = np.concatenate(pieces)
            offset = np.concatenate(shifts)
            start, end = start[index] + offset, end[index] + offset
            radius, phase, label, reach = radius[index], phase[index], label[index], reach[index]
            box_lo, box_hi = domain.lower - band, domain.upper + band
        else:
            margin = float(np.max(reach)) if len(reach) else float(band)
            box_lo, box_hi = domain.lower - margin, domain.upper + margin
        self.start = np.ascontiguousarray(start, dtype=float)
        self.end = np.ascontiguousarray(end, dtype=float)
        self.radius = np.ascontiguousarray(radius, dtype=float)
        self.reach = np.ascontiguousarray(reach, dtype=float)
        self.phase = np.ascontiguousarray(phase, dtype=np.int64)
        self.label = np.ascontiguousarray(label, dtype=np.int64)
        lengths = np.asarray(box_hi - box_lo, dtype=float)
        typical = float(np.median(radius)) if len(radius) else 1.0
        n = np.clip(np.floor(lengths / max(typical, 1e-12)), 1, _MAX_CELLS_PER_AXIS)
        n = n.astype(np.int64)
        while np.prod(n) > _MAX_CELLS:
            n = np.maximum(1, n // 2)
        self.cell_n = n
        self.cell_lo = np.asarray(box_lo, dtype=float).copy()
        self.cell_h = lengths / n
        self.offsets, self.items = build_cells(
            "segments", (self.start, self.end, self.reach), 0.0, self.cell_lo, self.cell_h, n
        )
        self.band = float(band)

    def args(self) -> tuple:
        return (self.offsets, self.items, self.start, self.end, self.radius, self.reach,
                self.label, self.phase)  # fmt: skip


@register_kind
class StrandStructure(Microstructure):
    """The wires of a strand (:class:`StrandGeometry`) along the axis ``axis`` of the
    domain, through the centre of its cross-section, in a matrix (phase 0): the tubes of
    the polylines of their centrelines, from one face of the domain along the axis to the
    other. The label of each segment is its index (the segments of the wires one after
    another), that of the matrix the last (:attr:`n_labels` - 1); :attr:`orientations`
    turns the axes of the material of each segment: the axis 3 along it, the axis 1 toward
    the axis of the strand."""

    kind = "strand"
    pointwise = True
    has_labels = True
    #: The functions of two wires that touch meet by their difference
    lipschitz = 2.0

    def __init__(self, domain, geometry: StrandGeometry, axis: int = 2, merge: bool = False,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.geometry = geometry
        self.axis = int(axis)
        self.merge = bool(merge)
        self._accelerators: dict = {}
        self._polylines = None
        self._orientations = None

    # -- the wires -------------------------------------------------------------------------

    @property
    def center(self) -> np.ndarray:
        """The point of the axis of the strand at the lower face of the domain."""
        point = 0.5 * (self.domain.lower + self.domain.upper)
        point[self.axis] = self.domain.lower[self.axis]
        return point

    def to_global(self, local) -> np.ndarray:
        """Points from the frame of the strand (``z`` along its axis, from the lower face
        of the domain) to the axes of the domain."""
        local = np.asarray(local, dtype=float).reshape(-1, 3)
        out = np.empty_like(local)
        a = self.axis
        out[:, a] = local[:, 2]
        out[:, (a + 1) % 3] = local[:, 0]
        out[:, (a + 2) % 3] = local[:, 1]
        return out + self.center

    def _turned(self, vectors) -> np.ndarray:
        """Vectors from the frame of the strand to the axes of the domain."""
        vectors = np.asarray(vectors, dtype=float).reshape(-1, 3)
        out = np.empty_like(vectors)
        a = self.axis
        out[:, a] = vectors[:, 2]
        out[:, (a + 1) % 3] = vectors[:, 0]
        out[:, (a + 2) % 3] = vectors[:, 1]
        return out

    def to_local(self, points) -> np.ndarray:
        """The inverse of :meth:`to_global`."""
        points = np.asarray(points, dtype=float).reshape(-1, 3) - self.center
        a = self.axis
        return np.stack([points[:, (a + 1) % 3], points[:, (a + 2) % 3], points[:, a]], axis=1)

    def wire_phases(self) -> list[int]:
        """The phase of the wires of each layer."""
        if self.merge:
            return [1] * len(self.geometry.layers)
        return [layer.phase if layer.phase is not None else k + 1
                for k, layer in enumerate(self.geometry.layers)]  # fmt: skip

    def polylines(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The nodes of each wire across the domain (in its axes), with the unit tangents
        and the unit normals toward the axis of the strand there."""
        if self._polylines is None:
            length = float(self.domain.lengths[self.axis])
            out = []
            for wire in self.geometry.wires():
                z = wire.heights(0.0, length)
                pos, t, n = wire.frames(z)
                out.append((self.to_global(pos), self._turned(t), self._turned(n)))
            self._polylines = out
        return self._polylines

    def segments(self):
        """The segments of all the wires: their starts, ends, radii, phases and labels."""
        phases = self.wire_phases()
        starts, ends, radii, ph = [], [], [], []
        for wire, (nodes, _, _) in zip(self.geometry.wires(), self.polylines(), strict=True):
            starts.append(nodes[:-1])
            ends.append(nodes[1:])
            radii.append(np.full(len(nodes) - 1, wire.radius))
            ph.append(np.full(len(nodes) - 1, phases[wire.layer]))
        if not starts:
            empty = np.zeros((0, 3))
            return empty, empty, np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64)
        start = np.concatenate(starts)
        return (
            start,
            np.concatenate(ends),
            np.concatenate(radii),
            np.concatenate(ph).astype(np.int64),
            np.arange(len(start), dtype=np.int64),
        )

    @property
    def n_segments(self) -> int:
        return int(sum(len(nodes) - 1 for nodes, _, _ in self.polylines()))

    @property
    def n_labels(self) -> int:
        """The labels: one per segment, and the matrix."""
        return self.n_segments + 1

    @property
    def matrix_label(self) -> int:
        return self.n_segments

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each label (uint8)."""
        return np.concatenate([self.segments()[3], [0]]).astype(np.uint8)

    @property
    def orientations(self) -> np.ndarray:
        """Bunge angles (degrees) of the axes of the material of each label: of a segment,
        the axis 3 along it, the axis 1 toward the axis of the strand; zeros for the
        matrix."""
        if self._orientations is None:
            from morphogen.orientations import matrix_to_euler

            out = np.zeros((self.n_labels, 3))
            k = 0
            for nodes, _, normals in self.polylines():
                t = nodes[1:] - nodes[:-1]
                t /= np.linalg.norm(t, axis=1, keepdims=True)
                n = normals[1:] + normals[:-1]
                n -= np.einsum("ij,ij->i", n, t)[:, None] * t
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                g = np.stack([n, np.cross(t, n), t], axis=1)
                out[k : k + len(t)] = matrix_to_euler(g)
                k += len(t)
            self._orientations = out
        return self._orientations

    def implicit_phases(self) -> list[int]:
        return [0, *sorted(set(self.wire_phases()))]

    @property
    def solid_phases(self) -> tuple[int, ...]:
        """All the wires, whatever their phases."""
        return tuple(self.implicit_phases()[1:])

    @property
    def phase_names(self) -> dict[int, str]:
        if self.model is not None:
            return dict(self.model.active_phases())
        if self.merge:
            return {0: "matrix", 1: "wires"}
        names = {0: "matrix"}
        for k, p in enumerate(self.wire_phases()):
            names.setdefault(p, "core" if self.geometry.status[k] == "core" else f"layer {k}")
        return dict(sorted(names.items()))

    @property
    def _max_phase(self) -> int:
        return max(self.wire_phases(), default=1)

    def _accelerator(self, band: float) -> _Accelerator:
        key = round(float(band), 12)
        if key not in self._accelerators:
            self._accelerators.clear()
            self._accelerators[key] = _Accelerator(self, float(band))
        return self._accelerators[key]

    # -- evaluations -----------------------------------------------------------------------

    def _points(self, points, band: float):
        """Phase, label and the smallest functions of the wires of each phase at points."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        if self.domain.periodic:
            pts = np.ascontiguousarray(self.domain.wrap(pts))
        n = len(pts)
        phase = np.zeros(n, dtype=np.uint8)
        label = np.zeros(n, dtype=np.int32)
        depth = np.full((self._max_phase, n), float(band))
        acc = self._accelerator(band)
        kernel.wire_points(*acc.args(), float(band), self.matrix_label, acc.cell_lo, acc.cell_h,
                           acc.cell_n, pts, phase, label, depth)  # fmt: skip
        return phase, label, depth

    def _grid(self, grid: Grid, band: float, *, phase=False, label=False, depth=False):
        shape = tuple(int(n) for n in grid.shape)

        def array(wanted, dims, dtype):
            return np.zeros(dims if wanted else (0,) * len(dims), dtype=dtype)

        out_phase = array(phase, shape, np.uint8)
        out_label = array(label, shape, np.int32)
        out_depth = array(depth, (self._max_phase, *shape), np.float32)
        acc = self._accelerator(band)
        kernel.wire_grid(*acc.args(), float(band), self.matrix_label, acc.cell_lo, acc.cell_h,
                         acc.cell_n, np.asarray(grid.origin, dtype=float),
                         np.asarray(grid.spacing, dtype=float), np.asarray(shape, np.int64),
                         out_phase, out_label, out_depth)  # fmt: skip
        return out_phase, out_label, out_depth

    @staticmethod
    def _combined(depth: np.ndarray, phases: list[int]) -> dict[int, np.ndarray]:
        """The functions of the phases from the smallest distances of the wires of each phase
        ``D_p``: ``phi_0 = -min_p D_p``, ``phi_p = D_p - min(0, min_(q != p) D_q)``."""
        present = [p for p in phases if p != 0]
        lowest = np.min(depth[[p - 1 for p in present]], axis=0)
        out = {0: -lowest}
        for p in present:
            others = [depth[q - 1] for q in present if q != p]
            rival = np.minimum(0.0, np.min(others, axis=0)) if others else 0.0
            out[p] = depth[p - 1] - rival
        return out

    def phase_of(self, points) -> np.ndarray:
        """The phase of each point (uint8)."""
        return self._points(points, 0.0)[0]

    phases_at = phase_of

    def label_of(self, points) -> np.ndarray:
        """The label of each point (int32): its segment, or the matrix."""
        return self._points(points, 0.0)[1]

    def contains(self, points) -> np.ndarray:
        """Whether points lie in phase 1: the first layer of wires, or all the wires where they
        are one phase (``merge``). In a wire of any phase: ``phases_at(points) > 0``."""
        return self._points(points, 0.0)[0] == 1

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss > 1:
            if self.implicit_phases() != [0, 1]:
                raise ValueError("strand: one sample per voxel (several phases; merge: true "
                                 "for the volume fractions of the wires)")  # fmt: skip
            fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
            inside = self._grid(fine, 0.0, phase=True)[0] > 0
            nx, ny, nz = grid.shape
            data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
            return VoxelImage.from_grid(data, grid, name="fraction",
                                        metadata=self.image_metadata())  # fmt: skip
        phase = self._grid(grid, 0.0, phase=True)[0]
        return VoxelImage.from_grid(phase, grid, name="phase", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The label of each voxel: its segment of a wire, or the matrix."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        label = self._grid(grid, 0.0, label=True)[1]
        return VoxelImage.from_grid(label, grid, name="labels", metadata=self.image_metadata())

    def _grid_functions(self, grid: Grid) -> dict[int, np.ndarray]:
        band = 4.0 * float(np.max(grid.spacing)) + 2.0 * max(
            (layer.radius for layer in self.geometry.layers), default=0.0)  # fmt: skip
        depth = self._grid(grid, band, depth=True)[2].astype(float)
        return self._combined(depth, self.implicit_phases())

    def phase_level_set(self, phase, shape=None, *, voxel_size=None, grid: Grid | None = None):
        """The function of a phase: the signed distance to the wires of that phase, less
        that of the others where they hold the point; the matrix outside all the wires."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._grid_functions(grid)[phase].astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of phase 1 (:meth:`contains`), if a layer is of it; the signed distance
        to the union of all the wires is the opposite of the function of the matrix,
        ``phase_level_set(0)``."""
        self._check_phase_1()
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        band = float(reach) if np.isfinite(reach) else float(np.max(self.domain.lengths))
        depth = self._points(points, band)[2]
        return self._combined(depth, self.implicit_phases())

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of phase 1 at points (:meth:`level_set`)."""
        self._check_phase_1()
        return self.phase_level_sets_at(points, reach)[1]

    def _check_phase_1(self) -> None:
        if 1 not in self.implicit_phases():
            raise NotImplementedError("strand without a phase 1: one level set per phase "
                                      "(phase_level_set, phase_level_sets_at)")  # fmt: skip

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        out = self.geometry.summary()
        area = float(np.prod(np.delete(self.domain.lengths, self.axis)))
        out["volume_fraction"] = self.geometry.metal_area / area
        return out

    def _geometry(self) -> dict:
        g = self.geometry
        return {
            "axis": self.axis,
            "merge": self.merge,
            "layers": [
                layer.to_dict() | {"helix_radius": layer.helix_radius} for layer in g.layers
            ],
            "status": list(g.status),
            "overlaps": list(g.overlaps),
            "changes": list(g.changes),
            "length": g.length,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        layers = layers_from_config(geometry["layers"])
        g = StrandGeometry(tuple(layers), tuple(geometry["status"]),
                           tuple(geometry["overlaps"]), tuple(geometry["changes"]),
                           geometry.get("length"))  # fmt: skip
        return cls(domain, g, axis=geometry.get("axis", 2), merge=geometry.get("merge", False),
                   **kwargs)  # fmt: skip


# -- the model -----------------------------------------------------------------------------------

DEFAULT_LAYERS = (
    {"wires": 1, "radius": 0.53},
    {"wires": 6, "radius": 0.5, "lay_length": 20.0, "direction": "Z"},
)


@register
@dataclass(frozen=True)
class Strand(Model):
    """Strands of helical wires (spiral strands, the strands of cords, ropes and
    conductors; see :mod:`morphogen.models.strand`): layers of wires from the axis of the
    strand out, the first of one wire the straight core, each layer of ``wires`` wires of
    one ``radius`` (or ``diameter``) laid in helices of ``lay_length`` (or ``lay_angle``,
    degrees) in the ``direction`` Z (right-handed) or S (left-handed), on the layers below
    (or at ``helix_radius``), its first wire at the angle ``offset`` (degrees). The strand
    runs along ``axis`` through the centre of the cross-section of the domain; in a periodic
    domain its lay lengths are made periodic along it (within ``tolerance``). The phase of
    the wires is that of their layer (the first 1; ``phase`` per layer), or 1 for all
    (``merge``)."""

    name = "strand"
    family = "Fibres and layers"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "core", 2: "layer 1"}
    has_level_set: ClassVar[bool] = False
    count_label = "wires"

    layers: tuple = param(
        DEFAULT_LAYERS,
        doc="The layers from the axis out: mappings of wires, radius (or diameter), "
        "lay_length (or lay_angle, degrees), direction (Z or S), and optionally helix_radius, "
        "offset (degrees) and phase; a first layer of one wire is the straight core",
        kind="json",
    )
    axis: int = param(2, doc="The axis of the strand: 0, 1 or 2", kind="int")
    merge: bool = param(False, doc="All the wires one phase (1)", kind="bool")
    tolerance: float = param(
        TOLERANCE,
        doc="The largest relative change of a lay length that makes the strand periodic "
        "along its axis",
    )

    def _validate(self) -> None:
        layers_from_config(list(self.layers))
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not 0.0 <= self.tolerance < 1.0:
            raise ValueError("tolerance: from 0 to 1")

    def _layers(self) -> list[Layer]:
        return layers_from_config(list(self.layers))

    def geometry(self, domain: Domain | None = None) -> StrandGeometry:
        """The geometry of the strand, periodic along the axis of a periodic domain."""
        length = None
        if domain is not None and domain.periodic:
            length = float(domain.lengths[self.axis])
        return solve_strand(self._layers(), length, self.tolerance)

    def cell_length(self, tolerance: float = 0.01) -> float:
        """The shortest length of a cell periodic along the axis whose lay lengths change by
        at most ``tolerance`` (:func:`cell_length`)."""
        return cell_length(self._layers(), tolerance)

    def active_phases(self) -> dict[int, str]:
        if self.merge:
            return {0: "matrix", 1: "wires"}
        out = {0: "matrix"}
        for k, layer in enumerate(self._layers()):
            p = layer.phase if layer.phase is not None else k + 1
            core = k == 0 and layer.wires == 1 and not layer.helix_radius
            out.setdefault(p, "core" if core else f"layer {k}")
        return dict(sorted(out.items()))

    def expected_count(self, domain: Domain) -> float | None:
        return float(sum(layer.wires for layer in self._layers()))

    def generate(self, domain: Domain, seed=None) -> StrandStructure:
        self._check_domain(domain)
        geometry = self.geometry(domain)
        across = np.delete(domain.lengths, self.axis)
        if 2.0 * geometry.outer_radius > float(np.min(across)) * (1.0 + 1e-12):
            raise ValueError(
                f"strand: its diameter {2 * geometry.outer_radius:g} exceeds the "
                f"cross-section of the domain ({float(np.min(across)):g})"
            )
        return StrandStructure(domain, geometry, axis=self.axis, merge=self.merge, model=self,
                               seed=None)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        geometry = self.geometry(domain)
        out = {
            "wires": float(geometry.n_wires),
            "outer_diameter": 2.0 * geometry.outer_radius,
            "metal_area": geometry.metal_area,
            "fill_factor": geometry.metal_area / (math.pi * geometry.outer_radius**2),
        }
        if domain is not None:
            area = float(np.prod(np.delete(domain.lengths, self.axis)))
            out["volume_fraction"] = geometry.metal_area / area
            out["specific_surface"] = geometry.surface_length / area
        return out


# -- ropes ---------------------------------------------------------------------------------------


def rope_cell_length(strand, strands: int, lay_length: float, core=None,
                     helix_radius: float | None = None, tolerance: float = 0.01,
                     multiples: int = 60) -> float:  # fmt: skip
    """The shortest length of a cell periodic along the axis of a rope whose lay lengths
    (of the rope, of the layers of its strands along their axes and of its core) change by
    at most ``tolerance``: a multiple of the period of the rope ``P / n_s`` (the best of the
    first ``multiples`` if none is)."""
    base = solve_rope(strand, strands, lay_length, 1, core, helix_radius)
    alpha = base.lay_angle
    period = abs(base.lay_length) / strands
    best, best_change = period, math.inf
    for m in range(1, multiples + 1):
        length = m * period
        change = 0.0
        for layers, scale in (
            (base.strand.layers, 1.0 / math.cos(alpha)),
            (base.core.layers if base.core is not None else (), 1.0),
        ):
            for group in _groups(list(layers)):
                p, _ = _group_period(list(layers), group)
                along = length * scale
                change = max(change, abs(along / max(1, round(along / p)) - p) / p)
        if change <= tolerance:
            return float(length)
        if change < best_change:
            best, best_change = length, change
    return float(best)


@register_kind
class RopeStructure(StrandStructure):
    """The wires of a rope (:class:`RopeGeometry`): the strands laid about the core strand
    along the axis of the domain, each wire the tube of a polyline along its nested helix
    (see :class:`StrandStructure`)."""

    kind = "wire_rope"

    def wire_phases(self) -> list[int]:
        if self.merge:
            return [1] * len(self.geometry.layers)
        return [layer.phase if layer.phase is not None else k + 1
                for k, layer in enumerate(self.geometry.layers)]  # fmt: skip

    @property
    def phase_names(self) -> dict[int, str]:
        if self.model is not None:
            return dict(self.model.active_phases())
        return _rope_phase_names(self.geometry, self.merge)

    def summary(self) -> dict:
        out = self.geometry.summary()
        area = float(np.prod(np.delete(self.domain.lengths, self.axis)))
        out["volume_fraction"] = self.geometry.metal_area / area
        return out

    def _geometry(self) -> dict:
        g = self.geometry
        return {
            "axis": self.axis,
            "merge": self.merge,
            "core": None
            if g.core is None
            else [
                layer.to_dict() | {"helix_radius": layer.helix_radius} for layer in g.core.layers
            ],
            "strand": [
                layer.to_dict() | {"helix_radius": layer.helix_radius} for layer in g.strand.layers
            ],
            "strands": g.strands,
            "helix_radius": g.helix_radius,
            "lay_length": g.lay_length,
            "status": g.status,
            "length": g.length,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        def strand(spec):
            layers = layers_from_config(spec)
            _, status, overlaps = _radii(layers)
            return StrandGeometry(tuple(layers), tuple(status), tuple(overlaps),
                                  tuple(0.0 for _ in layers), None)  # fmt: skip

        core = None if geometry.get("core") is None else strand(geometry["core"])
        g = RopeGeometry(core, strand(geometry["strand"]), int(geometry["strands"]),
                         float(geometry["helix_radius"]), float(geometry["lay_length"]),
                         geometry["status"], geometry.get("length"))  # fmt: skip
        return cls(domain, g, axis=geometry.get("axis", 2), merge=geometry.get("merge", False),
                   **kwargs)  # fmt: skip


def _rope_phase_names(geometry: RopeGeometry, merge: bool) -> dict[int, str]:
    if merge:
        return {0: "matrix", 1: "wires"}
    names = {0: "matrix"}
    k = 0
    parts = []
    if geometry.core is not None:
        parts.append(("core strand", geometry.core))
    parts.append(("strands", geometry.strand))
    for label, part in parts:
        for j, layer in enumerate(part.layers):
            p = layer.phase if layer.phase is not None else k + 1
            names.setdefault(
                p, f"{label}, " + ("core" if part.status[j] == "core" else f"layer {j}")
            )
            k += 1
    return dict(sorted(names.items()))


DEFAULT_ROPE_STRAND = (
    {"wires": 1, "radius": 0.5},
    {"wires": 6, "radius": 0.48, "lay_length": 15.0, "direction": "S"},
)


@register
@dataclass(frozen=True)
class WireRope(Model):
    """Ropes of strands (wire ropes, cables of strands; see :mod:`morphogen.models.strand`):
    ``strands`` strands of the layers ``strand`` laid in helices of ``lay_length`` in the
    ``direction`` Z or S about a core strand of the layers ``core`` (the same as the strands
    by default, an independent wire rope core; none: ``core: none``), on the core or closed
    side by side (or at ``helix_radius``); each wire a helix about the axis of its strand in
    the Frenet frame of that helix (nested helices). Regular lay: the outer layer of the
    strands in the direction opposite to the rope's; Lang's lay: the same. Along ``axis``
    through the centre of the cross-section; in a periodic domain all the lay lengths are
    made periodic along it (within ``tolerance``). Phases: the layers of the core strand
    first, then those of the strands (or one, ``merge``)."""

    name = "wire_rope"
    family = "Fibres and layers"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "core strand, core"}
    has_level_set: ClassVar[bool] = False
    count_label = "wires"

    strand: tuple = param(
        DEFAULT_ROPE_STRAND,
        doc="The layers of each strand (as the layers of a strand)", kind="json",
    )  # fmt: skip
    strands: int = param(6, doc="The number of strands about the core", kind="int")
    lay_length: float = param(45.0, doc="The lay length of the strands about the axis",
                              unit="length")  # fmt: skip
    direction: str = param("Z", doc="The direction of the lay of the strands: Z or S",
                           kind="str")  # fmt: skip
    core: tuple | str | None = param(
        "strand",
        doc="The layers of the core strand; 'strand': the same as the strands; none: no core",
        kind="json",
    )
    helix_radius: float | None = param(
        None,
        doc="The radius of the helices of the axes of the strands (default: on the core)",
        unit="length",
    )
    axis: int = param(2, doc="The axis of the rope: 0, 1 or 2", kind="int")
    merge: bool = param(False, doc="All the wires one phase (1)", kind="bool")
    tolerance: float = param(TOLERANCE, doc="The largest relative change of a lay length "
                             "that makes the rope periodic along its axis")  # fmt: skip

    def _validate(self) -> None:
        layers_from_config(list(self.strand))
        if self._core() is not None:
            layers_from_config(list(self._core()))
        if self.strands < 1:
            raise ValueError("strands: one or more")
        if not self.lay_length > 0.0:
            raise ValueError("lay_length: positive")
        if str(self.direction).upper() not in DIRECTIONS:
            raise ValueError("direction: Z or S")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")

    def _core(self):
        if self.core is None or (isinstance(self.core, str) and self.core.lower() == "none"):
            return None
        if isinstance(self.core, str):
            if self.core != "strand":
                raise ValueError("core: the layers of a strand, 'strand' or none")
            return list(self.strand)
        return list(self.core)

    def geometry(self, domain: Domain | None = None) -> RopeGeometry:
        length = None
        if domain is not None and domain.periodic:
            length = float(domain.lengths[self.axis])
        return solve_rope(list(self.strand), self.strands, self.lay_length,
                          DIRECTIONS[str(self.direction).upper()], self._core(),
                          self.helix_radius, length, self.tolerance)  # fmt: skip

    def cell_length(self, tolerance: float = 0.01) -> float:
        """The shortest length of a periodic cell within ``tolerance``
        (:func:`rope_cell_length`)."""
        return rope_cell_length(list(self.strand), self.strands, self.lay_length, self._core(),
                                self.helix_radius, tolerance)  # fmt: skip

    def active_phases(self) -> dict[int, str]:
        return _rope_phase_names(self.geometry(), self.merge)

    def expected_count(self, domain: Domain) -> float | None:
        return float(self.geometry().n_wires)

    def generate(self, domain: Domain, seed=None) -> RopeStructure:
        self._check_domain(domain)
        geometry = self.geometry(domain)
        across = np.delete(domain.lengths, self.axis)
        if 2.0 * geometry.outer_radius > float(np.min(across)) * (1.0 + 1e-12):
            raise ValueError(
                f"wire_rope: its diameter {2 * geometry.outer_radius:g} exceeds the "
                f"cross-section of the domain ({float(np.min(across)):g})"
            )
        return RopeStructure(domain, geometry, axis=self.axis, merge=self.merge, model=self,
                             seed=None)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        geometry = self.geometry(domain)
        out = {
            "wires": float(geometry.n_wires),
            "outer_diameter": 2.0 * geometry.outer_radius,
            "metal_area": geometry.metal_area,
            "fill_factor": geometry.metal_area / (math.pi * geometry.outer_radius**2),
        }
        if domain is not None:
            area = float(np.prod(np.delete(domain.lengths, self.axis)))
            out["volume_fraction"] = geometry.metal_area / area
            out["specific_surface"] = geometry.surface_length / area
        return out
