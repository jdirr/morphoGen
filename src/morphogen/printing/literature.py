"""What the peer-reviewed literature reports on the limits of the processes: the results of
``data/literature.yaml`` (journal articles, theses and reviewed proceedings; no maker's or
service bureau's guide), each a value with its kind, its material, its conditions and its
source; the limits of a process against them (:func:`compare`); and two laws of that
literature, the roughness of the steps of the layers (:func:`stair_step_roughness`,
:func:`surface_roughness`) and the walls of directed energy deposition
(:func:`deposited_wall`).

The kinds of a result (:data:`KINDS`):

``recommended``
    a design rule of its authors (for a layer, the layer of their process);
``built``
    the extreme that was built: the thinnest wall or strut, the narrowest hole, the
    lowest angle from the plate, the most slender strut;
``failed``
    what failed at that value or beyond it (thinner, narrower, lower);
``law``
    a relation measured or modelled.

A result bears on a limit of the processes (:data:`LIMITS`) or on a topic beside them
(:data:`TOPICS`): the longest one-sided horizontal overhang (``cantilever``), the
narrowest hole with a horizontal axis that comes out round without support
(``horizontal_hole``), the widest one built without support (``hole_overhang``), the
smallest lattice cell cleared of powder (``cell_size``), the roughness of the surface and
the size of the struts as built (``roughness``, ``strut_size``), the scale of a green part
(``shrinkage``). Lengths are in metres, angles in degrees from the build plate.

The verdict of a limit (:data:`VERDICTS`, :func:`compare`): a limit that is a smallest size
or angle (the thinnest wall, the self-supporting angle...) is ``laxer`` than the literature
when it lets through a value that failed, or less than every value built or recommended;
``stricter`` when it asks for more than every value built or recommended; ``within``
otherwise. A largest one (the bridge, the slenderness) is read the other way round. A
layer is ``within`` the layers of the literature or ``differs`` from them; ``none``: no
result bears on the limit. The limits of the processes are design recommendations for
usual conditions; the literature reports the best of tuned processes as well: a limit
stricter than it is expected, a laxer one is worth a look.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from morphogen.library.units import quantity
from morphogen.printing.processes import _default, get_process, length_unit

#: The file of the results of the literature, ``data/literature.yaml`` beside this module.
#:
#: :meta hide-value:
DATA = Path(__file__).with_name("data") / "literature.yaml"
#: The kinds of a result.
KINDS = ("recommended", "built", "failed", "law")
#: How surely a value was read in its source.
CONFIDENCE = ("high", "medium")
#: The limits of the processes that the literature bears on.
LIMITS = ("layer", "min_wall", "min_strut", "min_hole", "drain", "gap", "overhang",
          "strut_overhang", "bridge", "slenderness")  # fmt: skip
#: The topics beside the limits.
TOPICS = ("cantilever", "horizontal_hole", "hole_overhang", "cell_size", "roughness",
          "strut_size", "shrinkage")  # fmt: skip
#: The criteria whose largest value is the laxest (the others: the smallest).
UPPER = ("bridge", "slenderness", "cantilever", "hole_overhang")
#: The criteria that are angles (degrees from the plate) and ratios; the others are lengths.
ANGLES = ("overhang", "strut_overhang")
RATIOS = ("slenderness", "shrinkage")
#: The verdicts of a limit against the literature.
VERDICTS = ("within", "stricter", "laxer", "differs", "none")


@dataclass(frozen=True)
class Evidence:
    """A result of the literature on a limit of a process: its ``kind`` (:data:`KINDS`),
    its ``value`` (low, high; equal for one value; None for a law without one), in metres
    for a length, degrees from the plate for an angle, or a ratio (``unit``: ``"m"``,
    ``"deg"`` or ``""``), its material, its conditions, its source (a key of
    :func:`literature_sources`) and the ``confidence`` with which it was read."""

    process: str
    criterion: str
    kind: str
    value: tuple[float, float] | None
    unit: str
    material: str
    conditions: str
    source: str
    confidence: str

    def text_value(self, unit: str = "mm") -> str:
        """The value as text, a length in ``unit``."""
        if self.value is None:
            return ""
        low, high = self.value
        if self.unit == "m":
            s = length_unit(unit)
            low, high, suffix = low / s, high / s, f" {unit}"
        elif self.unit == "deg":
            suffix = "°"
        else:
            suffix = ""
        if low == high:
            return f"{low:.3g}{suffix}"
        return f"{low:.3g} to {high:.3g}{suffix}"

    def describe(self, unit: str = "mm") -> str:
        """The result in a line: its kind and value, its material and conditions, its
        source."""
        value = self.text_value(unit)
        head = f"{self.kind} {value}" if value else self.kind
        return f"{head} ({self.material}; {self.conditions}) [{self.source}]"


@dataclass(frozen=True)
class Comparison:
    """A limit of a process against the literature: the ``value`` of the process (a length
    in ``unit``, an angle in degrees, a ratio), its ``verdict`` (:data:`VERDICTS`) and the
    results that bear on it."""

    process: str
    criterion: str
    value: float
    unit: str
    verdict: str
    evidence: tuple[Evidence, ...]

    def describe(self) -> str:
        """The comparison in a few lines: the limit and its verdict, then each result."""
        suffix = "°" if self.criterion in ANGLES else (
            "" if self.criterion in RATIOS else f" {self.unit}")  # fmt: skip
        lines = [f"{self.criterion} {self.value:.3g}{suffix}: {self.verdict}"]
        lines += [f"  {e.describe(self.unit)}" for e in self.evidence]
        return "\n".join(lines)


def _value(criterion: str, value) -> tuple[tuple[float, float] | None, str]:
    """The value of a result as (low, high) and its unit."""
    if value is None:
        return None, ("deg" if criterion in ANGLES else "")
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    if len(items) not in (1, 2):
        raise ValueError(f"literature: a value or a pair (low, high), got {value!r}")
    lengths = [isinstance(v, str) for v in items]
    if any(lengths) and not all(lengths):
        raise ValueError(f"literature: both ends of a range with their units, got {value!r}")
    if all(lengths):
        numbers = [float(quantity(v, "length")) for v in items]
        unit = "m"
    else:
        numbers = [float(v) for v in items]
        unit = "deg" if criterion in ANGLES else ""
    low, high = min(numbers), max(numbers)
    if not (math.isfinite(low) and math.isfinite(high) and low > 0):
        raise ValueError(f"literature: a positive value, got {value!r}")
    if unit == "deg" and not high < 90:
        raise ValueError(f"literature: an angle from the plate below 90°, got {value!r}")
    if unit == "" and criterion not in RATIOS and criterion not in TOPICS:
        raise ValueError(f"literature: {criterion} is a length (give its unit), got {value!r}")
    return (low, high), unit


def _evidence(entry: dict) -> Evidence:
    known = {"process", "criterion", "kind", "value", "material", "conditions", "source",
             "confidence"}  # fmt: skip
    unknown = sorted(set(entry) - known)
    if unknown:
        raise ValueError(f"literature: unknown keys {unknown}")
    criterion = str(entry.get("criterion"))
    if criterion not in LIMITS + TOPICS:
        raise ValueError(f"literature: criterion one of {', '.join(LIMITS + TOPICS)}, got "
                         f"{criterion!r}")  # fmt: skip
    kind = str(entry.get("kind"))
    if kind not in KINDS:
        raise ValueError(f"literature: kind one of {', '.join(KINDS)}, got {kind!r}")
    confidence = str(entry.get("confidence"))
    if confidence not in CONFIDENCE:
        raise ValueError(f"literature: confidence one of {', '.join(CONFIDENCE)}")
    value, unit = _value(criterion, entry.get("value"))
    if value is None and kind != "law":
        raise ValueError(f"literature: a result of kind {kind} gives its value")
    for key in ("process", "material", "conditions", "source"):
        if not str(entry.get(key) or "").strip():
            raise ValueError(f"literature: every result gives its {key}")
    return Evidence(str(entry["process"]), criterion, kind, value, unit,
                    " ".join(str(entry["material"]).split()),
                    " ".join(str(entry["conditions"]).split()), str(entry["source"]),
                    confidence)  # fmt: skip


def load_literature(path=None) -> tuple[list[Evidence], dict[str, str]]:
    """The results of a file of the literature (YAML: ``evidence``, a list of results;
    ``sources``, the references by their keys) and its references; without ``path``, those
    of morphoGen (``DATA``)."""
    data = yaml.safe_load(Path(DATA if path is None else path).read_text(encoding="utf-8")) or {}
    found = [_evidence(dict(entry)) for entry in data.get("evidence") or []]
    return found, dict(data.get("sources") or {})


@functools.cache
def _literature() -> tuple[tuple[Evidence, ...], dict[str, str]]:
    found, refs = load_literature(DATA)
    return tuple(found), refs


def literature_sources() -> dict[str, str]:
    """The references of the literature by their keys (with those of the processes, which
    some results share)."""
    return {**_default()[1], **_literature()[1]}


def _process_name(process) -> str | None:
    """The name of a process of morphoGen (or of a :class:`Process` of one), None if it is
    none of them."""
    name = getattr(process, "name", process)
    try:
        return get_process(str(name)).name
    except ValueError:
        return None


def evidence(process=None, criterion=None, *, kind=None, confidence=None) -> list[Evidence]:
    """The results of the literature: all, or those of a ``process`` (a name, an alias or a
    :class:`~morphogen.printing.processes.Process`; none for a process of one's own), of a
    ``criterion``, of a ``kind`` and of a ``confidence`` (each one value or several)."""
    found = list(_literature()[0])
    if process is not None:
        name = _process_name(process)
        found = [e for e in found if e.process == name]

    def among(value):
        return {value} if isinstance(value, str) else set(value)

    if criterion is not None:
        wanted = among(criterion)
        unknown = sorted(wanted - set(LIMITS + TOPICS))
        if unknown:
            raise ValueError(f"criterion: one of {', '.join(LIMITS + TOPICS)}, got {unknown}")
        found = [e for e in found if e.criterion in wanted]
    if kind is not None:
        found = [e for e in found if e.kind in among(kind)]
    if confidence is not None:
        found = [e for e in found if e.confidence in among(confidence)]
    return found


def _limit(proc, criterion: str) -> float | None:
    """A limit of a process in SI units (metres, degrees, ratios)."""
    if criterion == "strut_overhang":
        return proc.strut_angle if proc.strut_overhang is not None else None
    return getattr(proc, criterion)


def verdict(criterion: str, value: float, results) -> str:
    """The verdict (:data:`VERDICTS`) of a limit of ``value`` (in the units of the results)
    against ``results`` (:class:`Evidence`), see the module."""
    kept = [e for e in results if e.kind != "law" and e.value is not None]
    if not kept:
        return "none"
    if criterion == "layer":
        low = min(e.value[0] for e in kept)
        high = max(e.value[1] for e in kept)
        tol = 1e-9 * abs(value)
        return "within" if low - tol <= value <= high + tol else "differs"
    sign = -1.0 if criterion in UPPER else 1.0  # a largest value: read the other way round
    v = sign * value
    tol = 1e-9 * abs(value)

    def span(e):
        low, high = sorted((sign * e.value[0], sign * e.value[1]))
        return low, high

    failed = [span(e) for e in kept if e.kind == "failed"]
    known = [span(e) for e in kept if e.kind in ("recommended", "built")]
    if failed and v <= max(high for _, high in failed) + tol:
        return "laxer"  # it lets through what failed
    if known and v < min(low for low, _ in known) - tol:
        return "laxer"  # less than every value built or recommended
    if known and v > max(high for _, high in known) + tol:
        return "stricter"
    return "within"


def compare(process, unit: str = "mm") -> list[Comparison]:
    """The limits of a process (a name, an alias or a
    :class:`~morphogen.printing.processes.Process`) that it gives, each against the results
    of the literature on its process (lengths in ``unit``)."""
    from morphogen.printing.processes import resolve_process

    proc = resolve_process(process)
    name = _process_name(proc)
    s = length_unit(unit)
    out = []
    for criterion in LIMITS:
        value = _limit(proc, criterion)
        if value is None:
            continue
        results = tuple(evidence(name, criterion)) if name is not None else ()
        shown = value if criterion in ANGLES + RATIOS else value / s
        out.append(Comparison(proc.name, criterion, float(shown), unit,
                              verdict(criterion, float(value), results), results))  # fmt: skip
    return out


def stair_step_roughness(angle, layer):
    """The roughness Ra of the steps of the layers on a surface at ``angle`` (degrees from
    the build plate, 0 to 90) built in layers of thickness ``layer``: ``layer cos(angle) /
    4``, the mean deviation from its mean line of the sawtooth of the steps, whose height
    across the surface is ``layer cos(angle)`` (Strano et al. 2013); 0 on vertical walls and
    on horizontal faces, which are flat. The particles that stick to the surface add to it,
    the more on downward faces."""
    a = np.asarray(angle, dtype=float)
    if np.any((a < 0.0) | (a > 90.0)) or not np.all(np.isfinite(a)):
        raise ValueError("stair_step_roughness: angles from the plate, from 0 to 90 degrees")
    t = np.asarray(layer, dtype=float)
    if np.any(t <= 0.0):
        raise ValueError("stair_step_roughness: a layer > 0")
    out = t * np.cos(np.radians(a)) / 4.0
    return np.where(a == 0.0, 0.0, np.where(a == 90.0, 0.0, out))


def surface_roughness(surface, layer: float, build: str = "+z", *, faces: str = "all") -> float:
    """The roughness Ra of the steps of the layers of a surface (a
    :class:`~morphogen.mesh.surface.SurfaceMesh`, oriented outward) built along ``build``
    (``+z``, ``-x``...), the mean of :func:`stair_step_roughness` over its area: of
    ``"all"`` its faces, the ``"downward"`` ones or the ``"upward"`` ones (in the units of
    ``layer``). Faces normal to the build direction are flat."""
    from morphogen.analysis.printability import DIRECTIONS, build_direction

    if faces not in ("all", "downward", "upward"):
        raise ValueError("faces: all, downward or upward")
    axis, sense = DIRECTIONS[build_direction(build)]
    b = np.zeros(3)
    b[axis] = sense
    normals = np.asarray(surface.face_normals(), dtype=float)
    v = np.asarray(surface.vertices)[np.asarray(surface.faces)]
    areas = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    lengths = np.linalg.norm(normals, axis=1)
    ok = lengths > 0.0
    up = np.zeros(len(normals))
    up[ok] = normals[ok] @ b / lengths[ok]
    keep = ok.copy()
    if faces == "downward":
        keep &= up < 0.0
    elif faces == "upward":
        keep &= up > 0.0
    if not np.any(keep) or areas[keep].sum() <= 0.0:
        return 0.0
    tilt = np.degrees(np.arccos(np.clip(np.abs(up[keep]), 0.0, 1.0)))  # from the plate
    flat = np.abs(up[keep]) > 1.0 - 1e-9
    ra = np.where(flat, 0.0, stair_step_roughness(tilt, layer))
    return float(np.sum(ra * areas[keep]) / np.sum(areas[keep]))


def deposited_wall(thickness: float, track: float, overlap: float = 0.3,
                   accuracy: float = 0.0) -> tuple[int, float]:  # fmt: skip
    """The tracks of a wall of directed energy deposition (Ponche et al. 2012): ``n`` tracks
    of width ``track`` overlapped by the share ``overlap`` build a wall ``n d - (n - 1) r d``
    thick; the fewest tracks whose wall is at least ``thickness`` plus half the
    ``accuracy`` of the process (all in one unit), and the thickness of that wall."""
    d, r = float(track), float(overlap)
    if not d > 0.0:
        raise ValueError("deposited_wall: a track width > 0")
    if not 0.0 <= r < 1.0:
        raise ValueError("deposited_wall: an overlap in [0, 1)")
    need = float(thickness) + 0.5 * float(accuracy)
    if not need > 0.0:
        raise ValueError("deposited_wall: a thickness > 0")
    n = max(1, math.ceil((need - r * d) / (d * (1.0 - r)) - 1e-12))
    return n, n * d - (n - 1) * r * d
