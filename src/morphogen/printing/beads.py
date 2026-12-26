"""The solid that a toolpath prints: its beads, with the gaps between them.

:func:`printed_solid` lays a bead along every path of an extrusion (a
:class:`~morphogen.printing.toolpaths.Toolpath`) or of a file of G-code, and returns them as
a realization (:class:`~morphogen.models.beads.BeadStructure`): its voxels, its implicit
function, its surface, and through them its porosity and its stiffness, as those of any other
microstructure. The part drawn, the part printed and the test then share one geometry::

    import morphogen as mg

    part = mg.models.Part(...).generate(domain)
    path = mg.printing.toolpath(part, "mex", infill=0.3, pattern="gyroid")
    beads = mg.printing.printed_solid(path)
    image = beads.voxelize(voxel_size=0.05)

*The width of the beads.* A toolpath gives it (the ``beadwidth`` of its profiles). A file of
G-code gives the filament pushed along each path: the width is that of the bead of this
volume and of the height of the layer (:func:`~morphogen.models.beads.bead_width`), the
material conserved. Programs that push the volume of the whole rectangle ``w h`` per unit
length (as :func:`morphogen.io.gcode.write_gcode`) thus give beads wider than their paths are
spaced, which overlap: the overlaps are counted once in the solid, and
:meth:`~morphogen.models.beads.BeadStructure.deposited_volume` keeps what was laid.

*A period of a long part.* A periodic ``domain`` cuts a window out of the toolpath: its paths
clipped to the window along the axes where they cross it. The gauge length of a test bar is
such a window: long along the bar, the window one period of its infill (the paths must repeat
over it), with a margin of void on the other sides.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from morphogen.domain import Domain
from morphogen.models.beads import KINDS, BeadStructure, bead_width
from morphogen.models.infills import clip_segments
from morphogen.printing.processes import length_unit
from morphogen.printing.toolpaths import Toolpath

__all__ = ["printed_solid"]


def _segments(points: np.ndarray, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    start = points if closed else points[:-1]
    end = np.roll(points, -1, axis=0) if closed else points[1:]
    keep = np.any(start != end, axis=1)
    return start[keep], end[keep]


def _from_toolpath(path: Toolpath, width, height):
    """The segments of the paths of a toolpath: starts, ends, widths, heights, kinds."""
    if path.kind != "extrusion":
        raise ValueError(f"printed_solid: the paths of an extrusion, got a toolpath of {path.kind}")
    mm = length_unit(path.unit) / 1e-3
    out = []
    for lay in path.layers:
        paths = [(c, True, lay.contour_profile, 1) for c in lay.contours]
        paths += [(h, False, lay.hatch_profile, 2) for h in np.asarray(lay.hatches)]
        paths += [(p, False, lay.polyline_profile, 2) for p in lay.polylines]
        for points, closed, profile, kind in paths:
            given = path.profiles.get(profile, {})
            w = width if width is not None else given.get("beadwidth", 0.0) / mm
            h = height if height is not None else given.get("beadheight", 0.0) / mm or path.layer
            if not w > 0.0:
                raise ValueError(f"printed_solid: the profile {profile!r} gives no beadwidth: "
                                 "give the width of the beads")  # fmt: skip
            a, b = _segments(points, closed)
            out.append((a, b, lay.ztop - 0.5 * h, w, h, kind))
    return out


def _from_gcode(read: dict, width, height, filament: float, rounding: float):
    """The same of the paths of a file of G-code (all of one kind, of the infill)."""
    layers = sorted(read["layers"], key=lambda lay: lay["z"])
    tops = np.unique([lay["z"] for lay in layers])
    if height is None and len(tops) < 2:
        raise ValueError("printed_solid: a single layer: give the height of the beads")
    steps = np.diff(tops, prepend=0.0)
    if len(tops) > 1:  # a raft or an offset under the first layer is not its height
        steps[0] = min(steps[0], steps[1]) if steps[0] > 0 else steps[1]
    section = 0.25 * math.pi * filament**2
    out = []
    for lay in layers:
        h = height if height is not None else float(steps[np.searchsorted(tops, lay["z"])])
        for points, pushed in zip(lay["paths"], lay["extruded"], strict=True):
            a, b = _segments(points, False)
            length = float(np.linalg.norm(b - a, axis=1).sum())
            if not length > 0.0:
                continue
            if width is None and not pushed > 0.0:
                raise ValueError("printed_solid: paths with no filament pushed (the axis E): "
                                 "give the width of the beads")  # fmt: skip
            w = width if width is not None else float(
                bead_width(pushed * section / length, h, rounding))  # fmt: skip
            out.append((a, b, lay["z"] - 0.5 * h, w, h, 2))
    return out


def printed_solid(
    path,
    *,
    domain: Domain | None = None,
    width: float | None = None,
    height: float | None = None,
    rounding: float = 1.0,
    bonded_width: float | None = None,
    bonded_height: float | None = None,
    separate: bool = False,
    filament: float = 1.75,
) -> BeadStructure:
    """The beads of a toolpath, as a realization (see the module).

    Parameters
    ----------
    path
        A :class:`~morphogen.printing.toolpaths.Toolpath` of an extrusion, a file of G-code or
        what :func:`~morphogen.io.gcode.read_gcode` returns of one (millimetres).
    domain
        The box of the realization: by default that of the beads. A periodic one cuts a
        window of the paths (see the module).
    width, height
        Those of the beads, in the unit of the toolpath: by default those of its profiles, or
        for G-code the thickness of the layers and the width of the filament pushed.
    rounding
        The rounding of their sections: 1 for half-round sides, 0 for a rectangle
        (:mod:`morphogen.models.beads`).
    bonded_width, bonded_height
        The width over which the beads of two layers are bonded and the height over which those
        of a layer that touch are, at most those of each bead: by default the flats that touch
        (:mod:`morphogen.models.beads`).
    separate
        Whether the perimeters are the phase 1 and the infill the phase 2 (toolpaths);
        otherwise all the beads are the phase 1.
    filament
        G-code: the diameter of the filament, mm.
    """
    for name, value in (("width", width), ("height", height)):
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"printed_solid: {name} must be a positive length, got {value!r}")
    if isinstance(path, Toolpath):
        unit, parts = path.unit, _from_toolpath(path, width, height)
    else:
        if separate:
            raise ValueError("printed_solid: G-code does not tell the perimeters from the infill")
        if isinstance(path, (str, Path)):
            from morphogen.io.gcode import read_gcode

            path = read_gcode(path)
        unit, parts = path["unit"], _from_gcode(path, width, height, float(filament), rounding)
    if not parts:
        raise ValueError("printed_solid: the toolpath prints nothing")
    count = [len(p[0]) for p in parts]
    a, b = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    z, w, h, phase = (np.repeat([p[k] for p in parts], count) for k in (2, 3, 4, 5))
    if domain is None:
        half = 0.5 * w[:, None]
        lower = np.append((np.minimum(a, b) - half).min(axis=0), (z - 0.5 * h).min())
        upper = np.append((np.maximum(a, b) + half).max(axis=0), (z + 0.5 * h).max())
        domain = Domain(size=tuple(upper - lower), origin=tuple(lower), periodic=False, unit=unit)
    elif domain.periodic:
        a, b, kept = clip_segments(a, b, domain.lower[:2], domain.upper[:2])
        inside = (z[kept] > domain.lower[2]) & (z[kept] < domain.upper[2])
        a, b, kept = a[inside], b[inside], kept[inside]
        z, w, h, phase = z[kept], w[kept], h[kept], phase[kept]
    names = {v: k for k, v in KINDS.items()} if separate else None
    return BeadStructure(domain, np.column_stack([a, z]), np.column_stack([b, z]), w, h,
                         rounding=rounding, bonded_width=bonded_width,
                         bonded_height=bonded_height, phase=phase if separate else 1, names=names,
                         metadata={"source": "toolpath"})  # fmt: skip
