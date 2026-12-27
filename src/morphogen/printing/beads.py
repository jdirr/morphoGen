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
volume and height (:func:`~morphogen.models.beads.bead_width`), the
material conserved; a path that pushes too little to fill the height is a strand of the
rounding asked, as wide as that allows, on the layer below. Programs that push the volume of
the whole rectangle ``w h`` per unit length (as :func:`morphogen.io.gcode.write_gcode`) thus
give beads wider than their paths are spaced, which overlap: the overlaps are counted once in
the solid, and
:meth:`~morphogen.models.beads.BeadStructure.deposited_volume` keeps what was laid.

*The height of the beads.* That of the layers of a toolpath. In G-code the layers may differ (a
thicker first one, supports, a line to purge the nozzle, a spiral): the paths are laid in the
order of the file, and each bead goes from its top down to what lies under its path, the bed
at the height 0 or the beads there. Where the path rests on several heights (sparse lines
crossing those of the layer below, an infill laid every other layer), the height is that which
gives the bead a width near those of the rest of the file. A path over a void is as high as its
layer.

*A period of a long part.* A periodic ``domain`` cuts a window out of the toolpath: its paths
clipped to the window along the axes where they cross it. The gauge length of a test bar is
such a window: long along the bar, the window one period of its infill (the paths must repeat
over it), with a margin of void on the other sides.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

from morphogen.domain import Domain
from morphogen.kernels import beads as kernel
from morphogen.models.beads import KINDS, BeadStructure, bead_width
from morphogen.models.infills import clip_segments
from morphogen.printing.processes import length_unit
from morphogen.printing.toolpaths import Toolpath

__all__ = ["printed_solid"]

#: G-code: a bead is at most this many times wider than it is high
_FLATTEST = 40.0
#: G-code: a path rests on what lies under the first of these shares of its length, or of the
#: others if its bead is then nearer in width to the others of the file, by more than the
#: logarithm ``_DOUBT``
_SHARES = (0.05, 0.002, 0.01, 0.25, 0.6)
_DOUBT = 0.2
_MAX_PIXELS = 2.0e7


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


def _middle(values: np.ndarray, weights: np.ndarray, group: np.ndarray) -> np.ndarray:
    """The median of the values by their weights in each group (numbered in turn from 0)."""
    order = np.lexsort((values, group))
    total = np.cumsum(weights[order])
    last = np.cumsum(np.bincount(group)) - 1
    before = np.concatenate([[0.0], total[last[:-1]]])
    return values[order][np.searchsorted(total, 0.5 * (before + total[last]))]


def _heights(a, b, offsets, top, area, width, rounding: float) -> np.ndarray:
    """The heights of the beads of the paths of a file, laid in its order: from its top, each
    down to what its path rests on (the bed is at 0). Where a path rests on several heights,
    as sparse lines that cross those of the layer below here and there, the filament pushed
    tells: the bead is as wide as the others of the file. A path that rests on nothing near, a
    bridge or the first layer of a part above the bed, is as high as the rest of its layer or,
    if all of it hangs, as wide as the beads of the layer above."""
    round_off = (1.0 - 0.25 * math.pi) * rounding**2  # A = w h - round_off h^2
    pushed = bool(np.all(area > 0.0))
    if pushed:
        most = np.sqrt(area / (1.0 - round_off))  # as high as wide
        least, radius = np.sqrt(area / _FLATTEST), 0.7 * np.sqrt(area)
    else:
        most = np.full(len(top), float(width))
        least, radius = most / _FLATTEST, 0.5 * most
    lower = np.minimum(a, b).min(axis=0) - radius.max()
    extent = np.maximum(a, b).max(axis=0) + radius.max() - lower
    pixel = max(0.5 * float(np.median(radius)), math.sqrt(float(np.prod(extent)) / _MAX_PIXELS))
    shape = np.maximum(1, np.ceil(extent / pixel)).astype(np.int64)
    shares = np.array(_SHARES if pushed else _SHARES[:1])
    rest = kernel.supports(a, b, offsets, top, radius, least, shares, lower, pixel, shape)
    heights = top[:, None] - rest
    near = (heights >= least[:, None] * (1.0 - 1e-9)) & (heights <= most[:, None] * (1.0 + 1e-9))
    found, height, usual = near[:, 0], heights[:, 0], None
    length = np.add.reduceat(np.linalg.norm(b - a, axis=1), offsets[:-1])
    if pushed and near.any():
        wide = area[:, None] / heights.clip(1e-300) + round_off * heights
        sure = near.all(axis=1) & (np.ptp(heights, axis=1) < 1e-6)
        sure = sure if sure.any() else found if found.any() else near.any(axis=1)
        usual = _middle(np.where(near, wide, 0.0)[sure].max(axis=1), length[sure],
                        np.zeros(sure.sum(), int))[0]  # fmt: skip
        miss = np.abs(np.log(wide / usual)) + _DOUBT * (np.abs(heights - heights[:, :1]) > 1e-6)
        best = np.argmin(np.where(near, miss, np.inf), axis=1)
        found, height = near.any(axis=1), np.take_along_axis(heights, best[:, None], 1)[:, 0]
    if found.all():
        return height
    tops, layer = np.unique(np.round(top, 6), return_inverse=True)
    layer = layer.ravel()
    laid, group = np.unique(layer[found], return_inverse=True)  # the layers that rest on others
    if usual is None:  # from the layer below; a part above the bed starts with its second step
        steps = np.diff(tops, prepend=0.0)
        if len(tops) > 1:
            steps[0] = min(steps[0], steps[1]) if steps[0] > 0.0 else steps[1]
        elif not len(laid):
            raise ValueError("printed_solid: a single layer, not on the bed: give the height of "
                             "the beads")  # fmt: skip
        other = steps[layer]
    else:  # as wide as the beads of the first layer above that rests on another
        full = area[found] / height[found] + round_off * height[found]
        wider = np.append(_middle(full, length[found], group.ravel()), usual)
        wider = wider[np.searchsorted(laid, layer)]
        root = np.sqrt(np.maximum(wider**2 - 4.0 * round_off * area, 0.0))
        other = np.minimum(2.0 * area / (wider + root), most)
    if len(laid):  # over a void, as high as the rest of its layer
        typical = np.full(len(tops), np.nan)
        typical[laid] = _middle(height[found], length[found], group.ravel())
        other = np.where(np.isnan(typical[layer]), other, typical[layer])
    return np.where(found, height, other)


def _from_gcode(read: dict, width, height, filament: float, rounding: float):
    """The same of the paths of a file of G-code (all of one kind, of the infill)."""
    section = 0.25 * math.pi * filament**2
    paths, tops, areas = [], [], []
    for lay in read["layers"]:
        for points, levels, pushed in zip(lay["paths"], lay["heights"], lay["extruded"],
                                          strict=True):  # fmt: skip
            a, b = points[:-1], points[1:]
            keep = np.any(a != b, axis=1)
            a, b, top = a[keep], b[keep], levels[1:][keep]
            length = float(np.linalg.norm(b - a, axis=1).sum())
            if not length > 0.0:
                continue
            if width is None and not pushed > 0.0:
                raise ValueError("printed_solid: paths with no filament pushed (the axis E): "
                                 "give the width of the beads")  # fmt: skip
            # a path that climbs (a turn of a spiral) in pieces, each at its height
            cuts = [0, *(np.flatnonzero(np.abs(np.diff(top)) > 1e-9) + 1).tolist(), len(top)]
            for i, j in itertools.pairwise(cuts):
                paths.append((a[i:j], b[i:j]))
                tops.append(float(top[i]))
                areas.append(pushed * section / length)
    if not paths:
        return []
    if height is None:
        offsets = np.cumsum([0] + [len(a) for a, _ in paths])
        a, b = (np.concatenate([p[k] for p in paths]) for k in (0, 1))
        heights = _heights(a, b, offsets, np.array(tops), np.array(areas), width, rounding)
    else:
        heights = np.full(len(paths), float(height))
    out = []
    for (a, b), top, area, h in zip(paths, tops, areas, heights.tolist(), strict=True):
        middle, w = top - 0.5 * h, width
        if w is None:
            full = rounding * h**2 - (4.0 - math.pi) * (0.5 * rounding * h) ** 2
            if area < full:  # too little to fill the layer: a strand on the layer below
                low = h * math.sqrt(area / full)
                middle, h, w = top - h + 0.5 * low, low, rounding * low
            else:
                w = float(bead_width(area, h, rounding))
        out.append((a, b, middle, w, h, 2))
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
        window of the paths (see the module). Its unit, when it has one, is that of the
        realization.
    width, height
        Those of the beads, in the unit of the toolpath: by default those of its profiles, or
        for G-code the height above what lies under each path and the width of the filament
        pushed (see the module).
    rounding
        The rounding of their sections: 1 for half-round sides, 0 for a rectangle
        (:mod:`morphogen.models.beads`).
    bonded_width, bonded_height
        The width over which the beads of two layers are bonded and the height over which those
        of a layer that touch are, at most those of each bead: by default the flats that touch
        (:mod:`morphogen.models.beads`).
    separate
        Whether the perimeters are the phase 1 and the infill the phase 2 (toolpaths), where
        both hold a place the first, laid before; otherwise all the beads are the phase 1.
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
    elif domain.unit and unit and length_unit(domain.unit) != length_unit(unit):
        scale = length_unit(unit) / length_unit(domain.unit)
        a, b, z, w, h = (scale * v for v in (a, b, z, w, h))
        bonded_width, bonded_height = (None if v is None else scale * np.asarray(v, dtype=float)
                                       for v in (bonded_width, bonded_height))  # fmt: skip
    if domain.periodic:
        a, b, kept = clip_segments(a, b, domain.lower[:2], domain.upper[:2])
        inside = (z[kept] > domain.lower[2]) & (z[kept] < domain.upper[2])
        a, b, kept = a[inside], b[inside], kept[inside]
        z, w, h, phase = z[kept], w[kept], h[kept], phase[kept]
    names = {v: k for k, v in KINDS.items()} if separate else None
    return BeadStructure(domain, np.column_stack([a, z]), np.column_stack([b, z]), w, h,
                         rounding=rounding, bonded_width=bonded_width,
                         bonded_height=bonded_height, phase=phase if separate else 1, names=names,
                         metadata={"source": "toolpath"})  # fmt: skip
