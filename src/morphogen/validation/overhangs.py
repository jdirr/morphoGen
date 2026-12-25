"""The channel and the overhang of four parts built by NIST and scanned by X-ray tomography,
against the surfaces of :mod:`morphogen.printing.asbuilt`.

**The parts.** The Overhang Part X4 of NIST's Additive Manufacturing Metrology Testbed: a
block of 9 x 5 x 5 mm of nickel alloy 625, built upright (z) in 250 layers of 20 µm, with a
horizontal channel 4 mm in diameter along x (blind, 3 mm long) and, at its other end, a flat
face at 45° over a step 1 mm high (:func:`drawn`). Four were built on one plate on 28 June
2019, their outlines scanned at 100 W and 900 mm/s on the drawn edges of the parts, their
inside at 195 W and 800 mm/s, 0.1 mm apart (the scan commands of the record, which
:func:`morphogen.io.read_xypt` reads). The record of the scans holds the triangle surface of
each.

**The measures.** :func:`fetch` downloads the surfaces (about 200 MB each), :func:`read_scan`
reads one, :func:`align` places it on the drawing (by its walls and its two horizontal faces
that look up, taken at their drawn heights on average) and :func:`offsets` gives how far the
metal goes beyond the drawing, along its normal: on the wall of the channel by its slope ``u``
(-1 the floor, 0 the sides, 1 the roof), on the outer walls, on the face at 45° and on the two
horizontal faces. :data:`MEASURED` holds the results for the four parts, in micrometres.

**What comes out** (:func:`calibrate`, :func:`compare`; theory notes §371). The law::

    T(u) = offset · √(1 - u²) + sink · max(u, 0) + dross · max(u, 0)^p + height · u

fitted on the channel alone, holds at every slope to 8 to 10 µm (root mean square; 24 µm at
most): the sides come in by 66 to 71 µm and the roof comes down by 0.55 to 0.61 mm.
``height`` is that of the channel from the horizontal faces, which lie 28 to 37 µm lower,
between one and two layers. With an offset equal on every surface the fit is at 11 to 12 µm,
and with the dross alone (``sink`` 0) at 24 to 31 µm.

On the face at 45°, which the fit has not seen, the law gives the displacement to 13 to 20 µm
of 123 to 173 µm. That face does not tell ``sink`` from the dross: the dross alone, worse on
the channel, gives it to 2 to 22 µm.

What this does not say: the outer walls are *inside* the drawing by 25 to 52 µm where the sides
of the channel are outside by about 70 µm, so one offset does not hold for both; the scans have
their own errors of scale and threshold, which the record does not state for these surfaces;
one alloy, one machine, one diameter of channel and one set of parameters were measured.

These works of the US government are in the public domain in the United States; cite:

Praniewicz, M., Lane, B., Kim, F., Saldana, C. (2020). X-ray computed tomography data of
Additive Manufacturing Metrology Testbed (AMMT) parts: "Overhang Part X4". NIST,
doi:10.18434/mds2-2291.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.validation._records import fetch_files

if TYPE_CHECKING:
    from morphogen.lattices.asbuilt import AsBuilt

_DATA = "https://data.nist.gov/od/ds/"

#: The files that :func:`fetch` knows: their address, size in bytes and SHA-256 sum.
FILES = {
    **{
        f"part{k}": (
            f"{_DATA}ark:/88434/mds2-2291/OverhangPartX4%20Part{k}%20Surface_cleaned.zip",
            size,
            sha,
        )
        for k, size, sha in (
            (1, 209972813, "d31dd4b72101cde9ec7422a74b4e1b2c87c21c0e92e1ee9ba71a54e18904f583"),
            (2, 197482785, "bda2bc07b0f2e2920e3f5ae378849319d75b22f36ae078fcaf6ed5cb12ac96f9"),
            (3, 197126801, "497037fc0d283fd84e1a01433b360a21ef7189a777e605d28539eb643d101790"),
            (4, 193332784, "360ab2f761d298818c96cfc6bf46696bfd3c125d541f2893f366fe3059e5cdbc"),
        )
    },
    "drawing": (
        _DATA + "mds2-2291/OverhangPart_9x5x5mm.STL",
        145284,
        "d9fc086ca8c0bc3722709e5c03a39c5c1cf60553845ff62f5699780e1d3c1734",
    ),
}
#: The part as drawn (mm): its sides, the radius, the axis (y, z) and the length of the channel
#: (from x = 0), where the overhang begins along x and the height of its step.
SIZE = (9.0, 5.0, 5.0)
RADIUS = 2.0
AXIS = (2.5, 2.5)
LENGTH = 3.0
OVERHANG = 6.0
STEP = 1.0
#: The thickness of the layers (mm).
LAYER = 0.02
#: The slopes at which the wall of the channel is measured: the middles of 40 equal classes.
SLOPES = np.linspace(-0.975, 0.975, 40)


@dataclass(frozen=True)
class Offsets:
    """How far the metal of a part goes beyond its drawing (µm, along the normal): on the
    wall of its ``channel`` at each of :data:`SLOPES`, on its two outer ``walls`` along the
    channel (y = 0 and y = 5 mm), on its ``face`` at 45° and on its horizontal ``floors``
    (z = 5 and z = 1 mm, zero on average: their mean sets the height)."""

    channel: tuple
    walls: tuple
    face: float
    floors: tuple = (0.0, 0.0)


#: What :func:`offsets` gives on the four parts.
MEASURED: tuple[Offsets, ...] = (
    Offsets((27, 60, 71, 71, 81, 80, 79, 82, 80, 82, 82, 79, 76, 70, 85, 87, 73, 57, 63,
         75, 78, 76, 76, 109, 136, 133, 126, 142, 165, 178, 185, 197, 203, 198, 204,
         218, 244, 313, 392, 546),
            (-52, -52), 111, (-11, 12)),
    Offsets((21, 50, 62, 65, 73, 74, 73, 74, 76, 77, 81, 74, 78, 67, 88, 86, 72, 58, 66,
         73, 80, 80, 74, 108, 136, 130, 132, 140, 151, 175, 182, 195, 193, 206, 214,
         229, 274, 342, 385, 521),
            (-47, -47), 153, (-8, 9)),
    Offsets((27, 50, 63, 66, 69, 73, 71, 72, 72, 75, 78, 74, 74, 67, 82, 85, 70, 54, 65,
         68, 79, 74, 70, 100, 125, 122, 116, 129, 144, 157, 159, 178, 174, 185, 187,
         230, 268, 283, 359, 540),
            (-38, -37), 109, (-8, 10)),
    Offsets((27, 52, 64, 71, 72, 72, 70, 74, 74, 77, 86, 76, 73, 68, 81, 84, 72, 61, 63,
         69, 77, 81, 71, 84, 120, 125, 112, 125, 133, 146, 150, 172, 182, 176, 181,
         193, 243, 284, 366, 499),
            (-25, -25), 100, (1, 0)),
)  # fmt: skip


def fetch(directory, names="part1", *, timeout: float = 600.0) -> dict[str, Path]:
    """Download the files ``names`` of :data:`FILES` into ``directory``, each checked against
    its SHA-256 sum (those already there with the right sum are kept); their paths by name."""
    return fetch_files(FILES, names, directory, timeout=timeout, largest=1e9)


def drawn(voxel_size: float = 0.05, *, margin: float = 0.0) -> VoxelImage:
    """The part as drawn: the level set of its solid (mm, negative inside) on voxels of
    ``voxel_size``, ``margin`` around it."""
    size = np.asarray(SIZE)
    n = tuple(int(v) for v in np.maximum(1, np.round((size + 2.0 * margin) / voxel_size)))
    domain = Domain(size=tuple(size + 2.0 * margin), origin=(-margin,) * 3, periodic=False)
    grid = Grid(domain, n)
    x, y, z = (np.asarray(domain.origin[a]) + (np.arange(n[a]) + 0.5) * grid.spacing[a]
               for a in range(3))  # fmt: skip
    x, y, z = x[:, None, None], y[None, :, None], z[None, None, :]
    if margin > 0:
        box = np.maximum.reduce([np.broadcast_to(v, n) for v in (
            -x, x - SIZE[0], -y, y - SIZE[1], -z, z - SIZE[2])])  # fmt: skip
    else:
        box = np.full(n, -float(size.max()))
    channel = np.maximum(np.hypot(y - AXIS[0], z - AXIS[1]) - RADIUS, x - LENGTH)
    open_side = np.maximum(OVERHANG - x, np.maximum(STEP - z, (z - y) / math.sqrt(2.0)))
    level = np.maximum(box, np.maximum(-channel, -open_side))
    return VoxelImage.from_grid(level, grid, name="level_set", metadata={"model": "overhang_x4"})


# -- the scans -----------------------------------------------------------------------


@dataclass(frozen=True)
class Scan:
    """A sample of the triangles of a scanned surface (mm): their centres, their unit normals
    out of the metal and their areas."""

    points: np.ndarray
    normals: np.ndarray
    areas: np.ndarray


_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])


def read_scan(path, *, triangles: int = 1_500_000) -> Scan:
    """The surface of a binary STL file, or of the only one in a zip archive: at most about
    ``triangles`` of its triangles, taken at equal intervals."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".stl")]
            if len(names) != 1:
                raise ValueError(f"{path.name}: {len(names)} STL files in it, one expected")
            with archive.open(names[0]) as handle:
                corners = _corners(handle, triangles, path.name)
    else:
        with open(path, "rb") as handle:
            corners = _corners(handle, triangles, path.name)
    edges = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    norm = np.linalg.norm(edges, axis=1)
    keep = norm > 0
    points, normals = corners[keep].mean(axis=1), edges[keep] / norm[keep, None]
    areas = 0.5 * norm[keep]
    inner = points - points.mean(axis=0)
    if np.sum(areas * np.sum(normals * inner, axis=1)) < 0:  # turned inward
        normals = -normals
    return Scan(points, normals, areas)


def _corners(handle, triangles: int, name: str) -> np.ndarray:
    head = handle.read(84)
    count = int(np.frombuffer(head, "<u4", 1, 80)[0]) if len(head) == 84 else 0
    if count == 0:
        raise ValueError(f"{name}: not a binary STL surface")
    every = max(1, math.ceil(count / max(1, int(triangles))))
    block = every * max(1, (1 << 18) // every)
    out = []
    while data := handle.read(block * _RECORD.itemsize):
        whole = len(data) // _RECORD.itemsize
        out.append(np.frombuffer(data, _RECORD, whole)["corners"][::every].astype(float))
    return np.concatenate(out)


#: The faces that place a scan: the axis of their normal, its sign, their position (mm) and the
#: box in which they are read; the walls of an axis share their offset, those of z cancel.
_FACES = (
    (0, -1, 0.0, (None, (0.4, 4.6), (0.4, 4.6))),
    (0, 1, SIZE[0], (None, (0.4, 4.6), (0.4, 4.6))),
    (1, -1, 0.0, ((0.4, 8.6), None, (1.2, 4.6))),
    (1, 1, SIZE[1], ((0.4, 5.6), None, (1.2, 4.6))),
    (2, 1, SIZE[2], ((0.4, 5.6), (0.4, 4.6), None)),
    (2, 1, STEP, ((6.4, 8.6), (1.6, 4.6), None)),
)


def _on_face(points, normals, face, reach: float) -> np.ndarray:
    axis, sign, place, box = face
    on = (sign * normals[:, axis] > 0.5) & (np.abs(points[:, axis] - place) < reach)
    for a, limits in enumerate(box):
        if limits is not None:
            on &= (points[:, a] > limits[0]) & (points[:, a] < limits[1])
    if axis == 0 and place == 0.0:  # beside the mouth of the channel
        on &= np.hypot(points[:, 1] - AXIS[0], points[:, 2] - AXIS[1]) > RADIUS + 0.35
    return on


def align(scan: Scan) -> Scan:
    """The scan placed on the drawing: turned and moved so that its outer walls lie as far
    from the drawn ones on opposite sides, and its two horizontal faces that look up at their
    drawn heights on average. The axes of the scan must be about those of the drawing (as
    those of the record), its place any."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def middle(axis: int, sign: int) -> float:
        on = sign * scan.normals[:, axis] > 0.9
        if not on.any():
            raise ValueError("overhang: no face of the part in this scan")
        order = np.argsort(scan.points[on, axis])
        total = np.cumsum(scan.areas[on][order])
        return float(scan.points[on, axis][order][np.searchsorted(total, 0.5 * total[-1])])

    x = np.zeros(9)  # the turn, the move, the offsets of the walls and half the step's
    x[3] = middle(0, 1) - SIZE[0]
    x[4] = 0.5 * (middle(1, -1) + middle(1, 1) - SIZE[1])
    x[5] = middle(2, 1) - SIZE[2]
    share = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]])

    def placed(x):
        turn = Rotation.from_rotvec(x[:3]).as_matrix()
        return (scan.points - x[3:6]) @ turn, scan.normals @ turn

    for reach in (0.5, 0.35, 0.25, 0.25):
        points, normals = placed(x)
        patches = []
        for face in _FACES:
            on = np.nonzero(_on_face(points, normals, face, reach))[0]
            if len(on) < 10:
                raise ValueError("overhang: a face of the part is missing in this scan")
            patches.append(scan.points[on[:: max(1, len(on) // 4000)]])

        def residuals(x, patches=patches):
            turn = Rotation.from_rotvec(x[:3]).as_matrix()
            out = []
            for (axis, sign, place, _), patch, part in zip(_FACES, patches, share, strict=True):
                gap = sign * ((patch - x[3:6]) @ turn[:, axis] - place)
                out.append((gap - part @ x[6:]) / math.sqrt(len(patch)))
            return np.concatenate(out)

        x = least_squares(residuals, x, loss="soft_l1", f_scale=0.03).x
    points, normals = placed(x)
    return Scan(points, normals, scan.areas)


def offsets(scan: Scan) -> Offsets:
    """How far the metal of an aligned scan (:func:`align`) goes beyond the drawing, in
    micrometres: means over the areas, away from the edges."""
    p, n, areas = scan.points, scan.normals, scan.areas

    def mean(values, on, share=areas) -> float:
        return 1e3 * float(np.average(values[on], weights=share[on]))

    y, z = p[:, 1] - AXIS[0], p[:, 2] - AXIS[1]
    r = np.maximum(np.hypot(y, z), 1e-9)
    inward = -(n[:, 1] * y + n[:, 2] * z) / r
    wall = (p[:, 0] > 0.4) & (p[:, 0] < LENGTH - 0.4) & (inward > 0.2)
    wall &= (r > 0.6 * RADIUS) & (r < 1.15 * RADIUS)
    slope, half = z / r, 0.5 * (SLOPES[1] - SLOPES[0])
    around = areas * inward / r  # the areas seen from the axis: means over the angle
    channel = tuple(mean(RADIUS - r, wall & (np.abs(slope - u) <= half), around) for u in SLOPES)

    def flat(face) -> float:
        axis, sign, place, _ = face
        return mean(sign * (p[:, axis] - place), _on_face(p, n, face, 0.4))

    gap, facing = (p[:, 1] - p[:, 2]) / math.sqrt(2.0), (n[:, 1] - n[:, 2]) / math.sqrt(2.0)
    face = (p[:, 0] > OVERHANG + 0.4) & (p[:, 0] < SIZE[0] - 0.4) & (facing > 0.2)
    face &= (np.abs(gap) < 0.45) & (p[:, 1] > STEP + 0.7) & (p[:, 1] < SIZE[1] - 0.7)
    return Offsets(channel, (flat(_FACES[2]), flat(_FACES[3])), mean(gap, face),
                   (flat(_FACES[4]), flat(_FACES[5])))  # fmt: skip


# -- the law -------------------------------------------------------------------------


@dataclass(frozen=True)
class OverhangFit:
    """The law fitted on the wall of a channel: the ``surface`` of the process (mm: no beads
    nor particles), the ``height`` of the channel over that of the horizontal faces (µm), the
    root mean square ``rms`` and the largest ``error`` of the fit (µm)."""

    surface: AsBuilt
    height: float
    rms: float
    error: float


def calibrate(measured: Offsets, *, in_plane: bool = True, sink: bool = True) -> OverhangFit:
    """The law of the module fitted on the wall of the channel of ``measured``, by least
    squares. ``in_plane``: the offset in the plane of the layers, or equal on every surface;
    ``sink``: with the reach of the melt below its layer, or the dross alone."""
    from scipy.optimize import least_squares

    from morphogen.lattices.asbuilt import AsBuilt

    target = np.asarray(measured.channel, dtype=float)
    # the slopes within each class, at equal angles
    half = 0.5 * (SLOPES[1] - SLOPES[0])
    ends = np.arcsin(np.clip([SLOPES - half, SLOPES + half], -1.0, 1.0))
    u = np.sin(ends[0] + (np.arange(20)[:, None] + 0.5) / 20 * (ends[1] - ends[0]))
    down = np.maximum(u, 0.0)
    side = np.sqrt(1.0 - u**2) if in_plane else np.ones(u.shape)

    def law(x):
        value = x[0] * side + x[1] * down ** x[2] + x[3] * u
        return (value + x[4] * down if sink else value).mean(axis=0)

    start = [60.0, 300.0, 8.0, 0.0] + ([200.0] if sink else [])
    low, high = [-500.0, 0.0, 1.0, -300.0, 0.0], [500.0, 2000.0, 60.0, 300.0, 2000.0]
    n = len(start)
    fit = least_squares(lambda x: law(x) - target, start, bounds=(low[:n], high[:n]),
                        x_scale=[60.0, 300.0, 8.0, 10.0, 200.0][:n])  # fmt: skip
    x = [float(v) for v in fit.x]
    surface = AsBuilt(layer=LAYER, coverage=(0.0, 0.0, 0.0), beads=0.0, offset=x[0] / 1e3,
                      in_plane=in_plane, dross=x[1] / 1e3, dross_exponent=x[2],
                      sink=x[4] / 1e3 if sink else 0.0)  # fmt: skip
    return OverhangFit(surface, float(x[3]), float(np.sqrt(np.mean(fit.fun**2))),
                       float(np.max(np.abs(fit.fun))))  # fmt: skip


def process() -> AsBuilt:
    """The surface of the process: the means over the four parts of the constants fitted on
    each (mm)."""
    fits = [calibrate(m).surface for m in MEASURED]
    keys = ("offset", "sink", "dross", "dross_exponent")
    return fits[0].replace(**{k: float(np.mean([getattr(f, k) for f in fits])) for k in keys})


def compare(measured=None, **options) -> list[dict]:
    """The face at 45° of each part (:data:`MEASURED` by default) given by the law fitted on
    its channel, with the offset of its own outer walls, beside the measured one (µm, at the
    height of the channel); ``options``: those of :func:`calibrate`."""
    out = []
    for k, m in enumerate(MEASURED if measured is None else measured):
        fit = calibrate(m, **options)
        u = math.sqrt(0.5)
        outer = fit.surface.replace(offset=float(np.mean(m.walls)) / 1e3)
        computed = 1e3 * float(outer.offset + outer.fused_at(u))
        face = float(m.face) - fit.height * u
        out.append({"part": k + 1, "offset": 1e3 * fit.surface.offset, "walls": 1e3 * outer.offset,
                    "sink": 1e3 * fit.surface.sink, "dross": 1e3 * fit.surface.dross,
                    "dross_exponent": fit.surface.dross_exponent, "height": fit.height,
                    "rms": fit.rms, "face": face, "face_computed": computed,
                    "face_error": computed - face})  # fmt: skip
    return out
