"""The images of the benchmark ``descriptors``: twelve random structures of the same volume
fraction and the same specific surface, in volumes and in sections.

Every image is half solid (within one part in ten thousand) and has the specific surface
:data:`SURFACE` of its case (within :data:`TOLERANCE`). These two numbers say nothing of its
structure: what a descriptor finds, it finds elsewhere. Eight of the twelve structures come by
pairs, a structure and its negative (:data:`STRUCTURES`): at equal fractions the two phases of
a medium have the same covariance, so that no descriptor built on the two-point statistics
alone tells the two of a pair apart.

The structures are isotropic, periodic, and known from the literature. Each image draws a
*parameter* between 0 and 1 that varies its structure within its kind (:data:`PARAMETERS`): the
spread of the sizes, the slenderness, the regularity.

The images are drawn on demand, not stored: :func:`image` makes each from its seed, the same on
every machine. Points and radii are whole numbers of 1/1024 of a voxel, the random numbers come
from the raw stream of PCG64, which NumPy keeps from version to version, and a voxel is decided
by a comparison that is exact or far above the rounding
(:mod:`morphogen.kernels.benchmark_images`). The file ``descriptors.csv`` of this package holds
for each image the draw to keep (the first of its seed that has the right surface), the sum that
checks its voxels, its parameter and its conductivity.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np
from scipy.special import ndtri

from morphogen.analysis.surface import interface_density, transitions
from morphogen.image import VoxelImage
from morphogen.kernels.benchmark_images import (
    add_points,
    balls_distance,
    first_ball,
    move_spheres,
    nearest_point,
    segments_distance,
)

#: The cases: periodic volumes, the same volumes with noise, plane sections
CASES = ("volumes", "noisy", "sections")

#: The voxels along an edge of the images (a section is cut from a periodic cube of this edge)
EDGE = {"volumes": 64, "noisy": 64, "sections": 128}

#: The specific surface of the images (area per unit volume, 1/voxel), before the noise
SURFACE = {"volumes": 0.1, "noisy": 0.1, "sections": 0.125}

#: The relative tolerance on the surface (the few spheres of a packing in a volume cannot have
#: any surface: nine equal ones have 1.6 % less, ten 1.8 % more), and the tolerance on the
#: volume fraction
TOLERANCE = 0.02
FRACTION_TOLERANCE = 1e-4

#: The share of the voxels of each phase that the noise turns into the other
NOISE = 0.01

#: The images of each structure in a case, and the folds of the scores
COUNT = 50
FOLDS = 5

#: The structures. The solid of a ``_negative`` is the pores of the structure before it; the
#: last four are their own negatives, in law
STRUCTURES = {
    "spheres": "spheres of random centres, which overlap (the Boolean model)",
    "spheres_negative": "the pores between such spheres",
    "packing": "hard spheres, which do not overlap, as in a fluid",
    "packing_negative": "the pores between such hard spheres",
    "rods": "rods with round ends, of random centres and directions, which overlap",
    "rods_negative": "the pores between such rods",
    "sheets": "sheets around the zeros of a Gaussian field",
    "sheets_negative": "the pores between such sheets",
    "gaussian": "a Gaussian field cut at its median",
    "waves": "the same with waves of nearly one length, as in spinodal decomposition",
    "cells": "the cells of a Voronoi mosaic, solid or not at random",
    "leaves": "balls fallen one over the other (dead leaves), solid or not at random",
}

#: What the parameter varies in a structure and in its negative, from 0 to 1
PARAMETERS = {
    "spheres": "the radii: from equal to spread evenly within 80 % of their mean",
    "packing": "the radii: from equal to spread evenly within 50 % of their mean",
    "rods": "the length: from 1.5 to 5.5 diameters",
    "sheets": "the spectrum of the field, k^m times a Gaussian: m from 0 to 4",
    "gaussian": "the spectrum of the field, k^m times a Gaussian: m from 0 to 4",
    "waves": "the spread of the wave numbers: from 2 to 27 % of their mean",
    "cells": "the least distance of the points: from 0 to 80 % of their spacing",
    "leaves": "the radii: from equal to spread evenly within 80 % of their mean",
}

_SUB = 1024  # units of length in a voxel
_JITTER = 0.06  # the relative spread of the sizes from draw to draw
_DIGITAL = 0.98  # the surface of the voxels over that of the shapes
_COLOURS = 20_000  # the colours tried for a mosaic


class _Stream:
    """Random numbers from the raw stream of PCG64: every law below is written here, so that
    the numbers do not change with the version of NumPy."""

    def __init__(self, *key: int):
        self._bits = np.random.PCG64(np.random.SeedSequence(list(key)))

    def raw(self, n: int) -> np.ndarray:
        return np.asarray(self._bits.random_raw(int(n)), dtype=np.uint64)

    def integers(self, bound: int, shape) -> np.ndarray:
        """Whole numbers from 0 to ``bound - 1`` (``bound`` below 2^32)."""
        high = self.raw(int(np.prod(shape))) >> np.uint64(32)
        return ((high * np.uint64(bound)) >> np.uint64(32)).astype(np.int64).reshape(shape)

    def uniform(self, shape) -> np.ndarray:
        """Numbers between 0 and 1, both excluded."""
        high = self.raw(int(np.prod(shape))) >> np.uint64(11)
        return ((high.astype(np.float64) + 0.5) * 2.0**-53).reshape(shape)

    def normal(self, shape) -> np.ndarray:
        return ndtri(self.uniform(shape))

    def poisson(self, mean: float) -> int:
        """By the sum of exponential gaps."""
        total, k = 0.0, -1
        while total <= mean:
            total -= math.log(float(self.uniform(1)[0]))
            k += 1
        return k


@dataclass(frozen=True)
class _Box:
    """The periodic box of a draw: ``n`` voxels along x, y and z, of which the image keeps
    ``nz`` along z, and ``length``, the inverse of the specific surface of the shapes."""

    n: int
    nz: int
    length: float

    @property
    def units(self) -> int:
        return self.n * _SUB

    @property
    def volume(self) -> float:
        return float(self.n) ** 3


# -- the structures: a field, whose lowest half is the solid, or the numbers of the cells -------


def _radii(s: _Stream, mean: float, spread: float, count: int) -> np.ndarray:
    """Radii spread evenly over ``mean (1 -+ spread)``, in units."""
    return np.round(mean * _SUB * (1.0 + spread * (2.0 * s.uniform(count) - 1.0))).astype(np.int64)


def _mean_radius(spread: float) -> float:
    """The mean of such radii over the radius of equal spheres of the same surface per unit
    volume of the spheres."""
    return (1.0 + spread**2 / 3.0) / (1.0 + spread**2)


def _mean_volume(radius: float, spread: float) -> float:
    """The mean volume of spheres of such radii."""
    return 4.0 / 3.0 * math.pi * radius**3 * (1.0 + spread**2)


def _spheres(s: _Stream, q: float, box: _Box) -> np.ndarray:
    # half of the box is covered when the volumes of the spheres add up to ln 2
    spread = 0.8 * q
    r = 1.5 * math.log(2.0) * box.length * _mean_radius(spread)
    count = s.poisson(math.log(2.0) * box.volume / _mean_volume(r, spread))
    centres = s.integers(box.units, (count, 3))
    return balls_distance(box.n, box.nz, centres, _radii(s, r, spread, count), box.units, _SUB)


def _packing(s: _Stream, q: float, box: _Box) -> np.ndarray | None:
    spread = 0.5 * q
    r = 1.5 * box.length * _mean_radius(spread)
    count = max(1, round(0.5 * box.volume / _mean_volume(r, spread)))
    sizes = 1.0 + spread * (2.0 * s.uniform(count) - 1.0)
    scale = (0.5 * box.volume / (4.0 / 3.0 * math.pi * float((sizes**3).sum()))) ** (1.0 / 3.0)
    radii = np.round(1.004 * scale * sizes * _SUB).astype(np.int64)  # a little more than half
    centres = s.integers(box.units, (count, 3))
    step = int(0.15 * r * _SUB)
    for _ in range(200):  # until no sphere overlaps another
        if move_spheres(centres, radii, box.units, step, s.raw(200 * count)) == 0:
            break
    else:
        return None
    move_spheres(centres, radii, box.units, step, s.raw(400 * count))
    return balls_distance(box.n, box.nz, centres, radii, box.units, _SUB)


def _rods(s: _Stream, q: float, box: _Box) -> np.ndarray:
    ratio = 0.5 + 4.0 * q  # the length between the round ends, in diameters
    r = 3.0 * math.log(2.0) * (ratio + 1.0) / (3.0 * ratio + 2.0) * box.length
    count = s.poisson(math.log(2.0) * box.volume / (2.0 * math.pi * r**3 * (ratio + 2.0 / 3.0)))
    centres = s.uniform((count, 3)) * box.n
    directions = s.normal((count, 3))
    directions /= np.sqrt((directions**2).sum(axis=1))[:, None]
    return segments_distance(box.n, box.nz, centres, directions, r * ratio, float(box.n))


def _field(s: _Stream, box: _Box, spectrum) -> np.ndarray:
    """A periodic Gaussian field of a given spectrum (a function of the wave number, radians
    per voxel); in a section, the spectrum summed along z."""
    n = box.n
    k = 2.0 * np.pi * np.fft.fftfreq(n)
    if box.nz == 1:
        rows = [spectrum(np.sqrt(kx**2 + k[:, None] ** 2 + k[None, :] ** 2)).sum(1) for kx in k]
        waves = np.fft.fft2(s.normal((n, n))) * np.sqrt(np.stack(rows))
        waves[0, 0] = 0.0
        return np.fft.ifft2(waves).real[:, :, None]
    half = 2.0 * np.pi * np.fft.rfftfreq(n)
    number = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + half[None, None, :] ** 2)
    waves = np.fft.rfftn(s.normal((n, n, n))) * np.sqrt(spectrum(number))
    waves[0, 0, 0] = 0.0
    return np.fft.irfftn(waves, s=(n, n, n), axes=(0, 1, 2))


def _smooth(s: _Stream, q: float, box: _Box, length: float) -> np.ndarray:
    """A field of spectrum ``k^(4q) exp(-(k a)^2 / 4)``, of mean square wave number
    ``6 / length^2`` whatever ``q``."""
    a = length * math.sqrt((8.0 * q + 6.0) / 6.0)
    return _field(s, box, lambda k: k ** (4.0 * q) * np.exp(-((k * a) ** 2) / 4.0))


def _sheets(s: _Stream, q: float, box: _Box) -> np.ndarray:
    return np.abs(_smooth(s, q, box, 1.43 * box.length))


def _gaussian(s: _Stream, q: float, box: _Box) -> np.ndarray:
    return _smooth(s, q, box, 0.9 * box.length)


def _waves(s: _Stream, q: float, box: _Box) -> np.ndarray:
    spread = 0.02 + 0.25 * q
    square = (1.0 + 6.0 * spread**2 + 3.0 * spread**4) / (1.0 + spread**2)  # <k^2> / mean^2
    mean = math.pi * math.sqrt(3.0 / square) / 2.0 / box.length
    return _field(s, box, lambda k: np.exp(-0.5 * ((k - mean) / (spread * mean)) ** 2))


def _cells(s: _Stream, q: float, box: _Box) -> np.ndarray | None:
    spacing = 1.44 * box.length
    points = np.zeros((max(2, s.poisson(box.volume / spacing**3)), 3), dtype=np.int64)
    apart = int(0.8 * q * spacing * _SUB)
    placed = 0
    for _ in range(200):  # one point after the other, each away from those before
        placed = add_points(points, placed, apart, box.units, s.raw(6 * len(points)))
        if placed == len(points):
            return nearest_point(box.n, box.nz, points, box.units, _SUB)
    return None


def _leaves(s: _Stream, q: float, box: _Box) -> np.ndarray:
    # seen from below, the first ball to fall on a point stays in sight
    spread = 0.8 * q
    r = 1.41 * box.length * _mean_radius(spread)
    count = max(16, int(4.0 * box.volume / _mean_volume(r, spread)))
    seen = np.full((box.n, box.n, box.nz), -1, dtype=np.int64)
    fallen = 0
    while seen.min() < 0:
        centres = s.integers(box.units, (count, 3))
        ball = first_ball(box.n, box.nz, centres, _radii(s, r, spread, count), box.units, _SUB)
        seen = np.where((seen < 0) & (ball >= 0), ball + fallen, seen)
        fallen += count
    return seen


_FIELDS = {
    "spheres": _spheres,
    "packing": _packing,
    "rods": _rods,
    "sheets": _sheets,
    "gaussian": _gaussian,
    "waves": _waves,
}
_MOSAICS = {"cells": _cells, "leaves": _leaves}


def _coloured(s: _Stream, cells: np.ndarray, slack: int) -> np.ndarray | None:
    """The cells solid or not at random, drawn again until they make half of the image."""
    weights = np.bincount(cells.ravel())
    seen = np.flatnonzero(weights)
    weights = weights[seen]
    if 2 * int(weights.max()) > cells.size + 2 * slack:
        return None
    number = np.empty(int(seen[-1]) + 1, dtype=np.int64)
    number[seen] = np.arange(len(seen))
    for _ in range(_COLOURS):
        solid = (s.raw(len(seen)) >> np.uint64(63)).astype(bool)
        if abs(int(weights[solid].sum()) - cells.size // 2) <= slack:
            return solid[number[cells]]
    return None


def _known(case: str, structure: str | None = None) -> None:
    if case not in CASES:
        raise ValueError(f"case: one of {list(CASES)}, got {case!r}")
    if structure is not None and structure not in STRUCTURES:
        raise ValueError(f"structure: one of {list(STRUCTURES)}, got {structure!r}")


def draw(case: str, structure: str, index: int, attempt: int = 0, *,
         parameter: float | None = None) -> tuple[np.ndarray | None, float]:  # fmt: skip
    """The draw number ``attempt`` of the image ``index`` of a structure, whatever its surface:
    its voxels (``True`` in the solid; ``None`` for a draw without a result, such as spheres
    that still overlap at the end) and its parameter (drawn, or ``parameter``)."""
    _known(case, structure)
    planar = case == "sections"
    s = _Stream(1, int(planar), list(STRUCTURES).index(structure), int(index), int(attempt))
    n = EDGE[case]
    size = n * n * (1 if planar else n)
    slack = int(FRACTION_TOLERANCE * size)
    solid = size // 2 + int(s.integers(2 * slack + 1, 1)[0]) - slack
    drawn, jitter = (float(u) for u in s.uniform(2))
    q = drawn if parameter is None else float(parameter)
    length = _DIGITAL / SURFACE[case] * (1.0 + _JITTER * (2.0 * jitter - 1.0))
    box = _Box(n, 1 if planar else n, length)
    base = structure.removesuffix("_negative")
    if base in _MOSAICS:
        cells = _MOSAICS[base](s, q, box)
        return (None if cells is None else _coloured(s, cells, slack)), q
    field = _FIELDS[base](s, q, box)
    if field is None:
        return None, q
    if structure == base:
        return field < np.partition(field, solid, axis=None)[solid], q
    return field > np.partition(field, size - solid - 1, axis=None)[size - solid - 1], q


def surface(voxels: np.ndarray) -> float:
    """The specific surface of a periodic image of 0 and 1 (1/voxel), by Crofton's formula
    along the 13 directions of the neighbours of a voxel; of a section, along the 4 of its
    plane (``S_V = 4 L_A / pi``, isotropic media)."""
    if voxels.shape[2] > 1:
        return interface_density(voxels, (1.0, 1.0, 1.0), periodic=True)
    plane = ((1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0))
    crossings = sum(transitions(voxels, d, True)[0] / math.hypot(*d) for d in plane)
    return 2.0 * crossings / (len(plane) * voxels.size)


def search(case: str, structure: str, index: int, *, attempts: int = 100_000) -> dict:
    """The first draw of an image whose surface is that of its case (:data:`SURFACE`):
    ``{"attempt", "parameter", "surface", "voxels"}``. The images of the benchmark are those
    of the indices below :data:`COUNT`, whose draws are known (:func:`image`); any other index
    gives a new image of the same law."""
    for attempt in range(attempts):
        voxels, q = draw(case, structure, index, attempt)
        if voxels is None:
            continue
        s = surface(voxels)
        if abs(s / SURFACE[case] - 1.0) <= TOLERANCE:
            return {"attempt": attempt, "parameter": q, "surface": s, "voxels": voxels}
    raise RuntimeError(f"{case}, {structure}, image {index}: no draw of the right surface")


def checksum(voxels: np.ndarray) -> str:
    """The sum that identifies an image: the first 12 digits of the SHA-256 of its voxels,
    eight in a byte."""
    return hashlib.sha256(np.packbits(voxels.astype(bool), axis=None).tobytes()).hexdigest()[:12]


def with_noise(voxels: np.ndarray, *key: int) -> np.ndarray:
    """The image with the share :data:`NOISE` of the voxels of each phase, drawn at random,
    turned into the other: its volume fraction hardly changes."""
    flat = voxels.astype(bool).ravel()  # a copy
    order = np.argsort(_Stream(2, *key).raw(flat.size), kind="stable")
    solid = flat[order]
    count = round(NOISE * flat.size / 2)
    flat[order[solid][:count]] = False
    flat[order[~solid][:count]] = True
    return flat.reshape(voxels.shape)


# -- the table of the images --------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """An image of the benchmark: its case and number, its structure and its index among the
    images of this structure, the draw it is (:func:`draw`), its sum (:func:`checksum`), its
    parameter, and the effective conductivity of the volume (``nan`` for a section)."""

    case: str
    number: int
    structure: str
    index: int
    attempt: int
    sum: str
    parameter: float
    conductivity: float

    @property
    def fold(self) -> int:
        """The fold of the scores that reads this image with the others."""
        return self.index % FOLDS


@cache
def _table() -> dict[str, tuple[Entry, ...]]:
    text = resources.files("morphogen.benchmarks").joinpath("descriptors.csv").read_text()
    rows = csv.DictReader(line for line in text.splitlines() if not line.startswith("#"))
    found: dict[str, list[Entry]] = {"volumes": [], "sections": []}
    for row in rows:
        entries = found[row["case"]]
        entries.append(
            Entry(
                case=row["case"],
                number=len(entries),
                structure=row["structure"],
                index=int(row["index"]),
                attempt=int(row["attempt"]),
                sum=row["sum"],
                parameter=float(row["parameter"]),
                conductivity=float(row["conductivity"] or "nan"),
            )
        )
    return {case: tuple(entries) for case, entries in found.items()}


def entries(case: str) -> tuple[Entry, ...]:
    """The images of a case in their order, the twelve structures in turn: the first ``12 k``
    images hold ``k`` of each. The images of ``noisy`` are those of ``volumes``."""
    _known(case)
    return _table()["volumes" if case == "noisy" else case]


def image(case: str, number: int) -> VoxelImage:
    """The image ``number`` of a case: 1 in the solid and 0 in the pores, voxels of unit size,
    periodic (a section has one voxel along z). It is drawn anew, the same on every machine,
    and its sum is checked."""
    entry = entries(case)[number]
    voxels, _ = draw(entry.case, entry.structure, entry.index, entry.attempt)
    if voxels is None or checksum(voxels) != entry.sum:
        raise RuntimeError(
            f"{case}, image {number}: the voxels drawn are not those of the benchmark "
            "(the random numbers or the arithmetic of this machine differ)"
        )
    if case == "noisy":
        voxels = with_noise(voxels, list(STRUCTURES).index(entry.structure), entry.index)
    return VoxelImage(voxels.astype(np.uint8), periodic=True)


def images(case: str) -> Iterator[VoxelImage]:
    """The images of a case in their order (:func:`image`), one after the other."""
    return (image(case, k) for k in range(len(entries(case))))
