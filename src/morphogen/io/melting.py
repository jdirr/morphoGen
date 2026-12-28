"""Melting histories of printed layers, as simulations of the melt pool write them for ExaCA.

A cellular automaton of solidification needs little of a thermal simulation: where the metal
melts, when it goes above and below the liquidus, and how fast it cools there. ExaCA (Rolchigo
et al. 2022) reads these numbers from files, and the simulations of the pool that feed it, such
as AdditiveFOAM's, write one per layer:

* ``.csv``: a line of names, then ``x, y, z, tm, tl, cr`` per point and per melting (``ts`` for
  ``tl`` and ``r`` for ``cr`` in some files): the position in metres, the time of melting and
  the time when the point cools under the liquidus, in seconds, and the cooling rate at that
  time in K/s. A ``.csv.gz`` is read as it is;
* ``.catemp``: the same six numbers as little-endian double-precision reals, without names.

The points lie on a cubic grid, and a point that several tracks melt has a line for each.

:func:`read_melting_history` gives a :class:`MeltingHistory`. :meth:`MeltingHistory.tracks`
measures the pool of each track, its width, depth and length, its speed and its cooling rate,
and :meth:`morphogen.models.laser_grains.LaserGrains.grow` grows the grains behind it.
"""

from __future__ import annotations

import gzip
import itertools
import math
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from morphogen.domain import Domain
from morphogen.io.exaca import UNITS

#: The names of the six columns of a ``.csv``
COLUMNS = (("x",), ("y",), ("z",), ("tm",), ("tl", "ts"), ("cr", "r"))
#: The lines of a ``.csv`` read at once
CHUNK = 1_000_000


@dataclass(frozen=True)
class MeltingHistory:
    """Where and when the metal of a printed layer melts (:func:`read_melting_history`): one
    event per cell and per melting."""

    #: The cell of each event, along x, y and z, from 0: ``(n, 3)``
    cells: np.ndarray
    #: The time when it melts, s
    melting: np.ndarray
    #: The time when it cools under the liquidus, s
    liquidus: np.ndarray
    #: The rate at which it cools then, K/s
    cooling_rate: np.ndarray
    #: The edge of the cells
    spacing: float
    #: The centre of the cell (0, 0, 0)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    unit: str = "um"

    def __post_init__(self) -> None:
        n = len(self.melting)
        if n == 0:
            raise ValueError("melting history: no point melts")
        if self.cells.shape != (n, 3) or not len(self.liquidus) == len(self.cooling_rate) == n:
            raise ValueError("melting history: a cell (3), two times and a rate per event")
        if self.spacing <= 0 or self.cells.min() < 0:
            raise ValueError("melting history: cells from 0, of a positive edge")
        if np.any(self.liquidus < self.melting):
            raise ValueError("melting history: a point that solidifies before it melts")
        if not self.cooling_rate.min() > 0:
            raise ValueError("melting history: cooling rates above zero")

    @property
    def count(self) -> int:
        """The number of events."""
        return len(self.melting)

    @property
    def shape(self) -> tuple[int, int, int]:
        """The cells of the smallest box that holds the events."""
        return tuple(int(n) + 1 for n in self.cells.max(axis=0))

    @property
    def top(self) -> float:
        """The height of the centres of the highest cells, those of the surface."""
        return self.origin[2] + (self.shape[2] - 1) * self.spacing

    def _keep(self, kept, step: int = 1) -> MeltingHistory:
        cells = self.cells[kept] // step
        if len(cells) == 0:
            raise ValueError("melting history: no point melts in this part")
        low = cells.min(axis=0)
        origin = tuple(o + float(k) * step * self.spacing
                       for o, k in zip(self.origin, low, strict=True))  # fmt: skip
        return replace(self, cells=cells - low, melting=self.melting[kept],
                       liquidus=self.liquidus[kept], cooling_rate=self.cooling_rate[kept],
                       spacing=step * self.spacing, origin=origin)  # fmt: skip

    def crop(self, x=None, y=None) -> MeltingHistory:
        """The events between two positions, ``(low, high)``, along x and along y (none: all)."""
        kept = np.ones(self.count, dtype=bool)
        for k, bounds in enumerate((x, y)):
            if bounds is not None:
                kept &= _between(self.origin[k] + self.spacing * self.cells[:, k], bounds,
                                 1e-6 * self.spacing)  # fmt: skip
        return self._keep(kept)

    def coarsen(self, step: int) -> MeltingHistory:
        """The events of one cell in ``step`` along each axis, those of the surface included, as
        the history of cells ``step`` times as wide."""
        if step < 1 or step != int(step):
            raise ValueError("coarsen: a whole number of cells")
        # (the planes are counted down from the surface)
        up = -(self.shape[2] - 1) % int(step)
        cells = self.cells + np.array([0, 0, up])
        origin = (*self.origin[:2], self.origin[2] - up * self.spacing)
        shifted = replace(self, cells=cells, origin=origin)
        return shifted._keep(np.all(shifted.cells % int(step) == 0, axis=1), int(step))

    def melted(self, domain: Domain, *, raised: float = 0.0) -> np.ndarray:
        """The cells of a box that melt at least once, ``raised`` by a height (that of the layers
        printed before): the box of the grains of
        :meth:`~morphogen.models.laser_grains.LaserGrains.grow`, or a part of it."""
        shape = tuple(round(v / self.spacing) for v in domain.size)
        at = np.subtract(self.origin, domain.origin)
        at[2] += raised
        cells = self.cells + np.floor(at / self.spacing + 1e-6).astype(int)
        cells = cells[np.all((cells >= 0) & (cells < shape), axis=1)]
        out = np.zeros(shape, dtype=bool)
        out[tuple(cells.T)] = True
        return out

    def tracks(self, *, pause: float = 1e-4) -> dict:
        """The pool of each track, as the columns of a table: the time when it enters the box
        (s), its speed (mm/s), its direction (degrees from x), the width that it melts at the
        surface, its depth, its length (the time that the surface spends above the liquidus on
        its axis, times its speed) and the median of its cooling rates (K/s).

        Two tracks are told apart by a time without melting at the surface longer than
        ``pause`` (s). The direction is the one along which the times of melting at the surface
        grow at a constant pace, whatever the shape of the front. A track cut lengthwise by the
        side of the box is too narrow."""
        top = self.cells[:, 2] == self.cells[:, 2].max()
        x, y = (self.spacing * self.cells[top, k] for k in (0, 1))
        melting, life = self.melting[top], (self.liquidus - self.melting)[top]
        times = np.sort(melting)
        gaps = np.flatnonzero(np.diff(times) > pause)
        cuts = 0.5 * (times[gaps] + times[gaps + 1])
        of, every = np.searchsorted(cuts, melting), np.searchsorted(cuts, self.melting)
        names = ("start", "speed", "angle", "width", "depth", "length", "cooling_rate")
        rows = []
        for n in range(len(cuts) + 1):
            here, all_of_it = of == n, every == n
            if here.sum() < 100:
                continue  # a few points at a corner of the box
            angle, slowness = _heading(x[here], y[here], melting[here])
            c, s = math.cos(angle), math.sin(angle)
            across = c * y[here] - s * x[here]
            width = np.ptp(across) + self.spacing
            axis = np.abs(across - 0.5 * (across.min() + across.max())) <= 0.05 * width
            deep = np.ptp(self.cells[all_of_it, 2]) + 0.5
            rows.append((melting[here].min(), 1e3 / (slowness * UNITS[self.unit]),
                         math.degrees(angle), width, deep * self.spacing,
                         np.median(life[here][axis]) / slowness,
                         np.median(self.cooling_rate[all_of_it])))  # fmt: skip
        return dict(zip(names, np.array(rows, dtype=float).reshape(-1, len(names)).T,
                        strict=True))  # fmt: skip


def _heading(x, y, time, *, most: int = 4000) -> tuple[float, float]:
    """The direction (radians, in ]-pi, pi]) and the slowness of a front of any shape that moves at
    a constant velocity, from the times when it passes at some points: along that direction the
    times grow at a constant pace, so that the residual of ``time = pace * along + g(across)``,
    ``g`` a polynomial, is the least."""
    x, y = x - x.mean(), y - y.mean()
    some = slice(None, None, max(1, len(x) // most))
    x, y, time = x[some], y[some], time[some] - time.min()

    def fit(angle):
        along = math.cos(angle) * x + math.sin(angle) * y
        across = math.cos(angle) * y - math.sin(angle) * x
        reach = max(np.abs(across).max(), 1e-300)
        basis = np.column_stack([along, np.vander(across / reach, 7)])
        found = np.linalg.lstsq(basis, time, rcond=None)[0]
        return float(np.sum((basis @ found - time) ** 2)), float(found[0]), across

    angle = 0.0
    for middle in (False, True):  # then without the edges, where the front turns back
        if middle:
            across = fit(angle)[2]
            inner = np.abs(across - 0.5 * (across.min() + across.max())) < 0.35 * np.ptp(across)
            x, y, time = x[inner], y[inner], time[inner]
        else:
            angle = min(np.radians(np.arange(0.0, 180.0, 3.0)), key=lambda v: fit(v)[0])
        near = (angle - math.radians(3.0), angle + math.radians(3.0))
        angle = minimize_scalar(lambda v: fit(v)[0], bounds=near, method="bounded").x
    pace = fit(angle)[1]
    if pace < 0:
        angle += math.pi
    return math.remainder(angle, 2.0 * math.pi), abs(pace)


def _between(values, bounds, slack: float) -> np.ndarray:
    low, high = map(float, bounds)
    if low > high:
        raise ValueError(f"bounds: (low, high), got {bounds}")
    return (values >= low - slack) & (values <= high + slack)


def _lines(file, name):
    """The six numbers of the points of a ``.csv``, :data:`CHUNK` lines at a time."""
    head = file.readline()
    found = [v.strip().lower() for v in head.decode("latin-1").split(",")]
    order = [next((found.index(n) for n in names if n in found), None) for names in COLUMNS]
    if None in order:
        wanted = ", ".join("/".join(names) for names in COLUMNS)
        raise ValueError(f"{name}: the columns {wanted} expected, got {', '.join(found)[:80]}")
    while True:
        lines = list(itertools.islice(file, CHUNK))
        if not lines:
            return
        with warnings.catch_warnings():  # (blank lines at the end)
            warnings.simplefilter("ignore", UserWarning)
            try:
                yield np.loadtxt(lines, delimiter=",", usecols=order, ndmin=2)
            except ValueError as exc:
                raise ValueError(f"{name}: not a melting history ({exc})") from exc


def _step(points) -> float:
    """The edge of the grid of some points: the smallest step between their coordinates."""
    steps = [np.diff(np.unique(np.round(points[:, k], 10))) for k in range(3)]
    steps = np.concatenate(steps)
    if len(steps) == 0:
        raise ValueError("spacing: to be given, where a single point melts")
    near = steps[steps < 1.5 * steps.min()]  # (the coordinates are rounded in the file)
    return float(near.mean())


def read_melting_history(source, *, x=None, y=None, spacing: float | None = None,
                         unit: str = "um") -> MeltingHistory:  # fmt: skip
    """The melting history of a layer from a file of ExaCA (``.csv``, ``.csv.gz`` or
    ``.catemp``), its lengths brought from metres to ``unit``.

    ``source`` is a path, or a ``.csv`` open in binary mode, such as a member of an archive
    (``tarfile.open(...).extractfile(...)``), which then needs no room on the disk. ``x`` and
    ``y`` keep the events between two positions, ``(low, high)`` in ``unit``: the file is read a
    million lines at a time, and only these are held in memory (32 bytes each). ``spacing`` is
    the edge of the grid, by default the smallest step between the points."""
    if unit not in UNITS:
        raise ValueError(f"unit: one of {tuple(UNITS)}, got {unit!r}")
    scale, stream = UNITS[unit], None
    if hasattr(source, "read"):
        name = "melting history"
        blocks = _lines(source, name)
    else:
        path = Path(source)
        name = str(path)
        if path.suffix.lower() == ".catemp":
            values = np.fromfile(path, dtype="<f8")
            if len(values) % 6:
                raise ValueError(f"{name}: six real numbers per point expected")
            blocks = iter([values.reshape(-1, 6)] if len(values) else [])
        elif path.name.lower().endswith((".csv", ".csv.gz")):
            zipped = path.suffix.lower() == ".gz"
            stream = gzip.open(path, "rb") if zipped else open(path, "rb")
            blocks = _lines(stream, name)
        else:
            raise ValueError(f"{name}: a .csv, .csv.gz or .catemp file expected")
    kept, corner = [], None
    try:
        for block in blocks:
            if not np.isfinite(block).all():
                raise ValueError(f"{name}: a number that is not finite")
            block[:, :3] *= scale
            if corner is None and len(block):
                edge = _step(block) if spacing is None else float(spacing)
                corner = block[0, :3].copy()
            for k, bounds in enumerate((x, y)):
                if bounds is not None:
                    block = block[_between(block[:, k], bounds, 1e-2 * edge)]
            if len(block) == 0:
                continue
            at = (block[:, :3] - corner) / edge
            cells = np.rint(at)
            if np.abs(at - cells).max() > 0.2:
                raise ValueError(f"{name}: points that are not on a cubic grid of {edge:g} {unit}")
            kept.append((cells.astype(np.int32), block[:, 3].copy(), block[:, 4].copy(),
                         np.abs(block[:, 5]).astype(np.float32)))  # fmt: skip
    finally:
        if stream is not None:
            stream.close()
    if not kept:
        raise ValueError(f"{name}: no point melts" + (" between these bounds" if x or y else ""))
    cells, melting, liquidus, rate = (np.concatenate(v) for v in zip(*kept, strict=True))
    low = cells.min(axis=0)
    cells -= low
    origin = tuple(float(c + k * edge) for c, k in zip(corner, low, strict=True))
    return MeltingHistory(cells, melting, liquidus, rate, edge, origin, unit)


__all__ = ["CHUNK", "COLUMNS", "MeltingHistory", "read_melting_history"]
