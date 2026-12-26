"""Texture files of popLA (the preferred orientation package of Los Alamos; Kallend, Kocks,
Rollett & Wenk 1991), which the texture and self-consistent codes that followed it still write.

* **Pole figures** (``.epf``, ``.ful``, ``.wpf``...), the "general intensity file format":
  :func:`read_pole_figures`. One block after another, each a title, a line of parameters (the
  plane, the step and the largest angle from the centre, the step and the range of the azimuth,
  two marks telling whether the first values stand at 0 or at half a step, the names of the axes
  at the right, at the top and at the centre, the integer that stands for a random texture) and
  the intensities, integers of four digits, ring after ring from the centre; the azimuth turns
  from the axis at the right to the one at the top.
* **Discrete grains** (``.wts``, ``.tex``): :func:`read_grains`. Three lines of comments, one with
  the convention of the angles and the number of grains, then a line for each: three Euler
  angles in degrees and a weight.

Both read into the conventions of :mod:`morphogen.texture`.

Kallend, J. S., Kocks, U. F., Rollett, A. D., Wenk, H.-R. (1991). Operational texture analysis.
*Mater. Sci. Eng. A* 132, 1-11.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MeasuredPoleFigure:
    """A pole figure on rings about the third axis of the sample: ``density[i, j]`` at the angle
    ``polar[i]`` from it and the azimuth ``azimuth[j]`` (degrees) from the first axis of the
    sample towards the second, in multiples of a random texture."""

    title: str
    indices: tuple[int, int, int]
    polar: np.ndarray
    azimuth: np.ndarray
    density: np.ndarray

    def directions(self) -> np.ndarray:
        """The directions of the values in the axes of the sample, ``(rings, azimuths, 3)``."""
        t, a = np.radians(self.polar)[:, None], np.radians(self.azimuth)[None, :]
        one = np.ones_like(t * a)
        return np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t) * one], axis=-1)

    def areas(self) -> np.ndarray:
        """The share of the hemisphere that each value stands for, ``(rings, azimuths)``."""
        last = min(1.5 * self.polar[-1] - 0.5 * self.polar[-2], 90.0)
        edges = np.r_[0.0, 0.5 * (self.polar[1:] + self.polar[:-1]), last]
        bands = -np.diff(np.cos(np.radians(edges)))
        out = np.repeat(bands[:, None], len(self.azimuth), axis=1)
        return out / out.sum()


def _text(source) -> str:
    """The text of a path, or of the bytes of a file."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    return raw.decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")


def read_pole_figures(source) -> list[MeasuredPoleFigure]:
    """The pole figures of a popLA file (a path, or the bytes of a file), in the axes of the
    sample that their line of parameters names (1, 2 and 3 at the right, at the top and at the
    centre; other orders are refused)."""
    lines = _text(source).split("\n")
    out = []
    at = 0
    while at < len(lines):
        if not lines[at].strip():
            at += 1
            continue
        title, line = lines[at].strip(), lines[at + 1].ljust(50)
        # (a5, 4f5.1, 5i2, 2i5): the plane, four angles, five marks, two integers
        plane = line[:5].strip().strip("()")
        if not (plane.isdigit() and len(plane) == 3):
            raise ValueError(f"read_pole_figures: a plane of three digits expected, got {plane!r}")
        step, last, turn, around = (float(line[5 + 5 * k : 10 + 5 * k]) for k in range(4))
        ring, first, *axes = (int(line[25 + 2 * k : 27 + 2 * k]) for k in range(5))
        scale = float(line[35:40])
        if axes != [1, 2, 3]:
            raise ValueError(f"read_pole_figures: axes 1 2 3 expected, got {axes}")
        rings, each = round(90.0 / step) + (1 if ring else 0), round(around / turn)
        rows = (each + 17) // 18
        block = lines[at + 2 : at + 2 + rings * rows]
        values = []
        for i in range(rings):
            digits = "".join(row[1:73].ljust(72) for row in block[i * rows : (i + 1) * rows])
            values.append([int(digits[4 * j : 4 * j + 4] or 0) for j in range(each)])
        polar = step * (np.arange(rings) + (0.0 if ring else 0.5))
        kept = polar <= last + 1e-9
        out.append(MeasuredPoleFigure(
            title, tuple(int(c) for c in plane), polar[kept],
            turn * (np.arange(each) + (0.0 if first else 0.5)),
            np.array(values, dtype=float)[kept] / scale))  # fmt: skip
        at += 2 + rings * rows
    if not out:
        raise ValueError("read_pole_figures: no pole figure")
    return out


def read_grains(source) -> tuple[np.ndarray, np.ndarray]:
    """The Bunge Euler angles (degrees), ``(n, 3)``, and the shares of volume, ``(n,)`` of sum
    one, of a popLA file of discrete grains (a path, or the bytes of a file) whose angles are
    those of Bunge (``B`` on its fourth line; the other conventions are refused)."""
    lines = _text(source).split("\n")
    head = lines[3].split() if len(lines) > 3 else []
    if not head or not head[0].upper().startswith("B"):
        raise ValueError("read_grains: Bunge angles expected (B on the fourth line)")
    table = np.array([row.split()[:4] for row in lines[4:] if row.strip()], dtype=float)
    if len(head) > 1 and head[1].isdigit() and int(head[1]) != len(table):
        raise ValueError(f"read_grains: {head[1]} grains announced, {len(table)} read")
    return table[:, :3], table[:, 3] / table[:, 3].sum()


__all__ = ["MeasuredPoleFigure", "read_grains", "read_pole_figures"]
