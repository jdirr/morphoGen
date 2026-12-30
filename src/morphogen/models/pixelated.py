"""Pixelated cells: periodic architectures of square pixels, a quadrant and its mirror images.

A quadrant of ``n x n`` pixels, solid or void, reflected across its sides, makes a cell of
``2 n x 2 n`` pixels that tiles the plane: the design spaces of architectures for the
isolation of impacts (Zhai et al. 2026), or of the search of cells by their bits. The
quadrant is written row by row from the top (``"1000/1111/0001/0001"``), as it is seen in
the upper right quarter of the cell. All the valid quadrants of 2 to 5 pixels a side — in one
piece, touching their four sides, without pixels that meet at a corner alone — are listed
by :func:`morphogen.design.pixel_quadrants`; their moduli, all at once, by
:func:`morphogen.homogenization.pixels.pixel_moduli`.

The solid is the union of the *maximal rectangles* of the pixels of the cell (those that no
row or column extends), across the sides of the cell too: they overlap wherever two pixels
are joined, so that the union has no seam between its pixels, and its boundary is exact.

* X. Zhai, J. Khan, E. Bondi-Kelly, A. Rodríguez, E. M. Arruda, *Int. J. Mech. Sci.*
  (2026) 112383, doi:10.1016/j.ijmecsci.2026.112383.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen.design.pixels import is_valid_quadrant, mirrored_cell, parse_quadrant
from morphogen.domain import Domain
from morphogen.models import shapes as S
from morphogen.models.auxetics import Cell, _Cellular
from morphogen.models.base import Model, param, register
from morphogen.seeding import SeedLike, make_rng


def maximal_rectangles(solid) -> list[tuple[int, int, int, int]]:
    """The maximal rectangles of solid pixels of a periodic image: ``(i, j, width, height)``,
    the first pixel and the numbers of pixels along the two axes (at most the period; the
    rectangle may pass the end of the image and go on from its beginning)."""
    image = np.asarray(solid, dtype=bool)
    n, m = image.shape
    found = []
    for j in range(m):
        rows = np.ones(n, dtype=bool)
        for height in range(1, m + 1):
            rows = rows & image[:, (j + height - 1) % m]
            if not rows.any():
                break
            if height == m and j:
                break  # through the period: once, from the first row
            below, above = image[:, (j - 1) % m], image[:, (j + height) % m]
            for i, width in _runs(rows):
                run = np.arange(i, i + width) % n
                if height == m or not (below[run].all() or above[run].all()):
                    found.append((i, j, width, height))
    return found


def _runs(line) -> list[tuple[int, int]]:
    """The runs of a periodic line of booleans: their starts and lengths."""
    if line.all():
        return [(0, len(line))]
    starts = np.flatnonzero(line & ~np.roll(line, 1))
    return [(int(s), int(np.argmin(np.roll(line, -s)))) for s in starts]


@register
@dataclass(frozen=True)
class PixelatedCell(_Cellular, Model):
    """A periodic architecture of square pixels, prisms along ``axis``: a ``quadrant`` of ``n x
    n`` pixels, solid (1) or void (0), written row by row from the top, and its mirror images
    across its sides, a cell of ``2 n x 2 n`` pixels of edge ``pixel``. The quadrant must
    make a cell in one piece: connected through the edges of its pixels, touching its four
    sides, without pixels that meet at a corner alone."""

    name = "pixelated_cell"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "cells"

    quadrant: str = param(
        "1000/1111/0001/0001",
        doc="The upper right quarter of the cell: n rows of n pixels, 0 or 1, from the top, "
        "separated by '/'",
        kind="str",
    )
    pixel: float = param(1.0, doc="Edge of the pixels", unit="length")
    axis: int = param(2, doc="Axis of the prisms: 0, 1 or 2", kind="int")

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not self.pixel > 0:
            raise ValueError("pixel: positive")
        if not is_valid_quadrant(self.pixels):
            raise ValueError(
                "quadrant: its solid must be in one piece through the edges of its pixels, "
                "touch the four sides, and have no pixels that meet at a corner alone "
                f"({self.quadrant})"
            )

    @property
    def pixels(self) -> np.ndarray:
        """The pixels ``[i, j]`` of the quadrant along the two axes of the plane."""
        return parse_quadrant(self.quadrant)

    def _cell(self) -> Cell:
        solid = mirrored_cell(self.pixels)
        n, h = len(solid), self.pixel
        period = np.full(2, n * h)
        shapes = []
        for i, j, width, height in maximal_rectangles(solid):
            # through the whole period: beyond it, to overlap its images
            x, y = i * h, j * h
            w, v = (h * (k if k < n else n + 1) for k in (width, height))
            shapes.append(S.polygon([[x, y], [x + w, y], [x + w, y + v], [x, y + v]]))
        graph = S.CellGraph(period, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)),
                            np.zeros(0), np.zeros(0))  # fmt: skip
        return Cell(graph, shapes, 2)

    def generate(self, domain: Domain, seed: SeedLike = None) -> S.ShapeStructure:
        _, seed_info = make_rng(seed)
        cell = self._cell()
        summary = {"cells": self.expected_count(domain), "pixels": int(4 * self.pixels.size)}
        summary.update({f"period_{k + 1}": float(p) for k, p in enumerate(cell.period)})
        return self._structure(domain, cell.extra, None, False, seed_info, summary)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The period of the cell, the exact fraction of the solid and its specific surface
        (the edges of the pixels between the solid and the void, over the volume)."""
        solid = mirrored_cell(self.pixels)
        edges = sum(int(np.sum(solid != np.roll(solid, 1, axis=k))) for k in (0, 1))
        period = len(solid) * self.pixel
        return {
            "period_1": period,
            "period_2": period,
            "volume_fraction": float(solid.mean()),
            "specific_surface": edges * self.pixel / period**2,
        }
