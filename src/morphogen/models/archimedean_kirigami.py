"""Kirigami sheets on the eleven Archimedean tilings (Avanzini & Mizzi 2026), as periodic
prisms along an axis (:mod:`morphogen.kirigami.archimedean`).

At each vertex of a tiling of edge ``l``, one slit runs along each edge from the vertex
to a free end, all turned by ``alpha`` about their vertex, so that the two slits of an
edge are parallel: ``sin(alpha) = (d + b) / l``, ``b`` the width of the cuts, ``d`` the
width of the ligament between them; the length of each slit leaves a neck ``p`` between
its free end and the opposing cut (by the closed form of the paper, or as the true gap:
``neck_rule``). The polygons of the tiling
become blocks that turn as the sheet is pulled, winding the ligaments of their edges:
chiral mechanisms, auxetic (Poisson's ratios from 0 to almost -1, by tiling).

A realization (a :class:`~morphogen.models.shapes.ShapeStructure`) is the rectangular cell
of the tiling (the cells of the paper's Table 1) less the slots, capsules of radius
``b / 2`` about the centre lines of the slits, repeated periodically: exact implicit
functions, voxels, sections and meshes. The theory gives the geometry in closed form
(:class:`~morphogen.kirigami.archimedean.ArchimedeanSheet`): the angle, the lengths of the
slits, the slenderness of the ligaments, the exact porosity and whether the design meets
the conditions of the paper; the effective moduli and Poisson's ratios are those of the
finite elements of the cell
(:func:`~morphogen.kirigami.archimedean.effective_properties`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain
from morphogen.kirigami.archimedean import NECK_RULES, TILINGS, ArchimedeanSheet, tiling_name
from morphogen.models import shapes as S
from morphogen.models.auxetics import Cell, _Cellular
from morphogen.models.base import Model, param, register
from morphogen.seeding import SeedLike, make_rng


@register
@dataclass(frozen=True)
class ArchimedeanKirigami(_Cellular, Model):
    """The kirigami of an Archimedean tiling (Avanzini & Mizzi 2026): slits along the
    edges of the tiling from each vertex, turned about it so that the two slits of each
    edge are parallel, as a periodic prism along ``axis``. ``tiling``: one of the eleven
    vertex configurations (``3.3.3.3.3.3``, ``4.4.4.4``, ``6.6.6``, ``3.3.3.3.6``,
    ``3.3.3.4.4``, ``3.3.4.3.4``, ``3.4.6.4``, ``3.6.3.6``, ``3.12.12``, ``4.6.12``,
    ``4.8.8``, in any order or with powers, ``3^4.6``) or their names (``kagome``,
    ``snub square``...). The cell is that of the paper's Table 1, ``l`` times the cell of
    unit edge (:func:`~morphogen.kirigami.archimedean.archimedean_tiling`)."""

    name = "archimedean_kirigami"
    family = "Auxetic structures"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "cells"

    tiling: str = param("3.6.3.6", doc="The vertex configuration of the tiling (or its name)",
                        kind="str")  # fmt: skip
    edge: float = param(15.0, doc="The edge l of the tiling", unit="length")
    cut_width: float = param(1.0, doc="The width b of the cuts", unit="length")
    ligament: float = param(1.0, doc="The distance d between the two parallel cuts of an edge "
                            "(the width of the ligaments)", unit="length")  # fmt: skip
    neck: float = param(2.25, doc="The interconnection width p: from the free end of a cut to "
                        "the opposing cut", unit="length")  # fmt: skip
    handedness: int = param(1, doc="The turn of the cuts about their vertex: 1 counterclockwise, "
                            "-1 clockwise", kind="int")  # fmt: skip
    neck_rule: str = param("paper", doc="How the neck sets the length of the slits: 'paper' "
                           "(the closed form of the paper, p + b from the centre line of the "
                           "opposing cut) or 'clearance' (the true gap)",
                           kind="str")  # fmt: skip
    axis: int = param(2, doc="Axis of the prisms: 0, 1 or 2", kind="int")

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        try:
            tiling_name(self.tiling)
        except ValueError as exc:
            raise ValueError(f"tiling: one of {list(TILINGS)} ({exc})") from None
        if self.neck_rule not in NECK_RULES:
            raise ValueError(f"neck_rule: one of {list(NECK_RULES)}")
        sheet = self.sheet
        if not np.all(np.isfinite(sheet.lengths)) or np.any(sheet.lengths <= 0.0):
            raise ValueError("neck: no slit can leave a neck that wide at its free end; "
                             "a narrower neck or a longer edge")  # fmt: skip
        if sheet.min_wall <= 0.0:
            raise ValueError(f"the cuts overlap (narrowest wall {sheet.min_wall:.4g}): a "
                             "wider neck or ligament, or narrower cuts")  # fmt: skip

    @property
    def sheet(self) -> ArchimedeanSheet:
        """The geometry of the cut sheet (:class:`~morphogen.kirigami.archimedean.
        ArchimedeanSheet`)."""
        return ArchimedeanSheet(self.tiling, self.edge, self.cut_width, self.ligament, self.neck,
                                int(self.handedness), self.neck_rule)  # fmt: skip

    def _cell(self) -> Cell:
        sheet = self.sheet
        half = 0.5 * self.cut_width
        holes = [S.capsule(a, b, half, hole=True) for a, b in sheet.capsules()]
        period = sheet.period
        graph = S.CellGraph(period, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)),
                            np.zeros(0), np.zeros(0))  # fmt: skip
        return Cell(graph, holes, 2)

    def generate(self, domain: Domain, seed: SeedLike = None) -> S.ShapeStructure:
        _, seed_info = make_rng(seed)
        cell = self._cell()
        sheet = self.sheet
        summary = {"cells": self.expected_count(domain), "porosity": sheet.porosity,
                   "alpha_deg": math.degrees(sheet.alpha)}  # fmt: skip
        summary.update({f"period_{k + 1}": float(p) for k, p in enumerate(cell.period)})
        return self._structure(domain, cell.extra, None, True, seed_info, summary)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The geometry in closed form: the periods of the cell, ``alpha`` (degrees), the
        exact porosity and volume (area) fraction, the length of the slits by the polygon
        they enter (``slit_length_n``, the shortest when they differ), the slenderness of
        the ligaments (``slenderness_min``, ``slenderness_max``: overlap over ``d``), the
        narrowest wall between two cuts and whether the design meets the conditions of the
        paper (``feasible``: 1 or 0)."""
        sheet = self.sheet
        out = {"period_1": float(sheet.period[0]), "period_2": float(sheet.period[1]),
               "alpha_deg": math.degrees(sheet.alpha)}  # fmt: skip
        porosity = sheet.porosity
        out.update({"porosity": porosity, "volume_fraction": 1.0 - porosity})
        for n, lengths in sheet.slit_lengths.items():
            out[f"slit_length_{n}"] = float(lengths[0])
        s = sheet.slenderness
        out["slenderness_min"], out["slenderness_max"] = float(s.min()), float(s.max())
        out["min_wall"] = float(sheet.min_wall)
        out["feasible"] = float(sheet.feasible)
        return out
