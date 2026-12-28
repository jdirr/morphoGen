"""Twelve steel walls welded bead by bead, their temperatures and their hardness, against the
heat solver and the metallurgy of a growing part (theory notes §365 and §366),
and their shape (§367).

**The walls.** The "Wire-arc Additive Manufacturing Open Repository" (AIMEN, Fraunhofer SCAI
and EBAMS; Zenodo, doi:10.5281/zenodo.17608626, licence CC BY 4.0) documents twelve walls of
one bead per layer, about 185 mm long, on plates of 250 x 150 x 12 mm clamped at their
corners. Six are of ER70S-6 (``M1``, 32 layers), six of ER110S-G (``M2``, 27 layers), each
with a dwell of 0, 30, 60, 90, 120 or 240 s between its layers (``M1_0`` to ``M2_240``). Its
logs hold the position of the torch, the voltage, the current and three thermocouples: ``T1``
under the plate below the wall, ``T2`` and ``T3`` on the plate on either side of the wall, at
mid-length, 5 mm (``M1``) or 7.5 mm (``M2``) from its faces, as sketches of its workbook
``WALLSpecimensSummary.xlsx`` place them. The Vickers hardness (HV0.3) of the six walls
``M1`` was measured along two lines of a section 20 mm from one end.

**What morphoGen ships** (:func:`waam_walls`), prepared by :func:`prepare` from the raw
files that :func:`fetch` downloads:

* ``data/waam_layers.csv``: for each layer its start, its duration, its mean electrical power
  (voltage times current), its direction and the three temperatures when it starts;
* ``data/waam_temperatures.csv``: the three temperatures every 20 s, to the end of the log;
* ``data/waam_hardness.csv``: the indents, with their height above the plate. The report
  gives the values in order; the heights were read by morphoGen off its photographs of the
  sections (:data:`FIRST_INDENTS`, about 0.3 mm), the indents 1 mm apart in the lower part
  and 2 mm in the upper one. The lower part of the line 1 of ``M1_30`` is left out: the
  report repeats there the first seven values of its upper part;
* ``data/waam_shapes.csv`` and ``data/waam_widths.csv``: the shape of the walls (theory notes
  §367), measured by :func:`~morphogen.analysis.walls.measure_wall` on the scans made once
  the walls were out of their clamps (:func:`wall_shapes`, :func:`wall_widths`).

**The computations.** :meth:`Wall.part` is the wall for
:class:`~morphogen.laser.deposition.GrowingPart`: the beads of its log, as wide as the metal
of the wire needs (:data:`SECTION`), with two unknowns, the efficiency of the arc and the
exchange of the plate with its support (W m⁻² K⁻¹). :func:`calibrate` finds them on one wall,
:func:`thermal_errors` compares any wall with its thermocouples, :func:`hardness_profile`
follows the metal of the section through its temperatures
(:class:`~morphogen.laser.multicycle.MulticycleSteel`) and :func:`transferred_profile` is what
it has to beat: the profile measured on another wall (:func:`layer_mean` evens the computed
profile out over each layer for the comparison).

``T1`` of ``M1_60`` reads some 70 K below the two others, on that wall alone, and is left out
of the comparisons (:data:`EXCLUDED`).
"""

from __future__ import annotations

import csv
import json
import math
import re
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares

from ._remote import opened
from .alsi_foam import RemoteFile, _digest, _request, _write

if TYPE_CHECKING:
    from morphogen.laser.deposition import DepositionResult, GrowingPart, MetalProperties

RECORD = 17608626
DOI = "10.5281/zenodo.17608626"
LICENCE = "CC BY 4.0"
SOURCE = (
    "Wire-arc Additive Manufacturing Open Repository (AIMEN, Fraunhofer SCAI, EBAMS), Zenodo, "
    "doi:10.5281/zenodo.17608626, CC BY 4.0"
)

#: The plates (mm) and the length of the walls between the ends of the torch's path (mm)
PLATE = (250.0, 150.0, 12.0)
LENGTH = 185.0
#: The section of a bead (mm²): a wire of 1.2 mm fed at 4.36 m/min, as recorded, at 10 mm/s
SECTION = 8.2
#: The layers of the walls of each steel, and the distance of T2 and T3 to their faces (mm)
LAYERS = {"M1": 32, "M2": 27}
OFFSET = {"M1": 5.0, "M2": 7.5}
#: The mean height of the layers of each wall (mm): its height over the number of its layers
LAYER_HEIGHTS = {
    "M1_0": 1.244, "M1_30": 1.488, "M1_60": 1.531, "M1_90": 1.538, "M1_120": 1.556,
    "M1_240": 1.584, "M2_0": 1.426, "M2_30": 1.656, "M2_60": 1.715, "M2_90": 1.704,
    "M2_120": 1.719, "M2_240": 1.737,
}  # fmt: skip
#: The compositions of the wires by their certificates (wt%)
COMPOSITIONS = {
    "M1": {"C": 0.07, "Si": 0.89, "Mn": 1.51},
    "M2": {"C": 0.08, "Si": 0.66, "Mn": 1.68, "Cr": 0.28, "Mo": 0.54, "Ni": 1.65},
}
#: The thermocouples left out of the comparisons (their indices)
EXCLUDED = {"M1_60": (0,)}
#: The heights above the plate (mm) of the first indents of the lower and upper parts of the
#: lines, read off the photographs of the sections
FIRST_INDENTS = {
    "M1_0": (-1.3, 5.6), "M1_30": (-3.1, 4.2), "M1_60": (-2.5, 6.6),
    "M1_90": (-2.4, 5.0), "M1_120": (-2.1, 5.8), "M1_240": (-2.6, 7.9),
}  # fmt: skip
#: The distance of the section of the hardness to the end of the wall (mm)
SECTION_FROM_END = 20.0

_MONITORING = "4. PRODUCTION MONITORING.zip"
_TESTING = "7. DESTRUCTIVE TESTING.zip"
_METROLOGY = "5. METROLOGY.zip"
_REPORT = "7. DESTRUCTIVE TESTING/M1/Hardness/1164109_informe_DUREZA_VICKERS.docx"
#: The raw files that :func:`fetch` reads out of the archives of the record: the archive, the
#: member and its SHA-256 sum. The logs (``.vtk``, ``.vtp``), the scans of the walls once out
#: of their clamps (``.stl``) and the report of the hardness
FILES = {
    "M1_0.vtk": (_MONITORING, "M1/M1_0/03_CombinedFiles/combined_file.vtk",
        "c8829d94f0f433dba432f759f3c3aa285e10e2024fd69705068aa22f937e227f"),
    "M1_30.vtk": (_MONITORING, "M1/M1_30/03_CombinedFiles/05_CombinedFile_30.vtk",
        "6fc4b90c2d07d8e60208b478016f240c12cf9c4bba2a62ecfd0b691475527c3c"),
    "M1_60.vtk": (_MONITORING, "M1/M1_60/03_CombinedFiles/05_CombinedFile_60.vtk",
        "53fe9ab59bd4f52b0ebf8bf7ddb8d1d491f9f029269fc87099f989879aff52c7"),
    "M1_90.vtk": (_MONITORING, "M1/M1_90/03_CombinedFiles/05_CombinedFile_90.vtk",
        "ec43f58318f952c8160a40d07ab901f438e1b1afb68dade6f682c88ffaa1d157"),
    "M1_120.vtk": (_MONITORING, "M1/M1_120/03_CombinedFiles/05_CombinedFile_120.vtk",
        "d2af926036284e1c0593c8b2614bc9fb4697774ea7c054ae07a90ba45db58e76"),
    "M1_240.vtk": (_MONITORING, "M1/M1_240/03_CombinedFiles/05_CombinedFile_240.vtk",
        "fc0f2a5479ef386ffa371c3cf6aca60d5709700fd316a0bcbbdbf54a6de78fc2"),
    "M2_0.vtp": (_MONITORING, "M2/M2_0/03_CombinedFiles/combined_file_M2_0.vtp",
        "4a655df771bfe52587df0f797264eb95f1e41e2f5e70024a9e97cd074a6eed17"),
    "M2_30.vtp": (_MONITORING, "M2/M2_30/03_CombinedFiles/combined_file_M2_30.vtp",
        "ff016e85e387bc03b0b8dfa91aa7926e5499c7821f58e2303d8f268839acb973"),
    "M2_60.vtp": (_MONITORING, "M2/M2_60/03_CombinedFiles/combined_file_M2_60.vtp",
        "d36b3fbd27eaf2b967186aaf84ae133e20d8b056841281eb6f53959d5063b83c"),
    "M2_90.vtp": (_MONITORING, "M2/M2_90/03_CombinedFiles/combined_file_M2_90.vtp",
        "0de45100c17987362449cfe305d29639c1eda5dcb35a48f24d1fc95fa4880253"),
    "M2_120.vtp": (_MONITORING, "M2/M2_120/03_CombinedFiles/combined_file_M2_120.vtp",
        "ec2688aa2f1f0da660bc437187a80dce1e18f2c5e73637b50333dac170fa7ab1"),
    "M2_240.vtp": (_MONITORING, "M2/M2_240/03_CombinedFiles/combined_file_M2_240.vtp",
        "ef0215df99cab45ccf10359e221ffdea7a432c157436aa9ba6656d388c3045cf"),
    "hardness.docx": (_TESTING, _REPORT.split("/", 1)[1],
        "544a51ec4d1f185fe5aa084888fb82d4f31415ab94f8cafec97fb9bde0ecd313"),
    "M1_0.stl": (_METROLOGY, "M1/M1_0/M1_0_Free.stl",
        "ce443b216b3da34126489106703ba24a4298c69b5d2bb0ae8c41625a47e34ead"),
    "M1_30.stl": (_METROLOGY, "M1/M1_30/M1_30_Free.stl",
        "11a6117b04c5411041a27d4c971c13deaf8fe0416cd187ccfac4f60827d329eb"),
    "M1_60.stl": (_METROLOGY, "M1/M1_60/M1_60_Free.stl",
        "30d8c194fd6df7d9fb8b339935ea5637f6494612253d980924f2eed624262488"),
    "M1_90.stl": (_METROLOGY, "M1/M1_90/M1_90_Free.stl",
        "67f8637d32d7ca33a5fa45fc6b4530fe1eb94930bdaa7dc236e0048a54db89e5"),
    "M1_120.stl": (_METROLOGY, "M1/M1_120/M1_120_Free.stl",
        "21d7924807488d70ee097d7812a4b3ce84dec3b55a2968dc8184476fa17e80a7"),
    "M1_240.stl": (_METROLOGY, "M1/M1_240/M1_240_Free.stl",
        "eec1aeccacfb652e9251773d8555a8d46cd24e5012c145ff8bf911ff538e9fbc"),
    "M2_0.stl": (_METROLOGY, "M2/M2_0/M2_0Free.stl",
        "e0509885e1e6082ad198658f1782eaa958d81ac5542e0687b4c0b19cf38a7df7"),
    "M2_30.stl": (_METROLOGY, "M2/M2_30/M2_30Free.stl",
        "18e6289f97971fa874848f52401886a72422bd5cc847772a19f79db130f12674"),
    "M2_60.stl": (_METROLOGY, "M2/M2_60/M2_60Free.stl",
        "dbbe5f482ac2083ede7c2f6f02053c5b0fad1b6507896e0c818525e086c25d39"),
    "M2_90.stl": (_METROLOGY, "M2/M2_90/M2_90Free.stl",
        "4bdadb1829ed067eb4220e76e4f7ce93cc93282b8cd807fdb40bdb9c1e0d411e"),
    "M2_120.stl": (_METROLOGY, "M2/M2_120/M2_120Free.stl",
        "f34eabd6bd0aa580c963dae76ef24dd6767663d4fde9b74bd114d6e948ee417a"),
    "M2_240.stl": (_METROLOGY, "M2/M2_240/M2_240Free.stl",
        "b1caea529c20f8b89519da1cd0d7118184ac33e9bab7c7e1c7bf0c9b90e9b843"),
}  # fmt: skip


# -- the walls -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Wall:
    """A wall as it was welded and measured: its ``name``, for each layer its ``starts`` and
    ``durations`` (s), its electrical ``powers`` (W), its ``directions`` (1 or -1) and the
    temperatures of the three thermocouples when it starts (``interpass``, °C), the
    ``times`` (s) and ``temperatures`` (°C) of the thermocouples, and its indents:
    ``heights`` above the plate (mm), ``hardness`` (HV0.3) and ``lines``."""

    name: str
    starts: np.ndarray
    durations: np.ndarray
    powers: np.ndarray
    directions: np.ndarray
    interpass: np.ndarray
    times: np.ndarray = field(repr=False)
    temperatures: np.ndarray = field(repr=False)
    heights: np.ndarray = field(repr=False)
    hardness: np.ndarray = field(repr=False)
    lines: np.ndarray = field(repr=False)

    @property
    def steel(self) -> str:
        return self.name.split("_")[0]

    @property
    def dwell(self) -> float:
        """The dwell programmed between two layers (s)."""
        return float(self.name.split("_")[1])

    @property
    def layer_height(self) -> float:
        return LAYER_HEIGHTS[self.name]

    @property
    def width(self) -> float:
        """The width of the wall (mm) that the metal of the wire gives."""
        return SECTION / self.layer_height

    @property
    def height(self) -> float:
        return self.layer_height * len(self.starts)

    @property
    def used(self) -> list[int]:
        """The thermocouples that the comparisons use."""
        return [k for k in range(3) if k not in EXCLUDED.get(self.name, ())]

    @property
    def thermocouples(self) -> list[tuple[float, float, float]]:
        side = 0.5 * self.width + OFFSET[self.steel]
        return [(0.0, 0.0, -PLATE[2]), (0.0, side, 0.0), (0.0, -side, 0.0)]

    def part(self, efficiency: float, support: float, *, convection: float = 8.0,
             properties: MetalProperties | None = None, cell: float = 6.0,
             **options) -> GrowingPart:  # fmt: skip
        """The wall as a growing part: the arc's ``efficiency``, the exchange ``support`` of
        the underside of the plate with what it lies on, the ``convection`` of the bare
        faces (W m⁻² K⁻¹), the ``properties`` of the metal (by default
        :data:`~morphogen.laser.deposition.CARBON_STEEL`); one half by symmetry, ``cell`` mm
        along the wall."""
        from morphogen.laser.deposition import CARBON_STEEL, Bead, Fixture, GrowingPart

        pauses = np.append(np.diff(self.starts) - self.durations[:-1], 0.0)
        half, height = 0.5 * LENGTH, self.layer_height
        beads = [
            Bead([[-half * d, 0.0], [half * d, 0.0]], k * height, height, self.width,
                 LENGTH / self.durations[k], efficiency * self.powers[k], max(pauses[k], 0.0))
            for k, d in enumerate(self.directions)
        ]  # fmt: skip
        start = float(self.interpass[0].mean())
        options = {"growth": 1.4, "through": 3, "symmetry": True, "start": start,
                   "ambient": min(start, 25.0), "fixture": Fixture(support), **options}  # fmt: skip
        metal = (properties or CARBON_STEEL).with_(convection=convection)
        return GrowingPart(beads, substrate=PLATE, cell=cell, properties=metal, **options)

    def compute(self, efficiency: float, support: float, *, probes=None, dt: float = 1.0,
                cooling: float | None = None, dt_max: float = 10.0,
                **options) -> DepositionResult:  # fmt: skip
        """The heat of the wall (:meth:`part`), at its thermocouples or at ``probes``, to the
        end of its log or for ``cooling`` seconds after its last layer."""
        end = self.starts[-1] + self.durations[-1]
        cooling = max(self.times[-1] - end, 0.0) if cooling is None else cooling
        part = self.part(efficiency, support, **options)
        probes = self.thermocouples if probes is None else probes
        return part.run(probes, dt=dt, ratio=1.5, dt_max=dt_max, cooling=cooling)


def _table(name: str) -> list[dict[str, str]]:
    text = resources.files("morphogen.validation").joinpath(f"data/{name}").read_text("utf-8")
    return list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))


def waam_walls() -> dict[str, Wall]:
    """The twelve walls by their names, from the data shipped with morphoGen."""
    layers, logs, indents = (
        _table(f"waam_{n}.csv") for n in ("layers", "temperatures", "hardness")
    )
    out = {}
    for name in LAYER_HEIGHTS:
        rows = [r for r in layers if r["wall"] == name]
        log = [r for r in logs if r["wall"] == name]
        hard = [r for r in indents if r["wall"] == name]

        def column(table, key):
            return np.array([float(r[key]) for r in table])

        out[name] = Wall(
            name,
            *(column(rows, k) for k in ("start_s", "duration_s", "power_W", "direction")),
            np.stack([column(rows, k) for k in ("T1_C", "T2_C", "T3_C")], axis=1),
            column(log, "time_s"),
            np.stack([column(log, k) for k in ("T1_C", "T2_C", "T3_C")], axis=1),
            *(column(hard, k) for k in ("height_mm", "HV0.3", "line")),
        )
    return out


# -- the heat --------------------------------------------------------------------------------


def _history_errors(wall: Wall, result: DepositionResult) -> np.ndarray:
    inside = (wall.times > 0.0) & (wall.times <= result.times[-1] + 1e-6)
    error = result.at(wall.times[inside]) - wall.temperatures[inside]
    return error[:, wall.used]


def thermal_errors(wall: Wall, result: DepositionResult) -> dict[str, float]:
    """The computed minus the measured temperatures (K) of the thermocouples used: the mean
    of the absolute errors when the layers start (``interpass``, from the second), its
    ``bias``, the error at the ``last`` layer, the mean of the absolute errors over the
    whole ``history`` and its root mean square (``rms``)."""
    error = (result.interpass - wall.interpass)[1:, wall.used]
    history = _history_errors(wall, result)
    return {
        "interpass": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "last": float(error[-1].mean()),
        "history": float(np.abs(history).mean()),
        "rms": float(np.sqrt((history**2).mean())),
    }


def calibrate(wall: Wall, *, start=(0.75, 20.0), **options) -> tuple[float, float]:
    """The efficiency of the arc and the exchange under the plate (W m⁻² K⁻¹) that bring
    the computed histories of the thermocouples of one wall closest to the measured ones,
    in the mean of the squares. The two are told apart by the cooling after the last layer:
    a wall whose log stops with its last layer leaves them undetermined, and is refused."""
    if wall.times[-1] < wall.starts[-1] + wall.durations[-1] + 300.0:
        raise ValueError(f"{wall.name}: its log stops before the plate cools")

    def residual(p):
        error = _history_errors(wall, wall.compute(*np.exp(p), **options))
        return (error / math.sqrt(error.size)).ravel()

    fit = least_squares(residual, np.log(start), diff_step=0.05, x_scale=[0.1, 0.5], max_nfev=8,
                        xtol=2e-3, ftol=2e-3)  # fmt: skip
    efficiency, support = np.exp(fit.x)
    return float(efficiency), float(support)


# -- the hardness ----------------------------------------------------------------------------


def section_points(wall: Wall, per_layer: int = 2) -> np.ndarray:
    """Points of the mid-plane of the wall in the section of the hardness, ``per_layer`` in
    each layer."""
    n = per_layer * len(wall.starts)
    heights = (np.arange(n) + 0.5) * wall.layer_height / per_layer
    x = 0.5 * LENGTH - SECTION_FROM_END
    return np.column_stack([np.full(n, x), np.zeros(n), heights])


def section_history(wall: Wall, efficiency: float, support: float, *, dt: float = 0.25,
                    cell: float = 4.0, cooling: float = 600.0, **options):  # fmt: skip
    """The temperatures of :func:`section_points` as the wall grows, finely enough for its
    metallurgy (about ten seconds of computing)."""
    options = {"per_layer": 2, **options}
    return wall.compute(efficiency, support, probes=section_points(wall), dt=dt, cell=cell,
                        cooling=cooling, **options)  # fmt: skip


def hardness_profile(wall: Wall, history: DepositionResult, *, grain: float | None = None,
                     **options) -> tuple[np.ndarray, np.ndarray, dict]:  # fmt: skip
    """The heights (mm), the computed hardness (HV) and the phases of the section of
    ``wall`` after ``history`` (:func:`section_history`). ``grain``: a size (µm) of the
    grains of the austenite in place of their computed growth; ``options``: those of
    :class:`~morphogen.laser.multicycle.MulticycleSteel`."""
    from morphogen.laser.deposition import follow
    from morphogen.laser.multicycle import MulticycleSteel

    model = MulticycleSteel(composition=COMPOSITIONS[wall.steel], grain=grain, **options)
    state = follow(model, history)
    return history.probes[:, 2], model.hardness(state), model.fractions(state)


def _above(wall: Wall) -> np.ndarray:
    if not len(wall.heights):
        raise ValueError(f"{wall.name}: its hardness was not measured")
    return wall.heights > 0.0


def hardness_error(wall: Wall, heights, hardness) -> tuple[float, float]:
    """The root mean square and the mean of the differences (HV) between a profile and the
    indents of the wall above its plate."""
    up = _above(wall)
    error = np.interp(wall.heights[up], heights, hardness) - wall.hardness[up]
    return float(np.sqrt((error**2).mean())), float(error.mean())


def layer_mean(wall: Wall, heights, hardness) -> tuple[np.ndarray, np.ndarray]:
    """A computed profile averaged over one layer about each height. The computed hardness
    swings from one part of a layer to the other; the indents, whose heights are known to
    0.3 mm, cannot tell where in a layer they lie."""
    offsets = np.linspace(-0.5, 0.5, 33) * wall.layer_height
    weights = np.r_[0.5, np.ones(31), 0.5] / 32.0
    heights = np.asarray(heights, dtype=float)
    return heights, np.interp(heights[:, None] + offsets, heights, hardness) @ weights


def transferred_profile(wall: Wall, step: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """The measured profile of a wall, its two lines averaged over ``step`` mm of height: the
    prediction for another wall that needs no model."""
    up = _above(wall)
    z, hardness = wall.heights[up], wall.hardness[up]
    box = np.floor(z / step).astype(int)
    boxes = np.unique(box)
    return (np.array([z[box == b].mean() for b in boxes]),
            np.array([hardness[box == b].mean() for b in boxes]))  # fmt: skip


# -- the shape -------------------------------------------------------------------------------


def measure_scan(path) -> tuple[dict[str, float], np.ndarray]:
    """The measures of a scan of a wall (:meth:`~morphogen.analysis.walls.WallScan.summary`
    of :func:`~morphogen.analysis.walls.measure_wall`, about ten seconds) and its mean
    thickness over each 2 mm of height, an array ``(n, 2)`` of the heights and the
    thicknesses."""
    from morphogen.analysis.walls import measure_wall
    from morphogen.io import read_stl

    wall = measure_wall(read_stl(path))
    rows = wall.profile()[: len(wall.up) // 4 * 4].reshape(-1, 4)  # cells of 0.5 mm
    heights = wall.up[: rows.size].reshape(-1, 4).mean(axis=1)
    return wall.summary(), np.column_stack([heights, rows.mean(axis=1)])


def wall_shapes() -> dict[str, dict[str, float]]:
    """The measures of the shape of the twelve walls by their names, as :func:`measure_scan`
    gave them on their scans."""
    return {r["wall"]: {k: float(v) for k, v in r.items() if k != "wall"}
            for r in _table("waam_shapes.csv")}  # fmt: skip


def wall_widths(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The heights above the plate and the mean thicknesses (mm) of a wall, each 2 mm."""
    rows = [r for r in _table("waam_widths.csv") if r["wall"] == name]
    if not rows:
        raise ValueError(f"{name}: not one of {tuple(LAYER_HEIGHTS)}")
    return tuple(np.array([float(r[k]) for r in rows]) for k in ("height_mm", "thickness_mm"))


# -- the raw files ---------------------------------------------------------------------------


def fetch(directory, names=None, *, timeout: float = 120.0) -> dict[str, Path]:
    """The raw files ``names`` (keys of :data:`FILES`; all by default, 1.2 GB compressed
    out of the 9 GB of the record) in ``directory``: each is read out of its archive by range
    requests where it is missing, and checked against its SHA-256 sum."""
    folder = Path(directory)
    names = list(FILES) if names is None else ([names] if isinstance(names, str) else list(names))
    unknown = [n for n in names if n not in FILES]
    if unknown:
        raise ValueError(f"{unknown[0]}: not one of {tuple(FILES)}")
    paths = {n: folder / n for n in names}
    missing = [n for n, p in paths.items() if not (p.is_file() and _digest(p) == FILES[n][2])]
    if not missing:
        return paths
    with urllib.request.urlopen(
        _request(f"https://zenodo.org/api/records/{RECORD}"), timeout=timeout
    ) as reply:
        sizes = {f["key"]: int(f["size"]) for f in json.loads(reply.read())["files"]}
    for archive in sorted({FILES[n][0] for n in missing}):
        url = f"https://zenodo.org/api/records/{RECORD}/files/{urllib.parse.quote(archive)}/content"
        remote = RemoteFile(url, sizes[archive], block=1 << 20, timeout=timeout)
        with opened(remote) as zipped:
            for name in (n for n in missing if FILES[n][0] == archive):
                member = f"{archive.removesuffix('.zip')}/{FILES[name][1]}"
                _write(paths[name], zipped.read(member), FILES[name][2], name)
    return paths


_TYPES = {"double": ">f8", "float": ">f4", "int": ">i4", "vtktypeint64": ">i8", "long": ">i8",
          "unsigned_char": "u1", "char": "i1", "short": ">i2"}  # fmt: skip


def _read_points(path: Path) -> dict[str, np.ndarray]:
    """The arrays of the points of a log: a ``.vtp`` file, or a legacy binary file of
    polygonal data of VTK 5.1."""
    if path.suffix == ".vtp":
        from morphogen.io.vtk import read_vtp

        data = read_vtp(path)
        return {**data["point_data"], "points": data["points"]}
    content, place, out = path.read_bytes(), 0, {}

    def line() -> list[str]:
        nonlocal place
        end = content.find(b"\n", place)
        end = len(content) if end < 0 else end
        words, place = content[place:end].decode("latin-1").split(), end + 1
        return words

    def values(n: int, kind: str) -> np.ndarray:
        nonlocal place
        if kind not in _TYPES:
            raise ValueError(f"{path}: arrays of {kind}")
        array = np.frombuffer(content, _TYPES[kind], n, place)
        place += array.nbytes
        return array

    if not content.startswith(b"# vtk DataFile Version 5.1") or b"\nBINARY\n" not in content[:400]:
        raise ValueError(f"{path}: not a binary legacy file of VTK 5.1")
    for _ in range(4):
        line()
    cells, points = (0, 0), 0
    while place < len(content):
        words = line()
        if not words:
            continue
        if words[0] == "POINTS":
            out["points"] = values(3 * int(words[1]), words[2]).reshape(-1, 3)
        elif words[0] in ("VERTICES", "LINES", "POLYGONS", "TRIANGLE_STRIPS"):
            cells = (int(words[1]), int(words[2]))
        elif words[0] in ("OFFSETS", "CONNECTIVITY"):
            values(cells[words[0] == "CONNECTIVITY"], words[1].lower())
        elif words[0] == "POINT_DATA":
            points = int(words[1])
        elif words[0] == "SCALARS":
            line()  # its table of colours
            size = int(words[3]) if len(words) > 3 else 1
            out[urllib.parse.unquote(words[1])] = values(points * size, words[2])
        elif len(words) == 4 and words[1].isdigit() and words[2].isdigit():
            n = int(words[1]) * int(words[2])
            if words[3] == "string":  # their lengths packed in one to eight bytes
                for _ in range(n):
                    size = {3: 1, 2: 2, 1: 4, 0: 8}[content[place] >> 6]
                    head = bytes([content[place] & 63]) + content[place + 1 : place + size]
                    place += size + int.from_bytes(head, "big")
            else:
                out[urllib.parse.unquote(words[0])] = values(n, words[3])
    return out


def read_log(path) -> dict[str, np.ndarray]:
    """The log of a wall every 0.1 s: the ``time`` (s), the ``position`` of the torch along
    the wall (mm), the ``power`` (W, its mean over the step), the ``temperatures`` (°C) and
    the first and last samples of each of its ``layers``, the passes of more than 100 mm at
    5 to 15 mm/s."""
    raw = _read_points(Path(path))
    order = np.argsort(np.asarray(raw["timestamp*"], dtype=float), kind="stable")
    t = np.asarray(raw["timestamp*"], dtype=float)[order]
    keep = np.append(True, np.diff(t) > 1e-4)

    def column(values):
        return np.asarray(values, dtype=float)[order][keep]

    t = t[keep] - t[0]
    time = np.arange(0.0, t[-1], 0.1)
    watts = column(raw["Welding_Voltage"]) * column(raw["Welding_Current"])
    work = np.concatenate([[0.0], np.cumsum(0.5 * (watts[1:] + watts[:-1]) * np.diff(t))])
    y = np.interp(time, t, column(raw["points"][:, 1]))
    speed = np.abs(np.gradient(np.convolve(y, np.ones(5) / 5, "same"), time))
    on = np.convolve((speed > 5.0) & (speed < 15.0), np.ones(9) / 9, "same") > 0.5
    edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    layers = [(a, min(b - 1, len(y) - 1)) for a, b in edges.reshape(-1, 2)]
    layers = [(a, b) for a, b in layers if abs(y[b] - y[a]) > 100.0]
    return {
        "time": time,
        "position": y,
        "power": np.gradient(np.interp(time, t, work), time),
        "temperatures": np.stack(
            [np.interp(time, t, column(raw[f"Thermocouple{k}"])) for k in (1, 2, 3)], axis=1
        ),
        "layers": np.array(layers),
    }


def read_hardness(path) -> dict[tuple[str, int, str], list[float]]:
    """The indents (HV0.3) of the report of the hardness, by wall, line and part (``Inf``, the
    lower one, or ``Sup``)."""
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as report:
        root = ElementTree.fromstring(report.read("word/document.xml"))
    out, wall, line = {}, "", ""
    for row in root.iter(f"{w}tr"):
        cells = ["".join(t.text or "" for t in c.iter(f"{w}t")).strip() for c in row.iter(f"{w}tc")]
        if len(cells) > 3 and cells[2] in ("Inf", "Sup"):
            wall, line = cells[0] or wall, cells[1] or line
            numbers = [float(c) for c in cells[3:] if re.fullmatch(r"\d+", c)]
            out[wall.replace("-", "_"), int(line), cells[2]] = numbers
    return out


def prepare(directory, output=None) -> dict[str, str]:
    """The texts of the five files of data that morphoGen ships, by their names, from the raw
    files in ``directory`` (:func:`fetch`), written in the folder ``output`` if given."""
    folder = Path(directory)
    head = (
        f"# Source: {SOURCE}.\n"
        "# Processed by morphoGen (morphogen.validation.waam_walls.prepare).\n"
    )
    layers = [
        head
        + "# Each layer: its start and its duration, the mean of the voltage times the current,",
        "# the direction of the torch, the thermocouples under the plate (T1) and on it (T2, T3)",
        "# when it starts.",
        "wall,layer,start_s,duration_s,power_W,direction,T1_C,T2_C,T3_C",
    ]
    logs = [
        head + "# The thermocouples every 20 s from the start of the first layer.",
        "wall,time_s,T1_C,T2_C,T3_C",
    ]
    for name in LAYER_HEIGHTS:
        file = next(f for f in FILES if f in (f"{name}.vtk", f"{name}.vtp"))
        log = read_log(folder / file)
        time, temperatures = log["time"], log["temperatures"]
        passes, y = log["layers"], log["position"]
        first, count = time[passes[0][0]], LAYERS[name.split("_")[0]]
        # what follows the wall (M1_120: another pass after 2599 s) is left out
        end = time[passes[count][0]] - 5.0 if len(passes) > count else time[-1]
        for k, (a, b) in enumerate(passes[:count]):
            at = ",".join(f"{v:.1f}" for v in temperatures[a])
            power, sense = log["power"][a + 5 : b - 5].mean(), np.sign(y[b] - y[a])
            layers.append(f"{name},{k + 1},{time[a] - first:.1f},{time[b] - time[a]:.1f},"
                          f"{power:.0f},{sense:.0f},{at}")  # fmt: skip
        last = time[passes[count - 1][1]] + 2500.0
        for t in np.arange(first, min(end, last), 20.0):
            at = ",".join(f"{np.interp(t, time, c):.1f}" for c in temperatures.T)
            logs.append(f"{name},{t - first:.0f},{at}")
    indents = [
        head
        + "# Vickers hardness (HV0.3) of the section 20 mm from one end of each wall; the heights",
        "# above the plate were read by morphoGen off the photographs of the sections, to 0.3 mm.",
        "wall,line,height_mm,HV0.3",
    ]
    for (name, line, part), numbers in read_hardness(folder / "hardness.docx").items():
        if (name, line, part) == ("M1_30", 1, "Inf"):  # the values of the upper part again
            continue
        low, step = (
            (FIRST_INDENTS[name][0], 1.0) if part == "Inf" else (FIRST_INDENTS[name][1], 2.0)
        )
        indents += [f"{name},{line},{low + k * step:.1f},{v:.0f}" for k, v in enumerate(numbers)]
    head += "# Measured on the scans of the walls by morphogen.analysis.walls.measure_wall.\n"
    shapes = [head + "# Lengths in mm, the volume in mm3 from 3 mm above the plate."]
    widths = [head + "# The mean thickness of each wall over 2 mm of height.",
              "wall,height_mm,thickness_mm"]  # fmt: skip
    for name in LAYER_HEIGHTS:
        measures, profile = measure_scan(folder / f"{name}.stl")
        if len(shapes) == 1:
            shapes.append(",".join(["wall", *measures]))
        shapes.append(",".join([name, *(f"{v:.5g}" for v in measures.values())]))
        widths += [f"{name},{z:.1f},{t:.3f}" for z, t in profile]
    tables = {"layers": layers, "temperatures": logs, "hardness": indents, "shapes": shapes,
              "widths": widths}  # fmt: skip
    out = {f"waam_{n}.csv": "\n".join(rows) + "\n" for n, rows in tables.items()}
    if output is not None:
        for name, text in out.items():
            (Path(output) / name).write_text(text, encoding="utf-8", newline="\n")
    return out


__all__ = [
    "COMPOSITIONS",
    "DOI",
    "EXCLUDED",
    "FILES",
    "FIRST_INDENTS",
    "LAYERS",
    "LAYER_HEIGHTS",
    "LENGTH",
    "LICENCE",
    "OFFSET",
    "PLATE",
    "RECORD",
    "SECTION",
    "SECTION_FROM_END",
    "SOURCE",
    "Wall",
    "calibrate",
    "fetch",
    "hardness_error",
    "hardness_profile",
    "layer_mean",
    "measure_scan",
    "prepare",
    "read_hardness",
    "read_log",
    "section_history",
    "section_points",
    "thermal_errors",
    "transferred_profile",
    "waam_walls",
    "wall_shapes",
    "wall_widths",
]
