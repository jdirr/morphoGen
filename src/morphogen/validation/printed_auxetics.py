"""Printed bow-tie cells: their Poisson's ratio between marks and their stiffness, against tests.

**The tests** (:data:`SINGLE_CELLS`, :data:`COMPARED`). Giorleo, Fiorentino and Pandini (2026)
printed bow-tie ("hourglass") cells flat, with walls of 4 mm in a sheet of 2 mm, and pulled them:
nine shapes as single cells between two stems, three of them also as five rows of 3 and 2 cells. Two
printers, two reinforcements: nylon filled with short glass fibres, laid along the contours
(``"short"``), and plain nylon with paths of continuous glass filament along the walls in ten of the
twenty layers (``"continuous"``). A camera followed marks at the corners and at the apexes of a
cell, the central one of the five rows. The article (doi:10.36922/MSAM026440109) is under CC BY; the
numbers below are the means and the standard deviations of three specimens of its Tables 5, 7
and 10.

**The cell** (:func:`bow_tie`). The drawing gives the width ``B`` between the axes of the side
walls, the angle ``alpha`` between the ligaments and the side walls, 10 mm between the axes of the
two apexes, radii of 1 mm at the inner corners and of 2 mm at the outer ones: the re-entrant cell of
:class:`~morphogen.models.auxetics.AuxeticLattice` with ribs ``l = B / (2 sin alpha)`` at ``alpha -
90`` degrees, side walls ``h = 10 + B / tan alpha`` and ``corner_radius`` 1 mm.

**The specimens** (:func:`specimen`). Whole cells between stems, held a few millimetres beyond the
corners as on the photographs (:data:`FREE_STEM`), meshed in plane stress
(:mod:`morphogen.homogenization.plane_specimens`).

**The marks** (:class:`Marks`, :data:`PHOTOGRAPHS`). The ratio between marks depends on where they
are: the corners of a cell turn, so that a mark a millimetre lower moves across by another amount.
The article says "at the corners"; its photographs show them about a millimetre inside the axes of
the walls, and the marks of the apexes about a millimetre outside. morphoGen's readings of these
photographs give the marks of six specimens, their scatter (:func:`mark_insets`), and the strains
of four of the specimens between their own marks.

**The filament** (:data:`LINING`, :func:`glass_filament`). The article prints the view of the slicer
for one cell: the axis of the path of filament runs 0.93 mm from the surface (eight readings, from
0.90 to 0.97 mm), behind one bead of nylon as wide as the nozzle, 0.4 mm. A path that starts there
is 1.06 mm wide. The volume of filament in its Table 2 would need paths half as wide again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from morphogen.homogenization.materials import Material
from morphogen.homogenization.plane_specimens import PlaneCell, SpecimenResponse
from morphogen.homogenization.unidirectional import composite_cylinders
from morphogen.mesh.triangles import TriMesh, section_mesh
from morphogen.models.auxetics import AuxeticLattice
from morphogen.models.ribs import lattice_ribs, rib_piece

if TYPE_CHECKING:
    from morphogen.laminates.plies import Ply

#: The source of the tests
SOURCE = (
    "L. Giorleo, A. Fiorentino, S. Pandini, Mechanical response of fused filament "
    "fabrication-printed auxetic metamaterials reinforced with short and continuous glass "
    "fibers, Mater. Sci. Addit. Manuf. (2026), doi:10.36922/MSAM026440109, CC BY"
)

#: The drawing (mm): the thickness of the walls and of the sheet, the distance between the axes
#: of the two apexes, the radius of the inner corners
WALL, SHEET, APEXES, CORNER_RADIUS = 4.0, 2.0, 10.0, 1.0
#: The free length of the stems beyond the axes of the corners (mm), read on the photographs
FREE_STEM = 6.3
#: The strains between the marks of the apexes over which the ratio of the tests is taken as
#: averaged: the interval that Fig. 5 shades for one specimen, on an axis named "apparent strain"
INTERVAL = (0.10, 0.25)
#: The specimens of a mean
REPEATS = 3
#: Young's moduli of the data sheets (MPa): nylon, glass filament, nylon with short fibres
DATA_SHEETS = {"nylon": 1700.0, "filament": 21000.0, "short": 7400.0}
#: The volume fraction of glass in the filament, and the constants of the glass
GLASS_FRACTION, GLASS_POISSON = 0.38, 0.22
#: The Poisson's ratio taken for the printed polymers (not measured)
POISSON = 0.35
#: The paths of filament along the walls (mm), from the view of the slicer (see the module): the
#: arguments of :class:`~morphogen.printing.lined_walls.Lining`
LINING = {"width": 1.06, "offset": 0.4, "share": 0.5}


@dataclass(frozen=True)
class CellTest:
    """The tests of a cell: the ``width`` ``B`` (mm) and the ``angle`` ``alpha`` (degrees), the
    ``reinforcement``, the maximum ``load`` (N), the ``stiffness`` between 0.1 and 0.5 mm (N/mm)
    and the ``ratio`` between the marks, each a mean and a standard deviation."""

    width: float
    angle: float
    reinforcement: str
    load: tuple[float, float]
    stiffness: tuple[float, float]
    ratio: tuple[float, float]

    @property
    def cell(self) -> tuple[float, float]:
        return self.width, self.angle


@dataclass(frozen=True)
class ComparedTest:
    """The tests of a cell, alone or in five rows (``rows`` 1 or 5): the ``reinforcement``
    (``"plain, crossed"``, nylon in crossed lines at 45 degrees, ``"plain, along"``, nylon along
    the contours, ``"continuous"`` or ``"short"``), the apparent modulus over that of the plain
    specimen printed alike (``gain``; None for the plain ones) and the ``ratio`` between the
    marks."""

    width: float
    angle: float
    rows: int
    reinforcement: str
    gain: tuple[float, float] | None
    ratio: tuple[float, float]

    @property
    def cell(self) -> tuple[float, float]:
        return self.width, self.angle


_CELLS = [(b, a) for b in (20.0, 30.0, 40.0) for a in (60.0, 70.0, 80.0)]

#: Table 5: the nine single cells with each reinforcement
SINGLE_CELLS = tuple(
    CellTest(*cell, name, *values)
    for name, rows in {
        "short": [
            ((239, 10.7), (216, 12.2), (-0.20, 0.008)),
            ((251, 10.9), (228, 10.8), (-0.10, 0.020)),
            ((229, 12.2), (209, 15.4), (-0.05, 0.011)),
            ((141, 15.6), (75, 6.7), (-0.17, 0.004)),
            ((136, 3.8), (76, 1.5), (-0.11, 0.008)),
            ((119, 16.1), (64, 9.2), (-0.04, 0.005)),
            ((74, 12.6), (30, 3.6), (-0.15, 0.010)),
            ((78, 12.7), (30, 3.9), (-0.09, 0.004)),
            ((83, 14.8), (34, 4.7), (-0.03, 0.000)),
        ],
        "continuous": [
            ((115, 9.0), (88, 1.5), (-0.24, 0.021)),
            ((119, 19.3), (89, 14.2), (-0.12, 0.019)),
            ((108, 27.0), (76, 16.7), (-0.07, 0.015)),
            ((45, 6.0), (25, 3.2), (-0.17, 0.007)),
            ((80, 3.8), (39, 1.8), (-0.10, 0.038)),
            ((62, 14.5), (26, 8.4), (-0.05, 0.013)),
            ((36, 4.4), (15, 1.0), (-0.16, 0.006)),
            ((41, 3.7), (15, 1.3), (-0.09, 0.016)),
            ((52, 0.9), (17, 0.5), (-0.05, 0.008)),
        ],
    }.items()
    for cell, values in zip(_CELLS, rows, strict=True)
)

#: The three cells tested alone and in five rows
THREE = ((20.0, 60.0), (30.0, 70.0), (40.0, 80.0))

#: Tables 7 and 10: these cells alone and in five rows, plain and reinforced
COMPARED = tuple(
    ComparedTest(*cell, rows, name, gain, ratio)
    for (rows, name), values in {
        (1, "plain, crossed"): [(None, (-0.23, 0.012)), (None, (-0.09, 0.020)),
                                (None, (-0.03, 0.003))],
        (1, "plain, along"): [(None, (-0.21, 0.014)), (None, (-0.09, 0.005)),
                              (None, (-0.03, 0.008))],
        (5, "plain, crossed"): [(None, (-0.25, 0.007)), (None, (-0.10, 0.003)),
                                (None, (-0.05, 0.004))],
        (5, "plain, along"): [(None, (-0.22, 0.060)), (None, (-0.11, 0.012)),
                              (None, (-0.06, 0.004))],
        (1, "continuous"): [((4.1, 0.08), (-0.25, 0.025)), ((5.0, 0.16), (-0.12, 0.020)),
                            ((4.4, 0.05), (-0.05, 0.015))],
        (1, "short"): [((3.0, 0.16), (-0.19, 0.008)), ((5.7, 0.15), (-0.11, 0.008)),
                       ((6.1, 0.24), (-0.03, 0.001))],
        (5, "continuous"): [((3.0, 0.11), (-0.20, 0.038)), ((3.3, 0.08), (-0.22, 0.010)),
                            ((3.4, 0.08), (-0.12, 0.027))],
        (5, "short"): [((2.3, 0.15), (-0.18, 0.012)), ((1.5, 0.06), (-0.21, 0.051)),
                       ((2.0, 0.20), (-0.09, 0.024))],
    }.items()
    for cell, (gain, ratio) in zip(THREE, values, strict=True)
)  # fmt: skip


def _axes(width: float, angle: float) -> tuple[float, float]:
    """Half the height between the axes of the corners, and half that between the apexes."""
    return 0.5 * (APEXES + width / math.tan(math.radians(angle))), 0.5 * APEXES


@dataclass(frozen=True)
class Marks:
    """The marks of the cells of a row, at rest (mm): on the ``upper`` and the ``lower`` corners,
    from left to right (one more than the cells; ``lower`` may be empty), on the apexes
    ``above`` and ``below`` (one for each cell)."""

    upper: np.ndarray
    lower: np.ndarray
    above: np.ndarray
    below: np.ndarray

    def __post_init__(self) -> None:
        for name in ("upper", "lower", "above", "below"):
            points = np.asarray(getattr(self, name), dtype=float).reshape(-1, 2)
            object.__setattr__(self, name, points)
        n = len(self.above)
        if len(self.below) != n or len(self.upper) != n + 1 or len(self.lower) not in (0, n + 1):
            raise ValueError("marks: one pair of apexes for each cell, and one corner more")

    def shifted(self, vector) -> Marks:
        """The marks moved by a ``vector``."""
        return Marks(*(p + np.asarray(vector, dtype=float)
                       for p in (self.upper, self.lower, self.above, self.below)))  # fmt: skip

    def inset(self, across: float, along: float, apexes: float) -> Marks:
        """The marks of a single cell, its corners moved inwards by ``across`` and ``along``, its
        apexes moved outwards by ``apexes`` (mm)."""
        if len(self.above) != 1:
            raise ValueError("inset: the marks of a single cell")
        side = np.array([[1.0], [-1.0]]) * [across, 0.0]
        up, out = np.array([0.0, along]), np.array([0.0, apexes])
        return Marks(self.upper + side - up, self.lower + side + up, self.above + out,
                     self.below - out)  # fmt: skip

    def strains(self, displacement) -> tuple[np.ndarray, np.ndarray]:
        """The strains of the lengths between the marks, ``across`` (from the first corner to
        the last, the mean of the two sides) and ``along`` (the mean over the cells), for a function
        that gives the ``displacement`` of points (..., n, 2)."""
        pairs = [p for p in (self.upper, self.lower) if len(p)]
        across = [_stretch(displacement, p[[0]], p[[-1]])[..., 0] for p in pairs]
        return np.mean(across, axis=0), _stretch(displacement, self.below, self.above).mean(axis=-1)


def _stretch(displacement, start, end) -> np.ndarray:
    """The relative elongations of the segments between points."""
    vector = end - start
    moved = vector + displacement(end) - displacement(start)
    return np.linalg.norm(moved, axis=-1) / np.linalg.norm(vector, axis=-1) - 1.0


@dataclass(frozen=True)
class Reading:
    """The strains read between the marks of a photographed specimen: ``across``, ``along`` and,
    in five rows, over one ``period`` of the lattice, with the standard uncertainty of the
    ``ratio`` (``error``) and of the ratio over a period (``period_error``)."""

    across: float
    along: float
    error: float
    period: float | None = None
    period_error: float = 0.0

    @property
    def ratio(self) -> float:
        return -self.across / self.along

    @property
    def period_ratio(self) -> float | None:
        return None if self.period is None else -self.across / self.period


@dataclass(frozen=True)
class Photograph:
    """A photographed specimen: its cell, its ``rows``, the ``figure`` of the article, its ``marks``
    at rest (mm, from the centre of the central cell, the second axis upwards) and the
    ``readings`` at half and at the whole of the test."""

    width: float
    angle: float
    rows: int
    figure: str
    marks: Marks
    readings: tuple[Reading, ...] = ()

    @property
    def cell(self) -> tuple[float, float]:
        return self.width, self.angle

    @property
    def insets(self) -> np.ndarray:
        """How far the marks of the central cell are from the axes of the walls: the corners
        inwards, across and along, and the apexes outwards (mm)."""
        m, middle = self.marks, len(self.marks.above) // 2
        half, apex = _axes(self.width, self.angle)
        corners = [p[middle + i] for p in (m.upper, m.lower) if len(p) for i in (0, 1)]
        x, y = np.abs(corners).mean(axis=0)
        reach = np.abs([m.above[middle, 1], m.below[middle, 1]]).mean()
        return np.array([0.5 * self.width - x, half - y, reach - apex])


#: morphoGen's readings of the photographs of the article: the centroids of the marks, the scale
#: from the outer width of the cells (B + 4 mm; 64 mm for a row of three). The marks at rest are
#: read to 0.1 mm or so; the uncertainties of the ratios join the scatter of 18 to 27 readings
#: (three colours, several thresholds) and the difference between two prints of one photograph. The
#: camera software of the second specimen shows two marks on the corners, not four.
PHOTOGRAPHS = (
    Photograph(20.0, 60.0, 1, "4B", Marks([(-8.95, 9.40), (9.22, 9.53)],
                                          [(-8.92, -9.21), (8.92, -8.88)],
                                          [(0.01, 6.64)], [(0.04, -6.64)])),
    Photograph(20.0, 60.0, 1, "4C", Marks([(-9.64, 9.93), (9.24, 10.43)], [],
                                          [(-0.11, 6.49)], [(-0.06, -6.52)])),
    Photograph(20.0, 60.0, 1, "15", Marks([(-8.82, 8.58), (9.27, 8.85)],
                                          [(-8.89, -9.26), (9.15, -9.76)],
                                          [(-0.21, 6.21)], [(-0.23, -6.21)]),
               (Reading(0.0291, 0.209, 0.008), Reading(-0.0794, 0.4235, 0.006))),
    Photograph(30.0, 70.0, 1, "15", Marks([(-14.25, 9.26), (13.93, 9.79)],
                                          [(-13.34, -9.06), (13.92, -8.84)],
                                          [(0.09, 5.97)], [(0.33, -5.97)]),
               (Reading(0.0165, 0.2484, 0.005), Reading(-0.0025, 0.4895, 0.004))),
    Photograph(40.0, 80.0, 1, "15", Marks([(-18.55, 7.44), (18.22, 8.48)],
                                          [(-18.02, -7.74), (18.83, -6.98)],
                                          [(-0.26, 5.69)], [(-0.09, -5.69)]),
               (Reading(0.0082, 0.2955, 0.004), Reading(0.0023, 0.6461, 0.002))),
    Photograph(20.0, 60.0, 5, "16",
               Marks([(-29.91, 8.43), (-10.22, 8.97), (9.53, 8.80), (29.69, 9.29)],
                     [(-29.81, -9.18), (-10.08, -8.66), (9.82, -8.78), (29.44, -8.54)],
                     [(-19.83, 6.46), (-0.10, 6.92), (19.60, 6.78)],
                     [(-19.87, -6.51), (0.10, -6.92), (20.12, -6.57)]),
               (Reading(0.0129, 0.1170, 0.008, 0.0605, 0.014),
                Reading(0.0164, 0.2055, 0.005, 0.1098, 0.005))),
)  # fmt: skip


def mark_insets() -> tuple[np.ndarray, np.ndarray]:
    """The mean and the standard deviation, over the photographed specimens, of the distances of
    their marks from the axes of the walls (:attr:`Photograph.insets`, mm)."""
    found = np.array([p.insets for p in PHOTOGRAPHS])
    return found.mean(axis=0), found.std(axis=0, ddof=1)


def bow_tie(width: float, angle: float, *, corner_radius: float = CORNER_RADIUS,
            wall: float = WALL) -> AuxeticLattice:  # fmt: skip
    """The lattice of the bow-tie cell of ``width`` ``B`` (mm) and ``angle`` ``alpha`` (degrees),
    its side walls along the second axis."""
    rib = 0.5 * width / math.sin(math.radians(angle))
    return AuxeticLattice(cell="re_entrant", rib_length=rib, angle=angle - 90.0,
                          length_ratio=2.0 * _axes(width, angle)[0] / rib, thickness=wall,
                          corner_radius=corner_radius)  # fmt: skip


@dataclass(frozen=True)
class BowTie:
    """A mesh of bow-tie cells (mm): the ``centre`` of its central cell, the ``period`` of the
    lattice along the pull and the ``marks`` of the central cell on the axes of the walls."""

    mesh: TriMesh
    centre: np.ndarray
    period: float
    marks: Marks

    def ratio(self, body, marks: Marks | None = None):
        """The Poisson's ratio between ``marks`` (default: on the axes of the walls) at small
        strains: for a response
        (:class:`~morphogen.homogenization.plane_specimens.SpecimenResponse`; in large
        displacements, at its first instant) or for a periodic cell pulled along its side walls
        (:class:`~morphogen.homogenization.plane_specimens.PlaneCell`)."""
        marks = self.marks if marks is None else marks
        if isinstance(body, PlaneCell):
            strain = np.linalg.solve(body.stiffness_tensor, [0.0, 1.0, 0.0])
            strain *= 1e-6 / strain[1]
            across, along = marks.strains(lambda p: body.displacement(p, strain))
        else:
            scale = 1.0 if body.large else 1e-6 / max(np.abs(body.elongations).max(), 1e-300)
            across, along = (e[0] for e in marks.strains(lambda p: scale * body.displacement(p)))
        return float(-across / along)

    def ratio_at(self, response: SpecimenResponse, strain, marks: Marks | None = None):
        """The ratio between ``marks`` when their strain along the pull is ``strain`` (a number or
        a sequence), interpolated between the instants of the response."""
        across, along = (self.marks if marks is None else marks).strains(response.displacement)
        return _at(strain, along, -across / along)

    def period_ratio_at(self, response: SpecimenResponse, strain, marks: Marks):
        """The strain across between ``marks`` over the strain of one period of the lattice, when
        the latter is ``strain``: the marks and their images in the rows above and below."""
        up = np.array([0.0, self.period])
        across, _ = marks.strains(response.displacement)
        images = [_stretch(response.displacement, marks.lower, marks.lower + up),
                  _stretch(response.displacement, marks.upper - up, marks.upper)]  # fmt: skip
        along = np.concatenate(images, axis=-1).mean(axis=-1)
        return _at(strain, along, -across / along)

    def interval_ratio(self, response: SpecimenResponse, marks: Marks | None = None,
                       interval=INTERVAL) -> float:  # fmt: skip
        """The mean ratio between ``marks`` over an ``interval`` of their strain along the pull, as
        the tests average it."""
        return float(np.mean(self.ratio_at(response, np.linspace(*interval, 61), marks)))


def _at(strain, along, values):
    """The ``values`` where the strain ``along`` is ``strain``."""
    order = np.argsort(along)
    if np.min(strain) < along[order[0]] or np.max(strain) > along[order[-1]]:
        raise ValueError(f"the response covers strains of {along.min():.3g} to {along.max():.3g}")
    found = np.interp(strain, along[order], values[order])
    return float(found) if np.ndim(strain) == 0 else found


def _on_axes(lattice: AuxeticLattice, width: float, angle: float) -> tuple[np.ndarray, Marks]:
    """The centre of a cell of the lattice, and its marks on the axes of the walls."""
    centre = np.array([0.75, 0.25]) * lattice.period
    half, apex = _axes(width, angle)
    b = 0.5 * width
    marks = Marks([(-b, half), (b, half)], [(-b, -half), (b, -half)], [(0, apex)], [(0, -apex)])
    return centre, marks.shifted(centre)


def specimen(width: float, angle: float, *, rows: int = 1, columns: int = 1,
             size: float | None = None, corner_radius: float = CORNER_RADIUS, wall: float = WALL,
             free: float = FREE_STEM) -> BowTie:  # fmt: skip
    """The specimen of ``rows`` of bow-tie cells (1, or 5, 9...: rows of ``columns`` and
    ``columns - 1`` cells in turn, the central one of ``columns``, an odd number), its stems held
    ``free`` mm beyond the corners, meshed at ``size`` (mm; default: a fifth of the walls)."""
    if rows % 4 != 1 or columns % 2 != 1 or (rows > 1 and columns < 3):
        raise ValueError("specimen: 1, 5, 9... rows of an odd number of cells (3 at least in "
                         "several rows)")  # fmt: skip
    lattice = bow_tie(width, angle, corner_radius=corner_radius, wall=wall)
    centre, marks = _on_axes(lattice, width, angle)
    along = 0.25 * (rows - 1) * lattice.period[1] + _axes(width, angle)[0] + free
    half = np.array([0.5 * columns * width, along])
    window = {"lower": centre - half, "upper": centre + half}
    piece = rib_piece(lattice_ribs(lattice, **window), wall, corner_radius=corner_radius,
                      depth=SHEET, **window)  # fmt: skip
    mesh = section_mesh(piece, size=wall / 5.0 if size is None else size, phases="solid",
                        order=2)  # fmt: skip
    return BowTie(mesh, centre, float(lattice.period[1]), marks)


def periodic_cell(width: float, angle: float, *, size: float | None = None,
                  corner_radius: float = CORNER_RADIUS, wall: float = WALL) -> BowTie:  # fmt: skip
    """The periodic cell of the lattice of the bow-tie cells, with the same marks."""
    lattice = bow_tie(width, angle, corner_radius=corner_radius, wall=wall)
    micro = lattice.generate(lattice.cell_domain(1, thickness=SHEET), seed=0)
    mesh = section_mesh(micro, size=wall / 5.0 if size is None else size, phases="solid", order=2)
    centre, marks = _on_axes(lattice, width, angle)
    return BowTie(mesh, centre, float(lattice.period[1]), marks)


def glass_filament(young: float = DATA_SHEETS["filament"], matrix: float = 350.0) -> Ply:
    """The filament of continuous glass: ``young`` along its fibres (MPa, that of the data sheet),
    its other constants those of composite cylinders of its glass in a polymer of modulus
    ``matrix`` (:func:`~morphogen.homogenization.unidirectional.composite_cylinders`)."""
    from morphogen.laminates.plies import Ply

    glass = (young - (1.0 - GLASS_FRACTION) * matrix) / GLASS_FRACTION
    fibre, polymer = (Material(young=young_, poisson=nu)
                      for young_, nu in ((glass, GLASS_POISSON), (matrix, POISSON)))  # fmt: skip
    c = composite_cylinders(fibre, polymer, GLASS_FRACTION).constants()
    return Ply.orthotropic("glass filament", E1=young, E2=c["young_transverse"],
                           G12=c["shear_axial"], nu12=c["poisson_axial"], thickness=0.1,
                           density=1600.0, source=SOURCE)  # fmt: skip


__all__ = ["COMPARED", "CORNER_RADIUS", "DATA_SHEETS", "INTERVAL", "LINING", "PHOTOGRAPHS",
           "SINGLE_CELLS", "SOURCE", "THREE", "BowTie", "CellTest", "ComparedTest", "Marks",
           "Photograph", "Reading", "bow_tie", "glass_filament", "mark_insets", "periodic_cell",
           "specimen"]  # fmt: skip
