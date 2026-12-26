"""Bars printed with gaps between their beads: the tests of Forés-Garriga et al. (2020) on
ULTEM 9085, and the stiffness that :mod:`morphogen.models.beads` predicts for them.

Forés-Garriga, Pérez, Gómez-Gras and Reyes (2020) printed bars of a polyetherimide by material
extrusion in six orientations, solid (rasters at 0, 90 and ±45 degrees) and sparse (±45 degrees
with air gaps of 0.25, 0.50 and 0.75 mm between the rasters), all with one contour, and tested
them in tension (ASTM D638), bending (D790) and shear (D5379). Their moduli
are transcribed here (:data:`PAPER`), and the weights, dimensions and records of one bar of
each kind are in the data they published:

* A. Forés-Garriga, M. A. Pérez, G. Gómez-Gras and G. Reyes, *Role of infill parameters on the
  mechanical performance and weight reduction of PEI Ultem processed by FFF*, Materials &
  Design 193, 108810 (2020), doi:10.1016/j.matdes.2020.108810;
* the data: Mendeley Data, doi:10.17632/xw37dn4549.1, CC BY 4.0. The site gives its files to
  browsers only: download the three archives by hand (:data:`FILES`) into a folder, under any
  name; :func:`coupons` finds them there by their SHA-256 sums and reads them in place.

*The numbering of the solid bars.* In the archive of the tension tests, the records of the
extensometers of the solid bars carry a number two above that of their bar: the record 3 has
as many samples as the test 1, the record 18 as the test 16, and the workbook gives the
gauge lengths of the bars 1, 3, 4, 6, 7, 9, 10, 11, 13 and 16, those of the records 3 to 18 less
two. :func:`coupons` pairs them so: the moduli of the ten bars then lie between 2.1 and 2.5 GPa,
where the numbers taken as they stand scatter them from 1.8 to 2.6 GPa.

*The model.* :func:`bar_section` traces a period of the gauge length of a bar with
:func:`morphogen.printing.toolpath` (one perimeter, the rasters of the pitch of the bar, their
turns beside the perimeter: ``overlap=0``) and lays its beads
(:func:`morphogen.printing.printed_solid`), the thin gaps beside their contacts kept
(:func:`morphogen.homogenization.gaps.gap_sample`); :func:`pull` stretches it along the bar, its
sides free. Three numbers come from elsewhere: the density of the resin (:data:`DENSITY`) and the
weights of the solid bars give the rounding of the beads (:data:`ROUNDING`), and the modulus of
the bars whose rasters follow the load that of the beads (:func:`bead_modulus`). The sparse
bars take no part in them.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.validation.alsi_foam import read_xlsx

DOI = "10.1016/j.matdes.2020.108810"
DATA_DOI = "10.17632/xw37dn4549.1"
#: The archives of the data: their size (bytes) and SHA-256 sum
FILES = {
    "D638": (223734, "2a2389015b2df3ad3a7e4d9bbc846cd8c3eb15dbb9ee9981b7bea12ff2b62a24"),
    "D790": (239593, "a984df9f3ed4e2428ca660e4d6c9046a837329247baad32821bc2a286ec8bb1a"),
    "D5379": (217378, "76e16a2f16bd0b24c4fa40eaed02de0da29c6b26f24874687aaa9cc40a299727"),
}
#: The width of the beads and the height of the layers, mm
WIDTH, LAYER = 0.508, 0.254
#: The sections of the bars, mm: width and thickness (nominal)
SECTIONS = {"D638": (6.0, 4.0), "D790": (10.0, 4.0)}
#: The length and the span of the bars tested in bending, mm
LENGTH, SPAN = 127.0, 64.0
#: The air gaps of the sparse bars, mm (0: solid)
GAPS = (0.25, 0.50, 0.75)
#: The density of the resin, g/cm3 (the technical data sheet of ULTEM 9085, ISO 1183)
DENSITY = 1.34
#: The Poisson's ratio of the beads: the mean of those of the solid bars pulled along x
POISSON = 0.36
#: The rounding of the beads that gives the solid bars their weights (theory notes)
ROUNDING = 0.5
#: The mean moduli and standard deviations of the paper, MPa (its tables 2 and 3): the Young's
#: moduli in tension along x (EX), y and z, in bending of the bars lying flat (X-Flat) and on
#: their edge along x, and upright (Z-Edge), and the shear moduli; by raster of the solid bars
#: and by air gap (mm) of the sparse bars at ±45 degrees
PAPER = {
    "0": {"EX": (2242, 79), "EY": (2069, 168), "EZ": (1935, 67), "flat": (2260, 7),
          "edge": (2360, 10), "upright": (1950, 49), "GXY": (529, 41), "GXZ": (652, 47),
          "GYZ": (629, 29)},
    "90": {"EX": (2100, 160), "EY": (2113, 74), "EZ": (1879, 133), "flat": (1847, 16),
           "edge": (2112, 10), "upright": (2073, 7), "GXY": (551, 76), "GXZ": (646, 84),
           "GYZ": (566, 44)},
    "45": {"EX": (2092, 108), "EY": (2150, 198), "EZ": (2126, 61), "flat": (1942, 3),
           "edge": (2299, 13), "upright": (1979, 22), "GXY": (630, 81), "GXZ": (737, 92),
           "GYZ": (745, 89)},
    0.25: {"EX": (978, 48), "EZ": (1612, 159), "flat": (726, 11), "edge": (1809, 143),
           "upright": (1809, 22), "GXY": (452, 18), "GXZ": (403, 35), "GYZ": (397, 38)},
    0.50: {"EX": (969, 119), "EZ": (1329, 65), "flat": (487, 4), "edge": (1788, 12),
           "upright": (1512, 30), "GXY": (310, 10), "GXZ": (284, 12), "GYZ": (291, 31)},
    0.75: {"EX": (870, 183), "EZ": (1056, 73), "flat": (468, 4), "edge": (1548, 57),
           "upright": (1554, 16), "GXZ": (266, 45), "GYZ": (260, 20)},
}  # fmt: skip

_LABEL = re.compile(r"\s*([XYZ])\s*-\s*(Flat|Edge)\s*-\s*(.*)", re.IGNORECASE)


# -- the tests -------------------------------------------------------------------------------


@dataclass
class Coupon:
    """One bar: the ``test`` (D638, D790 or D5379), its number, the axis of its length
    (``axis``: X, Y or Z, z the direction of build), its ``side`` (flat or edge), its
    ``raster`` (``"0"``, ``"90"`` or ``"45"``) and air ``gap`` (mm, 0 for the solid ones), its
    measured ``width`` and ``thickness`` (mm) and ``weight`` (g); its ``force`` (N) against its
    ``travel`` (mm; not given in shear); in tension, the ``strain`` along and across the bar
    given by the extensometers and the ``strain_force`` at the same samples (None when the data
    hold none)."""

    test: str
    number: int
    axis: str
    side: str
    raster: str
    gap: float
    width: float
    thickness: float
    weight: float
    force: np.ndarray = field(repr=False)
    travel: np.ndarray | None = field(repr=False, default=None)
    strain: np.ndarray | None = field(repr=False, default=None)
    strain_force: np.ndarray | None = field(repr=False, default=None)

    @property
    def orientation(self) -> str:
        """``flat`` or ``edge`` for the bars built lying, ``upright`` along z."""
        return "upright" if self.axis == "Z" else self.side

    def modulus(self, window=None) -> float:
        """The Young's modulus, MPa. In tension: the slope of the force over the nominal
        section against the strain of the extensometer, from 0.05 to 0.25 % (``window``). In
        bending: that of the force against the travel, ``L^3 m / (4 b d^3)`` with the measured
        section, for strains of the outer fibre from 0.2 to 0.8 %."""
        if self.test == "D638":
            if self.strain is None:
                raise ValueError(f"the data hold no strain for the bar {self.number}")
            lo, hi = window or (5e-4, 2.5e-3)
            width, thickness = SECTIONS["D638"]
            x, y = self.strain[:, 0], self.strain_force / (width * thickness)
            return _slope(x, y, lo, hi)
        if self.test == "D790":
            lo, hi = window or (2e-3, 8e-3)
            b, d = self.width, self.thickness
            fibre = 6.0 * d / SPAN**2
            return (
                _slope(self.travel * fibre, self.force, lo, hi) * fibre * SPAN**3 / (4 * b * d**3)
            )
        raise ValueError("modulus: of the bars in tension and in bending")


def _slope(x, y, lo: float, hi: float) -> float:
    within = np.flatnonzero((x >= lo) & (x <= hi))
    within = within[within < np.argmax(y)]
    if len(within) < 5:
        raise ValueError("too few samples in the window")
    return float(np.polyfit(x[within], y[within], 1)[0])


def _numbers(data: bytes) -> np.ndarray:
    rows = []
    text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "latin-1")
    for line in text.splitlines():
        try:
            row = [float(v) for v in line.replace(",", ".").split()]
        except ValueError:
            continue
        if row:
            rows.append(row)
    size = max(len(r) for r in rows)
    return np.array([r for r in rows if len(r) == size])


def archives(directory) -> dict[str, Path]:
    """The archives of the data in a folder, found by their SHA-256 sums whatever their
    names: ``{"D638": path, ...}``, those there."""
    sums = {sha: name for name, (_, sha) in FILES.items()}
    sizes = {size for size, _ in FILES.values()}
    out = {}
    for path in sorted(Path(directory).glob("*.zip")):
        if path.stat().st_size in sizes:
            name = sums.get(hashlib.sha256(path.read_bytes()).hexdigest())
            if name:
                out[name] = path
    return out


def coupons(directory, test: str = "D638") -> list[Coupon]:
    """The bars of a test (``D638``, ``D790`` or ``D5379``), read in the archive that a folder
    holds (:func:`archives`)."""
    if test not in FILES:
        raise ValueError(f"test: one of {', '.join(FILES)}")
    found = archives(directory)
    if test not in found:
        raise FileNotFoundError(
            f"{directory}: no archive of the tests {test} (SHA-256 {FILES[test][1][:12]}...): "
            f"download it in a browser from https://doi.org/{DATA_DOI}"
        )
    out = []
    with zipfile.ZipFile(found[test]) as archive:
        names = [n for n in archive.namelist() if "__MACOSX" not in n]

        def member(infill: str, end: str) -> bytes | None:
            hits = [n for n in names if f"{infill} configurations/" in n and n.endswith(end)]
            return archive.read(hits[0]) if hits else None

        for infill in ("Solid", "Sparse"):
            book = read_xlsx(io.BytesIO(member(infill, "/SpecimenData.xlsx")))
            for row in next(iter(book.values()))[1:]:
                if not row or not isinstance(row[0], (int, float)):
                    continue
                number, (axis, side, rest) = int(row[0]), _LABEL.match(row[1]).groups()
                record = _numbers(member(infill, f"Test data/{number}.txt"))
                sparse = infill == "Sparse"
                bar = Coupon(
                    test, number, axis.upper(), side.lower(),
                    "45" if sparse or "45" in rest else "90" if rest.startswith("90") else "0",
                    float(rest.split()[0]) if sparse else 0.0,
                    float(row[2]), float(row[3]), float(row[8]), record[:, 0],
                    record[:, 1] if record.shape[1] > 1 else None)  # fmt: skip
                if test == "D638" and not isinstance(row[9], str) and row[9] is not None:
                    ends = (f"DIC post-process/{number}.txt",) if sparse else tuple(
                        f"DIC post-process/{number + 2}{s}.txt" for s in "DE")  # fmt: skip
                    data = next((d for d in (member(infill, e) for e in ends) if d), None)
                    if data is not None:
                        moved = _numbers(data)
                        n = min(len(moved), len(record))
                        bar.strain = moved[:n] / np.array([row[9], row[10]], dtype=float)
                        bar.strain_force = record[:n, 0]
                out.append(bar)
    return out


# -- the model -------------------------------------------------------------------------------


def bar_section(orientation: str, gap: float, *, size=(6.0, 4.0), voxels: int = 8,
                rounding: float = ROUNDING, overlap: float = 0.0, poisson: float = POISSON,
                bonded_width: float | None = None,
                bonded_height: float | None = None):  # fmt: skip
    """A period of the gauge length of a bar at ±45 degrees, printed and voxelized, ``voxels``
    across the height of a layer: its sample (the arguments of ``homogenize`` that
    :func:`~morphogen.homogenization.gaps.gap_sample` gives, for beads of unit modulus: the
    image, 0 in the void, and its materials), the axis of the bar, and the nominal section of
    the image across it (mm2).

    ``orientation``: ``flat`` (the width ``size[0]`` in the plane of the layers, the thickness
    along the build), ``edge`` (the reverse) or ``upright`` (the bar along the build, its
    contour around the whole section). ``bonded_width`` and ``bonded_height`` (mm): the bonds
    of the beads with those of the next layers and of the same layer, by default along their
    flats (:mod:`morphogen.models.beads`). The bars built lying are periodic along the build, two
    layers of their stack: their upper and lower faces are left out."""
    from morphogen.domain import Domain
    from morphogen.homogenization.gaps import gap_sample
    from morphogen.homogenization.materials import VOID, Material
    from morphogen.image import VoxelImage
    from morphogen.printing import get_process, printed_solid, toolpath

    if orientation not in ("flat", "edge", "upright"):
        raise ValueError("orientation: flat, edge or upright")
    width, thickness = (float(v) for v in size)
    pitch = WIDTH + float(gap)
    upright = orientation == "upright"
    period = 2.0 * math.sqrt(2.0) * pitch  # two lines along the bar: their turns alternate
    across = width if orientation == "flat" else thickness
    plan = (width, thickness) if upright else (9.0 * period, across)
    # the outline of the bar, on a grid of a tenth of a bead
    n = [max(1, round(10.0 * v / WIDTH)) for v in plan]
    outline = VoxelImage(np.ones((*n, 1), np.uint8), origin=(0.0, 0.0, 0.0),
                         spacing=(plan[0] / n[0], plan[1] / n[1], 2.0 * LAYER))  # fmt: skip
    path = toolpath(outline, get_process("mex"), unit="mm", layer=LAYER, hatch=WIDTH, perimeters=1,
                    infill=WIDTH / pitch, overlap=overlap)  # fmt: skip
    h = LAYER / voxels
    if upright:
        lower, extent = (-2 * h, -2 * h), (width + 4 * h, thickness + 4 * h)
    else:
        lower, extent = (4.0 * period, -2 * h), (period, across + 4 * h)
    domain = Domain(size=(*extent, 2.0 * LAYER), origin=(*lower, 0.0), periodic=True, unit="mm")
    shape = (max(1, round(extent[0] / h)), max(1, round(extent[1] / h)), 2 * voxels)
    beads = printed_solid(path, domain=domain, rounding=rounding, bonded_width=bonded_width,
                          bonded_height=bonded_height)  # fmt: skip
    sample = gap_sample(beads, {0: VOID, 1: Material(young=1.0, poisson=poisson)}, shape)
    axis, area = (2, width * thickness) if upright else (0, across * 2.0 * LAYER)
    return sample, axis, area


def solid_fraction(sample: dict, axis: int, area: float) -> float:
    """The volume of the beads over that of the nominal bar (:func:`bar_section`), less the gaps
    thinner than the voxels."""
    image = sample["sample"]
    kept = np.ones(256)
    kept[0] = 0.0
    for phase, share in image.metadata.get("gap_shares", {}).items():
        kept[int(phase)] = share
    return float(np.mean(kept[image.data]) * np.prod(image.size) / image.size[axis] / area)


def pull(sample: dict, axis: int, area: float, *, tol: float = 1e-3) -> dict:
    """The moduli of a bar (:func:`bar_section`) over that of its beads, its sides free, over
    its nominal section: ``tension``, the mean stress along it under a unit stretch; and
    ``bending`` across the plane of the layers, ``int s y^2 dA / (b d^3 / 12)`` of the same
    stresses ``s`` along the bar, whose fibres then each keep the stiffness they have in
    tension: the bending of the bars on their edge and upright. The thickness of the bars lying
    flat is that of the build, along which the stress is uniform: they bend with their modulus
    in ``tension``."""
    from morphogen.homogenization.apparent import homogenize
    from morphogen.homogenization.core import Loading

    image = sample["sample"]
    along = [k == axis for k in range(6)]
    load = Loading("mixed", tuple(float(a) for a in along), tuple(along))
    solved = homogenize(**sample, properties=(), loadings={"pull": load}, tol=tol, fields=True)
    solved = solved["pull.periodic"]
    section = float(np.prod(image.size)) / image.size[axis]
    out = {"tension": float(solved.components()[f"S{axis + 1}{axis + 1}"]) * section / area}
    stress = np.nan_to_num(solved.solution.fields["stress"])  # no stress in the void
    stress = stress.reshape(-1, 6)[:, axis].reshape(image.shape)
    profile = stress.mean(axis=(0, 2))  # across the bar, along y: its thickness in the plane
    y = (np.arange(len(profile)) + 0.5) * image.spacing[1] - 0.5 * image.size[1]
    d = image.size[1] - 4.0 * image.spacing[2]  # less the margins of void
    b = area / d
    out["bending"] = float(np.sum(profile * y**2) * image.spacing[1] * section / image.size[1]
                           / (b * d**3 / 12.0))  # fmt: skip
    return out


def bead_modulus(modulus: float = PAPER["0"]["EX"][0], rounding: float = ROUNDING) -> float:
    """The Young's modulus of the beads from that of the solid bars whose rasters follow the
    load: the beads share it, so that their modulus is that of the bar over their fraction of
    its section."""
    from morphogen.models.beads import bead_area

    return float(modulus) * WIDTH * LAYER / float(bead_area(WIDTH, LAYER, rounding))
