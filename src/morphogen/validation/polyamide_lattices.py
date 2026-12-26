"""Lattices of laser-sintered polyamide 12, their single cells and their struts, pulled and
crushed: the tests of Cobian et al. (2024) on the effect of the size of the struts.

The cell is the cubic-diagonal one: struts along the edges of a cube and along its body
diagonals, seven diameters long along an edge, between two plates. Single cells were made with
struts of 0.5, 0.7, 1.0, 1.5 and 5.0 mm, the same shape at five sizes, and lattices of 10 x 10 x
10 cells with struts of 0.5 and 1.0 mm (EOS Formiga P100, powder PA2200 of 55 µm, layers of
0.1 mm). A solid that knows no length would give all of them one modulus; the single cells were
the softer the thinner their struts, four times from the largest to the smallest.

:data:`CELLS`, :data:`LATTICES` and :data:`STRUT_DIAMETERS` hold the measures and the
computations of the paper, with their tables. The record of its data (Zenodo 13747315, CC BY
4.0) also holds 230 tensions of single struts of 0.5 to 1.5 mm, printed flat (``H``), oblique
(``T``) and upright (``V``), that the paper mentions but does not report. :func:`pa12_tests`
gives what morphoGen measured on them, :func:`fetch` downloads the record,
:func:`read_tests` reads its curves and :func:`prepare_tests` measures them again.

**The measures.** The stresses are the loads over the nominal sections. The modulus of a strut is
the least squares slope of its curve between 15 and 40 % of its peak, over its length of 5 mm;
the extension is that of the crosshead, so that the ends of the specimen and the machine count in
it. Compressions start with the seating of the specimen: the modulus of a cell and of a lattice is
the steepest slope over 1 % of strain below 8 %, over the clear height between its plates, one
diameter thick each (the gauge length that the files of the largest cells give). It is within 13 %
of the moduli of the paper. The strength is the largest stress (below 12 % of strain in
compression), which owes nothing to the extension.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import math
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath

import numpy as np

SOURCES = (
    "L. Cobian, E. Maire, J. Adrien, U. Freitas, J. P. Fernandez-Blazquez, M. A. Monclus, "
    "J. Segurado (2024), Effect of sample dimensions on the stiffness of PA12 lattice materials "
    "fabricated using powder bed fusion, Additive Manufacturing 93, 104382, "
    "doi:10.1016/j.addma.2024.104382",
    "L. Cobian (2024), Data of the paper, Zenodo, doi:10.5281/zenodo.13747315, CC BY 4.0",
)
#: The cell, in units of its edge: its body diagonals (from the corners to the centre) and its
#: edges
CUBIC_DIAGONAL = [[*c, 0.5, 0.5, 0.5] for c in itertools.product((0, 1), repeat=3)] + [
    [0, 0, 0, *axis] for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
]
#: The Young's modulus of the bulk (MPa) and the Poisson's ratio that the paper computes with
BULK = {"young": 1590.0, "poisson": 0.4}
#: The strain rate of the tests of the cells and of the lattices (1/s)
RATE = 1.5e-3
#: The single cells by the diameter of their struts (mm; the sides of the cells of 0.7 are
#: those of struts of 0.75): the side and the height (mm, table 1), the modulus and the
#: strength measured and their standard deviations (MPa, table 3), and the moduli computed with
#: the bulk polymer on the design and on the tomography of a cell, and the modulus of the
#: polymer that would give the measure (MPa, table 7)
CELLS = {
    0.5: {"side": 4.02, "height": 4.54, "modulus": 21.0, "modulus_sd": 2.0, "strength": 1.42,
          "design": 85.15, "tomography": 79.15, "fitted": 410.0},
    0.7: {"side": 6.03, "height": 6.80, "modulus": 29.0, "modulus_sd": 0.8, "strength": 1.69,
          "design": 85.15, "tomography": 80.35, "fitted": 580.0},
    1.0: {"side": 8.04, "height": 9.07, "modulus": 28.8, "modulus_sd": 0.6, "strength": 1.58,
          "design": 85.15, "tomography": 76.51, "fitted": 600.0},
    1.5: {"side": 12.05, "height": 13.61, "modulus": 44.1, "modulus_sd": 0.5, "strength": 2.60,
          "design": 85.15, "tomography": 91.46, "fitted": 820.0},
    5.0: {"side": 38.80, "height": 43.80, "modulus": 84.0, "modulus_sd": 4.0, "strength": 3.0,
          "design": 85.15},
}  # fmt: skip
#: The lattices of 10 x 10 x 10 cells: the side (mm), the modulus measured and that computed by
#: finite elements with the bulk polymer (MPa)
LATTICES = {
    0.5: {"side": 36.0, "modulus": 36.0, "computed": 47.95},
    1.0: {"side": 71.0, "modulus": 36.0, "computed": 47.95},
}
#: The diameters of single struts on their tomographies, by the nominal one (mm, table 4): flat,
#: oblique and upright
STRUT_DIAMETERS = {
    0.7: {"H": 0.82, "T": 0.70, "V": 0.75},
    1.0: {"H": 1.06, "T": 0.98, "V": 0.98},
    1.5: {"H": 1.50, "T": 1.41, "V": 1.49},
}
#: The porosity of the struts and the diameter of their pores (mm)
POROSITY, PORE = 0.03, 0.032

_FILE = "2024_ADDMA_SampleDim_PA12.zip"
_MD5 = "3df80f6a35d49b78805833ed531918e1"
_URL = "https://zenodo.org/api/records/13747315/files/{}/content"
_AGENT = {"User-Agent": "morphogen"}
#: The length of the struts between their fillets (mm)
STRUT_LENGTH = 5.0
#: The part of the peak stress over which a modulus is measured
_WINDOW = (0.15, 0.40)


@dataclass(frozen=True)
class Test:
    """One test of the record: its ``name``, its ``kind`` (``strut``, ``cell`` or ``lattice``),
    the ``diameter`` of its struts (mm), the ``direction`` of a strut (H, T or V), the strain
    ``rate`` (1/s), the ``modulus`` and the ``strength`` (MPa) and the strain at the largest
    stress (``strain``)."""

    __test__ = False  # not a class of tests

    name: str
    kind: str
    diameter: float
    direction: str
    rate: float
    modulus: float
    strength: float
    strain: float


def measure(strain, stress) -> tuple[float, float, float]:
    """The modulus, the strength and the strain at the largest stress of a curve (see the
    module)."""
    e, s = np.asarray(strain, dtype=float), np.asarray(stress, dtype=float)
    top = int(np.argmax(s))
    low, high = _WINDOW[0] * s[top], _WINDOW[1] * s[top]
    rising = np.arange(top + 1)
    start = rising[s[: top + 1] < low].max(initial=-1) + 1  # after its last crossing
    inside = rising[start:][s[start : top + 1] <= high]
    if len(inside) < 3:  # a fast test: the points on both sides
        inside = np.arange(max(start - 1, 0), min(start + 3, top + 1))
    return float(np.polyfit(e[inside], s[inside], 1)[0]), float(s[top]), float(e[top])


def steepest(strain, stress, *, width: float = 0.01, below: float = 0.08) -> float:
    """The steepest least squares slope of a curve over a ``width`` of strain ``below`` a
    strain."""
    e, s = np.asarray(strain, dtype=float), np.asarray(stress, dtype=float)
    best = 0.0
    for start in np.arange(0.0, below - width + 1e-9, 0.1 * width):
        inside = (e >= start) & (e <= start + width)
        if inside.sum() >= 4 and np.ptp(e[inside]) > 0.6 * width:
            best = max(best, float(np.polyfit(e[inside], s[inside], 1)[0]))
    return best


def _number(text: str) -> float:
    return float(re.search(r"\d+(?:[.p]\d+)?(?:E-?\d+)?", text).group().replace("p", "."))


def _curve(text: str) -> tuple[np.ndarray, dict]:
    """The rows time, extension, load of a file, and the lengths of its heading."""
    rows, sizes = [], {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("\t")]
        name = re.match(r"(Diameter|Thickness|Width|Height)", cells[0])
        if name:  # the number stands in the cell of the name, or in the next one
            found = re.search(r"([\d.]+)\s*$", " ".join(cells[:2]))
            if found:
                sizes.setdefault(name.group(1).lower(), []).append(float(found.group(1)))
            continue
        try:
            rows.append([float(c.replace(",", ".")) for c in cells[:3]])
        except ValueError:
            continue
    return np.array([r for r in rows if len(r) == 3]), sizes


def read_tests(archive) -> list[Test]:
    """The tests of the ``archive`` of the record (its path, or its bytes): the tensions of the
    struts, the compressions of the cells and of the lattices (see the module)."""
    if isinstance(archive, (bytes, bytearray)):
        archive = io.BytesIO(archive)
    out = []
    with zipfile.ZipFile(archive) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            path = PurePosixPath(info.filename)
            if path.suffix != ".csv" or path.name.startswith("."):
                continue
            where = str(path)
            if "Strut_tensile_tests" in where:
                kind, folder = "strut", path.parts[-3]
                direction = re.search(r"\d([HTV])", path.name).group(1)
                rate = _number(path.parts[-2])
            elif "/Fig5a/" in where or "/Fig5b/" in where:
                kind = "cell" if "/Fig5a/" in where else "lattice"
                folder, direction, rate = path.parts[-2], "", RATE
            else:
                continue
            diameter = _number(folder)
            rows, sizes = _curve(z.read(info).decode("latin-1"))
            if len(rows) < 8:
                continue
            if kind == "strut":
                stress = rows[:, 2] / (0.25 * math.pi * diameter**2)
                values = measure(rows[:, 1] / STRUT_LENGTH, stress)
            else:
                across = sizes["thickness"] + sizes.get("width", [])
                stress = rows[:, 2] / (across[0] * across[1])
                strain = rows[:, 1] / (sizes["height"][0] - 2.0 * diameter)
                early = strain < 0.12
                top = int(np.argmax(np.where(early, stress, 0.0)))
                values = steepest(strain, stress), float(stress[top]), float(strain[top])
            out.append(
                Test(path.stem.replace("_PA12", ""), kind, diameter, direction, rate, *values)
            )
    return out


def cell_image(per_diameter: int = 8, *, margin: int = 2):
    """The specimen of a single cell as designed, whatever its size, for the FFT solver: a
    :class:`~morphogen.image.VoxelImage` of ``per_diameter`` voxels across a strut, lengths in
    diameters. The nodes of the cell are 7 diameters apart; its two plates, one diameter thick,
    stand outside its lowest and highest nodes, across the 8 diameters of its side, with
    ``margin`` empty voxels around. Periodic along the load, so that plate bears on plate."""
    from morphogen.image import VoxelImage

    h, edge = 1.0 / per_diameter, 7.0
    x = (np.arange(8 * per_diameter + 2 * margin) - margin + 0.5) * h - 0.5
    z = (np.arange(9 * per_diameter) + 0.5) * h - 1.0
    points = np.stack(np.meshgrid(x, x, z, indexing="ij"), axis=-1)
    outside = (points[..., 2] < 0.0) | (points[..., 2] > edge)
    solid = outside & np.all(np.abs(points[..., :2] - 0.5 * edge) < 0.5 * edge + 0.5, axis=-1)
    corners = np.array(list(itertools.product((0.0, edge), repeat=3)))
    for a, b in itertools.combinations(corners, 2):
        if np.count_nonzero(a != b) == 2:  # the diagonal of a face
            continue
        v = b - a
        s = np.clip((points - a) @ v / (v @ v), 0.0, 1.0)
        solid |= np.linalg.norm(points - a - s[..., None] * v, axis=-1) <= 0.5
    return VoxelImage(solid.astype(np.uint8), spacing=(h, h, h))


def fetch(directory, *, timeout: float = 120.0) -> Path:
    """Download the archive of the record (3 MB) from Zenodo into ``directory``, checked
    against its MD5 sum (kept when it is there already); its path."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / _FILE

    def good(data: bytes) -> bool:
        return hashlib.md5(data, usedforsecurity=False).hexdigest() == _MD5

    if not (path.is_file() and good(path.read_bytes())):
        request = urllib.request.Request(_URL.format(_FILE), headers=_AGENT)
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            data = reply.read()
        if not good(data):
            raise OSError(f"{_FILE}: its MD5 sum is not the one Zenodo publishes")
        path.write_bytes(data)
    return path


_HEADER = """\
# Tensions of 230 single struts of laser-sintered PA12, and compressions of cells and of
# lattices: L. Cobian (2024), Zenodo, doi:10.5281/zenodo.13747315, CC BY 4.0. Measured by
# morphoGen on the curves (morphogen.validation.polyamide_lattices.prepare_tests): modulus and
# strength in MPa on the nominal sections, strain at the largest stress, rate in 1/s.
name,kind,diameter,direction,rate,modulus,strength,strain
"""


def prepare_tests(archive, output=None) -> str:
    """The table of the measures that the package holds, made again from the ``archive`` of
    the record; written to ``output`` if given."""
    text = _HEADER + "".join(
        f"{t.name},{t.kind},{t.diameter:g},{t.direction},{t.rate:g},{t.modulus:.4g},"
        f"{t.strength:.4g},{t.strain:.3g}\n"
        for t in read_tests(archive)
    )
    if output is not None:
        Path(output).write_text(text, encoding="utf-8")
    return text


def pa12_tests(kind: str | None = None) -> list[Test]:
    """The measures shipped with morphoGen: the 230 struts (``kind="strut"``), the cells
    (``"cell"``), the lattices (``"lattice"``), or all."""
    path = resources.files("morphogen.validation") / "data" / "pa12_lattice_tests.csv"
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("name,") or not line:
            continue
        name, which, diameter, direction, *values = line.split(",")
        out.append(Test(name, which, float(diameter), direction, *map(float, values)))
    return [t for t in out if kind is None or t.kind == kind]
