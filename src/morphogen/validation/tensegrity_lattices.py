"""Printed lattices of tensegrity-inspired cells, crushed between plates: the tests of Al
Sabouni-Zawadzka et al. (2027) on a soft layer and on thicker cells under a load.

The cell is the expanded octahedron, six struts that do not touch held by twenty-four cables;
printed in one resin, the cables are thin struts and the joints are solid. Four lattices of 6 x
6 x 6 cells, 10 mm high each, were printed by material jetting (struts of 1.5 mm, cables of 0.85
mm) and crushed at 5 mm/min between greased plates (:data:`SPECIMENS`):

``regular``
    regular cells, the whole top pressed;
``soft_layer``
    the same with their third layer of cells turned by 26.57 degrees about ``y``, soft along
    the load. The turned cells are wider, so that the columns of cells stand 11.8 mm apart
    along ``x`` and short struts join the regular ones;
``rotated``
    cells standing on one of their triangles, each the mirror image of its neighbours, pressed
    on the square of 20 x 20 mm in the middle of the top, over four cells;
``concentric``
    the same under the same load, the members 5/3 times thicker in the four cells under it and
    4/3 times in those around them, two cells deep.

:func:`compressions` gives the 19 curves shipped with morphoGen, thinned to 0.2 % of their peak,
:func:`measured` their means, :func:`read_tests` reads the archive of the record again (Mendeley
Data serves its files to browsers: download it by hand). :func:`lattice` builds the four
lattices, :func:`pressed` computes them as frames of beams, and :func:`solid` gives the
stiffness of their cells as solids, computed by morphoGen (:func:`prepare_solids`).

**The measures.** The stiffness of a curve is its least squares slope between 20 and 60 % of
the peak. The first loads seat the specimen: its cells touch the plates by points, one after the
other. The displacement is that of the crosshead. The record has four curves of the regular
lattice, where the paper counts five specimens.

**The geometry.** The paper gives the diameters, the number of cells and the edge of 10 mm. For
the cells standing on a triangle, it is their height: the photographs show specimens about 74
mm wide and 60 mm high, and the nodes of four cells lie then under the square that is pressed.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from morphogen.lattices.structure import LatticeStructure
    from morphogen.lattices.zones import CellKind

SOURCES = (
    "A. Al Sabouni-Zawadzka, W. Gilewski, M. Martyniuk-Sienkiewicz, K. Kołodziejczak, "
    "M. Zawadzki (2027), A computational-experimental framework for the design of additively "
    "manufactured tensegrity-inspired metamaterials with graded mechanical properties, European "
    "Journal of Mechanics / A Solids 123, 106532, doi:10.1016/j.euromechsol.2026.106532",
    "A. Al Sabouni-Zawadzka et al., Experimental data for compression tests on periodic and "
    "graded tensegrity-inspired metamaterials, Mendeley Data, doi:10.17632/9ng522f6wf.1, "
    "CC BY 4.0",
)
#: The edge of the regular cells and the height of the others (mm)
EDGE = 10.0
#: The diameters of the struts and of the cables (mm)
DIAMETERS = (1.5, 0.85)
#: The resin: the Young's modulus of its data sheet (MPa) and a usual Poisson's ratio
RESIN = {"young": 2000.0, "poisson": 0.35}
#: The tensile strength of the data sheet of the resin (MPa)
STRENGTH = 39.0
#: The factors of the members of the three kinds of cells of the concentric lattice
THICKER = (5.0 / 3.0, 4.0 / 3.0, 1.0)
#: The zones of the concentric lattice: blocks of cells around the middle of its top
CONCENTRIC = {"pattern": "core", "inner": [[2, 2, 1], [4, 4, 2]], "at": {"z": "max"}}
#: The side of the square pressed on top of the rotated lattices (mm)
SQUARE = 20.0
#: The lattices: the cells of their zones (:func:`cell`), whether a square is pressed or the
#: whole top, the names of their files, and what the paper reads on the mean curve (stiffness
#: in N/mm, peak in N and its displacement in mm) and computes (``simulated``, N/mm)
SPECIMENS = {
    "regular": {"cells": ("regular",), "central": False, "files": "M_oct1_1_uni",
                "stiffness": 2350.0, "peak": 4821.59, "at": 2.42, "simulated": 3610.0},
    "soft_layer": {"cells": ("linked", "turned", "linked"), "central": False,
                   "files": "M_oct1_1_gra3",
                   "stiffness": 2170.0, "peak": 3390.47, "at": 2.32, "simulated": 2900.0},
    "rotated": {"cells": ("rotated",), "central": True, "files": "M_oct2_1_uni_F",
                "stiffness": 66.0, "peak": 169.69, "at": 3.34, "simulated": 76.0},
    "concentric": {"cells": ("rotated_thickest", "rotated_thicker", "rotated"), "central": True,
                   "files": "M_oct2_1_gra2_F",
                   "stiffness": 180.0, "peak": 919.24, "at": 5.84, "simulated": 171.0},
}  # fmt: skip
#: The cells of the lattices: the regular cell, the same joined by links along ``x``, the cell
#: turned about ``y``, and the cell standing on a triangle with its members as they are, 4/3
#: and 5/3 times thicker
CELLS = ("regular", "linked", "turned", "rotated", "rotated_thicker", "rotated_thickest")
#: The part of the peak between which the stiffness of a curve is fitted
FITTED = (0.2, 0.6)
#: The largest distance of a thinned curve to its samples, relative to the peak
THINNED = 0.002


@dataclass(frozen=True)
class Compression:
    """A compression: the ``specimen`` (a name of :data:`SPECIMENS`), the number of the
    ``test``, the ``displacement`` of the crosshead (mm) and the ``load`` (N)."""

    specimen: str
    test: int
    displacement: np.ndarray
    load: np.ndarray

    @property
    def peak(self) -> float:
        """The largest load (N)."""
        return float(self.load.max())

    @property
    def at(self) -> float:
        """The displacement at the peak (mm)."""
        return float(self.displacement[int(self.load.argmax())])

    def _line(self) -> np.ndarray:
        end = int(self.load.argmax()) + 1
        u, f = self.displacement[:end], self.load[:end]
        low, high = np.interp([part * f[-1] for part in FITTED], np.maximum.accumulate(f), u)
        x = np.linspace(low, high, 200)
        return np.polyfit(x, np.interp(x, u, f), 1)

    @property
    def stiffness(self) -> float:
        """The least squares slope between the fractions :data:`FITTED` of the peak (N/mm)."""
        return float(self._line()[0])

    @property
    def toe(self) -> float:
        """The displacement at which the line of the stiffness meets no load (mm)."""
        slope, load = self._line()
        return float(-load / slope)

    @property
    def work(self) -> float:
        """The work up to the peak (N mm)."""
        end = int(self.load.argmax()) + 1
        return float(np.trapezoid(self.load[:end], self.displacement[:end]))


def _name(specimen: str) -> str:
    if specimen not in SPECIMENS:
        raise ValueError(f"specimen: one of {', '.join(SPECIMENS)}, got {specimen!r}")
    return specimen


def compressions(specimen: str | None = None) -> list[Compression]:
    """The curves shipped with morphoGen, those of one ``specimen`` or all."""
    if specimen is not None:
        _name(specimen)
    path = resources.files("morphogen.validation") / "data" / "tensegrity_lattice_tests.csv"
    rows: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", "specimen,")):
            continue
        name, test, u, f = line.split(",")
        rows.setdefault((name, int(test)), []).append((float(u), float(f)))
    return [
        Compression(name, test, *np.array(points).T)
        for (name, test), points in rows.items()
        if specimen in (None, name)
    ]


def measured(specimen: str) -> dict:
    """The means and the standard deviations of the measures of the curves of a ``specimen``:
    ``stiffness`` (N/mm), ``peak`` (N), ``at`` (mm), ``work`` (N mm) and ``toe`` (mm), each the
    pair of both, and the number of ``tests``."""
    curves = compressions(_name(specimen))
    out: dict = {"tests": len(curves)}
    for name in ("stiffness", "peak", "at", "work", "toe"):
        values = [getattr(c, name) for c in curves]
        out[name] = (float(np.mean(values)), float(np.std(values, ddof=1)))
    return out


def _thinned(u, f, tolerance: float) -> np.ndarray:
    """The samples that a polyline through them must keep to stay within ``tolerance`` of all
    (Douglas and Peucker), the peak among them."""
    keep = {0, int(np.argmax(f)), len(f) - 1}
    spans = list(zip(sorted(keep)[:-1], sorted(keep)[1:], strict=True))
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        gap = np.abs(np.interp(u[a : b + 1], [u[a], u[b]], [f[a], f[b]]) - f[a : b + 1])
        worst = int(gap.argmax())
        if gap[worst] > tolerance:
            keep.add(a + worst)
            spans += [(a, a + worst), (a + worst, b)]
    return np.array(sorted(keep))


def read_tests(path, *, thinned: float = 0.0) -> list[Compression]:
    """The curves of the record, from its archive or its folder (``path``), thinned to a part
    ``thinned`` of their peak (0: whole)."""
    path = Path(path)
    texts = {}
    if path.is_dir():
        for file in path.rglob("*.csv"):
            texts[file.name] = file.read_text(encoding="utf-8-sig")
    else:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.lower().endswith(".csv"):
                    texts[PurePosixPath(name).name] = archive.read(name).decode("utf-8-sig")
    out = []
    for specimen, about in SPECIMENS.items():
        start = about["files"] + "_RawData_"
        for name in sorted(n for n in texts if n.startswith(start)):
            _, f, u = np.genfromtxt(io.StringIO(texts[name]), delimiter=";", skip_header=1).T
            if thinned:
                places = _thinned(u, f, thinned * f.max())
                u, f = u[places], f[places]
            out.append(Compression(specimen, int(name[len(start) :].split(".")[0]), u, f))
    if not out:
        raise ValueError(f"{path}: none of the curves of the record")
    return out


def prepare_tests(path, output) -> Path:
    """Write the curves shipped with morphoGen from the archive or the folder of the record."""
    output = Path(output)
    lines = [
        "# Compressions of printed lattices of tensegrity-inspired cells: A. Al Sabouni-Zawadzka",
        "# et al., Mendeley Data, doi:10.17632/9ng522f6wf.1, CC BY 4.0. Thinned by morphoGen to",
        f"# {THINNED:.1%} of the peak (morphogen.validation.tensegrity_lattices.prepare_tests).",
        "specimen,test,displacement_mm,load_N",
    ]
    for c in read_tests(path, thinned=THINNED):
        lines += [
            f"{c.specimen},{c.test},{u:.6g},{f:.6g}"
            for u, f in zip(c.displacement, c.load, strict=True)
        ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return output


def _regular(**options) -> CellKind:
    from morphogen.lattices.zones import cell_kind

    return cell_kind(
        {"module": "expanded_octahedron", "radius": [0.5 * d for d in DIAMETERS], **options}
    )


def _rotated(factor: float = 1.0) -> CellKind:
    return _regular(orientation="rotated_2").scaled(factor)


#: The pitch of the regular cells over their edge along ``x`` in the lattice with a soft layer,
#: and the height of the layer over the same edge
_PITCH, _LOW = math.sqrt(1.25), 2.0 / math.sqrt(5.0)
#: The length of the struts of the cells standing on a triangle (mm): the height of the cell is
#: √3/2 of it
_LONG = 2.0 * EDGE / math.sqrt(3.0)
#: The sides of these cells (mm)
_ROTATED = (_LONG * 7.0 / math.sqrt(42.0), _LONG * math.sqrt(7.0 / 8.0), EDGE)


def cell(name: str) -> LatticeStructure:
    """One of the :data:`CELLS` (mm); two by two by two where its neighbours are its mirror
    images."""
    if name not in CELLS:
        raise ValueError(f"cell: one of {', '.join(CELLS)}, got {name!r}")
    if name == "regular":
        return _regular().cell(EDGE)
    if name == "linked":
        return _regular(box=(_PITCH, 1.0, 1.0)).cell((_PITCH * EDGE, EDGE, EDGE))
    if name == "turned":
        return _regular(orientation="rotated_1").cell((_PITCH * EDGE, EDGE, _LOW * EDGE))
    factor = THICKER[("rotated_thickest", "rotated_thicker", "rotated").index(name)]
    return _rotated(factor).cell(_ROTATED)


def rotated_lattice(factors=(1.0,), zones=None) -> LatticeStructure:
    """The lattice of the cells standing on a triangle, the members ``factors`` times thicker
    in each of its ``zones`` (:func:`~morphogen.lattices.zones.cell_zones`; one zone: a
    uniform lattice)."""
    from morphogen.lattices.zones import zoned_lattice

    return zoned_lattice((6, 6, 6), _ROTATED, [_rotated(f) for f in factors], zones)


def lattice(specimen: str) -> LatticeStructure:
    """The lattice of a ``specimen`` (mm), the load along ``z``."""
    from morphogen.lattices.zones import zoned_lattice

    _name(specimen)
    if specimen == "regular":
        return zoned_lattice((6, 6, 6), EDGE, _regular())
    if specimen == "rotated":
        return rotated_lattice()
    if specimen == "concentric":
        return rotated_lattice(THICKER, CONCENTRIC)
    box = (_PITCH, 1.0, 1.0)
    shift = 1.0 / 5.0  # of the pitch, by which the turned cells lean: twice for the cells above
    kinds = [
        _regular(box=box),
        _regular(orientation="rotated_1", offset=(shift, 0.0, 0.0)),
        _regular(box=box, offset=(2.0 * shift, 0.0, 0.0)),
    ]
    heights = [EDGE, EDGE, _LOW * EDGE, EDGE, EDGE, EDGE]
    return zoned_lattice(
        (6, 6, 6), (_PITCH * EDGE, EDGE, heights), kinds, {"order": [0, 0, 1, 2, 2, 2]}
    )


def pressed(structure: LatticeStructure, central: bool, material=None, **options):
    """A lattice pressed by 1 mm (:func:`~morphogen.lattices.analysis.analyze`, its
    ``options``): the nodes of the bottom kept in their plane, free to slide, those of the top
    moved down, all or those under the square in the middle (``central``). Returns its
    stiffness (N/mm) and the result."""
    from morphogen.lattices.analysis import analyze
    from morphogen.lattices.conditions import displacement

    z = structure.nodes[:, 2]
    near = 1e-6 * float(np.ptp(z))
    bottom, top = np.flatnonzero(z < z.min() + near), np.flatnonzero(z > z.max() - near)
    if central:
        middle = 0.5 * (structure.lower + structure.upper)[:2]
        gap = np.abs(structure.nodes[top, :2] - middle).max(axis=1)
        top = top[gap <= 0.5 * SQUARE]
    x = structure.nodes[bottom, 0]
    first = int(bottom[0])
    far = int(bottom[int(np.abs(x - x[0]).argmax())])
    conditions = [
        displacement({"nodes": bottom.tolist()}, {"z": 0.0}),
        displacement({"nodes": [first]}, {"x": 0.0, "y": 0.0}),
        displacement({"nodes": [far]}, {"y": 0.0}),
        displacement({"nodes": top.tolist()}, {"z": -1.0}),
    ]
    result = analyze(structure, conditions, RESIN if material is None else material, **options)
    load = float(result.reactions.reshape(len(z), -1)[bottom, 2].sum())
    return load, result


def _solids() -> dict:
    path = resources.files("morphogen.validation") / "data" / "tensegrity_cells.json"
    return json.loads(path.read_text(encoding="utf-8"))


def solid(name: str, young: float | None = None) -> tuple[np.ndarray, float]:
    """The stiffness of one of the :data:`CELLS` as a solid (6 x 6, MPa: for the modulus
    ``young`` of the polymer, that of :data:`RESIN` by default) and its density, shipped."""
    cells = _solids()["cells"]
    if name not in cells:
        raise ValueError(f"cell: one of {', '.join(cells)}, got {name!r}")
    c = np.array(cells[name]["stiffness"])
    return c * (RESIN["young"] if young is None else young), float(cells[name]["density"])


def prepare_solids(output, *, shape: int = 72, tol: float = 1e-4) -> Path:
    """Compute the stiffness of the :data:`CELLS` as solids, on ``shape`` voxels along the
    strut of a cell (:func:`~morphogen.lattices.validation.solid_stiffness`), and write the
    file shipped with morphoGen (minutes per cell)."""
    from morphogen.lattices.validation import solid_stiffness

    output = Path(output)
    cells = {}
    for name in CELLS:
        structure = cell(name)
        length = _LONG if name.startswith("rotated") else EDGE
        size = float((structure.upper - structure.lower).max())
        voxels = round(shape * size / length)
        c, density = solid_stiffness(
            structure, {"young": 1.0, "poisson": RESIN["poisson"]}, shape=voxels, tol=tol,
            corrected=True,
        )  # fmt: skip
        cells[name] = {
            "voxels": voxels,
            "density": round(density, 5),
            "stiffness": [[float(f"{v:.4e}") for v in row] for row in 0.5 * (c + c.T)],
        }
    about = (
        "Stiffness over the Young's modulus of the polymer (Poisson's ratio "
        f"{RESIN['poisson']}; order 11, 22, 33, 23, 31, 12, engineering shears) of the cells of "
        "morphogen.validation.tensegrity_lattices as solids, by its function prepare_solids"
    )
    output.write_text(json.dumps({"about": about, "cells": cells}, indent=1) + "\n",
                      encoding="utf-8")  # fmt: skip
    return output
