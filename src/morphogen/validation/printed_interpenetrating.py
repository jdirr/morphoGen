"""Printed PLA sheets filled with polyurethane: 48 interpenetrating composites compressed.

**The tests** (:data:`SOURCE`). Khalil et al. (2026) printed cubes of 18 mm, three cells of 6 mm
along each edge: sheets of constant thickness in PLA on four triply periodic surfaces (gyroid,
primitive, diamond, Neovius), 20, 30, 40 or 50 % of the volume, the rest filled in the same print
by a polyurethane of hardness 85A, 95A or 64D: 48 composites, three specimens of each, compressed
to more than half their height. They also tested the lattices alone and cubes of each solid
(:data:`SOLIDS`).

**The data** (:func:`tests`). The article gives the curves and the properties as figures, and its
supplement was not at hand: the moduli, yield stresses, mean stresses (between 20 and 40 % of
compression) and energies (to 50 %) of the composites are morphoGen's readings of its Fig. 7, the
moduli of the lattices those of its Fig. 4. The averages that its text states are found again within
1 %. :func:`specimens` gives three values of the mean and the standard deviation of each design,
for an analysis of variance (:func:`~morphogen.validation.factorial.factorial_anova`).

**The model.** One periodic cell, nothing fitted on the composites: the sheets have the thickness of
the drawings (:func:`lattice`), the phases the moduli of the solid cubes, and for the crushing the
plasticity that gives the mean stress and the energy of these cubes
(:func:`~morphogen.homogenization.absorption.plastic_law`).

* :func:`moduli`: the lattice alone, the filler alone, their sum and the bonded composite
  (:func:`~morphogen.homogenization.interaction.phase_interaction`);
* :func:`crush`: the composite crushed to half its height, its phases bonded, with the energy that
  each absorbs;
* :func:`computed`: both for the 48 designs, as morphoGen found them with :func:`campaign`."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np

from morphogen.domain import Domain
from morphogen.homogenization.absorption import ENERGY_END, plastic_law
from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
from morphogen.homogenization.interaction import phase_interaction
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.models.tpms import TPMS
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The source of the tests
SOURCE = (
    "M. Khalil, I. Ilyas, A. Mogos, M. Alawwa, S. Alkilany, M. El-Rich, W. Zaki, Compressive "
    "response of calcified-cartilage-inspired PLA/TPU interpenetrating phase composites with four "
    "TPMS architectures, Compos. Struct. (2026) 121254, doi:10.1016/j.compstruct.2026.121254"
)
#: The edge of the unit cells (mm), and the number of cells along the edge of a specimen
CELL, CELLS = 6.0, 3
#: The fractions of PLA of the drawings
FRACTIONS = (0.2, 0.3, 0.4, 0.5)
#: The polyurethanes, from the softest to the stiffest
GRADES = ("85A", "95A", "64D")
#: The thickness of the sheets (mm) of each topology at the :data:`FRACTIONS` (Table 1)
WALLS = {
    "gyroid": (0.390, 0.589, 0.795, 1.009),
    "primitive": (0.513, 0.776, 1.049, 1.334),
    "diamond": (0.315, 0.475, 0.641, 0.814),
    "neovius": (0.344, 0.521, 0.704, 0.901),
}
#: The name of each topology among the surfaces of :class:`~morphogen.models.tpms.TPMS`
SURFACES = {"gyroid": "gyroid", "primitive": "schwarz_p", "diamond": "schwarz_d",
            "neovius": "neovius"}  # fmt: skip
#: The properties of :func:`tests`, in MPa and MJ/m3
PROPERTIES = ("modulus", "yield_stress", "mean_stress", "energy")
#: The Poisson's ratios taken for the PLA and the polyurethanes, which were not measured
POISSON = {"PLA": 0.36, "85A": 0.48, "95A": 0.48, "64D": 0.48}
#: The files of the tests and of the results of :func:`campaign`
_TESTS, _COMPUTED = "printed_interpenetrating_tests.csv", "printed_interpenetrating_computed.csv"
#: Where the centres of the voxels are in theirs (:func:`image`): not on the planes of symmetry of
#: the surfaces, where many would be at the same distance from the sheet
_ORIGIN = np.array([0.317, 0.541, 0.223])


@dataclass(frozen=True)
class Solid:
    """Cubes of one material printed full and compressed: density (g/cm3), and modulus, mean stress
    between 20 and 40 % of compression (MPa) and energy to 50 % (MJ/m3), each a mean and a standard
    deviation of three cubes (Table 2)."""

    density: float
    modulus: tuple[float, float]
    mean_stress: tuple[float, float]
    energy: tuple[float, float]

    def material(self, poisson: float, *, plastic: bool = False) -> Material:
        """The elastic solid, or with the ``plastic`` law of its mean stress and its energy."""
        law = plastic_law(self.modulus[0], self.mean_stress[0], self.energy[0]) if plastic else None
        return Material(young=self.modulus[0], poisson=poisson, plasticity=law)


#: The solids (Table 2)
SOLIDS = {
    "PLA": Solid(1.24, (2109.42, 27.41), (77.94, 0.85), (39.40, 0.39)),
    "85A": Solid(1.16, (25.31, 0.43), (6.71, 0.05), (2.85, 0.02)),
    "95A": Solid(1.16, (93.70, 2.84), (16.81, 0.09), (7.42, 0.05)),
    "64D": Solid(1.23, (247.39, 6.13), (33.79, 0.27), (15.10, 0.12)),
}


def _rows(name: str) -> list[dict]:
    """The rows of a table of the data of the package, its numbers as floats."""
    text = (resources.files("morphogen.validation") / "data" / name).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    rows = []
    for row in csv.DictReader(lines):
        names = {k: row.pop(k) for k in ("topology", "grade")}
        rows.append(names | {k: float(v) if v else None for k, v in row.items()})
    return rows


def tests(*, lattices: bool = False) -> list[dict]:
    """The 48 composites, a row each: ``topology``, ``grade`` of the polyurethane, ``fraction`` of
    PLA and the :data:`PROPERTIES`, each with its standard deviation (``modulus_sd``...); with
    ``lattices``, the 16 lattices alone instead (the modulus only, without its scatter)."""
    return [row for row in _rows(_TESTS) if (row["grade"] == "none") == lattices]


def specimens(name: str) -> list[dict]:
    """Three values of a property of each composite, a row each: the mean, and the mean plus and
    minus the standard deviation, which three values of this mean and this deviation are. The
    analysis of variance of the article, whose specimens are not published, follows from them
    but for the accuracy of the readings."""
    if name not in PROPERTIES:
        raise ValueError(f"one of the properties {', '.join(PROPERTIES)}, got {name!r}")
    keys = ("topology", "grade", "fraction")
    return [{k: row[k] for k in keys} | {name: row[name] + sign * row[f"{name}_sd"]}
            for row in tests() for sign in (-1.0, 0.0, 1.0)]  # fmt: skip


def lattice(topology: str, fraction: float) -> TPMS:
    """The sheet of a design: of the constant thickness of its drawing, on its surface."""
    if topology not in WALLS:
        raise ValueError(f"topology: one of {', '.join(WALLS)}, got {topology!r}")
    if fraction not in FRACTIONS:
        raise ValueError(f"fraction: one of {', '.join(map(str, FRACTIONS))}, got {fraction}")
    return TPMS(surface=SURFACES[topology], variant="sheet", cell_size=CELL,
                wall_thickness=WALLS[topology][FRACTIONS.index(fraction)])  # fmt: skip


def image(topology: str, fraction: float, voxels: int = 32) -> VoxelImage:
    """A cell of a design on ``voxels`` voxels per edge, PLA 1 and polyurethane 0, with the fraction
    of PLA of the drawing within a voxel: the voxels nearest to the surface are the sheet, which
    takes off the error of counting centres on sheets a few voxels thick."""
    micro = lattice(topology, fraction).generate(Domain.cube(CELL, periodic=True))
    size = CELL / voxels
    axes = [(np.arange(voxels) + origin) * size for origin in _ORIGIN]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = micro.level_set_at(points)
    data = np.zeros(distance.size, dtype=np.uint8)
    data[np.argsort(distance, kind="stable")[: round(fraction * distance.size)]] = 1
    return VoxelImage(data.reshape(voxels, voxels, voxels), size)


def materials(grade: str, *, plastic: bool = False) -> dict[int, Material]:
    """The phases of a composite: the PLA (1) and its polyurethane (0), from the solid cubes."""
    if grade not in GRADES:
        raise ValueError(f"grade: one of {', '.join(GRADES)}, got {grade!r}")
    return {phase: SOLIDS[name].material(POISSON[name], plastic=plastic)
            for phase, name in ((1, "PLA"), (0, grade))}  # fmt: skip


def moduli(topology: str, fraction: float, grade: str, *, voxels: int = 48) -> dict[str, float]:
    """The Young's moduli along the edges of the cell (MPa) of the ``lattice`` alone, of the
    ``filler`` alone, their ``sum`` and that of the ``bonded`` composite."""
    found = phase_interaction(
        image(topology, fraction, voxels), materials(grade), parts={"lattice": 1, "filler": 0},
        amplification=False, tol=1e-5,
    )  # fmt: skip
    values = found.moduli("x")
    return {name: float(values[name]) for name in ("lattice", "filler", "sum", "bonded")}


def crush(topology: str, fraction: float, grade: str, *, voxels: int = 20, steps: int = 10,
          to: float = ENERGY_END):  # fmt: skip
    """The composite crushed along an edge of the cell to the compression ``to``, free across, in
    finite strains, its phases bonded (a :class:`~morphogen.homogenization.paths.PathResult`): its
    ``absorption()``, and the work done in the PLA (``W_1``) and in the polyurethane (``W_0``)."""
    problem = NonlinearFFTProblem(image(topology, fraction, voxels), materials(grade, plastic=True),
                                  kinematics="finite", tol=1e-4, newton_tol=1e-3)  # fmt: skip
    return problem.run({"times": [0, 1], "strain": {"11": [0, -to]}, "increments": steps})


def campaign(designs=None, *, voxels: int = 48, crushed: int = 20, steps: int = 10) -> list[dict]:
    """The computations of :func:`computed`, a row per design of ``designs`` (triples topology,
    fraction, grade; all by default, about a minute each on one core): the :func:`moduli` on
    ``voxels`` voxels per edge, the mean stress and the energy of :func:`crush` on ``crushed``
    ones, and the share of the PLA in this energy."""
    if designs is None:
        designs = [(t, f, g) for g in GRADES for t in WALLS for f in FRACTIONS]
    rows = []
    for topology, fraction, grade in designs:
        checkpoint()
        found = moduli(topology, fraction, grade, voxels=voxels)
        path = crush(topology, fraction, grade, voxels=crushed, steps=steps)
        curve = path.absorption()
        rows.append({"topology": topology, "grade": grade, "fraction": fraction, **found,
                     "mean_stress": curve.plateau_stress, "energy": curve.absorbed,
                     "pla_share": path.value("W_1") / path.work()})  # fmt: skip
        log.info("%s %g %s: done", topology, fraction, grade)
    return rows


@lru_cache(maxsize=1)
def _computed() -> tuple[dict, ...]:
    return tuple(_rows(_COMPUTED))


def computed() -> list[dict]:
    """The results of :func:`campaign` for the 48 composites, a row each as in :func:`tests`: the
    moduli of the ``lattice``, of the ``filler``, their ``sum`` and the ``bonded`` composite (MPa),
    the ``mean_stress`` (MPa) and the ``energy`` (MJ/m3) of its crushing, and ``pla_share``, that of
    the PLA in this energy."""
    return [dict(row) for row in _computed()]
