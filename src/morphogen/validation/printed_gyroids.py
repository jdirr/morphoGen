"""Printed polylactide gyroids, diamonds and primitives under compression: what their solid and
their geometry give, against the tests of two laboratories.

**The blocks** (:data:`BLOCKS`). Justino Netto, Sardinha and Leite (2024) printed cubes of 20 mm of
sheet gyroids, with cells of 10, 5 and 4 mm and walls drawn 0.8, 0.6 and 0.4 mm thick, five of each,
and pressed them to 62.5 % at 1.67e-3 /s and 21 °C. They also pressed printed solid cubes, whose
modulus and yield stress (:data:`CUBES`) are those of the walls' solid here. The numbers are the
means and the standard deviations of their Tables 2 and 3.

**The towers** (:data:`TOWERS`). Saleh, Anwar, Al-Ahmari and Alfaify (2022) printed blocks of 24 x
24 x 48 mm of sheet gyroids, diamonds and primitives with cells of 6, 8 and 12 mm, three of each,
and pressed them along the direction of printing at 5.6e-4 /s. Only those of plain polylactide are
kept.
The article (doi:10.3390/polym14214595) is under CC BY; the means were read here on its Figs. 5, 10
and 11, within 1 to 2 %. Its solid is known by the data sheet of the filament, in tension
(:data:`FILAMENT`).

**The walls** are those of the measured densities. The masses of the blocks are those of walls 0.61
to 0.69 times as thick as drawn, 0.26 mm for 0.4 (:attr:`PrintedTest.wall`).

**The computation** (:func:`press`). One periodic cell of uniform walls, pressed in finite strains
with an elastic, perfectly plastic solid: nothing is fitted on a lattice. Its strength is the
largest stress up to a compression of 8 %. :data:`COMPUTED` holds the results at a few densities,
which :func:`predicted` joins by power laws; :func:`layer_tension` gives the tension that the
elastic walls carry across the layers of printing.

:data:`GYROID`: the numbers of the gyroid for the maps of
:func:`~morphogen.homogenization.collapse_maps.collapse_map` (theory notes §482), which take minutes
to compute.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.cell_buckling import _unit_states
from morphogen.homogenization.collapse_maps import RelativeStrengths
from morphogen.homogenization.fe import GAUSS, FEElasticProblem, _point_stresses
from morphogen.homogenization.materials import Material
from morphogen.homogenization.nonlinear import NonlinearFEProblem
from morphogen.homogenization.paths import LoadingPath
from morphogen.mesh.sheets import sheet_mesh
from morphogen.mesh.tetra import element_volumes
from morphogen.models.tpms import thickness_of_fraction

#: The sources of the tests
SOURCES = (
    "J. Justino Netto, M. Sardinha, M. Leite (2024), Mechanics of Materials 195, 105051 "
    "(the blocks)",
    "M. Saleh, S. Anwar, A. M. Al-Ahmari, A. Alfaify (2022), Polymers 14, 4595, "
    "doi:10.3390/polym14214595, CC BY (the towers)",
)
#: The Poisson's ratio taken for the polylactide (not measured)
POISSON = 0.36
#: The density of the polylactide of the blocks (g/cm3), and the edge of a block (mm)
SOLID_DENSITY, EDGE = 1.24, 20.0
#: The compression to which the strength is sought
LIMIT = 0.08


@dataclass(frozen=True)
class Solid:
    """The solid of the walls: its ``modulus`` and its ``strength`` (MPa), each with the standard
    deviation of its tests if it is known."""

    modulus: float
    strength: float
    modulus_scatter: float = 0.0
    strength_scatter: float = 0.0


#: The solid cubes printed with the blocks, under compression
CUBES = Solid(1309.97, 52.82, 52.59, 6.25)
#: The filament of the towers, in tension (its data sheet)
FILAMENT = Solid(2865.0, 56.0)


@dataclass(frozen=True)
class PrintedTest:
    """The compression of one design: its ``surface``, the edge of its ``cell`` (mm), its relative
    ``density`` (measured), its modulus and its strength (MPa: the stress at the first inflexion
    for the blocks, the first maximum for the towers), and for the blocks their standard deviations,
    the thickness ``drawn`` (mm), the strain at the yield and the ``energy`` absorbed to 62.5 %
    (MJ/m3)."""

    surface: str
    cell: float
    density: float
    modulus: float
    strength: float
    solid: Solid
    modulus_scatter: float = 0.0
    strength_scatter: float = 0.0
    drawn: float | None = None
    strain: float | None = None
    energy: float | None = None

    @property
    def wall(self) -> float:
        """The uniform thickness of the walls that gives the density (mm)."""
        return thickness_of_fraction(self.surface, self.density, self.cell)


def _block(cell, drawn, mass, modulus, strength, strain, energy):
    density = mass / (SOLID_DENSITY * (EDGE / 10.0) ** 3)
    return PrintedTest("gyroid", cell, density, modulus[0], strength[0], CUBES, modulus[1],
                       strength[1], drawn, strain / 100.0, energy)  # fmt: skip


#: The blocks: nine designs of gyroids, by the edge of the cell and the walls drawn
BLOCKS = (
    _block(10.0, 0.8, 1.64, (82.08, 7.52), (1.03, 0.08), 4.3, 0.49),
    _block(10.0, 0.6, 1.26, (46.50, 3.34), (0.79, 0.04), 4.3, 0.34),
    _block(10.0, 0.4, 0.80, (25.96, 1.13), (0.44, 0.10), 2.6, 0.18),
    _block(5.0, 0.8, 3.07, (165.54, 8.88), (4.29, 0.17), 7.6, 3.13),
    _block(5.0, 0.6, 2.48, (110.11, 8.32), (2.96, 0.30), 7.9, 2.00),
    _block(5.0, 0.4, 1.60, (65.01, 3.67), (1.61, 0.15), 7.2, 0.93),
    _block(4.0, 0.8, 3.69, (162.05, 13.60), (6.43, 0.34), 7.3, 5.24),
    _block(4.0, 0.6, 3.11, (143.79, 2.45), (3.84, 0.22), 8.5, 3.14),
    _block(4.0, 0.4, 2.10, (91.07, 10.55), (2.13, 0.33), 8.4, 1.39),
)

#: The towers: three surfaces at six designs each
TOWERS = tuple(
    PrintedTest(surface, cell, density, 1000.0 * modulus, strength, FILAMENT)
    for surface, rows in {
        "gyroid": (
            (8.0, 0.2490, 0.208, 5.85), (8.0, 0.2891, 0.182, 6.6), (8.0, 0.3520, 0.278, 8.4),
            (8.0, 0.4499, 0.388, 13.1), (6.0, 0.3267, 0.268, 8.6), (12.0, 0.3048, 0.240, 7.6),
        ),
        "schwarz_d": (
            (8.0, 0.2909, 0.262, 8.7), (8.0, 0.3236, 0.315, 10.1), (8.0, 0.3562, 0.357, 10.4),
            (8.0, 0.4265, 0.401, 13.9), (6.0, 0.3791, 0.358, 12.6), (12.0, 0.2850, 0.325, 9.2),
        ),
        "schwarz_p": (
            (8.0, 0.2126, 0.088, 3.0), (8.0, 0.2850, 0.144, 5.2), (8.0, 0.3707, 0.229, 8.4),
            (8.0, 0.4348, 0.316, 11.8), (6.0, 0.2882, 0.139, 5.0), (12.0, 0.2859, 0.171, 5.6),
        ),
    }.items()
    for cell, density, modulus, strength in rows
)  # fmt: skip

#: Gyroids of uniform walls compressed along an edge of the cell (theory notes §482): the modulus,
#: the limit load (von Mises) and the buckling stress over those of their solid
GYROID = RelativeStrengths(
    density=[0.0618, 0.0926, 0.1846, 0.2752, 0.3638, 0.4775],
    stiffness=[0.01907, 0.02923, 0.06259, 0.1020, 0.1490, 0.2249],
    plastic=[0.0277, 0.0424, 0.0916, 0.1512, 0.2132, 0.3053],
    buckling=[0.000668, 0.00176, 0.00836, 0.0209, 0.0386, 0.0685],
)


@dataclass(frozen=True)
class Pressed:
    """A compression computed: the nominal ``strain`` and ``stress`` (positive in
    compression)."""

    strain: np.ndarray
    stress: np.ndarray

    @property
    def modulus(self) -> float:
        """The slope of the first step."""
        return float(self.stress[1] / self.strain[1])

    @property
    def strength(self) -> float:
        """The largest stress."""
        return float(self.stress.max())


def _walls(surface, density, cells):
    return sheet_mesh(surface, thickness_of_fraction(surface, density), cells=cells)


def press(surface: str, density: float, solid: Solid, *, strain: float = LIMIT, cells: int = 8,
          increments: int = 16, **options) -> Pressed:  # fmt: skip
    """The compression of one periodic cell of uniform walls of a relative ``density`` along its
    third axis, free across it, to a nominal ``strain``, in finite strains, its ``solid`` elastic
    and perfectly plastic (von Mises); ``cells``: the boxes of the mesh along the cell
    (:func:`~morphogen.mesh.sheets.sheet_mesh`); ``options``: those of
    :class:`~morphogen.homogenization.nonlinear.NonlinearFEProblem`."""
    material = Material(young=solid.modulus, poisson=POISSON, plasticity={"yield": solid.strength})
    path = LoadingPath.uniaxial(2, times=[0, 1], strain=[0, -float(strain)], increments=increments)
    problem = NonlinearFEProblem(
        _walls(surface, density, cells), {1: material}, kinematics="finite", **options
    )
    response = problem.run(path)
    return Pressed(-np.asarray(response.strain)[:, 2], -np.asarray(response.stress)[:, 2])


def layer_tension(surface: str, density: float, *, share: float = 0.99, cells: int = 8) -> float:
    """The tension that the elastic walls carry along the direction of printing, across their
    layers, in a cell compressed along it: the value that a ``share`` of their volume does not
    pass, over the macroscopic stress."""
    if not 0.0 < share < 1.0:
        raise ValueError("share: between 0 and 1")
    mesh = _walls(surface, density, cells)
    material = Material(young=1.0, poisson=POISSON)
    problem = FEElasticProblem(mesh, {1: material}, bc="periodic")
    states, stiffness = _unit_states(problem)
    motion = states @ np.linalg.solve(stiffness, [0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    points, weights = GAUSS[mesh.order]
    stresses = _point_stresses(
        problem.mesh.nodes, problem.mesh.elements, mesh.order, problem.mat,
        np.ascontiguousarray(problem.table.matrices), motion, points,
    )  # fmt: skip
    volume = np.outer(element_volumes(mesh.nodes, mesh.elements), weights).ravel()
    value = stresses[..., 2].ravel()
    order = np.argsort(value)
    return float(np.interp(share, np.cumsum(volume[order]) / volume.sum(), value[order]))


#: What :func:`press` and :func:`layer_tension` give, by the solid and the surface: the densities,
#: the modulus and the strength over those of the solid, the tension across the layers over the
#: stress
COMPUTED: dict[str, dict[str, tuple]] = {
    "cubes": {
        "gyroid": (
            (0.080, 0.125, 0.165, 0.250, 0.375),
            (0.0252, 0.0405, 0.0552, 0.0907, 0.1558),
            (0.0301, 0.0489, 0.0663, 0.1073, 0.1793),
            (2.317, 1.408, 1.060, 0.719, 0.470),
        ),
    },
    "filament": {
        "gyroid": (
            (0.210, 0.270, 0.350, 0.450),
            (0.0732, 0.1000, 0.1413, 0.2051),
            (0.0931, 0.1266, 0.1746, 0.2492),
            (0.848, 0.677, 0.499, 0.352),
        ),
        "schwarz_d": (
            (0.210, 0.270, 0.350, 0.450),
            (0.0903, 0.1200, 0.1644, 0.2279),
            (0.1128, 0.1483, 0.1993, 0.2671),
            (0.433, 0.341, 0.251, 0.201),
        ),
        "schwarz_p": (
            (0.210, 0.270, 0.350, 0.450),
            (0.0479, 0.0718, 0.1141, 0.1838),
            (0.0838, 0.1179, 0.1751, 0.2583),
            (3.075, 2.629, 1.871, 1.101),
        ),
    },
}


def _computed(test):
    table = np.asarray(COMPUTED["cubes" if test.solid == CUBES else "filament"][test.surface])
    return np.exp([np.interp(np.log(test.density), np.log(table[0]), np.log(row))
                   for row in table[1:]])  # fmt: skip


def predicted(test: PrintedTest) -> tuple[float, float]:
    """The modulus and the strength (MPa) computed for a design, from the solid of its
    laboratory and its measured density."""
    modulus, strength, _ = _computed(test)
    return float(test.solid.modulus * modulus), float(test.solid.strength * strength)


def tension_at_strength(test: PrintedTest) -> float:
    """The tension across the layers (MPa) of elastic walls under the strength that a design
    showed (:func:`layer_tension`)."""
    return float(test.strength * _computed(test)[2])
