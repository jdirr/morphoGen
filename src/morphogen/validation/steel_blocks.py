"""Blocks of printed 316L lattices, uniform and of two kinds of cells, weighed and crushed: the
tests of Zhang et al. (2027).

Cubes of 20 mm, 4 x 4 x 4 cells of 5 mm, by laser powder-bed fusion, crushed at 1 mm/min: a
Schwarz P sheet, three lattices of curved struts drawn after the seed heads of dandelions
(``A``, ``B``, ``C``), and nine blocks of both: ``layers`` in turn, a ``column`` of 2 x 2 cells of
Schwarz P through the block, a ``core`` of 2 x 2 x 2. :data:`BLOCKS` holds what the paper prints of
each: the density drawn and that weighed, the energy absorbed per unit mass, the mean stress up
to the densification, the yield stress and the modulus. The curves are not published as numbers
(the paper offers its data on request).

The blocks weigh 1.33 to 1.68 times their drawings. :func:`printed_offset` finds how far the
surfaces of the Schwarz P must lie beyond the drawing to weigh what it does
(:func:`~morphogen.printing.asbuilt.part_offset_for_density`), and :func:`crush` crushes its
cell, at the density drawn or weighed, with the law of the steel that the paper takes
(:data:`STEEL`): an eighth of the cell between its planes of symmetry, in large strains, its sides
free to move in or out but flat, as in the middle of a large block. :func:`mixed` gives the density
of a block of two kinds of cells from those of its parts (theory notes, §479).

Zhang, Han, Ji, Chen, Fang, Zhao & Ren (2027), *Structures* 95, 113946,
doi:10.1016/j.istruc.2026.113946.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from morphogen.domain import Domain
from morphogen.models.tpms import TPMS

if TYPE_CHECKING:
    from morphogen.models.base import Microstructure

__all__ = [
    "BLOCKS",
    "CELL",
    "DENSITY",
    "SHARES",
    "STEEL",
    "Block",
    "crush",
    "mixed",
    "primitive",
    "printed_offset",
]

#: The edge of the cells (mm); the blocks are of 4 x 4 x 4
CELL = 5.0
#: The density of 316L (g/cm3), a handbook's
DENSITY = 7.98
#: 316L: the strain hardening of the law of Johnson and Cook of the paper (MPa), taken there from
#: the literature, at its reference rate; its elastic constants (MPa) are those of a handbook
STEEL = {
    "young": 193e3,
    "poisson": 0.3,
    "flow_stress": {"law": "ludwik", "A": 380.0, "B": 825.0, "n": 0.726},
}
#: The share of the cells of the Schwarz P in each arrangement
SHARES = {"uniform": 1.0, "layers": 0.5, "column": 0.25, "core": 0.125}


@dataclass(frozen=True)
class Block:
    """A block of the paper (Tables 3 and 4): its ``pattern`` and its ``lattice`` (``P``, or the
    dandelion lattice ``A``, ``B`` or ``C`` that the Schwarz P is mixed with); the relative
    densities ``drawn`` and ``weighed``; the ``energy`` absorbed per unit mass (J/g) and the mean
    stress up to the densification (``plateau``), the yield stress (``strength``) and the
    ``modulus``, in MPa."""

    pattern: str
    lattice: str
    drawn: float
    weighed: float
    energy: float
    plateau: float
    strength: float
    modulus: float

    @property
    def surplus(self) -> float:
        """The mass weighed over the mass drawn."""
        return self.weighed / self.drawn


_ROWS = """
uniform P 18.08 24.12 12.99  49.49  44.00 1826.72
uniform A 29.21 48.93 11.91 108.79  62.36  901.64
uniform B 25.22 39.05 12.54  91.55  50.12 2479.17
uniform C 29.20 43.02 12.98 104.19  62.78 3075.43
layers  A 23.78 36.70 11.60  82.05  70.39 1999.96
layers  B 22.46 35.05 11.59  82.33  60.44 2775.43
layers  C 23.94 36.98 12.11  85.29  71.59 2171.20
column  A 25.87 42.21 12.97 109.91  71.68 2064.78
column  B 23.79 37.94 12.97  94.32  75.42 2220.81
column  C 26.02 39.52 15.11 106.55  88.37 2235.36
core    A 28.29 44.01 13.86 110.79  51.65 2351.75
core    B 24.45 40.39 18.82 120.00  89.62 3690.20
core    C 27.05 42.06 18.73 124.49 103.11 3469.75
"""


def _blocks() -> dict[tuple[str, str], Block]:
    out = {}
    for row in _ROWS.split("\n"):
        if row:
            pattern, lattice, drawn, weighed, *tests = row.split()
            densities = (round(0.01 * float(x), 6) for x in (drawn, weighed))
            out[pattern, lattice] = Block(pattern, lattice, *densities, *map(float, tests))
    return out


#: The thirteen blocks, by pattern and lattice: ``BLOCKS["uniform", "P"]``, ``BLOCKS["core", "C"]``
BLOCKS = _blocks()


def mixed(pattern: str, lattice: str, kind: str = "weighed") -> float:
    """The relative density (``kind``: ``weighed`` or ``drawn``) of a block of two kinds of cells
    from those of the two uniform blocks, each for its share of the cells."""
    share = SHARES[pattern]
    first, second = (getattr(BLOCKS["uniform", one], kind) for one in ("P", lattice))
    return share * first + (1.0 - share) * second


def primitive(density: float, *, eighth: bool = False) -> Microstructure:
    """The periodic cell of the Schwarz P sheet of a relative ``density``, or its ``eighth``
    between its planes of symmetry."""
    model = TPMS(surface="schwarz_p", variant="sheet", cell_size=CELL, volume_fraction=density)
    size = 0.5 * CELL if eighth else CELL
    return model.generate(Domain((size,) * 3, periodic=not eighth, unit="mm"), 0)


def printed_offset(density: float | None = None, *, shape: int = 96, dross: bool = True) -> float:
    """How far (mm) the surfaces of the Schwarz P lie beyond the drawing, all alike, for the cell
    drawn at 18.08 % to have the relative ``density`` (that weighed by default): with the
    ``dross`` of the surfaces that look down in the 316L lattices scanned by Amano (2026)
    (:func:`~morphogen.validation.printed_lattices.steel_surface`), or without."""
    from morphogen.printing.asbuilt import part_offset_for_density
    from morphogen.validation.printed_lattices import steel_surface

    block = BLOCKS["uniform", "P"]
    surface = steel_surface("316L")
    if not dross:
        surface = surface.replace(dross=0.0)
    target = block.weighed if density is None else float(density)
    return part_offset_for_density(primitive(block.drawn), surface, target, shape=shape)


def crush(
    density: float,
    compression: float = 0.45,
    *,
    held: bool = False,
    size: float = 0.7,
    steel=None,
    monitor=None,
):
    """The Schwarz P of a relative ``density`` crushed along ``z`` up to a nominal
    ``compression``: an eighth of its cell meshed by quadratic tetrahedra of ``size`` (mm), in
    finite strains, the planes of symmetry kept flat, the lateral stresses zero, or, ``held``, the
    lateral strains zero, as between layers that do not yield. Returns the
    :class:`~morphogen.homogenization.paths.PathResult`. ``steel``: the
    :class:`~morphogen.homogenization.Material` (:data:`STEEL` by default). No contact: the walls
    do not meet up to 0.6 at the density weighed (the theory notes say how this was seen)."""
    from morphogen.homogenization import Material, NonlinearFEProblem
    from morphogen.mesh import conforming_mesh

    compression = float(compression)
    if not 0.01 < compression < 1.0:
        raise ValueError("crush: a compression between 0.01 and 1")
    mesh = conforming_mesh(
        primitive(density, eighth=True), size=size, hausdorff=0.04, phases="solid", order=2
    )
    problem = NonlinearFEProblem(
        mesh, {1: Material(**STEEL) if steel is None else steel}, "mixed",
        kinematics="finite", integration="bbar", solver="direct",
    )  # fmt: skip
    stages = [e for e in (0.01, 0.05) if e < compression] + [compression]
    increments = [2, 4][: len(stages) - 1]
    increments.append(max(2, round((stages[-1] - ([0.0, *stages])[-2]) / 0.025)))
    strain = {"33": [0.0, *(-e for e in stages)], "23": 0.0, "31": 0.0, "12": 0.0}
    if held:
        strain |= {"11": 0.0, "22": 0.0}
    path = {"times": [0.0, *stages], "increments": increments, "strain": strain}
    return problem.run(path, name=f"Schwarz P at {density:.4f}", monitor=monitor)
