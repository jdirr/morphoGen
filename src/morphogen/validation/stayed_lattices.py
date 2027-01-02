"""Printed lattices of columns held by stays and by a fill of mycelium, against their tests.

**The tests** (:data:`TESTS`). Two papers of one group, both under CC BY, press flat lattices of
polylactic acid along their columns. Ou et al. (2024) print single cells of 50 mm and lattices of 5
x 3 cells of 20 mm, with and without stays made of two strands laid in the air. Panjalipoursangari
et al. (2026) print the same lattice with stays as deep as half or 70 % of the walls, and fill half
of their specimens with hemp shives through which a fungus grows. Their mean peak loads, as they
print them; the peak of the plain lattice of 2024 is read on its mean curve.

**The specimens** (:class:`StayedTest`, :meth:`StayedTest.model`). The lattice of the drawings
(:class:`~morphogen.lattices.stayed.StayedLattice`) between two flat platens on which the columns
turn freely: the cells stood in notches, the lattices on rounded ends. The fill was grown in a
rectangular mould: it goes to the sides of the box of the lattice.

**The materials**. Neither paper tests its own prints. Ou et al. quote a modulus of 3.5 GPa and a
strength of 60 MPa for polylactic acid (:data:`YOUNG`, :data:`STRENGTH`): walls that yield at that
stress and do not harden. The fill is ``mycelium_hemp`` of the library of materials
(:func:`fill`): its modulus, 0.6 MPa, is deduced from a comparison in a paper on the same
fungus, and its Poisson's ratio assumed.

**What the published curves add** (:data:`FIRST_PEAKS`, :data:`AFTER_PEAK`). Read on the figures:
the three filled lattices without stays have a first peak near 1.7 mm and a second, higher one
between 6 and 10 mm; the mean load printed for them is that of their second peaks. And the loads
that the bare lattices keep at 2.5 mm.

**The impacts** (:data:`IMPACTS`, :meth:`StayedTest.footprint`): those of the paper of 2026, and
the masses and the times of its print files, from which
:class:`~morphogen.printing.footprint.Footprint` finds them again. The masses of the fills are
deduced from the impacts: the paper does not print them.

docs/theory.md §498, docs/case_stayed_lattices.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from morphogen.library import default_library

if TYPE_CHECKING:
    from morphogen.lattices.filled import Fill, FilledLattice
    from morphogen.lattices.stayed import StayedLattice
    from morphogen.printing.footprint import Footprint

__all__ = [
    "AFTER_PEAK",
    "FIRST_PEAKS",
    "IMPACTS",
    "SOURCES",
    "STRENGTH",
    "TESTS",
    "YOUNG",
    "StayedTest",
    "fill",
]

#: The sources of the tests, by their year
SOURCES = {
    2024: "Y. Ou, A. Köllner, A. G. Dönitz, T. E. Richter, C. Völlmecke, Material extrusion "
    "additive manufacturing of novel lightweight collinear stayed polymer lattices, Int. J. "
    "Mech. Mater. Des. 20 (2024) 991-1007, doi:10.1007/s10999-024-09709-5, CC BY 4.0",
    2026: "N. Panjalipoursangari, Y. Ou, W. H. Müller, C. Völlmecke, Mechanical characterization "
    "of mycelium-bound composites with material-extrusion manufactured biopolymer lattice "
    "reinforcement, Proc. Appl. Math. Mech. 26 (2026) e70301, doi:10.1002/pamm.70301, CC BY",
}
#: The Young's modulus and the strength of polylactic acid that Ou et al. quote (MPa)
YOUNG, STRENGTH = 3500.0, 60.0
#: The mean electric power of the printer (W) that gives the impacts of 2026 from its times
POWER = 80.0


def fill() -> Fill:
    """Hemp shives bound by mycelium, from the library of materials (MPa)."""
    from morphogen.lattices.filled import Fill

    material = default_library()["mycelium_hemp"]
    return Fill(1e-6 * material.value("young"), material.value("poisson"))


@dataclass(frozen=True)
class StayedTest:
    """The tests of one lattice: the ``year`` of its paper, whether it is a single ``cell``, the
    depth of its stays (mm; 0: none), whether it is ``filled``, its mean ``peak`` load (N);
    for those of 2026, the masses of the print and of the fill (g) and the time of the
    print (s)."""

    name: str
    year: int
    peak: float
    stay_depth: float = 0.0
    cell: bool = False
    filled: bool = False
    mass: float | None = None
    fill_mass: float = 0.0
    time: float | None = None

    @property
    def lattice(self) -> StayedLattice:
        """The lattice of the drawing (mm)."""
        from morphogen.lattices.stayed import StayedLattice

        if self.cell:
            return StayedLattice(1, 1, 50.0, 50.0, 1.2, 8.0, 0.4, self.stay_depth, fillet=2.0)
        return StayedLattice(5, 3, stay_depth=self.stay_depth, fillet=1.11)

    def model(self, young: float = YOUNG, soft: Fill | None = None) -> FilledLattice:
        """The lattice to press, of walls of modulus ``young`` (MPa), with its fill if it has one
        (``soft``: by default :func:`fill`)."""
        from morphogen.lattices.filled import FilledLattice

        frame = self.lattice.frame(young)
        if not self.filled:
            return FilledLattice(frame, size=5.0 if self.cell else None)
        return FilledLattice(frame, fill() if soft is None else soft, outline="box")

    def footprint(self) -> Footprint:
        """The environmental impact of a specimen of 2026."""
        from morphogen.printing.footprint import Footprint

        if self.mass is None:
            raise ValueError(f"{self.name}: no mass nor time of a print")
        materials = {"PLA": (1e-3 * self.mass, "pla")}
        if self.filled:
            materials["fill"] = (1e-3 * self.fill_mass, "mycelium_hemp")
        return Footprint(self.name, materials, time=self.time, power=POWER,
                         electricity="germany_electricity")  # fmt: skip


_PRINTS = {0.0: (4.92, 2248.0), 4.0: (6.49, 2814.0), 5.6: (7.29, 3050.0)}  # g, s
_FILLED = {0.0: 9.53, 4.0: 9.78, 5.6: 9.20}  # g


def _of_2026(name: str, depth: float, peak: float, filled: bool = False) -> StayedTest:
    mass, time = _PRINTS[depth]
    return StayedTest(name, 2026, peak, depth, filled=filled, mass=mass, time=time,
                      fill_mass=_FILLED[depth] if filled else 0.0)  # fmt: skip


#: The tests of the two papers
TESTS = (
    StayedTest("cell", 2024, 17.0, cell=True),
    StayedTest("cell, strands", 2024, 76.0, 0.8, cell=True),
    StayedTest("plain", 2024, 92.0),
    StayedTest("strands", 2024, 425.0, 0.8),
    _of_2026("plain", 0.0, 88.45),
    _of_2026("50 % stays", 4.0, 934.18),
    _of_2026("70 % stays", 5.6, 1022.11),
    _of_2026("plain, filled", 0.0, 254.01, True),
    _of_2026("50 % stays, filled", 4.0, 981.55, True),
    _of_2026("70 % stays, filled", 5.6, 1067.53, True),
)
#: The first peaks (N) of the three filled lattices without stays, read on the figure 7 of 2026
FIRST_PEAKS = (250.0, 214.0, 231.0)
#: The loads (N) that the bare lattices keep at a shortening of 2.5 mm, from the lowest to the
#: highest curve, by the depth of the stays (mm): read on the figures 7 to 9 of 2026, which draw the
#: tests of 2024 on the strands too; one curve apart, at 100 N, is left out at 4 mm
AFTER_PEAK = {0.0: (80.0, 83.0), 0.8: (185.0, 270.0), 4.0: (200.0, 250.0), 5.6: (226.0, 352.0)}
#: The impacts printed in 2026 (figure 12), by the depth of the stays and whether it is filled:
#: the warming (kg CO2-eq), the acidification (kg SO2-eq) and the eutrophication (kg PO4-eq)
IMPACTS = {
    (0.0, False): (3.85e-2, 9.45e-5, 11.47e-6),
    (4.0, False): (4.84e-2, 12.15e-5, 14.98e-6),
    (5.6, False): (5.25e-2, 13.25e-5, 16.38e-6),
    (0.0, True): (4.60e-2, 10.88e-5, 20.63e-6),
    (4.0, True): (5.61e-2, 13.62e-5, 24.37e-6),
    (5.6, True): (5.98e-2, 14.63e-5, 25.22e-6),
}
