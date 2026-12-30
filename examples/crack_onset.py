"""The load at which the first crack appears at a notch, a hole and a pore, against tests.

The coupled criterion of strength and energy (Leguillon 2002; `morphogen.fracture.onset`, theory
notes §439): the crack that appears has a length of its own, over which the stress was the strength
and whose energy pays for its surface. No parameter is fitted: the strength and the toughness are
those measured on smooth and on cracked specimens.

* `notches`: sharp V-notches in PMMA, the critical intensity of their field: this computation, that
  of Leguillon (2002, by matched asymptotics and finite elements), and the tests of Dunn, Suwito &
  Cunningham (1997) and Yosibash that Leguillon compares it with;
* `plates`: plates with a hole in PMMA and polystyrene (Sapora, Torabi, Etesam & Cornetti 2018,
  the means of three tests), by finite elements of the whole plate, for a hole of 0.5 to 4 mm:
  neither the peak of the stress nor the strength of the plate foresees them;
* `pores`: the stress under which the first crack appears in a glass with 20 % of cylindrical pores,
  from pores of a millimetre to a tenth of a micrometre: the finer the pores, the stronger, up to
  the strength of the glass over the section that they leave.

    python examples/crack_onset.py                  # all of them: about two minutes
    python examples/crack_onset.py notches plates   # those named
"""

import sys
import time

import numpy as np

import morphogen as mg
from morphogen.fracture import CrackOnsetProblem, body_path, notch_onset
from morphogen.fracture.bending import notch_exponent
from morphogen.homogenization import Material
from morphogen.mesh import plane_mesh
from morphogen.models import get_model
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments

#: Leguillon 2002, Table 2: the opening of the notch (degrees), the critical intensity that he
#: computes and that measured (MPa m^(1 - lambda)), the length of the crack (micrometres)
PMMA_NOTCHES = (
    (0, 0.40, 0.41, 10.3),
    (30, 0.41, None, 10.5),
    (45, 0.43, 0.44, 10.6),
    (60, 0.47, 0.57, 10.8),
    (90, 0.72, 0.89, 12.1),
    (120, 1.72, 1.91, 14.6),
    (150, 8.48, None, 20.0),
)
#: Sapora et al. 2018: the thickness of the plates (mm), the toughness K_Ic (MPa m^(1/2)), the
#: strength (MPa), and the load at which they broke (kN) by the diameter of the hole (mm)
PLATES = {
    "PMMA": (10.0, 1.96, 70.5, {0.5: 22.20, 1.0: 17.25, 2.0: 14.60, 4.0: 12.20}),
    "polystyrene": (8.0, 1.40, 30.0, {0.5: 8.73, 1.0: 6.95, 2.0: 5.80, 4.0: 5.05}),
}
#: The sides of these plates (mm)
WIDTH, HEIGHT = 40.0, 100.0


def notches() -> None:
    modulus, strength, toughness = 2300.0 / (1 - 0.36**2), 124.0, 0.394  # MPa, MPa, N/mm
    print("sharp notches in PMMA: the critical intensity (MPa m^(1 - lambda)) and the length of "
          "the crack (micrometres)")  # fmt: skip
    print("  opening   lambda   here   Leguillon   measured     length   Leguillon")
    for opening, theirs, measured, length in PMMA_NOTCHES:
        found, power = notch_onset(opening, strength, toughness, modulus), notch_exponent(opening)
        load, test = found.load * 1e-3 ** (1 - power), "" if measured is None else f"{measured:.2f}"
        print(f"  {opening:7g}  {power:.4f}  {load:5.3f}  {theirs:10.2f}   {test:>8s}   "
              f"{1e3 * found.length:8.1f}  {length:10.1f}")  # fmt: skip


def plates() -> None:
    solid = {0: Material(young=1.0, poisson=0.0), 1: Material(void=True)}
    print("plates 40 mm wide with a central hole: the gross stress at which they break (MPa)")
    print("  material     hole (mm)  measured  strength and energy   length (mm)   the peak alone")
    paths = {}
    for diameter in (0.5, 1.0, 2.0, 4.0):
        ends = [np.array([[WIDTH / 2, HEIGHT / 2, z]]) for z in (0.0, 10.0)]
        hole = Segments(*ends, np.array([diameter / 2]), round_caps=True)
        plate = mg.Domain((WIDTH, HEIGHT, 10.0), periodic=False)
        mesh = plane_mesh(PrimitiveUnion(plate, segments=hole), size=8.0, order=2,
                          min_size=diameter / 12)  # fmt: skip
        edges = [(WIDTH / 2 + side * diameter / 2, HEIGHT / 2) for side in (1, -1)]
        paths[diameter] = body_path(
            mesh, solid, edges, [(1.0, 0.0), (-1.0, 0.0)],
            stress=(0.0, 1.0, 0.0), length=15.0, smallest=0.004,
        )  # fmt: skip
    for name, (thickness, toughness, strength, loads) in PLATES.items():
        for diameter, load in loads.items():
            path, measured = paths[diameter], 1e3 * load / (thickness * WIDTH)
            found = path.onset(strength, 1e3 * toughness**2, stress="mean")
            print(f"  {name:12s} {diameter:8g}  {measured:8.1f}  {found.load:8.1f} "
                  f"({100 * (found.load / measured - 1):+3.0f} %)  {found.length:12.2f}  "
                  f"{strength / path.root:15.1f}")  # fmt: skip


def pores() -> None:
    young, poisson, strength, toughness = 70e3, 0.22, 100.0, 8e-3  # MPa, MPa, N/mm: a glass
    length = young / (1 - poisson**2) * toughness / strength**2
    model = get_model("long_fibers")(radius=1.0, volume_fraction=0.2, min_gap=0.2)
    micro = model.generate(mg.Domain((16.0, 16.0, 8.0), periodic=True), seed=1)
    mesh = plane_mesh(micro, size=0.6, order=2)
    solid = {0: Material(young=young, poisson=poisson), 1: Material(void=True)}
    problem = CrackOnsetProblem(mesh, solid, stress=(0.0, 1.0, 0.0))
    print(f"a glass of {strength:g} MPa and {1e3 * toughness:g} J/m2 with 20 % of cylindrical "
          f"pores (E' Gc / strength^2 = {1e3 * length:.0f} micrometres)")  # fmt: skip
    print("  radius of the pores (micrometres)   first crack (MPa)   its length / radius")
    sizes = (1.0, 1e-1, 1e-2, 1e-3, 1e-4)  # the radius, in mm
    for size, found in zip(sizes, problem.size_effect(sizes, strength, toughness), strict=True):
        length = found.onset.length / size
        print(f"  {1e3 * size:33g}  {found.load:18.1f}  {length:20.3f}")


if __name__ == "__main__":
    cases = {f.__name__: f for f in (notches, plates, pores)}
    for name in sys.argv[1:] or cases:
        started = time.perf_counter()
        cases[name]()
        print(f"  ({time.perf_counter() - started:.0f} s)\n", flush=True)
