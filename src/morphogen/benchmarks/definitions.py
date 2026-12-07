"""The benchmarks: their geometries, materials, conditions and quantities, given exactly.

Every geometry is a periodic unit cube ``[0, 1]^3`` (any unit of length: the quantities
are given in a form that does not depend on it), described by its exact shapes, not by
an image or a mesh, so that each code discretizes it its own way:

* ``spheres``: spheres of given centres and radius (the union of the balls is the
  phase 1, the rest the phase 0); the centres of the random packing are in the file
  ``random_spheres.csv`` of this package (50 spheres, 30 % of the volume, at least a
  quarter of their radius apart);
* ``struts``: the octet truss, the union of the capsules of radius ``r`` around its
  struts (cylinders whose ends are balls of radius ``r``, which make its nodes);
* ``level_set``: the sheet gyroid, the points where ``|phi| <= t`` with
  ``phi = sin X cos Y + sin Y cos Z + sin Z cos X``, ``X = 2 pi x`` (``Y``, ``Z`` alike).

The quantities of each case are listed with their units and the relative tolerance of
:func:`morphogen.benchmarks.check`; their definitions are those of the page
``docs/benchmarks.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

import numpy as np

#: The version of the definitions: results files name it, and a change of a geometry, a
#: material or a quantity raises it
VERSION = 1
#: The volume fraction of the spheres of the array and of the random packing (spheres),
#: of the simple cubic and face-centred cubic arrays (flow)
SPHERES_FRACTION = 0.3
FLOW_FRACTIONS = {"simple_cubic": 0.2, "face_centred": 0.5}
#: The radius of the struts of the octet truss and the level of the sheet gyroid
OCTET_RADIUS = 0.05
GYROID_LEVEL = 0.3
#: The materials (SI units of the moduli in GPa, the conductivities in W/(m K))
MATRIX = {"young": 3.0, "poisson": 0.35, "conductivity": 0.2}
INCLUSION = {"young": 70.0, "poisson": 0.2, "conductivity": 1.0}
SOLID = {"young": 1.0, "poisson": 0.3}
FLUID = {"viscosity": 1.0}


@dataclass(frozen=True)
class Quantity:
    """A quantity to report: its name in the results files, what it is, its unit and
    the relative tolerance of its check against the reference."""

    name: str
    description: str
    unit: str
    tolerance: float
    required: bool = True


@dataclass(frozen=True)
class Case:
    """A case of a benchmark: its exact geometry (a mapping that JSON writes) and its
    quantities."""

    name: str
    title: str
    geometry: dict
    quantities: tuple[Quantity, ...]

    def quantity(self, name: str) -> Quantity:
        for q in self.quantities:
            if q.name == name:
                return q
        raise KeyError(f"{self.name}: no quantity {name!r}")


@dataclass(frozen=True)
class Benchmark:
    """A benchmark: its physics, the materials of its phases, its conditions and cases."""

    name: str
    title: str
    summary: str
    physics: tuple[str, ...]
    materials: dict
    conditions: str
    cases: tuple[Case, ...]
    notes: tuple[str, ...] = field(default=())

    def case(self, name: str) -> Case:
        for c in self.cases:
            if c.name == name:
                return c
        raise KeyError(f"{self.name}: no case {name!r} (among {[c.name for c in self.cases]})")

    def describe(self) -> dict:
        """The benchmark as data (what ``morphogen benchmark inputs`` writes as JSON)."""
        return {
            "benchmark": self.name,
            "version": VERSION,
            "title": self.title,
            "summary": self.summary,
            "physics": list(self.physics),
            "materials": self.materials,
            "conditions": self.conditions,
            "notes": list(self.notes),
            "cases": {
                c.name: {
                    "title": c.title,
                    "geometry": c.geometry,
                    "quantities": {
                        q.name: {
                            "description": q.description,
                            "unit": q.unit,
                            "tolerance": q.tolerance,
                            "required": q.required,
                        }
                        for q in c.quantities
                    },
                }
                for c in self.cases
            },
        }


def sphere_radius(fraction: float, count: int = 1) -> float:
    """The radius of ``count`` equal spheres that fill ``fraction`` of the unit cube."""
    return (3.0 * fraction / (4.0 * math.pi * count)) ** (1.0 / 3.0)


@cache
def random_centres() -> np.ndarray:
    """The centres of the 50 spheres of the random packing (``random_spheres.csv``)."""
    text = resources.files("morphogen.benchmarks").joinpath("random_spheres.csv").read_text()
    rows = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    centres = np.array([[float(v) for v in row.split(",")] for row in rows])
    centres.flags.writeable = False
    return centres


#: The centres of the spheres of the face-centred cubic array (four per cell)
FCC_CENTRES = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))


def octet_struts() -> tuple[list, list]:
    """The nodes (14: the corners and the face centres of the cube) and the struts (36:
    the 24 diagonals of the faces and the 12 edges of the inner octahedron) of the octet
    truss, each strut a pair of indices of nodes."""
    from morphogen.models.lattice import unit_cell_struts

    struts = unit_cell_struts("octet")
    nodes: list = []
    pairs = []
    for strut in struts:
        ends = []
        for point in strut:
            key = tuple(round(float(v), 12) for v in point)
            if key not in nodes:
                nodes.append(key)
            ends.append(nodes.index(key))
        pairs.append(ends)
    return [list(n) for n in nodes], pairs


def _spheres_geometry(centres, radius: float, note: str) -> dict:
    return {
        "kind": "spheres",
        "box": [1.0, 1.0, 1.0],
        "periodic": True,
        "radius": radius,
        "centres": [list(map(float, c)) for c in centres],
        "note": note,
    }


def _elastic(unit: str, tolerance: float = 0.01) -> tuple[Quantity, ...]:
    return (
        Quantity("C11", "stiffness C_1111 (mean of C11, C22, C33)", unit, tolerance),
        Quantity("C12", "stiffness C_1122 (mean of C12, C13, C23)", unit, tolerance),
        Quantity("C44", "stiffness C_2323 (mean of C44, C55, C66)", unit, tolerance),
    )


def _spheres() -> Benchmark:
    a = sphere_radius(SPHERES_FRACTION)
    b = sphere_radius(SPHERES_FRACTION, 50)
    full = tuple(
        Quantity(f"C{i}{j}", f"stiffness C{i}{j} (Voigt notation)", "GPa", 0.01)
        for i, j in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (1, 2), (1, 3), (2, 3))
    )
    random_quantities = (
        *full,
        Quantity("bulk_modulus", "(C11 + C22 + C33 + 2 (C12 + C13 + C23)) / 9", "GPa", 0.005),
        Quantity(
            "shear_modulus",
            "(C11 + C22 + C33 - C12 - C13 - C23 + 3 (C44 + C55 + C66)) / 15",
            "GPa",
            0.01,
        ),
        *(Quantity(f"K{i}{i}", f"conductivity K{i}{i}", "W/(m K)", 0.005) for i in (1, 2, 3)),
        Quantity("conductivity", "(K11 + K22 + K33) / 3", "W/(m K)", 0.005),
    )
    return Benchmark(
        name="spheres",
        title="Spheres in a matrix: stiffness and conductivity",
        summary=(
            "Glass spheres in an epoxy, 30 % of the volume: the apparent stiffness and "
            "conductivity of a periodic cell under periodic conditions, for a simple cubic "
            "array of spheres and for a random packing of 50 spheres."
        ),
        physics=("elastic", "thermal"),
        materials={"0": {"name": "matrix", **MATRIX}, "1": {"name": "spheres", **INCLUSION}},
        conditions=(
            "periodic: the displacement (temperature) is a uniform strain (gradient) plus a "
            "periodic fluctuation; the apparent tensors relate the means of the stress "
            "(flux) to the macroscopic strain (gradient)"
        ),
        cases=(
            Case(
                "simple_cubic",
                "One sphere at the centre of the cell (a simple cubic array)",
                _spheres_geometry([(0.5, 0.5, 0.5)], a, "radius (0.9 / (4 pi))^(1/3)"),
                (
                    *_elastic("GPa"),
                    Quantity(
                        "conductivity", "conductivity K11 (mean of K11, K22, K33)", "W/(m K)", 0.005
                    ),
                ),
            ),
            Case(
                "random",
                "50 spheres at random, at least a quarter of their radius apart",
                _spheres_geometry(random_centres(), b, "radius (0.9 / (200 pi))^(1/3)"),
                random_quantities,
            ),
        ),
        notes=(
            "Voigt notation: the components 11, 22, 33, 23, 31, 12, the shear strains "
            "engineering (gamma = 2 epsilon), so that C44 is the shear modulus of the plane 23.",
        ),
    )


def _lattice_quantities() -> tuple[Quantity, ...]:
    return (
        Quantity("relative_density", "volume fraction of the solid", "1", 0.005),
        *_elastic("E_s", 0.02),
        Quantity("E100", "Young's modulus along an edge of the cell", "E_s", 0.02),
        Quantity("E111", "Young's modulus along a diagonal of the cell", "E_s", 0.02),
        Quantity("zener_ratio", "2 C44 / (C11 - C12)", "1", 0.02),
        Quantity(
            "mean_von_mises",
            "mean of the von Mises stress over the solid under a uniaxial macroscopic "
            "stress Sigma_11 (its value over Sigma_11)",
            "1",
            0.02,
        ),
        Quantity(
            "von_mises_99",
            "the von Mises stress exceeded in 1 % of the volume of the solid under the "
            "uniaxial macroscopic stress Sigma_11 (over Sigma_11)",
            "1",
            0.05,
        ),
    )


def _lattices() -> Benchmark:
    nodes, struts = octet_struts()
    return Benchmark(
        name="lattices",
        title="Architected cells: the octet truss and the sheet gyroid",
        summary=(
            "Two cells of a porous solid (Young's modulus E_s = 1, Poisson's ratio 0.3), "
            "the void without stiffness: their apparent stiffness under periodic "
            "conditions, its anisotropy, and the stresses in the solid."
        ),
        physics=("elastic",),
        materials={"0": {"name": "void"}, "1": {"name": "solid", **SOLID}},
        conditions="periodic, as in the benchmark spheres; the void carries no stress",
        cases=(
            Case(
                "octet",
                "The octet truss, struts of radius 0.05",
                {
                    "kind": "struts",
                    "box": [1.0, 1.0, 1.0],
                    "periodic": True,
                    "radius": OCTET_RADIUS,
                    "nodes": nodes,
                    "struts": struts,
                    "note": (
                        "the union of the capsules of radius r around the struts (cylinders "
                        "closed by balls of radius r at the nodes), and of their periodic images"
                    ),
                },
                _lattice_quantities(),
            ),
            Case(
                "gyroid",
                "The sheet gyroid, |phi| <= 0.3",
                {
                    "kind": "level_set",
                    "box": [1.0, 1.0, 1.0],
                    "periodic": True,
                    "function": (
                        "phi = sin(2 pi x) cos(2 pi y) + sin(2 pi y) cos(2 pi z) "
                        "+ sin(2 pi z) cos(2 pi x)"
                    ),
                    "solid": f"|phi| <= {GYROID_LEVEL}",
                    "level": GYROID_LEVEL,
                },
                _lattice_quantities(),
            ),
        ),
        notes=(
            "The stiffness is that of the cell, in units of E_s (the stresses averaged over "
            "the whole cell, voids included).",
            "The von Mises stresses: under the uniaxial macroscopic stress Sigma_11 (the "
            "other mean stresses zero), their mean over the volume of the solid and the "
            "value that they exceed in 1 % of it (the 99th percentile of their distribution "
            "by volume), both over Sigma_11; not their largest value, which the edges where "
            "the struts of the octet meet make infinite and which converges slowly.",
        ),
    )


def _flow() -> Benchmark:
    sc = sphere_radius(FLOW_FRACTIONS["simple_cubic"])
    fcc = sphere_radius(FLOW_FRACTIONS["face_centred"], 4)
    b = sphere_radius(SPHERES_FRACTION, 50)

    def array(unit_tolerance: float) -> tuple[Quantity, ...]:
        return (
            Quantity("permeability", "k / a^2 (a the radius of the spheres)", "1", unit_tolerance),
            Quantity(
                "drag",
                "K = 2 / (9 c k / a^2): the drag on a sphere over Stokes'",
                "1",
                unit_tolerance,
            ),
        )

    return Benchmark(
        name="flow",
        title="Stokes flow through arrays and packings of spheres",
        summary=(
            "The creeping flow of a Newtonian fluid around fixed spheres, without slip on "
            "their surface, driven by a mean pressure gradient through a periodic cell: "
            "the permeability of Darcy's law for two arrays and a random packing."
        ),
        physics=("flow",),
        materials={"0": {"name": "fluid", **FLUID}, "1": {"name": "spheres (rigid)"}},
        conditions=(
            "periodic velocity and periodic pressure fluctuation, the flow driven by a "
            "uniform body force (the mean pressure gradient); Stokes equations (no inertia)"
        ),
        cases=(
            Case(
                "simple_cubic",
                "A simple cubic array, 20 % of spheres",
                _spheres_geometry([(0.5, 0.5, 0.5)], sc, "radius (0.6 / (4 pi))^(1/3)"),
                array(0.01),
            ),
            Case(
                "face_centred",
                "A face-centred cubic array, 50 % of spheres",
                _spheres_geometry(FCC_CENTRES, fcc, "radius (1.5 / (16 pi))^(1/3)"),
                array(0.01),
            ),
            Case(
                "random",
                "The random packing of the benchmark spheres, 30 % of spheres",
                _spheres_geometry(random_centres(), b, "radius (0.9 / (200 pi))^(1/3)"),
                (
                    *(
                        Quantity(f"K{i}{i}", f"permeability k{i}{i} / a^2", "1", 0.02)
                        for i in (1, 2, 3)
                    ),
                    Quantity("permeability", "(K11 + K22 + K33) / 3", "1", 0.02),
                    Quantity("drag", "K = 2 / (9 c k / a^2) of the mean permeability", "1", 0.02),
                ),
            ),
        ),
        notes=(
            "k is the permeability of Darcy's law <v> = -(k / mu) grad p, <v> the mean "
            "velocity over the whole cell (the superficial velocity); a the radius of the "
            "spheres and c their volume fraction.",
        ),
    )


@cache
def benchmarks() -> dict[str, Benchmark]:
    """The benchmarks by their names."""
    return {b.name: b for b in (_spheres(), _lattices(), _flow())}


#: Their names, in order
NAMES = ("spheres", "lattices", "flow")


def benchmark(name: str) -> Benchmark:
    """A benchmark by its name (:data:`NAMES`)."""
    try:
        return benchmarks()[name]
    except KeyError:
        raise KeyError(f"benchmark: one of {list(NAMES)}, got {name!r}") from None


def microstructure(name: str, case: str):
    """The morphoGen microstructure of a case: its exact geometry."""
    import morphogen as mg
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Spheres

    geometry = benchmark(name).case(case).geometry
    domain = mg.Domain.cube(1.0, periodic=True)
    if geometry["kind"] == "spheres":
        centres = np.asarray(geometry["centres"], dtype=float)
        radii = np.full(len(centres), float(geometry["radius"]))
        return PrimitiveUnion(domain, spheres=Spheres(centres, radii))
    if geometry["kind"] == "struts":
        model = mg.models.StrutLattice(cell="octet", strut_radius=float(geometry["radius"]))
        return model.generate(domain, seed=0)
    model = mg.models.TPMS(surface="gyroid", variant="sheet", level=float(geometry["level"]))
    return model.generate(domain, seed=0)
