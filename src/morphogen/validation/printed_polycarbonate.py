"""The stiffness of printed polycarbonate: the benchmark AMB2018-03 of NIST's AM Bench 2018.

Sheets of 15 layers of polycarbonate were printed by material extrusion with all their
beads parallel, straight tensile specimens were cut from them at 0, 45 and 90 degrees from
the beads, and their pores were imaged by X-ray tomography (Cole et al. 2020). The
specimens hold neither the contours nor the turns of the beads: their stiffness is that of
a stack of parallel beads and of the pores between them, which a periodic cell gives.

The values here are those of the paper's text and tables (:data:`TENSION`,
:data:`PRINTED_POLYCARBONATE`), and measurements made by morphoGen on its figures 8 and 9
(:data:`PORES`: the pitch of the beads and the size of the pores in one slice at 0 and one
at 45 degrees). Those figures are not to scale: their rows of pores, one layer apart, stand
1.8 times closer than their width allows, so that the width of the specimen (12.7 mm) scales
one axis and the height of a layer (0.127 mm) the other.

* :func:`orthotropic_constants`: the elastic constants in the plane of the sheet that the
  three tests give. The shear modulus comes out twice, from the three Young's moduli and
  from the test at 45 degrees alone, and the two Poisson's ratios must obey the symmetry of
  the compliance: two checks of the tests on themselves.
* :func:`compare_moduli`: the moduli of a cell against those measured, in the terms of ASME
  V&V 20 (:mod:`morphogen.validation.comparison`), with the polymer of the moulded
  specimens, or with a polymer whose modulus is the one that the test along the beads
  demands: the tests across the beads then judge the pores and the bonds alone.

Axes: the beads along the axis 1, the axis 2 across them in the plane of the sheet, the axis
3 through its thickness. Moduli and stresses in GPa and MPa, lengths in mm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.postprocess import spatial_modulus
from morphogen.validation.comparison import ValidationComparison

#: The specimens, their printing and the sources
PRINTED_POLYCARBONATE = {
    "material": "polycarbonate (Stratasys PC, white), extruded at 365 °C in an envelope at 145 °C",
    "specimen": "straight bars of 12.7 mm cut from sheets of 15 layers, all beads parallel",
    "layer": 0.127,  # mm
    "raster_width": 0.2,  # mm, nominal
    "layers": 15,
    "width": 12.7,  # mm
    # the fraction of pores by tomography and its standard deviation from slice to slice;
    # the choice of the threshold adds about 0.006 to it
    "porosity": {0: (0.0690, 0.0046), 45: (0.0695, 0.0042)},
    "threshold": 0.006,
    "voxel": 0.0131,  # mm, of the tomography
    "sources": (
        "D. P. Cole, F. Gardea, T. C. Henry, J. E. Seppala, E. J. Garboczi, K. D. Migler, "
        "C. M. Shumeyko, J. R. Westrich, S. V. Orski, J. L. Gair (2020), AMB2018-03: "
        "Benchmark physical property measurements for material extrusion additive "
        "manufacturing of polycarbonate, Integrating Materials and Manufacturing Innovation "
        "9(4), 358-375, doi:10.1007/s40192-020-00188-y (open copy: PMC10938461)",
        "NIST, AMB2018-03 description, https://www.nist.gov/ambench/amb2018-03-description",
    ),
}

#: Measured by morphoGen on the segmented slices of the paper's figures 8 (0 degrees) and 9
#: (45 degrees), in mm across the beads: the pitch of the beads, the median width and height
#: of a pore. A pixel of the figures is 0.009 mm wide and 0.016 mm high, and a voxel of the
#: scans 0.0131 mm: the thin ends of the pores are not seen, and the bonds between the beads
#: are at most as high as these heights leave them.
PORES = {
    0: {"pitch": 0.216, "width": 0.062, "height": 0.048},
    45: {"pitch": 0.231, "width": 0.062, "height": 0.045},
}


@dataclass(frozen=True)
class TensileTests:
    """The tension tests of one kind of specimen (the paper's table 2): the ``angle`` of the
    load from the beads (degrees; None: moulded), and the mean and the scatter ``(mean,
    deviation)`` of Young's modulus ``young`` (GPa, fitted between 0.2 and 0.5 % of strain),
    of the ``strength`` (MPa), of Poisson's ratio ``poisson`` in the plane of the sheet and of
    the strain at failure ``elongation``. The paper gives neither the number of specimens nor
    the meaning of its ``±``, taken here as a standard deviation."""

    angle: float | None
    young: tuple[float, float]
    strength: tuple[float, float]
    poisson: tuple[float, float]
    elongation: tuple[float, float]


#: The tension tests, by the angle of the load from the beads, and ``"moulded"``
TENSION = {
    0: TensileTests(0.0, (2.04, 0.07), (54.7, 4.4), (0.34, 0.06), (0.0401, 0.0081)),
    45: TensileTests(45.0, (1.44, 0.21), (19.3, 3.5), (0.29, 0.13), (0.0143, 0.0024)),
    90: TensileTests(90.0, (1.51, 0.20), (10.4, 1.8), (0.22, 0.09), (0.0071, 0.0015)),
    "moulded": TensileTests(None, (2.73, 0.13), (58.4, 1.2), (0.40, 0.09), (0.550, 0.273)),
}


def _propagated(function, *values) -> tuple[float, float]:
    """``function`` of ``values``, pairs of a mean and a standard deviation, and its standard
    deviation to the first order (independent values, central differences)."""
    means = [v[0] for v in values]
    variance = 0.0
    for k, (mean, deviation) in enumerate(values):
        step = 1e-5 * abs(mean)
        up, down = list(means), list(means)
        up[k], down[k] = mean + step, mean - step
        variance += ((function(*up) - function(*down)) / (2.0 * step) * deviation) ** 2
    return float(function(*means)), math.sqrt(variance)


def orthotropic_constants(tests=None) -> dict[str, tuple[float, float]]:
    """The elastic constants of the printed sheet in its plane that the ``tests`` give (by
    default :data:`TENSION`), each with its standard deviation (first order, independent
    tests), moduli in GPa.

    ``E1``, ``nu12``: the test along the beads; ``E2``, ``nu21``: the test across them. The
    test at 45 degrees gives the shear modulus twice, from

    ``1/G12 = 4/E45 - 1/E1 - 1/E2 + 2 nu12/E1`` (``G12_moduli``), and from its own strains
    alone, ``G12 = E45 / (2 (1 + nu45))`` (``G12_strains``).

    ``S12_along = nu12/E1`` and ``S12_across = nu21/E2`` (1/GPa) are the same entry of the
    compliance, up to its sign, in an elastic sheet."""
    tests = TENSION if tests is None else tests
    along, diagonal, across = tests[0], tests[45], tests[90]
    return {
        "E1": along.young,
        "E2": across.young,
        "nu12": along.poisson,
        "nu21": across.poisson,
        "G12_moduli": _propagated(
            lambda e1, e2, e45, nu: 1.0 / (4.0 / e45 - (1.0 - 2.0 * nu) / e1 - 1.0 / e2),
            along.young, across.young, diagonal.young, along.poisson,
        ),
        "G12_strains": _propagated(
            lambda e45, nu: e45 / (2.0 * (1.0 + nu)), diagonal.young, diagonal.poisson
        ),
        "S12_along": _propagated(lambda nu, e: nu / e, along.poisson, along.young),
        "S12_across": _propagated(lambda nu, e: nu / e, across.poisson, across.young),
    }  # fmt: skip


def compare_moduli(
    stiffness, young: float, *, polymer: str = "moulded", numerical: float = 0.0, tests=None
) -> dict[int, ValidationComparison]:
    """The Young's moduli of a cell of parallel beads against those measured, by the angle of
    the load from the beads (degrees): :class:`~morphogen.validation.comparison.
    ValidationComparison`, in GPa.

    ``stiffness`` is the effective stiffness of the cell (6 x 6, Voigt order 11 22 33 23 31
    12, the beads along the axis 1 and the sheet in the plane 1-2), computed with a polymer
    of Young's modulus ``young`` in the same unit. The pores carry nothing, so that the
    moduli of the cell are proportional to the polymer's, and are given for

    * ``polymer="moulded"``: that of the moulded specimens, its scatter the uncertainty of
      the input: the three angles are predictions;
    * ``polymer="printed"``: the one with which the cell has the modulus measured along the
      beads, the scatter of that test the uncertainty of the input: 45 and 90 degrees are
      predictions, and 0 is left out.

    ``numerical`` is the relative standard uncertainty of the computed moduli. The scatter of
    the tests is the uncertainty of the data."""
    if not (math.isfinite(young) and young > 0):
        raise ValueError(f"young: the Young's modulus of the polymer, positive, got {young!r}")
    if not (math.isfinite(numerical) and numerical >= 0):
        raise ValueError("numerical: a relative standard uncertainty, positive or zero")
    tests = TENSION if tests is None else tests
    angles = (0, 45, 90)
    radians = np.radians(angles)
    directions = np.column_stack([np.cos(radians), np.sin(radians), np.zeros(3)])
    relative = dict(zip(angles, spatial_modulus(stiffness, directions) / young, strict=True))
    if polymer == "moulded":
        modulus, deviation = tests["moulded"].young
    elif polymer == "printed":
        modulus, deviation = (value / relative[0] for value in tests[0].young)
        angles = angles[1:]
    else:
        raise ValueError(f"polymer: 'moulded' or 'printed', got {polymer!r}")
    out = {}
    for angle in angles:
        measured, scatter = tests[angle].young
        simulated = float(modulus * relative[angle])
        out[angle] = ValidationComparison(
            simulated, measured, numerical=numerical * simulated,
            inputs=float(deviation * relative[angle]), data=scatter,
        )  # fmt: skip
    return out


__all__ = [
    "PORES",
    "PRINTED_POLYCARBONATE",
    "TENSION",
    "TensileTests",
    "compare_moduli",
    "orthotropic_constants",
]
