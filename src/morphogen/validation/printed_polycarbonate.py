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

* :func:`bead_section`, :func:`bead_image`, :func:`bead_stiffness`: the periodic cell of the
  sheet, built of the printed beads of :mod:`morphogen.models.beads` from the porosity of the
  scans and the pitch: the rounding of the beads that leaves this porosity, the height over
  which they are bonded, and the stiffness of their stack per unit modulus of the polymer.
  The pores end in cusps thinner than any voxel, which an image closes: the cell opens them
  down to the height bonded (see :func:`bead_image`).
* :func:`orthotropic_constants`: the elastic constants in the plane of the sheet that the
  three tests give. The shear modulus comes out twice, from the three Young's moduli and
  from the test at 45 degrees alone, and the two Poisson's ratios must obey the symmetry of
  the compliance: two checks of the tests on themselves.
* :func:`compare_moduli`: the moduli of a cell against those measured, in the terms of ASME
  V&V 20 (:mod:`morphogen.validation.comparison`), with the polymer of the moulded
  specimens, or with a polymer whose modulus is the one that the test along the beads
  demands: the tests across the beads then judge the pores and the bonds alone.
  :func:`cell_uncertainties` gives the part of the inputs of the cell.

Axes: the beads along the axis 1, the axis 2 across them in the plane of the sheet, the axis
3 through its thickness. Moduli and stresses in GPa and MPa, lengths in mm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from morphogen.homogenization.postprocess import spatial_modulus
from morphogen.image import VoxelImage
from morphogen.validation.comparison import ValidationComparison, input_uncertainty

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


#: The angles of the load from the beads, in degrees
ANGLES = (0, 45, 90)
#: The inputs of the cell and their standard uncertainties: the porosity (its scatter from
#: slice to slice and the choice of the threshold), the pitch of the beads (mm; the spread of
#: the two slices of :data:`PORES`) and Poisson's ratio of the polymer (the moulded specimens)
INPUTS = {
    "porosity": (0.069, math.hypot(0.0046, 0.006)),
    "pitch": (0.216, 0.010),
    "poisson": (0.40, 0.09),
}


# -- the cell of beads -----------------------------------------------------------------------


@dataclass(frozen=True)
class BeadSection:
    """The section of beads laid ``pitch`` apart in layers of ``layer`` (mm): their ``width``
    (that of the pitch, or more where they overlap) and the ``rounding`` of their corners
    (:class:`~morphogen.models.beads.PrintedBeads`), and the fraction ``bonded`` of the height
    of a layer over which neighbours hold together. ``touching`` is the fraction over which
    they touch: above ``bonded``, the rest is a joint without thickness, open."""

    pitch: float
    layer: float
    width: float
    rounding: float
    touching: float
    bonded: float

    @property
    def pore(self) -> float:
        """The half-width (mm) of a pore between two layers, where it is the widest."""
        return 0.5 * (self.rounding * self.layer - (self.width - self.pitch))

    def model(self):
        """The model of these beads, all along x."""
        from morphogen.models.beads import PrintedBeads

        return PrintedBeads(width=self.width, height=self.layer, rounding=self.rounding,
                            angles=(0.0,), gap=self.pitch - self.width)  # fmt: skip


def _pore_quarter(r: float, u: float) -> float:
    """The area between a rounded corner of radius ``r`` and the plane that it touches, up to
    the distance ``u`` from the point of contact."""
    return r * u - 0.5 * (u * math.sqrt(max(r * r - u * u, 0.0)) + r * r * math.asin(u / r))


def bead_section(
    porosity: float | None = None,
    *,
    pitch: float | None = None,
    layer: float | None = None,
    bonded: float | None = None,
) -> BeadSection:
    """The section of the beads that leaves the ``porosity`` (by default that of the scans at
    0 degrees), for beads ``pitch`` apart in layers of ``layer`` (mm).

    Beads laid side by side, without overlap, leave it with the rounding of
    :func:`~morphogen.models.beads.rounding_for_voids`, and touch over the fraction ``1 -
    rounding`` of the height of the layer. ``bonded`` asks for another fraction at the same
    porosity: more, and the beads are rounder and overlap, up to half-round sides; less, and
    the beads side by side are bonded over the middle of the height where they touch."""
    from morphogen.models.beads import rounding_for_voids

    p = INPUTS["porosity"][0] if porosity is None else float(porosity)
    s = INPUTS["pitch"][0] if pitch is None else float(pitch)
    h = PRINTED_POLYCARBONATE["layer"] if layer is None else float(layer)
    least = rounding_for_voids(p, s, h)
    touching = 1.0 - least
    if bonded is None or bonded <= touching:
        bonded = touching if bonded is None else float(bonded)
        if not bonded > 0.0:
            raise ValueError("bonded: a fraction of the height of the layer, above 0")
        return BeadSection(s, h, s, least, touching, bonded)

    def overlapping(rounding: float) -> tuple[float, float]:
        """The half-width of the pore that leaves the porosity, and the fraction in contact."""
        r = 0.5 * rounding * h
        target = 0.25 * p * s * h
        full = _pore_quarter(r, r)
        u = r if full <= target else brentq(lambda v: _pore_quarter(r, v) - target, 0.0, r,
                                            xtol=1e-15)  # fmt: skip
        return u, 1.0 - rounding + 2.0 * math.sqrt(max(r * r - u * u, 0.0)) / h

    most = overlapping(1.0)[1]
    if bonded > most:
        raise ValueError(f"bonded: beads with half-round sides that leave {p:g} of voids touch "
                         f"over at most {most:.3f} of the height, got {bonded:g}")  # fmt: skip
    rounding = brentq(lambda v: overlapping(v)[1] - bonded, least, 1.0, xtol=1e-13)
    u = overlapping(rounding)[0]
    width = s + 2.0 * (0.5 * rounding * h - u)
    return BeadSection(s, h, width, rounding, float(bonded), float(bonded))


def _layers(section: BeadSection, voxels: int) -> int:
    """The even number of voxels through a layer, within a tenth of cubic voxels, a whole
    number of which spans the height bonded as closely as possible."""
    half = 0.5 * voxels * section.layer / section.pitch
    counts = np.arange(max(4, math.ceil(0.9 * half)), max(4, math.floor(1.1 * half)) + 1)
    spanned = section.bonded * counts
    miss = np.abs(np.maximum(np.round(spanned), 1.0) - spanned) / counts
    # the closest to cubic voxels among those that miss it by less than a thousandth, or the best
    good = counts[miss <= max(1e-3, miss.min() * (1.0 + 1e-9))]
    return 2 * int(good[np.argmin(np.abs(good - half))])


def bead_image(section: BeadSection, voxels: int = 128, *, cusps: bool = True) -> VoxelImage:
    """The image of a cell of the beads, one pitch by one layer and one voxel along the beads
    (axis 1): ``voxels`` across the beads (axis 2), about as fine through the layer (axis 3).

    Two rounded corners that touch leave a cusp between them, whose thin end no image
    resolves: sampled at the centres of its voxels, the image bonds the beads over too high a
    joint, by a length that falls with the square root of the voxel only, and is too stiff
    across them (by 25 % with 64 voxels in a pitch, 13 % with 256). With ``cusps`` (default)
    the voxels along the joint of two beads are void beyond the height bonded, and those along
    the joint of two layers beyond the flats that touch: the bonds have their true size, and
    the error falls with the size of a voxel (about 1 % with 128). For beads that are not all
    parallel, :func:`morphogen.homogenization.gaps.gap_sample` keeps the thin gaps."""
    n = int(voxels)
    if n < 8:
        raise ValueError("voxels: at least 8 across a bead")
    model = section.model()
    cell = model.cell()
    layers = _layers(section, n)
    image = model.generate(cell).voxelize((1, n, layers))
    if not cusps:
        return image
    data = np.array(image.data)
    # the joints lie on the faces of the cell, the axis of the bead in its middle
    height = np.abs((np.arange(layers) + 0.5) / layers - 0.5)
    data[:, 0, height > 0.5 * section.bonded] = 0
    across = np.abs((np.arange(n) + 0.5) / n - 0.5) * section.pitch
    data[:, across > 0.5 * section.pitch - section.pore, 0] = 0
    return image.with_data(data)


def bead_stiffness(porosity: float | None = None, *, pitch: float | None = None,
                   layer: float | None = None, bonded: float | None = None,
                   poisson: float | None = None, voxels: int = 128,
                   cusps: bool = True) -> np.ndarray:  # fmt: skip
    """The effective stiffness of the stack of beads per unit Young's modulus of the polymer
    (6 x 6, Voigt order 11 22 33 23 31 12, the beads along the axis 1 and the sheet in the
    plane 1-2), by the FFT solver on the cell of :func:`bead_image`; the arguments are those of
    :func:`bead_section`, and ``poisson`` the ratio of the polymer."""
    from morphogen.homogenization import VOID, Material, homogenize

    nu = INPUTS["poisson"][0] if poisson is None else float(poisson)
    section = bead_section(porosity, pitch=pitch, layer=layer, bonded=bonded)
    image = bead_image(section, voxels, cusps=cusps)
    out = homogenize(image, {0: VOID, 1: Material(young=1.0, poisson=nu)},
                     properties=["stiffness"], tol=1e-5)  # fmt: skip
    return np.asarray(out["stiffness.periodic"]["tensor"])


def sheet_moduli(stiffness) -> dict[int, float]:
    """Young's moduli of a sheet (6 x 6 stiffness, the beads along the axis 1) under a load
    in its plane at each of the :data:`ANGLES` from the beads."""
    angles = np.radians(ANGLES)
    directions = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))])
    return {
        a: float(e) for a, e in zip(ANGLES, spatial_modulus(stiffness, directions), strict=True)
    }


def cell_uncertainties(*, polymer: str = "moulded", bonded: float | None = None,
                       voxels: int = 64) -> dict[int, float]:  # fmt: skip
    """The relative standard uncertainty of the moduli of the cell due to its
    :data:`INPUTS`, by the angle of the load: first order, central differences of one standard
    uncertainty, uncorrelated inputs. With ``polymer="printed"``, that of the moduli relative
    to the one along the beads (0 at 0 degrees)."""
    _check_polymer(polymer)

    def moduli(**changed):
        found = sheet_moduli(bead_stiffness(**changed, bonded=bonded, voxels=voxels))
        base = found[0] if polymer == "printed" else 1.0
        return {a: e / base for a, e in found.items()}

    centre = moduli()
    slopes: dict[int, dict[str, float]] = {a: {} for a in ANGLES}
    for name, (value, u) in INPUTS.items():
        up, down = moduli(**{name: value + u}), moduli(**{name: value - u})
        for a in ANGLES:
            slopes[a][name] = (up[a] - down[a]) / (2.0 * u * centre[a])
    spreads = {name: u for name, (_, u) in INPUTS.items()}
    return {a: input_uncertainty(slopes[a], spreads) for a in ANGLES}


# -- the tests -------------------------------------------------------------------------------


def _check_polymer(polymer: str) -> None:
    if polymer not in ("moulded", "printed"):
        raise ValueError(f"polymer: 'moulded' or 'printed', got {polymer!r}")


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
    stiffness,
    young: float = 1.0,
    *,
    polymer: str = "moulded",
    numerical: float = 0.0,
    inputs: dict[int, float] | None = None,
    tests=None,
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

    ``numerical`` is the relative standard uncertainty of the computed moduli, and ``inputs``
    that due to the inputs of the cell, by the angle (:func:`cell_uncertainties` with the same
    ``polymer``), added in quadrature to that of the polymer. The scatter of the tests is the
    uncertainty of the data."""
    _check_polymer(polymer)
    if not (math.isfinite(young) and young > 0):
        raise ValueError(f"young: the Young's modulus of the polymer, positive, got {young!r}")
    if not (math.isfinite(numerical) and numerical >= 0):
        raise ValueError("numerical: a relative standard uncertainty, positive or zero")
    tests = TENSION if tests is None else tests
    angles = ANGLES
    relative = {a: e / young for a, e in sheet_moduli(stiffness).items()}
    if polymer == "moulded":
        modulus, deviation = tests["moulded"].young
    else:
        modulus, deviation = (value / relative[0] for value in tests[0].young)
        angles = ANGLES[1:]
    out = {}
    for angle in angles:
        measured, scatter = tests[angle].young
        simulated = float(modulus * relative[angle])
        cell = 0.0 if inputs is None else float(inputs[angle])
        out[angle] = ValidationComparison(
            simulated, measured, numerical=numerical * simulated,
            inputs=simulated * math.hypot(deviation / modulus, cell), data=scatter,
        )  # fmt: skip
    return out


__all__ = [
    "ANGLES",
    "INPUTS",
    "PORES",
    "PRINTED_POLYCARBONATE",
    "TENSION",
    "BeadSection",
    "TensileTests",
    "bead_image",
    "bead_section",
    "bead_stiffness",
    "cell_uncertainties",
    "compare_moduli",
    "orthotropic_constants",
    "sheet_moduli",
]
