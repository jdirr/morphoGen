"""Printed concrete and its interlayers: the interlaboratory study of RILEM TC 304-ADC, and the
strength of a layer interface read from one kind of bending test to predict the others.

**The tests** (:func:`printed_concrete_tests`). Thirty laboratories printed walls of 34 mixes and
cast the same mixes, and broke specimens sawn or cored from them (Bos et al. 2025; Wolfs et al.
2025; Mechtcherine et al. 2025). The directions of a wall are ``u``, along the filaments, ``v``,
across them in the layer, and ``w``, the vertical. The code of an orientation is that of the
study: ``U.W`` in bending is a force along ``u`` on a beam whose axis is ``w``, so that the
tension pulls the layers apart; ``V.U`` and ``W.U`` are beams along the filaments. In splitting,
the direction that comes first is that of the tension: ``W/U`` pulls the layers apart. In
uniaxial tension and in compression it is that of the force (:data:`ACROSS_LAYERS`).

The database of the study (Zenodo, doi:10.5281/zenodo.12200570, licence CC BY 4.0) is an SQLite
file of 23 MB. morphoGen ships a table of it (``data/printed_concrete_tests.csv``): the
specimens cast, or printed without a pause, and cured in water ("default"), one a row, with the
number of their mix, the test, the orientation, the age, the dimensions, the strength (or the
modulus) and the density. The names of the laboratories and of the people, the dates and the
remarks are left out: a mix is a number, in the order of the database. The strengths are those
of the database; they follow from the loads and the dimensions by the elastic formulas of the
standards (:func:`prepare_printed_concrete` checks it). A result of zero or without a value is
left out, and nothing else. :func:`fetch_printed_concrete` downloads the database and checks its
sum, :func:`prepare_printed_concrete` writes the table again.

**The model** (:class:`CrackPlane`, :func:`splitting_ratio`, :class:`StrengthCurves`). The
nominal strength of a specimen of side ``D``, the elastic stress at its peak force, over the
tensile strength ``f_t`` depends only on its shape, on the softening of the cohesive crack and on
``l_ch / D``, ``l_ch = E G_F / f_t^2`` (Hillerborg et al. 1976). A crack in a plane of symmetry
stays in it: a layer interface there breaks the specimen as a bulk of its own strength and energy
would. One curve per test then serves the bulk and the interface, and
:meth:`StrengthCurves.tensile` reads it backwards.

In bending one cohesive crack opens at mid-span of an elastic beam (:class:`CrackPlane`: finite
elements condensed to the plane of the crack). The phase-field cohesive zone model of
:mod:`morphogen.fracture.bending` checks it on a beam with a weaker layer (:func:`bending_ratio`);
on a beam of a perfectly uniform material it damages several sections before one of them opens,
and is then too strong. In splitting the crack meets the wedges under the strips, and the
phase-field model of :mod:`morphogen.fracture.section` gives the curve. The fracture energy was
not measured by the study: it is taken from the literature (:data:`FRACTURE_ENERGY`).

**Compression.** :func:`strength_ratio` compares the directions in which the specimens were
pressed, mix by mix. The pores of a printed concrete lie flat, and partly along the filaments
(:data:`FILAMENT_PORES`, :func:`pore_order`): :func:`cell_strengths` presses a cell with such
pores, those of the model :class:`~morphogen.models.layered_pores.LayeredPores`, to see how much of
the differences they give.
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
import urllib.request
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path

import numpy as np

from morphogen.validation.comparison import ValidationComparison, compare, input_uncertainty

#: The database of the study: its address, size (bytes), MD5 sum as Zenodo publishes it, and the
#: sources
PRINTED_CONCRETE = {
    "file": "2024-06-21_openbis.db",
    "url": "https://zenodo.org/api/records/12200570/files/2024-06-21_openbis.db/content",
    "size": 23334912,
    "md5": "b4d29021128aa04d4ad2bdb4240af177",
    "sources": (
        "RILEM TC 304-ADC (2024), Database of the interlaboratory study on mechanical properties "
        "of 3D printed concrete (ILS-mech), Zenodo, doi:10.5281/zenodo.12200570, CC BY 4.0",
        "F. Bos et al. (2025), Mechanical properties of 3D printed concrete: a RILEM TC 304-ADC "
        "interlaboratory study - approach and main results, Mater. Struct. 58, 183, "
        "doi:10.1617/s11527-025-02686-x",
        "R. Wolfs et al. (2025), Mechanical properties of 3D printed concrete: a RILEM TC 304-ADC "
        "interlaboratory study - flexural and tensile strength, Mater. Struct. 58, 182, "
        "doi:10.1617/s11527-025-02687-w",
        "V. Mechtcherine et al. (2025), Mechanical properties of 3D printed concrete: a RILEM "
        "304-ADC interlaboratory study - compressive strength and modulus of elasticity, Mater. "
        "Struct. 58, 181, doi:10.1617/s11527-025-02688-9",
    ),
}

#: The tests of the table: bending with one and two forces, splitting, uniaxial tension,
#: compression (MPa) and Young's modulus in compression (MPa)
TESTS = ("bending3", "bending4", "splitting", "tension", "compression", "modulus")

#: The orientations of each test whose tension pulls the layers apart
ACROSS_LAYERS = {
    "bending3": ("U.W",),
    "bending4": ("U.W",),
    "splitting": ("W/U", "W.U/V"),
    "tension": ("W",),
}

#: Fracture energies of the literature (N/mm: 1000 times N/m), from notched beams: ``cast`` and
#: between ``layers``. Tang et al.: printed concrete and the same mix cast, the notch between
#: layers in two directions. Kim et al.: concrete against concrete placed 0 (whole), 15, 30 and
#: 60 minutes before. ``bulk``: the value of the case study and its standard uncertainty.
FRACTURE_ENERGY = {
    "bulk": (0.100, 0.030),
    "tang": {"cast": 92.8e-3, "layers": (55.6e-3, 66.4e-3),
             "source": "Y. Tang, J. Xiao, T. Ding, H. Liu, M. Zhang, Trans-layer and inter-layer "
                       "fracture behavior of extrusion-based 3D printed concrete under "
                       "three-point bending, Eng. Fract. Mech. 296 (2024) 109836, "
                       "doi:10.1016/j.engfracmech.2023.109836, section 3.4"},
    "interfaces": {"cast": 123.7e-3, "layers": (103.4e-3, 93.9e-3, 33.9e-3),
                   "source": "K. Kim, S. Park, W. Kim, Y. Jeong, J. Lee, Evaluation of "
                             "shear strength of RC beams with multiple interfaces formed "
                             "before initial setting using 3D printing technology, "
                             "Materials 10 (2017) 1349, doi:10.3390/ma10121349, Table 2"},
}  # fmt: skip

#: Pores and compressive strengths of a printed wall of eight layers scanned by tomography (Zhang
#: et al. 2027). ``zones``: the parts of the height of a layer, from its bottom, with the
#: direction that prevails, ``u`` along the filaments or ``v`` across them. ``shares``: the pores
#: of the top layer within 30 degrees of ``v``, from 30 to 60 degrees and beyond, in four parts
#: of its height from the bottom (Fig. 9). ``volumes``: the pores within 30 degrees of each
#: direction (mm³). ``strengths``: cubes of the top and of the bottom of the wall pressed along
#: ``u`` and ``v`` at 28 days (MPa)
FILAMENT_PORES = {
    "zones": ((0.35, "v"), (0.50, "u"), (0.15, "v")),
    "shares": ((0.426, 0.283, 0.291), (0.363, 0.295, 0.342), (0.326, 0.303, 0.371),
               (0.339, 0.297, 0.364)),
    "volumes": {"u": 3841.0, "v": 3721.0},
    "strengths": {"top": {"u": 67.3, "v": 77.1}, "bottom": {"u": 73.3, "v": 70.2}},
    "source": "C. Zhang, M. Li, X. Zhu, Y. Zhang, Y. Zhang, H. Ye, W. Li, K. Wang, "
              "D.C.W. Tsang, Governing role of layered pore orientation induced by the "
              "extrusion-deposition process in mechanical anisotropy of 3D printed concrete, "
              "Cem. Concr. Res. 213 (2027) 108512, doi:10.1016/j.cemconres.2026.108512",
}  # fmt: skip

_DATA = "printed_concrete_tests.csv"
_COLUMNS = ("mix,test,orientation,age_days,depth_mm,width_mm,span_mm,inner_mm,value_MPa,"
            "density_kg_m3")  # fmt: skip


# -- the tests ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConcreteTest:
    """A specimen of the study: the number of its ``mix``, its ``test`` (one of :data:`TESTS`),
    its ``orientation`` (``"CAST"`` for a cast one), its ``age`` (days), its ``depth`` (mm: that
    of a beam, the side of a cube or the diameter of a cylinder along the force), its ``width``
    (mm, NaN for a cylinder), the ``span`` and ``inner`` span of a beam (mm, NaN if not given),
    its ``value`` (MPa: a strength, or Young's modulus) and its ``density`` (kg/m³, NaN if not
    given)."""

    mix: int
    test: str
    orientation: str
    age: float
    depth: float
    width: float
    span: float
    inner: float
    value: float
    density: float

    @property
    def cast(self) -> bool:
        return self.orientation == "CAST"

    @property
    def cylinder(self) -> bool:
        return math.isnan(self.width)


def printed_concrete_tests() -> list[ConcreteTest]:
    """The specimens of the study shipped with morphoGen (see the module)."""
    text = (resources.files("morphogen.validation") / "data" / _DATA).read_text(encoding="utf-8")
    return _parse(text)


def _parse(text: str) -> list[ConcreteTest]:
    rows = [line for line in text.splitlines() if line and not line.startswith("#")]
    if not rows or rows[0] != _COLUMNS:
        raise ValueError("printed concrete: not the table of the tests")
    out = []
    for line in rows[1:]:
        mix, test, orientation, *numbers = line.split(",")
        values = [float(v) if v else math.nan for v in numbers]
        out.append(ConcreteTest(int(mix), test, orientation, *values))
    return out


@dataclass(frozen=True)
class Series:
    """The specimens of one mix, test and orientation: their ``values`` (MPa), their median
    ``depth`` (mm) and ``age`` (days)."""

    mix: int
    test: str
    orientation: str
    values: np.ndarray
    depth: float
    age: float

    @property
    def mean(self) -> float:
        return float(self.values.mean())

    @property
    def scatter(self) -> float:
        """The coefficient of variation."""
        return float(self.values.std(ddof=1)) / self.mean

    @property
    def uncertainty(self) -> float:
        """The standard uncertainty of the mean, ``s / sqrt(n)`` (MPa)."""
        return float(self.values.std(ddof=1)) / math.sqrt(len(self.values))


def test_series(
    tests: Iterable[ConcreteTest],
    test: str,
    orientation: str | tuple[str, ...],
    *,
    depth: tuple[float, float] = (25.0, 60.0),
    age: float = 21.0,
    reference: dict[int, Series] | None = None,
    least: int = 3,
) -> dict[int, Series]:
    """The :class:`Series` of a ``test`` in an ``orientation`` (or several, pooled), by mix:
    the specimens whose depth lies within ``depth`` (mm; the "mortar scale" of the study by
    default) and at least ``age`` days old, as in the papers of the study; ``least`` of them or
    none. With a ``reference``, only the specimens of its mixes whose age differs from its own by
    at most 11 % of the younger (the rule of the papers); without one, a mix tested at several
    ages keeps those of the age nearest 28 days."""
    if test not in TESTS:
        raise ValueError(f"test: one of {TESTS}, got {test!r}")
    wanted = (orientation,) if isinstance(orientation, str) else tuple(orientation)
    found: dict[int, list[ConcreteTest]] = {}
    for t in tests:
        if (t.test == test and t.orientation in wanted and t.age >= age
                and depth[0] <= t.depth <= depth[1]):  # fmt: skip
            found.setdefault(t.mix, []).append(t)
    out = {}
    for mix, specimens in sorted(found.items()):
        if reference is not None:
            if mix not in reference:
                continue
            target = reference[mix].age
        else:
            target = min((t.age for t in specimens), key=lambda a: abs(a - 28.0))
        kept = [t for t in specimens if abs(t.age - target) <= 0.11 * min(t.age, target)]
        if len(kept) >= least:
            out[mix] = Series(mix, test, "+".join(wanted), np.array([t.value for t in kept]),
                              float(np.median([t.depth for t in kept])),
                              float(np.median([t.age for t in kept])))  # fmt: skip
    return out


test_series.__test__ = False  # type: ignore[attr-defined]  # not a test of pytest


def density_ratios(tests: Iterable[ConcreteTest], *, least: int = 5) -> dict[int, float]:
    """The median density of the printed specimens of each mix over that of its cast ones, all
    tests together (densities outside 1500 to 2700 kg/m³ are slips of units, left out)."""
    found: dict[int, tuple[list[float], list[float]]] = {}
    for t in tests:
        if 1500.0 < t.density < 2700.0:
            found.setdefault(t.mix, ([], []))[int(t.cast)].append(t.density)
    return {mix: float(np.median(printed) / np.median(cast))
            for mix, (printed, cast) in sorted(found.items())
            if min(len(printed), len(cast)) >= least}  # fmt: skip


# -- the model ----------------------------------------------------------------------------------


def _solid(length_ratio: float, strength: float = 1.0, energy: float = 1.0,
           softening: str = "cornelissen") -> dict:  # fmt: skip
    """A material of unit strength in a specimen of unit depth, its modulus 10 000 times its
    strength: ``l_ch / D`` sets its fracture energy."""
    if not (math.isfinite(length_ratio) and length_ratio > 0):
        raise ValueError("length_ratio: l_ch / D, a positive number")
    young = 1.0e4
    return {"young": young, "poisson": 0.2, "strength": strength,
            "toughness": energy * length_ratio / young, "softening": softening}  # fmt: skip


def _softening(name: str):
    """The stress over the strength against the opening ``w f_t / G_F`` of a cohesive crack."""
    if name == "linear":
        return lambda x: np.maximum(1.0 - 0.5 * x, 0.0)
    if name == "exponential":
        return lambda x: np.exp(-x)
    if name == "cornelissen":

        def stress(x):
            y = np.clip(x / 5.1361, 0.0, 1.0)
            return (1.0 + (3.0 * y) ** 3) * np.exp(-6.93 * y) - 28.0 * y * math.exp(-6.93)

        return stress
    raise ValueError(f"softening: linear, exponential or cornelissen, not {name!r}")


class CrackPlane:
    """An elastic beam of unit depth in bending with one cohesive crack at mid-span: the half of
    it, in plane stress, of square elements (``pixels`` over the depth), condensed to the nodes
    of the plane of the crack. ``span`` and ``inner`` span (None: one force) in depths."""

    def __init__(self, *, span: float = 3.0, inner: float | None = None, pixels: int = 60,
                 poisson: float = 0.2):  # fmt: skip
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu

        self.inner = float(inner or 0.0)
        self.span = float(span)
        if not 0.0 <= self.inner < self.span:
            raise ValueError("inner: positive, below the span")
        if int(pixels) < 8:
            raise ValueError("pixels: 8 at least")
        n = int(pixels)
        columns = round((0.5 * span + 0.25) * n)
        i, j = (q.ravel() for q in np.meshgrid(np.arange(columns), np.arange(n), indexing="ij"))
        node = i * (n + 1) + j
        nodes = np.stack([node, node + n + 1, node + n + 2, node + 1], axis=1)
        dofs = np.stack([2 * nodes, 2 * nodes + 1], axis=2).reshape(-1, 8)
        size = 2 * (columns + 1) * (n + 1)
        stiffness = sp.csc_matrix(
            (np.tile(_square(poisson).ravel(), len(dofs)),
             (np.repeat(dofs, 8, axis=1).ravel(), np.tile(dofs, (1, 8)).ravel())),
            shape=(size, size))  # fmt: skip
        support = 2 * round(0.5 * span * n) * (n + 1) + 1
        nose = 2 * (round(0.5 * self.inner * n) * (n + 1) + n) + 1
        # the top of the plane never opens: it holds the beam along its axis
        free = np.setdiff1d(np.arange(size), [support, nose, 2 * n])
        plane = np.searchsorted(free, 2 * np.arange(n))
        solve = splu(stiffness[free][:, free]).solve
        row = stiffness[nose][:, free].toarray().ravel()
        moved = solve(row)  # the nose goes down by one
        forces = np.zeros((len(free), n))
        forces[plane, np.arange(n)] = 1.0
        pushed = solve(forces)
        # the displacements of the plane and the force of the nose: by the deflection, by the
        # forces on the nodes of the plane
        self._moved, self._pushed = moved[plane], pushed[plane]
        self._stiffness = float(stiffness[nose, nose] - row @ moved)
        self._reaction = -(row @ pushed)
        self._share = np.full(n, 1.0 / n)
        self._share[0] *= 0.5

    def strength(self, length_ratio: float, *, softening: str = "cornelissen") -> float:
        """The flexural strength over the tensile one at ``length_ratio = l_ch / D``: the highest
        ``1.5 F (S - S_i) / (b D^2 f_t)`` as the tip of the crack climbs from node to node, the
        stress ``f_t`` at the tip and the ``softening`` law behind it. ``l_ch`` spans 5 pixels at
        least, so that the grid resolves the zone that softens."""
        if not (math.isfinite(length_ratio) and length_ratio > 0):
            raise ValueError("length_ratio: l_ch / D, a positive number")
        if length_ratio * len(self._share) < 5.0:
            raise ValueError(f"length_ratio: {length_ratio:g}, less than 5 pixels: too brittle for "
                             "this grid")  # fmt: skip
        law = _softening(softening)
        # unit modulus, stresses over f_t, openings over G_F / f_t = l_ch f_t / E
        count = len(self._share)
        opening, best = np.zeros(0), 0.0
        for tip in range(count - 1):
            opening = np.append(opening, 0.0)[:tip]
            closed = count - tip
            share = self._share[:tip]
            for _ in range(80):
                s = law(opening)
                slope = (law(opening + 1e-6) - s) / 1e-6
                # the forces of the plane and the deflection: no opening above the tip, the
                # softening below it, the strength at the tip
                a, b = np.zeros((count + 1, count + 1)), np.zeros(count + 1)
                a[:closed, :count], a[:closed, count] = self._pushed[tip:], self._moved[tip:]
                gain = 2.0 * share * slope / length_ratio
                a[closed:count, :count] = gain[:, None] * self._pushed[:tip]
                a[np.arange(closed, count), np.arange(tip)] += 1.0
                a[closed:count, count] = gain * self._moved[:tip]
                b[closed:count] = -share * (s - slope * opening)
                a[count, tip], b[count] = 1.0, -self._share[tip]
                x = np.linalg.solve(a, b)
                new = 2.0 / length_ratio * (self._moved[:tip] * x[count]
                                            + self._pushed[:tip] @ x[:count])  # fmt: skip
                new = np.maximum(new, 0.0)
                change = np.abs(new - opening).max(initial=0.0)
                opening = new
                if change < 1e-8:
                    break
            else:
                raise RuntimeError("CrackPlane: the crack does not converge")
            force = 2.0 * abs(self._stiffness * x[count] + self._reaction @ x[:count])
            value = 1.5 * force * (self.span - self.inner)
            if value < 0.9 * best:
                return best
            best = max(best, value)
        return best


def _square(poisson: float) -> np.ndarray:
    """The stiffness of a square of four nodes in plane stress, of unit modulus."""
    nu = float(poisson)
    law = np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]]) / (1.0 - nu**2)
    out = np.zeros((8, 8))
    for x in (-(3**-0.5), 3**-0.5):
        for y in (-(3**-0.5), 3**-0.5):
            dx = 0.5 * np.array([y - 1.0, 1.0 - y, 1.0 + y, -1.0 - y])
            dy = 0.5 * np.array([x - 1.0, -1.0 - x, 1.0 + x, 1.0 - x])
            b = np.zeros((3, 8))
            b[0, ::2], b[1, 1::2], b[2, ::2], b[2, 1::2] = dx, dy, dy, dx
            out += 0.25 * b.T @ law @ b
    return out


def bending_ratio(
    length_ratio: float,
    *,
    span: float = 3.0,
    inner: float | None = None,
    pixels: int = 40,
    width: float = 0.0625,
    steps: int = 60,
    softening: str = "cornelissen",
    layer: tuple[float, float] | None = None,
    thickness: float = 0.1,
) -> float:
    """The flexural strength of a beam over the tensile strength of its material by the
    phase-field model, at ``length_ratio = l_ch / D``: ``1.5 F (S - S_i) / (b D^2 f_t)`` at the
    peak force of a beam of ``pixels`` over its depth in plane stress, of ``span`` and ``inner``
    span (None: one force) in depths, the phase field ``width`` depths wide. ``layer =
    (strength, energy)``: a layer of ``thickness`` depths at mid-span, with these parts of the
    strength and of the fracture energy of the bulk (a printed beam whose axis crosses the
    layers); no thicker than the band of a crack, about ``pi width / 2``, or several bands share
    it."""
    from morphogen.fracture.bending import BendingSpecimen

    h = 1.0 / pixels
    phases = np.ones((round((span + 0.5) * pixels), pixels), dtype=int)
    materials = {1: _solid(length_ratio, softening=softening)}
    if layer is not None:
        materials[2] = _solid(length_ratio, *layer, softening=softening)
        x = (np.arange(phases.shape[0]) + 0.5) * h - 0.5 * phases.shape[0] * h
        phases[np.abs(x) < 0.5 * thickness] = 2
    beam = BendingSpecimen(phases, h, materials, length=width, span=span, inner_span=inner,
                           plane="stress")  # fmt: skip
    # the deflection of an elastic beam at a nominal stress of 6 f_t, or more for tough beams,
    # past the peak
    reach = max(1.0, 0.6 * math.sqrt(length_ratio))
    result = beam.run(reach * span**2 * 1e-4, math.ceil(reach * steps), stop=0.9)
    if int(np.argmax(result.force)) == len(result.force) - 1:
        raise RuntimeError("bending_ratio: the peak lies beyond the path")
    return 1.5 * result.peak * (span - (inner or 0.0))


def splitting_ratio(
    length_ratio: float,
    *,
    strip: float = 0.1,
    cylinder: bool = False,
    pixels: int = 40,
    width: float = 0.0625,
    steps: int = 60,
    plane: str = "strain",
    softening: str = "cornelissen",
    layer: tuple[float, float] | None = None,
    thickness: float = 0.1,
) -> float:
    """The splitting strength of a cube (or of a ``cylinder``) over the tensile strength of its
    material, at ``length_ratio = l_ch / D``: ``2 F / (pi b D f_t)`` at the first peak of the
    force, where a test driven by its force ends, of a square (a disc) of ``pixels`` across,
    pressed between two strips ``strip`` sides wide that hold it. ``layer``: as in
    :func:`bending_ratio`, a weaker layer in the plane of the forces."""
    from morphogen.fracture.section import SectionSpecimen

    h = 1.0 / pixels
    x = (np.arange(pixels) + 0.5) * h - 0.5
    phases = np.ones((pixels, pixels), dtype=int)
    materials: dict = {0: None, 1: _solid(length_ratio, softening=softening)}
    if layer is not None:
        materials[2] = _solid(length_ratio, *layer, softening=softening)
        phases[np.abs(x) < 0.5 * thickness] = 2
    if cylinder:
        phases[x[:, None] ** 2 + x[None, :] ** 2 > 0.25] = 0
    nodes = np.arange(pixels + 1) * h - 0.5
    held = np.abs(nodes) <= 0.5 * strip + 1e-9
    drives = {name: np.zeros((pixels + 1, pixels + 1), dtype=bool) for name in ("top", "bottom")}
    for i in np.flatnonzero(held):
        solid = np.flatnonzero(phases[min(i, pixels - 1)] | phases[max(i - 1, 0)])
        drives["bottom"][i, solid[0]] = drives["top"][i, solid[-1] + 1] = True
    cube = SectionSpecimen(phases, h, materials, length=width, drives=drives, plane=plane,
                           guard=0.5 * strip + h)  # fmt: skip
    closing_ = 9e-4  # of the side: about twice the stress that splits an elastic cube
    result = cube.run({"top": lambda k, x, y: np.array([0.0, -closing_ * k / steps]),
                       "bottom": lambda k, x, y: np.zeros(2)}, steps)  # fmt: skip
    return 2.0 / math.pi * _first_peak(-result.forces["top"][:, 1])


def _first_peak(force, drop: float = 0.002) -> float:
    """The first maximum of a force after which it falls by more than ``drop`` of it."""
    peak = 0.0
    for value in np.asarray(force, dtype=float):
        if value >= peak:
            peak = float(value)
        elif value < (1.0 - drop) * peak:
            return peak
    raise RuntimeError("splitting_ratio: the peak lies beyond the path")


@dataclass(frozen=True)
class StrengthCurves:
    """The nominal strengths of the tests over the tensile strength against ``lengths =
    l_ch / D`` (``ratios``: by the name of the test, ``"bending3"``, ``"bending4"``,
    ``"splitting"`` and ``"cylinder"``), interpolated in the logarithm of the length. Uniaxial
    tension is the strength itself."""

    lengths: np.ndarray
    ratios: dict[str, np.ndarray]

    @classmethod
    def compute(cls, lengths, *, names=("bending3", "bending4", "splitting", "cylinder"),
                strip: float = 0.1, softening: str = "cornelissen",
                **options) -> StrengthCurves:  # fmt: skip
        """The curves of the tests ``names`` at the ``lengths`` by :class:`CrackPlane` (a span of
        3 depths, the forces of the four-point test one depth apart) and :func:`splitting_ratio`
        (``strip``; ``options``: ``pixels``, ``width``, ``steps``). They bend slowly: one length
        in each factor of 4 keeps the interpolation within 1 %."""
        lengths = np.sort(np.asarray(lengths, dtype=float))
        split = {"strip": strip, "softening": softening, **options}
        out = {}
        for name in names:
            if name in ("bending3", "bending4"):
                beam = CrackPlane(inner=1.0 if name == "bending4" else None)
                values = [beam.strength(x, softening=softening) for x in lengths]
            elif name in ("splitting", "cylinder"):
                values = [splitting_ratio(x, cylinder=name == "cylinder", **split) for x in lengths]
            else:
                raise ValueError(f"names: bending3, bending4, splitting, cylinder, not {name!r}")
            out[name] = np.array(values)
        return cls(lengths, out)

    def ratio(self, test: str, length_ratio: float) -> float:
        """The nominal strength over the tensile one at ``l_ch / D``."""
        if test == "tension":
            return 1.0
        x = np.log(self.lengths)
        value = math.log(length_ratio)
        if not x[0] - 1e-9 <= value <= x[-1] + 1e-9:
            raise ValueError(f"l_ch / D = {length_ratio:.3g}: outside the curves "
                             f"({self.lengths[0]:g} to {self.lengths[-1]:g})")  # fmt: skip
        return float(np.interp(value, x, self.ratios[test]))

    def nominal(self, test: str, tensile: float, young: float, energy: float,
                depth: float) -> float:  # fmt: skip
        """The nominal strength (MPa) of a specimen of ``depth`` (mm) in a ``test``, from the
        ``tensile`` strength and Young's modulus (MPa) and the fracture ``energy`` (N/mm)."""
        return tensile * self.ratio(test, young * energy / tensile**2 / depth)

    def tensile(self, test: str, nominal: float, young: float, energy: float, depth: float,
                *, proportional: float | None = None, exponent: float = 1.0) -> float:  # fmt: skip
        """The tensile strength (MPa) whose specimen has the ``nominal`` strength: the inverse
        of :meth:`nominal`, which grows with the tensile strength. ``proportional``: the
        strength of the bulk, whose fracture energy is ``energy``; the energy is then scaled
        with the strength found to the power ``exponent``, below 2 (1: the opening at which the
        softening ends is kept; 0: the energy is that of the bulk)."""
        from scipy.optimize import brentq

        def scaled(f: float) -> float:
            return energy * (f / proportional) ** exponent

        def miss(f: float) -> float:
            return self.nominal(test, f, young, scaled(f), depth) - nominal

        # the strengths whose l_ch / D lies on the curves
        if proportional is None:
            exponent, proportional = 0.0, 1.0
        reach = young * energy / proportional**exponent / depth / self.lengths[[-1, 0]]
        low, high = reach ** (1.0 / (2.0 - exponent))
        low, high = low * (1 + 1e-9), high * (1 - 1e-9)
        if miss(low) > 0 or miss(high) < 0:
            raise ValueError(f"a {test} strength of {nominal:g} MPa: outside the curves")
        return float(brentq(miss, low, high, xtol=1e-6))


# -- identified and predicted ---------------------------------------------------------------------


@dataclass(frozen=True)
class Concrete:
    """A mix as the model reads it: the :class:`Series` of its ``cast`` beams and of its beams
    across the layers (``layer``, None without them), both in three-point bending, Young's
    modulus ``young`` (MPa) and its relative standard uncertainty ``spread``. Nothing else of
    the study goes into a prediction."""

    cast: Series
    layer: Series | None
    young: float
    spread: float

    def strengths(self, curves: StrengthCurves, energy: float,
                  exponent: float = 1.0) -> tuple[float, float]:  # fmt: skip
        """The tensile strengths (MPa) of the bulk and of the interface (NaN without beams across
        the layers), identified on the two series; the fracture energy of the interface is
        that of the bulk (``energy``, N/mm) times the ratio of the strengths to the power
        ``exponent``."""
        cast, layer = self.cast, self.layer
        bulk = curves.tensile("bending3", cast.mean, self.young, energy, cast.depth)
        if layer is None:
            return bulk, math.nan
        return bulk, curves.tensile("bending3", layer.mean, self.young, energy, layer.depth,
                                    proportional=bulk, exponent=exponent)  # fmt: skip


def concretes(tests: Iterable[ConcreteTest]) -> dict[int, Concrete]:
    """The mixes of the study with cast beams in three-point bending (:class:`Concrete`).
    Young's modulus is that of the cast specimens (its uncertainty that of their mean and 5 %
    for the method), or the median of the other mixes with their scatter."""
    tests = list(tests)
    cast = test_series(tests, "bending3", "CAST")
    layer = test_series(tests, "bending3", ACROSS_LAYERS["bending3"], reference=cast)
    moduli = test_series(tests, "modulus", "CAST")
    known = np.array([s.mean for s in moduli.values()])
    middle, scatter = float(np.median(known)), float(known.std(ddof=1) / known.mean())
    out = {}
    for mix, beams in cast.items():
        young, spread = middle, scatter
        if mix in moduli:
            young = moduli[mix].mean
            spread = math.hypot(moduli[mix].uncertainty / young, 0.05)
        out[mix] = Concrete(beams, layer.get(mix), young, spread)
    return out


def predict(
    concrete: Concrete,
    target: Series,
    curves: StrengthCurves,
    *,
    energy: tuple[float, float] = FRACTURE_ENERGY["bulk"],
    exponent: float = 1.0,
    numerical: float = 0.0,
    shape: float = 0.0,
) -> ValidationComparison:
    """The mean strength of the ``target`` series predicted from the bending of ``concrete``
    alone, against the one measured, in the terms of ASME V&V 20. Across the layers
    (:data:`ACROSS_LAYERS`) the interface breaks, otherwise the bulk. The uncertainty of the
    inputs gathers the means of the beams identified on, Young's modulus, the fracture
    ``energy`` (N/mm, with its standard uncertainty; ``exponent``: as in
    :meth:`Concrete.strengths`) and that of the ``shape`` of the test
    (relative: the strips of a splitting test); ``numerical`` is relative too."""
    across = set(target.orientation.split("+")) <= set(ACROSS_LAYERS.get(target.test, ()))
    if across and concrete.layer is None:
        raise ValueError(f"mix {concrete.cast.mix}: no beams across the layers to identify on")
    test = target.test
    if test == "splitting" and "/" in target.orientation and "." in target.orientation:
        test = "cylinder"

    def strength(cast=0.0, layer=0.0, young=0.0, fracture=0.0) -> float:
        def shifted(series: Series | None, by: float) -> Series | None:
            return series if series is None else replace(series, values=series.values + by)

        moved = Concrete(shifted(concrete.cast, cast), shifted(concrete.layer, layer),
                         concrete.young * (1.0 + young), 0.0)  # fmt: skip
        g = energy[0] * (1.0 + fracture)
        bulk, interface = moved.strengths(curves, g, exponent)
        f = interface if across else bulk
        return curves.nominal(test, f, moved.young, g * (f / bulk) ** exponent, target.depth)

    spreads = {"cast": concrete.cast.uncertainty, "young": concrete.spread,
               "fracture": energy[1] / energy[0]}  # fmt: skip
    if across:
        spreads["layer"] = concrete.layer.uncertainty
    value = strength()
    slopes = {k: (strength(**{k: u}) - strength(**{k: -u})) / (2.0 * u)
              for k, u in spreads.items() if u > 0}  # fmt: skip
    spreads = {k: spreads[k] for k in slopes}
    inputs = math.hypot(input_uncertainty(slopes, spreads), shape * value)
    return compare(value, target.values, numerical=numerical * value, inputs=inputs)


def bias(comparisons) -> tuple[float, float, float]:
    """The geometric mean of the predicted strengths over the measured ones, its standard
    uncertainty from the scatter between the mixes (relative) and that scatter (the standard
    deviation of the logarithm)."""
    logs = np.log([c.simulated / c.measured for c in comparisons])
    if len(logs) < 2:
        raise ValueError("bias: two comparisons at least")
    scatter = float(logs.std(ddof=1))
    return float(math.exp(logs.mean())), scatter / math.sqrt(len(logs)), scatter


def porous_moduli(porosity: float, *, poisson: float = 0.2) -> dict[str, tuple[float, float]]:
    """Young's moduli along the filaments and across the layers, over that of the solid, for a
    small ``porosity`` of two shapes: ``"round"`` pores (the same along both; Mackenzie's 1950
    spheres to the first order) and ``"gaps"`` between the filaments, round tubes along them (the
    law of mixtures along, a dilute plate of circular holes across). First order in the
    porosity."""
    if not 0.0 <= porosity < 0.2:
        raise ValueError("porosity: small, from 0 to 0.2")
    nu = float(poisson)
    spheres = 3.0 * (1.0 - nu) * (9.0 + 5.0 * nu) / (2.0 * (7.0 - 5.0 * nu))
    return {"round": (1.0 - spheres * porosity,) * 2,
            "gaps": (1.0 - porosity, 1.0 - 3.0 * porosity)}  # fmt: skip


# -- compression ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class StrengthRatio:
    """The strength of one series over that of another from mix to mix: the geometric ``mean`` of
    the ratios, its relative standard ``uncertainty``, their ``scatter`` (the standard deviation
    of the logarithm), the ``count`` of the mixes and how many have a ratio ``above`` 1."""

    mean: float
    uncertainty: float
    scatter: float
    count: int
    above: int


def strength_ratio(first: dict[int, Series], second: dict[int, Series]) -> StrengthRatio:
    """The mean strengths of the ``first`` series over those of the ``second``, for the mixes that
    have both (:class:`StrengthRatio`)."""
    logs = np.log([first[m].mean / second[m].mean for m in first if m in second])
    if len(logs) < 2:
        raise ValueError("strength_ratio: two mixes at least with both series")
    scatter = float(logs.std(ddof=1))
    return StrengthRatio(float(math.exp(logs.mean())), scatter / math.sqrt(len(logs)), scatter,
                         len(logs), int(np.count_nonzero(logs > 0)))  # fmt: skip


def pore_order(shares) -> float:
    """The order of pores across the filaments from the ``shares`` of their directions within 30
    degrees of ``v``, from 30 to 60 and beyond (those of :data:`FILAMENT_PORES`): that of the law
    :class:`~morphogen.orientations.PlanarVonMises` with the same difference between the first
    and the last, about ``0.91`` times it for a weak order. Negative: along the filaments."""
    from morphogen.orientations import PlanarVonMises

    near, _, far = (float(x) for x in shares)
    if not (near >= 0 and far >= 0 and near + far <= 1.0 + 1e-9):
        raise ValueError("pore_order: three shares that add up to 1")
    gap = abs(near - far)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    angle = (nodes + 1.0) * math.pi / 12.0  # from 0 to 30 degrees

    def miss(order: float) -> float:
        k = PlanarVonMises(order=order).concentration
        every = 0.5 * math.pi * (np.arange(400) + 0.5) / 400
        law = np.exp(k * (np.cos(2.0 * angle) - 1.0))
        other = np.exp(-k * (np.cos(2.0 * angle) + 1.0))
        whole = np.mean(np.exp(k * (np.cos(2.0 * every) - 1.0))) * 0.5 * math.pi
        return float(weights @ (law - other)) * math.pi / 12.0 / whole - gap

    if gap < 1e-12:
        return 0.0
    if miss(0.99) < 0:
        raise ValueError("pore_order: pores aligned beyond an order of 0.99")
    from scipy.optimize import brentq

    return math.copysign(float(brentq(miss, 0.0, 0.99, xtol=1e-10)), near - far)


def cell_strengths(
    image,
    axes: Iterable[int] = (0, 1, 2),
    *,
    young: float = 36.0e3,
    poisson: float = 0.2,
    tensile: float = 3.5,
    compressive: float = 59.5,
    energy: float = 0.1,
    step: float = 6.25e-5,
    drop: float = 0.005,
) -> np.ndarray:
    """The compressive strengths (MPa) of a periodic cell of concrete with its pores (an image in
    mm, phase 0 the pores), pressed along each of the ``axes``, free across: the largest mean
    stress before it falls by the part ``drop``. The concrete between the pores softens by an
    isotropic damage (:class:`morphogen.homogenization.laws.Damage`, its equivalent strain that
    of de Vree et al. 1995) from the ``tensile`` and ``compressive`` strengths (MPa) and the
    fracture ``energy`` (N/mm), one voxel the width of the band that cracks. Strains grow by
    ``step``. A cell without pores gives ``compressive``, 0.6 % more with the viscosity of the
    damage."""
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.homogenization.materials import Material
    from morphogen.homogenization.paths import LoadingPath

    h = float(min(image.spacing))
    concrete = Material(young=young, poisson=poisson, damage={
        "strength": tensile, "fracture_energy": energy, "length": h, "equivalent": "mises",
        "ratio": compressive / tensile, "viscosity": 0.002})  # fmt: skip
    materials = {0: Material(void=True), 1: concrete}
    # elastic up to more than half of the strength, then in small steps past the peak
    first, last = 0.6 * compressive / young, 3.0 * compressive / young
    path = {"times": [0.0, first / last, 1.0], "strain": [0.0, -first, -last],
            "increments": [3, math.ceil((last - first) / step)]}  # fmt: skip
    out = []
    for axis in axes:
        top = 0.0

        def past(state, axis=axis) -> bool:
            nonlocal top
            stress = -float(np.asarray(state.stress)[axis])
            top = max(top, stress)
            return stress < (1.0 - drop) * top

        problem = NonlinearFFTProblem(image, materials, tol=1e-4, newton_tol=1e-3)
        result = problem.run(LoadingPath.uniaxial(int(axis), **path), monitor=past)
        if -float(result.stress[-1, axis]) >= top:
            raise RuntimeError("cell_strengths: the peak lies beyond the path")
        out.append(top)
    return np.array(out)


# -- the database -------------------------------------------------------------------------------


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def fetch_printed_concrete(directory, *, timeout: float = 120.0) -> Path:
    """The database of the study in ``directory``, downloaded from Zenodo unless it is there with
    the MD5 sum that Zenodo publishes. It also holds names and addresses of laboratories and
    people: keep them out of what you publish."""
    from morphogen.validation._remote import USER_AGENT

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / PRINTED_CONCRETE["file"]
    if path.is_file() and _md5(path) == PRINTED_CONCRETE["md5"]:
        return path
    asked = urllib.request.Request(PRINTED_CONCRETE["url"], headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(asked, timeout=timeout) as answer:
        path.write_bytes(answer.read())
    if _md5(path) != PRINTED_CONCRETE["md5"]:
        path.unlink()
        raise OSError(f"{path.name}: its MD5 sum is not the one Zenodo publishes")
    return path


#: The views of the database read: the name of the test, the columns of the depth (or of the
#: diameter), the width, the spans, the force, the value and the density
_VIEWS = {
    "exp_flex": ("HEIGHT_D2_VALUE", None, "WIDTH_D1_VALUE", "SUPPORTSPANL_VALUE",
                 "LOADSPANONLYFOR4PBENDING_VALUE", "FORCE3PXNORFORCE4PXN_VALUE",
                 "F3PXNORF4PXN_VALUE", "DENSITY_VALUE"),
    "exp_split": ("HEIGHTD_VALUE", "DIAMETERD_VALUE", "DEPTHL_VALUE", None, None,
                  "FORCESPLXN_VALUE", "FSPLXN_VALUE", "DENSITY_VALUE"),
    "exp_tens": ("DEPTH_VALUE", "DIAMETER_VALUE", "WIDTH_VALUE", None, None, None,
                 "FTXN_VALUE", "DENSITY_VALUE"),
    "exp_comp": ("DEPTH_VALUE", "DIAMETER_VALUE", "WIDTH_VALUE", None, None, None,
                 "FCXN_VALUE", "DENSITY_VALUE"),
    "exp_emod": ("DEPTH_VALUE", "DIAMETER_VALUE", "WIDTH_VALUE", None, None, None,
                 "ECSXN_VALUE", "DENSITY_VALUE"),
}  # fmt: skip


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _written(value: float, digits: int) -> str:
    if math.isnan(value) or value <= 0:
        return ""
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def prepare_printed_concrete(database, output=None) -> str:
    """The table of the tests (the text of ``data/printed_concrete_tests.csv``) from the
    ``database`` of the study (:func:`fetch_printed_concrete`), written to ``output`` if given.
    Each strength in bending and in splitting whose force and dimensions are recorded is checked
    against the elastic formula, within 1 %."""
    lines = [
        "# The interlaboratory study of RILEM TC 304-ADC on printed concrete: one specimen a row,",
        "# the specimens cast, or printed without a pause, and cured in water (default).",
        "# Directions: u along the filaments, v across them in the layer, w vertical. Bending:",
        "# force.axis of the beam; splitting: the tension first; tension, compression, modulus:",
        "# the force. No width: a cylinder, its diameter as the depth.",
        f"# Source: {PRINTED_CONCRETE['sources'][0]}.",
        "# Reduced by morphoGen (morphogen.validation.printed_concrete.prepare_printed_concrete):",
        "# results of zero left out; laboratories, people, dates and remarks not kept.",
        _COLUMNS,
    ]
    names = {"exp_split": "splitting", "exp_tens": "tension", "exp_comp": "compression",
             "exp_emod": "modulus"}  # fmt: skip
    rows = []
    uri = f"{Path(database).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as base:
        mixes = {row[0]: n for n, row in enumerate(base.execute(
            "SELECT sample_id FROM material_sample_props_view ORDER BY sample_id"), 1)}  # fmt: skip
        mix_of = {child: mixes[parent] for child, parent in base.execute(
            "SELECT child_id, parent_id FROM sample_parents_view") if parent in mixes}  # fmt: skip
        for view, columns in _VIEWS.items():
            kind = '"3-OR4-POINTBENDING"' if view == "exp_flex" else "NULL"
            wanted = ", ".join(c or "NULL" for c in columns)
            query = (f"SELECT sample_id, TESTORIENTATION, AGE, {kind}, {wanted} "
                     f"FROM {view}_sample_props_view WHERE PROCESSPARAMETERS = 'DEFAULT' "
                     "ORDER BY sample_id")  # fmt: skip
            for sample, orientation, age, points, *numbers in base.execute(query):
                side, diameter, width, span, inner, force, value, density = map(_number, numbers)
                test = names.get(view) or f"bending{int(_number(points))}"
                if math.isnan(side):
                    side, width = diameter, math.nan
                if math.isnan(value) or value <= 0 or math.isnan(side):
                    continue
                if test == "bending4" and not inner > 0:
                    inner = math.nan
                if test == "bending3":
                    inner = math.nan
                    if math.isnan(span) and force > 0:  # the span that gives the strength
                        span = value * width * side**2 / (1.5 * force)
                _check(test, value, force, side, width, span, inner)
                rows.append((mix_of[sample], TESTS.index(test), sample, ",".join([
                    str(mix_of[sample]), test, orientation.replace("_", "/"),
                    _written(_number(age), 0), _written(side, 2), _written(width, 2),
                    _written(span, 1), _written(inner, 1),
                    _written(value, 0 if test == "modulus" else 3),
                    _written(density, 0)])))  # fmt: skip
    lines += [row[-1] for row in sorted(rows)]
    text = "\n".join(lines) + "\n"
    if output is not None:
        Path(output).write_text(text, encoding="utf-8", newline="\n")
    return text


def _check(test, value, force, side, width, span, inner) -> None:
    """A strength of the database against the elastic formula of its test."""
    if test == "bending3":
        found = 1.5 * force * span / (width * side**2)
    elif test == "bending4":
        found = 1.5 * force * (span - inner) / (width * side**2)
    elif test == "splitting" and not math.isnan(width):
        found = 2.0 * force / (math.pi * width * side)
    else:
        return
    if math.isfinite(found) and found > 0 and abs(value / found - 1.0) > 0.01:
        raise ValueError(f"{test}: {value:g} MPa recorded, {found:g} MPa from the force")


__all__ = [
    "ACROSS_LAYERS",
    "FILAMENT_PORES",
    "FRACTURE_ENERGY",
    "PRINTED_CONCRETE",
    "TESTS",
    "Concrete",
    "ConcreteTest",
    "CrackPlane",
    "Series",
    "StrengthCurves",
    "StrengthRatio",
    "bending_ratio",
    "bias",
    "cell_strengths",
    "concretes",
    "density_ratios",
    "fetch_printed_concrete",
    "pore_order",
    "porous_moduli",
    "predict",
    "prepare_printed_concrete",
    "printed_concrete_tests",
    "splitting_ratio",
    "strength_ratio",
    "test_series",
]
