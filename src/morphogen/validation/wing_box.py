"""A tailored composite wing box, its bend-twist coupling measured: the record of Wijayratne
(2004), NASA/CR-2004-212650, a box of IM7/VR56-19 whose covers of unbalanced angle plies
twist it when it bends, loaded as a cantilever at the corners of its tip.

**The report.** D. D. Wijayratne, *Validation of Design and Analysis Techniques of Tailored
Composite Structures*, NASA/CR-2004-212650, December 2004 (a thesis of the George
Washington University, prepared for NASA Langley Research Center under cooperative
agreement NCC1-03008), NASA Technical Reports Server 20040200977: distribution public, the
determination of its rights "GOV_PUBLIC_USE_PERMITTED" (:data:`WING_BOX`). morphoGen ships
no copy of it: :func:`fetch_wing_box_report` downloads it (85 pages, :data:`REPORT_SIZE`
bytes) and checks its SHA-256 sum (:data:`REPORT_SHA256`). The values below are transcribed
from it, each with its table or page (the pages printed on the report, 12 less than those of
the PDF file); none is morphoGen's.

**The box** (:data:`GEOMETRY`, :data:`LAYUPS`, :data:`BRACKETS`; the report's pages 10-13,
29-31): two covers 14 in wide and 33 in long, 1 in of their length potted in a frame
clamped to a wall, the 32 in left free; two webs 12 in apart (the chord of the box), the
covers 2.27 in apart (its height), 1 in of each cover beyond each web (the flanges held by
the fixtures, Fig. 2-5); angle brackets bonded at the four corners outside the webs,
aluminium 7075-T6 of 1/16 in at the top, the composite at the bottom. The covers are 14
plies, 0.086 in, the upper ``[35/90/35/(45/90)2]s`` and the lower ``[-35/90/-35/(-45/90)2]s``
in the axes of each cover whose normal points out of the box (so that their fibres are
parallel seen from above: the circumferentially asymmetric layup that couples bending and
twist); the webs ``[+-45]s``, 0.050 in. The axes: ``x`` from the root to the tip, ``y``
from the trailing edge to the leading edge, ``z`` up (Fig. 3-2), the angles of the plies
from ``x`` toward ``y`` in the axes of each wall whose third axis is its outward normal.

**The material** (:data:`MATERIAL`): IM7 fibres in the VR56-19 resin, by vacuum-assisted
resin transfer moulding. ``E11`` 20.1 Msi (8 coupons, Table 2-1), ``E22`` 1.47 Msi (10
coupons, Table 2-3), ``nu12`` 0.310 (Table 2-2). The shear modulus is the report's
ambiguity: 0.64 Msi in its text (from the resin's data sheet, p. 21) and in its
closed-form code (the Appendix), 1.53 Msi in its Table 3-1, whose values its finite
element model took (p. 31). The strengths (:data:`STRENGTHS`, Table 3-4) come from the data
sheets and from nominal values of carbon/epoxy.

**The tests** (Chapter 4, Chapter 5): a vertical force at the bottom trailing-edge corner
(BTE) or at the bottom leading-edge corner (BLE), 0.4 in inboard of the tip (31.6 in from
the root), up to 100 lb, and to failure at the BTE corner (Table 4-2). Four transducers on
the upper cover at the tip, 4 in apart from the trailing to the leading edge
(:data:`DCDT_CHORD`, Fig. 4-2), give the displacements of Table 5-1
(:data:`TIP_DISPLACEMENTS`), the report's bending (the mean of the two corners) and twist
(their difference over the 12 in) at 50, 80 and 100 lb (Tables 5-5 and 5-7,
:data:`BEND_TWIST`), beside the predictions of its closed-form code and of its finite
element model; back-to-back gauges give the axial strains at the root (Table 5-2,
:data:`ROOT_STRAINS`), across the upper cover (Table 5-4, :data:`UPPER_COVER_STRAINS`) and
across the tip (Table 5-9, :data:`TRANSVERSE_STRAINS`). The box first failed at 231 lb, a
bracket that came off the upper cover; the report's finite element model put the first
ply failure, ply 14 of the lower cover, at 225 to 230 lb (:data:`FAILURE`).

**morphoGen's model.** :func:`box_section` meshes the cross-section of the box, its walls
and their plies (one or more 6-node triangles through each ply), each ply's material
turned to its fibres in the axes of its wall, for
:func:`~morphogen.homogenization.beam_sections.section_stiffness` (Timoshenko's 6 x 6 with
the couplings of the anisotropic section); :func:`cantilever` solves the prismatic
cantilever under a force at a point of its section; :func:`closed_form` runs the report's
closed-form code again (its Appendix), the box of Rehfield and Cheung.

Units: inches, pounds, psi.
"""

from __future__ import annotations

import hashlib
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The record: the report's citation, where it is, and the rights that NASA's server gives it
WING_BOX = {
    "citation": "D. D. Wijayratne (2004), Validation of Design and Analysis Techniques of "
    "Tailored Composite Structures, NASA/CR-2004-212650, NASA Langley Research Center, "
    "Hampton, Virginia (thesis, The George Washington University, August 2004; "
    "cooperative agreement NCC1-03008)",
    "ntrs": "20040200977",
    "record": "https://ntrs.nasa.gov/citations/20040200977",
    "distribution": "PUBLIC",
    "rights": "GOV_PUBLIC_USE_PERMITTED",
    "pages": 85,
}
#: The PDF of the report on NASA's Technical Reports Server (it redirects to a copy)
REPORT_URL = "https://ntrs.nasa.gov/api/citations/20040200977/downloads/20040200977.pdf"
#: The size of the PDF of the report, in bytes
REPORT_SIZE = 10254467
#: The SHA-256 sum of the PDF of the report
REPORT_SHA256 = "0d48c10b2639cdea9427c4cefc250c390802e181d574e79cc7f3845d05b52469"

#: IM7/VR56-19 (psi): the moduli of Table 3-1 and of the coupons (Tables 2-1 to 2-3), the
#: two shear moduli of the report
MATERIAL = {
    "E11": 20.1e6,  # Table 3-1; Table 2-1: 2.01e7, 8 coupons, sd 583000, CoV 2.9 %
    "E22": 1.47e6,  # Table 3-1; Table 2-3: 10 coupons, sd 11100, CoV 0.8 %
    "nu12": 0.31,  # Table 3-1; Table 2-2: 0.310
    "G12": {
        "text": 0.64e6,  # p. 21, "taken from the resin manufacturer's data sheet"; Appendix
        "table": 1.53e6,  # Table 3-1 (p. 29), "the same" in the finite element model (p. 31)
    },
    # the moduli of the coupons TS-1-1 to TS-1-8 (Table 2-1) and TS-2-1 to TS-2-10 (Table 2-3)
    "E11_coupons": (2.00e7, 1.93e7, 1.98e7, 1.98e7, 1.97e7, 2.06e7, 2.12e7, 2.07e7),
    "E22_coupons": (1.47e6, 1.47e6, 1.45e6, 1.46e6, 1.48e6, 1.49e6, 1.49e6, 1.48e6, 1.48e6, 1.47e6),
}
#: The strengths of the plies (psi, Table 3-4): Xt of a 12K tow (Hexcel's data sheet), Yc and
#: S of the resin's data sheet, Xc and Yt nominal values of carbon/epoxy
STRENGTHS = {"Xt": 400000.0, "Xc": 150000.0, "Yt": 6000.0, "Yc": 103000.0, "S": 17000.0}

#: The box (in): the chord between the webs and the height between the covers (the report's
#: models take both between the middle planes: the code's C and H, the shells of the
#: finite element model without offsets), the width of the covers, the free span, the
#: length potted, the station of the loads and the thicknesses of the walls
GEOMETRY = {
    "chord": 12.0,  # p. 11, Table 3-2, Fig. 3-2, Appendix C = 12
    "height": 2.27,  # p. 11, Fig. 2-5, Appendix H = 2.27 (Table 3-2 gives the webs 2 x 31.6)
    "width": 14.0,  # p. 10, Fig. 2-5, Fig. 3-5 (1 in beyond each web, for the fixtures)
    "span": 32.0,  # p. 10, 33 in of which 1 in potted
    "potted": 1.0,  # p. 10
    "load_station": 31.6,  # p. 30, p. 44: 0.4 in inboard of the tip
    "cover_thickness": 0.086,  # Table 3-2, p. 18 (C1 +-0.008, C2 +-0.009 in along the panel)
    "web_thickness": 0.050,  # Table 3-2
    "thickness_variation": {"C1": 0.008, "C2": 0.009},  # p. 17, Figs. 2-11 and 2-12
}
#: The stacking sequences from the inner face of each wall outward, the angles in the axes of
#: the wall whose normal points out of the box (Table 3-2; the sequences of the Appendix)
LAYUPS = {
    "upper": (35, 90, 35, 45, 90, 45, 90, 90, 45, 90, 45, 35, 90, 35),
    "lower": (-35, 90, -35, -45, 90, -45, 90, 90, -45, 90, -45, -35, 90, -35),
    "web": (45, -45, -45, 45),
}
#: The brackets (p. 10, p. 13, Table 3-3): the upper two cut from angles of aluminium 7075-T6
#: of 1/16 in, the lower two of the composite, [+-45]s, 0.070 in (Table 3-3: 0.156 in of
#: cover and bracket less the cover's 0.086, 0.120 of web and bracket less the web's 0.050);
#: the lengths of their legs are not given
BRACKETS = {
    "upper": {"material": "aluminium_7075_t6", "thickness": 0.0625},
    "lower": {"material": "IM7/VR56-19", "layup": (45, -45, -45, 45), "thickness": 0.070},
}

#: The positions of the transducers of the tip along the chord, from the trailing edge (in,
#: Fig. 4-2, Table 4-1); the accuracy of the transducers, 0.5 % of their range of 0.5 in
DCDT_CHORD = {52: 0.0, 53: 4.0, 55: 8.0, 57: 12.0}
DCDT_ACCURACY = 0.0025  # in, p. 46
#: The displacements of the tip at 100 lb (in, Table 5-1): (finite element model, measured)
TIP_DISPLACEMENTS = {
    "BTE": {52: (0.219, 0.233), 53: (0.183, 0.197), 55: (0.085, 0.090), 57: (0.028, 0.032)},
    "BLE": {52: (0.028, 0.033), 53: (0.044, 0.043), 55: (0.124, 0.124), 57: (0.163, 0.171)},
}
#: The bending (in) and the twist (rad) of the tip at 50, 80 and 100 lb (Tables 5-5 and 5-7):
#: (closed-form code, finite element model, test)
BEND_TWIST = {
    "BTE": {
        50: {"bending": (0.083, 0.062, 0.066), "twist": (-0.0022, -0.0080, -0.0083)},
        80: {"bending": (0.132, 0.100, 0.105), "twist": (-0.0036, -0.0128, -0.0133)},
        100: {"bending": (0.166, 0.124, 0.133), "twist": (-0.0045, -0.0159, -0.0168)},
    },
    "BLE": {
        50: {"bending": (0.064, 0.048, 0.051), "twist": (-0.0009, 0.0056, 0.0057)},
        80: {"bending": (0.102, 0.077, 0.082), "twist": (-0.0015, 0.0089, 0.0093)},
        100: {"bending": (0.128, 0.100, 0.102), "twist": (-0.0018, 0.0113, 0.0115)},
    },
}
#: The axial strains at the root at 100 lb (microstrain, Table 5-2): (finite element model,
#: measured), the gauges back to back (the odd on the outer face of the upper cover, Table
#: 5-4), placed as Table 4-1 says; 3.0 in from the root edge of the panel (2.0 in from the
#: potting) and 2.0 in from its edges (1.0 in inside the webs), Fig. 4-1
ROOT_STRAINS = {
    "BTE": {1: (-514, -484), 2: (-465, -448), 3: (-175, -152), 4: (-161, -143),
            17: (642, 637), 18: (685, 641), 19: (203, 190), 20: (219, 202)},
    "BLE": {1: (-163, -157), 2: (-155, -146), 3: (-411, -371), 4: (-376, -344),
            17: (182, 175), 18: (189, 177), 19: (496, 457), 20: (534, 487)},
}  # fmt: skip
#: Where the root gauges are, by Table 4-1: (cover, edge)
ROOT_GAUGES = {1: ("upper", "TE"), 2: ("upper", "TE"), 3: ("upper", "LE"), 4: ("upper", "LE"),
               17: ("lower", "LE"), 18: ("lower", "LE"), 19: ("lower", "TE"),
               20: ("lower", "TE")}  # fmt: skip
#: The stations of the gauges (in): from the potting and from the middle of the chord
#: (Fig. 4-1)
GAUGE_STATIONS = {"root": (2.0, 5.0), "middle": (16.0, 0.0), "tip": (28.0, 4.0)}
#: The axial strains of the upper cover at 100 lb, top and bottom gauges (microstrain,
#: Table 5-4)
UPPER_COVER_STRAINS = {
    "BTE": {"TE root": (-484, -448), "LE root": (-152, -143), "middle": (-189, -186),
            "TE tip": (-107, -72), "LE tip": (-12, 30)},
    "BLE": {"TE root": (-157, -146), "LE root": (-371, -344), "middle": (-118, -136),
            "TE tip": (10, -23), "LE tip": (-15, -61)},
}  # fmt: skip
#: The transverse strains of the upper cover at 100 lb, top and bottom gauges (microstrain,
#: Table 5-9)
TRANSVERSE_STRAINS = {
    "BTE": {"middle": (-22, 53), "TE tip": (227, -233), "LE tip": (-257, 276)},
    "BLE": {"middle": (23, 15), "TE tip": (-232, 244), "LE tip": (285, -262)},
}
#: The failure (lb): observed at the BTE corner (p. 53, a bracket debonded from the upper
#: cover at the leading edge of the tip, no damage seen on the panels), and the first ply
#: failure of the report's finite element model (p. 35, Table 3-6: ply 14 of the lower
#: cover, 35 degrees, by the maximum stress, its axial stress 8020 psi at 100 lb BTE)
FAILURE = {
    "observed": 231.0,
    "predicted": (225.0, 230.0),
    "ply": 14,
    "ply_stress": 8020.0,
    "stress_limit": 18237.0,
    "factor": 2.27,
}
#: The displacements of the potting measured during the tests (in, p. 44)
POTTING_MOTION = 1e-5


# -- the report ------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_wing_box_report(directory, *, timeout: float = 120.0) -> Path:
    """The PDF of the report downloaded into ``directory`` (kept if already there with the
    right sum) and checked against :data:`REPORT_SHA256`; its path."""
    path = Path(directory) / "NASA-CR-2004-212650.pdf"
    if path.is_file() and _sha256(path) == REPORT_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with urllib.request.urlopen(REPORT_URL, timeout=timeout) as reply:
        with open(part, "wb") as handle:
            for block in iter(lambda: reply.read(1 << 22), b""):
                handle.write(block)
    part.replace(path)
    if _sha256(path) != REPORT_SHA256:
        path.unlink()
        raise OSError("the report: its SHA-256 sum is not that of NASA/CR-2004-212650")
    return path


# -- the plies, the laminates and the report's closed-form code ------------------------------


def shear_modulus(g12="text") -> float:
    """The shear modulus ``G12`` (psi): ``"text"`` (0.64 Msi), ``"table"`` (1.53 Msi) or a
    value."""
    if isinstance(g12, str):
        return float(MATERIAL["G12"][g12])
    return float(g12)


def ply(g12="text", *, thickness: float | None = None, nu23: float = 0.4):
    """A ply of IM7/VR56-19 (:class:`~morphogen.laminates.Ply`, psi and in) of the cover
    (0.086 / 14 in) unless ``thickness`` says otherwise, with the strengths of Table 3-4 and
    the maximum stress as its criterion, as the report's failure analysis takes it.
    ``G13 = G12`` and ``G23 = E22 / (2 (1 + nu23))``: the report gives neither."""
    from morphogen.laminates import Ply

    g = shear_modulus(g12)
    h = GEOMETRY["cover_thickness"] / len(LAYUPS["upper"]) if thickness is None else thickness
    return Ply.orthotropic("IM7/VR56-19", E1=MATERIAL["E11"], E2=MATERIAL["E22"], G12=g,
                           nu12=MATERIAL["nu12"], thickness=h, density=0.0, G13=g,
                           G23=MATERIAL["E22"] / (2.0 * (1.0 + nu23)),
                           criterion="max_stress", source=WING_BOX["citation"],
                           **STRENGTHS)  # fmt: skip


def laminate(wall: str, g12="text", *, nu23: float = 0.4):
    """The laminate (:class:`~morphogen.laminates.Laminate`) of a wall, ``"upper"``,
    ``"lower"`` or ``"web"``, from its inner face (the bottom of the laminate) outward, in
    the axes of the wall whose normal points out of the box."""
    from morphogen.laminates import Laminate, Layer

    angles = LAYUPS[wall]
    total = GEOMETRY["web_thickness"] if wall == "web" else GEOMETRY["cover_thickness"]
    p = ply(g12, thickness=total / len(angles), nu23=nu23)
    return Laminate([Layer(p, float(a)) for a in angles], name=wall)


def _report_qbar(q: np.ndarray, angle: float) -> np.ndarray:
    """The transformed reduced stiffness of the report's code (its QTransform)."""
    t = math.radians(angle)
    c, s = math.cos(t), math.sin(t)
    a = np.array([[c * c, s * s, 2 * s * c], [s * s, c * c, -2 * s * c],
                  [-s * c, s * c, c * c - s * s]])  # fmt: skip
    r = np.diag([1.0, 1.0, 2.0])
    return np.linalg.inv(a) @ q @ r @ a @ np.linalg.inv(r)


def closed_form(force: float = 100.0, offset: float = -6.0, *, g12="text",
                length: float | None = None, chord: float | None = None,
                height: float | None = None) -> dict:  # fmt: skip
    """The report's closed-form code (its Appendix), run again: the wall stiffnesses
    ``K11``, ``K12``, ``K22`` of each wall from its membrane stiffness ``A`` (eqs. 2-3 to
    2-6), the torsion, coupling and bending stiffnesses ``C44``, ``C45``, ``C55`` of the box
    (as its code writes them) and ``beta2 = C45^2 / (C44 C55)``, the twist (rad) and the
    deflection (in) at ``x = length`` (31.6 in) of the cantilever under ``force`` (lb) at
    ``offset`` (in, toward the leading edge from the middle of the chord: -6 the BTE corner,
    +6 the BLE corner), eqs. 3-7 and 3-8."""
    length = GEOMETRY["load_station"] if length is None else float(length)
    c = GEOMETRY["chord"] if chord is None else float(chord)
    h = GEOMETRY["height"] if height is None else float(height)
    e11, e22, nu12 = MATERIAL["E11"], MATERIAL["E22"], MATERIAL["nu12"]
    nu21 = nu12 * e22 / e11
    d = 1.0 - nu12 * nu21
    q = np.array([[e11 / d, nu12 * e22 / d, 0.0], [nu12 * e22 / d, e22 / d, 0.0],
                  [0.0, 0.0, shear_modulus(g12)]])  # fmt: skip

    def walls(angles, thickness):
        a = sum(_report_qbar(q, float(t)) for t in angles) * thickness / len(angles)
        return (a[0, 0] - a[0, 1] ** 2 / a[1, 1], a[0, 2] - a[0, 1] * a[1, 2] / a[1, 1],
                a[2, 2] - a[1, 2] ** 2 / a[1, 1])  # fmt: skip

    k11u, k12u, k22u = walls(LAYUPS["upper"], GEOMETRY["cover_thickness"])
    k11l, k12l, k22l = walls(LAYUPS["lower"], GEOMETRY["cover_thickness"])
    _, _, k22w = walls(LAYUPS["web"], GEOMETRY["web_thickness"])
    c44 = (c * h) ** 2 / (c + h) ** 2 * ((k22u + k22l) * c + 2.0 * k22w * h)
    c45 = (c * h) ** 2 / (2.0 * (c + h)) * (k12l - k12u)
    c55 = c * h**2 / 4.0 * (k11u + k11l)
    beta2 = c45**2 / (c44 * c55)
    f = force / (c44 * c55 * (1.0 - beta2))
    return {
        "K_upper": (k11u, k12u, k22u), "K_lower": (k11l, k12l, k22l), "K22_web": k22w,
        "C44": c44, "C45": c45, "C55": c55, "beta2": beta2,
        "twist": f * (c55 * offset * length + c45 * length**2 / 2.0),
        "bending": f * (c45 * offset * length**2 / 2.0 + c44 * length**3 / 3.0),
    }  # fmt: skip


# -- the cross-section -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Wall:
    """A rectangle of the section, ``lower``-``upper`` (chord, height), its plies across
    ``through`` (0: along the chord, 1: along the height) from its ``-normal`` face, each
    ``(angle, thickness, phase)``, its ``normal`` (+-1 along ``through``)."""

    name: str
    lower: tuple
    upper: tuple
    through: int
    normal: int
    plies: tuple

    def interfaces(self, per_ply: int) -> np.ndarray:
        start = self.lower[self.through] if self.normal > 0 else self.upper[self.through]
        steps = [h / per_ply for _, h, _ in self.plies for _ in range(per_ply)]
        return start + self.normal * np.concatenate([[0.0], np.cumsum(steps)])

    def ply_of(self, point) -> int:
        """The ply (from the inner face) at a point across the wall."""
        x = float(point[self.through])
        start = self.lower[self.through] if self.normal > 0 else self.upper[self.through]
        depth = (x - start) * self.normal
        edges = np.cumsum([h for _, h, _ in self.plies])
        return int(min(np.searchsorted(edges, depth), len(self.plies) - 1))

    def axes(self, angle: float) -> np.ndarray:
        """The axes of a ply turned by ``angle`` in the wall (rows: fibre, across it,
        normal) in the axes of the section (chord, height, beam axis)."""
        n = np.zeros(3)
        n[self.through] = self.normal
        x = np.array([0.0, 0.0, 1.0])
        y = np.cross(n, x)
        t = math.radians(angle)
        return np.array([math.cos(t) * x + math.sin(t) * y, -math.sin(t) * x + math.cos(t) * y,
                         n])  # fmt: skip


@dataclass
class BoxSection:
    """The meshed cross-section of the box (:func:`box_section`): the ``mesh``
    (:class:`~morphogen.mesh.triangles.TriMesh` of 6-node triangles, the chord along ``x``
    from the trailing edge, ``y`` up, the beam along ``z`` from the root to the tip, the
    origin in the middle of the box), and for each element its ``wall`` (its name), its
    ``ply`` (from the wall's inner face, 0 first), its ``angle`` (degrees, in the axes of the
    wall; NaN in the aluminium) and the ``axes`` of its ply (rows: fibre, across it,
    normal, in the axes of the section). Phase 1 is the composite, phase 2 the aluminium of
    the brackets."""

    mesh: object
    wall: np.ndarray
    ply: np.ndarray
    angle: np.ndarray
    axes: np.ndarray

    def materials(self, g12="text", *, nu23: float = 0.4) -> dict:
        """The materials of the phases (:class:`~morphogen.homogenization.materials.
        Material`): the ply, transversely isotropic about its fibre (``E33 = E22``,
        ``G13 = G12``, ``nu13 = nu12``, ``G23 = E22 / (2 (1 + nu23))``), and the aluminium
        7075-T6 of morphoGen's library."""
        from morphogen.homogenization.materials import Material
        from morphogen.library import entry

        g = shear_modulus(g12)
        e1, e2, nu12 = MATERIAL["E11"], MATERIAL["E22"], MATERIAL["nu12"]
        s = np.zeros((6, 6))
        s[0, 0], s[1, 1], s[2, 2] = 1.0 / e1, 1.0 / e2, 1.0 / e2
        s[0, 1] = s[1, 0] = s[0, 2] = s[2, 0] = -nu12 / e1
        s[1, 2] = s[2, 1] = -nu23 / e2
        s[3, 3], s[4, 4], s[5, 5] = 2.0 * (1.0 + nu23) / e2, 1.0 / g, 1.0 / g
        out = {1: Material.anisotropic(np.linalg.inv(s))}
        if np.any(self.mesh.phase == 2):
            alloy = entry(BRACKETS["upper"]["material"])
            out[2] = Material(young=alloy.value("young", "psi"), poisson=alloy.value("poisson"))
        return out

    def problem(self, materials, **options):
        """The cell of the prismatic beam (:class:`~morphogen.homogenization.beam_sections.
        BeamProblem`, its reference axis through the middle of the box): its
        :meth:`~morphogen.homogenization.beam_sections.BeamProblem.timoshenko` stiffness
        and its :meth:`~morphogen.homogenization.beam_sections.BeamProblem.fields`."""
        from morphogen.homogenization.beam_sections import BeamProblem

        options.setdefault("solver", "direct")
        return BeamProblem(self.mesh.layer(), materials, axis=2, reference=(0.0, 0.0),
                           prismatic=True, **options)  # fmt: skip

    def fields(self, problem, resultants, shear=(0.0, 0.0)) -> dict:
        """The strains and stresses of the elements of the section (their means; Voigt
        order in the axes of the section, the axial components third) under the
        ``resultants`` ``(N, M1, M2, M3)`` and the ``shear`` forces ``(Q2, Q3)`` about the
        middle of the box, and the stresses of the plies in their axes, ``(sigma_1,
        sigma_2, tau_12)`` (NaN in the aluminium)."""
        out = problem.fields(resultants=resultants, shear=shear)
        n = self.mesh.n_elements
        strain = out["strain"].reshape(n, 3, 6).mean(axis=1)  # the three tetrahedra of each
        stress = out["stress"].reshape(n, 3, 6).mean(axis=1)
        full = np.empty((n, 3, 3))
        index = ((0, 5, 4), (5, 1, 3), (4, 3, 2))
        for i in range(3):
            for j in range(3):
                full[:, i, j] = stress[:, index[i][j]]
        turned = np.einsum("eij,ejk,elk->eil", self.axes, full, self.axes)
        plies = np.stack([turned[:, 0, 0], turned[:, 1, 1], turned[:, 0, 1]], axis=1)
        plies[np.isnan(self.angle)] = np.nan
        return {"strain": strain, "stress": stress, "ply_stress": plies}


def _graded(a: float, b: float, fine_a: float, fine_b: float, size: float,
            ratio: float) -> np.ndarray:  # fmt: skip
    """Points from ``a`` to ``b``: steps from ``fine_a`` at ``a`` and ``fine_b`` at ``b``
    growing by ``ratio`` up to ``size`` (``a`` and ``b`` included)."""
    length = b - a
    left, right = [0.0], [0.0]
    h, g = fine_a, fine_b
    while True:
        hh, gg = min(h, size), min(g, size)
        if length - left[-1] - right[-1] <= hh + gg:
            break
        if hh <= gg:
            left.append(left[-1] + hh)
            h *= ratio
        else:
            right.append(right[-1] + gg)
            g *= ratio
    middle = np.linspace(
        left[-1], length - right[-1], max(1, math.ceil((length - left[-1] - right[-1]) / size)) + 1
    )
    return a + np.concatenate([left[:-1], middle, (length - np.array(right[:-1]))[::-1]])


def _lines(breaks: np.ndarray, size: float, ratio: float) -> np.ndarray:
    """The lines of a direction: the breaks, and between them steps graded from the gaps
    next to each up to ``size``."""
    breaks = np.unique(np.round(breaks, 12))
    gaps = np.diff(breaks)
    out = [breaks]
    for k, gap in enumerate(gaps):
        if gap <= size:
            continue
        fine_a = min(gaps[k - 1] if k > 0 else size, size)
        fine_b = min(gaps[k + 1] if k + 1 < len(gaps) else size, size)
        out.append(_graded(breaks[k], breaks[k + 1], fine_a, fine_b, size, ratio))
    return np.unique(np.round(np.concatenate(out), 12))


def _walls(walls, height: float, brackets: float, tc: float) -> list[_Wall]:
    c, w = GEOMETRY["chord"] / 2.0, GEOMETRY["width"] / 2.0
    tw = GEOMETRY["web_thickness"]
    hc = height / 2.0

    def plies(angles, thickness, phase=1):
        return tuple((float(a), thickness / len(angles), phase) for a in angles)

    out = {
        "upper": _Wall("upper", (-w, hc - tc / 2), (w, hc + tc / 2), 1, 1,
                       plies(LAYUPS["upper"], tc)),
        "lower": _Wall("lower", (-w, -hc - tc / 2), (w, -hc + tc / 2), 1, -1,
                       plies(LAYUPS["lower"], tc)),
        "LE web": _Wall("LE web", (c - tw / 2, -hc + tc / 2), (c + tw / 2, hc - tc / 2), 0, 1,
                        plies(LAYUPS["web"], tw)),
        "TE web": _Wall("TE web", (-c - tw / 2, -hc + tc / 2), (-c + tw / 2, hc - tc / 2), 0,
                        -1, plies(LAYUPS["web"], tw)),
    }  # fmt: skip
    if brackets > 0.0:
        if brackets > w - c - tw / 2:
            raise ValueError("brackets: legs within the flanges, the covers beyond the outer "
                             f"faces of the webs ({w - c - tw / 2:g} in)")  # fmt: skip
        inner = hc - tc / 2  # the inner faces of the covers
        for top, spec in ((1, BRACKETS["upper"]), (-1, BRACKETS["lower"])):
            t = spec["thickness"]
            if "layup" in spec:
                layers = plies(spec["layup"], t)
            else:  # the aluminium, two layers of elements across it
                layers = ((float("nan"), t / 2, 2), (float("nan"), t / 2, 2))
            for side, edge in ((1, "LE"), (-1, "TE")):
                face = c + tw / 2  # the outer faces of the webs
                xs = sorted((side * face, side * (face + brackets)))
                ys = sorted((top * inner, top * (inner - t)))
                name = f"{'upper' if top > 0 else 'lower'} {edge} bracket"
                out[name + " (flange)"] = _Wall(name, (xs[0], ys[0]), (xs[1], ys[1]), 1, -top,
                                                layers)  # fmt: skip
                xs = sorted((side * face, side * (face + t)))
                ys = sorted((top * (inner - t), top * (inner - brackets)))
                out[name + " (leg)"] = _Wall(name, (xs[0], ys[0]), (xs[1], ys[1]), 0, side,
                                             layers)  # fmt: skip
    if walls is None:
        return list(out.values())
    unknown = set(walls) - set(out)
    if unknown:
        raise ValueError(f"walls: among {', '.join(out)}, got {sorted(unknown)}")
    return [out[name] for name in walls]


def box_section(size: float = 0.25, *, per_ply: int = 1, ratio: float = 1.4,
                height: float | None = None, cover_thickness: float | None = None,
                brackets: float = 0.0, walls=None) -> BoxSection:  # fmt: skip
    """The cross-section of the box (:class:`BoxSection`): the covers 14 in wide and their
    flanges, the webs, and ``brackets`` the length (in) of the legs of the four angle
    brackets outside the webs (0: none; the report gives their thickness, not their legs,
    at most the 0.975 in of a flange beyond a web), ``height`` between the middle planes of
    the covers (2.27 in), ``cover_thickness`` that of the covers (0.086 in, their plies of
    equal thickness); ``walls`` a subset of them by name (``"upper"``, ``"lower"``,
    ``"LE web"``, ``"TE web"``, ``"upper LE bracket (flange)"``...; all by default).
    ``per_ply`` elements through each ply, the elements along the walls graded from the
    thickness of the plies next to them up to ``size`` (in), by the ``ratio`` of
    neighbouring steps; quadrilaterals cut into two 6-node triangles."""
    from morphogen.mesh.triangles import TriMesh
    from morphogen.orientations import matrix_to_euler

    height = GEOMETRY["height"] if height is None else float(height)
    tc = GEOMETRY["cover_thickness"] if cover_thickness is None else float(cover_thickness)
    chosen = _walls(walls, height, float(brackets), tc)
    across = [[], []]  # the breaks along the chord and along the height
    for wall in chosen:
        for d in (0, 1):
            across[d].extend((wall.lower[d], wall.upper[d]))
        across[wall.through].extend(wall.interfaces(int(per_ply)))
    lines = [_lines(np.array(b), float(size), float(ratio)) for b in across]
    nodes: dict[tuple, int] = {}
    tris, owner = [], []

    def node(x, y):
        key = (round(float(x), 9), round(float(y), 9))
        return nodes.setdefault(key, len(nodes))

    for k, wall in enumerate(chosen):
        xs = lines[0][(lines[0] >= wall.lower[0] - 1e-9) & (lines[0] <= wall.upper[0] + 1e-9)]
        ys = lines[1][(lines[1] >= wall.lower[1] - 1e-9) & (lines[1] <= wall.upper[1] + 1e-9)]
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                a, b = node(xs[i], ys[j]), node(xs[i + 1], ys[j])
                c, d = node(xs[i + 1], ys[j + 1]), node(xs[i], ys[j + 1])
                tris.extend([(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)])
                owner.extend([k, k])
    points = np.array(list(nodes), dtype=float)
    tris = np.array(tris, dtype=np.int64)
    owner = np.array(owner)
    centres = points[tris].mean(axis=1)
    ply_index = np.array([chosen[o].ply_of(p) for o, p in zip(owner, centres, strict=True)])
    angle = np.array([chosen[o].plies[p][0] for o, p in zip(owner, ply_index, strict=True)])
    phase = np.array([chosen[o].plies[p][2] for o, p in zip(owner, ply_index, strict=True)])
    axes = np.empty((len(tris), 3, 3))
    kinds: dict[tuple, int] = {}
    cell = np.zeros(len(tris), dtype=np.int64)
    rows = []
    for e, (o, a) in enumerate(zip(owner, angle, strict=True)):
        g = np.eye(3) if np.isnan(a) else chosen[o].axes(a)
        axes[e] = g
        key = (chosen[o].through, chosen[o].normal, round(float(np.nan_to_num(a)), 9))
        if key not in kinds:
            kinds[key] = len(rows)
            rows.append(g)
        cell[e] = kinds[key]
    mesh = TriMesh(points, tris, phase, points.min(axis=0), points.max(axis=0),
                   periodic=False, metadata={"mesher": "wing_box"}, cell=cell,
                   orientations=matrix_to_euler(np.array(rows)))  # fmt: skip
    names = np.array([chosen[o].name for o in owner])
    return BoxSection(mesh.quadratic(), names, ply_index, angle, axes)


# -- the cantilever ----------------------------------------------------------------------------


def cantilever(stiffness, force, point, *, station: float, at: float) -> dict:
    """The prismatic cantilever of Timoshenko's stiffness ``stiffness`` (6 x 6 about its
    reference axis, in the order ``(e, g12, g13, k1, k2, k3)`` of
    :data:`~morphogen.homogenization.beam_sections.TIMOSHENKO`), clamped at ``x = 0``,
    under a ``force`` ``(F_x, F_y, F_z)`` at the point ``point`` ``(y, z)`` of the section
    at ``x = station``: the ``displacement`` ``(u_x, u_y, u_z)`` and the ``rotation`` of the
    reference axis at ``x = at``, small, with ``g12 = u_y' - rotation_z``, ``g13 = u_z' +
    rotation_y``; and the ``resultants`` ``(N, Q2, Q3, M1, M2, M3)`` at the root."""
    f = np.asarray(force, dtype=float).reshape(3)
    y, z = (float(v) for v in point)
    # the resultants at x: R0 + R1 (station - x) for x < station, none beyond
    r0 = np.array([f[0], f[1], f[2], y * f[2] - z * f[1], z * f[0], -y * f[0]])
    r1 = np.array([0.0, 0.0, 0.0, 0.0, -f[2], f[1]])
    compliance = np.linalg.inv(np.asarray(stiffness, dtype=float))
    a, b = compliance @ r0, compliance @ r1
    s, x = float(station), float(at)
    e = min(x, s)
    once = a * e + b * (s * e - e * e / 2.0)  # the integrals of the strains up to e
    twice = a * e * e / 2.0 + b * (s * e * e / 2.0 - e**3 / 6.0)
    rotation = once[3:]
    turned = twice[3:] + (x - e) * once[3:]  # the integrals of the rotations up to x
    displacement = np.array([once[0], once[1] + turned[2], once[2] - turned[1]])
    return {"displacement": displacement, "rotation": rotation, "resultants": r0 + r1 * s}


def corner(load: str) -> tuple[float, float]:
    """The point of the section where a load is applied: the bottom corner at the trailing
    (``"BTE"``) or the leading edge (``"BLE"``), under the lower cover (in)."""
    sign = {"BTE": -1.0, "BLE": 1.0}[load]
    return (sign * GEOMETRY["chord"] / 2.0,
            -GEOMETRY["height"] / 2.0 - GEOMETRY["cover_thickness"] / 2.0)  # fmt: skip


__all__ = [
    "BEND_TWIST",
    "BRACKETS",
    "DCDT_ACCURACY",
    "DCDT_CHORD",
    "FAILURE",
    "GAUGE_STATIONS",
    "GEOMETRY",
    "LAYUPS",
    "MATERIAL",
    "POTTING_MOTION",
    "REPORT_SHA256",
    "REPORT_SIZE",
    "REPORT_URL",
    "ROOT_GAUGES",
    "ROOT_STRAINS",
    "STRENGTHS",
    "TIP_DISPLACEMENTS",
    "TRANSVERSE_STRAINS",
    "UPPER_COVER_STRAINS",
    "WING_BOX",
    "BoxSection",
    "box_section",
    "cantilever",
    "closed_form",
    "corner",
    "fetch_wing_box_report",
    "laminate",
    "ply",
    "shear_modulus",
]
