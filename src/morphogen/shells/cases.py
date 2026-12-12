"""The cases of Oliveri and Weaver (2027), built as shells and panels of this package: the
benchmarks of a Ritz method for nonlinear anisotropic shells, with the values the paper
reports.

* :func:`rts_layers`, :func:`rts_shell`, :func:`rts_panel`: square panels of plies laid by
  continuous tow shearing (Groh and Weaver 2014), ``[0 ± ⟨45|0⟩]s`` (panel A) and ``[90 ±
  ⟨0|45⟩]s`` (panel B), each ply thickened as ``t0 / cos θ`` where its tows are sheared,
  flat on their bottom face (cured on a tool plate), clamped on their four edges and
  shortened: the loaded edges ``x = ±L/2`` held and each moved inwards by 1 mm per unit
  load factor (the critical factor is then the critical displacement of each edge, in mm,
  as Table 3 of the paper gives it), the other two held across and out of the plane;
  ``TABLE3`` and ``TABLE4``.
* :func:`slit_annular_plate`: the ring cut along a radius, clamped on one side of the cut,
  pulled out of its plane by a line force on the other (Sze, Liu and Lo 2004): rotations
  of hundreds of degrees.
* :func:`hinged_roof`: the cylindrical roof hinged along its straight edges and pushed at
  its centre, a cross-ply ``[90/0/90]``: a snap-through and a snap-back.
* :func:`fan_blade`: a blade whose reference surface is a rational Bézier patch of 5 x 3
  control points (Table 5 of the paper), eight plies steered from a quasi-isotropic root
  to a unidirectional tip and thinning from root to tip and towards its edges, clamped at
  its root and pressed on its face; ``TABLE6``.

Units: N, mm, MPa, as in the paper. What the paper leaves open is said where it is chosen:
the interpretation of the shortening, the conditions of the unloaded edges, the angles of
the steered plies of the blade as linear in its parameter along the span, and the points
of the ring and of the blade where the paper reads its displacements.
"""

from __future__ import annotations

import numpy as np

from morphogen.shells.fields import LaminatePlate
from morphogen.shells.materials import Layer, Orthotropic
from morphogen.shells.panel import Loads, Panel
from morphogen.shells.paths import linear_angle, parametric, sheared_thickness
from morphogen.shells.solid import Shell
from morphogen.shells.solid import orders as _orders
from morphogen.shells.surfaces import Annulus, Cylinder, Plane, bezier

__all__ = ["BLADE", "TABLE3", "TABLE4", "TABLE6", "fan_blade", "hinged_roof", "rts_layers",
           "rts_panel", "rts_shell", "slit_annular_plate", "table1_material", "table2_material",
           "tip_thickness"]  # fmt: skip

#: Table 3 of the paper: the critical displacement of each loaded edge (mm) of the panels
#: of tow-sheared plies, clamped, by their Ritz element (kinematics of the first order,
#: third order, fifth order), the differential quadrature of Groh and Weaver (2014) and 3D
#: finite elements (the finest of their meshes)
TABLE3 = {
    ("A", 100): {"ritz": (0.239, 0.238, 0.238), "dqm": 0.239, "fem": 0.238},
    ("A", 50): {"ritz": (0.910, 0.908, 0.908), "dqm": 0.893, "fem": 0.914},
    ("B", 100): {"ritz": (0.717, 0.722, 0.723), "dqm": 0.735, "fem": 0.726},
    ("B", 50): {"ritz": (2.703, 2.774, 2.801), "dqm": 2.804, "fem": 2.784},
}
#: Table 4: the largest deflection over the thickness at the centre of panel B (L/t = 50)
#: under 11.13 mm of shortening, by the first, third and fifth orders, and 3D elements
TABLE4 = {"ritz": (-2.366, -2.382, -2.398), "fem": -2.400}
#: Table 6: the deflections over the largest thickness of the tip of the fan blade (23 mm)
#: at its leading (A) and trailing (B) edges, by the first, third and fifth orders, and 3D
#: elements
TABLE6 = {"A": {"ritz": (-13.39, -13.72, -14.34), "fem": -14.45},
          "B": {"ritz": (-9.24, -9.58, -10.05), "fem": -10.08}}  # fmt: skip


def table1_material() -> Orthotropic:
    """The orthotropic material of Table 1 of the paper (MPa): ``E11 = 3300``, ``E22 = E33
    = 1100``, ``G12 = G13 = 660``, ``G23 = 440``, ``ν = 0.25`` (Sze, Liu and Lo 2004)."""
    return Orthotropic(3300.0, 1100.0, 1100.0, 660.0, 660.0, 440.0, 0.25, 0.25, 0.25,
                       name="table 1")  # fmt: skip


def table2_material() -> Orthotropic:
    """The carbon-epoxy of Table 2 of the paper (MPa): ``E11 = 150 GPa``, ``E22 = E33 =
    8.8 GPa``, ``G12 = 4.8 GPa``, ``G13 = G23 = 4.0 GPa``, ``ν = 0.35``."""
    return Orthotropic(150e3, 8.8e3, 8.8e3, 4.8e3, 4.0e3, 4.0e3, 0.35, 0.35, 0.35,
                       name="table 2")  # fmt: skip


def rts_layers(panel: str = "A", ratio: float = 100.0, *, length: float = 1000.0,
               origin=(0.0, 0.0)) -> list[Layer]:  # fmt: skip
    """The four plies of panel A (``[0 ± ⟨45|0⟩]s``) or B (``[90 ± ⟨0|45⟩]s``) of the
    nominal span-to-thickness ``ratio`` (the plies ``L / (4 ratio)`` thick where unsheared),
    their angles varying along ``x`` from the line through ``origin``, each sheared ply
    ``t0 / cos(θ - φ)`` thick."""
    if panel not in ("A", "B"):
        raise ValueError("panel: 'A' or 'B'")
    base, centre, edge = (0.0, 45.0, 0.0) if panel == "A" else (90.0, 0.0, 45.0)
    material = table2_material()
    keywords = {"length": float(length), "origin": tuple(origin)}
    plus = linear_angle(centre, edge, base=base, **keywords)
    minus = linear_angle(centre, edge, base=base, sign=-1.0, **keywords)
    thickness = sheared_thickness(
        float(length) / (4.0 * float(ratio)), linear_angle(centre, edge, **keywords)
    )
    return [Layer(material, thickness, plus), Layer(material, thickness, minus),
            Layer(material, thickness, minus), Layer(material, thickness, plus)]  # fmt: skip


def rts_shell(panel: str = "A", ratio: float = 100.0, kinematics="fsdt", inplane: int = 14, *,
              length: float = 1000.0, **keywords) -> Shell:  # fmt: skip
    """Panel A or B as a shell in three dimensions (flat bottom on ``z = 0``, centred on
    the origin), clamped and shortened (see the module): its buckling factor is the
    critical displacement of each loaded edge in mm."""
    half = 0.5 * float(length)
    shell = Shell(Plane((length, length), origin=(-half, -half, 0.0)),
                  rts_layers(panel, ratio, length=length), _orders(kinematics, inplane),
                  offset="bottom", **keywords)  # fmt: skip
    shell.support("xi1-", "xyz", value=(1.0, 0.0, 0.0)).support(
        "xi1+", "xyz", value=(-1.0, 0.0, 0.0)
    )
    shell.support("xi2-", "yz").support("xi2+", "yz")
    return shell


def rts_panel(panel: str = "A", ratio: float = 100.0, *, order: int = 16,
              length: float = 1000.0) -> tuple[Panel, Loads]:  # fmt: skip
    """Panel A or B as a plate of the first order (the classical theory of laminates about
    its flat bottom face, the transverse shear of 5/6) clamped (``CCCC``), its loaded
    edges displaced and held across (``L``), the others held across (``N``); the loads,
    the shortening of 2 mm per unit factor (1 mm each edge)."""
    plate = LaminatePlate(rts_layers(panel, ratio, length=length, origin=(0.5 * length,) * 2),
                          reference="bottom")  # fmt: skip
    return Panel(plate, (length, length), "CCCC", "LNLN", order=order), Loads(shortening=(2.0, 0.0))


def slit_annular_plate(orders=None, *, force: float = 0.1, young: float = 210e3,
                       thickness: float = 0.03e3) -> tuple[Shell, dict]:  # fmt: skip
    """The slit ring (radii 6 and 10 m, 30 mm thick, isotropic, ``ν = 0``; in mm and MPa):
    clamped at the angle 0 (``ξ2 = -1``), its other side of the cut (``ξ2 = 1``) pulled
    along ``z`` by a line force of ``force`` N/mm per unit factor (0.1 kN/m, spread over
    the thickness of its face). Returns the shell and its probes: ``A`` and ``B`` at the
    outer and inner corners of the pulled side, ``C`` at the inner radius half way round
    (the paper reads three points A, B and C whose places it does not give)."""
    if orders is None:
        orders = [[5, 20, 1], [5, 20, 1], [5, 20, 1]]
    material = Orthotropic.isotropic(float(young), 0.0)
    shell = Shell(Annulus(6000.0, 10000.0), [Layer(material, float(thickness))], orders)
    shell.support("xi2-", "xyz")
    shell.load("xi2+", (0.0, 0.0, float(force) / float(thickness)))
    probes = {"A": (1.0, 1.0, 0.0, "z"), "B": (-1.0, 1.0, 0.0, "z"), "C": (-1.0, 0.0, 0.0, "z")}
    return shell, probes


def hinged_roof(orders=None, *, thickness: float = 6.35, angles=(90.0, 0.0, 90.0),
                force: float = 1000.0) -> tuple[Shell, dict]:  # fmt: skip
    """The cylindrical roof (radius 2540 mm, straight edges 508 mm along ``x``, opening 0.2
    rad), a cross-ply of the material of Table 1 (its 0° along the straight edges), hinged
    along its straight edges (``ξ2 = ±1``: the three displacements of their middle lines),
    free on its curved ones, pushed down at its centre by ``force`` N per unit factor on
    its middle surface. Returns the shell and the probe ``centre`` (its vertical
    displacement)."""
    if orders is None:
        orders = _orders("tsdt", 12)
    material = table1_material()
    count = len(angles)
    layers = [Layer(material, float(thickness) / count, float(a)) for a in angles]
    shell = Shell(Cylinder(2540.0, 508.0, 0.2), layers, orders)
    shell.support("xi2-", "xyz", at=0.0).support("xi2+", "xyz", at=0.0)
    shell.load((0.0, 0.0, 0.0), (0.0, 0.0, -float(force)))
    return shell, {"centre": (0.0, 0.0, 0.0, "z")}


#: The control points of the reference surface of the fan blade (Table 5 of the paper,
#: in metres; the first index along the span, the second across the chord)
BLADE = np.array([
    [[0.0, 0.04, -0.018], [0.0, -0.06, 0.018], [0.0, -0.26, -0.018]],
    [[0.375, 0.1685, 0.0914], [0.375, -0.0094, 0.0381], [0.375, -0.2229, -0.0245]],
    [[0.75, 0.6363, 0.5075], [0.75, 0.4011, 0.3632], [0.75, 0.2341, 0.2189]],
    [[1.125, 0.5621, 0.2711], [1.125, 0.2843, 0.0510], [1.125, 0.0211, -0.1542]],
    [[1.5, 0.8756, 0.4434], [1.5, 0.5400, 0.0800], [1.5, 0.2144, -0.2634]],
])  # fmt: skip


def fan_blade(orders=None, *, pressure: float = 0.1, material=None) -> tuple[Shell, dict]:
    """The fan blade: the rational Bézier patch of Table 5 (in mm), eight plies of the
    carbon-epoxy of Table 2 (the paper names Table 1, but its deflections are those of
    the stiffer material: with Table 1 they would be twenty times larger; ``material``
    to choose), ``[0/⟨45|0⟩/⟨90|0⟩/⟨-45|0⟩]s`` (quasi-isotropic at the root,
    unidirectional at the tip, the steered angles linear in the parameter along the span,
    their 0° along the span), each ``1.25 ((1 - ξ2²)(6 - 2(ξ1 + 1)) + 0.3)`` mm thick (63 mm
    at the middle of the root, 23 mm at the tip), clamped at its root (``ξ1 = -1``), its
    face ``ξ3 = 1`` pressed by ``pressure`` N/mm² per unit factor along the normal of the
    undeformed blade. Returns the shell and the probes ``A`` and ``B`` at the edges of its
    tip (the vertical displacement)."""
    if orders is None:
        orders = _orders("tsdt", 12)
    material = table2_material() if material is None else material
    thickness = parametric(lambda a, b: 1.25 * ((1.0 - b**2) * (6.0 - 2.0 * (a + 1.0)) + 0.3))

    def steered(root: float):
        return parametric(lambda a, b: root * (1.0 - 0.5 * (a + 1.0)) + 0.0 * b)

    plies = [0.0, steered(45.0), steered(90.0), steered(-45.0)]
    layers = [Layer(material, thickness, angle) for angle in plies + plies[::-1]]
    shell = Shell(bezier(1000.0 * BLADE), layers, orders)
    shell.support("xi1-", "xyz")
    shell.load("top", float(pressure), normal=True)
    return shell, {"A": (1.0, -1.0, 0.0, "z"), "B": (1.0, 1.0, 0.0, "z")}


def tip_thickness() -> float:
    """The thickness of the tip of the blade at mid-chord (23 mm), the scale of Table 6."""
    return 8 * 1.25 * ((1.0 - 0.0) * (6.0 - 2.0 * 2.0) + 0.3)
