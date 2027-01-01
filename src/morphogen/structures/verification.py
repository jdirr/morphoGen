"""The verification of the analysis of parts (:mod:`morphogen.structures`) on benchmarks of
published reference values: two of the standard benchmarks of NAFEMS, the elliptic membrane
(LE1) and the thick elliptic plate under pressure (LE10), and Cook's membrane; the thermal
stresses of two more, a solid of revolution heated by a temperature that varies in it
(LE11) and a membrane with a hot spot (T1); the natural frequencies of a third, a tapered
membrane (FV32); and the conduction of heat and its thermal
stresses (:mod:`morphogen.structures.thermal`): the transient (T3) and steady (T4)
benchmarks of NAFEMS, and the thick sphere of Timoshenko and Goodier under a radial flow
of heat.

Each case builds its part with the OpenCascade kernel of gmsh, writes it as a STEP file,
meshes it with 10-node tetrahedra (:func:`~morphogen.io.cad.mesh_cad`), solves it
(:func:`~morphogen.structures.problem.analyze`) and compares the quantity of the benchmark
with its reference value (:class:`Verification`: the value, the reference, the relative
error and whether it lies within the tolerance). :func:`convergence` solves a case on
meshes refined in turn and estimates the error of the finest by Richardson's
extrapolation: the observed order of convergence, the extrapolated value and the grid
convergence index (:func:`grid_convergence`).

``le1``
    NAFEMS LE1: the quarter of an elliptic membrane between the ellipses
    ``(x/2)² + y² = 1`` and ``(x/3.25)² + (y/2.75)² = 1`` (metres), 0.1 thick, of steel
    (E = 210 GPa, ν = 0.3), pulled by a normal traction of 10 MPa on its outer edge, its
    edges on the axes held across them (planes of symmetry): the stress σyy at D (2, 0),
    92.7 MPa. The benchmark is in plane stress, and the plate is computed in plane strain
    (``uz = 0`` on both faces), whose stresses are the same here: the tractions are given
    on the whole boundary of the full membrane (a ring), their resultant vanishes on each
    of its two contours, so that its stresses depend on no elastic constant (Michell's
    theorem), nor on the change of constants that turns plane strain into plane stress.
``le10``
    NAFEMS LE10: the same quarter of ring, 0.6 thick (``-0.3 ≤ z ≤ 0.3``), under a
    pressure of 1 MPa on its upper face, its outer face held across (``ux = uy = 0``) and
    along z on its middle line (``uz = 0`` where the plane ``z = 0`` meets it), its faces
    ``x = 0`` and ``y = 0`` planes of symmetry: the stress σyy at D (2, 0, 0.3),
    -5.38 MPa. The part is made of two solids split along its mid-plane, so that its mesh
    has the nodes of the middle line.
``cook``
    Cook's membrane: the tapered panel of corners (0, 0), (48, 44), (48, 60) and (0, 44)
    clamped on its left edge and sheared by a total vertical force 1 on its right edge,
    E = 1, ν = 1/3, in plane stress: the vertical displacement of the middle of the loaded
    edge (48, 52), 23.96. The panel, 1 thick, is computed in three dimensions free across
    its thickness: its half, held along z on its mid-plane (a plane of symmetry) and in its
    plane on its left face, its faces free (generalized plane stress).
``fv32``
    NAFEMS FV32: the cantilevered tapered membrane, 10 m long, 5 m wide at its root and 1 m
    at its tip, 0.05 m thick, of steel (E = 200 GPa, ν = 0.3, ρ = 8000 kg/m³), clamped in
    its plane at its root: its lowest frequency in its plane, 44.623 Hz (``details``: the six
    lowest, against 44.623, 130.03, 162.70, 246.05, 379.90 and 391.44 Hz;
    :mod:`morphogen.structures.vibration`). Its half thickness, held along z on its mid-plane,
    its face free (generalized plane stress).
``le11``
    NAFEMS LE11: the solid of revolution about the z axis bounded by the spheres of radii
    1 and 1.4 about the origin, a taper and the cylinders ``r = 1/√2`` and ``r = 1``,
    from ``z = 0`` to ``z = 1.79`` (metres; :func:`le11_step`), of steel (E = 210 GPa,
    ν = 0.3, α = 2.3·10⁻⁴/°C) heated from 0 to ``T = r + z`` (°C, ``r = √(x² + y²)``)
    and held along z on its base and its top: the axial stress σzz at A (1, 0, 0), where
    the inner sphere meets the base, -105 MPa. Its quarter, its planes of symmetry held
    across; σzz is the mean over the nodes of the circle of A (``r = 1, z = 0``), on which
    it is the same by symmetry.
``t1``
    NAFEMS T1: a square plate 20 mm wide (E = 100 GPa, ν = 0.3) in plane stress, whose
    hot spot, the disk of radius 1 mm at its centre, has the free thermal strain
    ``αT = 10⁻³`` and the rest none: σyy at D (1, 0), just outside the hot spot, 50 MPa,
    the hoop stress ``EαT/2`` of an infinite plate (-50 MPa inside). Its quarter, its
    edges on the axes held across them, the others free. The hot spot and the plate are
    two solids that share their face (:func:`t1_step`), the hot spot alone expanding, so
    that the thermal strain jumps across its edge; the stresses at the nodes of D are
    averaged over the elements of the plate alone
    (:meth:`~morphogen.structures.problem.StructuralResult.nodal_stresses`, ``solids``).
    The plate, 1 mm thick, is computed in plane strain (``uz = 0`` on both faces) with
    the constants of :func:`plane_strain_constants`, whose stresses in its plane are those
    of the plane stress of the benchmark.
``t3``
    NAFEMS T3: a bar 0.1 m long of steel (k = 35 W/(m K), ρ = 7200 kg/m³, c = 440.5
    J/(kg K)) at 0 °C, its end ``x = 0`` held at 0 °C and its end ``x = 0.1`` at ``100
    sin(πt/40)`` °C, its sides insulated: the temperature at C (0.08 m) at 32 s, 36.60 °C.
    Crank–Nicolson in 128 steps (more as the mesh is refined, the steps and the elements
    refined together); a bar 1 cm square, the heat flowing along it.
``t4``
    NAFEMS T4: a plate 0.6 m x 1.0 m (k = 52 W/(m K)) at 100 °C on its edge ``y = 0``,
    insulated on its edge ``x = 0``, and exchanging heat with air at 0 °C (h = 750 W/(m² K))
    on its two other edges: the temperature at E (0.6, 0.2), 18.25 °C. A slab 5 cm thick,
    its faces insulated.
``sphere``
    The thick hollow sphere of radii 1 and 2 m (E = 200 GPa, ν = 0.3, α = 10⁻⁵/K) whose
    inner face is held at 100 °C and its outer one at 0 °C (Timoshenko and Goodier, §152):
    the steady temperature ``T = 100 (2/r - 1)`` and the hoop stress at the inner face,
    ``σ_t(a) = αE/(1 - ν) (3 ∫ T r² dr / (b³ - a³) - T(a))``, -204.08 MPa. Its octant, the
    three planes of symmetry held across; the temperature of the conduction loads the
    elastic analysis, and the hoop stress is the mean over the nodes of the inner face of
    the half trace of the stresses less the radial one.
"""

from __future__ import annotations

import itertools
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The cases, their quantity, reference value, unit and tolerance (relative), the
#: elements of their default mesh, and the source of their reference
CASES = {
    "le1": {
        "title": "NAFEMS LE1, elliptic membrane",
        "quantity": "sigma_yy at D (2, 0)",
        "reference": 92.7,
        "unit": "MPa",
        "tolerance": 0.01,
        "size": 0.1,
        "curvature": 200,
        "source": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), test LE1",
    },
    "le10": {
        "title": "NAFEMS LE10, thick plate under pressure",
        "quantity": "sigma_yy at D (2, 0, 0.3)",
        "reference": -5.38,
        "unit": "MPa",
        "tolerance": 0.01,
        "size": 0.1,
        "curvature": 12,
        "source": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), test LE10",
    },
    "cook": {
        "title": "Cook's membrane, plane stress",
        "quantity": "vertical displacement at (48, 52)",
        "reference": 23.96,
        "unit": "",
        "tolerance": 0.005,
        "size": 2.0,
        "curvature": 12,
        "source": "R. D. Cook, J. Struct. Div. ASCE 100 (1974) 1851; the converged value "
        "of the literature at the middle of the loaded edge",
    },
    "fv32": {
        "title": "NAFEMS FV32, cantilevered tapered membrane",
        "quantity": "lowest natural frequency",
        "reference": 44.623,
        "unit": "Hz",
        "tolerance": 0.002,
        "size": 0.4,
        "curvature": 0,
        "source": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), test FV32",
    },
    "le11": {
        "title": "NAFEMS LE11, solid cylinder/taper/sphere, temperature loading",
        "quantity": "sigma_zz at A (1, 0, 0)",
        "reference": -105.0,
        "unit": "MPa",
        "tolerance": 0.02,
        "size": 0.06,
        "curvature": 0,
        "source": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), test LE11",
    },
    "t1": {
        "title": "NAFEMS T1, plane stress membrane with a hot spot",
        "quantity": "sigma_yy at D (1, 0), outside the hot spot",
        "reference": 50.0,
        "unit": "MPa",
        "tolerance": 0.015,
        "size": 0.5,
        "curvature": 48,
        "source": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), test T1",
    },
    "t3": {
        "title": "NAFEMS T3, one-dimensional transient heat transfer",
        "quantity": "temperature at C (0.08 m) at 32 s",
        "reference": 36.60,
        "unit": "°C",
        "tolerance": 0.01,
        "size": 0.005,
        "curvature": 0,
        "steps": 128,
        "source": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), test T3",
    },
    "t4": {
        "title": "NAFEMS T4, two-dimensional heat transfer with convection",
        "quantity": "temperature at E (0.6, 0.2)",
        "reference": 18.25,
        "unit": "°C",
        "tolerance": 0.01,
        "size": 0.05,
        "curvature": 0,
        "source": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), test T4",
    },
    "sphere": {
        "title": "Thick sphere under a radial flow of heat",
        "quantity": "hoop stress at the inner face",
        "reference": -1000.0 / 4.9,  # αE/(1 - ν) (3 J / (b³ - a³) - T(a)) = (2/0.7)(200/7 - 100)
        "unit": "MPa",
        "tolerance": 0.01,
        "size": 0.15,
        "curvature": 24,
        "source": "S. P. Timoshenko and J. N. Goodier, Theory of Elasticity, 3rd ed., "
        "McGraw-Hill (1970), §152: the closed form of the steady radial flow",
    },
}
#: The six lowest frequencies of NAFEMS FV32 (Hz)
FV32 = (44.623, 130.03, 162.70, 246.05, 379.90, 391.44)
#: The safety factor of the grid convergence index of three meshes (Roache)
SAFETY_FACTOR = 1.25

_STEEL = (210e3, 0.3)  # MPa


@dataclass
class Verification:
    """A case solved (:func:`verify`): its quantity, the ``value`` computed and the
    ``reference`` of the benchmark, the relative ``tolerance``, the mesh (``mesh``: its
    nodes, elements, order, largest size and representative size), the seconds of the
    run, and other values of the solution (``details``)."""

    case: str
    title: str
    quantity: str
    value: float
    reference: float
    unit: str
    tolerance: float
    mesh: dict = field(default_factory=dict)
    seconds: float = 0.0
    details: dict = field(default_factory=dict)

    @property
    def error(self) -> float:
        """The error relative to the reference."""
        return (self.value - self.reference) / abs(self.reference)

    @property
    def passed(self) -> bool:
        return bool(abs(self.error) <= self.tolerance)

    def to_dict(self) -> dict:
        return {
            "case": self.case,
            "title": self.title,
            "quantity": self.quantity,
            "value": self.value,
            "reference": self.reference,
            "unit": self.unit,
            "error": self.error,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "mesh": self.mesh,
            "seconds": self.seconds,
            "details": self.details,
            "source": CASES[self.case]["source"],
        }


# -- the parts ------------------------------------------------------------------------------------


def sphere_temperature(r, inner: float = 1.0, outer: float = 2.0, hot: float = 100.0):
    """The steady temperature of a hollow sphere of radii ``inner`` and ``outer``, its inner
    face at ``hot`` and its outer one at 0: ``T = hot a (b/r - 1) / (b - a)``."""
    return hot * inner * (outer / np.asarray(r, dtype=float) - 1.0) / (outer - inner)


def sphere_stresses(r, *, young: float = 200e3, poisson: float = 0.3, expansion: float = 1e-5,
                    inner: float = 1.0, outer: float = 2.0,
                    hot: float = 100.0) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The radial and hoop stresses of a hollow sphere free of tractions under the steady
    temperature of :func:`sphere_temperature` (Timoshenko and Goodier, §152)::

        σ_r = 2β ((r³ - a³) J / ((b³ - a³) r³) - I(r) / r³)
        σ_t = β ((2r³ + a³) J / ((b³ - a³) r³) + I(r) / r³ - T(r))

    ``β = αE/(1 - ν)``, ``I(r) = ∫_a^r T ρ² dρ`` and ``J = I(b)``."""
    a, b = float(inner), float(outer)
    r = np.asarray(r, dtype=float)
    scale = hot * a / (b - a)

    def integral(x):
        return scale * (b * (x**2 - a**2) / 2.0 - (x**3 - a**3) / 3.0)

    beta = expansion * young / (1.0 - poisson)
    j, d = integral(b), b**3 - a**3
    radial = 2.0 * beta * ((r**3 - a**3) * j / (d * r**3) - integral(r) / r**3)
    hoop = beta * ((2.0 * r**3 + a**3) * j / (d * r**3) + integral(r) / r**3
                   - sphere_temperature(r, a, b, hot))  # fmt: skip
    return radial, hoop


def _write_step(session, path: Path, unit: str) -> Path:
    from morphogen.io.cad import _finish_step, _write_shapes

    _write_shapes(session, path)  # a product for each solid, named after the file
    _finish_step(path, unit, path.stem)
    return path


def _ring_quarter(occ, z: float) -> list:
    """The quarter (x, y >= 0) of the elliptic ring of LE1 and LE10 at the height z."""
    outer = occ.addDisk(0.0, 0.0, z, 3.25, 2.75)
    inner = occ.addDisk(0.0, 0.0, z, 2.0, 1.0)
    ring, _ = occ.cut([(2, outer)], [(2, inner)])
    quadrant = occ.addRectangle(0.0, 0.0, z, 4.0, 4.0)
    quarter, _ = occ.intersect(ring, [(2, quadrant)])
    return quarter


def ring_step(path, levels) -> Path:
    """The STEP file (metres) of the quarter of elliptic ring of LE1 and LE10 between the
    heights ``levels`` (increasing): a solid between each two, the solids sharing their
    faces."""
    from morphogen.io.cad import _session

    levels = [float(z) for z in levels]
    if len(levels) < 2 or np.any(np.diff(levels) <= 0):
        raise ValueError("levels: two heights or more, increasing")
    path = Path(path)
    with _session("morphogen_verification") as session:
        occ = session.gmsh.model.occ
        volumes = []
        for lower, upper in itertools.pairwise(levels):
            extruded = occ.extrude(_ring_quarter(occ, lower), 0.0, 0.0, upper - lower)
            volumes += [d for d in extruded if d[0] == 3]
        if len(volumes) > 1:
            occ.fragment(volumes[:1], volumes[1:])
        return _write_step(session, path, "meter")


def _panel_step(path, corners, thickness: float, unit: str) -> Path:
    """The STEP file of a panel: the polygon of ``corners`` (x, y) from ``z = 0`` to its
    ``thickness``."""
    from morphogen.io.cad import _session

    with _session("morphogen_verification") as session:
        occ = session.gmsh.model.occ
        points = [occ.addPoint(x, y, 0.0) for x, y in corners]
        lines = [occ.addLine(a, b) for a, b in zip(points, [*points[1:], points[0]], strict=True)]
        face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        occ.extrude([(2, face)], 0.0, 0.0, float(thickness))
        return _write_step(session, Path(path), unit)


def cook_step(path, thickness: float = 0.5) -> Path:
    """The STEP file (millimetres) of Cook's membrane, ``thickness`` thick (``z >= 0``),
    its loaded edge split at its middle (48, 52) so that its mesh has a node there."""
    corners = ((0.0, 0.0), (48.0, 44.0), (48.0, 52.0), (48.0, 60.0), (0.0, 44.0))
    return _panel_step(path, corners, thickness, "millimeter")


def fv32_step(path, thickness: float = 0.025) -> Path:
    """The STEP file (metres) of the tapered membrane of NAFEMS FV32, ``thickness`` thick
    (``z >= 0``, by default the half of the benchmark's), its root on ``x = 0``."""
    corners = ((0.0, -2.5), (10.0, -0.5), (10.0, 0.5), (0.0, 2.5))
    return _panel_step(path, corners, thickness, "meter")


def sphere_step(path, inner: float = 1.0, outer: float = 2.0) -> Path:
    """The STEP file (metres) of the octant (x, y, z >= 0) of a hollow sphere."""
    from morphogen.io.cad import _session

    path = Path(path)
    with _session("morphogen_verification") as session:
        occ = session.gmsh.model.occ
        shell, _ = occ.cut([(3, occ.addSphere(0.0, 0.0, 0.0, float(outer)))],
                           [(3, occ.addSphere(0.0, 0.0, 0.0, float(inner)))])  # fmt: skip
        box = occ.addBox(0.0, 0.0, 0.0, *(2.0 * float(outer),) * 3)
        occ.intersect(shell, [(3, box)])
        return _write_step(session, path, "meter")


def le11_step(path) -> Path:
    """The STEP file (metres) of the quarter (x, y >= 0) of the solid of revolution of
    NAFEMS LE11 about the z axis. Its profile in the half-plane ``(r, z)``, ``r`` the
    distance to the axis, runs from A (1, 0) along the base to B (1.4, 0), along the sphere
    of radius 1.4 about the origin to D (1.4 cos 30°, 0.7), along a straight taper to G
    (1, 1.39), up the cylinder ``r = 1`` to I (1, 1.79), along the top to H (1/√2, 1.79),
    down the cylinder ``r = 1/√2`` to E (1/√2, 1/√2), and along the sphere of radius 1
    about the origin back to A."""
    from morphogen.io.cad import _session

    path = Path(path)
    s = math.sqrt(0.5)
    corners = ((1.0, 0.0), (1.4, 0.0), (1.4 * math.cos(math.pi / 6.0), 0.7), (1.0, 1.39),
               (1.0, 1.79), (s, 1.79), (s, s))  # fmt: skip
    with _session("morphogen_verification") as session:
        occ = session.gmsh.model.occ
        a, b, d, g, i, h, e = (occ.addPoint(r, 0.0, z) for r, z in corners)
        centre = occ.addPoint(0.0, 0.0, 0.0)
        curves = [occ.addLine(a, b), occ.addCircleArc(b, centre, d), occ.addLine(d, g),
                  occ.addLine(g, i), occ.addLine(i, h), occ.addLine(h, e),
                  occ.addCircleArc(e, centre, a)]  # fmt: skip
        occ.remove([(0, centre)])
        profile = occ.addPlaneSurface([occ.addCurveLoop(curves)])
        occ.revolve([(2, profile)], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, math.pi / 2.0)
        return _write_step(session, path, "meter")


def t1_step(path, width: float = 20.0, radius: float = 1.0, thickness: float = 1.0) -> Path:
    """The STEP file (millimetres) of the quarter (x, y >= 0) of the square plate of NAFEMS
    T1, ``width`` wide and ``thickness`` thick (``0 <= z <= thickness``), its centre on the
    z axis, and of its hot spot, the disk of ``radius`` at its centre: two solids that
    share their face, the hot spot the smaller."""
    from morphogen.io.cad import _session

    half, radius, thickness = 0.5 * float(width), float(radius), float(thickness)
    if not (0.0 < radius < half and thickness > 0.0):
        raise ValueError("t1_step: 0 < radius < width / 2, and a positive thickness")
    path = Path(path)
    with _session("morphogen_verification") as session:
        occ = session.gmsh.model.occ
        plate = occ.addBox(0.0, 0.0, 0.0, half, half, thickness)
        disk = occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, thickness, radius)
        spot, _ = occ.intersect([(3, disk)], [(3, plate)], removeTool=False)
        occ.fragment([(3, plate)], spot)
        return _write_step(session, path, "millimeter")


def plane_strain_constants(young: float, poisson: float,
                           expansion: float = 0.0) -> tuple[float, float, float]:  # fmt: skip
    """The constants ``(E*, ν*, α*)`` whose plane strain is the plane stress of an
    isotropic material ``(E, ν, α)``: ``ν* = ν/(1 + ν)``, ``E* = E (1 - ν*²)`` and
    ``α* = α/(1 + ν*)``. Plane strain is plane stress with the constants ``E/(1 - ν²)``,
    ``ν/(1 - ν)`` and ``(1 + ν) α``, so that a slab held along z on both its faces
    (``uz = 0``: an exact plane strain) and given ``(E*, ν*, α*)`` has the displacements
    and the in-plane stresses of the membrane of ``(E, ν, α)``; across its thickness it
    bears ``σzz = ν* (σxx + σyy) - E* α* ΔT``, which the membrane does not."""
    nu = float(poisson) / (1.0 + float(poisson))
    return float(young) * (1.0 - nu**2), nu, float(expansion) / (1.0 + nu)


# -- the cases -------------------------------------------------------------------------------------


def _vertical_edge(nodes: np.ndarray, x: float, y: float) -> np.ndarray:
    """The nodes on the vertical line (x, y), sorted along z."""
    scale = float(np.abs(nodes).max())
    on = np.flatnonzero(np.hypot(nodes[:, 0] - x, nodes[:, 1] - y) <= 1e-9 * scale)
    if not len(on):
        raise RuntimeError(f"no node on the line x = {x}, y = {y}")
    return on[np.argsort(nodes[on, 2])]


def _outer_faces(body) -> list[int]:
    """The faces of the outer elliptic face of the ring (one per solid): curved, their
    centroid outside the inner ellipse."""
    out = []
    for k, f in body.faces.items():
        x, y = float(f.centroid[0]), float(f.centroid[1])
        if not f.planar and (x / 2.0) ** 2 + y**2 > 1.5:
            out.append(k)
    return sorted(out)


def _mesh_info(cad, size: float, curvature: int) -> dict:
    mesh = cad.mesh
    volume = float(np.abs(mesh.volumes()).sum())
    return {
        "nodes": int(mesh.n_nodes),
        "elements": int(mesh.n_elements),
        "order": int(mesh.order),
        "size": float(size),
        "curvature": int(curvature),
        "h": (volume / mesh.n_elements) ** (1.0 / 3.0),  # the representative size
    }


def _le1(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed, pressure
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.problem import analyze

    step = ring_step(directory / "le1.step", (0.0, 0.1))
    cad = mesh_cad(step, size=size, order=order, curvature=curvature)
    conditions = [
        fixed({"plane": {"x": 0.0}}, "x", name="symmetry_x"),
        fixed({"plane": {"y": 0.0}}, "y", name="symmetry_y"),
        fixed({"plane": {"z": "min"}}, "z", name="plane_strain_lower"),
        fixed({"plane": {"z": "max"}}, "z", name="plane_strain_upper"),
        pressure({"faces": _outer_faces(cad.body)}, -10.0, name="traction"),
    ]
    result = analyze(cad, EffectiveMaterial.isotropic(*_STEEL), conditions, local=False,
                     solver=solver)  # fmt: skip
    edge = _vertical_edge(cad.mesh.nodes, 2.0, 0.0)
    stresses = result.nodal_stresses()[edge]
    value = float(stresses[:, 1].mean())
    details = {"sigma_yy_through_thickness": stresses[:, 1].tolist(),
               "sigma_xx_at_D": float(stresses[:, 0].mean())}  # fmt: skip
    return cad, value, details


def _le10(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed, pressure
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.problem import analyze

    step = ring_step(directory / "le10.step", (-0.3, 0.0, 0.3))
    cad = mesh_cad(step, size=size, order=order, curvature=curvature)
    outer = _outer_faces(cad.body)
    conditions = [
        fixed({"plane": {"x": 0.0}}, "x", name="symmetry_x"),
        fixed({"plane": {"y": 0.0}}, "y", name="symmetry_y"),
        fixed({"faces": outer}, "xy", name="outer_face"),
        fixed({"faces": outer, "line": {"plane": {"z": 0.0}}}, "z", name="middle_line"),
        pressure({"plane": {"z": "max"}}, 1.0, name="pressure"),
    ]
    result = analyze(cad, EffectiveMaterial.isotropic(*_STEEL), conditions, local=False,
                     solver=solver)  # fmt: skip
    edge = _vertical_edge(cad.mesh.nodes, 2.0, 0.0)
    d = int(edge[-1])  # the top of the edge: D (2, 0, 0.3)
    if abs(cad.mesh.nodes[d, 2] - 0.3) > 1e-9:
        raise RuntimeError("no node at D (2, 0, 0.3)")
    stresses = result.nodal_stresses()
    details = {"sigma_xx_at_D": float(stresses[d, 0]),
               "sigma_yy_along_D": stresses[edge, 1].tolist(),
               "z_along_D": cad.mesh.nodes[edge, 2].tolist()}  # fmt: skip
    return cad, float(stresses[d, 1]), details


def _cook(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed, force
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.problem import analyze

    half = 0.5  # the half of the thickness 1, held on its mid-plane z = 0
    step = cook_step(directory / "cook.step", half)
    cad = mesh_cad(step, size=size, order=order, curvature=curvature)
    conditions = [
        fixed({"plane": {"x": "min"}}, "xy", name="clamp"),
        fixed({"plane": {"z": "min"}}, "z", name="symmetry_z"),
        force({"plane": {"x": "max"}}, [0.0, half, 0.0], name="shear"),
    ]
    result = analyze(cad, EffectiveMaterial.isotropic(1.0, 1.0 / 3.0), conditions,
                     local=False, solver=solver)  # fmt: skip
    middle = _vertical_edge(cad.mesh.nodes, 48.0, 52.0)
    corner = _vertical_edge(cad.mesh.nodes, 48.0, 60.0)
    u = result.displacement
    details = {"uy_at_48_60": float(u[corner, 1].mean()),
               "ux_at_48_52": float(u[middle, 0].mean())}  # fmt: skip
    return cad, float(u[middle, 1].mean()), details


def _fv32(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.problem import StructuralProblem
    from morphogen.structures.vibration import natural_modes

    cad = mesh_cad(fv32_step(directory / "fv32.step"), size=size, order=order,
                   curvature=curvature)  # fmt: skip
    steel = EffectiveMaterial.isotropic(200e9, 0.3, density=8000.0)  # Pa, kg/m³
    supports = [fixed({"plane": {"x": "min"}}, "xy", name="clamp"),
                fixed({"plane": {"z": "min"}}, "z", name="symmetry_z")]  # fmt: skip
    modes = natural_modes(StructuralProblem(cad, steel, supports), len(FV32), solver=solver)
    details = {"frequencies": modes.frequencies.tolist(), "references": list(FV32),
               "errors": (modes.frequencies / np.array(FV32) - 1.0).tolist()}  # fmt: skip
    return cad, float(modes.frequencies[0]), details


def _le11(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.problem import analyze

    cad = mesh_cad(le11_step(directory / "le11.step"), size=size, order=order,
                   curvature=curvature)  # fmt: skip
    steel = EffectiveMaterial.isotropic(*_STEEL, expansion=2.3e-4)

    def heated(x):  # T = r + z (°C, metres)
        return np.hypot(x[:, 0], x[:, 1]) + x[:, 2]

    conditions = [
        fixed({"plane": {"x": 0.0}}, "x", name="symmetry_x"),
        fixed({"plane": {"y": 0.0}}, "y", name="symmetry_y"),
        fixed({"plane": {"z": 0.0}}, "z", name="base"),
        fixed({"plane": {"z": "max"}}, "z", name="top"),
    ]
    result = analyze(cad, steel, conditions, temperature=heated, local=False, solver=solver)
    x = cad.mesh.nodes
    r = np.hypot(x[:, 0], x[:, 1])
    circle = np.flatnonzero((np.abs(r - 1.0) <= 1e-9) & (np.abs(x[:, 2]) <= 1e-9))
    a, a2 = (int(np.argmin(np.linalg.norm(x - p, axis=1))) for p in ([1, 0, 0], [0, 1, 0]))
    if a not in circle or a2 not in circle or np.linalg.norm(x[a] - [1.0, 0.0, 0.0]) > 1e-9:
        raise RuntimeError("no node at A (1, 0, 0)")
    s = result.nodal_stresses()
    c, n = x[circle, 0] / r[circle], x[circle, 1] / r[circle]  # the cosine and sine of θ
    radial = c**2 * s[circle, 0] + n**2 * s[circle, 1] + 2.0 * c * n * s[circle, 5]
    hoop = n**2 * s[circle, 0] + c**2 * s[circle, 1] - 2.0 * c * n * s[circle, 5]
    details = {
        "sigma_zz_at_A": float(s[a, 2]),
        "sigma_zz_at_A_prime": float(s[a2, 2]),
        "sigma_zz_along_the_circle_of_A": [float(s[circle, 2].min()), float(s[circle, 2].max())],
        "sigma_radial_at_A": float(radial.mean()),
        "sigma_hoop_at_A": float(hoop.mean()),
        "temperature_max": float(result.problem.temperature.max()),
    }
    return cad, float(s[circle, 2].mean()), details


def _t1(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.problem import analyze

    cad = mesh_cad(t1_step(directory / "t1.step"), size=size, order=order, curvature=curvature)
    volumes = [s.volume for s in cad.body.solids]
    spot = int(np.argmin(volumes))  # the hot spot, the smaller solid
    plate = [k for k in range(len(volumes)) if k != spot]
    # the plane stress of E = 100 GPa, ν = 0.3 and a free thermal strain αT = 10⁻³ in the
    # hot spot, computed in plane strain (uz = 0 on both faces) with E*, ν* and α*
    e, nu, alpha = plane_strain_constants(100e3, 0.3, 1e-3)
    materials = [EffectiveMaterial.isotropic(e, nu, expansion=alpha if k == spot else None)
                 for k in range(len(volumes))]  # fmt: skip
    conditions = [
        fixed({"plane": {"x": 0.0}}, "x", name="symmetry_x"),
        fixed({"plane": {"y": 0.0}}, "y", name="symmetry_y"),
        fixed({"plane": {"z": "min"}}, "z", name="plane_strain_lower"),
        fixed({"plane": {"z": "max"}}, "z", name="plane_strain_upper"),
    ]
    result = analyze(cad, materials, conditions, temperature=1.0, local=False, solver=solver)
    d = _vertical_edge(cad.mesh.nodes, 1.0, 0.0)  # D (1, 0) across the thickness
    d2 = _vertical_edge(cad.mesh.nodes, 0.0, 1.0)  # D' (0, 1)
    outside = result.nodal_stresses(solids=plate)
    inside = result.nodal_stresses(solids=[spot])
    details = {
        "sigma_yy_through_thickness": outside[d, 1].tolist(),
        "sigma_xx_at_D": float(outside[d, 0].mean()),
        "sigma_yy_inside_D": float(inside[d, 1].mean()),
        "sigma_xx_inside_D": float(inside[d, 0].mean()),
        "sigma_xx_at_D_prime": float(outside[d2, 0].mean()),
        "sigma_yy_averaged_at_D": float(result.nodal_stresses()[d, 1].mean()),
        "plane_strain_constants": [e, nu, alpha],
    }
    return cad, float(outside[d, 1].mean()), details


def _t3(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad, shape_step
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.thermal import conduct, temperature

    spec = CASES["t3"]
    steps = max(8, round(spec["steps"] * spec["size"] / size))
    step = shape_step(directory / "t3.step", {"box": {"size": [0.1, 0.01, 0.01]}}, unit="meter")
    cad = mesh_cad(step, size=size, order=order, curvature=curvature)
    steel = EffectiveMaterial.isotropic(210e9, 0.3, conductivity=35.0, capacity=7200.0 * 440.5)

    def heated(t):
        return 100.0 * math.sin(math.pi * t / 40.0)

    heated.__name__ = "100 sin(pi t / 40)"
    result = conduct(cad, steel, [temperature({"plane": {"x": "max"}}, heated, name="heated"),
                                  temperature({"plane": {"x": "min"}}, 0.0, name="cold")],
                     duration=32.0, steps=steps, theta=0.5, save=max(steps // 32, 1),
                     solver=solver if solver != "auto" else "direct")  # fmt: skip
    history = result.at([[0.08, 0.005, 0.005]])[:, 0]
    details = {"steps": steps, "times": result.times.tolist(), "temperature_at_C": history.tolist(),
               "balance": float(np.nanmax(np.abs(result.balance())))}  # fmt: skip
    return cad, float(history[-1]), details


def _t4(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad, shape_step
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.thermal import conduct, convection, temperature

    step = shape_step(directory / "t4.step", {"box": {"size": [0.6, 1.0, 0.05]}}, unit="meter")
    cad = mesh_cad(step, size=size, order=order, curvature=curvature)
    plate = EffectiveMaterial.isotropic(1.0, 0.3, conductivity=52.0)
    result = conduct(cad, plate, [temperature({"plane": {"y": 0.0}}, 100.0, name="AB"),
                                  convection({"plane": {"x": "max"}}, 750.0, 0.0, name="right"),
                                  convection({"plane": {"y": "max"}}, 750.0, 0.0, name="top")],
                     solver=solver)  # fmt: skip
    across = result.at([[0.6, 0.2, z] for z in (0.0, 0.025, 0.05)], time=0.0)
    details = {"temperature_across_E": across.tolist(),
               "flows": {k: float(v[-1]) for k, v in result.flows.items()},
               "balance": float(np.abs(result.balance()).max())}  # fmt: skip
    return cad, float(across.mean()), details


def _sphere(directory: Path, size: float, curvature: int, order: int, solver: str):
    from morphogen.io.cad import mesh_cad
    from morphogen.structures.conditions import fixed
    from morphogen.structures.material import EffectiveMaterial
    from morphogen.structures.problem import analyze
    from morphogen.structures.thermal import conduct, temperature

    a, b, hot = 1.0, 2.0, 100.0
    cad = mesh_cad(sphere_step(directory / "sphere.step", a, b), size=size, order=order,
                   curvature=curvature)  # fmt: skip
    curved = {k: float(np.linalg.norm(f.centroid)) for k, f in cad.body.faces.items()
              if not f.planar}  # fmt: skip
    inner = sorted(k for k, r in curved.items() if r < 0.5 * (a + b))
    outer = sorted(k for k, r in curved.items() if r >= 0.5 * (a + b))
    steel = EffectiveMaterial.isotropic(200e3, 0.3, expansion=1e-5, conductivity=50.0)
    heat = conduct(cad, steel, [temperature({"faces": inner}, hot, name="inner"),
                                temperature({"faces": outer}, 0.0, name="outer")],
                   solver=solver)  # fmt: skip
    result = analyze(cad, steel, [fixed({"plane": {"x": 0.0}}, "x", name="symmetry_x"),
                                  fixed({"plane": {"y": 0.0}}, "y", name="symmetry_y"),
                                  fixed({"plane": {"z": 0.0}}, "z", name="symmetry_z")],
                     temperature=heat, local=False, solver=solver)  # fmt: skip
    x = cad.mesh.nodes
    r = np.linalg.norm(x, axis=1)
    n = x / np.maximum(r, 1e-300)[:, None]
    s = result.nodal_stresses()
    tensor = np.zeros((len(x), 3, 3))
    for k, (p, q) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))):
        tensor[:, p, q] = tensor[:, q, p] = s[:, k]
    radial = np.einsum("ni,nij,nj->n", n, tensor, n)
    hoop = 0.5 * (np.trace(tensor, axis1=1, axis2=2) - radial)
    on_a, on_b = np.abs(r - a) < 1e-9 * b, np.abs(r - b) < 1e-9 * b
    flow = 4.0 * math.pi * 50.0 * hot / (1.0 / a - 1.0 / b) / 8.0  # the octant
    details = {
        "hoop_at_outer_face": float(hoop[on_b].mean()),
        "hoop_at_outer_face_exact": float(sphere_stresses(b)[1]),
        "radial_at_inner_face": float(radial[on_a].mean()),
        "heat_flow": float(heat.flows["inner"][-1]),
        "heat_flow_exact": flow,
        "temperature_error": float(np.abs(heat.final - sphere_temperature(r)).max()),
    }
    return cad, float(hoop[on_a].mean()), details


_SOLVERS = {"le1": _le1, "le10": _le10, "cook": _cook, "fv32": _fv32, "le11": _le11,
            "t1": _t1, "t3": _t3, "t4": _t4, "sphere": _sphere}  # fmt: skip


def verify(case: str, *, size: float | None = None, curvature: int | None = None,
           refine: float = 1.0, order: int = 2, directory=None,
           solver: str = "auto") -> Verification:  # fmt: skip
    """A case of :data:`CASES` solved (:class:`Verification`): its mesh of largest
    element ``size`` and ``curvature`` elements along a turn of its curved faces (those of
    the case by default), both refined by the factor ``refine`` (the size divided, the
    curvature multiplied), of 10-node (``order=2``) or 4-node tetrahedra; its STEP file
    written in ``directory`` (a temporary one by default); ``solver`` that of
    :meth:`~morphogen.structures.problem.StructuralProblem.solve`."""
    if case not in CASES:
        raise ValueError(f"case: one of {', '.join(CASES)}, got {case!r}")
    if not refine > 0:
        raise ValueError("refine: positive")
    spec = CASES[case]
    h = float(size if size is not None else spec["size"]) / float(refine)
    turns = max(round(float(curvature if curvature is not None else spec["curvature"])
                      * float(refine)), 0)  # fmt: skip
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="morphogen_verify_") as scratch:
        folder = Path(directory) if directory is not None else Path(scratch)
        folder.mkdir(parents=True, exist_ok=True)
        cad, value, details = _SOLVERS[case](folder, h, turns, int(order), solver)
    return Verification(case=case, title=spec["title"], quantity=spec["quantity"],
                        value=float(value), reference=float(spec["reference"]),
                        unit=spec["unit"], tolerance=float(spec["tolerance"]),
                        mesh=_mesh_info(cad, h, turns), seconds=time.perf_counter() - t0,
                        details=details)  # fmt: skip


def verify_all(cases=None, **options) -> list[Verification]:
    """The cases (all those of :data:`CASES` by default) solved by :func:`verify` with the
    same ``options``."""
    return [verify(c, **options) for c in (tuple(CASES) if cases is None else cases)]


# -- solution verification -------------------------------------------------------------------------


def grid_convergence(sizes, values, *, safety: float = SAFETY_FACTOR) -> dict:
    """Richardson's extrapolation of a quantity computed on three meshes (Roache; the
    procedure of Celik et al. 2008 for ratios of refinement that differ): ``sizes`` their
    representative element sizes and ``values`` the quantity on each, in any order. The
    observed order of convergence ``p`` solves::

        p = |ln|ε32/ε21| + ln((r21^p - s) / (r32^p - s))| / ln r21

    (1 the finest mesh, 3 the coarsest; ``r21 = h2/h1``, ``ε21 = φ2 - φ1``, ``s`` the sign
    of ``ε32/ε21``); the extrapolated value is ``(r21^p φ1 - φ2) / (r21^p - 1)``, and the
    grid convergence index of the finest mesh ``safety |φ1 - φ2| / |φ1| / (r21^p - 1)``,
    the band of relative error that holds the exact value. ``oscillating`` when the
    differences change sign; the order and the index are NaN when two values are equal."""
    h = np.asarray(sizes, dtype=float)
    phi = np.asarray(values, dtype=float)
    if h.shape != (3,) or phi.shape != (3,):
        raise ValueError("grid_convergence: three sizes and three values")
    order = np.argsort(h)
    (h1, h2, h3), (f1, f2, f3) = h[order], phi[order]
    if not (h1 < h2 < h3):
        raise ValueError("grid_convergence: three different sizes")
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    out = {"sizes": [h1, h2, h3], "values": [f1, f2, f3], "ratios": [r21, r32],
           "oscillating": bool(e21 * e32 < 0)}  # fmt: skip
    nan = float("nan")
    if e21 == 0.0 or e32 == 0.0:
        return {**out, "order": nan, "extrapolated": f1, "gci": nan}
    s = math.copysign(1.0, e32 / e21)
    ratio = abs(e32 / e21)
    p = abs(math.log(ratio)) / math.log(r21)
    for _ in range(200):
        q = math.log((r21**p - s) / (r32**p - s))
        new = abs(math.log(ratio) + q) / math.log(r21)
        if abs(new - p) <= 1e-12 * max(1.0, p):
            p = new
            break
        p = new
    growth = r21**p
    extrapolated = (growth * f1 - f2) / (growth - 1.0)
    gci = safety * abs(e21 / f1) / (growth - 1.0) if f1 != 0.0 else nan
    return {**out, "order": p, "extrapolated": extrapolated, "gci": gci}


def convergence(case: str, refinements=(1.0, 1.5, 2.25), **options) -> dict:
    """A case solved on three meshes refined by the factors ``refinements`` (``options``
    those of :func:`verify`): the cases (:class:`Verification`), the Richardson
    extrapolation of their values (:func:`grid_convergence` on the representative sizes of
    the meshes, the cube root of their volume per element), and the error of the
    extrapolated value relative to the reference."""
    runs = [verify(case, refine=float(f), **options) for f in refinements]
    study = grid_convergence([r.mesh["h"] for r in runs], [r.value for r in runs])
    reference = float(CASES[case]["reference"])
    study["error"] = (study["extrapolated"] - reference) / abs(reference)
    return {"case": case, "reference": reference, "runs": runs, "richardson": study}


def format_table(results) -> str:
    """The cases solved, a line each: the value, the reference, the error and the verdict."""
    rows = [("case", "quantity", "value", "reference", "error", "within", "nodes", "s")]
    for r in results:
        unit = f" {r.unit}" if r.unit else ""
        rows.append((r.case, r.quantity, f"{r.value:.5g}{unit}", f"{r.reference:.5g}{unit}",
                     f"{100 * r.error:+.3f} %", f"{100 * r.tolerance:g} %: "
                     + ("yes" if r.passed else "NO"), str(r.mesh.get("nodes", "")),
                     f"{r.seconds:.1f}"))  # fmt: skip
    widths = [max(len(row[k]) for row in rows) for k in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True))
                     .rstrip() for row in rows)  # fmt: skip


__all__ = [
    "CASES",
    "FV32",
    "SAFETY_FACTOR",
    "Verification",
    "convergence",
    "cook_step",
    "format_table",
    "fv32_step",
    "grid_convergence",
    "le11_step",
    "plane_strain_constants",
    "ring_step",
    "sphere_step",
    "sphere_stresses",
    "sphere_temperature",
    "t1_step",
    "verify",
    "verify_all",
]
