"""An inelastic cross-check of morphoGen against Code_Aster and MFront: a notched round
bar under cyclic tension and under tension and torsion out of phase.

**The bar** (:data:`GEOMETRY`, mm): a round bar of diameter 10 and length 30 along ``x``,
a circular groove of radius 4 at mid-length that leaves a root diameter of 6; the radius
of the bar is ``r(x) = 5`` away from the groove and ``r(x) = c - sqrt(ρ² - (x - L/2)²)``
over it (``c = 3 + 4 = 7`` the distance of the centre of the groove from the axis,
``|x - L/2| < sqrt(ρ² - (c - 5)²) = sqrt(12)``). Its volume, ``π ∫ r² dx``, is
:func:`exact_volume`.

**The mesh** (:func:`notched_bar_mesh`): a structured mesh of the body of revolution, of
linear tetrahedra, deterministic and without a mesher. The unit disk is cut into
``rings`` concentric rings of ``6 j`` nodes on the circle of radius ``j / rings`` (the
triangles of the six sectors between two rings), the disk is scaled to ``r(x)`` at the
``layers + 1`` stations ``x_k = L/2 (1 + sinh(β ξ_k) / sinh β)`` (``ξ_k`` evenly spaced
on [-1, 1]: the stations closer together at the root of the groove), and each prism
between two stations is cut into three tetrahedra by diagonals of its sides that
neighbouring prisms share (a conforming mesh): in the even layers, those that join the
corner of lower number in the disk at the lower station to the corner of higher number at
the upper one; in the odd layers, the other way. A mesh of one slant twists under tension
(a torque of 200 N mm under the cyclic tension below, 3 % of the elastic limit of the root
in torsion); the alternate slants cancel it to the round-off. The sides of the prisms are
planar trapezoids, so the volume of the mesh is that of the polygonal body ``A_n ∫ s(x)²
dx`` (``A_n`` the area of the polygon of the outer ring in the unit disk, ``s`` the radius
interpolated linearly between the stations). The groups: the nodes of the end ``x = 0``
(``fixed``), of the end ``x = L`` (``moving``), and the elements of the two layers on
either side of the root section (``notch``).

**The loadings** (:class:`NotchedBarCase`, :func:`cases`): the end ``x = 0`` clamped (the
three components of its nodes zero), the end ``x = L`` moved rigidly: the axial
displacement ``u_x = d(t)`` and the rotation ``θ(t)`` about the axis, in infinitesimal
kinematics (``u_y = -θ z``, ``u_z = θ y``). Two cases, in small strains:

* ``"cyclic"``: von Mises elasto-viscoplasticity of a steel (``E = 200`` GPa, ``ν =
  0.3``), linear isotropic hardening ``R(p) = R0 + H p`` and Norton's flow ``ṗ = <(σ_eq -
  R) / K>^n``, under two cycles of axial displacement ``d = d0 sin(2π t / T)``, no
  rotation;
* ``"tension_torsion"``: porous plasticity of Gurson, Tvergaard and Needleman
  (:class:`~morphogen.homogenization.porous.PorousPlasticity`: ``q1 = 1.5``, ``q2 = 1``,
  ``q3 = q1²``, an initial porosity, a constant nucleation and the coalescence of Tvergaard
  & Needleman), rate-independent, under one cycle of tension ``d = d0 (1 - cos φ) / 2``
  and torsion ``θ = θ0 sin φ`` a quarter of a cycle out of phase (``φ = 2π t / T``).

Both laws are among those that :mod:`morphogen.io.mfront` writes as MFront's own brick
``StandardElastoViscoPlasticity`` (:func:`morphogen.io.mfront.mfront_brick`): Code_Aster
integrates its points with MFront's implementation, independent of morphoGen's kernels.

**morphoGen** (:func:`run_morphogen`) solves the bar with its inelastic solver of bodies:
:class:`~morphogen.fracture.cohesive.CohesiveProblem` without interface elements, its bulk
the behaviours of morphoGen's points (:class:`~morphogen.fracture.bulk.PointBulk`: one
point per tetrahedron, backward Euler over each step, the consistent tangents in Newton's
method). Newton's method of each step starts from the elastic predictor, the increment of
the prescribed displacements spread over the body by the elastic stiffness (as Code_Aster's
``PREDICTION='ELASTIQUE'``): from the displacement of the previous step, the elements along
the moving end take the whole increment, flow far beyond the solution and stall the
iterations (the porous case then divides a step and keeps the half steps). The predictor
changes the start of the iterations only, not their solution.

**Code_Aster** (:func:`write_aster_study`, :func:`run_aster_study`) solves the same
problem: the same mesh (``TETRA4``, ``MODELISATION='3D'``, one Gauss point: the strain of a
linear tetrahedron is uniform), the law compiled in the job by MFront (``CREA_LIB_MFRONT``,
``RELATION='MFRONT'``) from the source that morphoGen exports (:func:`morphogen.io.mfront.
write_mfront`), its Young's modulus and Poisson's ratio its material properties (Code_Aster
asks an MFront behaviour for one at least: ``MFRONT=_F(LISTE_COEF=(E, ν))``), the reference
temperature of the exports (293.15 K, ``AFFE_VARC``), the same instants (``DEFI_LIST_REEL``,
to the last digit) and displacements (``DDL_IMPO``, their histories ``DEFI_FONCTION`` of the
instants as ``FONC_MULT``), ``STAT_NON_LINE`` with MFront's consistent tangent, not
symmetrized, and its floating point exceptions not trapped while it runs (MFront's
iterations of the porous criterion may overflow on their way, which the brick handles).
Its results: the reactions (``CALC_CHAMP``, ``REAC_NODA``; ``POST_RELEVE_T``: the resultant
force and moment about the axis of the moving end), the mean of the cumulated plastic
strain over the elements of the notch (``POST_ELEM``, ``INTEGRALE``) and the cumulated
plastic strain and the porosity of every point at every instant (``VARI_ELGA``, the columns
of the variables found by MGIS, written by the command file as arrays of NumPy). The
porosity of the export is ``f0`` until the matrix flows: its natural state, the zero of the
initial state of Code_Aster, is read as ``f0``. With conda-forge's TFEL 5.1.0, ``mfront``
needs ``CXXFLAGS="-O2 -std=c++20"`` (its ``tfel-config`` prints the compiler flags with
NUL bytes, which cut off the standard of C++ in the makefiles that MFront writes).

**The comparison** (:func:`compare_histories`, :func:`cross_check`): the two codes solve the
same discrete equations, so their histories differ by what their Newton iterations leave
(:func:`~morphogen.validation.comparison.trajectory_errors` over all the steps: the force,
the torque where the end turns and the mean cumulated plastic strain of the notch relative
to their largest values, the cumulated plastic strain and the porosity of the points in
absolute terms).
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._version import __version__
from morphogen.mesh.tetra import TetMesh

#: The notched round bar (mm): the diameter and length of the bar, the radius of the
#: circular groove at mid-length and the diameter left at its root
GEOMETRY = {"diameter": 10.0, "length": 30.0, "notch_radius": 4.0, "root_diameter": 6.0}


def _geometry(geometry) -> dict:
    g = dict(GEOMETRY if geometry is None else geometry)
    missing = set(GEOMETRY) - set(g)
    if missing:
        raise ValueError(f"geometry: {sorted(missing)} missing")
    big, small, rho = g["diameter"] / 2, g["root_diameter"] / 2, g["notch_radius"]
    if not (0 < small < big and rho > 0 and g["length"] > 0):
        raise ValueError("geometry: 0 < root_diameter < diameter, a positive notch radius")
    if 2 * _half_width(g) >= g["length"]:
        raise ValueError("geometry: the groove is longer than the bar")
    return g


def _half_width(g: dict) -> float:
    """The half width of the groove at the surface of the bar."""
    big, small, rho = g["diameter"] / 2, g["root_diameter"] / 2, g["notch_radius"]
    centre = small + rho
    return math.sqrt(rho * rho - (centre - big) ** 2)


def bar_radius(x, geometry=None) -> np.ndarray:
    """The radius of the bar at the abscissas ``x`` (see the module)."""
    g = _geometry(geometry)
    big, small, rho = g["diameter"] / 2, g["root_diameter"] / 2, g["notch_radius"]
    s = np.asarray(x, dtype=float) - g["length"] / 2
    inside = np.abs(s) < _half_width(g)
    groove = small + rho - np.sqrt(np.maximum(rho * rho - s * s, 0.0))
    return np.where(inside, groove, big)


def exact_volume(geometry=None) -> float:
    """The volume of the notched bar, ``π ∫ r(x)² dx``: the cylinder out of the groove and,
    over its width ``2a``, ``∫ (c - sqrt(ρ² - s²))² ds = 2a (c² + ρ²) - 2a³/3 - 2c (a
    sqrt(ρ² - a²) + ρ² asin(a / ρ))``."""
    g = _geometry(geometry)
    big, small, rho = g["diameter"] / 2, g["root_diameter"] / 2, g["notch_radius"]
    a, c = _half_width(g), small + rho
    chord = a * math.sqrt(rho * rho - a * a) + rho * rho * math.asin(a / rho)
    groove = 2 * a * (c * c + rho * rho) - 2 * a**3 / 3 - 2 * c * chord
    return math.pi * (big * big * (g["length"] - 2 * a) + groove)


def _disk(rings: int) -> tuple[np.ndarray, np.ndarray]:
    """The unit disk cut into ``rings`` rings: the centre and ``6 j`` nodes on the circle of
    radius ``j / rings``, and the triangles of the six sectors between two rings
    (counterclockwise)."""
    points = [(0.0, 0.0)]
    first = [0]
    for j in range(1, rings + 1):
        first.append(len(points))
        angles = 2 * np.pi * np.arange(6 * j) / (6 * j)
        points += list(zip(j / rings * np.cos(angles), j / rings * np.sin(angles), strict=True))
    triangles = []
    for j in range(1, rings + 1):

        def outer(k, j=j):
            return first[j] + k % (6 * j)

        def inner(k, j=j):
            return first[j - 1] + k % (6 * (j - 1)) if j > 1 else 0

        for s in range(6):
            for i in range(j):
                triangles.append((outer(s * j + i), outer(s * j + i + 1), inner(s * (j - 1) + i)))
            for i in range(j - 1):
                triangles.append(
                    (inner(s * (j - 1) + i), outer(s * j + i + 1), inner(s * (j - 1) + i + 1))
                )
    return np.array(points), np.array(triangles, dtype=np.int64)


@dataclass
class NotchedBar:
    """The mesh of the notched bar (:func:`notched_bar_mesh`): the linear tetrahedra, the
    nodes of its clamped end ``x = 0`` (``fixed``) and of its moving end ``x = L``
    (``moving``), the elements of the two layers on either side of the root section
    (``notch``) and the geometry."""

    mesh: TetMesh
    fixed: np.ndarray
    moving: np.ndarray
    notch: np.ndarray
    geometry: dict

    @property
    def volumes(self) -> np.ndarray:
        """The volumes of the elements."""
        x = self.mesh.nodes[self.mesh.elements]
        edges = x[:, 1:] - x[:, :1]
        return np.abs(np.linalg.det(edges)) / 6.0

    @property
    def volume(self) -> float:
        return float(self.volumes.sum())

    def polygonal_volume(self) -> float:
        """The volume of the polygonal body that the mesh fills exactly (see the module):
        ``A_n ∫ s(x)² dx``, ``s`` linear between the stations (Simpson's rule, exact)."""
        n = 6 * self.mesh.metadata["rings"]
        area = 0.5 * n * math.sin(2 * math.pi / n)
        x = np.asarray(self.mesh.metadata["stations"])
        r = bar_radius(x, self.geometry)
        mid = 0.5 * (r[1:] + r[:-1])
        return float(area * np.sum(np.diff(x) / 6 * (r[:-1] ** 2 + 4 * mid**2 + r[1:] ** 2)))


def notched_bar_mesh(
    rings: int = 4, layers: int = 24, *, grading: float = 2.0, geometry=None
) -> NotchedBar:
    """The structured mesh of linear tetrahedra of the notched bar (see the module):
    ``rings`` rings of the cross-section (``6 rings²`` triangles), ``layers`` layers along
    the axis (an even number: the root section is a station), the stations graded towards
    the root by ``grading`` (β; 0: evenly spaced), ``3 x 6 rings² x layers`` elements."""
    g = _geometry(geometry)
    rings, layers = int(rings), int(layers)
    if rings < 1:
        raise ValueError("rings: at least 1")
    if layers < 2 or layers % 2:
        raise ValueError("layers: an even number, at least 2 (the root section a station)")
    if not (math.isfinite(grading) and grading >= 0):
        raise ValueError("grading: a non-negative factor")
    length = g["length"]
    xi = np.linspace(-1.0, 1.0, layers + 1)
    shape = np.sinh(grading * xi) / math.sinh(grading) if grading > 0 else xi
    stations = 0.5 * length * (1.0 + shape)
    stations[0], stations[layers // 2], stations[-1] = 0.0, 0.5 * length, length
    points, triangles = _disk(rings)
    n2 = len(points)
    radius = bar_radius(stations, g)
    nodes = np.empty((layers + 1, n2, 3))
    nodes[:, :, 0] = stations[:, None]
    nodes[:, :, 1:] = radius[:, None, None] * points[None, :, :]
    ascending = np.sort(triangles, axis=1).T
    tets = []
    for k in range(layers):
        lo, hi = k * n2, (k + 1) * n2
        # the diagonals of the sides slant one way in the even layers and the other way in
        # the odd ones (the corners taken in decreasing order), which keeps the twist
        # that a mesh of one slant couples with the tension small
        a, b, c = ascending if k % 2 == 0 else ascending[::-1]
        tets += [
            np.column_stack([a + lo, b + lo, c + lo, c + hi]),
            np.column_stack([a + lo, b + lo, b + hi, c + hi]),
            np.column_stack([a + lo, a + hi, b + hi, c + hi]),
        ]
    elements = np.concatenate(tets)  # layer by layer
    layer_of = np.repeat(np.arange(layers), 3 * len(triangles))
    xyz = nodes.reshape(-1, 3)
    x = xyz[elements]
    edges = x[:, 1:] - x[:, :1]
    signed = np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))
    flip = signed < 0
    elements[flip] = elements[flip][:, [0, 2, 1, 3]]
    big = g["diameter"] / 2
    mesh = TetMesh(
        xyz,
        elements,
        np.zeros(len(elements), dtype=np.int64),
        np.array([0.0, -big, -big]),
        np.array([length, big, big]),
        metadata={"model": "notched_bar", "rings": rings, "layers": layers,
                  "grading": float(grading), "stations": stations.tolist()},
    )  # fmt: skip
    half = layers // 2
    notch = np.flatnonzero((layer_of == half - 1) | (layer_of == half))
    return NotchedBar(
        mesh,
        np.arange(n2, dtype=np.int64),
        np.arange(layers * n2, (layers + 1) * n2, dtype=np.int64),
        notch,
        g,
    )


# -- the laws and the loadings -------------------------------------------------------------


def cyclic_steel():
    """The law of the cyclic case: von Mises elasto-viscoplasticity of a steel (MPa, s):
    ``E = 200000``, ``ν = 0.3``, ``R0 = 300``, ``H = 2000``, Norton's ``K = 150``, ``n =
    5``."""
    from morphogen.homogenization import Material, Plasticity

    law = Plasticity(yield_stress=300.0, hardening=2000.0, viscosity=150.0, exponent=5.0)
    return Material(young=200000.0, poisson=0.3, plasticity=law)


def porous_steel():
    """The law of the case of tension and torsion: rate-independent porous plasticity of
    Gurson, Tvergaard and Needleman of a steel (MPa): ``E = 200000``, ``ν = 0.3``, the
    matrix ``R0 = 300``, ``H = 1500``; ``q1 = 1.5``, ``q2 = 1``, ``q3 = q1²``, ``f0 = 0.02``,
    a constant nucleation ``A = 0.04`` from the onset of flow, the coalescence of
    Tvergaard & Needleman from ``fc = 0.1`` to ``fF = 0.25``."""
    from morphogen.homogenization import Material
    from morphogen.homogenization.porous import PorousPlasticity

    law = PorousPlasticity("gurson", yield_stress=300.0, hardening=1500.0, porosity=0.02,
                           q1=1.5, q2=1.0, fc=0.1, fF=0.25,
                           nucleation={"type": "constant", "A": 0.04})  # fmt: skip
    return Material(young=200000.0, poisson=0.3, porous_plasticity=law)


PATHS = ("cyclic", "out_of_phase")


@dataclass(frozen=True)
class NotchedBarCase:
    """A loading of the notched bar: its ``name``, the ``material`` of the bar, the
    amplitudes of the axial displacement (``axial``, mm) and of the rotation of the moving
    end (``twist``, rad), the ``path`` (``"cyclic"``: ``d = d0 sin φ``, ``θ = θ0 sin φ``;
    ``"out_of_phase"``: ``d = d0 (1 - cos φ) / 2``, ``θ = θ0 sin φ``; ``φ = 2π cycles t /
    duration``), the number of ``cycles``, the ``duration`` (s: the time of the viscous
    laws) and the number of time ``steps`` (evenly spaced)."""

    name: str
    material: object
    axial: float
    twist: float
    path: str
    cycles: float
    duration: float
    steps: int

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.name):
            raise ValueError(f"case: a name of letters, digits and '_', got {self.name!r}")
        if self.path not in PATHS:
            raise ValueError(f"path: one of {PATHS}")
        if not (self.cycles > 0 and self.duration > 0 and int(self.steps) >= 1):
            raise ValueError("case: positive cycles, duration and steps")

    def loading(self, t) -> tuple[np.ndarray, np.ndarray]:
        """The axial displacement and the rotation of the moving end at the fractions ``t``
        of the duration (0 to 1)."""
        phi = 2 * np.pi * self.cycles * np.asarray(t, dtype=float)
        if self.path == "cyclic":
            return self.axial * np.sin(phi), self.twist * np.sin(phi)
        return 0.5 * self.axial * (1 - np.cos(phi)), self.twist * np.sin(phi)

    def times(self) -> np.ndarray:
        """The instants of the steps (s), the start included."""
        return np.linspace(0.0, self.duration, int(self.steps) + 1)

    @property
    def porous(self) -> bool:
        return self.material.porous


def cases() -> dict[str, NotchedBarCase]:
    """The two cases of the cross-check (see the module): ``"cyclic"``, two cycles of axial
    displacement of amplitude 0.06 mm over 80 s (40 steps a cycle) of :func:`cyclic_steel`;
    ``"tension_torsion"``, one cycle of tension (up to 0.1 mm) and torsion (amplitude 0.03
    rad) a quarter of a cycle out of phase, in 60 steps, of :func:`porous_steel`."""
    return {
        "cyclic": NotchedBarCase("cyclic", cyclic_steel(), axial=0.06, twist=0.0,
                                 path="cyclic", cycles=2.0, duration=80.0, steps=80),
        "tension_torsion": NotchedBarCase("tension_torsion", porous_steel(), axial=0.1,
                                          twist=0.03, path="out_of_phase", cycles=1.0,
                                          duration=1.0, steps=60),
    }  # fmt: skip


# -- the histories -------------------------------------------------------------------------


@dataclass
class BarHistory:
    """The history of a loading of the bar computed by one code (``program``): the
    ``times`` of the steps (s), the ``axial`` displacement and the ``twist`` of the moving
    end, the reaction ``force`` (N) and ``torque`` (N mm) on it, the mean of the cumulated
    plastic strain over the elements of the notch weighted by their volumes
    (``notch_plastic_strain``), the cumulated plastic strain and the porosity of every
    point (steps x elements; None where the law has none), the wall-clock ``seconds`` of
    the run and the Newton ``iterations`` of each step (where known)."""

    program: str
    times: np.ndarray
    axial: np.ndarray
    twist: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    notch_plastic_strain: np.ndarray
    plastic_strain: np.ndarray | None = None
    porosity: np.ndarray | None = None
    seconds: float = math.nan
    iterations: np.ndarray | None = field(default=None, repr=False)

    def histories(self) -> dict[str, np.ndarray]:
        """The histories compared by :func:`compare_histories`: the global quantities
        (``force``, ``torque``, ``notch_plastic_strain``) and the fields (``plastic_strain``,
        ``porosity``) that this history has. The torque only where the end turns: without
        twist it is zero up to round-off (the layers of the mesh slant alternately), and
        its relative differences would be those of the round-off."""
        out = {"force": self.force}
        if np.any(self.twist != 0):
            out["torque"] = self.torque
        out["notch_plastic_strain"] = self.notch_plastic_strain
        for name in ("plastic_strain", "porosity"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out

    def rows(self) -> list[dict]:
        """One row per step: the time, the displacements, the reactions and the mean
        cumulated plastic strain of the notch (with the largest porosity, if any)."""
        out = []
        for n, t in enumerate(self.times):
            row = {"time": float(t), "axial": float(self.axial[n]), "twist": float(self.twist[n]),
                   "force": float(self.force[n]), "torque": float(self.torque[n]),
                   "notch_plastic_strain": float(self.notch_plastic_strain[n])}  # fmt: skip
            if self.porosity is not None:
                row["porosity_max"] = float(self.porosity[n].max())
            out.append(row)
        return out


def _end_resultants(bar: NotchedBar, forces) -> tuple[float, float]:
    """The axial force and the moment about the axis of nodal forces (all the dofs) on
    the moving end."""
    f = np.asarray(forces).reshape(-1, 3)[bar.moving]
    y, z = bar.mesh.nodes[bar.moving, 1], bar.mesh.nodes[bar.moving, 2]
    return float(f[:, 0].sum()), float(np.sum(y * f[:, 2] - z * f[:, 1]))


def _point_values(bulk) -> tuple[np.ndarray, np.ndarray | None]:
    """The cumulated plastic strain and the porosity (None without porous points) of the
    committed state of the points of a :class:`~morphogen.fracture.bulk.PointBulk`."""
    from morphogen.homogenization.behaviours import POROUS, STATE_P
    from morphogen.homogenization.porous import porosity

    state = bulk.old
    p = state[:, STATE_P].copy()
    porous = bulk.kind == POROUS
    if not porous.any():
        return p, None
    f = np.zeros(len(p))
    f[porous] = porosity(state[porous], bulk.behaviours.data[2], bulk.pmat[porous])
    return p, f


def _bar_problem(bar: NotchedBar, material, fields: bool):
    """morphoGen's inelastic solver of bodies on the bar (see :func:`run_morphogen`): a
    :class:`~morphogen.fracture.cohesive.CohesiveProblem` without interface elements, which
    starts Newton's method of each step from the elastic predictor and records the
    reactions on the moving end and the internal variables of each converged step."""
    import scipy.sparse.linalg as spla

    from morphogen.fracture.cohesive import CohesiveProblem, Contact, Interfaces
    from morphogen.homogenization.fe import assemble
    from morphogen.homogenization.materials import material_table

    class BarProblem(CohesiveProblem):
        def _begin(self, u, load) -> None:
            self.start = u.copy()

        def _newton(self, u_try, hist, dofs, free, load_now, rate, tol, max_newton):
            # the elastic predictor: the increment of the prescribed displacements spread
            # over the body by the elastic stiffness (Code_Aster's PREDICTION='ELASTIQUE')
            if self.elastic is None:
                table = material_table(bar.mesh.phase, self.materials, "elastic")
                k = assemble(bar.mesh, 3, table.mat, table.matrices).tocsr()
                self.elastic = (spla.splu(k[free][:, free].tocsc()), k[free][:, dofs])
            lu, coupling = self.elastic
            step = u_try[dofs] - self.start[dofs]
            u_try[free] = self.start[free] + lu.solve(-(coupling @ step))
            return super()._newton(u_try, hist, dofs, free, load_now, rate, tol, max_newton)

        def _accept(self, u) -> None:
            self.start = u.copy()
            force, torque = _end_resultants(bar, self._parts[1])
            p, f = _point_values(self.bulk)
            mean = float(volumes @ p[bar.notch] / volumes.sum())
            self.frames.append((force, torque, mean, p if fields else None,
                                f if fields else None))  # fmt: skip

    volumes = bar.volumes[bar.notch]
    empty = np.zeros((0, 3), dtype=np.int64)
    interfaces = Interfaces(empty, empty, np.zeros((0, 2), dtype=np.int64))
    problem = BarProblem(bar.mesh, interfaces, {0: material}, Contact(1.0), bulk="points")
    problem.elastic, problem.frames = None, []
    return problem


def run_morphogen(bar: NotchedBar, case: NotchedBarCase, *, tol: float = 1e-10,
                  fields: bool = True) -> BarHistory:  # fmt: skip
    """The history of a loading of the bar computed by morphoGen (see the module): its
    inelastic solver of bodies (:class:`~morphogen.fracture.cohesive.CohesiveProblem`, the
    behaviours of morphoGen's points), Newton's method from the elastic predictor of each
    step to the relative residual ``tol``, the evenly spaced steps of the case (divided
    where Newton's method fails: the instants of the history are those of the converged
    steps). ``fields``: keep the cumulated plastic strain and the porosity of every point
    at every step."""
    problem = _bar_problem(bar, case.material, fields)
    yz = bar.mesh.nodes[bar.moving, 1:]
    rotation = np.column_stack([-yz[:, 1], yz[:, 0]])  # (u_y, u_z) of a unit rotation

    def axial(t):
        return case.loading(t)[0]

    def turn(t):
        return case.loading(t)[1] * rotation

    prescribed = [(bar.fixed, [0, 1, 2], 0.0), (bar.moving, [0], axial),
                  (bar.moving, [1, 2], turn)]  # fmt: skip
    start = time.perf_counter()
    result = problem.run(prescribed, 1.0, steps=int(case.steps), tol=tol,
                         duration=case.duration)  # fmt: skip
    seconds = time.perf_counter() - start
    t = np.asarray(result.loads)
    d, theta = case.loading(t)
    frames = problem.frames
    n = bar.mesh.n_elements
    p = f = None
    if fields:
        p = np.array([np.zeros(n)] + [fr[3] for fr in frames])
        if case.porous:
            f0 = case.material.porous_plasticity.porosity
            f = np.array([np.full(n, f0)] + [fr[4] for fr in frames])
    return BarHistory(
        "morphoGen",
        t * case.duration,
        d,
        theta,
        np.array([0.0] + [fr[0] for fr in frames]),
        np.array([0.0] + [fr[1] for fr in frames]),
        np.array([0.0] + [fr[2] for fr in frames]),
        p,
        f,
        seconds,
        np.asarray(result.iterations),
    )


# -- the study of Code_Aster --------------------------------------------------------------

#: The logical units of the files of the study: the mesh, the MFront source and its
#: library, the tables of the reactions and of the notch, the internal variables
_UNITS = {"mesh": 20, "mfront": 21, "library": 22, "reactions": 81, "notch": 82, "fields": 83}
#: The names of the cumulated plastic strain among the internal variables of MFront's
#: brick (rate-independent, Norton's flow) and of the porosity
_PLASTIC_NAMES = ("EquivalentPlasticStrain", "EquivalentViscoplasticStrain")
_POROSITY_NAME = "Porosity"


def behaviour_name(case: NotchedBarCase) -> str:
    """The name of the MFront behaviour of a case: ``NotchedBar`` and the words of its
    name (``NotchedBarTensionTorsion``)."""
    return "NotchedBar" + "".join(w.capitalize() for w in case.name.split("_"))


def _reals(values) -> str:
    """A tuple of reals of a command, to the last digit, at most four a line."""
    items = [repr(float(v) + 0.0) for v in values]
    rows = [", ".join(items[i : i + 4]) for i in range(0, len(items), 4)]
    return "(\n        " + ",\n        ".join(rows) + ",\n    )"


@dataclass
class AsterStudy:
    """The files of the study of Code_Aster of a case (:func:`write_aster_study`): the
    directory, the name of the files, the name of the MFront behaviour and the files
    written."""

    directory: Path
    name: str
    behaviour: str
    files: list[Path]


def write_aster_study(
    directory,
    bar: NotchedBar,
    case: NotchedBarCase,
    *,
    times=None,
    name: str = "notched_bar",
    tol: float = 1e-10,
    memory: float = 4096.0,
    time_limit: float = 3600.0,
) -> AsterStudy:
    """The files of the study of Code_Aster of a loading of the bar (see the module): the
    mesh (``<name>.mail``: the groups ``END0`` and ``END1`` of the nodes of the ends,
    ``NOTCH`` of the elements of the notch), the MFront source of the law
    (``<behaviour>.mfront``, :func:`morphogen.io.mfront.write_mfront` with its elastic
    constants as material properties: :func:`behaviour_name`), the command file
    (``<name>.comm``), the export file of ``run_aster`` (``<name>.export``, ``memory`` in
    MB, ``time_limit`` in s) and the description of the study (``<name>_aster.json``).
    ``times``: the instants of the steps (s; by default those of the case: those of a run
    of morphoGen, whose steps may have been divided); ``tol``: the relative residual of
    Newton's method (``RESI_GLOB_RELA``)."""
    from morphogen.io.code_aster import AsterGroups, _number, write_aster_mesh
    from morphogen.io.mfront import mfront_brick, write_mfront

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"name: letters, digits, '_', '-' or '.', got {name!r}")
    if not mfront_brick(case.material):
        raise ValueError("write_aster_study: a law of MFront's brick (morphogen.io.mfront)")
    times = case.times() if times is None else np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2 or times[0] != 0.0 or np.any(np.diff(times) <= 0):
        raise ValueError("times: increasing instants from 0")
    axial, twist = case.loading(times / case.duration)
    behaviour = behaviour_name(case)
    groups = AsterGroups(faces={}, elements={"NOTCH": bar.notch},
                         nodes={"END0": bar.fixed, "END1": bar.moving})  # fmt: skip
    mesh_file = write_aster_mesh(directory / f"{name}.mail", bar.mesh, groups=groups)
    source = write_mfront(case.material, directory / f"{behaviour}.mfront", name=behaviour,
                          elastic_properties=True)  # fmt: skip
    young, poisson = case.material.young, case.material.poisson
    length = bar.geometry["length"]
    u = _UNITS
    steps, elements = len(times) - 1, bar.mesh.n_elements
    comm = f"""# morphoGen {__version__}: the notched bar by Code_Aster and MFront, the case
# {case.name} (morphogen.validation.notched_bar): {elements} TETRA4 elements, {steps} steps
# to {_number(times[-1])} s; the end x = 0 clamped (END0), the end x = {_number(length)} (END1)
# moved by u_x = d(t), u_y = -theta(t) z, u_z = theta(t) y; the law {behaviour}, compiled by
# MFront from the source of morphogen.io.mfront
import os

import mgis.behaviour as mgis_bv
import numpy

from code_aster.Utilities import disable_fpe

DEBUT()

MESH = LIRE_MAILLAGE(FORMAT="ASTER", UNITE={u["mesh"]})
MODEL = AFFE_MODELE(
    MAILLAGE=MESH, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="3D")
)
LAW = CREA_LIB_MFRONT(
    NOM_COMPOR="{behaviour}", UNITE_MFRONT={u["mfront"]}, UNITE_LIBRAIRIE={u["library"]}
)
# the material properties of the behaviour: its Young's modulus and Poisson's ratio (ELAS
# for the elastic predictor; no thermal strain at the reference temperature, 293.15 K)
STEEL = DEFI_MATERIAU(
    ELAS=_F(E={_number(young)}, NU={_number(poisson)}, ALPHA=0.0),
    MFRONT=_F(LISTE_COEF=({_number(young)}, {_number(poisson)})),
)
T0 = CREA_CHAMP(
    TYPE_CHAM="NOEU_TEMP_R", OPERATION="AFFE", MAILLAGE=MESH,
    AFFE=_F(TOUT="OUI", NOM_CMP="TEMP", VALE=293.15),
)
MATS = AFFE_MATERIAU(
    MAILLAGE=MESH, AFFE=_F(TOUT="OUI", MATER=STEEL),
    AFFE_VARC=_F(TOUT="OUI", NOM_VARC="TEMP", CHAM_GD=T0, VALE_REF=293.15),
)

# the instants of the steps and the histories of the axial displacement and of the twist
TIMES = DEFI_LIST_REEL(VALE={_reals(times)})
AXIAL = DEFI_FONCTION(NOM_PARA="INST", VALE={_reals(np.column_stack([times, axial]).ravel())})
TWIST = DEFI_FONCTION(NOM_PARA="INST", VALE={_reals(np.column_stack([times, twist]).ravel())})
UY = FORMULE(VALE="-Z", NOM_PARA=("X", "Y", "Z"))
UZ = FORMULE(VALE="Y", NOM_PARA=("X", "Y", "Z"))
FIXED = AFFE_CHAR_MECA(MODELE=MODEL, DDL_IMPO=_F(GROUP_NO="END0", DX=0.0, DY=0.0, DZ=0.0))
PULL = AFFE_CHAR_MECA(MODELE=MODEL, DDL_IMPO=_F(GROUP_NO="END1", DX=1.0))
TURN = AFFE_CHAR_MECA_F(MODELE=MODEL, DDL_IMPO=_F(GROUP_NO="END1", DY=UY, DZ=UZ))

# MFront's iterations may overflow on their way (the exponential of the porous criterion),
# which the brick handles: no trap of the floating point exceptions while they run
with disable_fpe():
    RESU = STAT_NON_LINE(
        MODELE=MODEL,
        CHAM_MATER=MATS,
        EXCIT=(
            _F(CHARGE=FIXED),
            _F(CHARGE=PULL, FONC_MULT=AXIAL),
            _F(CHARGE=TURN, FONC_MULT=TWIST),
        ),
        COMPORTEMENT=_F(RELATION="MFRONT", COMPOR_MFRONT=LAW, TOUT="OUI", SYME_MATR_TANG="NON"),
        INCREMENT=_F(LIST_INST=TIMES),
        NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1, PREDICTION="ELASTIQUE"),
        CONVERGENCE=_F(RESI_GLOB_RELA={_number(tol)}, ITER_GLOB_MAXI=50),
        SOLVEUR=_F(METHODE="MUMPS"),
    )

# the reactions on the moving end: the resultant force and its moment about the axis
RESU = CALC_CHAMP(reuse=RESU, RESULTAT=RESU, FORCE="REAC_NODA")
ENDS = POST_RELEVE_T(
    ACTION=_F(
        INTITULE="END1", OPERATION="EXTRACTION", GROUP_NO="END1", RESULTAT=RESU,
        NOM_CHAM="REAC_NODA", RESULTANTE=("DX", "DY", "DZ"), MOMENT=("DRX", "DRY", "DRZ"),
        POINT=({_number(length)}, 0.0, 0.0), TOUT_ORDRE="OUI",
    )
)
IMPR_TABLE(
    TABLE=ENDS, UNITE={u["reactions"]}, FORMAT="TABLEAU", FORMAT_R="E20.13",
    NOM_PARA=("NUME_ORDRE", "INST", "RESULT_X", "MOMENT_X"),
)

# the internal variables of the behaviour (MGIS): the cumulated plastic strain, the porosity
BEHAVIOUR = mgis_bv.load(
    os.path.abspath("fort.{u["library"]}"), "{behaviour}", mgis_bv.Hypothesis.Tridimensional
)
OFFSETS = {{
    v.name: mgis_bv.getVariableOffset(BEHAVIOUR.isvs, v.name, BEHAVIOUR.hypothesis)
    for v in BEHAVIOUR.isvs
}}
PLASTIC = next(OFFSETS[n] for n in {_PLASTIC_NAMES!r} if n in OFFSETS)
POROSITY = OFFSETS.get({_POROSITY_NAME!r})

# the mean of the cumulated plastic strain over the elements of the notch
NOTCH = POST_ELEM(
    RESULTAT=RESU, MODELE=MODEL,
    INTEGRALE=_F(GROUP_MA="NOTCH", NOM_CHAM="VARI_ELGA", NOM_CMP="V%d" % (PLASTIC + 1),
                 TYPE_MAILLE="3D"),
)
IMPR_TABLE(TABLE=NOTCH, UNITE={u["notch"]}, FORMAT="TABLEAU", FORMAT_R="E20.13")

# the cumulated plastic strain and the porosity of every point (one per element) at every
# instant, an array of NumPy
FIELDS = {{"plastic_strain": [], "porosity": [], "instants": []}}
for rank in RESU.getIndexes():
    values, _ = RESU.getField("VARI_ELGA", rank).toSimpleFieldOnCells().getValues()
    assert values.shape[0] == {bar.mesh.n_elements}, values.shape
    FIELDS["instants"].append(RESU.getTime(rank))
    FIELDS["plastic_strain"].append(values[:, PLASTIC])
    if POROSITY is not None:
        FIELDS["porosity"].append(values[:, POROSITY])
with open("fort.{u["fields"]}", "wb") as out:
    numpy.savez(out, **{{k: numpy.array(v) for k, v in FIELDS.items() if v}})

FIN()
"""
    comm_file = directory / f"{name}.comm"
    comm_file.write_text(comm, encoding="ascii")
    tables = {key: f"{name}_{key}.table" for key in ("reactions", "notch")}
    fields = f"{name}_fields.npz"
    export = [
        f"P time_limit {time_limit:g}",
        f"P memory_limit {memory:g}",
        "P ncpus 1",
        "P mpi_nbcpu 1",
        f"F comm {comm_file.name} D 1",
        f"F mail {mesh_file.name} D {u['mesh']}",
        f"F libr {source.name} D {u['mfront']}",
        f"F mess {name}.mess R 6",
        *[f"F libr {file} R {u[key]}" for key, file in tables.items()],
        f"F libr {fields} R {u['fields']}",
    ]
    export_file = directory / f"{name}.export"
    export_file.write_text("\n".join(export) + "\n", encoding="ascii")
    manifest = {
        "morphogen": __version__,
        "name": name,
        "case": case.name,
        "behaviour": behaviour,
        "porous": bool(case.porous),
        "initial_porosity": case.material.porous_plasticity.porosity if case.porous else None,
        "elements": int(bar.mesh.n_elements),
        "times": times.tolist(),
        "axial": axial.tolist(),
        "twist": twist.tolist(),
        "tables": tables,
        "fields": fields,
    }
    target = directory / f"{name}_aster.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files = [mesh_file, source, comm_file, export_file, target]
    return AsterStudy(directory, name, behaviour, files)


def read_aster_study(directory, name: str = "notched_bar") -> BarHistory:
    """The history of a study of Code_Aster written by :func:`write_aster_study` and run:
    its reactions (the resultant force and moment about the axis of ``REAC_NODA`` on the
    moving end), the mean cumulated plastic strain of the notch (the integral of
    ``POST_ELEM`` over the volume of the notch) and the fields of the internal variables;
    its ``seconds``, those of the job when the output of ``run_aster`` holds them."""
    from morphogen.io.code_aster import read_aster_table

    directory = Path(directory)
    manifest = json.loads((directory / f"{name}_aster.json").read_text(encoding="utf-8"))
    times = np.asarray(manifest["times"])
    n = len(times)
    reactions = read_aster_table(directory / manifest["tables"]["reactions"])
    notch = read_aster_table(directory / manifest["tables"]["notch"])

    def by_rank(table, column):
        values = np.full(n, np.nan)
        values[np.asarray(table["NUME_ORDRE"], dtype=int)] = table[column]
        return values

    inte = next(c for c in notch if c.startswith("INTE_"))
    instants = by_rank(reactions, "INST")
    if not np.allclose(instants, times, rtol=0.0, atol=1e-9 * max(times[-1], 1.0)):
        raise ValueError(f"{directory}: the instants of the results are not those of the study")
    fields = np.load(directory / manifest["fields"])
    plastic = fields["plastic_strain"]
    porosity = None
    if "porosity" in fields.files:
        # the natural state of the internal variables of the export is zero: its porosity
        # is f0 until the matrix flows (that of the initial state, before any integration)
        porosity = np.where(plastic > 0, fields["porosity"], manifest["initial_porosity"])
    seconds = math.nan
    log = directory / f"{name}.log"
    if log.exists():
        found = re.findall(r"^Total\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)", log.read_text(
            encoding="utf-8", errors="replace"), flags=re.M)  # fmt: skip
        if found:
            seconds = float(found[-1])
    return BarHistory(
        "Code_Aster",
        times,
        np.asarray(manifest["axial"]),
        np.asarray(manifest["twist"]),
        by_rank(reactions, "RESULT_X"),
        by_rank(reactions, "MOMENT_X"),
        by_rank(notch, inte) / by_rank(notch, "VOL"),
        plastic,
        porosity,
        seconds,
    )


def run_aster_study(directory, name: str = "notched_bar", *, run_aster=None,
                    timeout: float | None = None) -> BarHistory:  # fmt: skip
    """Run a study written by :func:`write_aster_study` with Code_Aster (``run_aster``:
    the program, by default :func:`morphogen.io.code_aster.aster_executable`) and read its
    history (:func:`read_aster_study`); its ``seconds``, the wall-clock time of the job.
    MFront compiles the behaviour in the job: ``mfront`` and a C++ compiler where
    Code_Aster runs."""
    from morphogen.io.code_aster import _run_job

    directory = Path(directory)
    start = time.perf_counter()
    _run_job(directory, name, run_aster, timeout)
    seconds = time.perf_counter() - start
    history = read_aster_study(directory, name)
    history.seconds = seconds
    return history


# -- the comparison ----------------------------------------------------------------------


def compare_histories(reference: BarHistory, other: BarHistory) -> dict[str, float]:
    """The differences of two histories of the same loading over all their steps
    (:func:`~morphogen.validation.comparison.trajectory_errors`): of the force, the torque
    and the mean cumulated plastic strain of the notch, relative to the largest magnitude
    of the reference over the history; of the cumulated plastic strain and the porosity of
    the points, the largest absolute difference over all the points and all the
    instants."""
    from morphogen.validation.comparison import trajectory_errors

    if reference.times.shape != other.times.shape or not np.allclose(
        reference.times, other.times, rtol=1e-12, atol=1e-12 * max(reference.times[-1], 1.0)
    ):
        raise ValueError("compare_histories: histories of the same instants")
    return trajectory_errors(reference.histories(), other.histories())


@dataclass
class CrossCheck:
    """A case computed by morphoGen and by Code_Aster on the same mesh
    (:func:`cross_check`): the ``case``, the two histories, the ``errors`` of Code_Aster's
    against morphoGen's (:func:`compare_histories`) and the directory of the study."""

    case: NotchedBarCase
    morphogen: BarHistory
    aster: BarHistory
    errors: dict[str, float]
    directory: Path

    def summary(self) -> dict:
        """The case, the size of the problem, the run times and the errors."""
        return {
            "case": self.case.name,
            "steps": len(self.morphogen.times) - 1,
            "morphogen_seconds": self.morphogen.seconds,
            "aster_seconds": self.aster.seconds,
            "force_max": float(np.abs(self.morphogen.force).max()),
            "torque_max": float(np.abs(self.morphogen.torque).max()),
            "plastic_strain_max": float(self.morphogen.plastic_strain.max())
            if self.morphogen.plastic_strain is not None else math.nan,
            **{f"error_{k}": v for k, v in self.errors.items()},
        }  # fmt: skip


def cross_check(case: NotchedBarCase, directory, *, bar: NotchedBar | None = None,
                tol: float = 1e-10, run_aster=None) -> CrossCheck:  # fmt: skip
    """A case computed by morphoGen (:func:`run_morphogen`), then by Code_Aster at the
    instants of morphoGen's steps (:func:`write_aster_study`, :func:`run_aster_study`, the
    study in ``directory``), and their differences (:func:`compare_histories`); ``bar``:
    the mesh (by default :func:`notched_bar_mesh`), ``tol``: the relative residual of the
    Newton iterations of both."""
    bar = notched_bar_mesh() if bar is None else bar
    ours = run_morphogen(bar, case, tol=tol)
    study = write_aster_study(directory, bar, case, times=ours.times, name=case.name, tol=tol)
    theirs = run_aster_study(study.directory, study.name, run_aster=run_aster)
    return CrossCheck(case, ours, theirs, compare_histories(ours, theirs), study.directory)
