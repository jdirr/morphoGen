"""The collapse of periodic plates: the strength of the cell of a plate beyond its first
yield, its phases perfectly plastic.

Past its elastic limit (:mod:`~morphogen.homogenization.plate_strength`) a plate of ductile
phases redistributes its stresses: the faces of a section yield, then its whole depth, and
the resultants rise toward the limit loads of the plate — the plastic moment of a section,
the skins and the core of a sandwich fully plastic, the ligaments of a perforated plate.
:func:`plate_collapse` loads the cell of the whole thickness of the plate along its
generalized strains, its phases elastic and perfectly plastic (von Mises, at the strengths
of :func:`~morphogen.homogenization.plate_strength.plate_strength`): the loading paths of
:class:`~morphogen.homogenization.nonlinear.NonlinearFEProblem` on its cell periodic along x
and y and free on its faces, the six generalized strains its macroscopic unknowns — a
combination of them driven, the resultants of the others held. Each resultant alone (the
others zero) and each ray of resultants in the plane of two is driven from the strain of
its first yield, doubled until its load no longer rises: the limit load, approached from
below. The limit loads depend on the strengths of the phases alone, not on
their elasticity, which sets the path to them: an anisotropic elastic phase takes the
isotropic moduli of its mean stiffness.

References: J. Salençon, Calcul à la rupture et analyse limite (1983); P. Suquet, in
Homogenization Techniques for Composite Media, Lecture Notes in Physics 272 (1987) 193;
A. A. Ilyushin, Plasticité (1956).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.materials import Material
from morphogen.homogenization.nonlinear import NonlinearFEProblem, _FEPaths
from morphogen.homogenization.paths import LoadingPath
from morphogen.homogenization.plate_strength import _strengths, plate_strength
from morphogen.homogenization.plates import PlateProblem, plate_displacements
from morphogen.mesh.tetra import TetMesh
from morphogen.stopping import checkpoint

__all__ = [
    "COLLAPSE_RESULTANTS",
    "PlateCollapse",
    "collapse_entries",
    "collapse_entry_names",
    "plate_collapse",
]

#: the resultants whose limits the collapse gives: the membrane forces and the moments
COLLAPSE_RESULTANTS = ("N11", "N22", "N12", "M11", "M22", "M12")


class _PlatePaths(_FEPaths):
    """The loading paths of the cell of a plate (:class:`_PlatePathProblem`): its
    fluctuation periodic along x and y, its faces free, its macroscopic unknowns the
    generalized strains ``E11``, ``E22``, ``2 E12``, ``h K11``, ``h K22``, ``2 h K12`` (the
    curvatures times the thickness ``h``: one scale for all) in the basis of the problem
    (:attr:`_PlatePathProblem.basis`), their conjugates the area of the cell times ``N11``,
    ``N22``, ``N12``, ``M11 / h``, ``M22 / h``, ``M12 / h`` in the dual basis — the work of
    the nodal forces on the displacements of the unit strains."""

    @staticmethod
    def _key(problem) -> tuple:
        return ("plate",)

    def _macro_fields(self) -> np.ndarray:
        if self._unit is None:
            p = self.problem
            lifts = plate_displacements(self.mesh.nodes, p.lower, p.upper, p.reference)
            unit = lifts.reshape(6, -1).T / _scales(p.thickness)  # (h K: K = 1 / h)
            self._unit = np.ascontiguousarray(unit @ p.basis)
        return self._unit

    def displacement(self, q, e) -> np.ndarray:
        return self._macro_fields() @ np.asarray(e, dtype=float) + self.t_mat @ q

    def forces(self, sigma, wts):
        r_q, _, fscale = super().forces(sigma, wts)
        self.total = self._macro_fields().T @ self.nodal
        return r_q, self.total.copy(), fscale

    def macro_response(self, tangent, wts, v) -> np.ndarray:
        return self._macro_fields().T @ (self._k @ (self.t_mat @ v))

    def coupling(self, tangent, wts, unknown):
        unit = self._macro_fields()
        self.columns[:, :] = self._k @ unit
        self.kee[:, :] = unit.T @ self.columns
        return self.t_tr @ self.columns[:, unknown], self.kee

    def macro_columns(self, tangent, wts) -> tuple[np.ndarray, np.ndarray]:
        unit = self._macro_fields()
        columns = self.full_tangent(tangent, wts) @ unit
        return columns, unit.T @ columns


class _PlatePathProblem(NonlinearFEProblem):
    """The loading paths of the cell of a plate normal to ``z`` (a box cell, as
    :class:`~morphogen.homogenization.plates.PlateProblem`), in small strains: the six
    components of a path those of :class:`_PlatePaths` in the ``basis`` (6 x 6: the
    components of the paths are ``basis^-1`` times the generalized strains, their stresses
    ``basis^T`` times the resultants per unit area)."""

    def __init__(self, mesh: TetMesh, materials: dict[int, Material], *,
                 reference: float | None = None, **options) -> None:  # fmt: skip
        if not isinstance(mesh, TetMesh):
            raise TypeError("the cell of a plate is a TetMesh (see morphogen.mesh.conforming)")
        if mesh.whole:
            raise ValueError("whole periodic cells are periodic along the three axes: mesh "
                             "the cell of the plate in its box (cells='box')")  # fmt: skip
        super().__init__(mesh, materials, "periodic", **options)
        self.lower = np.asarray(mesh.lower, dtype=float)
        self.upper = np.asarray(mesh.upper, dtype=float)
        size = self.upper - self.lower
        self.thickness = float(size[2])
        self.area = float(size[0] * size[1])
        middle = 0.5 * (self.lower[2] + self.upper[2])
        self.reference = middle if reference is None else float(reference)
        self.box_volume = self.area  # (the targets: resultants per unit area)
        self.basis = np.eye(6)
        self._disc = None

    def _discretization(self) -> _PlatePaths:
        self._disc = _PlatePaths(self)
        return self._disc

    def _record(self, rec, t, e, temp, wts, sigma, grads, p, n_groups, first=False):
        super()._record(rec, t, e, temp, wts, sigma, grads, p, n_groups, first)
        if not first:
            rec["s"][-1] = self._disc.total / self.area


def _scales(h: float) -> np.ndarray:
    """The factors of the generalized strains to the components of :class:`_PlatePaths`
    (the curvatures times ``h``), and of their stresses to the resultants (the moments
    over ``h``, times ``h``)."""
    return np.array([1.0, 1.0, 1.0, h, h, h])


def _isotropic(material: Material) -> Material:
    """An elastic phase that may yield (von Mises): the isotropic moduli of the material,
    or of the mean of its stiffness (Voigt's) when it is anisotropic."""
    bulk, shear = material.moduli("voigt")
    return Material(young=9.0 * bulk * shear / (3.0 * bulk + shear),
                    poisson=(3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear)),
                    density=material.density)  # fmt: skip


def _plastic(materials: dict[int, Material], table: dict) -> dict[int, Material]:
    """The phases elastic and perfectly plastic at their strengths (von Mises)."""
    out = {}
    for p, material in materials.items():
        if material.void:
            out[p] = material
            continue
        base = _isotropic(material)
        if p in table:
            yield_stress = float(table[p][0])
            base = dataclasses.replace(base, plasticity=Plasticity(yield_stress=yield_stress))
        out[p] = base
    return out


def _drive(problem: _PlatePathProblem, basis: np.ndarray, driven: int, start: float, *,
           tol: float, doublings: int, increments: int) -> dict:  # fmt: skip
    """A path of the cell in a ``basis`` of its generalized strains: the component
    ``driven`` from ``start`` (its first yield), doubled at each segment of ``increments``
    steps, the stresses of the others zero, until its conjugate (the load) rises by less
    than ``tol`` of itself over a doubling. The loads at the doublings, whether they
    settled, and the generalized strains and resultants of the steps (in the scaled units
    of :class:`_PlatePaths`)."""
    controls = np.zeros(6, dtype=bool)
    controls[driven] = True
    scales = np.concatenate([[0.0], 2.0 ** np.arange(doublings + 1)])
    values = np.zeros((scales.size, 6))
    values[:, driven] = scales * start
    path = LoadingPath(times=tuple(range(scales.size)), values=values, controls=controls,
                       increments=(1,) + (int(increments),) * doublings)  # fmt: skip
    dual = np.linalg.inv(basis).T
    strains, resultants, loads = [], [], []
    settled = False

    def monitor(step) -> bool:
        nonlocal settled
        checkpoint()
        stress = step.disc.total / problem.area
        strains.append(basis @ np.asarray(step.strain, dtype=float))
        resultants.append(dual @ stress)
        if step.time < 1.0 or abs(step.time - round(step.time)) > 1e-9:
            return False
        loads.append(float(stress[driven]))
        if len(loads) >= 3 and loads[-1] - loads[-2] <= tol * abs(loads[-1]):
            settled = True
        return settled

    problem.basis = np.asarray(basis, dtype=float)
    try:
        problem.run(path, monitor=monitor)
    except RuntimeError:  # (no convergence near the collapse: the steps reached)
        pass
    finally:
        problem.basis = np.eye(6)
    return {"loads": loads, "settled": settled, "strains": np.array(strains).reshape(-1, 6),
            "resultants": np.array(resultants).reshape(-1, 6)}  # fmt: skip


def _ray(i: int, j: int, p: float, q: float) -> np.ndarray:
    """The basis of a ray of resultants ``(p, q)`` in the plane of the components ``i`` and
    ``j``: its first component conjugate to the load along the ray (``(p s_i + q s_j) /
    (p² + q²)``), its second to the load across it (``p s_j - q s_i``), held at zero."""
    basis = np.eye(6)
    norm = p * p + q * q
    basis[[i, j], i] = p / norm, q / norm
    basis[[i, j], j] = -q, p
    return basis


@dataclass
class PlateCollapse:
    """The collapse of a plate: the ``limits`` of each resultant alone (the others zero;
    forces per unit length, moments), the ``elastic`` limits of its first yield
    (:meth:`~morphogen.homogenization.plate_strength.PlateStrength.limits`) and their ratios
    (``reserve``: the plastic reserve of the plate), the ``paths`` of each — its generalized
    strain and the six resultants at each step (``strain``: n, ``resultants``: n x 6) — and
    whether each settled on its limit (``settled``); with an envelope, the boundary of the
    domain of the limit loads in the plane of two resultants (``envelope``: points x 2, the
    others zero; ``envelope_names``) and that of the elastic domain (``elastic_envelope``)."""

    limits: dict[str, float]
    elastic: dict[str, float]
    reserve: dict[str, float]
    paths: dict[str, dict] = field(default_factory=dict)
    settled: dict[str, bool] = field(default_factory=dict)
    envelope: np.ndarray | None = None
    envelope_names: tuple[str, str] | None = None
    elastic_envelope: np.ndarray | None = None


def collapse_entry_names(resultants=COLLAPSE_RESULTANTS) -> tuple[str, ...]:
    """The names of the scalar entries of the collapse of a plate (:func:`collapse_entries`):
    the limit of each of the ``resultants`` alone and its plastic reserve
    (``reserve_N11``...)."""
    names = tuple(resultants)
    return names + tuple(f"reserve_{name}" for name in names)


def collapse_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the collapse of a plate (the result of the property
    ``plate_collapse`` of :func:`~morphogen.homogenization.apparent.homogenize`): the limit
    of each resultant alone and its reserve over the first yield."""
    out = {name: float(value) for name, value in result["limits"].items()}
    out.update({f"reserve_{name}": float(value) for name, value in result["reserve"].items()})
    return out


def plate_collapse(mesh: TetMesh, materials: dict[int, Material], *, strengths=None,
                   resultants=COLLAPSE_RESULTANTS, envelope=None, points: int = 16,
                   tol: float = 1e-4, doublings: int = 12, increments: int = 4,
                   integration: str = "bbar", newton_tol: float = 1e-6,
                   solver: str = "auto", problem=None) -> PlateCollapse:  # fmt: skip
    """The collapse of a plate periodic in its plane, from the cell of its whole thickness
    (normal to ``z``, as :func:`~morphogen.homogenization.plates.plate_stiffness`; a mesh of
    4-node elements is made of 10-node ones), its phases elastic and perfectly plastic at the
    ``strengths`` of :func:`~morphogen.homogenization.plate_strength.plate_strength` (von
    Mises; ``{phase: yield stress}``, by default those of their ``plasticity``): the limit
    load of each of the ``resultants`` alone (among :data:`COLLAPSE_RESULTANTS`, the others
    zero), its generalized strain driven from that of its first yield and doubled
    ``doublings`` times at most, in steps of ``increments``, until the resultant rises by
    less than ``tol`` of itself over a doubling: its limit, approached from below (the
    load of a perfectly plastic plate rises toward it). With ``envelope`` (two resultants),
    the boundary of the domain of
    the limit loads in their plane: along ``points`` rays of resultants (the others zero),
    those of the ellipse through the limits of each, with the boundary of the elastic
    domain. ``integration``: that of :class:`~morphogen.homogenization.nonlinear.
    NonlinearFEProblem` (B-bar by default: the plastic flow is isochoric). Returns a
    :class:`PlateCollapse`, in the units of the materials and of the cell (forces per unit
    length: stress x length; moments: stress x length²). ``problem``: a
    :class:`~morphogen.homogenization.plates.PlateProblem` of the same mesh (of 10-node
    elements) and materials whose elastic solutions it takes."""
    names = tuple(resultants)
    unknown = sorted(set(names) - set(COLLAPSE_RESULTANTS))
    if unknown or not names:
        raise ValueError(f"resultants: among {COLLAPSE_RESULTANTS}, got {list(names)}")
    if envelope is not None:
        envelope = tuple(envelope)
        if (
            len(envelope) != 2
            or len(set(envelope)) != 2
            or not set(envelope) <= set(COLLAPSE_RESULTANTS)
        ):
            raise ValueError(f"envelope: two resultants among {COLLAPSE_RESULTANTS}")
    if isinstance(points, bool) or int(points) != points or points < 4 or points % 2:
        raise ValueError("points: an even number, 4 or more")
    if not 0.0 < float(tol) < 1.0:
        raise ValueError("tol: a number in (0, 1)")
    for key, value, least in (("doublings", doublings, 2), ("increments", increments, 1)):
        if isinstance(value, bool) or int(value) != value or value < least:
            raise ValueError(f"{key}: an integer, {least} or more")
    if not isinstance(mesh, TetMesh):
        raise TypeError("the cell of a plate is a TetMesh (see morphogen.mesh.conforming)")
    cell = mesh.quadratic() if mesh.order == 1 else mesh
    if problem is None or mesh.order == 1:
        problem = PlateProblem(cell, materials, solver=solver)
    elastic_problem = problem
    if elastic_problem.empty:
        raise ValueError("plate_collapse: no material carries the plate")
    phases = np.asarray(elastic_problem.mesh.phase)
    table = _strengths(materials, phases, "von_mises", strengths)
    strength = plate_strength(cell, materials, strengths=strengths, shear=False,
                              problem=elastic_problem)  # fmt: skip
    first = strength.limits()
    compliance = np.linalg.inv(elastic_problem.stiffness())
    problem = _PlatePathProblem(cell, _plastic(materials, table), integration=integration,
                                newton_tol=newton_tol, solver=solver)  # fmt: skip
    scale = _scales(problem.thickness)
    options = {"tol": float(tol), "doublings": int(doublings), "increments": int(increments)}
    wanted = list(dict.fromkeys(names + (envelope or ())))
    limits, settled, paths = {}, {}, {}
    for name in wanted:
        i = COLLAPSE_RESULTANTS.index(name)
        start = first[name] * compliance[i, i] * scale[i]  # (its strain at the first yield)
        run = _drive(problem, np.eye(6), i, start, **options)
        limits[name] = float(run["loads"][-1] * scale[i]) if run["loads"] else np.nan
        settled[name] = bool(run["settled"])
        paths[name] = {"strain": run["strains"][:, i] / scale[i],
                       "resultants": run["resultants"] * scale}  # fmt: skip
    result = PlateCollapse(
        limits={n: limits[n] for n in names},
        elastic={n: float(first[n]) for n in names},
        reserve={n: limits[n] / float(first[n]) for n in names},
        paths={n: paths[n] for n in names},
        settled={n: settled[n] for n in names},
    )
    if envelope is not None:
        i, j = (COLLAPSE_RESULTANTS.index(n) for n in envelope)
        half = []
        for theta in np.linspace(0.0, np.pi, int(points) // 2, endpoint=False):
            loads = np.zeros(6)  # (the ray, resultants)
            loads[i] = limits[envelope[0]] * np.cos(theta)
            loads[j] = limits[envelope[1]] * np.sin(theta)
            lam = strength.factor(loads)  # its first yield
            p, q = loads[i] / scale[i], loads[j] / scale[j]
            basis = _ray(i, j, p, q)
            start = float(np.linalg.solve(basis, lam * scale * (compliance @ loads))[i])
            run = _drive(problem, basis, i, start, **options)
            factor = run["loads"][-1] if run["loads"] else np.nan
            half.append(factor * loads[[i, j]])
        half = np.array(half)
        result.envelope = np.concatenate([half, -half])
        result.envelope_names = envelope
        result.elastic_envelope = strength.envelope(*envelope, points=72)
    return result
