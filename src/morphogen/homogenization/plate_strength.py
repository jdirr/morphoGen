"""The elastic limits of periodic plates: the first yield of the cell of a plate under its
membrane forces, bending moments and shear forces.

The stress in the cell of a plate (:mod:`~morphogen.homogenization.plates`) is linear in its
resultants: the membrane forces and moments ``(N, M)`` load it through the displacements of
the generalized strains ``[[A, B], [B^T, D]]^-1 (N, M)`` (those of Kirchhoff and Love), and
the shear forces ``Q`` through those of the bending gradient of Lebee and Sab, the part of
Reissner and Mindlin ``R = 2/3 i.Q`` (:meth:`~morphogen.homogenization.plates.PlateProblem.
gradient_displacements`) — the stress of a moment that varies along the plate where it
vanishes. Within each 10-node element on straight edges the stress is linear: its extremes
are at the corners, where :func:`plate_strength` takes it for each unit resultant. A
criterion of each phase that is homogeneous of degree one in the stress (von Mises, Tresca,
Rankine) then gives the load factor of the first yield of any combination of resultants,
the smallest over the points of ``strength / equivalent stress``: the elastic domain of the
plate, the intersection of those of its points (convex for convex criteria), whose limits
along each resultant alone and sections in the plane of two (:class:`PlateStrength`) bound
the loads that leave it elastic — the yield of the faces of a sandwich, of the walls of its
core in shear, the ply that yields first in a laminate. It is the elastic limit, not the
collapse: beyond it the plate redistributes its stresses. At the re-entrant corners of a
cell (the walls of a core meeting its skins) the elastic stress is singular: the limits
fall there as the elements shrink, those of the corners as meshed.

References: A. Lebee, K. Sab, Int. J. Solids Struct. 48 (2011) 2878; T. Lewinski, J. J.
Telega, Plates, Laminates and Shells: Asymptotic Analysis and Homogenization (2000).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen._jit import njit
from morphogen.homogenization.fe import _geometry, _point_gradients, _product, _strain_of
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plates import _add_plate_strain
from morphogen.mesh.tetra import TetMesh

__all__ = [
    "CRITERIA",
    "RESULTANTS",
    "PlateStrength",
    "plate_strength",
    "strength_entries",
    "strength_entry_names",
]

#: the resultants of a plate: membrane forces, bending moments and shear forces (per unit
#: length; ``N12`` and ``M12`` those of the engineering shears)
RESULTANTS = ("N11", "N22", "N12", "M11", "M22", "M12", "Q1", "Q2")
#: the criteria of the phases: von Mises's and Tresca's (a yield stress), Rankine's (the
#: largest principal stress against a tensile strength, the smallest against a
#: compressive one)
CRITERIA = ("von_mises", "tresca", "rankine")


@njit(cache=True)
def _corner_stresses(nodes, elements, order, mat, matrices, fields, strains, reference):
    """The stresses (elements x 4 corners x fields x 6, Voigt order 11 22 33 23 13 12) of the
    fluctuations (fields x 3n) with the strains of Kirchhoff and Love of their generalized
    strains (fields x 6; ``reference``: the height of the reference plane) at the corners of
    each element (zero for the void ones, ``mat < 0``)."""
    n_el, nn = elements.shape
    nf = fields.shape[0]
    out = np.zeros((n_el, 4, nf, 6))
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    bary = np.zeros(4)
    eps = np.empty(6)
    sig = np.empty(6)
    for e in range(n_el):
        if mat[e] < 0:
            continue
        _, curved = _geometry(nodes, elements, e, x, gl, dev)
        for c in range(4):
            bary[:] = 0.0
            bary[c] = 1.0
            _point_gradients(order, curved, gl, dev, bary, grad)
            z = nodes[elements[e, c], 2] - reference
            for f in range(nf):
                _strain_of(grad, elements, e, fields[f], eps)
                _add_plate_strain(strains, f, z, eps)
                _product(matrices[mat[e]], eps, sig)
                for i in range(6):
                    out[e, c, f, i] = sig[i]
    return out


def _von_mises(s: np.ndarray) -> np.ndarray:
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2
                          + (s[:, 2] - s[:, 0]) ** 2)
                   + 3.0 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))  # fmt: skip


def _principal(s: np.ndarray) -> np.ndarray:
    """The principal stresses (points x 3, increasing)."""
    t = np.empty((len(s), 3, 3))
    t[:, 0, 0], t[:, 1, 1], t[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    t[:, 1, 2] = t[:, 2, 1] = s[:, 3]
    t[:, 0, 2] = t[:, 2, 0] = s[:, 4]
    t[:, 0, 1] = t[:, 1, 0] = s[:, 5]
    return np.linalg.eigvalsh(t)


@dataclass
class PlateStrength:
    """The stresses of the points of the cell of a plate per unit resultant (``stresses``:
    points x resultants x 6, the resultants of :data:`RESULTANTS` that were solved,
    ``names``), the points (``points``: their coordinates; ``phases``) and the strengths of
    their phases under a ``criterion`` (``strengths``: a yield stress per point, or a
    tensile and a compressive strength for Rankine's, points x 2)."""

    stresses: np.ndarray
    points: np.ndarray
    phases: np.ndarray
    strengths: np.ndarray
    criterion: str
    names: tuple[str, ...]

    def _loads(self, resultants) -> np.ndarray:
        if isinstance(resultants, dict):
            unknown = sorted(set(resultants) - set(self.names))
            if unknown:
                raise ValueError(f"resultants: among {self.names}, got {unknown}")
            return np.array([float(resultants.get(n, 0.0)) for n in self.names])
        values = np.asarray(resultants, dtype=float).reshape(-1)
        if values.size > len(self.names):
            raise ValueError(f"resultants: at most {len(self.names)} ({', '.join(self.names)})")
        out = np.zeros(len(self.names))
        out[: values.size] = values
        return out

    def _ratios(self, resultants) -> np.ndarray:
        """The load factor of each point: its strength over its equivalent stress (infinite
        where nothing stresses it)."""
        s = np.einsum("prk,r->pk", self.stresses, self._loads(resultants))
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.criterion == "rankine":
                p = _principal(s)
                tension = np.where(p[:, 2] > 0.0, self.strengths[:, 0] / p[:, 2], np.inf)
                compression = np.where(p[:, 0] < 0.0, self.strengths[:, 1] / -p[:, 0], np.inf)
                return np.minimum(tension, compression)
            if self.criterion == "tresca":
                p = _principal(s)
                eq = p[:, 2] - p[:, 0]
            else:
                eq = _von_mises(s)
            return np.where(eq > 0.0, self.strengths[:, 0] / eq, np.inf)

    def factor(self, resultants) -> float:
        """The load factor of the first yield of the plate under ``resultants`` (in the order
        of :data:`RESULTANTS`, or a mapping of their names): the largest ``λ`` that leaves
        every point of the cell within the criterion of its phase under ``λ`` times them."""
        return float(self._ratios(resultants).min())

    def critical(self, resultants) -> dict:
        """The first yield under ``resultants``: its ``factor``, the ``point`` of the cell
        and the ``phase`` that yield first, and the ``stress`` there at the first yield."""
        ratios = self._ratios(resultants)
        i = int(np.argmin(ratios))
        lam = float(ratios[i])
        stress = np.einsum("rk,r->k", self.stresses[i], self._loads(resultants))
        return {"factor": lam, "point": self.points[i].copy(), "phase": int(self.phases[i]),
                "stress": lam * stress if np.isfinite(lam) else stress}  # fmt: skip

    def limits(self) -> dict[str, float]:
        """The elastic limit of each resultant alone, positive (``N11``: the tension along
        x), and negative ones as ``-N11`` where they differ (Rankine's criterion, or a cell
        whose points do not come in symmetric pairs: they do not for von Mises's and
        Tresca's criteria, which are even)."""
        out = {}
        for i, name in enumerate(self.names):
            unit = np.zeros(len(self.names))
            unit[i] = 1.0
            out[name] = self.factor(unit)
            if self.criterion == "rankine":
                out[f"-{name}"] = self.factor(-unit)
        return out

    def envelope(self, first: str, second: str, points: int = 72) -> np.ndarray:
        """The boundary of the elastic domain in the plane of the resultants ``first`` and
        ``second`` (the others zero), ``points`` x 2: along the directions of the circle
        of the limits of each (an ellipse through them), the first yield of each."""
        for name in (first, second):
            if name not in self.names:
                raise ValueError(f"envelope: resultants among {self.names}, got {name!r}")
        limits = self.limits()
        a, b = limits[first], limits[second]
        i, j = self.names.index(first), self.names.index(second)
        out = np.zeros((int(points), 2))
        for n, theta in enumerate(np.linspace(0.0, 2.0 * np.pi, int(points), endpoint=False)):
            loads = np.zeros(len(self.names))
            loads[i], loads[j] = a * np.cos(theta), b * np.sin(theta)
            out[n] = self.factor(loads) * loads[[i, j]]
        return out


def strength_entry_names(criterion: str = "von_mises") -> tuple[str, ...]:
    """The names of the scalar entries of the elastic limits of a plate under a criterion
    (:func:`strength_entries`): the limit of each resultant alone, and of its negative
    under Rankine's criterion (``-N11``...)."""
    if criterion == "rankine":
        return tuple(name for r in RESULTANTS for name in (r, f"-{r}"))
    return RESULTANTS


def strength_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the elastic limits of a plate (the result of the property
    ``plate_strength`` of :func:`~morphogen.homogenization.apparent.homogenize`): the limit
    of each resultant alone, by its name (:func:`strength_entry_names`)."""
    return {name: float(value) for name, value in result["limits"].items()}


def _strengths(materials: dict[int, Material], phases, criterion: str, strengths) -> dict:
    """The strengths of the phases that carry the plate: those given, else the yield stress
    of their plasticity (von Mises's and Tresca's criteria); a pair (tension, compression)
    for Rankine's, one value for both."""
    out = {}
    for p in sorted({int(q) for q in phases}):
        given = None if strengths is None else strengths.get(p)
        if given is None and criterion != "rankine":
            plasticity = materials[p].plasticity
            given = None if plasticity is None else plasticity.yield_stress
        if given is None:
            raise ValueError(
                f"plate_strength: the strength of phase {p} (strengths={{{p}: ...}}"
                + (")" if criterion == "rankine" else ", or its plasticity)")
            )
        values = np.atleast_1d(np.asarray(given, dtype=float))
        if values.size == 1:
            values = np.repeat(values, 2)
        if values.size != 2 or not np.all(values > 0) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"plate_strength: positive strengths for phase {p}"
                + (" (tension, compression)" if criterion == "rankine" else "")
            )
        out[p] = values
    return out


def plate_strength(mesh: TetMesh, materials: dict[int, Material], *, strengths=None,
                   criterion: str = "von_mises", shear: bool = True,
                   problem=None) -> PlateStrength:  # fmt: skip
    """The elastic domain of a plate periodic in its plane, from the cell of its whole
    thickness (normal to ``z``, as :func:`~morphogen.homogenization.plates.plate_stiffness`):
    the stress at the corners of its elements per unit membrane force, moment and, with
    ``shear``, shear force (the bending gradient: six more solutions of its matrix), and
    the ``strengths`` of its phases (``{phase: value}``; by default the yield stress of their
    ``plasticity``) under a ``criterion`` among :data:`CRITERIA` (Rankine's: a tensile and a
    compressive strength, ``(t, c)``, or one value for both). Returns a
    :class:`PlateStrength`: the load factor of the first yield of any resultants
    (:meth:`~PlateStrength.factor`), where it yields (:meth:`~PlateStrength.critical`), the
    elastic limits of each resultant alone (:meth:`~PlateStrength.limits`) and the sections
    of the elastic domain (:meth:`~PlateStrength.envelope`). In the units of the materials
    and of the cell (forces per unit length: stress x length; moments: stress x length²).
    ``problem``: a :class:`~morphogen.homogenization.plates.PlateProblem` of the same mesh and
    materials whose solutions it takes."""
    from morphogen.homogenization.plates import _SHEAR_FORCES, PlateProblem

    if criterion not in CRITERIA:
        raise ValueError(f"criterion: one of {CRITERIA}, got {criterion!r}")
    if problem is None:
        problem = PlateProblem(mesh, materials)
    if problem.empty:
        raise ValueError("plate_strength: no material carries the plate")
    m = problem.mesh
    phases = np.asarray(m.phase)
    table = _strengths(materials, phases, criterion, strengths)
    compliance = np.linalg.inv(problem.stiffness())
    # the six unit N and M: their fluctuations and their generalized strains
    fields, strains = [problem.fluctuations() @ compliance], [compliance.T]
    names = RESULTANTS[:6]
    if shear:  # the two unit Q: fluctuations alone
        fields.append(problem.gradient_displacements() @ _SHEAR_FORCES)
        strains.append(np.zeros((2, 6)))
        names = RESULTANTS
    fields = np.ascontiguousarray(np.concatenate(fields, axis=1).T)
    strains = np.ascontiguousarray(np.concatenate(strains, axis=0))
    stresses = _corner_stresses(m.nodes, m.elements, m.order, np.ascontiguousarray(problem.mat),
                                problem.table.matrices, fields, strains,
                                problem.reference)  # fmt: skip
    n_el = m.n_elements
    return PlateStrength(
        stresses=stresses.reshape(n_el * 4, len(names), 6),
        points=m.nodes[m.elements[:, :4]].reshape(-1, 3),
        phases=np.repeat(phases, 4),
        strengths=np.repeat(np.array([table[int(p)] for p in phases]), 4, axis=0),
        criterion=criterion,
        names=tuple(names),
    )
