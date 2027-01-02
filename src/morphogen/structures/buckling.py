"""The buckling of a part under its loads: by how much they can grow before it gives way
sideways.

**Equations.** The loads of a :class:`~morphogen.structures.problem.StructuralProblem`, all of
them together multiplied by ``λ``, bring the stresses ``λ σ``, ``σ`` those of the static analysis.
In the small displacement ``φ`` the part also turns these stresses, and its straight shape is no
longer the only equilibrium when (Euler 1744; Zienkiewicz & Taylor)

    (K + λ K_g) φ = 0,    φᵀ K_g φ = ∫ σ_ij ∂_i φ_k ∂_j φ_k dV,

``K`` the stiffness of the static analysis and ``K_g`` its geometric stiffness, from the stresses
at the points of integration (curved elements too). The ``factors`` ``λ`` are those nearest to
zero: a positive one is that of the loads as they are, a negative one that of the loads reversed (a
tie that they stretch is a strut once they push). The part buckles under its loads when a positive
factor is below 1; the smallest positive one is its margin (``critical``).

A force at a point away from the faces that bear it (a mass that the part carries, under gravity; a
force ``at`` a point) keeps its direction while its arm ``r`` turns with the faces by their mean
rotation ``θ``: it moves by ``½ θ × (θ × r)`` more, a weight above its support pushing the part over
and one that hangs holding it back. The mean rotation itself has a second order, ``½ T⁻¹ (M θ × θ)``
for faces that turn as a rigid body, ``M`` and ``T`` their moments (:func:`_turnings`). Both add
``-½ λ [(θ·r)(F·θ) - θ² F·r - (M θ × θ)·T⁻¹ (r × F)]`` to the energy (``turning``; left out when it
is false).

**How.** The factors are the inverses of the ``μ`` of the largest ``|μ|`` with ``-K_g φ = μ K φ``,
computed by :func:`morphogen.homogenization.eigen.largest_ratios`, preconditioned by the solver of
the static analysis.

**Limits.** The analysis is linear: small displacements before the part buckles, an elastic
solid, a perfect shape. A real part, bent from the start, gives way somewhat before; its stresses
of bending grow by about ``1 / (1 - 1/λ)``, so that a factor of a few is asked for, not 1. All
the loads grow together, the weight too, and keep their directions (a pressure does not follow
the face that it pushes, nor does a centrifugal force grow with the radius). 10-node
tetrahedra bend as they should; 4-node ones are far too stiff, and their factors too high.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from morphogen.homogenization.eigen import largest_ratios
from morphogen.homogenization.fe import GAUSS, _geometry, _point_gradients, _strain_of
from morphogen.structures.connections import _cross

log = logging.getLogger(__name__)

#: The relative error of the factors
TOLERANCE = 1e-7


@njit(parallel=True, cache=True)
def _geometric_elements(nodes, elements, order, mat, matrices, mean, eigen, dtn, u, gp, gw, shapes):
    """The element matrices ``∫ ∂_i N_a σ_ij ∂_j N_b dV`` of the stresses ``D (ε - α ΔT)``
    under the displacements ``u`` (``mean``: the volume change of each element as its mean)."""
    n_el, nn = elements.shape
    out = np.zeros((n_el, nn, nn))
    for e in prange(n_el):
        x = np.empty((4, 3))
        gl = np.empty((4, 3))
        dev = np.empty((6, 3))
        grad = np.empty((nn, 3))
        eps = np.empty(6)
        sig = np.empty(6)
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        dm = matrices[mat[e]]
        swell, total = 0.0, 0.0
        if mean:
            for g in range(gp.shape[0]):
                w = gw[g] * _point_gradients(order, curved, gl, dev, gp[g], grad)
                _strain_of(grad, elements, e, u, eps)
                swell += w * (eps[0] + eps[1] + eps[2])
                total += w
            swell /= total
        for g in range(gp.shape[0]):
            w = vol * gw[g] * _point_gradients(order, curved, gl, dev, gp[g], grad)
            _strain_of(grad, elements, e, u, eps)
            if mean:
                change = (swell - eps[0] - eps[1] - eps[2]) / 3.0
                for r in range(3):
                    eps[r] += change
            heat = 0.0
            for b in range(nn):
                heat += shapes[g, b] * dtn[elements[e, b]]
            for r in range(6):
                value = 0.0
                for c in range(6):
                    value += dm[r, c] * (eps[c] - heat * eigen[mat[e], c])
                sig[r] = value
            for a in range(nn):  # (Voigt: 11, 22, 33, 23, 13, 12)
                g0, g1, g2 = grad[a, 0], grad[a, 1], grad[a, 2]
                t0 = w * (sig[0] * g0 + sig[5] * g1 + sig[4] * g2)
                t1 = w * (sig[5] * g0 + sig[1] * g1 + sig[3] * g2)
                t2 = w * (sig[4] * g0 + sig[3] * g1 + sig[2] * g2)
                for b in range(nn):
                    out[e, a, b] += t0 * grad[b, 0] + t1 * grad[b, 1] + t2 * grad[b, 2]
    return out


def geometric_stiffness(problem, displacement, *, thermal: bool = True) -> sp.csr_matrix:
    """The geometric stiffness (n x n, the same for each direction of the displacement) of a
    :class:`~morphogen.structures.problem.StructuralProblem` under the ``displacement`` of its
    nodes (n x 3): ``∫ ∂_i N_a σ_ij ∂_j N_b dV``; ``thermal``: with the strains of its
    temperature, if it has one."""
    from morphogen.structures.problem import shape_values

    mesh, n = problem.mesh, problem.mesh.n_nodes
    matrices = np.ascontiguousarray(problem.region_stiffnesses(), dtype=float)
    change = problem.temperature_change() if thermal else None
    eigen = np.zeros((len(matrices), 6)) if change is None else problem._expansions()
    change = np.zeros(n) if change is None else np.asarray(change, dtype=float)
    gp, gw = GAUSS[mesh.order]
    data = _geometric_elements(
        mesh.nodes,
        mesh.elements,
        mesh.order,
        np.ascontiguousarray(problem.regions, dtype=np.int64),
        matrices,
        problem.integration == "bbar",
        eigen,
        change,
        np.ascontiguousarray(displacement, dtype=float).ravel(),
        gp,
        gw,
        shape_values(mesh.order, gp),
    )
    el = np.asarray(mesh.elements, dtype=np.int32)
    rows, cols = np.repeat(el, el.shape[1], axis=1).ravel(), np.tile(el, (1, el.shape[1])).ravel()
    return sp.coo_matrix((data.ravel(), (rows, cols)), shape=(n, n)).tocsr()


def _turnings(problem, loads) -> list[tuple]:
    """The connections whose forces turn with the faces that bear them, and the matrix ``S`` of
    the energy ``½ θᵀ S θ`` that each adds to the geometric stiffness."""
    forces = []
    for c in loads:
        if c.kind in ("gravity", "centrifugal"):
            for m, link in problem.carried():
                # the force that this load puts at the mass
                pull = np.asarray(c.value, dtype=float) if c.kind == "gravity" else None
                if pull is None:
                    axis = np.asarray(c.value["axis"])
                    r = link.point - np.asarray(c.value["center"])
                    pull = c.value["speed"] ** 2 * (r - (r @ axis) * axis)
                forces.append((link, float(m.value) * pull))
        elif c.at is not None:
            forces.append((problem.connection(c), np.asarray(c.value, dtype=float)))
    out = []
    for link, f in forces:
        arm = link.point - link.centre
        s = (f @ arm) * np.eye(3) - 0.5 * (np.outer(f, arm) + np.outer(arm, f))
        # the mean rotation of faces turned by φ is φ + ½ T⁻¹ (M φ × φ), M their spread: the
        # motion of the point under it holds this much of the second order already
        inertia = np.trace(link.spread) * np.eye(3) - link.spread
        told = link.spread @ _cross(np.linalg.solve(inertia, np.cross(arm, f)))
        s -= 0.5 * (told + told.T)
        if np.abs(s).max() > 1e-12 * np.linalg.norm(f) * np.sqrt(link.area):
            out.append((link, s))
    return out


@dataclass
class Buckling:
    """The buckling of a part (:func:`buckling_factors`; see the module): the ``factors`` of its
    loads (m, the nearest to zero first; a negative one is that of the loads reversed), the
    ``shapes`` in which it gives way (m x n x 3, their largest displacement made 1), the
    ``displacement`` of the nodes under the loads themselves, whether the forces at points turn
    (``turning``) and the course of the solution (``info``)."""

    problem: object = field(repr=False)
    factors: np.ndarray
    shapes: np.ndarray = field(repr=False)
    displacement: np.ndarray = field(repr=False)
    loads: list = field(repr=False, default_factory=list)
    turning: bool = True
    info: dict = field(default_factory=dict)

    @property
    def critical(self) -> float | None:
        """The smallest factor of the loads as they are (None when all those computed are of the
        loads reversed: it is then larger than all of them)."""
        found = self.factors[self.factors > 0.0]
        return float(found.min()) if len(found) else None

    @property
    def reversed(self) -> float | None:
        """The smallest factor of the loads reversed, positive (None when none is computed)."""
        found = -self.factors[self.factors < 0.0]
        return float(found.min()) if len(found) else None

    @property
    def places(self) -> np.ndarray:
        """The point that moves the most in each shape (m x 3)."""
        most = np.linalg.norm(self.shapes, axis=2).argmax(axis=1)
        return np.asarray(self.problem.mesh.nodes)[most]

    def summary(self) -> dict:
        return {
            "factors": self.factors.tolist(),
            "critical": self.critical,
            "reversed": self.reversed,
            "places": self.places.tolist(),
            "solver": dict(self.info),
        }

    def point_data(self) -> dict:
        """The displacement under the loads (``displacement``) and the shapes, ``buckling_1``,
        ``buckling_2``..."""
        return {"displacement": self.displacement,
                **{f"buckling_{k + 1}": shape for k, shape in enumerate(self.shapes)}}  # fmt: skip

    def write_vtu(self, path) -> Path:
        """The mesh and the shapes for ParaView (:meth:`point_data`)."""
        from morphogen.io.meshes import write_vtu_tet

        return write_vtu_tet(path, self.problem.mesh, point_data=self.point_data())


def buckling_factors(problem, count: int = 4, *, loads=None, solver: str = "auto",
                     tolerance: float = TOLERANCE, turning: bool = True,
                     factor=None) -> Buckling:  # fmt: skip
    """The ``count`` buckling factors nearest to zero (:class:`Buckling`; see the module) of the
    loads of a :class:`~morphogen.structures.problem.StructuralProblem`, held by its supports.
    ``loads``: conditions in the place of its own loads (its supports, its prescribed
    displacements and the masses that it carries stay; its temperature does not act); ``solver``:
    ``direct``, ``amg`` or ``auto`` (that of ``cg`` is too poor here: ``auto`` in its place);
    ``tolerance``: the relative error of the factors;
    ``turning``: the forces at points turn with the faces that bear them; ``factor``: the
    :class:`~morphogen.homogenization.solvers.LinearSolver` of the stiffness of the part, where
    another analysis has made it."""
    from morphogen.structures.conditions import NO_LOADS

    t0 = time.perf_counter()
    solver = "auto" if solver == "cg" else solver
    mesh, n = problem.mesh, problem.mesh.n_nodes
    own = loads is None
    loads = [c for c in (problem.conditions if own else loads) if not (own and c.kind in NO_LOADS)]
    if any(c.kind in NO_LOADS for c in loads):
        raise ValueError("loads: forces, pressures, tractions, gravity or a rotation")
    count = int(count)
    if count < 1:
        raise ValueError("count: one buckling factor at least")
    if mesh.order == 1:
        log.warning("buckling on 4-node tetrahedra, too stiff in bending: the factors are too "
                    "high (take a mesh of order 2)")  # fmt: skip
    values, _ = problem.prescribed()
    held = ~np.isnan(values)
    problem._check_rigid(np.flatnonzero(held))
    free = np.flatnonzero(~held)
    f = np.zeros(problem.n_dofs)
    for c in loads:
        f += np.asarray(problem.condition_loads(c)).ravel()
    if own:
        f += problem.thermal_loads()
    k = problem.stiffness()[free]
    f = f[free] - k[:, np.flatnonzero(held)] @ values[held]
    if not np.any(f):
        raise ValueError("buckling: a load, a prescribed displacement or a temperature")
    k = k[:, free].tocsr()
    if factor is None or factor.method == "cg":
        factor = problem._solver(k, free, solver, 1e-10)
    u = np.where(held, values, 0.0)
    u[free] = factor.solve(f)[0]
    scalar = geometric_stiffness(problem, u.reshape(n, 3), thermal=own)
    turned = _turnings(problem, loads) if turning else []

    def geometric(x):  # the columns of x: displacements of the free components
        full = np.zeros((3 * n, x.shape[1]))
        full[free] = x
        out = np.asarray(scalar @ full.reshape(n, -1))
        full = full.reshape(n, 3, -1)
        for link, s in turned:
            angle = np.tensordot(link.rotation, full[link.nodes], axes=([0, 2], [0, 1]))
            out.reshape(n, 3, -1)[link.nodes] += np.tensordot(link.rotation, s @ angle,
                                                              axes=([1], [0]))  # fmt: skip
        return -out.reshape(3 * n, -1)[free]

    inverses, x, info = largest_ratios(geometric, k, count, factor.approximate,
                                       tolerance=tolerance)  # fmt: skip
    count = len(inverses)  # (fewer where the loads give no others)
    shapes = np.zeros((count, 3 * n))
    shapes[:, free] = x.T
    most = np.abs(shapes).argmax(axis=1)
    shapes *= np.sign(shapes[np.arange(count), most])[:, None]
    shapes = shapes.reshape(count, n, 3)
    shapes /= np.linalg.norm(shapes, axis=2).max(axis=1)[:, None, None]
    return Buckling(problem=problem, factors=1.0 / inverses, shapes=shapes,
                    displacement=u.reshape(n, 3), loads=loads, turning=turning,
                    info={"method": factor.method, **info,
                          "total_s": round(time.perf_counter() - t0, 4)})  # fmt: skip


__all__ = ["TOLERANCE", "Buckling", "buckling_factors", "geometric_stiffness"]
