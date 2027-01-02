"""The natural frequencies and modes of a part, with the masses that it carries.

**Equations.** The free vibrations ``u(x) cos(2π f t)`` of a part held by its supports
solve ``K φ = λ M φ``, ``λ = (2π f)²``: ``K`` the stiffness of
:class:`~morphogen.structures.problem.StructuralProblem`, ``M`` the consistent mass matrix
``∫ ρ N_a N_b dV`` of its elements (curved ones too), to which each mass ``m`` that the part
carries adds ``m Bᵀ B``, ``B`` its connection to the faces that bear it, which adds no
stiffness (:mod:`morphogen.structures.connections`). The loads of the problem do not matter;
a prescribed displacement holds the part as a support does. The lowest modes are computed
by :func:`morphogen.homogenization.eigen.lowest_modes`, preconditioned by the solver of
the static analysis.

A part that its supports leave free to move keeps rigid motions of zero frequency: they are
counted (``rigid``), and the frequencies are those above zero.

**Units.** The square of a frequency is a stiffness over a mass: with stresses in MPa,
lengths in millimetres and densities in t/mm³ (masses in tonnes) the frequencies are in
hertz; in general, in the inverse of the unit of time of ``sqrt(density / stress) length``.

**Results** (:class:`Modes`): the frequencies; the shapes, of unit mass (``φᵀ M φ = 1``);
the participation factors ``φᵀ M e`` of a unit translation ``e`` along each axis, and their
squares, the effective masses, whose sum over all the modes is the mass that moves: a mode
of large effective mass along x is the one that a base shaken along x excites.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from morphogen.homogenization.eigen import TOLERANCE, lowest_modes

#: The shift of the stiffness of a part free to move, ``K + s M``, that its preconditioner
#: inverts: ``s`` as a share of the ratio of the diagonals of ``K`` and ``M`` (the square of
#: the highest frequencies of its mesh)
SHIFT = 1e-6


@dataclass
class Modes:
    """The natural modes of a part (:func:`natural_modes`; see the module): the
    ``frequencies`` (m, cycles per unit of time, lowest first), the ``shapes`` (m x n x 3:
    the displacements of the nodes, of unit mass), the ``participation`` factors and the
    ``effective_masses`` along x, y and z (m x 3), the ``mass`` of the part and that which
    it carries (``carried_mass``), the number of ``rigid`` motions that its supports leave
    free, and the course of the solution (``info``)."""

    problem: object = field(repr=False)
    frequencies: np.ndarray
    shapes: np.ndarray = field(repr=False)
    participation: np.ndarray = field(repr=False)
    mass: float
    carried_mass: float = 0.0
    rigid: int = 0
    info: dict = field(default_factory=dict)

    @property
    def effective_masses(self) -> np.ndarray:
        return self.participation**2

    def summary(self) -> dict:
        total = self.mass + self.carried_mass
        return {
            "frequencies": self.frequencies.tolist(),
            "effective_mass_fractions": (self.effective_masses / total).tolist(),
            "mass": self.mass,
            "carried_mass": self.carried_mass,
            "rigid_motions": self.rigid,
            "solver": dict(self.info),
        }

    def point_data(self) -> dict:
        """The shapes at the nodes, ``mode_1``, ``mode_2``..., their largest displacement
        made 1."""
        return {f"mode_{k + 1}": shape / np.linalg.norm(shape, axis=1).max()
                for k, shape in enumerate(self.shapes)}  # fmt: skip

    def write_vtu(self, path) -> Path:
        """The mesh and the modes for ParaView (:meth:`point_data`)."""
        from morphogen.io.meshes import write_vtu_tet

        return write_vtu_tet(path, self.problem.mesh, point_data=self.point_data())


def natural_modes(problem, count: int = 6, *, solver: str = "auto",
                  tolerance: float = TOLERANCE, start=None, factor=None) -> Modes:  # fmt: skip
    """The ``count`` lowest natural modes (:class:`Modes`; see the module) of a
    :class:`~morphogen.structures.problem.StructuralProblem`, whose materials have a
    density: ``solver`` the preconditioner (``direct``: the factorization of the stiffness;
    ``amg``; ``auto``, and ``cg``, whose own is too poor here: by the number of unknowns),
    ``tolerance`` the relative error of
    the squares of the frequencies, ``start`` shapes to start from (m x n x 3), ``factor`` the
    :class:`~morphogen.homogenization.solvers.LinearSolver` of the stiffness of a part that
    its supports hold, where a static analysis has made it."""
    from morphogen.structures.problem import mass_matrix, rigid_modes

    t0 = time.perf_counter()
    solver = "auto" if solver == "cg" else solver
    mesh, n = problem.mesh, problem.mesh.n_nodes
    values, _ = problem.prescribed()
    free = np.flatnonzero(np.isnan(values))
    held = np.flatnonzero(~np.isnan(values))
    densities = problem.densities("natural_modes")
    if not np.any(densities > 0.0):
        raise ValueError("natural_modes: the density of the part, also under a carried mass")
    scalar = mass_matrix(mesh, densities)
    carried = problem.carried()

    def product(full):  # the mass by displacements of all the nodes (3n x k)
        out = (scalar @ full.reshape(n, -1)).reshape(3 * n, -1)
        moved = full.reshape(n, 3, -1)
        for c, link in carried:
            out += link.loads(float(c.value) * link.motion(moved), n).reshape(3 * n, -1)
        return out

    def expand(x):
        full = np.zeros((3 * n, x.shape[1]))
        full[free] = x
        return full

    # the combinations of the six rigid motions that the supports do not hold
    motions = rigid_modes(mesh.nodes)
    left = np.eye(6)
    if len(held):
        _, s, vt = np.linalg.svd(np.linalg.qr(motions[held])[1])
        left = vt[int(np.sum(s > 1e-9 * s[0])) :].T
    null = (motions @ left)[free]
    k = problem.stiffness()[free][:, free].tocsr()
    shifted = k
    if null.shape[1]:
        body = sp.kron(scalar, sp.identity(3), format="csr")[free][:, free]
        shift = SHIFT * float(np.median(k.diagonal()) / np.median(body.diagonal()))
        shifted = (k + shift * body).tocsr()
    if factor is None or factor.method == "cg" or null.shape[1]:
        factor = problem._solver(shifted, free, solver, tolerance)
    first = None if start is None else np.asarray(start).reshape(len(start), -1)[:, free].T
    squares, x, info = lowest_modes(k, lambda x: product(expand(x))[free], count,
                                    factor.approximate, null=null, start=first,
                                    tolerance=tolerance)  # fmt: skip
    shapes = expand(x)
    shapes *= np.sign(shapes[np.abs(shapes).argmax(axis=0), np.arange(shapes.shape[1])])
    factors = shapes.T @ product(np.tile(np.eye(3), (n, 1)))  # the unit translations
    return Modes(problem=problem, frequencies=np.sqrt(squares) / (2.0 * np.pi),
                 shapes=shapes.T.reshape(-1, n, 3), participation=factors,
                 mass=float(scalar.sum()), carried_mass=float(sum(c.value for c, _ in carried)),
                 rigid=null.shape[1],
                 info={"method": factor.method, **info,
                       "total_s": round(time.perf_counter() - t0, 4)})  # fmt: skip


__all__ = ["SHIFT", "Modes", "natural_modes"]
