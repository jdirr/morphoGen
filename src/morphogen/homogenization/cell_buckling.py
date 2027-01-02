"""The linear buckling of periodic solid cells in three dimensions under any macroscopic
stress, for the Bloch modes of any wave vector.

A cell of a porous architecture under the macroscopic stress ``λ S`` carries the periodic
stress ``λ σ``, that of its elastic solution. A mode ``φ`` whose phase turns by ``k . a`` from a
cell to the next along a period ``a`` is neutral at the load factor ``λ`` of

    (K(k) + λ K_G(k)) φ = 0,      K_G = ∫ ∇φ . σ ∇φ dV,

the elastic and geometric stiffness of the cell reduced by the Bloch conditions
(:mod:`morphogen.homogenization.bloch`). ``k = 0`` gives the modes repeated in every cell,
the corners of the Brillouin zone those repeated over two cells, the long waves those of the
structure as a whole; the least factor over the zone is that of the infinite architecture.
:func:`~morphogen.homogenization.plate_buckling.plate_buckling` does the same for plates, and
:func:`~morphogen.homogenization.bifurcation.post_bifurcation` names the patterns of cells
that have symmetries.

Linear buckling supposes small strains before it: :attr:`CellBuckling.strain` is the
macroscopic strain at the first mode. Thin walls meshed by
:func:`~morphogen.mesh.sheets.sheet_mesh` keep the cells small (theory notes, §482).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from morphogen.homogenization.bifurcation import initial_stress_matrix
from morphogen.homogenization.bloch import _path, voxel_tet_mesh
from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.fe import FEElasticProblem
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plate_buckling import _factors
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh

__all__ = ["CellBuckling", "cell_buckling", "zone_corners"]

_NAMES = tuple("".join(str(a + 1) for a in pair) for pair in VOIGT)


@dataclass
class CellBuckling:
    """The load factors (``factors``: wave vectors x modes, increasing; NaN where fewer modes
    buckle) of a periodic cell under its macroscopic ``stress`` times them, at the
    ``wavevectors``; ``strains``, the macroscopic strains under ``stress`` (Voigt order,
    engineering shears); ``distance`` and ``labels``: along a path, the position of each wave
    vector and the names of the corners."""

    wavevectors: np.ndarray
    factors: np.ndarray
    stress: np.ndarray
    strains: np.ndarray
    distance: np.ndarray
    labels: list

    @property
    def factor(self) -> float:
        """The least load factor."""
        return float(np.nanmin(self.factors)) if np.isfinite(self.factors).any() else np.inf

    @property
    def wave(self) -> np.ndarray:
        """The wave vector of the first mode."""
        low = np.where(np.isfinite(self.factors[:, 0]), self.factors[:, 0], np.inf)
        return self.wavevectors[int(np.argmin(low))].copy()

    @property
    def strain(self) -> np.ndarray:
        """The macroscopic strains at the first mode."""
        return self.factor * self.strains


def zone_corners(lattice) -> np.ndarray:
    """The wave vectors of the modes repeated in every cell or over two along some periods:
    halves of the reciprocal vectors of the ``lattice`` (the edges of a box, or a matrix whose
    columns are the periods), eight in space, Γ first."""
    lattice = np.asarray(lattice, dtype=float)
    lattice = np.diag(lattice) if lattice.ndim == 1 else lattice
    half = np.pi * np.linalg.inv(lattice).T
    return np.array([half @ np.array(c, float) for c in product((0, 1), repeat=len(lattice))])


def _stress(stress) -> np.ndarray:
    if isinstance(stress, dict):
        if not stress or set(stress) - set(_NAMES):
            raise ValueError(f"stress: components among {_NAMES}, got {sorted(stress)}")
        return np.array([float(stress.get(name, 0.0)) for name in _NAMES])
    out = np.asarray(stress, dtype=float).reshape(-1)
    if out.shape != (6,) or not np.isfinite(out).all() or not out.any():
        raise ValueError("stress: six components (Voigt order), not all zero, or a mapping")
    return out


def _unit_states(problem):
    """The displacements of a cell under the six unit macroscopic strains, and its
    stiffness."""
    u = [np.ravel(problem._field(e, 0.0)[0]) for e in np.eye(6)]
    u = np.stack(u, axis=1)
    stiffness = u.T @ (problem._stiffness() @ u) / float(np.prod(problem.mesh.size))
    return u, 0.5 * (stiffness + stiffness.T)


def cell_buckling(sample, materials: dict[int, Material], stress, waves=None, *, modes: int = 2,
                  points: int = 6, order: int = 2, phases=None) -> CellBuckling:  # fmt: skip
    """The linear buckling of a cell periodic along its three axes under ``λ`` times the
    macroscopic ``stress`` (``{"33": -1.0}``, or six components in Voigt order; negative in
    compression): its lowest ``modes`` load factors ``λ`` at each wave vector.

    ``sample``: the mesh of the cell (a :class:`~morphogen.mesh.tetra.TetMesh` of its box, or
    of whole periodic cells such as those of :func:`~morphogen.mesh.sheets.sheet_mesh`) or a
    voxel image (six tetrahedra per voxel, keeping ``phases``), its elements of ``order`` 1 or
    2; void phases are left out. ``waves``: the wave vectors (rows), or a path by the names of
    its corners (``("G", "X", "M", "G", "R")``, ``points`` per segment); by default those of
    :func:`zone_corners`. Walls that buckle on their own give flat bands, which the corners
    bound within a percent or so; a softer way of the structure as a whole needs waves of its
    own."""
    mesh = voxel_tet_mesh(sample, phases) if isinstance(sample, VoxelImage) else sample
    if not isinstance(mesh, TetMesh):
        raise TypeError("cell_buckling: a periodic cell (a TetMesh or a VoxelImage)")
    if int(order) not in (1, 2):
        raise ValueError("order: 1 or 2")
    if int(modes) < 1:
        raise ValueError("cell_buckling: one mode at least")
    stress = _stress(stress)
    problem = FEElasticProblem(
        mesh.quadratic() if int(order) == 2 else mesh.linear(), materials, bc="periodic"
    )
    if problem.empty:
        raise ValueError("cell_buckling: no material in the cell")
    cell = problem.mesh
    u, stiffness = _unit_states(problem)
    strains = np.linalg.lstsq(stiffness, stress, rcond=1e-9)[0]  # a slab carries its plane
    if np.abs(stiffness @ strains - stress).max() > 1e-6 * np.abs(stress).max():
        raise ValueError("cell_buckling: this cell does not carry this stress")
    geometric = initial_stress_matrix(problem, u @ strains)
    if waves is None:
        waves = zone_corners(cell.size)
    if not all(isinstance(wave, str) for wave in waves):  # rows, and no path by its corners
        waves = np.atleast_2d(np.asarray(waves, dtype=float))
        if waves.ndim != 2 or waves.shape[1] != 3 or not np.isfinite(waves).all():
            raise ValueError("waves: rows of three components, or the names of corners")
    ks, distance, labels = _path(cell, waves, points)
    factors = _factors(problem._stiffness().tocsr(), geometric, cell, ks, int(modes), (0, 1, 2))
    return CellBuckling(ks, factors, stress, strains, distance, labels)
