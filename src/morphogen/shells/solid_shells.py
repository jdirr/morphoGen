"""Solid shells: elements of eight nodes for thin walls in large strains, one through the
thickness, with the displacements of their nodes as their only unknowns.

A wall a few hundredths of its length thick bends with almost no strain of its mid-surface.
Hexahedra of linear displacements lock there (their shears and their thickness strains
cannot follow a bending), and the tetrahedra of ten nodes need several layers of small
elements. The element of this module is the usual remedy in the family of Hauptmann &
Schweizerhof (1998) and Klinkel, Gruttmann & Wagner (2006):

* **Assumed strains.** The covariant Green-Lagrange strains ``E_ij = ½ (g_i . g_j - G_i .
  G_j)`` of the trilinear interpolation (``g_i = ∂x/∂ξ_i``) are kept in the plane of the
  wall; its transverse shears are interpolated from the middles of its sides (Dvorkin &
  Bathe 1984) and its thickness strain from its corners (Betsch & Stein 1995), which keeps
  thin and curved walls from locking.
* **Enhanced strains.** Sixteen parameters inside each element, condensed out of its
  matrix (Simo & Rifai 1990; Simo & Armero 1992): at each of its four places over the wall,
  parts of the thickness strain and of the two transverse shears linear through the
  thickness (the Poisson effect of a bending at any Poisson's ratio, 0.5 excepted), and the
  four of the membrane strains.
* **Any law.** The stresses are those of a three-dimensional hyperelastic law of morphoGen
  at eight points: no stress is set to zero, and the two faces of the wall may be pressed.

Every strain is a quadratic form of the positions of the nodes, ``e_c = ½ x . H_c x - e_c0``,
of constant matrices ``H_c``: the strains, their derivatives and the geometric stiffness all
come from the same table. Joints where walls meet are the same elements, as thick as wide.
Next to a fold, whose edges are slanted across the wall, the elements must be a few times longer
than the wall is thick: shorter ones are too soft (docs/theory.md, §517, gives by how much).

**Newton's method for thin walls.** Near a solution whose strains are small and whose
rotations are large, Newton's method on the displacements takes tiny steps: the stresses it
puts in the geometric stiffness are those of a configuration that stretches the wall.
:meth:`SolidShells.advance` gives the stresses predicted by the linearized strains of the
step, and :meth:`SolidShells.evaluate` takes them in the next geometric stiffness
(Magisano, Leonetti & Garcea 2017): the iterations of a mixed element at no cost.

**Viscous walls.** With ``damping`` ``c`` and the strains ``E_n`` of an earlier state, the
energy gains ``½ c (E - E_n) : C_0 : (E - E_n)``, ``C_0`` the elasticity at rest: the walls of
Kelvin and Voigt over one step of an implicit scheme, objective, which bounds the snaps of a
buckling structure (:mod:`morphogen.lattices.crushing`).

The theory is in docs/theory.md, §517.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

#: The corners of the wall in its two coordinates, in the order of the nodes of a face
_CORNERS = np.array([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
#: The coordinates of the eight nodes: a face of the wall, then the one that it faces
_NODES = np.vstack([np.c_[_CORNERS, -np.ones(4)], np.c_[_CORNERS, np.ones(4)]])
_G = 1.0 / math.sqrt(3.0)
#: The eight points: the four places over the wall at each of the two depths
POINTS = np.array([(x * _G, y * _G, z * _G) for z in (-1.0, 1.0) for x, y in _CORNERS])
#: The pairs of axes of the components of the strains (morphoGen's Voigt order)
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))
#: The enhanced parameters of an element
INTERNAL = 16
#: The elements evaluated together (their arrays stay in the caches)
_CHUNK = 512


def _gradients(xi: float, eta: float, zeta: float) -> np.ndarray:
    """The derivatives of the eight trilinear functions along the three coordinates."""
    a = 1.0 + _NODES * np.array([xi, eta, zeta])
    return np.stack([_NODES[:, 0] * a[:, 1] * a[:, 2], _NODES[:, 1] * a[:, 0] * a[:, 2],
                     _NODES[:, 2] * a[:, 0] * a[:, 1]]) / 8.0  # fmt: skip


def _strain_forms() -> np.ndarray:
    """The matrices ``H`` (points x components x 8 x 8) of the covariant strains, the
    assumed ones among them: ``2 (E + E_0) = x . H x`` summed over the three axes."""
    out = np.zeros((8, 6, 8, 8))

    def both(a, b):
        return np.outer(a, b) + np.outer(b, a)

    for p, (x, y, z) in enumerate(POINTS):
        d = _gradients(x, y, z)
        out[p, 0], out[p, 1] = np.outer(d[0], d[0]), np.outer(d[1], d[1])
        out[p, 5] = both(d[0], d[1])
        for cx, cy in _CORNERS:  # the thickness strain from the corners of the mid-surface
            e = _gradients(cx, cy, 0.0)[2]
            out[p, 2] += 0.25 * (1.0 + cx * x) * (1.0 + cy * y) * np.outer(e, e)
        for s in (-1.0, 1.0):  # the transverse shears from the middles of the sides
            e = _gradients(s, 0.0, 0.0)
            out[p, 3] += 0.5 * (1.0 + s * x) * both(e[1], e[2])
            e = _gradients(0.0, s, 0.0)
            out[p, 4] += 0.5 * (1.0 + s * y) * both(e[0], e[2])
    return out


_FORMS = _strain_forms()


def _enhanced_modes() -> tuple[np.ndarray, np.ndarray]:
    """The covariant modes of the enhanced strains: those linear through the thickness
    (points x 6 x 12), and those of the membrane (points x 6 x 4)."""
    through, membrane = np.zeros((8, 6, 12)), np.zeros((8, 6, 4))
    for p, (x, y, z) in enumerate(POINTS):
        for k, component in enumerate((2, 3, 4)):
            through[p, component, 3 * (p % 4) + k] = z
        membrane[p, 0, 0], membrane[p, 1, 1] = x, y
        membrane[p, 5, 2], membrane[p, 5, 3] = x, y
    return through, membrane


def _to_cartesian(inverse: np.ndarray) -> np.ndarray:
    """The matrices (... x 6 x 6) that turn covariant strains (engineering shears) into
    Cartesian ones, from the contravariant bases (``inverse[..., i, :]`` is ``G^i``)."""
    out = np.empty((*inverse.shape[:-2], 6, 6))
    for r, (a, b) in enumerate(_PAIRS):
        for c, (i, j) in enumerate(_PAIRS):
            value = inverse[..., i, a] * inverse[..., j, b]
            if i != j:
                value = 0.5 * (value + inverse[..., j, a] * inverse[..., i, b])
            out[..., r, c] = value if r < 3 else 2.0 * value
    return out


def admissible(strains: np.ndarray) -> bool:
    """Whether the Green-Lagrange strains (... x 6) are those of deformations: ``I + 2 E``
    positive definite everywhere."""
    e = np.asarray(strains).reshape(-1, 6)
    a, b, c = 1.0 + 2.0 * e[:, 0], 1.0 + 2.0 * e[:, 1], 1.0 + 2.0 * e[:, 2]
    yz, zx, xy = e[:, 3], e[:, 4], e[:, 5]
    minor = a * b - xy * xy
    det = a * (b * c - yz * yz) - xy * (xy * c - yz * zx) + zx * (xy * yz - b * zx)
    return bool(a.min() > 0.0 and minor.min() > 0.0 and det.min() > 1e-3)


@dataclass
class ShellState:
    """What :meth:`SolidShells.evaluate` gives: the strain ``energy``; the ``viscous`` energy
    of the step; the ``forces`` of the nodes and the ``residual`` of the displacements, the
    enhanced parameters condensed (both ``3 n``); the ``stiffness``, condensed as well
    (sparse, symmetric); the strains (elements x 8 x 6)."""

    energy: float
    viscous: float
    forces: np.ndarray
    residual: np.ndarray
    stiffness: sp.csr_matrix
    strains: np.ndarray


class SolidShells:
    """The solid shells (see the module) of the ``nodes`` (n x 3, at rest) and ``elements``
    (m x 8: four nodes round a face of the wall, then the four that face them on the other,
    as :attr:`morphogen.mesh.folded.WallMesh.shells`) of one hyperelastic ``material``
    (:class:`~morphogen.homogenization.materials.Material` with a ``hyperelasticity``)."""

    def __init__(self, nodes, elements, material) -> None:
        from morphogen.homogenization.laws import analytic_model

        if getattr(material, "hyperelasticity", None) is None:
            raise ValueError(
                "SolidShells: a hyperelastic material, Material(young=..., poisson=..., "
                "hyperelasticity={'model': 'neo_hookean'})"
            )
        if material.viscoelasticity is not None or material.hyperelasticity.mullins is not None:
            raise ValueError("SolidShells: an elastic material (no viscoelasticity, no Mullins)")
        self.material = material
        self.law = analytic_model(material, finite=True)
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = np.asarray(elements, dtype=np.int64)
        m, n = len(self.elements), len(self.nodes)
        x = self.nodes[self.elements]
        gradients = np.array([_gradients(*p) for p in POINTS])
        jacobian = np.einsum("pia,mak->mpki", gradients, x)  # its columns: G_i
        self.weights = np.linalg.det(jacobian)
        if not self.weights.min() > 0.0:
            raise ValueError("SolidShells: an element turned inside out (or flat) at rest")
        self._turn = _to_cartesian(np.linalg.inv(jacobian))
        self._rest = 0.5 * np.einsum("pcab,mak,mbk->mpc", _FORMS, x, x, optimize=True)
        through, membrane = _enhanced_modes()
        centre = np.einsum("ia,mak->mki", _gradients(0.0, 0.0, 0.0), x)
        ratio = np.linalg.det(centre)[:, None] / self.weights
        first = np.einsum("mpij,pjk->mpik", self._turn, through)
        second = np.einsum("mij,pjk->mpik", _to_cartesian(np.linalg.inv(centre)), membrane)
        self._modes = np.concatenate([first, second * ratio[:, :, None, None]], axis=3)
        self.dofs = (3 * self.elements[:, :, None] + np.arange(3)).reshape(m, 24)
        rows, columns = np.repeat(self.dofs, 24, axis=1).ravel(), np.tile(self.dofs, (1, 24))
        key = rows * (3 * n) + columns.ravel()
        unique, self._entry = np.unique(key, return_inverse=True)
        self._indices = (unique % (3 * n)).astype(np.int32)
        self._indptr = np.searchsorted(unique, np.arange(3 * n + 1, dtype=np.int64) * (3 * n))
        self._chunks = np.array_split(np.arange(m), max(1, math.ceil(m / _CHUNK)))
        self._last: list[tuple] = []
        rest = np.zeros((1, 6))
        self.elasticity = self._law(rest)[1][0]

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def volumes(self) -> np.ndarray:
        """The volumes of the elements at rest."""
        return self.weights.sum(axis=1)

    def rest(self) -> tuple[np.ndarray, np.ndarray]:
        """The positions of the nodes and the enhanced parameters at rest."""
        return self.nodes.copy(), np.zeros((self.n_elements, INTERNAL))

    def _law(self, strains):
        """The second Piola-Kirchhoff stresses and their tangents."""
        none = np.zeros((len(strains), self.law.n_state))
        stress, tangent, _ = self.law.step(strains, strains, none, 1.0)
        return stress, tangent

    def strains(self, positions, internal) -> np.ndarray:
        """The Green-Lagrange strains (elements x 8 x 6, engineering shears)."""
        x = np.asarray(positions, dtype=float)[self.elements]
        e = 0.5 * np.einsum("pcab,mak,mbk->mpc", _FORMS, x, x, optimize=True) - self._rest
        return np.einsum("mpij,mpj->mpi", self._turn, e) + np.einsum(
            "mpik,mk->mpi", self._modes, internal
        )

    def energy(self, positions, internal) -> float:
        """The strain energy (infinite where the strains are not those of a deformation)."""
        e = self.strains(positions, internal)
        if not (np.all(np.isfinite(e)) and admissible(e)):
            return math.inf
        return float(self.law.energy(e.reshape(-1, 6)) @ self.weights.ravel())

    def evaluate(self, positions, internal, *, predicted=None, damping: float = 0.0,
                 since=None) -> ShellState | None:  # fmt: skip
        """The energy, the forces and the stiffness at the ``positions`` of the nodes and the
        ``internal`` parameters (:class:`ShellState`), or None where a strain is not that of a
        deformation. ``predicted``: the stresses of the geometric stiffness, those of the
        last :meth:`advance`; ``damping`` and ``since``: the viscous part (see the module)
        from the strains of an earlier state (those at rest by default)."""
        strains = self.strains(positions, internal)
        if not (np.all(np.isfinite(strains)) and admissible(strains)):
            return None
        x = np.asarray(positions, dtype=float)[self.elements]
        size = self.nodes.size
        m = self.n_elements
        forces, residual = np.zeros((m, 24)), np.zeros((m, 24))
        stiffness = np.empty((m, 24, 24))
        energy = viscous = 0.0
        self._last = []
        for c in self._chunks:
            e, w, turn, modes = strains[c], self.weights[c], self._turn[c], self._modes[c]
            k = len(c)
            energy += float(self.law.energy(e.reshape(-1, 6)) @ w.ravel())
            stress, tangent = self._law(e.reshape(-1, 6))
            stress, tangent = stress.reshape(k, 8, 6), tangent.reshape(k, 8, 6, 6)
            if damping > 0.0:
                step = e if since is None else e - since[c]
                more = damping * step @ self.elasticity
                viscous += 0.5 * float(np.einsum("mpi,mpi,mp->", more, step, w))
                stress, tangent = stress + more, tangent + damping * self.elasticity
            b = np.einsum("pcab,mbk->mpcak", _FORMS, x[c], optimize=True).reshape(k, 8, 6, 24)
            b = turn @ b
            weighted = w[:, :, None, None] * tangent
            db, da = weighted @ b, weighted @ modes
            s = w[:, :, None] * stress
            f = np.einsum("mpik,mpi->mk", b, s)
            inner = np.einsum("mpik,mpi->mk", modes, s)
            kuu = np.einsum("mpik,mpil->mkl", b, db, optimize=True)
            kaa = np.einsum("mpik,mpil->mkl", modes, da, optimize=True)
            kau = np.einsum("mpik,mpil->mkl", modes, db, optimize=True)
            pressed = stress if predicted is None else predicted[c]
            covariant = np.einsum("mpij,mpi,mp->mpj", turn, pressed, w).reshape(k, 48)
            geometric = (covariant @ _FORMS.reshape(48, 64)).reshape(k, 8, 8)
            for axis in range(3):
                kuu[:, axis::3, axis::3] += geometric
            condensed = np.linalg.solve(kaa, np.concatenate([kau, inner[:, :, None]], axis=2))
            kuu -= np.einsum("mak,mal->mkl", kau, condensed[:, :, :24])
            forces[c] = f
            residual[c] = f - np.einsum("mak,ma->mk", kau, condensed[:, :, 24])
            stiffness[c] = kuu
            self._last.append((b, tangent, stress, condensed))
        flat = self.dofs.ravel()
        matrix = sp.csr_matrix(
            (np.bincount(self._entry, stiffness.ravel(), minlength=len(self._indices)),
             self._indices, self._indptr), shape=(size, size))  # fmt: skip
        return ShellState(
            energy, viscous, np.bincount(flat, forces.ravel(), minlength=size),
            np.bincount(flat, residual.ravel(), minlength=size), matrix, strains,
        )  # fmt: skip

    def _steps(self, displacements):
        """The linearized change of the enhanced parameters and of the strains of each chunk
        under ``displacements`` of the nodes, from the last :meth:`evaluate`."""
        u = np.asarray(displacements, dtype=float).ravel()[self.dofs]
        for c, (b, tangent, stress, condensed) in zip(self._chunks, self._last, strict=True):
            inner = -np.einsum("mak,mk->ma", condensed[:, :, :24], u[c])
            yield c, u[c], b, tangent, stress, condensed, inner

    def advance(self, displacements) -> tuple[np.ndarray, np.ndarray]:
        """The change of the enhanced parameters that goes with the ``displacements`` of the
        nodes from the last :meth:`evaluate`, and the stresses predicted there."""
        internal = np.empty((self.n_elements, INTERNAL))
        predicted = np.empty((self.n_elements, 8, 6))
        for c, u, b, tangent, stress, condensed, inner in self._steps(displacements):
            internal[c] = inner - condensed[:, :, 24]
            change = np.einsum("mpik,mk->mpi", b, u)
            change += np.einsum("mpik,mk->mpi", self._modes[c], internal[c])
            predicted[c] = stress + np.einsum("mpij,mpj->mpi", tangent, change)
        return internal, predicted

    def elastic_norm(self, displacements) -> float:
        """``∫ δE : C_0 : δE`` for the linearized strains of the ``displacements`` of the nodes
        about the last :meth:`evaluate`: the norm that the damping gives them."""
        total = 0.0
        for c, u, b, _, _, _, inner in self._steps(displacements):
            change = np.einsum("mpik,mk->mpi", b, u)
            change += np.einsum("mpik,mk->mpi", self._modes[c], inner)
            total += float(np.einsum("mpi,ij,mpj,mp->", change, self.elasticity, change,
                                     self.weights[c], optimize=True))  # fmt: skip
        return total


def newton(shells: SolidShells, positions, internal, free, loads=None, *,
           tolerance: float = 1e-8, iterations: int = 40):  # fmt: skip
    """The equilibrium of solid shells under dead ``loads`` of the nodes (n x 3), from the
    ``positions`` given (those of the prescribed nodes at their places): ``free`` is the
    mask (n x 3) of the displacements that may change. Newton's method with the predicted
    stresses of :meth:`SolidShells.advance`, until the forces left are a ``tolerance`` of the
    largest (or the round-off of the strains). Returns the positions, the enhanced parameters
    and the last :class:`ShellState`; a ``RuntimeError`` without convergence."""
    from morphogen._sparse import SymmetricFactors

    x = np.asarray(positions, dtype=float).copy()
    q = np.asarray(internal, dtype=float).copy()
    keep = np.flatnonzero(np.asarray(free, dtype=bool).ravel())
    dead = np.zeros(x.size) if loads is None else np.asarray(loads, dtype=float).ravel()
    predicted = None
    size = float(np.ptp(shells.nodes, axis=0).max())
    for k in range(int(iterations)):
        state = shells.evaluate(x, q, predicted=predicted)
        if state is None:
            raise RuntimeError("newton: an element turned inside out: smaller steps of the load")
        left = (state.residual - dead)[keep]
        scale = max(float(np.abs(state.forces).max()), float(np.abs(dead).max()), 1e-300)
        floor = 1e-13 * size * float(state.stiffness.diagonal().max())
        if k and float(np.abs(left).max()) <= max(tolerance * scale, floor):
            return x, q, state
        du = np.zeros(x.size)
        du[keep] = -SymmetricFactors(state.stiffness[keep][:, keep]).solve(left)
        dq, predicted = shells.advance(du)
        x, q = x + du.reshape(-1, 3), q + dq
    raise RuntimeError(f"newton: no equilibrium in {iterations} iterations: smaller steps")
