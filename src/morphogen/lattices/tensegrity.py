"""Tensegrities: struts held apart by cables in tension, alone or repeated in space, and the
cells of printed lattices drawn from them (theory.md §500 and §503).

**Modules.** A :class:`Tensegrity` is a set of pin-jointed members between nodes, each a strut
(it bears compression) or a cable (tension alone), free in space or repeated by ``periods``
along the three axes. :func:`expanded_octahedron` (six struts in three parallel pairs, 24
cables), :func:`prism` (the simplex, and its relatives with more struts) and
:func:`truncated_tetrahedron` are known in closed form; :mod:`morphogen.lattices.formfinding`
finds the shape of others.

**Self-stress.** The forces ``t`` of the members (tension positive) balance the loads ``f`` of
the nodes when ``A t = f``, ``A`` the equilibrium matrix, and its transpose gives the
elongations ``e = Aᵀ u`` of the members. The null space of ``A`` holds the states of
self-stress, that of ``Aᵀ``, the rigid motions left out, the inextensional mechanisms
(Pellegrino and Calladine 1986). :meth:`Tensegrity.prestress` is the self-stress of least norm
with every cable in tension and no strut in tension, symmetric where the module is.

**Stability.** Under a self-stress, a member of stiffness ``k = (EA + t) / L`` (its rest length
``L / (1 + t / EA)``) resists the relative displacement ``δ`` of its ends by

    D δ = k (n · δ) n + (t / L) (δ - (n · δ) n),

the tension holding its ends aside as well. The mechanisms are stiffened when the second
term is positive on them; a module is *super-stable* (stable at any level of prestress and for
any stiffness of its members: Connelly 1982) when its stress matrix ``Ω = Σ (t / L) b bᵀ`` has
no negative eigenvalue and the rank ``n - 4``, and its members lie in directions of no common
quadric.

**Lattices.** The stiffness of a repeated module under prestress, its nodes free between the
faces of its cell, is that of its periodic cell (:meth:`Tensegrity.effective_stiffness`); with
``affine``, that of nodes that follow the mean strain, an upper estimate (never below the
former when the prestress is stable). :meth:`Tensegrity.families` gives the struts and the
cables of a module as two families of :func:`~morphogen.lattices.structure.lattice_structure`:
a printed lattice, whose members bear compression and bending alike.

**Loads.** :meth:`Tensegrity.equilibrium` minimizes the energy of the members, the cables slack
below their rest lengths, under loads and prescribed displacements, however large;
:meth:`Tensegrity.press` presses a module between plates.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy import optimize

from morphogen._sparse import spd_lu
from morphogen.models.lattice import CellSpec

#: The orientations of :func:`expanded_octahedron` in its cell
ORIENTATIONS = ("regular", "rotated_1", "rotated_2")
#: The part of the largest singular value below which a self-stress or a mechanism is one
RANK_TOLERANCE = 1e-9
#: The pairs of axes of the Voigt components (23, 31, 12 the shears)
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


def _strain_rows(vectors) -> np.ndarray:
    """``E d`` of vectors ``d`` for the six unit strains (engineering shears): m x 3 x 6."""
    out = np.zeros((len(vectors), 3, 6))
    for col, (i, j) in enumerate(_VOIGT):
        if i == j:
            out[:, i, col] = vectors[:, i]
        else:
            out[:, i, col] = 0.5 * vectors[:, j]
            out[:, j, col] = 0.5 * vectors[:, i]
    return out


@dataclass(frozen=True)
class TensegrityState:
    """An equilibrium of a tensegrity (:meth:`Tensegrity.equilibrium`): its ``nodes``, the
    ``forces`` of its members (tension positive), the cables that are ``slack``, the
    ``reactions`` of the components held (n x 3), the ``energy`` of the members, the
    ``iterations`` of the solver, and whether it ``converged``."""

    nodes: np.ndarray
    forces: np.ndarray
    slack: np.ndarray
    reactions: np.ndarray
    energy: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class PressedTensegrity:
    """A module pressed between plates (:meth:`Tensegrity.press`): the ``shortening`` and the
    ``force`` of each step, and its ``states``."""

    shortening: np.ndarray
    force: np.ndarray
    states: list = field(default_factory=list)

    @property
    def stiffness(self) -> np.ndarray:
        """The slope of the force along the path."""
        return np.gradient(self.force, self.shortening)


@dataclass(frozen=True)
class Tensegrity:
    """A tensegrity (see the module): its ``nodes`` (n x 3), its ``members`` (node pairs, m x
    2), the mask of its ``cables``, the edges of its ``cell`` when it is made to be repeated,
    with the axes along which its neighbours are its mirror images (``mirrored``); the
    ``periods`` (three lengths) and the ``shifts`` (periods between the ends of each member)
    of a tensegrity repeated in space; the ``radii`` of its members if known, and its
    ``name``."""

    nodes: np.ndarray
    members: np.ndarray
    cables: np.ndarray
    cell: tuple | None = None
    mirrored: tuple = ()
    periods: tuple | None = None
    shifts: np.ndarray | None = None
    radii: np.ndarray | None = None
    name: str = "tensegrity"

    def __post_init__(self):
        put = object.__setattr__
        put(self, "nodes", np.asarray(self.nodes, dtype=float).reshape(-1, 3))
        put(self, "members", np.asarray(self.members, dtype=np.int64).reshape(-1, 2))
        cables = np.asarray(self.cables, dtype=bool).reshape(-1)
        if len(cables) != len(self.members):
            raise ValueError("tensegrity: a mask of the cables, one value per member")
        put(self, "cables", cables)
        if len(self.members) and not (
            0 <= self.members.min() and self.members.max() < len(self.nodes)
        ):
            raise ValueError("tensegrity: members between the nodes given")
        if self.periods is not None:
            put(self, "periods", tuple(float(v) for v in self.periods))
            shifts = np.zeros((len(cables), 3)) if self.shifts is None else self.shifts
            put(self, "shifts", np.asarray(shifts, dtype=float).reshape(-1, 3))
        if self.radii is not None:
            radii = np.broadcast_to(np.asarray(self.radii, dtype=float), (len(cables),)).copy()
            put(self, "radii", radii)
        if np.any(self.lengths <= 0):
            raise ValueError("tensegrity: a member of zero length")

    # -- geometry ------------------------------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_members(self) -> int:
        return len(self.members)

    @property
    def periodic(self) -> bool:
        return self.periods is not None

    def vectors_at(self, nodes) -> np.ndarray:
        """The members as vectors, from their first to their second ends, for other
        positions of the nodes."""
        d = nodes[self.members[:, 1]] - nodes[self.members[:, 0]]
        return d if self.periods is None else d + self.shifts * np.asarray(self.periods)

    @property
    def vectors(self) -> np.ndarray:
        return self.vectors_at(self.nodes)

    @property
    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.vectors, axis=1)

    @property
    def directions(self) -> np.ndarray:
        return self.vectors / self.lengths[:, None]

    def with_nodes(self, nodes) -> Tensegrity:
        """The tensegrity at other positions of its nodes."""
        return replace(self, nodes=np.asarray(nodes, dtype=float))

    def scaled(self, length: float) -> Tensegrity:
        """The tensegrity scaled so that the mean length of its struts is ``length``."""
        f = float(length) / float(self.lengths[~self.cables].mean())
        return replace(
            self,
            nodes=self.nodes * f,
            cell=None if self.cell is None else tuple(f * c for c in self.cell),
            periods=None if self.periods is None else tuple(f * p for p in self.periods),
        )

    def _values(self, value, name: str) -> np.ndarray:
        """One value per member from one value, a pair (struts, cables) or all of them."""
        v = np.asarray(value, dtype=float)
        if v.ndim == 0:
            return np.full(self.n_members, float(v))
        if v.shape == (2,) and self.n_members != 2:
            return np.where(self.cables, v[1], v[0])
        if v.shape != (self.n_members,):
            raise ValueError(f"{name}: one value, a pair (struts, cables) or one per member")
        return v.copy()

    def axial(self, young=1.0) -> np.ndarray:
        """The axial stiffness ``EA`` of each member from the ``radii`` of their round
        sections and their moduli (one value, a pair for the struts and the cables, or one
        per member)."""
        if self.radii is None:
            raise ValueError("axial: the radii of the members")
        return self._values(young, "young") * np.pi * self.radii**2

    # -- self-stress and mechanisms ------------------------------------------------------------

    def equilibrium_matrix(self, balanced: bool = True) -> np.ndarray:
        """The equilibrium matrix ``A`` (3n x m): ``A t`` the loads on the nodes that the
        forces ``t`` of the members balance. Of a tensegrity repeated in space, with six
        more rows when ``balanced``: the mean stress of the forces, in the Voigt order of
        morphoGen (none in a lattice whose boundary is free)."""
        n, m = self.directions, self.n_members
        a = np.zeros((3 * self.n_nodes, m))
        e = np.arange(m)
        for c in range(3):
            np.add.at(a, (3 * self.members[:, 0] + c, e), -n[:, c])
            np.add.at(a, (3 * self.members[:, 1] + c, e), n[:, c])
        if self.periods is None or not balanced:
            return a
        mean = np.stack([self.lengths * n[:, i] * n[:, j] for i, j in _VOIGT])
        return np.vstack([a, mean / np.prod(self.periods)])

    def self_stresses(self, balanced: bool = True, tol: float = RANK_TOLERANCE) -> np.ndarray:
        """The states of self-stress: an orthonormal basis of the forces of the members in
        equilibrium without loads (states x m; ``balanced``: and without a mean stress, for a
        tensegrity repeated in space)."""
        a = self.equilibrium_matrix(balanced)
        _, s, vt = np.linalg.svd(a)
        rank = int((s > tol * s[0]).sum())
        return vt[rank:]

    def mechanisms(self, tol: float = RANK_TOLERANCE) -> np.ndarray:
        """The inextensional mechanisms: an orthonormal basis of the displacements of the nodes
        that lengthen no member, orthogonal to the rigid motions (states x n x 3; for a
        tensegrity repeated in space, its cell held: the translations alone are rigid)."""
        a = self.equilibrium_matrix(False)
        u, s, _ = np.linalg.svd(a)
        rank = int((s > tol * s[0]).sum())
        null = u[:, rank:]
        rigid = self._rigid_motions()
        rest = null - rigid @ (rigid.T @ null)
        w, s, _ = np.linalg.svd(rest, full_matrices=False)
        return w[:, s > 1e-6].T.reshape(-1, self.n_nodes, 3)

    def _rigid_motions(self) -> np.ndarray:
        """An orthonormal basis of the rigid motions (3n x 6, or 3n x 3 when periodic)."""
        n = self.n_nodes
        motions = [np.tile(np.eye(3)[c], n) for c in range(3)]
        if self.periods is None:
            p = self.nodes - self.nodes.mean(axis=0)
            motions += [np.cross(np.eye(3)[c], p).ravel() for c in range(3)]
        q, s, _ = np.linalg.svd(np.array(motions).T, full_matrices=False)
        return q[:, s > 1e-9 * s[0]]

    def prestress(self, strut: float = 1.0) -> np.ndarray:
        """The self-stress of least norm among those with every cable in tension (none below
        a common value) and no strut in tension, scaled so that the largest compression of a
        strut is ``strut`` (see the module); raises if there is none."""
        basis = self.self_stresses()
        none = ValueError("prestress: no self-stress holds every cable in tension")
        if not len(basis) or not self.cables.any() or self.cables.all():
            raise none
        g = np.vstack([basis[:, self.cables].T, -basis[:, ~self.cables].T])
        h = np.concatenate([np.ones(int(self.cables.sum())), np.zeros(int((~self.cables).sum()))])
        # the least |y| with G y >= h: the dual of a non-negative least-squares problem
        # (Lawson and Hanson 1974)
        e = np.vstack([g.T, h[None]])
        f = np.zeros(len(e))
        f[-1] = 1.0
        u, norm = optimize.nnls(e, f)
        r = e @ u - f
        if norm <= 1e-9 or abs(r[-1]) <= 1e-14:
            raise none
        t = (-r[:-1] / r[-1]) @ basis
        top = float(-t[~self.cables].min())
        if top <= 1e-9 * float(np.abs(t).max()):
            raise none
        return float(strut) * t / top

    def stress_matrix(self, forces) -> np.ndarray:
        """The stress matrix ``Ω = Σ q b bᵀ`` (n x n) of the force densities ``q = t / L``,
        ``b`` the incidence of each member."""
        q = np.asarray(forces, dtype=float) / self.lengths
        out = np.zeros((self.n_nodes, self.n_nodes))
        i, j = self.members.T
        np.add.at(out, (i, i), q)
        np.add.at(out, (j, j), q)
        np.add.at(out, (i, j), -q)
        np.add.at(out, (j, i), -q)
        return out

    def rigidity(self, forces=None) -> dict:
        """The numbers of self-stresses and mechanisms, and, under ``forces`` (by default
        :meth:`prestress`, None in the results when there is none), whether the prestress
        stiffens every mechanism (``prestress_stable``: the least stiffness that it gives one,
        per unit of the largest force over the mean length, ``least_stiffening``) and, free
        in space, whether the module is ``super_stable`` (see the module)."""
        modes = self.mechanisms()
        out = {
            "nodes": self.n_nodes,
            "struts": int((~self.cables).sum()),
            "cables": int(self.cables.sum()),
            "self_stresses": len(self.self_stresses()),
            "mechanisms": len(modes),
        }
        if forces is None:
            try:
                forces = self.prestress()
            except ValueError:
                return {**out, "prestress_stable": None, "super_stable": None}
        forces = np.asarray(forces, dtype=float)
        scale = float(np.abs(forces).max()) / float(self.lengths.mean())
        least = None
        if len(modes):
            k = self._assembled(self._blocks(np.zeros(self.n_members), forces)).toarray()
            m = modes.reshape(len(modes), -1)
            least = float(np.linalg.eigvalsh(m @ k @ m.T).min()) / scale
        out.update(prestress_stable=least is None or least > 1e-9, least_stiffening=least)
        if self.periods is None:
            values = np.linalg.eigvalsh(self.stress_matrix(forces)) / scale
            rank = int((np.abs(values) > 1e-7).sum())
            n = self.directions
            spread = np.linalg.matrix_rank(np.stack([n[:, i] * n[:, j] for i, j in _VOIGT]), 1e-7)
            out["super_stable"] = bool(
                values.min() > -1e-7 and rank == self.n_nodes - 4 and spread == 6
            )
        return out

    # -- stiffness under prestress ---------------------------------------------------------------

    def _blocks(self, axial, forces, vectors=None) -> np.ndarray:
        """The stiffness ``D`` of each member between its ends (m x 3 x 3, see the module)."""
        d = self.vectors if vectors is None else vectors
        length = np.linalg.norm(d, axis=1)
        n = d / length[:, None]
        nn = n[:, :, None] * n[:, None, :]
        k = (axial + forces) / length if np.any(axial) else np.zeros(len(length))
        q = forces / length
        return k[:, None, None] * nn + q[:, None, None] * (np.eye(3) - nn)

    def _assembled(self, blocks) -> sp.csr_matrix:
        """The stiffness of the nodes (3n x 3n) of blocks between the ends of the members."""
        dofs = (3 * self.members[:, :, None] + np.arange(3)).reshape(-1, 6)
        ke = np.empty((self.n_members, 6, 6))
        ke[:, :3, :3] = ke[:, 3:, 3:] = blocks
        ke[:, :3, 3:] = ke[:, 3:, :3] = -blocks
        rows, cols = np.repeat(dofs, 6, axis=1).ravel(), np.tile(dofs, (1, 6)).ravel()
        n = 3 * self.n_nodes
        return sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(n, n))

    def tangent(self, axial, forces=None) -> sp.csr_matrix:
        """The tangent stiffness of the nodes (3n x 3n) for the axial stiffness ``EA`` of the
        members (one value, a pair for the struts and the cables, or one per member) under
        the ``forces`` of a self-stress (none by default)."""
        t = np.zeros(self.n_members) if forces is None else self._values(forces, "forces")
        return self._assembled(self._blocks(self._values(axial, "axial"), t))

    def effective_stiffness(self, axial, forces=None, *, affine: bool = False) -> np.ndarray:
        """The stiffness (6 x 6, Voigt order of morphoGen, engineering shears) of a tensegrity
        repeated in space, of members of axial stiffness ``EA`` (as :meth:`tangent`) under the
        ``forces`` of a self-stress without mean stress: its nodes free in the cell, or, with
        ``affine``, following the mean strain (an upper estimate)."""
        if self.periods is None:
            raise ValueError("effective_stiffness: a tensegrity repeated in space (periods)")
        t = np.zeros(self.n_members) if forces is None else self._values(forces, "forces")
        ea = self._values(axial, "axial")
        if np.any(t):
            out_of_balance = np.abs(self.equilibrium_matrix() @ t)
            n = 3 * self.n_nodes
            scale = float(np.abs(t).max())
            mean = scale * float(self.lengths.sum()) / np.prod(self.periods)
            if out_of_balance[:n].max() > 1e-6 * scale or out_of_balance[n:].max() > 1e-6 * mean:
                raise ValueError("effective_stiffness: forces in equilibrium, without mean stress")
        d = self._blocks(ea, t)
        rows = _strain_rows(self.vectors)
        volume = float(np.prod(self.periods))
        c = np.einsum("mai,mab,mbj->ij", rows, d, rows) / volume
        if affine:
            return 0.5 * (c + c.T)
        load = np.einsum("mab,mbj->maj", d, rows)
        f = np.zeros((self.n_nodes, 3, 6))
        np.add.at(f, self.members[:, 1], load)
        np.add.at(f, self.members[:, 0], -load)
        f = f.reshape(-1, 6)
        k = self._assembled(d)
        # its free motions (translations, unstiffened mechanisms) bear nothing: the least of
        # the displacements, by the eigenvectors of small cells, else by a small shift
        if k.shape[0] <= 1500:
            values, vectors = np.linalg.eigh(k.toarray())
            top = float(np.abs(values).max())
            if values.min() < -1e-8 * top:
                raise ValueError("effective_stiffness: the lattice is unstable at this prestress")
            held = values > 1e-10 * top
            w = vectors[:, held] @ ((vectors[:, held].T @ f) / values[held, None])
        else:
            shift = 1e-10 * float(k.diagonal().max())
            w = spd_lu((k + shift * sp.identity(k.shape[0])).tocsc()).solve(f)
        c -= f.T @ w / volume
        return 0.5 * (c + c.T)

    # -- loads -----------------------------------------------------------------------------------

    def rest_lengths(self, axial, forces) -> np.ndarray:
        """The lengths of the members free of stress that bear ``forces`` at the present shape,
        ``L / (1 + t / EA)``."""
        ratio = self._values(forces, "forces") / self._values(axial, "axial")
        if np.any(ratio <= -1.0):
            raise ValueError("rest_lengths: forces beyond the axial stiffness")
        return self.lengths / (1.0 + ratio)

    def _member_forces(self, nodes, axial, rest, slack: bool):
        """The vectors, forces, energies and slack cables of the members at positions of the
        nodes."""
        d = self.vectors_at(nodes)
        length = np.linalg.norm(d, axis=1)
        strain = length / rest - 1.0
        loose = self.cables & (strain < 0) if slack else np.zeros(len(length), dtype=bool)
        t = np.where(loose, 0.0, axial * strain)
        return d, t, 0.5 * t * strain * rest, loose

    def equilibrium(
        self,
        axial,
        rest=None,
        *,
        held=None,
        values=0.0,
        loads=None,
        start=None,
        slack: bool = True,
        tol: float = 1e-9,
        max_iterations: int = 400,
    ) -> TensegrityState:
        """The equilibrium of the members of axial stiffness ``axial`` (as :meth:`tangent`) and
        ``rest`` lengths (the present ones by default), by the least energy from ``start`` (the
        nodes of the module by default): the components of the mask ``held`` (n x 3) displaced
        from the nodes of the module by ``values``, the others under ``loads`` (n x 3); the
        cables slack below their rest lengths unless ``slack`` is false. Newton's method with a
        line search, its matrix shifted where it is not positive, until the unbalanced forces
        are below ``tol`` times the largest force of a member."""
        ea = self._values(axial, "axial")
        rest = self.lengths if rest is None else self._values(rest, "rest")
        if np.any(ea <= 0) or np.any(rest <= 0):
            raise ValueError("equilibrium: positive axial stiffness and rest lengths")
        shape = self.nodes.shape
        mask = np.zeros(shape, dtype=bool) if held is None else np.asarray(held, dtype=bool)
        if mask.shape != shape:
            raise ValueError("equilibrium: held, a mask of the components of the nodes (n x 3)")
        f = np.zeros(shape) if loads is None else np.asarray(loads, dtype=float).reshape(shape)
        x = self.nodes.copy() if start is None else np.array(start, dtype=float).reshape(shape)
        x[mask] = (self.nodes + np.broadcast_to(values, shape))[mask]
        free = np.flatnonzero(~mask.ravel())
        span = float(np.ptp(self.nodes, axis=0).max())
        floor = 1e-14 * float(ea.max())  # the round-off of the lengths, as a force

        def energy(points):
            return float(self._member_forces(points, ea, rest, slack)[2].sum() - (f * points).sum())

        converged, mu_last, it = False, 0.0, 0
        for _ in range(int(max_iterations)):
            it += 1
            d, t, w, loose = self._member_forces(x, ea, rest, slack)
            n = d / np.linalg.norm(d, axis=1)[:, None]
            g = -f.copy()
            np.add.at(g, self.members[:, 1], t[:, None] * n)
            np.add.at(g, self.members[:, 0], -t[:, None] * n)
            r = g.ravel()[free]
            top = max(float(np.abs(t).max()), float(np.abs(f).max()))
            if not len(free) or np.abs(r).max() <= max(tol * top, floor):
                converged = True
                break
            length = np.linalg.norm(d, axis=1)
            stiff = np.where(loose, 0.0, ea / rest * length - t)  # so that k = EA / rest
            k = self._assembled(self._blocks(stiff, t, d))[free][:, free].tocsc()
            diag = float(np.abs(k.diagonal()).max())
            diag = diag if diag > 0 else float((ea / rest).max())
            e0, mu, step = float(w.sum() - (f * x).sum()), max(1e-9 * diag, 0.1 * mu_last), None
            for _ in range(40):
                try:
                    c = np.asarray(spd_lu((k + mu * sp.identity(len(free))).tocsc()).solve(-r))
                except RuntimeError:
                    c = np.full(len(free), np.nan)
                slope = float(r @ c) if np.all(np.isfinite(c)) else np.inf
                if slope < 0:
                    c *= min(1.0, 0.2 * span / max(float(np.abs(c).max()), 1e-300))
                    slope, alpha = float(r @ c), 1.0
                    for _ in range(25):
                        move = np.zeros(x.size)
                        move[free] = alpha * c
                        if energy(x + move.reshape(shape)) <= e0 + 1e-4 * alpha * slope + 1e-14 * (
                            abs(e0) + span * top
                        ):
                            step = move.reshape(shape)
                            break
                        alpha *= 0.5
                    if step is not None:
                        break
                mu *= 10.0
            if step is None:
                break
            mu_last = mu if mu > 1e-8 * diag else 0.0
            x = x + step
        d, t, w, loose = self._member_forces(x, ea, rest, slack)
        n = d / np.linalg.norm(d, axis=1)[:, None]
        g = -f.copy()
        np.add.at(g, self.members[:, 1], t[:, None] * n)
        np.add.at(g, self.members[:, 0], -t[:, None] * n)
        return TensegrityState(
            x, t, loose, np.where(mask, g, 0.0), float(w.sum()), int(it), bool(converged)
        )

    def press(
        self,
        axial,
        rest=None,
        *,
        shortening: float = 0.1,
        axis: int = 2,
        steps: int = 20,
        slack: bool = True,
        grip: bool = False,
    ) -> PressedTensegrity:
        """The module pressed between two plates across ``axis`` (pulled when negative), up to
        ``shortening`` times its height in ``steps`` equal steps: the nodes at its two ends kept
        on the plates, free to slide unless ``grip``; the members as in :meth:`equilibrium`."""
        if self.periods is not None:
            raise ValueError("press: a module free in space")
        x = self.nodes[:, axis]
        height = float(np.ptp(x))
        near = 1e-6 * height
        low, high = x <= x.min() + near, x >= x.max() - near
        mask = np.zeros(self.nodes.shape, dtype=bool)
        mask[low | high] = bool(grip)
        mask[low | high, axis] = True
        amounts = np.linspace(0.0, float(shortening) * height, int(steps) + 1)
        states, force, start = [], [], None
        for amount in amounts:
            values = np.zeros(self.nodes.shape)
            values[high, axis] = -amount
            if start is not None:  # the others follow the plates in proportion
                gap = amount - amounts[len(states) - 1]
                start = start.copy()
                start[:, axis] -= gap * (x - x.min()) / height
            state = self.equilibrium(
                axial, rest, held=mask, values=values, start=start, slack=slack
            )
            if not state.converged:
                break
            states.append(state)
            force.append(-float(state.reactions[high, axis].sum()))
            start = state.nodes
        return PressedTensegrity(amounts[: len(states)], np.asarray(force), states)

    # -- lattices --------------------------------------------------------------------------------

    def families(self, box=None, *, offset=(0.0, 0.0, 0.0), links: str = "struts") -> tuple:
        """The struts and the cables of the module as two families of a lattice structure
        (:class:`~morphogen.models.lattice.CellSpec`, labels ``<name>_struts`` and
        ``<name>_cables``), in fractions of its ``cell``; of a larger ``box`` (its three edges,
        in the unit of the module) where the module keeps its size, its outer nodes joined to
        the faces of the box by ``links`` along the axes, added to the ``struts`` or to the
        ``cables``. ``offset`` moves the module in its cell, in fractions of it."""
        if self.cell is None:
            raise ValueError("families: a module with its cell")
        if links not in ("struts", "cables"):
            raise ValueError("links: struts or cables")
        cell = np.asarray(self.cell, dtype=float)
        edges = cell if box is None else np.asarray(box, dtype=float)
        if edges.shape != (3,) or np.any(edges < cell * (1.0 - 1e-9)):
            raise ValueError("families: the three edges of a box that holds the module")
        place = 0.5 + np.asarray(offset, dtype=float)
        frac = self.nodes / edges + place
        out = []
        for name, chosen in (("struts", ~self.cables), ("cables", self.cables)):
            rows = [np.concatenate([frac[i], frac[j]]) for i, j in self.members[chosen]]
            if name == links:
                for axis in range(3):
                    gap = 0.5 * (edges[axis] - cell[axis]) / edges[axis]
                    if gap <= 1e-9:
                        continue
                    for side in (-1.0, 1.0):
                        for k in np.flatnonzero(
                            np.abs(self.nodes[:, axis] - 0.5 * side * cell[axis])
                            <= 1e-9 * cell[axis]
                        ):
                            end = frac[k].copy()
                            end[axis] += side * gap
                            rows.append(np.concatenate([frac[k], end]))
            struts = tuple(tuple(float(round(v, 14)) for v in row) for row in rows)
            out.append(
                CellSpec("custom", struts, mirrored=self.mirrored, label=f"{self.name}_{name}")
            )
        return tuple(out)

    @classmethod
    def from_structure(cls, structure, cables=(1,), *, periodic: bool = True) -> Tensegrity:
        """The pin-jointed tensegrity of a lattice structure, its families ``cables`` (their
        ranks or labels) the cables: its periodic cell (``periodic``), or the finite structure
        as it is."""
        from morphogen.lattices.analysis import periodic_cell

        columns = structure._family_columns(cables)
        radii = structure.radii
        if not periodic:
            return cls(
                structure.nodes,
                structure.struts,
                np.isin(structure.family, columns),
                radii=radii,
                name="lattice",
            )
        cell = periodic_cell(structure)
        return cls(
            cell.nodes,
            cell.struts,
            np.isin(structure.family[cell.source], columns),
            periods=tuple(cell.periods),
            shifts=cell.shifts,
            radii=radii[cell.source],
            name="lattice",
        )


# -- modules ------------------------------------------------------------------------------------


def _pairs(nodes, length: float) -> list:
    """The pairs of nodes at a distance."""
    d = np.linalg.norm(nodes[:, None] - nodes[None], axis=2)
    return np.argwhere(np.triu(np.abs(d - length) < 1e-9 * max(length, 1.0), 1)).tolist()


def expanded_octahedron(orientation: str = "regular") -> Tensegrity:
    """The expanded octahedron (also called the icosahedral tensegrity), the struts of length 1:
    three pairs of parallel struts, half a strut apart, and 24 cables of ``√(3/8)``. In the
    cells of a lattice (Al Sabouni-Zawadzka et al. 2027) it stands

    ``regular``
        on its cube, the struts along its axes: a cell of edge 1, each face meeting that of
        the next cell in two nodes;
    ``rotated_1``
        turned by ``atan(1/2)`` about the axis y: a cell of ``√5/2``, 1 and ``2/√5``, met by
        one node across x, two across y and three across z, where the next cell is its mirror
        image;
    ``rotated_2``
        a diagonal of the cube upright: a cell of ``√(7/6)``, ``√(7/8)`` and ``√3/2``, met by
        a triangle of cables across z, the next cells its mirror images along the three axes.
    """
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation: one of {', '.join(ORIENTATIONS)}")
    nodes = []
    for s, t in itertools.product((1.0, -1.0), repeat=2):
        nodes += [(0.5 * s, 0.0, 0.25 * t), (0.25 * t, 0.5 * s, 0.0), (0.0, 0.25 * t, 0.5 * s)]
    nodes = np.array(nodes)
    struts = [p for p in _pairs(nodes, 1.0)
              if np.count_nonzero(np.abs(nodes[p[0]] - nodes[p[1]]) > 1e-9) == 1]  # fmt: skip
    cables = _pairs(nodes, math.sqrt(0.375))
    cell, mirrored = (1.0, 1.0, 1.0), ()
    if orientation == "rotated_1":
        c, s = 2.0 / math.sqrt(5.0), 1.0 / math.sqrt(5.0)
        nodes = nodes @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]).T
        cell, mirrored = (0.5 * math.sqrt(5.0), 1.0, c), (2,)
    elif orientation == "rotated_2":
        up = np.ones(3) / math.sqrt(3.0)
        u = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
        v = np.cross(up, u)
        c, s = math.sqrt(3.0 / 7.0), 2.0 / math.sqrt(7.0)
        nodes = nodes @ np.stack([c * u + s * v, -s * u + c * v, up]).T
        cell = (math.sqrt(7.0 / 6.0), math.sqrt(7.0 / 8.0), 0.5 * math.sqrt(3.0))
        mirrored = (0, 1, 2)
    return Tensegrity(
        np.where(np.abs(nodes) < 1e-15, 0.0, nodes),
        struts + cables,
        np.r_[np.zeros(len(struts), dtype=bool), np.ones(len(cables), dtype=bool)],
        cell=cell,
        mirrored=mirrored,
        name=orientation,
    )


def prism(struts: int = 3, height: float = 1.0, radius: float = 0.5) -> Tensegrity:
    """The tensegrity prism of ``struts`` struts (three: the simplex) of a ``height`` and a
    ``radius`` of its two polygons: the upper one turned from the lower one by ``π/2 - π/n``,
    the only angle at which it holds a self-stress whatever its proportions; ``2n`` cables
    along the polygons and ``n`` between them."""
    n = int(struts)
    if n < 3 or not height > 0 or not radius > 0:
        raise ValueError("prism: at least three struts, a height and a radius > 0")
    turn = 0.5 * math.pi - math.pi / n
    angles = 2.0 * math.pi * np.arange(n) / n
    low = np.stack([np.cos(angles), np.sin(angles), np.zeros(n)], axis=1)
    high = np.stack([np.cos(angles + turn), np.sin(angles + turn), np.zeros(n)], axis=1)
    nodes = np.vstack([low, high]) * radius
    nodes[:, 2] = np.r_[np.full(n, -0.5 * height), np.full(n, 0.5 * height)]
    k = np.arange(n)
    after = (k + 1) % n
    members = np.vstack([
        np.stack([k, n + after], axis=1),  # the struts: across π/2 + π/n
        np.stack([k, after], axis=1), np.stack([n + k, n + after], axis=1),
        np.stack([k, n + k], axis=1),
    ])  # fmt: skip
    return Tensegrity(nodes, members, np.r_[np.zeros(n, bool), np.ones(3 * n, bool)], name="prism")


def truncated_tetrahedron(ratio: float = 1.0) -> Tensegrity:
    """The truncated tetrahedron, the struts of length 1: six struts, four triangles of cables
    and six cables between them, whose force density is ``ratio`` times that of the triangles.

    Its nodes ``R p`` are the images of one, ``p``, by the twelve rotations ``R`` of a
    tetrahedron: its equilibrium ``[3 I - J + ratio diag(0, 2, 2) + q diag(2, 0, 2)] p = 0`` (``J``
    a matrix of ones) gives the force density ``q`` of the struts, the root nearest to zero (the
    super-stable one), and ``p``."""
    if not ratio > 0:
        raise ValueError("truncated_tetrahedron: a ratio > 0")

    def matrix(q):
        base = 3.0 * np.eye(3) - np.ones((3, 3))
        return base + ratio * np.diag([0.0, 2.0, 2.0]) + q * np.diag([2.0, 0.0, 2.0])

    # det = 0, a polynomial of degree 2 in q
    q = np.array([-2.0, -1.0, 0.0])
    roots = np.roots(np.polyfit(q, [np.linalg.det(matrix(v)) for v in q], 2))
    density = float(np.max(roots.real[roots.real < 0]))
    p = np.linalg.eigh(matrix(density))[1][:, 0]
    turn = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # a third, about 111
    halves = [np.eye(3), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]),
              np.diag([-1.0, -1.0, 1.0])]  # fmt: skip
    group = [h @ np.linalg.matrix_power(turn, k) for h in halves for k in range(3)]
    nodes = np.array([g @ p for g in group])

    def rank(g):
        return int(np.argmin([np.abs(g - h).max() for h in group]))

    def orbit(s):
        pairs = {tuple(sorted((i, rank(g @ s)))) for i, g in enumerate(group)}
        return sorted(pairs)

    struts, triangles, between = orbit(halves[2]), orbit(turn), orbit(halves[1])
    nodes = nodes / np.linalg.norm(nodes[struts[0][0]] - nodes[struts[0][1]])
    members = struts + triangles + between
    return Tensegrity(
        nodes, members, np.arange(len(members)) >= len(struts), name="truncated_tetrahedron"
    )


#: The modules known by a name, for the configuration files
MODULES = {
    "expanded_octahedron": expanded_octahedron,
    "prism": prism,
    "truncated_tetrahedron": truncated_tetrahedron,
}

__all__ = [
    "MODULES",
    "ORIENTATIONS",
    "PressedTensegrity",
    "Tensegrity",
    "TensegrityState",
    "expanded_octahedron",
    "prism",
    "truncated_tetrahedron",
]
