"""What a porous sample holds, from the connections of its parts.

A macroscopic strain ``E`` (a gradient ``G``) is *free* when the solid follows it without any
stress: each of its parts moves as a rigid body (its potential is uniform), and these motions
agree where parts meet and with the condition at the boundary of the sample. Layers that void
separates leave three strains free (``E33``, ``E23`` and ``E31`` across layers normal to 3),
fibres five, grains all six. Which ones they are depends on the elements and on the nodes that
they share, not on the materials, on the fineness of the elements nor on the tolerance of a
solver, which leaves a small stiffness of its own there: that of thin walls in a gel may be
smaller.

The motion of a part is ``u = a + r x X`` at the point ``X`` and its fluctuation ``w = u - E X``.
Elements that share a face are one part. The other connections are *links*, linear equations
between the fluctuations of the parts:

* two parts that share an edge or a corner have the same one there (a hinge);
* under periodic conditions it is the same at ``X`` and ``X + L``, ``L`` a period (in one part,
  often), under antipodal ones at ``X`` and its antipode;
* under kinematic uniform conditions it is zero on the boundary.

A strain is free when these equations have a solution, which the least squares over the motions
tell: their residual is that of the round-off for a free strain, and of the size of the periods
for another one. A part that meets its translates along ``L1``, ``L2``... holds alone the strains
that work with the stresses ``Li (x) Lj``: the layers those of their plane, the fibres that of
their axis. Iterations solve them in a few steps where many links tie the parts. The loose ones of a
noisy picture, joined by thousands of hinges, would take thousands: a sparse factorization then
solves them, for it fills little there.

The result is the orthogonal projector ``H`` on the strains that are held, in the Voigt order 11
22 33 23 31 12 with engineering shears (on the gradients that are, 3 x 3, for a potential): the
identity for a sample that holds all of them, zero for grains. An apparent law is ``H L H``
(:meth:`morphogen.homogenization.core.MacroscopicLoadings.borne`), and the sample bears the
stresses ``S = H S`` only: the strain along another one has no value.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.linalg import qr
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

from morphogen._sparse import spd_lu
from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.postprocess import ROUND_OFF

log = logging.getLogger("morphogen")

#: The residual, relative to that of rigid links, at or below which a strain is free: the round-off
#: of the least squares is a thousand times smaller, and a chain of thousands of hinges holds a
#: thousand times more
_FREE = 1e-9
#: The iterations of the least squares beyond which a factorization takes over
_ITERATIONS = 1000
#: The parts and the entries of the factors (1.5 GB) beyond which it is not tried
_PARTS, _FILL = 200_000, 5e7


@dataclass(frozen=True)
class _Links:
    """Equations between the fluctuations of the parts, by their terms: ``sum weight w_part(at) =
    0`` over those of each ``row``."""

    row: np.ndarray
    part: np.ndarray
    weight: np.ndarray
    at: np.ndarray

    @classmethod
    def equal(cls, i, x, j, y) -> _Links:
        """The parts ``i`` at the points ``x`` and ``j`` at ``y`` have the same fluctuation."""
        row, one = np.arange(len(i)), np.ones(len(i))
        return cls(*(np.concatenate(c) for c in ((row, row), (i, j), (one, -one), (x, y))))

    @classmethod
    def joined(cls, links) -> _Links:
        counts = [link.row.max(initial=-1) + 1 for link in links]
        rows = [link.row + n for link, n in zip(links, np.cumsum([0, *counts]), strict=False)]
        return cls(np.concatenate(rows), *(np.concatenate([getattr(link, name) for link in links])
                                           for name in ("part", "weight", "at")))  # fmt: skip

    def only(self, rows: np.ndarray) -> _Links:
        """Some of the equations (a mask), and their parts, numbered again."""
        keep = rows[self.row]
        row, part = (np.unique(c[keep], return_inverse=True)[1] for c in (self.row, self.part))
        return _Links(row, part, self.weight[keep], self.at[keep])

    def within_parts(self) -> _Links:
        """The equations of a part with its own translates, or with the boundary."""
        low, high = np.full((2, self.row.max(initial=-1) + 1), self.part.max(initial=0))
        high[:] = 0
        np.minimum.at(low, self.row, self.part)
        np.maximum.at(high, self.row, self.part)
        return self.only(low == high)

    def apart(self) -> np.ndarray:
        """``sum weight at`` of each equation: zero where parts meet at one point, the vector
        between a point and its translate."""
        return np.column_stack([np.bincount(self.row, self.weight * x) for x in self.at.T])


def held_by_voxels(solid: np.ndarray, spacing, *, elastic: bool = True) -> np.ndarray:
    """The projector on the macroscopic strains (gradients of a potential if not ``elastic``)
    that the voxels ``solid`` (nx x ny x nz, of edges ``spacing``) of a periodic image hold: two
    voxels meet at the nodes that they share."""
    from scipy.ndimage import label

    from morphogen.homogenization.kernels import node_links

    if solid.all():
        return np.eye(6 if elastic else 3)
    # (a potential passes through an edge or a corner: no hinge)
    labels, count = label(solid, None if elastic else np.ones((3, 3, 3)))

    def links(seam: bool) -> _Links:
        found, room = 1, 0
        while found > room:
            room = found
            parts, nodes = np.empty((room, 2), dtype=np.int64), np.empty((room, 2, 3))
            found = node_links(labels, count, seam, parts, nodes)
        parts, points = parts[:found], nodes[:found] * np.asarray(spacing, dtype=float)
        return _Links.equal(parts[:, 0], points[:, 0], parts[:, 1], points[:, 1])

    across = links(True)
    held = _held(across.within_parts(), elastic)
    if np.all(np.diag(held) == 1.0):
        return held
    return _held(links(False) if elastic and count > 1 else across, elastic)


def held_by_elements(points: np.ndarray, elements: np.ndarray, *, elastic: bool = True,
                     same=None, periods=None, ties=None, fixed=None) -> np.ndarray:  # fmt: skip
    """The projector on the macroscopic strains (gradients of a potential if not ``elastic``)
    that the tetrahedra (the triangles of the plane, of generalized plane strain) ``elements`` of
    the nodes ``points`` hold, their corners first, with the condition at the boundary:

    * ``same``: a number for each node; those that share one have the same fluctuation, translates
      by vectors of the lattice ``periods`` (rows);
    * ``ties``: the nodes that have the fluctuation of a point of the boundary, where there may be
      no node: their numbers (k), the corners of the face that holds this point (k x 3 nodes; one of
      them three times for a node) and the point (k x 3);
    * ``fixed``: the nodes that have none."""
    used, local = np.unique(elements, return_inverse=True)
    local = local.reshape(np.shape(elements))
    x = np.asarray(points, dtype=float)[used]
    dim = x.shape[1]
    part, count = _welded(local[:, : dim + 1])
    node, owner = np.divmod(np.unique(local * count + part[:, None]), count)
    holds = sp.csr_matrix((np.ones(node.size), (node, owner)), shape=(used.size, count))
    first = np.diff(node, prepend=-1) > 0
    own = owner[first]  # a part that holds each node; the others share it
    node, owner = node[~first], owner[~first]
    links = [_Links.equal(own[node], x[node], owner, x[node])]
    if same is not None:
        same = np.asarray(same)[used]
        _, first, number = np.unique(same, return_index=True, return_inverse=True)
        tied = np.setdiff1d(np.arange(used.size), first)
        other = first[number[tied]]
        periods = np.asarray(periods, dtype=float)
        steps = np.rint((x[tied] - x[other]) @ np.linalg.inv(periods))
        links.append(_Links.equal(own[tied], x[tied], own[other], x[tied] - steps @ periods))
    if ties is not None:
        nodes, faces, at = ties
        nodes, faces = np.searchsorted(used, nodes), np.searchsorted(used, faces)
        around = sum(holds[corner] for corner in faces.T).tocoo()  # the part of the whole face
        whole = around.data == faces.shape[1]
        holder = np.empty(len(nodes), dtype=np.int64)
        holder[around.row[whole]] = around.col[whole]
        links.append(_Links.equal(own[nodes], x[nodes], holder, at))
    if fixed is not None:
        fixed = np.flatnonzero(np.isin(used, fixed))
        links.append(_Links(np.arange(fixed.size), own[fixed], np.ones(fixed.size), x[fixed]))
    whole = _Links.joined(links)
    if dim == 2:  # the parts go on across the plane, along which the fluctuation is the same
        every, at = np.arange(count), np.zeros((count, 3))
        flat = _Links(whole.row, whole.part, whole.weight, np.pad(whole.at, ((0, 0), (0, 1))))
        beyond = at + np.array([0.0, 0.0, np.ptp(x)])
        whole = _Links.joined([flat, _Links.equal(every, at, every, beyond)])
    held = _held(whole.within_parts(), elastic)
    return held if np.all(np.diag(held) == 1.0) else _held(whole, elastic)


def held_by_translates(vectors: np.ndarray) -> np.ndarray:
    """The projector on the macroscopic strains that one part holds, which meets its translates by
    the ``vectors`` (rows): those that work with the stresses ``Li (x) Lj``. In the plane (vectors
    of two components), on its three strains 11 22 12."""
    x = np.asarray(vectors, dtype=float)
    size = np.linalg.norm(x, axis=1)
    x = x[size > 0.0] / size[size > 0.0, None]
    _, s, vt = np.linalg.svd(x)
    span = vt[: s.size][s > _FREE]
    a, b = np.transpose(VOIGT if x.shape[1] == 3 else ((0, 0), (1, 1), (0, 1)))
    i, j = np.triu_indices(len(span))
    return _projector(span[i][:, a] * span[j][:, b] + span[i][:, b] * span[j][:, a])


def _welded(corners: np.ndarray) -> tuple[np.ndarray, int]:
    """The part of each simplex of ``corners`` (m x 4 nodes, m x 3 in the plane) and their number:
    those that share a face (an edge in the plane) move as one."""
    m, k = corners.shape
    faces = np.sort(np.concatenate([np.delete(corners, c, axis=1) for c in range(k)]), axis=1)
    order = np.lexsort(faces.T)
    same = np.all(faces[order[1:]] == faces[order[:-1]], axis=1)
    pair = order[:-1][same] % m, order[1:][same] % m
    graph = sp.coo_matrix((np.ones(pair[0].size, dtype=bool), pair), shape=(m, m))
    count, part = connected_components(graph, directed=False)
    return part.astype(np.int64), count


def _held(links: _Links, elastic: bool) -> np.ndarray:
    """The projector on the strains (gradients) that ``links`` hold."""
    n = 6 if elastic else 3
    if not links.row.size:
        return np.zeros((n, n))
    # the groups of parts that no link joins to a translate or to the boundary hold nothing
    count = links.row.max() + 1
    nodes = count + links.part.max() + 1
    graph = sp.coo_matrix((np.ones(links.row.size, dtype=bool), (links.row, count + links.part)),
                          shape=(nodes, nodes))  # fmt: skip
    group = connected_components(graph, directed=False)[1][:count]
    moved = np.any(links.apart() != 0.0, axis=1)
    if not moved.any():
        return np.zeros((n, n))
    links = links.only(np.isin(group, group[moved]))
    row, part, weight = links.row, links.part, links.weight[:, None]
    # lengths over that of the whole, about its middle, then about that of each part for its motion
    at = links.at - links.at.mean(axis=0)
    at = at / np.abs(at).max()
    apart = _Links(row, part, links.weight, at).apart()
    middle = np.column_stack([np.bincount(part, x) for x in at.T]) / np.bincount(part)[:, None]
    arm = weight * (at - middle[part])
    if elastic:
        entries, macro = [], np.zeros((len(apart), 3, 6))
        for d, (e, f) in enumerate(((1, 2), (2, 0), (0, 1))):  # (r x X)_d = r_e X_f - r_f X_e
            for c, value in ((d, links.weight), (3 + e, arm[:, f]), (3 + f, -arm[:, e])):
                entries.append((3 * row + d, 6 * part + c, value))
        for v, (a, b) in enumerate(VOIGT):
            macro[:, a, v] += 0.5 * apart[:, b]
            macro[:, b, v] += 0.5 * apart[:, a]
        macro = macro.reshape(-1, 6)
    else:
        entries, macro = [(row, part, links.weight)], apart
    rows, cols, values = (np.concatenate(c) for c in zip(*entries, strict=True))
    motions = sp.csr_matrix((values, (rows, cols)), shape=(len(macro), cols.max() + 1))
    norms = np.sqrt(np.asarray(motions.power(2).sum(axis=0)).ravel())
    motions = motions @ sp.diags(1.0 / np.where(norms > _FREE, norms, 1.0))
    rest = _left(motions, macro, sp.csr_matrix((np.ones(row.size), (row, part))))
    if rest is None:
        log.warning("what a porous sample holds: the hinges between its %d parts are too many to "
                    "tell which strains are free, and all of them count as held; the moduli along "
                    "a free one are errors of the solver", part.max() + 1)  # fmt: skip
        return np.eye(n)
    size = float(np.linalg.norm(macro, 2))
    return _projector(np.linalg.qr(rest, mode="r") / size)


def _left(motions: sp.csr_matrix, macro: np.ndarray, parts: sp.csr_matrix) -> np.ndarray | None:
    """What the least squares ``motions @ z = macro`` leave of each column of ``macro``. The
    matrix ``parts`` tells those that each equation joins. None for a network that is too large."""
    rest = np.empty_like(macro)
    for v, column in enumerate(macro.T):
        best, end = lsmr(motions, column, atol=1e-14, btol=1e-14, conlim=0.0,
                         maxiter=min(4 * motions.shape[1], _ITERATIONS))[:2]  # fmt: skip
        if end in (3, 6, 7):  # (not converged)
            break
        rest[:, v] = column - motions @ best
    else:
        return rest
    # the normal equations, whose factors have the blocks of those of the graph of the parts
    count = parts.shape[1]
    if count > _PARTS:
        return None
    graph = spd_lu(parts.T @ parts + sp.identity(count))
    if graph.L.nnz * (motions.shape[1] / count) ** 2 > _FILL:
        return None
    # (a small shift for the motions that are free, whose error the corrections take off)
    factors = spd_lu(motions.T @ motions + 1e-12 * sp.identity(motions.shape[1]))
    rest = np.array(macro)
    for _ in range(200):
        step = motions @ factors.solve(motions.T @ rest)
        rest -= step
        if np.linalg.norm(step) <= 1e-12 * np.linalg.norm(macro):
            return rest
    return None


def _projector(matrix: np.ndarray) -> np.ndarray:
    """The orthogonal projector on what a ``matrix`` does not cancel, exact zeros and ones where it
    has some to round-off."""
    _, s, vt = np.linalg.svd(matrix)
    kept = vt[: s.size][s > _FREE]
    out = kept.T @ kept
    whole = np.rint(out)
    return np.where(np.abs(out - whole) <= _FREE, whole, out)


def among(held: np.ndarray, components) -> np.ndarray:
    """The projector ``held`` among some ``components`` only, the others zero (in plane strain,
    those of the plane; the unknown strains of a mixed loading)."""
    return _projector(held[:, components])


def basis(held: np.ndarray) -> np.ndarray:
    """An orthonormal basis (columns) of what is ``held``, each vector in one block of the projector
    (of one field, whose law may be twenty orders of magnitude from that of another)."""
    return qr(held, pivoting=True)[0][:, : round(np.trace(held))]


def projected(law: np.ndarray, held: np.ndarray) -> np.ndarray:
    """A law computed by a solver with exact zeros along what nothing holds, where it leaves its
    errors: ``H L H``, or the law itself where everything is ``held``."""
    return law if np.all(np.diag(held) == 1.0) else held @ law @ held


def bears(held: np.ndarray, prescribed: np.ndarray) -> bool:
    """Whether a sample bears the ``prescribed`` stresses (fluxes): they do not work with a strain
    that nothing holds."""
    size = np.abs(prescribed) + np.abs(held) @ np.abs(prescribed)
    return bool(np.all(np.abs(prescribed - held @ prescribed) <= _FREE * size))


def definite(law: np.ndarray, held: np.ndarray) -> bool:
    """Whether a law is definite on what is ``held``, beyond round-off: if not, the errors of the
    solver are larger than its softest stiffness."""
    b = basis(held)
    w = np.linalg.eigvalsh(b.T @ (law + law.T) @ b)
    if not w.size:
        return True
    low, high = np.sort(np.abs(w[[0, -1]]))
    return bool(w[0] * w[-1] > 0.0 and low > ROUND_OFF * high)


def condensed(law: np.ndarray, load: np.ndarray, prescribed: np.ndarray,
              held: np.ndarray) -> np.ndarray | None:  # fmt: skip
    """``x`` of ``law x = load``, the macroscopic strains (gradients) under ``prescribed`` stresses
    (fluxes), with the projector ``held`` on these components: zero along what nothing holds. None
    for a stress that the sample does not bear, for it works there."""
    if np.all(np.diag(held) == 1.0):
        return np.linalg.solve(law, load)
    if not bears(held, prescribed):
        return None
    b = basis(held)
    return b @ np.linalg.solve(b.T @ law @ b, b.T @ load)


__all__ = ["among", "basis", "bears", "condensed", "definite", "held_by_elements",
           "held_by_translates", "held_by_voxels", "projected"]  # fmt: skip
