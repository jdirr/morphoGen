"""The analysis of a part shared between the processes of a cluster: its mesh is cut into
subdomains, each factorized on its own, and the forces between them are solved for::

    result = analyze(mesh, material, conditions, solver="feti")            # on the threads here
    result = analyze(mesh, material, conditions, solver=Domains(count=32))

    def main(comm):                                         # mpirun -n 32 python part.py
        ...
        return analyze(mesh, material, conditions, solver=Domains(comm=comm))

    result = run_on_ranks(main)

The memory and the time of a factorization grow faster than the size of a mesh in space, and
the multigrid solver works in the memory of one machine: here each process holds its own
subdomains only. The rank 0 meshes the part, builds its loads, shares it out and gathers its
displacements; the other ranks wait for their subdomains (:func:`run_on_ranks`).

**The subdomains** (:func:`partition`). The mesh is first cut into cells, the grains of a part
analysed grain by grain (:mod:`morphogen.structures.resolved`) or clusters of elements, whose
graph — the weight of a cell its number of elements, that of an edge the number of faces
between two cells — is cut by recursive bisection along the axes of inertia and the moves of
Fiduccia and Mattheyses (1982). A grain is then whole in one subdomain (Bovet, Chiaruttini &
Vattré 2026): the jumps of stiffness are at the interfaces, where the scaling of the
preconditioner deals with them. A grain of more than half a subdomain is cut all the same. The
elements of a subdomain hold together by faces: its rigid motions are the six that its
conditions leave free.

**The solver** is the FETI method (Farhat & Roux 1991; Farhat, Mandel & Roux 1994). The
subdomains, torn apart, are held together by forces ``λ`` between each pair of them,

    K_s u_s = f_s + B_sᵀ λ,        Σ_s B_s u_s = 0,

and ``u_s = K_s⁺ (f_s + B_sᵀ λ) + R_s α_s``, with ``R_s`` the rigid motions of a floating
subdomain, balanced by ``λ``. With ``F = Σ_s B_s K_s⁺ B_sᵀ`` and ``G = [B_s R_s]``, the forces solve
``Pᵀ F P λ = -Pᵀ d`` on the kernel of ``Gᵀ`` (``P = I - G (Gᵀ G)⁻¹ Gᵀ``), by conjugate gradients
whose preconditioner is ``Σ_s B̃_s S_s B̃_sᵀ``, with ``S_s`` the stiffness of the interface of the
subdomain (its Schur complement) and ``B̃_s`` shared in proportion to the stiffnesses of the
subdomains on both sides (Rixen & Farhat 1999). The projection solves a small problem on all
the subdomains at once, so that the number of iterations grows little with them.

**Several directions at once.** Each term of the preconditioner is a direction of its own.
Where the subdomains differ (long interfaces, stiff and soft grains, nearly incompressible
ones), minimizing over all of them saves many iterations (Gosselet, Rixen, Roux & Spillane 2015;
Spillane 2016), at the price of more right-hand sides. The local test of Spillane chooses:
with ``x`` the change of the residual ``r`` in an iteration and ``H_s = B̃_s S_s B̃_sᵀ``, the
subdomain ``s`` gets its own direction in the next one when ``xᵀ H_s x < τ rᵀ H_s r``, and the
others share one (Bovet, Parret-Fréaud, Spillane & Gosselet 2017). Beyond ``Domains.groups``
subdomains, neighbours share their direction (Bovet, Parret-Fréaud & Gosselet 2021). All the
directions are kept and made conjugate again.

The iterations stop on the residual of the whole problem, ``|K u - f| / |f|``, as the other
solvers do: the forces that the displacements, once made continuous, leave at the
interfaces — ``Σ_s S_s B̃_sᵀ r``, which the preconditioner has already computed. It is then
computed anew from the displacements, and what is left is solved for in turn: a first residual
far above the loads (a stiff and a soft side) would otherwise leave its round-off.
"""

from __future__ import annotations

import heapq
import logging
import math
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit
from scipy.sparse.csgraph import connected_components

from morphogen._sparse import spd_lu
from morphogen.settings import without_blas_threads

__all__ = ["Domains", "partition", "run_on_ranks"]

log = logging.getLogger(__name__)

#: Unknowns of a subdomain, about, when their number is not given
UNKNOWNS = 10_000
#: The ways to choose the directions of an iteration
DIRECTIONS = ("adaptive", "single", "all")
#: The clusters of elements of a subdomain (of a part that is not cut into grains)
CLUSTERS = 24
#: The share of the weight of a half that a bisection may leave out of balance
_BALANCE = 0.02
#: The motions of a subdomain that its held components leave free, relative
_KERNEL = 1e-9
#: The directions of an iteration that depend on the others, relative
_DEPENDENT = 1e-11
#: The passes of the iterations: each ends at the tolerance, once the residual has fallen by
#: ``_FALL`` from its largest value, or no longer halves in ``_STALL`` iterations far below it
_PASSES, _FALL, _STALL = 6, 1e-10, 8


@dataclass(frozen=True)
class Domains:
    """The solver of :class:`~morphogen.structures.problem.StructuralProblem` by subdomains
    (see the module): their ``count`` (by default one per :data:`UNKNOWNS` unknowns, one per
    rank and one per thread at least), the ``comm`` of the ranks that share them (an MPI
    communicator, :func:`run_on_ranks`; None: this process alone), the ``threads`` of each
    rank (by default those of the process alone, one with a ``comm``), the ``directions`` of
    an iteration (:data:`DIRECTIONS`) and the ``threshold`` ``τ`` of the test that adds them, the
    ``groups`` of subdomains that have a direction of their own at most, and the largest
    number of ``iterations``."""

    count: int | None = None
    comm: object = field(default=None, compare=False)
    threads: int | None = None
    directions: str = "adaptive"
    threshold: float = 0.1
    groups: int = 64
    iterations: int = 1000

    def __post_init__(self) -> None:
        for name in ("count", "threads", "groups", "iterations"):
            value = getattr(self, name)
            if value is None and name in ("count", "threads"):
                continue
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"Domains.{name}: a positive integer, got {value!r}")
            object.__setattr__(self, name, int(value))
        if self.directions not in DIRECTIONS:
            raise ValueError(f"Domains.directions: one of {DIRECTIONS}, got {self.directions!r}")
        if not self.threshold > 0.0:
            raise ValueError("Domains.threshold: a positive number")


# -- the subdomains ------------------------------------------------------------------------


def _face_pairs(elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of tetrahedra that share a face."""
    corners = np.sort(elements[:, :4], axis=1)
    n = len(corners)
    faces = np.concatenate([corners[:, [1, 2, 3]], corners[:, [0, 2, 3]],
                            corners[:, [0, 1, 3]], corners[:, [0, 1, 2]]])  # fmt: skip
    order = np.lexsort(faces.T)
    ordered = faces[order]
    same = np.flatnonzero((ordered[1:] == ordered[:-1]).all(axis=1))
    owner = order % n
    return owner[same], owner[same + 1]


def _pieces(labels: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The parts of each label that hold together by faces, numbered from 0."""
    inside = labels[a] == labels[b]
    n = len(labels)
    graph = sp.coo_matrix((np.ones(int(inside.sum()), dtype=np.int8), (a[inside], b[inside])),
                          shape=(n, n))  # fmt: skip
    return connected_components(graph, directed=False)[1].astype(np.int64)


def _clusters(ids: np.ndarray, centres: np.ndarray, most: int) -> list[np.ndarray]:
    """Elements cut across their largest extent until they are ``most`` at most."""
    out, todo = [], [ids]
    while todo:
        own = todo.pop()
        parts = math.ceil(len(own) / most)
        if parts <= 1:
            out.append(own)
            continue
        x = centres[own]
        axis = int(np.argmax(np.ptp(x, axis=0)))
        cut = round(len(own) * (parts // 2) / parts)
        order = np.argpartition(x[:, axis], cut)
        todo += [own[order[cut:]], own[order[:cut]]]
    return out


def _graph(labels: np.ndarray, a, b, n: int) -> sp.csr_matrix:
    """The faces between the parts of the elements."""
    la, lb = labels[a], labels[b]
    across = la != lb
    la, lb = la[across], lb[across]
    ones = np.ones(2 * len(la), dtype=np.int64)
    graph = sp.coo_matrix((ones, (np.r_[la, lb], np.r_[lb, la])), shape=(n, n)).tocsr()
    graph.sum_duplicates()
    return graph


def _refine(graph, weights, side, target: float, slack: float) -> int:
    """The moves of Fiduccia and Mattheyses between the two sides (``side``, changed) of a
    graph: in each pass every vertex moves once at most, the best first, and the best of the
    cuts met is kept. Returns the cut."""
    ptr, idx, val = graph.indptr, graph.indices, graph.data
    rows = np.repeat(np.arange(len(weights)), np.diff(ptr))
    first = float(weights[side == 0].sum())
    crossing = side[rows] != side[idx]
    cut = int(val[crossing].sum()) // 2
    for _ in range(10):
        signs = np.where(side[rows] != side[idx], val, -val)
        gain = np.bincount(rows, weights=signs, minlength=len(weights)).astype(np.int64)
        border = np.unique(rows[side[rows] != side[idx]])
        heap = [(-int(gain[v]), int(v)) for v in border]
        heapq.heapify(heap)
        locked = np.zeros(len(weights), dtype=bool)
        moves, state = [], (max(abs(first - target) - slack, 0.0), cut)
        best, kept, now, load = state, 0, cut, first
        while heap and len(moves) - kept < 100:
            g, v = heapq.heappop(heap)
            if locked[v] or -g != gain[v]:
                continue
            new = load + (weights[v] if side[v] else -weights[v])
            if abs(new - target) > slack and abs(new - target) >= abs(load - target):
                continue
            locked[v] = True
            side[v] = 1 - side[v]
            load, now = new, now - int(gain[v])
            moves.append(v)
            for k in range(ptr[v], ptr[v + 1]):
                u = int(idx[k])
                if not locked[u]:
                    gain[u] += 2 * int(val[k]) * (1 if side[u] != side[v] else -1)
                    heapq.heappush(heap, (-int(gain[u]), u))
            state = (max(abs(load - target) - slack, 0.0), now)
            if state < best:
                best, kept, first = state, len(moves), load
        for v in moves[kept:]:
            side[v] = 1 - side[v]
        if kept == 0:
            break
        cut = best[1]
    return cut


def _bisect(graph, weights, centres, count: int) -> np.ndarray:
    """The part of each vertex of a graph cut into ``count`` parts of equal weights."""
    parts = np.zeros(len(weights), dtype=np.int64)
    todo = [(np.arange(len(weights)), 0, count)]
    while todo:
        own, start, n = todo.pop()
        if n == 1 or len(own) == 0:
            parts[own] = start
            continue
        left = n // 2
        w, sub = weights[own], graph[own][:, own]
        target = float(w.sum()) * left / n
        x = centres[own] - np.average(centres[own], axis=0, weights=w)
        _, axes = np.linalg.eigh((x * w[:, None]).T @ x)
        slack = max(_BALANCE * min(target, w.sum() - target), 0.5 * float(w.min()))
        found = None
        for axis in axes.T:
            order = np.argsort(x @ axis, kind="stable")
            before = np.cumsum(w[order]) - 0.5 * w[order]
            side = np.ones(len(own), dtype=np.int64)
            side[order[before < target]] = 0
            cut = _refine(sub, w, side, target, slack)
            state = (max(abs(float(w[side == 0].sum()) - target) - slack, 0.0), cut)
            if found is None or state < found[0]:
                found = (state, side)
        side = found[1]
        todo += [(own[side == 1], start + left, n - left), (own[side == 0], start, left)]
    return parts


def partition(mesh, count: int, regions=None, *, whole: bool = False) -> np.ndarray:
    """The subdomain of each element of a tetrahedral mesh cut into ``count`` of them (see the
    module), numbered from 0. ``regions``: the region of each element (the solids, the
    grains), whose boundaries the clusters do not cross; ``whole``: each region is kept in
    one subdomain, unless it outweighs half of one. The parts of a subdomain that do not
    hold together by faces are subdomains of their own: there may be more than ``count``."""
    elements = np.asarray(mesh.elements)
    n = len(elements)
    count = int(count)
    if not 1 <= count <= n:
        raise ValueError(f"partition: from 1 to {n} subdomains, got {count}")
    regions = np.zeros(n, dtype=np.int64) if regions is None else np.asarray(regions)
    a, b = _face_pairs(elements)
    if count == 1:
        return _pieces(np.zeros(n, dtype=np.int64), a, b)
    centres = mesh.nodes[elements[:, :4]].mean(axis=1)
    cells = _pieces(regions, a, b)
    limit = max(1, math.ceil(n / count / CLUSTERS))
    order = np.argsort(cells, kind="stable")
    owned = np.split(order, np.cumsum(np.bincount(cells))[:-1])
    fresh, k = np.empty(n, dtype=np.int64), 0
    for own in owned:
        cut = not whole or len(own) > 0.5 * n / count
        for part in _clusters(own, centres, limit if cut else len(own)):
            fresh[part] = k
            k += 1
    cells = _pieces(fresh, a, b)
    size = np.bincount(cells).astype(float)
    middle = np.stack([np.bincount(cells, weights=centres[:, c]) for c in range(3)], axis=1)
    middle /= size[:, None]
    graph = _graph(cells, a, b, len(size))
    parts = _bisect(graph, size, middle, count)
    # the fragments of a part join the neighbour that they share the most faces with
    rows = np.repeat(np.arange(len(size)), np.diff(graph.indptr))
    for _ in range(3):
        pieces = _pieces(parts, rows, graph.indices)
        weight = np.bincount(pieces, weights=size)
        owner = np.empty(len(weight), dtype=np.int64)
        owner[pieces] = parts
        largest = np.zeros(count)
        np.maximum.at(largest, owner, weight)
        loose = np.flatnonzero(weight < largest[owner])
        if loose.size == 0:
            break
        for p in loose:
            own = np.flatnonzero(pieces == p)
            links = graph[own]
            around = parts[links.indices]
            faces = np.bincount(around, weights=links.data, minlength=count)
            faces[owner[p]] = 0
            if faces.any():
                parts[own] = int(np.argmax(faces))
    found = _pieces(parts[cells], a, b)
    # numbered in the order of the bisections, in which neighbours are close
    part_of = np.empty(int(found.max()) + 1, dtype=np.int64)
    part_of[found] = parts[cells]
    rank = np.empty(len(part_of), dtype=np.int64)
    rank[np.lexsort((np.arange(len(part_of)), part_of))] = np.arange(len(part_of))
    return rank[found]


@njit(cache=True, nogil=True)
def _separator(ptr, idx, ids, where, token, side, mate, seen, stack, chosen):
    """The fewest nodes that hold the two sides (0, 1) of the nodes ``ids`` apart (``where`` is
    ``token`` on them): the cover of the edges across by a largest matching, grown along
    alternating paths (Kőnig's theorem). Marked in ``chosen``; returns their number."""
    for v in ids:
        mate[v] = -1
        chosen[v] = False
    for v in ids:  # a first matching
        if side[v] == 0:
            for k in range(ptr[v], ptr[v + 1]):
                u = idx[k]
                if where[u] == token and side[u] == 1 and mate[u] < 0:
                    mate[u], mate[v] = v, u
                    break
    larger = True
    while larger:  # the paths that enlarge it; the last time, all that the free nodes reach
        larger = False
        for v in ids:
            seen[v] = -1
        for start in ids:
            if side[start] == 1 or mate[start] >= 0 or seen[start] >= 0:
                continue
            seen[start] = start
            n, end = 1, -1
            stack[0] = start
            while n > 0 and end < 0:
                n -= 1
                v = stack[n]
                for k in range(ptr[v], ptr[v + 1]):
                    u = idx[k]
                    if where[u] != token or side[u] == 0 or seen[u] >= 0:
                        continue
                    seen[u] = v
                    if mate[u] < 0:
                        end = u
                        break
                    seen[mate[u]] = u
                    stack[n] = mate[u]
                    n += 1
            larger |= end >= 0
            while end >= 0:
                v = seen[end]
                after = mate[v]
                mate[end], mate[v] = v, end
                end = after
    count = 0
    for v in ids:
        if side[v] == 1:
            chosen[v] = seen[v] >= 0
        else:
            chosen[v] = seen[v] < 0 and mate[v] >= 0
        count += chosen[v]
    return count


@njit(cache=True, nogil=True)
def _dissection(ptr, idx, points):
    """The nested dissection of the nodes of a mesh (George 1973), an order in which their
    matrix keeps few entries and large dense blocks as it is factorized: the nodes are cut in
    halves across an axis of inertia, the fewest nodes that hold the halves apart come last,
    and so on in each half. On a subdomain of quadratic tetrahedra SuperLU takes half the
    time of its minimum degree ordering."""
    n = len(points)
    order = np.arange(n)
    where, side = np.zeros(n, np.int64), np.zeros(n, np.int64)
    mate, seen, stack = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64)
    chosen, best = np.zeros(n, np.bool_), np.empty(n, np.int64)
    todo = [(0, n)]
    token = 0
    while len(todo) > 0:
        lo, hi = todo.pop()
        m = hi - lo
        if m <= 40:
            continue
        token += 1
        ids = order[lo:hi].copy()
        x = np.empty((m, 3))
        for i in range(m):
            where[ids[i]] = token
            x[i] = points[ids[i]]
        for c in range(3):
            x[:, c] -= x[:, c].mean()
        inertia = np.zeros((3, 3))
        for i in range(m):
            for a in range(3):
                for b in range(3):
                    inertia[a, b] += x[i, a] * x[i, b]
        axes = np.linalg.eigh(inertia)[1]
        fewest = m + 1
        for a in range(3):
            along = x[:, 0] * axes[0, a] + x[:, 1] * axes[1, a] + x[:, 2] * axes[2, a]
            rank = np.argsort(along, kind="mergesort")
            for i in range(m):
                side[ids[rank[i]]] = 0 if i < m // 2 else 1
            count = _separator(ptr, idx, ids, where, token, side, mate, seen, stack, chosen)
            if count < fewest:
                fewest = count
                for i in range(m):
                    best[i] = 2 if chosen[ids[i]] else side[ids[i]]
        at = lo
        for part in range(3):
            first = at
            for i in range(m):
                if best[i] == part:
                    order[at] = ids[i]
                    at += 1
            if part < 2 and at - first < m:
                todo.append((first, at))
    return order


# -- the ranks -----------------------------------------------------------------------------


class _Alone:
    """The exchanges of one process that holds all the subdomains."""

    rank, size = 0, 1

    def sum(self, x: np.ndarray) -> np.ndarray:
        return x

    def gather_all(self, x) -> list:
        return [x]

    def swap(self, sent: dict, shapes: dict) -> dict:
        return sent


class _Ranks:
    """The exchanges of the ranks of an MPI communicator, ``owner`` the rank of each
    subdomain."""

    def __init__(self, comm, owner):
        self.comm, self.owner = comm, owner
        self.rank, self.size = comm.Get_rank(), comm.Get_size()

    def sum(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        self.comm.Allreduce(np.ascontiguousarray(x), out)
        return out

    def gather_all(self, x) -> list:
        return self.comm.allgather(x)

    def swap(self, sent: dict, shapes: dict) -> dict:
        """The arrays sent from a subdomain to another, ``(from, to)``, and those received,
        whose ``shapes`` are known: one message between two ranks."""
        got = {k: v for k, v in sent.items() if self.owner[k[1]] == self.rank}
        outgoing: dict[int, list] = {}
        for key in sorted(sent):
            if self.owner[key[1]] != self.rank:
                outgoing.setdefault(self.owner[key[1]], []).append(sent[key].ravel())
        incoming: dict[int, list] = {}
        for key in sorted(shapes):
            if self.owner[key[0]] != self.rank:
                incoming.setdefault(self.owner[key[0]], []).append(key)
        buffers = {r: np.empty(sum(math.prod(shapes[k]) for k in keys))
                   for r, keys in incoming.items()}  # fmt: skip
        requests = [self.comm.Irecv(buffers[r], source=r) for r in buffers]
        packed = {r: np.concatenate(parts) for r, parts in outgoing.items()}
        requests += [self.comm.Isend(x, dest=r) for r, x in packed.items()]
        for request in requests:
            request.Wait()
        for r, keys in incoming.items():
            at = 0
            for key in keys:
                size = math.prod(shapes[key])
                got[key] = buffers[r][at : at + size].reshape(shapes[key])
                at += size
        return got


# -- a subdomain ---------------------------------------------------------------------------


def _factors(matrix):
    """The factors of a symmetric positive definite matrix in its own order."""
    return spla.splu(sp.csc_matrix(matrix), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                     options={"SymmetricMode": True})  # fmt: skip


@dataclass
class _Piece:
    """What a rank receives of a subdomain: its mesh, its loads and conditions (at all its
    components), and the components that it shares with each neighbour, in the same order on
    both sides."""

    number: int
    nodes: np.ndarray
    elements: np.ndarray
    order: int
    regions: np.ndarray
    stiffnesses: np.ndarray
    integration: str
    loads: np.ndarray
    held: np.ndarray
    values: np.ndarray
    shared: dict[int, np.ndarray]

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)


class _Subdomain:
    """A subdomain factorized: its generalized inverse, the stiffness of its interface."""

    def __init__(self, piece: _Piece):
        from morphogen.homogenization.fe import assemble

        self.piece = piece
        self.number = piece.number
        self.lu = self.inside = self.thread = None
        self.neighbours = sorted(piece.shared)
        self.k = assemble(piece, 3, piece.regions, piece.stiffnesses, piece.integration)
        lengths = [len(piece.shared[t]) for t in self.neighbours]
        ends = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        #: the places of the forces shared with each neighbour, among those of the subdomain
        self.slots = {t: slice(int(ends[k]), int(ends[k + 1]))
                      for k, t in enumerate(self.neighbours)}  # fmt: skip
        self.n_forces = int(ends[-1])
        dofs = (np.concatenate([piece.shared[t] for t in self.neighbours])
                if self.neighbours else np.empty(0, dtype=np.int64))  # fmt: skip
        self.sign = np.ones(self.n_forces)
        for t in self.neighbours:
            if t < self.number:
                self.sign[self.slots[t]] = -1.0
        self.border, self.place = np.unique(dofs, return_inverse=True)
        self.free = np.flatnonzero(~piece.held)
        inner = np.ones(len(piece.held), dtype=bool)
        inner[piece.held] = False
        inner[self.border] = False
        self.inner = np.flatnonzero(inner)
        #: ``B_sᵀ``: from the forces to the components of the interface
        self.spread = sp.csr_matrix((self.sign, (self.place, np.arange(self.n_forces))),
                                    shape=(len(self.border), self.n_forces))  # fmt: skip
        self.kernel = self._motions()

    def _motions(self) -> np.ndarray:
        """The rigid motions that the conditions leave free (all the components x r)."""
        from morphogen.structures.problem import rigid_modes

        modes = np.linalg.qr(rigid_modes(self.piece.nodes))[0]
        if self.piece.held.any():
            _, s, vt = np.linalg.svd(modes[self.piece.held], full_matrices=True)
            s = np.concatenate([s, np.zeros(6 - len(s))])
            modes = modes @ vt[s <= _KERNEL * max(s[0], 1e-300)].T
            modes[self.piece.held] = 0.0
        return modes

    def factorize(self) -> None:
        """The factors of the stiffness — without as many components as there are rigid
        motions, those that hold them best: its inverse, zero there, is a generalized one — and
        of that of the inside of the subdomain."""
        keep = self.free
        if self.kernel.shape[1]:
            pivots = sla.qr(self.kernel[self.free].T, mode="r", pivoting=True)[1]
            keep = np.delete(self.free, pivots[: self.kernel.shape[1]])
        # by nodes, in the order of their dissection
        graph = self.k[::3][:, ::3]
        order = _dissection(graph.indptr, graph.indices, self.piece.nodes)
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        keep = keep[np.argsort(3 * rank[keep // 3] + keep % 3)]
        self.inner = self.inner[np.argsort(3 * rank[self.inner // 3] + self.inner % 3)]
        self.keep = keep
        self.thread = threading.get_ident()
        self.lu = _factors(self.k[keep][:, keep]) if len(keep) else None
        by_border = self.k[self.border]
        self.kbb = by_border[:, self.border].tocsr()
        self.kbi = by_border[:, self.inner].tocsr()
        self.inside = _factors(self.k[self.inner][:, self.inner]) if len(self.inner) else None

    def release(self) -> None:
        """The factors dropped, by the thread that made them (:func:`_release`)."""
        self.lu = self.inside = None

    def share(self, total: np.ndarray) -> None:
        """The share of the subdomain in the stiffness of the components of its interface,
        ``total`` that of all the subdomains around, and that of the others in each force."""
        own = self.k.diagonal()[self.border]
        self.part = own / total
        self.multiplicity = 1.0 + np.bincount(self.place, minlength=len(self.border))
        self.scaled = np.empty(self.n_forces)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        """``K_s⁺ x`` (all the components x columns; nil at the held ones)."""
        out = np.zeros_like(x)
        if self.lu is not None and x.shape[1]:
            out[self.keep] = self.lu.solve(np.asfortranarray(x[self.keep]))
        return out

    def flexibility(self, forces: np.ndarray) -> np.ndarray:
        """The displacements of the interface under forces (forces x columns)."""
        x = np.zeros((len(self.piece.held), forces.shape[1]))
        x[self.border] = self.spread @ forces
        return self.inverse(x)[self.border]

    def residual(self, u: np.ndarray) -> np.ndarray:
        """``f_s - K_s u``, with the share of the subdomain in the loads of its interface."""
        f = self.piece.loads.copy()
        f[self.border] *= self.part
        f -= self.k @ u
        f[self.piece.held] = 0.0
        return f

    def extend(self, v: np.ndarray) -> np.ndarray:
        """The displacements inside for those of the interface, in equilibrium."""
        if self.inside is None:
            return np.zeros(0)
        return -self.inside.solve(self.kbi.T @ v)

    def schur(self, v: np.ndarray) -> np.ndarray:
        """``S_s v``, the forces that hold the displacements ``v`` of the interface."""
        out = self.kbb @ v
        if self.inside is not None:
            out += self.kbi @ self.extend(v)
        return out


# -- the solver ----------------------------------------------------------------------------


class _Kept:
    """The directions kept, in arrays that grow."""

    def __init__(self, n: int):
        self.n, self.count, self.w, self.q = n, 0, np.empty((n, 0)), np.empty((n, 0))

    def add(self, w: np.ndarray, q: np.ndarray) -> None:
        end = self.count + w.shape[1]
        if end > self.w.shape[1]:
            room = max(end, 2 * self.w.shape[1], 16)
            for name in ("w", "q"):
                wider = np.empty((self.n, room), order="F")
                wider[:, : self.count] = getattr(self, name)[:, : self.count]
                setattr(self, name, wider)
        self.w[:, self.count : end], self.q[:, self.count : end] = w, q
        self.count = end


class _Feti:
    """The solution of the forces between the subdomains by the ranks together: each has
    ``subs``, and knows the neighbours and the group of all (``around``, ``groups``)."""

    def __init__(self, subs, ranks, around, groups, options: Domains, tolerance: float, pool):
        self.subs = {s.number: s for s in subs}
        self.ranks, self.around, self.options = ranks, around, options
        self.groups, self.n_groups = groups, int(groups.max()) + 1
        self.tolerance, self.pool = tolerance, pool
        self.near = [np.unique(groups[[s, *around[s]]]) for s in range(len(around))]
        self.fg, self.spared = None, 0.0

    def _each(self, function, *items) -> dict:
        """A function of every subdomain of the rank, on its threads."""
        numbers = list(self.subs)
        out = self.pool.map(lambda s: function(self.subs[s], *(x[s] for x in items)), numbers)
        return dict(zip(numbers, out, strict=True))

    def _swap(self, values: dict, columns) -> dict:
        """What the neighbours of each subdomain have at the forces that they share:
        ``values`` the arrays of the interfaces (components x ``columns[s]``)."""
        sent, shapes = {}, {}
        for s, sub in self.subs.items():
            for t in sub.neighbours:
                slot = sub.slots[t]
                sent[s, t] = values[s][sub.place[slot]]
                shapes[t, s] = (slot.stop - slot.start, columns[t])
        return self.ranks.swap(sent, shapes)

    def _dot(self, a: dict, b: dict) -> np.ndarray:
        """The products of forces: each is held by both of its subdomains."""
        first = next(iter(self.subs), None)
        if first is None:
            raise RuntimeError("feti: a rank without subdomains")
        return self.ranks.sum(sum(0.5 * (a[s].T @ b[s]) for s in self.subs))

    # -- setting up ----------------------------------------------------------------------

    def setup(self) -> None:
        self._each(lambda sub: sub.factorize())
        ones = [1] * len(self.around)
        stiff = {s: sub.k.diagonal()[sub.border][:, None] for s, sub in self.subs.items()}
        got = self._swap(stiff, ones)
        for s, sub in self.subs.items():
            total = stiff[s][:, 0].copy()
            for t in sub.neighbours:
                np.add.at(total, sub.place[sub.slots[t]], got[t, s][:, 0])
            sub.share(total)
            for t in sub.neighbours:  # the share of the neighbour in each force
                slot = sub.slots[t]
                sub.scaled[slot] = got[t, s][:, 0] / total[sub.place[slot]]
        # the rigid motions of the subdomains: the coarse problem
        sizes = np.zeros(len(self.around), dtype=np.int64)
        for s, sub in self.subs.items():
            sizes[s] = sub.kernel.shape[1]
        sizes = self.ranks.sum(sizes)
        ends = np.concatenate([[0], np.cumsum(sizes)])
        self.n_modes = int(ends[-1])
        self.modes = [np.arange(ends[s], ends[s + 1]) for s in range(len(sizes))]
        if self.n_modes == 0:
            return
        support = [np.concatenate([self.modes[t] for t in [s, *self.around[s]]])
                   for s in range(len(self.around))]  # fmt: skip
        own = {s: sub.kernel[sub.border] for s, sub in self.subs.items()}
        got = self._swap(own, sizes)
        self.g = {}
        for s, sub in self.subs.items():
            g = np.zeros((sub.n_forces, len(support[s])))
            g[:, : sizes[s]] = sub.sign[:, None] * own[s][sub.place]
            at = int(sizes[s])
            for t in self.around[s]:
                slot = sub.slots[t]
                g[slot, at : at + sizes[t]] = -sub.sign[slot][:, None] * got[t, s]
                at += int(sizes[t])
            self.g[s] = (support[s], g)
        self.support = support
        triplets = []
        for ids, g in self.g.values():
            product = 0.5 * (g.T @ g)
            triplets.append((np.repeat(ids, len(ids)), np.tile(ids, len(ids)), product.ravel()))
        every = [x for part in self.ranks.gather_all(triplets) for x in part]
        rows, cols, data = (np.concatenate(x) for x in zip(*every, strict=True))
        n = self.n_modes
        try:
            self.coarse = spd_lu(sp.coo_matrix((data, (rows, cols)), shape=(n, n)))
        except RuntimeError:
            raise ValueError("feti: parts of the mesh that hold together by an edge or a node "
                             "only, free to turn about it") from None  # fmt: skip

    def _flexibility(self, forces: dict, support: list) -> dict:
        """``F Z`` for the columns ``support[s]`` that each subdomain sees: the columns that it
        and its neighbours see, and their values."""
        moved = self._each(lambda sub, z: sub.flexibility(z), forces)
        got = self._swap(moved, [len(c) for c in support])
        out = {}
        for s, sub in self.subs.items():
            ids = np.unique(np.concatenate([support[t] for t in [s, *self.around[s]]]))
            values = np.zeros((sub.n_forces, len(ids)))
            values[:, np.searchsorted(ids, support[s])] = (
                sub.sign[:, None] * moved[s][sub.place]
            )  # fmt: skip
            for t in self.around[s]:
                slot = sub.slots[t]
                at = np.searchsorted(ids, support[t])
                values[slot.start : slot.stop, at] -= sub.sign[slot][:, None] * got[t, s]
            out[s] = (ids, values)
        return out

    # -- the coarse problem ----------------------------------------------------------------

    def _balance(self, forces: dict, m: int) -> np.ndarray:
        """``(Gᵀ G)⁻¹ Gᵀ z``."""
        out = np.zeros((self.n_modes, m))
        for s in self.subs:
            ids, g = self.g[s]
            out[ids] += 0.5 * (g.T @ forces[s])
        return self.coarse.solve(self.ranks.sum(out))

    def _project(self, forces: dict) -> dict:
        """``P z`` of one vector of forces."""
        if self.n_modes == 0:
            return forces
        c = self._balance({s: z[:, None] for s, z in forces.items()}, 1)[:, 0]
        return {s: z - self.g[s][1] @ c[self.g[s][0]] for s, z in forces.items()}

    # -- the iterations --------------------------------------------------------------------

    def _precondition(self, r: dict):
        """The terms of the preconditioner for the residual ``r``: the displacements ``v`` that
        each subdomain adds at its interface, the forces ``S v`` that hold them, those of the
        neighbours, the energy of each group and the forces left at the interfaces."""
        v = {s: sub.spread @ (sub.scaled * r[s]) for s, sub in self.subs.items()}
        y = self._each(lambda sub, x: sub.schur(x), v)
        got = self._swap({s: x[:, None] for s, x in y.items()}, [1] * len(self.around))
        energy, left = np.zeros(self.n_groups), 0.0
        for s, sub in self.subs.items():
            energy[self.groups[s]] += float(v[s] @ y[s])
            total = y[s].copy()
            for t in sub.neighbours:
                np.add.at(total, sub.place[sub.slots[t]], got[t, s][:, 0])
            left += float(np.sum(total**2 / sub.multiplicity))
        both = self.ranks.sum(np.append(energy, left))
        return v, y, got, both[:-1], math.sqrt(both[-1])

    def _directions(self, y: dict, got: dict, choice: np.ndarray):
        """The directions of an iteration (``choice``, groups x directions): the sums of the
        terms of their groups, made admissible and conjugate to the others, and their
        products by ``F``."""
        m = choice.shape[1]
        support = [np.flatnonzero(choice[near].any(axis=0)) for near in self.near]
        z = {}
        for s, sub in self.subs.items():
            terms = np.zeros((sub.n_forces, m))
            own = sub.sign * sub.scaled * y[s][sub.place]
            terms += own[:, None] * choice[self.groups[s]]
            share = sub.part[sub.place]  # that of the subdomain in the force of the other
            for t in sub.neighbours:
                slot = sub.slots[t]
                force = -sub.sign[slot] * share[slot] * got[t, s][:, 0]
                terms[slot] += force[:, None] * choice[self.groups[t]]
            z[s] = terms
        c = self._balance(z, m) if self.n_modes else None
        w = {s: x if c is None else x - self.g[s][1] @ c[self.g[s][0]] for s, x in z.items()}
        kept = next(iter(self.kept.values())).count
        beta = None
        if kept:
            beta = self._dot({s: k.q[:, :kept] for s, k in self.kept.items()}, w)
            for s, k in self.kept.items():
                w[s] -= k.w[:, :kept] @ beta
        if self._local(m, support):
            fz = self._flexibility({s: x[:, support[s]] for s, x in z.items()}, support)
            q = {}
            for s, sub in self.subs.items():
                q[s] = np.zeros((sub.n_forces, m))
                q[s][:, fz[s][0]] = fz[s][1]
                if c is not None:
                    q[s] -= self.fg[s][1] @ c[self.fg[s][0]]
                if kept:
                    q[s] -= self.kept[s].q[:, :kept] @ beta
        else:
            every = [np.arange(m)] * len(self.around)
            q = {s: x for s, (_, x) in self._flexibility(w, every).items()}
        energy = self._dot(w, q)
        energy = 0.5 * (energy + energy.T)
        scale = np.sqrt(np.maximum(np.diag(energy), 1e-300))
        values, vectors = np.linalg.eigh(energy / np.outer(scale, scale))
        sound = values > _DEPENDENT * max(values[-1], 1e-300)
        turn = vectors[:, sound] / scale[:, None] / np.sqrt(values[sound])
        return {s: x @ turn for s, x in w.items()}, {s: x @ turn for s, x in q.items()}

    def _residual(self, u: dict) -> tuple[dict, float]:
        """The forces ``f - K u`` left by displacements that are the same on both sides of the
        interfaces, shared between the subdomains there, and their norm."""
        own = self._each(lambda sub, x: sub.residual(x), u)
        got = self._swap({s: x[self.subs[s].border][:, None] for s, x in own.items()},
                         [1] * len(self.around))  # fmt: skip
        size = 0.0
        for s, sub in self.subs.items():
            total = own[s][sub.border]
            for t in sub.neighbours:
                np.add.at(total, sub.place[sub.slots[t]], got[t, s][:, 0])
            size += float(np.sum(own[s][sub.inner] ** 2) + np.sum(total**2 / sub.multiplicity))
            own[s][sub.border] = sub.part * total
        return own, math.sqrt(float(self.ranks.sum(np.array([size]))[0]))

    def _local(self, m: int, support: list) -> bool:
        """Whether to find ``F W`` from the terms of the preconditioner, of which a subdomain
        sees its own and those of its neighbours only (``support``, of the ``m`` directions), and
        from ``F G``: worth it once the right-hand sides spared pay for those of ``F G``."""
        if self.fg is not None or self.n_modes == 0:
            return True
        self.spared += m - np.mean([len(x) for x in support])
        if self.spared <= np.mean([len(x) for x in self.support]):
            return False
        self.fg = self._flexibility({s: g for s, (_, g) in self.g.items()}, self.support)
        return True

    def solve(self) -> dict:
        """The displacements of the subdomains of the rank and their internal forces. The
        iterations gain a dozen digits on the largest residual that they meet, which may be far
        above the loads: the forces left are then solved for in turn, on the directions
        kept."""
        subs = self.subs
        self.kept = {s: _Kept(sub.n_forces) for s, sub in subs.items()}
        self.history, self.counts, self.passes = [], [], 0
        n_forces = np.array([sum(sub.n_forces for sub in subs.values())])
        self.n_forces = int(self.ranks.sum(n_forces)[0]) // 2
        u = {s: np.where(sub.piece.held, sub.piece.values, 0.0) for s, sub in subs.items()}
        load, size = self._residual(u)
        left, self.residual = size, 0.0
        while size > 0.0 and self.passes < _PASSES:
            more = self._pass(load, size)
            for s in subs:
                u[s] += more[s]
            load, now = self._residual(u)
            self.passes += 1
            self.residual, before, left = now / size, left, now
            if now <= self.tolerance * size or now > 0.1 * before:
                break
            if len(self.counts) >= self.options.iterations:
                break
        return {s: (x, subs[s].k @ x) for s, x in u.items()}

    def _pass(self, load: dict, size: float) -> dict:
        """The displacements under balanced shares of loads: the conjugate directions, from
        the solution on those already kept."""
        alone, subs, how = [1] * len(self.around), self.subs, self.options.directions
        lam = {s: np.zeros(sub.n_forces) for s, sub in subs.items()}
        if self.n_modes:  # the forces that balance the subdomains
            weight = np.zeros(self.n_modes)
            for s, sub in subs.items():
                weight[self.modes[s]] = sub.kernel.T @ load[s]
            c = -self.coarse.solve(self.ranks.sum(weight))
            lam = {s: self.g[s][1] @ c[self.g[s][0]] for s in subs}

        def still_of(sub):  # (balanced loads: no large reactions where its inverse is held)
            f = load[sub.number].copy()
            f[sub.border] += sub.spread @ lam[sub.number]
            return sub.inverse(f[:, None])[:, 0]

        still = self._each(still_of)
        got = self._swap({s: x[subs[s].border][:, None] for s, x in still.items()}, alone)
        jump = {}
        for s, sub in subs.items():
            jump[s] = sub.sign * still[s][sub.border][sub.place]
            for t in sub.neighbours:
                slot = sub.slots[t]
                jump[s][slot] -= sub.sign[slot] * got[t, s][:, 0]
        r = {s: -x for s, x in self._project(jump).items()}
        kept = next(iter(self.kept.values())).count
        if kept:
            past = {s: k.w[:, : k.count] for s, k in self.kept.items()}
            step = self._dot(past, {s: x[:, None] for s, x in r.items()})[:, 0]
            for s, k in self.kept.items():
                lam[s] += past[s] @ step
                jump[s] += k.q[:, : k.count] @ step
            r = {s: -x for s, x in self._project(jump).items()}
        every = np.eye(self.n_groups)
        choice = np.ones((self.n_groups, 1)) if how == "single" else every
        v, y, got, energy, left = self._precondition(r)
        course = [left / size]
        goal = 0.5 * self.tolerance
        while (
            self.n_forces
            and course[-1] > max(goal, _FALL * max(course))
            and not _stalls(course)
            and len(self.counts) < self.options.iterations
        ):
            w, q = self._directions(y, got, choice)
            step = self._dot(w, {s: x[:, None] for s, x in r.items()})[:, 0]
            for s in subs:
                self.kept[s].add(w[s], q[s])
                lam[s] += w[s] @ step
                jump[s] += q[s] @ step
            self.counts.append(len(step))
            r = {s: -x for s, x in self._project(jump).items()}
            old = (v, y)
            v, y, got, energy, left = self._precondition(r)
            course.append(left / size)
            if how == "adaptive":  # the terms that the iteration has not reduced enough
                gone = np.zeros(self.n_groups)
                for s in subs:
                    gone[self.groups[s]] += float((old[0][s] - v[s]) @ (old[1][s] - y[s]))
                slow = self.ranks.sum(gone) < self.options.threshold * energy
                rest = np.where(slow, 0.0, 1.0)[:, None]
                choice = np.hstack([every[:, slow], rest]) if not slow.all() else every
        self.history += course
        motion = np.zeros(self.n_modes)
        if self.n_modes:
            motion = -self._balance({s: x[:, None] for s, x in jump.items()}, 1)[:, 0]

        def moved(sub):
            s = sub.number
            f = load[s].copy()
            f[sub.border] += sub.spread @ lam[s]
            u = sub.inverse(f[:, None])[:, 0]
            if self.n_modes:
                u += sub.kernel @ motion[self.modes[s]]
            # made continuous: what the last residual leaves between the subdomains
            u[sub.border] += v[s]
            u[sub.inner] += sub.extend(v[s])
            return u

        out = self._each(moved)
        # the same on both sides, to the last digit
        got = self._swap({s: (subs[s].part * x[subs[s].border])[:, None] for s, x in out.items()},
                         alone)  # fmt: skip
        for s, sub in subs.items():
            mean = sub.part * out[s][sub.border]
            for t in sub.neighbours:
                np.add.at(mean, sub.place[sub.slots[t]], got[t, s][:, 0])
            out[s][sub.border] = mean
        return out


def _stalls(course: list) -> bool:
    """Whether the residual has reached the round-off of its largest value: far below it, no
    longer halved in :data:`_STALL` iterations."""
    if len(course) <= _STALL or course[-1] > 1e-6 * max(course):
        return False
    return min(course[-_STALL:]) > 0.5 * min(course[:-_STALL])


# -- the work of the ranks -------------------------------------------------------------------


@without_blas_threads  # (those of the subdomains, or of the ranks, take the cores)
def _work(pieces, around, groups, owner, comm, options: Domains, tolerance: float) -> tuple:
    """The work of a rank on its pieces: their displacements and forces, the course."""
    ranks = _Alone() if comm is None else _Ranks(comm, owner)
    t0 = time.perf_counter()
    subs, problem = [], None
    try:  # (one after the other: the kernels of the assembly have threads of their own)
        subs = [_Subdomain(piece) for piece in pieces]
    except Exception as error:  # told to all the ranks, which wait for this one
        problem = error
    _together(ranks, problem)
    threads = _threads(options)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        try:
            solver = _Feti(subs, ranks, around, groups, options, tolerance, pool)
            solver.setup()
            t1 = time.perf_counter()
            out = solver.solve()
        finally:
            _release(subs, pool, threads)
    t2 = time.perf_counter()
    course = {"iterations": len(solver.counts), "residual": solver.residual,
              "passes": solver.passes, "history": solver.history, "directions": solver.counts,
              "interface": solver.n_forces, "coarse": solver.n_modes,
              "setup_s": round(t1 - t0, 4), "solve_s": round(t2 - t1, 4)}  # fmt: skip
    return out, course


def _release(subs, pool, threads: int) -> None:
    """The factors of the subdomains dropped, each by the thread that made it: SuperLU, in
    scipy, never gives back the memory of factors that another thread drops."""
    meet = threading.Barrier(threads)

    def drop():
        meet.wait()  # (a task for each thread of the pool: none takes two)
        for sub in subs:
            if sub.thread == threading.get_ident():
                sub.release()

    for done in [pool.submit(drop) for _ in range(threads)]:
        done.result()


def _together(ranks, problem) -> None:
    """The error of a rank raised by all."""
    errors = [e for e in ranks.gather_all(None if problem is None else repr(problem)) if e]
    if problem is not None:
        raise problem
    if errors:
        raise RuntimeError(f"feti: on another rank, {errors[0]}")


def _threads(options: Domains) -> int:
    if options.threads is not None:
        return options.threads
    if options.comm is not None:
        return 1
    from numba import get_num_threads

    return min(get_num_threads(), os.cpu_count() or 1)


def _cut(problem, held, values, loads, labels) -> tuple[list[_Piece], list, np.ndarray, list]:
    """The pieces of the mesh of a problem, the neighbours of each, their centres and nodes."""
    mesh = problem.mesh
    n = int(labels.max()) + 1
    order = np.argsort(labels, kind="stable")
    owned = np.split(order, np.cumsum(np.bincount(labels, minlength=n))[:-1])
    nodes = [np.unique(mesh.elements[own]) for own in owned]
    node = np.concatenate(nodes)
    sub = np.repeat(np.arange(n), [len(x) for x in nodes])
    by_node = np.argsort(node, kind="stable")
    node, sub = node[by_node], sub[by_node]
    first = np.flatnonzero(np.r_[True, node[1:] != node[:-1]])
    several = np.diff(np.r_[first, len(node)])
    pairs = []
    for m in np.unique(several[several > 1]):  # the nodes of m subdomains
        at = first[several == m]
        who = sub[at[:, None] + np.arange(m)]
        for i in range(m):
            for j in range(m):
                if i != j:
                    pairs.append(np.stack([who[:, i], who[:, j], node[at]], axis=1))
    pairs = np.concatenate(pairs) if pairs else np.empty((0, 3), dtype=np.int64)
    pairs = pairs[np.lexsort((pairs[:, 2], pairs[:, 1], pairs[:, 0]))]
    regions, stiffnesses = problem.regions, problem.region_stiffnesses()
    pieces, around, centres = [], [], np.empty((n, 3))
    starts = np.searchsorted(pairs[:, 0], np.arange(n + 1))
    for s in range(n):
        own, there = owned[s], nodes[s]
        dofs = (3 * there[:, None] + np.arange(3)).ravel()
        kinds, region = np.unique(regions[own], return_inverse=True)
        mine, shared = pairs[starts[s] : starts[s + 1]], {}
        for t in np.unique(mine[:, 1]):
            local = np.searchsorted(there, mine[mine[:, 1] == t, 2])
            local = (3 * local[:, None] + np.arange(3)).ravel()
            local = local[~held[dofs[local]]]
            if len(local):
                shared[int(t)] = local
        centres[s] = mesh.nodes[there].mean(axis=0)
        around.append(sorted(shared))
        pieces.append(
            _Piece(
                number=s,
                nodes=mesh.nodes[there],
                elements=np.searchsorted(there, mesh.elements[own]).astype(mesh.elements.dtype),
                order=mesh.order,
                regions=np.ascontiguousarray(region.reshape(-1), dtype=np.int64),
                stiffnesses=stiffnesses[kinds],
                integration=problem.integration,
                loads=loads[dofs],
                held=held[dofs],
                values=np.where(held[dofs], values[dofs], 0.0),
                shared=shared,
            )
        )
    return pieces, around, centres, nodes


def _group(pieces, around, centres, most: int) -> np.ndarray:
    """The group of each subdomain: its own, or neighbours together beyond ``most``."""
    n = len(pieces)
    if n <= most:
        return np.arange(n)
    rows = np.concatenate([np.full(len(a), s) for s, a in enumerate(around)])
    cols = np.concatenate([np.asarray(a, dtype=np.int64) for a in around])
    data = np.concatenate([[len(p.shared[t]) for t in a]
                           for p, a in zip(pieces, around, strict=True)])  # fmt: skip
    graph = sp.csr_matrix((data.astype(np.int64), (rows, cols)), shape=(n, n))
    return np.unique(_bisect(graph, np.ones(n), centres, most), return_inverse=True)[1]


def solve_by_domains(problem, held, values, loads, options: Domains, tolerance: float):
    """The displacements of a :class:`~morphogen.structures.problem.StructuralProblem` whose
    components ``held`` have their ``values``, under nodal ``loads``; the internal forces
    ``K u`` and the course of the solution. On the rank 0 of its communicator."""
    mesh, comm = problem.mesh, options.comm
    t0 = time.perf_counter()
    size = 1 if comm is None else comm.Get_size()
    if comm is not None and comm.Get_rank() != 0:
        raise RuntimeError("feti: the analysis runs on the rank 0, the others serve it "
                           "(morphogen.structures.run_on_ranks)")  # fmt: skip
    count = options.count
    if count is None:
        least = size * _threads(options)
        count = max(least, math.ceil(problem.n_dofs / UNKNOWNS))
    count = min(max(count, size), mesh.n_elements)
    labels = partition(mesh, count, problem.regions, whole=problem.jumps)
    weights = np.bincount(labels).astype(float)
    pieces, around, centres, nodes = _cut(problem, held, values, loads, labels)
    groups = _group(pieces, around, centres, options.groups)
    n = len(pieces)
    middle = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    owner = np.minimum((middle * size).astype(np.int64), size - 1)
    if size > 1 and len(np.unique(owner)) < size:  # (few subdomains: as many on each)
        owner = np.arange(n) * size // n
    shared = (around, groups, owner, options, tolerance)
    cut = time.perf_counter() - t0
    if comm is None:
        out, course = _work(pieces, around, groups, owner, None, options, tolerance)
        parts = [out]
    else:
        comm.bcast(("solve", _without_comm(shared)), root=0)
        for rank in range(1, size):
            comm.send([p for p in pieces if owner[p.number] == rank], dest=rank)
        mine = [p for p in pieces if owner[p.number] == 0]
        out, course = _work(mine, around, groups, owner, comm, options, tolerance)
        parts = comm.gather(out, root=0)
    u, internal = np.zeros(problem.n_dofs), np.zeros(problem.n_dofs)
    for part in parts:
        for s, (x, force) in part.items():
            dofs = (3 * nodes[s][:, None] + np.arange(3)).ravel()
            u[dofs] = x
            internal[dofs] += force
    if course["residual"] > 10 * tolerance:
        log.warning("feti solver stopped at relative residual %.2e (tolerance %.1e)",
                    course["residual"], tolerance)  # fmt: skip
    info = {"solver": "feti", "n_dofs": int((~held).sum()), **course, "domains": n,
            "ranks": size, "balance": float(weights.max() / weights.mean()),
            "partition_s": round(cut, 4)}  # fmt: skip
    return u, internal, info


def _without_comm(shared: tuple) -> tuple:
    """What the ranks need of a solution, without the communicator (which is not sent)."""
    around, groups, owner, options, tolerance = shared
    return around, groups, owner, replace(options, comm=None), tolerance


def _serve(comm) -> None:
    """The work of a rank other than 0: the subdomains that it receives, until the end."""
    from morphogen.settings import set_num_threads

    while True:
        order = comm.bcast(None, root=0)
        if order[0] == "stop":
            return
        around, groups, owner, options, tolerance = order[1]
        set_num_threads(options.threads or 1)
        pieces = comm.recv(source=0)
        options = replace(options, comm=comm)
        out, _ = _work(pieces, around, groups, owner, comm, options, tolerance)
        comm.gather(out, root=0)


def run_on_ranks(main, comm=None):
    """``main(comm)`` on the rank 0 of an MPI program (``mpirun -n N python script.py``), while
    the other ranks work on the subdomains of its analyses (``solver=Domains(comm=comm)``);
    returns what ``main`` returns on the rank 0, None on the others. An error on any rank ends
    the program on all. ``comm``: by default all the ranks (mpi4py)."""
    if comm is None:
        try:
            from mpi4py import MPI
        except ImportError:  # pragma: no cover - depends on the environment
            raise ImportError("MPI runs need the optional 'mpi4py' package") from None
        comm = MPI.COMM_WORLD
    try:
        if comm.Get_rank() != 0:
            _serve(comm)
            return None
        out = main(comm)
        comm.bcast(("stop",), root=0)
        return out
    except BaseException:
        if comm.Get_size() == 1:
            raise
        traceback.print_exc()
        comm.Abort(1)
        raise
