"""The walls and the struts of an architected part, drawn (:func:`draw`): from the densities, the
shares and the frames of :mod:`morphogen.optimization.solid_parts.architecture` to voxels that are
solid or void, a real part.

**The frames in order.** The three families of a voxel have no names and no signs. Those of
neighbours are matched so that each family keeps its direction from voxel to voxel: every pair of
neighbours has its best permutation, weighed by the shares, and the permutations are followed along
the tree of the pairs that match best.

**The phases** (Pantz & Trabelsi 2008; Groen & Sigmund 2018). Family ``i`` is drawn by a field
``φᵢ`` whose level surfaces ``φᵢ = 0, 1, 2...`` are its walls: its gradient is along their normal
``nᵢ``, and ``1/cell`` long. No field has exactly a given gradient, so that ``φᵢ`` is the closest
one: ``∫ w (∇φ - n/cell)ᵀ [t tᵀ + ALONG n nᵀ] (∇φ - n/cell)`` is least, where a wall must keep its
direction (``t``: the directions along it) more than its distance to the next; ``w``: where the
family has material, and the voxel is neither full nor empty.

**The distance between the walls** is the ``cell``, or more, up to :data:`SPARSE` cells, where the
walls would be thinner than allowed. A layer of a family (a skin, the web of an arm) that is not
much thicker holds a whole number of walls, one at least, laid evenly about the middle of its
material: the phases are drawn there to the values of these walls. How many is decided for the layer
as a whole, unless its thickness doubles, and their numbers are followed from voxel to voxel, so
that a wall goes on instead of jumping to the next one. The voxels that are solid whatever the
design (a zone, a loaded face) hold no walls: the layers end there, as at the faces of the part. At
these faces a wall is flush: the phases are drawn to ``k ± f/2``, the nearest of these values, and
solved again, :data:`SNAPS` times.

**The walls** of a family fill the share ``fᵢ`` of its period, ``|φᵢ - round φᵢ| < fᵢ/2``, whatever
the distance between them, so that the density stays right where the phases stretch. The ``fᵢ`` are
in the ratios of the shares of the family, and the union of the three has the density of the voxel:
``1 - Π (1 - fᵢ) = ρ``. A strut of a family runs along its ``nᵢ``, where the levels of the two
others cross: ``|φⱼ - round φⱼ| < aᵢ/2`` for both. The ``aᵢ²`` are in the ratios of the shares, and
the sides of its section are ``aᵢ`` times the periods of these two families.

**The least thickness.** A wall (a strut: the thinner side of its section) thinner than half the
``thickness`` allowed is left out, unless it fills half of its period; one that is thinner than the
``thickness`` takes it, and a gap thinner than ``gap`` is filled: densities near 0 and 1 become void
and solid.

**The limits.** The drawing loses some stiffness (walls that bend at their ends, thickened walls,
cells as large as the part). The densities are all multiplied by the least number found for which
the part drawn, solved on its own voxels, meets the limits again, or, under a mass allowed, by the
largest that keeps it; a drawing that does not join the loads to the supports takes more. A few
iterations of
:class:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization` from there
(``polish``) take away what bears nothing and thicken what bears too much.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import math

import numpy as np
import scipy.sparse as sp
from scipy import ndimage

from morphogen.optimization.multigrid import CORNERS, GAUSS
from morphogen.optimization.solid_parts.optimizer import SolidPartDesign, SolidPartOptimization

__all__ = ["draw", "matched_frames"]

log = logging.getLogger("morphogen")

#: What a wall farther from the next one than it should costs, over what a turned wall does
ALONG = 0.1
#: The most by which the sparse walls are further apart than the cells
SPARSE = 3.0
#: Where a layer of walls ends: the share of the material of a voxel below which it does
EDGE = 0.15
#: How many times the walls at the faces of the part are drawn to them, and how strongly
SNAPS, SNAPPED = 4, 1.0
#: The weight of a voxel without partial walls in the phases
FAINT = 1e-3
#: The share of the walls too thin to be drawn that is worth a warning
LOST = 0.1
#: How near the limits the drawing is before its polish, relative
NEAR = 0.15
#: The trials of the factor of the densities, and the range in which it is sought
TRIALS, FACTORS = 7, (0.6, 1.8)
PERMUTATIONS = np.array(list(itertools.permutations(range(3))))


def matched_frames(shares, frames, weights) -> tuple[np.ndarray, np.ndarray]:
    """The ``shares`` (nx x ny x nz x 3) and the ``frames`` (... x 3 x 3) with the families of every
    voxel of a positive weight in the order, and the directions with the signs, of its neighbours
    (see the module)."""
    shape = np.shape(weights)
    flat = np.ravel(weights)
    n = np.asarray(frames).reshape(-1, 3, 3).transpose(0, 2, 1)  # one direction per row
    m = np.asarray(shares).reshape(-1, 3)
    index = np.arange(flat.size).reshape(shape)
    neighbours: list[list] = [[] for _ in range(flat.size)]
    for a in range(3):
        cut = [slice(None)] * 3
        first, second = list(cut), list(cut)
        first[a], second[a] = slice(None, -1), slice(1, None)
        i, j = index[tuple(first)].ravel(), index[tuple(second)].ravel()
        both = (flat[i] > 0) & (flat[j] > 0)
        i, j = i[both], j[both]
        alike = np.einsum("eak,ebk->eab", n[i], n[j]) ** 2
        alike *= np.sqrt(m[i][:, :, None] * m[j][:, None, :])
        scores = np.stack([alike[:, range(3), p].sum(axis=1) for p in PERMUTATIONS], axis=1)
        best = scores.argmax(axis=1)
        # the best aligned first, whatever they hold, or a wall would change family where two paths
        # through the dense places meet; those that hold next to nothing last
        there = np.minimum(np.minimum(flat[i], flat[j]) / (0.1 * flat.max()), 1.0)
        cost = 1.0 - scores.max(axis=1) * there
        for x, y, p, c in zip(i.tolist(), j.tolist(), best.tolist(), cost.tolist(), strict=True):
            order = PERMUTATIONS[p]
            neighbours[x].append((c, y, tuple(order)))
            neighbours[y].append((c, x, tuple(np.argsort(order))))
    out_n, out_m = n.copy(), m.copy()
    names = [None] * flat.size  # the family of the voxel that takes each place
    for seed in np.argsort(-flat).tolist():
        if flat[seed] <= 0:
            break
        if names[seed] is not None:
            continue
        names[seed] = (0, 1, 2)
        queue = [(c, y, seed, p) for c, y, p in neighbours[seed]]
        heapq.heapify(queue)
        while queue:
            _, y, x, p = heapq.heappop(queue)
            if names[y] is not None:
                continue
            names[y] = own = tuple(p[k] for k in names[x])
            for k in range(3):
                v = n[y, own[k]]
                out_n[y, k] = v if v @ out_n[x, k] >= 0.0 else -v
                out_m[y, k] = m[y, own[k]]
            for c, z, q in neighbours[y]:
                if names[z] is None:
                    heapq.heappush(queue, (c, z, y, q))
    return out_m.reshape(*shape, 3), out_n.transpose(0, 2, 1).reshape(*shape, 3, 3)


class _Phases:
    """The fields at the nodes of the voxels whose gradients are the closest to ``directions`` (nx x
    ny x nz x 3, of length 1) over the ``cells`` (nx x ny x nz), for the ``weights`` of the voxels
    (see the module)."""

    def __init__(self, spacing, directions, weights, cells):
        shape = np.shape(weights)
        self.h, self.shape = np.asarray(spacing, dtype=float), np.array(shape) + 1
        sides = 2.0 * CORNERS - 1.0
        slopes = []
        for g in GAUSS:
            factors = 1.0 + sides * g
            slopes.append(np.stack(
                [sides[:, i] * np.prod(np.delete(factors, i, 1), 1) / (4.0 * self.h[i])
                 for i in range(3)], axis=1))  # fmt: skip
        slopes = np.array(slopes)  # (8 points, 8 nodes, 3)
        d = np.asarray(directions, dtype=float).reshape(-1, 3)
        goal = d / np.ravel(cells)[:, None]
        w = np.maximum(np.ravel(weights), FAINT)
        form = w[:, None, None] * (np.eye(3) - (1.0 - ALONG) * d[:, :, None] * d[:, None, :])
        pairs = np.einsum("gai,gbj->ijab", slopes, slopes, optimize=True) / 8.0
        k = (form.reshape(-1, 9) @ pairs.reshape(9, 64)).reshape(-1, 8, 8)
        force = np.einsum("ai,eij,ej->ea", slopes.mean(axis=0), form, goal, optimize=True)
        n, size = self.shape, int(np.prod(self.shape))
        cells = np.stack(np.unravel_index(np.arange(w.size), shape), axis=1)
        nodes = (cells[:, None, :] + CORNERS.astype(int)) @ np.array([n[1] * n[2], n[2], 1])
        rows, columns = np.repeat(nodes, 8, axis=1).ravel(), np.tile(nodes, (1, 8)).ravel()
        self.matrix = sp.csr_matrix((k.ravel(), (rows, columns)), shape=(size, size))
        self.force = np.bincount(nodes.ravel(), force.ravel(), size)
        # from the plane waves along the mean direction
        mean = (w[:, None] * goal).sum(axis=0) / w.sum()
        places = np.stack(np.unravel_index(np.arange(size), n), axis=1) * self.h
        self.start = places @ mean

    def solve(self, hold=None, values=None) -> np.ndarray:
        """The field at the nodes (nx + 1 x ny + 1 x nz + 1), drawn to ``values`` with the
        stiffnesses ``hold`` (one per node)."""
        from scipy.sparse.linalg import LinearOperator, cg

        matrix, right = self.matrix, self.force
        if hold is not None:
            matrix, right = matrix + sp.diags(hold), right + hold * values
        diagonal = matrix.diagonal()
        size = len(right)
        self.start, _ = cg(matrix, right, x0=self.start, rtol=1e-6, maxiter=4000,
                           M=LinearOperator((size, size), lambda r: r / diagonal))  # fmt: skip
        return self.start.reshape(self.shape)


def _centred(field) -> np.ndarray:
    """The means of a field of the nodes over the voxels."""
    for a in range(3):
        field = 0.5 * (np.delete(field, 0, a) + np.delete(field, -1, a))
    return field


def _widths(kind: str, density, shares) -> np.ndarray:
    """The shares of the periods that the walls fill (n x 3), or the widths of the struts over the
    period, whose union has the ``density``."""
    m = np.asarray(shares, dtype=float) / np.sum(shares, axis=-1, keepdims=True)
    rho = np.clip(np.asarray(density, dtype=float), 0.0, 1.0)
    low, high = np.zeros(len(rho)), np.full(len(rho), 1e4)

    def filled(factor):
        if kind == "walls":
            f = np.minimum(factor[:, None] * m, 1.0)
            return f, 1.0 - np.prod(1.0 - f, axis=1)
        a = np.sqrt(np.minimum(factor[:, None] * m, 1.0))
        pairs = [np.minimum(a[:, i], a[:, j]) for i, j in ((1, 2), (0, 2), (0, 1))]
        # a strut along x: |y|, |z| < a_x / 2; two of them share a_i a_j min(a_i, a_j)
        both = (a[:, 1] * a[:, 2] * pairs[0] + a[:, 0] * a[:, 2] * pairs[1]
                + a[:, 0] * a[:, 1] * pairs[2])  # fmt: skip
        return a, np.sum(a**2, axis=1) - both + pairs[0] * pairs[1] * pairs[2]

    for _ in range(50):
        middle = np.sqrt(np.maximum(low, 1e-6) * high)
        over = filled(middle)[1] > rho
        low, high = np.where(over, low, middle), np.where(over, middle, high)
    out = filled(high)[0]
    out[rho >= 1.0 - 1e-9] = 1.0
    out[rho <= 1e-9] = 0.0
    return out


class _Layers:
    """The layers of a family of walls: its material (``widths``, on the voxels) along its
    ``normal`` through each voxel, up to where it ends or ``reach`` away on both sides.

    ``extent``: the thickness of the layer as full as its fullest place; ``middle``: the distance
    along the normal from the voxel to the middle of the material; ``closed``: whether both ends
    were reached inside the part; ``mean``: the mean of the widths."""

    def __init__(self, widths, normal, inside, spacing, reach: float):
        shape = widths.shape
        places = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
        step = 0.5 * min(spacing)
        count = max(math.ceil(reach / step), 2)

        def sample(values, t):
            at = np.moveaxis(places + t * normal / np.asarray(spacing), -1, 0)
            return ndimage.map_coordinates(values, at, order=0, mode="constant")

        total, moment = widths.copy(), np.zeros(shape)
        largest, number = np.maximum(widths, 1e-12), np.ones(shape)
        self.closed = widths > 0.0
        within = inside.astype(float)
        for side in (-1.0, 1.0):
            going, out = widths > 0.0, np.zeros(shape, dtype=bool)
            for i in range(1, count + 1):
                t = side * i * step
                w = sample(widths, t)
                still = going & (w > EDGE * widths)
                ends = going & ~still
                out |= ends & (sample(within, t) > 0.0)
                going = still
                w = np.where(going, w, 0.0)
                total, moment, number = total + w, moment + w * t, number + going
                largest = np.maximum(largest, w)
            self.closed &= out
        self.extent = total / largest * step
        self.middle = moment / np.maximum(total, 1e-12)
        self.mean = total / number


def _counted(ratio, closed, weight) -> np.ndarray:
    """How many walls the layers hold, for the ``ratio`` of their thickness to the cells: one number
    for each connected layer, its median, but where the thickness asks for twice as many or half as
    many. (Rounded voxel by voxel, a layer 1.5 cells thick would hold now one wall, now two.)"""
    walls = np.maximum(np.round(ratio), 1.0)
    label, count = ndimage.label(closed)
    for k, place in enumerate(ndimage.find_objects(label, count), start=1):
        own = label[place] == k
        values, w = ratio[place][own], weight[place][own]
        order = np.argsort(values)
        total = np.cumsum(w[order])
        middle = values[order][np.searchsorted(total, 0.5 * total[-1])]
        number = max(round(float(middle)), 1)
        near = own & (ratio[place] > 0.5 * number) & (ratio[place] < 2.0 * number)
        walls[place][near] = number
    return walls


def _numbered(layers: _Layers, normal, periods, halves, weight, spacing, field) -> np.ndarray:
    """The values of the phases at the centres of the voxels of closed ``layers``, whose walls are
    numbered from voxel to voxel; ``halves``: 0 where a wall is in the middle of the layer, 0.5
    where it is between two; ``field``: the phases there without them, that the first of each layer
    takes."""
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    from scipy.sparse.csgraph import minimum_spanning_tree as spanning_tree

    shape = layers.extent.shape
    own = (layers.closed & (weight > 0.02)).ravel()
    index = np.arange(own.size).reshape(shape)
    places = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) * h
                                    for n, h in zip(shape, spacing, strict=True)],
                                  indexing="ij"), axis=-1)  # fmt: skip
    middles = (places + layers.middle[..., None] * normal).reshape(-1, 3)
    n, p, half = normal.reshape(-1, 3), periods.ravel(), halves.ravel()
    first, second = [], []
    for a in range(3):
        i, j = np.delete(index, -1, a).ravel(), np.delete(index, 0, a).ravel()
        both = own[i] & own[j]
        first.append(i[both])
        second.append(j[both])
    i, j = np.concatenate(first), np.concatenate(second)

    def steps(i, j):  # from the middle of the layer at i to that at j, in periods
        along = 0.5 * np.einsum("...a,...a->...", n[i] + n[j], middles[j] - middles[i])
        return along / (0.5 * (p[i] + p[j])) + half[i] - half[j]

    away = np.abs(steps(i, j))
    graph = sp.csr_matrix((0.01 + np.abs(away) + 0.1 * (half[i] != half[j]), (i, j)),
                          shape=(own.size, own.size))  # fmt: skip
    tree = spanning_tree(graph)
    _, label = connected_components(tree, directed=False)
    number = np.zeros(own.size)
    offset = half - layers.middle.ravel() / p  # of the phase of the voxel from its number
    roots = {}
    for v in np.flatnonzero(own)[np.argsort(-weight.ravel()[own], kind="stable")].tolist():
        roots.setdefault(int(label[v]), v)
    for root in roots.values():
        order, before = breadth_first_order(tree, root, directed=False)
        number[root] = np.round(field.ravel()[root] - offset[root])
        for v in order[1:].tolist():
            u = before[v]
            number[v] = number[u] + np.round(steps(u, v))
    return (number + offset).reshape(shape)


class _Drawing:
    """The phases and the shares of a ``design`` at the centres of the voxels of the ``fine``
    part."""

    def __init__(self, design, cell: float, fine, thickness: float, gap: float):
        part = design.part
        self.kind = design.optimization.architecture.kind
        self.fine, self.thickness, self.gap = fine, thickness, gap
        rho = np.where(part.inside, design.density, 0.0)
        partial = np.where(part.solid, 0.0, 4.0 * rho * (1.0 - rho)) + 1e-3 * (rho > 0.01)
        shares, frames = matched_frames(design.shares, design.frames, partial)
        points = fine.centres()[fine.inside]
        for a in ("xyz".index(q) for q in design.optimization.symmetry):  # its half, twice
            middle = part.origin[a] + 0.5 * part.size[a]
            points[:, a] = middle - np.abs(points[:, a] - middle)
        index = (points - np.asarray(part.origin)) / np.asarray(part.spacing)

        def sampled(values, shift: float, order: int):
            return ndimage.map_coordinates(values, (index - shift).T, order=order, mode="nearest")

        around = ndimage.distance_transform_edt(~part.inside, return_distances=False,
                                                return_indices=True)  # fmt: skip
        filled = rho[tuple(around)]  # (the voxels out of the part do not thin those beside them)
        self.density = np.clip(sampled(filled, 0.5, 1), 0.0, 1.0)
        # the material of each family, not its share: an empty voxel has none, and no order
        self.shares = np.stack([sampled(np.where(partial > 0, rho, 0.0) * shares[..., i], 0.5, 1)
                                for i in range(3)], axis=1)  # fmt: skip
        self.shares = np.maximum(self.shares, 1e-9)
        widths = _widths(self.kind, rho.ravel(), shares.reshape(-1, 3)).reshape(shares.shape)
        self.phases, self.periods = [], []
        for i in range(3):
            normal, own = frames[..., :, i], widths[..., i]
            weight = partial * shares[..., i]
            layers = _Layers(np.where(part.solid, 0.0, own), normal, part.inside & ~part.solid,
                             part.spacing, SPARSE * cell)  # fmt: skip
            cells = np.clip(thickness / np.maximum(layers.mean, 1e-12), cell, SPARSE * cell)
            # a whole number of walls in a layer that ends, or that is thinner than one period
            walls = _counted(layers.extent / cells, layers.closed & (weight > 0.02), weight)
            whole = layers.closed | (layers.extent < cells)
            whole &= (weight > 0.0) & ~part.solid
            cells = np.where(whole, layers.extent / walls, cells)
            solver = _Phases(part.spacing, normal, weight, cells)
            field = solver.solve()
            halves = np.where(walls % 2 == 1, 0.0, 0.5)
            goal = _numbered(layers, normal, cells, halves, weight, part.spacing, _centred(field))
            middle = self._anchored(part, goal, normal, layers.closed & (weight > 0.02), weight,
                                    cells)  # fmt: skip
            for _ in range(SNAPS):
                hold, pull = self._flush(part, field, normal, own, weight * ~layers.closed, cells)
                hold, pull = hold + middle[0], pull + middle[1]
                field = solver.solve(hold, pull / np.maximum(hold, 1e-300))
            slope = [np.diff(field, axis=a) / part.spacing[a] for a in range(3)]
            for a in range(3):  # their means over each voxel
                for b in range(3):
                    if b != a:
                        slope[a] = 0.5 * (np.delete(slope[a], 0, b) + np.delete(slope[a], -1, b))
            length = np.sqrt(sum(g**2 for g in slope))
            self.phases.append(sampled(field, 0.0, 1))
            self.periods.append(1.0 / np.maximum(sampled(length, 0.5, 1), 0.1 / cell))

    @staticmethod
    def _flush(part, field, normal, widths, weight, cells):
        """What draws the walls along the faces of the part to them: the stiffnesses of the nodes,
        and these times the values."""
        hold, pull = np.zeros(field.shape), np.zeros(field.shape)
        inside = part.inside
        for a in range(3):
            for side in (-1, 1):
                beside = np.roll(inside, -side, axis=a)
                edge = [slice(None)] * 3
                edge[a] = -1 if side > 0 else 0
                beside[tuple(edge)] = False
                face = np.argwhere(inside & ~beside & (weight > 0.02))
                if not len(face):
                    continue
                own = tuple(face.T)
                along = normal[own][:, a]
                strong = weight[own] * np.abs(along) ** 8 * SNAPPED / cells[own] ** 2
                corners = CORNERS[CORNERS[:, a] == (1 if side > 0 else 0)].astype(int)
                nodes = face[:, None, :] + corners
                there = field[tuple(np.moveaxis(nodes, -1, 0))].mean(axis=1)
                # from the outside in, the wall begins at the face: φ = k ± f / 2
                half = 0.5 * widths[own] * np.sign(along) * side
                goal = np.round(there - half) + half
                for q in range(4):
                    at = tuple(nodes[:, q].T)
                    np.add.at(hold, at, strong)
                    np.add.at(pull, at, strong * goal)
        return hold.ravel(), pull.ravel()

    @staticmethod
    def _anchored(part, goal, normal, there, weight, cells):
        """What draws the phases to the values ``goal`` at the centres of the voxels ``there``: the
        stiffnesses of the nodes, and these times the values."""
        nodes = np.array(part.shape) + 1
        hold, pull = np.zeros(nodes), np.zeros(nodes)
        own = np.argwhere(there)
        at = tuple(own.T)
        strong = weight[at] * SNAPPED / cells[at] ** 2 / 8.0
        for corner in CORNERS:
            step = (corner - 0.5) * np.asarray(part.spacing)
            value = goal[at] + normal[at] @ step / cells[at]
            node = tuple((own + corner.astype(int)).T)
            np.add.at(hold, node, strong)
            np.add.at(pull, node, strong * value)
        return hold.ravel(), pull.ravel()

    def layout(self, factor: float) -> np.ndarray:
        """The voxels of the walls or of the struts, the densities multiplied by ``factor``;
        ``lost``: the share of their material in those that are too thin to be drawn."""
        rho = np.minimum(factor * self.density, 1.0)
        widths = _widths(self.kind, rho, self.shares)
        periods = np.stack(self.periods, axis=1)
        away = np.stack([np.abs(p - np.round(p)) for p in self.phases], axis=1) * periods
        solid, lost, total = np.zeros(len(rho), dtype=bool), 0.0, 0.0
        for i in range(3):
            across = [i] if self.kind == "walls" else [j for j in range(3) if j != i]
            sides = widths[:, [i]] * periods[:, across]
            material = widths[:, i] ** len(across)
            thin = (sides.min(axis=1) < 0.5 * self.thickness) & (widths[:, i] < 0.5)
            total += material.sum()
            lost += material[thin].sum()
            sides = np.maximum(sides, self.thickness)
            sides[periods[:, across] - sides < self.gap] = np.inf
            solid |= ~thin & np.all(away[:, across] < 0.5 * sides, axis=1)
        out = self.fine.solid.copy()
        self.lost = float(lost / max(total, 1e-300))
        out[self.fine.inside] |= solid
        return self.fine.joined(out)


def draw(design, *, cell: float, thickness: float, gap: float | None = None,
         refine: int | None = None, polish: int = 0, callback=None,
         **options) -> SolidPartDesign:  # fmt: skip
    """The walls or the struts of a ``design`` (:class:`~morphogen.optimization.
    solid_parts.architecture.ArchitectedDesign`), about ``cell`` apart and at least ``thickness``
    thick, on voxels ``refine`` times smaller (by default two across the thinnest wall): a
    :class:`~morphogen.optimization.solid_parts.optimizer.SolidPartDesign` of the refined part,
    solved, that meets the limits of the design if it does for a factor of its densities (see the
    module). ``gap``: the least distance between two walls (their thickness by default); ``polish``:
    the iterations of optimization that go on from there, whose ``options`` are those of
    :class:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization` (its ``limits``,
    to add some on the stresses)."""
    if not 0.0 < thickness < cell:
        raise ValueError("thickness: positive, and less than the cell")
    optimization, part = design.optimization, design.part
    gap = thickness if gap is None else float(gap)
    if refine is None:
        refine = max(1, math.ceil(2.0 * max(part.spacing) / thickness - 1e-9))
    fine = part.refined(refine)
    drawing = _Drawing(design, float(cell), fine, float(thickness), gap)
    given = {
        "limits": optimization.limits, "symmetry": optimization.symmetry,
        "weights": dict(zip(part.case_names, optimization.weights.tolist(), strict=True)),
        "filter_radius": 1.5 * max(thickness, max(fine.spacing)), "modes": optimization.modes,
        "tolerance": optimization.tolerance,
    }  # fmt: skip
    finer = SolidPartOptimization(fine, optimization.objective, iterations=max(int(polish), 1),
                                  **{**given, **options})  # fmt: skip
    if not polish and finer.strength is not None:
        raise ValueError("limits.stress: with a polish (the walls as they are drawn have corners)")
    drawing.layout(1.0)
    if drawing.lost > LOST:
        log.warning("%.0f %% of the material is in %s thinner than half of the least thickness, "
                    "%g, which are left out: a smaller thickness, or a wider cell, draws them",
                    100.0 * drawing.lost, drawing.kind, thickness)  # fmt: skip
    best, state, (low, high) = None, None, FACTORS
    limited = finer.fraction is not None  # a mass allowed: the most material, not the least
    factor = 1.0
    for trial in range(TRIALS):
        layout = drawing.layout(factor)
        try:
            state = finer.solved(layout, state, 1e-6) if layout[fine.solid].all() else None
            missed = math.inf if state is None else finer.excess(state, layout, stressed=False)
        except RuntimeError:  # it does not hold
            state, missed = None, math.inf
        share = layout.sum() / fine.inside.sum()
        log.info("drawing %d: densities times %.3f, %.1f %% solid, worst limit %+.2e", trial + 1,
                 factor, 100.0 * share, missed)  # fmt: skip
        torn = math.isinf(missed)
        rank = (max(missed, 0.0), -factor if limited or torn else factor)
        if best is None or rank < best[0]:
            best = (rank, layout)
        if torn or (share <= finer.fraction if limited else missed > 0.0):  # more material
            low = factor
        else:
            high = factor
        if high / low < 1.005 or (polish and abs(missed) < NEAR):  # (the polish does the rest)
            break
        if low == FACTORS[0] or high == FACTORS[1]:  # one side is still open
            factor = min(factor * 1.12, high) if high == FACTORS[1] else max(factor / 1.12, low)
            if factor in (low, high):
                break
        else:
            factor = math.sqrt(low * high)
    (missed, _), layout = best
    density = layout.astype(float)
    filtered = np.clip(finer.smooth(density), 0.0, 1.0)
    start = filtered[finer.free]
    if math.isinf(missed):
        torn = f"the {drawing.kind} drawn do not join the loads to the supports, at any factor of "
        torn += "the densities: "
        if not polish:
            raise RuntimeError(f"{torn}take a smaller thickness or another cell, or a polish")
        log.warning("%sthe polish starts from their pieces", torn)
    if polish:
        return finer.run(callback, start=start)
    if missed > 0.0:
        log.warning("the %s drawn miss a limit by %.1f %%", drawing.kind, 100.0 * missed)
    return SolidPartDesign(finer, layout, density, filtered, 0.5, finer.solved(layout),
                           history={}, converged=True, variables=start)  # fmt: skip
