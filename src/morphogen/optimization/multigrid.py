"""The elasticity of a grid of voxels whose stiffness varies from one to the next, solved by
conjugate gradients preconditioned by a geometric multigrid.

**The elements** are bricks of 8 nodes with the incompatible modes of Taylor, Beresford &
Wilson (1976), condensed: a layer of one element bends as a beam does, where plain trilinear
bricks lock. All have the matrix ``K0`` of the solid times their own ``scale`` (:func:`
brick_stiffness`).

**The multigrid** halves the grid until a few hundred unknowns are left. The displacements are
interpolated trilinearly, ``P``, and the coarse matrices are ``Pᵀ K P``, summed by elements: a
coarse element holds the eight below it, where the supports hold the displacements at zero and
the voxels out of the part have no stiffness. A cycle relaxes the nodes by blocks of three
displacements (Gauss-Seidel in eight colours, forwards before the coarse correction and
backwards after it), so that it is symmetric and can precondition conjugate gradients and the
search of the modes. The coarse matrices see the void and the material: the number of
iterations grows slowly with their contrast (Amir, Aage & Lazarov 2014).
"""

from __future__ import annotations

import itertools
import logging
from functools import cached_property

import numpy as np
from numba import njit, prange

from morphogen.settings import without_blas_threads

__all__ = ["GridStiffness", "brick_stiffness", "brick_stresses"]

log = logging.getLogger("morphogen")

#: The corners of an element, in the order of its nodes
CORNERS = np.array(list(itertools.product((0, 1), repeat=3)))
#: The unknowns under which a level is solved exactly
COARSEST = 700
#: The nodes under which a level is relaxed by one thread
SERIAL = 6000
#: The iterations without progress after which a solution stops: under the relative residual
#: ``ACCEPTED``, which is then that of the round-off, and over it (what hangs in nearly empty voxels
#: moves far: the residual grows for a hundred iterations before it falls)
STALLED, UNSETTLED, ACCEPTED = 60, 300, 1e-5


def _brick_law(young: float, poisson: float) -> np.ndarray:
    """The stiffness of an isotropic solid (components xx, yy, zz, yz, zx, xy, with the shear
    strains doubled)."""
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = 0.5 * young / (1.0 + poisson)
    law = np.zeros((6, 6))
    law[:3, :3] = lame
    law[range(3), range(3)] += 2.0 * shear
    law[range(3, 6), range(3, 6)] = shear
    return law


def _brick_strains(h, point) -> np.ndarray:
    """The strains (6 x 33) at a ``point`` of a brick of edges ``h`` (from -1 to 1 along each),
    of the displacements of its 8 nodes and of the 3 incompatible modes ``1 - p_i²``."""
    sides = 2.0 * CORNERS - 1.0
    p = np.asarray(point, dtype=float)
    factors = 1.0 + sides * p
    gradients = np.stack([sides[:, i] * np.prod(np.delete(factors, i, 1), 1) / (4.0 * h[i])
                          for i in range(3)], axis=1)  # fmt: skip
    gradients = np.vstack([gradients, np.diag(-4.0 * p / h)])
    b = np.zeros((6, 33))
    for a, (x, y, z) in enumerate(gradients):
        b[:, 3 * a : 3 * a + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z],
                                   [0, z, y], [z, 0, x], [y, x, 0]]  # fmt: skip
    return b


#: The points of Gauss of a brick
GAUSS = np.array(list(itertools.product((-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)), repeat=3)))


def _whole_brick(h, law) -> np.ndarray:
    """The stiffness (33 x 33) of a brick, its incompatible modes included."""
    return sum(np.prod(h) / 8.0 * b.T @ law @ b for b in (_brick_strains(h, p) for p in GAUSS))


def brick_stiffness(spacing, poisson: float, young: float = 1.0, *,
                    incompatible: bool = True) -> np.ndarray:  # fmt: skip
    """The stiffness (24 x 24) of a brick of edges ``spacing`` of an isotropic solid; with
    ``incompatible``, its internal quadratic modes condensed (see the module)."""
    k = _whole_brick(np.asarray(spacing, dtype=float), _brick_law(young, poisson))
    out = k[:24, :24]
    if incompatible:
        out = out - k[:24, 24:] @ np.linalg.solve(k[24:, 24:], k[24:, :24])
    return 0.5 * (out + out.T)


def brick_stresses(spacing, poisson: float, young: float, points) -> np.ndarray:
    """The stresses at ``points`` of a brick (m x 3, from -1 to 1) from the displacements of its
    nodes (m x 6 x 24), its incompatible modes included."""
    h, law = np.asarray(spacing, dtype=float), _brick_law(young, poisson)
    k = _whole_brick(h, law)
    modes = -np.linalg.solve(k[24:, 24:], k[24:, :24])
    strains = np.array([_brick_strains(h, p) for p in points])
    return law @ (strains[..., :24] + strains[..., 24:] @ modes)


# -- the kernels ----------------------------------------------------------------------------------
#
# A matrix holds the 27 blocks of 3 x 3 that couple a node with its neighbours: (n, 27, 3, 3),
# the neighbour (di, dj, dk) at 9 (di + 1) + 3 (dj + 1) + dk + 1. The nodes are in the order of
# the C arrays of shape (nx + 1, ny + 1, nz + 1).


@njit(cache=True, parallel=True)
def _assemble_scaled(shape, scale, element, free, out):
    """The matrix of the elements ``scale[e] element``, the held components left out."""
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                node = i * sx + j * sy + k
                out[node] = 0.0
                for a in range(8):  # the node is the corner a of the element
                    ei, ej, ek = i - (a >> 2), j - ((a >> 1) & 1), k - (a & 1)
                    if ei < 0 or ej < 0 or ek < 0 or ei >= nx or ej >= ny or ek >= nz:
                        continue
                    s = scale[(ei * ny + ej) * nz + ek]
                    if s == 0.0:
                        continue
                    for b in range(8):
                        di = (b >> 2) - (a >> 2)
                        dj = ((b >> 1) & 1) - ((a >> 1) & 1)
                        dk = (b & 1) - (a & 1)
                        other = node + di * sx + dj * sy + dk
                        m = 9 * (di + 1) + 3 * (dj + 1) + dk + 1
                        for p in range(3):
                            if free[node, p]:
                                for q in range(3):
                                    if free[other, q]:
                                        out[node, m, p, q] += s * element[3 * a + p, 3 * b + q]


@njit(cache=True, parallel=True)
def _assemble_elements(shape, elements, out):
    """The matrix of elements given one by one (n, 24, 24)."""
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                node = i * sx + j * sy + k
                out[node] = 0.0
                for a in range(8):
                    ei, ej, ek = i - (a >> 2), j - ((a >> 1) & 1), k - (a & 1)
                    if ei < 0 or ej < 0 or ek < 0 or ei >= nx or ej >= ny or ek >= nz:
                        continue
                    e = (ei * ny + ej) * nz + ek
                    for b in range(8):
                        di = (b >> 2) - (a >> 2)
                        dj = ((b >> 1) & 1) - ((a >> 1) & 1)
                        dk = (b & 1) - (a & 1)
                        m = 9 * (di + 1) + 3 * (dj + 1) + dk + 1
                        for p in range(3):
                            for q in range(3):
                                out[node, m, p, q] += elements[e, 3 * a + p, 3 * b + q]


@njit(cache=True)
def _project(ke, weights, out):
    """``out += Wᵀ ke W``, ``W`` (8 x 8) between the nodes, the same for each component."""
    half = np.zeros((24, 24))
    for a in range(8):
        for c in range(8):
            w = weights[a, c]
            if w != 0.0:
                for p in range(3):
                    for q in range(24):
                        half[3 * c + p, q] += w * ke[3 * a + p, q]
    for b in range(8):
        for c in range(8):
            w = weights[b, c]
            if w != 0.0:
                for p in range(24):
                    for q in range(3):
                        out[p, 3 * c + q] += w * half[p, 3 * b + q]


@njit(cache=True, parallel=True)
def _coarsen_scaled(shape, scale, element, free, projected, weights, out):
    """The elements of the first coarse level from those of the grid, ``scale[e] element``:
    ``projected`` (8, 24, 24) are those of a child whose nodes are free."""
    nx, ny, nz = shape
    mx, my, mz = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    for i in prange(mx):
        held = np.zeros((24, 24))
        for j in range(my):
            for k in range(mz):
                target = out[(i * my + j) * mz + k]
                target[:] = 0.0
                for c in range(8):
                    ei, ej, ek = 2 * i + (c >> 2), 2 * j + ((c >> 1) & 1), 2 * k + (c & 1)
                    if ei >= nx or ej >= ny or ek >= nz:
                        continue
                    s = scale[(ei * ny + ej) * nz + ek]
                    if s == 0.0:
                        continue
                    first = ei * sx + ej * sy + ek
                    whole = True
                    for a in range(8):
                        node = first + (a >> 2) * sx + ((a >> 1) & 1) * sy + (a & 1)
                        if not (free[node, 0] and free[node, 1] and free[node, 2]):
                            whole = False
                    if whole:
                        for p in range(24):
                            for q in range(24):
                                target[p, q] += s * projected[c, p, q]
                        continue
                    for a in range(8):
                        na = first + (a >> 2) * sx + ((a >> 1) & 1) * sy + (a & 1)
                        for b in range(8):
                            nb = first + (b >> 2) * sx + ((b >> 1) & 1) * sy + (b & 1)
                            for p in range(3):
                                for q in range(3):
                                    held[3 * a + p, 3 * b + q] = (
                                        s * element[3 * a + p, 3 * b + q]
                                        if free[na, p] and free[nb, q] else 0.0)  # fmt: skip
                    _project(held, weights[c], target)


@njit(cache=True, parallel=True)
def _coarsen(shape, elements, weights, out):
    """The elements of a level from those of the level above it."""
    nx, ny, nz = shape
    mx, my, mz = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
    for i in prange(mx):
        for j in range(my):
            for k in range(mz):
                target = out[(i * my + j) * mz + k]
                target[:] = 0.0
                for c in range(8):
                    ei, ej, ek = 2 * i + (c >> 2), 2 * j + ((c >> 1) & 1), 2 * k + (c & 1)
                    if ei < nx and ej < ny and ek < nz:
                        _project(elements[(ei * ny + ej) * nz + ek], weights[c], target)


@njit(cache=True, parallel=True)
def _diagonal(matrix, out):
    """The inverses of the diagonal blocks; the components without stiffness left at zero."""
    for n in prange(len(matrix)):
        a = matrix[n, 13]
        m = np.empty((3, 3))
        for p in range(3):
            for q in range(3):
                m[p, q] = a[p, q]
            if a[p, p] <= 0.0:
                m[p, p] = 1.0
        d = (m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
             - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
             + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]))  # fmt: skip
        inv = out[n]
        for p in range(3):
            for q in range(3):
                r0, r1, c0, c1 = (q + 1) % 3, (q + 2) % 3, (p + 1) % 3, (p + 2) % 3
                inv[p, q] = (m[r0, c0] * m[r1, c1] - m[r0, c1] * m[r1, c0]) / d
        for p in range(3):
            if a[p, p] <= 0.0:
                inv[p, :] = 0.0
                inv[:, p] = 0.0


@njit(cache=True, inline="always")
def _row(shape, matrix, x, i, j, k, node):
    """The row of a node times ``x`` (n, 3)."""
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    s0 = s1 = s2 = 0.0
    for di in range(-1 if i > 0 else 0, 2 if i < nx else 1):
        for dj in range(-1 if j > 0 else 0, 2 if j < ny else 1):
            m = 9 * (di + 1) + 3 * (dj + 1) + 1
            other = node + di * sx + dj * sy
            for dk in range(-1 if k > 0 else 0, 2 if k < nz else 1):
                n, c = m + dk, other + dk
                x0, x1, x2 = x[c, 0], x[c, 1], x[c, 2]
                s0 += (matrix[node, n, 0, 0] * x0 + matrix[node, n, 0, 1] * x1
                       + matrix[node, n, 0, 2] * x2)  # fmt: skip
                s1 += (matrix[node, n, 1, 0] * x0 + matrix[node, n, 1, 1] * x1
                       + matrix[node, n, 1, 2] * x2)  # fmt: skip
                s2 += (matrix[node, n, 2, 0] * x0 + matrix[node, n, 2, 1] * x1
                       + matrix[node, n, 2, 2] * x2)  # fmt: skip
    return s0, s1, s2


@njit(cache=True, parallel=True)
def _multiply(shape, matrix, x, out):
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                node = i * sx + j * sy + k
                out[node, 0], out[node, 1], out[node, 2] = _row(shape, matrix, x, i, j, k, node)


@njit(cache=True, parallel=True)
def _relax(shape, matrix, inverse, x, b, forward):
    """A sweep of Gauss-Seidel by nodes, in eight colours whose nodes are not coupled."""
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    for step in range(8):
        colour = step if forward else 7 - step
        ci, cj, ck = colour >> 2, (colour >> 1) & 1, colour & 1
        for half in prange((nx + 2 - ci) // 2):
            i = 2 * half + ci
            for j in range(cj, ny + 1, 2):
                for k in range(ck, nz + 1, 2):
                    node = i * sx + j * sy + k
                    if (inverse[node, 0, 0] == 0.0 and inverse[node, 1, 1] == 0.0
                            and inverse[node, 2, 2] == 0.0):  # fmt: skip
                        continue
                    s0, s1, s2 = _row(shape, matrix, x, i, j, k, node)
                    r0, r1, r2 = b[node, 0] - s0, b[node, 1] - s1, b[node, 2] - s2
                    for p in range(3):
                        x[node, p] += (inverse[node, p, 0] * r0 + inverse[node, p, 1] * r1
                                       + inverse[node, p, 2] * r2)  # fmt: skip


@njit(cache=True, parallel=True)
def _prolong(shape, coarse, out):
    """``out += P coarse``, trilinear."""
    nx, ny, nz = shape
    my, mz = (ny + 1) // 2, (nz + 1) // 2
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    ty, tx = mz + 1, (my + 1) * (mz + 1)
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                node = i * sx + j * sy + k
                first = (i // 2) * tx + (j // 2) * ty + k // 2
                w = 1.0 / ((1 + i % 2) * (1 + j % 2) * (1 + k % 2))
                for di in range(1 + i % 2):
                    for dj in range(1 + j % 2):
                        for dk in range(1 + k % 2):
                            other = first + di * tx + dj * ty + dk
                            for p in range(3):
                                out[node, p] += w * coarse[other, p]


@njit(cache=True, parallel=True)
def _restrict(shape, fine, out):
    """``out = Pᵀ fine``."""
    nx, ny, nz = shape
    mx, my, mz = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    ty, tx = mz + 1, (my + 1) * (mz + 1)
    for i in prange(mx + 1):
        for j in range(my + 1):
            for k in range(mz + 1):
                s0 = s1 = s2 = 0.0
                for fi in range(max(2 * i - 1, 0), min(2 * i + 1, nx) + 1):
                    for fj in range(max(2 * j - 1, 0), min(2 * j + 1, ny) + 1):
                        for fk in range(max(2 * k - 1, 0), min(2 * k + 1, nz) + 1):
                            w = 1.0 / ((1 + fi % 2) * (1 + fj % 2) * (1 + fk % 2))
                            node = fi * sx + fj * sy + fk
                            s0 += w * fine[node, 0]
                            s1 += w * fine[node, 1]
                            s2 += w * fine[node, 2]
                node = i * tx + j * ty + k
                out[node, 0], out[node, 1], out[node, 2] = s0, s1, s2


@njit(cache=True, parallel=True)
def _energies(shape, element, u, v, out):
    """``u_eᵀ K0 v_e`` of every element, summed over the columns (n, 3, m)."""
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    m = u.shape[2]
    for i in prange(nx):
        a, b = np.empty(24), np.empty(24)
        for j in range(ny):
            for k in range(nz):
                first = i * sx + j * sy + k
                for c in range(m):
                    for n in range(8):
                        node = first + (n >> 2) * sx + ((n >> 1) & 1) * sy + (n & 1)
                        for p in range(3):
                            a[3 * n + p] = u[node, p, c]
                            b[3 * n + p] = v[node, p, c]
                    total = 0.0
                    for p in range(24):
                        s = 0.0
                        for q in range(24):
                            s += element[p, q] * b[q]
                        total += a[p] * s
                    out[(i * ny + j) * nz + k, c] = total


@njit(cache=True)
def _dense(shape, matrix, out):
    """A matrix (3n x 3n) from its blocks."""
    nx, ny, nz = shape
    sy, sx = nz + 1, (ny + 1) * (nz + 1)
    for node in range(len(matrix)):
        i, j, k = node // sx, node // sy % (ny + 1), node % sy
        for m in range(27):
            di, dj, dk = m // 9 - 1, m // 3 % 3 - 1, m % 3 - 1
            if 0 <= i + di <= nx and 0 <= j + dj <= ny and 0 <= k + dk <= nz:
                other = node + di * sx + dj * sy + dk
                for p in range(3):
                    for q in range(3):
                        out[3 * node + p, 3 * other + q] = matrix[node, m, p, q]


#: The kernels of the cycle, on threads and on one (for the levels of few nodes, where to wake
#: the threads takes longer than the work)
_CYCLE = {
    True: (_relax, _multiply, _restrict, _prolong),
    False: tuple(njit(cache=True)(f.py_func) for f in (_relax, _multiply, _restrict, _prolong)),
}


def _child_weights() -> np.ndarray:
    """The interpolation of the nodes of each of the eight children of an element from its
    corners (8, 8, 8)."""
    out = np.empty((8, 8, 8))
    for c, place in enumerate(CORNERS):
        x = 0.5 * (place + CORNERS)  # the nodes of the child, in the element of unit edges
        out[c] = np.prod(np.where(CORNERS[None] == 1, x[:, None], 1.0 - x[:, None]), axis=2)
    return out


# -- the solver -----------------------------------------------------------------------------------


class GridStiffness:
    """The stiffness of a grid of ``shape`` (nx, ny, nz) elements whose matrices are ``element``
    (24 x 24, :func:`brick_stiffness`) times a factor of their own (:meth:`update`), with the
    components of the displacements of its nodes ``held`` (n x 3) at zero (see the module). The
    vectors are n x 3, or n x 3 x m for m of them."""

    def __init__(self, shape, element, held):
        self.shape = tuple(int(n) for n in shape)
        self.element = np.ascontiguousarray(element, dtype=float)
        nodes = int(np.prod(np.array(self.shape) + 1))
        self.free = ~np.asarray(held, dtype=bool).reshape(nodes, 3)
        self.n_nodes, self.n_elements = nodes, int(np.prod(self.shape))
        self._weights = _child_weights()
        self._projected = np.zeros((8, 24, 24))
        for c in range(8):
            _project(self.element, self._weights[c], self._projected[c])
        self.shapes = [self.shape]
        while 3 * np.prod(np.array(self.shapes[-1]) + 1) > COARSEST and max(self.shapes[-1]) > 2:
            self.shapes.append(tuple((n + 1) // 2 for n in self.shapes[-1]))
        self.matrices = [np.zeros((int(np.prod(np.array(s) + 1)), 27, 3, 3)) for s in self.shapes]
        self.inverses = [np.zeros((len(a), 3, 3)) for a in self.matrices]
        self._elements = [np.zeros((int(np.prod(s)), 24, 24)) for s in self.shapes[1:]]
        self._coarsest = None
        #: The iterations of the last solution
        self.iterations = 0

    @cached_property
    def _open(self) -> np.ndarray:
        """Which of the 24 components of each element are free (n x 24)."""
        n = np.array(self.shape) + 1
        cells = np.stack(np.unravel_index(np.arange(self.n_elements), self.shape), axis=1)
        nodes = (cells[:, None, :] + CORNERS.astype(int)) @ np.array([n[1] * n[2], n[2], 1])
        return self.free[nodes].reshape(self.n_elements, 24)

    def update(self, scale) -> GridStiffness:
        """The factors of the elements (0: no element there), or their own matrices (n x 24 x 24),
        and the levels made again."""
        scale = np.ascontiguousarray(scale, dtype=float)
        own = scale.ndim == 3
        if scale.shape != (self.n_elements, 24, 24) and (own or scale.size != self.n_elements):
            raise ValueError(f"scale: {self.n_elements} values, or matrices of 24 x 24")
        if own:
            held = ~self._open
            scale = np.where(held[:, :, None] | held[:, None, :], 0.0, scale)
            _assemble_elements(self.shape, scale, self.matrices[0])
        else:
            scale = scale.ravel()
            _assemble_scaled(self.shape, scale, self.element, self.free, self.matrices[0])
        for level in range(1, len(self.shapes)):
            out = self._elements[level - 1]
            if level == 1 and own:
                _coarsen(self.shape, scale, self._weights, out)
            elif level == 1:
                _coarsen_scaled(self.shape, scale, self.element, self.free, self._projected,
                                self._weights, out)  # fmt: skip
            else:
                _coarsen(self.shapes[level - 1], self._elements[level - 2], self._weights, out)
            _assemble_elements(self.shapes[level], out, self.matrices[level])
        for matrix, inverse in zip(self.matrices, self.inverses, strict=True):
            _diagonal(matrix, inverse)
        self._coarsest = self._factorize()
        return self

    @without_blas_threads  # (small: they would wait for one another)
    def _factorize(self) -> np.ndarray:
        """The inverse of the matrix of the last level, on its stiff motions."""
        n = 3 * len(self.matrices[-1])
        dense = np.zeros((n, n))
        _dense(self.shapes[-1], self.matrices[-1], dense)
        values, vectors = np.linalg.eigh(0.5 * (dense + dense.T))
        kept = values > 1e-12 * values[-1]
        return (vectors[:, kept] / values[kept]) @ vectors[:, kept].T

    def product(self, x) -> np.ndarray:
        """``K x``."""
        x = np.asarray(x, dtype=float)
        out = np.empty_like(x)
        if x.ndim == 2:
            _multiply(self.shape, self.matrices[0], np.ascontiguousarray(x), out)
            return out
        for c in range(x.shape[2]):
            out[..., c] = self.product(np.ascontiguousarray(x[..., c]))
        return out

    def _cycle(self, level: int, b: np.ndarray) -> np.ndarray:
        if level == len(self.shapes) - 1:
            return (self._coarsest @ b.ravel()).reshape(b.shape)
        shape, matrix, inverse = self.shapes[level], self.matrices[level], self.inverses[level]
        relax, multiply, restrict, prolong = _CYCLE[len(b) > SERIAL]
        x = np.zeros_like(b)
        relax(shape, matrix, inverse, x, b, True)
        rest = np.empty_like(b)
        multiply(shape, matrix, x, rest)
        rest = b - rest
        if level == 0:
            rest[~self.free] = 0.0
        coarse = np.empty((len(self.matrices[level + 1]), 3))
        restrict(shape, rest, coarse)
        step = np.zeros_like(b)
        prolong(shape, self._cycle(level + 1, coarse), step)
        if level == 0:
            step[~self.free] = 0.0
        x += step
        relax(shape, matrix, inverse, x, b, False)
        return x

    def precondition(self, r) -> np.ndarray:
        """A cycle of the multigrid on a residual."""
        r = np.asarray(r, dtype=float)
        if r.ndim == 2:
            return self._cycle(0, np.where(self.free, r, 0.0))
        return np.stack([self.precondition(r[..., c]) for c in range(r.shape[2])], axis=2)

    @without_blas_threads
    def solve(self, b, start=None, *, tolerance: float = 1e-8, maxiter: int = 1000) -> np.ndarray:
        """``K x = b`` to a relative residual ``tolerance``, from ``start``."""
        b = np.where(self.free, np.asarray(b, dtype=float), 0.0)
        x = np.zeros_like(b) if start is None else np.where(self.free, start, 0.0)
        r = b - self.product(x)
        size = float(np.linalg.norm(b))
        self.iterations = 0
        p, old, best, kept, since = None, 0.0, np.inf, x, 0
        while True:
            error = float(np.linalg.norm(r))
            if error <= tolerance * size:
                return x
            if error < 0.9 * best:
                best, kept, since = error, x.copy(), 0
            since += 1
            patience = STALLED if best <= ACCEPTED * size else UNSETTLED
            if since > patience or self.iterations >= maxiter or not np.isfinite(error):
                break
            z = self.precondition(r)
            new = float(np.vdot(r, z))
            p = z if p is None else z + new / old * p
            q = self.product(p)
            step = new / float(np.vdot(p, q))
            x += step * p
            r -= step * q
            old = new
            self.iterations += 1
        if best > ACCEPTED * size:
            raise RuntimeError(
                f"the multigrid stopped at a relative residual of {best / size:.2e} after "
                f"{self.iterations} iterations: is the part held?"
            )
        log.info("the multigrid stopped at a relative residual of %.1e, the round-off (tolerance "
                 "%.1e)", best / size, tolerance)  # fmt: skip
        return kept

    def energies(self, u, v=None) -> np.ndarray:
        """``u_eᵀ K0 v_e`` of every element, for a factor of 1 (n, or n x m)."""
        u = np.asarray(u, dtype=float)
        v = u if v is None else np.asarray(v, dtype=float)
        columns = u.ndim == 3
        if not columns:
            u, v = u[..., None], v[..., None]
        out = np.empty((self.n_elements, u.shape[2]))
        _energies(self.shape, self.element, np.ascontiguousarray(u), np.ascontiguousarray(v), out)
        return out if columns else out[:, 0]
