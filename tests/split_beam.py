"""A beam split in two arms by a crack whose front has any shape, by finite elements in three
dimensions: an independent algorithm for the fronts between two arms (test_crack_front.py and
test_front_bridges.py).

One arm and half its width, since the plane of the crack and the middle of the beam are planes of
symmetry. Bricks of eight nodes on a grid whose steps vary along each axis, so that their matrices
are products of those of the three axes. Conjugate gradients, preconditioned by the diagonal and by
the part that the eigenvectors of the three axes separate.
"""

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh


def grid(start, stop, first, growth=1.35, most=np.inf):
    """The nodes from ``start`` (left out) to ``stop``, whose steps grow from ``first``."""
    steps, total = [first], abs(stop - start)
    while sum(steps) < total:
        steps.append(min(steps[-1] * growth, most))
    return start + (stop - start) * np.cumsum(steps) / sum(steps)


def _elements(sizes):
    """The matrices of linear elements, of the products of their two functions, of those of their
    slopes, and of a function by a slope."""
    h = np.asarray(sizes, dtype=float)[:, None, None]
    return (h / 6 * np.array([[2, 1], [1, 2]]), np.array([[1, -1], [-1, 1]]) / h,
            np.ones_like(h) / 2 * np.array([[-1, 1], [-1, 1]]))  # fmt: skip


def _joined(x):
    """The same for the nodes ``x`` of an axis."""
    out, i = np.zeros((3, len(x), len(x))), np.arange(len(x) - 1)
    for whole, parts in zip(out, _elements(np.diff(x)), strict=True):
        for a in range(2):
            for b in range(2):
                np.add.at(whole, (i + a, i + b), parts[:, a, b])
    return out


class SplitBeam:
    """The nodes ``x`` of an arm along the beam, whose load is at the first one, ``y`` from the
    plane of the crack and ``z`` from the middle of the beam. The crack is ``wide`` from there, and
    grooves have cut the rest. ``wall``: the last ``z`` is a plane of symmetry as well (a slice of
    a wide beam). Young's modulus is 1."""

    def __init__(self, x, y, z, wide=np.inf, wall=False, poisson=0.37):
        self.axes, self.shape = (x, y, z), (len(x), len(y), len(z))
        self.lame = poisson / (1 + poisson) / (1 - 2 * poisson), 0.5 / (1 + poisson)
        self.crack = z < wide * (1 + 1e-9)
        along, across = (np.r_[np.diff(v), 0] + np.r_[0, np.diff(v)] for v in (x, z[self.crack]))
        self.area = np.zeros((len(x), len(z)))  # (of the nodes of the crack)
        self.area[:, self.crack] = along[:, None] * across / 4
        axes = [_joined(v) for v in self.axes]
        self.matrix = sp.bmat(self._stiffness(axes, lambda *m: sp.kron(
            sp.kron(sp.csr_matrix(m[0]), m[1]), m[2], "csr")), format="csr")  # fmt: skip
        self.free = np.ones((3, *self.shape), dtype=bool)
        self.free[2, :, :, 0] = False
        self.free[2, :, :, -1] = not wall
        self.free[0, -1, 0, 0] = False
        self.modes = []
        for component in range(3):
            vectors, total = [], 0.0
            for i, (mass, stiff, _) in enumerate(axes):
                keep = np.flatnonzero(self.free[2, 0, 0]) if i == component == 2 else slice(None)
                values, some = eigh(stiff[keep][:, keep], mass[keep][:, keep])
                whole = np.zeros((len(mass), len(values)))
                whole[keep] = some
                vectors.append(whole)
                shape = [-1 if i == j else 1 for j in range(3)]
                modulus = self.lame[1] + (i == component) * sum(self.lame)
                total = total + modulus * values.reshape(shape)
            self.modes.append((*vectors, 1 / np.maximum(total, 1e-4)))
        self.u = np.zeros(self.free.shape)

    def _stiffness(self, axes, product):
        """The blocks of the three displacements, from the integrals of the slope along ``i`` of a
        function by the slope along ``j`` of another."""
        lam, mu = self.lame

        def slopes(i, j):
            parts = [mass for mass, _, _ in axes]
            if i == j:
                parts[i] = axes[i][1]
            else:
                parts[i], parts[j] = axes[i][2].swapaxes(-1, -2), axes[j][2]
            return product(*parts)

        s = [[slopes(i, j) for j in range(3)] for i in range(3)]
        same = mu * (s[0][0] + s[1][1] + s[2][2])
        return [[lam * s[a][b] + mu * s[b][a] + (same if a == b else 0 * same) for b in range(3)]
                for a in range(3)]  # fmt: skip

    def soften(self, where, ratio):
        """The bricks ``where`` (an array of booleans) have ``ratio`` times the modulus."""
        chosen = np.nonzero(where)
        axes = [_elements(np.diff(v)[i]) for v, i in zip(self.axes, chosen, strict=True)]
        blocks = np.array(self._stiffness(axes, lambda *m: np.einsum(
            "eab,ecd,efg->eacfbdg", *m).reshape(-1, 8, 8)))  # fmt: skip
        corners = np.indices((2, 2, 2)).reshape(3, 8)
        node = np.ravel_multi_index(
            [i[:, None] + c for i, c in zip(chosen, corners, strict=True)], self.shape
        )
        a, b = np.indices((3, 3))[:, :, :, None, None, None] * int(np.prod(self.shape))
        rows, columns = np.broadcast_arrays(a + node[:, :, None], b + node[:, None, :])
        change = ((ratio - 1) * blocks).ravel(), (rows.ravel(), columns.ravel())
        self.matrix = (self.matrix + sp.csr_matrix(change, shape=self.matrix.shape)).tocsr()

    def _inverse(self, r):
        """The preconditioner."""
        out = 0.6 * r / self.matrix.diagonal().reshape(r.shape)
        for c, (a, b, d, inverse) in enumerate(self.modes):
            t = np.tensordot(a.T, r[c], 1)
            t = (b.T @ t) @ d * inverse
            out[c] += np.tensordot(a, (b @ t) @ d.T, 1)
        return out * self.free

    def open(self, passed, tolerance=1e-7):
        """The area of a crack that has passed the nodes ``passed`` of its plane (an array of
        booleans, ``x`` by ``z``), and the deflection of the arm under a unit force."""
        held = self.free.copy()
        held[1, :, 0] &= passed | ~self.crack
        force, width = np.zeros(held.shape), np.diff(self.axes[2])
        force[1, 0, 0] = (np.r_[width, 0] + np.r_[0, width]) / 2 / width.sum()

        def product(v):
            return (self.matrix @ v.ravel()).reshape(v.shape) * held

        u = self.u * held
        r = force - product(u)
        d = z = self._inverse(r) * held
        rz, first = (r * z).sum(), (force * self._inverse(force)).sum()
        while rz > tolerance**2 * first:
            q = product(d)
            step = rz / (d * q).sum()
            u, r = u + step * d, r - step * q
            z = self._inverse(r) * held
            rz, before = (r * z).sum(), rz
            d = z + rz / before * d
        self.u = u
        return (self.area * passed).sum(), (force * u).sum()
