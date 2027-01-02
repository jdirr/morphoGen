"""The exact stiffness of struts that bear an axial force, one element each, and whether a
frame of them is stable at a given load (theory notes §462).

**A strut under an axial force.** The transverse motion of a uniform beam of length ``L``
under an axial force ``N = -P`` (Timoshenko's beam, the force acting on the slope of the
deflection: Engesser's column) has a closed form: trigonometric in compression, hyperbolic
in tension. Its end forces are linear in the motion of its ends, by the *stability
functions* (Livesley & Chandler 1956): with ``s = 1 / (1 - P / κGA)``, ``k² = s P / EI``,
``α = k L`` and ``D = 2 s (1 - cos α) - α sin α``,

    shear   EI k³ sin α / (s D)        (the transverse force of a unit relative deflection)
    couple  EI k² (1 - cos α) / D      (that of a unit rotation of an end)
    near    EI k (s sin α - α cos α) / D     (the moment at the end that turns)
    far     EI k (α - s sin α) / D           (the moment at the other end)

(``12 EI / L³``, ``6 EI / L²``, ``4 EI / L`` and ``2 EI / L`` for a slender beam without
axial force; ``κGA`` infinite: Euler and Bernoulli's beam). The stretch and the twist keep
``EA / L`` and ``(GJ + N I_p / A) / L``. No strut is cut into elements: the matrix is that
of infinitely many.

A circular section bends alike in every plane, so that these six numbers
(:data:`TERMS`) give the matrix of a strut in the global axes without local ones: with
``e`` its unit vector, ``Δ`` the deflection of its second end relative to its first across
``e`` and ``t = θ × e`` the slopes that the rotations of its ends impose, the transverse
force on its second end is ``shear Δ - couple (t₁ + t₂)`` and the moments at its ends
``near t₁ + far t₂ - couple Δ`` and ``far t₁ + near t₂ - couple Δ``.

**Stability at a load.** The frame under the axial forces ``λ N`` is stable when no motion
lowers its energy. Its struts eliminated between their joints, that holds exactly when
(Wittrick & Williams 1971)

* no strut would buckle with its two ends clamped: ``λ P < P_c / (1 + P_c / κGA)``, ``P_c =
  4 π² EI / L²`` (:func:`clamped_load`);
* and the stiffness of the joints at that load, ``K(λ N)``, is positive definite: it has a
  Cholesky factorization.

One factorization thus tells whether a frame bears a load with a given margin, without an
eigenvalue problem; :class:`StrutAssembly` numbers the joints for a narrow band, in which
it takes some milliseconds for a thousand struts.

**Which load cases matter.** The forces of the struts are linear in the loads. The set of
the loads under which a frame is stable is then convex, as are those under which a stress or
a displacement keeps its limit, for the frame whole or damaged: a load case that is a
convex combination of others and of no load at all cannot be the worst.
:func:`governing_cases` finds the cases that remain.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from numba import njit
from scipy.optimize import nnls
from scipy.sparse.csgraph import reverse_cuthill_mckee

#: The six numbers of the stiffness of a strut (see the module): its stretch, its twist,
#: and the four stability functions of its bending
TERMS = ("stretch", "twist", "shear", "couple", "near", "far")
#: The angle ``α`` below which the stability functions are taken from their expansion to
#: the first order in the force (they agree to 1e-8 there)
SMALL = 0.05
#: The half-bandwidth above which a stiffness is factorized as a sparse matrix, not a band
WIDE = 1500
#: The distance of a load case to the others' convex hull, relative to the largest load,
#: within which it is taken to lie in it
HULL = 1e-9


def clamped_load(length, bending, shear=None) -> np.ndarray:
    """The compression under which struts of ``length`` buckle with both ends clamped:
    ``P_c = 4 π² EI / L²``, with the compliance in shear ``P_c / (1 + P_c / κGA)``
    (Engesser); ``bending`` = ``EI``, ``shear`` = ``κGA`` (None: infinite)."""
    p = 4.0 * np.pi**2 * np.asarray(bending) / np.asarray(length, dtype=float) ** 2
    return p if shear is None else p / (1.0 + p / np.asarray(shear))


def pinned_load(length, bending, shear=None) -> np.ndarray:
    """Euler's load of struts with both ends free to turn: ``P_E = π² EI / L²``, with the
    compliance in shear ``P_E / (1 + P_E / κGA)``."""
    p = np.pi**2 * np.asarray(bending) / np.asarray(length, dtype=float) ** 2
    return p if shear is None else p / (1.0 + p / np.asarray(shear))


def strut_terms(length, axial, bending, torsion, shear=None, force=None, polar=None) -> np.ndarray:
    """The six numbers :data:`TERMS` of the stiffness of struts (m x 6): ``axial`` =
    ``EA``, ``bending`` = ``EI``, ``torsion`` = ``GJ``, ``shear`` = ``κGA`` (None: Euler
    and Bernoulli's beams), under the axial forces ``force`` (positive in tension; None:
    none), with ``polar`` = ``I_p / A``. Complex sections and forces give the derivatives by
    a complex step. Exact up to the load that buckles a strut clamped at both ends
    (:func:`clamped_load`), and past it between its poles."""
    length = np.asarray(length, dtype=float)
    ea, ei, gj = np.asarray(axial), np.asarray(bending), np.asarray(torsion)
    n = np.zeros(length.shape) if force is None else np.asarray(force)
    ga = None if shear is None else np.asarray(shear)
    kind = np.result_type(ea, ei, gj, n, *(() if ga is None else (ga,)), float)
    if length.ndim == 1 and not np.issubdtype(kind, np.complexfloating):
        m = length.shape
        return _real_terms(
            length, *(np.broadcast_to(np.asarray(v, dtype=float), m) for v in (ea, ei, gj)),
            np.broadcast_to(np.inf if ga is None else np.asarray(ga, dtype=float), m),
            np.broadcast_to(np.asarray(n, dtype=float), m),
            np.broadcast_to(0.0 if polar is None else np.asarray(polar, dtype=float), m),
        )  # fmt: skip
    out = np.empty((*length.shape, 6), dtype=kind)
    out[..., 0] = ea / length
    out[..., 1] = (gj + (0.0 if polar is None else n * np.asarray(polar))) / length
    # the first order in the force: the elastic and the consistent geometric stiffness
    phi = np.zeros(length.shape) if ga is None else 12.0 * ei / (ga * length**2)
    b = ei / (length**3 * (1.0 + phi))
    g = n / (30.0 * length * (1.0 + phi) ** 2)
    out[..., 2] = 12.0 * b + g * (36.0 + 60.0 * phi + 30.0 * phi**2)
    out[..., 3] = (6.0 * b + 3.0 * g) * length
    out[..., 4] = ((4.0 + phi) * b + g * (4.0 + 5.0 * phi + 2.5 * phi**2)) * length**2
    out[..., 5] = ((2.0 - phi) * b - g * (1.0 + 5.0 * phi + 2.5 * phi**2)) * length**2
    if force is None:
        return out
    real = np.real(n)
    for sign in (-1.0, 1.0):  # compression, then tension
        big = sign * real * length**2 > SMALL**2 * np.real(ei)
        if not np.any(big):
            continue
        p, l_, e = sign * n[big], length[big], np.broadcast_to(ei, n.shape)[big]
        s = 1.0
        if ga is not None:
            s = 1.0 / (1.0 + sign * p / np.broadcast_to(ga, n.shape)[big])
        k = np.sqrt(s * p / e)
        a = k * l_
        if sign < 0:
            sin, cos = np.sin(a), np.cos(a)
            d = 2.0 * s * (1.0 - cos) - a * sin
            couple, near, far = 1.0 - cos, s * sin - a * cos, a - s * sin
        else:
            # divided by cosh α, which overflows in a slender tie
            sin, cos = np.tanh(a), 1.0 / np.cosh(a)
            d = 2.0 * s * (cos - 1.0) + a * sin
            couple, near, far = 1.0 - cos, a - s * sin, s * sin - a * cos
        out[big, 2] = e * k**3 * sin / (s * d)
        out[big, 3] = e * k**2 * couple / d
        out[big, 4] = e * k * near / d
        out[big, 5] = e * k * far / d
    return out


@njit(cache=True, nogil=True, error_model="numpy")
def _real_terms(length, axial, bending, torsion, shear, force, polar):
    """:func:`strut_terms` in real numbers (``shear`` infinite: Euler and Bernoulli's beam)."""
    out = np.empty((len(length), 6))
    for m in range(len(length)):
        le, ei, n = length[m], bending[m], force[m]
        out[m, 0] = axial[m] / le
        out[m, 1] = (torsion[m] + n * polar[m]) / le
        if abs(n) * le * le <= SMALL * SMALL * ei:
            phi = 12.0 * ei / (shear[m] * le * le)
            b = ei / (le**3 * (1.0 + phi))
            g = n / (30.0 * le * (1.0 + phi) ** 2)
            out[m, 2] = 12.0 * b + g * (36.0 + 60.0 * phi + 30.0 * phi * phi)
            out[m, 3] = (6.0 * b + 3.0 * g) * le
            out[m, 4] = ((4.0 + phi) * b + g * (4.0 + 5.0 * phi + 2.5 * phi * phi)) * le * le
            out[m, 5] = ((2.0 - phi) * b - g * (1.0 + 5.0 * phi + 2.5 * phi * phi)) * le * le
            continue
        s = 1.0 / (1.0 + n / shear[m])
        k = np.sqrt(s * abs(n) / ei)
        a = k * le
        if n < 0:
            sin, cos = np.sin(a), np.cos(a)
            d = 2.0 * s * (1.0 - cos) - a * sin
            couple, near, far = 1.0 - cos, s * sin - a * cos, a - s * sin
        else:  # divided by cosh α, which overflows in a slender tie
            sin, cos = np.tanh(a), 1.0 / np.cosh(a)
            d = 2.0 * s * (cos - 1.0) + a * sin
            couple, near, far = 1.0 - cos, a - s * sin, s * sin - a * cos
        out[m, 2] = ei * k**3 * sin / (s * d)
        out[m, 3] = ei * k * k * couple / d
        out[m, 4] = ei * k * near / d
        out[m, 5] = ei * k * far / d
    return out


@njit(cache=True, nogil=True)
def _block(block, e, terms):
    """The stiffness of one strut (12 x 12, global axes) of unit vector ``e``, written in
    ``block``."""
    stretch, twist, shear, couple, near, far = terms
    for i in range(3):
        for j in range(3):
            ee = e[i] * e[j]
            across = (1.0 if i == j else 0.0) - ee
            uu = stretch * ee + shear * across
            block[i, j] = block[6 + i, 6 + j] = uu
            block[i, 6 + j] = block[6 + i, j] = -uu
            block[3 + i, 3 + j] = block[9 + i, 9 + j] = near * across + twist * ee
            block[3 + i, 9 + j] = block[9 + i, 3 + j] = far * across - twist * ee
    # the force on the first end of the rotations: couple (θ x e)
    skew = ((0.0, e[2], -e[1]), (-e[2], 0.0, e[0]), (e[1], -e[0], 0.0))
    for i in range(3):
        for j in range(3):
            c = couple * skew[i][j]
            block[i, 3 + j] = block[i, 9 + j] = c
            block[6 + i, 3 + j] = block[6 + i, 9 + j] = -c
            block[3 + j, i] = block[9 + j, i] = c
            block[3 + j, 6 + i] = block[9 + j, 6 + i] = -c


@njit(cache=True, nogil=True)
def _blocks(axes, terms):
    out = np.empty((len(axes), 12, 12))
    for m in range(len(axes)):
        _block(out[m], axes[m], terms[m])
    return out


@njit(cache=True, nogil=True)
def _fill_band(band, width, place, first, second, axes, terms, keep):
    """Add the struts ``keep`` to the upper band of the stiffness (``band[width + i - j,
    j]`` its entry ``i <= j``); ``place`` (n x 6) the row of each dof, -1 when held."""
    block = np.empty((12, 12))
    rows = np.empty(12, np.int64)
    for m in range(len(first)):
        if not keep[m]:
            continue
        _block(block, axes[m], terms[m])
        for i in range(6):
            rows[i] = place[first[m], i]
            rows[6 + i] = place[second[m], i]
        for i in range(12):
            r = rows[i]
            if r < 0:
                continue
            for j in range(12):
                c = rows[j]
                if c >= r:
                    band[width + r - c, c] += block[i, j]


class StrutAssembly:
    """The joints and the struts of a frame (``nodes`` n x 3, ``struts`` m x 2), its ``free``
    degrees of freedom (a mask n x 6: ``x y z rx ry rz``), numbered along the frame for a
    narrow band, and what the six numbers of each strut (:func:`strut_terms`) give: the
    stiffness, its factors, the forces at the ends of the struts and the derivatives of
    the energies."""

    def __init__(self, nodes, struts, free):
        self.nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
        self.struts = np.asarray(struts, dtype=np.int64).reshape(-1, 2)
        vectors = self.nodes[self.struts[:, 1]] - self.nodes[self.struts[:, 0]]
        self.lengths = np.linalg.norm(vectors, axis=1)
        if np.any(self.lengths <= 0):
            raise ValueError("a strut of zero length")
        self.axes = vectors / self.lengths[:, None]
        n = len(self.nodes)
        free = np.array(free, dtype=bool).reshape(n, 6)
        used = np.zeros(n, dtype=bool)
        used[self.struts.ravel()] = True
        self.free = free & used[:, None]
        i, j = self.struts.T
        graph = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        order = reverse_cuthill_mckee((graph + graph.T).tocsr(), symmetric_mode=True)
        rows = (6 * order[:, None] + np.arange(6)).ravel()
        rows = rows[self.free.ravel()[rows]]
        #: The degrees of freedom (``6 node + component``) in the order of the rows
        self.dofs = rows
        place = np.full(6 * n, -1, dtype=np.int64)
        place[rows] = np.arange(len(rows))
        #: The row of each degree of freedom (n x 6), -1 when held
        self.place = place.reshape(n, 6)
        high = np.where(self.place >= 0, self.place, -1).max(axis=1)
        low = np.where(self.place >= 0, self.place, len(rows)).min(axis=1)
        top = np.maximum(high[i], high[j])
        bottom = np.minimum(low[i], low[j])
        #: The half-bandwidth of the stiffness
        self.width = int(np.max(np.maximum(top - bottom, 0), initial=0))

    @property
    def size(self) -> int:
        """The number of free degrees of freedom."""
        return len(self.dofs)

    def band(self, terms, keep=None, held=None) -> np.ndarray:
        """The upper band of the stiffness of the struts ``keep`` (a mask; all by default),
        the joints ``held`` (a mask) left out: ones on their diagonal."""
        out = np.zeros((self.width + 1, self.size))
        mask = np.ones(len(self.struts), dtype=bool) if keep is None else np.asarray(keep)
        _fill_band(
            out, self.width, self.place, self.struts[:, 0], self.struts[:, 1], self.axes,
            np.ascontiguousarray(terms, dtype=float), mask,
        )  # fmt: skip
        if held is not None:
            rows = self.place[np.asarray(held, dtype=bool)].ravel()
            out[self.width, rows[rows >= 0]] = 1.0
        return out

    def matrix(self, terms, keep=None, held=None) -> sp.csc_matrix:
        """The same stiffness as a sparse matrix (both triangles)."""
        band = self.band(terms, keep, held)
        n = self.size
        offsets = self.width - np.arange(self.width + 1)
        upper = sp.dia_matrix((band, offsets), shape=(n, n)).tocsc()
        upper.eliminate_zeros()
        return (upper + sp.triu(upper, 1).T).tocsc()

    def blocks(self, terms, struts=None) -> np.ndarray:
        """The stiffness matrices of ``struts`` (indices; all by default) in the global axes
        (k x 12 x 12, the six components of the first end, then of the second)."""
        which = slice(None) if struts is None else struts
        return _blocks(self.axes[which], np.ascontiguousarray(terms[which], dtype=float))

    def factorize(self, terms, keep=None, held=None):
        """The Cholesky factors of the stiffness, a :class:`BandFactors` (or the factors of
        a sparse matrix when the band is wider than :data:`WIDE`); None when the stiffness is
        not positive definite."""
        if self.width > WIDE:
            return _sparse_factors(self.matrix(terms, keep, held))
        band = self.band(terms, keep, held)
        diagonal = band[-1].copy()
        try:
            factor = sla.cholesky_banded(band, overwrite_ab=True, check_finite=False)
        except np.linalg.LinAlgError:
            return None
        pivots = factor[-1] ** 2
        if not np.all(np.isfinite(pivots)):
            return None
        return BandFactors(factor, float(np.min(pivots / diagonal, initial=1.0)))

    def loads(self, forces) -> np.ndarray:
        """Nodal forces and moments (..., n, 6) on the rows (..., size)."""
        f = np.asarray(forces, dtype=float)
        return f.reshape(*f.shape[:-2], -1)[..., self.dofs]

    def motion(self, rows) -> np.ndarray:
        """The motion of the joints (..., n, 6) of values on the rows (..., size)."""
        rows = np.asarray(rows)
        out = np.zeros((*rows.shape[:-1], 6 * len(self.nodes)), dtype=rows.dtype)
        out[..., self.dofs] = rows
        return out.reshape(*rows.shape[:-1], len(self.nodes), 6)

    def strains(self, motion) -> tuple[np.ndarray, ...]:
        """What a ``motion`` (..., n, 6) does to the struts: their stretch and their twist
        (..., m), the relative deflection of their ends and the slopes that the rotations of
        both impose (..., m, 3)."""
        u = np.asarray(motion)
        a, b = u[..., self.struts[:, 0], :], u[..., self.struts[:, 1], :]
        d, turn = b[..., :3] - a[..., :3], b[..., 3:] - a[..., 3:]
        stretch = np.einsum("...mi,mi->...m", d, self.axes)
        return (
            stretch,
            np.einsum("...mi,mi->...m", turn, self.axes),
            d - stretch[..., None] * self.axes,
            np.cross(a[..., 3:], self.axes),
            np.cross(b[..., 3:], self.axes),
        )

    def end_forces(self, terms, motion) -> tuple[np.ndarray, ...]:
        """The axial force (positive in tension) and the torque of the struts (..., m) under
        a ``motion`` of the joints, and the magnitudes of the bending moments at their two
        ends."""
        stretch, twist, d, t1, t2 = self.strains(motion)
        c, near, far = (terms[:, i, None] for i in (3, 4, 5))
        m1 = near * t1 + far * t2 - c * d
        m2 = far * t1 + near * t2 - c * d
        return (
            terms[:, 0] * stretch,
            terms[:, 1] * twist,
            np.linalg.norm(m1, axis=-1),
            np.linalg.norm(m2, axis=-1),
        )

    def products(self, left, right) -> np.ndarray:
        """The energies of two motions (..., n, 6) in the struts, number by number (...,
        m, 6): ``leftᵀ K right`` is the sum over the struts of these products with
        their :data:`TERMS`, and its derivative that with the derivatives of the terms."""
        a = self.strains(left)
        b = a if right is left else self.strains(right)
        dot = lambda x, y: np.einsum("...i,...i->...", x, y)  # noqa: E731
        return np.stack(
            [
                a[0] * b[0],
                a[1] * b[1],
                dot(a[2], b[2]),
                -dot(a[2], b[3] + b[4]) - dot(b[2], a[3] + a[4]),
                dot(a[3], b[3]) + dot(a[4], b[4]),
                dot(a[3], b[4]) + dot(a[4], b[3]),
            ],
            axis=-1,
        )

    def energy_forms(self, motions) -> np.ndarray:
        """:meth:`products` of every two of a few ``motions`` (k x n x 6): k x k x m x 6."""
        motions = np.ascontiguousarray(motions, dtype=float)
        return _energy_forms(self.struts, self.axes, motions)

    def spread(self, force, twist, first, second, struts=None) -> np.ndarray:
        """The transpose of :meth:`strains`: the forces and moments at the ends of the struts
        (..., m, 12) whose work in a motion is ``force`` (..., m, 3) times the relative
        displacement of the ends, ``twist`` (..., m) times the twist and ``first`` and
        ``second`` (..., m, 3) times the slopes of the two ends; those of ``struts``
        (indices; all by default)."""
        axes = self.axes if struts is None else self.axes[struts]
        torque = np.asarray(twist)[..., None] * axes
        return np.concatenate(
            [-force, np.cross(axes, first) - torque, force, np.cross(axes, second) + torque],
            axis=-1,
        )

    def gather(self, ends) -> np.ndarray:
        """The sums at the joints (..., n, 6) of the forces at the ends of the struts (...,
        m, 12)."""
        ends = np.asarray(ends)
        n, m = len(self.nodes), len(self.struts)
        flat = ends.reshape(-1, m, 12)
        at = (6 * self.struts[:, :, None] + np.arange(6)).ravel()
        out = np.array([np.bincount(at, f.ravel(), 6 * n) for f in flat])
        return out.reshape(*ends.shape[:-2], n, 6)

    def resisting(self, terms, motion, keep=None) -> np.ndarray:
        """The forces and moments on the joints (..., n, 6) that hold a ``motion``."""
        stretch, twist, d, t1, t2 = self.strains(motion)
        k = terms if keep is None else terms * np.asarray(keep)[:, None]
        force = k[:, 2, None] * d - k[:, 3, None] * (t1 + t2)
        force = force + (k[:, 0] * stretch)[..., None] * self.axes
        m1 = k[:, 4, None] * t1 + k[:, 5, None] * t2 - k[:, 3, None] * d
        m2 = k[:, 5, None] * t1 + k[:, 4, None] * t2 - k[:, 3, None] * d
        return self.gather(self.spread(force, k[:, 1] * twist, m1, m2))

    def sensitivities(self, change, left, right) -> np.ndarray:
        """``leftᵀ dK_s right`` for each pair of motions (k x n x 6 each) and each strut
        (k x m), ``change`` (m x 6) the derivatives of its terms."""
        left = np.ascontiguousarray(left, dtype=float)
        right = np.ascontiguousarray(right, dtype=float)
        return _sensitivities(self.struts, self.axes, np.ascontiguousarray(change), left, right)


@njit(cache=True, nogil=True)
def _strain(u, i, j, e, out):
    """The eleven strains of one strut (:meth:`StrutAssembly.strains`) in ``out``."""
    d0, d1, d2 = u[j, 0] - u[i, 0], u[j, 1] - u[i, 1], u[j, 2] - u[i, 2]
    s = d0 * e[0] + d1 * e[1] + d2 * e[2]
    out[0] = s
    out[1] = (u[j, 3] - u[i, 3]) * e[0] + (u[j, 4] - u[i, 4]) * e[1] + (u[j, 5] - u[i, 5]) * e[2]
    out[2], out[3], out[4] = d0 - s * e[0], d1 - s * e[1], d2 - s * e[2]
    for end, at in ((i, 5), (j, 8)):
        x, y, z = u[end, 3], u[end, 4], u[end, 5]
        out[at] = y * e[2] - z * e[1]
        out[at + 1] = z * e[0] - x * e[2]
        out[at + 2] = x * e[1] - y * e[0]


@njit(cache=True, nogil=True)
def _energy_forms(struts, axes, motions):
    k, m = len(motions), len(struts)
    out = np.empty((k, k, m, 6))
    a = np.empty((k, 11))
    for s in range(m):
        for p in range(k):
            _strain(motions[p], struts[s, 0], struts[s, 1], axes[s], a[p])
        for p in range(k):
            for r in range(p + 1):
                dd = dt = near = far = 0.0
                for q in range(3):
                    d, t1, t2 = a[p, 2 + q], a[p, 5 + q], a[p, 8 + q]
                    e, u1, u2 = a[r, 2 + q], a[r, 5 + q], a[r, 8 + q]
                    dd += d * e
                    dt += d * (u1 + u2) + e * (t1 + t2)
                    near += t1 * u1 + t2 * u2
                    far += t1 * u2 + t2 * u1
                out[p, r, s, 0] = a[p, 0] * a[r, 0]
                out[p, r, s, 1] = a[p, 1] * a[r, 1]
                out[p, r, s, 2], out[p, r, s, 3] = dd, -dt
                out[p, r, s, 4], out[p, r, s, 5] = near, far
                out[r, p, s] = out[p, r, s]
    return out


@njit(cache=True, nogil=True)
def _sensitivities(struts, axes, change, left, right):
    k, m = len(left), len(struts)
    out = np.empty((k, m))
    a, b = np.empty(11), np.empty(11)
    for p in range(k):
        for s in range(m):
            i, j = struts[s]
            _strain(left[p], i, j, axes[s], a)
            _strain(right[p], i, j, axes[s], b)
            c = change[s]
            value = c[0] * a[0] * b[0] + c[1] * a[1] * b[1]
            for q in range(3):
                da, db = a[2 + q], b[2 + q]
                a1, a2, b1, b2 = a[5 + q], a[8 + q], b[5 + q], b[8 + q]
                value += (
                    c[2] * da * db
                    - c[3] * (da * (b1 + b2) + db * (a1 + a2))
                    + c[4] * (a1 * b1 + a2 * b2)
                    + c[5] * (a1 * b2 + a2 * b1)
                )
            out[p, s] = value
    return out


class BandFactors:
    """The Cholesky factors of a band (:meth:`StrutAssembly.factorize`); ``pivot``, the
    least pivot relative to the diagonal: about the rounding errors when the frame is free
    to move."""

    def __init__(self, factor, pivot: float):
        self._factor = factor
        self.pivot = pivot

    def solve(self, rhs) -> np.ndarray:
        """The solution of one right-hand side (size) or of several (size x k)."""
        return sla.cho_solve_banded((self._factor, False), rhs, check_finite=False)


def _sparse_factors(matrix):
    """The factors of a sparse symmetric matrix, None when it is not positive definite."""
    from morphogen._sparse import SymmetricFactors

    try:
        factors = SymmetricFactors(matrix)
        return factors if factors.negative == 0 else None
    except RuntimeError:
        return None


def governing_cases(loads, tolerance: float = HULL) -> np.ndarray:
    """The load cases that can govern (their indices, in order): ``loads`` (cases x
    anything) without those that are convex combinations of the others and of no load
    (see the module), within ``tolerance`` of the largest. What is left has the same
    worst stress, displacement and stability as all the cases."""
    f = np.asarray(loads, dtype=float)
    f = f.reshape(len(f), -1)
    size = float(np.linalg.norm(f, axis=1).max(initial=0.0))
    if not size > 0:
        return np.arange(len(f))
    # the coordinates of the cases in the space they span
    _, s, vt = np.linalg.svd(f / size, full_matrices=False)
    x = (f / size) @ vt[s > 0.01 * tolerance * s[0]].T
    kept = np.ones(len(x), dtype=bool)
    for c in np.argsort(np.linalg.norm(x, axis=1), kind="stable"):  # the lightest first
        others = np.flatnonzero(kept & (np.arange(len(x)) != c))
        # Σ w_k x_k = x_c with weights that sum to one, the last that of no load
        a = np.vstack([np.c_[x[others].T, np.zeros(x.shape[1])], np.ones(len(others) + 1)])
        _, left = nnls(a, np.r_[x[c], 1.0], maxiter=50 * a.shape[1])
        kept[c] = left > tolerance
    return np.flatnonzero(kept)
