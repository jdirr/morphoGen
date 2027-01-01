"""Designs of units: the topology optimization of a periodic cell whose design variables
are the units of a microstructure, each kept or removed whole.

The units are those of the morphology the design starts from, its ground set: the
particles of Boolean or Cox models and of packings (spheres), the fibres of fibre networks
(segments; the chain of segments of a curved fibre is one unit), the struts of lattices,
or the grains of tessellations (their cells; a grain of seeds gathers several). Every unit
``i`` has a presence ``x_i`` in [0, 1], projected by a Heaviside function with
continuation, ``y_i = H_beta(x_i)``, and the density of voxel ``e`` is

    rho_e = 1 - prod_i (1 - a_ie y_i)     for units that may overlap (particles, fibres),
    rho_e = sum_i a_ie y_i                for units that tile the cell (grains),

``a_ie`` the fraction of the voxel inside unit ``i`` (sub-sampled, the periodic images of
the units included). For units that overlap, ``rho_e`` is the probability that the voxel
is covered when each unit is kept independently with probability ``y_i``, the coverage of
an independent thinning of the units; for grains it is exact. Both are the coverage of the
units kept when the presences are 0 or 1. The voxels conduct or stiffen as in
:class:`~morphogen.optimization.topology.CellOptimization`, ``eps + (1 - eps) rho_e^p``
times the material of the units (the matrix, or the grains removed, at ``eps``), and

    d rho_e / d y_i = a_ie prod_{j != i} (1 - a_je y_j)     (units that overlap),
    d rho_e / d y_i = a_ie                                   (grains),

carry the derivatives of the objective and of the volume to the presences (method of
moving asymptotes). The design is the units of presence above 1/2, every one whole: a
subset of the ground set, saved as a morphology of the same kind (the spheres and segments
kept; the tessellation with the grains kept in phase 1 and the others in phase 0), whose
tensor the same rule gives (the voxels partly covered conduct as the ``p``-th power of
their coverage, which comes closer to the tensors of finer grids than their threshold at
1/2).

With ``motion``, the units also move: every unit (a particle, a fibre whole) has a
translation ``t_i`` as well, within ``travel`` of its start. The coverage of the voxels is
then smoothed across the surfaces of the units, over a voxel (``a_ie`` the mean over its
samples of ``H(r - d)``, ``d`` the distance of a sample to the sphere's centre or the
segment's axis, ``H`` a smooth step), so that it has derivatives with respect to the
translations,

    d a_ie / d t_i = mean over the samples of H'(r - d) (p - q) / d,

``q`` the point of the centre or axis nearest to the sample ``p``, and

    d rho_e / d t_i = y_i prod_{j != i} (1 - a_je y_j) d a_ie / d t_i.

A ``hard_core`` keeps the particles present from entering each other: the centres of two
spheres stay ``hard_core (r_i + r_j)`` apart (1: they may touch, not overlap), a constraint
on the sum of the squares of what they lack, relative to that distance (2 % for one pair at
most). The design is the units kept, moved; with a ``hard_core``, the last one evaluated that
holds it, if one of the last ten does and no later one keeps more than twice its particles (a
warning tells when the design returned does not hold it).

Grains move by their germs (all the germs of a grain of seeds by the same translation),
and their faces follow. The cells are then soft, every face blurred over a voxel: with
``d_ck(x) = (pi_k(x) - pi_c(x)) / (2 |g_c - g_k|)`` the distance of a sample ``x`` to the
face of cells ``c`` and ``k`` (positive on the side of ``c``; ``pi_c(x) = |x - g_c|^2 - w_c``
the power distance, ``w_c`` the weight of a Laguerre cell, 0 for Voronoi), cell ``c``
weighs ``p_c(x) = q_c / sum_k q_k``, ``q_c = prod_{k != c} S(d_ck(x) / eps)``, ``S`` rising
from 0 at -1 to 1 at 1 by a smooth step and ``eps`` half a voxel, so that
``rho(x) = sum_c p_c(x) y_c`` and, for each ordered pair of cells near a sample::

    d rho / d d_ab = (y_a - rho) S'(d_ab / eps) / eps prod_{k != a, b} S(d_ak / eps) / sum q,
    d d_ab / d g_a = (v_a - d_ab e_ab) / |g_a - g_b|,
    d d_ab / d g_b = (d_ab e_ab - v_b) / |g_a - g_b|

(``v = x - g``, ``e_ab = (g_a - g_b) / |g_a - g_b|``): nothing but at the faces between
grains of different presences. A sample sees only the germs within ``4 eps`` of its nearest
one (one inside a cell, a few near its faces). The design is the tessellation of the germs
moved. ``size_limit`` keeps the volume of every grain within a factor of its start, one
constraint a grain, with the derivatives of the volumes of the soft cells with respect to
all the germs, and the germs of two grains apart (:data:`GERM_SPACING`), as nearly
coincident germs make volumes that jump at the slightest move. With ``weights``, the
Laguerre weight of each grain varies too, ``d d_ab / d w_a = 1 / (2 |g_a - g_b|) = -d d_ab
/ d w_b`` (a cell weighing more pushes its faces away), the design the Laguerre
tessellation of the weights found.

With ``method="tobs"`` the presences are 0 or 1 at every iteration, without projection
(:mod:`morphogen.optimization.tobs`): each step an integer linear program of the flip
estimates of the units, ``c_i = sum_e (rho_e^+^p - rho_e^-^p) alpha_e``, ``rho_e^+`` and
``rho_e^-`` the coverage of voxel ``e`` with and without unit ``i`` (the others as they are:
their difference is ``d rho_e / d y_i``, which an absent unit keeps) and ``alpha_e`` the
estimate of the voxel (``(1 - eps) dF / ds_e`` on the voxels covered whole, none of its own
elsewhere, then filtered: the voxels near the units kept take the estimates of those), the
volume of each unit flipping alone exact.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.filters import heaviside, heaviside_derivative
from morphogen.optimization.mma import MMA
from morphogen.optimization.topology import CellDesign, CellOptimization

#: Starts of a design of units: the units as the morphology has them (all its spheres and
#: segments, its grains of phase 1), a uniform presence (the volume fraction over that of
#: all the units), or presences at random around it
UNIT_INITIAL = ("start", "uniform", "random")
#: The methods of a design of units: moving asymptotes on presences in [0, 1], projected with
#: continuation, or TOBS on presences 0 or 1 (:mod:`morphogen.optimization.tobs`)
UNIT_METHODS = ("mma", "tobs")
#: The sum of the squares of the relative lacks of distance that the hard cores allow: a
#: pair of particles 2 % closer than their hard cores, or many pairs less
HARD_CORE_SLACK = 0.02**2
#: Under a ``size_limit``, the germs of two grains come no closer than this fraction of the
#: mean spacing of the germs, or than they were at the start: closer, the face between them
#: turns at the slightest move of either, and their volumes with it
GERM_SPACING = 0.25
#: The germs nearest to a sample sought first for the soft cells of grains that move (more
#: where the last of them still weighs)
GRAIN_NEIGHBOURS = 8
#: The samples of a voxel along each axis for the soft cells of grains that move (at most)
GRAIN_SAMPLES = 2


@dataclass
class _SoftCells:
    """The soft cells of grains that move, sample by sample: the samples (``points``, from
    the lower corner of the box, ``per_voxel`` of each voxel in a row), the cells near each
    (``cells``, in rows ``ptr``) and their weights (``p``, see :func:`_soft_cells`), the
    germs as moved (``germs``) and their weights (Laguerre; 0 for Voronoi), the period, the
    half-width ``eps`` of the faces and the unit of each cell."""

    points: np.ndarray
    ptr: np.ndarray
    cells: np.ndarray
    p: np.ndarray
    germs: np.ndarray
    weights: np.ndarray
    period: np.ndarray
    eps: float
    unit_of_cell: np.ndarray
    per_voxel: int


@dataclass
class Coverage:
    """The fractions of the voxels of a cell inside its units, a sparse matrix in
    coordinates: voxel ``rows`` (flat index), unit ``cols``, fraction ``values``; the units
    of a ``partition`` (grains) tile the cell, the others may overlap."""

    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    n_voxels: int
    n_units: int
    partition: bool = False
    #: The derivatives of the fractions with respect to the two ends of their primitive (a
    #: row of 6 per entry: ``a`` then ``b``; the smoothed coverage of units that move), and
    #: the primitive of each entry, or None
    grads: np.ndarray | None = None
    prims: np.ndarray | None = None
    #: The soft cells of grains that move (their germs), or None
    soft: _SoftCells | None = None

    def union(self, presence) -> tuple[np.ndarray, np.ndarray]:
        """The densities of the voxels for the presences of the units and, for each entry
        ``(e, i)``, the derivative of the density of its voxel over ``a_ie``: the product of
        the other factors of the voxel, ``prod_{j != i} (1 - a_je y_j)``, for units that may
        overlap (a voxel covered whole by a unit present has a zero factor, counted apart),
        ``rho_e = 1 - prod_i (1 - a_ie y_i)``; 1 for a partition, ``rho_e = sum_i a_ie y_i``."""
        y = np.asarray(presence, dtype=float)
        if self.partition:
            weights = self.values * y[self.cols]
            density = np.bincount(self.rows, weights=weights, minlength=self.n_voxels)
            return np.minimum(density, 1.0), np.ones(len(self.values))
        f = 1.0 - self.values * y[self.cols]
        zero = f <= 1e-12
        safe = np.where(zero, 1.0, f)
        log = np.bincount(self.rows, weights=np.log(safe), minlength=self.n_voxels)
        zeros = np.bincount(self.rows, weights=zero.astype(float), minlength=self.n_voxels)
        rest = np.exp(log)  # the product of the non-zero factors of each voxel
        density = 1.0 - np.where(zeros == 0, rest, 0.0)
        z, r = zeros[self.rows], rest[self.rows]
        other = np.where(z == 0, r / safe, np.where((z == 1) & zero, r, 0.0))
        return density, other

    def transpose(self, g, other) -> np.ndarray:
        """The derivatives with respect to the presences of a function of the densities,
        from its derivatives ``g`` with respect to the densities (``other``: from
        :meth:`union` at the same presences)."""
        g = np.asarray(g, dtype=float).ravel()
        weights = g[self.rows] * self.values * other
        return np.bincount(self.cols, weights=weights, minlength=self.n_units)

    def per_unit(self) -> np.ndarray:
        """The volume of each unit in voxels (its periodic images included)."""
        return np.bincount(self.cols, weights=self.values, minlength=self.n_units)

    def flip(self, presence, density=None, other=None) -> tuple[np.ndarray, np.ndarray]:
        """The coverage of the voxel of every entry ``(e, i)`` without its unit and with it,
        the other units as they are: ``1 - prod_{j != i} (1 - a_je y_j)`` and ``1 - (1 -
        a_ie) prod_{j != i} (1 - a_je y_j)`` for units that may overlap (their difference is
        ``d rho_e / d y_i``, as the coverage is affine in each presence), the sum of the other
        units and ``a_ie`` more for a partition (``density`` and ``other``: from
        :meth:`union` at the same presences)."""
        y = np.asarray(presence, dtype=float)
        if density is None or other is None:
            density, other = self.union(y)
        if self.partition:
            without = np.maximum(np.asarray(density)[self.rows] - self.values * y[self.cols], 0.0)
            return without, np.minimum(without + self.values, 1.0)
        return 1.0 - other, 1.0 - (1.0 - self.values) * other

    def transpose_ends(self, g, other, presence, n_primitives: int):
        """The derivatives of a function of the densities with respect to the two ends of
        every primitive (``n_primitives`` x 3 each, ``a`` then ``b``), from its derivatives
        ``g`` with respect to the densities (``other``: from :meth:`union` at the same
        ``presence``)."""
        if self.grads is None:
            raise ValueError("coverage: no derivatives with respect to the units' places")
        g = np.asarray(g, dtype=float).ravel()
        weights = g[self.rows] * np.asarray(presence, dtype=float)[self.cols] * other

        def by_primitive(d):
            return np.bincount(self.prims, weights=weights * self.grads[:, d],
                               minlength=n_primitives)  # fmt: skip

        ends_a = np.stack([by_primitive(d) for d in range(3)], axis=1)
        ends_b = np.stack([by_primitive(d) for d in range(3, 6)], axis=1)
        return ends_a, ends_b

    def transpose_shifts(self, g, other, presence) -> np.ndarray:
        """The derivatives with respect to the translations of the units (``n_units`` x 3)
        of a function of the densities, from its derivatives ``g`` with respect to the
        densities (``other``: from :meth:`union` at the same ``presence``): a translation
        moves both ends of a primitive, or all the germs of a grain."""
        if self.soft is not None:
            return self.transpose_germs(g, other, presence)[:, :3]
        if self.grads is None:
            raise ValueError("coverage: no derivatives with respect to the units' places")
        g = np.asarray(g, dtype=float).ravel()
        weights = g[self.rows] * np.asarray(presence, dtype=float)[self.cols] * other
        both = self.grads[:, :3] + self.grads[:, 3:]
        return np.stack(
            [
                np.bincount(self.cols, weights=weights * both[:, d], minlength=self.n_units)
                for d in range(3)
            ],
            axis=1,
        )

    def transpose_germs(self, g, other, presence) -> np.ndarray:
        """The derivatives of a function of the densities with respect to the translations
        and the weights of the units of soft cells (``n_units`` x 4: the translation, then
        the weight added to all the cells of a grain), from its derivatives ``g`` with
        respect to the densities."""
        if self.soft is None:
            raise ValueError("coverage: the germs of units move with soft cells (grains)")
        s = self.soft
        y = np.asarray(presence, dtype=float)[s.unit_of_cell]
        g = np.ascontiguousarray(np.asarray(g, dtype=float).ravel())
        d = _soft_cells_germs(g, s.points, s.ptr, s.cells, s.germs, s.weights, s.period,
                              s.eps, y, s.per_voxel)  # fmt: skip
        return np.stack(
            [np.bincount(s.unit_of_cell, d[:, a], self.n_units) for a in range(4)], axis=1
        )

    def volume_germs(self) -> np.ndarray:
        """The derivatives of the volume of each unit of soft cells (in voxels,
        :meth:`per_unit`) with respect to the translations and the weights of the units
        (``n_units`` x ``n_units`` x 4): its volume changes as its germs and those around it
        move, or weigh more."""
        if self.soft is None:
            raise ValueError("coverage: the volumes of units move with soft cells (grains)")
        s = self.soft
        d = _soft_cells_volumes(s.points, s.ptr, s.cells, s.germs, s.weights, s.period, s.eps,
                                s.unit_of_cell, s.per_voxel, self.n_units)  # fmt: skip
        out = np.zeros((self.n_units, self.n_units, 4))
        for a in range(4):
            np.add.at(out[:, :, a].T, s.unit_of_cell, d[:, :, a].T)
        return out

    def volume_shifts(self) -> np.ndarray:
        """The derivatives of the volume of each unit of soft cells (in voxels,
        :meth:`per_unit`) with respect to the translations of the units (``n_units`` x
        ``n_units`` x 3): its volume changes as its germs and those around it move."""
        return self.volume_germs()[:, :, :3]


@njit(cache=True)
def _step(x, width):
    """A smooth step from 0 to 1 over ``[-width / 2, width / 2]`` and its derivative."""
    tau = x / width + 0.5
    if tau <= 0.0:
        return 0.0, 0.0
    if tau >= 1.0:
        return 1.0, 0.0
    return tau * tau * (3.0 - 2.0 * tau), 6.0 * tau * (1.0 - tau) / width


@njit(cache=True)
def _smooth_samples(a, b, radius, sphere, round_caps, h, shape, ss, width):
    """The smoothed coverage of the voxels near a sphere (centre ``a``) or a segment
    ``[a, b]`` (positions from the lower corner of the box, spacing ``h``) and its
    derivatives with respect to the two ends: voxels (flat indices, the periodic images
    folded in), fractions, and their gradients with respect to ``a`` then ``b`` (6 per
    voxel; a translation moves both, a rotation each its own way)."""
    reach = radius + width
    lo = np.empty(3, np.int64)
    hi = np.empty(3, np.int64)
    for d in range(3):
        lo[d] = int(np.floor((min(a[d], b[d]) - reach) / h[d]))
        hi[d] = int(np.floor((max(a[d], b[d]) + reach) / h[d]))
    size = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
    voxels = np.empty(size, np.int64)
    values = np.empty(size)
    grads = np.empty((size, 6))
    axis = b - a
    length2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]
    point = sphere or length2 <= 0.0
    length = np.sqrt(length2)
    corner = 0.5 * np.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
    inv = 1.0 / ss**3
    count = 0
    q = np.empty(3)
    v = np.empty(3)
    g = np.empty(6)
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                # the voxel's centre far from the primitive: no sample of it near
                q[0] = (i + 0.5) * h[0] - a[0]
                q[1] = (j + 0.5) * h[1] - a[1]
                q[2] = (k + 0.5) * h[2] - a[2]
                t = 0.0
                if not point:
                    t = (q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2]) / length2
                    t = min(1.0, max(0.0, t))
                dc = 0.0
                for c in range(3):
                    dc += (q[c] - t * axis[c]) ** 2
                if np.sqrt(dc) > reach + corner:
                    continue
                acc = 0.0
                g[:] = 0.0
                for si in range(ss):
                    q[0] = (i + (si + 0.5) / ss) * h[0] - a[0]
                    for sj in range(ss):
                        q[1] = (j + (sj + 0.5) / ss) * h[1] - a[1]
                        for sk in range(ss):
                            q[2] = (k + (sk + 0.5) / ss) * h[2] - a[2]
                            s = 0.0
                            if not point:
                                s = (q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2]) / length2
                            if point or round_caps:  # the distance to the centre or the axis
                                t = min(1.0, max(0.0, s))
                                for c in range(3):
                                    v[c] = q[c] - t * axis[c]
                                d = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                                phi, dphi = _step(radius - d, width)
                                acc += phi
                                if dphi > 0.0 and d > 0.0:  # the nearest point between the ends
                                    for c in range(3):
                                        g[c] += dphi * (1.0 - t) * v[c] / d
                                        g[3 + c] += dphi * t * v[c] / d
                                continue
                            # flat caps: a radial step times an axial one
                            for c in range(3):
                                v[c] = q[c] - s * axis[c]
                            d = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                            radial, dradial = _step(radius - d, width)
                            axial, daxial = _step(min(s, 1.0 - s) * length, width)
                            acc += radial * axial
                            for c in range(3):
                                gr = dradial * v[c] / d if (dradial > 0.0 and d > 0.0) else 0.0
                                u = axis[c] / length
                                w = v[c] / length
                                if s < 0.5:  # the distance to the cap at a
                                    ma, mb = -u - w, w
                                else:  # to the cap at b
                                    ma, mb = w, u - w
                                g[c] += gr * (1.0 - s) * axial + radial * daxial * ma
                                g[3 + c] += gr * s * axial + radial * daxial * mb
                if acc > 0.0:
                    ii, jj, kk = i % shape[0], j % shape[1], k % shape[2]
                    voxels[count] = (ii * shape[1] + jj) * shape[2] + kk
                    values[count] = acc * inv
                    for c in range(6):
                        grads[count, c] = g[c] * inv
                    count += 1
    return voxels[:count], values[:count], grads[:count]


@njit(cache=True)
def _pair_step(t):
    """The share of a pair of cells, ``S(t)``: 0 below -1, 1 above 1, a smooth step between
    (``S(-t) = 1 - S(t)``), and its derivative."""
    if t <= -1.0:
        return 0.0, 0.0
    if t >= 1.0:
        return 1.0, 0.0
    u = 0.5 * (t + 1.0)
    return u * u * (3.0 - 2.0 * u), 3.0 * u * (1.0 - u)


@njit(cache=True)
def _soft_pairs(point, cells, count, germs, weights, period, eps, vec, gap, length, share,
                slope):  # fmt: skip
    """For the germs ``cells[:count]`` near a sample: the vectors from each germ to the
    sample (``vec``, to its nearest image), and for each ordered pair ``(a, b)`` the distance
    ``d_ab = (pi_b - pi_a) / (2 |g_a - g_b|)`` of the sample to their face (the power
    bisector, positive on the side of ``a``; ``gap``), the distance of the germs
    (``length``), the share ``S(d_ab / eps)`` and its derivative over ``d_ab``."""
    for a in range(count):
        c = cells[a]
        for ax in range(3):
            v = point[ax] - germs[c, ax]
            v -= period[ax] * np.floor(v / period[ax] + 0.5)
            vec[a, ax] = v
    for a in range(count):
        pa = vec[a, 0] ** 2 + vec[a, 1] ** 2 + vec[a, 2] ** 2 - weights[cells[a]]
        for b in range(count):
            if b == a:
                continue
            pb = vec[b, 0] ** 2 + vec[b, 1] ** 2 + vec[b, 2] ** 2 - weights[cells[b]]
            dd = 0.0
            for ax in range(3):
                dd += (vec[b, ax] - vec[a, ax]) ** 2
            dd = np.sqrt(dd)
            length[a, b] = dd
            if dd > 1e-12:
                gap[a, b] = (pb - pa) / (2.0 * dd)
            else:  # germs at one place: the lighter cell empty, or the face anywhere
                gap[a, b] = 0.0 if pb == pa else (np.inf if pb > pa else -np.inf)
            share[a, b], ds = _pair_step(gap[a, b] / eps)
            slope[a, b] = ds / eps


@njit(cache=True)
def _soft_cells(points, idx, dist, germs, weights, period, eps):
    """The soft cells at the samples, from the germs ``idx`` nearest to each (lifted
    distances ``dist``, in order): the germs within ``4 eps`` of the nearest, which are all
    those that may weigh or share (in rows ``ptr``), and their weights ``w_c / sum_k w_k``,
    ``w_c = prod_{k != c} S(d_ck / eps)``, ``d_ck`` the distance of the sample to the face of
    cells ``c`` and ``k`` (:func:`_soft_pairs`); and the samples whose germs all lie within
    ``4 eps``, which more germs may reach."""
    n, k = idx.shape
    ptr = np.zeros(n + 1, np.int64)
    cells = np.empty(n * k, np.int64)
    p = np.empty(n * k)
    near = np.empty(k, np.int64)
    vec = np.empty((k, 3))
    gap = np.empty((k, k))
    length = np.empty((k, k))
    share = np.empty((k, k))
    slope = np.empty((k, k))
    w = np.empty(k)
    full = 0
    m = 0
    for s in range(n):
        count = 0
        for j in range(k):
            if dist[s, j] < dist[s, 0] + 4.0 * eps:
                near[count] = idx[s, j]
                count += 1
        if count == k:
            full += 1
        _soft_pairs(points[s], near, count, germs, weights, period, eps, vec, gap, length,
                    share, slope)  # fmt: skip
        total = 0.0
        for a in range(count):
            prod = 1.0
            for b in range(count):
                if b != a:
                    prod *= share[a, b]
            w[a] = prod
            total += prod
        for a in range(count):
            cells[m] = near[a]
            p[m] = w[a] / total
            m += 1
        ptr[s + 1] = m
    return ptr, cells[:m], p[:m], full


@njit(cache=True)
def _soft_entries(ptr, cells, p, unit_of_cell, per_voxel):
    """The coverage of the voxels by the units of soft cells: for each voxel (``per_voxel``
    samples in a row), the mean weight of the cells of each unit over its samples."""
    n_voxels = (len(ptr) - 1) // per_voxel
    most = 1
    for e in range(n_voxels):
        most = max(most, ptr[(e + 1) * per_voxel] - ptr[e * per_voxel])
    rows = np.empty(len(cells), np.int64)
    cols = np.empty(len(cells), np.int64)
    values = np.empty(len(cells))
    units = np.empty(most, np.int64)
    acc = np.empty(most)
    count = 0
    for e in range(n_voxels):
        found = 0
        for i in range(ptr[e * per_voxel], ptr[(e + 1) * per_voxel]):
            if p[i] == 0.0:  # a germ that only shares the others' weights
                continue
            u = unit_of_cell[cells[i]]
            for j in range(found + 1):
                if j == found:
                    units[found] = u
                    acc[found] = p[i]
                    found += 1
                    break
                if units[j] == u:
                    acc[j] += p[i]
                    break
        for j in range(found):
            rows[count] = e
            cols[count] = units[j]
            values[count] = acc[j] / per_voxel
            count += 1
    return rows[:count], cols[:count], values[:count]


@njit(cache=True)
def _face_derivatives(a, b, vec, gap, length, da, db):
    """The derivatives of the distance ``d_ab`` of a sample to the face of cells ``a`` and
    ``b`` with respect to their germs, ``(v_a - d_ab e_ab) / |g_a - g_b|`` and ``(-v_b +
    d_ab e_ab) / |g_a - g_b|`` (``v`` the vectors from the germs to the sample and ``e_ab =
    (v_b - v_a) / |g_a - g_b|``), then to their weights, ``1 / (2 |g_a - g_b|)`` and its
    opposite (a cell weighing more pushes its faces away)."""
    dd = length[a, b]
    for ax in range(3):
        e = (vec[b, ax] - vec[a, ax]) / dd
        da[ax] = (vec[a, ax] - gap[a, b] * e) / dd
        db[ax] = (-vec[b, ax] + gap[a, b] * e) / dd
    da[3] = 0.5 / dd
    db[3] = -0.5 / dd


@njit(cache=True)
def _soft_cells_germs(g, points, ptr, cells, germs, weights, period, eps, y, per_voxel):
    """The derivatives with respect to the germs and their weights of ``sum_e g_e rho_e``
    (germs x 4: the place, then the weight), the densities of the voxels the means over
    their samples of ``rho = sum_c y_c w_c / W`` (``W = sum_c w_c``, :func:`_soft_cells`):
    ``d rho / d d_ab = (y_a - rho) S'(d_ab / eps) / eps prod_{k != a, b} S(d_ak / eps) / W``
    for each ordered pair of cells near a sample, carried to their germs and weights
    (:func:`_face_derivatives`)."""
    n = len(ptr) - 1
    most = 1
    for s in range(n):
        most = max(most, ptr[s + 1] - ptr[s])
    out = np.zeros((germs.shape[0], 4))
    vec = np.empty((most, 3))
    gap = np.empty((most, most))
    length = np.empty((most, most))
    share = np.empty((most, most))
    slope = np.empty((most, most))
    da = np.empty(4)
    db = np.empty(4)
    for s in range(n):
        lo, hi = ptr[s], ptr[s + 1]
        count = hi - lo
        weight = g[s // per_voxel] / per_voxel
        if count < 2 or weight == 0.0:  # inside a cell, away from its faces
            continue
        near = cells[lo:hi]
        _soft_pairs(points[s], near, count, germs, weights, period, eps, vec, gap, length,
                    share, slope)  # fmt: skip
        total = 0.0
        rho = 0.0
        for a in range(count):
            prod = 1.0
            for b in range(count):
                if b != a:
                    prod *= share[a, b]
            total += prod
            rho += prod * y[near[a]]
        rho /= total
        for a in range(count):
            diff = y[near[a]] - rho
            if diff == 0.0:
                continue
            for b in range(count):
                if b == a or slope[a, b] == 0.0:
                    continue
                f = weight * diff * slope[a, b] / total
                for j in range(count):
                    if j != a and j != b:
                        f *= share[a, j]
                if f == 0.0:
                    continue
                _face_derivatives(a, b, vec, gap, length, da, db)
                for ax in range(4):
                    out[near[a], ax] += f * da[ax]
                    out[near[b], ax] += f * db[ax]
    return out


@njit(cache=True)
def _soft_cells_volumes(points, ptr, cells, germs, weights, period, eps, unit_of_cell,
                        per_voxel, n_units):  # fmt: skip
    """The derivatives of the volumes of the units of soft cells (in voxels, the sums over
    the samples of their weights over ``per_voxel``) with respect to every germ and its
    weight (``n_units`` x germs x 4): ``d p_a / d d_cb = ([a = c] - p_a) (d w_c / d d_cb) /
    W``, carried to the germs and weights of ``c`` and ``b`` (:func:`_face_derivatives`)."""
    n = len(ptr) - 1
    most = 1
    for s in range(n):
        most = max(most, ptr[s + 1] - ptr[s])
    out = np.zeros((n_units, germs.shape[0], 4))
    vec = np.empty((most, 3))
    gap = np.empty((most, most))
    length = np.empty((most, most))
    share = np.empty((most, most))
    slope = np.empty((most, most))
    w = np.empty(most)
    da = np.empty(4)
    db = np.empty(4)
    for s in range(n):
        lo, hi = ptr[s], ptr[s + 1]
        count = hi - lo
        if count < 2:  # inside a cell, away from its faces
            continue
        near = cells[lo:hi]
        _soft_pairs(points[s], near, count, germs, weights, period, eps, vec, gap, length,
                    share, slope)  # fmt: skip
        total = 0.0
        for a in range(count):
            prod = 1.0
            for b in range(count):
                if b != a:
                    prod *= share[a, b]
            w[a] = prod
            total += prod
        for c in range(count):
            for b in range(count):
                if b == c or slope[c, b] == 0.0:
                    continue
                dw = slope[c, b] / total / per_voxel  # d w_c / d d_cb, over W
                for j in range(count):
                    if j != c and j != b:
                        dw *= share[c, j]
                if dw == 0.0:
                    continue
                _face_derivatives(c, b, vec, gap, length, da, db)
                for a in range(count):
                    f = ((1.0 if a == c else 0.0) - w[a] / total) * dw
                    if f == 0.0:
                        continue
                    u = unit_of_cell[near[a]]
                    for ax in range(4):
                        out[u, near[c], ax] += f * da[ax]
                        out[u, near[b], ax] += f * db[ax]
    return out


def _voxel_samples(shape, ss: int, h) -> np.ndarray:
    """The points of ``ss**3`` samples of every voxel of the grid ``shape`` (spacing ``h``,
    from the lower corner), voxel by voxel."""
    sub = (np.arange(ss) + 0.5) / ss
    voxel = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
    offset = np.stack(np.meshgrid(sub, sub, sub, indexing="ij"), axis=-1)
    points = voxel.reshape(-1, 1, 3) + offset.reshape(1, -1, 3)
    return np.ascontiguousarray((points * np.asarray(h)).reshape(-1, 3))


def _cross(v) -> np.ndarray:
    """The matrix of the cross product by ``v``: ``[v]x w = v x w``."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotation(theta) -> np.ndarray:
    """The rotation of rotation vector ``theta`` (its axis, by its norm in radians):
    Rodrigues' formula."""
    theta = np.asarray(theta, dtype=float)
    angle = float(np.linalg.norm(theta))
    k = _cross(theta)
    if angle < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + np.sin(angle) / angle * k + (1.0 - np.cos(angle)) / angle**2 * (k @ k)


def rotation_derivative(theta, v) -> np.ndarray:
    """The derivative of ``R(theta) v`` with respect to the rotation vector ``theta``
    (3 x 3): ``-R [v]x (theta theta^T + (R^T - I) [theta]x) / |theta|^2``, ``-[v]x`` at
    ``theta = 0`` (Gallego & Yezzi 2015)."""
    theta = np.asarray(theta, dtype=float)
    angle2 = float(theta @ theta)
    if angle2 < 1e-24:
        return -_cross(v)
    r = rotation(theta)
    m = (np.outer(theta, theta) + (r.T - np.eye(3)) @ _cross(theta)) / angle2
    return -r @ _cross(v) @ m


def fibre_chains(segments, domain) -> np.ndarray:
    """The fibre of each segment: consecutive segments joined end to start (within the
    periods of a periodic box), of the same radius, at a joint that no other segment
    shares, are one fibre (the chains of curved fibres); any other segment is a fibre, or
    a strut, of its own (the joints of lattices gather three struts or more)."""
    from scipy.spatial import cKDTree

    n = len(segments)
    if n < 2:
        return np.zeros(n, dtype=np.int64)
    lengths = np.asarray(domain.lengths, dtype=float)
    periodic = bool(getattr(domain, "periodic", False))
    gap = segments.end[:-1] - segments.start[1:]
    if periodic:
        gap -= lengths * np.round(gap / lengths)
    tol = 1e-9 * float(lengths.max())
    joined = np.linalg.norm(gap, axis=1) <= tol
    joined &= np.isclose(segments.radii[:-1], segments.radii[1:], rtol=1e-12, atol=0.0)
    if joined.any():  # a joint of more than two segments (a node) ends the chains
        ends = np.concatenate([segments.start, segments.end]) - np.asarray(domain.lower)
        if periodic:
            ends = np.mod(ends, lengths)
            ends[ends >= lengths] = 0.0  # mod may round up to the period
            tree = cKDTree(ends, boxsize=lengths)
        else:
            tree = cKDTree(ends)
        degree = tree.query_ball_point(ends[n:-1], r=tol, return_length=True)
        joined &= degree == 2
    return np.concatenate([[0], np.cumsum(~joined)]).astype(np.int64)


def _sphere_samples(center, radius, h, shape):
    """The sub-samples of a fine grid (spacing ``h``, ``shape``) inside a sphere: their
    flat indices, the periodic images folded in (``center`` from the lower corner)."""
    index, d2 = [], []
    for a in range(3):
        lo = int(np.ceil((center[a] - radius) / h[a] - 0.5))
        hi = int(np.floor((center[a] + radius) / h[a] - 0.5))
        j = np.arange(lo, hi + 1)
        index.append(j)
        d2.append(((j + 0.5) * h[a] - center[a]) ** 2)
    inside = d2[0][:, None, None] + d2[1][None, :, None] + d2[2][None, None, :] <= radius**2
    ix, iy, iz = np.nonzero(inside)
    jx, jy, jz = (index[a][i] % shape[a] for a, i in enumerate((ix, iy, iz)))
    return (jx * shape[1] + jy) * shape[2] + jz


def _segment_samples(start, end, radius, round_caps, h, shape):
    """The sub-samples of a fine grid inside a cylinder (flat caps) or spherocylinder of
    axis ``[start, end]``, from the boxes of pieces of its axis about one diameter long."""
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length <= 1e-12 * max(radius, 1e-300):
        return _sphere_samples(start, radius, h, shape) if round_caps else np.empty(0, int)
    pieces = max(1, int(np.ceil(length / (2.0 * radius))))
    out = []
    for k in range(pieces):
        a = start + axis * (k / pieces)
        b = start + axis * ((k + 1) / pieces)
        lower = np.minimum(a, b) - radius
        upper = np.maximum(a, b) + radius
        ranges = [
            np.arange(int(np.ceil(lower[d] / h[d] - 0.5)), int(np.floor(upper[d] / h[d] - 0.5)) + 1)
            for d in range(3)
        ]
        jx, jy, jz = np.meshgrid(*ranges, indexing="ij")
        points = np.stack([(jx + 0.5) * h[0], (jy + 0.5) * h[1], (jz + 0.5) * h[2]], -1)
        rel = points.reshape(-1, 3) - start
        t = rel @ axis / length**2
        if round_caps:
            near = rel - np.clip(t, 0.0, 1.0)[:, None] * axis
            inside = np.einsum("ij,ij->i", near, near) <= radius**2
        else:
            radial = np.einsum("ij,ij->i", rel, rel) - (t * length) ** 2
            inside = (t >= 0.0) & (t <= 1.0) & (radial <= radius**2)
        j = [r.ravel()[inside] for r in (jx, jy, jz)]
        out.append(((j[0] % shape[0]) * shape[1] + j[1] % shape[1]) * shape[2] + j[2] % shape[2])
    return np.concatenate(out)


class UnitSet:
    """The units of a morphology, what a design keeps or removes whole: its spheres
    (particles) and segments (fibres, struts), a chain of segments being one fibre
    (:func:`fibre_chains`; ``groups``, the unit of each sphere then of each segment, gathers
    them otherwise: the particles of an aggregate, say), or the grains of a tessellation."""

    def __init__(self, micro, *, groups=None):
        from morphogen.models.tessellation import Tessellation
        from morphogen.primitives import Segments, Spheres

        self.micro = micro
        self.domain = micro.domain
        if not getattr(self.domain, "periodic", False):
            raise ValueError("units: those of a periodic domain (the cell repeats)")
        if isinstance(micro, Tessellation):
            if micro.boundary_thickness > 0:
                raise ValueError("units: the grains of a tessellation without boundary phase")
            if groups is not None:
                raise ValueError("groups: for spheres and segments (grains are units already)")
            self.kind = "grains"
            _, self.unit_of_cell = np.unique(micro.cell_grains(), return_inverse=True)
            self.n = int(self.unit_of_cell.max(initial=-1)) + 1
            self.germs = np.array(micro.germs, dtype=float)
            self.weights = None if micro.weights is None else np.array(micro.weights, float)
            self._samples = {}  # the samples of the soft cells, by grid
        else:
            spheres = getattr(micro, "spheres", None)
            segments = getattr(micro, "segments", None)
            spheres = spheres if isinstance(spheres, Spheres) else None
            segments = segments if isinstance(segments, Segments) else None
            if spheres is None and segments is None:
                raise ValueError(
                    "units: a morphology of spheres and segments (particles, fibres, struts) "
                    "or the grains of a tessellation"
                )
            self.spheres = spheres if spheres is not None else Spheres(np.empty((0, 3)), [])
            self.segments = (
                segments
                if segments is not None
                else Segments(np.empty((0, 3)), np.empty((0, 3)), np.empty(0))
            )
            self.kind = "primitives"
            n_s = len(self.spheres)
            if groups is None:
                groups = np.concatenate(
                    [np.arange(n_s), n_s + fibre_chains(self.segments, self.domain)]
                )
            groups = np.asarray(groups)
            if groups.shape != (n_s + len(self.segments),) or groups.dtype.kind not in "iu":
                raise ValueError(
                    f"groups: the unit (an integer) of each of the {n_s} spheres, then of "
                    f"each of the {len(self.segments)} segments"
                )
            _, self.unit_of_primitive = np.unique(groups, return_inverse=True)
            self.n = int(self.unit_of_primitive.max(initial=-1)) + 1
            self._unfold()
        if self.n < 2:
            raise ValueError("units: at least two")

    def _unfold(self) -> None:
        """Bring the primitives of each unit into one periodic image (a segment of a chain
        joined to the one before, a sphere of a group near its first one), and take the
        centre of each unit, the mean of its centres and ends, as the pivot of its rotations,
        and the farthest of them from it (its arm)."""
        from morphogen.primitives import Segments, Spheres

        period = np.asarray(self.domain.lengths, dtype=float)
        n_s = len(self.spheres)
        centres = self.spheres.centers.copy()
        start, end = self.segments.start.copy(), self.segments.end.copy()
        unit = self.unit_of_primitive
        first = {}
        for i in range(n_s):  # the spheres of a group: the image nearest its first sphere
            u = int(unit[i])
            if u in first:
                centres[i] -= period * np.round((centres[i] - first[u]) / period)
            else:
                first[u] = centres[i].copy()
        for k in range(len(start)):  # a segment: joined to the one before in its unit
            u = int(unit[n_s + k])
            if u in first:
                anchor = end[k - 1] if k > 0 and unit[n_s + k - 1] == u else first[u]
                fold = period * np.round((start[k] - anchor) / period)
                start[k] -= fold
                end[k] -= fold
            else:
                first[u] = start[k].copy()
        self.spheres = Spheres(centres, self.spheres.radii)
        self.segments = Segments(start, end, self.segments.radii, self.segments.round_caps)
        points = np.concatenate([centres, start, end])
        owner = np.concatenate([unit[:n_s], unit[n_s:], unit[n_s:]])
        count = np.bincount(owner, minlength=self.n)
        self.pivots = np.stack(
            [np.bincount(owner, points[:, d], self.n) / count for d in range(3)], axis=1
        )
        arm = np.linalg.norm(points - self.pivots[owner], axis=1)
        self.arm = np.zeros(self.n)  # the farthest centre or end of each unit from its pivot
        np.maximum.at(self.arm, owner, arm)

    @property
    def partition(self) -> bool:
        """Whether the units tile the cell (grains) rather than overlap."""
        return self.kind == "grains"

    @property
    def noun(self) -> str:
        """What the units are: particles, fibres, particles and fibres, or grains."""
        if self.kind == "grains":
            return "grains"
        if not len(self.segments):
            return "particles"
        return "fibres" if not len(self.spheres) else "particles and fibres"

    def start(self) -> np.ndarray:
        """The presences of the morphology: all its spheres and segments; its grains of
        phase 1 (a grain of seeds, those of its cells in the majority)."""
        if self.kind != "grains":
            return np.ones(self.n)
        ones = (np.asarray(self.micro.cell_phases) == 1).astype(float)
        count = np.bincount(self.unit_of_cell, minlength=self.n)
        return (np.bincount(self.unit_of_cell, ones, self.n) > 0.5 * count).astype(float)

    def anchors(self) -> np.ndarray:
        """The centre of each unit (``n`` x 3): the mean of its centres and ends (the pivot
        of its rotations), or the mean of the germs of a grain (those of a grain of seeds
        brought into one periodic image, near its first)."""
        if self.kind != "grains":
            return self.pivots.copy()
        period = np.asarray(self.domain.lengths, dtype=float)
        unit = self.unit_of_cell
        first = np.full(self.n, len(self.germs))
        np.minimum.at(first, unit, np.arange(len(self.germs)))
        germs = self.germs - period * np.round((self.germs - self.germs[first[unit]]) / period)
        count = np.bincount(unit, minlength=self.n)
        return np.stack([np.bincount(unit, germs[:, d], self.n) / count for d in range(3)], axis=1)

    def size(self, voxel: float) -> float:
        """The radius of the median unit in voxels: that of the spheres and segments; for
        grains, half the edge of the cube of their mean volume."""
        if self.kind == "grains":
            return 0.5 * (float(self.domain.volume) / self.n) ** (1.0 / 3.0) / voxel
        return float(np.median(np.concatenate([self.spheres.radii, self.segments.radii]))) / voxel

    def moved(self, shifts=None, turns=None):
        """The spheres and segments with every unit turned about its pivot by its row of
        ``turns`` (rotation vectors, ``n`` x 3) then translated by its row of ``shifts``
        (``n`` x 3), or as they are."""
        if shifts is None and turns is None:
            return self.spheres, self.segments
        from morphogen.primitives import Segments, Spheres

        if self.kind == "grains":
            raise ValueError("shifts: grains move by their germs (moved_germs)")
        n_s = len(self.spheres)
        unit = self.unit_of_primitive

        def place(points, owner):
            out = points.copy()
            if turns is not None:
                turn = np.asarray(turns, dtype=float).reshape(self.n, 3)
                for u in np.unique(owner):
                    if np.any(turn[u]):
                        mine = owner == u
                        arm = points[mine] - self.pivots[u]
                        out[mine] = self.pivots[u] + arm @ rotation(turn[u]).T
            if shifts is not None:
                out += np.asarray(shifts, dtype=float).reshape(self.n, 3)[owner]
            return out

        spheres = Spheres(place(self.spheres.centers, unit[:n_s]), self.spheres.radii)
        segments = Segments(
            place(self.segments.start, unit[n_s:]),
            place(self.segments.end, unit[n_s:]),
            self.segments.radii,
            self.segments.round_caps,
        )
        return spheres, segments

    def moved_germs(self, shifts=None) -> np.ndarray:
        """The germs of the grains, each translated by the row of ``shifts`` (``n`` x 3)
        of its grain (all the germs of a grain of seeds together), or as they are."""
        if self.kind != "grains":
            raise ValueError("germs: those of grains")
        if shifts is None:
            return self.germs.copy()
        return self.germs + np.asarray(shifts, dtype=float).reshape(self.n, 3)[self.unit_of_cell]

    def moved_weights(self, powers=None) -> np.ndarray | None:
        """The weights of the cells (Laguerre; 0 for Voronoi), each changed by the entry of
        ``powers`` (``n``) of its grain (all the cells of a grain of seeds together), or as
        they are (None for Voronoi cells)."""
        if self.kind != "grains":
            raise ValueError("weights: those of grains")
        if powers is None:
            return None if self.weights is None else self.weights.copy()
        base = np.zeros(len(self.germs)) if self.weights is None else self.weights
        return base + np.asarray(powers, dtype=float).reshape(self.n)[self.unit_of_cell]

    def _soft_grains(self, shape, shifts, ss: int, width: float, powers=None) -> Coverage:
        """The coverage of the voxels by the soft cells of the germs moved by ``shifts``
        and weighed more by ``powers`` (``ss**3`` samples a voxel; each face blurred over
        ``width``, ``eps`` a half of it on either side), with what its derivatives with
        respect to the germs and their weights need."""
        from scipy.spatial import cKDTree

        from morphogen import settings

        period = np.asarray(self.domain.lengths, dtype=float)
        h = period / np.asarray(shape)
        germs = np.mod(self.moved_germs(shifts) - np.asarray(self.domain.lower), period)
        germs[germs >= period] = 0.0
        key = (shape, ss)
        if key not in self._samples:
            self._samples = {key: _voxel_samples(shape, ss, h)}  # the last grid only
        points = self._samples[key]
        n_cells = len(germs)
        moved = self.moved_weights(powers)
        weights = np.zeros(n_cells) if moved is None else moved
        if moved is None:
            tree = cKDTree(germs, boxsize=period)
            lift = None
        else:  # the power distance by a fourth coordinate (as Tessellation does)
            lift = np.sqrt(np.maximum(weights.max() - weights, 0.0))
            box = [*period, 2.0 * float(lift.max()) + float(period.max()) + 1.0]
            tree = cKDTree(np.column_stack([germs, lift]), boxsize=box)
        eps = 0.5 * float(width)
        parts = []
        chunk = 1 << 16
        for lo in range(0, len(points), chunk):
            block = points[lo : lo + chunk]
            query = block if lift is None else np.column_stack([block, np.zeros(len(block))])
            k = min(GRAIN_NEIGHBOURS, n_cells)
            while True:  # more germs where the last one may still share
                dist, idx = tree.query(query, k=k, workers=settings.workers())
                idx = np.ascontiguousarray(np.asarray(idx, np.int64).reshape(len(block), k))
                dist = np.ascontiguousarray(np.asarray(dist, float).reshape(len(block), k))
                part = _soft_cells(block, idx, dist, germs, weights, period, eps)
                if part[3] == 0 or k == n_cells:
                    break
                k = min(2 * k, n_cells)
            parts.append(part)
        sizes = np.concatenate([[0], np.cumsum([len(part[1]) for part in parts])])
        ptr = np.concatenate([parts[0][0][:1]] + [part[0][1:] + sizes[i]
                                                   for i, part in enumerate(parts)])  # fmt: skip
        cells, p = (np.concatenate([part[i] for part in parts]) for i in (1, 2))
        rows, cols, values = _soft_entries(ptr, cells, p, self.unit_of_cell, ss**3)
        soft = _SoftCells(points, ptr, cells, p, germs, weights, period, eps, self.unit_of_cell,
                          ss**3)  # fmt: skip
        n_voxels = int(np.prod(shape))
        return Coverage(rows, cols, values, n_voxels, self.n, partition=True, soft=soft)

    def arms(self, turns):
        """The derivatives of the places of the ends of every primitive with respect to the
        rotation vector of its unit (``n_primitives`` x 3 x 3, ``a`` then ``b``; a sphere's
        ``b`` is its centre too)."""
        turn = np.asarray(turns, dtype=float).reshape(self.n, 3)
        unit = self.unit_of_primitive
        ends_a = np.concatenate([self.spheres.centers, self.segments.start])
        ends_b = np.concatenate([self.spheres.centers, self.segments.end])
        out_a = np.empty((len(unit), 3, 3))
        out_b = np.empty((len(unit), 3, 3))
        for k in range(len(unit)):
            u = unit[k]
            out_a[k] = rotation_derivative(turn[u], ends_a[k] - self.pivots[u])
            out_b[k] = rotation_derivative(turn[u], ends_b[k] - self.pivots[u])
        return out_a, out_b

    def smooth_coverage(
        self,
        shape,
        shifts=None,
        *,
        supersampling: int = 4,
        width: float | None = None,
        turns=None,
        powers=None,
    ) -> Coverage:
        """The coverage of the voxels by the units turned by ``turns`` and translated by
        ``shifts`` (:meth:`moved`), smoothed across their surfaces over ``width`` (default: a
        voxel), with its derivatives with respect to the ends of the primitives
        (:attr:`Coverage.grads`): an entry per primitive and voxel, the primitives of a unit
        sharing its presence. Grains move by their germs (:meth:`moved_germs`) and weigh more
        by ``powers`` (:meth:`moved_weights`), their cells soft (every face blurred over
        ``width``; :data:`GRAIN_SAMPLES` samples a voxel along each axis at most), with what
        the derivatives with respect to the germs and weights need (:attr:`Coverage.soft`)."""
        shape = tuple(int(n) for n in shape)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling: an integer between 1 and 6")
        h = np.asarray(self.domain.lengths, dtype=float) / np.asarray(shape)
        width = float(h.max()) if width is None else float(width)
        if self.kind == "grains":
            if turns is not None:
                raise ValueError("turns: grains move by their germs, points that do not turn")
            return self._soft_grains(shape, shifts, min(ss, GRAIN_SAMPLES), width, powers)
        if powers is not None:
            raise ValueError("powers: the weights of grains (Laguerre cells)")
        lower = np.asarray(self.domain.lower, dtype=float)
        spheres, segments = self.moved(shifts, turns)
        size = np.asarray(shape, dtype=np.int64)
        rows, cols, values, grads, prims = [], [], [], [], []
        primitives = [(c, c, r, True) for c, r in zip(spheres.centers, spheres.radii, strict=True)]
        primitives += [
            (a, b, r, False)
            for a, b, r in zip(segments.start, segments.end, segments.radii, strict=True)
        ]
        for k, (unit, (a, b, r, sphere)) in enumerate(
            zip(self.unit_of_primitive, primitives, strict=True)
        ):
            vox, val, grad = _smooth_samples(
                a - lower, b - lower, float(r), sphere, segments.round_caps, h, size, ss, width
            )
            if len(vox) != len(np.unique(vox)):  # a primitive wider than the cell: its images
                where, inverse = np.unique(vox, return_inverse=True)
                val = np.minimum(np.bincount(inverse, weights=val), 1.0)
                grad = np.stack(
                    [np.bincount(inverse, weights=grad[:, d]) for d in range(6)], axis=1
                )
                vox = where
            rows.append(vox)
            cols.append(np.full(len(vox), unit))
            values.append(val)
            grads.append(grad)
            prims.append(np.full(len(vox), k))
        return Coverage(
            np.concatenate(rows),
            np.concatenate(cols),
            np.concatenate(values),
            int(np.prod(shape)),
            self.n,
            grads=np.concatenate(grads),
            prims=np.concatenate(prims),
        )

    def coverage(
        self, shape, *, supersampling: int = 4, shifts=None, turns=None, powers=None
    ) -> Coverage:
        """The fraction of each voxel of the grid ``shape`` on the box inside each unit
        (``supersampling**3`` samples a voxel; the periodic images of the units included,
        a sample inside two primitives of a unit counted once), the units turned and
        translated by ``turns`` and ``shifts`` (``n`` x 3) if given (grains: their germs
        translated, their weights changed by ``powers``, the cells of the germs moved)."""
        from morphogen.domain import Grid
        from morphogen.models.tessellation import Tessellation

        shape = tuple(int(n) for n in shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("shape: three positive numbers of voxels")
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling: an integer between 1 and 6")
        fine = tuple(n * ss for n in shape)
        n_voxels = int(np.prod(shape))
        if self.kind == "grains":
            if turns is not None:
                raise ValueError("turns: grains move by their germs, points that do not turn")
            cells = (
                self.micro
                if shifts is None and powers is None
                else Tessellation(self.domain, self.moved_germs(shifts), self.moved_weights(powers))
            )
            # the labels of the cells (those of grains of seeds are of their grains)
            labels = Tessellation.labels(cells, grid=Grid(self.domain, fine)).data
            units = self.unit_of_cell[labels]
            v = [np.arange(n) // ss for n in fine]
            voxel = (v[0][:, None, None] * shape[1] + v[1][None, :, None]) * shape[2]
            voxel = voxel + v[2][None, None, :]
            keys, counts = np.unique(voxel.ravel() * self.n + units.ravel(), return_counts=True)
            return Coverage(
                keys // self.n, keys % self.n, counts / ss**3, n_voxels, self.n, partition=True
            )
        h = np.asarray(self.domain.lengths, dtype=float) / np.asarray(fine)
        lower = np.asarray(self.domain.lower, dtype=float)
        spheres, segments = self.moved(shifts, turns)
        samples = [
            _sphere_samples(c - lower, r, h, fine)
            for c, r in zip(spheres.centers, spheres.radii, strict=True)
        ]
        samples += [
            _segment_samples(a - lower, b - lower, r, segments.round_caps, h, fine)
            for a, b, r in zip(segments.start, segments.end, segments.radii, strict=True)
        ]
        order = np.argsort(self.unit_of_primitive, kind="stable")
        bounds = np.searchsorted(self.unit_of_primitive[order], np.arange(self.n + 1))
        rows, cols, values = [], [], []
        for unit in range(self.n):
            parts = [samples[i] for i in order[bounds[unit] : bounds[unit + 1]]]
            fine_index = np.unique(np.concatenate(parts)) if parts else np.empty(0, int)
            jx, rest = np.divmod(fine_index, fine[1] * fine[2])
            jy, jz = np.divmod(rest, fine[2])
            voxel = ((jx // ss) * shape[1] + jy // ss) * shape[2] + jz // ss
            where, counts = np.unique(voxel, return_counts=True)
            rows.append(where)
            cols.append(np.full(len(where), unit))
            values.append(counts / ss**3)
        return Coverage(
            np.concatenate(rows), np.concatenate(cols), np.concatenate(values), n_voxels, self.n
        )

    def realize(self, kept, metadata: dict | None = None, shifts=None, turns=None, powers=None,
                *, model=None, seed: dict | None = None):  # fmt: skip
        """The morphology of the units ``kept`` (a mask): the spheres and segments kept,
        turned and translated by ``turns`` and ``shifts`` if given (their centres and
        midpoints brought back into the box), or the tessellation with the grains kept in
        phase 1 and the others in phase 0 (its germs translated by ``shifts`` if given,
        brought back into the box, and the centres of the seeds of grains of seeds with
        them; its weights changed by ``powers``, all raised by the same, which changes no
        cell, where one would be negative); ``model`` and ``seed``: the model that drew it
        and the description of its seed, if any."""
        from morphogen.models.base import Microstructure
        from morphogen.models.union import PrimitiveUnion
        from morphogen.primitives import Segments, Spheres

        kept = np.asarray(kept, dtype=bool)
        if self.kind == "grains":
            if turns is not None:
                raise ValueError("turns: grains move by their germs, points that do not turn")
            data = self.micro.to_dict()
            geometry = data["geometry"]
            lower = np.asarray(self.domain.lower, dtype=float)
            period = np.asarray(self.domain.lengths, dtype=float)
            grain = np.asarray(self.micro.cell_grains())
            if shifts is not None:
                germs = lower + np.mod(self.moved_germs(shifts) - lower, period)
                geometry["germs"] = germs.tolist()
                seeds = geometry.get("seeds") or {}
                centres = np.array(seeds.get("centres", []), dtype=float)  # null: NaN
                if centres.ndim == 2 and centres.shape[1] == 3:  # moved with their grains
                    move = np.zeros_like(centres)
                    move[grain] = np.reshape(shifts, (self.n, 3))[self.unit_of_cell]
                    centres = lower + np.mod(centres + move - lower, period)
                    seeds["centres"] = np.where(np.isfinite(centres), centres, None).tolist()
            if powers is not None:
                weights = self.moved_weights(powers)
                weights -= min(float(weights.min()), 0.0)  # the same cells, none negative
                geometry["weights"] = weights.tolist()
            if "grain_phases" in geometry:  # grains of seeds: the phases of their grains
                phases = np.array(geometry["grain_phases"], dtype=int)
                phases[grain] = kept[self.unit_of_cell]
                geometry["grain_phases"] = phases.tolist()
            else:
                geometry["cell_phases"] = kept[self.unit_of_cell].astype(int).tolist()
            data["model"] = None if model is None else model.to_config()
            data["seed"] = seed
            extra = {k: v for k, v in (data.get("metadata") or {}).items() if k != "summary"}
            data["metadata"] = {**extra, **(metadata or {})}
            return Microstructure.from_dict(data)
        mask = kept[self.unit_of_primitive]
        n_s = len(self.spheres)
        spheres, segments = self.moved(shifts, turns)
        lower = np.asarray(self.domain.lower, dtype=float)  # reference points inside the box
        period = np.asarray(self.domain.lengths, dtype=float)
        fold = -period * np.floor((spheres.centers - lower) / period)
        spheres = Spheres(spheres.centers + fold, spheres.radii)
        middle = 0.5 * (segments.start + segments.end)
        fold = -period * np.floor((middle - lower) / period)
        segments = Segments(
            segments.start + fold, segments.end + fold, segments.radii, segments.round_caps
        )
        return PrimitiveUnion(
            self.domain,
            spheres=spheres.subset(mask[:n_s]),
            segments=segments.subset(mask[n_s:]),
            model=model,
            seed=seed,
            metadata=dict(metadata or {}),
        )


def unit_coverage(units, shape, *, domain=None, groups=None, supersampling: int = 4) -> Coverage:
    """The fraction of each voxel of the grid ``shape`` inside each unit of a morphology
    (:class:`UnitSet`), or of spheres or segments in a periodic ``domain``: the sparse
    matrix of a design of units."""
    return _unit_set(units, domain, groups).coverage(shape, supersampling=supersampling)


def _unit_set(units, domain=None, groups=None) -> UnitSet:
    """The units of a morphology, of spheres or segments (in ``domain``), or themselves."""
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Segments, Spheres

    if isinstance(units, UnitSet):
        return units
    if isinstance(units, (Spheres, Segments)):
        if domain is None:
            raise ValueError("domain: the box of the spheres or segments given")
        key = "spheres" if isinstance(units, Spheres) else "segments"
        units = PrimitiveUnion(domain, **{key: units})
    elif domain is not None and domain != units.domain:
        raise ValueError("domain: that of the morphology (leave it out)")
    return UnitSet(units, groups=groups)


@dataclass
class UnitDesign(CellDesign):
    """The result of a design of units: those kept (``kept``, a mask of the units of
    ``units``) and, as for :class:`CellDesign`, the densities of the voxels (the coverage
    of the units kept), the presences (``design``) and the tensors: of the last iteration
    (``tensor``) and of the units kept, every one whole (``binary_tensor``, with the rule
    of the optimization)."""

    units: UnitSet | None = None
    kept: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    #: The translations of the units (``n`` x 3) when they moved, None otherwise
    shifts: np.ndarray | None = None
    #: The rotation vectors of the units (``n`` x 3) when they turned, None otherwise
    turns: np.ndarray | None = None
    #: The changes of the weights of the grains (``n``) when they varied, None otherwise
    powers: np.ndarray | None = None

    def refined_properties(self, factor: int = 2, *, tol: float = 1e-6) -> dict[str, float]:
        """Engineering constants of the units kept on a grid ``factor`` times finer, with
        the rule of the optimization (the voxels conduct or stiffen as the ``p``-th power of
        their coverage, sampled as finely as for the optimization, the matrix at the floor):
        constants that drop on refinement call for a finer grid (contacts of the units too
        thin for it)."""
        from morphogen.homogenization.materials import Material
        from morphogen.optimization.topology import THERMAL, tensor_properties

        f = int(factor)
        if f < 1:
            raise ValueError("factor: a positive integer")
        shape = tuple(n * f for n in self.density.shape)
        ss = max(1, int(self.settings.get("supersampling", 4)) // f)
        cover = self.to_microstructure().voxelize(shape=shape, supersampling=ss)
        fraction = np.asarray(cover.data, dtype=float)
        if ss == 1:
            fraction = (fraction == 1).astype(float)
        eps = float(self.settings.get("stiffness_floor", 1e-3))
        p = float(self.settings.get("penalty", 3.0))
        material = self.settings.get(
            "material", {"young": 1.0, "poisson": 0.3, "conductivity": 1.0}
        )
        cell = PeriodicCell(
            shape,
            (float(self.settings.get("voxel_size", 1.0)) / f,) * 3,
            physics="thermal" if self.settings.get("objective") in THERMAL else "elastic",
            material=Material.from_config(material),
            tol=tol,
        )
        tensor, _ = cell.solve(eps + (1.0 - eps) * fraction**p)
        return tensor_properties(tensor, planar=False)

    def to_microstructure(self, domain=None, *, smoothing: float = 0.0):
        """The design as a morphology of the kind of its start: the spheres and segments
        kept, whole (phase 1 the units, phase 0 the matrix), or the tessellation with the
        grains kept in phase 1; ``domain`` and ``smoothing`` have nothing to change."""
        return self.units.realize(
            self.kept,
            {"optimization": dict(self.settings)},
            shifts=self.shifts,
            turns=self.turns,
            powers=self.powers,
        )


class UnitOptimization(CellOptimization):
    """The optimization of a periodic cell whose design variables are the units of a
    microstructure, each kept or removed whole (see the module).

    ``units``: a morphology of spheres and segments (particles, fibres, struts) or a
    tessellation (grains), in a periodic box, the cell; or spheres or segments, with their
    periodic ``domain``. ``groups`` gathers spheres and segments into units
    (:class:`UnitSet`). The box is cut into ``shape`` voxels (cubic, a cell in space);
    ``volume_fraction`` bounds the volume of the units kept (default: that of the start, no
    bound when all its units are present). The other settings are those of
    :class:`CellOptimization`, with the method MMA, no symmetry (that of a random set is
    none) and a projection of the presences (``projection``, its final sharpness).
    ``initial``: the units of the ``start`` (the morphology as it is; random presences for
    grains all of one phase, a uniform density), a ``uniform`` presence, ``random``
    presences, or the presences given.

    ``motion``: the units move too (particles, fibres whole, grains by their germs), each
    within ``travel`` of its start along every axis (default: a quarter of the smallest side
    of the box), by ``step`` voxels at most an iteration; ``turn``: the units turn too about their
    centres (fibres, struts, groups of particles; a sphere turns into itself), within
    ``turn_limit`` degrees about every axis, their ends by ``step`` voxels at most an
    iteration; ``hard_core`` (spheres): the centres of two particles present stay
    ``hard_core (r_i + r_j)`` apart, 1 for particles that may touch but not overlap
    (default: they may overlap, as in Boolean models); ``size_limit`` (grains that move):
    the volume of every grain, kept or not, stays within that factor of its volume at the
    start, larger or smaller, and the germs of two grains no closer than a quarter of their
    mean spacing or than at the start (default: free, the cells growing where the germs
    around them move away); ``weights`` (grains): the weight of each grain varies too (that
    of its Laguerre cells, 0 for Voronoi ones, all the cells of a grain of seeds together),
    within ``weight_limit`` times the square of the mean spacing ``D`` of the germs of its
    start (a face moves by the changes of weight of its two cells over twice the distance of
    their germs), its faces by ``step`` voxels at most an iteration (the weight of each grain
    by the distance to the nearest germ of another grain times that).

    ``method="tobs"`` keeps the presences 0 or 1 at every iteration, without projection
    (TOBS, :mod:`morphogen.optimization.tobs`; the presences alone: motion, turns and
    weights are refused): each step an integer linear program of the flip estimates of the
    units (the changes of the scales of their voxels, the coverage with and without each,
    times the estimates of the voxels of :class:`CellOptimization`, filtered over
    ``filter_radius`` voxels, by default the radius of the median unit: the estimates of an
    absent unit reach into it from the units kept around it), the volume of every unit
    flipping alone exact; ``flip_limit`` 0.05 by default (two units at least: an
    exchange), ``relaxation``, ``window`` and ``tolerance`` as for cells."""

    _holds = False  # whole units, no voxels held

    def __init__(
        self,
        units,
        shape,
        volume_fraction: float | None = None,
        *,
        domain=None,
        groups=None,
        projection: float = 32.0,
        initial="start",
        supersampling: int = 4,
        motion: bool = False,
        travel: float | None = None,
        step: float = 0.5,
        hard_core: float | None = None,
        turn: bool = False,
        turn_limit: float = 90.0,
        size_limit: float | None = None,
        weights: bool = False,
        weight_limit: float = 1.0,
        **kwargs,
    ):
        unit_set = _unit_set(units, domain, groups)
        domain = unit_set.domain
        self.motion = bool(motion)
        self.turn = bool(turn)
        if self.turn and unit_set.partition:
            raise ValueError("turn: grains move by their germs, points that do not turn")
        self.reweight = bool(weights)
        self.weight_limit = float(weight_limit)
        self.spacing = 0.0  # the mean spacing of the germs of grains
        if unit_set.partition:
            self.spacing = (float(domain.volume) / len(unit_set.germs)) ** (1.0 / 3.0)
        if self.reweight:
            if not unit_set.partition:
                raise ValueError("weights: those of grains (Laguerre cells)")
            if not (np.isfinite(self.weight_limit) and self.weight_limit > 0):
                raise ValueError("weight_limit: positive, a fraction of the square of D")
        self.weight_range = self.weight_limit * self.spacing**2  # the largest change
        self.turn_limit = float(turn_limit)
        self.turning = np.zeros(0, dtype=np.int64)
        if self.turn:
            if not 0.0 < self.turn_limit <= 180.0:
                raise ValueError("turn_limit: in (0, 180] degrees")
            side0 = float(np.min(domain.lengths))
            self.turning = np.flatnonzero(unit_set.arm > 1e-9 * side0)  # not lone spheres
            if not len(self.turning):
                raise ValueError("turn: the units are lone spheres, which turn into themselves")
        side = float(np.min(domain.lengths))
        self.travel = 0.25 * side if travel is None else float(travel)
        if self.motion and not 0.0 < self.travel <= 0.5 * side:
            raise ValueError("travel: positive, at most half the smallest side of the box")
        self.step = float(step)
        if (self.motion or self.turn) and not self.step > 0:
            raise ValueError("step: a positive number of voxels an iteration")
        self.hard_core = None if hard_core is None else float(hard_core)
        if self.hard_core is not None:
            if not 0.0 < self.hard_core <= 1.0:
                raise ValueError("hard_core: in (0, 1], a fraction of the sum of two radii")
            alone = unit_set.kind == "primitives" and not len(unit_set.segments)
            if not (self.motion or self.turn) or not alone:
                raise ValueError("hard_core: for particles (spheres alone) that move")
        self.size_limit = None if size_limit is None else float(size_limit)
        if self.size_limit is not None:
            if not (np.isfinite(self.size_limit) and self.size_limit > 1.0):
                raise ValueError(
                    "size_limit: above 1, the factor by which the volume of a grain may "
                    "grow or shrink"
                )
            if not ((self.motion or self.reweight) and unit_set.partition):
                raise ValueError(
                    "size_limit: for grains that move or weigh (particles and fibres keep their "
                    "sizes)"
                )
        shape = tuple(int(n) for n in shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("shape: three positive numbers of voxels")
        if shape[2] == 1:
            raise ValueError("units: a cell in space (nz > 1), as the units are solids")
        spacing = np.asarray(domain.lengths, dtype=float) / np.asarray(shape)
        if np.ptp(spacing) > 1e-6 * spacing.max():
            raise ValueError(
                "shape: cubic voxels, the numbers of voxels in the ratios of the sides of the "
                f"domain {tuple(float(v) for v in domain.lengths)}"
            )
        method = kwargs.get("method", "mma")
        if method not in UNIT_METHODS:
            raise ValueError(
                f"method: a design of units takes one of {UNIT_METHODS} (the method of moving "
                "asymptotes on presences in [0, 1], or TOBS on presences 0 or 1)"
            )
        if kwargs.get("symmetry", "none") != "none":
            raise ValueError("symmetry: a design of units takes 'none' (a random set has none)")
        if method == "tobs" and (self.motion or self.turn or self.reweight):
            raise ValueError(
                "method tobs: the presences of the units alone, 0 or 1 at every iteration; "
                "motion, turn and weights are continuous variables (method mma)"
            )
        kwargs.update(method=method, symmetry="none")
        if method == "tobs":  # few flips, of whole units; estimates reaching into a unit
            kwargs.setdefault("flip_limit", 0.05)
            kwargs.setdefault("filter_radius", max(1.5, unit_set.size(float(spacing[0]))))
        else:  # the units are their own scale
            kwargs.pop("filter_radius", None)
        kwargs.pop("voxel_size", None)  # that of the domain and the grid
        self.units = unit_set
        self.domain = domain
        self.supersampling = int(supersampling)
        self.coverage = unit_set.coverage(shape, supersampling=supersampling)
        everything = np.ones(unit_set.n)
        self.full_fraction = float(self.coverage.union(everything)[0].mean())
        self.start_presence = unit_set.start()
        start_fraction = float(self.coverage.union(self.start_presence)[0].mean())
        if volume_fraction is None:
            if not start_fraction > 0:
                raise ValueError("volume_fraction: the start has no unit present, give one")
            volume_fraction = min(start_fraction, 1.0 - 1e-9)
        if isinstance(initial, str):
            if initial not in UNIT_INITIAL:
                raise ValueError(f"initial: one of {UNIT_INITIAL}, or presences of the units")
            if initial == "start" and unit_set.partition and np.ptp(self.start_presence) == 0:
                warnings.warn(
                    "initial: the grains of the start are all of one phase, a uniform density "
                    "that no derivative makes uneven; the presences start at random about the "
                    "volume fraction",
                    stacklevel=2,
                )
                initial = "random"
        else:
            initial = np.asarray(initial, dtype=float)
            if initial.shape != (unit_set.n,):
                raise ValueError(f"initial: the presences of the {unit_set.n} units")
            if not np.all(np.isfinite(initial)) or initial.min() < 0 or initial.max() > 1:
                raise ValueError("initial: presences in [0, 1]")
        super().__init__(
            shape,
            volume_fraction,
            voxel_size=float(spacing[0]),
            projection=projection,
            initial="uniform",
            **kwargs,
        )
        self.initial = initial
        size = unit_set.size(float(spacing[0]))
        if size < 2.0:
            warnings.warn(
                f"units: {unit_set.noun} of a median radius of {size:.1f} voxels; a finer "
                "grid (3 voxels or more) resolves their contacts, which carry the flux",
                stacklevel=2,
            )
        self.start_tensor = None
        if self.objective == "target_conductivity" and not unit_set.partition:
            if not (self.motion or self.turn):  # units that move may conduct more
                self._check_start()

    def _check_start(self) -> None:
        """Tell the target conductivities along the axes above those of all the units:
        the homogenized tensor grows with the conductivity of every voxel, so removing
        units only lowers it, and no subset of them reaches such a target."""
        cell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics="thermal",
            material=self.material,
            cases=self.cases,
            tol=self.solver_tol,
        )
        density = self.coverage.union(np.ones(self.units.n))[0].reshape(self.shape)
        self.start_tensor, _ = cell.solve(self.eps + (1.0 - self.eps) * density**self.penalty)
        target, start = np.diag(self.target), np.diag(self.start_tensor)[:3]
        above = [
            f"{'xyz'[i]}: {target[i]:.3g} > {start[i]:.3g}"
            for i in range(3)
            if np.isfinite(target[i]) and target[i] > start[i] * (1 + 1e-6)
        ]
        if above:
            warnings.warn(
                f"target: conductivities above those of all the {self.units.noun} ("
                + ", ".join(above)
                + "): removing units only lowers them, and the design comes as close as it "
                "can",
                stacklevel=3,
            )

    def settings(self) -> dict:
        out = super().settings()
        if self.method == "tobs":  # the presences themselves, binary: no projection
            out.pop("projection", None)
        else:
            out.pop("filter_radius", None)
        out.update(
            design="units",
            units=self.units.noun,
            count=self.units.n,
            supersampling=self.supersampling,
            initial=self.initial if isinstance(self.initial, str) else "given",
        )
        if self.motion:
            out.update(motion=True, travel=self.travel)
        if self.turn:
            out.update(turn=True, turn_limit=self.turn_limit)
        if self.motion or self.turn:
            out["step"] = self.step
            if self.hard_core is not None:
                out["hard_core"] = self.hard_core
            if self.size_limit is not None:
                out["size_limit"] = self.size_limit
        if self.reweight:
            out.update(weights=True, weight_limit=self.weight_limit, step=self.step)
            if self.size_limit is not None:
                out["size_limit"] = self.size_limit
        return out

    def initial_presence(self, rng: np.random.Generator) -> np.ndarray:
        """The presences of the start: those of the morphology (``start``), the volume
        fraction over that of all the units (``uniform``), noise about it (``random``), or
        those given."""
        n = self.units.n
        rng = np.random.default_rng() if rng is None else rng
        if not isinstance(self.initial, str):
            return np.array(self.initial, dtype=float)
        if self.initial == "start":
            return self.start_presence.copy()
        v = min(1.0, self.volume_fraction / max(self.full_fraction, 1e-12))
        if self.initial == "uniform":
            return np.full(n, v)
        return np.clip(v + 0.25 * min(v, 1 - v) * (2 * rng.random(n) - 1), 0.0, 1.0)

    def _hard_core(self, shifts, turns, y):
        """The overlap of the particles present beyond their hard cores: the sum over the
        pairs of different units closer than ``hard_core (r_i + r_j)`` of
        ``y_i y_j (1 - d / d_min)^2``, and its derivatives with respect to the presences of
        the units and to the centres of the spheres (as placed)."""
        from scipy.spatial import cKDTree

        spheres, _ = self.units.moved(shifts, turns)
        n = self.units.n
        lower = np.asarray(self.domain.lower, dtype=float)
        period = np.asarray(self.domain.lengths, dtype=float)
        centres = np.mod(spheres.centers - lower, period)
        centres[centres >= period] = 0.0
        radii = spheres.radii
        tree = cKDTree(centres, boxsize=period)
        pairs = tree.query_pairs(self.hard_core * 2.0 * float(radii.max()), output_type="ndarray")
        unit = self.units.unit_of_primitive
        value, d_y, d_c = 0.0, np.zeros(n), np.zeros((len(radii), 3))
        if len(pairs):
            pairs = pairs[unit[pairs[:, 0]] != unit[pairs[:, 1]]]  # a unit moves rigidly
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            gap = centres[i] - centres[j]
            gap -= period * np.round(gap / period)
            dist = np.maximum(np.linalg.norm(gap, axis=1), 1e-12)
            least = self.hard_core * (radii[i] + radii[j])
            lack = np.maximum(0.0, 1.0 - dist / least)
            ui, uj = unit[i], unit[j]
            both = y[ui] * y[uj]
            value = float(np.sum(both * lack**2))
            np.add.at(d_y, ui, y[uj] * lack**2)
            np.add.at(d_y, uj, y[ui] * lack**2)
            push = (-2.0 * both * lack / least / dist)[:, None] * gap  # d / d c_i
            np.add.at(d_c, i, push)
            np.add.at(d_c, j, -push)
        return value, d_y, d_c

    def _grain_sizes(self, cov: Coverage, start: np.ndarray):
        """The changes of size of the grains, ``ln(V / V0)`` (``V`` the volume of a grain's
        soft cells, ``V0`` that at the start, a voxel at least) and, under a ``size_limit``,
        their constraints ``(ln(V / V0) / ln size_limit)^2 - 1 <= 0``, one a grain, with their
        derivatives with respect to the translations and the weights of the grains (``n`` x
        ``n`` x 4)."""
        volume = np.maximum(cov.per_unit(), 1e-12)
        log = np.log(volume / start)
        if self.size_limit is None:
            return log, None, None
        bound = np.log(self.size_limit)
        jac = cov.volume_germs() * (2.0 * log / bound**2 / volume)[:, None, None]
        return log, (log / bound) ** 2 - 1.0, jac

    def _germ_spacing(self, shifts):
        """The germs of different grains closer than :data:`GERM_SPACING` of the mean
        spacing of the germs and than at the start: the sum over such pairs of
        ``(1 - d / d_min)^2``, ``d_min`` the lesser of the two, and its derivatives with
        respect to the translations of the grains (``n`` x 3)."""
        from scipy.spatial import cKDTree

        units = self.units
        lower = np.asarray(self.domain.lower, dtype=float)
        period = np.asarray(self.domain.lengths, dtype=float)
        germs = np.mod(units.moved_germs(shifts) - lower, period)
        germs[germs >= period] = 0.0
        least = GERM_SPACING * (float(self.domain.volume) / len(germs)) ** (1.0 / 3.0)
        pairs = cKDTree(germs, boxsize=period).query_pairs(least, output_type="ndarray")
        d_g = np.zeros((len(germs), 3))
        value = 0.0
        if len(pairs):
            pairs = pairs[units.unit_of_cell[pairs[:, 0]] != units.unit_of_cell[pairs[:, 1]]]
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            gap = germs[i] - germs[j]
            gap -= period * np.round(gap / period)
            dist = np.maximum(np.linalg.norm(gap, axis=1), 1e-12)
            start = units.germs[i] - units.germs[j]  # as close at the start, then
            start -= period * np.round(start / period)
            least = np.minimum(least, np.linalg.norm(start, axis=1))
            lack = np.maximum(0.0, 1.0 - dist / np.maximum(least, 1e-12))
            value = float(np.sum(lack**2))
            push = (-2.0 * lack / np.maximum(least, 1e-12) / dist)[:, None] * gap  # d / d g_i
            np.add.at(d_g, i, push)
            np.add.at(d_g, j, -push)
        d_units = np.stack(
            [np.bincount(units.unit_of_cell, d_g[:, a], units.n) for a in range(3)], axis=1
        )
        return value, d_units

    def _places(self, z):
        """The translations, the rotation vectors and the changes of weight of the units in
        the variables ``z`` (None for those that do not move, turn or weigh)."""
        n_units = self.units.n
        offset = n_units
        shifts = turns = powers = None
        if self.motion:
            shifts = self.travel * z[offset : offset + 3 * n_units].reshape(n_units, 3)
            offset += 3 * n_units
        if self.turn:
            k = len(self.turning)
            turns = np.zeros((n_units, 3))
            limit = np.radians(self.turn_limit)
            turns[self.turning] = limit * z[offset : offset + 3 * k].reshape(k, 3)
            offset += 3 * k
        if self.reweight:
            powers = self.weight_range * z[offset : offset + n_units]
        return shifts, turns, powers

    def _variables(self, x):
        """The variables of the start, their bounds and the largest step of each: the
        presences, then the translations over the travel, then the rotation vectors over
        the limit of the units that turn, all of them in [-1, 1] but the presences."""
        n_units = self.units.n
        parts, lower, move = [x], [np.zeros(n_units)], [np.full(n_units, self.move)]
        if self.motion:
            parts.append(np.zeros(3 * n_units))
            lower.append(-np.ones(3 * n_units))
            move.append(np.full(3 * n_units, self.step * self.voxel_size / (2.0 * self.travel)))
        if self.turn:
            k = len(self.turning)
            limit = np.radians(self.turn_limit)
            angle = self.step * self.voxel_size / self.units.arm[self.turning]  # the ends
            parts.append(np.zeros(3 * k))
            lower.append(-np.ones(3 * k))
            move.append(np.repeat(np.minimum(angle / (2.0 * limit), 0.25), 3))
        if self.reweight:  # faces by step voxels at most: the weights by the nearest germs
            near = self._nearest_germs()
            if self.motion:  # that may come as close as the spacing of the germs allows
                near = np.minimum(near, GERM_SPACING * self.spacing)
            step = near * self.step * self.voxel_size / self.weight_range
            parts.append(np.zeros(n_units))
            lower.append(-np.ones(n_units))
            move.append(np.minimum(step / 2.0, 0.25))
        return np.concatenate(parts), np.concatenate(lower), np.concatenate(move)

    def _nearest_germs(self) -> np.ndarray:
        """The distance from each grain to the nearest germ of another grain, at the start:
        a face moves by the changes of weight of its two cells over twice the distance of
        their germs, so that the weight of a grain changes by that distance times a length
        to move its faces by that length at most."""
        from scipy.spatial import cKDTree

        units = self.units
        lower = np.asarray(self.domain.lower, dtype=float)
        period = np.asarray(self.domain.lengths, dtype=float)
        germs = np.mod(units.germs - lower, period)
        germs[germs >= period] = 0.0
        k = min(len(germs), 32)
        dist, idx = cKDTree(germs, boxsize=period).query(germs, k=k)
        other = units.unit_of_cell[idx] != units.unit_of_cell[:, None]
        nearest = np.where(other, dist, np.inf).min(axis=1)  # each cell's
        nearest[~np.isfinite(nearest)] = self.spacing  # no other grain among the 32 nearest
        out = np.full(units.n, np.inf)
        np.minimum.at(out, units.unit_of_cell, nearest)
        return np.maximum(out, 1e-3 * self.spacing)

    def run(self, rng: np.random.Generator | None = None, callback=None) -> UnitDesign:
        """Optimize the presences (with ``motion`` and ``turn``, the translations and the
        rotations of the units too); ``callback(iteration, density, objective)`` is called
        every iteration and stops the optimization there when it returns True (the units of
        presence above 1/2 so far). With a ``hard_core``, the design and its history end at the
        last iteration whose particles kept are apart, if one of the last ten is and no later one
        keeps more than twice as many."""
        rng = np.random.default_rng() if rng is None else rng
        if self.method == "tobs":
            return self._tobs(rng, callback)
        t0 = time.perf_counter()
        n = int(np.prod(self.shape))
        n_units = self.units.n
        cell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            cases=self.cases,
            tol=self.solver_tol,
        )
        p, eps = self.penalty, self.eps
        beta = 1.0 if self.projection > 0 else 0.0
        hard = self.hard_core is not None
        sized = self.size_limit is not None
        moving = self.motion or self.turn or self.reweight
        n_cons = 1 + self.extra_constraints()  # a grain each, and their germs if they move
        n_cons += int(hard) + (n_units + int(self.motion) if sized else 0)
        z, lower, move = self._variables(self.initial_presence(rng))
        mma = MMA(len(z), n_cons, lower, 1.0, move=move)
        grains = self.units.partition  # they move by their germs
        n_primitives = len(self.units.unit_of_primitive) if moving and not grains else 0
        unit = self.units.unit_of_primitive if moving and not grains else None
        limit = np.radians(self.turn_limit)

        def per_unit(values):  # sums over the primitives (or spheres) of each unit
            owner = unit[: len(values)]
            return np.stack(
                [np.bincount(owner, values[:, d], minlength=n_units) for d in range(3)], axis=1
            )

        hist = {
            "iteration": [],
            "objective": [],
            "volume": [],
            "change": [],
            "beta": [],
            "solver_iterations": [],
            "kept": [],
        }
        if self.motion:
            hist["moved"] = []  # the largest translation of a unit kept, in voxels
        if self.turn:
            hist["turned"] = []  # the largest rotation of a unit kept, in degrees
        if (self.motion or self.reweight) and grains:
            hist["resized"] = []  # the largest factor of the volume of a grain, kept or not
        if self.reweight:
            hist["reweighted"] = []  # the largest move of a face by a weight, in voxels
        start_sizes = None  # the volumes of the grains at the start, in voxels (one at least)
        logs = None
        scale0 = None
        converged = False
        it = 0
        tensor = np.full((6, 6), np.nan)
        value = np.nan
        shifts = turns = powers = None
        held = None  # the last design evaluated, after the start, whose hard cores hold
        for it in range(1, self.iterations + 1):
            seen = z  # the point evaluated last (its sizes within their bounds)
            x = z[:n_units]
            y = heaviside(x, beta) if beta > 0 else x
            shifts, turns, powers = self._places(z)
            arms = None
            if moving:
                cov = self.units.smooth_coverage(
                    self.shape,
                    shifts,
                    supersampling=self.supersampling,
                    turns=turns,
                    powers=powers,
                )
                if self.turn:
                    arms = self.units.arms(turns)
            else:
                cov = self.coverage
            density, other = cov.union(y)
            density = density.reshape(self.shape)
            s = eps + (1.0 - eps) * density**p
            ds = (1.0 - eps) * p * np.maximum(density, 1e-12) ** (p - 1)
            before = cell.iterations
            tensor, energies = cell.solve(s)
            value, grad_s, extra = self.objective_value(tensor, cell, energies, it)
            dy = heaviside_derivative(x, beta)

            def places(ends_a, ends_b, arms=arms):
                """The derivatives with respect to the translations and the rotations of the
                units, from those with respect to the ends of their primitives."""
                out = []
                if self.motion:
                    out.append(per_unit(ends_a + ends_b).ravel() * self.travel)
                if self.turn:
                    twist = np.einsum("kij,ki->kj", arms[0][: len(ends_a)], ends_a)
                    twist += np.einsum("kij,ki->kj", arms[1][: len(ends_b)], ends_b)
                    out.append(per_unit(twist)[self.turning].ravel() * limit)
                return out

            def to_design(g, factor=ds, cov=cov, other=other, y=y, dy=dy):
                """Derivatives with respect to the variables (chain rule through the
                interpolation, the union or the sum of the units, their projection and, with
                motion, their translations and rotations)."""
                g = np.asarray(g).reshape(self.shape) * factor
                out = [cov.transpose(g, other) * dy]
                if moving and grains:  # the germs of each grain, together, and its weight
                    d = cov.transpose_germs(g, other, y)
                    if self.motion:
                        out.append(d[:, :3].ravel() * self.travel)
                    if self.reweight:
                        out.append(d[:, 3] * self.weight_range)
                elif moving:
                    out += places(*cov.transpose_ends(g, other, y, n_primitives))
                return np.concatenate(out)

            g_z = to_design(grad_s)
            g_v = to_design(np.full(self.shape, 1.0 / n), 1.0)
            volume = float(density.mean())
            if scale0 is None:
                scale0 = 10.0 / max(abs(value), 1e-12)
            cons = [volume / self.volume_fraction - 1.0] + [c for c, _ in extra]
            grads = [g_v / self.volume_fraction] + [to_design(g) for _, g in extra]
            if hard:  # a pair may lack 2 % of its distance at most
                overlap, d_y, d_c = self._hard_core(shifts, turns, y)
                cons.append(overlap / HARD_CORE_SLACK - 1.0)
                grads.append(np.concatenate([d_y * dy, *places(d_c, np.zeros_like(d_c))])
                             / HARD_CORE_SLACK)  # fmt: skip
                whole = (x > 0.5).astype(float)  # the particles kept, as in the design
                if it > 1 and self._hard_core(shifts, turns, whole)[0] <= HARD_CORE_SLACK:
                    held = it, z, value, tensor
            if (self.motion or self.reweight) and grains:  # their sizes (no change at first)
                if start_sizes is None:
                    start_sizes = np.maximum(cov.per_unit(), 1.0)
                logs, sizes, jac = self._grain_sizes(cov, start_sizes)
                if sized:  # each grain within the factor of its volume at the start
                    cons += list(sizes)
                    for row in jac:
                        parts = [np.zeros(n_units)]
                        if self.motion:
                            parts.append(row[:, :3].ravel() * self.travel)
                        if self.reweight:
                            parts.append(row[:, 3] * self.weight_range)
                        grads.append(np.concatenate(parts))
                if sized and self.motion:  # their germs apart, 2 % short at most
                    close, d_close = self._germ_spacing(shifts)
                    root = np.sqrt(close)  # a norm of the lacks, of slopes that stay bounded
                    slack = np.sqrt(HARD_CORE_SLACK)
                    cons.append(root / slack - 1.0)
                    d_root = d_close / (2.0 * root * slack) if root > 0 else 0.0 * d_close
                    tail = [np.zeros(n_units)] if self.reweight else []
                    grads.append(np.concatenate([np.zeros(n_units),
                                                 d_root.ravel() * self.travel, *tail]))  # fmt: skip
            z_new = mma.update(z, scale0 * value, scale0 * g_z, cons, np.array(grads))
            z_new = np.clip(z_new, mma.xmin, mma.xmax)
            if held is not None:  # no design where the first steps empty the cell for the volume
                few, more = (np.count_nonzero(v[:n_units] > 0.5) for v in (held[1], z_new))
                held = held if more <= 2 * few else None
            change = float(np.max(np.abs(z_new[:n_units] - z[:n_units])))
            if moving:  # a tenth of a voxel at the ends counts as the tolerance
                before_s, before_t, before_w = self._places(z)
                after_s, after_t, after_w = self._places(z_new)
                moved = 0.0
                if self.motion:
                    moved = np.abs(after_s - before_s).max()
                if self.turn:
                    angles = np.linalg.norm(after_t - before_t, axis=1)
                    moved = max(moved, float(np.max(angles * self.units.arm)))
                if self.reweight:  # the faces, by the changes of weight over 2 D
                    faces = np.abs(after_w - before_w).max() / (2.0 * self.spacing)
                    moved = max(moved, float(faces))
                change = max(change, moved / self.voxel_size * self.tolerance * 10.0)
            z = z_new
            hist["iteration"].append(it)
            hist["objective"].append(float(value))
            hist["volume"].append(volume)
            hist["change"].append(change)
            hist["beta"].append(beta)
            hist["solver_iterations"].append(cell.iterations - before)
            end = seen if held is not None and held[0] == it else z  # the design if it ends here
            kept_now = end[:n_units] > 0.5
            hist["kept"].append(int(np.count_nonzero(kept_now)))
            if self.motion:
                far = np.linalg.norm(shifts, axis=1)[kept_now]
                hist["moved"].append(float(far.max(initial=0.0)) / self.voxel_size)
            if self.turn:
                angle = np.degrees(np.linalg.norm(turns, axis=1))[kept_now]
                hist["turned"].append(float(angle.max(initial=0.0)))
            if logs is not None:
                hist["resized"].append(float(np.exp(np.abs(logs).max(initial=0.0))))
            if self.reweight:
                faces = np.abs(powers).max(initial=0.0) / (2.0 * self.spacing)
                hist["reweighted"].append(float(faces) / self.voxel_size)
            if callback is not None and callback(it, density, value) is True:
                break  # stopped by the caller: the units kept so far
            done = change < self.tolerance
            sharp = beta == 0.0 or beta >= self.projection
            if done and sharp:
                converged = True
                break
            if beta > 0 and not sharp and (done or it % 40 == 0):
                beta = min(2.0 * beta, self.projection)
                if sized:  # the presences afresh, the grains where they were going
                    mma.reset(fresh=np.arange(len(z)) < n_units)
                else:
                    mma.reset()
        if sized:  # the last step, never evaluated, may throw sizes past their bounds
            z = seen
        if held is not None and it - held[0] < 10:  # or particles into each other: the run
            converged = converged and held[0] == it  # up to that design, unless far behind
            it, z, value, tensor = held
            hist = {key: values[:it] for key, values in hist.items()}
        kept = z[:n_units] > 0.5  # the presences projected above 1/2
        shifts, turns, powers = self._places(z)
        if hard and self._hard_core(shifts, turns, kept.astype(float))[0] > HARD_CORE_SLACK:
            warnings.warn(
                "hard_core: some of the particles kept are closer than their hard cores, as in "
                "the last designs evaluated (more iterations, fewer particles or a larger "
                "hard_core may part them)",
                stacklevel=2,
            )
        if moving:
            exact = self.units.coverage(
                self.shape,
                supersampling=self.supersampling,
                shifts=shifts,
                turns=turns,
                powers=powers,
            )
        else:
            exact = self.coverage
        density = exact.union(kept.astype(float))[0].reshape(self.shape)
        # the units kept, every one whole (and moved), with the rule of the optimization
        dcell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            tol=1e-6,
        )
        design_tensor, _ = dcell.solve(eps + (1.0 - eps) * density**p)
        return UnitDesign(
            density=density,
            design=z,
            tensor=tensor,
            binary_tensor=design_tensor,
            objective=float(value),
            volume_fraction=float(density.mean()),
            binary_fraction=float(np.mean(density > 0.5)),
            iterations=it,
            converged=converged,
            history=hist,
            settings=self.settings(),
            time_s=time.perf_counter() - t0,
            units=self.units,
            kept=kept,
            shifts=shifts,
            turns=turns,
            powers=powers,
        )

    # -- binary presences (TOBS) -----------------------------------------------------------

    def _binary_presence(self, rng: np.random.Generator) -> np.ndarray:
        """The presences that TOBS starts from, 0 or 1: those of the start (its units, the
        presences given of 1/2 or more), all the units (``uniform``), or each unit at random
        with the probability of the uniform presence (``random``)."""
        if isinstance(self.initial, str) and self.initial == "uniform":
            return np.ones(self.units.n)
        if isinstance(self.initial, str) and self.initial == "random":
            v = min(1.0, self.volume_fraction / max(self.full_fraction, 1e-12))
            return (rng.random(self.units.n) < v).astype(float)
        return (self.initial_presence(rng) >= 0.5).astype(float)

    def _unit_estimates(self, gradient, solid, change, filt) -> np.ndarray:
        """The flip estimates of the units: the sum over the voxels of each of the changes of
        their scales when it alone flips (``change``, entry by entry, over ``1 - eps``) times
        the estimates of the voxels (those of :class:`CellOptimization`: of their own on the
        voxels covered whole, ``solid``, none elsewhere, then filtered)."""
        voxels = self._flip_estimates(gradient, solid, filt).ravel()
        cov = self.coverage
        return np.bincount(cov.cols, weights=voxels[cov.rows] * change, minlength=self.units.n)

    def _tobs(self, rng, callback) -> UnitDesign:
        """TOBS on the presences of the units (:mod:`morphogen.optimization.tobs`): 0 or 1 at
        every iteration, the flip estimates of the units averaged with those of the iteration
        before, the volume of each unit flipping alone exact (its coverage with and without
        it, the others as they are). Returns the best units evaluated that meet the
        constraints (the last, when none do)."""
        from morphogen.optimization.filters import DensityFilter
        from morphogen.optimization.tobs import SLACK, binary_step, relaxed_changes, settled

        t0 = time.perf_counter()
        n_units = self.units.n
        cov = self.coverage
        cell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            cases=self.cases,
            tol=self.solver_tol,
        )
        filt = DensityFilter(self.shape, self.filter_radius)
        p, eps = self.penalty, self.eps
        y = self._binary_presence(rng)
        flips = max(self.flip_limit * n_units, 2.0)  # an exchange of two units at least
        keys = ("iteration", "objective", "volume", "change", "beta", "solver_iterations",
                "kept", "added", "removed")  # fmt: skip
        hist = {key: [] for key in keys}
        if self.extra_constraints():
            hist["constraint"] = []  # the largest, relative: met at 0 and below
        previous = None
        evaluated = None  # the solution of the design, kept while no unit flips
        converged = False
        best = None  # the best units evaluated that meet the constraints
        it = 0
        tensor = np.full((6, 6), np.nan)
        value = np.nan
        for it in range(1, self.iterations + 1):
            density, other = cov.union(y)
            if evaluated is None:
                before = cell.iterations
                s = eps + (1.0 - eps) * density.reshape(self.shape) ** p
                tensor, energies = cell.solve(s)
                evaluated = (tensor, energies)
                solved = cell.iterations - before
            else:  # the same units: their solution again
                tensor, energies = evaluated
                solved = 0
            value, grad_s, extra = self.objective_value(tensor, cell, energies, it)
            without, with_unit = cov.flip(y, density, other)
            change = with_unit**p - without**p  # the scales over 1 - eps, a unit flipping
            solid = density >= 1.0 - 1e-9  # the voxels covered whole
            gradients = [grad_s, *(g for _, g in extra)]
            estimates = [self._unit_estimates(g, solid, change, filt) for g in gradients]
            if previous is not None:  # the mean with the last iteration's, for stability
                estimates = [0.5 * (a + b) for a, b in zip(estimates, previous, strict=True)]
            previous = estimates
            volume = float(density.mean())
            hist["iteration"].append(it)
            hist["objective"].append(float(value))
            hist["volume"].append(volume)
            hist["beta"].append(0.0)
            hist["solver_iterations"].append(solved)
            hist["kept"].append(int(y.sum()))
            if "constraint" in hist:
                hist["constraint"].append(float(max(c for c, _ in extra)))
            met = volume <= self.volume_fraction + 1e-12 and all(c <= SLACK for c, _ in extra)
            if met and (best is None or value < best[0]):
                best = (float(value), y.copy(), tensor)
            done = met and settled(hist["objective"], self.window, self.tolerance)
            stop = callback is not None and callback(it, density.reshape(self.shape), value)
            if done or stop is True or it == self.iterations:
                converged = done
                for key in ("added", "removed", "change"):
                    hist[key].append(0)
                break
            volumes = np.bincount(cov.cols, weights=with_unit - without, minlength=n_units)
            values = [volume, *(c + 1.0 for c, _ in extra)]  # the others: g / G - 1 <= 0
            limits = [self.volume_fraction] + [1.0] * len(extra)
            dy, _ = binary_step(
                y,
                estimates[0],
                np.array([volumes / cov.n_voxels, *estimates[1:]]),
                relaxed_changes(values, limits, self.relaxation),
                flips,
            )
            added, removed = int(np.count_nonzero(dy > 0)), int(np.count_nonzero(dy < 0))
            hist["added"].append(added)
            hist["removed"].append(removed)
            hist["change"].append((added + removed) / n_units)
            if added + removed:
                y = y + dy
                evaluated = None
        if best is not None:
            value, y, tensor = best
        kept = y > 0.5
        density = cov.union(kept.astype(float))[0].reshape(self.shape)
        # the units kept, every one whole, with the rule of the optimization
        dcell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            tol=1e-6,
        )
        design_tensor, _ = dcell.solve(eps + (1.0 - eps) * density**p)
        return UnitDesign(
            density=density,
            design=y.copy(),
            tensor=tensor,
            binary_tensor=design_tensor,
            objective=float(value),
            volume_fraction=float(density.mean()),
            binary_fraction=float(np.mean(density > 0.5)),
            iterations=it,
            converged=converged,
            history=hist,
            settings=self.settings(),
            time_s=time.perf_counter() - t0,
            units=self.units,
            kept=kept,
        )
