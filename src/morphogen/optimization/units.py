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
most). The design is the units kept, moved.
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
#: The sum of the squares of the relative lacks of distance that the hard cores allow: a
#: pair of particles 2 % closer than their hard cores, or many pairs less
HARD_CORE_SLACK = 0.02**2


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
    #: The derivatives of the fractions with respect to the translation of their unit
    #: (one row of 3 per entry; the smoothed coverage of units that move), or None
    grads: np.ndarray | None = None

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

    def transpose_shifts(self, g, other, presence) -> np.ndarray:
        """The derivatives with respect to the translations of the units (``n_units`` x 3)
        of a function of the densities, from its derivatives ``g`` with respect to the
        densities (``other``: from :meth:`union` at the same ``presence``)."""
        if self.grads is None:
            raise ValueError("coverage: no derivatives with respect to translations")
        g = np.asarray(g, dtype=float).ravel()
        weights = g[self.rows] * np.asarray(presence, dtype=float)[self.cols] * other
        return np.stack(
            [
                np.bincount(self.cols, weights=weights * self.grads[:, d], minlength=self.n_units)
                for d in range(3)
            ],
            axis=1,
        )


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
    derivatives with respect to a translation of the primitive: voxels (flat indices, the
    periodic images folded in), fractions and their gradients."""
    reach = radius + width
    lo = np.empty(3, np.int64)
    hi = np.empty(3, np.int64)
    for d in range(3):
        lo[d] = int(np.floor((min(a[d], b[d]) - reach) / h[d]))
        hi[d] = int(np.floor((max(a[d], b[d]) + reach) / h[d]))
    size = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
    voxels = np.empty(size, np.int64)
    values = np.empty(size)
    grads = np.empty((size, 3))
    axis = b - a
    length2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]
    point = sphere or length2 <= 0.0
    length = np.sqrt(length2)
    corner = 0.5 * np.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
    inv = 1.0 / ss**3
    count = 0
    q = np.empty(3)
    v = np.empty(3)
    g = np.empty(3)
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
                                if dphi > 0.0 and d > 0.0:
                                    for c in range(3):
                                        g[c] += dphi * v[c] / d
                                continue
                            # flat caps: a radial step times an axial one
                            for c in range(3):
                                v[c] = q[c] - s * axis[c]
                            d = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                            radial, dradial = _step(radius - d, width)
                            axial, daxial = _step(min(s, 1.0 - s) * length, width)
                            acc += radial * axial
                            sign = -1.0 if s < 0.5 else 1.0  # how the nearest cap moves
                            for c in range(3):
                                gr = dradial * v[c] / d if (dradial > 0.0 and d > 0.0) else 0.0
                                g[c] += gr * axial + radial * daxial * sign * axis[c] / length
                if acc > 0.0:
                    voxels[count] = ((i % shape[0]) * shape[1] + j % shape[1]) * shape[
                        2
                    ] + k % shape[2]
                    values[count] = acc * inv
                    for c in range(3):
                        grads[count, c] = g[c] * inv
                    count += 1
    return voxels[:count], values[:count], grads[:count]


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
        if self.n < 2:
            raise ValueError("units: at least two")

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

    def size(self, voxel: float) -> float:
        """The radius of the median unit in voxels: that of the spheres and segments; for
        grains, half the edge of the cube of their mean volume."""
        if self.kind == "grains":
            return 0.5 * (float(self.domain.volume) / self.n) ** (1.0 / 3.0) / voxel
        return float(np.median(np.concatenate([self.spheres.radii, self.segments.radii]))) / voxel

    def moved(self, shifts=None):
        """The spheres and segments with every unit translated by its row of ``shifts``
        (``n`` x 3), or as they are."""
        if shifts is None:
            return self.spheres, self.segments
        from morphogen.primitives import Segments, Spheres

        if self.kind == "grains":
            raise ValueError("shifts: grains tile the cell, they do not move")
        shifts = np.asarray(shifts, dtype=float).reshape(self.n, 3)
        by = shifts[self.unit_of_primitive]
        n_s = len(self.spheres)
        spheres = Spheres(self.spheres.centers + by[:n_s], self.spheres.radii)
        segments = Segments(
            self.segments.start + by[n_s:],
            self.segments.end + by[n_s:],
            self.segments.radii,
            self.segments.round_caps,
        )
        return spheres, segments

    def smooth_coverage(
        self, shape, shifts=None, *, supersampling: int = 4, width: float | None = None
    ) -> Coverage:
        """The coverage of the voxels by the units translated by ``shifts``, smoothed across
        their surfaces over ``width`` (default: a voxel), with its derivatives with respect
        to the translations (:attr:`Coverage.grads`): an entry per primitive and voxel, the
        primitives of a unit sharing its presence."""
        if self.kind == "grains":
            raise ValueError("motion: grains tile the cell, they do not move")
        shape = tuple(int(n) for n in shape)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling: an integer between 1 and 6")
        h = np.asarray(self.domain.lengths, dtype=float) / np.asarray(shape)
        width = float(h.max()) if width is None else float(width)
        lower = np.asarray(self.domain.lower, dtype=float)
        spheres, segments = self.moved(shifts)
        size = np.asarray(shape, dtype=np.int64)
        rows, cols, values, grads = [], [], [], []
        primitives = [(c, c, r, True) for c, r in zip(spheres.centers, spheres.radii, strict=True)]
        primitives += [
            (a, b, r, False)
            for a, b, r in zip(segments.start, segments.end, segments.radii, strict=True)
        ]
        for unit, (a, b, r, sphere) in zip(self.unit_of_primitive, primitives, strict=True):
            vox, val, grad = _smooth_samples(
                a - lower, b - lower, float(r), sphere, segments.round_caps, h, size, ss, width
            )
            if len(vox) != len(np.unique(vox)):  # a primitive wider than the cell: its images
                where, inverse = np.unique(vox, return_inverse=True)
                val = np.minimum(np.bincount(inverse, weights=val), 1.0)
                grad = np.stack(
                    [np.bincount(inverse, weights=grad[:, d]) for d in range(3)], axis=1
                )
                vox = where
            rows.append(vox)
            cols.append(np.full(len(vox), unit))
            values.append(val)
            grads.append(grad)
        return Coverage(
            np.concatenate(rows),
            np.concatenate(cols),
            np.concatenate(values),
            int(np.prod(shape)),
            self.n,
            grads=np.concatenate(grads),
        )

    def coverage(self, shape, *, supersampling: int = 4, shifts=None) -> Coverage:
        """The fraction of each voxel of the grid ``shape`` on the box inside each unit
        (``supersampling**3`` samples a voxel; the periodic images of the units included,
        a sample inside two primitives of a unit counted once), the units translated by
        ``shifts`` (``n`` x 3) if given."""
        from morphogen.domain import Grid

        shape = tuple(int(n) for n in shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("shape: three positive numbers of voxels")
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling: an integer between 1 and 6")
        fine = tuple(n * ss for n in shape)
        n_voxels = int(np.prod(shape))
        if self.kind == "grains":
            labels = self.micro.labels(grid=Grid(self.domain, fine)).data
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
        spheres, segments = self.moved(shifts)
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

    def realize(self, kept, metadata: dict | None = None, shifts=None):
        """The morphology of the units ``kept`` (a mask): the spheres and segments kept,
        translated by ``shifts`` if given (their centres and midpoints brought back into the
        box), or the tessellation with the grains kept in phase 1 and the others in phase
        0."""
        from morphogen.models.base import Microstructure
        from morphogen.models.union import PrimitiveUnion
        from morphogen.primitives import Segments, Spheres

        kept = np.asarray(kept, dtype=bool)
        if self.kind == "grains":
            data = self.micro.to_dict()
            data["geometry"]["cell_phases"] = kept[self.unit_of_cell].astype(int).tolist()
            data["model"] = None
            data["seed"] = None
            extra = {k: v for k, v in (data.get("metadata") or {}).items() if k != "summary"}
            data["metadata"] = {**extra, **(metadata or {})}
            return Microstructure.from_dict(data)
        mask = kept[self.unit_of_primitive]
        n_s = len(self.spheres)
        spheres, segments = self.moved(shifts)
        if shifts is not None:  # the reference points inside the periodic box
            lower = np.asarray(self.domain.lower, dtype=float)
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
            self.kept, {"optimization": dict(self.settings)}, shifts=self.shifts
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
    ``initial``: the units of the ``start`` (the morphology as it is), a ``uniform``
    presence, ``random`` presences, or the presences given.

    ``motion``: the units move too (particles, fibres whole; not grains), each within
    ``travel`` of its start along every axis (default: a quarter of the smallest side of the
    box), by ``step`` voxels at most an iteration; ``hard_core`` (spheres): the centres of
    two particles present stay ``hard_core (r_i + r_j)`` apart, 1 for particles that may
    touch but not overlap (default: they may overlap, as in Boolean models)."""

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
        **kwargs,
    ):
        unit_set = _unit_set(units, domain, groups)
        domain = unit_set.domain
        self.motion = bool(motion)
        if self.motion and unit_set.partition:
            raise ValueError("motion: grains tile the cell, they do not move")
        side = float(np.min(domain.lengths))
        self.travel = 0.25 * side if travel is None else float(travel)
        if self.motion and not 0.0 < self.travel <= 0.5 * side:
            raise ValueError("travel: positive, at most half the smallest side of the box")
        self.step = float(step)
        if self.motion and not self.step > 0:
            raise ValueError("step: a positive number of voxels an iteration")
        self.hard_core = None if hard_core is None else float(hard_core)
        if self.hard_core is not None:
            if not 0.0 < self.hard_core <= 1.0:
                raise ValueError("hard_core: in (0, 1], a fraction of the sum of two radii")
            if not self.motion or len(getattr(unit_set, "segments", ())):
                raise ValueError("hard_core: for particles (spheres alone) that move")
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
        for key, allowed in (("method", "mma"), ("symmetry", "none")):
            if kwargs.get(key, allowed) != allowed:
                raise ValueError(
                    f"{key}: a design of units takes {allowed!r} (method of moving "
                    "asymptotes; a random set of units has no symmetry)"
                )
        kwargs.update(method="mma", symmetry="none")
        kwargs.pop("filter_radius", None)  # the units are their own scale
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
            if not self.motion:  # units that move may conduct more than at the start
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
        out.pop("filter_radius", None)
        out.update(
            design="units",
            units=self.units.noun,
            count=self.units.n,
            supersampling=self.supersampling,
            initial=self.initial if isinstance(self.initial, str) else "given",
        )
        if self.motion:
            out.update(motion=True, travel=self.travel, step=self.step)
            if self.hard_core is not None:
                out["hard_core"] = self.hard_core
        return out

    def initial_presence(self, rng: np.random.Generator) -> np.ndarray:
        """The presences of the start: those of the morphology (``start``), the volume
        fraction over that of all the units (``uniform``), noise about it (``random``), or
        those given."""
        n = self.units.n
        if not isinstance(self.initial, str):
            return np.array(self.initial, dtype=float)
        if self.initial == "start":
            return self.start_presence.copy()
        v = min(1.0, self.volume_fraction / max(self.full_fraction, 1e-12))
        if self.initial == "uniform":
            return np.full(n, v)
        return np.clip(v + 0.25 * min(v, 1 - v) * (2 * rng.random(n) - 1), 0.0, 1.0)

    def _hard_core(self, shifts, y):
        """The overlap of the particles present beyond their hard cores: the sum over the
        pairs closer than ``hard_core (r_i + r_j)`` of ``y_i y_j (1 - d / d_min)^2``, and its
        derivatives with respect to the presences and the translations."""
        from scipy.spatial import cKDTree

        spheres, _ = self.units.moved(shifts)
        n = self.units.n
        lower = np.asarray(self.domain.lower, dtype=float)
        period = np.asarray(self.domain.lengths, dtype=float)
        centres = np.mod(spheres.centers - lower, period)
        centres[centres >= period] = 0.0
        radii = spheres.radii
        tree = cKDTree(centres, boxsize=period)
        pairs = tree.query_pairs(self.hard_core * 2.0 * float(radii.max()), output_type="ndarray")
        unit = self.units.unit_of_primitive
        value, d_y, d_t = 0.0, np.zeros(n), np.zeros((n, 3))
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
            np.add.at(d_t, ui, push)
            np.add.at(d_t, uj, -push)
        return value, d_y, d_t

    def run(self, rng: np.random.Generator | None = None, callback=None) -> UnitDesign:
        """Optimize the presences (and with ``motion`` the translations of the units);
        ``callback(iteration, density, objective)`` is called every iteration and stops the
        optimization there when it returns True (the units of presence above 1/2 so far)."""
        rng = np.random.default_rng() if rng is None else rng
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
        x = self.initial_presence(rng)
        hard = self.hard_core is not None
        n_cons = 1 + int(self.objective == "poisson_ratio" and self.min_stiffness > 0) + int(hard)
        if self.motion:  # the presences, then the translations over the travel, in [-1, 1]
            z = np.concatenate([x, np.zeros(3 * n_units)])
            lower = np.concatenate([np.zeros(n_units), -np.ones(3 * n_units)])
            move = np.concatenate(
                [
                    np.full(n_units, self.move),
                    np.full(3 * n_units, self.step * self.voxel_size / (2.0 * self.travel)),
                ]
            )
            mma = MMA(len(z), n_cons, lower, 1.0, move=move)
        else:
            z = x
            mma = MMA(len(z), n_cons, 0.0, 1.0, move=self.move)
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
        scale0 = None
        converged = False
        it = 0
        tensor = np.full((6, 6), np.nan)
        value = np.nan
        shifts = None
        for it in range(1, self.iterations + 1):
            x = z[:n_units]
            y = heaviside(x, beta) if beta > 0 else x
            if self.motion:
                shifts = self.travel * z[n_units:].reshape(n_units, 3)
                cov = self.units.smooth_coverage(
                    self.shape, shifts, supersampling=self.supersampling
                )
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

            def to_design(g, factor=ds, cov=cov, other=other, y=y, dy=dy):
                """Derivatives with respect to the variables (chain rule through the
                interpolation, the union or the sum of the units, their projection and, with
                motion, the translations over the travel)."""
                g = np.asarray(g).reshape(self.shape) * factor
                out = cov.transpose(g, other) * dy
                if not self.motion:
                    return out
                moves = cov.transpose_shifts(g, other, y) * self.travel
                return np.concatenate([out, moves.ravel()])

            g_z = to_design(grad_s)
            g_v = to_design(np.full(self.shape, 1.0 / n), 1.0)
            volume = float(density.mean())
            if scale0 is None:
                scale0 = 10.0 / max(abs(value), 1e-12)
            cons = [volume / self.volume_fraction - 1.0] + [c for c, _ in extra]
            grads = [g_v / self.volume_fraction] + [to_design(g) for _, g in extra]
            if hard:  # a pair may lack 2 % of its distance at most
                overlap, d_y, d_t = self._hard_core(shifts, y)
                cons.append(overlap / HARD_CORE_SLACK - 1.0)
                grads.append(
                    np.concatenate([d_y * dy, (d_t * self.travel).ravel()]) / HARD_CORE_SLACK
                )
            z_new = mma.update(z, scale0 * value, scale0 * g_z, cons, np.array(grads))
            z_new = np.clip(z_new, mma.xmin, mma.xmax)
            change = float(np.max(np.abs(z_new[:n_units] - z[:n_units])))
            if self.motion:  # a tenth of a voxel counts as the tolerance
                moved = np.abs(z_new[n_units:] - z[n_units:]).max() * self.travel
                change = max(change, moved / self.voxel_size * self.tolerance * 10.0)
            z = z_new
            hist["iteration"].append(it)
            hist["objective"].append(float(value))
            hist["volume"].append(volume)
            hist["change"].append(change)
            hist["beta"].append(beta)
            hist["solver_iterations"].append(cell.iterations - before)
            hist["kept"].append(int(np.count_nonzero(z[:n_units] > 0.5)))
            if self.motion:
                far = np.linalg.norm(shifts, axis=1)[z[:n_units] > 0.5]
                hist["moved"].append(float(far.max(initial=0.0)) / self.voxel_size)
            if callback is not None and callback(it, density, value) is True:
                break  # stopped by the caller: the units kept so far
            done = change < self.tolerance
            sharp = beta == 0.0 or beta >= self.projection
            if done and sharp:
                converged = True
                break
            if beta > 0 and not sharp and (done or it % 40 == 0):
                beta = min(2.0 * beta, self.projection)
                mma.reset()
        kept = z[:n_units] > 0.5  # the presences projected above 1/2
        if self.motion:
            shifts = self.travel * z[n_units:].reshape(n_units, 3)
            exact = self.units.coverage(self.shape, supersampling=self.supersampling, shifts=shifts)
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
        )
