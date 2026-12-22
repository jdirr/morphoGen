"""Normal grain growth in the plane by threshold dynamics, with interfaces finer than the
cells.

The grains of a periodic grid of cells move by their curvature: the threshold dynamics
of Merriman, Bence and Osher (1994), for many grains of equal boundary energy (Esedoglu
and Otto 2015), convolves the indicator of each grain with a Gaussian of standard
deviation ``sigma`` and gives each cell to the grain of the largest value. A step is the
heat time ``sigma^2 / 2``, over which an interface moves with the normal velocity
``kappa`` (its curvature: the reduced mobility, the mobility times the boundary energy,
is the unit) and triple junctions keep their angles of 120 degrees; the area of a grain
of ``n`` sides then changes as ``dA/dt = (pi / 3) (n - 6)`` (von Neumann 1952; Mullins
1956). Elsey, Esedoglu and Smereka (2010) grew millions of grains in this way.

Cells of 0 and 1 pin the interfaces of the grid: a disc of 40 cells of radius stays
still under steps of ``sigma`` up to 3 cells, whose curvature moves its boundary by less
than half a cell. Here each cell holds the grain of its centre, the grain across the
nearest interface and the fraction of its area on its side (from 1/2 to 1), that of a
straight interface at the distance ``fraction - 1/2`` cell from the centre. The
convolution of these fractions knows where the interfaces lie within the cells, and the
distance of each cell to the new interface comes from the two largest convolutions ``u1
>= u2``: across a straight interface, ``(u1 - u2) / (u1 + u2) = erf(d / (sqrt(2) s))``
(``s^2 = sigma^2 + h^2 / 12``: the Gaussian and the cell). A disc of 30 cells of radius
then shrinks steadily at 0.96 of the rate ``2 pi`` of its curvature flow with ``sigma =
2`` cells. The third largest convolution gives the distance to the second nearest
interface, and both distances give the walls around the grains (:meth:`GrainGrowth.distance`).

The steps may follow the coarsening (``follow``): ``sigma`` is then the mean radius of
the grains over :data:`RADII_PER_SIGMA`, the motion of a step a constant fraction of the
radius. With a fixed ``sigma`` the scheme slows as the grains grow in cells, the errors
within the cells weighing more against smaller motions. On a periodic grid the scheme
keeps the topology of the plane: the grains of a section have six sides on average
(Euler's relation with triple junctions). In the self-similar regime of the coarsening,
the mean area of the grains grows linearly with time at the rate :data:`MEAN_AREA_RATE`,
and the areas of the grains of ``n`` sides change at :data:`VON_NEUMANN_RATE` times ``n -
6`` (both measured with the steps following the coarsening; ``pi / 3`` for the latter with
the exact flow).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special
from scipy.spatial import cKDTree

from morphogen._jit import njit, prange

#: Standard deviation of the Gaussian of a step, in cells: wide enough for the motion of
#: the interfaces within the cells, narrow beside grains of a few cells of radius
SIGMA = 2.0
#: Reach of the windows of the Gaussians, in standard deviations
REACH = 3.0
#: Mean radius of the grains over the standard deviation of the Gaussian of the steps
#: that follow the coarsening (``follow``)
RADII_PER_SIGMA = 4.0
#: Rate of growth of the mean area of the grains per unit heat time (the reduced mobility
#: as the unit) in the self-similar regime of the coarsening, the steps following it:
#: 1.267 +- 0.009 over eight periodic layers of the model ``prismatic_layer`` (from 2850 to
#: 980 grains, 8 to 14 cells of radius); 1.23 to 1.44 over eleven runs from 3000 germs
#: (from 1000 to 330 grains), 1.28 to 1.33 over three with 16 to 28 cells of radius
MEAN_AREA_RATE = 1.27
#: The constant ``K'`` of ``dA/dt = K' (n - 6)``, the steps following the coarsening: 1.169 to
#: 1.182 over the eleven runs (8 to 14 cells of radius), 1.191 to 1.199 over the three with
#: 16 to 28 (``pi / 3 = 1.047`` for the exact flow: steps of a quarter of the radius move
#: the interfaces faster than their curvature, by a constant factor). With a fixed sigma
#: of 2 cells, 1.06 with 9 to 18 cells of radius and 0.99 with 16 to 33
VON_NEUMANN_RATE = 1.175

#: Most grains of the window of a cell (more are left out of its convolution)
_CANDIDATES = 32
#: Ratio of two convolutions taken as no interface (deep in a grain)
_DEEP = 1.0 - 1e-7


def gaussian_window(sigma: float, spacing=(1.0, 1.0), reach: float = REACH):
    """Offsets of cells (two integer arrays) and normalized weights of a Gaussian of
    standard deviation ``sigma`` (a length) on a grid of cells of ``spacing``, truncated
    at ``reach`` standard deviations."""
    hx, hy = (float(v) for v in np.broadcast_to(np.asarray(spacing, dtype=float), (2,)))
    rx = math.ceil(reach * sigma / hx)
    ry = math.ceil(reach * sigma / hy)
    i, j = np.mgrid[-rx : rx + 1, -ry : ry + 1]
    d2 = (i * hx) ** 2 + (j * hy) ** 2
    keep = d2 <= (reach * sigma) ** 2 * (1.0 + 1e-12)
    w = np.exp(-0.5 * d2[keep] / sigma**2)
    return i[keep].astype(np.int64), j[keep].astype(np.int64), w / w.sum()


@njit(cache=True)
def _erfinv_small(r):
    """``erfinv(r)`` by its series, within 1e-6 for ``|r| < 0.5``."""
    p = math.pi
    r2 = r * r
    return (
        0.5
        * math.sqrt(p)
        * r
        * (1.0 + r2 * (p / 12.0 + r2 * (7.0 * p * p / 480.0 + r2 * (127.0 * p**3 / 40320.0))))
    )


@njit(parallel=True, cache=True)
def _convolve(lab1, lab2, frac, rows, cols, w, half, scale, new1, new2, newf, ratio, new3,
              ratio3):  # fmt: skip
    """One step: the convolutions of the grains of the window of each cell (``rows[i]``
    and ``cols[j]``: the indices of the window, wrapped), the grains of the three largest
    (``new1``, ``new2``, ``new3``; the first for none), the fraction of the cell on the side
    of the first and the ratios ``(u1 - u2) / (u1 + u2)`` and ``(u1 - u3) / (u1 + u3)`` (1
    for none). ``half``: the ratio of an interface half a cell away; ``scale``: ``sqrt(2)
    s`` in cells."""
    nx, ny = lab1.shape
    m = w.shape[0]
    for i in prange(nx):
        cand = np.empty(_CANDIDATES, np.int32)
        acc = np.empty(_CANDIDATES)
        for j in range(ny):
            nc = 1
            cand[0] = lab1[i, j]
            acc[0] = 0.0
            for k in range(m):
                ii = rows[i, k]
                jj = cols[j, k]
                f = frac[ii, jj]
                for side in range(2):
                    if side == 0:
                        lab = lab1[ii, jj]
                        v = w[k] * f
                    else:
                        if f >= 1.0:
                            break
                        lab = lab2[ii, jj]
                        v = w[k] * (1.0 - f)
                    c = 0
                    while c < nc and cand[c] != lab:
                        c += 1
                    if c == nc:
                        if nc < _CANDIDATES:
                            cand[nc] = lab
                            acc[nc] = v
                            nc += 1
                    else:
                        acc[c] += v
            b1 = 0
            for c in range(1, nc):
                if acc[c] > acc[b1]:
                    b1 = c
            b2 = -1
            b3 = -1
            for c in range(nc):
                if c == b1 or acc[c] <= 0.0:
                    continue
                if b2 < 0 or acc[c] > acc[b2]:
                    b3 = b2
                    b2 = c
                elif b3 < 0 or acc[c] > acc[b3]:
                    b3 = c
            u1 = acc[b1]
            new1[i, j] = cand[b1]
            if b3 < 0:
                new3[i, j] = cand[b1]
                ratio3[i, j] = 1.0
            else:
                new3[i, j] = cand[b3]
                ratio3[i, j] = (u1 - acc[b3]) / (u1 + acc[b3])
            if b2 < 0:
                new2[i, j] = cand[b1]
                newf[i, j] = 1.0
                ratio[i, j] = 1.0
                continue
            r = (u1 - acc[b2]) / (u1 + acc[b2])
            ratio[i, j] = r
            new2[i, j] = cand[b2]
            if r >= half:
                newf[i, j] = 1.0
            else:
                newf[i, j] = min(1.0, 0.5 + scale * _erfinv_small(r))


@njit(cache=True)
def _signed(lab1, a2, d2, a3, d3, i, j, a, b):
    """Signed distance of the cell ``(i, j)`` to the interface between the grains ``a`` and
    ``b`` (positive in ``a``), NaN if it does not know that interface."""
    g = lab1[i, j]
    if g == a:
        if a2[i, j] == b:
            return d2[i, j]
        if a3[i, j] == b:
            return d3[i, j]
    elif g == b:
        if a2[i, j] == a:
            return -d2[i, j]
        if a3[i, j] == a:
            return -d3[i, j]
    return np.nan


@njit(parallel=True, cache=True)
def _unit_slope(lab1, a2, d2, a3, d3, hx, hy, limit):
    """The distances of the cells to their two nearest interfaces divided by the gradient
    of the signed distance to each interface, fitted by least squares over the eight
    neighbours of the cell that know it (at least three, not collinear; the distances
    beyond ``limit`` left out; the slope kept within 0.7 and 1.4)."""
    nx, ny = lab1.shape
    o2 = d2.copy()
    o3 = d3.copy()
    for i in prange(nx):
        for j in range(ny):
            a = lab1[i, j]
            for q in range(2):
                b = a2[i, j] if q == 0 else a3[i, j]
                d = d2[i, j] if q == 0 else d3[i, j]
                if b == a or d >= limit:
                    continue
                m00 = 0.0
                m01 = 0.0
                m11 = 0.0
                r0 = 0.0
                r1 = 0.0
                count = 0
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        if di == 0 and dj == 0:
                            continue
                        s = _signed(lab1, a2, d2, a3, d3, (i + di) % nx, (j + dj) % ny, a, b)
                        if s != s or abs(s) >= limit:
                            continue
                        x = di * hx
                        y = dj * hy
                        m00 += x * x
                        m01 += x * y
                        m11 += y * y
                        r0 += x * (s - d)
                        r1 += y * (s - d)
                        count += 1
                det = m00 * m11 - m01 * m01
                if count < 3 or det <= 1e-9 * (m00 + m11) ** 2:
                    continue
                g0 = (m11 * r0 - m01 * r1) / det
                g1 = (m00 * r1 - m01 * r0) / det
                slope = min(1.4, max(0.7, math.sqrt(g0 * g0 + g1 * g1)))
                if q == 0:
                    o2[i, j] = d / slope
                else:
                    o3[i, j] = d / slope
    return o2, o3


class GrainGrowth:
    """Grains of a periodic grid of cells coarsened by threshold dynamics (see the module).

    Parameters
    ----------
    lab1
        Grain of each cell (``int32``, indices from 0 to the number of grains less one).
    lab2, frac
        Grain across the nearest interface and fraction of the cell on the side of
        ``lab1`` (default: whole cells).
    spacing
        Edges of the cells along the two axes of the grid.
    sigma
        Standard deviation of the Gaussian of a step, in cells (with ``follow``, the
        least).
    follow
        If given, the steps follow the coarsening: before each step, the standard
        deviation becomes the mean radius of the grains (the radius of their mean area)
        over ``follow``, and ``sigma`` cells at least (updated when it changes by 5 %).
    """

    def __init__(self, lab1, lab2=None, frac=None, *, spacing=(1.0, 1.0), sigma=SIGMA,
                 follow: float | None = None):  # fmt: skip
        self.lab1 = np.ascontiguousarray(lab1, dtype=np.int32)
        if self.lab1.ndim != 2 or np.any(self.lab1 < 0):
            raise ValueError("lab1: a 2D array of grain indices (non-negative)")
        self.lab2 = self.lab1.copy() if lab2 is None else np.ascontiguousarray(lab2, np.int32)
        self.frac = np.ones(self.lab1.shape) if frac is None else np.ascontiguousarray(frac, float)
        if self.lab2.shape != self.lab1.shape or self.frac.shape != self.lab1.shape:
            raise ValueError("lab1, lab2 and frac: the same shape")
        self.spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (2,)).copy()
        if not np.all(self.spacing > 0):
            raise ValueError("spacing: positive")
        self.n_grains = int(max(self.lab1.max(initial=0), self.lab2.max(initial=0))) + 1
        self.steps = 0
        self.time = 0.0
        #: the ratios of the convolutions of the last step and the grains of the third
        self.ratio = self.lab3 = self.ratio3 = None
        self._scratch = tuple(np.empty_like(a) for a in (self.lab1, self.lab2, self.frac))
        self.least = float(sigma)
        self.follow = None if follow is None else float(follow)
        if self.follow is not None and not self.follow > 0:
            raise ValueError("follow: positive")
        self.set_sigma(sigma)

    @classmethod
    def voronoi(cls, germs, shape, spacing=(1.0, 1.0), *, sigma=SIGMA,
                follow: float | None = None) -> GrainGrowth:  # fmt: skip
        """The Voronoi cells of ``germs`` (points of the periodic rectangle of ``shape``
        cells of ``spacing``, from its corner): grain ``i`` is the cell of germ ``i``,
        each cell of the grid split between the two nearest germs by their bisector."""
        nx, ny = (int(v) for v in shape)
        h = np.broadcast_to(np.asarray(spacing, dtype=float), (2,))
        lengths = np.array([nx * h[0], ny * h[1]])
        g = np.mod(np.asarray(germs, dtype=float).reshape(-1, 2), lengths)
        g[g >= lengths] = 0.0
        if len(g) < 2:
            raise ValueError("germs: at least two")
        tree = cKDTree(g, boxsize=lengths)
        ii, jj = np.meshgrid((np.arange(nx) + 0.5) * h[0], (np.arange(ny) + 0.5) * h[1],
                             indexing="ij")  # fmt: skip
        pts = np.column_stack([ii.ravel(), jj.ravel()])
        dist, idx = tree.query(pts, k=2)
        v = g[idx[:, 1]] - g[idx[:, 0]]
        v -= lengths * np.round(v / lengths)
        gap = np.maximum(np.linalg.norm(v, axis=1), 1e-300)
        d = (dist[:, 1] ** 2 - dist[:, 0] ** 2) / (2.0 * gap)  # to the bisector
        frac = np.minimum(1.0, 0.5 + d / math.sqrt(h[0] * h[1]))
        out = cls(idx[:, 0].reshape(nx, ny), idx[:, 1].reshape(nx, ny), frac.reshape(nx, ny),
                  spacing=h, sigma=sigma, follow=follow)  # fmt: skip
        out.n_grains = len(g)
        return out

    # -- dynamics --------------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(int(n) for n in self.lab1.shape)

    @property
    def cell(self) -> float:
        """Mean edge of the cells (the geometric mean of the two)."""
        return float(math.sqrt(self.spacing[0] * self.spacing[1]))

    def set_sigma(self, sigma: float) -> None:
        """Standard deviation of the Gaussian of the next steps, in cells."""
        if not sigma > 0:
            raise ValueError("sigma: positive")
        self.sigma = float(sigma)
        self._window = self._tables(self.sigma)

    def _tables(self, sigma: float):
        """The window of a Gaussian of ``sigma`` cells: the wrapped indices of the rows and
        columns of each cell, its weights, and the constants of the fractions."""
        h = self.cell
        di, dj, w = gaussian_window(sigma * h, self.spacing)
        nx, ny = self.shape
        rows = np.ascontiguousarray((np.arange(nx)[:, None] + di[None, :]) % nx)
        cols = np.ascontiguousarray((np.arange(ny)[:, None] + dj[None, :]) % ny)
        s = math.sqrt(sigma * sigma + 1.0 / 12.0)  # in cells
        half = math.erf(0.5 / (math.sqrt(2.0) * s))
        return rows, cols, w, half, math.sqrt(2.0) * s

    @property
    def step_time(self) -> float:
        """Heat time of a step, ``(sigma h)^2 / 2`` (a squared length)."""
        return 0.5 * (self.sigma * self.cell) ** 2

    @property
    def mean_radius(self) -> float:
        """Radius of the mean area of the grains (a length)."""
        area = self.shape[0] * self.shape[1] * float(self.spacing[0] * self.spacing[1])
        return math.sqrt(area / (math.pi * max(1, self.count())))

    def _follow(self) -> None:
        """The Gaussian of the next step, with ``follow``: the mean radius over ``follow``."""
        want = max(self.least, self.mean_radius / (self.follow * self.cell))
        if abs(want - self.sigma) > 0.05 * self.sigma:
            self.set_sigma(want)

    def advance(self, time: float) -> None:
        """Steps until the heat time reaches ``time`` (that of the nearest step)."""
        while True:
            if self.follow is not None:
                self._follow()
            if self.time + 0.5 * self.step_time >= time:
                return
            self._step()

    def step(self, n: int = 1) -> None:
        """``n`` steps of the threshold dynamics."""
        for _ in range(int(n)):
            if self.follow is not None:
                self._follow()
            self._step()

    def _step(self) -> None:
        rows, cols, w, half, scale = self._window
        new1, new2, newf = self._scratch
        if self.ratio is None:
            self.ratio = np.empty_like(self.frac)
            self.ratio3 = np.empty_like(self.frac)
            self.lab3 = np.empty_like(self.lab1)
        _convolve(self.lab1, self.lab2, self.frac, rows, cols, w, half, scale, new1, new2,
                  newf, self.ratio, self.lab3, self.ratio3)  # fmt: skip
        self._scratch = (self.lab1, self.lab2, self.frac)
        self.lab1, self.lab2, self.frac = new1, new2, newf
        self.steps += 1
        self.time += self.step_time

    # -- measures --------------------------------------------------------------------------

    def present(self) -> np.ndarray:
        """Whether each grain holds the centre of a cell."""
        return np.bincount(self.lab1.ravel(), minlength=self.n_grains) > 0

    def count(self) -> int:
        """Number of grains holding the centre of a cell."""
        return int(np.count_nonzero(self.present()))

    def areas(self) -> np.ndarray:
        """Areas of the grains, the fractions of the cells counted (a squared length)."""
        f = self.frac.ravel()
        a = np.bincount(self.lab1.ravel(), f, minlength=self.n_grains)
        a += np.bincount(self.lab2.ravel(), 1.0 - f, minlength=self.n_grains)
        return a * float(self.spacing[0] * self.spacing[1])

    def sides(self) -> np.ndarray:
        """Number of sides of each grain: :func:`grain_sides` of the grains of the cells."""
        return grain_sides(self.lab1, self.n_grains)

    def distance(self, reach: float | None = None):
        """The distances of the centre of each cell to its two nearest interfaces (lengths,
        up to ``reach`` and beyond up to the window of the Gaussian) and the grains across
        them: ``(d2, lab2, d3, lab3)``, a grain across equal to that of the cell for none.

        After a step, from the convolutions of that step, whose two largest are equal on
        the interfaces of the grains: ``sqrt(2) s erfinv((u1 - u) / (u1 + u))`` of the second
        and third largest ``u``, exact for straight interfaces between two grains. Beside the
        other grains of the window (near the triple junctions, in small grains) the grain
        across fills less than a half plane, and these distances grow too fast across the
        interfaces (by some 5 % with 8 cells of radius): the signed distances to each
        interface are then divided by their gradient, fitted over the neighbours of the cell
        that know the interface (the distances of a level set given a unit slope). Before
        the first step, or for a ``reach`` beyond ``2.5 sigma`` (where the ratios near 1),
        from the convolutions of the present grains with a wider Gaussian, of ``reach /
        2.5``: their interfaces then lie nearer to their centres of curvature by ``kappa
        reach^2 / 12.5``, and the cells beyond them are given the distance 0."""
        h = self.cell
        sigma = self.sigma
        reach = REACH * sigma * h if reach is None else float(reach)
        if self.ratio is not None and reach <= 2.5 * sigma * h:
            r2, a2, r3, a3 = self.ratio, self.lab2, self.ratio3, self.lab3
        else:
            sigma = max(sigma, reach / (2.5 * h))
            first, second, r2, third, r3 = self._probe(sigma)
            same = first == self.lab1
            a2 = np.where(same, second, first)
            r2 = np.where(same, r2, 0.0)
            a3 = np.where(same, third, second)
        s = math.sqrt(2.0) * math.sqrt(sigma * sigma + 1.0 / 12.0) * h
        cap = max(reach, REACH * sigma * h)
        d2 = np.minimum(s * special.erfinv(np.clip(r2, 0.0, _DEEP)), cap)
        d3 = np.minimum(s * special.erfinv(np.clip(r3, 0.0, _DEEP)), cap)
        a2 = np.array(a2, dtype=np.int32)  # copies (the arrays of the steps are reused)
        a3 = np.array(a3, dtype=np.int32)
        d2, d3 = _unit_slope(self.lab1, a2, d2, a3, d3, float(self.spacing[0]),
                             float(self.spacing[1]), 0.9 * cap)  # fmt: skip
        return d2, a2, np.maximum(d2, d3), a3

    def _probe(self, sigma: float):
        """The grains of the three largest convolutions of the present grains with a
        Gaussian of ``sigma`` cells and the ratios of the second and third to the first (the
        grains left as they are)."""
        rows, cols, w, half, scale = self._tables(sigma)
        first, second, third = (np.empty_like(self.lab1) for _ in range(3))
        frac, r2, r3 = (np.empty_like(self.frac) for _ in range(3))
        _convolve(self.lab1, self.lab2, self.frac, rows, cols, w, half, scale, first, second,
                  frac, r2, third, r3)  # fmt: skip
        return first, second, r2, third, r3


def neighbour_pairs(labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of grains ``a < b`` of a periodic image of labels that share sides of
    cells (four neighbours), and the number of sides of cells they share."""
    lab = np.asarray(labels)
    n = int(lab.max(initial=0)) + 1
    keys = []
    for axis in (0, 1):
        other = np.roll(lab, -1, axis=axis)
        diff = lab != other
        lo = np.minimum(lab[diff], other[diff]).astype(np.int64)
        hi = np.maximum(lab[diff], other[diff]).astype(np.int64)
        keys.append(lo * n + hi)
    unique, counts = np.unique(np.concatenate(keys), return_counts=True)
    return unique // n, unique % n, counts


def grain_sides(labels, n_grains: int | None = None) -> np.ndarray:
    """Number of sides of each grain of a periodic image of labels: its neighbours across
    the sides of its cells (four neighbours; 0 for the grains absent)."""
    lab = np.asarray(labels)
    n = int(lab.max(initial=0)) + 1 if n_grains is None else int(n_grains)
    a, b, _ = neighbour_pairs(lab)
    return np.bincount(a, minlength=n) + np.bincount(b, minlength=n)


__all__ = ["MEAN_AREA_RATE", "REACH", "SIGMA", "VON_NEUMANN_RATE", "GrainGrowth",
           "gaussian_window", "grain_sides", "neighbour_pairs"]  # fmt: skip
