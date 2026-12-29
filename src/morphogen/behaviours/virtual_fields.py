"""The laws of thin sheets from the deformation measured over their surface and the force:
the virtual fields method.

A test on a notched, holed or patterned sheet strains its points along many paths at once.
Where the deformation gradient ``F`` of every point is measured (by digital image
correlation) with the force, the laws of the material follow without any finite element
model: they turn the measured gradients into stresses, and the principle of virtual work
asks that these balance the force for every virtual displacement ``u*``
(Grédiac 1989; Pierron & Grédiac 2012)::

    Σ_points P : grad u* V  =  force x (u* of the loaded end along the pull)

``P``: the first Piola-Kirchhoff stress (N/mm² of the initial section), ``V`` the initial
volume of the material around a point, plane stress in the thickness. The parameters that
leave the least imbalance are those of the material (:func:`identify_fields`).

**The virtual displacements** live on a coarse mesh of bilinear elements laid over the
measured region, zero at one end, uniform along the pull at the other end, whose
distribution of traction is unknown, and free everywhere else (the edges of the sheet are
free of traction). Three choices of them (``fields``):

* ``"uniform"``: the stretch of the whole region along the pull (where a side is held,
  the field of the least gradient that is zero there): the mean stress of the sheet
  against the force, nothing more;
* ``"sensitivity"`` (by default): one virtual displacement for each parameter and each
  load step, that whose gradient is the closest to the change of the stresses with this
  parameter: it looks at each parameter where and when the test tells it (the
  sensitivity-based virtual fields of Marek, Davis & Pierron 2017, their total variant, in
  finite strains: Marek et al. 2019, 2020). ``"incremental"``: from the change of these
  stresses within each load step, the first form of the paper, sharper and more
  sensitive to the noise;
* ``"mesh"``: every displacement of the virtual mesh, each weighted by the inverse of its
  own energy: the imbalance of the virtual mesh in the norm of its least-squares fields.

The nodal forces of the virtual mesh and their exact derivatives with respect to the
parameters are all the method needs: they give the sensitivity fields (the least-squares
projection of the paper) as well as the Jacobian of the fit.

**The measured gradients** come from displacements by a polynomial fitted around each
point, weighted by a Gaussian of its distance (:func:`displacement_gradient`): unlike a
Gaussian average of the strains, it is exact for a uniform gradient up to the edges. In a
sheet of several phases the gradient jumps from one to the other: a window that takes
points of both blurs it, so the windows stay inside the ``regions`` of each phase
(:func:`phase_regions`).

**What a fit is worth**. The noise of the strains does not average out of a plastic law:
it enters the plastic strain, which only grows, and moves the parameters in one direction,
the same in every repeated test. The standard errors of :class:`FieldIdentification` do
not see this bias; :meth:`FieldIdentification.check_steps` tells whether the load steps
are fine enough, and a held-out test whether the kind of law is right: a wrong criterion
can follow the force of the test it was fitted on. What it leaves over every virtual
displacement, :meth:`FieldIdentification.balance_error`, shows it sooner: the uniform field
alone follows the force with a law that balances the sheet nowhere. A law is known up to the
strains that its phase reached (:meth:`FieldTest.strains`), and no further.

**A sheet of uneven thickness** (cast, printed, ground by hand) gives the law of an even one
parameters that it does not have, down to their signs. ``taper=True`` looks for a linear
change of the thickness with those of the law: the gradients of the strain tell it, not the
force, which only knows the mean thickness.

The laws: :class:`HyperelasticSheet` here (incompressible polynomials of the invariants:
Mooney-Rivlin, Yeoh), :class:`~morphogen.laser.identification.PlasticSheet` for
rolled and treated metal sheets; any object with their methods serves.

Typical use::

    from morphogen.behaviours.virtual_fields import (FieldTest, HyperelasticSheet,
                                                     identify_fields)

    test = FieldTest.from_displacements(points, u, force, areas=0.01, thickness=2.0,
                                        axis=1, window=0.5)
    fit = identify_fields(HyperelasticSheet({"c10": 0.5, "c01": 0.5}), test)
    print(fit.table())
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numba import njit, prange
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

#: The kinds of virtual fields of :func:`identify_fields`
VIRTUAL_FIELDS = ("sensitivity", "incremental", "uniform", "mesh")


# -- gradients of measured displacements -----------------------------------------------


@njit(parallel=True, cache=True)
def _local_fits(xy, start, neighbours, sigma, order, dx, dy, rank):  # pragma: no cover - compiled
    """The weights ``dx``, ``dy`` (one per neighbour) of the derivatives at each point of
    the polynomial fitted to its neighbours; ``rank``: the order each point reached."""
    nmax = 6
    for i in prange(len(xy)):
        a, b = start[i], start[i + 1]
        n = b - a
        for degree in range(order, 0, -1):
            m = 3 if degree == 1 else nmax
            if n < m:
                continue
            A = np.empty((n, m))
            w = np.empty(n)
            for k in range(n):
                x = (xy[neighbours[a + k], 0] - xy[i, 0]) / sigma
                y = (xy[neighbours[a + k], 1] - xy[i, 1]) / sigma
                w[k] = math.exp(-0.25 * (x * x + y * y))  # its square: the Gaussian
                A[k, 0], A[k, 1], A[k, 2] = w[k], w[k] * x, w[k] * y
                if degree == 2:
                    A[k, 3], A[k, 4], A[k, 5] = w[k] * x * x, w[k] * x * y, w[k] * y * y
            N = A.T @ A
            v, Q = np.linalg.eigh(N)
            if v[0] <= 1e-7 * v[-1]:
                continue  # points on a line (a conic): a lower degree
            C = Q @ np.diag(1.0 / v) @ Q.T
            for k in range(n):
                gx = 0.0
                gy = 0.0
                for j in range(m):
                    gx += C[1, j] * A[k, j]
                    gy += C[2, j] * A[k, j]
                dx[a + k] = gx * w[k] / sigma
                dy[a + k] = gy * w[k] / sigma
            rank[i] = degree
            break


def gradient_operators(points, window: float, *, order: int = 1, regions=None):
    """The derivatives along x and y at the ``points`` ``(n, 2)`` of a field known at them,
    as two sparse matrices ``(n, n)``: those of the polynomial of degree ``order`` (1, a
    plane; 2, a quadric, less biased where the strain varies within the window and noisier)
    fitted by least squares to the points within three standard deviations of a Gaussian
    weight. ``window``: the size of the window (mm), 4.2 standard deviations: the length
    over which the strain is averaged. ``regions``: an integer per point, the windows then
    keeping to the points of the same region (:func:`phase_regions`). A point whose window
    does not determine the polynomial takes a lower degree, or an error is raised."""
    xy = np.ascontiguousarray(points, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("points: (n, 2)")
    if not window > 0:
        raise ValueError("window: a positive size (mm)")
    if order not in (1, 2):
        raise ValueError("order: 1 (a plane) or 2 (a quadric)")
    sigma = float(window) / 4.2
    n = len(xy)
    pairs = cKDTree(xy).query_pairs(3.0 * sigma, output_type="ndarray")
    if regions is not None:
        r = np.asarray(regions)
        if r.shape != (n,):
            raise ValueError("regions: one integer per point")
        pairs = pairs[r[pairs[:, 0]] == r[pairs[:, 1]]]
    rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n)])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n)])
    turn = np.lexsort((cols, rows))
    rows, cols = rows[turn], cols[turn].astype(np.int64)
    start = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int64)
    dx, dy = np.zeros(len(cols)), np.zeros(len(cols))
    rank = np.zeros(n, dtype=np.int64)
    _local_fits(xy, start, cols, sigma, int(order), dx, dy, rank)
    if not rank.all():
        raise ValueError(
            f"window: {int((rank == 0).sum())} points of {n} have too few neighbours in "
            f"theirs ({window:g} mm) for a plane; a larger window, or regions of more points"
        )
    shape = (n, n)
    return tuple(sparse.csr_matrix((v, cols, start), shape=shape) for v in (dx, dy))


def displacement_gradient(points, displacements, window: float, *, order: int = 1, regions=None):
    """The deformation gradients ``F = 1 + grad u`` ``(steps, n, 2, 2)`` of the measured
    displacements ``(steps, n, 2)`` at the initial ``points`` ``(n, 2)``
    (:func:`gradient_operators`)."""
    u = np.asarray(displacements, dtype=float)
    if u.ndim != 3 or u.shape[1:] != (len(points), 2):
        raise ValueError("displacements: (steps, points, 2)")
    ops = gradient_operators(points, window, order=order, regions=regions)
    F = np.empty((*u.shape[:2], 2, 2))
    for i in range(2):
        for j in range(2):
            F[:, :, i, j] = (ops[j] @ u[:, :, i].T).T + (1.0 if i == j else 0.0)
    return F


def phase_regions(points, labels, reach: float) -> np.ndarray:
    """The regions of a sheet of several phases: its points of the same label linked by
    steps shorter than ``reach`` (mm; about 1.5 times their spacing). The two sides of a
    track are two regions, though of the same phase: a window must not reach across it."""
    xy = np.asarray(points, dtype=float)
    lab = np.asarray(labels)
    pairs = cKDTree(xy).query_pairs(float(reach), output_type="ndarray")
    pairs = pairs[lab[pairs[:, 0]] == lab[pairs[:, 1]]]
    n = len(xy)
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return sparse.csgraph.connected_components(graph, directed=False)[1]


# -- a test ----------------------------------------------------------------------------


@dataclass
class FieldTest:
    """A test on a sheet: at the initial ``points`` ``(n, 2)`` (mm) the deformation
    ``gradients`` ``(steps, n, 2, 2)``, the ``force`` ``(steps,)`` (N), the initial
    ``areas`` (mm², one or one per point) and the ``thickness`` (mm). ``axis``: the
    direction of the pull (0: x, 1: y); ``ends``: the positions along it of the two
    sections between which the points lie (by default half a point spacing beyond the
    first and the last), both whole sections of the sheet, across which the whole force
    goes. ``labels``: the phase of each point, from 0. ``angle``: from the x axis to the
    rolling direction (degrees). ``mesh``: the elements of the virtual mesh along x and y
    (about one per 1/12 of the longest side by default). ``held``: whether the sheet is also
    held at its low and high sides across the pull (the leg of a T): the virtual
    displacements are then zero there up to one virtual element from the loaded end, for
    the force that this side takes is not measured; ``sides``: the positions of these two
    sides (by default half a point spacing beyond the points). ``taper``: the relative
    changes of the thickness along x and y, from the middle of the points to their edge, for
    a sheet thicker at one side (``thickness``: its mean). The steps follow the load from the
    undeformed state."""

    points: np.ndarray
    gradients: np.ndarray
    force: np.ndarray
    areas: np.ndarray | float
    thickness: float
    axis: int = 0
    ends: tuple[float, float] | None = None
    labels: np.ndarray | None = None
    angle: float = 0.0
    mesh: tuple[int, int] | None = None
    held: tuple[bool, bool] = (False, False)
    sides: tuple[float, float] | None = None
    name: str = "test"
    taper: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=float)
        n = len(self.points)
        if self.points.shape != (n, 2):
            raise ValueError(f"{self.name}: points (n, 2)")
        self.gradients = np.asarray(self.gradients, dtype=float)
        self.force = np.atleast_1d(np.asarray(self.force, dtype=float))
        if self.gradients.shape != (len(self.force), n, 2, 2):
            raise ValueError(f"{self.name}: gradients (steps, points, 2, 2) of the forces")
        if not np.isfinite(self.gradients).all() or not np.isfinite(self.force).all():
            raise ValueError(f"{self.name}: a value is missing (drop the points not measured)")
        det = np.linalg.det(self.gradients)
        if not (det > 0).all():
            raise ValueError(f"{self.name}: {int((det <= 0).any(axis=0).sum())} points inverted")
        self.areas = np.broadcast_to(np.asarray(self.areas, dtype=float), (n,)).copy()
        self.thickness = float(self.thickness)
        if not (self.areas > 0).all() or not self.thickness > 0:
            raise ValueError(f"{self.name}: positive areas and thickness")
        if self.axis not in (0, 1):
            raise ValueError(f"{self.name}: axis 0 (x) or 1 (y)")
        self.labels = (
            np.zeros(n, dtype=np.int64)
            if self.labels is None
            else np.asarray(self.labels, dtype=np.int64)
        )
        if self.labels.shape != (n,) or self.labels.min(initial=0) < 0:
            raise ValueError(f"{self.name}: a label from 0 for each point")
        half = 0.5 * math.sqrt(float(np.median(self.areas)))
        low, high = self.points.min(axis=0) - half, self.points.max(axis=0) + half
        for name, k in (("ends", self.axis), ("sides", 1 - self.axis)):
            given = getattr(self, name)
            if given is not None:
                low[k], high[k] = (float(v) for v in given)
                if low[k] > self.points[:, k].min() or self.points[:, k].max() > high[k]:
                    raise ValueError(f"{self.name}: points beyond the {name}")
            setattr(self, name, (float(low[k]), float(high[k])))
        self._box = (low, high)
        if self.mesh is None:
            size = (high - low) / (high - low).max()
            self.mesh = tuple(int(v) for v in np.maximum(np.rint(12 * size), 2))
        self.mesh = tuple(int(v) for v in self.mesh)
        if len(self.mesh) != 2 or min(self.mesh) < 1 or self.mesh[self.axis] < 1:
            raise ValueError(f"{self.name}: mesh, two numbers of elements")
        self.taper = tuple(float(v) for v in self.taper)
        if len(self.taper) != 2 or not (self.relative_thickness > 0).all():
            raise ValueError(f"{self.name}: taper, two changes that leave a thickness everywhere")

    @classmethod
    def from_displacements(
        cls, points, displacements, force, areas, thickness, *, window: float, order: int = 1,
        regions=None, **options,
    ) -> FieldTest:  # fmt: skip
        """The test of measured ``displacements`` ``(steps, n, 2)`` (mm): their gradients
        by :func:`displacement_gradient` (``window``, ``order``, ``regions``)."""
        F = displacement_gradient(points, displacements, window, order=order, regions=regions)
        return cls(points, F, force, areas, thickness, **options)

    def select(self, steps) -> FieldTest:
        """The test at some of its load steps (an index or a slice)."""
        return replace(self, gradients=self.gradients[steps], force=self.force[steps])

    @property
    def length(self) -> float:
        """The distance between the two ends (mm)."""
        return self.ends[1] - self.ends[0]

    @property
    def _places(self) -> np.ndarray:
        """The positions of the points over half the size of their box, their mean 0."""
        low, high = self.points.min(axis=0), self.points.max(axis=0)
        half = np.maximum(0.5 * (high - low), 1e-300)
        return (self.points - np.average(self.points, axis=0, weights=self.areas)) / half

    @property
    def relative_thickness(self) -> np.ndarray:
        """The thickness at each point over the mean one (``taper``)."""
        return 1.0 + self._places @ np.array(self.taper)

    def strains(self, quantiles=(0.5, 0.95)) -> np.ndarray:
        """How far the test strained each phase: the ``quantiles`` over its points of the
        largest principal logarithmic strain of the last step, ``(phases, quantiles)``. The
        law of a phase is known up to there."""
        F = self.gradients[-1]
        top = 0.5 * np.log(np.linalg.eigvalsh(F.transpose(0, 2, 1) @ F)[:, -1])
        return np.array([
            np.quantile(top[self.labels == k], quantiles) if (self.labels == k).any()
            else np.full(len(quantiles), np.nan) for k in range(self.labels.max() + 1)
        ])  # fmt: skip

    def check(self, laws) -> dict[str, float]:
        """How laws found elsewhere (published, or from other tests) hold on this one, without
        any fit: ``force`` and ``balance``, the errors of
        :meth:`FieldIdentification.force_error` and
        :meth:`FieldIdentification.balance_error`."""
        laws = tuple(laws) if isinstance(laws, Sequence) else (laws,)
        balance = _Balance(self, laws)
        f = balance.forces(laws, derivatives=False)[0]
        gap = balance.mesh.uniform @ f / self.length - self.force
        return {
            "force": float(np.sqrt(np.mean(gap**2)) / np.abs(self.force).max()),
            "balance": balance.left(f),
        }


class _VirtualMesh:
    """The coarse mesh of a test: ``M``, from the stresses P (11, 12, 21, 22 of each
    point) to the nodal forces of its free displacements, the load on them, the metric of
    their gradients and its inverse, the uniform field."""

    def __init__(self, test: FieldTest, cutoff: float = 1e-8):
        low, high = test._box
        nx, ny = test.mesh
        size = (high - low) / np.array([nx, ny])
        r = (test.points - low) / size
        cell = np.clip(np.floor(r).astype(np.int64), 0, [nx - 1, ny - 1])
        r = r - cell
        n = len(r)
        rows, cols, vals = [], [], []
        for di in (0, 1):
            for dj in (0, 1):
                node = (cell[:, 0] + di) * (ny + 1) + cell[:, 1] + dj
                nr = r[:, 0] if di else 1.0 - r[:, 0]
                ns = r[:, 1] if dj else 1.0 - r[:, 1]
                grad = ((1.0 if di else -1.0) / size[0] * ns, (1.0 if dj else -1.0) / size[1] * nr)
                for i in range(2):  # the component of u*
                    for j in range(2):  # its derivative
                        rows.append(4 * np.arange(n) + 2 * i + j)
                        cols.append(2 * node + i)
                        vals.append(grad[j])
        count = 2 * (nx + 1) * (ny + 1)
        B = sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(4 * n, count),
        )
        # the ends: along the pull 0 at the low end and one value at the high end, nothing
        # across it (the shear of a section has no resultant, its distribution is unknown)
        i, j = np.divmod(np.arange(count // 2), ny + 1)
        along = i if test.axis == 0 else j
        last = nx if test.axis == 0 else ny
        free = np.full(count, -1, dtype=np.int64)
        free[2 * np.flatnonzero(along == last) + test.axis] = 0
        across, side = (j, ny) if test.axis == 0 else (i, nx)
        held = (test.held[0] & (across == 0)) | (test.held[1] & (across == side))
        inner = np.repeat((along > 0) & (along < last) & ~held, 2)
        inner &= np.bincount(B.indices, minlength=count) > 0  # an element holds points
        free[inner] = 1 + np.arange(int(inner.sum()))
        keep = np.flatnonzero(free >= 0)
        self.size = int(free.max()) + 1
        R = sparse.csr_matrix(
            (np.ones(len(keep)), (keep, free[keep])), shape=(count, self.size)
        )  # fmt: skip
        B = (B @ R).tocsr()
        volume = np.repeat(test.areas * test.thickness, 4)
        self.M = B.T.multiply(volume).tocsr()  # u*-free x 4n
        self.metric = (self.M @ B).toarray()
        w, Q = np.linalg.eigh(self.metric)
        good = w > cutoff * w[-1]
        self.root = Q[:, good] / np.sqrt(w[good])
        self.inverse = self.root @ self.root.T  # of the metric
        self.load = np.zeros(self.size)
        self.load[0] = 1.0
        self.uniform = np.zeros(self.size)
        if any(test.held):  # the smoothest field that the held sides allow
            self.uniform = self.inverse[:, 0] * (test.length / self.inverse[0, 0])
        else:
            position = (along * size[test.axis])[:, None] * (np.arange(2) == test.axis)
            self.uniform[free[keep]] = position.ravel()[keep]
        self.columns = np.arange(4 * n).reshape(n, 4)


# -- laws ------------------------------------------------------------------------------


@dataclass(frozen=True)
class HyperelasticSheet:
    """An incompressible hyperelastic sheet in plane stress, its energy a polynomial of
    the invariants, ``W = Σ c_ij (I1 − 3)^i (I2 − 3)^j`` (MPa; ``{"c10": ..., "c01": ...}``:
    Mooney-Rivlin; ``c10``, ``c20``, ``c30``: Yeoh): ``coefficients``, all identified, or
    those of ``free``."""

    coefficients: dict
    free: tuple[str, ...] | None = None

    def __post_init__(self):
        c = {str(k): float(v) for k, v in dict(self.coefficients).items()}
        for k in c:
            if len(k) != 3 or k[0] != "c" or not k[1:].isdigit() or k == "c00":
                raise ValueError(f"hyperelastic sheet: c10, c01, c20..., not {k!r}")
        object.__setattr__(self, "coefficients", c)
        names = tuple(c) if self.free is None else tuple(self.free)
        if not names or not set(names) <= set(c):
            raise ValueError("free: some of the coefficients")
        object.__setattr__(self, "free", names)

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the parameters identified."""
        return self.free

    @property
    def values(self) -> np.ndarray:
        """Their values."""
        return np.array([self.coefficients[k] for k in self.free])

    @property
    def scales(self) -> np.ndarray:
        """The sizes of the parameters: the largest coefficient of the same degree."""
        c = self.coefficients
        degree = lambda k: int(k[1]) + int(k[2])  # noqa: E731
        size = lambda d: max(abs(v) for k, v in c.items() if degree(k) == d)  # noqa: E731
        return np.array([size(degree(k)) or 1.0 for k in self.free])

    @property
    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """The bounds of the parameters."""
        n = len(self.free)
        return np.full(n, -np.inf), np.full(n, np.inf)

    def with_values(self, values) -> HyperelasticSheet:
        """The law with other values of its parameters."""
        new = dict(zip(self.free, (float(v) for v in values), strict=True))
        return replace(self, coefficients={**self.coefficients, **new})

    def piola(self, gradients, *, angle: float = 0.0, derivatives: bool = True):
        """The first Piola-Kirchhoff stress ``(steps, n, 2, 2)`` (MPa) of the deformation
        ``gradients`` and its derivatives ``(parameters, steps, n, 2, 2)``."""
        F = np.asarray(gradients, dtype=float)
        J = np.linalg.det(F)[..., None, None]
        Fit = np.stack(
            [
                np.stack([F[..., 1, 1], -F[..., 1, 0]], axis=-1),
                np.stack([-F[..., 0, 1], F[..., 0, 0]], axis=-1),
            ],
            axis=-2,
        ) / J  # fmt: skip
        trace = (F**2).sum(axis=(-2, -1))[..., None, None]
        thin = 1.0 / J**2  # the square of the stretch of the thickness
        i1, i2 = trace + thin - 3.0, J**2 + trace * thin - 3.0
        d1 = 2.0 * (F - thin * Fit)
        d2 = 2.0 * (J**2 * Fit + thin * F - trace * thin * Fit)
        P = np.zeros_like(F)
        dP = np.zeros((len(self.free), *F.shape)) if derivatives else None
        for name, c in self.coefficients.items():
            i, j = int(name[1]), int(name[2])
            unit = np.zeros_like(F)
            if i:
                unit = unit + i * i1 ** (i - 1) * i2**j * d1
            if j:
                unit = unit + j * i1**i * i2 ** (j - 1) * d2
            P += c * unit
            if derivatives and name in self.free:
                dP[self.free.index(name)] = unit
        return P, dP

    def tension(self, stretch) -> np.ndarray:
        """The nominal stress (MPa) in uniaxial tension at the ``stretch``."""
        lam = np.asarray(stretch, dtype=float)
        F = np.zeros((1, lam.size, 2, 2))
        F[0, :, 0, 0], F[0, :, 1, 1] = lam.ravel(), lam.ravel() ** -0.5
        return self.piola(F, derivatives=False)[0][0, :, 0, 0].reshape(lam.shape)


# -- identification --------------------------------------------------------------------


class _Balance:
    """The nodal forces of the virtual mesh of a test and their derivatives with respect
    to the parameters of the laws of its phases, then to ``extra`` others, among which its
    taper (from the number ``taper``)."""

    def __init__(self, test: FieldTest, laws, extra: int = 0, taper=None, chunk: int = 4000):
        self.test, self.mesh = test, _VirtualMesh(test)
        self.places, self.taper = test._places, taper
        first = np.cumsum([0, *(len(law.names) for law in laws)])
        self.parts = []
        for k in range(len(laws)):
            index = np.flatnonzero(test.labels == k)
            for a in range(0, len(index), chunk):
                points = index[a : a + chunk]
                M = self.mesh.M[:, self.mesh.columns[points].ravel()]
                F = np.ascontiguousarray(test.gradients[:, points])
                self.parts.append((k, first[k], M, F, points))
        self.laws = int(first[-1])
        self.count = self.laws + int(extra)

    def forces(self, laws, others=(), derivatives: bool = True):
        """The internal nodal forces ``(free, steps)``, their derivatives ``(parameters,
        free, steps)``; ``others``: the values of the parameters after those of the laws."""
        at = self.taper
        slope = np.array(self.test.taper if at is None else others[at : at + 2])
        weight = 1.0 + self.places @ slope
        steps = len(self.test.force)
        f = np.zeros((self.mesh.size, steps))
        df = np.zeros((self.count, self.mesh.size, steps)) if derivatives else None
        for k, first, M, F, points in self.parts:
            P, dP = laws[k].piola(F, angle=self.test.angle, derivatives=derivatives)
            w = np.repeat(weight[points], 4)
            P = P.reshape(steps, -1)
            f += M @ (P * w).T
            if derivatives:
                for j in range(len(dP)):
                    df[first + j] += M @ (dP[j].reshape(steps, -1) * w).T
                if at is not None:
                    for j in range(2):
                        change = np.repeat(self.places[points, j], 4)
                        df[self.laws + at + j] += M @ (P * change).T
        return f, df

    def left(self, f) -> float:
        """The norm of the imbalance of the nodal forces ``f`` over that of the measured
        force, each displacement of the virtual mesh weighted by its energy."""
        q = self.mesh.root.T
        load = np.outer(q @ self.mesh.load, self.test.force)
        return float(np.linalg.norm(q @ f - load) / np.linalg.norm(load))


@dataclass
class FieldIdentification:
    """The outcome of :func:`identify_fields`: the ``laws`` of the phases, the ``names``
    and ``values`` of their parameters, their standard ``errors`` (those of the linearized
    fit: the scatter, not the bias of the noise; see the module) and ``correlation``; the
    ``condition`` number of the fit (the largest over the smallest singular value of its
    Jacobian, its columns normalized: above some hundreds the test does not tell some
    parameters apart; infinite where the tests do not depend on some parameters, whose
    errors are then infinite and whose values mean nothing: the law of a phase that stays
    elastic), the ``forces`` that the laws give each test against the measured ones (N, from
    the uniform field), what is left of the balance of each (``balances``,
    :meth:`balance_error`), whether it ``converged`` and in how many ``evaluations``. The
    ``tests`` carry the taper found, if one was looked for (``taper_x``, ``taper_y``)."""

    laws: tuple
    tests: tuple[FieldTest, ...]
    fields: str
    names: tuple[str, ...]
    values: np.ndarray
    errors: np.ndarray
    correlation: np.ndarray
    condition: float
    forces: tuple[np.ndarray, ...]
    balances: tuple[float, ...]
    imbalance: float
    converged: bool
    evaluations: int
    options: dict

    @property
    def law(self):
        """The law, of a sheet of one phase."""
        if len(self.laws) != 1:
            raise ValueError("several phases: laws")
        return self.laws[0]

    @property
    def by_name(self) -> dict[str, float]:
        """The parameters by name."""
        return dict(zip(self.names, (float(v) for v in self.values), strict=True))

    def force_error(self, test: int = 0) -> float:
        """The gap (root mean square over the steps) between the force of the laws and the
        measured one, over the largest measured force."""
        f, m = self.forces[test], self.tests[test].force
        return float(np.sqrt(np.mean((f - m) ** 2)) / np.abs(m).max())

    def balance_error(self, test: int = 0) -> float:
        """What the laws leave of the balance of a test over every displacement of its virtual
        mesh and every step, in the norm of their energy, over the same norm of the
        measured force: 0 for the right laws and exact fields, whatever the virtual fields of
        the fit. It compares laws on one test; its level also tells what the noise, the
        uneven thickness and the grid of the points leave to the right one."""
        return self.balances[test]

    def table(self) -> str:
        """The parameters, their standard errors, the balance of the tests and the strain
        that each phase reached, as text."""
        width = max(len(n) for n in self.names)
        lines = [f"{'parameter':<{width}}  {'value':>12}  {'std. error':>12}"]
        lines += [
            f"{n:<{width}}  {v:12.5g}  {e:12.2g}"
            for n, v, e in zip(self.names, self.values, self.errors, strict=True)
        ]
        lines.append(f"condition number {self.condition:.0f}; virtual fields: {self.fields}")
        for k, t in enumerate(self.tests):
            lines.append(
                f"{t.name}: the force within {100 * self.force_error(k):.2f} % (root mean "
                f"square), {100 * self.balance_error(k):.1f} % of the balance left"
            )
            for j, (half, most) in enumerate(100 * t.strains()):
                phase = f"phase {j}" if len(self.laws) > 1 else "the points"
                lines.append(
                    f"{t.name}: {phase} strained to {half:.2g} % (median), {most:.2g} % (95 %)"
                )
        blind = [n for n, e in zip(self.names, self.errors, strict=True) if not np.isfinite(e)]
        if blind:
            lines.append(f"unknown, the tests do not depend on them: {', '.join(blind)}")
        if not self.converged:
            lines.append("not converged")
        return "\n".join(lines)

    def check_steps(self, every: int = 2) -> dict:
        """The same fit with one load step out of ``every`` (the last one kept): the
        ``stress`` change (root mean square over the points and steps of the tests, relative
        to that of the stress) and the ``parameters`` of the second fit. A change beyond a few
        tenths of a per cent tells that the load steps are too coarse to follow the strain
        path, or so fine that the noise makes plastic strain."""
        tests = []
        for t in self.tests:
            last = len(t.force) - 1
            tests.append(t.select(np.arange(last, -1, -int(every))[::-1]))
        other = identify_fields(self.laws, tests, fields=self.fields, **self.options)
        num = den = 0.0
        for t in self.tests:
            for k in range(len(self.laws)):
                F = np.ascontiguousarray(t.gradients[:, t.labels == k])
                a = self.laws[k].piola(F, angle=t.angle, derivatives=False)[0]
                b = other.laws[k].piola(F, angle=t.angle, derivatives=False)[0]
                num += float(((a - b) ** 2).sum())
                den += float((a**2).sum())
        return {"stress": math.sqrt(num / den), "parameters": other.by_name}


def identify_fields(
    laws,
    tests,
    *,
    fields: str = "sensitivity",
    scale_fraction: float = 0.3,
    tolerance: float = 1e-6,
    settled: float = 0.02,
    max_updates: int = 12,
    taper: bool = False,
) -> FieldIdentification:
    """The parameters of the ``laws`` (one, or one per phase: that of the label ``k`` of
    the points is ``laws[k]``) for which the stresses of the measured gradients balance the
    forces of the ``tests`` (one :class:`FieldTest` or several, together), from the values
    of the laws given. ``fields``: the virtual fields (see the module), those of the
    sensitivities updated until the parameters no longer move by more than ``tolerance``
    (relative), or their move changes the balance by less than ``settled`` times what is
    left of it (at most ``max_updates`` times). ``scale_fraction``: the work of the virtual
    fields of each parameter is counted relative to the mean of its largest values, this share
    of the steps (Marek et al. 2017). ``taper``: with the laws, a linear change of the
    thickness of each test along x and y (from that of the test: :class:`FieldTest`), its mean
    kept: ``taper_x`` and ``taper_y``, and the number of the test where there are several."""
    laws = tuple(laws) if isinstance(laws, Sequence) else (laws,)
    tests = tuple(tests) if isinstance(tests, Sequence) else (tests,)
    if not laws or not tests:
        raise ValueError("identify_fields: at least one law and one test")
    if fields not in VIRTUAL_FIELDS:
        raise ValueError(f"fields: one of {VIRTUAL_FIELDS}")
    if not 0 < scale_fraction <= 1:
        raise ValueError("scale_fraction: in (0, 1]")
    seen = np.unique(np.concatenate([np.unique(t.labels) for t in tests]))
    if not np.array_equal(seen, np.arange(len(laws))):
        raise ValueError(f"one law for each label of the points: labels {seen.tolist()}")
    names = tuple(
        name if len(laws) == 1 else f"{name}[{k}]" for k, law in enumerate(laws)
        for name in law.names
    )  # fmt: skip
    cuts = np.cumsum([len(law.names) for law in laws])
    start = np.concatenate([law.values for law in laws])
    size = np.concatenate([law.scales for law in laws])
    low, high = (np.concatenate([law.limits[k] for law in laws]) for k in (0, 1))
    extra = 2 * len(tests) if taper else 0
    if taper:
        for k in range(len(tests)):
            suffix = "" if len(tests) == 1 else f"({k})"
            names += (f"taper_x{suffix}", f"taper_y{suffix}")
        # whatever the two changes within these bounds, there is some thickness everywhere
        reach = np.repeat([0.95 / np.abs(t._places).max(axis=0).sum() for t in tests], 2)
        start = np.concatenate([start, *(t.taper for t in tests)])
        size = np.concatenate([size, np.ones(extra)])
        low, high = np.concatenate([low, -reach]), np.concatenate([high, reach])
    # a positive parameter by its logarithm: those that the test sees only through their
    # product (Voce's Q b where nothing saturates) then lie on a straight line
    positive = low > 0

    def scaled(values):
        """The unknowns of the fit: logarithms, or values over their sizes."""
        out = np.asarray(values, dtype=float) / size
        with np.errstate(divide="ignore"):
            out[positive] = np.log(np.asarray(values, dtype=float)[positive])
        return out

    def physical(x):
        """The values of the parameters and their derivatives."""
        value, slope = x * size, size.copy()
        value[positive] = slope[positive] = np.exp(x[positive])
        return value, slope

    bounds = scaled(low), scaled(high)
    balances = [
        _Balance(t, laws, extra, 2 * k if taper else None) for k, t in enumerate(tests)
    ]  # fmt: skip
    peaks = [float(np.abs(t.force).max()) for t in tests]
    if min(peaks) <= 0:
        raise ValueError("identify_fields: a test without force")

    def build(x):
        """The laws of the unknowns."""
        parts = np.split(physical(x)[0], cuts)[:-1]
        return tuple(law.with_values(v) for law, v in zip(laws, parts, strict=True))

    cache: dict = {"x": None, "out": None, "count": 0, "error": None}

    def forces(x):
        """The nodal forces of each test and their derivatives over the scaled
        parameters, those of the last ``x`` kept."""
        if cache["x"] is None or not np.array_equal(cache["x"], x):
            try:
                new = build(x)
                others = physical(x)[0][cuts[-1] :]
                out = [b.forces(new, others) for b in balances]
                slope = physical(x)[1][:, None, None]
                out = [(f, df * slope) for f, df in out]
            except ValueError as error:  # a law without stresses: a step too far
                out, cache["error"] = None, error
            cache.update(x=np.array(x), out=out, count=cache["count"] + 1)
        return cache["out"]

    def fixed_fields():
        """The virtual fields that do not depend on the law, ``(fields, free)``."""
        if fields == "uniform":
            return [
                b.mesh.uniform[None] / (p * b.test.length)
                for b, p in zip(balances, peaks, strict=True)
            ]
        out = []
        for b, p in zip(balances, peaks, strict=True):
            q = b.mesh.root.T
            out.append(q / (p * np.linalg.norm(q[:, 0])))
        return out

    def sensitivity_fields(x):
        """One virtual field per parameter and step, ``(parameters, free, steps)``, scaled."""
        q, work = [], []
        for b, (f, df) in zip(balances, forces(x), strict=True):
            s = df
            if fields == "incremental":
                s = np.diff(df, axis=2, prepend=0.0)
            v = b.mesh.inverse @ s
            q.append(v)
            work.append(np.abs(np.einsum("jas,as->js", v, f)))
        w = np.sort(np.concatenate(work, axis=1), axis=1)[:, ::-1]
        top = max(1, math.ceil(scale_fraction * w.shape[1]))
        scale = w[:, :top].mean(axis=1)
        dead = scale <= 1e-12 * max(scale.max(), 1e-300)
        if dead.all():
            raise ValueError("identify_fields: the tests depend on no parameter of the laws")
        scale[dead] = np.inf  # a parameter that the tests do not see does not move
        return [v / scale[:, None, None] for v in q]

    def system(x, q):
        """The residuals and their Jacobian for the virtual fields ``q``."""
        out = forces(x)
        if out is None:
            return None, None
        r, J = [], []
        for b, (f, df), v in zip(balances, out, q, strict=True):
            gap = f - b.mesh.load[:, None] * b.test.force
            if v.ndim == 2:
                r.append((v @ gap).ravel())
                J.append(np.einsum("ka,jas->jks", v, df, optimize=True).reshape(len(df), -1))
            else:
                r.append(np.einsum("kas,as->ks", v, gap, optimize=True).ravel())
                J.append(np.einsum("kas,jas->jks", v, df, optimize=True).reshape(len(df), -1))
        return np.concatenate(r), np.concatenate(J, axis=1).T

    x = scaled(np.clip(start, low, high))
    if forces(x) is None:
        raise ValueError("identify_fields: no stresses for the starting values") from cache["error"]
    moving = fields in ("sensitivity", "incremental")
    count = sum(len(t.force) for t in tests)
    q = sensitivity_fields(x) if moving else fixed_fields()
    converged = False

    def residuals(y, q):
        r = system(y, q)[0]
        return np.full(_length(q, balances), np.nan) if r is None else r

    for update in range(max_updates if moving else 1):
        # the first fields, of the starting values, are only worth a rough fit
        tol = max(tolerance, 10.0 ** -(2 + 2 * update)) if moving else tolerance
        sol = least_squares(
            residuals, x, jac=lambda y, q: system(y, q)[1], args=(q,), bounds=bounds,
            x_scale="jac", xtol=tol, ftol=tol, gtol=1e-15, max_nfev=60,
        )  # fmt: skip
        move = sol.x - x
        size_x = np.where(positive, 1.0, np.maximum(np.abs(sol.x), 1e-3))
        size_x[cuts[-1] :] = 1.0  # a taper is a ratio already
        step = float(np.max(np.abs(move) / size_x))
        # what the move changes in the balance, against what is left of it: parameters that
        # the tests do not tell apart may wander without end, the balance no longer moves
        unseen = np.linalg.norm(sol.jac @ move) <= settled * np.linalg.norm(sol.fun)
        x = sol.x
        if not moving:
            converged = sol.status > 0
            break
        if tol <= tolerance and (step <= 10 * tolerance or unseen):
            converged = True
            break
        q = sensitivity_fields(x)
    r, J = system(x, q)
    final = build(x)
    if taper:
        found = physical(x)[0][cuts[-1] :].reshape(-1, 2)
        tests = tuple(replace(t, taper=tuple(g)) for t, g in zip(tests, found, strict=True))
    norms = np.linalg.norm(J, axis=0)
    unseen = norms <= 1e-12 * max(norms.max(), 1e-300)
    norms[unseen] = 1.0
    s = np.linalg.svd(J / norms, compute_uv=False)
    inverse = np.linalg.pinv((J / norms).T @ (J / norms)) / np.outer(norms, norms)
    dof = max(min(len(r), count * len(names)) - len(names), 1)
    deviation = np.sqrt(np.maximum(np.diag(inverse), 1e-300))
    deviation[unseen] = np.inf
    out = forces(x)
    return FieldIdentification(
        laws=final,
        tests=tests,
        fields=fields,
        names=names,
        values=physical(x)[0],
        errors=deviation * math.sqrt(float(r @ r) / dof) * physical(x)[1],
        correlation=inverse / np.outer(deviation, deviation),
        condition=math.inf if unseen.any() else float(s[0] / max(s[-1], 1e-300)),
        forces=tuple(
            b.mesh.uniform @ f / b.test.length for b, (f, _) in zip(balances, out, strict=True)
        ),
        balances=tuple(b.left(f) for b, (f, _) in zip(balances, out, strict=True)),
        imbalance=float(np.sqrt(np.mean(r**2))),
        converged=bool(converged),
        evaluations=int(cache["count"]),
        options={"scale_fraction": scale_fraction, "tolerance": tolerance,
                 "settled": settled, "max_updates": max_updates, "taper": taper},
    )  # fmt: skip


def _length(q, balances) -> int:
    return sum(len(v) * len(b.test.force) for v, b in zip(q, balances, strict=True))
