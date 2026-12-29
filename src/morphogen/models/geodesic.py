"""Zones of influence of Poisson germs for other distances than the Euclidean one: the
Voronoi tessellations of the ``L^p`` metrics (Jeulin 2021, §7.4) and the geodesic random
tessellations (§7.5), with Johnson-Mehl germs born at random delays.

**The ``L^p`` metrics** (Eq. 7.4). ``d_p(x, y) = (Σ |x_i - y_i|^p)^(1/p)``: for ``p = 2``
the Voronoi tessellation; for ``p = 1`` and ``p = ∞`` cells whose faces are parallel to
those of the balls of the metric, octahedra and cubes (the tessellation is not isotropic);
for other ``p`` faces curved. Theorem 7.1: a set ``K`` lies in the cell of one germ with the
probability ``P(K) = θ ∫ exp(-θ |F(K, y)|) dy``, ``F(K, y) = ∪_(x ∈ K) B(x, d(x, y))`` the
flower of ``K`` about ``y`` (Eq. 7.6), for any metric; every germ has a cell, of mean
volume ``1/θ``.

**Geodesic tessellations** (Definition 7.5). The zones of influence of the germs for a
geodesic distance ``d_G``, the length of the shortest paths in a medium: here on the
voxels of a lattice, an edge of length ``l`` between neighbours ``a`` and ``b`` weighing
``l (c_a + c_b) / 2 + w |f_a - f_b|`` (:mod:`morphogen.kernels.geodesic`). The neighbours of
a voxel (``stencil``) are the 26 of the ``3^3`` block about it (8 in a plane), whose paths
overstate the Euclidean distance by up to 12.8 % (8.0 % on average over the directions;
8.2 % and 5.1 % in a plane: the zones are anisotropic polyhedra), or the 98 voxels of the
``5^3`` block in directions of their own (16 in a plane; the cost of a long edge sampled
at its middle too), by up to 4.9 % (2.0 % on average; 2.8 % and 1.2 % in a plane), three
or four times as slow:

* ``metric: speed``: ``c = 1 / v``, the inverse of a speed of growth set by the phases of
  another model (``medium``, ``speeds``): grains grown at the speeds of the phases they
  cross, faster in one, slower in another;
* ``metric: field``: ``c = 1`` and ``w`` the ``relief`` of a Gaussian random function ``f``
  (correlation length ``correlation_length``, unit variance): a path pays its length and
  the variations of ``f`` along it. For a large relief the distance is the topographic
  distance ``|f(x) - f(y)|`` between neighbours of the book, its zones of influence the
  catchment basins of ``f`` flooded from the germs (the stochastic watershed); for none, the
  Voronoi tessellation of the lattice.

Theorem 7.2 holds on the lattice as in space: given the medium, two voxels ``a`` and ``b``
lie in the zone of one germ with the probability ``Σ_y q (1 - q)^(N(y))`` (Eq. 7.12 on the
voxels: ``q = 1 - exp(-θ v)`` the probability of a germ in a voxel of volume ``v``, ``N(y)``
the voxels other than ``y`` nearer to ``a`` than ``y`` is, or nearer to ``b``, the geodesic
flower of ``{a, b}`` about ``y``): :func:`flower_probability`. A random medium makes it a
random variable, whose mean is that of a stationary random tessellation (§7.5).

**Johnson-Mehl germs** (Eq. 7.7, ``delay``). The germs are born at times uniform over a
period and grow at one speed: a germ ``k`` starts at the delay ``τ_k`` (its birth times the
speed, uniform in ``[0, delay]``), the cell of ``x`` that of the least ``d(x, x_k) + τ_k``,
and a germ that a grain reaches before its birth is not born. In a medium of speeds, the
times of growth are the geodesic distances.

**Speeds of growth varying with the birth** (Eq. 7.7, ``growth_exponent``). The germ born
at the delay ``τ_k`` grows at the speed ``α_k = (1 + τ_k / delay)^γ`` (``γ = 0``: one
speed). For the ``L^p`` metrics the cell of ``x`` is that of the least ``d(x, x_k) / α_k +
τ_k`` among the germs born outside the grains (Eq. 7.7, exactly: a fast crystal may pass
beyond a slow one, and its cell then has several pieces). In a medium, each crystal
grows at its speed along the geodesics and stops where it meets another (the growth of
Definition 7.4, computed by the same Dijkstra's algorithm, each edge weighed by the
slowness of the crystal that crosses it): its cell is connected.

**Laguerre cells** (``radius``, §7.4.2). Each germ has a random radius ``R_k``, and the
cell of ``x`` is that of the least ``d_p(x, x_k)^p - R_k^p`` for the ``L^p`` metrics (the
power of Eq. 7.8 for ``p = 2``, the Laguerre tessellation, whose faces are planes; curved
faces otherwise), of the least ``d_G(x, x_k)^2 - R_k^2`` for a geodesic distance (the power
of the geodesic metric: in a medium of speeds, or on a relief). Some germs have no cell. The
power is not additive along paths, so each germ has a search of its own, bounded: the least
power at a voxel is at most ``P = max_x (d_0(x)^2 - R_(k(x))^2)``, ``d_0`` the distance to
the nearest germ ``k(x)`` (one search from all the germs), so the germ ``k`` wins only
within the distance ``sqrt(P + R_k^2)`` of it, and every voxel ``u`` of the shortest paths
to the voxels it wins lies within ``sqrt(d_0(u)^2 + R_k^2)`` of it (as ``d_0(x) <= d_0(u) +
d(u, x)``): the searches stop at these bounds, and the zones are exact on the lattice
(:func:`power_zones`).

**Germs set off by a front** (``trigger``, for the ``L^p`` metrics;
:mod:`morphogen.models.triggered`). A germ is born when a front comes within its own distance
``d_k`` of it: a first front, plane, that crosses the box along the axis ``front``, or the front
of another germ. All of them advance at one speed, so the boundaries are conics whose foci
are the germs, as the marks of the microcracks that open ahead of a fast crack, and the front as
a whole goes faster than each of them (``front_speed``, an attribute of the realization). The
plane front leaves the lower face of a box that is not periodic, in which its zone is one more
cell; a periodic box is in the regime where the front has crossed it many times.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen._utils import check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.kernels import geodesic as _kernels
from morphogen.models.base import Model, param, register
from morphogen.models.lattice_field import LatticeField, lattice_shape
from morphogen.models.nested import _child_seeds
from morphogen.models.triggered import FrontGerms, front_speed
from morphogen.seeding import SeedLike, make_rng

METRICS = ("lp", "speed", "field")
#: Voxels along the longest side of the lattice when no cell size is given
_DEFAULT_CELLS = 64


def zones(cost, sources, delays=None, *, spacing=(1.0, 1.0, 1.0), field=None,
          relief: float = 0.0, periodic: bool = False, speeds=None,
          stencil: int = 1) -> tuple[np.ndarray, ...]:  # fmt: skip
    """The zones of influence of germs on the voxels of a lattice: ``cost`` the cost per
    unit length of each voxel (3D array), ``sources`` the indices ``(i, j, k)`` of the voxels
    of the germs (rows), ``delays`` their starting delays (0), ``field`` and ``relief`` the
    function whose variations cost ``relief`` per unit, ``speeds`` the speeds of growth of
    the germs (1: the geodesic distance itself; else each germ's crystal grows at its
    speed and stops where it meets another, the growth of Definition 7.4), ``stencil`` the
    neighbours of a voxel (1: the ``3^3`` block, 2: the ``5^3`` block). Returns the label of
    the nearest germ of each voxel and its time of arrival (module docstring)."""
    _check_stencil(stencil)
    cost = np.ascontiguousarray(cost, dtype=float)
    src = np.ascontiguousarray(sources, dtype=np.int64).reshape(-1, 3)
    flat = np.ravel_multi_index(tuple(src.T), cost.shape).astype(np.int64)
    delays = np.zeros(len(flat)) if delays is None else np.asarray(delays, dtype=float)
    f = np.zeros_like(cost) if field is None else np.ascontiguousarray(field, dtype=float)
    slowness = (np.ones(len(flat)) if speeds is None
                else 1.0 / np.asarray(speeds, dtype=float).reshape(len(flat)))  # fmt: skip
    labels = np.empty(cost.size, dtype=np.int64)
    dist = np.empty(cost.size)
    _kernels.zones(cost, f, float(relief), np.asarray(spacing, dtype=float), bool(periodic), flat,
                   np.ascontiguousarray(delays, dtype=float),
                   np.ascontiguousarray(slowness, dtype=float), labels, dist,
                   int(stencil))  # fmt: skip
    return labels.reshape(cost.shape), dist.reshape(cost.shape)


def _check_stencil(stencil) -> None:
    if stencil not in (1, 2):
        raise ValueError(f"stencil: 1 (the 3^3 block) or 2 (the 5^3 block), got {stencil!r}")


def power_zones(cost, sources, radii, *, spacing=(1.0, 1.0, 1.0), field=None,
                relief: float = 0.0, periodic: bool = False,
                stencil: int = 1) -> tuple[np.ndarray, ...]:  # fmt: skip
    """The Laguerre zones of germs of radii ``radii`` for the geodesic distance ``d`` of the
    lattice (arguments of :func:`zones`): the label of the germ of the least power ``d^2 -
    R^2`` at each voxel, and that power. Exact on the lattice: one search per germ, bounded
    (module docstring)."""
    _check_stencil(stencil)
    cost = np.ascontiguousarray(cost, dtype=float)
    src = np.ascontiguousarray(sources, dtype=np.int64).reshape(-1, 3)
    flat = np.ravel_multi_index(tuple(src.T), cost.shape).astype(np.int64)
    radii = np.ascontiguousarray(np.broadcast_to(radii, len(flat)), dtype=float)
    if np.any(radii < 0):
        raise ValueError("radii: non-negative")
    f = np.zeros_like(cost) if field is None else np.ascontiguousarray(field, dtype=float)
    nearest, d0 = zones(cost, src, spacing=spacing, field=f, relief=relief, periodic=periodic,
                        stencil=stencil)  # fmt: skip
    cutoff = float(np.max(d0**2 - radii[nearest] ** 2))
    labels = np.empty(cost.size, dtype=np.int64)
    power = np.empty(cost.size)
    _kernels.power_zones(cost, f, float(relief), np.asarray(spacing, dtype=float),
                         bool(periodic), flat, radii, cutoff, d0, labels, power,
                         int(stencil))  # fmt: skip
    return labels.reshape(cost.shape), power.reshape(cost.shape)


def flower_probability(cost, a, b, intensity: float, *, spacing=(1.0, 1.0, 1.0), field=None,
                       relief: float = 0.0, periodic: bool = False,
                       stencil: int = 1) -> float:  # fmt: skip
    """Theorem 7.2 on the lattice: the probability that the voxels ``a`` and ``b`` (indices
    ``(i, j, k)``) lie in the zone of one germ, the germs Poisson of ``intensity`` per unit
    volume, snapped to the voxels: ``Σ_y q (1 - q)^(N(y))``, ``q = 1 - exp(-θ v)``, ``N(y)``
    the voxels other than ``y`` strictly nearer to ``a`` than ``y`` is, or to ``b`` (the
    geodesic flower of ``{a, b}`` about ``y``)."""
    kw = {"spacing": spacing, "field": field, "relief": relief, "periodic": periodic,
          "stencil": stencil}  # fmt: skip
    _, da = zones(cost, [a], **kw)
    _, db = zones(cost, [b], **kw)
    da, db = da.reshape(-1), db.reshape(-1)
    below_a = np.searchsorted(np.sort(da), da)  # strictly nearer to a
    below_b = np.searchsorted(np.sort(db), db)
    both = np.empty(len(da), dtype=np.int64)
    _kernels.dominated(da, db, both)
    count = below_a + below_b - both
    q = -math.expm1(-float(intensity) * float(np.prod(spacing)))
    return float(np.sum(q * np.exp(count * math.log1p(-q))))


def _born(germs, delays, speeds, p: float, box=None) -> np.ndarray:
    """The germs born outside the grains (Eq. 7.7): taken in the order of their delays, a
    germ is born unless a crystal born before it has reached its site, ``d(x_j, x_k) / α_k +
    τ_k < τ_j``. Returns their indices."""
    order = np.argsort(delays, kind="stable")
    pts = np.mod(germs, box) if box is not None else germs
    tree = cKDTree(pts, boxsize=box)
    born = np.zeros(len(germs), dtype=bool)
    fastest = float(np.max(speeds))
    for j in order:
        reach = fastest * float(delays[j])  # the farthest a crystal can come from by τ_j
        near = tree.query_ball_point(pts[j], reach, p=p) if reach > 0 else []
        near = [k for k in near if born[k] and k != j]
        if near:
            d = np.array([_dist(pts[j], pts[k], p, box) for k in near])
            if np.any(d / speeds[near] + delays[near] < delays[j]):
                continue
        born[j] = True
    return np.flatnonzero(born)


def _dist(a, b, p: float, box=None) -> float:
    delta = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    if box is not None:
        delta = np.minimum(delta, np.asarray(box) - delta)
    return float(np.max(delta)) if math.isinf(p) else float(np.sum(delta**p) ** (1.0 / p))


@register
@dataclass(frozen=True)
class GeodesicVoronoi(Model):
    """Zones of influence of Poisson germs for an ``L^p`` metric (Jeulin 2021, §7.4) or a
    geodesic distance (§7.5): of a medium of speeds of growth (the phases of another
    model), or of a Gaussian random function whose variations cost (its relief: from the
    Voronoi tessellation to the catchment basins of the stochastic watershed); with
    Johnson-Mehl germs born at random delays, Laguerre germs of random radii (of the
    power of the metric), or germs set off by a front that comes near them. Each cell of a
    phase drawn independently (a mosaic). The geodesic distances are those of a lattice
    (``cell_size``, ``stencil``)."""

    name = "geodesic_voronoi"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "phase 1"}
    count_label = "cells"

    n_cells: int | None = param(
        None,
        doc="Number of germs: exactly this many in a periodic box, Poisson germs of "
        "intensity n_cells / volume otherwise",
        kind="int",
    )
    intensity: float | None = param(None, doc="Germs per unit volume", unit="1/length^3")
    metric: str = param(
        "speed", doc="Distance: lp (the L^p metric), speed (a medium of speeds) or field (a "
        "Gaussian function whose variations cost)", kind="str",
    )  # fmt: skip
    p: float = param(2.0, doc="Exponent of the L^p metric (1 or more; .inf: the maximum)")
    medium: Model | None = param(
        None, doc="Metric speed: the model whose phases set the speeds (none: one speed)",
        kind="model",
    )  # fmt: skip
    speeds: tuple[float, ...] = param(
        (1.0, 1.0), doc="Metric speed: the speed of growth in each phase of the medium",
        kind="floats",
    )  # fmt: skip
    correlation_length: float = param(
        1.0, doc="Metric field: correlation length of the Gaussian function", unit="length"
    )
    relief: float = param(
        1.0, doc="Metric field: the cost of a unit of variation of the function (a length)",
        unit="length",
    )  # fmt: skip
    delay: float = param(
        0.0, doc="Johnson-Mehl germs: largest delay of a germ, a distance of growth (0: "
        "Voronoi)", unit="length",
    )  # fmt: skip
    growth_exponent: float = param(
        0.0, doc="Johnson-Mehl germs: the germ born at the delay t grows at the speed (1 + "
        "t / delay)^γ, γ this exponent (0: one speed)",
    )  # fmt: skip
    radius: Distribution | None = param(
        None, doc="The law of the radii of Laguerre germs, the cell of x that of the least "
        "d_p(x, x_k)^p - R_k^p (metric lp) or d_G(x, x_k)^2 - R_k^2 (geodesic) (none: "
        "Voronoi)", kind="distribution", unit="length",
    )  # fmt: skip
    cell_size: float | None = param(
        None, doc="Spacing of the lattice of the distances (default: 64 voxels along the "
        "longest side)", unit="length",
    )  # fmt: skip
    stencil: int = param(
        1, doc="Geodesic metrics: the neighbours of a voxel, 1 (the 26 of the 3^3 block: "
        "lengths overstated by up to 12.8 %) or 2 (the 98 of the 5^3 block: 4.9 %)",
        kind="int",
    )  # fmt: skip
    dimension: int = param(3, doc="2: germs in a plane, prisms through the box", kind="int")
    phase_fractions: tuple[float, ...] = param(
        (0.5, 0.5), doc="Probabilities of the phases 0, 1, ... of each cell", kind="floats"
    )
    trigger: Distribution | None = param(
        None, doc="Metric lp: the distance at which a front sets a germ off, a number or a law "
        "(each germ its own): a plane front that crosses the box, then those of the germs, all "
        "of one speed (none: germs born together)", kind="distribution", unit="length",
    )  # fmt: skip
    front: str = param(
        "x", doc="Germs set off by a front: the axis along which the plane front crosses the "
        "box, x, y or z", kind="str",
    )  # fmt: skip

    def _validate(self) -> None:
        if (self.n_cells is None) == (self.intensity is None):
            raise ValueError("give exactly one of 'n_cells' and 'intensity'")
        if self.n_cells is not None and self.n_cells < 1:
            raise ValueError("n_cells: a positive integer")
        if self.intensity is not None:
            check_positive(self.intensity, "intensity")
        if self.metric not in METRICS:
            raise ValueError(f"metric: one of {', '.join(METRICS)}, got {self.metric!r}")
        if not float(self.p) >= 1.0:
            raise ValueError("p: 1 or more")
        if any(not float(v) > 0 for v in self.speeds) or len(self.speeds) < 1:
            raise ValueError("speeds: positive speeds, one per phase of the medium")
        check_positive(self.correlation_length, "correlation_length")
        check_positive(self.relief, "relief", allow_zero=True)
        check_positive(self.delay, "delay", allow_zero=True)
        if self.growth_exponent != 0.0 and self.delay <= 0.0:
            raise ValueError("growth_exponent: for Johnson-Mehl germs (a positive delay)")
        if self.radius is not None:
            if self.metric == "lp" and not math.isfinite(float(self.p)):
                raise ValueError("radius: Laguerre germs for a finite p")
            if self.delay > 0.0:
                raise ValueError("radius: Laguerre germs or Johnson-Mehl germs, not both")
        if self.cell_size is not None:
            check_positive(self.cell_size, "cell_size")
        _check_stencil(self.stencil)
        if self.dimension not in (2, 3):
            raise ValueError("dimension: 2 or 3")
        p = np.asarray(self.phase_fractions, dtype=float)
        if p.ndim != 1 or len(p) < 1 or np.any(p < 0) or abs(p.sum() - 1.0) > 1e-9:
            raise ValueError("phase_fractions: non-negative probabilities summing to 1")
        if self.medium is not None and self.metric != "speed":
            raise ValueError("medium: for the metric speed")
        if self.trigger is not None:
            if self.metric != "lp":
                raise ValueError("trigger: germs set off by a front, for the metric lp")
            if self.delay > 0.0 or self.radius is not None:
                raise ValueError("trigger: germs set off by a front are neither Johnson-Mehl "
                                 "germs (delay) nor Laguerre germs (radius)")  # fmt: skip
        if self.front not in tuple("xyz"[: self.dimension]):
            raise ValueError(f"front: one of {', '.join('xyz'[: self.dimension])}, got "
                             f"{self.front!r}")  # fmt: skip

    @property
    def has_level_set(self) -> bool:
        return sorted(k for k, p in enumerate(self.phase_fractions) if p > 0) == [0, 1]

    def theta(self, domain: Domain | None = None) -> float:
        """The germs per unit volume (per unit area in the plane: the mean of the prisms'
        sections)."""
        if self.intensity is not None:
            return float(self.intensity)
        if domain is None:
            raise ValueError("the intensity implied by n_cells depends on the domain")
        size = domain.volume if self.dimension == 3 else domain.lengths[0] * domain.lengths[1]
        return self.n_cells / size

    def _step(self, domain: Domain) -> float:
        return (float(self.cell_size) if self.cell_size is not None
                else float(np.max(domain.lengths)) / _DEFAULT_CELLS)  # fmt: skip

    def _lattice(self, domain: Domain) -> tuple[Domain, Grid, tuple]:
        """The window of the germs (the domain, dilated by three mean spacings when it is
        not periodic) and the lattice of the distances on it."""
        theta = self.theta(domain)
        spacing = theta ** (-1.0 / self.dimension)
        h = self._step(domain)
        if domain.periodic:
            window, pad = domain, (0, 0, 0)
        else:  # the nearest germ lies within 1.5 spacings but with a chance of 1e-6
            ratio = 1.0
            if self.metric == "speed" and self.medium is not None:
                ratio = max(self.speeds) / min(self.speeds)
            margin = min(3.0, 1.5 * ratio) * spacing + float(self.delay)
            pad = tuple(math.ceil(margin / h) if (a < 2 or self.dimension == 3) else 0
                        for a in range(3))  # fmt: skip
            core = lattice_shape(domain, h, self.dimension)
            step = domain.lengths / np.asarray(core)
            lower = domain.lower - np.asarray(pad) * step
            upper = domain.upper + np.asarray(pad) * step
            window = Domain(tuple(upper - lower), origin=tuple(lower), periodic=False)
        shape = tuple(int(n) for n in np.asarray(lattice_shape(domain, h, self.dimension))
                      + 2 * np.asarray(pad))  # fmt: skip
        return window, Grid(window, shape), pad

    def _germs(self, rng, window: Domain, domain: Domain) -> np.ndarray:
        theta = self.theta(domain)
        if self.dimension == 3:
            n = (self.n_cells if (self.n_cells is not None and domain.periodic)
                 else int(rng.poisson(theta * window.volume)))  # fmt: skip
            return window.lower + rng.random((n, 3)) * window.lengths
        area = window.lengths[0] * window.lengths[1]
        n = (self.n_cells if (self.n_cells is not None and domain.periodic)
             else int(rng.poisson(theta * area)))  # fmt: skip
        xy = window.lower[:2] + rng.random((n, 2)) * window.lengths[:2]
        return np.column_stack([xy, np.full(n, window.lower[2] + 0.5 * window.lengths[2])])

    def _metric_fields(self, window: Domain, grid: Grid, seed) -> tuple:
        """The cost per unit length of the voxels, the function and its relief."""
        if self.metric == "speed":
            if self.medium is None:
                return np.full(grid.shape, 1.0 / float(self.speeds[0])), None, 0.0
            medium = self.medium.generate(window, seed)
            phase = np.asarray(medium.voxelize(grid=grid).data, dtype=np.int64)
            speeds = np.asarray(self.speeds, dtype=float)
            if phase.max(initial=0) >= len(speeds):
                raise ValueError(f"speeds: one per phase of the medium (phases up to "
                                 f"{int(phase.max())})")  # fmt: skip
            return 1.0 / speeds[phase], None, 0.0
        from morphogen.models.gaussian import GaussianExcursion

        field = GaussianExcursion(correlation_length=self.correlation_length, threshold=0.0)
        values = np.asarray(field.generate(window, seed).field(grid=grid).data, dtype=float)
        return np.ones(grid.shape), values, float(self.relief)

    def generate(self, domain: Domain, seed: SeedLike = None) -> LatticeField:
        rng, seed_info = make_rng(seed)
        seeds = _child_seeds(rng, seed_info, 2)
        local = np.random.default_rng(seeds[1])
        if self.trigger is not None:
            return self._set_off(domain, local, seed_info)
        window, grid, pad = self._lattice(domain)
        germs = self._germs(local, window, domain)
        delays = local.uniform(0.0, float(self.delay), len(germs)) if self.delay > 0 else None
        speeds = None
        if delays is not None and self.growth_exponent != 0.0:
            speeds = (1.0 + delays / float(self.delay)) ** float(self.growth_exponent)
        radii = None
        if self.radius is not None:
            radii = np.asarray(self.radius.sample(local, len(germs)), dtype=float)
        p = np.asarray(self.phase_fractions, dtype=float)
        germ_phases = local.choice(len(p), size=len(germs), p=p / p.sum()).astype(np.uint8)
        if len(germs) == 0:
            labels = np.zeros(grid.shape, dtype=np.int64)
            germ_phases = np.array([local.choice(len(p), p=p / p.sum())], dtype=np.uint8)
        elif self.metric == "lp":
            labels = self._lp_labels(germs, delays, grid, domain.periodic, speeds, radii)
        else:
            cost, field, relief = self._metric_fields(window, grid, seeds[0])
            idx = np.floor((germs - window.lower) / grid.spacing).astype(np.int64)
            idx = np.clip(idx, 0, np.asarray(grid.shape) - 1)
            if self.dimension == 2:
                idx[:, 2] = 0
            kw = {"spacing": grid.spacing, "field": field, "relief": relief,
                  "periodic": domain.periodic, "stencil": int(self.stencil)}  # fmt: skip
            if radii is not None:
                labels, _ = power_zones(cost, idx, radii, **kw)
            else:
                labels, _ = zones(cost, idx, delays, speeds=speeds, **kw)
        nx, ny, nz = grid.shape
        core = labels[pad[0] : nx - pad[0], pad[1] : ny - pad[1], pad[2] : nz - pad[2]]
        present, relabelled = np.unique(core, return_inverse=True)
        relabelled = relabelled.reshape(core.shape).astype(np.int32)
        phases = germ_phases[np.maximum(present, 0)][relabelled]
        return LatticeField(
            domain, phases, labels=relabelled,
            attributes={"label_kind": "cells", "n_germs": len(germs),
                        "metric": self.metric},
            model=self, seed=seed_info,
        )  # fmt: skip

    def _front_window(self, domain: Domain, axis: int) -> Domain:
        """The germs that a plane front from the lower face of a box may set off and whose
        cells may meet it: 1.5 mean spacings and the reach of a germ beyond the upper face, and
        across the axis as far as the quickest chains of germs wander. In mean spacings, a chain
        of germs of the reach ``d`` makes steps of ``l = (2 d)^(-(D - 1) / (D + 1))`` along the
        axis and ``(2 d)^(1 / (D + 1))`` across it, and wanders over a length ``X`` by about
        ``(X / l)^(2/3)`` steps across: about one voxel in a thousand is then given to another
        germ than in a window without end."""
        dim = self.dimension
        spacing = self.theta(domain) ** (-1.0 / dim)
        reach = self.trigger.moment(dim) ** (1.0 / dim)
        d, length = 2.0 * reach / spacing, float(domain.lengths[axis]) / spacing
        steps = length * d ** ((dim - 1) / (dim + 1))
        margin = np.full(3, max(1.5, d ** (1.0 / (dim + 1)) * steps ** (2.0 / 3.0)) * spacing)
        if dim == 2:
            margin[2] = 0.0
        lower, upper = domain.lower - margin, domain.upper + margin
        lower[axis] = domain.lower[axis]
        upper[axis] = domain.upper[axis] + 1.5 * spacing + reach
        return Domain(tuple(upper - lower), origin=tuple(lower), periodic=False)

    def _set_off(self, domain: Domain, rng, seed_info) -> LatticeField:
        """The cells of germs set off by a front (:mod:`morphogen.models.triggered`)."""
        axes, axis = self.dimension, "xyz".index(self.front)
        grid = Grid(domain, lattice_shape(domain, self._step(domain), axes))
        window = domain if domain.periodic else self._front_window(domain, axis)
        germs = self._germs(rng, window, domain)[:, :axes]
        p = np.asarray(self.phase_fractions, dtype=float)
        germ_phases = rng.choice(len(p), size=len(germs) + 1, p=p / p.sum()).astype(np.uint8)
        reach = np.asarray(self.trigger.sample(rng, len(germs)), dtype=float)
        if domain.periodic and len(germs):
            fronts = FrontGerms.steady(germs - domain.lower[:axes], reach, domain.lengths[:axes],
                                       axis=axis, p=float(self.p))  # fmt: skip
        else:
            fronts = FrontGerms.from_plane(germs, reach, start=float(domain.lower[axis]),
                                           axis=axis, p=float(self.p))  # fmt: skip
        labels, times = fronts.zones(grid)
        if fronts.start is None:
            speed = fronts.speed
        else:  # from the lower face to the last voxels, by their mean time
            end = float(np.mean(np.take(times, -1, axis=axis)))
            speed = (float(domain.lengths[axis]) - 0.5 * float(grid.spacing[axis])) / end
        present, relabelled = np.unique(labels, return_inverse=True)  # (-1: the plane front)
        relabelled = relabelled.reshape(grid.shape).astype(np.int32)
        return LatticeField(
            domain, germ_phases[present][relabelled], labels=relabelled,
            attributes={"label_kind": "cells", "n_germs": len(germs), "metric": self.metric,
                        "front_speed": speed,
                        "nucleation_times": np.append(fronts.birth, 0.0)[present].tolist()},
            model=self, seed=seed_info,
        )  # fmt: skip

    def _lp_labels(self, germs, delays, grid: Grid, periodic: bool, speeds=None,
                   radii=None) -> np.ndarray:  # fmt: skip
        """The cell of each voxel for the ``L^p`` metric, exactly at its centre: the least
        score ``d``, ``d / α_k + τ_k`` (Johnson-Mehl germs) or ``d^p - R_k^p`` (Laguerre germs)
        among the germs that may still win, the nearest ones searched farther and farther."""
        axes = 3 if self.dimension == 3 else 2
        box = grid.domain.lengths[:axes] if periodic else None
        lower = grid.domain.lower[:axes] if periodic else 0.0
        pts = grid.center_points()[:, :axes] - lower
        if box is not None:
            pts = np.mod(pts, box)
        p = float(self.p)
        alive = np.arange(len(germs))
        if speeds is not None:
            alive = _born(germs[:, :axes] - lower, delays, speeds, p, box)
        tree = cKDTree(np.mod(germs[alive, :axes] - lower, box) if box is not None
                       else germs[alive, :axes] - lower, boxsize=box)  # fmt: skip
        if delays is None and radii is None:
            _, idx = tree.query(pts, k=1, p=p)
            return alive[np.asarray(idx, dtype=np.int64)].reshape(grid.shape)
        tau = None if delays is None else delays[alive]
        alpha = None if speeds is None else speeds[alive]
        rad = None if radii is None else radii[alive]

        def score(d, i):
            if rad is not None:
                return d**p - rad[i] ** p
            out = d if alpha is None else d / alpha[i]
            return out + tau[i]

        def floor(d):  # the least score of a germ at the distance d or more
            if rad is not None:
                return d**p - float(rad.max()) ** p
            return d if alpha is None else d / float(alpha.max())

        n = len(alive)
        out = np.empty(len(pts), dtype=np.int64)
        todo = np.arange(len(pts))
        k = min(n, 8)
        while len(todo):
            d, idx = tree.query(pts[todo], k=k, p=p)
            d, idx = np.asarray(d).reshape(len(todo), -1), np.asarray(idx).reshape(len(todo), -1)
            total = score(d, np.minimum(idx, n - 1))
            best = np.argmin(total, axis=1)
            rows = np.arange(len(todo))
            sure = (floor(d[:, -1]) >= total[rows, best]) | (k == n)
            out[todo[sure]] = alive[idx[rows[sure], best[sure]]]
            todo = todo[~sure]
            k = min(n, 2 * k)
        return out.reshape(grid.shape)

    def expected_count(self, domain: Domain) -> float:
        """The mean number of germs whose cells may meet the domain (those in it)."""
        size = domain.volume if self.dimension == 3 else domain.lengths[0] * domain.lengths[1]
        return self.theta(domain) * size

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {f"volume_fraction_{k}": float(p) for k, p in enumerate(self.phase_fractions)}
        if len(self.phase_fractions) >= 2:
            out["volume_fraction"] = float(self.phase_fractions[1])
        if self.intensity is None and domain is None:
            return out
        theta = self.theta(domain)
        out["intensity"] = theta
        if self.delay == 0 and self.radius is None:  # every germ has a cell
            out["mean_cell_volume" if self.dimension == 3 else "mean_cell_area"] = 1.0 / theta
        if self.trigger is not None and self.trigger.is_constant and self.p == 2.0:
            out["front_speed"] = front_speed(theta, self.trigger.upper(), self.dimension)
        return out


__all__ = ["METRICS", "GeodesicVoronoi", "flower_probability", "power_zones", "zones"]
