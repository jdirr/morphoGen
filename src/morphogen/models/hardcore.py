"""Hard-core (non-overlapping) spheres: random sequential addition, dense packings grown
by the Lubachevsky–Stillinger algorithm or pushed apart by the force-biased algorithm of
Mościński and Bargieł, the Matérn hard-core processes, and penetrable spheres with
impenetrable cores (the cherry-pit model of Torquato).

**Matérn's hard-core processes** (Matérn 1960; Jeulin 2021, §5.4, definitions i and ii)
thin Poisson points of intensity ``θ`` so that none is closer than ``d`` (here ``2R`` plus
the gap) to another: the first deletes every point that has a neighbour within ``d``, the
second gives each point a uniform mark and keeps those whose neighbours within ``d`` all
have larger marks (the intact grains of a dead leaves model). With ``V = (4/3) π d³`` and
``U(r) = 2V - L(r)`` the volume of two balls of radius ``d`` whose centres are ``r`` apart
(``L`` their lens), the intensities and pair correlation functions are (Stoyan & Stoyan
1985):

* Matérn I: ``λ = θ exp(-θV)``, ``g(r) = exp(θ L(r))`` beyond ``d``: at most ``1/(e V)``
  points per unit volume, spheres filling ``1/(8e) = 0.046`` of space;
* Matérn II: ``λ = (1 - exp(-θV)) / V``, ``ρ₂(r) = 2 [U(r) (1 - e^(-θV)) - V (1 - e^(-θ
  U(r)))] / (V U(r) (U(r) - V))`` beyond ``d``: at most ``1/V``, a fraction of ``1/8``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen import theory
from morphogen._utils import check_fraction, check_positive, exactly_one
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.kernels.force_biased_spheres import (
    CONTACT,
    STEPS,
    contact_counts,
    force_biased_run,
    least_ratio,
)
from morphogen.kernels.packing import grow_packing
from morphogen.kernels.rsa import random_sequential_addition
from morphogen.models.affine import ANISOTROPY, Anisotropy, anisotropic
from morphogen.models.base import Model, param, register
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from morphogen.seeding import SeedLike, make_rng

#: Methods of the hard-core spheres.
METHODS = ("rsa", "lubachevsky_stillinger", "force_biased")
#: Matérn's thinnings of Poisson points (hard-core spheres only)
MATERN = ("matern_i", "matern_ii")


def matern_fraction(theta: float, hard_core: float, radius: float, kind: str) -> float:
    """The volume fraction of balls of ``radius`` on Matérn's points thinned from Poisson
    points of intensity ``theta`` at the distance ``hard_core``."""
    v = 4.0 / 3.0 * math.pi * hard_core**3
    lam = theta * math.exp(-theta * v) if kind == "matern_i" else -math.expm1(-theta * v) / v
    return lam * 4.0 / 3.0 * math.pi * radius**3


def matern_thinning(points, marks, hard_core: float, kind: str, boxsize=None) -> np.ndarray:
    """The points kept by Matérn's thinning I (no neighbour within ``hard_core``) or II
    (no neighbour within it of a smaller mark); ``boxsize``: a periodic box."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points, boxsize=boxsize)
    keep = np.ones(len(points), dtype=bool)
    pairs = tree.query_pairs(hard_core, output_type="ndarray")
    if kind == "matern_i":
        keep[pairs.ravel()] = False
    else:
        later = np.where(marks[pairs[:, 0]] < marks[pairs[:, 1]], pairs[:, 1], pairs[:, 0])
        keep[later] = False
    return keep


def largest_first(radii, box, gap: float, rng, max_attempts: int) -> np.ndarray:
    """Positions (in ``[0, box)``, in the order of ``radii``) of non-overlapping spheres
    placed by random sequential addition, the largest first: drawn late among
    polydisperse spheres, a large one may find no room left (radii uniform between 0.8
    and 1.2 and 0.05 apart jam from a fraction of 0.31 in the order of their draw; the
    largest first, they still fill 0.41)."""
    radii = np.asarray(radii, dtype=float)
    order = np.argsort(-radii, kind="stable")
    pos = np.empty((len(radii), 3))
    pos[order] = random_sequential_addition(radii[order], box, gap, rng, max_attempts)
    return pos


def grown_packing(radii, box, rng, *, growth_rate: float = 0.01, max_events=None):
    """Positions (in ``[0, box)``) of non-overlapping spheres of the given radii in a
    periodic box, grown by the Lubachevsky–Stillinger algorithm
    (:mod:`morphogen.kernels.packing`): from the positions of a random sequential
    addition of the spheres shrunk to a packing fraction of at most 0.25, the largest
    first (drawn late, a large sphere may find no room left), with Gaussian velocities of
    the mean radius per unit time, the radii growing at ``growth_rate`` times themselves
    per unit time. Raises ``RuntimeError`` when the packing jams before the spheres
    reach their radii (after ``max_events``, 20000 per sphere by default)."""
    rho = np.ascontiguousarray(radii, dtype=float)
    box = np.asarray(box, dtype=float)
    n = len(rho)
    if n == 0:
        return np.zeros((0, 3))
    if np.any(box < 6.0 * rho.max() * (1.0 + 1e-9)):
        raise ValueError("lubachevsky_stillinger: the box spans three diameters at least")
    target = 4.0 / 3.0 * math.pi * float(np.sum(rho**3)) / float(np.prod(box))
    start = min(0.25, 0.5 * target)
    s0 = (start / target) ** (1.0 / 3.0)
    pos = largest_first(rho * s0, box, 0.0, rng, 10_000 * n)
    vel = rng.normal(0.0, float(rho.mean()), (n, 3))
    vel -= vel.mean(axis=0)
    growth = float(growth_rate)
    t_end = (1.0 - s0) / growth
    events = 20_000 * n if max_events is None else int(max_events)
    t, _, _ = grow_packing(pos, vel, rho, box, s0, growth, t_end, events)
    if t < t_end:
        reached = target * (s0 + growth * t) ** 3
        raise RuntimeError(
            f"lubachevsky_stillinger: the packing jammed at a fraction of {reached:.4f} "
            f"before {target:.4f} ({events} events); lower the volume fraction (equal "
            "spheres jam near 0.64) or the growth rate, or raise max_attempts"
        )
    return pos


#: The force-biased algorithm of the dense packings (Bezrukov, Bargieł & Stoyan 2002): the
#: nominal fraction of the outer spheres at the start, the scale ``ρ`` of the forces and
#: the contraction rate ``τ`` (equal spheres jam at 0.633 after some 900 steps; their
#: Fig. 3: 0.636, with ``ρ τ = 1920``)
FORCE_BIASED_NOMINAL = 1.0
FORCE_BIASED_SCALING = 0.6
FORCE_BIASED_CONTRACTION = 3200.0


@dataclass(frozen=True)
class ForceBiasedPacking:
    """A packing of the force-biased algorithm (:func:`force_biased_packing`): the
    ``positions`` of the centres (in ``[0, box)``) and the ``radii`` of the packed
    spheres, the given radii times ``factor`` (the largest factor that leaves no overlap),
    their ``fraction`` of the box, the ``nominal`` fraction of the outer spheres at the
    start, the number of ``steps``, and whether the spheres ``reached`` the target."""

    positions: np.ndarray
    radii: np.ndarray
    factor: float
    fraction: float
    nominal: float
    steps: int
    reached: bool


def _cells(lengths: np.ndarray, size: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Linked cells of edge at least ``size`` in a box of sides ``lengths`` (at most 64
    per sphere): their numbers along the axes and their edges."""
    size = float(size)
    cell_n = np.maximum(1, np.floor(lengths / size)).astype(np.int64)
    while int(np.prod(cell_n)) > 64 * max(n, 1):
        size *= 1.25
        cell_n = np.maximum(1, np.floor(lengths / size)).astype(np.int64)
    return cell_n, lengths / cell_n


def force_biased_packing(
    radii,
    box,
    rng,
    *,
    nominal: float | None = None,
    scaling: float = FORCE_BIASED_SCALING,
    contraction: float = FORCE_BIASED_CONTRACTION,
    target: float | None = None,
    max_steps: int | None = None,
    positions=None,
) -> ForceBiasedPacking:
    """A packing of spheres in proportion to ``radii`` in the periodic box ``box`` by the
    force-biased algorithm (Mościński & Bargieł; Bezrukov, Bargieł & Stoyan 2002;
    :mod:`morphogen.kernels.force_biased_spheres`): from uniform positions (or
    ``positions``), where the outer spheres fill the fraction ``nominal`` (default: the
    fraction of ``radii``), the spheres whose outer spheres overlap are pushed apart by
    forces of scale ``scaling`` (``ρ``) while the outer spheres shrink at the rate
    ``contraction`` (``τ``), until they no longer overlap. The packed radii keep the
    proportions of ``radii`` at the largest scale that leaves no overlap. With a
    ``target`` fraction (at most ``nominal``) the run stops as soon as the spheres fill it
    (``reached``), otherwise where they jam: denser the slower the contraction, about
    0.63 for equal spheres from ``nominal = 1`` with ``ρ τ = 1920``, 0.65 with
    ``ρ τ = 61200``. ``max_steps`` (default ``40 τ + 10^4``) bounds the steps
    (``RuntimeError`` beyond)."""
    r = np.ascontiguousarray(radii, dtype=float).ravel()
    box = np.asarray(box, dtype=float).reshape(3)
    if np.any(box <= 0.0):
        raise ValueError("force_biased: the sides of the box must be positive")
    check_positive(scaling, "scaling")
    check_positive(contraction, "contraction")
    n = len(r)
    if n == 0:
        return ForceBiasedPacking(np.zeros((0, 3)), r, 1.0, 0.0, nominal or 0.0, 0, True)
    if np.any(r <= 0.0):
        raise ValueError("force_biased: the radii must be positive")
    given = 4.0 / 3.0 * math.pi * float(np.sum(r**3)) / float(np.prod(box))
    nominal = given if nominal is None else float(nominal)
    if not 0.0 < nominal <= 2.0:
        raise ValueError(f"force_biased: a nominal fraction in (0, 2], got {nominal}")
    if target is not None and not 0.0 < target <= nominal:
        raise ValueError(f"force_biased: a target fraction in (0, nominal], got {target}")
    scale = (nominal / given) ** (1.0 / 3.0)  # outer radii at the start over the given
    outer = 2.0 * r * scale
    unit = float(outer.min())  # lengths in units of the smallest outer diameter
    delta = np.ascontiguousarray(outer / unit)
    lengths = box / unit
    if np.any(lengths <= 2.0 * float(delta.max())):
        raise ValueError(
            "force_biased: the box spans two of the largest outer diameters at least "
            "(fewer, smaller spheres or a larger box)"
        )
    cell_n, cell_h = _cells(lengths, float(np.median(delta)), n)
    if positions is None:
        pos = rng.random((n, 3)) * lengths
    else:
        pos = np.mod(np.asarray(positions, dtype=float).reshape(n, 3) / unit, lengths)
    pos = np.ascontiguousarray(pos)
    stop = 0.0 if target is None else (float(target) / nominal) ** (1.0 / 3.0)
    limit = int(40.0 * contraction + 10_000) if max_steps is None else int(max_steps)
    steps, outer_factor, inner, status = force_biased_run(
        pos, delta, lengths, cell_n, cell_h, float(scaling), float(contraction), nominal,
        stop, limit,
    )  # fmt: skip
    if status == STEPS:
        raise RuntimeError(
            f"force_biased: no packing after {steps} steps (the spheres fill "
            f"{nominal * inner**3:.4f}); raise max_steps or lower the contraction"
        )
    if status == CONTACT:  # the inner factor: the least ratio over the near pairs
        reach, inner = 1.25 * outer_factor, math.inf
        while not math.isfinite(inner):
            inner = least_ratio(pos, delta, lengths, cell_n, cell_h, reach)
            reach *= 2.0
    factor = scale * inner
    reached = target is None or inner >= stop
    return ForceBiasedPacking(
        positions=pos * unit,
        radii=r * factor,
        factor=float(factor),
        fraction=float(nominal * inner**3),
        nominal=nominal,
        steps=int(steps),
        reached=bool(reached),
    )


def contact_numbers(positions, radii, box, tolerance: float) -> np.ndarray:
    """The coordination numbers of the spheres of a periodic packing: the number of
    neighbours of each sphere whose surface lies within ``tolerance`` of its own (gaps
    below it, overlaps included; Bezrukov, Bargieł & Stoyan 2002 count the gaps below 1 %
    of the mean diameter as contacts)."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    r = np.ascontiguousarray(radii, dtype=float).ravel()
    box = np.asarray(box, dtype=float).reshape(3)
    tol = check_positive(tolerance, "tolerance", allow_zero=True)
    if len(r) == 0:
        return np.zeros(0, dtype=np.int64)
    if np.any(box <= 2.0 * (2.0 * float(r.max()) + tol)):
        raise ValueError("contact_numbers: the box spans two of the largest diameters at least")
    cell_n, cell_h = _cells(box, max(float(np.median(2.0 * r)), tol), len(r))
    return contact_counts(np.ascontiguousarray(np.mod(pos, box)), r, box, cell_n, cell_h, tol)


def pushed_packing(radii, box, rng, contraction: float, max_steps=None) -> np.ndarray:
    """Positions (in ``[0, box)``) of non-overlapping spheres of the given radii in a
    periodic box, by the force-biased algorithm (:func:`force_biased_packing`) from a
    nominal fraction of 1, stopped when the spheres reach their radii. Raises
    ``RuntimeError`` when they jam before."""
    radii = np.ascontiguousarray(radii, dtype=float)
    box = np.asarray(box, dtype=float)
    if len(radii) == 0:
        return np.zeros((0, 3))
    if np.any(box <= 4.0 * radii.max() * (1.0 + 1e-9)):
        raise ValueError("force_biased: the box spans two diameters at least")
    target = 4.0 / 3.0 * math.pi * float(np.sum(radii**3)) / float(np.prod(box))
    if target >= FORCE_BIASED_NOMINAL:
        raise ValueError(f"force_biased: the spheres fill {target:.4f} of the box")
    # outer spheres of a nominal fraction of 1 fit the box when the inner ones span four
    # of their diameters (their scale (1 / fraction)^(1/3) times larger at the start)
    scale = (FORCE_BIASED_NOMINAL / target) ** (1.0 / 3.0)
    nominal = FORCE_BIASED_NOMINAL
    if np.any(box <= 4.0 * radii.max() * scale):
        nominal = target * (0.25 * float(box.min()) / float(radii.max())) ** 3 * (1.0 - 1e-9)
    packed = force_biased_packing(radii, box, rng, nominal=nominal, contraction=contraction,
                                  target=target, max_steps=max_steps)  # fmt: skip
    if not packed.reached:
        raise RuntimeError(
            f"force_biased: the packing jammed at a fraction of {packed.fraction:.4f} before "
            f"{target:.4f} ({packed.steps} steps); lower the volume fraction (equal spheres "
            "jam near 0.63) or raise the contraction"
        )
    return packed.positions


@register
@anisotropic
@dataclass(frozen=True)
class HardcoreSpheres(Model):
    """Non-overlapping spheres, by random sequential addition (RSA), grown into dense
    packings by the Lubachevsky–Stillinger algorithm, or pushed apart by the force-biased
    algorithm of Mościński and Bargieł.

    RSA adds the spheres one at a time at uniformly random positions, the largest first,
    a trial being rejected when the sphere would come closer than ``min_gap`` to an
    existing one: the process jams near a volume fraction of 0.38 for equal spheres. The
    Lubachevsky–Stillinger algorithm grows the spheres of a hard-sphere fluid (an
    event-driven molecular dynamics) until they reach their radii (plus half the gap):
    fast growths jam equal spheres near 0.64 (the maximally random jammed state), slow
    ones let them order. The force-biased algorithm (Bezrukov, Bargieł & Stoyan 2002;
    :func:`force_biased_packing`) starts from uniform positions where outer spheres fill
    the whole box (a nominal fraction of 1), pushes apart those that overlap while the
    outer spheres shrink at the rate ``contraction``, and stops when the inner spheres,
    which never overlap, reach the radii: equal spheres jam near 0.63 for the default
    rate, denser for slower contractions (0.65 for a rate 32 times slower).

    Generation always takes place in a periodic box; for non-periodic domains the box
    is enlarged by two grain diameters and cropped, which avoids wall effects.

    ``matern_i`` and ``matern_ii`` thin Poisson points of the intensity that gives the
    volume fraction (equal spheres; see the module): sparse, at most 0.046 and 0.125.
    """

    name = "hardcore_spheres"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "spheres"}
    count_label = "spheres"

    radius: Distribution = param(
        Constant(1.0),
        doc="Sphere radius (number or distribution)",
        kind="distribution",
        unit="length",
    )
    volume_fraction: float | None = param(None, doc="Target volume fraction", kind="fraction")
    number: int | None = param(None, doc="Number of spheres in the generation box", kind="int")
    min_gap: float = param(0.0, doc="Minimal distance between sphere surfaces", unit="length")
    max_attempts: int | None = param(
        None,
        doc="Maximal number of trials (RSA, default 10000 per sphere), of events "
        "(Lubachevsky-Stillinger, default 20000 per sphere) or of steps (force-biased, "
        "default 40 times the contraction plus 10000)",
        kind="int",
    )
    method: str = param(
        "rsa",
        doc="rsa (random sequential addition, up to about 0.38), lubachevsky_stillinger "
        "(growing spheres: dense packings, up to about 0.64 for equal spheres), "
        "force_biased (spheres pushed apart: dense packings, up to about 0.63 to 0.65), or "
        "matern_i or matern_ii (Poisson points thinned: up to 0.046 or 0.125)",
        kind="str",
    )
    growth_rate: float = param(
        0.01,
        doc="Lubachevsky-Stillinger: growth of the radii per unit time over the thermal "
        "speed (fast: jammed, random packings; slow: ordered ones)",
    )
    contraction: float = param(
        FORCE_BIASED_CONTRACTION,
        doc="Force-biased: contraction rate tau of the outer spheres (larger: slower, "
        "denser packings)",
    )
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        exactly_one("volume_fraction", self.volume_fraction, "number", self.number)
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        elif self.number < 0:
            raise ValueError("number: must be non-negative")
        check_positive(self.min_gap, "min_gap", allow_zero=True)
        if self.max_attempts is not None and self.max_attempts < 1:
            raise ValueError("max_attempts: must be positive")
        if self.method not in METHODS + MATERN:
            raise ValueError(f"method: {' or '.join(METHODS + MATERN)}, got {self.method!r}")
        check_positive(self.growth_rate, "growth_rate")
        check_positive(self.contraction, "contraction")
        if self.method in MATERN:
            if not getattr(self.radius, "is_constant", False):
                raise ValueError(f"method {self.method}: spheres of one radius")
            if self.volume_fraction is None:
                raise ValueError(f"method {self.method}: give the volume fraction")
            if self.volume_fraction >= self.matern_limit():
                raise ValueError(f"volume_fraction: below {self.matern_limit():.4f} for "
                                 f"{self.method}")  # fmt: skip

    @property
    def hard_core(self) -> float:
        """The distance of the centres below which the spheres would overlap."""
        return 2.0 * float(self.radius.upper()) + self.min_gap

    def matern_limit(self) -> float:
        """The largest volume fraction of Matérn's spheres (over the parent intensities)."""
        ratio = (float(self.radius.upper()) / self.hard_core) ** 3
        return ratio / math.e if self.method == "matern_i" else ratio

    def matern_theta(self) -> float:
        """The intensity of the Poisson points thinned to the volume fraction (Matérn I: on
        the side of the low intensities, below ``1/V``)."""
        from scipy import optimize

        v = 4.0 / 3.0 * math.pi * self.hard_core**3
        r = float(self.radius.upper())

        def gap(t):
            return matern_fraction(t, self.hard_core, r, self.method) - self.volume_fraction

        hi = 1.0 / v
        while self.method == "matern_ii" and gap(hi) < 0.0:
            hi *= 2.0
        return float(optimize.brentq(gap, 0.0, hi, xtol=1e-14 * hi, rtol=1e-12))

    def pair_correlation(self, r) -> np.ndarray:
        """``g(r)`` of the centres of Matérn's spheres (0 within the hard core)."""
        if self.method not in MATERN:
            raise ValueError("pair_correlation: Matérn's methods")
        from morphogen.models.multi_boolean import lens_volume

        r = np.asarray(r, dtype=float)
        d = self.hard_core
        v = 4.0 / 3.0 * math.pi * d**3
        theta = self.matern_theta()
        lens = lens_volume(d, d, r)
        if self.method == "matern_i":
            g = np.exp(theta * lens)
        else:
            u = 2.0 * v - lens
            lam = -math.expm1(-theta * v) / v
            with np.errstate(divide="ignore", invalid="ignore"):
                rho2 = 2.0 * (u * -math.expm1(-theta * v) + v * np.expm1(-theta * u)) / (
                    v * u * (u - v))  # fmt: skip
            g = np.where(u > v, rho2 / lam**2, 1.0)
        return np.where(r >= d, g, 0.0)

    def _draw_radii(self, rng, box_volume: float) -> np.ndarray:
        if self.number is not None:
            return self.radius.sample(rng, self.number)
        target = self.volume_fraction * box_volume
        mean_v = 4.0 / 3.0 * math.pi * self.radius.moment(3)
        radii = np.empty(0)
        while True:
            more = self.radius.sample(rng, int(1.1 * target / mean_v) + 16)
            radii = np.concatenate([radii, more])
            cum = np.cumsum(4.0 / 3.0 * math.pi * radii**3)
            if cum[-1] >= target:
                break
        # number of spheres whose total volume is closest to the target
        k = int(np.searchsorted(cum, target))
        n = k + 1 if k == 0 or cum[k] - target <= target - cum[k - 1] else k
        return radii[:n]

    def _matern(self, domain: Domain, rng, seed_info) -> PrimitiveUnion:
        r, d = float(self.radius.upper()), self.hard_core
        box = domain if domain.periodic else domain.dilated(r + d)
        if domain.periodic and d >= min(domain.size) / 2.0:
            raise ValueError("hardcore_spheres: spheres are too large for the periodic box")
        n = int(rng.poisson(self.matern_theta() * box.volume))
        points = rng.random((n, 3)) * box.lengths
        keep = matern_thinning(points, rng.random(n), d, self.method,
                               boxsize=box.lengths if domain.periodic else None)  # fmt: skip
        centres = box.lower + points[keep]
        spheres = Spheres(centres, np.full(len(centres), r))
        if not domain.periodic:
            spheres = spheres.subset(domain.distance_to_box(centres) <= r)
        return PrimitiveUnion(domain, spheres=spheres, model=self, seed=seed_info)

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        rng, seed_info = make_rng(seed)
        if self.method in MATERN:
            return self._matern(domain, rng, seed_info)
        rmax = self.radius.upper()
        if domain.periodic:
            if 2.0 * rmax + self.min_gap >= min(domain.size) / 2.0:
                raise ValueError("hardcore_spheres: spheres are too large for the periodic box")
            box = domain
        else:
            box = domain.dilated(2.0 * rmax + self.min_gap)
        radii = self._draw_radii(rng, box.volume)
        if self.method == "lubachevsky_stillinger":
            local = grown_packing(
                radii + 0.5 * self.min_gap,
                box.lengths,
                rng,
                growth_rate=self.growth_rate,
                max_events=self.max_attempts,
            )
        elif self.method == "force_biased":
            local = pushed_packing(
                radii + 0.5 * self.min_gap, box.lengths, rng, self.contraction, self.max_attempts
            )
        else:
            max_attempts = self.max_attempts or 10_000 * max(len(radii), 1)
            local = largest_first(radii, box.lengths, self.min_gap, rng, max_attempts)
        spheres = Spheres(box.lower + local, radii)
        if not domain.periodic:
            spheres = spheres.subset(domain.distance_to_box(spheres.centers) <= spheres.radii)
        return PrimitiveUnion(domain, spheres=spheres, model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float | None:
        """Number of sphere centres in the domain (given a volume fraction)."""
        if self.volume_fraction is None:
            return None
        return self.volume_fraction * domain.volume / (4.0 / 3.0 * math.pi * self.radius.moment(3))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        if self.method in MATERN:
            r = float(self.radius.upper())
            return {"parent_intensity": self.matern_theta(),
                    "intensity": self.volume_fraction / (4.0 / 3.0 * math.pi * r**3),
                    "volume_fraction": self.volume_fraction,
                    "specific_surface": 3.0 * self.volume_fraction / r,
                    "largest_fraction": self.matern_limit()}  # fmt: skip
        jammed = theory.RSA_JAMMING_FRACTION if self.method == "rsa" else theory.MRJ_FRACTION
        out = {"jamming_fraction_equal_spheres": jammed}
        if self.volume_fraction is not None:
            out["volume_fraction"] = self.volume_fraction
            out["specific_surface"] = (
                self.volume_fraction * 3.0 * self.radius.moment(2) / self.radius.moment(3)
            )
        return out


@register
@anisotropic
@dataclass(frozen=True)
class PenetrableSpheres(Model):
    """Penetrable spheres with impenetrable cores: the cherry-pit model of Torquato (1984),
    or penetrable-concentric-shell model.

    Each sphere of radius ``R`` has a core of radius ``λR`` that no other core overlaps:
    the cores are placed by random sequential addition, the largest first (or grown into
    dense packings by the Lubachevsky–Stillinger algorithm), and the shells
    interpenetrate. ``λ = 0`` gives fully penetrable spheres (independent uniform
    centres), ``λ = 1`` hard spheres; phase 1 is the union of the spheres, whose fraction
    lies between ``1 - e^{-η}`` and ``η`` for the reduced density ``η`` (the number of
    spheres per unit volume times their mean volume).
    """

    name = "penetrable_spheres"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "spheres"}
    count_label = "spheres"

    radius: Distribution = param(
        Constant(1.0),
        doc="Sphere radius (number or distribution)",
        kind="distribution",
        unit="length",
    )
    impenetrability: float = param(
        0.5,
        doc="Radius of the impenetrable core over that of the sphere (lambda: 0 fully "
        "penetrable, 1 hard spheres)",
        kind="fraction",
    )
    reduced_density: float | None = param(
        None, doc="Number of spheres per unit volume times their mean volume (eta)"
    )
    number: int | None = param(None, doc="Number of spheres in the generation box", kind="int")
    method: str = param(
        "rsa",
        doc="Placement of the cores: rsa, lubachevsky_stillinger or force_biased",
        kind="str",
    )
    growth_rate: float = param(0.01, doc="Lubachevsky-Stillinger: growth rate of the cores")
    max_attempts: int | None = param(
        None,
        doc="Maximal number of trials (RSA), of events (Lubachevsky-Stillinger) or of steps "
        "(force-biased)",
        kind="int",
    )
    contraction: float = param(
        FORCE_BIASED_CONTRACTION, doc="Force-biased: contraction rate tau of the outer cores"
    )
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        exactly_one("reduced_density", self.reduced_density, "number", self.number)
        if self.reduced_density is not None:
            check_positive(self.reduced_density, "reduced_density")
        elif self.number < 0:
            raise ValueError("number: must be non-negative")
        check_fraction(self.impenetrability, "impenetrability", open_interval=False)
        if self.method not in METHODS:
            raise ValueError(f"method: {' or '.join(METHODS)}, got {self.method!r}")
        check_positive(self.growth_rate, "growth_rate")
        check_positive(self.contraction, "contraction")
        if self.max_attempts is not None and self.max_attempts < 1:
            raise ValueError("max_attempts: must be positive")

    def _mean_volume(self) -> float:
        return 4.0 / 3.0 * math.pi * self.radius.moment(3)

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        rng, seed_info = make_rng(seed)
        rmax = self.radius.upper()
        if domain.periodic:
            if 2.0 * rmax >= min(domain.size) / 2.0:
                raise ValueError("penetrable_spheres: spheres are too large for the periodic box")
            box = domain
        else:
            box = domain.dilated(2.0 * rmax)
        if self.number is not None:
            n = int(self.number)
        else:
            n = round(self.reduced_density * box.volume / self._mean_volume())
        radii = self.radius.sample(rng, n)
        cores = self.impenetrability * radii
        if n == 0 or self.impenetrability == 0.0:
            local = rng.random((n, 3)) * box.lengths
        elif self.method == "force_biased":
            local = pushed_packing(cores, box.lengths, rng, self.contraction, self.max_attempts)
        elif self.method == "lubachevsky_stillinger":
            local = grown_packing(cores, box.lengths, rng, growth_rate=self.growth_rate,
                                  max_events=self.max_attempts)  # fmt: skip
        else:
            local = largest_first(cores, box.lengths, 0.0, rng, self.max_attempts or 10_000 * n)
        spheres = Spheres(box.lower + local, radii)
        if not domain.periodic:
            spheres = spheres.subset(domain.distance_to_box(spheres.centers) <= spheres.radii)
        return PrimitiveUnion(domain, spheres=spheres, model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float | None:
        if self.reduced_density is None:
            return None
        return self.reduced_density * domain.volume / self._mean_volume()

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The reduced density, the fraction of the cores (``λ^3 η``), and the fraction and
        specific surface of the union in the two limits: ``1 - e^{-η}`` and its surface
        ``3 η E[R^2] / E[R^3] e^{-η}`` for fully penetrable spheres (large boxes), ``η`` and
        ``3 η E[R^2] / E[R^3]`` for hard spheres."""
        if self.reduced_density is None:
            return {}
        eta, lam = float(self.reduced_density), float(self.impenetrability)
        out = {
            "reduced_density": eta,
            "core_fraction": eta * lam**3,
            "volume_fraction_lower": 1.0 - math.exp(-eta),
            "volume_fraction_upper": eta,
        }
        surface = 3.0 * eta * self.radius.moment(2) / self.radius.moment(3)
        if lam == 0.0:
            bare = math.exp(-eta)
            out.update(volume_fraction=1.0 - bare, specific_surface=surface * bare)
        elif lam == 1.0:
            out.update(volume_fraction=eta, specific_surface=surface)
        return out


@register
@dataclass(frozen=True)
class SphereChains(Model):
    """Chains of non-overlapping equal spheres along an axis: the structure of the
    composites whose particles a field aligned before their matrix set
    (magnetorheological elastomers cured in a field, electrorheological suspensions).

    The spheres of a chain follow each other along ``axis`` at the least pitch ``2 R +
    gap`` that fits the box (in periodic boxes the chains span them; in others they start
    anywhere and are cropped), each shifted across the chain at random within ``wander``
    times its radius (a chain that is not straight). The axes of the chains are placed in
    the plane across by random sequential addition, the spheres of different chains at
    least ``min_gap`` apart, and each chain is shifted along its axis at random. The
    number of chains is that of the ``volume_fraction``, or ``chains``: one chain in a
    periodic box is a periodic array of chains (one sphere per box along the axis, a
    lattice of spheres: cubic in a cube)."""

    name = "sphere_chains"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "spheres"}
    count_label = "spheres"

    radius: float = param(1.0, doc="Sphere radius", unit="length")
    volume_fraction: float | None = param(None, doc="Target volume fraction", kind="fraction")
    chains: int | None = param(None, doc="Number of chains in the generation box", kind="int")
    axis: int = param(2, doc="Axis of the chains: 0, 1 or 2 (x, y or z)", kind="int")
    gap: float = param(
        0.1, doc="Least distance between the surfaces of neighbours in a chain", unit="length"
    )
    min_gap: float = param(
        0.1, doc="Least distance between the spheres of different chains", unit="length"
    )
    wander: float = param(
        0.0, doc="Largest shift of a sphere across its chain, a fraction of its radius"
    )
    max_attempts: int | None = param(
        None, doc="Maximal number of trials (default 10000 per chain)", kind="int"
    )

    def _validate(self) -> None:
        exactly_one("volume_fraction", self.volume_fraction, "chains", self.chains)
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        elif self.chains < 0:
            raise ValueError("chains: must be non-negative")
        check_positive(self.radius, "radius")
        check_positive(self.gap, "gap", allow_zero=True)
        check_positive(self.min_gap, "min_gap", allow_zero=True)
        check_positive(self.wander, "wander", allow_zero=True)
        if self.axis not in (0, 1, 2):
            raise ValueError(f"axis: 0, 1 or 2, got {self.axis!r}")
        if self.max_attempts is not None and self.max_attempts < 1:
            raise ValueError("max_attempts: must be positive")

    def _layout(self, box: Domain, periodic: bool) -> tuple[int, float]:
        """The number of spheres of a chain in the box along its axis and their pitch."""
        length = float(box.lengths[self.axis])
        least = 2.0 * self.radius + self.gap
        if not periodic:
            return math.ceil(length / least) + 1, least
        count = int(length // least)
        if count < 1:
            raise ValueError("sphere_chains: the box is shorter along the axis than a sphere and "
                             "its gap")  # fmt: skip
        return count, length / count

    def _count(self, box: Domain, pitch: float) -> int:
        """The number of chains of the volume fraction in the box."""
        if self.chains is not None:
            return int(self.chains)
        along = float(box.lengths[self.axis]) / pitch  # (the spheres of a chain, on average)
        sphere = 4.0 / 3.0 * math.pi * self.radius**3
        return round(self.volume_fraction * box.volume / (along * sphere))

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        rng, seed_info = make_rng(seed)
        reach = self.radius * (1.0 + self.wander)
        box = domain if domain.periodic else domain.dilated(2.0 * reach + self.min_gap)
        across = [i for i in range(3) if i != self.axis]
        plane = np.asarray(box.lengths, dtype=float)[across]
        per_chain, pitch = self._layout(box, domain.periodic)
        count = self._count(box, pitch)
        thick = 2.0 * reach + self.min_gap  # (the least distance between two axes)
        if domain.periodic and (thick > min(plane) if count == 1 else thick >= min(plane) / 2.0):
            raise ValueError("sphere_chains: chains too thick for the periodic box")
        attempts = self.max_attempts or 10_000 * max(count, 1)
        # the axes of the chains: discs in the plane across (a flat third dimension); a
        # single one anywhere (a periodic array of chains, its own images a period apart)
        flat = np.array([plane[0], plane[1], 1e-9 * float(plane.min())])
        try:
            axes = (rng.random((1, 3)) * flat if count == 1 else
                    random_sequential_addition(np.full(count, reach), flat, self.min_gap, rng,
                                               attempts))  # fmt: skip
        except RuntimeError:
            disc = reach + 0.5 * self.min_gap  # (RSA jams discs near 0.547 of the plane)
            most = 0.547 * 4.0 * self.radius**3 / (3.0 * disc**2 * pitch)
            raise RuntimeError(
                f"sphere_chains: the chains jammed in the plane across them: about {most:.3f} "
                "of the volume with these gaps and this wander; lower the volume fraction, the "
                "gaps or the wander"
            ) from None
        centers = np.empty((count * per_chain, 3))
        for c in range(count):
            rows = slice(c * per_chain, (c + 1) * per_chain)
            start = rng.uniform(0.0, pitch) - (0.0 if domain.periodic else pitch)
            centers[rows, self.axis] = start + pitch * np.arange(per_chain)
            radius = self.wander * self.radius * np.sqrt(rng.random(per_chain))
            angle = 2.0 * math.pi * rng.random(per_chain)
            centers[rows, across[0]] = axes[c, 0] + radius * np.cos(angle)
            centers[rows, across[1]] = axes[c, 1] + radius * np.sin(angle)
        lengths = np.asarray(box.lengths, dtype=float)
        if domain.periodic:
            centers = np.mod(centers, lengths)
        spheres = Spheres(box.lower + centers, np.full(len(centers), self.radius))
        if not domain.periodic:
            spheres = spheres.subset(domain.distance_to_box(spheres.centers) <= spheres.radii)
        return PrimitiveUnion(domain, spheres=spheres, model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float | None:
        """Number of spheres in the domain (periodic: the chains times their spheres)."""
        if not domain.periodic:
            return None
        per_chain, pitch = self._layout(domain, True)
        return float(self._count(domain, pitch) * per_chain)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {}
        if self.volume_fraction is not None:
            out["volume_fraction"] = self.volume_fraction
            out["specific_surface"] = 3.0 * self.volume_fraction / self.radius
        if domain is not None and domain.periodic:
            per_chain, pitch = self._layout(domain, True)
            out["spheres_per_chain"] = float(per_chain)
            out["pitch"] = pitch
        return out
