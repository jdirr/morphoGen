"""Sequential Cox Boolean models and conditional dead leaves (Jeulin 2021, ch. 12).

Spheres fall one after the other, and the state of the space where the germ of each
falls decides whether it is kept, and of which kind it is: the models condition the
grains on those already there, which aggregates them or keeps them apart.

* :class:`SequentialCoxBoolean` (``sequential_cox_boolean``, §12.2): the union of the
  grains. Grains of the first kind fall where the union already is (or an initial set
  given beforehand), at their own intensity and of their own sizes, and grains of the
  second kind fall outside it: aggregates as the first prevail, a repulsion as the
  second do. Two variants mix a standard Boolean model of the first kind with the
  second kind kept outside the grains of the first kind (§12.2.4) or outside all the
  grains (§12.2.5).
* :class:`ConditionalDeadLeaves` (``conditional_dead_leaves``, §12.4 and §12.5): grains
  of ``n`` colours whose germs fall on the uncovered points or on the points of each
  colour at the intensities of a matrix; each point keeps the first colour that covers
  it (definition i, germination in a melt) or the last (definition ii, the coverage of
  the dead leaves). The grains are the cells of a tessellation (§12.4), their colours the
  phases (§12.5), and the uncovered points a background phase 0. With the same
  intensities everywhere, the colour dead leaves of a finite coverage come back.

The simulations are exact in a periodic box (in a box that is not, the window around it
only reduces the effects of its edges). The theory is the book's first-order
approximation: the fluctuations of the measures ``μ(A'_i ⊕ Ǩ ∩ A_j(t))`` are neglected,
so that a germ falls in the state ``j`` with the probability ``P_j(t)`` of that state
whatever the points around (Jeulin 2021, §12.2.3, §12.4.3, §12.5.3). It is exact when
the intensities do not depend on the state; the book finds it close to its simulations
when the conditioning is moderate, and further from them as aggregates grow.

The intensities are given as coverages: ``c = θ E[V] t``, the mean number of grains
that would fall on a point during the whole time ``t`` if the space stayed in that
state, so that the theory runs over the reduced time ``τ = u / t`` in ``[0, 1]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.integrate import solve_ivp

from morphogen import theory
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels.sequential import sequential_states
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.deadleaves import DeadLeaves
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from morphogen.seeding import SeedLike, make_rng

#: The variants of the sequential Cox Boolean model.
VARIANTS = ("cox", "first", "second")
#: The colour that a point of a conditional dead leaves keeps.
KEEP = ("first", "last")
#: The margin of the window of a domain that is not periodic, in largest radii: the grains
#: depend on those around them, so that a margin only reduces the effects of the edges.
MARGIN = 3.0
#: The elements of the Choquet capacities: balls (``size``: their radius), segments (their
#: length) and pairs of points (their distance).
ELEMENTS = ("ball", "segment", "pair")


def _volume(law: Distribution) -> float:
    return 4.0 / 3.0 * math.pi * law.moment(3)


def _covariogram_ratio(law: Distribution, h) -> np.ndarray:
    """``E[K(h)] / E[V]``: the mean geometric covariogram of spheres of a law of radii over
    their mean volume."""
    h = np.asarray(h, dtype=float)
    nodes, weights = law.quadrature(96)
    k = np.sum(weights * theory.sphere_covariogram(h[..., None], nodes), axis=-1)
    return k / _volume(law)


def dilation_ratio(law: Distribution, element: str, size) -> np.ndarray:
    """``μ(A' ⊕ Ǩ) / μ(A')`` for spheres of a law of radii and a compact set ``K``: a ball
    of radius ``size`` (``E[(R + r)^3] / E[R^3]``), a segment of length ``size`` (``1 +
    3 l E[R^2] / (4 E[R^3])``) or a pair of points at the distance ``size`` (``2 -
    r(h)``, ``r`` the mean covariogram over the mean volume)."""
    size = np.asarray(size, dtype=float)
    m1, m2, m3 = (law.moment(k) for k in (1, 2, 3))
    if element == "ball":
        return (m3 + 3.0 * size * m2 + 3.0 * size**2 * m1 + size**3) / m3
    if element == "segment":
        return 1.0 + 0.75 * size * m2 / m3
    if element == "pair":
        return 2.0 - _covariogram_ratio(law, size)
    raise ValueError(f"element: one of {', '.join(ELEMENTS)}, got {element!r}")


def _candidates(rng, window: Domain, laws, rates):
    """Candidate spheres of each type (1, 2, ...) at the coverage ``rates[type - 1]`` over
    the window, in their order of time: centres, radii and types."""
    centers, radii, types, times = [], [], [], []
    for k, (law, c) in enumerate(zip(laws, rates, strict=True), start=1):
        n = int(rng.poisson(c * window.volume / _volume(law))) if c > 0 else 0
        centers.append(window.lower + rng.random((n, 3)) * window.lengths)
        radii.append(law.sample(rng, n) if n else np.zeros(0))
        types.append(np.full(n, k, dtype=np.int64))
        times.append(rng.random(n))
    order = np.argsort(np.concatenate(times), kind="stable")
    return (np.concatenate(centers)[order], np.concatenate(radii)[order],
            np.concatenate(types)[order])  # fmt: skip


def _window(domain: Domain, rmax: float, name: str) -> Domain:
    if domain.periodic:
        if 2.0 * rmax >= min(domain.size):
            raise ValueError(f"{name}: grains (radius {rmax:g}) must be smaller than half the "
                             f"periodic box (edge {min(domain.size):g})")  # fmt: skip
        return domain
    return domain.dilated(MARGIN * rmax)


def _gauss(n: int = 64):
    """Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _germ_distances(law: Distribution, n: int = 24):
    """The distances from a point to the germs of the grains of a law of radii that cover
    it, with their weights: the radius weighted by the volume, the germ uniform in the ball
    (density ``3 d^2 P(R >= d) / E[R^3]``)."""
    rho, wr = law.quadrature(32)
    s, ws = _gauss(n)
    weight = (wr * rho**3)[:, None] * (3.0 * s**2 * ws)[None, :]
    return (rho[:, None] * s[None, :]).ravel(), (weight / weight.sum()).ravel()


@register
@dataclass(frozen=True)
class SequentialCoxBoolean(Model):
    """Sequential Cox Boolean model (Jeulin 2021, §12.2): spheres of two kinds implanted
    one after the other, the first kind where the union of the grains (or an initial set)
    already is, the second outside it: aggregates as the first kind prevails, repulsion as
    the second does. Variants: a standard Boolean model of the first kind, the second kind
    outside its grains (``first``, §12.2.4) or outside all the grains (``second``,
    §12.2.5)."""

    name = "sequential_cox_boolean"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "grains"}
    count_label = "grains"

    radius_2: Distribution = param(
        doc="Radius of the grains of the second kind (A'2: their germs outside the union)",
        kind="distribution",
        unit="length",
    )
    coverage_2: float = param(
        doc="Coverage of the second kind, θ2 E[V2] t: the mean number of its grains that "
        "would fall on a point if the space stayed uncovered"
    )
    coverage_1: float = param(
        0.0,
        doc="Coverage of the first kind, θ1 E[V1] t (its germs in the union or the initial "
        "set; everywhere in the variants)",
    )
    radius_1: Distribution | None = param(
        None,
        doc="Radius of the grains of the first kind (A'1; default: that of the second)",
        kind="distribution",
        unit="length",
    )
    variant: str = param(
        "cox",
        doc="cox: the first kind in the union, the second outside it; first: a Boolean "
        "model of the first kind, the second kind outside its grains; second: the same, the "
        "second kind outside all the grains",
        kind="str",
    )
    initial: Model | None = param(
        None,
        doc="Initial set A0 (phase 1 of a model, variant cox): the first kind falls in it "
        "too; it is not part of the result",
        kind="model",
    )

    def _validate(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"variant: one of {', '.join(VARIANTS)}, got {self.variant!r}")
        for name in ("coverage_1", "coverage_2"):
            if getattr(self, name) < 0 or not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name}: a non-negative coverage")
        if self.initial is not None and self.variant != "cox":
            raise ValueError("initial: a set of the variant cox only")
        if self.variant == "cox" and self.coverage_2 == 0 and self.initial is None:
            raise ValueError("variant cox without the second kind: give an initial set")
        if self.coverage_1 == 0 and self.coverage_2 == 0:
            raise ValueError("coverage_1, coverage_2: one of them positive")

    def laws(self) -> tuple[Distribution, Distribution]:
        """The laws of the radii of the first and the second kind."""
        return (self.radius_1 if self.radius_1 is not None else self.radius_2, self.radius_2)

    def _rates(self) -> np.ndarray:
        """The probabilities of keeping a candidate of each kind (columns 1, 2) by the state
        of its germ: the set of the kinds covering it (bits 0, 1) and the initial set (bit
        2)."""
        rates = np.zeros((8, 3))
        for state in range(8):
            if self.variant == "cox":
                rates[state, 1] = 1.0 if state else 0.0
                rates[state, 2] = 0.0 if state else 1.0
            else:
                rates[state, 1] = 1.0
                blocked = state & 1 if self.variant == "first" else state
                rates[state, 2] = 0.0 if blocked else 1.0
        return rates

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        laws = self.laws()
        rmax = max(law.upper() for law in laws)
        window = _window(domain, rmax, self.name)
        centers, radii, types = _candidates(rng, window, laws, (self.coverage_1, self.coverage_2))
        initial = np.zeros(len(radii), dtype=bool)
        if self.initial is not None and len(radii):
            aux = self.initial.generate(window, seed=int(rng.integers(2**62)))
            initial = np.asarray(aux.contains(centers), dtype=bool)
        kept, _ = sequential_states(centers, radii, types, rng.random(len(radii)), self._rates(),
                                    np.array([0.0, 1.0, 1.0]), 2, initial,
                                    np.asarray(window.lower, dtype=float),
                                    np.asarray(window.lengths, dtype=float), domain.periodic,
                                    2)  # fmt: skip
        spheres = Spheres(centers[kept], radii[kept])
        if not domain.periodic:
            spheres = spheres.subset(domain.distance_to_box(spheres.centers) <= spheres.radii)
        return PrimitiveUnion(domain, spheres=spheres, model=self, seed=seed_info)

    # -- theory (first-order approximation, §12.2.3) ------------------------------------

    def _initial_uncovered(self) -> float:
        """``q0``: the fraction of space outside the initial set (1 without one)."""
        if self.initial is None:
            return 1.0
        p0 = self.initial.theory().get("volume_fraction")
        if p0 is None:
            raise NotImplementedError("the initial set has no volume fraction in closed form")
        return 1.0 - float(p0)

    def uncovered(self, tau=1.0) -> np.ndarray:
        """``q(τ)``: the probability that a point is outside the grains at the reduced time
        ``τ`` (first-order approximation). Variant cox, with ``q0`` outside the initial set,
        the solution of ``q' = -q (c1 (1 - q0 q) + c2 q0 q)``: ``q = c1 e^{-c1 τ} / ((c1 -
        c2) q0 e^{-c1 τ} + c1 - (c1 - c2) q0)``, (12.10) and (12.11), p. 425 and 428 (``1 /
        (1 + c2 τ)`` without the first kind, (12.8), p. 422). Variant first: ``e^{-c1 τ}
        exp(-c2 (1 - e^{-c1 τ}) / c1)``, p. 433; second: ``e^{-c1 τ} / (1 + (c2 / c1) (1 -
        e^{-c1 τ}))``, p. 435."""
        tau = np.asarray(tau, dtype=float)
        c1, c2 = self.coverage_1 * tau, self.coverage_2 * tau
        if self.variant == "cox":
            q0 = self._initial_uncovered()
            if self.coverage_1 < 1e-12:
                return 1.0 / (1.0 + c2 * q0)
            e = np.exp(-c1)
            a = (self.coverage_1 - self.coverage_2) * q0
            return self.coverage_1 * e / (a * e + self.coverage_1 - a)
        e = np.exp(-c1)
        small = self.coverage_1 < 1e-12
        if self.variant == "first":
            spread = tau if small else -np.expm1(-c1) / self.coverage_1
            return e * np.exp(-self.coverage_2 * spread)
        spread = tau if small else -np.expm1(-c1) / self.coverage_1
        return e / (1.0 + self.coverage_2 * spread)

    def exposures(self, order: str = "pair") -> tuple[float, float]:
        """``(J1, J2)``: the integrals over ``τ in [0, 1]`` of the probabilities that a grain
        of each kind covering an uncovered point is kept, so that ``q = exp(-c1 J1 - c2 J2)``
        and ``Q(K) = exp(-c1 k1(K) J1 - c2 k2(K) J2)`` (12.4), p. 421.

        ``order="first"``: the book's first-order approximation, the germ of a grain in the
        state of a point taken at random (probabilities ``1 - q0 q`` and ``q0 q``, variant
        cox; ``e^{-c1 τ}``, first; ``q``, second), which gives the closed forms of
        :meth:`uncovered`. ``order="pair"``: the germ at the distance ``d`` of the
        uncovered point, the pair of them outside the grains with the probability ``Q(d) =
        q^2 exp(c1 J1 r1(d) + c2 J2 r2(d))`` that the first order gives a pair of points
        (the shape of a Boolean model, which the book checks on its simulations), so that
        the germ of a grain covering an uncovered point is more likely uncovered: within a
        few per cent of the simulations where the first order is 10 to 70 % off."""
        if order not in ("first", "pair"):
            raise ValueError(f"order: first or pair, got {order!r}")
        c1, c2 = self.coverage_1, self.coverage_2
        law1, law2 = self.laws()
        q0 = self._initial_uncovered() if self.variant == "cox" else 1.0
        d1, w1 = _germ_distances(law1)
        d2, w2 = _germ_distances(law2)
        pair = order == "pair"
        r11, r21 = (_covariogram_ratio(law1, d1), _covariogram_ratio(law2, d1)) if pair else (0, 0)
        r12, r22 = (_covariogram_ratio(law1, d2), _covariogram_ratio(law2, d2)) if pair else (0, 0)

        def rhs(tau, j):
            q = math.exp(-c1 * j[0] - c2 * j[1])
            if self.variant == "first":  # outside the Boolean model of the first kind
                return [1.0, float(np.sum(w2 * np.exp(-c1 * tau * (1.0 - r12))))]
            # the germ outside the grains, knowing the point is
            out1 = q * np.exp(c1 * j[0] * r11 + c2 * j[1] * r21)
            out2 = q * np.exp(c1 * j[0] * r12 + c2 * j[1] * r22)
            if self.variant == "second":
                return [1.0, float(np.sum(w2 * out2))]
            return [float(np.sum(w1 * (1.0 - q0 * out1))), float(np.sum(w2 * q0 * out2))]

        sol = solve_ivp(rhs, (0.0, 1.0), [0.0, 0.0], method="RK45", rtol=1e-10, atol=1e-12)
        return float(sol.y[0, -1]), float(sol.y[1, -1])

    def matrix_capacity(self, element: str, size, order: str = "pair") -> np.ndarray:
        """``Q(K)``: the probability that the compact set ``K`` lies outside the grains,
        ``exp(-c1 k1(K) J1 - c2 k2(K) J2)``, ``k(K) = μ(A' ⊕ Ǩ) / μ(A')`` (12.4), (12.9),
        (12.13) and the variants, p. 421–435 (``J`` of :meth:`exposures`)."""
        j1, j2 = self.exposures(order)
        law1, law2 = self.laws()
        k1 = dilation_ratio(law1, element, size)
        k2 = dilation_ratio(law2, element, size)
        return np.exp(-self.coverage_1 * k1 * j1 - self.coverage_2 * k2 * j2)

    def choquet_capacity(self, element: str, size, order: str = "pair") -> np.ndarray:
        """``T(K) = 1 - Q(K)``: the probability that the grains hit ``K``."""
        return 1.0 - self.matrix_capacity(element, size, order)

    def covariance(self, h, order: str = "pair") -> np.ndarray:
        """``C(h) = 1 - 2 q + Q(h)``: the covariance of the grains."""
        q = float(self.matrix_capacity("ball", 0.0, order))
        return 1.0 - 2.0 * q + self.matrix_capacity("pair", h, order)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fraction and the specific surface of the grains, by the pair closure
        of :meth:`exposures`, and the volume fraction of the book's first order."""
        j1, j2 = self.exposures("pair")
        q = math.exp(-self.coverage_1 * j1 - self.coverage_2 * j2)
        law1, law2 = self.laws()
        # -dQ(ball r)/dr at r = 0: dk/dr = 3 E[R^2] / E[R^3]
        rate = (self.coverage_1 * j1 * 3.0 * law1.moment(2) / law1.moment(3)
                + self.coverage_2 * j2 * 3.0 * law2.moment(2) / law2.moment(3))  # fmt: skip
        out = {"volume_fraction": 1.0 - q, "specific_surface": q * rate}
        try:
            out["volume_fraction_first_order"] = 1.0 - float(self.uncovered(1.0))
        except NotImplementedError:  # pragma: no cover (an initial set without a fraction)
            pass
        return out


@register
@dataclass(frozen=True)
class ConditionalDeadLeaves(Model):
    """Conditional dead leaves (Jeulin 2021, §12.4 and §12.5): spheres of ``n`` colours
    whose germs fall on the uncovered points or on each colour at the intensities of a
    matrix; each point keeps the first colour covering it (germination in a melt) or the
    last (the coverage of the dead leaves). The grains are the cells, their colours the
    phases 1 to n, the uncovered points the phase 0."""

    name = "conditional_dead_leaves"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "uncovered", 1: "colour 1", 2: "colour 2"}
    count_label = "grains"

    coverage: tuple = param(
        doc="Coverages c_ji = θ_ji E[V_i] t: row j the state where the germ falls (0: "
        "uncovered, then each colour), column i the colour of the grain (1 to n)",
        kind="json",
    )
    radius: Distribution | None = param(
        None, doc="Radius of the grains of every colour", kind="distribution", unit="length"
    )
    phase_radius: tuple[Distribution, ...] | None = param(
        None,
        doc="Radius of the grains of each colour, instead of radius",
        kind="distributions",
        unit="length",
    )
    keep: str = param(
        "first",
        doc="The colour a point keeps: first (germination, definition i) or last (the "
        "coverage of the dead leaves, definition ii)",
        kind="str",
    )
    output: str = param(
        "colours", kw_only=True, kind="str",
        doc="colours: the phase of a point its first or last colour; components: the set of "
        "the colours whose grains cover it (bit i - 1 for the colour i), the overlapping "
        "components of the multi-component sequential Cox Boolean model (Jeulin 2021, "
        "§12.2.6), a germ conditioned by the colour keep gives it",
    )  # fmt: skip

    def _validate(self) -> None:
        try:
            c = np.asarray(self.coverage, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("coverage: a matrix of numbers (n + 1 rows of n)") from None
        if c.ndim != 2 or c.shape[0] != c.shape[1] + 1 or not 1 <= c.shape[1] <= 255:
            raise ValueError("coverage: n + 1 rows (uncovered, colours 1 to n) of n colours")
        if np.any(c < 0) or not np.all(np.isfinite(c)):
            raise ValueError("coverage: non-negative numbers")
        if not np.any(c[0] > 0):
            raise ValueError("coverage: the first row (germs on uncovered points) needs a "
                             "positive entry")  # fmt: skip
        if (self.radius is None) == (self.phase_radius is None):
            raise ValueError("give the radius of the grains, or that of each colour "
                             "(phase_radius)")  # fmt: skip
        if self.phase_radius is not None and len(self.phase_radius) != c.shape[1]:
            raise ValueError("phase_radius: one distribution per colour")
        if self.keep not in KEEP:
            raise ValueError(f"keep: first or last, got {self.keep!r}")
        if self.output not in ("colours", "components"):
            raise ValueError(f"output: colours or components, got {self.output!r}")
        if self.output == "components" and c.shape[1] > 7:
            raise ValueError("output components: at most 7 colours (2^n phases)")

    @property
    def n_colours(self) -> int:
        return len(self.coverage[0])

    @property
    def has_level_set(self) -> bool:
        """One colour among the uncovered points: one level set."""
        return self.n_colours == 1

    def matrix(self) -> np.ndarray:
        """The coverages ``c_ji`` as an array (n + 1, n)."""
        return np.asarray(self.coverage, dtype=float)

    def laws(self) -> list[Distribution]:
        n = self.n_colours
        return list(self.phase_radius) if self.phase_radius is not None else [self.radius] * n

    def active_phases(self) -> dict[int, str]:
        if self.output == "components":
            return {m: _set_name(m, self.n_colours) for m in range(2**self.n_colours)}
        out = {0: "uncovered"}
        out.update({i: f"colour {i}" for i in range(1, self.n_colours + 1)})
        return out

    def component_theory(self) -> dict[str, float]:
        """The book's first-order theory of the components (§12.2.6, Theorem 12.6): the
        colour state of a point evolves by the rates ``r_i(u) = Σ_k c_ki P_k(u)`` of the
        grains of colour ``i`` (the germ in the state ``k`` with the probability of a point),
        so that the grains of colour ``i`` over a point are Poisson of mean ``E_i = ∫_0^1
        r_i(u) du``: the component ``i`` covers ``1 - exp(-E_i)``, and the sets of colours
        are those of independent components."""
        c = self.matrix()
        n = self.n_colours
        last = self.keep == "last"

        def rhs(_, y):
            prob, rates = y[: n + 1], c.T @ y[: n + 1]
            d = np.zeros(n + 1)
            for i in range(1, n + 1):
                r = rates[i - 1]
                if last:  # a grain of colour i recolours a point of another state
                    d[i] += r * (1.0 - prob[i])
                    d[np.arange(n + 1) != i] -= r * prob[np.arange(n + 1) != i]
                else:  # only the uncovered points take a colour
                    d[i] += r * prob[0]
                    d[0] -= r * prob[0]
            return np.concatenate([d, rates])

        y0 = np.zeros(2 * n + 1)
        y0[0] = 1.0
        sol = solve_ivp(rhs, (0.0, 1.0), y0, method="RK45", rtol=1e-9, atol=1e-12)
        exposure = sol.y[n + 1 :, -1]
        covered = 1.0 - np.exp(-exposure)
        out = {f"component_{i + 1}_fraction": float(covered[i]) for i in range(n)}
        for m in range(2**n):
            f = 1.0
            for i in range(n):
                f *= covered[i] if m >> i & 1 else 1.0 - covered[i]
            out[f"volume_fraction_{m}"] = float(f)
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> DeadLeaves:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        laws = self.laws()
        rmax = max(law.upper() for law in laws)
        window = _window(domain, rmax, self.name)
        c = self.matrix()
        top = c.max(axis=0)  # the candidates of each colour at its largest rate
        centers, radii, types = _candidates(rng, window, laws, tuple(top))
        rates = np.zeros((c.shape[0], c.shape[1] + 1))
        rates[:, 1:] = c
        rate_max = np.concatenate([[0.0], top])
        mode = 0 if self.keep == "first" else 1
        kept, _ = sequential_states(centers, radii, types, rng.random(len(radii)), rates,
                                    rate_max, mode, np.zeros(len(radii), dtype=bool),
                                    np.asarray(window.lower, dtype=float),
                                    np.asarray(window.lengths, dtype=float), domain.periodic,
                                    self.n_colours)  # fmt: skip
        centers, radii, types = centers[kept], radii[kept], types[kept]
        if not domain.periodic:
            inside = domain.distance_to_box(centers) <= radii
            centers, radii, types = centers[inside], radii[inside], types[inside]
        if self.output == "components":
            parts = [PrimitiveUnion(domain, spheres=Spheres(centers[types == k],
                                                            radii[types == k]))
                     for k in range(1, self.n_colours + 1)]  # fmt: skip
            return ComponentSets(domain, parts, model=self, seed=seed_info)
        if self.keep == "last":  # the last grain on top
            centers, radii, types = centers[::-1], radii[::-1], types[::-1]
        return DeadLeaves(domain, centers, radii, types.astype(np.uint8), background=0,
                          model=self, seed=seed_info)  # fmt: skip

    # -- theory (first-order approximation, §12.4.3, §12.5.3) ---------------------------

    def _conditional_rates(self, p, pairs, w, order):
        """``A[a, i]``: the rate at which grains of colour ``i`` cover a point in the state
        ``a``. First order: ``Σ_j c_ji P_j`` whatever ``a`` (12.74), p. 466. Pair: ``Σ_j
        c_ji E[P_aj(d)] / P_a``, the germ at the distance ``d`` of the point (``pairs`` at
        the distances of the germs of each colour, ``w`` their weights per colour)."""
        c = self.matrix()
        n = self.n_colours
        if order == "first":
            return np.repeat((p @ c)[None, :], n + 1, axis=0)
        eps = 1e-12
        out = np.empty((n + 1, n))
        for i in range(n):
            mean = np.einsum("k,kaj->aj", w[i], pairs[i])  # E[P_aj(d)] over the germs of i
            out[:, i] = (mean @ c[:, i] + eps * (p @ c[:, i])) / (p + eps)
        return out

    def _pair_derivative(self, pairs, rr, a_rates):
        """The derivatives of the bivariate probabilities ``P_ab(h)`` (``pairs``: (H, m, m),
        ``rr``: (H, n) the covariograms over the volumes of the grains of each colour)."""
        m = self.n_colours + 1
        out = np.zeros_like(pairs)
        idx = np.arange(1, m)
        a0 = a_rates[0]  # (n,)
        if self.keep == "first":  # only the uncovered points change
            z = pairs[:, 0, 0]
            both = a0 * rr
            one = a0 * (1.0 - rr)
            out[:, 0, 0] = -z * np.sum(both + 2.0 * one, axis=-1)
            out[:, idx, idx] += z[:, None] * both
            out[:, 1:, 0] += z[:, None] * one
            out[:, 0, 1:] += z[:, None] * one
            # one point coloured, the other uncovered: the grains covering the latter
            mixed = 0.5 * (a0[None, :] + a_rates[1:])  # (m - 1, n): a grain over both
            hit = one[:, None, :] + mixed[None, :, :] * rr[:, None, :]  # (H, m - 1, n)
            out[:, 1:, 0] -= pairs[:, 1:, 0] * hit.sum(axis=-1)
            out[:, 0, 1:] -= pairs[:, 0, 1:] * hit.sum(axis=-1)
            out[:, 1:, 1:] += pairs[:, 1:, 0][:, :, None] * hit
            out[:, 1:, 1:] += np.swapaxes(pairs[:, 0, 1:][:, :, None] * hit, 1, 2)
            return out
        one = a_rates[None, :, :] * (1.0 - rr)[:, None, :]  # (H, m, n): x only, x in a
        both = 0.5 * (a_rates[:, None, :] + a_rates[None, :, :])  # (m, m, n)
        both = both[None] * rr[:, None, None, :]  # (H, m, m, n)
        leave = one.sum(axis=-1)[:, :, None] + one.sum(axis=-1)[:, None, :] + both.sum(axis=-1)
        out -= pairs * leave
        # x covered alone: (a, b) -> (i, b); y alone: (a, b) -> (a, i); both: -> (i, i)
        out[:, 1:, :] += np.einsum("hab,hai->hib", pairs, one)
        out[:, :, 1:] += np.einsum("hab,hbi->hai", pairs, one)
        out[:, idx, idx] += np.einsum("hab,habi->hi", pairs, both)
        return out

    def _solve(self, h=None, order: str = "pair"):
        """Solve the equations of the fall over ``τ in [0, 1]`` (``order``: first, the
        book's; pair, the germs' states knowing the point's, see :meth:`fractions`): the
        probabilities of the states at ``τ = 1``, the integrals of the rates of the grains
        over the uncovered points, and with distances ``h`` the bivariate probabilities and
        those of one grain."""
        if order not in ("first", "pair"):
            raise ValueError(f"order: first or pair, got {order!r}")
        n = self.n_colours
        m = n + 1
        laws = self.laws()
        h = np.zeros(0) if h is None else np.atleast_1d(np.asarray(h, dtype=float))
        nodes, weights = [], []
        if order == "pair":
            for law in laws:
                d, wd = _germ_distances(law, 12)
                nodes.append(d)
                weights.append(wd)
        sizes = [len(d) for d in nodes]
        dist = np.concatenate([*nodes, h]) if nodes or len(h) else np.zeros(0)
        rr = np.stack([_covariogram_ratio(law, dist) for law in laws], axis=-1)
        nd = len(dist)
        split = np.cumsum([0, *sizes])

        def unpack(y):
            p = y[:m]
            pairs = y[m : m + nd * m * m].reshape(nd, m, m)
            same = y[m + nd * m * m : m + nd * m * m + len(h)]
            return p, pairs, same

        def rhs(tau, y):
            p, pairs, same = unpack(y)
            node_pairs = [pairs[split[i] : split[i + 1]] for i in range(len(sizes))]
            a_rates = self._conditional_rates(p, node_pairs, weights, order)
            dp = np.empty(m)
            dp[0] = -p[0] * a_rates[0].sum()
            if self.keep == "first":
                dp[1:] = p[0] * a_rates[0]
            else:
                dp[1:] = p @ a_rates - p[1:] * a_rates[1:].sum(axis=-1)
            dpairs = self._pair_derivative(pairs, rr, a_rates)
            hr = rr[split[-1] :]
            pr = pairs[split[-1] :]
            if self.keep == "first":
                dsame = pr[:, 0, 0] * np.sum(a_rates[0] * hr, axis=-1)
            else:
                pm = p / max(p.sum(), 1e-300)
                mean = pm @ a_rates  # (n,): the rates averaged over the states
                dsame = (np.sum(mean * hr, axis=-1) * (1.0 - same)
                         - same * 2.0 * np.sum(mean * (1.0 - hr), axis=-1))  # fmt: skip
            return np.concatenate([dp, dpairs.ravel(), dsame, a_rates[0]])

        p0 = np.zeros(m)
        p0[0] = 1.0
        pairs0 = np.zeros((nd, m, m))
        pairs0[:, 0, 0] = 1.0
        y0 = np.concatenate([p0, pairs0.ravel(), np.zeros(len(h)), np.zeros(n)])
        sol = solve_ivp(rhs, (0.0, 1.0), y0, method="RK45", rtol=1e-8, atol=1e-11)
        y = sol.y[:, -1]
        p, pairs, same = unpack(y)
        return p, y[-n:], pairs[split[-1] :], same

    def fractions(self, order: str = "pair") -> np.ndarray:
        """The fractions of the phases (0: uncovered, then the colours) at the end of the
        fall. ``order="first"``: the book's first-order approximation, the germ of a grain
        in the state ``j`` with the probability ``P_j`` (12.72), (12.74), p. 465–466, and
        p. 467 for the last colour. ``order="pair"``: the germ in the state ``j`` knowing the
        state ``a`` of the point it covers, ``E[P_aj(d)] / P_a`` at the distance ``d`` of
        the germ, the bivariate probabilities ``P_aj`` solved with them (the hierarchy closed
        at pairs). Both are exact when the intensities do not depend on the state."""
        return self._solve(order=order)[0]

    def bivariate(self, h, order: str = "pair") -> np.ndarray:
        """``P(x in a, x + h in b)`` for the phases ``a`` and ``b`` (0: uncovered), shape
        ``(len(h), n + 1, n + 1)``. At the first order: the last colour, the covariances
        (12.79)–(12.80), p. 470–471; the first colour, (12.77)–(12.78) corrected, the
        uncovered point of a pair taking a colour from the grains over both points too (the
        book's factor ``1 - r_i(h)`` makes them 20 to 45 % low even without conditions)."""
        return self._solve(h, order)[2]

    def covariance(self, h, phase: int = 1, order: str = "pair") -> np.ndarray:
        """``P(x and x + h in the phase)``."""
        return self.bivariate(h, order)[:, phase, phase]

    def same_grain_probability(self, h, order: str = "pair") -> np.ndarray:
        """The probability that two points at the distance ``h`` lie in one grain (one cell
        of the tessellation, §12.4)."""
        return self._solve(h, order)[3]

    def uncovered_capacity(self, element: str, size, order: str = "pair") -> np.ndarray:
        """``Q(K)``: the probability that no grain hits ``K``, ``exp(-Σ_i k_i(K) ∫ R_i)``,
        ``k_i(K) = μ(A'_i ⊕ Ǩ) / μ(A'_i)``, ``R_i`` the rate of the grains of colour ``i``
        over the uncovered points (12.50), p. 455."""
        integrals = self._solve(order=order)[1]
        total = 0.0
        for law, s in zip(self.laws(), integrals, strict=True):
            total = total + s * dilation_ratio(law, element, size)
        return np.exp(-total)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The fractions of the phases by the pair closure of :meth:`fractions`, those of
        the book's first order, and the specific surface of the union of the grains (with
        ``output: components``, :meth:`component_theory`)."""
        if self.output == "components":
            return self.component_theory()
        p, integrals, _, _ = self._solve()
        out = {f"volume_fraction_{k}": float(v) for k, v in enumerate(p)}
        out["volume_fraction"] = float(p[1])
        first = self.fractions("first")
        out.update({f"volume_fraction_{k}_first_order": float(v) for k, v in enumerate(first)})
        laws = self.laws()
        # the specific surface of the grains' union: -dQ(ball r)/dr at 0
        out["specific_surface_of_grains"] = float(p[0]) * sum(
            float(s) * 3.0 * law.moment(2) / law.moment(3)
            for law, s in zip(laws, integrals, strict=True)
        )
        return out


def _set_name(mask: int, n: int) -> str:
    colours = [str(i + 1) for i in range(n) if mask >> i & 1]
    return "none" if not colours else "colours " + "+".join(colours)


@register_kind
class ComponentSets(Microstructure):
    """Overlapping components (unions of grains), each point of the phase of the set of the
    components covering it: bit ``i`` for the component ``i + 1`` (Jeulin 2021, §12.2.6)."""

    kind = "component_sets"
    pointwise = True  # the spheres of its components at any point

    def __init__(self, domain: Domain, components, **kwargs) -> None:
        super().__init__(domain, **kwargs)
        self.components = list(components)

    def implicit_phases(self) -> list[int]:
        return list(range(2 ** len(self.components)))

    @property
    def phase_names(self) -> dict[int, str]:
        return {m: _set_name(m, len(self.components)) for m in self.implicit_phases()}

    def phases_at(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        out = np.zeros(len(pts), dtype=np.uint8)
        for i, part in enumerate(self.components):
            out |= (part.contains(pts).astype(np.uint8) << i).astype(np.uint8)
        return out

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        phi = [np.asarray(part.level_set_at(points, reach), dtype=float)
               for part in self.components]  # fmt: skip
        return {m: np.max([f if m >> i & 1 else -f for i, f in enumerate(phi)], axis=0)
                for m in self.implicit_phases()}  # fmt: skip

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    def _points(self, grid: Grid) -> np.ndarray:
        axes = [grid.centers(a) for a in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            data = np.zeros(grid.shape, dtype=np.uint8)
            for i, part in enumerate(self.components):
                inside = part.voxelize(grid=grid).data.astype(np.uint8)
                data |= (inside << i).astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = (self.phases_at(self._points(fine)) == 1).reshape(fine.shape).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max())
        data = self.phase_level_sets_at(self._points(grid), band)[phase].reshape(grid.shape)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def summary(self) -> dict:
        return {"n_grains": [len(part.spheres) if part.spheres is not None else 0
                             for part in self.components]}  # fmt: skip

    def _geometry(self) -> dict:
        return {"components": [part.to_dict() for part in self.components]}

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        parts = [Microstructure.from_dict(g) for g in geometry["components"]]
        return cls(domain, parts, **kwargs)
