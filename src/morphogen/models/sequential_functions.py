"""Sequential Cox Boolean random functions (Jeulin 2021, §12.3): primary functions implanted
one after the other, at intensities that depend on what was implanted before, and combined
by the supremum.

**The sequential Cox Boolean random function** (Definition 12.5, p. 441): the grains of the
sequential Cox Boolean model :class:`~morphogen.models.sequential.SequentialCoxBoolean`
(two kinds of spheres, the first falling inside the union ``A(t)`` of the grains already
there, the second outside it, at their own intensities; or the variants mixing them with a
standard Boolean model) carry primary functions ``H_i f(|x - x_k| / R)`` (cones, spheres,
...), heights ``H_i`` of a law of each kind, and ``Z(x)`` is their supremum. Its sections
``{Z ≥ z}`` are Cox Boolean models of the sections ``A_{Z_i'}(z)`` of the primary functions.
Taking the state of the germs as that of a point at random (the book's first order,
(12.31)–(12.32), p. 443), the numbers of grains of each kind whose section covers a point are
Poisson, and

``F(z) = P(Z(x) < z) = exp(-c_1 κ_1(z) J_1 - c_2 κ_2(z) J_2)``,

``c_i`` the coverage of the candidates of kind ``i`` (``θ_i E[V_i]`` over the unit time),
``κ_i(z) = E[m(A_{Z_i'}(z))] / E[V_i]`` the share of a grain where its function is above
``z``, and ``J_i = ∫_0^1 P_i(τ) dτ`` the exposure of the kind ``i`` (``P_1 = 1 - q``, ``P_2 =
q``, ``q(τ)`` the fraction of space out of the grains at the time ``τ``). The closure on
pairs of the random set (the germ of a grain at its distance from the point, the pair of
them out of the grains as a Boolean model gives it; ``order="pair"``) carries over to the
sections with the same exposures.

**The multi-component sequential Cox mosaic random function** (Definition 12.6, §12.3.4,
p. 447): ``n`` kinds of spheres carrying cylinders of values ``z_1 < ... < z_n``; a germ of
the kind ``i`` falls at the intensity ``θ_ji`` where the function is ``z_j`` (``j = 0``:
outside all the grains), so that the function, the value of the highest kind over each
point, is a random mosaic of ``n + 1`` phases whose growth each phase steers. With the
coverages ``c_ji = θ_ji E[V_i]`` and the first-order approximation (12.40)–(12.41), the means
``Λ_i(t)`` of the numbers of grains of the kind ``i`` over a point solve ``Λ_i' = Σ_j c_ji
P_j(t)``, ``P(Z_t < z_j) = exp(-Σ_{i ≥ j} Λ_i)``, ``P_j = P(Z_t = z_j)``; when the germs fall
outside the grains only (``c_ji = 0`` for ``j ≥ 1``), ``q(t) = 1 / (1 + a t)``, ``a = Σ_i
c_0i``, and ``F(z, t) = q(t)^{a(z) / a}``, ``a(z) = Σ_{z_i ≥ z} c_0i`` (p. 450).

Both are drawn as the sequential Cox Boolean models are (:mod:`morphogen.kernels.sequential`:
candidates of each kind in their order of time, each kept with the probability of the state
of its germ), and give the structures of :class:`~morphogen.models.random_functions.
RandomFunction` (the supremum of their primary functions).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.integrate import solve_ivp

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain
from morphogen.kernels.sequential import sequential_states
from morphogen.models.base import Model, param, register
from morphogen.models.random_functions import (
    _PRIMARY_DOC,
    BooleanFunction,
    RandomFunction,
    _level_of,
    _quadrature,
    measure,
    section_fraction,
)
from morphogen.models.sequential import SequentialCoxBoolean, _candidates, _window
from morphogen.seeding import SeedLike, make_rng


def _cox_grains(grains: SequentialCoxBoolean, rng, domain: Domain):
    """The kept grains of a sequential Cox Boolean model, with their kinds (1, 2)."""
    laws = grains.laws()
    window = _window(domain, max(law.upper() for law in laws), grains.name)
    centers, radii, types = _candidates(rng, window, laws, (grains.coverage_1, grains.coverage_2))
    initial = np.zeros(len(radii), dtype=bool)
    if grains.initial is not None and len(radii):
        aux = grains.initial.generate(window, seed=int(rng.integers(2**62)))
        initial = np.asarray(aux.contains(centers), dtype=bool)
    kept, _ = sequential_states(centers, radii, types, rng.random(len(radii)), grains._rates(),
                                np.array([0.0, 1.0, 1.0]), 2, initial,
                                np.asarray(window.lower, dtype=float),
                                np.asarray(window.lengths, dtype=float), domain.periodic,
                                2)  # fmt: skip
    return centers[kept], radii[kept], types[kept]


@register
@dataclass(frozen=True)
class SequentialCoxFunction(Model):
    """Sequential Cox Boolean random function (Jeulin 2021, §12.3, Definition 12.5): the
    supremum of primary functions on the grains of a sequential Cox Boolean model (two
    kinds of spheres implanted inside or outside the union of those already there), a law
    of heights of each kind; its levels the phases."""

    name = "sequential_cox_function"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "below the threshold", 1: "above the threshold"}
    count_label = "functions"

    grains: SequentialCoxBoolean = param(
        doc="The sequential Cox Boolean model of the supports (a sequential_cox_boolean)",
        kind="model",
    )  # fmt: skip
    heights: tuple[Distribution, ...] = param(
        (1.0, 1.0), doc="Height H_i of the primary functions of each kind (numbers or "
        "distributions)", kind="distributions",
    )  # fmt: skip
    primary: str = param("power", doc=_PRIMARY_DOC, kind="str")
    exponent: float = param(1.0, doc="Exponent of the power profile (1 cones, 2 paraboloids)")
    thresholds: tuple[float, ...] | None = param(
        None, doc="Thresholds of the phases (increasing)", kind="floats"
    )
    volume_fraction: float | None = param(
        None, doc="Fraction of phase 1, above one threshold (sets it by the theory)",
        kind="fraction",
    )  # fmt: skip
    order: str = param(
        "pair", doc="Theory that sets the threshold: first (the book's first order) or pair "
        "(the closure on pairs of the sequential Cox Boolean model)", kind="str",
    )  # fmt: skip

    def _validate(self) -> None:
        if not isinstance(self.grains, SequentialCoxBoolean):
            raise ValueError("grains: a sequential_cox_boolean model")
        if len(self.heights) != 2:
            raise ValueError("heights: one law per kind (two)")
        if self.primary not in BooleanFunction.profiles:
            raise ValueError(f"primary: one of {', '.join(BooleanFunction.profiles)}")
        check_positive(self.exponent, "exponent")
        if self.order not in ("first", "pair"):
            raise ValueError(f"order: first or pair, got {self.order!r}")
        if (self.thresholds is None) == (self.volume_fraction is None):
            raise ValueError("give one of thresholds or volume_fraction")
        if self.thresholds is not None and np.any(np.diff(self.thresholds) <= 0):
            raise ValueError("thresholds: increasing numbers")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")

    @property
    def supports_periodic(self) -> bool:  # type: ignore[override]
        return self.grains.supports_periodic

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return False

    def _profile(self) -> BooleanFunction:
        return BooleanFunction(radius=1.0, primary=self.primary, exponent=self.exponent,
                               intensity=1.0, volume_fraction=0.5)  # fmt: skip

    def shares(self, z) -> np.ndarray:
        """``κ_i(z) = E[m(A_{Z_i'}(z))] / E[V_i]``: the share of the volume of a grain of each
        kind where its function is above ``z`` (rows: the kinds)."""
        z = np.asarray(z, dtype=float)
        pe = self._profile().profile_exponent
        out = []
        for law, height in zip(self.grains.laws(), self.heights, strict=True):
            r, wr = _quadrature(law, 48)
            h, wh = _quadrature(height, 48)
            s = section_fraction(self.primary, pe, z[..., None] / h, False)  # z.shape + (n_h,)
            shape = (-1,) + (1,) * s.ndim
            m = measure("points", r.reshape(shape) * s[None])  # (n_r,) + z.shape + (n_h,)
            k = np.sum(np.sum(wr.reshape(shape) * m, axis=0) * wh, axis=-1)
            out.append(k / float(np.sum(wr * measure("points", r))))
        return np.array(out)

    def distribution(self, z, order: str | None = None) -> np.ndarray:
        """``F(z) = P(Z(x) < z) = exp(-c_1 κ_1(z) J_1 - c_2 κ_2(z) J_2)`` ((12.32), first
        order; ``order="pair"``: the exposures of the closure on pairs)."""
        j1, j2 = self.grains.exposures(order or self.order)
        k = self.shares(z)
        z = np.asarray(z, dtype=float)
        out = np.exp(-self.grains.coverage_1 * k[0] * j1 - self.grains.coverage_2 * k[1] * j2)
        return np.where(z <= 0.0, 0.0, out)

    def _upper(self) -> float:
        return float(max(h.upper() for h in self.heights))

    def field_thresholds(self) -> np.ndarray:
        if self.thresholds is not None:
            return np.asarray(self.thresholds, dtype=float)
        target, upper = 1.0 - float(self.volume_fraction), self._upper()
        least, most = self.distribution(np.array([np.finfo(float).tiny, (1.0 - 1e-9) * upper]))
        if least >= target:  # the matrix out of the grains holds more than the fraction
            raise ValueError("volume_fraction: larger than the share of space under the grains")
        if most <= target:
            raise ValueError("volume_fraction: smaller than the share of the highest level, "
                             f"{1.0 - most:.3g}, the same for all these functions")  # fmt: skip
        return np.array([_level_of(self.distribution, target, 0.0, upper)])

    def generate(self, domain: Domain, seed: SeedLike = None) -> RandomFunction:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        centers, radii, types = _cox_grains(self.grains, rng, domain)
        heights = np.empty(len(radii))
        for k, law in enumerate(self.heights, start=1):
            pick = types == k
            heights[pick] = law.sample(rng, int(pick.sum()))
        return RandomFunction(
            domain, centers, np.zeros((len(radii), 3)), radii, heights, germs="points",
            primary=self.primary, exponent=self._profile().profile_exponent, combination="sup",
            thresholds=self.field_thresholds(), model=self, seed=seed_info,
        )  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {}
        for order in ("first", "pair"):
            t = self.field_thresholds()
            out[f"volume_fraction_{order}"] = 1.0 - float(self.distribution(t[0], order))
            z = np.linspace(0.0, self._upper(), 801)
            out[f"field_mean_{order}"] = float(np.trapezoid(1.0 - self.distribution(z, order), z))
            out[f"matrix_fraction_{order}"] = float(self.distribution(1e-12 * z[-1], order))
        out["volume_fraction"] = out[f"volume_fraction_{self.order}"]
        return out


@register
@dataclass(frozen=True)
class CoxMosaicFunction(Model):
    """Multi-component sequential Cox mosaic random function (Jeulin 2021, §12.3.4,
    Definition 12.6): spheres of ``n`` kinds carrying cylinders of increasing values,
    implanted one after the other, a germ of the kind ``i`` kept at the rate of the value
    ``z_j`` of the function at its place (``j = 0``: outside the grains); the function the
    value of the highest kind over each point, its ``n + 1`` values the phases."""

    name = "cox_mosaic_function"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "outside the grains", 1: "value 1", 2: "value 2"}
    count_label = "grains"

    values: tuple[float, ...] = param(
        (1.0, 2.0), doc="Values z_i of the cylinders of each kind (increasing, positive; one "
        "to four kinds)", kind="floats",
    )  # fmt: skip
    radii: tuple[Distribution, ...] = param(
        (1.0,), doc="Radius of the spheres of each kind (one law for all, or one per kind)",
        kind="distributions", unit="length",
    )  # fmt: skip
    coverages: tuple[float, ...] = param(
        (0.6, 0.0, 0.0, 0.8, 0.0, 0.8), doc="Coverages c_ji = θ_ji E[V_i] over the unit "
        "time of the germs of the kind i where the function is z_j, row by row (row 0: "
        "outside the grains): (n + 1) n numbers", kind="floats",
    )  # fmt: skip

    def _validate(self) -> None:
        v = np.asarray(self.values, dtype=float)
        n = len(v)
        if not 1 <= n <= 4 or np.any(v <= 0) or np.any(np.diff(v) <= 0):
            raise ValueError("values: one to four increasing positive numbers")
        if len(self.radii) not in (1, n):
            raise ValueError("radii: one law, or one per kind")
        c = np.asarray(self.coverages, dtype=float)
        if c.shape != ((n + 1) * n,) or np.any(c < 0) or c.sum() <= 0:
            raise ValueError(f"coverages: (n + 1) n = {(n + 1) * n} non-negative numbers")

    @property
    def n_kinds(self) -> int:
        return len(self.values)

    def active_phases(self) -> dict[int, str]:
        return {0: "outside the grains", **{k: f"value {k}" for k in range(1, self.n_kinds + 1)}}

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return False

    def laws(self) -> list[Distribution]:
        return list(self.radii) * self.n_kinds if len(self.radii) == 1 else list(self.radii)

    def matrix(self) -> np.ndarray:
        """The coverages ``c_ji`` (rows ``j = 0..n``: the value under the germ; columns: the
        kinds ``i``)."""
        return np.asarray(self.coverages, dtype=float).reshape(self.n_kinds + 1, self.n_kinds)

    def _rates(self) -> np.ndarray:
        """The kernel's table: the coverage of the kind ``i`` for each set of kinds over the
        germ (the highest kind gives the value)."""
        n = self.n_kinds
        c = self.matrix()
        table = np.zeros((1 << (n + 1), n + 1))
        for mask in range(1 << n):
            top = mask.bit_length()  # the highest kind over the germ (0: none)
            table[mask, 1:] = c[top]
        return table

    def generate(self, domain: Domain, seed: SeedLike = None) -> RandomFunction:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        laws = self.laws()
        window = _window(domain, max(law.upper() for law in laws), self.name)
        cmax = self.matrix().max(axis=0)
        centers, radii, types = _candidates(rng, window, laws, tuple(cmax))
        kept, _ = sequential_states(centers, radii, types, rng.random(len(radii)), self._rates(),
                                    np.concatenate([[0.0], cmax]), 2,
                                    np.zeros(len(radii), dtype=bool),
                                    np.asarray(window.lower, dtype=float),
                                    np.asarray(window.lengths, dtype=float), domain.periodic,
                                    self.n_kinds)  # fmt: skip
        v = np.asarray(self.values, dtype=float)
        levels = 0.5 * (np.concatenate([[0.0], v[:-1]]) + v)  # the phase k: the value z_k
        return RandomFunction(
            domain, centers[kept], np.zeros((int(kept.sum()), 3)), radii[kept],
            v[types[kept] - 1], germs="points", primary="cylinder", exponent=1.0,
            combination="sup", thresholds=levels, model=self, seed=seed_info,
        )  # fmt: skip

    def evolution(self, tau=1.0) -> np.ndarray:
        """``P_j(τ)``, the fractions of the values (``j = 0..n``) at the times ``τ``, by the
        first-order approximation (12.40)–(12.41): ``Λ_i' = Σ_j c_ji P_j``."""
        c = self.matrix()
        n = self.n_kinds

        def fractions(lam):
            tails = np.exp(-np.cumsum(lam[::-1])[::-1])  # P(Z < z_j) = exp(-Σ_{i≥j} Λ_i)
            above = np.concatenate([tails[1:], [1.0]])
            return np.concatenate([[tails[0]], above - tails])

        def rhs(_, lam):
            return fractions(lam) @ c

        taus = np.atleast_1d(np.asarray(tau, dtype=float))
        sol = solve_ivp(rhs, (0.0, float(taus.max())), np.zeros(n), t_eval=np.sort(taus),
                        rtol=1e-10, atol=1e-12)  # fmt: skip
        out = np.array([fractions(sol.y[:, k]) for k in range(len(taus))])
        order = np.argsort(np.argsort(taus))
        return out[order] if np.ndim(tau) else out[0]

    def uncovered_closed_form(self, tau=1.0) -> np.ndarray:
        """``q(τ) = 1 / (1 + a τ)`` when the germs fall outside the grains only (p. 450)."""
        c = self.matrix()
        if np.any(c[1:] > 0):
            raise ValueError("the closed form: germs outside the grains only")
        return 1.0 / (1.0 + c[0].sum() * np.asarray(tau, dtype=float))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        p = self.evolution(1.0)
        out = {f"phase_{j}_fraction": float(p[j]) for j in range(self.n_kinds + 1)}
        out["field_mean"] = float(np.sum(p[1:] * np.asarray(self.values)))
        out["volume_fraction"] = float(1.0 - p[0])
        return out
