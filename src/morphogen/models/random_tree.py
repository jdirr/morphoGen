"""Random trees grown by a binary branching process and embedded in space by random walks
(Jeulin 2021, §5.9 and exercise 5.10.2): ureteric trees of kidneys, glands, vessels.

**The branching process.** A branch ends either by splitting into two branches, with the
probability ``p``, or by stopping, with ``q = 1 - p``: a Galton–Watson process of offspring
generating function ``G(x) = q + p x²`` (5.49). Counting the root branch as the generation 0,
the generation ``k`` has ``N_k`` branches with (5.50)

``E N_k = m^k``, ``m = 2p``; ``Var N_k = σ² m^(k-1) (1 - m^k) / (1 - m)``, ``σ² = 4 p q``
(``k`` if ``p = 1/2``),

and the first ``n`` generations ``E Y_n = (1 - m^n) / (1 - m)`` branches. The tree dies out
with the probability ``min(1, q / p)``, the smallest root of ``s = G(s)``. Below ``p = 1/2``
the whole tree has ``Y`` branches, ``2n - 1`` with the probability ``C_(n-1) p^(n-1) q^n``
(``C`` the Catalan numbers: the book's ``1·3·5···(2n-3) / (4·6···2n) 4^(n-1)``), ``E Y = 1 /
(1 - 2p)`` and ``Var Y = σ² / (1 - m)³`` (5.51)–(5.52). Above, the tree is drawn up to a
number of generations.

**Continuous lengths** (§5.9.2). With lengths of the branches exponential of rate ``λ + μ``
and ``p = λ / (λ + μ)``, the tree is the Markov birth and death process of rates ``λ`` and
``μ`` along the paths from the root: ``E N(t) = exp((λ - μ) t)`` branches cross the
distance ``t`` from the root along the paths (5.55), and ``Var N(t) = (λ + μ) / (λ - μ)
e^((λ - μ) t) (e^((λ - μ) t) - 1)``. Other laws of lengths make Bellman–Harris processes.

**The embedding** (exercise 5.10.2). Each branch is a vector drawn independently:

* ``gaussian``: independent normal coordinates of standard deviation ``s``: a node at the
  depth ``d`` (the number of branches from the root) has ``|X|² / (d s²)`` of χ² law with 3
  degrees of freedom, and two nodes of depths ``d_1``, ``d_2`` whose last common node is at
  the depth ``k`` have ``|X_1 - X_2|² / ((d_1 + d_2 - 2k) s²)`` of the same law;
* ``directed``: the ``z`` of each branch exponential of mean ``s`` (a renewal process along
  ``z``), its ``x`` and ``y`` normal: a node at the depth ``d`` has its height of Gamma law
  ``Γ(d, s)`` and its horizontal distance with ``|X_xy|² / (d s²)`` of χ² law with 2 degrees
  of freedom;
* ``isotropic``: a uniform direction and a length drawn from a law (exponential: the Markov
  tree).

The branches are tubes of a radius that a ratio (``taper``) may decrease at each
generation (Murray's law: ``2^(-1/3)``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.union import PrimitiveUnion
from morphogen.orientations import uniform_unit_vectors
from morphogen.primitives import Segments
from morphogen.seeding import SeedLike, make_rng

WALKS = ("gaussian", "directed", "isotropic")
ROOTS = ("volume", "bottom")


def grow(rng, n_trees: int, p: float, generations: int):
    """The branches of ``n_trees`` Galton–Watson trees of splitting probability ``p``, up to
    the generation ``generations``: the tree, the generation and the parent of each branch
    (-1 for the roots), parents before their children."""
    tree = [np.arange(n_trees)]
    generation = [np.zeros(n_trees, dtype=int)]
    parent = [np.full(n_trees, -1)]
    current = np.arange(n_trees)
    offset = 0
    for k in range(1, int(generations) + 1):
        split = rng.random(len(current)) < p
        mothers = np.repeat(current[split], 2)
        if not len(mothers):
            break
        offset_next = offset + len(current)
        tree.append(np.concatenate(tree)[mothers])
        generation.append(np.full(len(mothers), k))
        parent.append(mothers)
        current = np.arange(offset_next, offset_next + len(mothers))
        offset = offset_next
    return np.concatenate(tree), np.concatenate(generation), np.concatenate(parent)


def catalan(n: int) -> int:
    return math.comb(2 * n, n) // (n + 1)


@register
@dataclass(frozen=True)
class RandomTree(Model):
    """Random trees grown by a binary branching process (Jeulin 2021, §5.9): each branch ends
    by splitting into two with the probability ``p``, or stops; the branches are vectors of a
    random walk (exercise 5.10.2: normal, directed along z, or isotropic with a law of
    lengths) and tubes of a radius tapering by generations. The trees are rooted at uniform
    points of the box, or of its bottom face; the closed forms are those of the module."""

    name = "random_tree"
    family = "Automata and growth"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "branches"}
    count_label = "branches"

    branching_probability: float = param(
        0.45, doc="Probability p that a branch splits into two (else it stops)", kind="fraction"
    )
    walk: str = param(
        "gaussian",
        doc="gaussian (normal coordinates of standard deviation step), directed (z "
        "exponential of mean step, x and y normal), isotropic (uniform directions, lengths "
        "drawn from length)",
        kind="str",
    )
    step: float = param(1.0, doc="Scale of the branches (gaussian, directed)", unit="length")
    length: Distribution = param(
        Constant(1.0), doc="Law of the lengths of the branches (isotropic walk; exponential: "
        "the Markov tree)", kind="distribution", unit="length",
    )  # fmt: skip
    radius: float = param(0.15, doc="Radius of the root branches", unit="length")
    taper: float = param(1.0, doc="Ratio of the radius of a branch to its parent's (Murray: 0.794)")
    generations: int = param(10, doc="Deepest generation drawn (the root: 0)", kind="int")
    trees: int = param(1, doc="Number of trees", kind="int")
    roots: str = param("volume", doc="volume (uniform points of the box) or bottom (of its "
                       "face z = min, the trees directed upward)", kind="str")  # fmt: skip

    def _validate(self) -> None:
        check_fraction(self.branching_probability, "branching_probability")
        if self.walk not in WALKS:
            raise ValueError(f"walk: one of {', '.join(WALKS)}, got {self.walk!r}")
        if self.roots not in ROOTS:
            raise ValueError(f"roots: one of {', '.join(ROOTS)}, got {self.roots!r}")
        check_positive(self.step, "step")
        check_positive(self.radius, "radius")
        check_positive(self.taper, "taper")
        if not 0 <= self.generations <= 40:
            raise ValueError("generations: from 0 to 40")
        if self.trees < 1:
            raise ValueError("trees: at least 1")

    # -- the closed forms -------------------------------------------------------------

    @property
    def mean_offspring(self) -> float:
        return 2.0 * self.branching_probability

    def extinction_probability(self) -> float:
        """The smallest root of ``s = q + p s²``: ``min(1, q/p)``."""
        p = self.branching_probability
        return 1.0 if p <= 0.5 else (1.0 - p) / p

    def generation_mean(self, k) -> np.ndarray:
        """``E N_k = (2p)^k``, the root branch the generation 0."""
        return self.mean_offspring ** np.asarray(k, dtype=float)

    def generation_variance(self, k) -> np.ndarray:
        """``Var N_k = σ² m^(k-1) (1 - m^k) / (1 - m)``, ``σ² = 4pq`` (``k`` at ``m = 1``)."""
        p = self.branching_probability
        m, s2 = 2.0 * p, 4.0 * p * (1.0 - p)
        k = np.asarray(k, dtype=float)
        if abs(m - 1.0) < 1e-12:
            return s2 * k
        return s2 * m ** (k - 1.0) * (1.0 - m**k) / (1.0 - m)

    def total_law(self, n) -> np.ndarray:
        """``P(Y = 2n - 1) = C_(n-1) p^(n-1) q^n``: the law of the number of branches of a
        whole tree (``p <= 1/2``; for ``p > 1/2`` the finite trees)."""
        p = self.branching_probability
        n = np.atleast_1d(np.asarray(n, dtype=int))
        logs = [math.lgamma(2 * k - 1) - math.lgamma(k) - math.lgamma(k + 1) if k > 1 else 0.0
                for k in n]  # log C_(n-1)  # fmt: skip
        out = np.array([math.exp(c + (k - 1) * math.log(p) + k * math.log1p(-p)) if p > 0 else
                        float(k == 1) for c, k in zip(logs, n, strict=True)])  # fmt: skip
        return out

    def mean_branches(self) -> float:
        """The mean number of branches drawn, ``Σ_(k <= g) m^k``."""
        m, g = self.mean_offspring, self.generations
        return float(g + 1) if abs(m - 1.0) < 1e-12 else (1.0 - m ** (g + 1)) / (1.0 - m)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        p = self.branching_probability
        m = 2.0 * p
        out = {
            "mean_offspring": m,
            "extinction_probability": self.extinction_probability(),
            "mean_branches_per_tree": self.mean_branches(),
            "mean_total_branches": 1.0 / (1.0 - m) if m < 1.0 else math.inf,
            "variance_total_branches": 4.0 * p * (1.0 - p) / (1.0 - m) ** 3 if m < 1.0
            else math.inf,
        }  # fmt: skip
        if self.walk == "isotropic":
            out["mean_branch_length"] = self.length.moment(1)
        elif self.walk == "gaussian":
            out["mean_branch_length"] = self.step * math.sqrt(8.0 / math.pi)  # χ₃ mean
        if self.walk == "isotropic" and self._exponential():
            rate = 1.0 / self.length.moment(1)  # λ + μ
            out["birth_rate"] = p * rate
            out["death_rate"] = (1.0 - p) * rate
            out["growth_rate"] = (2.0 * p - 1.0) * rate  # λ - μ
        return out

    def _exponential(self) -> bool:
        law = self.length
        return law.moment(2) > 0 and abs(law.moment(2) - 2.0 * law.moment(1) ** 2) <= (
            1e-9 * law.moment(2))  # fmt: skip

    def markov_moments(self, t) -> tuple[np.ndarray, np.ndarray]:
        """``E N(t)`` and ``Var N(t)`` of the branches crossing the distance ``t`` from the
        root along the paths (5.55), for exponential lengths (the Markov tree)."""
        if not (self.walk == "isotropic" and self._exponential()):
            raise ValueError("markov_moments: an isotropic walk of exponential lengths")
        p = self.branching_probability
        rate = 1.0 / self.length.moment(1)
        lam, mu = p * rate, (1.0 - p) * rate
        t = np.asarray(t, dtype=float)
        e = np.exp((lam - mu) * t)
        if abs(lam - mu) < 1e-12:
            return e, 2.0 * lam * t
        return e, (lam + mu) / (lam - mu) * e * (e - 1.0)

    def expected_count(self, domain: Domain) -> float:
        """The mean number of branches drawn."""
        return self.trees * self.mean_branches()

    # -- realizations ------------------------------------------------------------------

    def _vectors(self, rng, n: int) -> np.ndarray:
        if self.walk == "gaussian":
            return self.step * rng.standard_normal((n, 3))
        if self.walk == "directed":
            v = self.step * rng.standard_normal((n, 3))
            v[:, 2] = rng.exponential(self.step, n)
            return v
        return uniform_unit_vectors(rng, n).reshape(n, 3) * self.length.sample(rng, n)[:, None]

    def nodes(self, rng, domain: Domain):
        """One realization of the trees: the start and end of each branch, its tree,
        generation and parent."""
        tree, generation, parent = grow(rng, self.trees, self.branching_probability,
                                        self.generations)  # fmt: skip
        if self.roots == "bottom":
            roots = domain.lower + rng.random((self.trees, 3)) * domain.lengths
            roots[:, 2] = domain.lower[2]
        else:
            roots = domain.lower + rng.random((self.trees, 3)) * domain.lengths
        vectors = self._vectors(rng, len(tree))
        start = np.empty((len(tree), 3))
        end = np.empty((len(tree), 3))
        for i in range(len(tree)):  # parents come before their children
            start[i] = roots[tree[i]] if parent[i] < 0 else end[parent[i]]
            end[i] = start[i] + vectors[i]
        return start, end, tree, generation, parent

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        rng, seed_info = make_rng(seed)
        start, end, tree, generation, _ = self.nodes(rng, domain)
        radii = self.radius * self.taper ** generation.astype(float)
        if domain.periodic:
            # reference the segments in the box: shift each by whole periods of its start
            shift = np.floor((start - domain.lower) / domain.lengths) * domain.lengths
            start, end = start - shift, end - shift
            keep = np.ones(len(start), dtype=bool)
        else:
            lo = np.minimum(start, end) - radii[:, None]
            hi = np.maximum(start, end) + radii[:, None]
            keep = np.all((hi >= domain.lower) & (lo <= domain.upper), axis=1)
        segments = Segments(start[keep], end[keep], radii[keep], round_caps=True)
        micro = PrimitiveUnion(domain, segments=segments, model=self, seed=seed_info)
        micro.metadata["summary"] = {
            "branches": len(tree),
            "trees": int(self.trees),
            "deepest_generation": int(generation.max(initial=0)),
        }
        return micro
