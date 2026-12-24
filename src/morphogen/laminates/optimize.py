"""The choice of the plies of a laminate and of their stacking by a genetic algorithm.

A design (:class:`LaminateDesign`) gives the plies that may be used (:class:`Option`: a ply,
the angles it may take, a pair ``(theta, -theta)`` counting as two plies, and where it may
lie), the number of slots of the stack (half of it for a symmetric laminate, from its outer
face inwards), the load cases (:class:`LoadCase`: resultants and moments times a safety
factor, the first or the last failure of the plies), the objective (its mass per unit area,
its thickness, its cost, or the largest buckling load or strength), and the constraints:
the strength of every load case, the buckling of a panel, minimum stiffnesses, and the rules
of design (:class:`Rules`: symmetric and balanced laminates, at most so many plies of the
same angle in a row, a share of each angle, the angles of the outer plies, the numbers of
plies).

A stack is a string of genes, each an allele (an option at one of its angles) or empty; the
empty genes drop out, the plies closing up towards the outer face (Le Riche & Haftka 1993,
whose genetic algorithm stacks laminates for their buckling). The algorithm keeps a
population, picks the parents by tournaments of two under the rules of Deb (2000): a stack
that meets every constraint beats one that does not, two that meet them all compare by
their objective, two that do not by how much they miss; it crosses them at one point,
mutates their genes, swaps two of their genes (the order of the plies), keeps the best
(elitism), and stops after so many generations without progress. Every stack is evaluated
once. :func:`enumerate_designs` evaluates every stack of a small design instead: the optimum
that the algorithm should find.

The buckling of a simply supported panel ``a x b`` under ``Nx``, ``Ny`` is by default that of
the plate without its terms ``D16``, ``D26`` (Whitney 1987):

    ``lambda = min_(m, n) pi^2 (D11 (m/a)^4 + 2 (D12 + 2 D66) (m/a)^2 (n/b)^2 + D22 (n/b)^4)
    / -(Nx (m/a)^2 + Ny (n/b)^2)``

(``buckling="ritz"``: the panel of :mod:`morphogen.homogenization.panels`, its coupling and
transverse shear included, its edges any).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.laminates.clt import Laminate, Layer
from morphogen.laminates.plies import Ply

#: The objectives
OBJECTIVES = ("mass", "thickness", "cost", "buckling", "strength")


@dataclass(frozen=True)
class Option:
    """A ply that the design may use, at its ``angles`` (degrees; a pair ``(theta, -theta)``
    puts both plies, in that order), ``position`` ``"any"``, ``"outer"`` (the outer plies
    only, from the face) or ``"inner"`` (the core only)."""

    ply: Ply
    angles: tuple = (0.0, 45.0, -45.0, 90.0)
    position: str = "any"

    def __post_init__(self) -> None:
        if self.position not in ("any", "outer", "inner"):
            raise ValueError("position: 'any', 'outer' or 'inner'")
        angles = []
        for a in self.angles:
            angles.append(tuple(float(x) for x in a) if isinstance(a, (tuple, list)) else float(a))
        if not angles:
            raise ValueError("angles: at least one")
        object.__setattr__(self, "angles", tuple(angles))


@dataclass(frozen=True)
class LoadCase:
    """Resultants ``N`` and moments ``M`` (per unit length) times the safety ``factor``, a
    change of ``temperature`` (residual), checked at the ``first`` or the ``last`` failure
    of the plies; ``held``: the curvatures held at zero (the wall of a cylinder)."""

    N: tuple = (0.0, 0.0, 0.0)
    M: tuple = (0.0, 0.0, 0.0)
    temperature: float = 0.0
    factor: float = 1.0
    failure: str = "first"
    held: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        if self.failure not in ("first", "last"):
            raise ValueError("failure: 'first' or 'last'")


@dataclass(frozen=True)
class Rules:
    """The rules of design: ``symmetric`` stacks (the genes the outer half, mirrored),
    ``balanced`` ones (``A16 = A26 = 0``), at most ``max_contiguous`` plies of the same ply
    and angle in a row, at least the share ``min_share`` of the plies of each angle (a
    mapping, of the plies that are not isotropic), the angles allowed on the outer faces
    (``outer_angles``), and the numbers of plies (``min_plies``, ``max_plies``)."""

    symmetric: bool = True
    balanced: bool = False
    max_contiguous: int | None = 4
    min_share: dict | None = None
    outer_angles: tuple | None = None
    min_plies: int = 1
    max_plies: int | None = None


@dataclass
class Evaluation:
    """A stack evaluated: its laminate, its objective (smaller is better), how much it
    misses the constraints (0: none) and the values behind them."""

    genes: tuple
    laminate: Laminate | None
    objective: float
    violation: float
    details: dict = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.violation <= 0.0


@dataclass
class OptimizationResult:
    """The best stack found (``best``, an :class:`Evaluation`), the best objective of each
    generation (``history``), the number of stacks evaluated and of generations."""

    best: Evaluation
    history: list
    evaluations: int
    generations: int

    @property
    def laminate(self) -> Laminate:
        return self.best.laminate


def _better(a: Evaluation, b: Evaluation) -> bool:
    """The rules of Deb (2000)."""
    if a.feasible != b.feasible:
        return a.feasible
    if a.feasible:
        return a.objective < b.objective
    return a.violation < b.violation


def whitney_buckling(laminate: Laminate, a: float, b: float, N, modes: int = 8) -> float:
    """The smallest load factor of a simply supported panel ``a x b`` under ``N`` (``Nx``,
    ``Ny``; negative in compression), its terms ``D16`` and ``D26`` left out (see the
    module); ``inf`` if nothing compresses it."""
    d = laminate.D
    nx, ny = float(N[0]), float(N[1])
    best = math.inf
    for m in range(1, modes + 1):
        for n in range(1, modes + 1):
            alpha, beta = m * math.pi / a, n * math.pi / b
            load = -(nx * alpha**2 + ny * beta**2)
            if load <= 0.0:
                continue
            k = (d[0, 0] * alpha**4 + 2 * (d[0, 1] + 2 * d[2, 2]) * alpha**2 * beta**2
                 + d[1, 1] * beta**4)  # fmt: skip
            best = min(best, k / load)
    return best


class LaminateDesign:
    """The design of a laminate (see the module): its ``options`` (:class:`Option`, or plies
    at the default angles), ``slots`` genes, ``loads`` (:class:`LoadCase`), the
    ``objective`` (a name of :data:`OBJECTIVES`, or a function of the laminate to
    minimize), the ``panel`` ``(a, b)`` or ``(a, b, edges)`` of the buckling, the smallest
    buckling factor allowed (``buckling_factor``), the smallest ``stiffness`` allowed (a
    mapping: ``Ex``, ``Ey``, ``Gxy`` of the membrane, ``A11``... ``D66``), the ``rules`` and
    the computation of the buckling (``buckling``: ``"whitney"`` or ``"ritz"``)."""

    def __init__(self, options, slots: int, loads=(), *, objective="mass", panel=None,
                 buckling_factor: float | None = None, stiffness: dict | None = None,
                 rules: Rules | None = None, buckling: str = "whitney") -> None:  # fmt: skip
        self.options = [o if isinstance(o, Option) else Option(o) for o in options]
        if not self.options:
            raise ValueError("options: at least one ply")
        self.slots = int(slots)
        if self.slots < 1:
            raise ValueError("slots: at least one")
        self.loads = [x if isinstance(x, LoadCase) else LoadCase(**x) for x in loads]
        if not callable(objective) and objective not in OBJECTIVES:
            raise ValueError(f"objective: one of {', '.join(OBJECTIVES)}, or a function")
        self.objective = objective
        self.panel = None if panel is None else tuple(panel)
        if self.panel is not None and len(self.panel) not in (2, 3):
            raise ValueError("panel: (a, b) or (a, b, edges)")
        if (objective == "buckling" or buckling_factor is not None) and self.panel is None:
            raise ValueError("the buckling needs the panel (a, b)")
        self.buckling_factor = buckling_factor
        self.stiffness = dict(stiffness or {})
        self.rules = rules or Rules()
        if buckling not in ("whitney", "ritz"):
            raise ValueError("buckling: 'whitney' or 'ritz'")
        self.buckling = buckling
        self.alleles = [(i, a) for i, o in enumerate(self.options) for a in o.angles]
        self._cache: dict[tuple, Evaluation] = {}

    # -- genes to laminates ------------------------------------------------------------------

    def plies(self, genes) -> list[tuple[int, float]]:
        """The plies of a string of genes, from the outer face (``(option, angle)``; the
        empty genes, -1, drop out)."""
        out = []
        for g in genes:
            if g < 0:
                continue
            i, angle = self.alleles[g]
            angles = angle if isinstance(angle, tuple) else (angle,)
            out.extend((i, float(a)) for a in angles)
        return out

    def decode(self, genes) -> Laminate | None:
        """The laminate of a string of genes (None if it has no ply)."""
        plies = self.plies(genes)
        if not plies:
            return None
        outer = [Layer(self.options[i].ply, a) for i, a in plies]
        if self.rules.symmetric:  # from the bottom: the outer face first, mirrored above
            return Laminate(outer + outer[::-1])
        return Laminate(outer)

    # -- evaluation --------------------------------------------------------------------------

    def evaluate(self, genes) -> Evaluation:
        genes = tuple(int(g) for g in genes)
        if genes in self._cache:
            return self._cache[genes]
        out = self._evaluate(genes)
        self._cache[genes] = out
        return out

    @property
    def evaluations(self) -> int:
        return len(self._cache)

    def _evaluate(self, genes: tuple) -> Evaluation:
        lam = self.decode(genes)
        if lam is None:
            return Evaluation(genes, None, math.inf, math.inf)
        details: dict = {}
        violation = 0.0
        plies = self.plies(genes)
        n = len(lam)
        rules = self.rules
        # the rules
        if n < rules.min_plies:
            violation += (rules.min_plies - n) / rules.min_plies
        if rules.max_plies is not None and n > rules.max_plies:
            violation += (n - rules.max_plies) / rules.max_plies
        if rules.max_contiguous is not None:
            run, worst, prev = 0, 0, None
            for p in plies + (plies[::-1] if rules.symmetric else []):
                run = run + 1 if p == prev else 1
                prev = p
                worst = max(worst, run)
            details["contiguous"] = worst
            if worst > rules.max_contiguous:
                violation += (worst - rules.max_contiguous) / rules.max_contiguous
        oriented = [(i, a) for i, a in plies if not self.options[i].ply.isotropic_in_plane]
        if rules.min_share and oriented:
            for angle, share in rules.min_share.items():
                have = sum(1 for _, a in oriented if a == float(angle)) / len(oriented)
                if have < share:
                    violation += (share - have) / share
        if rules.outer_angles is not None and oriented:
            first = plies[0]
            if not self.options[first[0]].ply.isotropic_in_plane and first[1] not in {
                float(a) for a in rules.outer_angles
            }:
                violation += 1.0
        violation += self._positions(plies)
        if rules.balanced and not lam.balanced:
            a = lam.A
            violation += max(abs(a[0, 2]), abs(a[1, 2])) / abs(a[0, 0])
        # the stiffness
        if self.stiffness:
            membrane = lam.membrane()
            values = {**membrane}
            names = ("11", "22", "12", "16", "26", "66")
            for k, (i, j) in zip(names, ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2), (2, 2)),
                                 strict=True):  # fmt: skip
                values["A" + k], values["D" + k] = lam.A[i, j], lam.D[i, j]
            for key, low in self.stiffness.items():
                if key not in values:
                    raise ValueError(f"stiffness: {key!r} not among {sorted(values)}")
                details[key] = float(values[key])
                if values[key] < low:
                    violation += 1.0 - values[key] / low
        # the strength of each load case
        strengths = []
        for case in self.loads:
            n_ = tuple(case.factor * x for x in case.N)
            m_ = tuple(case.factor * x for x in case.M)
            if not any(n_) and not any(m_):
                continue
            if case.failure == "first":
                r = lam.first_ply_failure(n_, m_, case.temperature, held=case.held).load_factor
            else:
                r = lam.last_ply_failure(n_, m_, case.temperature, held=case.held).load_factor
            strengths.append(r)
            if r < 1.0:
                violation += 1.0 - r
        details["strength"] = min(strengths) if strengths else math.inf
        # the buckling
        buckling = None
        if self.panel is not None and (self.objective == "buckling" or self.buckling_factor):
            factors = [self._buckling(lam, case) for case in self.loads]
            buckling = min(factors) if factors else math.inf
            details["buckling"] = buckling
            if self.buckling_factor is not None and buckling < self.buckling_factor:
                violation += 1.0 - buckling / self.buckling_factor
        # the objective
        objective = self._objective(lam, details, buckling)
        return Evaluation(genes, lam, objective, violation, details)

    def _positions(self, plies) -> float:
        """How many plies lie where their option may not (outer options from the face
        inwards, inner ones at the core)."""
        where = [self.options[i].position for i, _ in plies]
        bad = 0
        seen_other = False
        for w in where:  # outer: before any other
            if w == "outer" and seen_other:
                bad += 1
            if w != "outer":
                seen_other = True
        seen_inner = False
        for w in where:  # inner: after any other
            if w == "inner":
                seen_inner = True
            elif seen_inner:
                bad += 1
        return float(bad)

    def _buckling(self, lam: Laminate, case: LoadCase) -> float:
        n_ = tuple(case.factor * x for x in case.N)
        if n_[0] >= 0.0 and n_[1] >= 0.0 and (self.buckling == "whitney" or n_[2] == 0.0):
            return math.inf
        a, b = self.panel[0], self.panel[1]
        if self.buckling == "whitney":
            return whitney_buckling(lam, a, b, n_)
        edges = self.panel[2] if len(self.panel) == 3 else "SSSS"
        try:
            return float(lam.buckling((a, b), edges, n_, modes=1).values[0])
        except ValueError:
            return math.inf

    def _objective(self, lam: Laminate, details: dict, buckling) -> float:
        if callable(self.objective):
            return float(self.objective(lam))
        if self.objective == "mass":
            return lam.mass
        if self.objective == "thickness":
            return lam.thickness
        if self.objective == "cost":
            cost = lam.cost
            if cost is None:
                raise ValueError("objective 'cost': give the cost of every ply")
            return cost
        if self.objective == "buckling":
            return -buckling
        return -details["strength"]

    # -- strings of genes --------------------------------------------------------------------

    def random(self, rng, empty: float = 0.2) -> tuple:
        genes = rng.integers(0, len(self.alleles), self.slots)
        genes[rng.random(self.slots) < empty] = -1
        return tuple(int(g) for g in genes)


def optimize_laminate(design: LaminateDesign, *, population: int = 60, generations: int = 200,
                      crossover: float = 0.9, mutation: float | None = None, swap: float = 0.3,
                      elite: int = 2, stall: int = 50, seed=0,
                      initial=()) -> OptimizationResult:  # fmt: skip
    """The genetic algorithm (see the module): a ``population`` of stacks for at most
    ``generations``, crossed with the probability ``crossover``, each gene mutated with the
    probability ``mutation`` (``1 / slots`` by default), two genes swapped with the
    probability ``swap``, the ``elite`` best kept; it stops after ``stall`` generations
    without progress. ``initial``: strings of genes to start from."""
    rng = np.random.default_rng(seed)
    pm = 1.0 / design.slots if mutation is None else float(mutation)
    pop = [tuple(int(g) for g in genes) for genes in initial][:population]
    while len(pop) < population:
        pop.append(design.random(rng))
    scored = [design.evaluate(g) for g in pop]
    history = []
    best = min(scored, key=_key)
    still = 0
    generation = 0
    for _ in range(int(generations)):
        generation += 1
        ranked = sorted(scored, key=_key)
        children = [e.genes for e in ranked[: int(elite)]]
        while len(children) < population:
            a, b = (_tournament(scored, rng) for _ in range(2))
            ga, gb = list(a.genes), list(b.genes)
            if rng.random() < crossover and design.slots > 1:
                cut = int(rng.integers(1, design.slots))
                ga, gb = ga[:cut] + gb[cut:], gb[:cut] + ga[cut:]
            for child in (ga, gb):
                for k in range(design.slots):
                    if rng.random() < pm:
                        child[k] = (
                            -1 if rng.random() < 0.25 else int(rng.integers(len(design.alleles)))
                        )
                if rng.random() < swap and design.slots > 1:
                    i, j = rng.choice(design.slots, 2, replace=False)
                    child[i], child[j] = child[j], child[i]
                children.append(tuple(child))
        scored = [design.evaluate(g) for g in children[:population]]
        top = min(scored, key=_key)
        if _better(top, best):
            best, still = top, 0
        else:
            still += 1
        history.append(best.objective)
        if still >= stall:
            break
    return OptimizationResult(best, history, design.evaluations, generation)


def _key(e: Evaluation):
    return (0, e.objective) if e.feasible else (1, e.violation)


def _tournament(scored, rng) -> Evaluation:
    i, j = rng.choice(len(scored), 2, replace=False)
    a, b = scored[i], scored[j]
    return a if _better(a, b) else b


def enumerate_designs(design: LaminateDesign) -> OptimizationResult:
    """Every stack of a design evaluated (the empty genes at the end of the string only:
    each laminate once): its best (``best``)."""
    best = None
    seen = set()
    for count in range(1, design.slots + 1):
        for genes in itertools.product(range(len(design.alleles)), repeat=count):
            full = tuple(genes) + (-1,) * (design.slots - count)
            key = tuple(design.plies(full))
            if key in seen:
                continue
            seen.add(key)
            e = design.evaluate(full)
            if best is None or _better(e, best):
                best = e
    return OptimizationResult(best, [best.objective], design.evaluations, 0)
