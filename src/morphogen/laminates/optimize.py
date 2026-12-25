"""The choice of the plies of a laminate and of their stacking by a genetic algorithm, and by
integer programming.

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

over the modes that the resultants load, every number of half-waves ``m`` and ``n``
(:func:`whitney_buckling`). With ``u = (m pi/a)^2`` and ``v = (n pi/b)^2`` the load factor
is ``v h(u/v)``, ``h(r) = (D11 r^2 + 2 (D12 + 2 D66) r + D22) / -(Nx r + Ny)``, least at a
ratio ``r*`` (a root of a quadratic, or the limit ``r -> 0``). At a given ``n`` it is a
convex quadratic in ``u`` over a linear function of it, so it falls and then rises with
``m``: least at one of the integers next to ``n (a/b) sqrt(r*)``. And no mode of ``n``
half-waves or more is below ``(n pi/b)^2 min h``: the scan over ``n`` stops where that
passes the least load factor found, or the scan over ``m`` (``x`` and ``y`` exchanged),
whichever ends first. The critical modes of long and wide panels, of many half-waves, are
found so. ``buckling="ritz"`` takes the panel of :mod:`morphogen.homogenization.panels`
instead, its coupling and transverse shear included, its edges any.

:func:`milp_laminate` proves the best stack by integer programming (Haftka & Walsh 1992;
Nagendra, Haftka & Gürdal 1992). The plies close up towards the outer face, so a symmetric
stack is a path from its mid-plane outwards: the binary ``x[u, j]`` lays the allele ``j``
from the height ``u`` (in plies, or in a common divisor of their thicknesses where the
bending stiffness counts), and the height of every ply is then known. ``A``, ``D``, the
mass, the thickness, the cost and the numbers of plies are linear in ``x``, and so are
Whitney's buckling (a row per mode, ``lambda <= pi^2 (D11 ... ) / -(Nx ... )``: the modes
``m, n <= 8`` to start with, and the critical mode of an optimum where the rows lack it,
the program then solved again) and the rules (contiguity across the mid-plane, where the
innermost plies double, included). An
unsymmetric stack is laid from its lower face, one path for each total thickness (its
mid-plane at half of it). The constraints that are not linear in ``x`` (the strength of the
load cases, the moduli of the membrane, ``buckling="ritz"``) are checked on each optimum
by :meth:`LaminateDesign.evaluate`; an optimum that fails is cut off, with every stack of
the same plies where the failure does not depend on their order, and the program solved
again: the first stack that passes is the best. HiGHS solves the programs
(:func:`scipy.optimize.milp`). Its tolerances are absolute, so every row of quantities that have
a unit is divided by its largest coefficient, and the bending stiffnesses and the load factor
are counted in units of the design's own: the optimum does not depend on the units of the
plies, the panel and the loads. The binaries of the plies of the papers are the arcs of the
path, their buckling and contiguity the rows above; not among the constraints are the
limits of Nagendra, Haftka & Gürdal on the strains of the plies (the strength of a load
case is that of the failure criteria of the plies), nor is Haftka & Walsh's choice, among
the thinnest stacks, of the one of largest buckling load (a second program, the largest
buckling load at that number of plies, gives it).
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from morphogen._utils import as_integer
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
class MILPReport:
    """What the integer programs of :func:`milp_laminate` proved. ``status``: ``"optimal"``
    (no stack of the design is better than the one found), ``"infeasible"`` (no stack meets
    its rules and constraints), ``"cut limit"`` or ``"time limit"`` (the best stack found,
    not proven), ``"failed"`` (a program that HiGHS did not solve, as its ``message`` tells:
    nothing is proven); ``bound``: the smallest objective that a stack meeting the constraints
    may reach (the dual bound of the last program), ``gap``: the objective found less the bound,
    relative; ``solves``, ``cuts``, ``nodes``: the programs solved, the stacks and the sets of
    plies cut off, the nodes of branch and bound; ``modes``: the modes of Whitney's buckling
    added to the rows of ``m, n <= 8``, the critical modes of optima that they lacked;
    ``variables`` and ``frames`` (the total thicknesses of an unsymmetric stack, one path
    each) of the program; ``log``: what each program gave (its status, objective and bound,
    the stack and its evaluation, the cut or the modes ``(case, m, n)`` added)."""

    status: str
    bound: float
    gap: float
    solves: int = 0
    cuts: int = 0
    nodes: int = 0
    modes: int = 0
    variables: int = 0
    frames: int = 1
    log: list = field(default_factory=list)
    message: str = ""

    @property
    def proven(self) -> bool:
        """Whether the stack is proven the best (or the design without a stack)."""
        return self.status in ("optimal", "infeasible")


@dataclass
class OptimizationResult:
    """The best stack found (``best``, an :class:`Evaluation`), the best objective of each
    generation (``history``), the number of stacks evaluated and of generations; for
    :func:`milp_laminate`, what its integer programs proved (``solver``, a
    :class:`MILPReport`)."""

    best: Evaluation
    history: list
    evaluations: int
    generations: int
    solver: MILPReport | None = None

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


def whitney_buckling(laminate: Laminate, a: float, b: float, N,
                     modes: int | None = None) -> float:  # fmt: skip
    """The smallest load factor of a simply supported panel ``a x b`` under ``N`` (``Nx``,
    ``Ny``; negative in compression), its terms ``D16`` and ``D26`` left out (see the
    module), over every mode ``(m, n)``, or over ``m, n <= modes`` only; ``inf`` if nothing
    compresses it."""
    return _whitney(laminate.D, a, b, N, modes)[0]


def _whitney(d, a: float, b: float, N, modes: int | None = None) -> tuple[float, int, int]:
    """Whitney's load factor of the bending stiffness ``d`` on the panel ``a x b`` under
    ``N`` and its critical mode ``(m, n)`` (see the module; ``(inf, 0, 0)`` if nothing
    compresses the panel). Exact over every mode, or over ``m, n <= modes``."""
    d11, d22, d3 = float(d[0, 0]), float(d[1, 1]), float(d[0, 1] + 2 * d[2, 2])
    nx, ny = float(N[0]), float(N[1])
    best, mode = math.inf, (0, 0)

    def factor(m: int, n: int) -> float:
        alpha, beta = m * math.pi / a, n * math.pi / b
        load = -(nx * alpha**2 + ny * beta**2)
        if load <= 0.0:
            return math.inf
        return (d11 * alpha**4 + 2 * d3 * alpha**2 * beta**2 + d22 * beta**4) / load

    if modes is not None:  # the modes m, n <= modes
        for m in range(1, int(modes) + 1):
            for n in range(1, int(modes) + 1):
                value = factor(m, n)
                if value < best:
                    best, mode = value, (m, n)
        return best, *mode
    px, py = -nx, -ny
    if px <= 0.0 and py <= 0.0:
        return best, *mode
    if not (d11 > 0.0 and d22 > 0.0 and d3 > -math.sqrt(d11 * d22)):
        raise ValueError("Whitney's buckling needs D11 > 0, D22 > 0 and D12 + 2 D66 > "
                         "-sqrt(D11 D22), as a positive definite D has")  # fmt: skip
    # two scans, over n (m chosen) and over m (n chosen, the roles of x and y swapped): the
    # one that ends first proves the least load factor
    scans = []
    for swapped in (False, True):
        c11, c22, qx, qy, along, across = (
            (d22, d11, py, px, b, a) if swapped else (d11, d22, px, py, a, b))  # fmt: skip
        r, low = _whitney_ratio(c11, c22, d3, qx, qy)
        scans.append((swapped, along / across * math.sqrt(r), across,
                      low if math.isfinite(low) else 0.0))  # fmt: skip
    k = 0
    while True:
        k += 1
        for swapped, slope, across, low in scans:
            if (k * math.pi / across) ** 2 * low * (1.0 - 1e-12) >= best:
                return best, *mode  # every mode of k half-waves or more is above the best
            centre = round(k * slope)
            for j in (centre - 1, centre, centre + 1):
                if j >= 1:
                    m, n = (k, j) if swapped else (j, k)
                    value = factor(m, n)
                    if value < best:
                        best, mode = value, (m, n)


def _whitney_ratio(d11: float, d22: float, d3: float, px: float,
                   py: float) -> tuple[float, float]:  # fmt: skip
    """The ratio ``r = u / v`` at which ``h(r) = (d11 r^2 + 2 d3 r + d22) / (px r + py)`` is
    least over ``r > 0`` and ``px r + py > 0``, and that least value: a root of ``d11 px r^2
    + 2 d11 py r + 2 d3 py - d22 px``, or ``r = 0`` and the limit ``d22 / py`` there (``h``
    grows towards ``px r + py = 0`` and, with ``px > 0``, as ``r`` grows)."""
    best_r, best_h = 0.0, (d22 / py if py > 0.0 else math.inf)
    c2, c1, c0 = d11 * px, 2.0 * d11 * py, 2.0 * d3 * py - d22 * px
    roots: tuple = ()
    if c2 == 0.0:
        roots = (-c0 / c1,) if c1 != 0.0 else ()
    elif c1 * c1 - 4.0 * c2 * c0 >= 0.0:
        q = -0.5 * (c1 + math.copysign(math.sqrt(c1 * c1 - 4.0 * c2 * c0), c1))
        roots = (q / c2, c0 / q) if q != 0.0 else ()
    for r in roots:
        load = px * r + py
        if r > 0.0 and load > 0.0:
            h = (d11 * r * r + 2.0 * d3 * r + d22) / load
            if h < best_h:
                best_r, best_h = r, h
    return best_r, best_h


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
        self.slots = as_integer(slots, "slots")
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
                    violation += abs(1.0 - values[key] / low) if low else 1.0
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


# -- integer programming --------------------------------------------------------------------

#: The membrane moduli among the smallest stiffnesses of a design (not linear in the plies)
_MEMBRANE = ("Ex", "Ey", "Gxy", "nuxy", "nuyx")
#: The components of ``A`` and ``D`` by their names
_COMPONENTS = {"11": (0, 0), "22": (1, 1), "12": (0, 1), "16": (0, 2), "26": (1, 2), "66": (2, 2)}
#: The relative margin by which a failure that does not depend on the order of the plies
#: must miss for every stack of the same plies to be cut off with it
_MARGIN = 1e-9
#: The most variables of a program
_MAX_VARIABLES = 200_000
#: The bending stiffness of an isotropic plate (``D12 + 2 D66 = D11 = D22``): its critical
#: mode starts a load case none of whose modes ``m, n <= 8`` loads the panel
_ISOTROPIC = np.diag([1.0, 1.0, 0.5])


def _common_unit(thicknesses, denominator: int = 1000) -> tuple[float, list[int]]:
    """The largest thickness of which every thickness is a multiple (within ``1e-9``), and
    the multiples."""
    ref = min(thicknesses)
    ratios = [Fraction(t / ref).limit_denominator(denominator) for t in thicknesses]
    for t, r in zip(thicknesses, ratios, strict=True):
        if abs(float(r) * ref - t) > 1e-9 * t:
            raise ValueError(
                "the integer program needs plies whose thicknesses are multiples of one "
                f"thickness: {t:g} and {ref:g} are not"
            )
    common = math.lcm(*(r.denominator for r in ratios))
    counts = [r.numerator * (common // r.denominator) for r in ratios]
    g = math.gcd(*counts)
    return ref * g / common, [c // g for c in counts]


class _Program:
    """The integer program of a design (see :func:`milp_laminate`): its binary arcs
    ``(frame, height, allele)``, the paths of its stacks, its rows and its cuts."""

    def __init__(self, design: LaminateDesign) -> None:
        self.design = d = design
        rules = d.rules
        options = d.options
        self.symmetric = bool(rules.symmetric)
        mult = self.mult = 2 if self.symmetric else 1
        alleles = [(i, a if isinstance(a, tuple) else (a,)) for i, a in d.alleles]
        self.alleles = alleles
        kinds: dict[tuple[int, float], int] = {}  # the plies as the evaluation tells them apart
        for i, angles in alleles:
            for a in angles:
                kinds.setdefault((i, float(a)), len(kinds))
        self.kinds = list(kinds)
        # what is linear in the plies
        factor = d.buckling_factor
        whitney = d.buckling == "whitney"
        self.linear_objective = d.objective in ("mass", "thickness", "cost") or (
            d.objective == "buckling" and whitney
        )
        guide = d.objective == "buckling"  # Whitney's load factor: the objective, or a guide
        bounded = d.panel is not None and whitney and factor is not None and factor > 0.0
        components = {}
        for key, low in d.stiffness.items():
            if key in _MEMBRANE:
                continue
            if len(key) != 3 or key[0] not in "AD" or key[1:] not in _COMPONENTS:
                names = sorted([*_MEMBRANE, *(p + k for p in "AD" for k in _COMPONENTS)])
                raise ValueError(f"stiffness: {key!r} not among {names}")
            components[key] = float(low)
        if d.objective == "cost" and any(o.ply.cost is None for o in options):
            raise ValueError("objective 'cost': give the cost of every ply")
        # heights in plies, or in a common divisor of the thicknesses where D counts
        heights = bounded or any(key[0] == "D" for key in components) or (guide and whitney)
        self.unit, m = 0.0, [1] * len(options)
        if heights or guide:
            try:
                self.unit, m = _common_unit([o.ply.thickness for o in options])
                heights = True
            except ValueError:
                if heights:
                    raise
                guide = False  # Ritz's buckling: no guide then
        self.m = m
        n = self.n = [len(angles) for _, angles in alleles]
        height = self.height = [n[j] * m[i] for j, (i, _) in enumerate(alleles)]
        laid = [[kinds[(i, float(a))] for a in angles] for i, angles in alleles]
        # the heights that a stack may reach within its slots and plies
        slots = d.slots
        most = slots * max(n)
        if rules.max_plies is not None:
            most = min(most, rules.max_plies // mult)
        self.most = most
        top = most * max(m)
        far = slots + most + 1
        arcs_to = np.full(top + 1, far, dtype=np.int64)
        plies_to = arcs_to.copy()
        arcs_to[0] = plies_to[0] = 0
        for v in range(top + 1):
            if arcs_to[v] >= slots:
                continue
            for j in range(len(alleles)):
                w = v + height[j]
                if w <= top and plies_to[v] + n[j] <= most:
                    arcs_to[w] = min(arcs_to[w], arcs_to[v] + 1)
                    plies_to[w] = min(plies_to[w], plies_to[v] + n[j])
        reach = [v for v in range(top + 1) if arcs_to[v] < far]
        # one frame, its stack from the mid-plane (symmetric) or from the lower face, its
        # end free; unsymmetric with D: a frame per total thickness, D about its middle
        self.frames = [None] if self.symmetric or not heights else [h for h in reach if h]
        oriented = [not o.ply.isotropic_in_plane for o in options]
        outer = set() if rules.outer_angles is None else {float(a) for a in rules.outer_angles}
        banned = {j for j, (i, angles) in enumerate(alleles) if rules.outer_angles is not None
                  and oriented[i] and float(angles[0]) not in outer}  # fmt: skip
        arcs = []
        for f, h in enumerate(self.frames):
            for v in reach:
                if h is not None and v >= h:
                    break
                for j in range(len(alleles)):
                    w = v + height[j]
                    if arcs_to[v] >= slots or plies_to[v] + n[j] > most:
                        continue
                    if h is None:
                        if w > top:
                            continue
                    else:
                        rest = h - w
                        if (rest < 0 or arcs_to[rest] >= far
                                or arcs_to[v] + 1 + arcs_to[rest] > slots
                                or plies_to[v] + n[j] + plies_to[rest] > most):  # fmt: skip
                            continue
                    if not self.symmetric and v == 0 and j in banned:
                        continue  # the lower face is the outer one
                    arcs.append((f, v, j))
        if not arcs:
            raise ValueError("the design has no stack of plies within its slots and rules")
        self.arcs = arcs
        size = len(arcs)
        if size > _MAX_VARIABLES:
            raise ValueError(f"the integer program would have {size} variables; use "
                             "optimize_laminate, or plies of fewer thicknesses")  # fmt: skip
        # the plies of each arc: (kind, the height of its lower face)
        self.plies = []
        for _, v, j in arcs:
            i, mm = alleles[j][0], m[alleles[j][0]]
            if self.symmetric:
                self.plies.append([(laid[j][r], v + height[j] - (r + 1) * mm) for r in range(n[j])])
            else:
                self.plies.append([(laid[j][r], v + r * mm) for r in range(n[j])])
        qbar = [options[i].ply.Qbar(a) for i, a in self.kinds]
        thick = [options[i].ply.thickness for i, _ in self.kinds]
        a_arc = np.array([mult * sum(qbar[k] * thick[k] for k, _ in p) for p in self.plies])
        d_arc = np.zeros((size, 3, 3))
        if heights:
            tau = self.unit
            for k, ((f, _, j), p) in enumerate(zip(arcs, self.plies, strict=True)):
                mm = m[alleles[j][0]]
                h = self.frames[f]
                for kind, u in p:
                    if self.symmetric:
                        d_arc[k] += 2.0 / 3.0 * qbar[kind] * tau**3 * ((u + mm) ** 3 - u**3)
                    else:
                        z = u - 0.5 * h
                        d_arc[k] += qbar[kind] * tau**3 * ((z + mm) ** 3 - z**3) / 3.0
        # the paths: in and out of every node of every frame, their ends
        self.out_arcs: dict[tuple[int, int], list[int]] = {}
        self.in_arcs: dict[tuple[int, int], list[int]] = {}
        for k, (f, v, j) in enumerate(arcs):
            self.out_arcs.setdefault((f, v), []).append(k)
            self.in_arcs.setdefault((f, v + height[j]), []).append(k)
        ends = [key for key in self.in_arcs if self.frames[key[0]] in (None, key[1])]
        self.end_col = {key: size + e for e, key in enumerate(ends)}
        self.columns = size + len(ends)
        self.t_col = None
        # the rows
        self.rows: list[tuple[dict, float, float]] = []
        add = self._add
        add({k: 1.0 for k, (_, v, _) in enumerate(arcs) if v == 0}, 1.0, 1.0)
        for key in sorted(set(self.in_arcs) | {(f, v) for (f, v) in self.out_arcs if v > 0}):
            coefs = dict.fromkeys(self.in_arcs.get(key, ()), 1.0)
            for k in self.out_arcs.get(key, ()):
                coefs[k] = coefs.get(k, 0.0) - 1.0
            if key in self.end_col:
                coefs[self.end_col[key]] = -1.0
            add(coefs, 0.0, 0.0)
        add(dict.fromkeys(range(size), 1.0), -np.inf, slots)
        add({k: mult * n[j] for k, (_, _, j) in enumerate(arcs)}, rules.min_plies,
            np.inf if rules.max_plies is None else rules.max_plies)  # fmt: skip
        if rules.balanced:
            for row in (0, 1):  # A16 = A26 = 0
                coefs = dict(enumerate(a_arc[:, row, 2]))
                if np.abs(a_arc[:, row, 2]).max() > 1e-12 * np.abs(a_arc[:, 0, 0]).max():
                    add(coefs, 0.0, 0.0)
        for angle, share in (rules.min_share or {}).items():
            per = [sum((float(a) == float(angle)) - share for a in angles if oriented[i])
                   for i, angles in alleles]  # fmt: skip
            coefs = {k: per[j] for k, (_, _, j) in enumerate(arcs) if per[j]}
            if coefs:
                add(coefs, 0.0, np.inf)
        if self.symmetric and banned:  # the outer ply: another allele laid on it
            for k, (f, v, j) in enumerate(arcs):
                if j in banned:
                    coefs = {k: 1.0}
                    for k2 in self.out_arcs.get((f, v + height[j]), ()):
                        coefs[k2] = -1.0
                    add(coefs, -np.inf, 0.0)
        rank = [{"outer": 0, "any": 1, "inner": 2}[options[i].position] for i, _ in alleles]
        if any(r != 1 for r in rank):  # outer alleles, then any, then inner ones
            for key in self.in_arcs:
                inward, outward = self.in_arcs[key], self.out_arcs.get(key, [])
                earlier, later = (outward, inward) if self.symmetric else (inward, outward)
                for high in (1, 2):
                    for low in range(high):
                        coefs = {k: 1.0 for k in earlier if rank[arcs[k][2]] == high}
                        more = {k: 1.0 for k in later if rank[arcs[k][2]] == low}
                        if coefs and more:
                            add({**coefs, **more}, -np.inf, 1.0, scale=False)
        self.laid: list[dict[tuple[int, int], dict[int, int]]] = [{} for _ in self.frames]
        for k, ((f, _, _), p) in enumerate(zip(arcs, self.plies, strict=True)):
            for key in p:
                cell = self.laid[f].setdefault(key, {})
                cell[k] = cell.get(k, 0) + 1
        if rules.max_contiguous is not None:
            most_run = int(rules.max_contiguous)
            for f in range(len(self.frames)):
                laid_f = self.laid[f]
                for kind, u in list(laid_f):
                    step = m[self.kinds[kind][0]]
                    self._run(f, [(kind, u + q * step) for q in range(most_run + 1)], most_run)
                if self.symmetric:  # across the mid-plane, where the innermost plies double
                    for kind in range(len(self.kinds)):
                        step = m[self.kinds[kind][0]]
                        for p_ in range((most_run + 2) // 2, most_run + 1):
                            q_ = most_run + 1 - p_
                            cells = [(kind, q * step) for q in range(p_)]
                            cells += [(kind, q * step) for q in range(q_)]
                            self._run(f, cells, most_run)
        for key, low in components.items():
            i, j = _COMPONENTS[key[1:]]
            values = a_arc[:, i, j] if key[0] == "A" else d_arc[:, i, j]
            add(dict(enumerate(values)), low, np.inf)
        self.free: list[int] = []  # the continuous columns of any sign
        # Whitney's buckling: the load cases that compress the panel, the columns of D11, D22
        # and D12 + 2 D66, the modes held as rows (case, m, n)
        self.whitney, self.bounded, self.factor = whitney, bounded, factor
        self.compressed: dict[int, tuple[float, float]] = {}
        self.mode_cols: list[int] = []
        self.modes: set[tuple[int, int, int]] = set()
        if guide or bounded:
            for c_, case in enumerate(d.loads):
                nx, ny = case.factor * case.N[0], case.factor * case.N[1]
                if nx < 0.0 or ny < 0.0:
                    self.compressed[c_] = (nx, ny)
            if guide and not self.compressed and whitney:
                raise ValueError("the buckling objective: no load case compresses the panel")
            if self.compressed:  # D11, D22 and D12 + 2 D66 as columns: each mode a row of four
                cols = self.mode_cols = list(range(self.columns, self.columns + 3))
                self.columns += 3
                self.free += cols
                parts = np.array([d_arc[:, 0, 0], d_arc[:, 1, 1],
                                  d_arc[:, 0, 1] + 2.0 * d_arc[:, 2, 2]])  # fmt: skip
                # their unit, a thousandth of the largest stiffness that an arc gives, and that of
                # t, the least load factor of an isotropic plate of that stiffness: the values
                # that HiGHS compares with its tolerance of 1e-6 are of the order of a thousand
                self.stiffness = 1e-3 * float(np.abs(parts).max())
                self.load_factor = min(
                    _whitney(self.stiffness * _ISOTROPIC, d.panel[0], d.panel[1], load)[0]
                    for load in self.compressed.values())  # fmt: skip
                for col, values in zip(cols, parts / self.stiffness, strict=True):
                    add({col: -1.0, **dict(enumerate(values))}, 0.0, 0.0)
                if guide:
                    self.t_col = self.columns
                    self.columns += 1
                for c_, load in self.compressed.items():  # the modes m, n <= 8 to start with
                    held = [self.mode(c_, p, q) for p in range(1, 9) for q in range(1, 9)]
                    if not any(held):  # none loads the panel: an isotropic plate's critical
                        self.mode(c_, *_whitney(_ISOTROPIC, d.panel[0], d.panel[1], load)[1:])
        # the objective, its largest coefficient 1
        c = np.zeros(self.columns)
        if d.objective in ("mass", "thickness", "cost"):
            for k, (_, _, j) in enumerate(arcs):
                ply = options[alleles[j][0]].ply
                per = {"mass": ply.areal_mass, "thickness": ply.thickness,
                       "cost": (ply.cost or 0.0) * ply.areal_mass}[d.objective]  # fmt: skip
                c[k] = mult * n[j] * per
        elif self.t_col is not None:
            c[self.t_col] = -self.load_factor
        self.scale = float(np.abs(c).max()) or 1.0
        self.c = c / self.scale
        self.count_col: dict[tuple[int, int], int] = {}
        # what the order of the plies leaves unchanged
        loaded = [x for x in d.loads if any(x.N) or any(x.M)]
        self.strength_by_counts = all(
            x.held or (self.symmetric and x.failure == "first" and not any(x.M)) for x in loaded
        )
        self.objective_by_counts = d.objective == "strength" and self.strength_by_counts

    # -- rows ------------------------------------------------------------------------------

    def _add(self, coefs: dict, low: float, high: float, scale: bool = True) -> None:
        coefs = {k: float(x) for k, x in coefs.items() if x != 0.0}
        if not coefs:
            return
        s = max(abs(x) for x in coefs.values()) if scale else 1.0
        self.rows.append(({k: x / s for k, x in coefs.items()}, low / s, high / s))

    def mode(self, case: int, m: int, n: int) -> bool:
        """The rows of Whitney's mode ``(m, n)`` of the load case ``case``: its load factor
        at least ``t`` (the buckling objective) and at least the smallest one allowed. False
        if the mode does not load the panel or its rows are held already."""
        if (case, m, n) in self.modes:
            return False
        nx, ny = self.compressed[case]
        a, b = self.design.panel[0], self.design.panel[1]
        alpha, beta = m * math.pi / a, n * math.pi / b
        load = -(nx * alpha**2 + ny * beta**2)
        if load <= 0.0:
            return False
        weights = (alpha**4 / load, beta**4 / load, 2.0 * alpha**2 * beta**2 / load)
        row = {c: self.stiffness * w for c, w in zip(self.mode_cols, weights, strict=True)}
        if self.t_col is not None:
            self._add({self.t_col: -self.load_factor, **row}, 0.0, np.inf)
        if self.bounded:
            self._add(row, self.factor, np.inf)
        self.modes.add((case, m, n))
        return True

    def critical(self, e: Evaluation) -> list[tuple[int, int, int]]:
        """The rows of the critical modes of Whitney (exact: :func:`whitney_buckling`) that the
        evaluated stack ``e`` needs and the program lacks, added: with the buckling objective,
        that of its least load factor (the program's ``t`` is then the load factor of the
        stack); with a smallest load factor allowed, those of the load cases below it. The
        modes added, ``(case, m, n)``."""
        if not (self.whitney and self.mode_cols) or e.laminate is None:
            return []
        a, b = self.design.panel[0], self.design.panel[1]
        found = {c: _whitney(e.laminate.D, a, b, load) for c, load in self.compressed.items()}
        need = [min(found, key=lambda c: found[c][0])] if self.t_col is not None else []
        if self.bounded:
            need += [c for c, (value, _, _) in found.items() if value < self.factor]
        return [(c, *found[c][1:]) for c in need if self.mode(c, *found[c][1:])]

    def _run(self, f: int, cells, most: int) -> None:
        """At most ``most`` of the plies of ``cells`` (kind, height) laid in frame ``f``."""
        coefs: dict[int, float] = {}
        for cell in cells:
            if cell not in self.laid[f]:
                return  # one of them cannot be laid: the run cannot be whole
            for k, count in self.laid[f][cell].items():
                coefs[k] = coefs.get(k, 0.0) + count
        self._add(coefs, -np.inf, most, scale=False)

    def _counts(self) -> None:
        """The binaries ``w[kind, count]`` of the number of plies of each kind."""
        if self.count_col:
            return
        for kind in range(len(self.kinds)):
            share = max(sum(1 for x, _ in p if x == kind) for p in self.plies)
            for count in range(min(self.most, self.design.slots * share) + 1):
                self.count_col[(kind, count)] = self.columns
                self.columns += 1
        self.c = np.concatenate([self.c, np.zeros(self.columns - self.c.size)])
        for kind in range(len(self.kinds)):
            cols = {col: 1.0 for (x, _), col in self.count_col.items() if x == kind}
            self._add(cols, 1.0, 1.0, scale=False)
            coefs = {col: float(count) for (x, count), col in self.count_col.items() if x == kind}
            for k, p in enumerate(self.plies):
                here = sum(1 for x, _ in p if x == kind)
                if here:
                    coefs[k] = -float(here)
            self._add(coefs, 0.0, 0.0, scale=False)

    # -- solutions and cuts ----------------------------------------------------------------

    def solve(self, gap: float, time_limit: float | None) -> dict:
        from scipy import sparse
        from scipy.optimize import Bounds, LinearConstraint, milp

        rr, cc, vv, lo, hi = [], [], [], [], []
        for r, (coefs, low, high) in enumerate(self.rows):
            rr.extend([r] * len(coefs))
            cc.extend(coefs)
            vv.extend(coefs.values())
            lo.append(low)
            hi.append(high)
        matrix = sparse.csr_array((vv, (rr, cc)), shape=(len(self.rows), self.columns))
        integrality = np.zeros(self.columns)
        integrality[: len(self.arcs)] = 1
        for col in self.count_col.values():
            integrality[col] = 1
        lower, upper = np.zeros(self.columns), np.ones(self.columns)
        if self.t_col is not None:
            upper[self.t_col] = np.inf
        lower[self.free], upper[self.free] = -np.inf, np.inf
        options = {"mip_rel_gap": float(gap), "mip_abs_gap": float(gap)}
        if time_limit is not None:
            options["time_limit"] = float(time_limit)
        with warnings.catch_warnings():  # mip_abs_gap, passed to HiGHS as it is
            warnings.filterwarnings("ignore", "Unrecognized options", RuntimeWarning)
            res = milp(self.c, integrality=integrality, bounds=Bounds(lower, upper),
                       constraints=LinearConstraint(matrix, lo, hi), options=options)  # fmt: skip
        names = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded"}
        status = names.get(res.status, "failed")
        if "Model error" in str(res.message):  # refused by HiGHS: SciPy's status is 2 as well
            status = "failed"
        fun = getattr(res, "fun", None)
        bound = getattr(res, "mip_dual_bound", None)
        return {
            "status": status,
            "x": None if res.x is None else np.asarray(res.x),
            "objective": math.nan if fun is None else float(fun) * self.scale,
            "bound": math.nan if bound is None else float(bound) * self.scale,
            "gap": math.nan if getattr(res, "mip_gap", None) is None else float(res.mip_gap),
            "nodes": int(getattr(res, "mip_node_count", 0) or 0),
            "message": str(res.message),
        }

    def genes(self, x) -> tuple[tuple, list[int]]:
        """The genes of a solution (from the outer face, the empty ones last) and its path."""
        on = [k for k in range(len(self.arcs)) if x[k] > 0.5]
        start = {(self.arcs[k][0], self.arcs[k][1]): k for k in on}
        first = [k for k in on if self.arcs[k][1] == 0]
        if len(first) != 1:
            raise RuntimeError("the integer program gave no stack")
        f, v, path = self.arcs[first[0]][0], 0, []
        while (f, v) in start:
            k = start[(f, v)]
            path.append(k)
            v += self.height[self.arcs[k][2]]
        if len(path) != len(on):
            raise RuntimeError("the integer program gave plies off its stack")
        alleles = [self.arcs[k][2] for k in path]
        if self.symmetric:
            alleles = alleles[::-1]
        return tuple(alleles) + (-1,) * (self.design.slots - len(alleles)), path

    def cut(self, e: Evaluation, path: list[int], exhaustive: bool) -> str:
        """Cut off the stack of ``path``, or every stack of its plies where its failure, or
        its objective in a search of every stack, does not depend on their order."""
        counts = self._by_counts(e) if not e.feasible else exhaustive and self.objective_by_counts
        if counts:
            self._counts()
            have: dict[int, int] = {}
            for k in path:
                for kind, _ in self.plies[k]:
                    have[kind] = have.get(kind, 0) + 1
            cols = {self.count_col[(x, have.get(x, 0))]: 1.0 for x in range(len(self.kinds))}
            self._add(cols, -np.inf, len(cols) - 1.0, scale=False)
            return "plies"
        f = self.arcs[path[0]][0]
        cells = [cell for k in path for cell in self.plies[k]]
        coefs: dict[int, float] = {}
        for cell in cells:
            for k, count in self.laid[f][cell].items():
                coefs[k] = coefs.get(k, 0.0) + count
        if self.frames[f] is None:  # the stacks that go on beyond it are other stacks
            end = self.arcs[path[-1]][1] + self.height[self.arcs[path[-1]][2]]
            for k in self.out_arcs.get((f, end), ()):
                coefs[k] = coefs.get(k, 0.0) - 1.0
        self._add(coefs, -np.inf, len(cells) - 1.0, scale=False)
        return "stack"

    def _by_counts(self, e: Evaluation) -> bool:
        """Whether a stack fails a constraint that does not depend on the order of its
        plies (clearly: by more than round-off)."""
        d, lam, details = self.design, e.laminate, e.details
        if lam is None:
            return False
        rules = d.rules
        n = len(lam)
        if n < rules.min_plies or (rules.max_plies is not None and n > rules.max_plies):
            return True
        if self.strength_by_counts and details.get("strength", math.inf) < 1.0 - _MARGIN:
            return True
        for key, low in d.stiffness.items():
            if (key in _MEMBRANE and self.symmetric) or key[0] == "A":
                value = details.get(key)
                if value is not None and value < low - _MARGIN * abs(low):
                    return True
        if rules.balanced:
            a = lam.A
            if max(abs(a[0, 2]), abs(a[1, 2])) > 1e-6 * abs(a[0, 0]):
                return True
        oriented = [a for i, a in d.plies(e.genes) if not d.options[i].ply.isotropic_in_plane]
        for angle, share in (rules.min_share or {}).items():
            if oriented and sum(1 for a in oriented if a == float(angle)) / len(oriented) < share:
                return True
        return False


def milp_laminate(design: LaminateDesign, *, cuts: int = 500, gap: float = 1e-9,
                  time_limit: float | None = None) -> OptimizationResult:  # fmt: skip
    """The best stack of a design by integer programming (Haftka & Walsh 1992; Nagendra,
    Haftka & Gürdal 1992; see the module): its stacks as paths of binary variables, its rules
    and its linear constraints as rows, solved by HiGHS (:func:`scipy.optimize.milp`) to the
    relative ``gap``, each program within ``time_limit`` seconds. The constraints that are not
    linear in the plies (the strength of the load cases, the moduli of the membrane, the
    buckling of ``buckling="ritz"``) are checked by evaluating each optimum
    (:meth:`LaminateDesign.evaluate`): one that fails is cut off, with the stacks of the same
    plies where its failure does not depend on their order, and the program solved again, at
    most ``cuts`` times. Whitney's buckling holds the rows of the modes ``m, n <= 8`` to start
    with; where the critical mode of an optimum (:func:`whitney_buckling`) is not among them
    and its load factor is the objective or falls below the smallest one allowed, its row is
    added and the program solved again, so the optimum's load factor is that of every mode. An
    objective that is not linear (a function, the strength, the buckling of ``"ritz"``) takes
    every stack that meets the linear rules in turn, the best kept. The result is that of
    :func:`optimize_laminate`: ``history`` the objectives of the stacks evaluated in turn,
    ``solver`` what the programs proved (:class:`MILPReport`)."""
    program = _Program(design)
    exhaustive = not program.linear_objective
    report = MILPReport("infeasible", math.inf, math.inf, variables=program.columns,
                        frames=len(program.frames))  # fmt: skip
    best: Evaluation | None = None
    history: list = []
    bound = math.inf
    while True:
        out = program.solve(gap, time_limit)
        report.solves += 1
        report.nodes += out["nodes"]
        report.message = out["message"]
        entry = {key: out[key] for key in ("status", "objective", "bound", "gap")}
        report.log.append(entry)
        if out["x"] is None:
            if out["status"] == "infeasible":
                status = "optimal" if exhaustive and best is not None and best.feasible else (
                    "infeasible")  # fmt: skip
            else:
                status = "time limit" if out["status"] == "limit" else out["status"]
                bound = out["bound"] if math.isfinite(out["bound"]) else -math.inf
            break
        genes, path = program.genes(out["x"])
        e = design.evaluate(genes)
        entry.update(genes=genes, evaluated=e.objective, violation=e.violation)
        history.append(e.objective)
        if best is None or _better(e, best):
            best = e
        added = program.critical(e)
        if added:  # its critical modes were not among the rows: solved again with them
            entry["modes"] = added
            report.modes += len(added)
            continue
        if not exhaustive and e.feasible:
            status = "optimal" if out["status"] == "optimal" else "time limit"
            bound = out["bound"]
            break
        if report.cuts >= cuts:
            status = "cut limit"
            bound = -math.inf if exhaustive else out["bound"]
            break
        entry["cut"] = program.cut(e, path, exhaustive)
        report.cuts += 1
    if best is None:
        best = Evaluation((-1,) * design.slots, None, math.inf, math.inf)
    if exhaustive:
        bound = best.objective if status == "optimal" else (
            math.inf if status == "infeasible" else -math.inf)  # fmt: skip
    report.status = status
    report.bound = bound
    if best.feasible and math.isfinite(bound):
        report.gap = max(0.0, best.objective - bound) / max(abs(best.objective), 1e-300)
    return OptimizationResult(best, history, len(history), 0, solver=report)
