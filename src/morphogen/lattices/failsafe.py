"""Fail-safe layouts: the pin-jointed truss of least volume that carries its loads whole and
after the loss of any one of its bars or joints (theory notes §464).

**The program.** The layouts of :mod:`~morphogen.lattices.layout` are linear programs: the
areas of the bars of a ground structure and, for each load case, axial forces in equilibrium
with the loads within the strengths of the bars. A damaged truss is one more case: the
same loads, the same areas, its own forces, zero in the bars that are lost (Stolpe 2019;
Fairclough, He, Asfaha & Rigby 2023)::

    min Σ L_i a_i,    B q^(c,d) = f^c,    -σ_C a_i <= q_i^(c,d) <= σ_T a_i,
                      q_i^(c,d) = 0 for the bars i lost in d

It stays linear, so that its least volume is the least of all the trusses of the ground
structure, with a proof: the virtual displacements of its states give a bound from below
(:meth:`FailSafeLayout.bound`). The truss is plastic, or its bars are fitted without
stress; its bars do not buckle, their strength in compression apart: the exact sizing of a frame
with its buckling is that of :mod:`~morphogen.lattices.sizing`, above this bound.

**Few states count.** The losses of bars that the truss does not have change nothing, and
most of the others are survived anyway. The program starts from the whole truss and few bars. Each
truss found is tried without each of its bars (its joints), by the load factor that the rest can
bear (:func:`load_factor`, a small linear program each); the states it does not survive
join the program, together with the bars that its virtual displacements call for (the member adding
of the layouts), until nothing more is added. Each program on the way is a relaxation of the full
one in its states: the last, whose truss survives every loss, is its solution.

**Its solution.** The states share nothing but the areas. An interior point method (Mehrotra 1992,
with the correctors of Gondzio 1996) that eliminates the forces and the displacements of each
state first is left with one dense system in the areas, ``Σ_s (W_s + C_sᵀ M_s⁻¹ C_s) Δa``,
``M_s`` the stiffness of a state: its work grows as the number of states only. Nothing rests on
its accuracy: the truss is tried after every loss, and the bound is worked out from the
virtual displacements alone. In the end the simplex method picks, if asked (``vertex``), a truss of
few bars among those of the same volume.

**What counts as a loss.** ``hits = "bars"``: each bar, one at a time, those that run close to it or
cross it untouched. Where a blow would take them together, the loss of the ``"joints"`` with
all their bars, or of everything within a distance of a point
(:func:`~morphogen.lattices.damage.zone_hits`), says more. The joints that are held or loaded are
not lost.

Typical use::

    from morphogen.lattices import failsafe_layout, force, ground_structure, pinned

    ground = ground_structure((8.0, 4.0), (8, 4))
    safe = failsafe_layout(
        ground, pinned({"plane": {"x": "min"}}), force({"point": [8, 2, 0]}, [0, -1.0, 0]),
        hits="bars",
    )
    safe.volume, safe.price          # its volume, and that over the whole truss alone
    safe.bound()                     # no truss of this ground structure is lighter
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.optimize import linprog

from morphogen.lattices.damage import Hit
from morphogen.lattices.layout import (
    THRESHOLD,
    TOLERANCE,
    GroundStructure,
    TrussLayout,
    _check_options,
    _fixed_dofs,
    _load_cases,
    _part_program,
    _strengths,
    _violated,
    truss_layout,
)
from morphogen.settings import without_blas_threads

#: The losses by name
LOSSES = ("bars", "joints")
#: What a load factor may lack of 1 (the tolerance of the linear programs)
SLACK = 1e-5
#: The bars added to a program at most, over those it has
GROWTH = 0.5
#: The load factors are counted up to this one
ENOUGH = 10.0
#: The areas below this fraction of the largest bear nothing
SMALL = 1e-9
#: The relative gap and infeasibility at which the interior point stops, and those with which
#: its result still counts where rounding keeps it from them
GAP = 1e-8
NEAR = 1e-6
#: The steps of the interior point at most, and the centrality correctors of each
STEPS = 120
CORRECTORS = 3
#: The dense blocks of the states gathered at once (numbers)
BLOCK = 2**25


def load_factor(
    ground: GroundStructure, areas, fixed, load, *, tension=1.0, compression=None, lost=None,
    ceiling: float = ENOUGH,
) -> float:  # fmt: skip
    """The largest factor on the nodal forces ``load`` (n x d) that the pin-jointed truss of
    ``areas`` bears (its plastic collapse load, at most ``ceiling``), ``fixed`` its held
    degrees of freedom (a mask n x d), without the bars ``lost`` (a mask): a linear program
    in the forces of its bars."""
    t, c = _strengths(tension, compression)
    a = np.asarray(areas, dtype=float)
    here = a > SMALL * a.max()
    bars = np.flatnonzero(here if lost is None else here & ~np.asarray(lost))
    f = np.asarray(load, dtype=float).ravel()
    d = ground.dimension
    free = np.flatnonzero(~np.asarray(fixed, dtype=bool).ravel())
    size = float(np.abs(f[free]).max(initial=0.0))
    if not size > 0:
        return float(ceiling)
    place = np.full(f.size, -1, dtype=np.int64)
    place[free] = np.arange(len(free))
    m = len(bars)
    e = ground.directions()[bars]
    first, second = ground.bars[bars].T
    rows = np.concatenate([d * first + k for k in range(d)] + [d * second + k for k in range(d)])
    values = np.concatenate([-e[:, k] for k in range(d)] + [e[:, k] for k in range(d)])
    rows, cols = place[rows], np.tile(np.arange(m), 2 * d)
    keep = rows >= 0
    at = np.flatnonzero(f[free])
    # B q - factor f = 0 (signs as in the layouts), in units of the largest force
    matrix = sp.csc_matrix(
        (
            np.r_[values[keep], -f[free][at] / size],
            (np.r_[rows[keep], at], np.r_[cols[keep], np.full(len(at), m)]),
        ),
        shape=(len(free), m + 1),
    )
    for presolve in (True, False):  # (presolve may call a program of tiny areas infeasible)
        res = linprog(
            np.r_[np.zeros(m), -1.0],
            A_eq=matrix,
            b_eq=np.zeros(len(free)),
            bounds=np.column_stack(
                [np.r_[-c * a[bars] / size, 0.0], np.r_[t * a[bars] / size, float(ceiling)]]
            ),
            method="highs-ds",
            options={"presolve": presolve},
        )
        if res.status == 0:
            break
    if res.status != 0:
        raise RuntimeError(f"load_factor: the linear program failed ({res.message})")
    return max(0.0, float(res.x[-1]))


def _interior(program, bars) -> dict | None:
    """The solution of a program of several states on ``bars`` by the interior point method of
    the module, as :meth:`_Program.solve` gives it with central duals; None when it does not
    converge (no truss of these bars bears the loads, or nearly none)."""
    length, strength, _, force = program.units
    t, c = program.tension / strength, program.compression / strength
    price = program.ground.lengths()[bars] / length
    b = program._equilibrium(bars).toarray()
    loads = program._rhs()
    k, n, m = len(loads), b.shape[0], len(bars)
    here = ~program.lost[:, bars]  # the bars of each state
    # the rows that the bars of a state can bear at all
    rows = (np.abs(b) @ here.T.astype(float) > 0).T
    if np.any(np.abs(np.where(rows, 0.0, loads)) > 0):
        return None
    on = here.astype(float)
    a = np.full(m, 4.0 * np.abs(loads).sum(axis=1).max() / min(t, c))
    q = np.zeros((k, m))
    u = np.zeros((k, n))
    zt, zc = t * a * on + (1 - on), c * a * on + (1 - on)
    xt = on * price / (here.sum(axis=0) * (t + c))
    xc = xt.copy()
    size_f, size_l = np.abs(loads).max(), np.abs(price).max()
    terms = 2 * int(here.sum())
    half = [np.flatnonzero(r) for r in rows]
    chunk = max(1, BLOCK // (n * m))

    def newton(rt, rc, ra, rq, rp, parts):
        """The step for the complementarities ``rt`` and ``rc`` (over ``z``)."""
        d, w, schur, blocks = parts
        gap = rq - rt + rc
        right = (t * rt + c * rc).sum(axis=0) - ra + (w * gap).sum(axis=0)
        h = []
        for s, (factor, cs) in enumerate(blocks):
            y = sla.solve_triangular(
                factor, (rp[s] - b @ (gap[s] * d[s]))[half[s]], lower=True, check_finite=False
            )
            h.append(y)
            right += y @ cs
        da = sla.cho_solve(schur, right, check_finite=False)
        du = np.zeros_like(u)
        for s, (factor, cs) in enumerate(blocks):
            du[s, half[s]] = sla.solve_triangular(
                factor, h[s] - cs @ da, lower=True, trans="T", check_finite=False
            )
        dq = (du @ b + gap) * d + w * da
        return da, dq, du

    best, still = (np.inf, a, q, u, 0.0), 0
    for _ in range(STEPS):
        ra = price - (t * xt + c * xc).sum(axis=0)
        rq = (u @ b) * on - xt + xc
        rp = (loads - q @ b.T) * rows
        primal, dual = float(price @ a), float(np.sum(loads * u))
        mu = float(np.sum(xt * zt + xc * zc, where=here)) / terms
        error = max(
            abs(primal - dual) / (1.0 + abs(primal)),
            np.abs(rp).max() / size_f,
            max(np.abs(ra).max(), np.abs(rq).max()) / size_l,
        )
        if error < 0.5 * best[0]:
            best, still = (error, a, q, u, primal), 0
        else:
            still += 1
        if error <= GAP or (still >= 5 and best[0] <= NEAR) or not np.isfinite(error):
            break
        wt, wc = xt / zt, xc / zc
        d = np.where(here, 1.0 / np.where(here, wt + wc, 1.0), 0.0)
        w = (wt * t - wc * c) * d  # c / D of the forces
        schur = np.zeros((m, m))
        schur[np.diag_indices(m)] = np.sum(wt * wc * (t + c) ** 2 * d, axis=0)
        blocks, stack = [], []
        try:
            for s in range(k):
                bs = b[half[s]]
                stiff = (bs * d[s]) @ bs.T
                stiff[np.diag_indices(len(bs))] *= 1.0 + 1e-13
                factor = sla.cholesky(stiff, lower=True, check_finite=False)
                cs = sla.solve_triangular(factor, bs * w[s], lower=True, check_finite=False)
                blocks.append((factor, cs))
                stack.append(cs)
                if len(stack) == chunk or s == k - 1:
                    every = np.vstack(stack)
                    schur += every.T @ every
                    stack = []
            schur[np.diag_indices(m)] *= 1.0 + 1e-13
            parts = (d, w, sla.cho_factor(schur, check_finite=False), blocks)
        except np.linalg.LinAlgError:
            break

        def step(rt, rc, ra=ra, rq=rq, rp=rp, parts=parts, wt=wt, wc=wc):
            da, dq, du = newton(rt, rc, ra, rq, rp, parts)
            dzt, dzc = (t * da - dq) * on, (c * da + dq) * on
            dxt, dxc = (rt - wt * dzt) * on, (rc - wc * dzc) * on
            return da, dq, du, dzt, dzc, dxt, dxc

        def reach(values, changes):
            least = 1.0
            for v, dv in zip(values, changes, strict=True):
                down = dv < 0
                if down.any():
                    least = min(least, float((-v[down] / dv[down]).min()))
            return least

        # the predictor, then the corrector (``z`` the slacks: no error of their own)
        da, dq, du, dzt, dzc, dxt, dxc = step(-xt * on, -xc * on)
        ap, ad = reach((zt, zc), (dzt, dzc)), reach((xt, xc), (dxt, dxc))
        ahead = np.sum(
            (xt + ad * dxt) * (zt + ap * dzt) + (xc + ad * dxc) * (zc + ap * dzc), where=here
        )
        sigma = min(1.0, (float(ahead) / terms / mu) ** 3)
        rt = (sigma * mu - dxt * dzt) / zt * on - xt
        rc = (sigma * mu - dxc * dzc) / zc * on - xc
        da, dq, du, dzt, dzc, dxt, dxc = step(rt, rc)
        ap, ad = reach((zt, zc), (dzt, dzc)), reach((xt, xc), (dxt, dxc))
        # Gondzio's correctors: the products that would stray are drawn back to the others
        for _ in range(CORRECTORS):
            far_p, far_d = min(1.0, 1.1 * ap + 0.1), min(1.0, 1.1 * ad + 0.1)
            goal = sigma * mu
            pull = []
            for x, z, dx, dz in ((xt, zt, dxt, dzt), (xc, zc, dxc, dzc)):
                v = (x + far_d * dx) * (z + far_p * dz)
                pull.append(np.maximum(np.clip(v, 0.1 * goal, 10 * goal) - v, -10 * goal) * on)
            nt, nc = rt + pull[0] / zt, rc + pull[1] / zc
            new = step(nt, nc)
            np_, nd = reach((zt, zc), new[3:5]), reach((xt, xc), new[5:7])
            if np_ + nd < ap + ad + 0.02:
                break
            rt, rc, ap, ad = nt, nc, np_, nd
            da, dq, du, dzt, dzc, dxt, dxc = new
        keep = min(0.9995, max(0.9, 1.0 - mu))
        ap, ad = min(1.0, keep * ap), min(1.0, keep * ad)
        if not max(ap, ad) > 1e-10 or not np.all(np.isfinite(da)):
            break
        a, q = a + ap * da, q + ap * dq
        zt, zc = zt + ap * dzt, zc + ap * dzc
        u, xt, xc = u + ad * du, xt + ad * dxt, xc + ad * dxc
    error, a, q, u, primal = best
    if error > NEAR:
        return None
    volume = length * force / strength
    return {
        "areas": a * (force / strength),
        "forces": q * force,
        "objective": primal * volume,
        "duals": u * volume / force,
    }


@dataclass
class FailSafeLayout:
    """The least-volume truss that survives each loss (:func:`failsafe_layout`): its
    ``layout`` (a :class:`~morphogen.lattices.layout.TrussLayout` whose cases are the
    ``pairs`` of a load case and a loss, None for the whole truss), the layout of least
    volume without any loss (``whole``), the ``hits`` tried on the final truss with the load
    ``factors`` it bears after each (hits x cases; at most :data:`ENOUGH`), and the
    ``history`` of the programs (states, volume, losses not survived)."""

    layout: TrussLayout
    whole: TrussLayout
    pairs: list
    hits: list
    factors: np.ndarray
    history: list
    converged: bool
    elapsed: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def volume(self) -> float:
        """The volume ``Σ L a`` of the truss."""
        return self.layout.volume

    @property
    def areas(self) -> np.ndarray:
        """The areas of the bars of the ground structure."""
        return self.layout.areas

    @property
    def price(self) -> float:
        """The volume over that of the lightest truss without any loss."""
        return self.volume / self.whole.volume

    def bound(self) -> float:
        """A lower bound of the volume of all the trusses of the ground structure that
        survive the losses, from the virtual displacements of the states of the program."""
        return self.layout.bound()

    def members(self, threshold: float = THRESHOLD) -> np.ndarray:
        """The bars of the truss (:meth:`.TrussLayout.members`)."""
        return self.layout.members(threshold)

    def structure(self, threshold: float = THRESHOLD, **options):
        """The truss as a lattice structure (:meth:`.TrussLayout.structure`)."""
        return self.layout.structure(threshold, **options)

    def governing(self) -> list[str]:
        """The names of the losses that entered the program."""
        return sorted({h.name for _, h in self.pairs if h is not None})

    def summary(self) -> dict:
        return {
            "volume": self.volume,
            "whole_volume": self.whole.volume,
            "price": self.price,
            "bound": self.bound(),
            "members": len(self.members()),
            "whole_members": len(self.whole.members()),
            "losses": len(self.hits),
            "governing_losses": len(self.governing()),
            "states": len(self.pairs),
            "least_factor": float(self.factors.min(initial=ENOUGH)),
            "whole_least_factor": self.metadata.get("whole_least_factor"),
            "programs": len(self.history),
            "converged": self.converged,
            "seconds": self.elapsed,
        }

    def plot(self, ax=None, **options):
        """The bars of the truss (:meth:`.TrussLayout.plot`)."""
        return self.layout.plot(ax, **options)


@without_blas_threads
def failsafe_layout(
    ground: GroundStructure,
    supports,
    loads,
    *,
    hits="bars",
    tension: float = 1.0,
    compression: float | None = None,
    tolerance: float = TOLERANCE,
    iterations: int = 200,
    method: str = "highs-ipm",
    vertex: bool = True,
    progress=None,
) -> FailSafeLayout:
    """The least-volume truss of a part that carries its ``loads`` whole and after each loss
    of ``hits`` (see the module): ``"bars"``, ``"joints"`` (all but those held or loaded)
    or a list of :class:`~morphogen.lattices.damage.Hit` (``struts``: indices of the bars of
    the ground structure); the other arguments as
    :func:`~morphogen.lattices.layout.truss_layout`; ``iterations`` programs at most;
    ``vertex``: a truss of few bars among those of the least volume, by the simplex method
    (the last program solved again, several times as long as the others), rather than the
    one in their middle; ``progress(message)`` hears of each program."""
    t0 = time.perf_counter()
    if ground.periodic:
        raise ValueError("failsafe_layout: a ground structure of a part, not of a cell")
    _check_options(method, tolerance, 1.0, iterations)
    t, c = _strengths(tension, compression)
    fixed = _fixed_dofs(ground, supports)
    cases = _load_cases(ground, loads)
    losses = _Losses(ground, fixed, cases, hits, t, c)
    whole = truss_layout(
        ground, fixed, cases, tension=t, compression=c, tolerance=tolerance, method=method
    )
    pairs: list = [(k, None) for k in range(len(cases))]
    active = whole.active.copy()
    found, factors = losses.tried(whole.areas, whole.forces, pairs)
    first = float(factors.min(initial=ENOUGH))
    history = [{"states": len(pairs), "bars": int(active.sum()), "volume": whole.volume,
                "violated": 0, "failing": losses.join(pairs, found, factors)}]  # fmt: skip
    converged = not history[0]["failing"] and whole.converged
    corner, calm = False, False  # (a vertex now; nothing more to add to the last program)
    layout = whole
    while not converged and len(history) < int(iterations):
        program = losses.program(pairs, method)
        solution, active = _solved(program, active, losses, pairs, central=not corner)
        bars = np.flatnonzero(active)
        areas, forces = np.zeros(ground.n_bars), np.zeros((len(pairs), ground.n_bars))
        areas[bars], forces[:, bars] = solution["areas"], solution["forces"]
        over = np.zeros(0, dtype=np.int64)
        if not corner:  # (the bars priced by the central duals)
            duals = solution["duals"]
            over, excess = _violated(program, duals, active, tolerance)
            most = max(10, int(GROWTH * len(bars)))
            active[over[np.argsort(-excess)[:most]]] = True
        solved = len(pairs)
        found, factors = losses.tried(areas, forces, pairs)
        failing = losses.join(pairs, found, factors)
        history.append({"states": solved, "bars": len(bars), "volume": solution["objective"],
                        "violated": len(over), "failing": failing})  # fmt: skip
        if progress is not None:
            progress(
                f"{solved} states, {len(bars)} bars: volume {solution['objective']:.6g}, "
                f"{len(over)} bars to add, {failing} states not survived"
            )
        calm = not failing and not len(over)
        converged = calm and (corner or not vertex)
        if converged or len(history) == int(iterations):
            layout = TrussLayout(
                ground=ground, areas=areas, forces=forces,
                volume=float(np.sum(ground.lengths() * areas)), tension=t, compression=c,
                displacements=program.displacements(duals), strains=None, loads=losses.forces(
                    pairs[:solved]), stresses=None, fixed=fixed, active=active, history=history,
                converged=converged, elapsed=time.perf_counter() - t0, lost=program.lost,
            )  # fmt: skip
            pairs = pairs[:solved]
        # a truss with few bars, a vertex of the program, once nothing more is added
        corner = calm and not corner
    if not converged:
        warnings.warn(
            f"failsafe_layout: {len(history)} programs left losses that the truss does not "
            "survive, or bars that would lighten it",
            RuntimeWarning,
            stacklevel=2,
        )
    return FailSafeLayout(
        layout=layout,
        whole=whole,
        pairs=pairs,
        hits=found,
        factors=factors,
        history=history,
        converged=bool(converged),
        elapsed=time.perf_counter() - t0,
        metadata={"losses": losses.kind, "whole_least_factor": first},
    )


class _Losses:
    """The losses that a layout must survive (``hits``), under its load ``cases``."""

    def __init__(self, ground, fixed, cases, hits, tension, compression):
        self.ground, self.fixed, self.cases = ground, fixed, cases
        self.tension, self.compression = tension, compression
        loaded = cases.any(axis=(0, 2))
        self.spared = loaded | fixed.any(axis=1)
        self.masks: dict = {}
        if isinstance(hits, str):
            if hits not in LOSSES:
                raise ValueError("hits: bars, joints, or a list of Hit")
            self.kind, self.hits = hits, []
            return
        self.kind, self.hits = "given", list(hits)
        for h in self.hits:
            if any(not 0 <= j < ground.n_nodes for j in h.joints) or any(
                not 0 <= b < ground.n_bars for b in h.struts
            ):
                raise ValueError(f"hits: {h.name}: indices of the ground structure")
            if loaded[list(h.joints)].any():
                raise ValueError(f"hits: {h.name}: a loaded joint is not lost")

    def mask(self, hit) -> np.ndarray:
        """The bars that a hit takes (None: none)."""
        if hit not in self.masks:
            out = np.zeros(self.ground.n_bars, dtype=bool)
            if hit is not None:
                out[list(hit.struts)] = True
                if hit.joints:
                    out |= np.isin(self.ground.bars, hit.joints).any(axis=1)
            self.masks[hit] = out
        return self.masks[hit]

    def touching(self, areas) -> list[Hit]:
        """The hits that take a bar of the truss."""
        here = np.flatnonzero(areas > THRESHOLD * areas.max())
        if self.kind == "bars":
            return [Hit((), (int(b),), f"bar {int(b)}") for b in here]
        if self.kind == "joints":
            joints = np.unique(self.ground.bars[here])
            return [Hit((int(j),), (), f"joint {int(j)}") for j in joints[~self.spared[joints]]]
        return [h for h in self.hits if self.mask(h)[here].any()]

    def tried(self, areas, forces, pairs) -> tuple[list, np.ndarray]:
        """The load factors after each loss that touches the truss (losses x cases); 1 at
        least where the forces of a state of the program do without the lost bars."""
        found = self.touching(areas)
        out = np.empty((len(found), len(self.cases)))
        size = np.abs(forces).max()
        case = np.array([k for k, _ in pairs])
        for i, h in enumerate(found):
            lost = self.mask(h)
            idle = ~(np.abs(forces[:, lost]) > 1e-9 * size).any(axis=1)
            for k, load in enumerate(self.cases):
                if idle[case == k].any():
                    out[i, k] = 1.0
                else:
                    out[i, k] = load_factor(
                        self.ground, areas, self.fixed, load, tension=self.tension,
                        compression=self.compression, lost=lost,
                    )  # fmt: skip
        return found, out

    def join(self, pairs, found, factors) -> int:
        """The states that a truss does not survive, joined to ``pairs`` (in place): their
        number."""
        known = set(pairs)
        new = [(int(k), found[i]) for i, k in np.argwhere(factors < 1.0 - SLACK)]
        pairs += [p for p in new if p not in known]
        return len(new)

    def forces(self, pairs) -> np.ndarray:
        """The nodal forces of each state (states x n x d)."""
        return np.array([self.cases[k] for k, _ in pairs])

    def program(self, pairs, method):
        lost = np.array([self.mask(h) for _, h in pairs])
        return _part_program(
            self.ground, self.fixed, self.forces(pairs), self.tension, self.compression, method,
            lost,
        )  # fmt: skip


def _solved(program, active, losses, pairs, *, central):
    """The solution of a program on its ``active`` bars, more of them if these cannot bear
    the loads."""
    while True:
        try:
            bars = np.flatnonzero(active)
            if central:
                found = _interior(program, bars)
                if found is not None:
                    return found, active
            return program.solve(bars, central=central), active
        except (ValueError, RuntimeError):  # (the states looked at below say which it is)
            if not active.all():
                lengths = program.ground.lengths()
                reach = 1.5 * float(lengths[active].max()) * (1.0 + 1e-9)
                wider = active | (lengths <= reach)
                active = wider if wider.sum() > active.sum() else np.ones_like(active)
                continue
            full = np.ones(program.ground.n_bars)
            for k, h in pairs:
                factor = load_factor(
                    program.ground, full, losses.fixed, losses.cases[k], lost=losses.mask(h),
                    ceiling=1e-6,
                )  # fmt: skip
                if h is not None and factor < 0.5e-6:
                    raise ValueError(
                        f"failsafe_layout: no truss of the ground structure bears the load case "
                        f"{k} without {h.name}"
                    ) from None
            raise
