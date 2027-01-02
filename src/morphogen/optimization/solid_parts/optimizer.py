"""Topology optimization of solid parts: where to put the material of a part so that it is as stiff
as its mass allows, as light as its frequencies and its deflections allow, or so that its first
frequency is as high as can be (:class:`SolidPartOptimization`).

**The problem.** One variable per voxel that is neither solid nor void by a zone
(:mod:`morphogen.optimization.solid_parts.part`), between 0 and 1: its density. The
``objective``:

* ``compliance``: the least work of the loads, summed over the cases with their ``weights``;
* ``frequency``: the highest first frequency, with the masses that the part carries;
* ``mass``: the least mass;

under the ``limits`` given, at least one: ``mass`` or ``volume_fraction`` (of the voxels that
are not void) at most, ``frequency`` at least, ``compliance`` at most and ``stress`` at most, the
largest one of von Mises (one value for each case, or a mapping of cases). A limit on the compliance
``C`` of a force ``F`` is one on the deflection ``C / F`` of its point. Those on the stresses, for
the yield of the solid, are those of :mod:`morphogen.optimization.solid_parts.stress`: away from
what is held, by more than ``apart``.

**The density** of a voxel is that of its variable averaged over a ball of ``filter_radius``
(Bruns & Tortorelli 2001; Bourdin 2001) and sharpened by a smoothed step (Wang, Lazarov & Sigmund
2011), whose slope ``β`` doubles from 1 to ``projection``. Its stiffness is ``x³`` times that
of the solid (``penalty``; Bendsøe 1989), plus a millionth, so that intermediate densities do not
pay; its mass is ``x``, but for ``x < 0.1``, where ``6·10⁵ x⁶ - 5·10⁶ x⁷`` in the vibrations and
in the weight keeps the voxels almost empty, soft but not light enough, from vibrating on their
own (Du & Olhoff 2007).

**The sensitivities** are those of the adjoint method: ``-uᵀ K' u`` for a compliance, plus ``2 uᵀ
f'`` for its weight; ``φᵀ (K' - λ M') φ`` for the eigenvalue ``λ = (2πf)²`` of a mode of unit
mass. The best parts often have several modes at their first frequency, so that the ``modes``
lowest ones are followed together, each a constraint of the optimizer: ``λ`` above that of the
limit, or above a value that is itself maximized (the bound formulation: Bendsøe, Olhoff & Taylor
1983; Du & Olhoff 2007). Modes of the same frequency have no sensitivities of their own (any
combination of them is a mode), but their mean does: each mode takes the mean of the
sensitivities of those within about 1 % of it. The optimizer is the method of moving asymptotes
(:mod:`morphogen.optimization.mma`). A step that spoils the design is taken again, shorter.

**The design** ends solid or void: the densest voxels, up to the mass allowed, or as few of them as
the limits need; where two of them would meet by an edge alone, a hinge, one more joins them;
those that their faces do not join to the supports are taken away; and the part is solved again
with nothing in the void. When the densest voxels that the mass allows do not join the loads and the
masses to the supports, or make a part much worse than the densities, or when these do not need all
that mass, those at least half dense are also tried, without the ones that bear the least until the
mass is met. What :attr:`SolidPartDesign.state` holds is the better part.

**The bound** (:meth:`SolidPartOptimization.bound`). Were the stiffness of a voxel proportional to
its density, the problem would be convex, and every solid and void design on the grid, whatever
its details, is one of those that it allows. Any displacements ``v`` prove ``C(x) ≥ 2 f·v - vᵀ
K(x) v``, and any fields ``φ`` that ``λ₁(x) Σ φᵀ M(x) φ ≤ Σ φᵀ K(x) φ``: inequalities linear in
the densities, under which a linear program finds the best that a design could reach. With the
fields of the best distribution of densities they are tight. What the bound leaves above it is
the price of being solid or void (thin walls and plates, that the grid does not resolve, would pay
less), of the filter and of a local optimum. The limits on the stresses are left out of it: they
only make the best design worse, so that it holds under them, less tight.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from morphogen.optimization.filters import heaviside, heaviside_derivative
from morphogen.optimization.mma import MMA
from morphogen.optimization.solid_parts.part import SolidPart, SolidPartState
from morphogen.optimization.solid_parts.stress import StressLimits
from morphogen.settings import without_blas_threads
from morphogen.stopping import checkpoint

if TYPE_CHECKING:
    from morphogen.optimization.solid_parts.body import DesignBody

__all__ = ["SolidPartBound", "SolidPartDesign", "SolidPartOptimization"]

log = logging.getLogger("morphogen")

#: What a design may seek
OBJECTIVES = ("compliance", "frequency", "mass")
#: What may limit it
LIMITS = ("mass", "volume_fraction", "frequency", "compliance", "stress")
#: The stiffness of an empty voxel during the optimization, over that of the solid
VOID = 1e-6
#: The density under which the voxels that touch none over it are left out of the solutions (their
#: stiffness would be some millionths of that of the solid), when they make a good part of it
ABSENT, MOST = 0.02, 0.9
#: The mass of an empty voxel in the vibrations and in the weight, over that of the solid
EMPTY = 1e-8
#: The relative gap of the eigenvalues within which the modes share their sensitivities
CLOSE = 0.02
#: The density under which the mass of the vibrations falls faster than the stiffness
LIGHT = 0.1
#: The iterations at one sharpness of the projection
SHARPEN = 20
#: The sharpness beyond which the steps shorten as its inverse
GENTLE = 8.0
#: The relative residual of the displacements in the iterations, and the relative error of the
#: eigenvalues
ROUGH = (1e-6, 1e-5)
#: The fields of the last iterations that a bound combines
CUTS = 12
#: A step that makes the objective this much worse, or that misses a limit by this much more, is
#: taken again, shorter
SPOILT = 0.15
#: The relative excess of the largest stress at which the iterations may stop
STRESSED = 0.02
#: The iterations without a better design that meets its limits on the stresses, after which it is
#: taken as converged
PATIENCE = 40
#: How many times the voxels of the optimized density the layout may take to meet the limits on the
#: stresses
THICKER = 1.2
#: How many times voxels are added around those of a layout whose stresses pass their limits
MENDS = 15
#: How far from them, in voxels, at the most
REACH = 4
#: What a design may lose when it is made solid and void without a warning, relative
LOST = 0.1


def _vibrating(x) -> tuple[np.ndarray, np.ndarray]:
    """The mass of a voxel in the vibrations and in the weight, and its derivative (see the
    module)."""
    low = x < LIGHT
    mass = EMPTY + np.where(low, 6e5 * x**6 - 5e6 * x**7, x)
    return mass, np.where(low, 3.6e6 * x**5 - 3.5e7 * x**6, 1.0)


def _least(test, low: int, high: int) -> int:
    """The least number that passes a ``test``, between ``low``, that does not, and ``high``, that
    does, as all those over it."""
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if test(middle) else (middle, high)
    return high


class _Filter:
    """The mean of a field of the voxels over the ball of a ``radius``, those out of the part
    left out."""

    def __init__(self, part: SolidPart, radius: float):
        reach = [min(int(radius / h), n - 1) for h, n in zip(part.spacing, part.shape, strict=True)]
        steps = np.meshgrid(*[np.arange(-r, r + 1) * h
                              for r, h in zip(reach, part.spacing, strict=True)],
                            indexing="ij")  # fmt: skip
        self.kernel = np.maximum(radius - np.sqrt(sum(s**2 for s in steps)), 0.0)
        if not self.kernel.max() > 0:
            self.kernel = np.ones((1, 1, 1))
        self.inside = part.inside.astype(float)
        around = self._sum(self.inside)
        self.share = np.where(part.inside, 1.0 / np.where(around > 0, around, 1.0), 0.0)

    def _sum(self, x):
        if self.kernel.size == 1:
            return self.kernel.item() * x
        return ndimage.convolve(x, self.kernel, mode="constant")

    def __call__(self, x) -> np.ndarray:
        return self.share * self._sum(self.inside * x)

    def transpose(self, g) -> np.ndarray:
        return self.inside * self._sum(self.share * g)


class _Steps:
    """The method of moving asymptotes, whose steps are taken again, shorter, when they spoil the
    design (:data:`SPOILT`). The first ``raised`` constraints are values whose largest is the
    objective."""

    def __init__(self, size: int, constraints: int, raised: int, move: float):
        self.mma = MMA(size, constraints, 0.0, 1.0, move=move)
        self.mma.a[:raised] = 1.0
        self.raised, self.longest, self.move = raised, move, move
        self.last = None

    def sharpened(self, move: float) -> None:
        """The problem has changed: the asymptotes and the last design are forgotten."""
        self.mma.reset()
        self.mma.move = self.move = float(move)
        self.last = None

    def next(self, x, value, gradient, values, slopes, state, judged: bool):
        """The design to try after ``x``, given its functions; whether ``x`` is kept, and the
        ``state`` from which the next one is solved. ``judged``: whether a worse objective
        spoils a design that meets the limits."""
        worst = float(max(values[self.raised :]))
        if self.last is not None and self.mma.move > 1e-3 * self.longest:
            before, missed = self.last["value"], max(self.last["worst"], 0.0)
            worse = judged and missed < 0.01 and value > before * (1.0 + SPOILT)
            if worse or worst > missed + SPOILT:
                shorter = 0.4 * self.mma.move
                vars(self.mma).update(self.last["optimizer"])
                self.mma.move = shorter
                new = np.clip(self.mma.update(*self.last["functions"]), 0.0, 1.0)
                return new, False, self.last["state"]
        functions = (x, 0.0 if self.raised else value, gradient, values, np.array(slopes))
        self.last = {"value": value, "worst": worst, "functions": functions, "state": state,
                     "optimizer": dict(vars(self.mma))}  # fmt: skip
        self.mma.move = min(1.3 * self.mma.move, self.move)
        return np.clip(self.mma.update(*functions), 0.0, 1.0), True, state


@dataclass
class SolidPartBound:
    """What no solid and void design on the grid of a part can do better than (:meth:`
    SolidPartOptimization.bound`): the ``value`` of the objective, proved; the value ``relaxed`` of
    the best distribution of densities found, that the bound cannot pass, and its ``density`` on
    the voxels; the ``iterations``. When it is proved that no design meets the limits
    (:attr:`possible`), the value is infinite, or a frequency of zero."""

    objective: str
    value: float
    relaxed: float
    density: np.ndarray = field(repr=False)
    iterations: int = 0

    @property
    def possible(self) -> bool:
        """Whether a design may meet the limits, for all that is proved."""
        return self.value != (0.0 if self.objective == "frequency" else math.inf)

    @property
    def gap(self) -> float:
        """What the proof leaves open, relative (nothing when no design meets the limits)."""
        if not self.possible or self.relaxed == self.value:
            return 0.0
        return abs(self.relaxed / self.value - 1.0) if self.value else math.inf

    def distance(self, value: float) -> float | None:
        """How far a ``value`` of the objective is from the bound, relative (None when no design
        meets the limits, and from a bound of zero)."""
        if not self.possible or not self.value:
            return None
        ratio = value / self.value
        return 1.0 - ratio if self.objective == "frequency" else ratio - 1.0


def _by_case(where: str, caps, names) -> dict:
    """The limits of the load cases, from one for all of them or some of them by name."""
    if not names:
        raise ValueError(f"{where}: a load at least")
    if not isinstance(caps, dict):
        caps = dict.fromkeys(names, caps)
    if unknown := sorted(set(caps) - set(names)):
        raise ValueError(f"{where}: no case named {', '.join(unknown)}")
    return {n: float(caps[n]) for n in names if n in caps}


class SolidPartOptimization:
    """The design of a ``part`` (:class:`~morphogen.optimization.solid_parts.part.SolidPart`)
    for an ``objective`` under ``limits`` (see the module), and :meth:`run`.

    ``weights``: those of the cases in the compliance, a mapping of their names (1 by default);
    ``filter_radius``: a length (2 voxels by default); ``projection``: the final sharpness;
    ``symmetry``: the axes (``"x"``, ``"yz"``...) across whose middle planes the design is made
    symmetric; ``modes``: the number of the lowest modes followed; ``move``: the largest step of
    a variable; ``tolerance``: the relative change of the objective over 10 iterations at which
    the design is taken as converged, once the projection is sharp; ``apart``: the distance to what
    is held under which the stresses are not limited (one voxel by default)."""

    #: Whether the voxels kept must be joined to supports that hold them against every motion
    joins = True

    def __init__(self, part: SolidPart, objective: str = "compliance", *, limits: dict,
                 weights: dict | None = None, penalty: float = 3.0,
                 filter_radius: float | None = None, projection: float = 32.0,
                 symmetry: str = "", modes: int = 4, iterations: int = 200,
                 tolerance: float = 1e-3, move: float = 0.2,
                 apart: float | None = None):  # fmt: skip
        if objective not in OBJECTIVES:
            raise ValueError(f"objective: one of {', '.join(OBJECTIVES)}, got {objective!r}")
        if not penalty >= 1.0 or not 0.0 < move <= 1.0 or iterations < 1 or modes < 1:
            raise ValueError("penalty: 1 or more; move: in (0, 1]; iterations and modes: 1 or more")
        self.part, self.objective = part, objective
        self.penalty, self.projection = float(penalty), float(projection)
        self.modes, self.iterations = int(modes), int(iterations)
        self.tolerance, self.move = float(tolerance), float(move)
        _, largest = part.edges
        self.filter_radius = 2.0 * largest if filter_radius is None else float(filter_radius)
        self.symmetry = "".join(a for a in "xyz" if a in str(symmetry))
        if set(str(symmetry)) - set("xyz"):
            raise ValueError("symmetry: axes among x, y and z")
        self.free = part.inside & ~part.solid
        if not self.free.any():
            raise ValueError("nothing to design: every voxel is in a zone")
        for a in self.symmetry:
            if np.any(self.free != np.flip(self.free, "xyz".index(a))):
                raise ValueError(f"symmetry: the zones and the loads are not symmetric along {a}")
        self._set_limits(dict(limits))
        weights = {} if weights is None else dict(weights)
        if unknown := sorted(set(weights) - set(part.case_names)):
            raise ValueError(f"weights: no case named {', '.join(unknown)}")
        self.weights = np.array([float(weights.get(n, 1.0)) for n in part.case_names])
        if self.weights.size and not (self.weights.min() >= 0 and self.weights.max() > 0):
            raise ValueError("weights: positive ones")
        loaded = np.any(np.where(part.held[..., None], 0.0, part.forces), axis=(0, 1))
        if part.density > 0:
            loaded = loaded | np.any(part.accelerations, axis=0)
        if objective == "compliance" and not np.any(self.weights[loaded]):
            raise ValueError("compliance: a load at least, on what is not held, in a case whose "
                             "weight is not zero")  # fmt: skip
        self.vibrates = objective == "frequency" or "frequency" in self.limits
        if part.free_motions.size and (self.joins or self.vibrates):
            raise ValueError("the supports leave the part free to move: for a design, hold it "
                             "along x, y and z, and against rotations")  # fmt: skip
        if self.vibrates and not part.density > 0:
            raise ValueError("frequency: the density of the part, a very small one where only the "
                             "masses that it carries count")  # fmt: skip
        if objective == "mass" and not part.solid.any():
            raise ValueError("mass: a solid zone, a load on the faces or a carried mass, without "
                             "which nothing of the part is needed")  # fmt: skip
        self.smooth = _Filter(part, self.filter_radius)
        self.apart = largest if apart is None else float(apart)
        if not self.apart >= 0:
            raise ValueError("apart: a distance, zero or more")
        #: The limits on the stresses of the voxels (None: they are not limited)
        self.strength = None
        if "stress" in self.limits:
            self.strength = StressLimits(part, self.limits["stress"], self.apart)

    def _set_limits(self, limits: dict) -> None:
        part = self.part
        if unknown := sorted(set(limits) - set(LIMITS)):
            raise ValueError(f"limits: among {', '.join(LIMITS)}, not {', '.join(unknown)}")
        if "mass" in limits and "volume_fraction" in limits:
            raise ValueError("limits: a mass or a volume_fraction")
        if "mass" in limits and not part.density > 0:
            raise ValueError("limits.mass: the density of the part (or a volume_fraction)")
        amount = {"mass", "volume_fraction"} & set(limits)
        if self.objective == "mass" and amount:
            raise ValueError("limits: the mass is the objective")
        needed = amount
        if self.objective == "mass":
            needed = {"frequency", "compliance", "stress"} & set(limits)
        if not needed:
            what = "a mass or a volume_fraction"
            if self.objective == "mass":
                what = "a frequency, a compliance or a stress"
            raise ValueError(f"limits: {what}, without which the objective {self.objective} has no "
                             "design")  # fmt: skip
        if self.objective in limits:
            raise ValueError(f"limits: {self.objective} is the objective")
        for key in ("compliance", "stress"):  # one value for each case
            caps = limits.get(key)
            if caps is not None:
                limits[key] = _by_case(f"limits.{key}", caps, part.case_names)
        for key, value in limits.items():
            values = value.values() if isinstance(value, dict) else [value]
            if not all(0.0 < float(v) < math.inf for v in values):
                raise ValueError(f"limits.{key}: positive")
        self.limits = limits
        #: The largest share of the voxels of the part, void zones apart, that is material
        self.fraction = None
        n = int(part.inside.sum())
        if "mass" in limits:
            self.fraction = float(limits["mass"]) / (part.density * part.voxel * n)
        elif "volume_fraction" in limits:
            self.fraction = float(limits["volume_fraction"])
            if self.fraction > 1.0:
                raise ValueError("limits.volume_fraction: a share, 1 at the most")
        least = float(part.solid.sum()) / n
        if self.fraction is not None and self.fraction <= least:
            raise ValueError(
                f"limits: the solid voxels alone (zones, loads and masses) are {least:.4g} of the "
                f"part, and {self.fraction:.4g} is allowed"
            )

    # -- the responses -----------------------------------------------------------------------

    def _mirrored(self, x) -> np.ndarray:
        for a in self.symmetry:
            x = 0.5 * (x + np.flip(x, "xyz".index(a)))
        return x

    def physical(self, x, beta: float) -> tuple[np.ndarray, np.ndarray]:
        """The densities of the voxels (nx x ny x nz) for the variables ``x`` (one per voxel to
        design), and the slope of the projection."""
        full = self.part.solid.astype(float)
        full[self.free] = x
        filtered = np.clip(self.smooth(self._mirrored(full)), 0.0, 1.0)
        rho = np.where(self.part.solid, 1.0, np.clip(heaviside(filtered, beta), 0.0, 1.0))
        slope = np.where(self.free, heaviside_derivative(filtered, beta), 0.0)
        return rho * self.part.inside, slope

    def backward(self, gradient, slope) -> np.ndarray:
        """The gradient with respect to the variables, from that with respect to the
        densities."""
        g = self.smooth.transpose(np.asarray(gradient).reshape(self.part.shape) * slope)
        return self._mirrored(g)[self.free]

    def analyse(self, rho, start=None, *, penalty: float | None = None,
                tolerance: tuple[float, float] = ROUGH):  # fmt: skip
        """The part of the densities ``rho`` solved (to the ``tolerance`` of the displacements and
        that of the eigenvalues), and the values of the responses with their
        gradients with respect to ``rho``: ``compliances`` (c, and c x N), ``eigenvalues`` (those
        of the modes, and m x N, each as if it were alone), ``fraction`` (the share of
        material) and ``stress`` (the limits on the stresses, met when zero or less, and their
        gradients)."""
        part = self.part
        p = self.penalty if penalty is None else float(penalty)
        rho = np.asarray(rho, dtype=float).ravel()
        inside = part.inside.ravel()
        amount = float(rho.sum() / inside.sum())
        if penalty is None:
            inside = self._solved(rho).ravel()
            rho = rho * inside
        scale = np.where(inside, VOID + (1.0 - VOID) * rho**p, 0.0)
        d_scale = np.where(inside, (1.0 - VOID) * p * rho ** (p - 1.0), 0.0)
        weight, d_weight = _vibrating(rho) if p > 1.0 else (rho, np.ones_like(rho))
        weight, d_weight = weight * inside, d_weight * inside  # (none where nothing bears it)
        state = part.solve(scale, weight, modes=self.modes if self.vibrates else 0, start=start,
                           tolerance=tolerance[0], mode_tolerance=tolerance[1])  # fmt: skip
        out = {"compliances": (state.compliances,
                               self.compliance_gradients(state, d_scale, d_weight)),
               "fraction": amount}  # fmt: skip
        if self.vibrates:
            values = (2.0 * np.pi * state.frequencies) ** 2
            stiff, heavy = self._mode_energies(state)
            out["eigenvalues"] = (
                values, (stiff * d_scale[:, None] - heavy * values * d_weight[:, None]).T
            )  # fmt: skip
        if self.strength is not None and penalty is None:
            out["stress"] = self.strength.measure(rho, state, d_scale, d_weight, tolerance[0])
        return state, out

    def _solved(self, rho) -> np.ndarray:
        """The voxels to solve: those of a density over :data:`ABSENT` and the ones they touch, in
        the pieces that the supports hold. All those of the part as long as a piece that bears a
        load or a mass is not one of these."""
        part = self.part
        there = part.inside & (rho.reshape(part.shape) > ABSENT)
        there = part.inside & self._around(there, 1)
        if there.sum() > MOST * part.inside.sum():
            return part.inside
        firm = part.joined(there)
        if any(not firm[tuple(cells.T)].all() for _, cells in part._bearing):
            return part.inside
        return firm

    def _mode_energies(self, state) -> tuple[np.ndarray, np.ndarray]:
        return self.part.strain_energies(state.shapes), self.part.mass_energies(state.shapes)

    def compliance_gradients(self, state, d_scale, d_weight) -> np.ndarray:
        """Those of the compliances of the cases (c x N)."""
        part = self.part
        u = state.displacements
        out = -(part.strain_energies(u) * d_scale[:, None]).T
        if part.density > 0:
            for c in np.flatnonzero(np.any(part.accelerations, axis=0)):
                work = part.spread(u[..., c] @ part.accelerations[:, c])
                out[c] += 2.0 * part.density * part.voxel * work * d_weight
        return out

    def _functions(self, state, out, scale: float | None):
        """What the optimizer sees: the objective (that is minimized) with its factor
        ``scale`` (None: that which makes it 10), its gradient, the constraints (<= 0) and their
        gradients, and which of them are the inverses of the eigenvalues whose largest is the
        objective."""
        # what a change of each variable changes in the share of material
        inside = out.get("material", self.part.inside.ravel() / int(self.part.inside.sum()))
        compliances, gradients = out["compliances"]
        values, slopes, raised = [], [], 0
        if self.vibrates:
            eigenvalues, own = out["eigenvalues"]
            near = np.exp(-((np.log(eigenvalues[:, None] / eigenvalues) / CLOSE) ** 2))
            # those of 1 / λ, relative, shared between the modes that are close
            inverse = -(near / near.sum(axis=1, keepdims=True)) @ (own / eigenvalues[:, None])
        if self.objective == "mass":
            value, slope = out["fraction"], inside
        elif self.objective == "compliance":
            value, slope = float(self.weights @ compliances), self.weights @ gradients
        else:
            value, slope = 1.0 / float(eigenvalues[0]), np.zeros(inside.size)
        scale = 10.0 / max(abs(value), 1e-300) if scale is None else scale
        if self.objective == "frequency":
            raised = len(eigenvalues)
            for e, g in zip(eigenvalues, inverse, strict=True):
                values.append(scale / e)
                slopes.append(scale / e * g)
        if self.fraction is not None:
            values.append(out["fraction"] / self.fraction - 1.0)
            slopes.append(inside / self.fraction)
        if "frequency" in self.limits:
            goal = (2.0 * np.pi * float(self.limits["frequency"])) ** 2
            for e, g in zip(eigenvalues, inverse, strict=True):
                values.append(goal / e - 1.0)
                slopes.append(goal / e * g)
        for name, cap in self.limits.get("compliance", {}).items():
            c = self.part.case_names.index(name)
            values.append(compliances[c] / cap - 1.0)
            slopes.append(gradients[c] / cap)
        if "stress" in out:
            values.extend(float(v) for v in out["stress"][0])
            slopes.extend(out["stress"][1])
        return scale, scale * value, scale * slope, values, slopes, raised

    def value(self, state, fraction: float) -> float:
        """The objective of a part solved: its compliance, its first frequency, or its mass (its
        volume without a density)."""
        if self.objective == "compliance":
            return float(self.weights @ state.compliances)
        if self.objective == "frequency":
            return float(state.frequencies[0])
        return fraction * self.full_mass

    @property
    def full_mass(self) -> float:
        """The mass (the volume without a density) of the part with no void but its zones."""
        n = int(self.part.inside.sum())
        return n * self.part.voxel * (self.part.density if self.part.density > 0 else 1.0)

    # -- the optimization --------------------------------------------------------------------

    def settings(self) -> dict:
        return {"objective": self.objective, "limits": self.limits,
                "weights": dict(zip(self.part.case_names, self.weights.tolist(), strict=True)),
                "penalty": self.penalty, "filter_radius": self.filter_radius,
                "projection": self.projection, "symmetry": self.symmetry, "modes": self.modes,
                "iterations": self.iterations, "tolerance": self.tolerance,
                "move": self.move, "apart": self.apart}  # fmt: skip

    def _start(self) -> np.ndarray:
        """Everywhere the same: up to the mass allowed, or half; nearly full under a limit on the
        stresses, from a part that meets it when one can."""
        n, m = int(self.part.inside.sum()), int(self.free.sum())
        if self.fraction is None:
            return np.full(m, 0.5 if self.strength is None else 0.9)
        left = self.fraction * n - (n - m)
        return np.full(m, min(max(left / m, 0.01), 1.0))

    @without_blas_threads
    def run(self, callback=None, *, start=None) -> SolidPartDesign:
        """Optimize; ``callback(iteration, density, value)`` follows the iterations and stops
        them there when it returns True. ``start``: the ``variables`` of a design to go on from,
        its projection sharp from :data:`GENTLE`."""
        t0 = time.perf_counter()
        x = self._start() if start is None else np.array(start, dtype=float)
        beta = 1.0 if self.projection > 0 else 0.0
        if start is not None:
            beta = min(GENTLE, self.projection)
        history = {k: [] for k in ("iteration", "objective", "fraction", "compliance",
                                   "frequency", "stress", "excess", "change", "beta")}  # fmt: skip
        steps, state, scale, since, converged, it = None, None, None, 0, False, 0
        # under limits on the stresses: the best design that met them, and the iterations since
        best, idle, sign = None, 0, -1.0 if self.objective == "frequency" else 1.0
        if self.strength is not None:
            self.strength.restart()
        for it in range(1, self.iterations + 1):
            checkpoint()
            rho, slope = self.physical(x, beta)
            state, out = self.analyse(rho, state)
            value = self.value(state, out["fraction"])
            compliance = float(self.weights @ state.compliances) if self.weights.size else 0.0
            frequency = float(state.frequencies[0]) if self.vibrates else 0.0
            scale, f0, df0, values, slopes, raised = self._functions(state, out, scale)
            if steps is None:
                steps = _Steps(x.size, len(values), raised, self.move)
            worst, stress = float(max(values[raised:])), 0.0
            if self.strength is not None:
                stress = float(self.strength.worst(state.displacements, rho).max())
                worst = max(worst, stress - 1.0)
            log.debug("stiffness %d: %s %.6g, worst limit %+.2e, beta %g, iterations %s", it,
                      self.objective, value, worst, beta, state.iterations)  # fmt: skip
            new, kept, state = steps.next(
                x, f0, self.backward(df0, slope), values,
                [self.backward(s, slope) for s in slopes], state,
                self.objective != "mass" and self.strength is None,
            )  # fmt: skip
            change = float(np.abs(new - x).max())
            x = new
            since += 1
            if kept:
                for key, one in (("iteration", it), ("objective", value),
                                 ("fraction", out["fraction"]), ("compliance", compliance),
                                 ("frequency", frequency), ("stress", stress), ("excess", worst),
                                 ("change", change), ("beta", beta)):  # fmt: skip
                    history[key].append(one)
                if self.strength is not None:
                    self.strength.update()
                    gain = math.inf if best is None else sign * (1.0 - value / best[0])
                    if beta >= self.projection and worst <= STRESSED and gain > 0:
                        place = len(history["objective"]) - 1
                        best = (value, steps.last["functions"][0], state, place)
                        idle = 0 if gain > self.tolerance else idle
                    idle += 1
                if best is not None and idle > PATIENCE:
                    converged = True
                    break
            if callback is not None and callback(it, rho, value) is True:
                break
            recent = history["objective"][-10:]
            near = 1e-3 if self.strength is None else STRESSED
            settled = (since >= 10 and np.ptp(recent) <= self.tolerance * abs(value)
                       and worst < max(1e-2, near))  # fmt: skip
            sharp = beta == 0.0 or beta >= self.projection
            if settled and sharp and worst <= near:
                converged = True
                break
            if not sharp and (settled or since >= SHARPEN) and it < self.iterations:
                beta = min(2.0 * beta, self.projection)
                steps.sharpened(self.move * min(1.0, GENTLE / beta))
                since = 0
        x, place = steps.last["functions"][0], -1  # the last design kept, not the one after it
        if best is not None:
            x, state, place = best[1:]
        last = history["objective"][place]
        rho, _ = self.physical(x, beta)
        filtered, _ = self.physical(x, 0.0)
        layout, state, level = self._finish(filtered, rho, state, last)
        design = SolidPartDesign(self, layout, rho, filtered, level, state, history=history,
                                 iterations=it, converged=converged, variables=x, place=place,
                                 time_s=time.perf_counter() - t0)  # fmt: skip
        worse = (last / design.value if self.objective == "frequency" else design.value / last) - 1
        if worse > LOST:
            log.warning("the design is %.0f %% worse once solid and void: some of its members are "
                        "too thin for the grid (a finer grid, or a longer filter_radius)",
                        100.0 * worse)  # fmt: skip
        return design

    def refine(self, design: SolidPartDesign, stresses: dict, callback=None):
        """Another design from a ``design`` whose smooth body has shown ``stresses`` (the mapping of
        its check) over those allowed: the limits of the voxels lowered in the same ratio. None
        when none of them is."""
        if self.strength is None or not self.strength.tighten(stresses):
            return None
        return self.run(callback, start=design.variables)

    def finer(self, design: SolidPartDesign, times: int = 2, *, reach: float = 2.0,
              **options) -> tuple[SolidPartOptimization, np.ndarray]:  # fmt: skip
        """This optimization on voxels ``times`` smaller, only around a ``design``: within ``reach``
        (in voxels of the design) of what it holds. Returns it, with the variables of the design on
        its voxels, from which its :meth:`run` starts. Its settings are those of this one, the
        filter as many voxels wide, but for the ``options`` given; a ``volume_fraction`` is still
        one of this part, not of what is left around the design."""
        part = self.part
        if not reach > 0:
            raise ValueError("reach: positive")
        there = design.layout | (design.density > 0.5)
        away = ndimage.distance_transform_edt(~there, sampling=part.spacing)
        band = away <= reach * max(part.spacing)
        for a in self.symmetry:
            band |= np.flip(band, "xyz".index(a))
        fine = part.refined(times, band)
        own = self.settings()
        del own["objective"]
        own["filter_radius"] /= times
        if not own["weights"]:
            del own["weights"]
        own.update(options)
        if "volume_fraction" in own["limits"]:
            share = part.inside.sum() * part.voxel / (fine.inside.sum() * fine.voxel)
            share = min(float(own["limits"]["volume_fraction"]) * share, 1.0)
            own["limits"] = {**own["limits"], "volume_fraction": share}
        out = SolidPartOptimization(fine, self.objective, **own)
        full = part.solid.astype(float)
        full[self.free] = design.variables
        for a in range(3):
            full = full.repeat(times, a)
        return out, full[out.free]

    # -- solid and void ----------------------------------------------------------------------

    def joined(self, layout) -> np.ndarray:
        """The voxels of a layout that the supports hold (:meth:`~morphogen.optimization.
        solid_parts.part.SolidPart.joined`)."""
        return self.part.joined(layout)

    def welded(self, layout, rho) -> np.ndarray:
        """A layout whose voxels never meet by an edge alone, which would be a hinge: the denser
        of the two voxels that would join them is added, where the zones allow it."""
        out = np.array(layout, dtype=bool)
        rank = np.where(self.free, rho, -1.0)
        for _ in range(50):
            added = False
            for a, b in ((0, 1), (0, 2), (1, 2)):
                if min(out.shape[a], out.shape[b]) < 2:
                    continue

                def at(i, j, a=a, b=b):
                    cut = [slice(None)] * 3
                    cut[a], cut[b] = slice(i, i - 1 or None), slice(j, j - 1 or None)
                    return tuple(cut)

                for first, second in ((((0, 0), (1, 1)), ((0, 1), (1, 0))),
                                      (((0, 1), (1, 0)), ((0, 0), (1, 1)))):  # fmt: skip
                    p, q = (at(*c) for c in first)
                    v, w = (at(*c) for c in second)
                    hinge = out[p] & out[q] & ~out[v] & ~out[w]
                    better = rank[v] >= rank[w]
                    for place, own in ((v, better), (w, ~better)):
                        fill = hinge & own & (rank[place] >= 0.0)
                        if fill.any():
                            out[place] |= fill
                            added = True
            for a in self.symmetry:
                out |= np.flip(out, "xyz".index(a))
            if not added:
                break
        return out

    def solved(self, layout, start=None, tolerance: float = 1e-8) -> SolidPartState:
        """The part of a layout (a mask of the voxels), solved with nothing in the void."""
        scale = np.asarray(layout, dtype=float).ravel()
        return self.part.solve(scale, scale, modes=self.modes if self.vibrates else 0, start=start,
                               tolerance=tolerance, mode_tolerance=tolerance)  # fmt: skip

    def excess(self, state, layout, *, lowered: bool = True, stressed: bool = True) -> float:
        """The worst of the limits for a part solved, relative; negative when all are met.
        ``lowered``: with the limits of the stresses as :meth:`refine` lowered them, or those that
        are allowed; ``stressed``: with those of the stresses at all."""
        out = []
        if self.fraction is not None:
            out.append(float(np.sum(layout)) / self.part.inside.sum() / self.fraction - 1.0)
        if "frequency" in self.limits:
            out.append(float(self.limits["frequency"]) / float(state.frequencies[0]) - 1.0)
        for name, cap in self.limits.get("compliance", {}).items():
            out.append(float(state.compliances[self.part.case_names.index(name)]) / cap - 1.0)
        if self.strength is not None and stressed:
            ratios = self.strength.worst(state.displacements, layout)
            if not lowered:
                ratios = ratios * self.strength.limits / list(self.strength.allowed.values())
            out.append(float(ratios.max()) - 1.0)
        return max(out)

    def _ranked(self, rho):
        """The voxels to design by decreasing ``rho``, mirror images one after the other; the layout
        of the first ones, as many as its argument (welded, joined to the supports), and the value
        of ``rho`` between them and the next."""
        part = self.part
        rho, first = self._mirrored(rho), np.arange(part.inside.size).reshape(part.shape)
        for a in self.symmetry:
            first = np.minimum(first, np.flip(first, "xyz".index(a)))
        # the densest first, mirror images one after the other, and the counts that part none
        order = np.lexsort((first[self.free], -rho[self.free]))
        places, first = np.flatnonzero(self.free.ravel())[order], first[self.free][order]
        counts = np.arange(len(places) + 1)
        counts[1:-1][first[1:] == first[:-1]] = 0
        counts = np.maximum.accumulate(counts)

        def level(count: int) -> float:
            count = counts[count]
            if not 0 < count < len(places):
                return 0.5
            return 0.5 * float(rho.ravel()[places[count - 1]] + rho.ravel()[places[count]])

        def layout(count: int) -> np.ndarray:
            out = part.solid.copy().ravel()
            out[places[: counts[count]]] = True
            return self.joined(self.welded(out.reshape(part.shape), rho))

        return places, layout, level

    def _finish(self, rho, density, state, last: float):
        """The layout of the densest voxels (see the module), its solution, and the density from
        which they are kept. ``rho``: the densities before the projection, by which the voxels are
        ranked; ``density``: those after it, whose objective is ``last``."""
        part = self.part
        places, layout, level = self._ranked(rho)
        rho = self._mirrored(rho)
        if self.fraction is not None:
            return self._limited(layout, level, rho, density, state, last)
        fixed = int(part.solid.sum())
        # the fewest that meet the limits
        low, high = 0, len(places)
        count = min(max(round(float(rho.sum())) - fixed, 1), high)
        most = math.inf if self.strength is None else THICKER * (count + fixed)
        step = max(1, len(places) // 50)
        best, fewest, closest = None, math.inf, (math.inf, 0)
        while high - low > max(1, len(places) // 1000):
            kept, state, excess = self._mended(layout(count), state, rho)
            closest = min(closest, (excess, count))
            met = excess <= 0.0 and kept.sum() <= fewest  # (mending may cost more than it saves)
            if met:
                high, best, fewest = count, kept, kept.sum()
                count = max(count - step, (low + high) // 2) if low == 0 else (low + high) // 2
            else:
                low = count
                count = min(count + step, (low + high + 1) // 2)
                if best is None and count + fixed > most and closest[0] < math.inf:
                    log.warning("the largest stress of the solid and void design passes its limit "
                                "by %.0f %%", 100.0 * closest[0])  # fmt: skip
                    high = closest[1]
                    best = self._mended(layout(high), state, rho)[0]
                    break
        kept = layout(high) if best is None else best
        return kept, self.solved(kept, state), level(high)

    def _limited(self, layout, level, rho, density, state, last: float):
        """The layout under a limit on the mass: the densest voxels, as many as it allows. When they
        do not hold all that is solid, or are much worse than the densities, or when these left much
        of the mass aside: the voxels at least half dense, or the fewest that hold it, without those
        that bear the least, where this is better."""
        solid, most = self.part.solid, int(self.free.sum())
        allowed = int(self.fraction * self.part.inside.sum() * (1.0 + 1e-9))
        count = min(allowed - int(solid.sum()), most)
        if layout(count).sum() > allowed:  # (the welds)
            count = max(_least(lambda n: layout(n).sum() > allowed, 0, count) - 1, 0)
        kept, found, sign = layout(count), [], -1.0 if self.objective == "frequency" else 1.0

        def rated(kept, state, count):  # its limits first, then its objective
            value = self.value(state, float(kept.sum() / self.part.inside.sum()))
            missed = max(self.excess(state, kept) - 1e-9, 0.0)  # (1e-9: that of ``allowed``)
            return missed, sign * value, (kept, state, level(count))

        if kept[solid].all():
            found.append(rated(kept, self.solved(kept, state), count))
            lost = (found[0][1] - sign * last) / last
            if lost <= LOST and density.sum() >= 0.98 * allowed:
                return found[0][2]
        count = int((density[self.free] >= 0.5).sum())
        if not layout(count)[solid].all():
            count = _least(lambda n: layout(n)[solid].all(), count, most)
        if not layout(count).any():  # (nothing is solid, and no voxel half dense yet)
            return found[0][2]
        kept, state = self._lightened(layout(count), allowed, rho, state)
        found.append(rated(kept, self.solved(kept, state), count))
        best = min(found, key=lambda one: one[:2])[2]
        over = best[0].sum() / allowed - 1.0
        if over > 0:
            log.warning("the solid and void design passes its limit on the mass by %.1f %%: none "
                        "of its voxels can go without parting what is solid from the supports (a "
                        "lighter design may exist: try finer voxels, or another filter_radius)",
                        100.0 * over)  # fmt: skip
        return best

    def _lightened(self, kept, allowed: int, rho, state):
        """A layout without the voxels that bear the least, until ``allowed`` at the most are left
        or the others hold what is solid, and its solution."""
        state, movable = self.solved(kept, state, 1e-6), ~self.part.solid
        step = max(1, int(kept.sum() - allowed) // 10)
        while kept.sum() > allowed and (kept & movable).any():
            places = np.flatnonzero(kept & movable)
            places = places[np.argsort(self._worth(state).ravel()[places], kind="stable")]
            taken = min(step, int(kept.sum()) - allowed)
            while taken:
                gone = np.zeros(kept.shape, dtype=bool)
                gone.ravel()[places[:taken]] = True
                for a in self.symmetry:
                    gone |= np.flip(gone, "xyz".index(a))
                fewer = self.joined(self.welded(kept & ~gone, rho))
                if fewer[self.part.solid].all() and fewer.sum() < kept.sum():
                    kept, state = fewer, self.solved(fewer, state, 1e-6)
                    break
                if taken == 1:  # (it is needed)
                    movable &= ~gone
                taken //= 2
        return kept, state

    def _worth(self, state) -> np.ndarray:
        """What the objective loses without each of the voxels of a part solved, about."""
        if self.objective == "frequency":
            near = state.frequencies <= (1.0 + CLOSE) * state.frequencies[0]
            stiff, heavy = self._mode_energies(state)
            worth = (stiff - heavy * (2.0 * np.pi * state.frequencies) ** 2)[:, near].sum(axis=1)
        else:
            ones = np.ones(self.part.inside.size)
            worth = -self.weights @ self.compliance_gradients(state, ones, ones)
        return self._mirrored(worth.reshape(self.part.shape))

    def _mended(self, kept, state, rho):
        """A layout with voxels added around those whose stresses pass their limits, until none
        does (at most :data:`MENDS` times): the nearest ones, or further away when there is no
        room (the inner side of a web along the box) or when they do not help; its solution, and
        the worst of its limits. Without limits on the stresses, the layout as it is."""
        best, reach = (kept, state, math.inf), 1
        for _ in range(1 if self.strength is None else MENDS):
            if not kept[self.part.solid].all():
                break
            try:
                state = self.solved(kept, state, 1e-6)
            except RuntimeError:  # a load that nothing holds
                break
            excess = self.excess(state, kept)
            if excess < best[2]:
                best = kept, state, excess
            else:
                reach += 1
            if excess <= 0.0 or self.strength is None:
                break
            around = self.strength.passed(state.displacements, kept)
            for a in self.symmetry:
                around |= np.flip(around, "xyz".index(a))
            added = self._around(around, reach) & self.free & ~kept
            while not added.any() and reach < REACH and around.any():
                reach += 1
                added = self._around(around, reach) & self.free & ~kept
            if not added.any() or reach > REACH:
                break
            kept = self.joined(self.welded(kept | added, rho))
        return best

    @staticmethod
    def _around(voxels, reach: int) -> np.ndarray:
        return ndimage.binary_dilation(voxels, np.ones((3, 3, 3), dtype=bool), iterations=reach)

    # -- the bound ---------------------------------------------------------------------------

    @without_blas_threads
    def bound(self, *, tolerance: float = 1e-2, iterations: int = 80) -> SolidPartBound:
        """The bound of the module, until it is within ``tolerance`` of the best distribution of
        densities found, or for ``iterations``: it holds whenever it stops."""
        part = self.part
        if self.objective == "mass" and set(self.limits) == {"stress"}:
            raise ValueError("bound: a limit on a frequency or a compliance (the stresses alone "
                             "prove no least mass)")  # fmt: skip
        n = int(part.inside.sum())
        x = np.clip(self._start(), 0.0, 1.0)
        steps, state, scale = None, None, None
        sign = -1.0 if self.objective == "frequency" else 1.0  # (an upper bound of a frequency)
        best, relaxed, kept, done, cuts = -sign * math.inf, sign * math.inf, None, 0, []
        for done in range(1, int(iterations) + 1):
            checkpoint()
            rho = part.solid.astype(float)
            rho[self.free] = np.maximum(x, 1e-3)
            state, out = self.analyse(rho, state, penalty=1.0)
            scale, f0, df0, values, slopes, raised = self._functions(state, out, scale)
            value = self.value(state, float(rho.sum()) / n)
            if max(values[raised:]) <= 1e-3 and sign * value < sign * relaxed:
                relaxed, kept = value, rho
            cuts = [*cuts, self._cut(state)][-CUTS:]
            if done % 5 == 0 or done in (1, iterations):
                proved = self._proved(cuts, float(state.frequencies[0]) if self.vibrates else 0.0)
                if proved is not None and sign * proved > sign * best:
                    best = proved
                if best in (0.0, math.inf) or abs(relaxed - best) <= tolerance * abs(best):
                    break
            if steps is None:
                steps = _Steps(x.size, len(values), raised, 0.3)
            free = self.free.ravel()
            x, _, state = steps.next(x, f0, df0[free], values, [s[free] for s in slopes], state,
                                     self.objective != "mass")  # fmt: skip
        if self.objective != "frequency":
            best = max(best, 0.0)  # (no compliance and no mass is negative)
        return SolidPartBound(self.objective, best, relaxed, kept, done)

    def _cut(self, state) -> dict:
        """What the fields of a state prove of the densities of any design (see the module), on
        the voxels of the part: ``compliance``, for each case ``(a, s)`` with ``C >= a + s . x``;
        ``modes``, for the first modes, ``(k, m, c)`` with ``λ₁ (m . x + c) <= k . x``."""
        part = self.part
        inside = part.inside.ravel()
        out = {}
        if part.case_names:
            u = state.displacements
            slope = -part.strain_energies(u)[inside]
            loads = np.where(part.held[..., None], 0.0, part.forces)
            constant = 2.0 * np.einsum("nic,nic->c", loads, u)
            for c in np.flatnonzero(np.any(part.accelerations, axis=0)):
                work = part.spread(u[..., c] @ part.accelerations[:, c])[inside]
                slope[:, c] += 2.0 * part.density * part.voxel * work
            out["compliance"] = [(float(constant[c]), slope[:, c])
                                 for c in range(len(constant))]  # fmt: skip
        if self.vibrates:
            stiff, heavy = (e[inside].T for e in self._mode_energies(state))
            first = state.frequencies <= 1.3 * state.frequencies[0]
            out["modes"] = []
            for i in np.flatnonzero(first):
                carried = sum(value * float(np.sum(link.motion(state.shapes[..., i]) ** 2))
                              for value, link in part.carried)  # fmt: skip
                size = float(heavy[i].sum()) + carried
                out["modes"].append((stiff[i] / size, heavy[i] / size, carried / size))
        return out

    def _proved(self, cuts: list, frequency: float) -> float | None:
        """The bound that the ``cuts`` prove (None when the program fails)."""
        from scipy.optimize import linprog

        part = self.part
        solid = part.solid.ravel()[part.inside.ravel()]
        n = solid.size
        rows, caps = [], []  # rows . x <= caps
        if self.fraction is not None:
            rows.append(np.full(n, 1.0 / n))
            caps.append(self.fraction)
        for name, cap in self.limits.get("compliance", {}).items():
            case = part.case_names.index(name)
            for constant, slope in (cut["compliance"][case] for cut in cuts):
                rows.append(slope / cap)
                caps.append(1.0 - constant / cap)
        if "frequency" in self.limits:
            goal = (2.0 * np.pi * float(self.limits["frequency"])) ** 2
            for stiff, heavy, carried in (one for cut in cuts for one in cut["modes"]):
                rows.append(heavy - stiff / goal)
                caps.append(-carried)
        rows, caps = np.array(rows).reshape(-1, n), np.array(caps)

        def least(costs, constants, rows=rows, caps=caps):
            """The least over the densities of the largest of ``costs . x + constants``, proved
            by the dual whatever the accuracy of the program, and the densities. (The unknowns:
            the densities, and that largest value.) Infinite when it is proved that no densities
            meet the limits: that the worst of them is missed at the least."""
            size = max(float(np.abs(costs).max()), float(np.abs(constants).max()), 1e-300)
            table = np.block([[costs / size, -np.ones((len(costs), 1))],
                              [rows, np.zeros((len(rows), 1))]])  # fmt: skip
            right = np.concatenate([-constants / size, caps])
            limits = np.column_stack([np.append(solid.astype(float), -np.inf),
                                      np.append(np.ones(n), np.inf)])  # fmt: skip
            answer = linprog(np.append(np.zeros(n), 1.0), A_ub=table, b_ub=right, bounds=limits,
                             method="highs")  # fmt: skip
            if answer.status == 2 and len(rows):  # no densities at all meet the limits
                missed = least(rows, -caps, rows[:0], caps[:0])
                return (math.inf, None) if missed is not None and missed[0] > 0.0 else None
            if answer.status != 0:
                return None
            y = np.maximum(-answer.ineqlin.marginals, 0.0)
            y /= y[: len(costs)].sum()
            reduced = y @ table[:, :n]
            proved = reduced[solid].sum() + np.minimum(reduced[~solid], 0.0).sum() - y @ right
            return float(proved) * size, answer.x[:n]

        if self.objective == "mass":
            found = least(np.full((1, n), self.full_mass / n), np.zeros(1))
            return None if found is None else found[0]
        if self.objective == "compliance":
            found = least(
                np.array([sum(w * s for w, (_, s) in zip(self.weights, cut["compliance"],
                                                         strict=True)) for cut in cuts]),
                np.array([sum(w * a for w, (a, _) in zip(self.weights, cut["compliance"],
                                                         strict=True)) for cut in cuts]),
            )  # fmt: skip
            return None if found is None else found[0]
        # the largest of the least ratios of linear functions (Dinkelbach 1967; Crouzeix,
        # Ferland & Schaible 1985): a ratio is a bound once no densities pass it
        stiff, heavy, carried = (
            np.array(v) for v in zip(*(one for cut in cuts for one in cut["modes"]), strict=True)
        )
        ratio, nudge = (2.0 * np.pi * frequency) ** 2, 1e-10
        for _ in range(60):
            found = least(heavy - stiff / ratio, carried)
            if found is None:
                return None
            if found[0] >= 0.0:
                return 0.0 if found[1] is None else math.sqrt(ratio) / (2.0 * np.pi)
            if not found[1].any() and not carried.any():  # (nothing, a ratio of zero to zero)
                return None
            reached = float(np.min((stiff @ found[1]) / (heavy @ found[1] + carried)))
            if reached <= ratio * (1.0 + nudge):
                reached = ratio * (1.0 + nudge)
                nudge *= 10.0
            ratio = reached
        return None


@dataclass
class SolidPartDesign:
    """A design of :class:`SolidPartOptimization`: the ``layout`` of the part (a mask of its
    voxels), solved in ``state``; the ``density`` before it was made solid or void, that
    ``filtered`` before the projection, and the ``level`` of the latter from which the voxels are
    kept, before those that bear the least are taken away; the ``history`` of the iterations (the
    objective, the share of material, the compliance, the first frequency, the largest stress over
    its limit, the worst of the limits, the largest step and the sharpness of the projection): its
    values at ``place`` are those of the density."""

    optimization: SolidPartOptimization = field(repr=False)
    layout: np.ndarray = field(repr=False)
    density: np.ndarray = field(repr=False)
    filtered: np.ndarray = field(repr=False)
    level: float
    state: SolidPartState = field(repr=False)
    history: dict = field(default_factory=dict, repr=False)
    iterations: int = 0
    converged: bool = False
    time_s: float = 0.0
    #: Those of the optimizer, from which another run may start
    variables: np.ndarray | None = field(default=None, repr=False)
    #: What no design can do better than (:meth:`certify`)
    bound: SolidPartBound | None = None
    place: int = -1

    @property
    def part(self) -> SolidPart:
        return self.optimization.part

    @property
    def fraction(self) -> float:
        """The share of the voxels, void zones apart, that is material."""
        return float(self.layout.sum() / self.part.inside.sum())

    @property
    def mass(self) -> float:
        """The mass of the part (its volume without a density), without those it carries."""
        return self.fraction * self.optimization.full_mass

    @property
    def value(self) -> float:
        """The objective."""
        return self.optimization.value(self.state, self.fraction)

    @property
    def compliances(self) -> dict:
        """The work of the loads of each case."""
        return dict(zip(self.part.case_names, self.state.compliances.tolist(), strict=True))

    @property
    def frequencies(self) -> np.ndarray:
        """The frequencies of the lowest modes (none when neither the objective nor the limits
        ask for them)."""
        return self.state.frequencies

    @cached_property
    def stresses(self) -> dict:
        """The largest stress of von Mises of each case whose stresses are limited, over the voxels
        of the design farther than ``apart`` from what is held."""
        strength = self.optimization.strength
        if strength is None:
            return {}
        worst = strength.worst(self.state.displacements, self.layout) * strength.limits
        return dict(zip(strength.allowed, worst.tolist(), strict=True))

    @property
    def excess(self) -> float:
        """The worst of the limits, relative: negative or zero when all are met."""
        return self.optimization.excess(self.state, self.layout, lowered=False)

    @property
    def joins(self) -> bool:
        """Whether the solid zones, the loads and the masses are all joined to the supports."""
        return bool(self.layout[self.part.solid].all())

    def certify(self, **options) -> SolidPartBound:
        """The bound of every solid and void design (:meth:`SolidPartOptimization.bound`), kept
        in ``bound``."""
        self.bound = self.optimization.bound(**options)
        return self.bound

    @property
    def distance(self) -> float | None:
        """How far the objective is from the bound, relative (:meth:`SolidPartBound.distance`; None
        before :meth:`certify`)."""
        return None if self.bound is None else self.bound.distance(self.value)

    # -- the body ----------------------------------------------------------------------------

    @cached_property
    def body(self) -> DesignBody:
        """The smooth body of the design (:mod:`morphogen.optimization.solid_parts.body`)."""
        from morphogen.optimization.solid_parts.body import DesignBody

        return DesignBody(self)

    def summary(self) -> dict:
        """The settings and the results, for a report."""
        o, part = self.optimization, self.part
        out = {
            "part": {"size": part.size, "grid": part.shape, "origin": part.origin,
                     "young": part.young, "poisson": part.poisson, "density": part.density,
                     "voxels": int(part.inside.sum()), "solid_voxels": int(part.solid.sum())},
            "optimization": o.settings(),
            "iterations": self.iterations,
            "converged": self.converged,
            "time_s": round(self.time_s, 2),
            "objective": self.value,
            "fraction": self.fraction,
            "mass" if part.density > 0 else "volume": self.mass,
            "compliances": self.compliances,
            "frequencies": self.frequencies.tolist(),
            "stresses": self.stresses,
            "excess": self.excess,
            "joins": self.joins,
        }  # fmt: skip
        if self.history:  # (walls drawn and not optimized again have none)
            keys = ("objective", "fraction", "compliance", "frequency", "excess")
            out["before_projection"] = {k: self.history[k][self.place] for k in keys}
        if self.bound is not None:
            out["bound"] = {"value": self.bound.value, "possible": self.bound.possible,
                            "relaxed": self.bound.relaxed, "gap": self.bound.gap,
                            "iterations": self.bound.iterations,
                            "distance": self.distance}  # fmt: skip
        return out

    def fields(self) -> dict[str, np.ndarray]:
        """The fields of the voxels: the ``layout``, the ``density`` before it, the zones that
        are not to design (1: solid, -1: void) and, when the stresses are limited, the largest one
        of von Mises over the cases, over the one allowed (``stress``, zero in the void)."""
        part = self.part
        out = {"layout": self.layout.astype(float), "density": self.density,
               "zones": part.solid.astype(float) - (~part.inside)}  # fmt: skip
        if self.optimization.strength is not None:
            out["stress"] = self.optimization.strength.field(self.state.displacements, self.layout)
        return out
