"""Drop tests: a rigid striker of finite mass that meets a specimen at some speed, the force
that the specimen passes on, its impulse, the stroke, the time in contact and the speed of
the rebound (theory.md §418, §419).

The striker (:class:`Striker`) is rigid and moves along one axis; the specimen lies on a
rigid support and its own mass is neglected: fair while it is a small share of that of the
striker and its waves cross it many times during the impact
(:func:`wave_time` over the time in contact). The force on the support is then that on the
striker, ``F``, and its descent ``x`` obeys

    m x'' = m g - F,    x(0) = 0,  x'(0) = v,

until ``F`` falls back to zero: the striker leaves the specimen, at the speed of the
rebound, or it stays and comes to rest on it.

* :func:`drop_estimate`: at once, from the stiffness ``k`` of the specimen and the
  relaxation of its solid: a linear specimen of one viscoelastic solid whose Poisson's ratio
  does not relax takes the stiffness ``k`` times the relaxation function of the solid, and
  the motion is that of a linear system, solved exactly; :func:`drop_screen` does so for any
  number of stiffnesses at once, to rank the cells of a design space.
* :func:`drop_test`: on a model of the specimen, in large strains if it has them: a path
  of finite elements (:class:`~morphogen.homogenization.nonlinear.NonlinearFEProblem`), a
  body whose walls touch (:class:`~morphogen.contact.problem.ContactProblem`) or a frame of
  struts (:class:`~morphogen.lattices.nonlinear.NonlinearFrame`), the striker's equation
  integrated with it.

The peak force and the impulse are made dimensionless by :meth:`DropResult.normalized` as
Zhai, Mao and Arruda (2026) do, ``F* = F l / (N m v²)`` and ``I* = I / (N m v)``, for ``N``
layers of cells of the size ``l``.

>>> from morphogen.dynamics import Striker, drop_estimate
>>> drop = drop_estimate(1e5, Striker(mass=0.2, speed=1.0))     # N/m, kg, m/s: elastic
>>> round(drop.peak_force, 2), round(1e3 * drop.contact_time, 3)   # v √(k m), π √(m / k)
(141.42, 4.443)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.laws import relaxation_terms

#: The samples of :func:`drop_estimate` over ``π √(m / k)``, the time in contact of the
#: elastic specimen of the instantaneous stiffness
SAMPLES = 400
#: The steps of :func:`drop_test` over that time
STEPS = 60
#: The force at which the contact is over, a share of the largest one so far (two bodies that
#: part hold the striker by nothing but round-off)
OVER = 1e-6
#: The longest drop followed by default, in times in contact of the elastic specimen
LONGEST = 40.0


# -- the striker and its impact -------------------------------------------------------------


@dataclass(frozen=True)
class Striker:
    """A rigid striker: its ``mass``, its ``speed`` when it meets the specimen (downward,
    > 0) and the ``gravity`` that goes on pulling it (0 by default: its weight neglected),
    in consistent units (kg, m, s and N; or Mg, mm, s and N)."""

    mass: float
    speed: float
    gravity: float = 0.0

    def __post_init__(self) -> None:
        for name in ("mass", "speed"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"striker: {name} > 0, got {getattr(self, name)!r}")
            object.__setattr__(self, name, value)
        g = float(self.gravity)
        if not (math.isfinite(g) and g >= 0.0):
            raise ValueError(f"striker: gravity >= 0, got {self.gravity!r}")
        object.__setattr__(self, "gravity", g)

    @classmethod
    def from_height(cls, mass: float, height: float, gravity: float = 9.81) -> Striker:
        """A striker let go from ``height`` above the specimen: ``v = √(2 g h)``."""
        if not (float(height) > 0.0 and float(gravity) > 0.0):
            raise ValueError("striker: a height and a gravity > 0")
        return cls(mass, math.sqrt(2.0 * float(gravity) * float(height)), gravity)

    @property
    def momentum(self) -> float:
        """``m v``."""
        return self.mass * self.speed

    @property
    def energy(self) -> float:
        """``½ m v²``."""
        return 0.5 * self.mass * self.speed**2

    @property
    def weight(self) -> float:
        """``m g``."""
        return self.mass * self.gravity

    def to_config(self) -> dict:
        return {"mass": self.mass, "speed": self.speed, "gravity": self.gravity}

    @classmethod
    def from_config(cls, spec) -> Striker:
        """``{mass, speed, gravity}``, or ``height`` instead of the speed
        (:meth:`from_height`)."""
        if isinstance(spec, Striker):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("striker: a mapping {mass, speed, gravity} or {mass, height}")
        spec = dict(spec)
        unknown = sorted(set(spec) - {"mass", "speed", "height", "gravity"})
        if unknown:
            raise ValueError(f"striker: unknown keys {unknown}")
        if "mass" not in spec or ("speed" in spec) == ("height" in spec):
            raise ValueError("striker: its mass, and its speed or the height of its fall")
        if "height" in spec:
            return cls.from_height(**spec)
        return cls(**spec)


@dataclass
class DropResult:
    """An impact of a ``striker``: at the ``times`` from the first contact, the ``force``
    between it and the specimen (compression > 0), its ``stroke`` (the descent since the
    contact) and its ``speed`` (downward > 0). ``rebounds``: whether it left the specimen (the
    last time then) before the end of the calculation. ``peak`` and ``impulse`` hold the
    peak ``(time, force)`` and ``∫ F dt`` where they are known better than from the samples.
    ``response``: the result of the model of the specimen, if any; ``info``: about the
    calculation."""

    striker: Striker
    times: np.ndarray
    force: np.ndarray
    stroke: np.ndarray
    speed: np.ndarray
    rebounds: bool = False
    peak: tuple | None = None
    impulse: float | None = None
    response: object | None = field(default=None, repr=False)
    info: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("times", "force", "stroke", "speed"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float))
        if self.peak is None:
            self.peak = _parabola(self.times, self.force)
        if self.impulse is None:
            self.impulse = float(np.trapezoid(self.force, self.times))

    @property
    def peak_force(self) -> float:
        return float(self.peak[1])

    @property
    def peak_time(self) -> float:
        return float(self.peak[0])

    @property
    def max_stroke(self) -> float:
        """The largest descent of the striker."""
        return _parabola(self.times, self.stroke)[1]

    @property
    def contact_time(self) -> float:
        """The time in contact (``inf`` for a striker that did not leave the specimen)."""
        return float(self.times[-1]) if self.rebounds else math.inf

    @property
    def rebound_speed(self) -> float:
        """The upward speed at which the striker leaves the specimen (0 if it does not)."""
        return max(-float(self.speed[-1]), 0.0) if self.rebounds else 0.0

    @property
    def restitution(self) -> float:
        """The speed of the rebound over that of the impact."""
        return self.rebound_speed / self.striker.speed

    @property
    def absorbed_energy(self) -> float:
        """The energy left in the specimen at the end, ``∫ F dx``: what the striker brought
        and its weight added, less its energy at the end."""
        s = self.striker
        return (s.energy + s.weight * float(self.stroke[-1])
                - 0.5 * s.mass * float(self.speed[-1]) ** 2)  # fmt: skip

    def normalized(self, size: float, layers: float = 1.0) -> dict[str, float]:
        """The transmitted peak force ``F* = F l / (N m v²)``, the transmitted impulse ``I*
        = I / (N m v)`` and their mean ``Ω`` for ``layers`` ``N`` of cells of the size
        ``size`` ``l`` (Zhai, Mao and Arruda 2026). Without gravity ``N I*`` is 1 for a
        striker that stops and 2 for one that bounces back at its speed."""
        s = self.striker
        force = self.peak_force * float(size) / (float(layers) * s.mass * s.speed**2)
        impulse = float(self.impulse) / (float(layers) * s.momentum)
        return {"peak_force": force, "impulse": impulse, "transmission": 0.5 * (force + impulse)}

    def rows(self) -> list[dict]:
        """One row per time: ``time``, ``force``, ``stroke``, ``speed``."""
        columns = (self.times, self.force, self.stroke, self.speed)
        names = ("time", "force", "stroke", "speed")
        return [
            dict(zip(names, map(float, row), strict=True)) for row in zip(*columns, strict=True)
        ]

    def summary(self) -> dict[str, float]:
        """The measures of the impact by name, in the units of the striker."""
        return {
            "peak force": self.peak_force,
            "time of the peak": self.peak_time,
            "impulse": float(self.impulse),
            "impulse / momentum": float(self.impulse) / self.striker.momentum,
            "largest stroke": self.max_stroke,
            "time in contact": self.contact_time,
            "rebound speed": self.rebound_speed,
            "restitution": self.restitution,
            "absorbed energy": self.absorbed_energy,
            "absorbed energy / impact energy": self.absorbed_energy / self.striker.energy,
        }


def _parabola(t, y) -> tuple[float, float]:
    """The largest value of samples and its time, by the parabola of the three samples
    around the largest."""
    k = int(np.argmax(y))
    if k in (0, len(y) - 1):
        return float(t[k]), float(y[k])
    x, v = np.asarray(t[k - 1 : k + 2]) - t[k], np.asarray(y[k - 1 : k + 2], dtype=float)
    left, right = (v[0] - v[1]) / x[0], (v[2] - v[1]) / x[2]
    curvature = (right - left) / (x[2] - x[0])
    if not curvature < 0.0:
        return float(t[k]), float(v[1])
    slope = left - curvature * x[0]
    at = -0.5 * slope / curvature
    return float(t[k] + at), float(v[1] + at * (slope + curvature * at))


# -- at once: a linear specimen ---------------------------------------------------------------


def _systems(stiffness, striker: Striker, g, tau) -> np.ndarray:
    """The matrices ``A`` of the motion ``y' = A y`` of a striker on linear specimens of
    instantaneous stiffnesses ``k``: ``y = (x, v, ∫F, h_1, ..., h_n, 1)``, ``h_i`` the
    stroke that the branch ``i`` still carries (``h_i' = v - h_i / τ_i``) and ``F = k ((1 - Σ
    g_i) x + Σ g_i h_i)``."""
    k = np.asarray(stiffness, dtype=float).reshape(-1)
    n = len(g)
    a = np.zeros((len(k), n + 4, n + 4))
    a[:, 0, 1] = 1.0
    a[:, 1, 0] = -k / striker.mass * (1.0 - g.sum())
    a[:, 1, 3 : 3 + n] = -np.outer(k / striker.mass, g)
    a[:, 1, -1] = striker.gravity
    a[:, 2, 0] = k * (1.0 - g.sum())
    a[:, 2, 3 : 3 + n] = np.outer(k, g)
    for i in range(n):
        a[:, 3 + i, 1] = 1.0
        a[:, 3 + i, 3 + i] = -1.0 / tau[i]
    return a


def _start(count: int, n: int, striker: Striker) -> np.ndarray:
    y = np.zeros((count, n + 4))
    y[:, 1], y[:, -1] = striker.speed, 1.0
    return y


def drop_estimate(stiffness: float, striker, relaxation=None, *, duration: float | None = None,
                  samples: int = SAMPLES) -> DropResult:  # fmt: skip
    """The impact of a ``striker`` (:class:`Striker` or its configuration) on a linear
    specimen of ``stiffness`` (its force over its shortening, that of its instantaneous
    response), whose solid relaxes as ``relaxation`` says (:func:`~morphogen.homogenization.
    laws.relaxation_terms`; None: elastic). Exact for a specimen of one solid of a constant
    Poisson's ratio, in small strains, whose walls do not touch and whose mass is neglected
    (theory.md §418): sampled ``samples`` times over ``π √(m / k)``, until the striker leaves
    the specimen, or for ``duration`` (by default 40 such times: a striker still there then
    stays)."""
    from scipy.linalg import expm
    from scipy.optimize import brentq

    striker = Striker.from_config(striker)
    k = float(stiffness)
    if not (math.isfinite(k) and k > 0.0):
        raise ValueError(f"stiffness: > 0, got {stiffness!r}")
    g, tau = relaxation_terms(relaxation)
    a = _systems(k, striker, g, tau)[0]
    span = math.pi * math.sqrt(striker.mass / k)
    dt = span / int(samples)
    longest = LONGEST * span if duration is None else float(duration)
    if not longest > 0.0:
        raise ValueError(f"duration: > 0, got {duration!r}")
    step = expm(a * dt)
    row = a[2]  # the force, as a function of the state
    y = _start(1, len(g), striker)[0]
    out, left = [y], False
    for _ in range(max(math.ceil(longest / dt - 1e-9), 1)):
        new = step @ y
        if row @ new <= 0.0:  # the end of the contact, in this interval
            begin = 0.0 if len(out) > 1 else 1e-6 * dt  # (no force at the first contact)
            end = brentq(lambda s, y=y: row @ (expm(a * s) @ y), begin, dt, xtol=1e-12 * dt)
            out.append(expm(a * end) @ y)
            left = True
            break
        y = new
        out.append(y)
    states = np.array(out)
    times = dt * np.arange(len(states))
    if left:
        times[-1] = times[-2] + end
    force = states @ row
    force[0] = 0.0
    if left:
        force[-1] = 0.0
    # the peak: where the force is stationary, between the samples around the largest
    top = int(np.argmax(force))
    peak = (float(times[top]), float(force[top]))
    if 0 < top < len(force) - 1:
        rate = row @ a
        lower, width = states[top - 1], times[top + 1] - times[top - 1]
        if rate @ lower > 0.0 > rate @ states[top + 1]:
            at = brentq(lambda s: rate @ (expm(a * s) @ lower), 0.0, width, xtol=1e-12 * dt)
            peak = (float(times[top - 1] + at), float(row @ (expm(a * at) @ lower)))
    return DropResult(striker, times, force, states[:, 0], states[:, 1], left, peak,
                      float(states[-1, 2]),
                      info={"model": "linear", "stiffness": k, "terms": len(g)})  # fmt: skip


def drop_screen(stiffnesses, striker, relaxation=None, *, samples: int = 200,
                longest: float = LONGEST) -> dict[str, np.ndarray]:  # fmt: skip
    """:func:`drop_estimate` for many ``stiffnesses`` at once (the cells of a design space):
    the arrays ``peak_force``, ``impulse``, ``max_stroke``, ``contact_time`` (``inf`` for a
    striker that has not left within ``longest`` times ``π √(m / k)``), ``rebound_speed``
    and ``absorbed_energy``, one value per stiffness; the peaks from the parabola of three
    samples, the ends of the contacts from a cubic of the force."""
    from scipy.linalg import expm

    striker = Striker.from_config(striker)
    k = np.asarray(stiffnesses, dtype=float).reshape(-1)
    if np.any(~(k > 0.0)) or not np.all(np.isfinite(k)):
        raise ValueError("stiffnesses: > 0")
    g, tau = relaxation_terms(relaxation)
    a = _systems(k, striker, g, tau)
    dt = math.pi * np.sqrt(striker.mass / k) / int(samples)
    step = expm(a * dt[:, None, None])
    row = a[:, 2]
    rate = np.einsum("ki,kij->kj", row, a)

    def at(vector, state):
        return np.einsum("ki,ki->k", vector, state)

    y = _start(len(k), len(g), striker)
    peak, stroke = np.zeros(len(k)), np.zeros(len(k))
    ends, final = np.full(len(k), np.inf), y.copy()
    going = np.ones(len(k), dtype=bool)
    force = np.zeros(len(k))
    before = (force.copy(), y[:, 0].copy())  # the samples before the last one
    for n in range(round(longest * samples)):
        new = np.einsum("kij,kj->ki", step, y)
        now = at(row, new)
        for best, older, mid, late in ((peak, before[0], force, now),
                                       (stroke, before[1], y[:, 0], new[:, 0])):  # fmt: skip
            bend = older - 2.0 * mid + late
            crest = going & (mid >= older) & (mid >= late) & (bend < 0.0)
            tops = mid - (late - older) ** 2 / (8.0 * np.where(crest, bend, 1.0))
            best[crest] = np.maximum(best, tops)[crest]
            best[going] = np.maximum(best, late)[going]
        leaves = going & (now <= 0.0)
        if leaves.any():
            i = np.flatnonzero(leaves)
            f0, f1 = force[i], now[i]
            d0, d1 = at(rate, y)[i] * dt[i], at(rate, new)[i] * dt[i]
            s = f0 / np.maximum(f0 - f1, 1e-300)
            for _ in range(4):  # Newton's method on the cubic of the force
                value = (f0 + d0 * s + (3.0 * (f1 - f0) - 2.0 * d0 - d1) * s**2
                         + (2.0 * (f0 - f1) + d0 + d1) * s**3)  # fmt: skip
                slope = (d0 + 2.0 * (3.0 * (f1 - f0) - 2.0 * d0 - d1) * s
                         + 3.0 * (2.0 * (f0 - f1) + d0 + d1) * s**2)  # fmt: skip
                s = np.clip(s - value / np.where(slope == 0.0, -1.0, slope), 0.0, 1.0)
            part = expm(a[i] * (s * dt[i])[:, None, None])
            final[i] = np.einsum("kij,kj->ki", part, y[i])
            ends[i] = (n + s) * dt[i]
            going[i] = False
        before = (force, y[:, 0])
        y, force = new, now
        if not going.any():
            break
    final[going] = y[going]
    left = np.isfinite(ends)
    return {
        "peak_force": peak,
        "impulse": final[:, 2].copy(),
        "max_stroke": stroke,
        "contact_time": ends,
        "rebound_speed": np.where(left, np.maximum(-final[:, 1], 0.0), 0.0),
        "absorbed_energy": striker.energy + striker.weight * final[:, 0]
        - 0.5 * striker.mass * final[:, 1] ** 2,
    }  # fmt: skip


def wave_time(height: float, modulus: float, density: float) -> float:
    """The time of a wave along a specimen of ``height`` and back, ``2 h √(ρ / M)``, of its
    effective ``modulus`` along the axis and ``density``: the mass of the specimen is
    negligible while the contact lasts many such times."""
    if not (height > 0.0 and modulus > 0.0 and density > 0.0):
        raise ValueError("wave_time: a height, a modulus and a density > 0")
    return 2.0 * float(height) * math.sqrt(float(density) / float(modulus))


# -- with a model of the specimen --------------------------------------------------------------


class StrikerMotion:
    """The motion of a :class:`Striker` integrated with that of a specimen whose force is
    known once its shortening is (Verlet's scheme with velocities): from the last converged
    time, the stroke is ``x + v s + ½ a s²`` a time ``s`` later (:meth:`position`); the
    force found there gives the new acceleration ``g - F / m``, and the speed takes the mean
    of the two (:meth:`advance`). Of second order, and stable while a step is short of ``2
    √(m / k)``, ``k`` the tangent stiffness; the first contact and the end of the contact
    are found between the steps."""

    def __init__(self, striker: Striker):
        self.striker = striker
        self.t = self.x = 0.0
        self.v = striker.speed
        self.a = striker.gravity
        self.rows = [(0.0, 0.0, 0.0, striker.speed)]
        self.left = False
        self.stiffest = 0.0  # the largest ω dt of the steps
        self.largest = 0.0  # the largest force

    def position(self, t: float) -> float:
        """The stroke at the time ``t`` after the last converged one."""
        s = t - self.t
        return self.x + s * (self.v + 0.5 * self.a * s)

    def advance(self, t: float, force: float) -> bool:
        """The force found at the stroke of the time ``t``: whether the contact is over (its
        end, where the force vanishes, then replaces ``t``)."""
        s, x = t - self.t, self.position(t)
        before, stroke = self.rows[-1][1], x - self.x
        if len(self.rows) > 1 and stroke != 0.0:
            slope = (force - before) / stroke
            if slope > 0.0:
                self.stiffest = max(self.stiffest, s * math.sqrt(slope / self.striker.mass))
        self.largest = max(self.largest, force)
        if force <= OVER * self.largest and len(self.rows) > 1:
            part = min(before / max(before - force, 1e-300), 1.0)
            s, t, force, self.left = part * s, self.t + part * s, 0.0, True
            x = self.x + s * (self.v + 0.5 * self.a * s)
        a = self.striker.gravity - force / self.striker.mass
        self.v += 0.5 * s * (self.a + a)
        self.t, self.x, self.a = t, x, a
        self.rows.append((t, force, x, self.v))
        return self.left

    def result(self, response=None, info=None) -> DropResult:
        """The impact so far."""
        t, force, x, v = np.array(self.rows).T
        out = DropResult(self.striker, t, force, x, v, self.left, response=response,
                         info={"steps": len(t) - 1, "stability": self.stiffest / 2.0,
                               **(info or {})})  # fmt: skip
        if self.stiffest > 1.0 and "warning" not in out.info:
            out.info["warning"] = (
                "the specimen stiffened beyond what the steps follow well (ω dt up to "
                f"{self.stiffest:.2f}): more steps"
            )
        return out


def _axis(axis) -> int:
    if isinstance(axis, str) and axis.lower() in ("x", "y", "z"):
        return "xyz".index(axis.lower())
    if axis in (0, 1, 2):
        return int(axis)
    raise ValueError(f"axis: x, y, z (or 0, 1, 2), got {axis!r}")


def _clock(stiffness: float, striker: Striker, steps: int, duration) -> tuple[float, int]:
    """The step of a drop on a specimen of an instantaneous stiffness, and the number of the
    steps to its longest duration."""
    if not (math.isfinite(stiffness) and stiffness > 0.0):
        raise ValueError(f"drop test: a specimen without stiffness along the axis ({stiffness:g})")
    span = math.pi * math.sqrt(striker.mass / stiffness)
    dt = span / int(steps)
    longest = LONGEST * span if duration is None else float(duration)
    if not longest > 0.0:
        raise ValueError(f"duration: > 0, got {duration!r}")
    return dt, max(math.ceil(longest / dt - 1e-9), 1)


def drop_test(problem, striker, *, axis="z", lateral: str = "free", steps: int = STEPS,
              duration: float | None = None, area: float | None = None,
              height: float | None = None, stop=None, **options) -> DropResult:  # fmt: skip
    """The impact of a ``striker`` on a model of a specimen, on a rigid support
    (theory.md §419), in ``steps`` steps over the time ``π √(m / k)`` of its instantaneous
    stiffness (found first, by a small and fast shortening), until the striker leaves it, or
    for ``duration`` (by default 40 such times). ``problem``:

    * a path of finite elements (:class:`~morphogen.homogenization.nonlinear.
      NonlinearFEProblem`; or any solver of loading paths): the strain of its box along
      ``axis`` is ``-x / height`` and the force that of its stress over ``area`` (by default
      the height and the section of the box; a periodic cell stands so for a specimen of
      many cells), free or held across the axis (``lateral="fixed"``: no strain there).
      A box larger than the specimen across the axis and the conditions ``mixed`` (whose
      strains across the axis are zero, but which then hold nothing) make the frictionless
      platens of a finite specimen;
    * a body whose surfaces touch (:class:`~morphogen.contact.problem.ContactProblem`): its
      lowest nodes along ``axis`` are held along it and its highest ones pushed by the
      striker, free to slide across the axis or not (``lateral="fixed"``: glued to both);
      three of the lowest ones hold its rigid motions otherwise; ``fixed``: other
      conditions, ``(nodes, components, value)``, instead of those of the lowest nodes;
    * a frame of struts (:class:`~morphogen.lattices.nonlinear.NonlinearFrame`): ``fixed``
      and ``driven``, its degrees of freedom held and those that follow the striker (value
      per unit of stroke: -1 along the axis), and the ``relaxation`` of its solid.

    ``stop(time, stroke, force)`` may end it early; ``options`` go to the solver."""
    striker = Striker.from_config(striker)
    axis = _axis(axis)
    if lateral not in ("free", "fixed"):
        raise ValueError("lateral: free or fixed")
    if int(steps) < 4:
        raise ValueError("steps: at least 4 over the elastic time in contact")
    keywords = dict(axis=axis, lateral=lateral, steps=int(steps), duration=duration, stop=stop)
    from morphogen.lattices.nonlinear import NonlinearFrame

    if isinstance(problem, NonlinearFrame):
        return _drop_frame(problem, striker, **keywords, **options)
    from morphogen.fracture.cohesive import CohesiveProblem

    if isinstance(problem, CohesiveProblem):
        return _drop_body(problem, striker, **keywords, **options)
    if not hasattr(problem, "run") or not hasattr(problem, "box_volume"):
        raise TypeError("drop test: a path of finite elements, a contact problem or a "
                        "nonlinear frame")  # fmt: skip
    return _drop_path(problem, striker, area=area, height=height, **keywords, **options)


def _box(problem) -> np.ndarray:
    """The edges of the box of a problem of homogenization, of a mesh or of an image."""
    mesh = getattr(problem, "mesh", None)
    if mesh is not None and hasattr(mesh, "lower"):
        return np.asarray(mesh.upper, dtype=float) - np.asarray(mesh.lower, dtype=float)
    for name in ("image", "_image"):
        image = getattr(problem, name, None)
        if image is not None:
            return np.asarray(image.shape, dtype=float) * np.asarray(image.spacing, dtype=float)
    raise TypeError("drop test: a problem without a box; give its area and height")


def _drop_path(problem, striker, *, axis, lateral, steps, duration, stop, area, height,
               **options) -> DropResult:  # fmt: skip
    """:func:`drop_test` on a solver of loading paths: a path whose strain along the axis is
    that of the striker, told of the stress of each step."""
    from morphogen.homogenization.paths import LoadingPath

    lengths = _box(problem)
    height = float(lengths[axis]) if height is None else float(height)
    section = problem.box_volume / lengths[axis]
    area = float(section) if area is None else float(area)
    if not (height > 0.0 and area > 0.0):
        raise ValueError("drop test: a height and an area > 0")
    # mixed conditions hold the faces of the box plane: a specimen inside a larger box is free
    # across the axis whatever its strains there
    controls = [lateral == "fixed" or getattr(problem, "bc", None) == "mixed"] * 6
    controls[axis] = True
    probe = np.zeros(6)
    probe[axis] = -1e-6
    swift = 1e-9 * math.sqrt(striker.mass * height / area)  # far below any time of the impact
    first = problem.run(LoadingPath((0.0, swift), (np.zeros(6), probe), controls, (), (1,)))
    stiffness = area / height * float(first.stress[-1, axis]) / -1e-6
    dt, count = _clock(stiffness, striker, steps, duration)
    motion = StrikerMotion(striker)

    class StrikerPath(LoadingPath):
        """The strain of the box under the striker."""

        def at(self, t):
            values = np.zeros(6)
            values[axis] = -motion.position(t) / height
            return values, 0.0

    monitor = options.pop("monitor", None)

    def follow(state) -> bool:
        force = -area * float(state.stress[axis])
        over = motion.advance(state.time, force)
        if monitor is not None and monitor(state):
            over = True
        return over or (stop is not None and bool(stop(motion.t, motion.x, force)))

    path = StrikerPath((0.0, count * dt), (np.zeros(6), probe), controls, (), (count,))
    response = problem.run(path, monitor=follow, **options)
    values = np.where(np.array(controls), response.strain, 0.0)
    response.path = LoadingPath(tuple(response.times), values, controls, (), (1,))
    return motion.result(response, {"model": "finite elements", "stiffness": stiffness,
                                    "height": height, "area": area})  # fmt: skip


def _drop_body(problem, striker, *, axis, lateral, steps, duration, stop, fixed=None,
               **options) -> DropResult:  # fmt: skip
    """:func:`drop_test` on a body whose surfaces touch: its highest nodes follow the
    striker, their reactions its force."""
    nodes = np.asarray(problem.mesh.nodes, dtype=float)
    used = np.unique(problem.mesh.elements)
    x = nodes[used, axis]
    reach = 1e-6 * float(np.ptp(x))
    top, base = used[x >= x.max() - reach], used[x <= x.min() + reach]
    others = [c for c in range(3) if c != axis]
    if fixed is None:
        fixed = [(base, axis, 0.0)]
        if lateral == "fixed":
            fixed.append((base, others, 0.0))
        else:  # the rigid motions across the axis: a node held, another one along a line
            spread = nodes[base][:, others]
            first = int(base[np.argmin(np.linalg.norm(spread - spread.mean(axis=0), axis=1))])
            away = nodes[base][:, others] - nodes[first, others]
            far = int(np.argmax(np.abs(away[:, 0])))
            fixed += [(np.array([first]), others, 0.0), (base[far : far + 1], others[1], 0.0)]
    sides = [(top, others, 0.0)] if lateral == "fixed" else []
    pushed = 3 * top + axis

    def conditions(course):
        return [(top, axis, course), *sides, *fixed]

    size = float(np.ptp(x))
    probe = 1e-6 * size
    swift = 1e-9 * math.sqrt(striker.mass / max(size, 1e-300))
    seen: dict = {}

    def reaction(load, displacement, forces) -> bool:
        seen["force"] = -float(forces[pushed].sum())
        return False

    problem.run(conditions(-probe), steps=1, duration=swift, monitor=reaction, **options)
    stiffness = seen["force"] / probe
    dt, count = _clock(stiffness, striker, steps, duration)
    motion = StrikerMotion(striker)
    span = count * dt

    def follow(load, displacement, forces) -> bool:
        over = motion.advance(load * span, -float(forces[pushed].sum()))
        return over or (stop is not None and bool(stop(motion.t, motion.x, motion.rows[-1][1])))

    response = problem.run(conditions(lambda load: -motion.position(load * span)), steps=count,
                           duration=span, monitor=follow, **options)  # fmt: skip
    return motion.result(response, {"model": "contact", "stiffness": stiffness})


def _drop_frame(frame, striker, *, axis, lateral, steps, duration, stop, fixed=None, driven=None,
                relaxation=None, **options) -> DropResult:  # fmt: skip
    """:func:`drop_test` on a frame of struts in large rotations."""
    if driven is None:
        x = frame.X[:, axis]
        reach = 1e-6 * float(np.ptp(x))
        others = [c for c in range(3) if c != axis]
        held = others if lateral == "fixed" else []
        top, base = np.flatnonzero(x >= x.max() - reach), np.flatnonzero(x <= x.min() + reach)
        driven = {frame.dof(n, axis): -1.0 for n in top}
        standing = {frame.dof(n, c): 0.0 for n in base for c in (axis, *held)}
        standing.update({frame.dof(n, c): 0.0 for n in top for c in held})
        fixed = {**standing, **(fixed or {})}
    fixed = dict(fixed or {})
    probe = 1e-6 * float(np.ptp(frame.X, axis=0).max())
    first = frame.march(fixed, driven, lambda t: probe * t, duration=1.0, steps=1, **options)
    stiffness = float(first.force[-1]) / probe
    dt, count = _clock(stiffness, striker, steps, duration)
    motion = StrikerMotion(striker)

    def follow(t, stroke, force) -> bool:
        over = motion.advance(t, force)
        return over or (stop is not None and bool(stop(motion.t, motion.x, force)))

    response = frame.march(fixed, driven, motion.position, duration=count * dt, steps=count,
                           relaxation=relaxation, monitor=follow, **options)  # fmt: skip
    info = {"model": "frame", "stiffness": stiffness}
    if not response.info["converged"]:
        info["warning"] = f"no equilibrium of the frame after {motion.t:g}: the drop ends there"
    return motion.result(response, info)


__all__ = ["DropResult", "Striker", "StrikerMotion", "drop_estimate", "drop_screen", "drop_test",
           "wave_time"]  # fmt: skip
