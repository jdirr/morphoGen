"""Phases and hardness of a low-alloy steel heated and cooled many times, as the weld metal
of a wall that the next beads heat again (theory notes §366).

:class:`MulticycleSteel` follows the points of a part along their temperatures, with the
interface of the models of :mod:`morphogen.laser.metallurgy`. Every heating above ``Ac1``
turns the point, or a part of it, back into austenite; what forms when it cools again takes
the place of what was there, and the rest stays. Each step is a published law, none of them
fitted here:

* **austenite on heating**: the lever rule between Andrews's (1965) ``Ac1`` and ``Ac3``
  (:meth:`~morphogen.laser.metallurgy.TransformationHardening.austenite`);
* **its grains** grow by the isothermal law of Hodgson & Gibbs (1992) for C–Mn steels,
  ``d⁷ = d₀⁷ + 1.45×10²⁷ t exp(−400,000/RT)`` (µm, s), added up over the steps, up to the
  solidus;
* **ferrite, pearlite and bainite on cooling** by the kinetics of Li, Niebuhr, Meekisho &
  Atteridge (1998), after Kirkaldy: the time to form a fraction ``X`` at a temperature is
  ``F(composition) S(X) / (2^{aG} ΔT^n exp(−Q/RT))``, ``G`` the ASTM number of the
  austenite grains; the parts of this time spent at each temperature add up (Scheil's
  rule). Ferrite forms below ``Ae3``, up to the lever rule, pearlite below ``Ae1`` (Grange
  1961), both until the start of bainite, which forms down to ``Ms``;
* **martensite** below ``Ms`` by Koistinen & Marburger's law, the carbon that the ferrite
  rejects lowering ``Ms``; it tempers later as in :mod:`~morphogen.laser.metallurgy`;
* **hardness**: martensite and bainite by Maynier, Jungmann & Dollet (1978); ferrite–pearlite
  by Pickering's (1978) tensile strength of these steels from their composition, their
  pearlite and their ferrite grains (:func:`ferrite_pearlite_hardness`), the grains by
  Hodgson & Gibbs from those of the austenite and the cooling rate
  (:func:`ferrite_grain`). Maynier's ferrite–pearlite, made for steels of 0.2 to 0.5 %
  carbon, does not know the grains, and is far too soft for a weld metal of 0.07 %.

What it leaves out: the texture and the columnar grains of the solidification, acicular
ferrite as such, the tempering of bainite, precipitation.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .metallurgy import (
    C_EUTECTOID,
    C_FERRITE,
    Tempering,
    TransformationHardening,
    _composition,
    _Model,
    _tempering_step,
    andrews_ac,
    andrews_ms,
    maynier_hardness,
)

#: Gas constant (J mol⁻¹ K⁻¹) and the activation energy of Li et al.'s kinetics (J mol⁻¹)
_R, _Q = 8.314, 115060.0
#: Slope of Grange's Ae3 with the carbon (K per wt%)
_AE3_SLOPE = 323.0 / 1.8


def grange_ae(carbon, comp) -> tuple:
    """``Ae1`` and ``Ae3`` (°C) by Grange's (1961) formulas, for an austenite of carbon
    ``carbon`` (wt%)."""
    c = _composition(comp)
    ae1 = (1333.0 - 25.0 * c["Mn"] + 40.0 * c["Si"] - 26.0 * c["Ni"] + 42.0 * c["Cr"] - 32.0) / 1.8
    ae3 = (1570.0 - 25.0 * c["Mn"] + 80.0 * c["Si"] - 32.0 * c["Ni"] - 3.0 * c["Cr"] - 32.0) / 1.8
    return ae1, ae3 - _AE3_SLOPE * np.asarray(carbon, dtype=float)


def bainite_start(carbon, comp):
    """Start of bainite ``Bs`` (°C) by Li et al. (1998), after Kirkaldy."""
    c = _composition(comp)
    return (637.0 - 58.0 * np.asarray(carbon, dtype=float) - 35.0 * c["Mn"] - 15.0 * c["Ni"]
            - 34.0 * c["Cr"] - 41.0 * c["Mo"])  # fmt: skip


def astm_number(diameter):
    """The ASTM grain size number of equiaxed grains of planar ``diameter`` (µm)."""
    intercept = math.sqrt(math.pi / 4.0) * np.asarray(diameter, dtype=float) * 1e-3
    return -3.2877 - 6.6439 * np.log10(intercept)


def ferrite_grain(austenite_grain, rate, comp):
    """Ferrite grain (µm) that austenite grains (µm) leave when they transform while cooling
    at ``rate`` (K/s): Hodgson & Gibbs (1992), C–Mn steels, ``Ceq = C + Mn/6``."""
    c = _composition(comp)
    ceq = c["C"] + c["Mn"] / 6.0
    slow = np.maximum(np.asarray(rate, dtype=float), 1e-3) ** -0.5
    limit = 22.0 * (1.0 - np.exp(-0.015 * np.asarray(austenite_grain, dtype=float)))
    if ceq < 0.35:
        return -0.4 + 6.37 * ceq + (24.2 - 59.0 * ceq) * slow + limit
    return np.maximum(22.6 - 57.0 * ceq, 0.0) + 3.0 * slow + limit


def ferrite_pearlite_hardness(comp, grain, pearlite):
    """Vickers hardness of ferrite–pearlite of ferrite ``grain`` (µm) and of a fraction
    ``pearlite``: the tensile strength of Pickering (1978), ``294 + 27.7 Mn + 83 Si + 385
    f_P + 7.7 d^(−1/2)`` (MPa, ``d`` in mm), over 3.2 (the ratio of the tables of ISO 18265
    at these hardnesses)."""
    c = _composition(comp)
    strength = (294.0 + 27.7 * c["Mn"] + 83.0 * c["Si"] + 385.0 * np.asarray(pearlite, dtype=float)
                + 7.7 / np.sqrt(np.asarray(grain, dtype=float) * 1e-3))  # fmt: skip
    return strength / 3.2


def _reaction_table():
    """``S(X) = ∫ dX / (X^{0.4(1−X)} (1−X)^{0.4X})`` of Li et al., on a grid of ``X``."""
    x = np.concatenate([[0.0], np.geomspace(1e-6, 1e-2, 60), np.linspace(0.01, 1.0, 400)[1:]])
    mid = 0.5 * (x[1:] + x[:-1])
    s = np.diff(x) / (mid ** (0.4 * (1.0 - mid)) * (1.0 - mid) ** (0.4 * mid))
    s[0] = x[1] ** 0.6 / 0.6  # the singular end
    return x, np.concatenate([[0.0], np.cumsum(s)])


_X, _S = _reaction_table()


def _fraction(u):
    """``X`` at which ``S(X) = u``."""
    return np.interp(u, _S, _X)


@dataclass
class MulticycleSteel(_Model):
    """A C–Mn or low-alloy steel over many thermal cycles (see the module): its
    ``composition`` (wt%), ``Ac1`` and ``Ac3`` (°C, Andrews's by default) raised by
    ``superheat``, ``solidus`` (°C), the grains of the austenite when it forms
    ``first_grain`` (µm), or a fixed ``grain`` (µm) in place of their growth, the hardness
    ``matrix_hardness`` of what is there at the start (ferrite–pearlite of 20 µm by
    default), ``tempering`` of the martensite, ``step_limit`` (K): the largest change of
    temperature in one step of the kinetics."""

    composition: dict = field(default_factory=lambda: {"C": 0.07, "Mn": 1.5, "Si": 0.85})
    ac1: float | None = None
    ac3: float | None = None
    superheat: float = 0.0
    solidus: float = 1480.0
    first_grain: float = 10.0
    grain: float | None = None
    matrix_hardness: float | None = None
    km: float = 0.011
    tempering: Tempering = field(default_factory=Tempering)
    ambient: float = 20.0
    step_limit: float = 10.0

    austenite = TransformationHardening.austenite

    def __post_init__(self):
        self.composition = _composition(self.composition)
        self.tempering = Tempering.from_config(self.tempering)
        ac1, ac3 = andrews_ac(self.composition)
        self.ac1 = float(self.ac1 if self.ac1 is not None else ac1)
        self.ac3 = float(self.ac3 if self.ac3 is not None else ac3)
        if not self.ac1 < self.ac3:
            raise ValueError("Ac1 < Ac3")
        if not (self.first_grain > 0 and (self.grain is None or self.grain > 0)):
            raise ValueError("first_grain and grain must be positive")
        if not self.step_limit > 0:
            raise ValueError("step_limit must be positive")
        if self.matrix_hardness is None:
            share = self._pearlite_share(self.composition["C"])
            self.matrix_hardness = float(ferrite_pearlite_hardness(self.composition, 20.0, share))
        self.onset = self.a1
        c = self.composition
        self._alloy = {
            "ferrite": 1.00 + 1.78 * c["Mn"] + 0.31 * c["Si"] + 1.12 * c["Ni"] + 2.70 * c["Cr"]
            + 4.06 * c["Mo"],
            "pearlite": -4.25 + 4.36 * c["Mn"] + 0.44 * c["Si"] + 1.71 * c["Ni"] + 3.33 * c["Cr"]
            + 5.19 * math.sqrt(max(c["Mo"], 0.0)),
            "bainite": -10.23 + 0.85 * c["Mn"] + 0.55 * c["Ni"] + 0.90 * c["Cr"]
            + 0.36 * c["Mo"],
        }  # fmt: skip

    a1 = TransformationHardening.a1
    a3 = TransformationHardening.a3

    def _pearlite_share(self, carbon) -> float:
        ae1, ae3 = grange_ae(carbon, self.composition)
        rich = np.asarray(carbon) + np.maximum(ae3 - ae1, 0.0) / _AE3_SLOPE
        return np.clip((np.asarray(carbon) - C_FERRITE) / (rich - C_FERRITE), 0.0, 1.0)

    def initial_state(self, n: int) -> dict:
        state = self._base_state(n)
        zero = ("austenite", "ferrite", "pearlite", "bainite", "martensite", "pool", "pool_b",
                "pool_m", "clock_f", "clock_p", "clock_b", "old_ferrite", "old_pearlite",
                "old_bainite", "old_martensite", "old_sum", "ptemper", "old_ptemper",
                "cycles")  # fmt: skip
        state.update({name: np.zeros(n) for name in zero})
        state.update(
            matrix=np.ones(n),
            old_hm=np.zeros(n),
            carbon=np.full(n, self.composition["C"]),
            size=np.full(n, float(self.grain or self.first_grain)),
            rate=np.full(n, np.nan),
        )
        return state

    # -- the hardness of what formed in the present cycle ------------------------------------

    def _products(self, state):
        """Hardnesses of the ferrite–pearlite, bainite and martensite of the present cycle."""
        rate = np.where(np.isfinite(state["rate"]), state["rate"], 1.0)
        hm, hb, _ = maynier_hardness(state["carbon"], self.composition, rate)
        both = state["ferrite"] + state["pearlite"]
        share = np.divide(state["pearlite"], both, out=np.zeros_like(both), where=both > 0)
        grain = ferrite_grain(state["size"], rate, self.composition)
        return ferrite_pearlite_hardness(self.composition, grain, share), hb, hm

    def _store(self, state, where) -> None:
        """What the present cycle formed joins what was there before, at the points."""
        if not where.any():
            return
        hf, hb, hm = (np.broadcast_to(h, where.shape)[where] for h in self._products(state))
        f, p, b, m = (state[k][where] for k in ("ferrite", "pearlite", "bainite", "martensite"))
        state["old_sum"][where] += (f + p) * hf + b * hb
        old = state["old_martensite"][where]
        total = old + m
        share = np.divide(m, total, out=np.zeros_like(m), where=total > 0)  # of the new one
        for name, new in (("old_hm", hm), ("old_ptemper", state["ptemper"][where])):
            state[name][where] += share * (new - state[name][where])
        state["ptemper"][where] = 0.0
        for name, new in (("ferrite", f), ("pearlite", p), ("bainite", b), ("martensite", m)):
            state[f"old_{name}"][where] += new
            state[name][where] = 0.0

    def step(self, state, t_old, t_new, dt) -> None:
        """One step of the temperatures of the points (°C), ``dt`` seconds, cut so that no
        point changes by more than ``step_limit``."""
        t_old = np.asarray(t_old, dtype=float)
        t_new = np.asarray(t_new, dtype=float)
        top = float(np.abs(t_new - t_old).max(initial=0.0))
        busy = (state["austenite"] > 0) | (np.maximum(t_old, t_new) > self.a1)
        count = max(1, min(400, math.ceil(top / self.step_limit))) if busy.any() else 1
        for s in range(count):
            a = t_old + (t_new - t_old) * s / count
            b = t_old + (t_new - t_old) * (s + 1) / count
            self._substep(state, a, b, dt / count)
        done = self._track(state, t_old, t_new, dt)
        if done.any():
            self._complete(state, done)

    def _substep(self, state, t0, t1, dt) -> None:
        middle = 0.5 * (t0 + t1)
        kelvin = middle + 273.15
        self._temper(state, t1, dt)
        cross = (t0 > 700.0) & (t1 <= 700.0)
        state["rate"][cross] = ((t0 - t1) / dt)[cross]
        # heating: more austenite, from all that is there alike
        want, carbon = self.austenite(t1, np.full(t1.shape, self.composition["C"]))
        more = (t1 > t0) & (want > state["austenite"] + 1e-9)
        if more.any():
            self._store(state, more & (state["pool"] > state["austenite"]))
            had = state["austenite"][more]
            keep = (1.0 - want[more]) / np.maximum(1.0 - had, 1e-12)
            for name in ("matrix", "old_ferrite", "old_pearlite", "old_bainite",
                         "old_martensite", "old_sum"):  # fmt: skip
                state[name][more] *= keep
            state["cycles"][more & (state["austenite"] <= 0)] += 1
            if self.grain is None:
                state["size"][more] = (
                    had * state["size"][more] + (want[more] - had) * self.first_grain
                ) / want[more]
            state["austenite"][more] = state["pool"][more] = want[more]
            state["carbon"][more] = carbon[more]
            for name in ("clock_f", "clock_p", "clock_b", "pool_b", "pool_m"):
                state[name][more] = 0.0
        some = state["austenite"] > 1e-9
        if not some.any():
            return
        if self.grain is None:
            hot = some & (middle > self.a1)
            if hot.any():
                k = np.minimum(kelvin[hot], self.solidus + 273.15)
                growth = 1.45e27 * dt * np.exp(-400000.0 / (_R * k))
                state["size"][hot] = (state["size"][hot] ** 7 + growth) ** (1.0 / 7.0)
        self._decompose(state, np.flatnonzero(some), middle, t1, kelvin, dt)

    def _temper(self, state, t, dt) -> None:
        for phase, name in (("martensite", "ptemper"), ("old_martensite", "old_ptemper")):
            idx = np.flatnonzero((state[phase] > 0) & (t > self.tempering.t_min))
            if len(idx):
                state[name][idx] = _tempering_step(state[name][idx], t[idx], dt,
                                                   self.tempering.constant,
                                                   self.tempering.t_min)  # fmt: skip

    def _decompose(self, state, i, middle, end, kelvin, dt) -> None:
        """Ferrite, pearlite, bainite and martensite from the austenite of the points ``i``,
        each no more than what the others leave of it."""
        t, k, last = middle[i], kelvin[i], end[i]
        carbon, pool = state["carbon"][i], state["pool"][i]
        ae1, ae3 = grange_ae(carbon, self.composition)
        bs = np.minimum(bainite_start(carbon, self.composition), ae1)
        grain = astm_number(state["size"][i])
        speed = np.exp(-_Q / (_R * k)) * dt
        f, p, b, m = (state[n][i] for n in ("ferrite", "pearlite", "bainite", "martensite"))
        rich = carbon + np.maximum(ae3 - np.maximum(t, ae1), 0.0) / _AE3_SLOPE
        lever = np.where(rich > carbon, (rich - carbon) / (rich - C_FERRITE), 0.0)
        limit = 1.0 - self._pearlite_share(carbon)
        above = t > bs
        on = above & (t < ae3) & (lever > 0)
        pace = 2.0 ** (0.41 * grain) * np.maximum(ae3 - t, 0.0) ** 3
        pace *= speed * np.exp(-self._alloy["ferrite"] - 6.31 * carbon)
        clock = state["clock_f"][i] + np.where(on, pace, 0.0)
        state["clock_f"][i] = clock
        f = np.where(
            on, np.maximum(f, np.minimum(pool * lever * _fraction(clock), pool - p - b - m)), f
        )
        on = above & (t < ae1)
        pace = 2.0 ** (0.32 * grain) * np.maximum(ae1 - t, 0.0) ** 3
        pace *= speed * np.exp(-self._alloy["pearlite"] - 4.12 * carbon)
        clock = state["clock_p"][i] + np.where(on, pace, 0.0)
        state["clock_p"][i] = clock
        p = np.where(on, np.maximum(p, np.minimum(pool * (1.0 - limit) * _fraction(clock),
                                                  pool - f - b - m)), p)  # fmt: skip
        left = np.maximum(pool - f - p - b - m, 0.0)
        # the carbon that the ferrite and the pearlite leave in the rest of the austenite
        rest = left + b + m
        kept = np.where(rest > 1e-6, (pool * carbon - C_FERRITE * f - C_EUTECTOID * p)
                        / np.maximum(rest, 1e-6), carbon)  # fmt: skip
        ms = andrews_ms(np.clip(kept, carbon, 1.2), self.composition)
        on = ~above & (t > ms) & (left > 0)
        start = on & (state["pool_b"][i] <= 0)
        pool_b = np.where(start, left, state["pool_b"][i])
        pace = 2.0 ** (0.29 * grain) * np.maximum(bs - t, 0.0) ** 2
        pace *= speed * np.exp(-self._alloy["bainite"] - 10.18 * carbon)
        clock = state["clock_b"][i] + np.where(on, pace, 0.0)
        state["clock_b"][i], state["pool_b"][i] = clock, pool_b
        b = np.where(on, np.maximum(b, np.minimum(pool_b * _fraction(clock), pool - f - p - m)), b)
        left = np.maximum(pool - f - p - b - m, 0.0)
        on = (last < ms) & (left > 0)
        pool_m = np.where(on & (state["pool_m"][i] <= 0), left, state["pool_m"][i])
        state["pool_m"][i] = pool_m
        new = pool_m * -np.expm1(-self.km * np.maximum(ms - last, 0.0))
        m = np.where(on, np.maximum(m, np.minimum(new, pool - f - p - b)), m)
        for name, new in (("ferrite", f), ("pearlite", p), ("bainite", b), ("martensite", m)):
            state[name][i] = new
        state["austenite"][i] = np.maximum(pool - f - p - b - m, 0.0)

    def _complete(self, state, done) -> None:
        state["excursion"][done] = False
        state["peak"][done] = -273.15
        state["t8"][done] = np.nan

    def finish(self, state) -> None:
        """The end of the histories: the points still hot keep what they have; their
        austenite turns into what forms by a quench to ambient (martensite, or none)."""
        left = np.flatnonzero(state["austenite"] > 1e-9)
        if len(left):
            cold = np.full(len(state["austenite"]), self.ambient)
            self._decompose(state, left, cold, cold, cold + 273.15, 1e-6)

    def fractions(self, state) -> dict[str, np.ndarray]:
        """The fractions of the points: ``ferrite``, ``pearlite``, ``bainite``,
        ``martensite``, ``austenite`` and the ``matrix`` of the start."""
        out = {k: state[k] + state[f"old_{k}"]
               for k in ("ferrite", "pearlite", "bainite", "martensite")}  # fmt: skip
        return {**out, "austenite": state["austenite"], "matrix": state["matrix"]}

    def hardness(self, state) -> np.ndarray:
        """Vickers hardness of the points, the mean of their phases by their fractions
        (retained austenite as the ferrite–pearlite)."""
        hf, hb, hm = self._products(state)
        now, old = state["martensite"], state["old_martensite"]
        out = state["old_sum"] + state["matrix"] * self.matrix_hardness
        out = out + (state["ferrite"] + state["pearlite"] + state["austenite"]) * hf
        out = out + state["bainite"] * hb
        out = out + now * self.tempering.factor(state["ptemper"], hm)
        return out + old * self.tempering.factor(state["old_ptemper"], state["old_hm"])

    def treated(self, state) -> np.ndarray:
        """Fraction of the points that was austenite once at least."""
        return np.clip(1.0 - state["matrix"], 0.0, 1.0)


def continuous_cooling(model: MulticycleSteel, rate: float, *, start: float | None = None,
                       steps: int = 400) -> dict:  # fmt: skip
    """The steel austenitized (at ``start``, °C, 30 K above ``Ac3`` by default) and cooled at
    the constant ``rate`` (K/s) to ambient: the fractions of its phases and its
    ``hardness`` (a point of its continuous cooling diagram)."""
    start = model.a3 + 30.0 if start is None else float(start)
    state = model.initial_state(1)
    model.step(state, np.array([model.ambient]), np.array([start]), 1e-3)
    t = np.linspace(start, model.ambient, steps + 1)
    for a, b in itertools.pairwise(t):
        model.step(state, np.array([a]), np.array([b]), (a - b) / rate)
    model.finish(state)
    out = {k: float(v[0]) for k, v in model.fractions(state).items()}
    out["hardness"] = float(model.hardness(state)[0])
    return out


__all__ = [
    "MulticycleSteel",
    "astm_number",
    "bainite_start",
    "continuous_cooling",
    "ferrite_grain",
    "ferrite_pearlite_hardness",
    "grange_ae",
]
