"""The energy that a cellular solid absorbs as it is crushed: the plateau stress, the
energy efficiency and the densification strain of a curve of nominal compression (theory
notes, §434).

The same measures, by the same definitions, for the crushing of a periodic cell along a
loading path (:meth:`PathResult.absorption
<morphogen.homogenization.paths.PathResult.absorption>`, the paths of
:class:`~morphogen.contact.periodic.ContactCell` with them), of a sample between two
platens (:meth:`CompressionResult.absorption
<morphogen.contact.experiments.CompressionResult.absorption>`), of an explicit run
(:func:`morphogen.dynamics.summary`) and of a measured curve
(:func:`energy_absorption`).

*Definitions.* With the nominal compression ``ε`` and the nominal stress ``σ``, both
positive: the energy absorbed per unit volume of the sample ``W(ε) = ∫ σ dε``; the
efficiency ``η(ε) = W(ε) / σ(ε)`` (Miltz & Gruenbaum 1981; a strain: 0.5 for a perfectly
plastic foam at 50 % of compression), whose maximum is at the onset of densification
``ε_d`` (Avalle, Belingardi & Montanini 2001; Li, Magkiriadis & Harrigan 2006); the
plateau stress, the mean stress between 20 and 40 % of compression (ISO 13314), and the
end of the plateau of that standard, where the stress has reached 1.3 times this mean.

*Two traps.* A curve that stops before the densification has the maximum of its efficiency
at its last point: that is the end of the test, not a property of the material. The
densification strain is then None, and :attr:`EnergyAbsorption.rising` tells it. And a
curve that stops within the window of the plateau has no plateau stress."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: The compressions between which the plateau stress is the mean stress (ISO 13314)
PLATEAU = (0.2, 0.4)
#: The stress at the end of the plateau, over the plateau stress (ISO 13314)
PLATEAU_END = 1.3
#: The compression below which a maximum of the efficiency is that of the yield of the
#: sample (a peak of the stress, then its fall), not of its densification
_ONSET = 0.1


@dataclass(frozen=True)
class EnergyAbsorption:
    """The energy absorbed along a curve of nominal compression, up to its largest one
    (:func:`energy_absorption`).

    ``strain`` and ``stress`` (positive in compression), ``energy`` (absorbed per unit
    volume of the sample) and ``efficiency`` (``energy / stress``) at the points of the
    curve. ``plateau_stress``: the mean stress in the ``window`` of compressions (None for
    a curve that does not reach its end); ``plateau_end``: the compression after the start
    of the window where the stress passes 1.3 times it (None if it does not).
    ``densification_strain``: the compression of the largest efficiency; None where the
    efficiency still rises at the end of the curve (``rising``: the test stops before the
    densification: go further) or where its maximum is that of the yield, below a
    compression of 0.1. ``density``: that of the sample (its mass over the volume of its
    box), if given."""

    strain: np.ndarray = field(repr=False)
    stress: np.ndarray = field(repr=False)
    energy: np.ndarray = field(repr=False)
    efficiency: np.ndarray = field(repr=False)
    window: tuple[float, float]
    plateau_stress: float | None
    plateau_end: float | None
    densification_strain: float | None
    rising: bool
    density: float | None = None

    @property
    def absorbed(self) -> float:
        """The energy absorbed per unit volume over the whole curve."""
        return float(self.energy[-1])

    @property
    def absorbed_per_mass(self) -> float | None:
        """The energy absorbed per unit mass over the whole curve (with a ``density``)."""
        return None if self.density is None else self.absorbed / self.density

    @property
    def largest_efficiency(self) -> float:
        """The largest efficiency on the curve (at its end if it is still ``rising``)."""
        return float(self.efficiency.max())

    @property
    def absorbed_to_densification(self) -> float | None:
        """The energy absorbed per unit volume up to the densification strain."""
        if self.densification_strain is None:
            return None
        return _energy_at(self.densification_strain, self.strain, self.stress, self.energy)

    def absorbed_up_to(self, compression: float) -> float:
        """The energy absorbed per unit volume up to a ``compression`` of the curve. Two
        specimens are compared at the same one: up to the densification of each, or to the
        end of each test, the one crushed further seems the better absorber."""
        at = float(compression)
        if not self.strain[0] <= at <= self.strain[-1] * (1.0 + 1e-9):
            raise ValueError(
                f"absorbed up to: a compression on the curve, from {self.strain[0]:.4g} to "
                f"{self.strain[-1]:.4g}, not {at:.4g}"
            )
        return _energy_at(min(at, float(self.strain[-1])), self.strain, self.stress, self.energy)

    def values(self) -> dict:
        """The measures by name, for a table or a file; those that the curve does not
        reach are left out. ``densification reached``: whether the maximum of the
        efficiency is inside the curve."""
        low, high = (f"{100 * x:g}" for x in self.window)
        out = {
            "largest compression": float(self.strain[-1]),
            "absorbed energy per volume": self.absorbed,
            "absorbed energy per mass": self.absorbed_per_mass,
            f"plateau stress ({low}-{high} %)": self.plateau_stress,
            "plateau end": self.plateau_end,
            "largest efficiency": self.largest_efficiency,
            "densification strain": self.densification_strain,
            "absorbed energy to densification": self.absorbed_to_densification,
            "densification reached": self.densification_strain is not None,
        }
        return {name: value for name, value in out.items() if value is not None}

    def rows(self) -> list[dict]:
        """One row per point of the curve: compression, stress, energy and efficiency."""
        columns = zip(self.strain, self.stress, self.energy, self.efficiency, strict=True)
        names = ("compression", "stress", "energy", "efficiency")
        return [dict(zip(names, map(float, row), strict=True)) for row in columns]


def _energy_at(at: float, strain, stress, energy) -> float:
    """The energy absorbed up to a compression, the stress linear between the points."""
    k = min(int(np.searchsorted(strain, at, side="right")), strain.size - 1) - 1
    here = float(np.interp(at, strain, stress))
    return float(energy[k] + 0.5 * (stress[k] + here) * (at - strain[k]))


def energy_absorption(
    strain, stress, *, window: tuple[float, float] = PLATEAU, density: float | None = None
) -> EnergyAbsorption:
    """The measures of the energy absorbed along a curve of nominal ``strain`` and
    ``stress``, both positive in compression (or both negative: the signs of a mechanical
    path, turned over). The curve is read up to its largest compression (an unloading after
    it is left out); its unloadings on the way count with their negative work, and the
    curve of the results is that of its first passages. ``window``: the compressions of
    the plateau stress; ``density``: of the sample, for the energy per unit mass."""
    e = np.asarray(strain, dtype=float).ravel()
    s = np.asarray(stress, dtype=float).ravel()
    if e.size != s.size or e.size < 2:
        raise ValueError("energy absorption: as many strains as stresses, two at least")
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(s))):
        raise ValueError("energy absorption: finite strains and stresses")
    low, high = (float(x) for x in window)
    if not 0.0 <= low < high:
        raise ValueError("energy absorption: a window of two increasing compressions")
    if density is not None and not density > 0:
        raise ValueError("energy absorption: a positive density")
    if e[np.argmax(np.abs(e))] < 0:
        e, s = -e, -s
    last = int(np.argmax(e))
    if last == 0 or e[last] <= 0:
        raise ValueError("energy absorption: a curve that goes into compression")
    e, s = e[: last + 1], s[: last + 1]
    work = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(e))])
    first = np.concatenate([[True], e[1:] > np.maximum.accumulate(e)[:-1]])
    e, s, work = e[first], s[first], work[first]
    with np.errstate(divide="ignore", invalid="ignore"):
        efficiency = np.where(s > 0, work / np.where(s > 0, s, 1.0), 0.0)
    plateau = end = None
    if e[-1] >= high * (1.0 - 1e-9) and e[0] <= low:
        ends = [_energy_at(x, e, s, work) for x in (low, min(high, float(e[-1])))]
        plateau = (ends[1] - ends[0]) / (high - low)
        over = np.flatnonzero((e > low) & (s >= PLATEAU_END * plateau))
        if plateau > 0 and over.size:
            k = int(over[0])
            rise = s[k] - s[k - 1]
            share = (PLATEAU_END * plateau - s[k - 1]) / rise if rise > 0 else 1.0
            end = float(max(low, e[k - 1] + min(max(share, 0.0), 1.0) * (e[k] - e[k - 1])))
    top = int(np.argmax(efficiency))
    rising = top == e.size - 1
    densified = None
    if not rising and e[top] > _ONSET:
        densified = _summit(e, efficiency, top)
    return EnergyAbsorption(
        strain=e,
        stress=s,
        energy=work,
        efficiency=efficiency,
        window=(low, high),
        plateau_stress=plateau,
        plateau_end=end,
        densification_strain=densified,
        rising=rising,
        density=None if density is None else float(density),
    )


def equal_compression(curves, compression: float | None = None) -> dict:
    """The energies absorbed by several specimens up to the same ``compression`` (by default
    the largest one that all their curves reach): for each name of ``curves``, a mapping of
    names to :class:`EnergyAbsorption`, the ``energy`` per unit volume, its value
    ``per_mass`` (None without the density) and the mean stress, all under ``compression``."""
    if not curves:
        raise ValueError("equal compression: at least one curve")
    if compression is None:
        compression = min(float(one.strain[-1]) for one in curves.values())
    out = {}
    for name, one in curves.items():
        energy = one.absorbed_up_to(compression)
        out[name] = {
            "compression": float(compression),
            "energy": energy,
            "per_mass": None if one.density is None else energy / one.density,
            "mean_stress": energy / (float(compression) - float(one.strain[0])),
        }
    return out


def _summit(x: np.ndarray, y: np.ndarray, k: int) -> float:
    """The place of the maximum of a curve about its largest point ``k``: that of the
    parabola through it and its two neighbours, between them."""
    a, b = x[k - 1] - x[k], x[k + 1] - x[k]
    ya, yb = y[k - 1] - y[k], y[k + 1] - y[k]
    curvature = (ya / a - yb / b) / (a - b)
    if not (math.isfinite(curvature) and curvature < 0):
        return float(x[k])
    slope = ya / a - curvature * a
    return float(x[k] + min(max(-0.5 * slope / curvature, 0.5 * a), 0.5 * b))
