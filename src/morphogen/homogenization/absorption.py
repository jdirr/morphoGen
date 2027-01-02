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
curve that stops within the window of the plateau has no plateau stress.

*The curve of a test* (:func:`compression_test`, theory notes §475) starts by a toe, where the
platens settle on the specimen, and holds the displacement of the machine. Read through both:
the modulus is the slope of the steepest straight part, its line gives the origin of the
strains, and the yield stress is where the curve crosses that line shifted by 0.2 %. And
:func:`plastic_law` turns three numbers that are often all that is published of a solid (its
modulus, its mean stress between 20 and 40 % and the energy it absorbs up to 50 %) into the law
of a phase, with which a cell of several materials can be crushed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.behaviours import Plasticity

#: The compressions between which the plateau stress is the mean stress (ISO 13314)
PLATEAU = (0.2, 0.4)
#: The stress at the end of the plateau, over the plateau stress (ISO 13314)
PLATEAU_END = 1.3
#: The compression below which a maximum of the efficiency is that of the yield of the
#: sample (a peak of the stress, then its fall), not of its densification
_ONSET = 0.1
#: The compression up to which the energies of specimens are usually compared
ENERGY_END = 0.5
#: The share of the yield stress (the largest stress up to the strain :data:`_ONSET`) that the
#: straight part of the curve of a test, whose slope is its modulus, spans at least
_STRAIGHT = 0.25
#: A largest efficiency within this share of the end of the curve is that of its end: the
#: scatter of a measure moves it off the last point
_LAST = 0.01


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

    def energy_to(self, strain: float) -> float:
        """The energy absorbed per unit volume up to a compression of the curve."""
        at = float(strain)
        if not self.strain[0] <= at <= self.strain[-1] * (1.0 + 1e-9):
            raise ValueError(
                f"energy absorption: the curve goes from {self.strain[0]:.3g} to "
                f"{self.strain[-1]:.3g}, and not to {at:.3g}"
            )
        at = min(at, float(self.strain[-1]))
        return _energy_at(at, self.strain, self.stress, self.energy)

    def mean_stress(self, low: float, high: float) -> float:
        """The mean stress between two compressions of the curve."""
        if not low < high:
            raise ValueError("energy absorption: a window of two increasing compressions")
        return (self.energy_to(high) - self.energy_to(low)) / (high - low)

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
    rising = top == e.size - 1 or float(e[-1] - e[top]) < _LAST * float(e[-1])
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


@dataclass(frozen=True)
class CompressionTest:
    """The curve of a compression test read by :func:`compression_test`: its ``modulus``, the
    strain ``toe`` taken off it (that of the settling of the platens: where the line of the
    modulus meets zero stress), the ``yield_stress`` at the offset and its ``yield_strain``
    (None where the curve ends before), and the ``curve`` corrected, with the energy that it
    absorbs (:class:`EnergyAbsorption`)."""

    modulus: float
    toe: float
    yield_stress: float | None
    yield_strain: float | None
    curve: EnergyAbsorption

    def values(self) -> dict:
        """The measures by name, for a table or a file, those of the energy with them."""
        out = {"modulus": self.modulus, "toe": self.toe}
        if self.yield_stress is not None:
            out |= {"yield stress": self.yield_stress, "yield strain": self.yield_strain}
        return out | self.curve.values()


def compression_test(
    strain,
    stress,
    *,
    compliance: float = 0.0,
    elastic: tuple[float, float] | None = None,
    offset: float = 0.002,
    window: tuple[float, float] = PLATEAU,
    density: float | None = None,
) -> CompressionTest:
    """Read the curve of a compression test: nominal ``strain`` and ``stress``, both positive in
    compression (or both negative).

    ``compliance``: that of the machine, as a strain per unit stress (its displacement per unit
    force, times the section of the specimen over its height), whose part of the strains is taken
    off first. The modulus is the slope of the line fitted to the curve between the two strains
    ``elastic`` (as standards prescribe); by default, the largest slope of the lines fitted to the
    parts of the curve that span a quarter of its yield stress (the largest stress up to 10 % of
    compression), which suits the solids that yield at small strains: the nominal stress of a soft
    solid stiffens as its section grows, by 3 % for each percent of compression. The strains are
    counted from where this line meets zero stress, and it replaces the curve before its straight
    part. ``offset``: the plastic strain of the yield stress. ``window`` and
    ``density``: those of :func:`energy_absorption`."""
    e = np.asarray(strain, dtype=float).ravel()
    s = np.asarray(stress, dtype=float).ravel()
    if e.size != s.size or e.size < 3:
        raise ValueError("compression test: as many strains as stresses, three at least")
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(s))):
        raise ValueError("compression test: finite strains and stresses")
    if not compliance >= 0.0:
        raise ValueError("compression test: a compliance of the machine of zero or more")
    if e[np.argmax(np.abs(e))] < 0:
        e, s = -e, -s
    e = e - compliance * s
    last = int(np.argmax(e))
    e, s = e[: last + 1], s[: last + 1]
    advancing = np.concatenate([[True], e[1:] > np.maximum.accumulate(e)[:-1]])
    e, s = e[advancing], s[advancing]
    modulus, toe, first = _straight(e, s, elastic)
    e = e - toe
    kept = (np.arange(e.size) >= first) & (e > 0) & (s > 0)
    e, s = np.r_[0.0, e[kept]], np.r_[0.0, s[kept]]
    line = modulus * (e - offset)
    below = np.flatnonzero((s < line) & (e > offset))
    limit = at = None
    if below.size:
        k = int(below[0])
        before, after = s[k - 1] - line[k - 1], line[k] - s[k]
        share = before / (before + after) if before + after > 0 else 1.0
        limit = float(s[k - 1] + share * (s[k] - s[k - 1]))
        at = float(e[k - 1] + share * (e[k] - e[k - 1]))
    return CompressionTest(
        modulus=modulus,
        toe=toe,
        yield_stress=limit,
        yield_strain=at,
        curve=energy_absorption(e, s, window=window, density=density),
    )


def _straight(e: np.ndarray, s: np.ndarray, elastic) -> tuple[float, float, int]:
    """The straight part of the start of a curve: its slope, the strain where its line meets
    zero stress and its first point (:func:`compression_test`)."""

    def line(i, j):
        x, y = e[i : j + 1], s[i : j + 1]
        dx = x - x.mean()
        slope = float(dx @ (y - y.mean()) / (dx @ dx))
        return slope, (float(x.mean() - y.mean() / slope) if slope > 0 else 0.0), i

    if elastic is not None:
        low, high = (float(x) for x in elastic)
        inside = np.flatnonzero((e >= low) & (e <= high))
        if inside.size < 2:
            raise ValueError("compression test: two points at least between the elastic strains")
        found = line(int(inside[0]), int(inside[-1]))
    else:
        early = np.flatnonzero(e <= e[0] + _ONSET)
        top = int(early[np.argmax(s[early])])
        found = (0.0, 0.0, 0)
        for i in range(top):
            over = np.flatnonzero(s[i : top + 1] >= s[i] + _STRAIGHT * s[top])
            if s[top] <= 0 or not over.size:
                break
            found = max(found, line(i, i + int(over[0])))
    if not found[0] > 0:
        raise ValueError("compression test: a curve whose stress rises into compression")
    return found


def plastic_compression(young: float, law: Plasticity, strain) -> np.ndarray:
    """The nominal stress of a solid of linear isotropic hardening (``law``) and modulus
    ``young`` under the nominal compressions ``strain`` (positive, below one), free across: in
    the logarithmic strain ``l = -ln(1 - strain)`` its Kirchhoff stress is ``E l`` up to the
    yield stress, then that of the hardening, and the nominal stress is this over ``1 -
    strain``."""
    if law.isotropic or law.kinematic or law.viscous or law.hill:
        raise ValueError("plastic compression: a linear isotropic hardening")
    e = np.asarray(strain, dtype=float)
    if np.any(e < 0.0) or np.any(e >= 1.0):
        raise ValueError("plastic compression: nominal compressions from zero to below one")
    log_strain = -np.log1p(-e)
    plastic = (young * log_strain - law.yield_stress) / (young + law.hardening)
    flow = law.yield_stress + law.hardening * np.maximum(plastic, 0.0)
    return np.minimum(young * log_strain, flow) / (1.0 - e)


def plastic_law(
    young: float,
    mean_stress: float,
    energy: float,
    *,
    window: tuple[float, float] = PLATEAU,
    to: float = ENERGY_END,
) -> Plasticity:
    """The von Mises plasticity of linear hardening of a solid known by three numbers of its
    compression: its modulus ``young``, its ``mean_stress`` over the ``window`` of compressions
    and the ``energy`` absorbed up to the compression ``to``.

    Two numbers for the yield stress and the hardening. A solid whose nominal stress hardly rises
    softens in true stress (the section grows): this law cannot, and the nearest one without
    hardening is given, with equal relative errors on the two numbers in least squares; compare
    :func:`plastic_compression` with the data. The yield stress found is that of the large
    strains, not that of the start of a curve that peaks."""
    from scipy.optimize import least_squares

    low, high = (float(x) for x in window)
    if not (young > 0 and mean_stress > 0 and energy > 0):
        raise ValueError("plastic law: a modulus, a mean stress and an energy above zero")
    if not 0.0 <= low < high < 1.0 or not 0.0 < to < 1.0:
        raise ValueError("plastic law: compressions between zero and one")
    grid = np.linspace(0.0, max(high, to), 2001)

    def misses(x):
        law = Plasticity(yield_stress=x[0] * mean_stress, hardening=x[1] * mean_stress)
        curve = energy_absorption(grid, plastic_compression(young, law, grid))
        found = curve.mean_stress(low, high), curve.energy_to(to)
        return [found[0] / mean_stress - 1.0, found[1] / energy - 1.0]

    fit = least_squares(misses, (0.6, 0.2), bounds=([1e-6, 0.0], [10.0, 100.0]), xtol=1e-12,
                        ftol=1e-14, gtol=1e-12, diff_step=1e-5)  # fmt: skip
    yield_stress, hardening = (float(x) * mean_stress for x in fit.x)
    return Plasticity(yield_stress=yield_stress, hardening=hardening)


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
