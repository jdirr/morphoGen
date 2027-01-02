"""Crushed absorbers and the fair comparison of a hybrid with its parts: a tube with its
filler, a lattice with its foam, a sandwich with its skins (theory notes, §458).

*An absorber.* :func:`crush_measures` reads a curve of force against displacement up to a
``stroke``: the energy, the peak and the mean force, the efficiency of the force (the mean
over the peak), the undulation of the force, the first peak, and the energy per unit mass.
:class:`Absorber` holds the energies of the tests repeated on one kind of specimen, with their
mass. :func:`stated_measures` completes those that a table gives, and tells the ones that do not
agree (§521).

*A hybrid.* :func:`compare_hybrid` answers two questions that are often taken for one:

* does the hybrid absorb more than its parts tested alone? The **synergy**, ``E / Σ E_i -
  1``, with the standard error that the scatter of the repeated tests gives it, and its
  interval (Welch 1947);
* would the same mass of one part alone have done as well? The **gain at the same mass**,
  ``E / (E_i (m / m_i)^n) - 1``: the part brought to the mass ``m`` of the hybrid, its
  energy growing as the power ``n`` of its mass (:func:`mass_exponent` fits it on
  specimens of several thicknesses; 1, the same energy per unit mass, without them).

A hybrid can have a synergy and lose at the same mass: its filler helps the wall, and the
mass of the filler would have helped more in the wall.

*The room for the solid.* The solid of a cellular specimen does not vanish: at the nominal
compression ``1 - φ`` (:func:`filling_compression`), ``φ`` its volume fraction in its box,
it fills the box, and a simulation that goes further has let it spread, or has deleted a
part of it. The measures say when a stroke is beyond."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.absorption import energy_absorption

#: The fall of the force after its first maximum, over that maximum, from which this maximum
#: is a peak (:func:`crush_measures`): less is the noise of a plateau
PEAK_FALL = 0.05
#: The difference between the mass of a hybrid and that of its parts, over the latter, from
#: which the comparison tells it (an adhesive, a part cut otherwise)
MASS_GAP = 0.02


def filling_compression(fraction: float) -> float:
    """The nominal compression ``1 - φ`` at which a solid of the volume ``fraction`` ``φ``
    fills its box, its volume kept and nothing leaving by the sides."""
    phi = float(fraction)
    if not 0.0 < phi <= 1.0:
        raise ValueError("fraction: the volume fraction of the solid, in (0, 1]")
    return 1.0 - phi


# -- a curve -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class CrushMeasures:
    """The measures of the crush of a specimen up to a ``stroke`` (:func:`crush_measures`):
    the ``energy`` absorbed, the ``peak_force`` and the ``peak_stroke`` where it is, the
    ``mean_force`` (the energy over the stroke), the ``first_peak`` and its stroke (None
    without a fall of the force), the ``mass``, the ``height`` and the ``solid_fraction`` of
    the specimen if given, and the ``warnings``; the ``undulation`` of the force, the mean of its
    distance from the mean force over that force (0 for a constant force)."""

    stroke: float
    energy: float
    peak_force: float
    peak_stroke: float
    mean_force: float
    first_peak: float | None = None
    first_peak_stroke: float | None = None
    mass: float | None = None
    height: float | None = None
    solid_fraction: float | None = None
    warnings: tuple[str, ...] = ()
    undulation: float | None = None

    @property
    def force_efficiency(self) -> float:
        """The mean force over the peak force: 1 for the force of a perfect absorber."""
        return self.mean_force / self.peak_force

    @property
    def energy_per_mass(self) -> float | None:
        """The energy absorbed per unit mass of the specimen (None without its mass)."""
        return None if self.mass is None else self.energy / self.mass

    @property
    def compression(self) -> float | None:
        """The stroke over the height of the specimen (None without its height)."""
        return None if self.height is None else self.stroke / self.height

    def values(self) -> dict:
        """The measures by name, for a table or a file; those that are not known left out."""
        out = {
            "stroke": self.stroke,
            "compression": self.compression,
            "absorbed energy": self.energy,
            "absorbed energy per mass": self.energy_per_mass,
            "peak force": self.peak_force,
            "stroke at the peak": self.peak_stroke,
            "first peak": self.first_peak,
            "stroke at the first peak": self.first_peak_stroke,
            "mean force": self.mean_force,
            "mean / peak force": self.force_efficiency,
            "undulation of the force": self.undulation,
            "compression that fills the box": None
            if self.solid_fraction is None
            else filling_compression(self.solid_fraction),
        }
        return {name: value for name, value in out.items() if value is not None}


def crush_measures(
    displacement,
    force,
    *,
    stroke: float | str | None = None,
    mass: float | None = None,
    height: float | None = None,
    solid_fraction: float | None = None,
) -> CrushMeasures:
    """The measures of a curve of ``force`` against ``displacement``, both positive in
    compression (or both negative), up to ``stroke`` (None: the largest displacement;
    ``"densification"``: that where the energy over the force is the largest, the end of the useful
    stroke, for curves of one specimen carried to different ends). The curve is that of
    :func:`~morphogen.homogenization.absorption.energy_absorption`: its first passages, the work
    of its unloadings taken off. ``mass``, ``height`` and ``solid_fraction`` (the volume of the
    solid over that of the box of the specimen): for the energy per unit mass, the compression,
    and the warning of a stroke beyond the solid. The first peak is the first maximum of the force
    after which it falls by :data:`PEAK_FALL` of it."""
    useful = isinstance(stroke, str)
    if useful and stroke != "densification":
        raise ValueError('crush measures: a stroke, or "densification"')
    for value, name in ((mass, "mass"), (height, "height"), (None if useful else stroke, "stroke")):
        if value is not None and not value > 0:
            raise ValueError(f"crush measures: a positive {name}")
    curve = energy_absorption(displacement, force)
    if useful:
        stroke = _useful_stroke(curve)
    u, f, work = curve.strain, curve.stress, curve.energy
    end = float(u[-1]) if stroke is None else float(stroke)
    if end > u[-1] * (1.0 + 1e-9):
        raise ValueError(f"crush measures: the curve stops at {u[-1]:.6g}, before {end:.6g}")
    last = float(np.interp(end, u, f))
    k = int(np.searchsorted(u, end, side="left"))
    u, f = np.append(u[:k], end), np.append(f[:k], last)
    energy = float(work[k - 1] + 0.5 * (f[-2] + last) * (end - u[-2])) if k else 0.0
    top = int(np.argmax(f))
    if not f[top] > 0:
        raise ValueError("crush measures: a curve with a positive force")
    first = _first_peak(f)
    notes = []
    if solid_fraction is not None:
        room = filling_compression(solid_fraction)
        if height is not None and end / height > room:
            notes.append(
                f"the compression {end / height:.3g} is beyond {room:.3g}, where the solid "
                "fills the box of the specimen: it has spread out of it, or a part of it is lost"
            )
    mean = energy / (end - float(u[0]))
    return CrushMeasures(
        stroke=end,
        energy=energy,
        peak_force=float(f[top]),
        peak_stroke=float(u[top]),
        mean_force=mean,
        first_peak=None if first is None else float(f[first]),
        first_peak_stroke=None if first is None else float(u[first]),
        mass=None if mass is None else float(mass),
        height=None if height is None else float(height),
        solid_fraction=None if solid_fraction is None else float(solid_fraction),
        warnings=tuple(notes),
        undulation=_distance(u, f - mean) / energy if energy > 0 else None,
    )


def _useful_stroke(curve) -> float:
    """The displacement of the largest energy over force after the first peak of the force."""
    u, f = curve.strain, curve.stress
    first = _first_peak(f) or 0
    after = first + int(np.argmax(curve.efficiency[first:]))
    if after in (first, len(u) - 1):
        raise ValueError("crush measures: the curve stops before the densification, or has none")
    return float(u[after])


def _distance(u: np.ndarray, gap: np.ndarray) -> float:
    """The integral of the absolute value of ``gap``, straight between its points."""
    a, b = np.abs(gap[:-1]), np.abs(gap[1:])
    crossed = gap[:-1] * gap[1:] < 0.0
    both = np.where(crossed, a**2 + b**2, 1.0) / np.where(crossed, a + b, 1.0)
    return float(np.where(crossed, 0.5 * both, 0.5 * (a + b)) @ np.diff(u))


def _first_peak(f: np.ndarray) -> int | None:
    """The first point after which the force falls by :data:`PEAK_FALL` of it before it
    passes it."""
    top = 0
    for k in range(1, len(f)):
        if f[k] > f[top]:
            top = k
        elif f[top] > 0 and f[k] <= (1.0 - PEAK_FALL) * f[top]:
            return top
    return None


# -- the measures that a table states -------------------------------------------------------------

#: The relations between the measures of a crush: the first is the product of the two others
_RELATIONS = (
    ("absorbed energy", "mean force", "stroke"),
    ("absorbed energy", "absorbed energy per mass", "mass"),
    ("mean force", "mean / peak force", "peak force"),
    ("stroke", "compression", "height"),
)


def stated_measures(
    values: Mapping, *, solid_fraction: float | None = None, tolerance: float = 0.02
) -> tuple[dict, list[str]]:
    """The measures that a publication or a data sheet states, completed and checked. ``values``, by
    the names of :meth:`CrushMeasures.values`, in units that agree: ``"stroke"``, ``"height"``,
    ``"compression"``, ``"mass"``, ``"absorbed energy"``, ``"absorbed energy per mass"``, ``"peak
    force"``, ``"mean force"`` and ``"mean / peak force"``, those that are known.

    Returns them with the ones that follow from ``E = F_m s``, ``E / m``, ``F_m / F_p`` and ``s /
    H``, and a list of what does not agree: a relation that the given values break by more than the
    ``tolerance``, a mean force above the peak, a stroke beyond the ``1 - φ`` of the
    ``solid_fraction``. Two curves are often behind one line of a table (a mean force over the
    plateau, an energy to the end of the test): the list says where to look."""
    known = {name for relation in _RELATIONS for name in relation}
    out = {}
    for name, value in values.items():
        if name not in known:
            raise ValueError(f"stated measures: {name!r} is none of {', '.join(sorted(known))}")
        if value is not None:
            out[name] = float(value)
            if not out[name] > 0:
                raise ValueError(f"stated measures: a positive {name}")
    if not tolerance > 0:
        raise ValueError("stated measures: a positive tolerance")
    notes = []
    for whole, a, b in _RELATIONS:
        if {whole, a, b} <= out.keys():
            gap = out[whole] / (out[a] * out[b]) - 1.0
            if abs(gap) > tolerance:
                notes.append(
                    f"the {whole} ({out[whole]:.6g}) is {100 * gap:+.1f} % from the {a} times the "
                    f"{b} ({out[a] * out[b]:.6g})"
                )
    for _ in _RELATIONS:
        for whole, a, b in _RELATIONS:
            if a in out and b in out:
                out.setdefault(whole, out[a] * out[b])
            elif whole in out and a in out:
                out[b] = out[whole] / out[a]
            elif whole in out and b in out:
                out[a] = out[whole] / out[b]
    if out.get("mean / peak force", 0.0) > 1.0 + tolerance:
        notes.append(f"the mean force is {out['mean / peak force']:.3g} times the peak force")
    if "compression" in out:
        room = 1.0 if solid_fraction is None else filling_compression(solid_fraction)
        if out["compression"] > room:
            notes.append(
                f"the compression {out['compression']:.3g} is beyond {room:.3g}, where the solid "
                "fills the box of the specimen"
            )
    return out, notes


# -- repeated tests ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Estimate:
    """A ``value`` with its standard ``error`` (None: not known) and the ``freedom`` of that
    error (its number of degrees of freedom; infinite for one that is given)."""

    value: float
    error: float | None = None
    freedom: float = math.inf

    def interval(self, confidence: float = 0.95) -> tuple[float, float] | None:
        """The interval of the value at the ``confidence`` (Student's law), None without an
        error."""
        from scipy.stats import t

        if self.error is None:
            return None
        if not 0.0 < confidence < 1.0:
            raise ValueError("interval: a confidence in (0, 1)")
        half = float(t.ppf(0.5 + 0.5 * confidence, self.freedom)) * self.error
        return self.value - half, self.value + half

    def differs_from_zero(self, confidence: float = 0.95) -> bool | None:
        """Whether the interval leaves 0 out (None without an error)."""
        bounds = self.interval(confidence)
        return None if bounds is None else bounds[0] > 0.0 or bounds[1] < 0.0


@dataclass(frozen=True)
class Absorber:
    """A kind of specimen crushed once or several times to the same stroke: the ``energies``
    absorbed by the tests, the ``mass`` of a specimen, the ``peaks`` of the force of the
    tests and the ``stroke`` if given, and its ``name``. One number is one test."""

    energies: tuple[float, ...]
    mass: float
    peaks: tuple[float, ...] | None = None
    stroke: float | None = None
    name: str = ""
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("energies", "peaks"):
            value = getattr(self, name)
            if value is None:
                continue
            value = tuple(float(x) for x in np.atleast_1d(np.asarray(value, dtype=float)))
            if not value or not all(math.isfinite(x) and x > 0 for x in value):
                raise ValueError(f"absorber {self.name!r}: positive {name}")
            object.__setattr__(self, name, value)
        if not (math.isfinite(self.mass) and self.mass > 0):
            raise ValueError(f"absorber {self.name!r}: a positive mass")
        if self.stroke is not None and not self.stroke > 0:
            raise ValueError(f"absorber {self.name!r}: a positive stroke")

    @classmethod
    def of_curves(
        cls,
        curves,
        mass: float,
        *,
        stroke: float | None = None,
        name: str = "",
        height: float | None = None,
        solid_fraction: float | None = None,
    ) -> Absorber:
        """The absorber of repeated tests, ``curves`` their pairs (displacement, force), all
        read to the same ``stroke`` (None: that of the shortest test)."""
        curves = [tuple(np.asarray(x, dtype=float).ravel() for x in pair) for pair in curves]
        if not curves:
            raise ValueError("absorber: at least one curve")
        if stroke is None:
            stroke = min(float(np.max(np.abs(u))) for u, _ in curves)
        found = [
            crush_measures(
                u, f, stroke=stroke, mass=mass, height=height, solid_fraction=solid_fraction
            )
            for u, f in curves
        ]
        notes = tuple(dict.fromkeys(note for m in found for note in m.warnings))
        return cls(
            tuple(m.energy for m in found),
            mass,
            tuple(m.peak_force for m in found),
            float(stroke),
            name,
            notes,
        )

    @property
    def energy(self) -> Estimate:
        """The mean energy of the tests and its standard error (None for one test)."""
        return _mean(self.energies)

    @property
    def peak(self) -> Estimate | None:
        """The mean peak force of the tests and its standard error."""
        return None if self.peaks is None else _mean(self.peaks)

    @property
    def energy_per_mass(self) -> float:
        """The mean energy per unit mass."""
        return self.energy.value / self.mass

    @property
    def force_efficiency(self) -> float | None:
        """The mean force over the peak force (with a stroke and peaks)."""
        if self.peaks is None or self.stroke is None:
            return None
        return self.energy.value / self.stroke / self.peak.value


def _mean(values: tuple[float, ...]) -> Estimate:
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        return Estimate(float(x[0]))
    return Estimate(float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size)), float(x.size - 1))


def _combined(value: float, terms) -> Estimate:
    """An estimate whose variance is the sum of ``terms`` (pairs of a variance and its
    degrees of freedom), with the effective number of Welch and Satterthwaite; no error
    without a term."""
    terms = [(v, n) for v, n in terms if v is not None]
    if not terms:
        return Estimate(float(value))
    total = sum(v for v, _ in terms)
    spread = sum(v * v / n for v, n in terms)
    return Estimate(float(value), math.sqrt(total), total * total / spread if spread else math.inf)


def mass_exponent(masses, energies) -> Estimate:
    """The exponent ``n`` of the energy absorbed by specimens of one kind and of several
    masses (walls of several thicknesses, lattices of several densities), ``E ∝ m^n``: the
    slope of the straight line through the logarithms (least squares), with its standard
    error from three masses on."""
    x = np.log(np.asarray(masses, dtype=float).ravel())
    y = np.log(np.asarray(energies, dtype=float).ravel())
    if x.size != y.size or x.size < 2 or not np.all(np.isfinite([x, y])) or not np.ptp(x) > 0:
        raise ValueError("mass exponent: positive masses and energies, two masses at least")
    dx = x - x.mean()
    slope = float(dx @ y / (dx @ dx))
    if x.size < 3:
        return Estimate(slope)
    left = y - y.mean() - slope * dx
    free = x.size - 2
    return Estimate(slope, math.sqrt(float(left @ left) / free / float(dx @ dx)), float(free))


# -- a hybrid and its parts --------------------------------------------------------------------


@dataclass(frozen=True)
class HybridComparison:
    """A hybrid against its parts (:func:`compare_hybrid`). ``synergy``: its energy over the
    sum of those of the parts, minus one. ``same_mass``: for each part, by its name, the
    energy of that part brought to the mass of the hybrid (``references``) and the gain of
    the hybrid over it, its energy over the reference minus one. ``in_hybrid``: the energy
    absorbed by each part inside the hybrid over that of the part alone, if the energies of
    the parts are given (a simulation). ``mass_gap``: the mass of the hybrid over that of
    its parts, minus one. ``warnings``: what weakens the comparison."""

    hybrid: Absorber
    parts: tuple[Absorber, ...]
    synergy: Estimate
    references: dict[str, float]
    same_mass: dict[str, Estimate]
    mass_gap: float
    in_hybrid: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    @property
    def best_part(self) -> str:
        """The part that absorbs the most at the mass of the hybrid."""
        return max(self.references, key=self.references.get)

    @property
    def gain(self) -> Estimate:
        """The gain of the hybrid at the same mass over its best part."""
        return self.same_mass[self.best_part]

    def rows(self) -> list[dict]:
        """A table: a row for the hybrid and one for each part, with the energy, its
        standard error, the mass, the energy per unit mass, the ratio of the mean to the
        peak force, the energy at the mass of the hybrid, the gain of the hybrid over it and
        its standard error."""
        out = []
        for one in (self.hybrid, *self.parts):
            part = one is not self.hybrid
            row = {
                "name": one.name or ("" if part else "hybrid"),
                "tests": len(one.energies),
                "energy": one.energy.value,
                "standard error": one.energy.error,
                "mass": one.mass,
                "energy per mass": one.energy_per_mass,
                "mean / peak force": one.force_efficiency,
                "energy at the mass of the hybrid": self.references.get(one.name)
                if part
                else one.energy.value,
                "gain of the hybrid": self.same_mass[one.name].value if part else None,
                "error of the gain": self.same_mass[one.name].error if part else None,
                "in the hybrid / alone": self.in_hybrid.get(one.name) if part else None,
            }
            out.append(row)
        return out

    def report(self, confidence: float = 0.95) -> str:
        """The two answers in words, each with its interval at the ``confidence``."""

        def told(x: Estimate) -> str:
            text = f"{100 * x.value:+.1f} %"
            if x.error is not None:
                low, high = x.interval(confidence)
                text += f" ({100 * low:+.1f} to {100 * high:+.1f} at {100 * confidence:g} %)"
            return text

        lines = [f"over the sum of its parts tested alone: {told(self.synergy)}"]
        for name, gain in self.same_mass.items():
            lines.append(f"over {name or 'the part'} alone at the same mass: {told(gain)}")
        for name, ratio in self.in_hybrid.items():
            lines.append(f"{name} in the hybrid absorbs {ratio:.2f} times what it does alone")
        return "\n".join([*lines, *(f"note: {note}" for note in self.warnings)])


def compare_hybrid(
    hybrid: Absorber, parts, *, exponents=1.0, energies_in_hybrid: Mapping | None = None
) -> HybridComparison:
    """Compare a ``hybrid`` with its ``parts`` tested alone, all crushed to the same stroke
    (:class:`Absorber`; the parts with distinct names): its synergy, and its gain over each
    part brought to its mass (see the module). ``exponents``: how the energy of a part
    grows with its mass, ``E ∝ m^n``: one number or :class:`Estimate` for all the parts, or
    one for each name; 1, the same energy per unit mass, favours the hybrid where the walls
    that are thicker absorb more per unit mass. ``energies_in_hybrid``: the energy of each
    part inside the hybrid, by its name (the energies by part of a simulation:
    ``ExplicitResult.part_energies``)."""
    parts = tuple(parts)
    names = [p.name for p in parts]
    if not parts or len(set(names)) != len(names):
        raise ValueError("compare_hybrid: parts with distinct names, one at least")
    notes = [f"{one.name or 'the hybrid'}: {n}" for one in (hybrid, *parts) for n in one.warnings]
    strokes = [one.stroke for one in (hybrid, *parts) if one.stroke is not None]
    if strokes and max(strokes) > min(strokes) * (1.0 + 1e-6):
        notes.append(
            f"strokes from {min(strokes):.4g} to {max(strokes):.4g}: energies compare at the "
            "same stroke"
        )
    once = [one.name or "the hybrid" for one in (hybrid, *parts) if len(one.energies) < 2]
    if once and len(once) <= len(parts):
        notes.append(f"{', '.join(once)}: one test, whose scatter is not in the errors")
    mass = sum(p.mass for p in parts)
    gap = hybrid.mass / mass - 1.0
    if abs(gap) > MASS_GAP:
        notes.append(
            f"the hybrid weighs {100 * gap:+.1f} % against its parts together (an adhesive, "
            "a part cut otherwise?)"
        )
    e = hybrid.energy
    total = sum(p.energy.value for p in parts)
    terms = [(None if e.error is None else (e.error / total) ** 2, e.freedom)]
    for p in parts:
        q = p.energy
        terms.append((None if q.error is None else (e.value * q.error / total**2) ** 2, q.freedom))
    synergy = _combined(e.value / total - 1.0, terms)
    references, gains = {}, {}
    for p in parts:
        n = exponents[p.name] if isinstance(exponents, Mapping) else exponents
        n = n if isinstance(n, Estimate) else Estimate(float(n))
        q, ratio = p.energy, hybrid.mass / p.mass
        references[p.name] = q.value * ratio**n.value
        g = e.value / references[p.name]
        gains[p.name] = _combined(
            g - 1.0,
            [
                (None if e.error is None else (g * e.error / e.value) ** 2, e.freedom),
                (None if q.error is None else (g * q.error / q.value) ** 2, q.freedom),
                (None if n.error is None else (g * math.log(ratio) * n.error) ** 2, n.freedom),
            ],
        )
    inside = {}
    if energies_in_hybrid is not None:
        unknown = sorted(set(energies_in_hybrid) - set(names))
        if unknown:
            raise ValueError(f"energies_in_hybrid: no part named {', '.join(map(str, unknown))}")
        inside = {
            p.name: float(energies_in_hybrid[p.name]) / p.energy.value
            for p in parts
            if p.name in energies_in_hybrid
        }
    return HybridComparison(hybrid, parts, synergy, references, gains, gap, inside, tuple(notes))
