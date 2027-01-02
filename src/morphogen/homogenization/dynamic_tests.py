"""From the curves of a dynamic mechanical analysis to a viscoelastic material.

The machine gives, at each frequency, a storage modulus ``E'`` and a loss modulus ``E''`` (or
the tangent of their angle). The loading paths need a relaxation in time: the Prony series whose
complex modulus is the measured one,

    E*(ω) = E' + i E'' = E_∞ + Σ E_i i ω τ_i / (1 + i ω τ_i),   E_i ≥ 0

(:func:`morphogen.homogenization.harmonic.prony_series`), then the moduli of an isotropic
material: :meth:`DynamicTest.material`.

*The check.* The two curves are not independent: a linear material whose response follows its
load has a loss modulus fixed by its storage modulus at all frequencies (the relations of
Kramers and Kronig). Two tests of it on a finite range of frequencies (:meth:`DynamicTest.check`):

* the best spectrum of relaxation, of nonnegative weights and of times from a decade below the
  range to a decade above, fitted on both moduli alike: where it misses one of them by more than
  the accuracy of the machine, no linear viscoelastic solid has these curves (slip in the grips,
  a strain out of the linear range, a resonance, a drift of the temperature, a wrong column);
* the local form of the relations, ``E'' ≈ (π / 2) dE' / d ln ω`` (Booij & Thoone 1982), frequency
  by frequency: :meth:`DynamicTest.local_ratio`, near 1 where the loss varies slowly with the
  frequency. It is an approximation, and its slopes at both ends lean on one side: it points at
  the frequencies to look at, and does not judge.

*The second modulus.* A test in tension says nothing of the lateral strain. Either the Poisson's
ratio is taken constant (the bulk modulus relaxes as much as the shear one), or the bulk modulus
is (``G* = 3 K E* / (9 K - E*)``: the usual choice for a polymer, whose volume hardly relaxes).

The frequencies of the machines are in hertz, and so are those of this module; the times of the
material are in seconds. Beyond the range measured, the series extrapolates, its instantaneous
and relaxed moduli included: the relaxation modulus is known from about ``1 / ω_max`` to ``1 /
ω_min`` (:attr:`DynamicTest.times`). One temperature at a time. Theory notes §494."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from morphogen.homogenization.harmonic import PronySeries
from morphogen.homogenization.laws import Viscoelasticity
from morphogen.homogenization.materials import Material

__all__ = ["DynamicTest", "ModuliCheck", "parse_dynamic_test", "read_dynamic_test"]

#: The moduli that a test measures
MODULI = ("young", "shear")
#: What the names of the columns of a storage modulus hold
STORAGE = ("storage", "e'", "g'")


@dataclass(frozen=True)
class ModuliCheck:
    """Whether the storage and loss moduli agree (:meth:`DynamicTest.check`): the largest
    relative errors of the best spectrum on each of them (``storage``, ``loss``) and the
    frequency of the worst (``worst``, Hz), the ``tolerance``, and the local ratios ``E'' /
    (π/2 dE'/d ln ω)`` at each frequency."""

    storage: float
    loss: float
    worst: float
    tolerance: float
    local: np.ndarray

    @property
    def consistent(self) -> bool:
        """Whether a linear viscoelastic solid has these moduli, to the tolerance."""
        return max(self.storage, self.loss) <= self.tolerance

    def text(self) -> str:
        """The result in words."""
        what = "agree" if self.consistent else "do not agree"
        return (f"storage and loss moduli {what}: the best relaxation spectrum is within "
                f"{100 * self.storage:.2g} % of the storage modulus and {100 * self.loss:.2g} % of "
                f"the loss modulus (worst at {self.worst:g} Hz; tolerance "
                f"{100 * self.tolerance:g} %)")  # fmt: skip


@dataclass(frozen=True)
class DynamicTest:
    """The storage and loss moduli measured at ``frequencies`` (Hz), at one temperature, in
    tension or bending (``modulus`` ``"young"``) or in shear or torsion (``"shear"``)."""

    frequencies: np.ndarray
    storage: np.ndarray
    loss: np.ndarray
    modulus: str = "young"

    def __post_init__(self) -> None:
        columns = [np.asarray(v, dtype=float).ravel() for v in
                   (self.frequencies, self.storage, self.loss)]  # fmt: skip
        f = columns[0]
        if not (f.size >= 3 and all(c.size == f.size for c in columns)):
            raise ValueError("a dynamic test: three frequencies or more, two moduli at each")
        if not all(np.all(np.isfinite(c)) for c in columns):
            raise ValueError("a dynamic test: finite values")
        order = np.argsort(f, kind="stable")
        f, storage, loss = (c[order] for c in columns)
        if not (f[0] > 0 and np.all(np.diff(f) > 0)):
            raise ValueError("a dynamic test: positive frequencies, each once (one temperature)")
        if not (np.all(storage > 0) and np.all(loss >= 0)):
            raise ValueError("a dynamic test: a positive storage modulus and a loss modulus of "
                             "zero or more")  # fmt: skip
        if self.modulus not in MODULI:
            raise ValueError(f"modulus: one of {', '.join(MODULI)}, got {self.modulus!r}")
        for name, value in (("frequencies", f), ("storage", storage), ("loss", loss)):
            object.__setattr__(self, name, value)

    @property
    def omega(self) -> np.ndarray:
        """The angular frequencies (rad/s)."""
        return 2.0 * math.pi * self.frequencies

    @property
    def complex(self) -> np.ndarray:
        """``E' + i E''``."""
        return self.storage + 1j * self.loss

    @property
    def times(self) -> tuple[float, float]:
        """The times over which the measure tells the relaxation: ``1 / ω_max, 1 / ω_min``."""
        return 1.0 / float(self.omega[-1]), 1.0 / float(self.omega[0])

    def series(self, *, per_decade: int = 6, beyond: float = 0.5) -> PronySeries:
        """The Prony series of the modulus measured: nonnegative weights, ``per_decade`` times
        per decade, ``beyond`` the :attr:`times` measured by this many decades on both sides
        (further out, the measure hardly tells a slow relaxation from a modulus that stays: the
        relaxed modulus then depends on its noise), fitted on the relative errors of the storage
        and of the loss moduli alike (:func:`~morphogen.homogenization.harmonic.prony_series`
        weighs them by ``|E*|``, which counts the errors of a small loss for little)."""
        return _series(self.omega, self.complex, per_decade, beyond)

    def local_ratio(self) -> np.ndarray:
        """``E'' / (π/2 dE'/d ln ω)`` at each frequency, 1 where the two moduli agree by the
        local form of the relations of Kramers and Kronig (inf where ``E'`` does not rise)."""
        slope = np.gradient(self.storage, np.log(self.omega))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(slope > 0, self.loss / (0.5 * math.pi * slope), np.inf)

    def check(self, tolerance: float = 0.05, *, per_decade: int = 12) -> ModuliCheck:
        """Whether the two moduli agree within a relative ``tolerance``, the accuracy of the
        measure (5 % by default)."""
        fit = self.series(per_decade=per_decade, beyond=1.0).complex(self.omega)
        storage = np.abs(fit.real / self.storage - 1.0)
        scale = np.where(self.loss > 0, self.loss, self.storage)
        loss = np.abs(fit.imag - self.loss) / scale
        worst = int(np.argmax(np.maximum(storage, loss)))
        return ModuliCheck(float(storage.max()), float(loss.max()),
                           float(self.frequencies[worst]), float(tolerance),
                           self.local_ratio())  # fmt: skip

    def material(self, *, poisson: float | None = None, bulk: float | None = None,
                 density: float | None = None, per_decade: int = 6,
                 beyond: float = 0.5) -> Material:  # fmt: skip
        """The isotropic viscoelastic material of the measure, in the unit of its moduli, the
        elasticity that of its instantaneous moduli: with a constant ``poisson`` ratio, or with
        a constant ``bulk`` modulus. ``per_decade``, ``beyond``: the times of its relaxation
        (:meth:`series`). Its ``fit`` (an attribute): the Prony series of its
        ``shear`` modulus and of its ``bulk`` modulus (None when this one is constant)."""
        if (poisson is None) == (bulk is None):
            raise ValueError("material: a constant poisson ratio or a constant bulk modulus")
        measured = self.complex
        if poisson is not None:
            if not -1.0 < poisson < 0.5:
                raise ValueError("poisson: between -1 and 0.5")
            to_shear = 0.5 / (1.0 + poisson) if self.modulus == "young" else 1.0
            to_bulk = to_shear * 2.0 * (1.0 + poisson) / (3.0 * (1.0 - 2.0 * poisson))
            series = _series(self.omega, measured, per_decade, beyond)
            shear = PronySeries(series.relaxed * to_shear, series.weights * to_shear,
                                series.times, series.error)  # fmt: skip
            volume = PronySeries(series.relaxed * to_bulk, series.weights * to_bulk,
                                 series.times, series.error)  # fmt: skip
            k0 = volume.instantaneous
        else:
            if self.modulus == "young":
                if not 9.0 * bulk > 3.0 * float(self.storage.max()):
                    raise ValueError("bulk: above a third of the storage modulus (a Poisson's "
                                     "ratio above zero)")  # fmt: skip
                measured = 3.0 * bulk * measured / (9.0 * bulk - measured)
            shear, volume, k0 = _series(self.omega, measured, per_decade, beyond), None, float(bulk)
        g0 = shear.instantaneous
        if not shear.relaxed > 0:
            raise ValueError("material: the modulus relaxes to zero beyond the lowest frequency "
                             "(a solid keeps a part of it: measure lower frequencies)")  # fmt: skip
        terms = {
            name: [(w / s.instantaneous, tau) for w, tau in zip(s.weights, s.times, strict=True)]
            for name, s in (("shear", shear), ("bulk", volume))
            if s is not None and s.times.size
        }
        out = Material(
            young=9.0 * k0 * g0 / (3.0 * k0 + g0),
            poisson=(3.0 * k0 - 2.0 * g0) / (2.0 * (3.0 * k0 + g0)),
            density=density,
            viscoelasticity=Viscoelasticity(**terms) if terms else None,
        )
        object.__setattr__(out, "fit", {"shear": shear, "bulk": volume})
        return out


def _series(omega, values, per_decade: int, beyond: float) -> PronySeries:
    """The Prony series of :meth:`DynamicTest.series`."""
    if int(per_decade) < 1:
        raise ValueError("per_decade: one relaxation time per decade at least")
    if not beyond >= 0:
        raise ValueError("beyond: a number of decades, zero or more")
    low, high = math.log10(1.0 / omega[-1]) - beyond, math.log10(1.0 / omega[0]) + beyond
    times = np.logspace(low, high, max(math.ceil((high - low) * int(per_decade)) + 1, 2))
    iwt = 1j * omega[:, None] * times[None, :]
    basis = np.concatenate([np.ones((omega.size, 1)), iwt / (1.0 + iwt)], axis=1)
    storage, loss = values.real, np.where(values.imag > 0, values.imag, values.real)
    rows = np.concatenate([basis.real / storage[:, None], basis.imag / loss[:, None]])
    rhs = np.concatenate([np.ones(omega.size), values.imag / loss])
    weights, _ = nnls(rows, rhs, maxiter=50 * rows.shape[1])
    keep = weights[1:] > 1e-12 * max(float(weights.sum()), 1e-300)
    out = PronySeries(float(weights[0]), weights[1:][keep], times[keep], 0.0)
    out.error = float(np.max(np.abs(out.complex(omega) - values) / np.abs(values)))
    return out


def read_dynamic_test(path: str | Path, *, modulus: str = "young") -> DynamicTest:
    """The curves of a CSV file (separated by commas, semicolons or tabs; decimal commas with the
    last two): a column of frequencies in Hz (or named ``omega``, in rad/s), one of storage
    moduli, and one of loss moduli or of ``tan delta``, found by their names."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        return parse_dynamic_test(file.read(), modulus=modulus)


def parse_dynamic_test(text: str, *, modulus: str = "young") -> DynamicTest:
    """The curves of the text of a file (:func:`read_dynamic_test`)."""
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if len(lines) < 2:
        raise ValueError("a dynamic test: a line of names, then one line per frequency")
    separator = next((c for c in (";", "\t") if c in lines[0]), ",")
    rows = [[v.strip() for v in row] for row in csv.reader(lines, delimiter=separator)]
    head = [name.lower() for name in rows[0]]

    def column(*names) -> int | None:
        return next((k for k, h in enumerate(head) if any(n in h for n in names)), None)

    turning = column("omega", "angular", "rad/s")
    frequency = turning if turning is not None else column("freq", "hz")
    tangent = column("tan")
    loss = column("loss", "e''", 'e"', "g''", 'g"')
    storage = column(*STORAGE)
    if loss is not None and loss == storage:  # (E'' holds E')
        others = [k for k in range(len(head)) if k != loss]
        storage = next((k for k in others if any(n in head[k] for n in STORAGE)), None)
    if frequency is None or storage is None or (loss is None and tangent is None):
        raise ValueError("a dynamic test: columns of names frequency, storage and loss (or tan "
                         f"delta), got {', '.join(rows[0])}")  # fmt: skip
    used = [frequency, storage, loss if loss is not None else tangent]
    values = []
    for k, row in enumerate(rows[1:], start=2):
        try:
            values.append([float(row[c].replace(",", ".") if separator != "," else row[c])
                           for c in used])  # fmt: skip
        except (ValueError, IndexError) as exc:
            raise ValueError(f"a dynamic test: line {k}: {exc}") from None
    f, e1, e2 = np.transpose(values)
    if turning is not None:
        f = f / (2.0 * math.pi)
    return DynamicTest(f, e1, e2 if loss is not None else e1 * e2, modulus)
