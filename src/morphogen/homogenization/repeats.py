"""The means of repeated measures and what follows from them with its error: the tests of two
fillers (:mod:`morphogen.homogenization.hybrid_fillers`) and of the electrodes
(:mod:`morphogen.homogenization.electrode_contacts`) share it.

A quantity ``Σ w_i m_i`` of independent means ``m_i``, each of ``n_i`` repeats of their own
scatter ``s_i``, has the error ``√(Σ w_i² s_i² / n_i)`` and the degrees of freedom of Welch
(1947) and Satterthwaite (1946), from which its interval."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = ["Estimate", "Repeats", "Sample", "interval"]


@dataclass(frozen=True)
class Repeats:
    """The repeats of a measure given by their ``mean``, standard deviation ``std`` and number
    ``n`` (instead of the list of their values)."""

    mean: float
    std: float
    n: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and self.std >= 0 and self.n >= 1):
            raise ValueError("Repeats: a mean, a standard deviation and a number of repeats")


@dataclass(frozen=True)
class Estimate:
    """A value and its interval of confidence (infinite without repeats)."""

    value: float
    low: float
    high: float

    def to_dict(self) -> dict:
        return {"value": self.value, "low": self.low, "high": self.high}

    def scaled(self, factor: float) -> Estimate:
        """The estimate times a positive factor."""
        return Estimate(self.value * factor, self.low * factor, self.high * factor)

    def text(self, percent: str, digits: int = 3) -> str:
        """``value (95 %: low to high)``."""
        if not math.isfinite(self.low + self.high):
            return f"{self.value:.{digits}g} (no interval: too few repeats)"
        return (
            f"{self.value:.{digits}g} ({percent}: {self.low:.{digits}g} to {self.high:.{digits}g})"
        )


@dataclass(frozen=True)
class Sample:
    """The ``mean`` of a measure, its standard ``error`` (nan for a single value) and the
    degrees of freedom ``dof`` of this error."""

    mean: float
    error: float
    dof: float

    @classmethod
    def of(cls, values) -> Sample:
        """That of a list of repeats or of :class:`Repeats`."""
        if isinstance(values, Repeats):
            error = values.std / math.sqrt(values.n) if values.n > 1 else math.nan
            return cls(float(values.mean), error, values.n - 1.0)
        x = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
        if not x.size:
            raise ValueError("a measure without a value")
        if not np.all(np.isfinite(x)):
            raise ValueError("a measure: finite values")
        error = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else math.nan
        return cls(float(x.mean()), error, x.size - 1.0)


def interval(terms: Iterable[tuple[float, Sample]], level: float = 0.95) -> Estimate:
    """The sum of the ``terms`` ``(weight, sample)`` and its interval at the ``level`` of
    confidence (infinite when a sample has a single value)."""
    terms = [(w, s) for w, s in terms if w != 0.0]
    value = float(sum(w * s.mean for w, s in terms))
    parts = [((w * s.error) ** 2, s.dof) for w, s in terms]
    total = sum(v for v, _ in parts)
    if not math.isfinite(total):
        return Estimate(value, -math.inf, math.inf)
    if total == 0.0:
        return Estimate(value, value, value)
    dof = total**2 / sum(v**2 / n for v, n in parts if v)
    half = math.sqrt(total) * float(stats.t.ppf(0.5 + 0.5 * level, dof))
    return Estimate(value, value - half, value + half)
