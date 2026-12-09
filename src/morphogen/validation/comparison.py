"""The comparison of a simulation with an experiment in the terms of the ASME V&V 20
standard (2009).

A simulated value ``S`` and the measured one ``D`` give the comparison error ``E = S - D``.
The error of the model, ``delta_model = E - (delta_num + delta_input - delta_D)``, differs
from it by the errors of the numerical solution, of the inputs of the simulation and of the
measurement, unknown but bounded by their standard uncertainties ``u_num``, ``u_input`` and
``u_D``: the standard uncertainty of the validation ``u_val = sqrt(u_num^2 + u_input^2 +
u_D^2)`` and the interval ``E +- k u_val`` that holds ``delta_model`` (``k = 2``: about 95 %
for errors near Gaussian). An interval that holds zero says that the model cannot be told
from the experiment at that level of uncertainty; one that does not, that the model errs by
at least its nearer end.

``u_input`` comes from the sensitivities of ``S`` to its uncertain inputs (first order,
uncorrelated inputs: :func:`input_uncertainty`); ``u_num`` from a study of the discretization
(:func:`numerical_uncertainty`, from the grid convergence index of
:func:`morphogen.structures.verification.grid_convergence`); ``u_D`` from the repeated tests
(the standard deviation of their mean) and the uncertainty of the measuring chain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ValidationComparison:
    """A simulated value against a measured one (ASME V&V 20): ``simulated`` ``S``,
    ``measured`` ``D`` and the standard uncertainties of the numerical solution
    (``numerical``), of the inputs (``inputs``) and of the measurement (``data``)."""

    simulated: float
    measured: float
    numerical: float = 0.0
    inputs: float = 0.0
    data: float = 0.0

    def __post_init__(self) -> None:
        for name in ("simulated", "measured"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name}: a finite value")
        for name in ("numerical", "inputs", "data"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name}: a standard uncertainty, positive or zero")

    @property
    def error(self) -> float:
        """The comparison error ``E = S - D``."""
        return self.simulated - self.measured

    @property
    def relative_error(self) -> float:
        """``E / |D|``."""
        return self.error / abs(self.measured) if self.measured else math.nan

    @property
    def uncertainty(self) -> float:
        """The standard uncertainty of the validation ``u_val``."""
        return math.sqrt(self.numerical**2 + self.inputs**2 + self.data**2)

    def interval(self, coverage: float = 2.0) -> tuple[float, float]:
        """The interval ``E +- k u_val`` that holds the error of the model (``k`` the
        ``coverage`` factor)."""
        half = float(coverage) * self.uncertainty
        return self.error - half, self.error + half

    def consistent(self, coverage: float = 2.0) -> bool:
        """Whether the interval of the error of the model holds zero: the model cannot be
        told from the experiment at this level of uncertainty."""
        low, high = self.interval(coverage)
        return low <= 0.0 <= high

    def to_dict(self, coverage: float = 2.0) -> dict:
        low, high = self.interval(coverage)
        return {
            "simulated": self.simulated,
            "measured": self.measured,
            "error": self.error,
            "relative_error": self.relative_error,
            "u_num": self.numerical,
            "u_input": self.inputs,
            "u_D": self.data,
            "u_val": self.uncertainty,
            "coverage": float(coverage),
            "model_error_interval": [low, high],
            "consistent": self.consistent(coverage),
        }


def compare(
    simulated: float,
    measured,
    *,
    numerical: float = 0.0,
    inputs: float = 0.0,
    data: float | None = None,
    instrument: float = 0.0,
) -> ValidationComparison:
    """The comparison of a ``simulated`` value with a ``measured`` one, or with repeated
    measurements (a sequence: ``D`` their mean and, unless ``data`` is given, ``u_D`` the
    standard deviation of the mean, ``s / sqrt(n)``, combined with the standard uncertainty
    of the measuring chain ``instrument``)."""
    values = np.atleast_1d(np.asarray(measured, dtype=float))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("measured: a value or a sequence of finite values")
    mean = float(values.mean())
    if data is None:
        spread = float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else 0.0
        data = math.hypot(spread, float(instrument))
    return ValidationComparison(float(simulated), mean, float(numerical), float(inputs),
                                float(data))  # fmt: skip


def input_uncertainty(sensitivities: dict, uncertainties: dict) -> float:
    """The standard uncertainty of a simulated value from those of its inputs, to the first
    order for uncorrelated inputs: ``sqrt(sum (dS/dX_i u_i)^2)``, the ``sensitivities``
    ``dS/dX_i`` and the ``uncertainties`` ``u_i`` by the name of each input."""
    missing = set(sensitivities) ^ set(uncertainties)
    if missing:
        raise ValueError(f"sensitivities and uncertainties: the same inputs ({sorted(missing)})")
    total = 0.0
    for name, slope in sensitivities.items():
        u = float(uncertainties[name])
        if not (math.isfinite(u) and u >= 0):
            raise ValueError(f"{name}: a standard uncertainty, positive or zero")
        total += (float(slope) * u) ** 2
    return math.sqrt(total)


def numerical_uncertainty(gci: float, value: float, *, coverage: float = 2.0) -> float:
    """The standard uncertainty of a value from its grid convergence index (relative,
    :func:`morphogen.structures.verification.grid_convergence`): Roache's band of about 95 %
    taken as ``coverage`` standard uncertainties, ``u_num = gci |value| / coverage``."""
    if not (math.isfinite(gci) and gci >= 0):
        raise ValueError("gci: a relative band, positive or zero")
    if not coverage > 0:
        raise ValueError("coverage: a positive factor")
    return float(gci) * abs(float(value)) / float(coverage)


__all__ = ["ValidationComparison", "compare", "input_uncertainty", "numerical_uncertainty"]
