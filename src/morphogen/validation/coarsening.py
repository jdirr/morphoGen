"""The interfaces of a mixture that coarsens, against published phase-field simulations.

A symmetric mixture that has separated by the Cahn–Hilliard equation coarsens in a statistically
self-similar way: scaled by its length, the inverse ``L = 1/S_V`` of the area of its interfaces
per unit volume, its statistics stop changing. Andrews et al. (2020) followed them on large grids
and published them in the public domain (Materials Commons, dataset 106): the length, the mean and
the standard deviation of the mean curvature ``H L`` over the interfaces, the genus per volume
``L³``, and the autocorrelations of the phases and of ``H`` against ``r/L``
(:func:`coarsened_mixture`, ``data/coarsened_mixture.json``; the mixture of equal fractions and
constant mobility).

:func:`interface_statistics` measures the same on a composition of :mod:`morphogen.models.spinodal`,
a periodic grid of values from −1 to 1. Its derivatives are spectral. With the normal ``∇c/|∇c|``::

    H = (∇²c / |∇c| − ∇c · ∇∇c ∇c / |∇c|³) / 2,     K = ∇c · cof(∇∇c) ∇c / |∇c|⁴,

a mean over the interfaces is one over the volume weighted by ``|∇c| (1 + cos(πc/w)) / 2w`` where
``|c| < w`` (the area of the level sets of ``c`` in the band, by the coarea formula), and the
genus per volume is ``−∫K dA / 4πV``, by the theorem of Gauss and Bonnet (theory notes §390).

Cite: Andrews, W. B., Voorhees, P. W., Thornton, K. (2020). Simulation of coarsening in two-phase
systems with dissimilar mobilities. *Comput. Mater. Sci.* 173, 109418, and the dataset,
doi:10.13011/m3-w4pw-sy79."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

import numpy as np
from scipy import fft as sfft

from morphogen import settings
from morphogen.models.spinodal import wave_numbers

__all__ = ["InterfaceStatistics", "coarsened_mixture", "interface_statistics"]


@cache
def _reference() -> str:
    folder = resources.files("morphogen.validation") / "data"
    return (folder / "coarsened_mixture.json").read_text(encoding="utf-8")


def coarsened_mixture() -> dict:
    """The published statistics: ``history``, arrays by name (``time``, ``length``,
    ``mean_curvature``, ``curvature_deviation``, ``genus``, ``fraction``) of the forty instants,
    and ``curves``, by the length of two of them, the ``phase`` and ``curvature``
    autocorrelations at the distances ``distance`` (in lengths)."""
    data = json.loads(_reference())
    return {
        "history": {name: np.array(values) for name, values in data["history"].items()},
        "distance": np.array(data["distance"]),
        "curves": {
            float(length): {name: np.array(values) for name, values in curves.items()}
            for length, curves in data["curves"].items()
        },
    }


@dataclass(frozen=True)
class InterfaceStatistics:
    """The interfaces of a composition: their ``length`` ``L = 1/S_V`` (spacings of the grid),
    the mean and the standard deviation of ``H L``, the ``genus`` in a volume ``L³``, the
    ``fraction`` of the phase 1, and the radial averages of the autocorrelations of the phases
    (``phase``) and of the mean curvature (``curvature``) at the ``distance`` ``r/L``."""

    length: float
    mean_curvature: float
    curvature_deviation: float
    genus: float
    fraction: float
    distance: np.ndarray = field(repr=False)
    phase: np.ndarray = field(repr=False)
    curvature: np.ndarray = field(repr=False)


def interface_statistics(c, *, window: float = 0.4) -> InterfaceStatistics:
    """The :class:`InterfaceStatistics` of the composition ``c`` on a periodic grid of unit
    spacing in 3D, over the band ``|c| < window`` of its interfaces."""
    c = np.asarray(c, dtype=np.float64)
    if c.ndim != 3:
        raise ValueError("the statistics of interfaces take a composition in 3D")
    if not 0.0 < window < 1.0:
        raise ValueError("the window lies between 0 and 1")
    workers = settings.workers()
    hat = sfft.fftn(c, workers=workers)
    k = np.broadcast_arrays(*wave_numbers(c.shape))

    def derivative(*axes) -> np.ndarray:
        factor = np.prod([1j * k[a] for a in axes], axis=0)
        return sfft.ifftn(hat * factor, workers=workers).real

    band = np.abs(c) < window
    if not band.any():
        raise ValueError("no interface: the composition does not cross zero")
    g = [derivative(a)[band] for a in range(3)]
    h = {(a, b): derivative(a, b)[band] for a in range(3) for b in range(a, 3)}
    h |= {(b, a): value for (a, b), value in h.items()}
    slope = np.sqrt(sum(v * v for v in g))
    along = sum(g[a] * g[b] * h[a, b] for a in range(3) for b in range(3))
    mean = 0.5 * ((h[0, 0] + h[1, 1] + h[2, 2]) / slope - along / slope**3)
    gauss = np.zeros_like(slope)
    for a in range(3):
        for b in range(3):
            a1, a2, b1, b2 = (a + 1) % 3, (a + 2) % 3, (b + 1) % 3, (b + 2) % 3
            gauss += g[a] * g[b] * (h[a1, b1] * h[a2, b2] - h[a1, b2] * h[a2, b1])
    gauss /= slope**4

    area = slope * (1.0 + np.cos(np.pi * c[band] / window)) / (2.0 * window)
    total = float(area.sum())
    length = c.size / total
    average = float((area * mean).sum()) / total
    deviation = math.sqrt(float((area * (mean - average) ** 2).sum()) / total)

    def correlation(values) -> np.ndarray:
        power = np.abs(sfft.fftn(values, workers=workers)) ** 2
        return sfft.ifftn(power, workers=workers).real

    radius = np.sqrt(
        sum(
            (np.minimum(np.arange(n), n - np.arange(n)) ** 2.0).reshape(
                [-1 if b == a else 1 for b in range(3)]
            )
            for a, n in enumerate(c.shape)
        )
    )
    shells = np.rint(radius).astype(np.int64).ravel()
    last = min(c.shape) // 2
    count = np.bincount(shells)[:last]

    def radial(values) -> np.ndarray:
        return np.bincount(shells, values.ravel())[:last]

    phase = (c > 0.0).astype(np.float64)
    fraction = float(phase.mean())
    phase = correlation(phase - fraction)
    on, weighted = np.zeros(c.shape), np.zeros(c.shape)
    on[band], weighted[band] = area, area * (mean - average)
    pairs = radial(correlation(on))
    curvature = radial(correlation(weighted)) / np.where(pairs > 0.0, pairs, np.inf)
    return InterfaceStatistics(
        length=length,
        mean_curvature=average * length,
        curvature_deviation=deviation * length,
        genus=-float((area * gauss).sum()) / (4.0 * math.pi * c.size) * length**3,
        fraction=fraction,
        distance=radial(radius) / count / length,
        phase=radial(phase) / count / phase[0, 0, 0],
        curvature=curvature / max(deviation**2, 1e-300),
    )
