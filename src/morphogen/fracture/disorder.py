"""Random strength and toughness of the solid of a periodic cell of the plane: correlated
lognormal multipliers of the tensile strength ``f_t`` and of the critical energy release rate
``G_c`` of each pixel (Berkovich & Buehler 2026).

A realization is a pair of fields ``(m_f, m_G)`` of unit mean, lognormal, with coefficients of
variation ``strength_cov`` and ``toughness_cov`` (0.25 each by default) and the correlation
``cross_correlation`` between them at a point (0.75): ``m = exp(s z - s^2 / 2)``,
``s^2 = ln(1 + cov^2)``, ``z`` a standard Gaussian field of covariance
``exp(-pi/4 (r / l_c)^2)`` (whose integral over the plane is ``l_c^2``; ``l_c`` the
``correlation_length``, 0.15 of the cell's width by default). The two Gaussian fields have the
correlation ``ln(1 + rho cov_f cov_G) / (s_f s_G)`` that gives the correlation ``rho`` of the
multipliers (0.756 for 0.75).

The cell is a torus: the covariance, periodized, is diagonal in the Fourier basis, whose
harmonics are the modes of its Karhunen-Loeve expansion, and a field is white noise filtered
by the square root of the spectrum, kept down to the ``energy_fraction`` of the largest
eigenvalues (99 %) and rescaled to a unit variance. The fields are seamless across the sides
of the cell, as its cracks are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen._utils import as_number
from morphogen.seeding import SeedLike, make_rng


def lognormal_sigma(cov: float) -> float:
    """The standard deviation ``s`` of ``ln m`` of a unit-mean lognormal multiplier ``m`` of
    coefficient of variation ``cov``: ``s^2 = ln(1 + cov^2)``."""
    return math.sqrt(math.log1p(float(cov) ** 2))


@dataclass(frozen=True)
class Disorder:
    """The disorder of the strength and the toughness of a solid (see the module): the
    ``correlation_length`` ``l_c`` of the fields (a length, in the unit of the cell's width),
    the coefficients of variation ``strength_cov`` and ``toughness_cov`` of the multipliers,
    their ``cross_correlation`` at a point and the ``energy_fraction`` of the spectrum kept."""

    correlation_length: float = 0.15
    strength_cov: float = 0.25
    toughness_cov: float = 0.25
    cross_correlation: float = 0.75
    energy_fraction: float = 0.99

    def __post_init__(self) -> None:
        if not (math.isfinite(self.correlation_length) and self.correlation_length > 0):
            raise ValueError("correlation_length: a positive length")
        for name in ("strength_cov", "toughness_cov"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name}: a coefficient of variation, positive or zero")
        if not -1.0 <= self.cross_correlation <= 1.0:
            raise ValueError("cross_correlation: between -1 and 1")
        if not 0.0 < self.energy_fraction <= 1.0:
            raise ValueError("energy_fraction: in (0, 1]")

    @classmethod
    def from_config(cls, spec) -> Disorder | None:
        """A :class:`Disorder`, a mapping of its fields, or None / False (no disorder)."""
        if spec is None or spec is False:
            return None
        if isinstance(spec, Disorder):
            return spec
        if spec is True:
            return cls()
        if not isinstance(spec, dict):
            raise ValueError("disorder: a mapping of correlation_length, strength_cov, ...")
        known = set(cls.__dataclass_fields__)
        unknown = set(spec) - known
        if unknown:
            raise ValueError(f"disorder: unknown keys {sorted(unknown)} (known: {sorted(known)})")
        return cls(**{k: as_number(v, k) for k, v in spec.items()})

    @property
    def gaussian_correlation(self) -> float:
        """The correlation of the two Gaussian fields that gives ``cross_correlation`` to the
        multipliers (clipped to (-0.999, 0.999))."""
        sf, sg = lognormal_sigma(self.strength_cov), lognormal_sigma(self.toughness_cov)
        if sf == 0.0 or sg == 0.0:
            return 0.0
        rho = math.log1p(self.cross_correlation * self.strength_cov * self.toughness_cov)
        return float(np.clip(rho / (sf * sg), -0.999, 0.999))

    def spectrum(self, shape, spacing: float) -> tuple[np.ndarray, int, float]:
        """The filter ``sqrt(lambda)`` of the Fourier modes of a grid ``shape`` (pixels along
        x and y) of pixels of side ``spacing``, the number of modes kept and the share of the
        variance they hold (before the rescaling to a unit variance)."""
        nx, ny = (int(n) for n in shape)
        lc = float(self.correlation_length)

        def axis(n: int) -> np.ndarray:
            offsets = np.arange(n) * spacing
            period = n * spacing
            images = max(3, math.ceil(3.0 * lc / period) + 1)
            return sum(
                np.exp(-0.25 * math.pi * ((offsets + k * period) / lc) ** 2)
                for k in range(-images, images + 1)
            )

        kernel = np.outer(axis(nx), axis(ny))
        kernel /= kernel[0, 0]
        eig = np.maximum(np.fft.fft2(kernel).real, 0.0)
        total = float(eig.sum())
        order = np.sort(eig.ravel())[::-1]
        count = int(np.searchsorted(np.cumsum(order), self.energy_fraction * total) + 1)
        count = max(1, min(count, eig.size))
        kept = np.where(eig >= order[count - 1], eig, 0.0)
        captured = float(kept.sum() / total)
        return np.sqrt(kept / captured), int(np.count_nonzero(kept)), captured

    def sample(
        self, shape, spacing: float, count: int = 1, seed: SeedLike = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """``count`` realizations on a periodic grid ``shape`` of pixels of side ``spacing``:
        the multipliers of the strength and of the toughness, two arrays ``(count, nx, ny)``."""
        rng, _ = make_rng(seed)
        nx, ny = (int(n) for n in shape)
        filt, _, _ = self.spectrum((nx, ny), spacing)

        def field() -> np.ndarray:
            white = rng.standard_normal((int(count), nx, ny))
            return np.fft.ifft2(np.fft.fft2(white) * filt[None]).real

        z_f, z_i = field(), field()
        rho = self.gaussian_correlation
        z_g = rho * z_f + math.sqrt(max(1.0 - rho * rho, 0.0)) * z_i
        sf, sg = lognormal_sigma(self.strength_cov), lognormal_sigma(self.toughness_cov)
        return np.exp(sf * z_f - 0.5 * sf * sf), np.exp(sg * z_g - 0.5 * sg * sg)
