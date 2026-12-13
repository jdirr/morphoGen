"""Non-linear reaction–diffusion systems of random media (Jeulin 2021, §16.4; Decker 1999):
the Schlögl model, Turing structures (Walgraef, Brusselator, Maginu), the complex
Ginzburg–Landau equation and its propeller and membrane variants.

Each system ``∂Z_i/∂t = D_i ΔZ_i + F_i(Z)`` starts from a homogeneous state of its kinetics
perturbed by a weak white noise and is integrated on a periodic lattice by a semi-implicit
spectral scheme: the reaction explicit, the diffusion implicit (``Ẑ ← (Ẑ + dt F̂) / (1 + dt
D |k|²)``, unconditionally stable for the diffusion). The kinetics, with the coefficients of
the book's figures:

* **Schlögl** (16.20), one species: ``F = k₀ - k₁ Z + k₂ Z² - k₃ Z³``, ``k = (0.002, 0.039,
  0.07125, 0.030625)``: two stable states about an unstable one, the domains of each
  growing from the noise and coarsening;
* **Brusselator** (16.23): ``F₁ = α - (β + 1) Z₁ + Z₁² Z₂``, ``F₂ = β Z₁ - Z₁² Z₂``, ``α = 2.3``,
  ``β = 3.4``, ``D₂/D₁ = 8``: the homogeneous state ``(α, β/α)`` is Turing-unstable for ``β >
  (1 + α √(D₁/D₂))²`` and oscillates for ``β > 1 + α²`` (thresholded at ``Z₁ > 3``: the
  book's 3.7 is that of its run of 50000 steps in space);
* **Walgraef** (16.21): ``F₁ = f``, ``F₂ = -f``, ``f = β Z₁² Z₂ - α Z₁``, a transfer
  between a slow species and a fast one that keeps their total ``m = Z₁ + Z₂`` (the
  dislocations of Walgraef & Aifantis 1985: immobile and mobile). The homogeneous state
  ``Z₁ Z₂ = α/β``, ``Z₁ = (m + √(m² - 4α/β))/2``, is Turing-unstable for ``1 < Z₁/Z₂ <
  D₂/D₁`` (the determinant of ``J - k² D`` is ``k² (β Z₁² D₁ - α D₂) + D₁ D₂ k⁴``: the band
  ``k² < (α D₂ - β Z₁² D₁) / (D₁ D₂)`` grows; the total, kept, leaves a zero eigenvalue at
  ``k = 0``). The book gives no coefficients: ``α = β = 1``, ``m = 2.5`` (``Z₁ = 2``, ``Z₂ =
  1/2``), ``D₂/D₁ = 20`` here, the fastest wavelength 13.1 cells;
* **Maginu** (16.22): ``F₁ = Z₁ - Z₁³/3 - Z₂``, ``F₂ = (Z₁ - k Z₂)/c``, ``k = 0.9``, ``c =
  0.45``, ``D₂/D₁ = 6``: ``(0, 0)``, Turing-unstable for ``√(D₁/D₂) <= (1 - √(1 - k)) √c / k``
  (``0 < c < k``);
* **complex Ginzburg–Landau** (16.24): ``∂Z = D ΔZ + A Z - B |Z|² Z``, ``A = α + iγ``, ``B =
  β + iδ``, ``Z = Z₁ + i Z₂``: spiral waves about the homogeneous oscillation ``|Z|² =
  α/β`` (the book gives no coefficients: ``α = β = 1``, ``γ = 0``, ``δ = 1.2`` here);
* **propeller** (16.25), three species, and **membrane** (16.26), four, the modifications of
  Decker with the coefficients of Figs. 16.12 and 16.13 (the membrane's second and fourth
  equations with ``-(β₂ Z₁ + β₁ Z₂) |Z|²`` and ``-(δ₂ Z₃ + δ₁ Z₄) |Z|²``, as in the
  Ginzburg–Landau and propeller models: printed with ``+``, the cubic terms make them blow
  up).

The dispersion relation of the linearized system about its homogeneous state, ``max Re
eig(J - |k|² D)``, gives the Turing instability and the wavelength of the fastest growing
mode (:func:`dispersion`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft


def _schlogl(z, c):
    k0, k1, k2, k3 = c
    return [k0 - k1 * z[0] + k2 * z[0] ** 2 - k3 * z[0] ** 3]


def _brusselator(z, c):
    a, b = c
    x2y = z[0] * z[0] * z[1]
    return [a - (b + 1.0) * z[0] + x2y, b * z[0] - x2y]


def _walgraef(z, c):
    a, b = c[0], c[1]  # c[2], the total mass, sets the homogeneous state
    f = b * z[0] * z[0] * z[1] - a * z[0]
    return [f, -f]


def _maginu(z, c):
    k, cc = c
    return [z[0] - z[0] ** 3 / 3.0 - z[1], (z[0] - k * z[1]) / cc]


def _ginzburg_landau(z, c):
    alpha, gamma, beta, delta = c
    r2 = z[0] * z[0] + z[1] * z[1]
    return [alpha * z[0] - gamma * z[1] - r2 * (beta * z[0] - delta * z[1]),
            alpha * z[1] + gamma * z[0] - r2 * (beta * z[1] + delta * z[0])]  # fmt: skip


def _propeller(z, c):
    alpha, g1, g2, d1, d2 = c
    r2 = z[0] * z[0] + z[1] * z[1] + z[2] * z[2]
    return [alpha * z[0] - g1 * z[1] + (d1 * z[1] - z[0]) * r2,
            alpha * z[1] - g1 * z[0] - (d1 * z[0] + z[1]) * r2,
            (d2 * z[0] - g2 * z[1]) * r2]  # fmt: skip


def _membrane(z, c):
    a1, a2, b1, b2, g1, g2, d1, d2 = c
    r2 = z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3]
    return [a1 * z[1] - a2 * z[3] + (b2 * z[1] - b1 * z[0]) * r2,
            a1 * z[0] + a2 * z[2] - (b2 * z[0] + b1 * z[1]) * r2,
            g1 * z[0] - g2 * z[3] + (d2 * z[3] - d1 * z[2]) * r2,
            g1 * z[2] + g2 * z[1] - (d2 * z[2] + d1 * z[3]) * r2]  # fmt: skip


@dataclass(frozen=True)
class Kinetics:
    """A reaction–diffusion system: its species, coefficients, diffusion coefficients
    (cells² per unit time), time step, the species thresholded and its level, and its
    homogeneous state."""

    name: str
    species: int
    coefficients: tuple[float, ...]
    names: tuple[str, ...]
    diffusion: tuple[float, ...]
    time_step: float
    threshold_species: int
    threshold: float
    reaction: object
    noise: float = 0.05

    def rates(self, z, coefficients) -> np.ndarray:
        return np.asarray(self.reaction(z, coefficients))

    def homogeneous(self, coefficients) -> np.ndarray:
        """The homogeneous state the integration starts from (the unstable root of the
        Schlögl kinetics; ``(α, β/α)`` of the Brusselator; the origin otherwise)."""
        c = tuple(coefficients)
        if self.name == "schlogl":
            roots = np.sort(np.roots([-c[3], c[2], -c[1], c[0]]).real)
            return np.array([roots[1]])
        if self.name == "brusselator":
            return np.array([c[0], c[1] / c[0]])
        if self.name == "walgraef":  # Z1 Z2 = α/β on the line Z1 + Z2 = m, Z1 the larger
            a, b, m = c
            disc = m * m - 4.0 * a / b
            if disc <= 0.0:
                raise ValueError("walgraef: the mass m must exceed 2 √(α/β)")
            z1 = 0.5 * (m + math.sqrt(disc))
            return np.array([z1, m - z1])
        return np.zeros(self.species)

    def jacobian(self, z0, coefficients, eps: float = 1e-6) -> np.ndarray:
        """The Jacobian of the kinetics at ``z0`` (central differences)."""
        z0 = np.asarray(z0, dtype=float)
        out = np.empty((self.species, self.species))
        for j in range(self.species):
            dz = np.zeros(self.species)
            dz[j] = eps
            out[:, j] = (self.rates(z0 + dz, coefficients)
                         - self.rates(z0 - dz, coefficients)) / (2.0 * eps)  # fmt: skip
        return out


KINETICS = {
    k.name: k
    for k in (
        Kinetics("schlogl", 1, (0.002, 0.039, 0.07125, 0.030625), ("k0", "k1", "k2", "k3"),
                 (0.1,), 0.5, 0, 1.45, _schlogl, 0.3),
        Kinetics("brusselator", 2, (2.3, 3.4), ("alpha", "beta"), (1.0, 8.0), 0.05, 0, 3.0,
                 _brusselator, 0.01),
        Kinetics("walgraef", 2, (1.0, 1.0, 2.5), ("alpha", "beta", "mass"), (1.0, 20.0), 0.05,
                 0, 2.0, _walgraef),
        Kinetics("maginu", 2, (0.9, 0.45), ("k", "c"), (1.0, 6.0), 0.05, 0, 0.6, _maginu),
        Kinetics("ginzburg_landau", 2, (1.0, 0.0, 1.0, 1.2), ("alpha", "gamma", "beta", "delta"),
                 (1.0, 1.0), 0.05, 0, 0.0, _ginzburg_landau),
        Kinetics("propeller", 3, (1.5, 1.0, 1.0, 1.4, 1.0),
                 ("alpha", "gamma1", "gamma2", "delta1", "delta2"), (0.5, 0.5, 0.5), 0.02, 2,
                 0.0, _propeller),
        Kinetics("membrane", 4, (1.0, 1.0, 1.0, 2.0, 1.0, -1.0, 1.1, -1.0),
                 ("alpha1", "alpha2", "beta1", "beta2", "gamma1", "gamma2", "delta1", "delta2"),
                 (0.5, 0.5, 0.5, 0.5), 0.02, 1, 0.0, _membrane),
    )
}  # fmt: skip


def dispersion(kinetics: Kinetics, coefficients, diffusion, wavenumbers) -> np.ndarray:
    """``max Re eig(J - |k|² D)`` at the homogeneous state, for each wavenumber ``k``."""
    jac = kinetics.jacobian(kinetics.homogeneous(coefficients), coefficients)
    d = np.diag(np.asarray(diffusion, dtype=float))
    k = np.asarray(wavenumbers, dtype=float)
    return np.array([float(np.max(np.linalg.eigvals(jac - kk * kk * d).real)) for kk in k.ravel()]
                    ).reshape(k.shape)  # fmt: skip


def turing(kinetics: Kinetics, coefficients, diffusion) -> tuple[bool, float]:
    """Whether the homogeneous state is Turing-unstable (stable to uniform perturbations,
    unstable to some wavelength) and the wavelength of the fastest growing mode (cells)."""
    k = np.linspace(1e-3, math.pi, 4096)
    growth = dispersion(kinetics, coefficients, diffusion, k)
    # stable to uniform perturbations; a total that the kinetics keeps (Walgraef) leaves a
    # zero eigenvalue at k = 0, which is no instability
    ev = np.linalg.eigvals(kinetics.jacobian(kinetics.homogeneous(coefficients), coefficients))
    ev = ev[np.abs(ev) > 1e-8 * max(1.0, float(np.abs(ev).max()))]
    uniform = float(ev.real.max()) if ev.size else -math.inf
    best = int(np.argmax(growth))
    unstable = uniform < 0.0 < float(growth[best])
    return unstable, (2.0 * math.pi / float(k[best]) if unstable else math.nan)


def integrate(kinetics: Kinetics, shape, rng, *, coefficients=None, diffusion=None,
              time_step=None, steps: int = 1000, noise: float | None = None,
              callback=None) -> np.ndarray:  # fmt: skip
    """The species after ``steps`` semi-implicit spectral steps on a periodic lattice of
    ``shape`` cells, from the homogeneous state plus a white noise of amplitude ``noise``
    (relative to its scale, at least ``noise``); ``callback(k, z)`` after each step."""
    c = tuple(kinetics.coefficients if coefficients is None else coefficients)
    d = np.asarray(kinetics.diffusion if diffusion is None else diffusion, dtype=float)
    dt = float(kinetics.time_step if time_step is None else time_step)
    shape = tuple(int(n) for n in shape)
    z0 = kinetics.homogeneous(c)
    scale = np.maximum(np.abs(z0), 1.0) * (kinetics.noise if noise is None else float(noise))
    z = z0[:, None, None, None] + scale[:, None, None, None] * rng.standard_normal(
        (kinetics.species, *shape))  # fmt: skip
    freqs = [2.0 * math.pi * np.fft.fftfreq(n) for n in shape[:2]]
    freqs.append(2.0 * math.pi * np.fft.rfftfreq(shape[2]))
    # the symbol of the 7-point Laplacian, as in the explicit schemes of the package
    lap = (
        (2.0 - 2.0 * np.cos(freqs[0]))[:, None, None]
        + (2.0 - 2.0 * np.cos(freqs[1]))[None, :, None]
        + (2.0 - 2.0 * np.cos(freqs[2]))[None, None, :]
    )
    denominators = [1.0 + dt * d[i] * lap for i in range(kinetics.species)]
    for step in range(int(steps)):
        f = kinetics.rates(z, c)
        for i in range(kinetics.species):
            spectrum = sfft.rfftn(z[i] + dt * f[i], workers=-1)
            z[i] = sfft.irfftn(spectrum / denominators[i], s=shape, workers=-1)
        if callback is not None:
            callback(step + 1, z)
    return z
