"""Strain–life: the life of a point from the cycle of its strains and stresses, where the
cycle passes the yield and the stress criteria of :mod:`morphogen.homogenization.fatigue`,
which judge an elastic shakedown, no longer hold.

*The curve* (:class:`StrainLife`): Basquin's and Coffin and Manson's laws summed (Morrow
1965), the elastic and the plastic parts of the strain amplitude against the reversals
``2N``::

    ε_a = σ'_f / E (2N)^b + ε'_f (2N)^c,

and in torsion ``γ_a = τ'_f / G (2N)^{b0} + γ'_f (2N)^{c0}``, by default after von Mises
(``τ'_f = σ'_f / sqrt(3)``, ``γ'_f = sqrt(3) ε'_f``, the same exponents,
``G = E / (2 (1 + ν))``; Socie & Marquis 2000). A mean stress lowers the elastic part
(Morrow: ``σ'_f - σ_m``); the parameter of Smith, Watson and Topper (1970) takes it in the
largest stress of the cycle: ``σ_max ε_a = σ'_f² / E (2N)^{2b} + σ'_f ε'_f (2N)^{b+c}``.
The cyclic stress–strain curve that the two laws imply (compatibility: ``n' = b / c``,
``K' = σ'_f / ε'_f^{n'}``), or one given, ``ε_a = σ_a / E + (σ_a / K')^{1/n'}``
(Ramberg & Osgood 1943), gives the stress of an amplitude (:meth:`StrainLife.stress`) and
a von Mises plasticity with kinematic hardening that follows it on stabilized cycles
(:func:`cyclic_plasticity`).

*The fit* (:func:`fit_strain_life`), on the failures of strain-controlled tests: with
their stress amplitudes, as ASTM E606 does, ``log σ_a`` and ``log ε_pa`` against
``log 2N`` by least squares (``ε_pa = ε_a - σ_a / E``) and the cyclic curve from the
same points; with the strains alone, the four constants by least squares on ``log ε_a``,
the exponents bounded to the ranges of metals (``b`` in ``[-0.2, -0.02]``, ``c`` in
``[-1, -0.3]``).

*Criteria of a critical plane* (Socie & Marquis 2000), on the strains (tensor
components) and stresses of the points along a cycle. On the plane of normal ``n``: the
normal strain ``ε_n = n·ε n``, the shear strain vector ``ε n - ε_n n`` (its engineering
amplitude ``γ_a``, twice the radius of the smallest circle that holds its path, as for the
stresses of §85) and the largest normal stress ``σ_n,max``:

* :class:`SmithWatsonTopper` (tensile cracks): ``max_n σ_n,max Δε_n / 2`` against
  Smith, Watson and Topper's curve;
* :class:`FatemiSocie` (shear cracks that the normal stress opens; Fatemi & Socie 1988):
  ``γ_a (1 + k σ_n,max / σ_y)`` on the plane of the largest shear strain amplitude,
  against the torsion curve;
* :class:`BrownMiller` (shear cracks and the normal strain; Kandil, Brown & Miller 1982):
  ``γ_a + S Δε_n`` on the plane of the largest shear strain amplitude, against
  ``(1 + ν_e + (1 - ν_e) S) σ'_f / E (2N)^b + (1 + ν_p + (1 - ν_p) S) ε'_f (2N)^c``,
  ``ν_p = 1/2``.

The planes are searched as in §85: a spiral of normals over a hemisphere, then grids
three times finer around the best six, four times; among the planes of the largest shear
found within a thousandth (the cone of those of a tension), that of the largest
parameter. A cycle is the common period of the
components (``counting="block"``), counted as one cycle; with ``counting="rainflow"`` the
history of the plane is counted cycle by cycle (rainflow, ASTM E1049: the normal strain
for Smith, Watson and Topper, the shear strain projected on twelve directions of the plane
for the others, the largest normal stress and the range of the normal strain those of the
whole period) and Miner's sum of their damages gives the life, the plane that of the
largest damage (among the planes of the largest shear, within half a per cent, for
Fatemi and Socie and for Brown and Miller): the components that cycle within the period
(asynchronous loads) count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize

from morphogen._jit import njit, prange
from morphogen._utils import as_integer, as_number
from morphogen.homogenization.fatigue import PLANES, _ball, _spiral

#: The criteria of strain by their names in configurations
STRAIN_CRITERIA = ("smith_watson_topper", "fatemi_socie", "brown_miller")
#: How the cycles of a period are counted
COUNTINGS = ("block", "rainflow")
#: The directions of the plane on which the shear strain is projected for the rainflow count
_DIRECTIONS = 12


def _positive(name: str, **values) -> None:
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if isinstance(value, bool) or not (math.isfinite(number) and number > 0):
            raise ValueError(f"{name}: a positive {key}, got {value!r}")


def _negative(name: str, **values) -> None:
    for key, value in values.items():
        number = as_number(value, f"{name}: {key}")
        if not (math.isfinite(number) and number < 0):
            raise ValueError(f"{name}: a negative {key}, got {value!r}")


def _invert(terms, values) -> np.ndarray:
    """The lives ``N`` at which ``Σ A_i (2N)^{a_i}`` (``terms``: pairs ``(A_i, a_i)``, the
    exponents negative) equals ``values``: bisection on ``log10 2N`` from 1 to 10^16
    reversals; infinite for a value of 0 or less, a half cycle above the value at one
    reversal."""
    target = np.asarray(values, dtype=float)
    low = np.zeros(target.shape)
    high = np.full(target.shape, 16.0)
    for _ in range(60):
        mid = 0.5 * (low + high)
        value = sum(a * 10.0 ** (e * mid) for a, e in terms)
        above = value > target
        low, high = np.where(above, mid, low), np.where(above, high, mid)
    out = 0.5 * 10.0 ** (0.5 * (low + high))
    out = np.where(target <= 0.0, np.inf, out)
    first = sum(a for a, _ in terms)
    return np.where(target >= first, 0.5, out)


# -- the curve ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class StrainLife:
    """Coffin, Manson and Basquin's strain–life curve (see the module): the ``modulus`` E,
    the fatigue ``strength`` σ'_f and its ``exponent`` b, the fatigue ``ductility`` ε'_f
    and its ``ductility_exponent`` c (both exponents negative), the elastic ``poisson``
    ratio; the torsion curve ``shear`` (G, τ'_f, b0, γ'_f, c0), by default after von
    Mises; the cyclic curve ``cyclic`` (K', n'), by default that of the compatibility of
    the two laws."""

    modulus: float
    strength: float
    exponent: float
    ductility: float
    ductility_exponent: float
    poisson: float = 0.3
    shear: tuple[float, float, float, float, float] | None = None
    cyclic: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _positive("StrainLife", modulus=self.modulus, strength=self.strength,
                  ductility=self.ductility)  # fmt: skip
        _negative("StrainLife", exponent=self.exponent,
                  ductility_exponent=self.ductility_exponent)  # fmt: skip
        if not -1.0 < as_number(self.poisson, "StrainLife: poisson") < 0.5:
            raise ValueError(
                f"StrainLife: a Poisson's ratio between -1 and 1/2, got {self.poisson}"
            )
        if self.shear is not None:
            shear = tuple(as_number(v, "StrainLife: shear") for v in self.shear)
            if len(shear) != 5:
                raise ValueError("StrainLife: shear is (G, tau_f, b0, gamma_f, c0)")
            _positive("StrainLife", **{"shear modulus": shear[0], "shear strength": shear[1],
                                       "shear ductility": shear[3]})  # fmt: skip
            _negative("StrainLife", **{"shear exponents": max(shear[2], shear[4])})
            object.__setattr__(self, "shear", shear)
        if self.cyclic is not None:
            cyclic = tuple(as_number(v, "StrainLife: cyclic") for v in self.cyclic)
            if len(cyclic) != 2:
                raise ValueError("StrainLife: cyclic is (K', n')")
            _positive("StrainLife", **{"cyclic strength": cyclic[0], "cyclic exponent": cyclic[1]})
            object.__setattr__(self, "cyclic", cyclic)

    @property
    def torsion(self) -> tuple[float, float, float, float, float]:
        """The torsion curve (G, τ'_f, b0, γ'_f, c0): the one given, or von Mises'."""
        if self.shear is not None:
            return self.shear
        shear_modulus = self.modulus / (2.0 * (1.0 + self.poisson))
        return (shear_modulus, self.strength / math.sqrt(3.0), self.exponent,
                math.sqrt(3.0) * self.ductility, self.ductility_exponent)  # fmt: skip

    @property
    def hardening(self) -> tuple[float, float]:
        """The cyclic curve (K', n'): the one given, or that of the compatibility."""
        if self.cyclic is not None:
            return self.cyclic
        n = self.exponent / self.ductility_exponent
        return self.strength / self.ductility**n, n

    def terms(self, mean: float = 0.0):
        """The two terms ``(A, a)`` of the strain amplitude, a mean stress taken off the
        strength (Morrow)."""
        return ((self.strength - mean) / self.modulus, self.exponent), (
            self.ductility, self.ductility_exponent)  # fmt: skip

    def amplitude(self, cycles, mean: float = 0.0):
        """The strain amplitude that lasts ``cycles`` (under a ``mean`` stress)."""
        reversals = 2.0 * np.asarray(cycles, dtype=float)
        out = sum(a * reversals**e for a, e in self.terms(mean))
        return float(out) if np.ndim(cycles) == 0 else out

    def life(self, amplitude, mean: float = 0.0):
        """The cycles that a strain ``amplitude`` lasts (under a ``mean`` stress)."""
        out = _invert(self.terms(mean), amplitude)
        return float(out) if np.ndim(amplitude) == 0 else out

    def swt_terms(self):
        """The two terms of Smith, Watson and Topper's parameter ``σ_max ε_a``."""
        elastic = (self.strength**2 / self.modulus, 2.0 * self.exponent)
        plastic = (self.strength * self.ductility, self.exponent + self.ductility_exponent)
        return elastic, plastic

    def swt(self, cycles):
        """Smith, Watson and Topper's parameter ``σ_max ε_a`` that lasts ``cycles``."""
        reversals = 2.0 * np.asarray(cycles, dtype=float)
        out = sum(a * reversals**e for a, e in self.swt_terms())
        return float(out) if np.ndim(cycles) == 0 else out

    def shear_terms(self):
        """The two terms of the torsion curve."""
        g, tau, b0, gamma, c0 = self.torsion
        return (tau / g, b0), (gamma, c0)

    def shear_amplitude(self, cycles):
        """The engineering shear strain amplitude that lasts ``cycles`` in torsion."""
        reversals = 2.0 * np.asarray(cycles, dtype=float)
        out = sum(a * reversals**e for a, e in self.shear_terms())
        return float(out) if np.ndim(cycles) == 0 else out

    def stress(self, amplitude):
        """The stress amplitude of the cyclic curve at a strain ``amplitude``."""
        k, n = self.hardening
        strain = np.asarray(amplitude, dtype=float)
        low = np.zeros(strain.shape)
        high = np.maximum(self.modulus * strain, 1e-300)
        for _ in range(80):
            mid = 0.5 * (low + high)
            reached = mid / self.modulus + (mid / k) ** (1.0 / n)
            above = reached > strain
            low, high = np.where(above, low, mid), np.where(above, mid, high)
        out = 0.5 * (low + high)
        return float(out) if np.ndim(amplitude) == 0 else out


def fit_strain_life(strain, cycles, stress=None, *, modulus: float, poisson: float = 0.3,
                    runout=None) -> StrainLife:  # fmt: skip
    """The strain–life curve of strain-controlled tests (see the module): their strain
    amplitudes ``strain``, lives ``cycles`` and, if measured, stress amplitudes ``stress``;
    the ``modulus`` and the elastic ``poisson`` ratio of the material; the run-outs
    (``runout``) left out."""
    eps = np.asarray(strain, dtype=float).ravel()
    n = np.asarray(cycles, dtype=float).ravel()
    if eps.size != n.size or eps.size < 3:
        raise ValueError("fit_strain_life: as many strains as lives, three at least")
    keep = np.ones(eps.size, dtype=bool) if runout is None else ~np.asarray(runout, bool).ravel()
    if not (np.all(eps > 0) and np.all(n > 0)):
        raise ValueError("fit_strain_life: positive strains and lives")
    eps, n = eps[keep], n[keep]
    x = np.log10(2.0 * n)
    if eps.size < 3 or np.unique(x).size < 2:
        raise ValueError("fit_strain_life: three failures at two lives at least")
    _positive("fit_strain_life", modulus=modulus)
    if stress is not None:
        sig = np.asarray(stress, dtype=float).ravel()[keep]
        b, log_s = np.polyfit(x, np.log10(sig), 1)
        plastic = eps - sig / modulus
        useful = plastic > 1e-3 * eps
        if useful.sum() < 2:
            raise ValueError("fit_strain_life: two tests with a plastic strain at least")
        c, log_e = np.polyfit(x[useful], np.log10(plastic[useful]), 1)
        n_cyc, log_k = np.polyfit(np.log10(plastic[useful]), np.log10(sig[useful]), 1)
        return StrainLife(float(modulus), 10.0**log_s, float(b), 10.0**log_e, float(c),
                          poisson, cyclic=(10.0**log_k, float(n_cyc)))  # fmt: skip

    def residual(theta):
        log_s, b, log_e, c = theta
        model = 10.0**log_s / modulus * (2.0 * n) ** b + 10.0**log_e * (2.0 * n) ** c
        return np.log10(model) - np.log10(eps)

    longest, shortest = np.argmax(n), np.argmin(n)
    start = [math.log10(max(eps[longest] * modulus / (2.0 * n[longest]) ** -0.09, 1e-6)),
             -0.09, math.log10(max(eps[shortest] / (2.0 * n[shortest]) ** -0.6, 1e-9)),
             -0.6]  # fmt: skip
    bounds = ([-3.0, -0.2, -6.0, -1.0], [6.0, -0.02, 2.0, -0.3])
    found = optimize.least_squares(residual, start, method="trf", bounds=bounds)
    log_s, b, log_e, c = found.x
    return StrainLife(float(modulus), 10.0**log_s, float(b), 10.0**log_e, float(c), poisson)


def cyclic_plasticity(curve: StrainLife, *, terms: int = 4, low: float = 1e-5,
                      high: float = 2e-2):  # fmt: skip
    """A von Mises plasticity with ``terms`` nonlinear kinematic hardenings
    (:class:`~morphogen.homogenization.behaviours.Plasticity`) whose stabilized symmetric
    cycles follow the cyclic curve of ``curve``: the amplitude ``σ_y + Σ (C_i / D_i)
    tanh(D_i ε_pa)`` of Armstrong and Frederick's terms (Chaboche 1986) fitted to
    ``K' ε_pa^{n'}`` by non-negative least squares between the plastic strain amplitudes
    ``low`` and ``high``, the ``D_i`` spread over that range. The Masing behaviour of a
    stabilized material, with no additional hardening of non-proportional cycles."""
    from morphogen.homogenization.behaviours import Plasticity

    k, n = curve.hardening
    plastic = np.logspace(math.log10(low), math.log10(high), 60)
    target = k * plastic**n
    rates = 1.0 / np.logspace(math.log10(low), math.log10(high), int(terms))
    basis = np.column_stack([np.ones_like(plastic)] + [np.tanh(d * plastic) / d for d in rates])
    weights, _ = optimize.nnls(basis / target[:, None], np.ones_like(target))
    pairs = tuple((float(c), float(d)) for c, d in zip(weights[1:], rates, strict=True))
    return Plasticity(yield_stress=float(weights[0]), kinematic=pairs)


# -- rainflow ----------------------------------------------------------------------------------


@njit(cache=True)
def _turning(series):
    """The turning points of a series (its peaks and valleys, plateaus merged), the
    series first rotated to start at its largest value, so that a period repeated counts
    whole cycles."""
    n = series.size
    start = 0
    for i in range(n):
        if series[i] > series[start]:
            start = i
    rotated = np.empty(n + 1)
    for i in range(n):
        rotated[i] = series[(start + i) % n]
    rotated[n] = rotated[0]
    out = np.empty(n + 1)
    m = 0
    for i in range(n + 1):
        value = rotated[i]
        if m >= 1 and value == out[m - 1]:
            continue
        if m >= 2 and (out[m - 1] - out[m - 2]) * (value - out[m - 1]) > 0:
            out[m - 1] = value  # still rising or falling
            continue
        out[m] = value
        m += 1
    return out[:m]


@njit(cache=True)
def _rainflow(series, ranges, counts):
    """The cycles of a periodic series by rainflow (ASTM E1049, the series started at its
    largest value): their ``ranges`` and ``counts`` (1, or 1/2 for the residue), written;
    their number."""
    points = _turning(series)
    stack = np.empty(points.size)
    top = 0
    found = 0
    for value in points:
        stack[top] = value
        top += 1
        while top >= 3:
            x = abs(stack[top - 1] - stack[top - 2])
            y = abs(stack[top - 2] - stack[top - 3])
            if x < y:
                break
            if top == 3:
                ranges[found] = y
                counts[found] = 0.5
                found += 1
                stack[0] = stack[1]
                stack[1] = stack[2]
                top = 2
            else:
                ranges[found] = y
                counts[found] = 1.0
                found += 1
                stack[top - 3] = stack[top - 1]
                top -= 2
    for i in range(top - 1):
        ranges[found] = abs(stack[i + 1] - stack[i])
        counts[found] = 0.5
        found += 1
    return found


def rainflow(series) -> tuple[np.ndarray, np.ndarray]:
    """The cycles of a periodic ``series`` (one period, its last value not repeating its
    first) by rainflow counting: their ranges and counts (1, or 1/2)."""
    values = np.ascontiguousarray(np.asarray(series, dtype=float).ravel())
    if values.size < 2:
        return np.zeros(0), np.zeros(0)
    ranges, counts = np.zeros(values.size + 2), np.zeros(values.size + 2)
    found = _rainflow(values, ranges, counts)
    keep = ranges[:found] > 0
    return ranges[:found][keep], counts[:found][keep]


# -- critical planes ---------------------------------------------------------------------------


@njit(cache=True)
def _strain_plane(strain, stress, normal, tol, shear, weights, centre):
    """On the plane of ``normal``, along the strains (tensor components) and stresses
    (steps x 6): the half range of the normal strain, the engineering amplitude of the
    shear strain and the largest normal stress."""
    steps = strain.shape[0]
    nx, ny, nz = normal[0], normal[1], normal[2]
    largest = -math.inf
    low, high = math.inf, -math.inf
    for t in range(steps):
        e = strain[t]
        tx = e[0] * nx + e[5] * ny + e[4] * nz
        ty = e[5] * nx + e[1] * ny + e[3] * nz
        tz = e[4] * nx + e[3] * ny + e[2] * nz
        en = tx * nx + ty * ny + tz * nz
        shear[t, 0] = tx - en * nx
        shear[t, 1] = ty - en * ny
        shear[t, 2] = tz - en * nz
        low = min(low, en)
        high = max(high, en)
        s = stress[t]
        sx = s[0] * nx + s[5] * ny + s[4] * nz
        sy = s[5] * nx + s[1] * ny + s[3] * nz
        sz = s[4] * nx + s[3] * ny + s[2] * nz
        largest = max(largest, sx * nx + sy * ny + sz * nz)
    return 0.5 * (high - low), 2.0 * _ball(shear, tol, weights, centre), largest


@njit(cache=True)
def _search(kind, half, gamma, sigma, a):
    """What the search of the planes maximizes: the parameter of Smith, Watson and Topper;
    the shear strain amplitude for the others, whose plane is that of the largest shear."""
    if kind == 0:
        return max(sigma, 0.0) * half
    return gamma


@njit(cache=True)
def _objective(kind, half, gamma, sigma, a):
    if kind == 0:  # Smith, Watson and Topper
        return max(sigma, 0.0) * half
    if kind == 1:  # Fatemi and Socie
        return gamma * max(1.0 + a * sigma, 0.0)
    return gamma + a * 2.0 * half  # Brown and Miller


@njit(parallel=True, cache=True)
def _strain_planes(strain, stress, normals, kind, a, tol, values, planes, halves, gammas, sigmas):
    """The critical plane of each point (strains and stresses: steps x points x 6): the
    largest value of the parameter of the criterion ``kind`` over the planes, its normal,
    and the half range of the normal strain, the shear strain amplitude and the largest
    normal stress there."""
    steps, n, _ = strain.shape
    m = normals.shape[0]
    spacing = math.sqrt(2.0 * math.pi / m)
    starts = 6
    for p in prange(n):
        e_hist = np.empty((steps, 6))
        s_hist = np.empty((steps, 6))
        for t in range(steps):
            for c in range(6):
                e_hist[t, c] = strain[t, p, c]
                s_hist[t, c] = stress[t, p, c]
        shear = np.empty((steps, 3))
        weights = np.empty(steps)
        centre = np.empty(3)
        top = np.full(starts, -math.inf)
        index = np.zeros(starts, dtype=np.int64)
        for j in range(m):
            half, gamma, sigma = _strain_plane(e_hist, s_hist, normals[j], tol, shear, weights,
                                               centre)  # fmt: skip
            value = _search(kind, half, gamma, sigma, a)
            worst = 0
            for q in range(1, starts):
                if top[q] < top[worst]:
                    worst = q
            if value > top[worst]:
                top[worst], index[worst] = value, j
        found = np.empty((starts, 5))  # searched, parameter, half, gamma, sigma
        found_normals = np.empty((starts, 3))
        trial = np.empty(3)
        e1 = np.empty(3)
        e2 = np.empty(3)
        for q in range(starts):
            best = normals[index[q]].copy()
            half, gamma, sigma = _strain_plane(e_hist, s_hist, best, tol, shear, weights, centre)
            value = _search(kind, half, gamma, sigma, a)
            step = 0.5 * spacing
            for _ in range(4):
                axis = 0 if abs(best[0]) < 0.9 else 1
                e1[:] = 0.0
                e1[axis] = 1.0
                dot = e1[0] * best[0] + e1[1] * best[1] + e1[2] * best[2]
                for c in range(3):
                    e1[c] -= dot * best[c]
                norm = math.sqrt(e1[0] ** 2 + e1[1] ** 2 + e1[2] ** 2)
                for c in range(3):
                    e1[c] /= norm
                e2[0] = best[1] * e1[2] - best[2] * e1[1]
                e2[1] = best[2] * e1[0] - best[0] * e1[2]
                e2[2] = best[0] * e1[1] - best[1] * e1[0]
                origin = best.copy()
                for i in range(-2, 3):
                    for j in range(-2, 3):
                        if i == 0 and j == 0:
                            continue
                        for c in range(3):
                            trial[c] = origin[c] + step * (i * e1[c] + j * e2[c])
                        norm = math.sqrt(trial[0] ** 2 + trial[1] ** 2 + trial[2] ** 2)
                        for c in range(3):
                            trial[c] /= norm
                        h2, g2, s2 = _strain_plane(e_hist, s_hist, trial, tol, shear, weights,
                                                   centre)  # fmt: skip
                        v2 = _search(kind, h2, g2, s2, a)
                        if v2 > value:
                            value, half, gamma, sigma = v2, h2, g2, s2
                            best[:] = trial
                step /= 3.0
            found[q, 0] = value
            found[q, 1] = _objective(kind, half, gamma, sigma, a)
            found[q, 2], found[q, 3], found[q, 4] = half, gamma, sigma
            found_normals[q] = best
        # among the planes found within a thousandth of the largest searched value (the
        # cone of the largest shear of a tension), that of the largest parameter
        peak = found[:, 0].max()
        choice, chosen = 0, -math.inf
        for q in range(starts):
            if found[q, 0] < 0.999 * peak:
                continue
            if found[q, 1] > chosen:
                chosen, choice = found[q, 1], q
        values[p], halves[p] = found[choice, 1], found[choice, 2]
        gammas[p], sigmas[p] = found[choice, 3], found[choice, 4]
        for c in range(3):
            planes[p, c] = found_normals[choice, c]


def _histories(strain, stress, name: str):
    e = np.asarray(strain, dtype=float)
    s = np.asarray(stress, dtype=float)
    if e.ndim < 2 or e.shape[-1] != 6 or e.shape[0] < 2 or e.shape != s.shape:
        raise ValueError(
            f"{name}: the strains and the stresses of a cycle, of one shape steps x ... x 6 "
            "(Voigt 11 22 33 23 31 12; tensor components of the strain), two steps at least"
        )
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(s))):
        raise ValueError(f"{name}: strains and stresses that are finite")
    return e, s


class _StrainCriterion:
    """A criterion of strain on a critical plane: its ``curve``, the number of ``planes``
    of the first search, the ``counting`` of the cycles of a period and the design life
    ``cycles`` at which the parameter is compared (:attr:`limit`)."""

    curve: StrainLife
    planes: int
    counting: str
    cycles: float
    _kind = 0
    needs_strain = True

    def _check(self, name: str) -> None:
        if not isinstance(self.curve, StrainLife):
            raise ValueError(f"{name}: a StrainLife curve")
        if int(self.planes) < 20:
            raise ValueError(f"{name}: 20 planes at least for the first search")
        if self.counting not in COUNTINGS:
            raise ValueError(f"{name}: counting one of {COUNTINGS}, got {self.counting!r}")
        _positive(name, cycles=self.cycles)

    @property
    def coefficient(self) -> float:
        return 0.0

    def life_terms(self):
        raise NotImplementedError

    @property
    def limit(self) -> float:
        """The parameter that lasts the design life ``cycles``."""
        reversals = 2.0 * self.cycles
        return float(sum(a * reversals**e for a, e in self.life_terms()))

    def critical_plane(self, strain, stress) -> dict:
        """The critical plane of each point of a cycle of ``strain`` (tensor components)
        and ``stress`` (steps x ... x 6): the ``parameter`` of the criterion (the largest
        over the planes), the ``normal`` of the plane, the half range of its normal strain
        (``normal_strain``), its engineering shear strain amplitude (``shear_strain``) and
        its largest ``normal_stress``."""
        e, s = _histories(strain, stress, self.name)
        shape = e.shape[1:-1]
        flat_e = np.ascontiguousarray(e.reshape(e.shape[0], -1, 6))
        flat_s = np.ascontiguousarray(s.reshape(s.shape[0], -1, 6))
        n = flat_e.shape[1]
        values, halves, gammas, sigmas = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        normals = np.zeros((n, 3))
        _strain_planes(flat_e, flat_s, _spiral(int(self.planes)), self._kind,
                       float(self.coefficient), 1e-9, values, normals, halves, gammas,
                       sigmas)  # fmt: skip
        return {"parameter": values.reshape(shape), "normal": normals.reshape(*shape, 3),
                "normal_strain": halves.reshape(shape), "shear_strain": gammas.reshape(shape),
                "normal_stress": sigmas.reshape(shape)}  # fmt: skip

    def equivalent(self, strain, stress) -> np.ndarray:
        """The parameter of each point (the block of the cycle, as one cycle), to be
        compared with :attr:`limit`."""
        return self.critical_plane(strain, stress)["parameter"]

    def life(self, strain, stress) -> np.ndarray:
        """The life of each point, in cycles of the period of the histories: from the
        parameter of its critical plane (``counting="block"``), or from the damages of the
        cycles counted by rainflow on its planes (``"rainflow"``)."""
        if self.counting == "block":
            return _invert(self.life_terms(), self.equivalent(strain, stress))
        e, s = _histories(strain, stress, self.name)
        shape = e.shape[1:-1]
        flat_e = e.reshape(e.shape[0], -1, 6)
        flat_s = s.reshape(s.shape[0], -1, 6)
        lives = np.array([self._rainflow_life(flat_e[:, p], flat_s[:, p])
                          for p in range(flat_e.shape[1])])  # fmt: skip
        return lives.reshape(shape)

    def _rainflow_life(self, strain, stress) -> float:
        """The life of one point from the damage of the cycles counted on its planes."""
        normals = _spiral(int(self.planes))
        tensor = np.zeros((strain.shape[0], 3, 3))
        stresses = np.zeros((stress.shape[0], 3, 3))
        for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))):
            tensor[:, i, j] = tensor[:, j, i] = strain[:, k]
            stresses[:, i, j] = stresses[:, j, i] = stress[:, k]
        history = strain[:-1] if np.allclose(strain[0], strain[-1]) else strain
        steps = history.shape[0]
        if self._kind != 0:  # the planes of the largest shear strain amplitude
            e_hist = np.ascontiguousarray(strain, dtype=float)
            s_hist = np.ascontiguousarray(stress, dtype=float)
            work = (np.empty((strain.shape[0], 3)), np.empty(strain.shape[0]), np.empty(3))
            shears = np.array([_strain_plane(e_hist, s_hist, normal, 1e-9, *work)[1]
                               for normal in normals])  # fmt: skip
            normals = normals[shears >= 0.995 * shears.max()]
        worst = 0.0
        for normal in normals:
            vector = tensor[:steps] @ normal
            normal_strain = vector @ normal
            shear = vector - normal_strain[:, None] * normal[None, :]
            sigma = float((stresses @ normal @ normal).max())
            half = 0.5 * float(normal_strain.max() - normal_strain.min())
            if self._kind == 0:  # the normal strain, counted
                ranges, counts = rainflow(normal_strain)
                parameter = max(sigma, 0.0) * 0.5 * ranges
                damage = float(np.sum(counts / _invert(self.life_terms(), parameter)))
            else:  # the shear strain, projected on directions of the plane and counted
                axis = (
                    np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                )
                first = axis - (axis @ normal) * normal
                first /= np.linalg.norm(first)
                second = np.cross(normal, first)
                damage = 0.0
                for angle in np.arange(_DIRECTIONS) * math.pi / _DIRECTIONS:
                    direction = math.cos(angle) * first + math.sin(angle) * second
                    ranges, counts = rainflow(2.0 * (shear @ direction))
                    amplitude = 0.5 * ranges
                    if self._kind == 1:
                        parameter = amplitude * max(1.0 + self.coefficient * sigma, 0.0)
                    else:
                        parameter = amplitude + self.coefficient * 2.0 * half
                    damage = max(damage, float(np.sum(counts / _invert(self.life_terms(),
                                                                         parameter))))  # fmt: skip
            worst = max(worst, damage)
        return math.inf if worst <= 0.0 else 1.0 / worst


@dataclass(frozen=True)
class SmithWatsonTopper(_StrainCriterion):
    """Smith, Watson and Topper's criterion on the critical plane (see the module):
    ``max_n σ_n,max Δε_n / 2`` against ``σ'_f² / E (2N)^{2b} + σ'_f ε'_f (2N)^{b+c}``."""

    curve: StrainLife
    planes: int = PLANES
    counting: str = "block"
    cycles: float = 1e6
    name = "smith_watson_topper"
    _kind = 0

    def __post_init__(self) -> None:
        self._check("SmithWatsonTopper")

    def life_terms(self):
        return self.curve.swt_terms()


@dataclass(frozen=True)
class FatemiSocie(_StrainCriterion):
    """Fatemi and Socie's criterion (see the module): ``max_n γ_a (1 + k σ_n,max /
    σ_y)`` against the torsion curve; ``yield_stress`` σ_y, ``k`` (about 1 for steels,
    fitted to the tension and torsion tests of a material)."""

    curve: StrainLife
    yield_stress: float
    k: float = 1.0
    planes: int = PLANES
    counting: str = "block"
    cycles: float = 1e6
    name = "fatemi_socie"
    _kind = 1

    def __post_init__(self) -> None:
        self._check("FatemiSocie")
        _positive("FatemiSocie", yield_stress=self.yield_stress)
        if not (math.isfinite(self.k) and self.k >= 0):
            raise ValueError("FatemiSocie: k of 0 or more")

    @property
    def coefficient(self) -> float:
        return self.k / self.yield_stress

    def life_terms(self):
        return self.curve.shear_terms()


@dataclass(frozen=True)
class BrownMiller(_StrainCriterion):
    """Brown and Miller's criterion (see the module): ``max_n γ_a + S Δε_n`` against
    ``(1 + ν_e + (1 - ν_e) S) σ'_f / E (2N)^b + (1 + ν_p + (1 - ν_p) S) ε'_f (2N)^c``,
    ``ν_e`` the curve's elastic Poisson's ratio, ``ν_p = 1/2``; ``s`` the weight S of the
    normal strain."""

    curve: StrainLife
    s: float = 0.3
    planes: int = PLANES
    counting: str = "block"
    cycles: float = 1e6
    name = "brown_miller"
    _kind = 2

    def __post_init__(self) -> None:
        self._check("BrownMiller")
        if not (math.isfinite(self.s) and self.s >= 0):
            raise ValueError("BrownMiller: s of 0 or more")

    @property
    def coefficient(self) -> float:
        return self.s

    def life_terms(self):
        nu = self.curve.poisson
        elastic = (1.0 + nu + (1.0 - nu) * self.s) * self.curve.strength / self.curve.modulus
        plastic = (1.5 + 0.5 * self.s) * self.curve.ductility
        return (elastic, self.curve.exponent), (plastic, self.curve.ductility_exponent)


def curve_from_config(spec) -> StrainLife:
    """A strain–life curve from a mapping of its ``modulus``, ``strength``, ``exponent``,
    ``ductility`` and ``ductility_exponent``, and its ``poisson``, ``shear`` and ``cyclic``
    if any."""
    if isinstance(spec, StrainLife):
        return spec
    if not isinstance(spec, dict):
        raise ValueError("a strain–life curve: a mapping of its modulus, strength, exponent, "
                         "ductility and ductility_exponent")  # fmt: skip
    needed = {"modulus", "strength", "exponent", "ductility", "ductility_exponent"}
    allowed = needed | {"poisson", "shear", "cyclic"}
    unknown = sorted(set(spec) - allowed)
    if unknown or not needed <= set(spec):
        raise ValueError(f"a strain–life curve: {sorted(needed)} and poisson, shear, cyclic if "
                         "any" + (f"; unknown {unknown}" if unknown else ""))  # fmt: skip
    return StrainLife(**spec)


def strain_criterion_from_config(spec):
    """A criterion of strain from a mapping: its ``criterion`` (one of
    :data:`STRAIN_CRITERIA`), its ``curve`` (a mapping for :func:`curve_from_config`), and
    its parameters: ``yield_stress`` and ``k`` (Fatemi and Socie), ``s`` (Brown and
    Miller), ``planes``, ``counting`` and the design life ``cycles``."""
    if not isinstance(spec, dict):
        raise ValueError("fatigue: a mapping of a criterion and its curve")
    spec = dict(spec)
    name = spec.pop("criterion", None)
    classes = {"smith_watson_topper": SmithWatsonTopper, "fatemi_socie": FatemiSocie,
               "brown_miller": BrownMiller}  # fmt: skip
    if name not in classes:
        raise ValueError(f"fatigue: a criterion of strain is one of {list(STRAIN_CRITERIA)}, "
                         f"got {name!r}")  # fmt: skip
    extra = {"fatemi_socie": {"yield_stress", "k"}, "brown_miller": {"s"}}.get(name, set())
    allowed = {"curve", "planes", "counting", "cycles"} | extra
    unknown = sorted(set(spec) - allowed)
    if unknown or "curve" not in spec:
        raise ValueError(f"fatigue: the criterion {name!r} takes its curve and "
                         f"{sorted(allowed - {'curve'})}" + (f"; unknown {unknown}" if unknown
                                                            else ""))  # fmt: skip
    curve = curve_from_config(spec.pop("curve"))
    values = {key: str(value) if key == "counting" else
              (as_integer if key == "planes" else as_number)(value, f"fatigue.{key}")
              for key, value in spec.items()}  # fmt: skip
    if name == "fatemi_socie" and "yield_stress" not in values:
        raise ValueError("fatigue: Fatemi and Socie's criterion takes the yield_stress")
    return classes[name](curve, **values)


__all__ = [
    "COUNTINGS",
    "STRAIN_CRITERIA",
    "BrownMiller",
    "FatemiSocie",
    "SmithWatsonTopper",
    "StrainLife",
    "curve_from_config",
    "cyclic_plasticity",
    "fit_strain_life",
    "rainflow",
    "strain_criterion_from_config",
]
