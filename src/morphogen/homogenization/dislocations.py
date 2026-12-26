"""Slip by dislocations: the density of each slip system hardens the others, and the velocity
of its dislocations, thermally activated then dragged, gives its rate and its dependence on
the temperature.

A physical alternative to the power law and the saturating hardening of
:class:`~morphogen.homogenization.crystal.CrystalPlasticity` (its ``dislocations``), after
Bovet, Chiaruttini & Vattré (2026) and the models of dislocation densities that it gathers
(Orowan 1940; Teodosiu & Sidoroff 1976; Mecking & Kocks 1981; Kocks & Mecking 2003). On a
slip system ``s``:

* the rate of slip is that of Orowan, ``dgamma/dt = rho b v sign(tau)``;
* the density grows as dislocations are stored over their mean free path and falls as they
  annihilate, ``drho^s = (1/b) (sqrt(sum_r h_sr rho^r) / K - 2 y_c rho^s) |dgamma^s|``;
* the resistance is that of the forest, ``tau_c = tau_0 + alpha mu b sqrt(sum_r h_sr rho^r)``;
* the velocity follows the overstress ``x = |tau| - tau_c > 0``. Obstacles are passed by thermal
  activation, ``v_th = 2 nu_D l (b / l_L)² exp(-Q / k_B T) sinh(x / tau_T)`` with ``l = c_l /
  sqrt(rho)`` and ``tau_T = k_B T / (c_a l_L b²)``; between them phonons drag the
  dislocations, ``v_d = b x / B``, ``B = c_d k_B T / (v_s b²)``; the two times add up, ``1/v =
  1/v_th + 1/v_d``;
* the energy of activation may grow with the temperature, ``Q = Q_0 + c_q (T / T_0 -
  1)^p`` above ``T_0``, and the shear modulus fall, ``mu = mu_0 + mu' (T - T_0)``.

The interaction ``h`` is the matrix of the crystal. The lengths, energies and densities of the
law are in SI units (:class:`Dislocations`); ``stress_unit`` is the number of pascals in the
unit of stress of the model (1e6 for MPa), its time is in seconds. The temperature of a
point is ``temperature`` (kelvins) plus the change of temperature of the loading path; the
elasticity of the crystal is given, at the temperature of the computation.

**Integration** (backward Euler, in the active set iteration of the crystals). The densities
at the end of the step solve their implicit equations for given slips (Newton's method), and
the flow rule is written as a stress: the overstress that gives the rate of slip, ``x(dgamma /
(dt rho b))``, inverts ``1/v = 1/v_th + 1/v_d`` in the logarithm of ``x``, between bounds known in
closed form. The tangent is the consistent one, not symmetric.

The internal variable of a system beside its slip is ``rho / rho_0 - 1``, nil at the start. The
densities of the gradients of slip (geometrically necessary dislocations) are not counted.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np
from numba import njit

from morphogen.homogenization.tensors import gauss_solve

__all__ = ["BOLTZMANN", "Dislocations"]

#: Boltzmann's constant (J/K)
BOLTZMANN = 1.380649e-23
#: The columns of the parameters of a system that the law fills, from ``CP_LAW``
#: (:mod:`morphogen.homogenization.crystal`): its mark (1), the storage ``1 / (b K
#: sqrt(rho_0))``, the annihilation ``2 y_c / b``, ``rho_0 b``, the forest ``alpha b sqrt(rho_0)``
#: over the unit of stress, ``mu_0``, ``mu'``, the activated velocity ``2 nu_D c_l b² / (l_L²
#: sqrt(rho_0))``, ``Q_0 / k_B``, ``c_q / k_B``, ``p``, ``T_0``, ``tau_T / T``, the mobility of the
#: drag times ``T``, and the temperature
N_COLUMNS = 15
#: The constants of a point at its temperature: the resistance of the forest ``alpha mu b
#: sqrt(rho_0)``, the prefactor of the velocity, ``tau_T`` and the mobility ``b / B``
N_RATES = 4
_ROUNDS = 60


@dataclass(frozen=True)
class Dislocations:
    """The law of the dislocations (see the module), in SI units: the initial ``density``
    ``rho_0`` of each system (1/m²), the ``burgers`` vector ``b`` (m), the ``storage`` ``K`` (the
    mean free path over the spacing of the forest), the distance of ``annihilation`` ``y_c``
    (m), the ``forest`` coefficient ``alpha``, the ``shear_modulus`` ``mu_0`` (Pa) at the
    ``reference`` temperature ``T_0`` (K) and its ``shear_slope`` ``mu'`` (Pa/K), the attempt
    ``frequency`` ``nu_D`` (1/s), the ``energy`` of activation ``Q_0`` (J), its ``energy_slope``
    ``c_q`` (J) and ``energy_exponent`` ``p``, the ``obstacle_spacing`` ``l_L`` (m), the length of
    the ``segment`` ``c_l``, the coefficient of the ``activation_area`` ``c_a``, the ``drag``
    ``c_d`` and the ``sound_speed`` ``v_s`` (m/s); ``temperature``: that of the crystal without a
    change of temperature (K); ``stress_unit``: the pascals of a unit of stress of the
    model."""

    density: float
    burgers: float
    storage: float
    annihilation: float
    shear_modulus: float
    energy: float
    temperature: float
    frequency: float = 1e13
    obstacle_spacing: float = 5e-9
    forest: float = 0.3
    segment: float = 1.0
    activation_area: float = 1.0
    drag: float = 10.0
    sound_speed: float = 3500.0
    shear_slope: float = 0.0
    energy_slope: float = 0.0
    energy_exponent: float = 1.0
    reference: float = 298.0
    stress_unit: float = 1e6

    def __post_init__(self) -> None:
        for f in fields(self):
            value = float(getattr(self, f.name))
            free = f.name in ("shear_slope", "energy_slope")
            least = f.name in ("annihilation", "energy")
            if not math.isfinite(value) or not (free or value > 0.0 or (least and value == 0.0)):
                raise ValueError(f"dislocations.{f.name}: a positive number, got {value!r}")
            object.__setattr__(self, f.name, value)

    @classmethod
    def from_config(cls, spec) -> Dislocations:
        """The law of a mapping of its parameters."""
        if isinstance(spec, Dislocations):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("crystal_plasticity.dislocations: a mapping of its parameters")
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(spec) - set(known))
        if unknown:
            raise ValueError(
                f"crystal_plasticity.dislocations: unknown keys {unknown}; {', '.join(known)}"
            )
        needed = (
            "density",
            "burgers",
            "storage",
            "annihilation",
            "shear_modulus",
            "energy",
            "temperature",
        )
        missing = [k for k in needed if k not in spec]
        if missing:
            raise ValueError(f"crystal_plasticity.dislocations: give {missing}")
        return cls(**{k: float(v) for k, v in spec.items()})

    def to_config(self) -> dict:
        """The parameters that are not the default ones."""
        default = {f.name: f.default for f in fields(self)}
        return {k: v for k, v in asdict(self).items() if v != default[k]}

    def columns(self) -> np.ndarray:
        """The parameters of the kernels (:data:`N_COLUMNS`)."""
        b, u, root = self.burgers, self.stress_unit, math.sqrt(self.density)
        return np.array(
            [
                1.0,
                1.0 / (b * self.storage * root),
                2.0 * self.annihilation / b,
                self.density * b,
                self.forest * b * root / u,
                self.shear_modulus,
                self.shear_slope,
                2.0 * self.frequency * self.segment * (b / self.obstacle_spacing) ** 2 / root,
                self.energy / BOLTZMANN,
                self.energy_slope / BOLTZMANN,
                self.energy_exponent,
                self.reference,
                BOLTZMANN / (self.activation_area * self.obstacle_spacing * b * b) / u,
                self.sound_speed * b**3 * u / (self.drag * BOLTZMANN),
                self.temperature,
            ]
        )

    # -- the law in closed form ----------------------------------------------------------------

    def rates(self, change: float = 0.0) -> np.ndarray:
        """At a ``change`` of temperature: the resistance of a forest of density ``rho_0``, the
        prefactor of the activated velocity at ``rho_0`` (m/s), ``tau_T`` (in the unit of stress of
        the model) and the mobility of the drag (m/s per unit of stress)."""
        out = np.empty(N_RATES)
        dislocation_rates(self.columns(), float(change), out)
        return out

    def velocity(self, overstress, density=None, change: float = 0.0) -> np.ndarray:
        """The velocity of the dislocations (m/s) under an overstress (in the unit of stress of
        the model), at a density (that of the start by default)."""
        x = np.asarray(overstress, dtype=float)
        ratio = 1.0 if density is None else np.asarray(density, dtype=float) / self.density
        _, a, width, mobility = self.rates(change)
        with np.errstate(divide="ignore", over="ignore"):
            activated = a / np.sqrt(ratio) * np.sinh(np.minimum(np.maximum(x, 0) / width, 700.0))
            out = 1.0 / (1.0 / activated + 1.0 / (mobility * np.maximum(x, 0.0)))
        return np.where(x > 0.0, out, 0.0)

    def overstress(self, rate, density=None, change: float = 0.0) -> np.ndarray:
        """The overstress (in the unit of stress of the model) of a rate of slip (1/s)."""
        rate, ratio = np.broadcast_arrays(
            np.asarray(rate, dtype=float),
            1.0 if density is None else np.asarray(density, dtype=float) / self.density,
        )
        _, a, width, mobility = self.rates(change)
        out = np.zeros(rate.shape)
        for k in np.ndindex(rate.shape):
            v = abs(rate[k]) / (self.density * self.burgers * ratio[k])
            if v > 0.0:
                out[k] = overstress_of(v, a / math.sqrt(ratio[k]), width, mobility)[0]
        return out

    def resistance(self, forest=None, change: float = 0.0) -> np.ndarray:
        """The resistance of a forest ``sum_r h_sr rho^r`` (1/m²; of ``rho_0`` by default)."""
        ratio = 1.0 if forest is None else np.asarray(forest, dtype=float) / self.density
        return self.rates(change)[0] * np.sqrt(ratio)

    def saturation(self, interaction: float = 1.0) -> float:
        """The density at which storage and annihilation balance when all the systems slip
        alike, ``interaction`` the sum of a row of their matrix."""
        if self.annihilation == 0.0:
            return math.inf
        return float(interaction) / (2.0 * self.annihilation * self.storage) ** 2


# -- kernels -----------------------------------------------------------------------------------


@njit(cache=True)
def dislocation_rates(col, dtemp, out):
    """The constants of a point (:data:`N_RATES`) at the change of temperature ``dtemp``, from
    the columns of a system."""
    temp = max(col[14] + dtemp, 1.0)
    out[0] = col[4] * max(col[5] + col[6] * (temp - col[11]), 0.0)
    energy = col[8]
    if col[9] != 0.0 and temp > col[11]:
        energy += col[9] * (temp / col[11] - 1.0) ** col[10]
    out[1] = col[7] * math.exp(-energy / temp)
    out[2] = col[12] * temp
    out[3] = col[13] / temp


@njit(cache=True)
def _slowness(x, a, width, mobility):
    """``1 / v_d``, ``1 / v_th`` and the hyperbolic cotangent of ``x / tau_T``."""
    r = x / width
    drag = 1.0 / (mobility * x)
    if r > 300.0:
        return drag, 0.0, 1.0
    s = math.sinh(r)
    return drag, 1.0 / (a * s), math.cosh(r) / s


@njit(cache=True)
def overstress_of(v, a, width, mobility):
    """The overstress ``x`` of a velocity ``v > 0`` and its derivatives with respect to ``v`` and
    to the prefactor ``a`` of the activated velocity: Newton's method on ``ln x``, between the
    larger of the two overstresses that either mechanism alone asks for and that of twice
    the velocity."""
    low = max(v / mobility, width * math.asinh(v / a))
    high = max(2.0 * v / mobility, width * math.asinh(2.0 * v / a))
    x = low
    for _ in range(_ROUNDS):
        drag, wait, coth = _slowness(x, a, width, mobility)
        total = drag + wait
        miss = -math.log(total * v)  # ln of the velocity at x over v
        if miss > 0.0:
            high = min(high, x)
        else:
            low = max(low, x)
        slope = (drag + wait * coth * x / width) / total  # d ln v / d ln x
        new = x * math.exp(-miss / slope)
        if not (low <= new <= high):
            new = 0.5 * (low + high)
        done = abs(new - x) <= 1e-14 * x
        x = new
        if done:
            break
    drag, wait, coth = _slowness(x, a, width, mobility)
    total = drag + wait
    rise = (drag / x + wait * coth / width) / (total * total)  # dv / dx
    return x, 1.0 / rise, -(wait / (total * total)) / (a * rise)


@njit(cache=True)
def slip_rate(x, a, width, mobility):
    """The velocity under an overstress ``x > 0``."""
    drag, wait, _ = _slowness(x, a, width, mobility)
    return 1.0 / (drag + wait)


@njit(cache=True)
def densities(col, h, ns, v0, dg, w, lu, rhs, idx, slope):
    """The densities ``w = rho / rho_0`` at the end of a step of slips ``dg``, from ``1 + v0`` at
    its start: Newton's method on the implicit equations of the systems that slip. With
    ``slope``, ``rhs`` receives the derivatives ``d w_s / d |dg_r|`` (0 where a system does not
    slip)."""
    store, lose = col[1], col[2]
    n = 0
    for s in range(ns):
        w[s] = 1.0 + v0[s]
        if dg[s] != 0.0:
            idx[n] = s
            n += 1
    if slope:
        for s in range(ns):
            for r in range(ns):
                rhs[s, r] = 0.0
    if n == 0:
        return
    for step in range(_ROUNDS + 1):
        largest = 0.0
        last = step == _ROUNDS
        for i in range(n):
            s = idx[i]
            g = abs(dg[s])
            forest = 0.0
            for r in range(ns):
                forest += h[s, r] * w[r]
            root = math.sqrt(max(forest, 1e-300))
            for j in range(n):
                lu[i, j] = -0.5 * store * g * h[s, idx[j]] / root
            lu[i, i] += 1.0 + lose * g
            rhs[i, 0] = 1.0 + v0[s] + store * g * root - (1.0 + lose * g) * w[s]
        if gauss_solve(lu, rhs, n, 1) != 0:
            break
        for i in range(n):
            s = idx[i]
            new = max(w[s] + rhs[i, 0], 1e-3 * w[s])
            largest = max(largest, abs(new - w[s]) / new)
            w[s] = new
        if largest <= 1e-13 or last:
            break
    if not slope:
        return
    for i in range(n):
        s = idx[i]
        g = abs(dg[s])
        forest = 0.0
        for r in range(ns):
            forest += h[s, r] * w[r]
        root = math.sqrt(max(forest, 1e-300))
        for j in range(n):
            lu[i, j] = -0.5 * store * g * h[s, idx[j]] / root
            rhs[i, j] = 0.0
        lu[i, i] += 1.0 + lose * g
        rhs[i, i] = store * root - lose * w[s]
    gauss_solve(lu, rhs, n, n)
    # from the systems that slip to all of them (backwards: the rows and columns move up)
    for i in range(n - 1, -1, -1):
        s = idx[i]
        for j in range(n - 1, -1, -1):
            value = rhs[i, j]
            rhs[i, j] = 0.0
            rhs[s, idx[j]] = value


@njit(cache=True)
def dislocation_state(col, rates, h, ns, dt, v0, dg, act, slope, w, resist, viscous, own, lu, dw,
                      idx, coupling):  # fmt: skip
    """At the slips ``dg``: the densities ``w``, the resistance of the forest of every system, the
    overstress that the rate of each active one asks for; with ``slope``, the derivative of this
    overstress with its own slip at a given density (``own``) and in ``coupling`` the
    derivatives of the sum of the two with the slips through the densities."""
    densities(col, h, ns, v0, dg, w, lu, dw, idx, slope)
    unit = col[3] * dt  # rho_0 b dt
    for s in range(ns):
        forest = 0.0
        for r in range(ns):
            forest += h[s, r] * w[r]
        root = math.sqrt(max(forest, 1e-300))
        resist[s] = rates[0] * root
        viscous[s] = 0.0
        if act[s] < 0.5:
            continue
        a = rates[1] / math.sqrt(w[s])
        v = abs(dg[s]) / (unit * w[s])
        x, by_v, by_a = overstress_of(v, a, rates[2], rates[3])
        viscous[s] = x
        if slope:
            own[s] = by_v / (unit * w[s])
            by_w = (-by_v * v - 0.5 * by_a * a) / w[s]
            for r in range(ns):
                if act[r] < 0.5:
                    continue
                acc = 0.0
                for q in range(ns):
                    acc += h[s, q] * dw[q, r]
                coupling[s, r] = 0.5 * rates[0] / root * acc + by_w * dw[s, r]
