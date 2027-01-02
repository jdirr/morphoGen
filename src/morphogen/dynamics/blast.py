"""The pressure pulse of an explosion on a structure, from the charge and its distance.

* :class:`BlastWave`: a charge of TNT in the air (``burst`` ``"air"``, a sphere away from
  the ground) or on the ground (``"ground"``, a hemisphere: 1.8 times its mass in the air),
  at a scaled distance ``Z = R / W^(1/3)`` from 0.0553 to 40 m/kg^(1/3): the incident and
  the reflected overpressures and impulses and the time of arrival (the polynomials fitted
  by Shin, Whittaker, Aref & Cormie 2014 to their simulations of spherical charges), the
  duration of the positive phase (the fits of Swisdak 1994 to the measurements compiled by
  Kingery), the :class:`Pulse` on a wall and the impulse at each point of a panel, by the
  slant distance and the angle (Randers-Pehrson & Bannister 1997, the rule of the explicit
  solvers).
* :func:`underwater_pulse`: the exponential pulse of a charge under water (Swisdak 1978, as
  given by Fleck & Deshpande 2004).
* :func:`reflected_ratio`: the reflected overpressure of a plane shock over the incident one
  (Rankine and Hugoniot: from 2, the weak waves, to 8 for an ideal gas).
* :func:`taylor_transmission`: what a free plate takes of the impulse of a pulse that it
  runs away from (G. I. Taylor 1941).

Every value is in SI units: kg of TNT, m, Pa, s, Pa s. The fits are of ideal spheres and
hemispheres detonated at their centre: the pressures measured near a charge of another
shape depart from them by tens of per cent."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: The pressure of the atmosphere (Pa)
ATMOSPHERE = 101325.0
#: The density (kg/m³) of the air and the speed of its sound (m/s)
AIR = (1.225, 340.0)
#: The density (kg/m³) of water and the speed of its sound (m/s)
WATER = (1000.0, 1400.0)
#: The mass in the air that gives the blast of a unit mass detonated on the ground (the
#: ground reflects it, less what it takes to make a crater)
GROUND_FACTOR = 1.8
#: The scaled distances (m/kg^(1/3)) that the fits cover
SCALED_RANGE = (0.0553, 40.0)
#: The kinds of bursts
BURSTS = ("air", "ground")
#: The shapes of a pulse
PULSES = ("friedlander", "exponential", "triangle")

# Shin et al. 2014, Table 4-2: for Z < 0.5 and Z >= 0.5 m/kg^(1/3), (K0, K1) and the
# coefficients C of log10 of the value, a polynomial of U = K0 + K1 log10 Z; the pressures
# in kPa, the impulses in kPa ms/kg^(1/3), the time of arrival in µs/kg^(1/3) (the table says
# ms; its worked examples, and the speed of the shock, say µs)
_FITS = {
    "incident_pressure": (
        ((-1.888, -2.603),
         (4.225, 0.4076, -0.1996, 0.2126, 0.826, -0.1719, -1.779, -0.587, 1.192, 1.346, 0.2694,
          -1.024, -0.503, 0.3686, 0.1284, -0.05418)),
        ((0.165, 1.339),
         (3.266397, -1.505, -0.7112, -0.02506, 1.842, -1.865, 0.742, -0.114, 0.002556)),
    ),
    "incident_impulse": (
        ((1.206, 1.62),
         (2.30772, -1.136, 1.322, 0.7022, -0.2583, -0.5376, -1.223, 0.2194, 1.198, -0.8426,
          0.6599)),
        ((-0.5596, 1.175),
         (1.76, -0.6897, -0.3701, -0.1443, 1.512, -0.7939, -1.814, 1.639, -0.2572, 0.4388,
          0.1685, -1.029, 0.5988, -0.08299)),
    ),
    "reflected_pressure": (
        ((1.613, 1.98),
         (5.74903, -1.472, 0.1963, 1.416, -1.999, -2.735, 3.556, 1.131, -0.8315, 0.5336,
          -1.676, -0.2248, 1.074, -0.2745)),
        ((-0.4784, 0.9222),
         (2.251, -2.444, 1.752, -1.329, -1.514, 4.729, -3.051, -2.02, 3.52, -2.843, 3.272,
          -1.233, -0.6161, 1.211, -3.61, 2.491)),
    ),
    "reflected_impulse": (
        ((0.2159, 0.7506), (3.0934, -1.892, 2.003, 2.239, 0.6488)),
        ((0.8609, 1.265), (3.839, -2.128, 1.794, -1.256, 0.4165, -0.05467, 0.0009718)),
    ),
    "arrival": (
        ((0.8806, 0.4936), (0.36193, 1.932, 0.3132, 0.6178)),
        ((0.267, 0.7019), (2.061, 2.148, 1.98, -2.805, 1.121, -0.09299)),
    ),
}  # fmt: skip
# Swisdak 1994: the duration of the positive phase (ms/kg^(1/3)) of a hemisphere on the
# ground, the exponential of a polynomial of ln Z, by range of Z (m/kg^(1/3))
_DURATION = (
    (0.2, 1.02, (0.5426, 3.2299, -1.5931, -5.9667, -4.0815, -0.9149)),
    (1.02, 2.8, (0.5440, 2.7082, -9.7354, 14.3425, -9.7791, 2.8535)),
    (2.8, 40.0, (-2.4608, 7.1639, -5.6215, 2.2711, -0.44994, 0.03486)),
)


def _fit(name: str, z) -> np.ndarray:
    """A parameter of the blast of 1 kg at the scaled distances ``z`` (kPa, ms; the time of
    arrival in µs)."""
    z = np.asarray(z, dtype=float)
    out = np.empty(z.shape)
    for near, ((k0, k1), c) in zip((True, False), _FITS[name], strict=True):
        part = (z < 0.5) == near
        out[part] = 10.0 ** np.polynomial.polynomial.polyval(k0 + k1 * np.log10(z[part]), c)
    return out


def _positive(name: str, value) -> float:
    out = float(value)
    if not (math.isfinite(out) and out > 0.0):
        raise ValueError(f"{name}: > 0, got {value!r}")
    return out


def reflected_ratio(overpressure, atmosphere: float = ATMOSPHERE):
    """The overpressure of a plane shock reflected by a rigid wall over its incident
    overpressure (Pa): ``2 (7 p0 + 4 p) / (7 p0 + p)``, the air an ideal gas of adiabatic
    index 1.4. It goes from 2, a weak wave, to 8; the dissociation of the air near a charge
    carries it beyond (13 at 12 MPa in the fits of :class:`BlastWave`)."""
    p = np.asarray(overpressure, dtype=float)
    return 2.0 * (7.0 * atmosphere + 4.0 * p) / (7.0 * atmosphere + p)


@dataclass(frozen=True)
class Pulse:
    """The overpressure of a pulse over time, from its arrival: ``peak`` (Pa) and ``impulse``
    (Pa s), and its ``shape``:

    * ``friedlander``: ``P (1 - t/t0) exp(-b t/t0)`` over the ``duration`` t0 (s), b the
      decay that gives the impulse;
    * ``exponential``: ``P exp(-t/θ)``, θ = impulse / peak;
    * ``triangle``: ``P (1 - t/t0)``, t0 = 2 impulse / peak."""

    peak: float
    impulse: float
    shape: str = "exponential"
    duration: float | None = None

    def __post_init__(self) -> None:
        if self.shape not in PULSES:
            raise ValueError(f"pulse: one of {', '.join(PULSES)}, got {self.shape!r}")
        object.__setattr__(self, "peak", _positive("pulse: peak", self.peak))
        object.__setattr__(self, "impulse", _positive("pulse: impulse", self.impulse))
        if self.shape == "friedlander":
            if self.duration is None:
                raise ValueError("pulse: a duration for the shape friedlander")
            t0 = _positive("pulse: duration", self.duration)
            if self.impulse > 0.5 * self.peak * t0 * (1.0 + 1e-12):
                raise ValueError("pulse: an impulse of a friedlander pulse up to peak x "
                                 f"duration / 2 = {0.5 * self.peak * t0:g}")  # fmt: skip
            object.__setattr__(self, "duration", t0)
        elif self.shape == "triangle":
            object.__setattr__(self, "duration", 2.0 * self.impulse / self.peak)
        elif self.duration is not None:
            raise ValueError("pulse: an exponential pulse has no duration (its impulse over "
                             "its peak is its time of decay)")  # fmt: skip

    @property
    def decay(self) -> float:
        """The time constant θ of an exponential pulse; the dimensionless decay b of a
        friedlander pulse (0: a triangle)."""
        if self.shape == "exponential":
            return self.impulse / self.peak
        if self.shape == "triangle":
            return 0.0
        target = self.impulse / (self.peak * self.duration)

        def share(b: float) -> float:
            if b < 1e-4:
                return 0.5 - b / 6.0 + b * b / 24.0
            return 1.0 / b + math.expm1(-b) / (b * b)

        lo, hi = 0.0, 1.0
        while share(hi) > target:
            lo, hi = hi, 2.0 * hi
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if share(mid) > target else (lo, mid)
        return 0.5 * (lo + hi)

    def pressure(self, times) -> np.ndarray:
        """The overpressure at ``times`` from the arrival of the pulse (0 before it and after
        its positive phase)."""
        t = np.asarray(times, dtype=float)
        after = np.maximum(t, 0.0)
        if self.shape == "exponential":
            out = self.peak * np.exp(-after / self.decay)
        else:
            x = after / self.duration
            out = self.peak * np.maximum(1.0 - x, 0.0) * np.exp(-self.decay * x)
        return np.where(t < 0.0, 0.0, out)

    def table(self, points: int = 60) -> np.ndarray:
        """Rows (time, overpressure) that draw the pulse by segments of its impulse (the
        pressures scaled by what the segments add to it, a fraction of a per cent)."""
        end = self.duration if self.duration else 12.0 * self.decay
        steep = 1.0 + (self.decay if self.shape == "friedlander" else 0.0)
        if self.shape == "exponential":
            steep = 12.0
        x = np.linspace(0.0, 1.0, int(points))
        t = end * np.expm1(x * math.log1p(steep)) / steep  # closer together at the peak
        p = self.pressure(t)
        p[-1] = 0.0
        drawn = float(np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(t)))
        return np.column_stack([t, p * (self.impulse / drawn)])


@dataclass(frozen=True)
class BlastWave:
    """The blast of a charge of ``mass`` (kg of TNT) at the ``distance`` (m) of its centre:
    ``burst`` ``"air"`` (a sphere, away from the ground) or ``"ground"`` (a hemisphere on
    it). ``equivalence``: the mass of TNT that gives the blast of 1 kg of the explosive (1
    for TNT itself).

    >>> wave = BlastWave(mass=25.0, distance=0.25 * 25 ** (1 / 3))
    >>> round(wave.incident_pressure / 1e6, 1), round(wave.reflected_impulse / 1e3, 1)
    (11.9, 12.3)
    """

    mass: float
    distance: float
    burst: str = "air"
    equivalence: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mass", _positive("mass", self.mass))
        object.__setattr__(self, "distance", _positive("distance", self.distance))
        object.__setattr__(self, "equivalence", _positive("equivalence", self.equivalence))
        if self.burst not in BURSTS:
            raise ValueError(f"burst: one of {', '.join(BURSTS)}, got {self.burst!r}")
        self._check(self.scaled_distance)

    @staticmethod
    def _check(z) -> None:
        lo, hi = SCALED_RANGE
        if np.any(np.asarray(z) < lo) or np.any(np.asarray(z) > hi):
            raise ValueError(f"a scaled distance of {float(np.min(z)):.3g} m/kg^(1/3) in the air "
                             f"or more, up to {float(np.max(z)):.3g}: the fits go from {lo} to "
                             f"{hi:g}")  # fmt: skip

    @property
    def air_mass(self) -> float:
        """The mass of TNT detonated in the air that gives this blast (kg)."""
        return self.mass * self.equivalence * (GROUND_FACTOR if self.burst == "ground" else 1.0)

    @property
    def scaled_distance(self) -> float:
        """The distance over the cube root of :attr:`air_mass` (m/kg^(1/3))."""
        return self.distance / self.air_mass ** (1.0 / 3.0)

    def _value(self, name: str, distance=None):
        """A parameter of the blast at ``distance`` (by default its own), SI."""
        w = self.air_mass ** (1.0 / 3.0)
        z = (self.distance if distance is None else np.asarray(distance, dtype=float)) / w
        self._check(z)
        value = _fit(name, z)
        if name == "arrival":
            value = value * w * 1e-6
        elif name.endswith("impulse"):
            value = value * w  # kPa ms = Pa s
        else:
            value = value * 1e3
        return float(value) if np.ndim(value) == 0 else value

    @property
    def incident_pressure(self) -> float:
        """The peak overpressure of the wave that passes (Pa)."""
        return self._value("incident_pressure")

    @property
    def reflected_pressure(self) -> float:
        """The peak overpressure on a rigid wall that the wave meets head-on (Pa)."""
        return self._value("reflected_pressure")

    @property
    def incident_impulse(self) -> float:
        """The impulse per unit area of the positive phase of the wave that passes (Pa s)."""
        return self._value("incident_impulse")

    @property
    def reflected_impulse(self) -> float:
        """The impulse per unit area on a rigid wall that the wave meets head-on (Pa s)."""
        return self._value("reflected_impulse")

    @property
    def arrival(self) -> float:
        """The time of arrival of the wave after the detonation (s)."""
        return self._value("arrival")

    @property
    def duration(self) -> float | None:
        """The duration of the positive phase (s), by the fits of Swisdak to the blasts of
        hemispheres on the ground (this blast's equivalent one); None outside their range,
        0.2 to 40 m/kg^(1/3)."""
        w = (self.air_mass / GROUND_FACTOR) ** (1.0 / 3.0)
        z = self.distance / w
        for lo, hi, c in _DURATION:
            if lo <= z <= hi:
                return float(1e-3 * w * math.exp(np.polynomial.polynomial.polyval(math.log(z), c)))
        return None

    def pulse(self, reflected: bool = True, shape: str | None = None) -> Pulse:
        """The pulse of the wave head-on on a rigid wall (``reflected``), or of the wave that
        passes: of the ``shape`` ``friedlander`` over its :attr:`duration` by default, or
        ``exponential`` where that is not known or is too short for the impulse."""
        peak = self.reflected_pressure if reflected else self.incident_pressure
        impulse = self.reflected_impulse if reflected else self.incident_impulse
        t0 = self.duration
        if shape is None:
            shape = "exponential"
            if t0 is not None and impulse <= 0.5 * peak * t0:
                shape = "friedlander"
        return Pulse(peak, impulse, shape, t0 if shape == "friedlander" else None)

    def impulse_at(self, offsets) -> np.ndarray:
        """The impulse per unit area (Pa s) on a plane wall at the points ``offsets`` (m)
        away from the foot of the perpendicular from the charge (:attr:`distance` long):
        ``i_r cos²α + i_s (1 + cos²α - 2 cos α)``, α the angle of the ray to the normal, the
        reflected and incident impulses at the slant distance (Randers-Pehrson & Bannister
        1997)."""
        return self._oblique("reflected_impulse", "incident_impulse", offsets)

    def pressure_at(self, offsets) -> np.ndarray:
        """The peak overpressure (Pa) on a plane wall at the points ``offsets``, as
        :meth:`impulse_at`."""
        return self._oblique("reflected_pressure", "incident_pressure", offsets)

    def _oblique(self, reflected: str, incident: str, offsets) -> np.ndarray:
        r = np.asarray(offsets, dtype=float)
        slant = np.hypot(self.distance, r)
        cos = self.distance / slant
        return (self._value(reflected, slant) * cos**2
                + self._value(incident, slant) * (1.0 + cos**2 - 2.0 * cos))  # fmt: skip

    def summary(self) -> dict[str, float]:
        """The parameters of the blast (SI)."""
        out = {
            "scaled distance": self.scaled_distance,
            "incident pressure": self.incident_pressure,
            "reflected pressure": self.reflected_pressure,
            "incident impulse": self.incident_impulse,
            "reflected impulse": self.reflected_impulse,
            "time of arrival": self.arrival,
        }
        if self.duration is not None:
            out["positive duration"] = self.duration
        return out


#: The peak pressures (Pa) that the law of :func:`underwater_pulse` covers
UNDERWATER_RANGE = (3e6, 140e6)


def underwater_pulse(mass: float, distance: float) -> Pulse:
    """The pulse at the ``distance`` (m) of a charge of ``mass`` (kg of TNT) under water: a
    pressure ``52.4 MPa (m^(1/3)/r)^1.13`` that decays exponentially in ``0.084 ms m^(1/3)
    (m^(1/3)/r)^(-0.23)`` (Swisdak 1978, in Fleck & Deshpande 2004), for peaks of 3 to 140
    MPa. Its ``impulse`` is that of the wave in the water; a rigid wall takes twice as much."""
    m, r = _positive("mass", mass), _positive("distance", distance)
    scaled = m ** (1.0 / 3.0) / r
    peak = 52.4e6 * scaled**1.13
    lo, hi = UNDERWATER_RANGE
    if not lo <= peak <= hi:
        raise ValueError(f"a peak of {peak / 1e6:.3g} MPa: the law covers {lo / 1e6:g} to "
                         f"{hi / 1e6:g} MPa")  # fmt: skip
    decay = 0.084e-3 * m ** (1.0 / 3.0) * scaled**-0.23
    return Pulse(peak, peak * decay)


def taylor_transmission(decay: float, areal_mass: float, medium=AIR) -> dict[str, float]:
    """What a free plate of ``areal_mass`` (kg/m²) takes of an exponential pulse of time
    constant ``decay`` (s) in a ``medium`` of (density, speed of sound), :data:`AIR` or
    :data:`WATER` (Taylor 1941): ``psi = ρ c θ / m``, the ``time`` (s) after which the
    pressure on the plate is over (under water, it cavitates there) and the ``share`` of the
    impulse on a fixed wall (twice that of the incident wave) that the plate has taken,
    ``psi^(-psi / (psi - 1))``.

    The waves are acoustic: near a charge in the air the shock is stronger than that, and
    its relief by the motion of a plate heavier than the air is small (a share near 1)."""
    theta, m = _positive("decay", decay), _positive("areal_mass", areal_mass)
    rho, c = (_positive("medium", v) for v in medium)
    psi = rho * c * theta / m
    if abs(psi - 1.0) < 1e-6:
        return {"psi": psi, "time": theta, "share": math.exp(-1.0)}
    log = math.log(psi) / (psi - 1.0)
    return {"psi": psi, "time": theta * log, "share": math.exp(-psi * log)}


__all__ = [
    "AIR",
    "ATMOSPHERE",
    "BURSTS",
    "GROUND_FACTOR",
    "PULSES",
    "SCALED_RANGE",
    "UNDERWATER_RANGE",
    "WATER",
    "BlastWave",
    "Pulse",
    "reflected_ratio",
    "taylor_transmission",
    "underwater_pulse",
]
