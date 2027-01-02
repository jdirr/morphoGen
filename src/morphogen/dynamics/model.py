"""The model of an explicit dynamic simulation of a morphology: the unit system of its
inputs (:class:`UnitSystem`), the materials of its phases (:class:`ExplicitMaterial`),
its loading (:class:`ExplicitLoading`), its mesh (:func:`explicit_mesh`) and the stable
time step of that mesh (:func:`critical_time_step`), from which the cost of a run is
known before it starts.

OpenRadioss has no unit system of its own: the values are given in a consistent system,
which the Starter input names (``/BEGIN``) so that the solver knows it, e.g. Mg, mm and
s: stresses in MPa, densities in Mg/mm³ (7.85e-9 for a steel), velocities in mm/s,
forces in N and energies in mJ. :meth:`UnitSystem.from_si` converts values given in SI
units (a density of 7850 kg/m³, a speed of 10 m/s) into the system."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: The units of mass that the Starter of Radioss names (``/BEGIN``), with their values in kg
MASS_UNITS = {"Mg": 1e3, "kg": 1.0, "g": 1e-3, "mg": 1e-6, "ug": 1e-9}
#: The units of length that the Starter of Radioss names, with their values in m
LENGTH_UNITS = {"m": 1.0, "dm": 1e-1, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9}
#: The units of time that the Starter of Radioss names, with their values in s
TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
#: The names of the derived units of the usual systems, by their value in SI units
_NAMES = {
    "stress": {1.0: "Pa", 1e3: "kPa", 1e6: "MPa", 1e9: "GPa", 1e12: "TPa"},
    "force": {1e-6: "µN", 1e-3: "mN", 1.0: "N", 1e3: "kN", 1e6: "MN"},
    "energy": {1e-9: "nJ", 1e-6: "µJ", 1e-3: "mJ", 1.0: "J", 1e3: "kJ"},
    "velocity": {1e-6: "µm/s", 1e-3: "mm/s", 1.0: "m/s", 1e3: "km/s"},
}
#: The kinds of loading of :class:`ExplicitLoading`
LOADINGS = ("compression", "tension", "shear", "impact", "drop", "blast")
#: What a blast leaves held: the lateral faces of the box (a panel clamped at its edges), or
#: its lower face (a specimen on a rigid support)
SUPPORTS = ("edges", "base")
AXES = "xyz"


@dataclass(frozen=True)
class UnitSystem:
    """A consistent system of units of mass, length and time, named as Radioss names
    them (:data:`MASS_UNITS`, :data:`LENGTH_UNITS`, :data:`TIME_UNITS`): every value of
    the inputs is given in it, stresses in mass / (length time²), densities in mass /
    length³, velocities in length / time."""

    mass: str = "Mg"
    length: str = "mm"
    time: str = "s"

    def __post_init__(self) -> None:
        for name, value, known in (
            ("mass", self.mass, MASS_UNITS),
            ("length", self.length, LENGTH_UNITS),
            ("time", self.time, TIME_UNITS),
        ):
            if value not in known:
                raise ValueError(f"units: the {name} in {', '.join(known)}, got {value!r}")

    @classmethod
    def parse(cls, value) -> UnitSystem:
        """A system from three names (``"Mg mm s"``, ``("kg", "mm", "ms")``) or itself."""
        if isinstance(value, UnitSystem):
            return value
        if value in (None, ""):
            return cls()
        names = value.replace(",", " ").split() if isinstance(value, str) else list(value)
        if len(names) != 3:
            raise ValueError(f"units: the units of mass, length and time, got {value!r}")
        return cls(*[str(n) for n in names])

    @property
    def names(self) -> tuple[str, str, str]:
        return (self.mass, self.length, self.time)

    def si(self, quantity: str) -> float:
        """The value in SI units of the unit of ``quantity`` in this system: ``mass``,
        ``length``, ``time``, ``density``, ``stress``, ``velocity``, ``force``,
        ``energy`` or ``strain_rate``."""
        m, l, t = MASS_UNITS[self.mass], LENGTH_UNITS[self.length], TIME_UNITS[self.time]
        values = {
            "mass": m,
            "length": l,
            "time": t,
            "density": m / l**3,
            "stress": m / (l * t * t),
            "velocity": l / t,
            "force": m * l / (t * t),
            "energy": m * l * l / (t * t),
            "strain_rate": 1.0 / t,
        }
        if quantity not in values:
            raise ValueError(f"quantity: one of {', '.join(values)}")
        return values[quantity]

    def from_si(self, value, quantity: str):
        """``value`` given in SI units, in this system (a number or an array)."""
        factor = self.si(quantity)
        return np.asarray(value, dtype=float) / factor if np.ndim(value) else float(value) / factor

    def to_si(self, value, quantity: str):
        """``value`` given in this system, in SI units (a number or an array)."""
        factor = self.si(quantity)
        return np.asarray(value, dtype=float) * factor if np.ndim(value) else float(value) * factor

    def unit(self, quantity: str) -> str:
        """The name of the unit of ``quantity`` (e.g. ``"MPa"``; ``"Mg/mm³"``)."""
        if quantity in ("mass", "length", "time"):
            return getattr(self, quantity)
        if quantity == "density":
            return f"{self.mass}/{self.length}³"
        if quantity == "strain_rate":
            return f"1/{self.time}"
        value = self.si(quantity)
        for known, name in _NAMES.get(quantity, {}).items():
            if math.isclose(value, known, rel_tol=1e-9):
                return name
        return {
            "stress": f"{self.mass}/({self.length} {self.time}²)",
            "velocity": f"{self.length}/{self.time}",
            "force": f"{self.mass} {self.length}/{self.time}²",
            "energy": f"{self.mass} {self.length}²/{self.time}²",
        }[quantity]

    def describe(self) -> str:
        """The system and its derived units, in words."""
        return (
            f"{self.mass}, {self.length}, {self.time}: stresses in {self.unit('stress')}, "
            f"densities in {self.unit('density')}, velocities in {self.unit('velocity')}, "
            f"forces in {self.unit('force')}, energies in {self.unit('energy')}"
        )


# -- materials -----------------------------------------------------------------------------


@dataclass(frozen=True)
class JohnsonCook:
    """The yield stress of Johnson and Cook, ``(a + b p^n) (1 + c ln(ṗ / ṗ0)) (1 - T*^m)``
    (p the plastic strain), Radioss's LAW2: ``a`` the yield stress, ``b`` and ``n`` the
    hardening, ``c`` the sensitivity to the strain rate above the reference rate ``rate``
    (ṗ0, in 1 / time), ``max_stress`` a cap of the yield stress (none by default); the
    softening by the temperature, of the exponent ``m``, the homologous temperature ``T* =
    (T - T_r) / (T_melt - T_r)`` between the ``room`` temperature and the ``melting`` point
    (K), the temperature rising with the heat capacity per unit volume ``heat_capacity``
    (ρ c_p, in stress / K); none without ``m``."""

    a: float
    b: float = 0.0
    n: float = 1.0
    c: float = 0.0
    rate: float = 1.0
    max_stress: float | None = None
    m: float | None = None
    melting: float | None = None
    room: float = 293.15
    heat_capacity: float | None = None

    def __post_init__(self) -> None:
        values = {"a": self.a, "b": self.b, "n": self.n, "c": self.c, "rate": self.rate}
        for name, value in values.items():
            if not (math.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f"johnson_cook: {name} >= 0, got {value!r}")
            object.__setattr__(self, name, float(value))
        if self.a <= 0.0:
            raise ValueError("johnson_cook: a, the yield stress, > 0")
        if self.n <= 0.0:
            raise ValueError("johnson_cook: n > 0")
        if self.c > 0.0 and self.rate <= 0.0:
            raise ValueError("johnson_cook: a reference strain rate > 0 with c > 0")
        if self.max_stress is not None:
            if not float(self.max_stress) > self.a:
                raise ValueError("johnson_cook: max_stress above a")
            object.__setattr__(self, "max_stress", float(self.max_stress))
        if (self.m is None) != (self.melting is None):
            raise ValueError("johnson_cook: the softening by the temperature needs m and the "
                             "melting point (or neither)")  # fmt: skip
        object.__setattr__(self, "room", float(self.room))
        if self.m is not None:
            m, melting = float(self.m), float(self.melting)
            if not (math.isfinite(m) and m > 0.0):
                raise ValueError("johnson_cook: m > 0")
            if not melting > self.room > 0.0:
                raise ValueError("johnson_cook: a melting point above the room temperature, "
                                 "both in kelvins")  # fmt: skip
            object.__setattr__(self, "m", m)
            object.__setattr__(self, "melting", melting)
        if self.heat_capacity is not None:
            if self.m is None:
                raise ValueError("johnson_cook: the heat capacity heats a law that softens "
                                 "with the temperature (m)")  # fmt: skip
            rho_c = float(self.heat_capacity)
            if not (math.isfinite(rho_c) and rho_c > 0.0):
                raise ValueError("johnson_cook: a heat capacity per unit volume > 0")
            object.__setattr__(self, "heat_capacity", rho_c)

    def yield_stress(self, strain, rate: float = 0.0, temperature: float | None = None):
        """The yield stress at the plastic strains ``strain``, the strain rate and the
        ``temperature`` (K; None: the room temperature)."""
        p = np.asarray(strain, dtype=float)
        out = self.a + self.b * p**self.n
        if self.c > 0.0 and rate > self.rate:
            out = out * (1.0 + self.c * math.log(rate / self.rate))
        if self.m is not None and temperature is not None:
            star = min(max((temperature - self.room) / (self.melting - self.room), 0.0), 1.0)
            out = out * (1.0 - star**self.m)
        if self.max_stress is not None:
            out = np.minimum(out, self.max_stress)
        return out

    def to_config(self) -> dict:
        out: dict = {"a": self.a, "b": self.b, "n": self.n, "c": self.c, "rate": self.rate}
        for name in ("max_stress", "m", "melting", "heat_capacity"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        if self.room != 293.15:
            out["room"] = self.room
        return out

    @classmethod
    def from_config(cls, spec) -> JohnsonCook:
        """``{a, b, n, c, rate, max_stress, m, melting, room, heat_capacity}`` (aliases A, B,
        C, ``reference_rate``, ``T_melt``, ``T_r``, ``rho_cp``)."""
        if isinstance(spec, JohnsonCook):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("johnson_cook: a mapping {a, b, n, c, rate}")
        aliases = {"A": "a", "B": "b", "C": "c", "N": "n", "reference_rate": "rate",
                   "T_melt": "melting", "T_r": "room", "rho_cp": "heat_capacity"}  # fmt: skip
        spec = {aliases.get(k, k): v for k, v in spec.items()}
        known = {"a", "b", "n", "c", "rate", "max_stress", "m", "melting", "room",
                 "heat_capacity"}  # fmt: skip
        unknown = sorted(set(spec) - known)
        if unknown:
            raise ValueError(f"johnson_cook: unknown keys {unknown}")
        if "a" not in spec:
            raise ValueError("johnson_cook: a, the yield stress")
        return cls(**spec)

    @classmethod
    def from_flow_stress(cls, flow) -> JohnsonCook:
        """The law of a :class:`~morphogen.homogenization.flow_stress.FlowStress` of Johnson
        and Cook. Radioss heats a point by all its internal energy: the heat capacity is
        divided by the share of the plastic work that heats (Taylor and Quinney's), which
        gives the same heating; a point starts at the room temperature, and the failure of
        Johnson and Cook is not written (``failure_strain`` is)."""
        if flow.law != "johnson_cook":
            raise ValueError(f"flow_stress: the law {flow.law} is not written for OpenRadioss "
                             "(johnson_cook is, as LAW2)")  # fmt: skip
        if flow.failure is not None:
            raise ValueError("flow_stress: the failure of Johnson and Cook is not written for "
                             "OpenRadioss (failure_strain is)")  # fmt: skip
        if flow.temperature is not None and flow.temperature != flow.room:
            raise ValueError("flow_stress: OpenRadioss starts at the room temperature (room), "
                             f"not at {flow.temperature} K")  # fmt: skip
        heats = flow.m is not None and flow.heating > 0.0
        return cls(flow.A, flow.B, flow.n, flow.C, flow.reference_rate, m=flow.m,
                   melting=flow.melting, room=flow.room,
                   heat_capacity=1.0 / flow.heating if heats else None)  # fmt: skip


#: The strain rates (in 1 / time) of the yield curves of a viscoplastic material (Norton's
#: overstress tabulated at each, LAW36 interpolating between them)
NORTON_RATES = (0.0, *(10.0**k for k in range(-4, 7)))
#: Those of a flow stress that depends on the rate (three per decade: the powers 1/5 to 1/10 of
#: Cowper and Symonds are followed within 1 %)
FLOW_RATES = (0.0, *(float(f"{10.0 ** (k / 3.0):.6g}") for k in range(-12, 19)))
#: The plastic strains of the tabulated yield curves (denser near 0, where the
#: saturating terms bend)
CURVE_STRAINS = tuple(round(2.0 * (k / 40.0) ** 2, 10) for k in range(41))


def _tabulated(spec):
    """A flow stress that the yield curves of LAW36 can hold: no heating, no damage."""
    from morphogen.homogenization.flow_stress import FlowStress

    flow = FlowStress.from_config(spec)
    if flow.law == "johnson_cook":
        raise ValueError("flow_stress: the law of Johnson and Cook is written as johnson_cook")
    if flow.failure is not None:
        raise ValueError("flow_stress: the failure of Johnson and Cook is not written for "
                         "OpenRadioss (failure_strain is)")  # fmt: skip
    if flow.law == "zerilli_armstrong" and flow.heating > 0.0:
        raise ValueError("flow_stress: the heating of the law zerilli_armstrong is not written "
                         "for OpenRadioss (without heat_capacity: at its initial "
                         "temperature)")  # fmt: skip
    if not float(flow.yield_stress(0.0)) > 0.0:
        raise ValueError("flow_stress: OpenRadioss needs a yield stress > 0 at no strain")
    return flow


@dataclass(frozen=True)
class ExplicitMaterial:
    """The material of a phase in an explicit dynamic simulation: isotropic elasticity
    (``young``, ``poisson``) and its ``density`` (mass / length³), elastic (Radioss's
    LAW1), or elastoplastic: von Mises with the isotropic hardening of morphoGen's
    :class:`~morphogen.homogenization.behaviours.Plasticity` (the yield stress R0, the
    linear hardening H, the terms Q (1 - exp(-b p)); Norton's viscosity K ṗ^(1/n) as
    yield curves at several strain rates, :data:`NORTON_RATES`), tabulated in LAW36, the law
    of Johnson and Cook (:class:`JohnsonCook`, LAW2), or the ``flow_stress`` of another law
    (:class:`~morphogen.homogenization.flow_stress.FlowStress`: Cowper–Symonds, Ludwik,
    Swift, Hockett–Sherby, Zerilli–Armstrong at its initial temperature), tabulated in LAW36 at
    the rates :data:`FLOW_RATES` when it depends on them. ``failure_strain``: the
    plastic strain at which an element fails and is deleted (none by default).
    ``viscoelasticity``: the Prony series of its moduli
    (:class:`~morphogen.homogenization.laws.Viscoelasticity`; ``young`` and ``poisson`` are
    then its instantaneous ones): the neo-Hookean solid of its long-term moduli (LAW42),
    whose shear and bulk moduli relax to them (``/VISC/PRONY``), at its reference
    temperature."""

    young: float
    poisson: float
    density: float
    plasticity: object | None = None
    johnson_cook: JohnsonCook | None = None
    failure_strain: float | None = None
    viscoelasticity: object | None = None
    flow_stress: object | None = None

    def __post_init__(self) -> None:
        e, nu, rho = float(self.young), float(self.poisson), float(self.density)
        if not (math.isfinite(e) and e > 0):
            raise ValueError(f"young: > 0, got {self.young!r}")
        if not -1.0 < nu < 0.5:
            raise ValueError(f"poisson: in (-1, 0.5), got {self.poisson!r}")
        if not (math.isfinite(rho) and rho > 0):
            raise ValueError(
                f"density: > 0, got {self.density!r} (explicit dynamics needs the mass)"
            )
        object.__setattr__(self, "young", e)
        object.__setattr__(self, "poisson", nu)
        object.__setattr__(self, "density", rho)
        if self.plasticity is not None:
            from morphogen.homogenization.behaviours import Plasticity

            plastic = Plasticity.from_config(self.plasticity)
            if plastic.kinematic:
                raise ValueError(
                    "plasticity: kinematic hardening has no equivalent among the laws "
                    "written for OpenRadioss (isotropic hardening only)"
                )
            if plastic.hill is not None:
                raise ValueError("plasticity: Hill's criterion is not written for OpenRadioss")
            object.__setattr__(self, "plasticity", plastic)
        if self.johnson_cook is not None:
            object.__setattr__(self, "johnson_cook", JohnsonCook.from_config(self.johnson_cook))
            if self.plasticity is not None:
                raise ValueError("give plasticity or johnson_cook, not both")
        if self.flow_stress is not None:
            object.__setattr__(self, "flow_stress", _tabulated(self.flow_stress))
            if self.plasticity is not None or self.johnson_cook is not None:
                raise ValueError("give flow_stress, plasticity or johnson_cook, not two of them")
        if self.viscoelasticity is not None:
            from morphogen.homogenization.laws import Viscoelasticity

            if not self.elastic:
                raise ValueError("viscoelasticity: no plastic law beside it")
            visco = Viscoelasticity.from_config(self.viscoelasticity)
            object.__setattr__(self, "viscoelasticity", visco)
            relaxed = self.long_term()[1]
            if not -1.0 < relaxed < 0.5:
                raise ValueError("viscoelasticity: relaxed moduli of a Poisson's ratio in "
                                 f"(-1, 0.5), got {relaxed:g}")  # fmt: skip
        if self.failure_strain is not None:
            eps = float(self.failure_strain)
            if not (math.isfinite(eps) and eps > 0):
                raise ValueError(f"failure_strain: > 0, got {self.failure_strain!r}")
            if self.elastic:
                raise ValueError("failure_strain: a plastic strain, which needs a plastic law")
            object.__setattr__(self, "failure_strain", eps)

    @property
    def elastic(self) -> bool:
        """Whether it has no plastic law."""
        return self.plasticity is None and self.johnson_cook is None and self.flow_stress is None

    @property
    def law(self) -> str:
        """The law of Radioss that it is written as: LAW1, LAW2, LAW36 or LAW42."""
        if self.johnson_cook is not None:
            return "LAW2"
        if self.viscoelasticity is not None:
            return "LAW42"
        return "LAW1" if self.elastic else "LAW36"

    def long_term(self) -> tuple[float, float]:
        """The shear modulus and the Poisson's ratio of its relaxed state (those of its
        elasticity without ``viscoelasticity``)."""
        shear = self.young / (2.0 * (1.0 + self.poisson))
        bulk = self.young / (3.0 * (1.0 - 2.0 * self.poisson))
        if self.viscoelasticity is not None:
            bulk, shear = self.viscoelasticity.long_term(bulk, shear)
        return shear, (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear))

    @property
    def wave_speed(self) -> float:
        """The speed of the longitudinal (dilatational) waves, sqrt(M / ρ), M the
        P-wave modulus."""
        e, nu = self.young, self.poisson
        modulus = e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return math.sqrt(modulus / self.density)

    def yield_curve(self, strains=None, rate: float = 0.0) -> np.ndarray:
        """The yield stress at the plastic strains ``strains`` (by default
        :data:`CURVE_STRAINS`) and the plastic strain rate ``rate`` (its plastic law)."""
        p = np.asarray(CURVE_STRAINS if strains is None else strains, dtype=float)
        if self.johnson_cook is not None:
            return self.johnson_cook.yield_stress(p, rate)
        if self.flow_stress is not None:
            return np.asarray(self.flow_stress.yield_stress(p, rate), dtype=float)
        plastic = self.plasticity
        if plastic is None:
            raise ValueError("an elastic material has no yield curve")
        out = plastic.yield_stress + plastic.hardening * p
        for q, b in plastic.isotropic:
            out = out + q * (1.0 - np.exp(-b * p))
        if plastic.viscous and rate > 0.0:
            out = out + plastic.viscosity * rate ** (1.0 / plastic.exponent)
        return out

    def rates(self) -> tuple[float, ...]:
        """The strain rates of its tabulated yield curves: several for a material whose yield
        stress depends on them, one (0) otherwise."""
        if self.flow_stress is not None:
            still, fast = (self.yield_curve(rate=r) for r in (0.0, FLOW_RATES[-1]))
            return (0.0,) if np.allclose(still, fast, rtol=1e-12) else FLOW_RATES
        viscous = self.plasticity is not None and self.plasticity.viscous
        return NORTON_RATES if viscous else (0.0,)

    def to_config(self) -> dict:
        out: dict = {"young": self.young, "poisson": self.poisson, "density": self.density}
        if self.plasticity is not None:
            out["plasticity"] = self.plasticity.to_config()
        if self.johnson_cook is not None:
            out["johnson_cook"] = self.johnson_cook.to_config()
        if self.flow_stress is not None:
            out["flow_stress"] = self.flow_stress.to_config()
        if self.failure_strain is not None:
            out["failure_strain"] = self.failure_strain
        if self.viscoelasticity is not None:
            out["viscoelasticity"] = self.viscoelasticity.to_config()
        return out

    @classmethod
    def from_config(
        cls, spec, *, density: float | None = None, units=None
    ) -> ExplicitMaterial | None:
        """A material from its configuration: the keys of morphoGen's materials
        (:meth:`~morphogen.homogenization.Material.from_config`: ``young`` and ``poisson``
        or ``bulk`` and ``shear``, ``density``, ``plasticity``, ``viscoelasticity``; or a
        material of the library of materials by its name, its values in ``units``, the
        :class:`UnitSystem` of the run, Mg mm s by default: :func:`library_units`), its
        ``flow_stress`` (:class:`~morphogen.homogenization.flow_stress.FlowStress`: that of
        Johnson and Cook, with its temperatures, as LAW2, the others tabulated),
        ``johnson_cook`` (:meth:`JohnsonCook.from_config`)
        and ``failure_strain``; ``"void"`` (or a void material) gives None. ``density``: the
        density of a material that gives none. Its thermal properties are not used."""
        from morphogen.homogenization.materials import Material

        if isinstance(spec, ExplicitMaterial):
            return spec
        extra: dict = {}
        if isinstance(spec, dict):
            spec = dict(spec)
            for key in ("johnson_cook", "failure_strain"):
                if key in spec:
                    extra[key] = spec.pop(key)
        material = Material.from_config(spec, units=library_units(units))
        if material.void:
            if extra:
                raise ValueError("a void has no plastic law nor failure")
            return None
        flow = material.flow_stress
        if flow is not None:  # Johnson and Cook's as LAW2, the others tabulated
            if "johnson_cook" in extra:
                raise ValueError("give flow_stress or johnson_cook, not both")
            if flow.law == "johnson_cook":
                extra["johnson_cook"] = JohnsonCook.from_flow_stress(flow)
            else:
                extra["flow_stress"] = flow
        if material.young is None:
            raise ValueError(
                "explicit dynamics: isotropic elasticity (young and poisson, or bulk and shear)"
            )
        for name in ("crystal_plasticity", "porous_plasticity", "mfront", "learned"):
            if getattr(material, name) is not None:
                raise ValueError(f"{name}: not written for OpenRadioss")
        rho = material.density if material.density is not None else density
        if rho is None:
            raise ValueError("density: explicit dynamics needs the density of each material")
        return cls(material.young, material.poisson, rho, plasticity=material.plasticity,
                   viscoelasticity=material.viscoelasticity, **extra)  # fmt: skip


def library_units(units=None):
    """The units in which the library of materials (:mod:`morphogen.library`) gives its
    values to an explicit dynamic simulation: those of the stresses, densities, lengths
    and times of its consistent :class:`UnitSystem` (or of its names; Mg mm s by default:
    MPa and Mg/mm³)."""
    from morphogen.library import Units

    system = UnitSystem.parse(units)  # the SI values of its units, rid of their round-off
    kinds = ("stress", "density", "length", "time")
    return Units.parse({k: float(f"{system.si(k):.14g}") for k in kinds})


def explicit_materials(
    spec, *, density: float | None = None, units=None
) -> dict[int, ExplicitMaterial | None]:
    """The material of each phase (None for the voids) from a mapping phase -> material
    (:meth:`ExplicitMaterial.from_config`; the phases may be strings), the materials of the
    library of materials in ``units``, the :class:`UnitSystem` of the run (Mg mm s by
    default)."""
    if not isinstance(spec, dict) or not spec:
        raise ValueError("materials: a mapping phase -> material")
    out: dict[int, ExplicitMaterial | None] = {}
    for key, value in spec.items():
        try:
            phase = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"materials: phases are integers, got {key!r}") from None
        try:
            out[phase] = ExplicitMaterial.from_config(value, density=density, units=units)
        except ValueError as exc:
            raise ValueError(f"materials[{phase}]: {exc}") from None
    return out


# -- loading -------------------------------------------------------------------------------


def _axis(value, name: str = "axis") -> int:
    if isinstance(value, str) and value.lower() in AXES:
        return AXES.index(value.lower())
    try:
        axis = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: x, y, z (or 0, 1, 2), got {value!r}") from None
    if axis not in (0, 1, 2):
        raise ValueError(f"{name}: x, y, z (or 0, 1, 2), got {value!r}")
    return axis


@dataclass(frozen=True)
class ExplicitLoading:
    """The loading of a morphology in an explicit dynamic simulation.

    * ``compression`` and ``tension``: the lower face normal to ``axis`` held along it,
      the upper face driven along it at the nominal strain rate ``strain_rate`` (in
      1 / time) up to the nominal ``strain``;
    * ``shear``: the lower face held, the upper face driven along ``shear_axis`` (by
      default the next axis) at the rate ``strain_rate`` up to the engineering shear
      ``strain``, held along the other axes;
    * ``impact``: the morphology thrown at ``velocity`` (length / time) along -``axis``
      against a fixed rigid wall at its lower face, for ``duration`` (by default the
      time to travel ``strain`` times its length at that velocity);
    * ``drop``: a rigid striker of the mass ``mass`` that meets the upper face at
      ``velocity``, under its weight if ``gravity`` (length / time²) is given, and is free
      to bounce back, the lower face held as in a compression: a drop-tower test, for
      ``duration`` (by default four times the time to travel ``strain`` times the length
      at that velocity: the stroke expected, and the rebound);
    * ``blast``: the pressure of a blast on the upper face, during ``duration``: either a
      ``pulse`` uniform on the face (a :class:`~morphogen.dynamics.Pulse` or its fields
      ``{peak, impulse, shape, duration}``), or a ``charge`` ``{mass, distance, burst}`` of TNT
      whose centre lies at ``distance`` above the middle of the face (``burst`` ``air`` or
      ``ground``: :class:`~morphogen.dynamics.BlastWave`; each point loaded after its own
      distance and obliquity), everything in the units of the run (:meth:`of_blast` converts a
      :class:`~morphogen.dynamics.BlastWave`). ``support``: ``edges`` (the lateral faces of the
      box held, a clamped panel) or ``base`` (its lower face held).

    The driven velocities grow smoothly from 0 over the share ``ramp`` of the duration,
    which tempers the first waves. ``lateral``: ``fixed`` (the loaded faces held across
    the axis, as by bonded platens) or ``free`` (they slide freely across it, a node of
    the lower face held against drifting); ``contact``: the self
    contact of the outer surface of the solid (folding struts, cells closing; Radioss's
    TYPE24) with the ``friction`` coefficient."""

    kind: str = "compression"
    axis: int = 2
    strain: float = 0.2
    strain_rate: float = 100.0
    shear_axis: int | None = None
    velocity: float = 0.0
    duration: float | None = None
    ramp: float = 0.05
    lateral: str = "fixed"
    contact: bool = True
    friction: float = 0.0
    mass: float = 0.0
    gravity: float = 0.0
    pulse: object | None = None
    charge: dict | None = None
    support: str = "edges"

    def __post_init__(self) -> None:
        if self.kind not in LOADINGS:
            raise ValueError(f"loading: one of {', '.join(LOADINGS)}, got {self.kind!r}")
        self._check_blast()
        object.__setattr__(self, "axis", _axis(self.axis))
        shear = self.shear_axis
        if self.kind == "shear":
            shear = (self.axis + 1) % 3 if shear is None else _axis(shear, "shear_axis")
            if shear == self.axis:
                raise ValueError("shear_axis: another axis than the normal of the faces")
        object.__setattr__(self, "shear_axis", shear)
        strain = float(self.strain)
        if not (math.isfinite(strain) and strain > 0.0):
            raise ValueError(f"strain: > 0, got {self.strain!r}")
        if self.kind == "compression" and strain >= 1.0:
            raise ValueError("strain: a nominal compression below 1")
        object.__setattr__(self, "strain", strain)
        rate = float(self.strain_rate)
        unrated = self.kind in ("impact", "drop", "blast")
        if not unrated and not (math.isfinite(rate) and rate > 0.0):
            raise ValueError(f"strain_rate: > 0, got {self.strain_rate!r}")
        object.__setattr__(self, "strain_rate", rate)
        v = float(self.velocity)
        if self.kind in ("impact", "drop") and not (math.isfinite(v) and v > 0.0):
            raise ValueError("velocity: the speed of the impact, > 0")
        object.__setattr__(self, "velocity", v)
        mass, gravity = float(self.mass), float(self.gravity)
        if self.kind == "drop" and not (math.isfinite(mass) and mass > 0.0):
            raise ValueError("mass: that of the striker of a drop, > 0")
        if not (math.isfinite(gravity) and gravity >= 0.0):
            raise ValueError(f"gravity: >= 0, got {self.gravity!r}")
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "gravity", gravity)
        if self.duration is not None:
            t = float(self.duration)
            if not (math.isfinite(t) and t > 0.0):
                raise ValueError(f"duration: > 0, got {self.duration!r}")
            object.__setattr__(self, "duration", t)
        ramp = float(self.ramp)
        if not 0.0 <= ramp < 1.0:
            raise ValueError(f"ramp: a share of the duration in [0, 1), got {self.ramp!r}")
        object.__setattr__(self, "ramp", ramp)
        if self.lateral not in ("free", "fixed"):
            raise ValueError("lateral: free or fixed")
        friction = float(self.friction)
        if not (math.isfinite(friction) and friction >= 0.0):
            raise ValueError("friction: >= 0")
        object.__setattr__(self, "friction", friction)
        object.__setattr__(self, "contact", bool(self.contact))

    def _check_blast(self) -> None:
        if self.support not in SUPPORTS:
            raise ValueError(f"support: one of {', '.join(SUPPORTS)}, got {self.support!r}")
        if self.kind != "blast":
            if self.pulse is not None or self.charge is not None:
                raise ValueError(f"pulse, charge: of a blast, not of a {self.kind}")
            return
        from morphogen.dynamics.blast import BURSTS, Pulse

        if (self.pulse is None) == (self.charge is None):
            raise ValueError("a blast: its pulse (peak and impulse) or its charge (mass and "
                             "distance), one of them")  # fmt: skip
        if self.duration is None:
            raise ValueError("duration: that of the simulation of a blast (the panel stops long "
                             "after the pulse)")  # fmt: skip
        if self.pulse is not None:
            if isinstance(self.pulse, dict):
                try:
                    object.__setattr__(self, "pulse", Pulse(**self.pulse))
                except TypeError:
                    raise ValueError("pulse: {peak, impulse, shape, duration}, got "
                                     f"{sorted(self.pulse)}") from None  # fmt: skip
            elif not isinstance(self.pulse, Pulse):
                raise ValueError("pulse: {peak, impulse, shape, duration}")
            return
        charge = self.charge
        if not isinstance(charge, dict) or not {"mass", "distance"} <= set(charge) <= {
            "mass", "distance", "burst"}:  # fmt: skip
            raise ValueError("charge: {mass, distance, burst}")
        burst = charge.get("burst", "air")
        if burst not in BURSTS:
            raise ValueError(f"charge: burst: one of {', '.join(BURSTS)}, got {burst!r}")
        values = {k: float(charge[k]) for k in ("mass", "distance")}
        if not all(math.isfinite(v) and v > 0.0 for v in values.values()):
            raise ValueError("charge: a mass and a distance > 0")
        object.__setattr__(self, "charge", {**values, "burst": burst})

    @classmethod
    def of_blast(cls, wave, units=None, *, uniform: bool = False, **fields) -> ExplicitLoading:
        """The blast of a :class:`~morphogen.dynamics.BlastWave` in the ``units`` of a run
        (Mg mm s by default): its charge, or with ``uniform`` its reflected pulse on the whole
        face; ``fields``: those of the loading (in the units of the run)."""
        system = UnitSystem.parse(units)
        if not uniform:
            charge = {"mass": system.from_si(wave.mass * wave.equivalence, "mass"),
                      "distance": system.from_si(wave.distance, "length"),
                      "burst": wave.burst}  # fmt: skip
            return cls(kind="blast", charge=charge, **fields)
        pulse, stress, time = wave.pulse(), system.si("stress"), system.si("time")
        spec = {"peak": pulse.peak / stress, "impulse": pulse.impulse / (stress * time),
                "shape": pulse.shape}  # fmt: skip
        if pulse.shape == "friedlander":
            spec["duration"] = pulse.duration / time
        return cls(kind="blast", pulse=spec, **fields)

    def wave(self, units=None):
        """The :class:`~morphogen.dynamics.BlastWave` of the charge of a blast, the loading
        being in ``units`` (Mg mm s by default); None without a charge."""
        from morphogen.dynamics.blast import BlastWave

        if self.charge is None:
            return None
        system = UnitSystem.parse(units)
        return BlastWave(system.to_si(self.charge["mass"], "mass"),
                         system.to_si(self.charge["distance"], "length"),
                         self.charge["burst"])  # fmt: skip

    @property
    def driven(self) -> int:
        """The axis along which the upper face is driven."""
        return self.shear_axis if self.kind == "shear" else self.axis

    def speed(self, lengths) -> float:
        """The speed of the upper face once the ramp is over (that of the impact; 0 for a
        blast, that drives no face)."""
        if self.kind == "blast":
            return 0.0
        if self.kind in ("impact", "drop"):
            return self.velocity
        return self.strain_rate * float(np.asarray(lengths, dtype=float)[self.axis])

    def sign(self) -> float:
        """The direction of the motion along :attr:`driven`: -1 for a compression, an
        impact, a drop and a blast (toward the lower face), +1 otherwise."""
        return -1.0 if self.kind in ("compression", "impact", "drop", "blast") else 1.0

    def end_time(self, lengths) -> float:
        """The duration of the simulation: the nominal strain reached at the rate after
        the ramp (whose smooth step travels half as far as at full speed)."""
        if self.duration is not None:
            return self.duration
        length = float(np.asarray(lengths, dtype=float)[self.axis])
        if self.kind in ("impact", "drop"):
            return (4.0 if self.kind == "drop" else 1.0) * self.strain * length / self.velocity
        return self.strain / (self.strain_rate * (1.0 - 0.5 * self.ramp))

    def velocity_function(self, end_time: float, points: int = 11) -> np.ndarray:
        """The velocity of the upper face over time, a share of :meth:`speed`: the smooth
        step 3 s² - 2 s³ (s = t / t_ramp) over the ramp, then 1 (to ten times the end,
        so that the solver never extrapolates); rows (t, share)."""
        t_ramp = self.ramp * end_time
        if t_ramp <= 0.0:
            return np.array([[0.0, 1.0], [10.0 * end_time, 1.0]])
        s = np.linspace(0.0, 1.0, points)
        rows = [(t_ramp * x, 3.0 * x**2 - 2.0 * x**3) for x in s]
        rows.append((10.0 * end_time, 1.0))
        return np.array(rows, dtype=float)

    def displacement(self, times, lengths) -> np.ndarray:
        """The displacement of the upper face along :attr:`driven` at ``times`` (signed;
        an impact or a drop: the distance travelled at the initial velocity; not that of a
        blast, which the run tells)."""
        if self.kind == "blast":
            raise ValueError("displacement: a blast drives no face")
        t = np.asarray(times, dtype=float)
        v = self.sign() * self.speed(lengths)
        if self.kind in ("impact", "drop"):
            return v * t
        t_ramp = self.ramp * self.end_time(lengths)
        if t_ramp <= 0.0:
            return v * t
        s = np.clip(t / t_ramp, 0.0, 1.0)
        within = t_ramp * (s**3 - 0.5 * s**4)  # the integral of 3 s² - 2 s³
        return v * np.where(t <= t_ramp, within, 0.5 * t_ramp + (t - t_ramp))

    def to_config(self) -> dict:
        out = {"kind": self.kind, "axis": AXES[self.axis]}
        if self.kind == "blast":
            if self.charge is not None:
                out["charge"] = dict(self.charge)
            else:
                pulse = self.pulse
                out["pulse"] = {"peak": pulse.peak, "impulse": pulse.impulse,
                                "shape": pulse.shape}  # fmt: skip
                if pulse.shape == "friedlander":
                    out["pulse"]["duration"] = pulse.duration
            out.update(support=self.support, duration=self.duration, lateral=self.lateral,
                       contact=self.contact, friction=self.friction)  # fmt: skip
            return out
        if self.kind in ("impact", "drop"):
            out["velocity"] = self.velocity
            if self.kind == "drop":
                out.update(mass=self.mass, gravity=self.gravity)
        else:
            out["strain_rate"] = self.strain_rate
        out["strain"] = self.strain
        if self.kind == "shear":
            out["shear_axis"] = AXES[self.shear_axis]
        if self.duration is not None:
            out["duration"] = self.duration
        out.update(
            ramp=self.ramp, lateral=self.lateral, contact=self.contact, friction=self.friction
        )
        return out

    @classmethod
    def from_config(cls, spec) -> ExplicitLoading:
        """A loading from its configuration (the fields, axes as x, y, z)."""
        if isinstance(spec, ExplicitLoading):
            return spec
        if spec in (None, ""):
            return cls()
        if isinstance(spec, str):
            return cls(kind=spec)
        if not isinstance(spec, dict):
            raise ValueError("loading: a mapping {kind, axis, strain, strain_rate, ...}")
        known = {
            "kind",
            "axis",
            "strain",
            "strain_rate",
            "shear_axis",
            "velocity",
            "duration",
            "ramp",
            "lateral",
            "contact",
            "friction",
            "mass",
            "gravity",
            "pulse",
            "charge",
            "support",
        }
        unknown = sorted(set(spec) - known)
        if unknown:
            raise ValueError(f"loading: unknown keys {unknown} (known: {', '.join(sorted(known))})")
        return cls(**spec)


# -- meshes and time steps -----------------------------------------------------------------


def explicit_mesh(
    micro,
    materials: dict,
    *,
    mesh: str = "voxels",
    resolution: int = 24,
    element_size: float | None = None,
    order: int = 1,
):
    """The mesh of a morphology for an explicit simulation, of its phases that are not
    voids (``materials``: phase -> :class:`ExplicitMaterial` or None): ``"voxels"``,
    8-node hexahedra of its voxel image of ``resolution`` voxels along its longest edge
    (:func:`morphogen.mesh.voxel.voxel_mesh`), or ``"conforming"``, tetrahedra of
    ``order`` 1 or 2 conforming to its level set, ``element_size`` the largest
    (:func:`morphogen.mesh.conforming_mesh`; 1/12 of the longest edge by default), or
    ``"shells"``, the mid-surfaces of the walls of a lattice, folded or crossed or not, alone
    or between the two plates of a sandwich (:func:`~morphogen.dynamics.shell_mesh`,
    ``element_size`` the largest)."""
    voids = {int(q) for q, m in materials.items() if m is None}
    if mesh == "shells":
        from morphogen.dynamics.shells import shell_mesh

        shells = shell_mesh(micro, element_size)
        missing = sorted({int(q) for q in np.unique(shells.phase)} - (set(materials) - voids))
        if missing:
            raise ValueError(f"phases {missing}: no material (the walls and sheets are solid)")
        return shells
    if mesh == "voxels":
        from morphogen.mesh.voxel import voxel_mesh

        image = micro.voxelize(shape=int(resolution))
        present = {int(q) for q in np.unique(image.data)}
        missing = sorted(present - set(materials))
        if missing:
            raise ValueError(f"phases {missing}: no material (give theirs, or 'void')")
        solid = sorted(present - voids)
        if not solid:
            raise ValueError("every phase of the image is void")
        labels = micro.labels(grid=image.grid()) if getattr(micro, "has_labels", False) else None
        return voxel_mesh(image, solid if voids & present else None, labels=labels)
    if mesh != "conforming":
        raise ValueError("mesh: voxels, conforming or shells")
    from morphogen.mesh import conforming_mesh

    edge = float(np.max(micro.domain.lengths))
    size = float(element_size) if element_size else edge / 12.0
    phases = "solid" if 0 in voids and 1 not in voids else "all"
    tets = conforming_mesh(micro, size=size, order=int(order), phases=phases)
    present = {int(q) for q in np.unique(tets.phase)}
    missing = sorted(present - set(materials))
    if missing:
        raise ValueError(f"phases {missing}: no material (give theirs, or 'void')")
    if present & voids:
        if not present - voids:
            raise ValueError("every phase of the mesh is void")
        tets = tets.subset(sorted(present - voids))
    return tets


def element_lengths(mesh) -> np.ndarray:
    """The characteristic length of each element of a mesh: the smallest edge of the
    voxels of a voxel mesh; the smallest altitude (3 V / the largest face) of the
    tetrahedra, halved for the quadratic ones (whose nodes lie twice as close); the area of
    the shells over their longest side."""
    if hasattr(mesh, "thickness"):
        return mesh.lengths()
    elements = np.asarray(mesh.elements)
    if elements.shape[1] == 8:
        return np.full(len(elements), float(np.min(mesh.spacing)))
    nodes = np.asarray(mesh.nodes, dtype=float)
    x = nodes[elements[:, :4]]
    volume = (
        np.abs(
            np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
        )
        / 6.0
    )
    faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    area = np.max(
        [
            0.5 * np.linalg.norm(np.cross(x[:, b] - x[:, a], x[:, c] - x[:, a]), axis=1)
            for a, b, c in faces
        ],
        axis=0,
    )
    lengths = 3.0 * volume / np.maximum(area, 1e-300)
    return lengths if elements.shape[1] == 4 else 0.5 * lengths


def critical_time_step(mesh, materials: dict, *, scale: float = 0.9) -> float:
    """The stable time step of an explicit integration of a mesh, about: ``scale`` times
    the smallest time of a longitudinal wave across an element (its characteristic
    length, :func:`element_lengths`, over the wave speed of its material, that of a plate for
    the shells, ``sqrt(E / (ρ (1 - ν²)))``). Radioss
    computes its own, a little smaller with its bulk viscosity."""
    lengths = element_lengths(mesh)
    phase = np.asarray(mesh.phase)
    speed = np.zeros(len(phase))
    for q in np.unique(phase):
        material = materials.get(int(q))
        if material is None:
            raise ValueError(f"phase {int(q)}: no material")
        speed[phase == q] = material.wave_speed
        if hasattr(mesh, "thickness"):
            speed[phase == q] = math.sqrt(
                material.young / (material.density * (1.0 - material.poisson**2))
            )
    return float(scale * np.min(lengths / speed))
