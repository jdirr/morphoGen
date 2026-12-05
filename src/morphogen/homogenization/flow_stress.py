"""Flow stresses of metals at large strains, high strain rates and high temperatures: the von
Mises plasticity of an isotropic elastic material whose yield stress is a function
``sigma_y(p, pdot, T)`` of the cumulated plastic strain ``p``, of its rate and of the
temperature, integrated in closed form at all the points of a phase at once (the seam of
:mod:`morphogen.homogenization.laws`: at a material point, by finite elements, on the voxels
of the FFT solver; in finite strains, in the logarithmic strain space).

The laws (:data:`FLOW_LAWS`), stresses in the units of the elastic moduli, rates in the
inverse of the time of the loading paths, temperatures in kelvins:

* ``johnson_cook`` (Johnson & Cook 1983): ``(A + B p^n) (1 + C ln pdot*) (1 - T*^m)``,
  ``pdot* = pdot / pdot0`` the rate over the ``reference_rate`` (the factor is 1 below it),
  ``T* = (T - T_room) / (T_melt - T_room)`` the homologous temperature between the ``room``
  temperature and the ``melting`` point (0 below the first, 1 above the second; without
  ``m``, no softening by the temperature);
* ``zerilli_armstrong`` (Zerilli & Armstrong 1987), of the thermal activation of the
  dislocations: in bcc metals the yield stress depends on the temperature and the rate,
  ``C0 + C1 exp(-C3 T + C4 T ln pdot*) + C5 p^n``; in fcc metals the hardening does, ``C0 +
  C2 p^(1/2) exp(-C3 T + C4 T ln pdot*)`` (``structure``: ``bcc`` or ``fcc``);
* ``cowper_symonds`` (Cowper & Symonds 1957): ``(A + B p^n) (1 + (pdot / D)^(1/q))``, the
  overstress of a viscous metal;
* ``ludwik`` (Ludwik 1909): ``A + B p^n``; ``swift`` (Swift 1952): ``K (e0 + p)^n``;
  ``hockett_sherby`` (Hockett & Sherby 1975): ``S - (S - A) exp(-b p^m)``, which saturates
  at ``S``.

The temperature of a point is its ``temperature`` (by default the room temperature of the
law of Johnson and Cook, 293.15 K for the others), plus the change of temperature of the
loading path, plus the heating of its plastic work: with a ``heat_capacity`` (the heat
capacity per unit volume ``rho c``, in units of stress per kelvin: 3.7 MPa/K for a steel),
a share ``beta`` of the plastic work turns into heat that stays where it is made, ``dT =
beta sigma dp / (rho c)`` (adiabatic heating, as in impacts and fast forming; ``beta`` the
``taylor_quinney`` coefficient, 0.9 by default: Taylor & Quinney 1934). A path without
times (a zero time step) is at the reference rate.

The ``failure`` of Johnson & Cook (1985), ``{D1, D2, D3, D4, D5}``, accumulates the damage
``D = sum dp / eps_f``, ``eps_f = (D1 + D2 exp(D3 sigma*)) (1 + D4 ln pdot*) (1 + D5 T*)``
of the triaxiality ``sigma* = sigma_m / sigma_eq`` (none below the triaxiality -1/3, where
the voids close: Bao & Wierzbicki 2005), of the rate and of the homologous temperature
(as the strength: the rate factor is 1 below the reference rate; ``D5`` needs the
temperatures of the law of Johnson and Cook); the damage does not soften the point, which
breaks when it reaches 1: it then keeps the ``residual`` fraction of its elastic stiffness
about its plastic strain, and carries almost no stress (the deletion of the elements of
explicit dynamics, in the implicit solvers of morphoGen).

**Integration** (backward Euler; Wilkins 1964; Simo & Taylor 1985): the elastic trial
stress, of equivalent stress ``sigma_tr`` (von Mises), is returned radially onto the yield
surface by the plastic strain increment ``dp``, the root of the scalar equation

    sigma_tr - 3 G dp = sigma_y(p_n + dp, dp / dt, T_n + kappa (sigma_tr - 3 G dp) dp),

``kappa = beta / (rho c)``: the rate and the heating of the step are those of its end (the
plastic work of the stress at the end of the step), and the equation is solved by Newton's
method safeguarded by bisection on ``[0, sigma_tr / 3G]``. The plastic strain grows by ``dp
n``, ``n = 3/2 s_tr / sigma_tr``; the stress is ``sigma = sigma_tr_vol + (1 - 3 G dp /
sigma_tr) s_tr``. The consistent tangent is

    C_ep = K I x I + 2 G' I_dev - 4 G^2 (a - dp / sigma_tr) n x n,

with ``G' = G (1 - 3 G dp / sigma_tr)``, ``a = d dp / d sigma_tr = (1 - kappa dp
sigma_T) / (3 G + H)`` and ``H = sigma_p + sigma_pdot / dt + kappa sigma_T (sigma_tr -
6 G dp)`` (the partial derivatives of the flow stress): symmetric.

Stresses use the Voigt order 11 22 33 23 31 12, strains the engineering shears; the state
of a point is its plastic strain (tensor components), ``p``, its heating and its damage,
and the variable ``p`` of the outputs is its cumulated plastic strain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from morphogen.homogenization.materials import isotropic_matrix

#: The laws of the flow stress (see the module)
FLOW_LAWS = ("johnson_cook", "zerilli_armstrong", "cowper_symonds", "ludwik", "swift",
             "hockett_sherby")  # fmt: skip
#: The crystal structures of the law of Zerilli and Armstrong
STRUCTURES = ("bcc", "fcc")
#: The parameters of the failure of Johnson and Cook
FAILURE = ("D1", "D2", "D3", "D4", "D5")
#: The room temperature of the laws that do not give one (K)
ROOM = 293.15
#: The parameters of each law (beside the common ones: :data:`COMMON`), and their defaults
#: (None: required, or unused when absent)
LAW_PARAMETERS = {
    "johnson_cook": {"A": None, "B": 0.0, "n": 1.0, "C": 0.0, "reference_rate": 1.0,
                     "m": None, "melting": None, "room": ROOM},
    "zerilli_armstrong": {"structure": None, "C0": 0.0, "C1": 0.0, "C2": 0.0, "C3": 0.0,
                          "C4": 0.0, "C5": 0.0, "n": 1.0, "reference_rate": 1.0},
    "cowper_symonds": {"A": None, "B": 0.0, "n": 1.0, "D": None, "q": None},
    "ludwik": {"A": None, "B": 0.0, "n": 1.0},
    "swift": {"K": None, "e0": None, "n": None},
    "hockett_sherby": {"A": None, "S": None, "b": None, "m": 1.0},
}  # fmt: skip
#: The parameters common to the laws, and their defaults
COMMON = {"temperature": None, "heat_capacity": None, "taylor_quinney": 0.9, "failure": None,
          "residual": 1e-6}  # fmt: skip
#: The parameters that are stresses (converted with the units of the library of materials),
#: and the one that is a stress per kelvin
STRESSES = ("A", "B", "C0", "C1", "C2", "C5", "K", "S")
#: The rows of the state of a point: its plastic strain (tensor components), p, its
#: heating and its damage
_P, _HEAT, _DAMAGE = 6, 7, 8
N_STATE = 9

_M = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
_HALF = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
_TWICE = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
#: Newton's iterations of the return (each halves the bracket of the root at worst)
_ITERATIONS = 200


@dataclass(frozen=True)
class FlowStress:
    """A flow stress of a metal (see the module): its ``law`` (:data:`FLOW_LAWS`) and the
    parameters of that law (:data:`LAW_PARAMETERS`); its initial ``temperature`` (K), its
    ``heat_capacity`` per unit volume (stress / K; none: no heating) and its
    ``taylor_quinney`` coefficient; the ``failure`` of Johnson and Cook (D1 ... D5) and the
    ``residual`` stiffness of a broken point."""

    law: str
    A: float | None = None
    B: float = 0.0
    n: float | None = None
    C: float = 0.0
    m: float | None = None
    reference_rate: float = 1.0
    melting: float | None = None
    room: float = ROOM
    structure: str | None = None
    C0: float = 0.0
    C1: float = 0.0
    C2: float = 0.0
    C3: float = 0.0
    C4: float = 0.0
    C5: float = 0.0
    D: float | None = None
    q: float | None = None
    K: float | None = None
    e0: float | None = None
    S: float | None = None
    b: float | None = None
    temperature: float | None = None
    heat_capacity: float | None = None
    taylor_quinney: float = 0.9
    failure: tuple[float, ...] | None = None
    residual: float = 1e-6

    def __post_init__(self) -> None:
        if self.law not in FLOW_LAWS:
            raise ValueError(f"flow_stress.law: one of {', '.join(FLOW_LAWS)}, got {self.law!r}")
        own = LAW_PARAMETERS[self.law]
        defaults = {f.name: f.default for f in fields(self)}
        given = [
            name
            for name in defaults
            if name not in own and name not in COMMON and name != "law"
            and getattr(self, name) != defaults[name]
        ]  # fmt: skip
        if given:
            raise ValueError(
                f"flow_stress: {given} are not parameters of the law {self.law} (its "
                f"parameters: {', '.join(own)})"
            )
        for name, default in own.items():  # the defaults of the law
            if getattr(self, name) is None and default is not None:
                object.__setattr__(self, name, default)
        missing = [name for name, default in own.items()
                   if default is None and getattr(self, name) is None
                   and name not in ("m", "melting")]  # fmt: skip
        if missing:
            raise ValueError(f"flow_stress: the law {self.law} needs {missing}")
        for name in own:
            value = getattr(self, name)
            if name == "structure" or value is None:
                continue
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"flow_stress.{name}: a finite number, got {value!r}")
            object.__setattr__(self, name, value)
        self._check_law()
        self._check_common()

    def _check_law(self) -> None:
        law = self.law

        def positive(*names, zero=False):
            for name in names:
                value = getattr(self, name)
                if not (value > 0.0 or (zero and value == 0.0)):
                    sign = "non-negative" if zero else "positive"
                    raise ValueError(f"flow_stress.{name}: {sign}, got {value!r}")

        if law in ("johnson_cook", "cowper_symonds", "ludwik"):
            positive("A")
            positive("B", zero=True)
            positive("n")
        if law == "johnson_cook":
            positive("C", zero=True)
            positive("reference_rate")
            if (self.m is None) != (self.melting is None):
                raise ValueError("flow_stress: the softening by the temperature needs m and "
                                 "the melting point (or neither)")  # fmt: skip
            if self.m is not None:
                positive("m")
                if not self.melting > self.room > 0.0:
                    raise ValueError("flow_stress: a melting point above the room temperature, "
                                     "both in kelvins")  # fmt: skip
        elif law == "zerilli_armstrong":
            if self.structure not in STRUCTURES:
                raise ValueError(f"flow_stress.structure: one of {', '.join(STRUCTURES)}, "
                                 f"got {self.structure!r}")  # fmt: skip
            positive("C0", "C3", "C4", "C5", zero=True)
            positive("reference_rate", "n")
            if self.structure == "bcc":
                positive("C1", zero=True)
                if self.C2:
                    raise ValueError("flow_stress: C2 is the hardening of the fcc metals")
                if not self.C0 + self.C1 > 0:
                    raise ValueError("flow_stress: a bcc metal of yield stress C0 + C1 > 0")
            else:
                positive("C2", zero=True)
                if self.C1 or self.C5 or self.n != 1.0:
                    raise ValueError("flow_stress: C1, C5 and n are those of the bcc metals")
                if not self.C0 > 0:
                    raise ValueError("flow_stress: an fcc metal of yield stress C0 > 0")
        elif law == "cowper_symonds":
            positive("D", "q")
        elif law == "swift":
            positive("K", "e0", "n")
        elif law == "hockett_sherby":
            positive("A", "b", "m")
            if not self.S >= self.A:
                raise ValueError("flow_stress: the saturation stress S at least the yield "
                                 "stress A")  # fmt: skip

    def _check_common(self) -> None:
        if self.temperature is not None:
            t = float(self.temperature)
            if not (math.isfinite(t) and t > 0.0):
                raise ValueError("flow_stress.temperature: an absolute temperature (K) > 0")
            object.__setattr__(self, "temperature", t)
        if self.heat_capacity is not None:
            c = float(self.heat_capacity)
            if not (math.isfinite(c) and c > 0.0):
                raise ValueError("flow_stress.heat_capacity: rho c > 0 (stress per kelvin)")
            object.__setattr__(self, "heat_capacity", c)
        beta = float(self.taylor_quinney)
        if not 0.0 <= beta <= 1.0:
            raise ValueError("flow_stress.taylor_quinney: the share of the plastic work that "
                             "heats, in [0, 1]")  # fmt: skip
        object.__setattr__(self, "taylor_quinney", beta)
        if self.failure is not None:
            object.__setattr__(self, "failure", _failure(self.failure))
            if self.failure[4] and not (self.law == "johnson_cook" and self.melting is not None):
                raise ValueError("flow_stress.failure: D5 needs the room and melting "
                                 "temperatures of the law of Johnson and Cook")  # fmt: skip
        r = float(self.residual)
        if not 0.0 < r < 1.0:
            raise ValueError("flow_stress.residual: a fraction of the stiffness in (0, 1)")
        object.__setattr__(self, "residual", r)

    # -- configurations -----------------------------------------------------------------

    @classmethod
    def from_config(cls, spec) -> FlowStress:
        """``{law, ...the parameters of the law, temperature, heat_capacity, taylor_quinney,
        failure: {D1, D2, D3, D4, D5}, residual}`` (:data:`LAW_PARAMETERS`; aliases
        ``T0`` for the temperature, ``beta`` for the coefficient of Taylor and Quinney)."""
        if isinstance(spec, FlowStress):
            return spec
        if not isinstance(spec, dict) or "law" not in spec:
            raise ValueError("flow_stress: a mapping of its law and parameters")
        aliases = {"T0": "temperature", "beta": "taylor_quinney"}
        spec = {aliases.get(k, k): v for k, v in spec.items()}
        law = spec["law"]
        if law not in FLOW_LAWS:
            raise ValueError(f"flow_stress.law: one of {', '.join(FLOW_LAWS)}, got {law!r}")
        allowed = set(LAW_PARAMETERS[law]) | set(COMMON) | {"law"}
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise ValueError(f"flow_stress: unknown keys {unknown}; allowed: {sorted(allowed)}")
        return cls(**spec)

    def to_config(self) -> dict:
        out: dict = {"law": self.law}
        defaults = {**LAW_PARAMETERS[self.law], **COMMON}
        for name in (*LAW_PARAMETERS[self.law], *COMMON):
            value = getattr(self, name)
            if value is None or (value == defaults[name] and defaults[name] is not None):
                continue
            out[name] = dict(zip(FAILURE, value, strict=True)) if name == "failure" else value
        return out

    # -- the flow stress ----------------------------------------------------------------

    @property
    def initial_temperature(self) -> float:
        """The temperature of a point before any change and heating (K)."""
        if self.temperature is not None:
            return self.temperature
        return self.room if self.law == "johnson_cook" else ROOM

    @property
    def heating(self) -> float:
        """``beta / (rho c)``: the heating of a unit plastic work (K per unit stress)."""
        return self.taylor_quinney / self.heat_capacity if self.heat_capacity else 0.0

    def homologous(self, temperature) -> np.ndarray:
        """The homologous temperature ``T*`` of Johnson and Cook, in [0, 1] (0 without the
        temperatures of the law)."""
        t = np.asarray(temperature, dtype=float)
        if self.law != "johnson_cook" or self.melting is None:
            return np.zeros_like(t)
        return np.clip((t - self.room) / (self.melting - self.room), 0.0, 1.0)

    def yield_stress(self, strain, rate=None, temperature=None) -> np.ndarray:
        """The flow stress at the cumulated plastic strains ``strain``, the plastic strain
        rate ``rate`` (None: quasi-static, the reference rate) and the ``temperature``
        (K; None: the initial temperature)."""
        p = np.asarray(strain, dtype=float)
        t = self.initial_temperature if temperature is None else temperature
        r = None if rate is None else np.broadcast_to(np.asarray(rate, dtype=float), p.shape)
        return self.flow(p, r, np.broadcast_to(np.asarray(t, dtype=float), p.shape))[0]

    def flow(self, p, rate, temp):
        """The flow stress and its partial derivatives by the plastic strain, its rate and
        the temperature, at the arrays ``p``, ``rate`` (None: no effect of the rate) and
        ``temp``."""
        p = np.maximum(np.asarray(p, dtype=float), 0.0)
        temp = np.asarray(temp, dtype=float)
        zero = np.zeros_like(p)
        law = self.law
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if law in ("johnson_cook", "cowper_symonds", "ludwik"):
                g, dg = _power(self.A, self.B, self.n, p)
                if law == "ludwik":
                    return g, dg, zero, zero
                if law == "cowper_symonds":
                    if rate is None:
                        return g, dg, zero, zero
                    x = np.maximum(rate, 0.0) / self.D
                    f = 1.0 + x ** (1.0 / self.q)
                    df = np.where(x > 0, x ** (1.0 / self.q - 1.0) / (self.q * self.D), 0.0)
                    return g * f, dg * f, g * df, zero
                f, df = np.ones_like(p), zero
                if rate is not None and self.C > 0:
                    x = np.maximum(rate, 0.0) / self.reference_rate
                    up = x > 1.0
                    f = np.where(up, 1.0 + self.C * np.log(np.where(up, x, 1.0)), 1.0)
                    df = np.where(up, self.C / np.where(up, rate, 1.0), 0.0)
                h, dh = np.ones_like(p), zero
                if self.m is not None:
                    span = self.melting - self.room
                    star = (temp - self.room) / span
                    inside = (star > 0.0) & (star < 1.0)
                    s = np.where(inside, star, 0.5)
                    h = np.where(star >= 1.0, 0.0, np.where(inside, 1.0 - s**self.m, 1.0))
                    dh = np.where(inside, -self.m * s ** (self.m - 1.0) / span, 0.0)
                return g * f * h, dg * f * h, g * df * h, g * f * dh
            if law == "zerilli_armstrong":
                if rate is None:
                    log, dlog = zero, zero
                else:
                    x = np.maximum(rate, 0.0) / self.reference_rate
                    pos = x > 0.0
                    log = np.where(pos, np.log(np.where(pos, x, 1.0)), -np.inf)
                    dlog = np.where(pos, 1.0 / np.where(pos, rate, 1.0), np.inf)
                arg = -self.C3 * temp
                if self.C4:
                    arg = arg + self.C4 * temp * log
                e = np.exp(arg)
                de_rate = np.where(e > 0, e * self.C4 * temp * dlog, 0.0)
                de_temp = np.where(e > 0, e * (-self.C3 + self.C4 * log), 0.0)
                if self.structure == "bcc":
                    h, dh = _power(0.0, self.C5, self.n, p)
                    return self.C0 + self.C1 * e + h, dh, self.C1 * de_rate, self.C1 * de_temp
                root = np.sqrt(p)
                dr = np.where(p > 0, 0.5 / np.where(p > 0, root, 1.0), np.inf)
                return (self.C0 + self.C2 * root * e, self.C2 * dr * e,
                        self.C2 * root * de_rate, self.C2 * root * de_temp)  # fmt: skip
            if law == "swift":
                base = self.e0 + p
                return (self.K * base**self.n, self.K * self.n * base ** (self.n - 1.0), zero,
                        zero)  # fmt: skip
            # hockett_sherby
            if self.S == self.A:
                return np.full(p.shape, self.S), zero, zero, zero
            g, dg = _power(0.0, 1.0, self.m, p)
            e = np.exp(-self.b * g)
            return self.S - (self.S - self.A) * e, (self.S - self.A) * self.b * dg * e, zero, zero

    def failure_strain(self, triaxiality, rate=None, temperature=None) -> np.ndarray:
        """The strain to failure of Johnson and Cook at the ``triaxiality`` ``sigma_m /
        sigma_eq``, the plastic strain ``rate`` (None: the reference) and the
        ``temperature`` (None: the initial temperature): infinite below the triaxiality
        -1/3 (or without a failure), at least 1e-6."""
        s = np.asarray(triaxiality, dtype=float)
        if self.failure is None:
            return np.full(s.shape, np.inf)
        d1, d2, d3, d4, d5 = self.failure
        eps = d1 + d2 * np.exp(d3 * s)
        if rate is not None and d4:
            x = np.maximum(np.asarray(rate, dtype=float), 0.0) / self.reference_rate
            up = x > 1.0
            eps = eps * np.where(up, 1.0 + d4 * np.log(np.where(up, x, 1.0)), 1.0)
        if d5:
            t = self.initial_temperature if temperature is None else temperature
            eps = eps * (1.0 + d5 * self.homologous(t))
        return np.where(s < -1.0 / 3.0, np.inf, np.maximum(eps, 1e-6))

    def law_of(self, bulk: float, shear: float) -> _FlowLaw:
        """Its integration at the points of a material of these moduli."""
        return _FlowLaw(self, bulk, shear)


def _power(a: float, b: float, n: float, p):
    """``a + b p^n`` and its derivative (infinite at 0 for an exponent below 1)."""
    if b == 0.0:
        return np.full(p.shape, float(a)), np.zeros(p.shape)
    pos = p > 0.0
    safe = np.where(pos, p, 1.0)
    value = a + b * np.where(pos, safe**n, 0.0)
    at_zero = b if n == 1.0 else (0.0 if n > 1.0 else np.inf)
    return value, np.where(pos, b * n * safe ** (n - 1.0), at_zero)


def _failure(spec) -> tuple[float, ...]:
    """The constants D1 ... D5 of the failure of Johnson and Cook, from a mapping (those not
    given are 0) or five numbers."""
    if isinstance(spec, dict):
        unknown = sorted(set(spec) - set(FAILURE))
        if unknown:
            raise ValueError(f"flow_stress.failure: unknown keys {unknown}; the constants are "
                             f"{', '.join(FAILURE)}")  # fmt: skip
        values = [spec.get(name, 0.0) for name in FAILURE]
    else:
        values = list(spec)
        if len(values) != 5:
            raise ValueError("flow_stress.failure: the five constants D1 ... D5")
    out = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in out):
        raise ValueError("flow_stress.failure: finite constants")
    if not out[0] + out[1] > 0.0:
        raise ValueError("flow_stress.failure: a strain to failure D1 + D2 > 0 at zero "
                         "triaxiality")  # fmt: skip
    return out


def _isotropic(bulk: float, shear) -> np.ndarray:
    """The elasticity matrices (n, 6, 6) of a bulk modulus and of shear moduli (n,)."""
    shear = np.asarray(shear, dtype=float)
    out = np.zeros((shear.size, 6, 6))
    out[:, :3, :3] = (bulk - 2.0 * shear / 3.0)[:, None, None]
    out[:, [0, 1, 2], [0, 1, 2]] += 2.0 * shear[:, None]
    out[:, [3, 4, 5], [3, 4, 5]] = shear[:, None]
    return out


class _FlowLaw:
    """The integration of a :class:`FlowStress` at the points of an isotropic elastic
    material (see the module), in small strains."""

    kind = "plasticity"
    symmetric = True
    thermal = True
    n_state = N_STATE

    def __init__(self, flow: FlowStress, bulk: float, shear: float):
        self.flow = flow
        self.bulk, self.shear = float(bulk), float(shear)
        self.elastic = isotropic_matrix(self.bulk - 2.0 * self.shear / 3.0, self.shear)

    def scalar(self, h) -> np.ndarray:
        """The cumulated plastic strain of the points (the variable ``p`` of the outputs)."""
        return h[:, _P]

    def plastic_strain(self, h) -> np.ndarray:
        """The plastic strain of the points (tensor components)."""
        return h[:, :6]

    def step(self, e_new, e_old, h_old, dt, dtemp: float = 0.0):
        flow, k, g = self.flow, self.bulk, self.shear
        e = np.asarray(e_new, dtype=float)
        n = e.shape[0]
        old = np.asarray(h_old, dtype=float)
        new = old.copy()
        broken = old[:, _DAMAGE] >= 1.0
        elastic = e * _HALF - old[:, :6]  # tensor components
        tr = elastic[:, :3].sum(axis=1)
        dev = elastic - tr[:, None] / 3.0 * _M
        s_tr = 2.0 * g * dev
        eq = np.sqrt(1.5 * np.sum(s_tr * s_tr * _TWICE, axis=1))
        base = flow.initial_temperature + float(dtemp) + old[:, _HEAT]
        quasi = not dt > 0.0
        yield0 = flow.flow(old[:, _P], None if quasi else np.zeros(n), base)[0]
        plastic = ~broken & (eq > yield0 * (1.0 + 1e-12))
        stress = (k * tr)[:, None] * _M + s_tr
        tangent = np.repeat(self.elastic[None], n, axis=0)
        if plastic.any():
            idx = np.flatnonzero(plastic)
            dp, a = self._return(eq[idx], old[idx, _P], base[idx], float(dt))
            normal = 1.5 * s_tr[idx] / eq[idx, None]
            ratio = 3.0 * g * dp / eq[idx]
            stress[idx] = (k * tr[idx])[:, None] * _M + (1.0 - ratio)[:, None] * s_tr[idx]
            new[idx, :6] = old[idx, :6] + dp[:, None] * normal
            new[idx, _P] = old[idx, _P] + dp
            seq = eq[idx] - 3.0 * g * dp
            new[idx, _HEAT] = old[idx, _HEAT] + flow.heating * seq * dp
            coef = 4.0 * g * g * (a - dp / eq[idx])
            tangent[idx] = _isotropic(k, g * (1.0 - ratio)) - coef[:, None, None] * np.einsum(
                "ni,nj->nij", normal, normal
            )
            if flow.failure is not None:
                mean = k * tr[idx]
                with np.errstate(divide="ignore", invalid="ignore"):
                    star = np.where(seq > 0, mean / np.where(seq > 0, seq, 1.0), 0.0)
                rate = None if quasi else dp / dt
                temp = base[idx] + flow.heating * seq * dp
                strain = flow.failure_strain(star, rate, temp)
                new[idx, _DAMAGE] = old[idx, _DAMAGE] + dp / strain
        breaks = broken | (new[:, _DAMAGE] >= 1.0)
        if breaks.any():  # a broken point: its residual stiffness about its plastic strain
            r = flow.residual
            left = e[breaks] * _HALF - new[breaks, :6]
            trace = left[:, :3].sum(axis=1)
            stress[breaks] = r * (
                (k * trace)[:, None] * _M + 2.0 * g * (left - trace[:, None] / 3.0 * _M)
            )
            tangent[breaks] = r * self.elastic
        return stress, tangent, new

    def _return(self, eq, p0, base, dt):
        """The plastic strain increments of the radial return of points of trial
        equivalent stresses ``eq`` (see the module), and ``a = d dp / d sigma_tr``."""
        flow, g3, kappa = self.flow, 3.0 * self.shear, self.flow.heating
        quasi = not dt > 0.0

        def residual(x):
            temp = base + kappa * (eq - g3 * x) * x
            s, sp, sr, st = flow.flow(p0 + x, None if quasi else x / dt, temp)
            slope = g3 + sp + (0.0 if quasi else sr / dt) + st * kappa * (eq - 2.0 * g3 * x)
            return eq - g3 * x - s, slope, st

        lo = np.zeros_like(eq)
        hi = eq / g3
        r0 = eq - flow.flow(p0, None if quasi else np.zeros_like(eq), base)[0]
        x = np.clip(r0 / g3, 0.0, hi)  # the upper bound of a flow stress that grows
        tol = 1e-13 * eq
        for _ in range(_ITERATIONS):
            r, slope, _ = residual(x)
            lo = np.where(r > 0.0, x, lo)
            hi = np.where(r <= 0.0, x, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                step = r / slope
            nxt = x + step
            bad = ~np.isfinite(nxt) | (nxt <= lo) | (nxt >= hi)
            nxt = np.where(bad, 0.5 * (lo + hi), nxt)
            done = (np.abs(r) <= tol) | (hi - lo <= 1e-15 * np.maximum(hi, 1e-300))
            x = np.where(done, x, nxt)
            if done.all():
                break
        else:  # pragma: no cover - a bracket halves at each failed step
            raise FloatingPointError("flow_stress: the radial return did not converge")
        _, slope, st = residual(x)
        a = (1.0 - kappa * x * st) / slope
        return x, a
