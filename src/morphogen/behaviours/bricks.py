"""Behaviours assembled from bricks: elasticities, criteria, flows, isotropic and kinematic
hardenings, Kelvin units and dashpots, put together in branches (Besson, Cailletaud,
Chaboche, Forest & Blétry 2010, *Non-linear mechanics of materials*; Lemaitre & Chaboche
1990; Chaboche 2008).

A :class:`Behaviour` is a sum of branches in parallel, which see the same strain and whose
stresses add. A :class:`Chain` is an elasticity in series with inelastic
:class:`Mechanism` s and :class:`Kelvin` units; a :class:`Dashpot` branch gives a stress
proportional to the strain rate. A mechanism has a criterion (:class:`Mises`,
:class:`Hill`, :class:`DruckerPrager`), an initial size ``yield_stress`` (R0), isotropic
terms (:class:`Linear`, :class:`Voce`, :class:`Power`, :class:`Table`), kinematic terms
(:class:`Prager`, :class:`ArmstrongFrederick`, :class:`OhnoWang`,
:class:`BurletCailletaud`, with an optional static recovery, and
:class:`EvolvingRecovery`) and a flow (:class:`Plastic`, :class:`Norton`, :class:`Garofalo`,
:class:`DoubleNorton`, :class:`NortonExp`, :class:`StrainHardening`,
:class:`DragHardening`)::

    f = J(sigma - X) - R0 - R(p),    deps_p = dp n,    n = df/dsigma,
    dp/dt = phi(f)   (viscous flows),   f = 0 while it flows (plasticity).

Several mechanisms of a chain flow each with their own criterion and multiplier, their
strains adding up: the multi-mechanism models of Cailletaud & Saï (1995) with two
criteria (2M2C). Every assembly is integrated by the same compiled kernels
(:mod:`morphogen.behaviours.engine`), at the points of every solver and at material
points; the rheological formulas of :mod:`morphogen.behaviours.rheology` (springs,
dashpots and sliders in series and in parallel) compile into these bricks.

Units: stresses in those of the moduli, times in those of the paths. The parameters of
the Kelvin units and of the dashpots (a modulus, a viscosity) are those of the
one-dimensional rheological models: their three-dimensional forms have a Poisson's ratio
of their own (deviatoric by default), and meet the one-dimensional models under a
uniaxial stress.
"""

from __future__ import annotations

import math
from dataclasses import MISSING, dataclass, field, fields, replace
from typing import ClassVar

import numpy as np

from morphogen._utils import as_number, as_numbers, read_options
from morphogen.behaviours import engine as eng

# -- elasticities ----------------------------------------------------------------------


@dataclass(frozen=True)
class Isotropic:
    """Isotropic elasticity: Young's modulus and Poisson's ratio."""

    young: float
    poisson: float = 0.3

    PARAMS = ("young", "poisson")
    SYMBOLS: ClassVar[dict] = {"young": "E", "poisson": "nu"}

    def __post_init__(self):
        if not (self.young > 0):
            raise ValueError(f"elasticity: a positive Young's modulus, got {self.young!r}")
        if not (-1.0 < self.poisson < 0.5):
            raise ValueError(f"elasticity: a Poisson's ratio in (-1, 0.5), got {self.poisson!r}")

    def stiffness(self) -> np.ndarray:
        """The 6 x 6 stiffness, on the strains of engineering shears."""
        e, nu = float(self.young), float(self.poisson)
        lam = e * nu / ((1 + nu) * (1 - 2 * nu))
        mu = e / (2 * (1 + nu))
        c = np.zeros((6, 6))
        c[:3, :3] = lam
        c[[0, 1, 2], [0, 1, 2]] = lam + 2 * mu
        c[[3, 4, 5], [3, 4, 5]] = mu
        return c

    def to_config(self) -> dict:
        return {"young": self.young, "poisson": self.poisson}


@dataclass(frozen=True)
class Cubic:
    """Cubic elasticity in the axes of the sample: ``C11``, ``C12``, ``C44``."""

    c11: float
    c12: float
    c44: float

    PARAMS = ("c11", "c12", "c44")
    SYMBOLS: ClassVar[dict] = {"c11": "C11", "c12": "C12", "c44": "C44"}

    def stiffness(self) -> np.ndarray:
        c = np.zeros((6, 6))
        c[:3, :3] = self.c12
        c[[0, 1, 2], [0, 1, 2]] = self.c11
        c[[3, 4, 5], [3, 4, 5]] = self.c44
        if np.any(np.linalg.eigvalsh(c) <= 0):
            raise ValueError("cubic elasticity: the stiffness is not positive definite")
        return c

    def to_config(self) -> dict:
        return {"cubic": [self.c11, self.c12, self.c44]}


@dataclass(frozen=True)
class Anisotropic:
    """Any elasticity: its 6 x 6 stiffness, Voigt order (11, 22, 33, 23, 31, 12), on the
    strains of engineering shears."""

    stiffness_matrix: tuple

    PARAMS = ()
    SYMBOLS: ClassVar[dict] = {}

    def __post_init__(self):
        c = np.asarray(self.stiffness_matrix, dtype=float)
        if c.shape != (6, 6) or not np.allclose(c, c.T):
            raise ValueError("elasticity: a symmetric 6 x 6 stiffness")
        if np.any(np.linalg.eigvalsh(c) <= 0):
            raise ValueError("elasticity: the stiffness is not positive definite")
        object.__setattr__(self, "stiffness_matrix", tuple(map(tuple, c.tolist())))

    def stiffness(self) -> np.ndarray:
        return np.array(self.stiffness_matrix, dtype=float)

    def to_config(self) -> dict:
        return {"stiffness": [list(row) for row in self.stiffness_matrix]}


@dataclass(frozen=True)
class ShearBulk:
    """Isotropic elasticity by its shear and bulk moduli, ``sigma = 2 G e + K tr(eps) 1``
    (``e`` the deviator of the strain), one of which may be zero: a spring of the deviator
    alone or of the volume alone: the branches of a generalized Maxwell model, one per term
    of its Prony series (:func:`morphogen.behaviours.rheology.prony`)."""

    shear: float
    bulk: float

    PARAMS = ("shear", "bulk")
    SYMBOLS: ClassVar[dict] = {"shear": "G", "bulk": "Kv"}

    def __post_init__(self):
        if not (self.shear >= 0 and self.bulk >= 0 and self.shear + self.bulk > 0):
            raise ValueError("elasticity: non-negative shear and bulk moduli, not both zero")

    def stiffness(self) -> np.ndarray:
        g, k = float(self.shear), float(self.bulk)
        c = np.zeros((6, 6))
        c[:3, :3] = k - 2.0 * g / 3.0
        c[[0, 1, 2], [0, 1, 2]] += 2.0 * g
        c[[3, 4, 5], [3, 4, 5]] = g
        return c

    @property
    def young(self) -> float:
        """The Young's modulus of the spring that draws it (``3 G`` or ``3 K`` alone)."""
        g, k = self.shear, self.bulk
        return 9 * k * g / (3 * k + g) if g > 0 and k > 0 else 3.0 * (g + k)

    def to_config(self) -> dict:
        return {"shear": self.shear, "bulk": self.bulk}


def _number(spec: dict, key: str, what: str, default=None) -> float:
    """A number of a brick, or its default where it is empty."""
    value = spec.get(key)
    return as_number(default if value is None else value, f"{what}.{key}")


def elasticity_from_config(spec):
    """An elasticity from ``{young, poisson}``, ``{shear, bulk}``, ``{cubic: [c11, c12,
    c44]}`` or ``{stiffness: 6 x 6}``."""
    if isinstance(spec, (Isotropic, ShearBulk, Cubic, Anisotropic)):
        return spec
    if not isinstance(spec, dict):
        raise ValueError("elasticity: a mapping {young, poisson}, {shear, bulk}, {cubic: [...]} "
                         "or {stiffness}")  # fmt: skip
    if "shear" in spec or "bulk" in spec:
        if set(spec) - {"shear", "bulk"}:
            raise ValueError(f"elasticity: shear and bulk, got {sorted(spec)}")
        return ShearBulk(*(_number(spec, key, "elasticity", 0.0) for key in ("shear", "bulk")))
    if "cubic" in spec:
        constants = as_numbers(spec["cubic"], "elasticity.cubic")
        if constants.shape != (3,):
            raise ValueError(f"elasticity.cubic: C11, C12 and C44, got {spec['cubic']!r}")
        return Cubic(*constants.tolist())
    if "stiffness" in spec:
        return Anisotropic(as_numbers(spec["stiffness"], "elasticity.stiffness"))
    unknown = set(spec) - {"young", "poisson"}
    if unknown or "young" not in spec:
        raise ValueError(f"elasticity: young and poisson, got {sorted(spec)}")
    return Isotropic(_number(spec, "young", "elasticity"),
                     _number(spec, "poisson", "elasticity", 0.3))  # fmt: skip


# -- criteria ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Mises:
    """The von Mises criterion ``J(sigma - X) = sqrt(3/2 s : s)``."""

    PARAMS = ()
    SYMBOLS: ClassVar[dict] = {}
    CODE = eng.MISES
    KEY = "mises"

    def slots(self) -> list[float]:
        return [0.0] * 6


@dataclass(frozen=True)
class Hill:
    """Hill's criterion ``sqrt(3/2 s : M : s)`` of the deviator ``s`` of ``sigma - X``, ``M``
    diagonal with the coefficients of the components 11, 22, 33, 12, 23, 31; von Mises
    when they are all 1."""

    h11: float = 1.0
    h22: float = 1.0
    h33: float = 1.0
    h12: float = 1.0
    h23: float = 1.0
    h31: float = 1.0

    PARAMS = ("h11", "h22", "h33", "h12", "h23", "h31")
    SYMBOLS: ClassVar[dict] = {k: k for k in ("h11", "h22", "h33", "h12", "h23", "h31")}
    CODE = eng.HILL
    KEY = "hill"

    def slots(self) -> list[float]:  # the Voigt order of the kernels: 11, 22, 33, 23, 31, 12
        return [self.h11, self.h22, self.h33, self.h23, self.h31, self.h12]


@dataclass(frozen=True)
class DruckerPrager:
    """The criterion of Drucker and Prager, ``J(sigma - X) + alpha tr(sigma)``: the yield
    stress falls with the mean stress; the inelastic strain dilates by ``dilatancy`` (that
    of the associated flow, ``alpha``, by default)."""

    alpha: float
    dilatancy: float | None = None

    PARAMS = ("alpha", "dilatancy")
    SYMBOLS: ClassVar[dict] = {"alpha": "alpha", "dilatancy": "beta"}
    CODE = eng.DRUCKER_PRAGER
    KEY = "drucker_prager"

    def __post_init__(self):
        if self.dilatancy is None:
            object.__setattr__(self, "dilatancy", float(self.alpha))

    def slots(self) -> list[float]:
        return [self.alpha, self.dilatancy, 0.0, 0.0, 0.0, 0.0]


CRITERIA = {c.KEY: c for c in (Mises, Hill, DruckerPrager)}


# -- flows -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plastic:
    """Rate-independent plasticity: the criterion stays at ``f = R0 + R(p)`` while it
    flows (the consistency condition)."""

    PARAMS = ()
    SYMBOLS: ClassVar[dict] = {}
    CODE = eng.PLASTIC
    KEY = "plastic"

    def slots(self) -> list[float]:
        return [0.0] * 6

    @property
    def viscous(self) -> bool:
        return False


@dataclass(frozen=True)
class Norton:
    """Norton's flow ``dp/dt = <f / K>^n``."""

    K: float
    n: float

    PARAMS = ("K", "n")
    SYMBOLS: ClassVar[dict] = {"K": "K", "n": "n"}
    CODE = eng.NORTON
    KEY = "norton"

    def __post_init__(self):
        if not (self.K > 0 and self.n > 0):
            raise ValueError("norton: K > 0 and n > 0")

    def slots(self) -> list[float]:
        return [self.K, self.n, 0.0, 0.0, 0.0, 0.0]

    @property
    def viscous(self) -> bool:
        return True


@dataclass(frozen=True)
class Garofalo:
    """The hyperbolic sine flow of Garofalo (1963), ``dp/dt = rate sinh((<f> / K)^q)^n``:
    Norton's at low stresses, exponential at high ones; with the exponent ``q`` of the
    stress, the law of Sellars & Tegart (1972) for ``n = 1``."""

    K: float
    n: float = 1.0
    rate: float = 1.0
    q: float = 1.0

    PARAMS = ("K", "n", "rate", "q")
    SYMBOLS: ClassVar[dict] = {"K": "K", "n": "n", "rate": "rate0", "q": "q"}
    CODE = eng.GAROFALO
    KEY = "garofalo"

    def __post_init__(self):
        if not (self.K > 0 and self.n > 0 and self.rate > 0 and self.q > 0):
            raise ValueError("garofalo: K, n, rate and q positive")

    def slots(self) -> list[float]:
        return [self.K, self.n, self.rate, self.q, 0.0, 0.0]

    @property
    def viscous(self) -> bool:
        return True


@dataclass(frozen=True)
class DoubleNorton:
    """Two Norton flows in parallel, ``dp/dt = <f / K1>^n1 + <f / K2>^n2``: two regimes of
    creep."""

    K1: float
    n1: float
    K2: float
    n2: float

    PARAMS = ("K1", "n1", "K2", "n2")
    SYMBOLS: ClassVar[dict] = {"K1": "K1", "n1": "n1", "K2": "K2", "n2": "n2"}
    CODE = eng.DOUBLE_NORTON
    KEY = "double_norton"

    def __post_init__(self):
        if not all(v > 0 for v in (self.K1, self.n1, self.K2, self.n2)):
            raise ValueError("double_norton: positive K1, n1, K2, n2")

    def slots(self) -> list[float]:
        return [self.K1, self.n1, self.K2, self.n2, 0.0, 0.0]

    @property
    def viscous(self) -> bool:
        return True


@dataclass(frozen=True)
class NortonExp:
    """The exponential flow of Lemaitre & Chaboche (1990), ``dp/dt = <f / K>^n exp(alpha <f /
    K>^(n + 1))``: Norton's, with a saturation of the rate sensitivity at high stresses."""

    K: float
    n: float
    alpha: float

    PARAMS = ("K", "n", "alpha")
    SYMBOLS: ClassVar[dict] = {"K": "K", "n": "n", "alpha": "alpha_v"}
    CODE = eng.NORTON_EXP
    KEY = "norton_exp"

    def __post_init__(self):
        if not (self.K > 0 and self.n > 0 and self.alpha >= 0):
            raise ValueError("norton_exp: K > 0, n > 0, alpha >= 0")

    def slots(self) -> list[float]:
        return [self.K, self.n, self.alpha, 0.0, 0.0, 0.0]

    @property
    def viscous(self) -> bool:
        return True


@dataclass(frozen=True)
class StrainHardening:
    """A creep flow that hardens with the strain, ``dp/dt = <f / K>^n (p + v0)^m`` (``m <
    0``: primary creep)."""

    K: float
    n: float
    m: float
    v0: float

    PARAMS = ("K", "n", "m", "v0")
    SYMBOLS: ClassVar[dict] = {"K": "K", "n": "n", "m": "m", "v0": "v0"}
    CODE = eng.STRAIN_HARDENING
    KEY = "strain_hardening"

    def __post_init__(self):
        if not (self.K > 0 and self.n > 0 and self.v0 > 0 and math.isfinite(self.m)):
            raise ValueError("strain_hardening: K > 0, n > 0, v0 > 0 and a finite m")

    def slots(self) -> list[float]:
        return [self.K, self.n, self.m, self.v0, 0.0, 0.0]

    @property
    def viscous(self) -> bool:
        return True


@dataclass(frozen=True)
class DragHardening:
    """The exponential flow of :class:`NortonExp` with a drag stress that hardens (or
    softens) with the strain, ``dp/dt = <f / K>^n exp(alpha <f / K>^(n + 1))``, ``K = K0 + Q
    (1 - exp(-b p))`` (Lemaitre & Chaboche 1990: the isotropic hardening of the viscous
    stress); Norton's flow of a hardening drag stress for ``alpha = 0``."""

    K0: float
    Q: float
    b: float
    n: float
    alpha: float = 0.0

    PARAMS = ("K0", "Q", "b", "n", "alpha")
    SYMBOLS: ClassVar[dict] = {"K0": "K0", "Q": "QK", "b": "bK", "n": "n", "alpha": "alpha_v"}
    CODE = eng.DRAG_HARDENING
    KEY = "drag_hardening"

    def __post_init__(self):
        if not (self.K0 > 0 and self.K0 + self.Q > 0 and self.b >= 0 and self.n > 0
                and self.alpha >= 0):  # fmt: skip
            raise ValueError("drag_hardening: K0 > 0, K0 + Q > 0, b >= 0, n > 0, alpha >= 0")

    def slots(self) -> list[float]:
        return [self.K0, self.Q, self.b, self.n, self.alpha, 0.0]

    @property
    def viscous(self) -> bool:
        return True


FLOWS = {f.KEY: f for f in (Plastic, Norton, Garofalo, DoubleNorton, NortonExp, StrainHardening,
                            DragHardening)}  # fmt: skip


# -- isotropic hardening -----------------------------------------------------------------


@dataclass(frozen=True)
class Linear:
    """Linear isotropic hardening ``R = H p``."""

    H: float

    PARAMS = ("H",)
    SYMBOLS: ClassVar[dict] = {"H": "H"}
    CODE = eng.LINEAR
    KEY = "linear"

    def __post_init__(self):
        if not math.isfinite(self.H):
            raise ValueError("linear: a finite H")

    def slots(self) -> list[float]:
        return [self.H]


@dataclass(frozen=True)
class Voce:
    """Voce's saturating hardening ``R = Q (1 - exp(-b p))`` (Q < 0: softening)."""

    Q: float
    b: float

    PARAMS = ("Q", "b")
    SYMBOLS: ClassVar[dict] = {"Q": "Q", "b": "b"}
    CODE = eng.VOCE
    KEY = "voce"

    def __post_init__(self):
        if not (self.b > 0 and math.isfinite(self.Q)):
            raise ValueError("voce: b > 0 and a finite Q")

    def slots(self) -> list[float]:
        return [self.Q, self.b]


@dataclass(frozen=True)
class Power:
    """The power law of Swift, ``R = K ((e0 + p)^n - e0^n)``; Ludwik's ``K p^n`` for a small
    ``e0`` (which keeps a finite slope at the onset of the flow)."""

    K: float
    n: float
    e0: float = 1e-4

    PARAMS = ("K", "n", "e0")
    SYMBOLS: ClassVar[dict] = {"K": "Kh", "n": "nh", "e0": "e0"}
    CODE = eng.POWER
    KEY = "power"

    def __post_init__(self):
        if not (self.K >= 0 and self.n > 0 and self.e0 > 0):
            raise ValueError("power: K >= 0, n > 0 and e0 > 0")

    def slots(self) -> list[float]:
        return [self.K, self.n, self.e0]


@dataclass(frozen=True)
class Table:
    """A tabulated hardening: points ``(p, R)``, increasing in ``p`` from ``p = 0``, joined
    by straight lines, and constant after the last one (it saturates: the hardening
    measured, not extrapolated)."""

    points: tuple

    PARAMS = ()
    SYMBOLS: ClassVar[dict] = {}
    CODE = eng.TABLE
    KEY = "table"

    def __post_init__(self):
        pts = np.asarray(self.points, dtype=float).reshape(-1, 2)
        if len(pts) < 2 or np.any(np.diff(pts[:, 0]) <= 0) or pts[0, 0] != 0.0:
            raise ValueError("table: at least two points (p, R), p increasing from 0")
        object.__setattr__(self, "points", tuple(map(tuple, pts.tolist())))

    def slots(self) -> list[float]:
        return [v for pair in self.points for v in pair]


ISOTROPIC = {t.KEY: t for t in (Linear, Voce, Power, Table)}


# -- kinematic hardening -----------------------------------------------------------------


@dataclass(frozen=True)
class ArmstrongFrederick:
    """A backstress of Armstrong & Frederick (1966), ``dX = 2/3 C deps_p - D X dp``, saturating
    at ``C / D`` in tension; with a static recovery ``- C (J(X) / M)^m X / J(X) dt`` when
    ``M > 0`` (Chaboche 1989: the backstrain ``alpha``, ``X = 2/3 C alpha``, recovers at
    the rate ``3/2 (J(X) / M)^m X / J(X)``; his ``beta J(X)^(m - 1) X`` with ``beta = C /
    M^m``)."""

    C: float
    D: float
    M: float = 0.0
    m: float = 1.0

    PARAMS = ("C", "D", "M", "m")
    SYMBOLS: ClassVar[dict] = {"C": "C", "D": "D", "M": "M", "m": "mr"}
    CODE = eng.ARMSTRONG_FREDERICK
    KEY = "armstrong_frederick"

    def __post_init__(self):
        if not (self.C >= 0 and self.D >= 0 and self.M >= 0 and self.m >= 1):
            raise ValueError(f"{self.KEY}: C >= 0, D >= 0, M >= 0 and m >= 1")

    def slots(self) -> list[float]:
        return [self.C, self.D, 0.0, 0.0, self.M, self.m]


@dataclass(frozen=True)
class Prager(ArmstrongFrederick):
    """Prager's linear backstress, ``dX = 2/3 C deps_p``."""

    D: float = 0.0

    PARAMS = ("C", "M", "m")
    KEY = "prager"


@dataclass(frozen=True)
class OhnoWang:
    """A backstress whose dynamic recovery grows as a power of its size (after Ohno & Wang
    1993): ``dX = 2/3 C deps_p - D (J(X) / (C / D))^m X dp``, which ratchets less than
    Armstrong and Frederick's as ``m`` grows."""

    C: float
    D: float
    m: float
    M: float = 0.0
    mr: float = 1.0

    PARAMS = ("C", "D", "m", "M", "mr")
    SYMBOLS: ClassVar[dict] = {"C": "C", "D": "D", "m": "mw", "M": "M", "mr": "mr"}
    CODE = eng.OHNO_WANG
    KEY = "ohno_wang"

    def __post_init__(self):
        if not (self.C > 0 and self.D > 0 and self.m >= 0 and self.M >= 0 and self.mr >= 1):
            raise ValueError("ohno_wang: C > 0, D > 0, m >= 0")

    def slots(self) -> list[float]:
        return [self.C, self.D, self.m, 0.0, self.M, self.mr]


@dataclass(frozen=True)
class BurletCailletaud:
    """A backstress of Burlet & Cailletaud (1986), whose recovery acts along the normal:
    ``dX = 2/3 C deps_p - D (eta X + (1 - eta) 2/3 (X : n) n) dp`` (Armstrong-Frederick for
    ``eta = 1``)."""

    C: float
    D: float
    eta: float
    M: float = 0.0
    mr: float = 1.0

    PARAMS = ("C", "D", "eta", "M", "mr")
    SYMBOLS: ClassVar[dict] = {"C": "C", "D": "D", "eta": "eta", "M": "M", "mr": "mr"}
    CODE = eng.BURLET_CAILLETAUD
    KEY = "burlet_cailletaud"

    def __post_init__(self):
        if not (self.C >= 0 and self.D >= 0 and 0.0 <= self.eta <= 1.0):
            raise ValueError("burlet_cailletaud: C >= 0, D >= 0, 0 <= eta <= 1")

    def slots(self) -> list[float]:
        return [self.C, self.D, self.eta, 0.0, self.M, self.mr]


@dataclass(frozen=True)
class EvolvingRecovery:
    """A backstress of Armstrong & Frederick whose dynamic recovery changes with the
    cumulated strain, ``dX = 2/3 C deps_p - phi(p) D X dp``, ``phi(p) = phi_inf + (1 -
    phi_inf) exp(-omega p)``: from ``D`` to ``phi_inf D`` at the rate ``omega`` (the cyclic
    hardening or softening of the backstress, Chaboche 1989, 2008)."""

    C: float
    D: float
    phi_inf: float
    omega: float

    PARAMS = ("C", "D", "phi_inf", "omega")
    SYMBOLS: ClassVar[dict] = {"C": "C", "D": "D", "phi_inf": "phi_inf", "omega": "omega"}
    CODE = eng.EVOLVING_RECOVERY
    KEY = "evolving_recovery"

    def __post_init__(self):
        if not (self.C >= 0 and self.D >= 0 and self.phi_inf >= 0 and self.omega >= 0):
            raise ValueError("evolving_recovery: C, D, phi_inf and omega non-negative")

    def slots(self) -> list[float]:
        return [self.C, self.D, self.phi_inf, self.omega, 0.0, 1.0]


KINEMATIC = {k.KEY: k for k in (Prager, ArmstrongFrederick, OhnoWang, BurletCailletaud,
                                EvolvingRecovery)}  # fmt: skip

# -- mechanisms, units and branches -------------------------------------------------------


@dataclass(frozen=True)
class Mechanism:
    """An inelastic mechanism: its criterion, initial size ``yield_stress`` (R0), isotropic
    and kinematic terms and flow."""

    yield_stress: float = 0.0
    criterion: object = field(default_factory=Mises)
    flow: object = field(default_factory=Plastic)
    isotropic: tuple = ()
    kinematic: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "isotropic", tuple(self.isotropic))
        object.__setattr__(self, "kinematic", tuple(self.kinematic))
        if not (math.isfinite(self.yield_stress) and self.yield_stress >= 0):
            raise ValueError("mechanism: a non-negative yield stress R0")
        if not self.flow.viscous and self.yield_stress == 0 and not self.isotropic:
            raise ValueError(
                "mechanism: rate-independent plasticity needs a yield stress (R0 > 0) or an "
                "isotropic hardening"
            )

    def to_config(self) -> dict:
        out: dict = {"yield": self.yield_stress}
        out["criterion"] = _brick_config(self.criterion)
        out["flow"] = _brick_config(self.flow)
        if self.isotropic:
            out["isotropic"] = [_brick_config(t) for t in self.isotropic]
        if self.kinematic:
            out["kinematic"] = [_brick_config(t) for t in self.kinematic]
        return out


@dataclass(frozen=True)
class Kelvin:
    """A Kelvin unit in series: a spring and a dashpot in parallel, ``eta deps_v/dt = sigma -
    E eps_v`` in one dimension (a delayed, recoverable strain); with ``young = 0``, a dashpot
    in series (a linear viscous flow). In three dimensions ``eta deps_v/dt = S sigma - E
    eps_v``, ``S`` the compliance of a unit modulus and of Poisson's ratio ``poisson``: the
    default 0.5 makes the unit deviatoric (no change of volume)."""

    young: float
    viscosity: float
    poisson: float = 0.5

    PARAMS = ("young", "viscosity")
    SYMBOLS: ClassVar[dict] = {"young": "Ek", "viscosity": "etak"}

    def __post_init__(self):
        if not (self.young >= 0 and self.viscosity > 0):
            raise ValueError("kelvin: a non-negative modulus and a positive viscosity")
        if not (-1.0 < self.poisson <= 0.5):
            raise ValueError("kelvin: a Poisson's ratio in (-1, 0.5]")

    @property
    def delay(self) -> float:
        """The delay time ``eta / E`` (infinite for a dashpot in series)."""
        return self.viscosity / self.young if self.young > 0 else math.inf

    def to_config(self) -> dict:
        out = {"young": self.young, "viscosity": self.viscosity}
        if self.poisson != 0.5:
            out["poisson"] = self.poisson
        return out


@dataclass(frozen=True)
class Chain:
    """A branch: an elasticity in series with mechanisms and Kelvin units."""

    elasticity: object
    mechanisms: tuple = ()
    kelvin: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "elasticity", elasticity_from_config(self.elasticity))
        object.__setattr__(self, "mechanisms", tuple(self.mechanisms))
        object.__setattr__(self, "kelvin", tuple(self.kelvin))

    def to_config(self) -> dict:
        out = {"elasticity": self.elasticity.to_config()}
        if self.mechanisms:
            out["mechanisms"] = [m.to_config() for m in self.mechanisms]
        if self.kelvin:
            out["kelvin"] = [k.to_config() for k in self.kelvin]
        return out


@dataclass(frozen=True)
class Dashpot:
    """A branch of a dashpot in parallel with the others: ``sigma = eta deps/dt`` in one
    dimension. In three dimensions, an isotropic viscous stress of Poisson's ratio
    ``poisson`` (shear viscosity ``eta / (2 (1 + nu))``, bulk viscosity ``eta / (3 (1 - 2
    nu))``), or by default (``None``) a deviatoric one (shear viscosity ``eta / 3``, no
    bulk viscosity)."""

    viscosity: float
    poisson: float | None = None

    PARAMS = ("viscosity",)
    SYMBOLS: ClassVar[dict] = {"viscosity": "eta"}

    def __post_init__(self):
        if not (self.viscosity > 0):
            raise ValueError("dashpot: a positive viscosity")
        if self.poisson is not None and not (-1.0 < self.poisson < 0.5):
            raise ValueError("dashpot: a Poisson's ratio in (-1, 0.5), or none (deviatoric)")

    def viscosities(self) -> tuple[float, float]:
        """The shear and bulk viscosities."""
        if self.poisson is None:
            return self.viscosity / 3.0, 0.0
        nu = self.poisson
        return self.viscosity / (2.0 * (1.0 + nu)), self.viscosity / (3.0 * (1.0 - 2.0 * nu))

    def to_config(self) -> dict:
        out: dict = {"viscosity": self.viscosity}
        if self.poisson is not None:
            out["poisson"] = self.poisson
        return {"dashpot": out}


def _brick_config(brick):
    """``key`` or ``{key: {parameters}}`` of a criterion, flow or hardening term: the
    parameters at their defaults left out."""
    if isinstance(brick, Table):
        return {brick.KEY: {"points": [list(p) for p in brick.points]}}
    values = {}
    for f in fields(brick):
        value = getattr(brick, f.name)
        if f.default is not MISSING and f.default is not None and value == f.default:
            continue  # a default: an optional brick left off (a static recovery...)
        values[f.name] = value
    if isinstance(brick, DruckerPrager) and brick.dilatancy == brick.alpha:
        values.pop("dilatancy", None)
    if not values:
        return brick.KEY
    return {brick.KEY: values}


def _brick_from_config(spec, catalogue: dict, what: str):
    """A brick of ``catalogue`` from ``key`` or ``{key: {parameters}}``."""
    if not isinstance(spec, (str, dict)):
        if isinstance(spec, tuple(catalogue.values())):
            return spec
        raise ValueError(f"{what}: a name or a mapping {{name: {{parameters}}}}")
    if isinstance(spec, str):
        key, values = spec, {}
    else:
        if len(spec) != 1:
            raise ValueError(f"{what}: one key among {', '.join(catalogue)}, got {sorted(spec)}")
        key, values = next(iter(spec.items()))
        values = values or {}
    if key not in catalogue:
        raise ValueError(f"{what}: {key!r} is not one of {', '.join(catalogue)}")
    if key == "table":
        points = values.get("points") if isinstance(values, dict) else values
        return Table(as_numbers(points, f"{what}.table"))
    values = read_options(f"{what}.{key}", values, catalogue[key])
    return catalogue[key](**{k: v if v is None else as_number(v, f"{what}.{key}.{k}")
                             for k, v in values.items()})  # fmt: skip


def mechanism_from_config(spec) -> Mechanism:
    if isinstance(spec, Mechanism):
        return spec
    if not isinstance(spec, dict):
        raise ValueError(f"mechanism: a mapping, got {spec!r}")
    allowed = {"yield", "criterion", "flow", "isotropic", "kinematic"}
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"mechanism: unknown keys {sorted(unknown)}; allowed {sorted(allowed)}")
    iso = spec.get("isotropic") or []
    kin = spec.get("kinematic") or []
    iso = [iso] if isinstance(iso, (str, dict)) else iso
    kin = [kin] if isinstance(kin, (str, dict)) else kin
    return Mechanism(
        yield_stress=_number(spec, "yield", "mechanism", 0.0),
        criterion=_brick_from_config(spec.get("criterion", "mises"), CRITERIA, "criterion"),
        flow=_brick_from_config(spec.get("flow", "plastic"), FLOWS, "flow"),
        isotropic=tuple(_brick_from_config(t, ISOTROPIC, "isotropic") for t in iso),
        kinematic=tuple(_brick_from_config(t, KINEMATIC, "kinematic") for t in kin),
    )


def _kelvin_from_config(spec) -> Kelvin:
    if isinstance(spec, Kelvin):
        return spec
    if not isinstance(spec, dict):
        raise ValueError(f"kelvin: a mapping, got {spec!r}")
    unknown = set(spec) - {"young", "viscosity", "poisson"}
    if unknown or "viscosity" not in spec:
        raise ValueError(f"kelvin: young, viscosity and poisson, got {sorted(spec)}")
    return Kelvin(_number(spec, "young", "kelvin", 0.0), _number(spec, "viscosity", "kelvin"),
                  _number(spec, "poisson", "kelvin", 0.5))  # fmt: skip


def _listed(spec: dict, key: str) -> list:
    """The bricks of a list of a branch."""
    items = spec.get(key) or []
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{key}: a list, got {items!r}")
    return items


def _branch_from_config(spec):
    if isinstance(spec, (Chain, Dashpot)):
        return spec
    if not isinstance(spec, dict):
        raise ValueError(f"branch: a mapping, got {spec!r}")
    if "dashpot" in spec:
        d = spec["dashpot"]
        d = {"viscosity": d} if not isinstance(d, dict) else d
        unknown = set(d) - {"viscosity", "poisson"}
        if unknown or "viscosity" not in d:
            raise ValueError(f"dashpot: viscosity and poisson, got {sorted(d)}")
        nu = None if d.get("poisson") is None else _number(d, "poisson", "dashpot")
        return Dashpot(_number(d, "viscosity", "dashpot"), nu)
    allowed = {"elasticity", "mechanisms", "kelvin"}
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"branch: unknown keys {sorted(unknown)}; allowed {sorted(allowed)}")
    if "elasticity" not in spec:
        raise ValueError("branch: an elasticity (a chain) or a dashpot")
    return Chain(
        elasticity_from_config(spec["elasticity"]),
        tuple(mechanism_from_config(m) for m in _listed(spec, "mechanisms")),
        tuple(_kelvin_from_config(k) for k in _listed(spec, "kelvin")),
    )


# -- the behaviour --------------------------------------------------------------------------


@dataclass(frozen=True)
class Compiled:
    """The tables of a behaviour for the kernels (:mod:`morphogen.behaviours.engine`)."""

    ibr: np.ndarray
    ime: np.ndarray
    iiso: np.ndarray
    ikin: np.ndarray
    ikv: np.ndarray
    par: np.ndarray
    n_state: int
    #: the state slots of the mechanisms (their strain, then p), of the backstresses and of
    #: the Kelvin strains, by name
    slots: dict


def _table(rows: list, cols: int) -> np.ndarray:
    return np.array(rows, dtype=np.int64).reshape(-1, cols)


@dataclass(frozen=True)
class Behaviour:
    """A behaviour assembled from bricks: branches in parallel (:class:`Chain`,
    :class:`Dashpot`) and the thermal ``expansion`` (per unit change of temperature)."""

    branches: tuple
    expansion: float = 0.0
    name: str = ""

    def __post_init__(self):
        branches = tuple(_branch_from_config(b) for b in self.branches)
        if not branches:
            raise ValueError("behaviour: at least one branch")
        if not any(isinstance(b, Chain) for b in branches):
            raise ValueError("behaviour: at least one chain (an elasticity)")
        object.__setattr__(self, "branches", branches)
        object.__setattr__(self, "expansion", float(self.expansion))

    # -- construction ------------------------------------------------------------------

    @classmethod
    def chain(cls, elasticity, mechanisms=(), kelvin=(), *, expansion: float = 0.0,
              name: str = "") -> Behaviour:  # fmt: skip
        """A behaviour of one chain."""
        return cls((Chain(elasticity, tuple(mechanisms), tuple(kelvin)),), expansion, name)

    @classmethod
    def from_formula(cls, formula: str, *, poisson: float = 0.3, name: str = "") -> Behaviour:
        """A behaviour from a rheological formula of springs, dashpots and sliders
        (:mod:`morphogen.behaviours.rheology`): ``Behaviour.from_formula("spring(200e3) -
        (slider(250) | spring(2e3))")``, its elasticities of Poisson's ratio ``poisson``."""
        from morphogen.behaviours.rheology import behaviour

        return behaviour(formula, poisson=poisson, name=name)

    @classmethod
    def from_config(cls, spec) -> Behaviour:
        """A behaviour from its configuration: the mapping of its first chain
        (``elasticity``, ``mechanisms``, ``kelvin``) with ``branches`` (the others in
        parallel: chains, or ``{dashpot: {viscosity, poisson}}``), ``expansion`` and ``name``;
        or ``{rheology: "spring(200e3) - slider(250)", poisson: 0.3}``, a rheological
        formula (:func:`morphogen.behaviours.rheology.parse`)."""
        if isinstance(spec, Behaviour):
            return spec
        if isinstance(spec, str):
            from morphogen.behaviours.rheology import behaviour

            return behaviour(spec)
        if not isinstance(spec, dict):
            raise ValueError("bricks: a mapping or a rheological formula")
        spec = dict(spec)
        if "rheology" in spec:
            from morphogen.behaviours.rheology import behaviour

            extra = set(spec) - {"rheology", "poisson", "expansion", "name"}
            if extra:
                raise ValueError(f"bricks: with a rheology, unknown keys {sorted(extra)}")
            out = behaviour(spec["rheology"], poisson=_number(spec, "poisson", "bricks", 0.3))
            return replace(out, expansion=_number(spec, "expansion", "bricks", 0.0),
                           name=str(spec.get("name", out.name)))  # fmt: skip
        expansion = _number(spec, "expansion", "bricks", 0.0)
        spec.pop("expansion", None)
        name = str(spec.pop("name", ""))
        others = _listed(spec, "branches")
        spec.pop("branches", None)
        first = [_branch_from_config(spec)] if spec else []
        return cls(tuple(first) + tuple(_branch_from_config(b) for b in others), expansion, name)

    def to_config(self) -> dict:
        """The configuration of :meth:`from_config`."""
        first, *others = self.branches
        if isinstance(first, Chain):
            out = first.to_config()
        else:
            out, others = {}, list(self.branches)
        if others:
            out["branches"] = [b.to_config() for b in others]
        if self.expansion:
            out["expansion"] = self.expansion
        if self.name:
            out["name"] = self.name
        return out

    # -- what it holds -------------------------------------------------------------------

    @property
    def chains(self) -> list[Chain]:
        return [b for b in self.branches if isinstance(b, Chain)]

    @property
    def mechanisms(self) -> list[Mechanism]:
        return [m for c in self.chains for m in c.mechanisms]

    @property
    def viscous(self) -> bool:
        """Whether the response depends on the rate (a viscous flow, a Kelvin unit, a
        dashpot or a static recovery)."""
        for b in self.branches:
            if isinstance(b, Dashpot) or b.kelvin:
                return True
            for m in b.mechanisms:
                if m.flow.viscous or any(getattr(k, "M", 0.0) > 0 for k in m.kinematic):
                    return True
        return False

    def stiffness(self) -> np.ndarray:
        """The instantaneous elastic stiffness (6 x 6, engineering shears): that of the
        chains in parallel (the dashpots left out)."""
        return sum(c.elasticity.stiffness() for c in self.chains)

    def elastic_constants(self) -> tuple[float, float]:
        """Young's modulus and Poisson's ratio of the isotropic part of the instantaneous
        stiffness (Voigt's means of its bulk and shear moduli)."""
        c = self.stiffness()
        bulk = (np.trace(c[:3, :3]) + 2.0 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9.0
        shear = (np.trace(c[:3, :3]) - (c[0, 1] + c[0, 2] + c[1, 2]) + 3 * np.trace(c[3:, 3:])) / 15
        young = 9.0 * bulk * shear / (3.0 * bulk + shear)
        poisson = (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear))
        return float(young), float(poisson)

    # -- parameters ----------------------------------------------------------------------

    def _bricks(self):
        """``(prefix, brick)`` of every brick with parameters, in a fixed order, with the
        numbering of the parameters of its kind."""
        multi = len(self.branches) > 1
        out = []
        for bi, b in enumerate(self.branches):
            bp = f"b{bi + 1}." if multi and bi > 0 else ""
            if isinstance(b, Dashpot):
                out.append((bp, "", b))
                continue
            out.append((bp, "", b.elasticity))
            for mi, m in enumerate(b.mechanisms):
                mp = bp + (f"m{mi + 1}." if mi > 0 else "")
                out.append((mp, "", m))
                out.append((mp, "", m.criterion))
                out.append((mp, "", m.flow))
                counts: dict = {}
                for t in m.isotropic:
                    counts[t.KEY] = counts.get(t.KEY, 0) + 1
                seen: dict = {}
                for t in m.isotropic:
                    seen[t.KEY] = seen.get(t.KEY, 0) + 1
                    suffix = str(seen[t.KEY]) if t.KEY == "voce" or counts[t.KEY] > 1 else ""
                    out.append((mp, suffix, t))
                for ki, t in enumerate(m.kinematic):
                    out.append((mp, str(ki + 1), t))
            for ki, k in enumerate(b.kelvin):
                out.append((bp, str(ki + 1), k))
        return out

    def parameters(self) -> dict[str, float]:
        """The numbers of the behaviour by name: ``E``, ``nu`` (or ``C11``...), ``R0``, the
        criterion's (``alpha``, ``h11``...) and the flow's (``K``, ``n``...), the isotropic
        terms' (``H``, ``Q1``, ``b1``, ``Kh``, ``nh``...), the kinematic terms' (``C1``,
        ``D1``...), the Kelvin units' (``Ek1``, ``etak1``); those of a second mechanism of a
        chain start with ``m2.``, those of the second branch with ``b2.``. The expansion is
        ``alpha_th``."""
        out = {}
        for prefix, suffix, brick in self._bricks():
            if isinstance(brick, Mechanism):
                out[prefix + "R0"] = brick.yield_stress
                continue
            for p in brick.PARAMS:
                value = getattr(brick, p)
                if value is None or p in _disabled(brick):
                    continue
                out[prefix + brick.SYMBOLS[p] + suffix] = float(value)
        if self.expansion:
            out["alpha_th"] = self.expansion
        return out

    def parameter_bricks(self) -> dict:
        """``name -> (brick, field)`` of the parameters of :meth:`parameters` (the
        mechanism itself for ``R0``, ``None`` for the expansion)."""
        out = {}
        for prefix, suffix, brick in self._bricks():
            if isinstance(brick, Mechanism):
                out[prefix + "R0"] = (brick, "yield_stress")
                continue
            for p in brick.PARAMS:
                if getattr(brick, p) is None or p in _disabled(brick):
                    continue
                out[prefix + brick.SYMBOLS[p] + suffix] = (brick, p)
        if self.expansion:
            out["alpha_th"] = (None, "expansion")
        return out

    def with_parameters(self, values: dict) -> Behaviour:
        """The same bricks with the numbers of ``values`` (names of :meth:`parameters`)."""
        known = self.parameters()
        unknown = set(values) - set(known) - {"alpha_th"}
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}; the behaviour has "
                             f"{', '.join(known)}")  # fmt: skip
        new_bricks = {}
        for prefix, suffix, brick in self._bricks():
            if isinstance(brick, Mechanism):
                if prefix + "R0" in values:
                    new_bricks[id(brick)] = {"yield_stress": float(values[prefix + "R0"])}
                continue
            changes = {}
            for p in brick.PARAMS:
                key = prefix + brick.SYMBOLS[p] + suffix
                if key in values:
                    changes[p] = float(values[key])
            if changes:
                new_bricks[id(brick)] = changes
        out = self._rebuild(new_bricks)
        if "alpha_th" in values:
            out = replace(out, expansion=float(values["alpha_th"]))
        return out

    def _rebuild(self, changes: dict) -> Behaviour:
        def upd(brick):
            return replace(brick, **changes[id(brick)]) if id(brick) in changes else brick

        branches = []
        for b in self.branches:
            if isinstance(b, Dashpot):
                branches.append(upd(b))
                continue
            mechs = []
            for m in b.mechanisms:
                new = Mechanism(
                    yield_stress=m.yield_stress,
                    criterion=upd(m.criterion),
                    flow=upd(m.flow),
                    isotropic=tuple(upd(t) for t in m.isotropic),
                    kinematic=tuple(upd(t) for t in m.kinematic),
                )
                if id(m) in changes:
                    new = replace(new, **changes[id(m)])
                mechs.append(new)
            branches.append(Chain(upd(b.elasticity), tuple(mechs), tuple(upd(k) for k in b.kelvin)))
        return Behaviour(tuple(branches), self.expansion, self.name)

    def count(self) -> int:
        """The number of parameters (the tables of tabulated hardenings left out)."""
        return len(self.parameters())

    # -- the kernels ---------------------------------------------------------------------

    def compile(self, *, expansion: bool = True) -> Compiled:
        """The tables of the kernels; ``expansion=False`` leaves the thermal strain to the
        solver (the seam of :mod:`morphogen.homogenization.laws`)."""
        alpha = self.expansion if expansion else 0.0
        par: list[float] = [alpha, alpha, alpha, 0.0, 0.0, 0.0]
        ibr, ime, iiso, ikin, ikv = [], [], [], [], []
        n_state = eng.GLOBAL_STATE
        slots: dict = {}
        for bi, b in enumerate(self.branches):
            tag = f"b{bi + 1}"
            if isinstance(b, Dashpot):
                ibr.append([eng.DASHPOT, 0, 0, 0, 0, 0, len(par)])
                par += list(b.viscosities())
                continue
            po = len(par)
            par += b.elasticity.stiffness().ravel().tolist()
            so = n_state
            n_state += 6
            slots[f"{tag}.elastic"] = (so, 6)
            m_start = len(ime)
            for mi, m in enumerate(b.mechanisms):
                mp = len(par)
                par += [m.yield_stress, *m.criterion.slots(), *m.flow.slots()]
                ms = n_state
                n_state += eng.MECH_STATE
                slots[f"{tag}.m{mi + 1}.strain"] = (ms, 6)
                slots[f"{tag}.m{mi + 1}.p"] = (ms + 6, 1)
                is0 = len(iiso)
                for t in m.isotropic:
                    values = t.slots()
                    iiso.append([t.CODE, len(par), len(values) // 2 if t.CODE == eng.TABLE else 0])
                    par += values
                ks0 = len(ikin)
                for ki, t in enumerate(m.kinematic):
                    ikin.append([t.CODE, len(par), n_state])
                    slots[f"{tag}.m{mi + 1}.X{ki + 1}"] = (n_state, 6)
                    par += t.slots()
                    n_state += 6
                ime.append([m.criterion.CODE, m.flow.CODE, is0, len(m.isotropic), ks0,
                            len(m.kinematic), mp, ms])  # fmt: skip
            k_start = len(ikv)
            for ki, k in enumerate(b.kelvin):
                ikv.append([len(par), n_state])
                slots[f"{tag}.kelvin{ki + 1}"] = (n_state, 6)
                par += [k.young, k.viscosity, k.poisson]
                n_state += 6
            ibr.append([eng.CHAIN, m_start, len(b.mechanisms), k_start, len(b.kelvin), so, po])
        return Compiled(
            ibr=_table(ibr, eng.BRANCH_COLS),
            ime=_table(ime, eng.MECH_COLS),
            iiso=_table(iiso, eng.ISO_COLS),
            ikin=_table(ikin, eng.KIN_COLS),
            ikv=_table(ikv, eng.KELVIN_COLS),
            par=np.array(par, dtype=float),
            n_state=int(n_state),
            slots=slots,
        )

    # -- descriptions ----------------------------------------------------------------------

    def describe(self) -> list[str]:
        """The equations of the behaviour, one line each, in words and symbols."""
        lines = []
        for bi, b in enumerate(self.branches):
            head = f"branch {bi + 1}: " if len(self.branches) > 1 else ""
            if isinstance(b, Dashpot):
                lines.append(f"{head}dashpot sigma = eta deps/dt, eta = {b.viscosity:.6g}")
                continue
            el = b.elasticity
            if isinstance(el, Isotropic):
                lines.append(f"{head}elasticity E = {el.young:.6g}, nu = {el.poisson:.4g}")
            elif isinstance(el, ShearBulk):
                lines.append(f"{head}elasticity G = {el.shear:.6g}, K = {el.bulk:.6g}")
            else:
                lines.append(f"{head}elasticity {type(el).__name__.lower()}")
            for mi, m in enumerate(b.mechanisms):
                lines.append(f"  mechanism {mi + 1}: " + _mechanism_text(m))
            for k in b.kelvin:
                nu = f", nu = {k.poisson:.4g}" if k.poisson != 0.5 else ""
                if k.young > 0:
                    lines.append(f"  Kelvin unit E = {k.young:.6g}, eta = {k.viscosity:.6g}{nu} "
                                 f"(delay {k.delay:.4g})")  # fmt: skip
                else:
                    lines.append(f"  dashpot in series eta = {k.viscosity:.6g}{nu}")
        if self.expansion:
            lines.append(f"thermal expansion {self.expansion:.6g}")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.describe())


def _disabled(brick) -> tuple:
    """The parameters of a brick that have no effect as they are: those of a static
    recovery that is off (``M = 0``)."""
    if isinstance(brick, ArmstrongFrederick) and brick.M == 0.0:
        return ("M", "m")
    if isinstance(brick, (OhnoWang, BurletCailletaud)) and brick.M == 0.0:
        return ("M", "mr")
    if isinstance(brick, Kelvin) and brick.young == 0.0:
        return ("young",)
    if isinstance(brick, ShearBulk):  # a spring of the deviator or of the volume alone
        return tuple(p for p in brick.PARAMS if getattr(brick, p) == 0.0)
    return ()


def _mechanism_text(m: Mechanism) -> str:
    crit = {Mises: "J(sigma - X)", Hill: "Hill(sigma - X)",
            DruckerPrager: "J(sigma - X) + alpha tr sigma"}[type(m.criterion)]  # fmt: skip
    terms = [f"{m.yield_stress:.6g}"]
    for t in m.isotropic:
        if isinstance(t, Linear):
            terms.append(f"{t.H:.6g} p")
        elif isinstance(t, Voce):
            terms.append(f"{t.Q:.6g} (1 - exp(-{t.b:.6g} p))")
        elif isinstance(t, Power):
            terms.append(f"{t.K:.6g} ((p + {t.e0:.3g})^{t.n:.4g} - {t.e0:.3g}^{t.n:.4g})")
        else:
            terms.append("table(p)")
    text = f"f = {crit} - [{' + '.join(terms)}]"
    for t in m.kinematic:
        if isinstance(t, Prager):
            text += f"; X: Prager C = {t.C:.6g}"
        elif isinstance(t, ArmstrongFrederick):
            text += f"; X: Armstrong-Frederick C = {t.C:.6g}, D = {t.D:.6g}"
        elif isinstance(t, OhnoWang):
            text += f"; X: Ohno-Wang C = {t.C:.6g}, D = {t.D:.6g}, m = {t.m:.4g}"
        elif isinstance(t, EvolvingRecovery):
            text += (f"; X: evolving recovery C = {t.C:.6g}, D = {t.D:.6g}, phi_inf = "
                     f"{t.phi_inf:.4g}, omega = {t.omega:.4g}")  # fmt: skip
        else:
            text += f"; X: Burlet-Cailletaud C = {t.C:.6g}, D = {t.D:.6g}, eta = {t.eta:.4g}"
        if getattr(t, "M", 0.0) > 0:
            exponent = t.m if isinstance(t, ArmstrongFrederick) else t.mr
            text += f", static recovery M = {t.M:.6g}, m = {exponent:.4g}"
    flow = m.flow
    if isinstance(flow, Plastic):
        text += "; rate-independent"
    elif isinstance(flow, Norton):
        text += f"; dp/dt = <f / {flow.K:.6g}>^{flow.n:.4g}"
    elif isinstance(flow, Garofalo):
        inner = f"(<f> / {flow.K:.6g})" + (f"^{flow.q:.4g}" if flow.q != 1.0 else "")
        text += f"; dp/dt = {flow.rate:.4g} sinh({inner})^{flow.n:.4g}"
    elif isinstance(flow, StrainHardening):
        text += (f"; dp/dt = <f / {flow.K:.6g}>^{flow.n:.4g} (p + {flow.v0:.4g})^"
                 f"{flow.m:.4g}")  # fmt: skip
    elif isinstance(flow, DoubleNorton):
        text += (f"; dp/dt = <f / {flow.K1:.6g}>^{flow.n1:.4g} + <f / {flow.K2:.6g}>^"
                 f"{flow.n2:.4g}")  # fmt: skip
    elif isinstance(flow, DragHardening):
        k = f"K(p) = {flow.K0:.6g} + {flow.Q:.6g} (1 - exp(-{flow.b:.4g} p))"
        rate = f"<f/K>^{flow.n:.4g}"
        if flow.alpha:
            rate += f" exp({flow.alpha:.4g} <f/K>^(n+1))"
        text += f"; dp/dt = {rate}, {k}"
    else:
        text += f"; dp/dt = <f/{flow.K:.6g}>^{flow.n:.4g} exp({flow.alpha:.4g} <f/K>^(n+1))"
    return text
