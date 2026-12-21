"""The compressive strength of a unidirectional ply by the kinking of its fibres, from the
law of their misalignment (Argon 1972; Budiansky 1983; Budiansky & Fleck 1993; Ueda et al.
2021, 2023; Ichihara et al. 2026).

**The shear law.** The ply shears nonlinearly in its plane (``tau`` against ``gamma``),
by Ramberg & Osgood's law (1943) written with their secant yield stress at 0.7 of the
modulus::

    gamma = tau / G + (3/7) (tau_y / G) (|tau| / tau_y)^n sign(tau)

``tau_y`` is the stress at which the secant modulus ``tau / gamma`` is ``0.7 G``
(:class:`ShearLaw`; :meth:`ShearLaw.fit` fits it to a measured curve).

**One angle.** Fibres misaligned by ``phi`` with the load rotate by ``gamma`` in a band
under the axial stress ``sigma`` that the shear ``tau`` of the band balances (the band
normal to the fibres)::

    sigma = tau / (phi + gamma(tau))

Its largest value over ``tau`` is the strength of fibres misaligned by ``phi``: Argon's
``tau_y / phi`` for a rigid, perfectly plastic matrix, Budiansky's ``G / (1 + phi /
gamma_y)`` for an elastic, perfectly plastic one, and for Ramberg & Osgood's law, where
``phi + gamma = tau gamma'(tau)`` (Budiansky & Fleck 1993)::

    sigma_c = G / (1 + n (3/7)^(1/n) (phi / ((n - 1) gamma_y))^((n - 1)/n)),
    gamma_y = tau_y / G                                       (:func:`peak`)

**The strain of the ply.** Along the path the axial strain is that of the ply turned by
``psi = phi + gamma`` in its plane, its fibres softening in compression (Keryvin &
Marchandise 2024: ``sigma_f = E1 e (1 - a e)`` at the compressive strain ``e``, ``a`` the
fibre's ``softening``, about 6 to 23 for carbon fibres), its shear at its secant modulus,
for small angles::

    e = sigma (s_f(sigma) + psi^4 / E2 + (gamma / tau - 2 nu12 / E1) psi^2),
    s_f(sigma) = 2 / (E1 + sqrt(E1^2 - 4 a E1 sigma))       (:func:`kink_curve`)

Under an increasing strain the stress rises to its peak and falls. Where the strain turns
back (a snap-back), the ply jumps at the strain of the turn to the branch where the strain
rises again. At ``phi = 0`` the ply first loads straight, its stress up to ``G`` (Rosen's
shear instability), then turns back.

**A law of angles.** The fibres of a ply are misaligned by angles of a law (measured, or a
model's). Each bin of 0.1 degree (by default) of the law carries the curve of its angle,
all at the same strain, weighted by its probability (Ueda et al. 2021, 2023; Ichihara et
al. 2026); the strength is the largest of the summed stress on a grid of strains
(:func:`kinking_strength`). The law is that of the angles of a fibre orientation
(:class:`~morphogen.analysis.fibre_orientation.FibreOrientation`), of measured angles, of
a law of :mod:`morphogen.orientations` about its axis, of a normal law of the signed angle,
or one angle.

Strains and stresses are compressive magnitudes (positive), angles in degrees, stresses
in the units of the ply's constants. The strength is that of a ply in uniform compression;
the kink band is normal to the fibres, the transverse stresses are left out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: The bin of the angles of a law of misalignment (degrees)
ANGLE_STEP = 0.01
#: The share of the law of angles beyond which the grid of angles must not stop
_LEFT_OUT = 1e-3


@dataclass(frozen=True)
class ShearLaw:
    """Ramberg & Osgood's law of the in-plane shear of a ply (see the module): its initial
    modulus ``G``, its 0.7-secant stress ``tau_y`` and its exponent ``n``, with the
    ``source`` of the values."""

    G: float
    tau_y: float
    n: float
    source: str = ""

    def __post_init__(self) -> None:
        for key in ("G", "tau_y"):
            value = float(getattr(self, key))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"shear law: {key} must be positive")
            object.__setattr__(self, key, value)
        if not float(self.n) > 1.0:
            raise ValueError("shear law: n must exceed 1")
        object.__setattr__(self, "n", float(self.n))

    @property
    def gamma_y(self) -> float:
        """``tau_y / G``."""
        return self.tau_y / self.G

    def gamma(self, tau):
        """The shear strain at the stress ``tau``."""
        t = np.asarray(tau, dtype=float)
        return t / self.G + (3.0 / 7.0) * self.gamma_y * (
            np.abs(t) / self.tau_y
        ) ** self.n * np.sign(t)

    def compliance(self, tau):
        """The tangent compliance ``d gamma / d tau`` (even in ``tau``)."""
        t = np.abs(np.asarray(tau, dtype=float))
        return (1.0 + (3.0 / 7.0) * self.n * (t / self.tau_y) ** (self.n - 1.0)) / self.G

    def tau(self, gamma, *, tol: float = 1e-12):
        """The stress at the shear strain ``gamma`` (Newton's iterations on the monotone
        law, from the smaller of the elastic and the plastic estimates)."""
        g = np.asarray(gamma, dtype=float)
        a = np.abs(g)
        plastic = self.tau_y * (a / ((3.0 / 7.0) * self.gamma_y)) ** (1.0 / self.n)
        t = np.minimum(self.G * a, plastic)
        for _ in range(100):
            step = (self.gamma(t) - a) / self.compliance(t)
            t = np.maximum(t - step, 0.5 * t)
            if np.all(np.abs(step) <= tol * np.maximum(t, self.tau_y)):
                break
        return t * np.sign(g)

    @classmethod
    def fit(cls, gamma, tau, *, G: float | None = None, source: str = "") -> ShearLaw:
        """The law fitted to a measured curve (shear strains ``gamma`` and stresses ``tau``,
        loading, positive) by least squares on the strains, ``G`` too unless given."""
        from scipy.optimize import least_squares

        g = np.asarray(gamma, dtype=float).ravel()
        t = np.asarray(tau, dtype=float).ravel()
        keep = (t > 0.0) & (g > 0.0)
        g, t = g[keep], t[keep]
        if len(g) < 3:
            raise ValueError("shear law: at least three points of positive stress and strain")
        g0 = (
            float(np.polyfit(g[t <= 0.3 * t.max()], t[t <= 0.3 * t.max()], 1)[0])
            if G is None
            else G
        )
        if not g0 > 0.0:
            g0 = float(t.max() / g.max())
        secant = t / g
        cross = np.nonzero(secant <= 0.7 * g0)[0]
        ty0 = float(t[cross[0]]) if len(cross) else float(t.max())
        scale = max(float(g.max()), 1e-300)

        def residual(x):
            mod = g0 if G is not None else math.exp(x[2])
            law = cls(mod, math.exp(x[0]), 1.0 + math.exp(x[1]))
            return (law.gamma(t) - g) / scale

        x0 = [math.log(ty0), math.log(4.0)] + ([] if G is not None else [math.log(g0)])
        x = least_squares(residual, x0, x_scale=1.0, xtol=1e-14, ftol=1e-14, gtol=1e-14).x
        mod = float(G) if G is not None else math.exp(x[2])
        return cls(mod, math.exp(x[0]), 1.0 + math.exp(x[1]), source=source)

    @classmethod
    def from_coefficient(cls, G: float, K: float, tau_ref: float, n: float, *,
                         source: str = "") -> ShearLaw:  # fmt: skip
        """The law written ``gamma = tau / G + K (tau / tau_ref)^n`` with a coefficient
        ``K`` of its own (as Ueda et al. 2021, 2023 and Ichihara et al. 2026 give theirs):
        the same curve, of the 0.7-secant stress ``tau_y = ((7/3) G K tau_ref^-n)^(1/(1 -
        n))``."""
        G, K, tau_ref, n = float(G), float(K), float(tau_ref), float(n)
        if not (K > 0.0 and tau_ref > 0.0 and n > 1.0):
            raise ValueError("shear law: K and tau_ref positive, n above 1")
        tau_y = ((7.0 / 3.0) * G * K * tau_ref ** (-n)) ** (1.0 / (1.0 - n))
        return cls(G, tau_y, n, source=source)

    @property
    def coefficient(self) -> float:
        """``K`` of the form ``gamma = tau / G + K (tau / tau_y)^n``: ``(3/7) tau_y / G``."""
        return 3.0 / 7.0 * self.gamma_y

    def from_matrix(self, fibre_fraction: float) -> ShearLaw:
        """The in-plane shear law of a ply whose fibres do not shear, this law being its
        matrix's: the matrix carries the ply's shear stress and its strain over ``1 -
        fibre_fraction`` of the width (Ueda et al. 2021, eq. 7), ``gamma_12 = (1 - V_f)
        gamma_m(tau)``: ``G / (1 - V_f)``, the same ``tau_y`` and ``n``. Ueda et al. took
        for ``V_f`` the two-dimensional equivalent fraction of their fibres (0.64 for 0.58),
        which reproduces their table."""
        v = float(fibre_fraction)
        if not 0.0 <= v < 1.0:
            raise ValueError("shear law: a fibre fraction in [0, 1)")
        return ShearLaw(self.G / (1.0 - v), self.tau_y, self.n, source=self.source)

    def to_config(self) -> dict:
        out = {"G": self.G, "tau_y": self.tau_y, "n": self.n}
        if self.source:
            out["source"] = self.source
        return out

    @classmethod
    def from_config(cls, config) -> ShearLaw:
        if isinstance(config, ShearLaw):
            return config
        known = {"G", "tau_y", "n", "source"}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"shear law: unknown keys {sorted(unknown)}")
        return cls(**config)


def im7_8552_shear_curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The in-plane shear curves of IM7/8552 that morphoGen ships: the three V-notched beam
    tests of Maurya et al. (2023, NASA/TM-20230001560, Fig. 34), read from the vector paths
    of the figure, as ``{test: (engineering shear strains, stresses in Pa)}`` every 0.0005
    up to 0.05 (see ``laminates/data/im7_8552_shear.csv``)."""
    from importlib import resources

    text = (resources.files("morphogen.laminates") / "data" / "im7_8552_shear.csv").read_text(
        encoding="utf-8"
    )
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    names = lines[0].split(",")[1:]
    values = np.array([[float(x) for x in line.split(",")] for line in lines[1:]])
    return {n: (values[:, 0].copy(), 1e6 * values[:, i + 1]) for i, n in enumerate(names)}


def peak(law: ShearLaw, angle: float, *, band_angle: float = 0.0,
         transverse_ratio: float | None = None) -> tuple[float, float]:  # fmt: skip
    """The peak of the kinking stress of fibres misaligned by ``angle`` (degrees): the
    stress ``sigma_c`` and the shear ``tau`` at which it is reached, by Budiansky &
    Fleck's closed form (their eqs. 46 and 48; ``(G, 0)`` at ``angle = 0``). A band
    inclined by ``band_angle`` ``beta`` (degrees) to the normal of the fibres, its
    transverse yield stress ``R`` (``transverse_ratio``) times the shear's, kinks as the
    normal band of the law of ``G* = a^2 G`` and ``gamma_y* = gamma_y / a``, ``a = sqrt(1 +
    R^2 tan^2 beta)`` (their eqs. 54 to 58; ``R^2 = E_T / G`` for an elastic band, theirs
    2); ``tau`` is then their effective shear ``tau_e``."""
    if band_angle:
        if transverse_ratio is None:
            raise ValueError("kinking: an inclined band needs its transverse_ratio R")
        a = math.sqrt(1.0 + (float(transverse_ratio) * math.tan(math.radians(band_angle))) ** 2)
        law = ShearLaw(a * a * law.G, a * law.tau_y, law.n)
    phi = math.radians(abs(float(angle)))
    if phi == 0.0:
        return law.G, 0.0
    n = law.n
    tau = law.tau_y * (7.0 * phi / (3.0 * (n - 1.0) * law.gamma_y)) ** (1.0 / n)
    return float(tau / (phi + law.gamma(tau))), float(tau)


def _ply_constants(ply) -> tuple[float, float, float]:
    if isinstance(ply, dict):
        return float(ply["E1"]), float(ply["E2"]), float(ply["nu12"])
    return float(ply.E1), float(ply.E2), float(ply.nu12)


def _fibre_compliance(e1: float, softening: float, sigma: np.ndarray) -> np.ndarray:
    """The secant compliance of the fibre direction at the compressive stress ``sigma``:
    ``sigma = E1 e (1 - a e)``, so that ``e / sigma = 2 / (E1 + sqrt(E1^2 - 4 a E1
    sigma))`` (its largest stress ``E1 / 4a``, held there beyond)."""
    if softening <= 0.0:
        return np.full(np.shape(sigma), 1.0 / e1)
    s = np.clip(np.asarray(sigma, float), 0.0, None)
    return 2.0 / (e1 + np.sqrt(np.clip(e1 * e1 - 4.0 * softening * e1 * s, 0.0, None)))


SHEAR_MODULI = ("secant", "tangent")


def kink_curve(ply, law: ShearLaw, angle: float, *, softening: float = 0.0,
               taus=None, modulus: str = "secant") -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The path of fibres misaligned by ``angle`` (degrees): the axial strains and
    stresses (compressive magnitudes) at the shear stresses ``taus`` of the band (by default
    4000 steps up to four times ``tau_y``), ``ply`` giving ``E1``, ``E2`` and ``nu12`` (a
    :class:`~morphogen.laminates.plies.Ply` or a mapping), ``softening`` that of its fibres
    in compression, the shear of the turned ply at its ``secant`` modulus (Ichihara et al.
    2026, eq. 4, total strains) or its ``tangent`` one (Ueda et al. 2023, eq. 2). At ``angle
    = 0`` the straight loading up to ``G`` comes first."""
    if modulus not in SHEAR_MODULI:
        raise ValueError(f"kinking: modulus one of {SHEAR_MODULI}, got {modulus!r}")
    e1, e2, nu12 = _ply_constants(ply)
    phi = math.radians(abs(float(angle)))
    tau = np.linspace(0.0, 4.0 * law.tau_y, 4001) if taus is None else np.asarray(taus, float)
    gam = law.gamma(tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        if modulus == "secant":
            secant = np.where(tau > 0.0, gam / tau, 1.0 / law.G)
        else:
            secant = law.compliance(tau)
        sigma = np.where(phi + gam > 0.0, tau / (phi + gam), law.G)
    psi2 = (phi + gam) ** 2
    strain = sigma * (_fibre_compliance(e1, softening, sigma) + psi2 * psi2 / e2
                      + (secant - 2.0 * nu12 / e1) * psi2)  # fmt: skip
    if phi == 0.0:  # straight up to Rosen's stress, then the kinked branch
        s = np.linspace(0.0, law.G, 401)[:-1]
        strain = np.concatenate([s * _fibre_compliance(e1, softening, s), strain])
        sigma = np.concatenate([s, sigma])
    return strain, sigma


def _on_grid(strain: np.ndarray, stress: np.ndarray, grid: np.ndarray, angle: float) -> np.ndarray:
    """The stress of a path at the strains of ``grid``: along it up to the first turn of
    its strain, then on the branch after the strain's next minimum (the jump of a
    snap-back under an imposed strain)."""
    d = np.diff(strain)
    down = np.nonzero(d < 0.0)[0]
    if not len(down):
        if strain[-1] < grid[-1]:
            raise ValueError(
                f"kinking at {angle:g} degrees: the path stops at a strain of "
                f"{strain[-1]:.4g}, below {grid[-1]:.4g}; give larger taus"
            )
        return np.interp(grid, strain, stress)
    turn = int(down[0])
    up = np.nonzero(d[turn:] > 0.0)[0]
    if not len(up):
        raise ValueError(
            f"kinking at {angle:g} degrees: the strain turns back and does not "
            "rise again within the shear stresses given; give larger taus"
        )
    low = turn + int(up[0])
    left = np.interp(grid, strain[: turn + 1], stress[: turn + 1])
    if np.any(np.diff(strain[low:]) < 0.0):
        raise ValueError(f"kinking at {angle:g} degrees: the strain turns back twice")
    if strain[-1] < grid[-1]:
        raise ValueError(
            f"kinking at {angle:g} degrees: the path stops at a strain of "
            f"{strain[-1]:.4g}, below {grid[-1]:.4g}; give larger taus"
        )
    right = np.interp(grid, strain[low:], stress[low:])
    return np.where(grid <= strain[turn], left, right)


def misalignment_weights(
    misalignment, *, step: float = ANGLE_STEP, max_angle: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The angles of a grid of ``step`` degrees and the probability of each, that of the
    absolute angle in ``[a - step/2, a + step/2)`` (``[0, step/2)`` at 0), for:

    * a number: all the fibres at that angle (the nearest of the grid);
    * angles (degrees, an array; the sign does not count);
    * a :class:`~morphogen.analysis.fibre_orientation.FibreOrientation`: the angles of its
      voxels to their mean direction;
    * a law of :mod:`morphogen.orientations`: the angle of its axes to its own ``axis``
      (exact for the von Mises-Fisher, beta and girdle laws, from a million draws
      otherwise);
    * ``{"type": "normal", "mean": m, "sd": s}``: the signed angle normal (degrees).

    The grid ends at ``max_angle``, by default where less than 0.1 % of the law lies
    beyond; a law that leaves more out is an error."""
    from scipy.stats import norm

    step = float(step)
    if not step > 0.0:
        raise ValueError("misalignment: a positive step of angles")

    def grid_for(top: float) -> np.ndarray:
        return np.arange(0.0, top + 0.5 * step, step)

    def by_cdf(cdf, top: float):
        angles = grid_for(top)
        edges = np.concatenate([[0.0], angles + 0.5 * step])
        p = np.diff(cdf(edges))
        return angles, p

    if isinstance(misalignment, dict):
        kind = str(misalignment.get("type", "")).lower()
        if kind != "normal":
            raise ValueError("misalignment: a mapping {'type': 'normal', 'mean': ..., 'sd': ...}")
        mean, sd = float(misalignment.get("mean", 0.0)), float(misalignment["sd"])
        if not sd > 0.0:
            raise ValueError("misalignment: a positive sd")

        def cdf(a):  # P(|x| <= a)
            return norm.cdf(a, mean, sd) - norm.cdf(-a, mean, sd)

        top = abs(mean) + 6.0 * sd if max_angle is None else float(max_angle)
        angles, p = by_cdf(cdf, top)
    elif np.isscalar(misalignment):
        a = abs(float(misalignment))
        angles = grid_for(a if max_angle is None else max(float(max_angle), a))
        p = np.zeros(len(angles))
        p[round(a / step)] = 1.0
        return angles, p
    elif hasattr(misalignment, "quadrature") and hasattr(misalignment, "sample"):
        angles, p = _law_weights(misalignment, step, max_angle)
    else:
        if hasattr(misalignment, "angles") and callable(misalignment.angles):
            values = misalignment.angles()
        else:
            values = np.asarray(misalignment, dtype=float)
        a = np.abs(np.asarray(values, float).ravel())
        if not len(a):
            raise ValueError("misalignment: no angles")
        top = float(a.max()) if max_angle is None else float(max_angle)
        angles = grid_for(top)
        edges = np.concatenate([[0.0], angles + 0.5 * step])
        edges[-1] = max(edges[-1], np.nextafter(a.max(), np.inf))
        p = np.histogram(a, bins=edges)[0] / len(a)
    if 1.0 - p.sum() > _LEFT_OUT:
        raise ValueError(
            f"misalignment: {1.0 - p.sum():.3g} of the law lies beyond "
            f"{angles[-1]:g} degrees; give a larger max_angle"
        )
    return angles, p


def _law_weights(law, step: float, max_angle):
    from morphogen.orientations import Beta, Girdle, VonMisesFisher, _axial_cdf

    exact = {VonMisesFisher: ("von_mises_fisher", "kappa"), Beta: ("beta", "beta"),
             Girdle: ("girdle", "sigma")}.get(type(law))  # fmt: skip
    if exact is not None:
        name, key = exact
        value = getattr(law, key)

        def cdf(a):  # P(t <= a) = 1 - P(|cos t| <= cos a)
            return 1.0 - _axial_cdf(name, value, np.cos(np.radians(np.minimum(a, 90.0))))

        if max_angle is None:
            top = 90.0
            for cand in np.arange(step, 90.0 + step, step):
                if 1.0 - cdf(np.array([cand]))[0] <= 1e-6:
                    top = float(cand)
                    break
        else:
            top = float(max_angle)
        angles = np.arange(0.0, top + 0.5 * step, step)
        edges = np.concatenate([[0.0], angles + 0.5 * step])
        return angles, np.diff(cdf(edges))
    axis = np.asarray(getattr(law, "axis", (0.0, 0.0, 1.0)), float)
    u = law.sample(np.random.default_rng(2026), 1_000_000)
    a = np.degrees(np.arccos(np.clip(np.abs(u @ axis) / np.linalg.norm(axis), 0.0, 1.0)))
    top = float(np.quantile(a, 0.9999)) if max_angle is None else float(max_angle)
    angles = np.arange(0.0, top + 0.5 * step, step)
    edges = np.concatenate([[0.0], angles + 0.5 * step])
    return angles, np.histogram(a, bins=edges)[0] / len(a)


@dataclass
class KinkingResult:
    """The compressive ``strength`` of a ply and its ``strain`` (compressive magnitudes),
    the summed ``stress`` on the grid of ``strains``, the ``angles`` of the law and their
    ``weights``, and the ``peaks`` of each angle alone (Budiansky & Fleck's)."""

    strength: float
    strain: float
    strains: np.ndarray = field(repr=False)
    stress: np.ndarray = field(repr=False)
    angles: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)
    peaks: np.ndarray = field(repr=False)
    average_strains: np.ndarray | None = field(default=None, repr=False)

    def stress_at(self, strain: float) -> float:
        """The summed stress at a strain of the band (Ueda et al. 2023 read their strengths
        at the failure strain measured)."""
        return float(np.interp(float(strain), self.strains, self.stress))

    @property
    def mean_angle_strength(self) -> float:
        """The strength of fibres all at the RMS angle of the law (Budiansky & Fleck's
        estimate from one number)."""
        return float(np.interp(math.sqrt(self.weights @ self.angles**2), self.angles, self.peaks))

    def ply(self, ply):
        """``ply`` with this strength as its ``Xc``."""
        from dataclasses import replace

        return replace(ply, Xc=self.strength)


def _law_of(ply, law):
    if law is not None:
        return ShearLaw.from_config(law)
    extra = getattr(ply, "extra", None) or {}
    if "shear_law" not in extra:
        raise ValueError("kinking: give the shear law of the ply (its catalog entry has none)")
    return ShearLaw.from_config(extra["shear_law"])


def kinking_strength(ply, law: ShearLaw | None, misalignment, *,
                     softening: float | None = None,
                     step: float = ANGLE_STEP, max_angle: float | None = None,
                     max_strain: float | None = None, strain_steps: int = 4000,
                     taus=None, modulus: str = "secant", gauge=None) -> KinkingResult:  # fmt: skip
    """The compressive strength of a ply whose fibres are misaligned by ``misalignment``
    (see :func:`misalignment_weights`), its in-plane shear the law ``law`` and its fibres
    softening by ``softening`` in compression (by default the ply's own,
    ``ply.extra["softening"]``, or none): the curves of the angles of the law summed
    at equal strains, weighted by their probabilities, and their largest sum, on
    ``strain_steps`` strains up to ``max_strain`` (by default 1.2 times that of the straight
    ply at Rosen's stress ``G``), the paths taken at ``taus`` with the shear ``modulus`` of
    :func:`kink_curve`. Without ``law``, that of the ply (``ply.extra["shear_law"]``, as the
    catalog's IM7/8552 has). The strains are those of the kink band; with ``gauge``, a ratio
    ``w_k / L_g`` of the width of the band to the length over which the strain is measured,
    ``average_strains`` are those of the gauge, ``e w_k / L_g + (sigma / E1)(1 - w_k /
    L_g)`` (Ichihara et al. 2026, eq. 5): the same stresses, the curve that a strain gauge
    records."""
    law = _law_of(ply, law)
    if softening is None:  # the ply's own, if it has one
        softening = float((getattr(ply, "extra", None) or {}).get("softening", 0.0))
    angles, weights = misalignment_weights(misalignment, step=step, max_angle=max_angle)
    e1, _, _ = _ply_constants(ply)
    if max_strain is None:
        max_strain = 1.2 * law.G * float(_fibre_compliance(e1, softening, np.array(law.G)))
    grid = np.linspace(0.0, float(max_strain), int(strain_steps) + 1)
    if taus is None:
        taus = np.linspace(0.0, 4.0 * law.tau_y, 4001)
    total = np.zeros_like(grid)
    used = np.nonzero(weights > 0.0)[0]
    for i in used:
        strain, stress = kink_curve(ply, law, angles[i], softening=softening, taus=taus,
                                    modulus=modulus)  # fmt: skip
        for _ in range(6):
            try:
                total += weights[i] * _on_grid(strain, stress, grid, angles[i])
                break
            except ValueError:  # the path stops short: reach further in shear
                taus = np.linspace(0.0, 2.0 * taus[-1], 2 * len(taus) - 1)
                strain, stress = kink_curve(ply, law, angles[i], softening=softening,
                                            taus=taus, modulus=modulus)  # fmt: skip
        else:
            total += weights[i] * _on_grid(strain, stress, grid, angles[i])
    k = int(np.argmax(total))
    peaks = np.array([peak(law, a)[0] for a in angles])
    out = KinkingResult(float(total[k]), float(grid[k]), grid, total, angles, weights, peaks)
    if gauge is not None:
        r = float(gauge)
        if not 0.0 < r <= 1.0:
            raise ValueError("kinking: gauge, the ratio of the band's width to the gauge's length")
        out.average_strains = grid * r + total / e1 * (1.0 - r)
    return out


__all__ = [
    "ANGLE_STEP",
    "SHEAR_MODULI",
    "KinkingResult",
    "ShearLaw",
    "im7_8552_shear_curves",
    "kink_curve",
    "kinking_strength",
    "misalignment_weights",
    "peak",
]
