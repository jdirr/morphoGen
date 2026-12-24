"""Unidirectional fibre composites in closed form: the tows of woven textiles, the plies of
laminates.

Aligned fibres in a matrix make a material transversely isotropic about their axis (the
axis 3). In Hill's notation (Hill 1964) its stiffness has five moduli: ``k`` the
plane-strain bulk modulus of the transverse plane, ``l`` the coupling of the transverse and
axial strains, ``n`` the axial modulus in uniaxial strain, ``m`` the transverse shear modulus
and ``p`` the axial shear modulus,

    sigma_11 + sigma_22 = 2 k (eps_11 + eps_22) + 2 l eps_33,
    sigma_33 = l (eps_11 + eps_22) + n eps_33,
    sigma_11 - sigma_22 = 2 m (eps_11 - eps_22),   sigma_12 = 2 m eps_12,
    sigma_13 = 2 p eps_13,   sigma_23 = 2 p eps_23

(Voigt: ``C11 = k + m``, ``C12 = k - m``, ``C13 = l``, ``C33 = n``, ``C44 = C55 = p``, ``C66 =
m``). An isotropic phase has ``k = lambda + mu``, ``l = lambda``, ``n = lambda + 2 mu``, ``m = p
= mu``; a transversely isotropic fibre (carbon) its own five, its axis along the axis 3.

**The composite cylinder assemblage** of Hashin & Rosen (1964): cylinders of every size,
each a fibre in a coaxial shell of matrix in the proportions ``v_f``, ``v_m = 1 - v_f`` of
the composite, filling space. Its moduli ``k``, ``l``, ``n`` and ``p`` are exact (Hashin
1979 for transversely isotropic phases), with ``D = (k_f + m_m) v_m + (k_m + m_m) v_f``:

    k = [k_m (k_f + m_m) v_m + k_f (k_m + m_m) v_f] / D,
    l = [l_m (k_f + m_m) v_m + l_f (k_m + m_m) v_f] / D,
    n = v_m n_m + v_f n_f - v_m v_f (l_f - l_m)^2 / D,
    p = p_m [p_m v_m + p_f (1 + v_f)] / [p_m (1 + v_f) + p_f v_m];

``k`` and ``p`` are the Hashin–Shtrikman lower bounds of fibre composites of any transverse
geometry (Hashin 1965) when the fibres are the stiffer phase. The transverse shear
modulus ``m`` of the assemblage is not unique: :func:`composite_cylinders` takes that of
the generalized self-consistent scheme (Christensen & Lo 1979: a fibre in its shell of
matrix embedded in the effective medium; the root of Christensen's quadratic, with the
plane-strain constants ``eta = 1 + 2 m / k``, ``3 - 4 nu`` for an isotropic phase), or
Hashin's lower or upper bound (``transverse_shear``).

**Universal relations.** Hill (1964) showed that a uniform strain field is admissible in
any two-phase fibre composite under suitable loads, so that ``(l - l_m) / (k - k_m) = (l_f
- l_m) / (k_f - k_m)`` and ``n - v_m n_m - v_f n_f = (l - v_m l_m - v_f l_f)(l_f - l_m) /
(k_f - k_m)`` whatever the transverse geometry: with isotropic phases, the axial modulus
and Poisson's ratio follow from ``k`` alone,

    E_L = v_f E_f + v_m E_m + 4 (nu_f - nu_m)^2 / (1/k_f - 1/k_m)^2 (v_f/k_f + v_m/k_m - 1/k),
    nu_LT = v_f nu_f + v_m nu_m + (nu_f - nu_m) / (1/k_m - 1/k_f) (v_f/k_f + v_m/k_m - 1/k)

(:func:`hill_relations`). By the same argument the thermal expansion of any two-phase
composite follows from its compliance (Levin 1967; Rosen & Hashin 1970): ``alpha = <alpha> +
(S - <S>) (S_f - S_m)^-1 (alpha_f - alpha_m)``, ``<.>`` the means over the phases.

**Conduction.** Along the fibres the conductivities add, ``K_L = v_f K_f,L + v_m K_m,L``
(exact); across them the assemblage gives Hashin's ``K_T = K_m,T + v_f / (1 / (K_f,T -
K_m,T) + v_m / (2 K_m,T))``, the lower Hashin–Shtrikman bound of two dimensions when the
fibres conduct better.

**Coated fibres** (:func:`coated_cylinders`): a core in coaxial layers, the outermost the
matrix (Hervé & Zaoui 1995, the "(n + 1)-phase model"). A composite cylinder of the
assemblage loaded in the modes of ``k``, ``l``, ``n``, ``p`` or of the conduction leaves the
field outside unperturbed when it is replaced by its effective medium: those moduli of the
coated fibres are those of :func:`composite_cylinders` folded from the core outwards, each
step the cylinders within in the next layer. The transverse shear needs the layers all at
once: in the transverse shear of the plane, each layer ``i`` (its moduli ``m_i`` and
``kappa_i = 1 + 2 m_i / k_i`` of plane strain) carries Michell's stress function ``(A r^2 +
B r^4 + C r^-2 + D) cos 2 theta``, the displacements

    2 m u_r = -2 A r + (kappa - 3) B r^3 + 2 C r^-3 + (kappa + 1) D r^-1,
    2 m u_theta = 2 A r + (kappa + 3) B r^3 + 2 C r^-3 - (kappa - 1) D r^-1

and the tractions ``sigma_rr = -2 A - 6 C r^-4 - 4 D r^-2``, ``sigma_rtheta = 2 A + 6 B r^2 -
6 C r^-4 - 2 D r^-2``, continuous across the interfaces, the core regular (``C = D = 0``).
The coated fibre lies in the effective medium (its modulus ``m``) under a shear at infinity
(``B = 0``); Eshelby's energy condition of the generalized self-consistent scheme cancels
the term of the effective medium that decays slowest (``D = 0``): a determinant of the
columns ``A``, ``C`` of the effective medium and of the two solutions of the core carried
to the outer radius, quadratic in ``1 / m`` (``kappa`` of the effective medium does not
enter), whose root between the moduli of the layers is ``m`` — Christensen & Lo's for two
phases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.materials import Material, lame

TRANSVERSE_SHEAR = ("gscs", "lower", "upper")


@dataclass(frozen=True)
class Hill:
    """The five moduli of a material transversely isotropic about the axis 3 (Hill 1964)."""

    k: float
    l: float
    n: float
    m: float
    p: float

    @property
    def stiffness(self) -> np.ndarray:
        """The 6 x 6 stiffness (Voigt order 11, 22, 33, 23, 31, 12; engineering shears)."""
        c = np.zeros((6, 6))
        c[0, 0] = c[1, 1] = self.k + self.m
        c[0, 1] = c[1, 0] = self.k - self.m
        c[0, 2] = c[2, 0] = c[1, 2] = c[2, 1] = self.l
        c[2, 2] = self.n
        c[3, 3] = c[4, 4] = self.p
        c[5, 5] = self.m
        return c


def hill_moduli(material: Material) -> Hill:
    """Hill's moduli of an isotropic material, or of a crystal transversely isotropic about
    its axis 3 (the axis of the fibres: ``hexagonal``); ValueError otherwise."""
    if material.void or not material.elastic:
        raise ValueError("hill_moduli: an elastic material")
    if material.stiffness is None:
        lam, mu = lame(material.young, material.poisson)
        return Hill(lam + mu, lam, lam + 2.0 * mu, mu, mu)
    c = np.asarray(material.stiffness, dtype=float)
    scale = float(np.abs(c).max())
    expected = Hill(0.5 * (c[0, 0] + c[0, 1]), c[0, 2], c[2, 2], c[5, 5], c[3, 3]).stiffness
    if not np.allclose(c, expected, rtol=0.0, atol=1e-9 * scale):
        raise ValueError(
            "hill_moduli: the stiffness is not transversely isotropic about the axis 3 "
            "(the axis of the fibres)"
        )
    return Hill(0.5 * (c[0, 0] + c[0, 1]), float(c[0, 2]), float(c[2, 2]), float(c[5, 5]),
                float(c[3, 3]))  # fmt: skip


def _gscs_transverse_shear(f: Hill, m: Hill, c: float) -> float:
    """The transverse shear modulus of the generalized self-consistent scheme (Christensen
    & Lo 1979; Christensen 1990): the positive root of ``A x^2 + 2 B x + C =
    0``, ``x = m / m_m``."""
    g = f.m / m.m
    eta_f = 1.0 + 2.0 * f.m / f.k
    eta_m = 1.0 + 2.0 * m.m / m.k
    d = 3.0 * c * (1.0 - c) ** 2 * (g - 1.0) * (g + eta_f)
    w = g * eta_m - eta_f
    a = d + (g * eta_m + eta_f * eta_m - w * c**3) * (c * eta_m * (g - 1.0) - (g * eta_m + 1.0))
    b = (-d + 0.5 * (g * eta_m + (g - 1.0) * c + 1.0)
         * ((eta_m - 1.0) * (g + eta_f) - 2.0 * w * c**3)
         + 0.5 * c * (eta_m + 1.0) * (g - 1.0) * (g + eta_f + w * c**3))  # fmt: skip
    cc = d + (g * eta_m + (g - 1.0) * c + 1.0) * (g + eta_f + w * c**3)
    if abs(a) < 1e-300:
        return m.m * (-cc / (2.0 * b))
    roots = np.roots([a, 2.0 * b, cc])
    roots = roots[np.isreal(roots)].real
    positive = roots[roots > 0.0]
    if not len(positive):  # pragma: no cover (a negative discriminant: no such phases)
        raise ValueError("composite_cylinders: no positive transverse shear modulus")
    return float(m.m * positive.min() if len(positive) > 1 else m.m * positive[0])


def transverse_shear_bounds(fibre: Material, matrix: Material, fibre_fraction: float):
    """Hashin's bounds (Hashin 1965) of the transverse shear modulus of aligned fibres of any
    transverse arrangement: ``m_m + v_f / (1 / (m_f - m_m) + v_m (k_m + 2 m_m) / (2 m_m (k_m
    + m_m)))`` and the same with the phases exchanged (lower, upper when the fibres are the
    stiffer phase)."""
    f, m = hill_moduli(fibre), hill_moduli(matrix)
    vf = float(fibre_fraction)

    def bound(a: Hill, b: Hill, va: float) -> float:  # b the reference phase
        if a.m == b.m:
            return b.m
        return b.m + va / (1.0 / (a.m - b.m) + (1.0 - va) * (b.k + 2.0 * b.m) / (
            2.0 * b.m * (b.k + b.m)))  # fmt: skip

    lo, hi = bound(f, m, vf), bound(m, f, 1.0 - vf)
    return min(lo, hi), max(lo, hi)


def _voigt_strain(t: np.ndarray) -> np.ndarray:
    """A symmetric 3 x 3 strain as a Voigt vector (engineering shears)."""
    t = np.asarray(t, dtype=float)
    return np.array([t[0, 0], t[1, 1], t[2, 2], 2 * t[1, 2], 2 * t[2, 0], 2 * t[0, 1]])


def _stiffness_of(material: Material) -> np.ndarray:
    if material.stiffness is not None:
        return np.asarray(material.stiffness, dtype=float)
    return hill_moduli(material).stiffness


def _conductivities(material: Material) -> tuple[float, float] | None:
    """(transverse, axial) conductivity, or None without one."""
    if material.conductivities is not None:
        k = np.asarray(material.conductivities, dtype=float)
        if not np.allclose(k, np.diag([k[0, 0], k[0, 0], k[2, 2]]), atol=1e-12 * abs(k).max()):
            raise ValueError("composite_cylinders: a conductivity transversely isotropic about 3")
        return float(k[0, 0]), float(k[2, 2])
    if material.conductivity is not None:
        return float(material.conductivity), float(material.conductivity)
    return None


@dataclass(frozen=True)
class Unidirectional:
    """Aligned fibres in a matrix at the fibre fraction ``fibre_fraction``: Hill's moduli
    (:attr:`moduli`), the conductivities across and along the fibres and the thermal
    expansions across and along them (None when the phases have none), and the scheme of
    the transverse shear modulus. The axis 3 is along the fibres."""

    fibre_fraction: float
    moduli: Hill
    conductivity: tuple[float, float] | None = None
    expansion: tuple[float, float] | None = None
    transverse_shear: str = "gscs"

    @property
    def stiffness(self) -> np.ndarray:
        """The 6 x 6 stiffness, Voigt order 11, 22, 33, 23, 31, 12."""
        return self.moduli.stiffness

    def constants(self) -> dict[str, float]:
        """The engineering constants: the axial and transverse Young's moduli, the axial
        (``nu_LT``, the transverse contraction under an axial stress) and transverse Poisson's
        ratios, the axial and transverse shear moduli, the plane-strain bulk modulus."""
        s = np.linalg.inv(self.stiffness)
        return {
            "young_axial": float(1.0 / s[2, 2]),
            "young_transverse": float(1.0 / s[0, 0]),
            "poisson_axial": float(-s[0, 2] / s[2, 2]),
            "poisson_transverse": float(-s[0, 1] / s[0, 0]),
            "shear_axial": float(self.moduli.p),
            "shear_transverse": float(self.moduli.m),
            "plane_strain_bulk": float(self.moduli.k),
        }

    def material(self) -> Material:
        """The tow as a :class:`~morphogen.homogenization.materials.Material` (``hexagonal``,
        the axis 3 along the fibres), with its conductivities and expansions."""
        c = self.stiffness
        return Material.hexagonal(c[0, 0], c[0, 1], c[0, 2], c[2, 2], c[3, 3],
                                  conductivity=self.conductivity,
                                  expansion=self.expansion)  # fmt: skip


def composite_cylinders(
    fibre: Material, matrix: Material, fibre_fraction: float, *, transverse_shear: str = "gscs"
) -> Unidirectional:
    """The aligned fibres ``fibre`` (isotropic, or transversely isotropic about the axis 3)
    in ``matrix`` at ``fibre_fraction``, by the composite cylinder assemblage of Hashin &
    Rosen (see the module): ``k``, ``l``, ``n``, ``p`` exact for the assemblage, ``m`` by
    the generalized self-consistent scheme (``transverse_shear="gscs"``, Christensen & Lo
    1979) or Hashin's ``"lower"`` or ``"upper"`` bound; the conductivities (rule of mixtures
    along the fibres, Hashin's across) and the thermal expansions (Levin's relation) when
    both phases have them."""
    vf = float(fibre_fraction)
    if not 0.0 <= vf <= 1.0:
        raise ValueError("fibre_fraction: in [0, 1]")
    if transverse_shear not in TRANSVERSE_SHEAR:
        raise ValueError(f"transverse_shear: one of {', '.join(TRANSVERSE_SHEAR)}")
    f, m = hill_moduli(fibre), hill_moduli(matrix)
    vm = 1.0 - vf
    d = (f.k + m.m) * vm + (m.k + m.m) * vf
    k = (m.k * (f.k + m.m) * vm + f.k * (m.k + m.m) * vf) / d
    l = (m.l * (f.k + m.m) * vm + f.l * (m.k + m.m) * vf) / d
    n = vm * m.n + vf * f.n - vm * vf * (f.l - m.l) ** 2 / d
    p = m.p * (m.p * vm + f.p * (1.0 + vf)) / (m.p * (1.0 + vf) + f.p * vm)
    if vf in (0.0, 1.0):
        shear = m.m if vf == 0.0 else f.m
    elif transverse_shear == "gscs":
        shear = _gscs_transverse_shear(f, m, vf)
    else:
        lo, hi = transverse_shear_bounds(fibre, matrix, vf)
        shear = lo if transverse_shear == "lower" else hi
    moduli = Hill(k, l, n, shear, p)
    conductivity = None
    kf, km = _conductivities(fibre), _conductivities(matrix)
    if kf is not None and km is not None:
        # across: the plane problem of the transverse conductivities; along: their axial ones
        kt_f, kl_f, kt_m, kl_m = kf[0], kf[1], km[0], km[1]
        across = kt_m if kt_f == kt_m else kt_m + vf / (1.0 / (kt_f - kt_m) + vm / (2.0 * kt_m))
        conductivity = (float(across), float(vf * kl_f + vm * kl_m))
    expansion = None
    if fibre.expansion is not None and matrix.expansion is not None:
        sf, sm = (np.linalg.inv(_stiffness_of(x)) for x in (fibre, matrix))
        af, am = (_voigt_strain(x.expansion_tensor()) for x in (fibre, matrix))
        mean_a = vf * af + vm * am
        mean_s = vf * sf + vm * sm
        s = np.linalg.inv(moduli.stiffness)
        a = mean_a + (s - mean_s) @ np.linalg.pinv(sf - sm, rcond=1e-12) @ (af - am)
        expansion = (float(a[0]), float(a[2]))
    return Unidirectional(vf, moduli, conductivity, expansion, transverse_shear)


def _michell(m: float, kappa: float, r: float) -> np.ndarray:
    """The displacements and tractions ``(u_r, u_theta, sigma_rr, sigma_rtheta)`` (rows) of
    the coefficients ``(A, B, C, D)`` (columns) of Michell's stress function of the
    transverse shear at the radius ``r``, in a layer of moduli ``m``, ``kappa``."""
    return np.array([
        [-2.0 * r / (2.0 * m), (kappa - 3.0) * r**3 / (2.0 * m), 2.0 / r**3 / (2.0 * m),
         (kappa + 1.0) / r / (2.0 * m)],
        [2.0 * r / (2.0 * m), (kappa + 3.0) * r**3 / (2.0 * m), 2.0 / r**3 / (2.0 * m),
         -(kappa - 1.0) / r / (2.0 * m)],
        [-2.0, 0.0, -6.0 / r**4, -4.0 / r**2],
        [2.0, 6.0 * r**2, -6.0 / r**4, -2.0 / r**2],
    ])  # fmt: skip


def coated_transverse_shear(layers, fractions) -> float:
    """The transverse shear modulus of coated fibres by the generalized self-consistent
    scheme (Hervé & Zaoui 1995): ``layers`` the :class:`Hill` moduli of the core, of its
    coatings and of the matrix, from the axis outwards, ``fractions`` their volume fractions
    (see the module)."""
    hills = [x if isinstance(x, Hill) else hill_moduli(x) for x in layers]
    f = np.asarray(fractions, dtype=float)
    if len(hills) < 2 or f.shape != (len(hills),) or np.any(f < 0.0) or not f.sum() > 0.0:
        raise ValueError("coated_transverse_shear: two layers or more, one fraction each")
    f = f / f.sum()
    keep = f > 0.0
    hills, f = [h for h, k in zip(hills, keep, strict=True) if k], f[keep]
    if len(hills) == 1:
        return float(hills[0].m)
    radii = np.sqrt(np.cumsum(f))
    radii[-1] = 1.0
    h = hills[0]
    state = _michell(h.m, 1.0 + 2.0 * h.m / h.k, radii[0])[:, :2]  # the two regular solutions
    for h, inner, outer in zip(hills[1:], radii[:-1], radii[1:], strict=True):
        kappa = 1.0 + 2.0 * h.m / h.k
        coefficients = np.linalg.solve(_michell(h.m, kappa, inner), state)
        state = _michell(h.m, kappa, outer) @ coefficients
        state /= np.abs(state).max(axis=0)
    moduli = np.array([x.m for x in hills])

    def condition(x: float) -> float:  # x = 1 / m of the effective medium (radius 1)
        column_a = np.array([-x, x, -2.0, 2.0])
        column_c = np.array([x, x, -6.0, -6.0])
        return float(np.linalg.det(np.column_stack([column_a, column_c, state])))

    scale = 1.0 / moduli.mean()
    values = [condition(x) for x in (0.0, scale, 2.0 * scale)]
    c0 = values[0]
    c2 = (values[2] - 2.0 * values[1] + values[0]) / (2.0 * scale**2)
    c1 = (values[1] - values[0]) / scale - c2 * scale
    roots = np.roots([c2, c1, c0]) if abs(c2) > 1e-300 else np.array([-c0 / c1])
    roots = roots[np.abs(roots.imag) <= 1e-9 * np.abs(roots).max()].real
    shears = 1.0 / roots[roots > 0.0]
    lo, hi = moduli.min(), moduli.max()
    inside = shears[(shears >= lo * (1.0 - 1e-9)) & (shears <= hi * (1.0 + 1e-9))]
    if not len(inside):  # pragma: no cover (no such layers)
        raise ValueError("coated_transverse_shear: no root between the moduli of the layers")
    return float(np.clip(inside[0], lo, hi))


def coated_cylinders(phases, fractions, *, transverse_shear: str = "gscs") -> Unidirectional:
    """Coated fibres: ``phases`` the core, its coatings and the matrix (isotropic, or
    transversely isotropic about the axis 3), from the axis outwards, ``fractions`` their
    volume fractions (normalized). ``k``, ``l``, ``n``, ``p``, the conductivities and the
    thermal expansions those of the composite cylinder assemblage, :func:`composite_cylinders`
    folded outwards (exact for the assemblage); ``m`` of the generalized self-consistent
    scheme of the layers (:func:`coated_transverse_shear`; ``transverse_shear="gscs"``) or of
    the fold (``"lower"`` or ``"upper"``: Hashin's bounds of each step, not bounds of the
    coated fibres). Two phases: :func:`composite_cylinders`."""
    phases = list(phases)
    f = np.asarray(fractions, dtype=float)
    if len(phases) < 2 or f.shape != (len(phases),) or np.any(f < 0.0) or not f.sum() > 0.0:
        raise ValueError("coated_cylinders: two phases or more, one fraction each")
    if transverse_shear not in TRANSVERSE_SHEAR:
        raise ValueError(f"transverse_shear: one of {', '.join(TRANSVERSE_SHEAR)}")
    f = f / f.sum()
    inner, within = phases[0], f[0]
    result = None
    for phase, share in zip(phases[1:], f[1:], strict=True):
        total = within + share
        if total == 0.0:
            continue
        result = composite_cylinders(inner, phase, within / total,
                                     transverse_shear=transverse_shear)  # fmt: skip
        inner, within = result.material(), total
    if transverse_shear != "gscs" or len(phases) == 2 or np.count_nonzero(f) < 3:
        return Unidirectional(float(1.0 - f[-1]), result.moduli, result.conductivity,
                              result.expansion, transverse_shear)  # fmt: skip
    m = coated_transverse_shear(phases, f)
    moduli = Hill(result.moduli.k, result.moduli.l, result.moduli.n, m, result.moduli.p)
    return Unidirectional(float(1.0 - f[-1]), moduli, result.conductivity, result.expansion,
                          transverse_shear)  # fmt: skip


def hill_relations(fibre: Material, matrix: Material, fibre_fraction: float, k: float):
    """The axial Young's modulus and Poisson's ratio that Hill's universal relations give a
    composite of isotropic fibres and matrix whose plane-strain bulk modulus is ``k``,
    whatever its transverse geometry (see the module)."""
    if fibre.stiffness is not None or matrix.stiffness is not None:
        raise ValueError("hill_relations: isotropic phases")
    vf = float(fibre_fraction)
    vm = 1.0 - vf
    kf, km = hill_moduli(fibre).k, hill_moduli(matrix).k
    ef, em, nf, nm = fibre.young, matrix.young, fibre.poisson, matrix.poisson
    if math.isclose(kf, km):
        return vf * ef + vm * em, vf * nf + vm * nm
    gap = vf / kf + vm / km - 1.0 / float(k)
    inv = 1.0 / kf - 1.0 / km
    young = vf * ef + vm * em + 4.0 * (nf - nm) ** 2 / inv**2 * gap
    poisson = vf * nf + vm * nm - (nf - nm) / inv * gap
    return float(young), float(poisson)


def _turns(directions) -> np.ndarray:
    """The rotations (n x 3 x 3) that take the axis 3 to each direction by the least turn
    (about the axis ``e3 x d``: the transverse axes of a stiffness stay as close to x and y
    as they can), the directions taken along z or no less (a fibre has no sense)."""
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    d = np.where(d[:, 2:3] < 0.0, -d, d)
    k = np.column_stack([-d[:, 1], d[:, 0], np.zeros(len(d))])  # e3 x d
    s2 = np.einsum("ij,ij->i", k, k)
    c = d[:, 2]
    cross = np.zeros((len(d), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2] = -k[:, 2], k[:, 1]
    cross[:, 1, 0], cross[:, 1, 2] = k[:, 2], -k[:, 0]
    cross[:, 2, 0], cross[:, 2, 1] = -k[:, 1], k[:, 0]
    factor = np.where(s2 > 1e-300, (1.0 - c) / np.maximum(s2, 1e-300), 0.0)
    return np.eye(3)[None] + cross + factor[:, None, None] * (cross @ cross)


def turned_stiffness(stiffness, directions) -> np.ndarray:
    """A stiffness (6 x 6, Voigt; its fibres along the axis 3) turned so that its axis 3
    follows each of ``directions`` (n x 3), by the least turn (:func:`_turns`): (n, 6, 6)."""
    from morphogen.homogenization.materials import tensor4_to_voigt, voigt_to_tensor4

    r = _turns(directions)
    t = voigt_to_tensor4(np.asarray(stiffness, dtype=float))
    out = tensor4_to_voigt(np.einsum("nip,njq,nkr,nls,pqrs->nijkl", r, r, r, r, t,
                                     optimize=True))  # fmt: skip
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def misaligned_stiffness(stiffness, directions, weights=None) -> dict[str, np.ndarray]:
    """The stiffness of a ply of misaligned fibres from that of the ply aligned (6 x 6,
    Voigt; the fibres along the axis 3: the stiffness of its section in its plane, or of
    the composite cylinders), the fibres along ``directions`` (n x 3: the segments of the
    fibres, :func:`fibre_directions`) in the proportions ``weights`` (their volumes; equal
    by default), the composite aligned with each about it: the average of the turned
    stiffnesses (``"voigt"``: a uniform strain) and the inverse of the average of their
    compliances (``"reuss"``: a uniform stress), which bound the stiffness of the ply
    whatever the arrangement of its orientations (Hill 1952), and the stiffness of layers
    normal to the axis 3, each of one orientation (``"layers"``: Backus 1962, the strains in
    their plane and the stresses on it continuous), that of fibres that wave together,
    between the two. A stress that the section does not bear, across fibres that void
    separates, is not borne by the ply either."""
    cs = turned_stiffness(stiffness, directions)
    # the stresses 33, 23, 31 continuous across the layers; the strains 11, 22, 12
    return _averages(cs, weights, [2, 3, 4], [0, 1, 5], "misaligned_stiffness")


def turned_conductivity(conductivity, directions) -> np.ndarray:
    """A conductivity (3 x 3; its fibres along the axis 3), or the tensor of another
    transport phenomenon (the permittivity...), turned so that its axis 3 follows each of
    ``directions`` (n x 3), ``R K R^T`` by the least turn (:func:`_turns`): (n, 3, 3)."""
    k = np.asarray(conductivity, dtype=float)
    if k.shape != (3, 3):
        raise ValueError("turned_conductivity: a 3 x 3 tensor")
    r = _turns(directions)
    out = np.einsum("nip,njq,pq->nij", r, r, k)
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def misaligned_conductivity(conductivity, directions, weights=None) -> dict[str, np.ndarray]:
    """The conductivity of a ply of misaligned fibres from that of the ply aligned (3 x 3,
    the fibres along the axis 3; or the tensor of another transport phenomenon), as
    :func:`misaligned_stiffness`: the average of the turned conductivities (``"voigt"``: a
    uniform gradient) and the inverse of the average of their resistivities (``"reuss"``: a
    uniform flux), which bound it, and the conductivity of layers normal to the axis 3, each
    of one orientation (``"layers"``: the gradient in their plane and the flux across them
    continuous), between the two."""
    ks = turned_conductivity(conductivity, directions)
    return _averages(ks, weights, [2], [0, 1], "misaligned_conductivity")


def misaligned_expansion(stiffness, expansion, directions, weights=None) -> dict[str, np.ndarray]:
    """The thermal expansion (3 x 3) of a ply of misaligned fibres from the stiffness (6 x 6,
    Voigt) and the expansion (3 x 3) of the ply aligned (the fibres along the axis 3), the
    composite aligned with each of ``directions`` (n x 3) about it in the proportions
    ``weights`` (their volumes; equal by default), as :func:`misaligned_stiffness`: under a
    uniform strain (``"voigt"``: ``<C>^-1 <C a>``, the mean stress free), under a uniform
    stress (``"reuss"``: ``<a>``, each free to expand) and in layers normal to the axis 3,
    each of one orientation (``"layers"``: the strains in their plane and the stresses on it
    continuous, their mean stress free), for a unit change of temperature.

    A strain that nothing resists (across fibres that void separates) is that of the free
    expansion: a homogeneous solid expands the same in any arrangement. ``expansion`` is NaN
    where it is not known, as :func:`~morphogen.homogenization.thermal_expansion` gives it
    along what the section does not bear, and so is each component of the estimates that
    depends on it: for bare fibres of several directions, all those of the layers and under a
    uniform stress, none under a uniform strain once the fibres together bear every stress."""
    cs = turned_stiffness(stiffness, directions)
    expansion = np.asarray(expansion, dtype=float)
    if expansion.shape != (3, 3):
        raise ValueError("misaligned_expansion: a 3 x 3 expansion")
    w = np.ones(len(cs)) if weights is None else np.asarray(weights, dtype=float).ravel()
    if len(w) != len(cs) or not np.all(w >= 0.0) or not w.sum() > 0.0:
        raise ValueError("misaligned_expansion: a nonnegative weight per direction")
    w = w / w.sum()
    least = _LEAST * np.abs(cs).max()
    normal, tangent = [2, 3, 4], [0, 1, 5]
    cnn = cs[:, normal][:, :, normal]
    cnt = cs[:, normal][:, :, tangent]
    ctn = cs[:, tangent][:, :, normal]
    ctt = cs[:, tangent][:, :, tangent]
    inv_nt = _solved(cnn, cnt, least, np.zeros(cnt.shape), normal)  # C_nn^-1 C_nt
    m = ctt - ctn @ inv_nt  # the stiffness of each layer in its plane, its normal stress free

    def estimates(tensor) -> np.ndarray:
        """The three strains (3 x 6, engineering shears) for the expansion ``tensor``."""
        a = _engineering(turned_conductivity(tensor, directions))  # (n, 6): the shears doubled
        reuss = np.einsum("n,ni->i", w, a)
        voigt = _solved(np.einsum("n,nij->ij", w, cs), np.einsum("n,nij,nj->i", w, cs, a),
                        least, reuss, range(6))  # fmt: skip
        an, at = a[:, normal], a[:, tangent]
        strain = _solved(np.einsum("n,nij->ij", w, m), np.einsum("n,nij,nj->i", w, m, at),
                         least, reuss[tangent], tangent)  # fmt: skip
        layers = np.empty(6)
        layers[tangent] = strain
        layers[normal] = np.einsum("n,ni->i", w, an + np.einsum("nij,nj->ni", inv_nt, at)) - (
            np.einsum("n,nij->ij", w, inv_nt) @ strain
        )
        return np.array([voigt, reuss, layers])

    unknown = np.isnan(expansion)
    strains = estimates(np.where(unknown, 0.0, expansion))
    for i, j in np.argwhere(np.triu(unknown | unknown.T)):
        alone = np.zeros((3, 3))
        alone[i, j] = alone[j, i] = 1.0
        strains[np.abs(estimates(alone)) > 1e-6] = np.nan  # those that depend on this component
    return {k: _tensor(v) for k, v in zip(("voigt", "reuss", "layers"), strains, strict=True)}


def _engineering(tensors) -> np.ndarray:
    """Symmetric tensors (n x 3 x 3) as Voigt vectors (n x 6: 11 22 33 23 31 12), their
    shears doubled (engineering strains)."""
    t = np.asarray(tensors, dtype=float)
    return np.stack([t[:, 0, 0], t[:, 1, 1], t[:, 2, 2], 2.0 * t[:, 1, 2], 2.0 * t[:, 2, 0],
                     2.0 * t[:, 0, 1]], axis=1)  # fmt: skip


def _tensor(v) -> np.ndarray:
    """The symmetric tensor (3 x 3) of a Voigt vector of engineering strains."""
    return np.array([[v[0], v[5] / 2, v[4] / 2], [v[5] / 2, v[1], v[3] / 2],
                     [v[4] / 2, v[3] / 2, v[2]]])  # fmt: skip


#: The eigenvalues at or below which a tensor of a ply bears nothing, relative to the largest
#: component of its tensors: the round-off of their turns
_LEAST = 1e-14


def _inverses(tensors, least: float, w=1.0) -> tuple[np.ndarray, np.ndarray]:
    """The inverses of symmetric ``tensors`` (... x m x m), of what they bear when some
    eigenvalues are not above ``least``, and an orthonormal basis (columns) of the fluxes
    (stresses) that all those of a weight ``w`` above zero bear."""
    values, vectors = np.linalg.eigh(tensors)
    borne = values > least
    if borne.all():
        return np.linalg.inv(tensors), np.eye(tensors.shape[-1])
    values = np.divide(1.0, values, out=np.zeros_like(values), where=borne)
    others = np.swapaxes(vectors, -1, -2)[~borne & (np.asarray(w) > 0.0)[..., None]]
    found, basis = np.linalg.eigh(others.T @ others)
    return np.einsum("...ik,...k,...jk->...ij", vectors, values, vectors), basis[:, found < 1e-12]


def _solved(tensors, loads, least: float, free, parts) -> np.ndarray:
    """The solutions ``x`` of ``tensors x = loads`` for symmetric ``tensors`` (... x m x m) of the
    ``parts`` of a strain, those of ``free`` along what a tensor does not bear (its eigenvalues
    not above ``least``): along the strains orthogonal to those that it bears, as tensors, which
    does not depend on the axes."""
    if np.linalg.eigvalsh(tensors).min() > least:
        return np.linalg.solve(tensors, loads)
    scale = np.diag(np.where(np.array(parts) < 3, 1.0, np.sqrt(2.0)))  # (the shears are doubled)
    inverse = scale @ _inverses(scale @ tensors @ scale, least)[0] @ scale
    return free + inverse @ (loads - tensors @ free)


def _averages(tensors, weights, normal, tangent, name: str) -> dict[str, np.ndarray]:
    """The averages of symmetric ``tensors`` (n x m x m) in the proportions ``weights``
    (equal by default): of Voigt (the tensors), of Reuss (their inverses) and of layers
    normal to the axis 3 (Backus 1962), the components ``normal`` of the fluxes (stresses)
    continuous across them, the components ``tangent`` of the gradients (strains) in their
    plane."""
    w = np.ones(len(tensors)) if weights is None else np.asarray(weights, dtype=float).ravel()
    if len(w) != len(tensors) or not np.all(w >= 0.0) or not w.sum() > 0.0:
        raise ValueError(f"{name}: a nonnegative weight per direction")
    w = w / w.sum()
    voigt = np.einsum("n,nij->ij", w, tensors)
    least = _LEAST * np.abs(tensors).max()
    inv, every = _inverses(tensors, least, w)
    whole = every.shape[0] == every.shape[1]
    reuss = every @ np.linalg.inv(every.T @ np.einsum("n,nij->ij", w, inv) @ every) @ every.T
    cnn = tensors[:, normal][:, :, normal]
    cnt = tensors[:, normal][:, :, tangent]
    ctn = tensors[:, tangent][:, :, normal]
    ctt = tensors[:, tangent][:, :, tangent]
    inv, every = _inverses(cnn, least, w)
    nn = every @ np.linalg.inv(every.T @ np.einsum("n,nij->ij", w, inv) @ every) @ every.T
    nt = nn @ np.einsum("n,nij->ij", w, inv @ cnt)
    tn = np.einsum("n,nij->ij", w, ctn @ inv) @ nn
    tt = np.einsum("n,nij->ij", w, ctt - ctn @ inv @ cnt) + tn @ np.einsum(
        "n,nij->ij", w, inv @ cnt
    )
    layers = np.empty(voigt.shape)
    layers[np.ix_(normal, normal)] = nn
    layers[np.ix_(normal, tangent)] = nt
    layers[np.ix_(tangent, normal)] = tn
    layers[np.ix_(tangent, tangent)] = tt
    layers = 0.5 * (layers + layers.T)
    if not whole:  # zero for what they do not bear, where the differences leave their round-off
        values, vectors = np.linalg.eigh(layers)
        layers = (vectors * np.where(values > least, values, 0.0)) @ vectors.T
    return {"voigt": 0.5 * (voigt + voigt.T), "reuss": 0.5 * (reuss + reuss.T), "layers": layers}


def _fibre_segments(micro):
    """The segments of the fibres of a union of segments, of the union that a coating covers
    (:class:`~morphogen.models.nested.CoatedStructure`), or of the fibres of hollow fibres
    (the difference of the union of the fibres and that of their lumens)."""
    from morphogen.models.combination import Combined
    from morphogen.models.nested import CoatedStructure

    union = micro
    if isinstance(union, CoatedStructure):
        union = union.inner
    elif isinstance(union, Combined) and union.operation == "difference" and union.parts:
        union = union.parts[0]
    segments = getattr(union, "segments", None)
    if segments is None or not len(segments.radii):
        raise ValueError(
            "fibre_directions: the segments of the fibres of a union of segments (the long "
            f"fibres, coated or hollow), not of {type(micro).__name__}"
        )
    return segments


def fibre_directions(micro) -> tuple[np.ndarray, np.ndarray]:
    """The directions of the segments of the fibres of a union of segments (the chains of
    :class:`~morphogen.models.long_fibers.LongFibers`; those that a coating covers, those of
    hollow fibres), taken along z or no less, and their volumes ``pi r^2 L``, the weights of
    :func:`misaligned_stiffness`."""
    segments = _fibre_segments(micro)
    d = np.asarray(segments.end, dtype=float) - np.asarray(segments.start, dtype=float)
    lengths = np.linalg.norm(d, axis=1)
    keep = lengths > 0.0
    d, lengths = d[keep], lengths[keep]
    radii = np.broadcast_to(np.asarray(segments.radii, dtype=float), keep.shape)[keep]
    d = d / lengths[:, None]
    return np.where(d[:, 2:3] < 0.0, -d, d), np.pi * radii**2 * lengths
