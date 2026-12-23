"""Post-processing of apparent properties: compliance, engineering constants and
anisotropy of stiffness tensors, macroscopic values of porous media, normalized and
specific values.

Stiffness and compliance. Every output of an elastic stiffness ``C`` gives its compliance
``S = C^-1`` beside it, in the same notation (:data:`NOTATION`): morphoGen's Voigt order
``11, 22, 33, 23, 31, 12`` with engineering shears (``11, 22, 12`` for plane problems,
:data:`PLANE_NOTATION`), so that ``S_11 = 1/E_1``, ``S_12 = -nu_12/E_1 = -nu_21/E_2`` and
``S_44 = 1/G_23``, ``S_55 = 1/G_31``, ``S_66 = 1/G_12`` for an orthotropic material in its
axes (:func:`engineering_constants`). TFEL (MFront) and Abaqus order their shears ``12,
13, 23``: a component ``C_44`` of morphoGen is their ``C_66``. The Mandel form of a
stiffness is ``W C W``, ``W = diag(1, 1, 1, √2, √2, √2)``, and of a compliance ``W^-1 S
W^-1``.

Macroscopic values of porous media. Meshes (or images) without their pores give the
macroscopic stress as the average over the whole volume element, the pores carrying none:
``Sigma = phi <sigma>_s``, the average over the solid times the solid fraction ``phi``. The
macroscopic strain is not the average over the solid: it is the prescribed strain, or the
macroscopic unknowns solved for under stress or mixed loadings
(:func:`morphogen.homogenization.core.superpose`), as the degrees of freedom of a periodic
element. Solutions hold both (``Solution.strain``, ``Solution.stress``) and the averages
over each phase (``Solution.phases``).

Normalized values. For a property ``P`` (bulk, shear or Young's modulus, conductivity)
of a microstructure of solid fraction ``phi``, whose solid phases have the properties
``P_i`` and the fractions ``f_i``:

* relative: ``P / P_s``, with ``P_s = sum f_i P_i / phi`` the property of the solid (of
  its single phase for a porous medium);
* normalized: ``P / (phi P_s) = P / sum f_i P_i``, the property per unit of solid
  fraction, relative to the Voigt bound (rule of mixtures), which bounds it by 1;
* specific: ``P / rho`` with the effective density ``rho = sum f_i rho_i``.

Relative properties against the relative density ``phi`` are the coordinates of the
normalized Ashby charts (:mod:`morphogen.results`); Gibson & Ashby (1997) scalings read
``E / E_s ~ phi^n`` (``n = 1`` stretching-dominated, 2 bending-dominated foams).
"""

from __future__ import annotations

import numpy as np

from morphogen.homogenization.materials import TRANSPORT, Material

#: Mandel weights of the Voigt order (sqrt(2) on the shears)
_W = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])

#: morphoGen's Voigt order of the rows and columns of stiffnesses and compliances, in space
#: and in the plane
VOIGT_ORDER = ("11", "22", "33", "23", "31", "12")
PLANE_ORDER = ("11", "22", "12")
#: The notation of a stiffness and of its compliance, stated by the outputs that give them
NOTATION = (
    "Voigt, order 11 22 33 23 31 12 (TFEL and Abaqus: 11 22 33 12 13 23), engineering "
    "shears; S = C^-1 in the same notation"
)
PLANE_NOTATION = "Voigt, order 11 22 12, engineering shear; S = C^-1 in the same notation"


#: The smallest eigenvalue of a stiffness, relative to its largest, at or below which the
#: stiffness is singular to round-off (a direction without stiffness, as across layers of
#: void, at 1e-17 of the rest), or not positive definite: it has no compliance
ROUND_OFF = 10.0 * float(np.finfo(float).eps)


def _spectrum(law, round_off: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The eigenvalues of a law, its eigenvectors (columns) and the largest eigenvalue of a strain
    free of any stress, that of the errors of the solver: known (``round_off``), or a few times a
    negative one, which no material has. Those of conjugate gradients are of the first order off the
    diagonal of the law and of the second on it: their eigenvalues have both signs."""
    law = np.asarray(law, dtype=float)
    if not np.all(np.isfinite(law)):
        return np.full(len(law), np.inf), np.eye(len(law)), 0.0
    w, v = np.linalg.eigh(0.5 * (law + law.T))
    return w, v, max(ROUND_OFF * w[-1], round_off, -4.0 * w[0])


def free_strains(law, *, round_off: float = 0.0) -> np.ndarray:
    """The strains (columns) that a Voigt stiffness leaves free of any stress: none if it has an
    inverse (:func:`compliance`), those across layers of void, all of them in a sample without
    material. They are those of its eigenvalues that are zero to its errors: ``round_off``, the
    stiffness that the solver may give to a strain that nothing holds, in the unit of the law
    (``round_off`` of a problem). The gradients that a conductivity leaves without any flux
    likewise."""
    w, v, least = _spectrum(law, round_off)
    return v[:, ~(w > least)]


def borne_compliance(law, *, round_off: float = 0.0) -> np.ndarray:
    """The compliance of a Voigt stiffness for the stresses that it bears (:func:`bears`): its
    inverse, or that of its other strains when it leaves some free (:func:`free_strains`)."""
    w, v, least = _spectrum(law, round_off)
    held = w > least
    return np.linalg.inv(law) if held.all() else (v[:, held] / w[held]) @ v[:, held].T


def bears(law, stresses, *, round_off: float = 0.0) -> np.ndarray:
    """Whether a Voigt stiffness bears each of the ``stresses`` (along the last axis): the strains
    that it leaves free (:func:`free_strains`) do not work with it. They are known to the errors of
    the solver: had they the largest stiffness that is one, they would take less of the energy of a
    stress that is borne than the others. The strain along a unit stress that is not borne has no
    value: nothing holds it."""
    w, v, least = _spectrum(law, round_off)
    held, parts = w > least, (np.asarray(stresses, dtype=float) @ v) ** 2
    others = least * (parts[..., held] / w[held]).sum(axis=-1)
    return held.all() | (parts[..., ~held].sum(axis=-1) < others)


def unit_strains(law, *, round_off: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The strains of the unit stresses, the columns of :func:`borne_compliance`, and whether each
    of these stresses is borne (:func:`bears`): the strain of another one has no value."""
    return (borne_compliance(law, round_off=round_off),
            bears(law, np.eye(len(law)), round_off=round_off))  # fmt: skip


def _moduli(stiffness, stresses, round_off: float = 0.0) -> np.ndarray:
    """``1 / (s : S : s)`` for each of the ``stresses`` ``s``, zero for one that is not borne: the
    Young's modulus of a uniaxial one, the shear modulus of a shear."""
    stresses = np.asarray(stresses, dtype=float)
    compliances = np.einsum("...i,ij,...j->...", stresses,
                            borne_compliance(stiffness, round_off=round_off), stresses)  # fmt: skip
    borne = bears(stiffness, stresses, round_off=round_off)
    return np.divide(1.0, compliances, out=np.zeros(compliances.shape), where=borne)


def compliance(stiffness, *, round_off: float = 0.0) -> np.ndarray:
    """The compliance ``S = C^-1`` of a Voigt stiffness (6 x 6, order 11 22 33 23 31 12; 3
    x 3, order 11 22 12, for plane problems; engineering shears), in the same notation:
    ``S_11 = 1/E_1``, ``S_12 = -nu_12/E_1``, ``S_44 = 1/G_23`` (see the module). A
    stiffness singular to round-off (its smallest eigenvalue within 10 machine epsilons of its
    largest, or ``round_off``, or negative: a direction without stiffness, as across layers of
    void; :func:`free_strains`) has none: NaN, not the inverse of its round-off; an exactly
    singular one raises
    :class:`numpy.linalg.LinAlgError`; one only badly scaled keeps its inverse (a design
    stiff along its fibres, 3, whose plane is as stiff as its void, 1e-12: 1e-14)."""
    c = np.asarray(stiffness, dtype=float)
    if c.shape not in ((6, 6), (3, 3)):
        raise ValueError(f"stiffness: a 6 x 6 matrix (3 x 3 in the plane), got shape {c.shape}")
    s = np.linalg.inv(c)
    if np.all(np.isfinite(c)):
        w = np.linalg.eigvalsh(0.5 * (c + c.T))
        if not w[0] > max(ROUND_OFF * w[-1], round_off):
            return np.full_like(c, np.nan)
    return s


def compliance_or_nan(stiffness, *, round_off: float = 0.0) -> np.ndarray:
    """:func:`compliance`, NaN too for a stiffness exactly singular (that of a sample without
    material, a dilute realization among those of a study)."""
    try:
        return compliance(stiffness, round_off=round_off)
    except np.linalg.LinAlgError:
        return np.full(np.shape(stiffness), np.nan)


def notation(stiffness) -> str:
    """The notation of a stiffness and of its compliance (:data:`NOTATION`;
    :data:`PLANE_NOTATION` for a 3 x 3 one)."""
    return PLANE_NOTATION if np.shape(stiffness) == (3, 3) else NOTATION


def matrix_entries(matrix, prefix: str) -> dict[str, float]:
    """The entries of the upper triangle of a symmetric matrix as ``<prefix><i><j>``, the
    indices from 1 in the Voigt order (``C11`` ... ``C66``, ``S11`` ... ``S66``): the
    columns of the tables of results."""
    m = np.asarray(matrix, dtype=float)
    n = len(m)
    return {f"{prefix}{i + 1}{j + 1}": float(m[i, j]) for i in range(n) for j in range(i, n)}


def engineering_constants(stiffness, *, round_off: float = 0.0) -> dict[str, float]:
    """Young's moduli ``E1, E2, E3``, Poisson's ratios ``nu_ij`` (contraction along
    ``j`` under a stress along ``i``: ``-S_ij / S_ii``) and shear moduli ``G23, G31,
    G12`` of a Voigt stiffness (order 11 22 33 23 31 12, engineering shears). Of a stiffness
    without an inverse (:func:`compliance`; the layers of a solid separated by void), the modulus
    of a stress that it does not bear is zero, and a ratio with such a direction is NaN: nothing
    holds the strain across the layers."""
    s, borne = unit_strains(stiffness, round_off=round_off)
    out = {f"E{i + 1}": float(1.0 / s[i, i]) if borne[i] else 0.0 for i in range(3)}
    for i in range(3):
        for j in range(3):
            if i != j:
                known = borne[i] and borne[j]
                out[f"nu{i + 1}{j + 1}"] = float(-s[i, j] / s[i, i]) if known else float("nan")
    for k, name in zip((3, 4, 5), ("G23", "G31", "G12"), strict=True):
        out[name] = float(1.0 / s[k, k]) if borne[k] else 0.0
    return out


#: The Voigt index of the shear of each plane of the axes
_SHEAR = {(0, 1): 5, (1, 2): 3, (0, 2): 4}


def directional_modulus(stiffness, angles, *, plane=(0, 1), plane_strain: bool = True):
    """The Young's modulus ``1 / (n n : S : n n)`` along the directions ``n = cos(theta)
    e_a + sin(theta) e_b`` of ``angles`` (radians) in the plane of the axes ``(a, b)`` of a
    Voigt stiffness (6 x 6), under a uniaxial stress along ``n``: in plane strain (``S``
    the inverse of the in-plane block ``a, b, ab`` of the stiffness: prisms across the
    plane, as planar images one voxel thick) or in plane stress (``S`` the in-plane block
    of the compliance, the other stresses free). A plane stiffness (3 x 3, Voigt 11, 22,
    12) is taken in plane strain as it is. The ratio of its least to its largest value
    over the angles is the elastic anisotropy ``eta_E = E_min / E_max`` of Both et al.
    (2026). Zero along the directions whose stress is not borne (:func:`bears`)."""
    c = np.asarray(stiffness, dtype=float)
    a, b = sorted(int(v) for v in plane)
    cos, sin = (f(np.asarray(angles, dtype=float)) for f in (np.cos, np.sin))
    if tuple(int(v) for v in plane) == (b, a):  # the angles from the second axis given
        cos, sin = sin, cos
    stresses = np.stack([cos**2, sin**2, cos * sin], axis=-1)
    if c.shape == (6, 6):
        if (a, b) not in _SHEAR:
            raise ValueError("plane: two distinct axes among 0, 1 and 2")
        k = [a, b, _SHEAR[(a, b)]]
        if plane_strain:
            c = c[np.ix_(k, k)]
        else:
            stresses = stresses @ np.eye(6)[k]
    elif c.shape != (3, 3):
        raise ValueError("stiffness: a Voigt matrix of 6 x 6, or 3 x 3 in the plane")
    return _moduli(c, stresses)


def sphere_directions(count: int = 2000) -> np.ndarray:
    """``count`` unit vectors spread evenly over the half-sphere ``z > 0`` (a Fibonacci
    lattice): the directions of space up to their sign, as axes of moduli."""
    k = np.arange(int(count)) + 0.5
    z = k / int(count)
    phi = np.pi * (1.0 + np.sqrt(5.0)) * k
    r = np.sqrt(1.0 - z * z)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def spatial_modulus(stiffness, directions) -> np.ndarray:
    """The Young's modulus ``1 / (n n : S : n n)`` along unit vectors ``n`` of space
    (``(m, 3)``, normalized here) of a Voigt stiffness (6 x 6, engineering shears), under a
    uniaxial stress along ``n``: the plane-stress :func:`directional_modulus` in every
    plane. Its least and largest values over :func:`sphere_directions` give the elastic
    anisotropy ``eta_E = E_min / E_max`` of a 3D sample (Both et al. 2026)."""
    c = np.asarray(stiffness, dtype=float)
    if c.shape != (6, 6):
        raise ValueError("stiffness: a Voigt matrix of 6 x 6")
    n = np.asarray(directions, dtype=float).reshape(-1, 3)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return _moduli(c, np.column_stack(
        [n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2,
         n[:, 1] * n[:, 2], n[:, 2] * n[:, 0], n[:, 0] * n[:, 1]]))  # fmt: skip


def anisotropy(stiffness, *, round_off: float = 0.0) -> dict[str, float]:
    """Voigt and Reuss bulk and shear moduli of a Voigt stiffness, the universal
    anisotropy index ``A_U = 5 G_V / G_R + K_V / K_R - 6`` (Ranganathan & Ostoja-
    Starzewski 2008, zero for isotropy), the Zener ratio ``2 C44 / (C11 - C12)`` of its
    mean cubic part (1 for isotropy) and the relative distance to the nearest isotropic
    stiffness (its Voigt average, in the Mandel norm). Of a stiffness without an inverse
    (:func:`compliance`), a Reuss modulus is zero, and the index infinite, when a stress of its kind
    is not borne; NaN for what a stiffness of zero does not have."""
    c = np.asarray(stiffness, dtype=float)
    s = borne_compliance(c, round_off=round_off)
    a, b, d = np.trace(c[:3, :3]), c[0, 1] + c[0, 2] + c[1, 2], np.trace(c[3:, 3:])
    kv, gv = (a + 2.0 * b) / 9.0, (a - b + 3.0 * d) / 15.0
    a, b, d = np.trace(s[:3, :3]), s[0, 1] + s[0, 2] + s[1, 2], np.trace(s[3:, 3:])
    pressure = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    shears = np.eye(6) - np.outer(pressure, pressure) / 3.0
    borne = bears(c, np.vstack([pressure, shears]), round_off=round_off)
    kr = 1.0 / (a + 2.0 * b) if borne[0] else 0.0
    gr = 15.0 / (4.0 * a - 4.0 * b + 3.0 * d) if borne[1:].all() else 0.0
    c11 = np.trace(c[:3, :3]) / 3.0
    c12 = (c[0, 1] + c[0, 2] + c[1, 2]) / 3.0
    c44 = np.trace(c[3:, 3:]) / 3.0
    iso = np.zeros((6, 6))
    iso[:3, :3] = kv - 2.0 * gv / 3.0
    iso[[0, 1, 2], [0, 1, 2]] += 2.0 * gv
    iso[[3, 4, 5], [3, 4, 5]] = gv
    mandel = _W[:, None] * _W[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        universal = 5.0 * np.divide(gv, gr) + np.divide(kv, kr) - 6.0
        distance = np.linalg.norm((c - iso) * mandel) / np.linalg.norm(c * mandel)
    return {
        "bulk_voigt": float(kv),
        "bulk_reuss": float(kr),
        "shear_voigt": float(gv),
        "shear_reuss": float(gr),
        "universal_anisotropy": float(universal),
        "zener_ratio": float(2.0 * c44 / (c11 - c12)) if c11 != c12 else float("nan"),
        "isotropy_distance": float(distance),
    }


def _normalized_log(stiffness) -> np.ndarray | None:
    """``D = ln(C / det(C)^(1/6)) / |ln(C / det(C)^(1/6))|`` of a Voigt stiffness, in
    Mandel notation (6 x 6, orthonormal basis of the symmetric tensors): the direction of
    the logarithm of the stiffness of unit determinant; None when the stiffness is a
    multiple of the identity (its logarithm zero)."""
    c = np.asarray(stiffness, dtype=float)
    if c.shape != (6, 6):
        raise ValueError(f"stiffness: a 6 x 6 matrix, got shape {c.shape}")
    mandel = _W[:, None] * c * _W[None, :]
    w, q = np.linalg.eigh(0.5 * (mandel + mandel.T))
    if not w[0] > 0:
        raise ValueError("the logarithmic anisotropy needs a positive definite stiffness")
    logs = np.log(w)
    logs -= logs.mean()  # unit determinant
    norm = float(np.sqrt((logs**2).sum()))
    if norm <= 1e-14 * max(1.0, float(np.abs(np.log(w)).max())):
        return None
    return (q * (logs / norm)) @ q.T


def _cubic_projectors(axes=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The eigenprojectors of the cubic stiffnesses of axes ``d_i`` (rows of ``axes``, by
    default those of the frame), in Mandel notation: ``P1 = I (x) I / 3`` (dilatation),
    ``P2 = sum_i d_i (x) d_i (x) d_i (x) d_i - P1`` (the two deviatoric strains along the
    axes) and ``P3 = I - P1 - P2`` (the three shears of the axes)."""
    d = np.eye(3) if axes is None else np.asarray(axes, dtype=float).reshape(3, 3)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    unit = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    p1 = np.outer(unit, unit) / 3.0
    # the Mandel vectors of the dyads d_i (x) d_i
    m = np.stack([d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2, d[:, 1] * d[:, 2],
                  d[:, 2] * d[:, 0], d[:, 0] * d[:, 1]], axis=1) * _W  # fmt: skip
    diagonal = m.T @ m
    return p1, diagonal - p1, np.eye(6) - diagonal


def log_anisotropy(stiffness) -> float:
    """The logarithmic measure of anisotropy of Glüge, Weber and Bertram (2012, eq. 58):
    ``a = |D - (P1 :: D) P1 - (P2 :: D) P2 / 5|``, with ``D`` the direction of the
    logarithm of the stiffness of unit determinant (:func:`_normalized_log`) and ``P1``,
    ``P2`` the isotropic projectors: the norm of the part of ``D`` that is not isotropic,
    between 0 (isotropy) and 1, the same for the stiffness, its multiples and its
    compliance. Voigt stiffness (order 11 22 33 23 31 12, engineering shears)."""
    d = _normalized_log(stiffness)
    if d is None:
        return 0.0
    p1, _, _ = _cubic_projectors()
    p2 = np.eye(6) - p1
    rest = d - (p1 * d).sum() * p1 - (p2 * d).sum() * p2 / 5.0
    return float(np.linalg.norm(rest))


def cubic_log_anisotropy(stiffness, axes=None) -> float:
    """The logarithmic anisotropy that is not cubic, of cubic axes ``axes`` (rows; by
    default those of the frame, the edges of a cubic volume element): ``a_c = |D -
    (P1 :: D) P1 - (P2c :: D) P2c / 2 - (P3c :: D) P3c / 3|`` (Glüge et al. 2012, eq. 62),
    with the eigenprojectors of the cubic stiffnesses (:func:`_cubic_projectors`; ``a_c
    <= a``). The ratio ``a / a_c`` tells how much of the anisotropy of a stiffness is
    cubic, that of the shape of a cube under periodic conditions."""
    d = _normalized_log(stiffness)
    if d is None:
        return 0.0
    p1, p2, p3 = _cubic_projectors(axes)
    rest = d - (p1 * d).sum() * p1 - (p2 * d).sum() * p2 / 2.0 - (p3 * d).sum() * p3 / 3.0
    return float(np.linalg.norm(rest))


def solid_fraction(fractions: dict[int, float], materials: dict[int, Material]) -> float:
    """Volume fraction of the phases that are not voids."""
    return float(sum(f for p, f in fractions.items() if not materials[p].void))


def effective_density(fractions: dict[int, float], materials: dict[int, Material]):
    """``sum f_i rho_i`` (exact), or None when a solid phase has no density."""
    solid = [p for p in fractions if not materials[p].void]
    if not solid or any(materials[p].density is None for p in solid):
        return None
    return float(sum(fractions[p] * materials[p].density for p in solid))


def _property(material: Material, name: str) -> float | None:
    """Property of a phase: exact for isotropic materials, the Hill average of a crystal
    (uniform orientations)."""
    if name in _TRANSPORT:  # the coefficient of a transport phenomenon
        physics = _TRANSPORT[name]
        if not material.has(physics):
            return None
        voigt = material.mean_conductivity("voigt", physics)
        if voigt == 0.0:  # an insulator
            return 0.0
        return 0.5 * (voigt + material.mean_conductivity("reuss", physics))
    if not material.elastic:
        return None
    k, g = material.moduli("hill")
    return {"bulk_modulus": k, "shear_modulus": g, "young": 9.0 * k * g / (3.0 * k + g)}[name]


#: the physics of the scalar property of each transport phenomenon
_TRANSPORT = {name: physics for physics, name in TRANSPORT.items()}
#: base property of the scalar results: apparent properties, and entries of tensors
_BASE = {
    "bulk_modulus": "bulk_modulus",
    "shear_modulus": "shear_modulus",
    "conductivity": "conductivity",
    "E1": "young",
    "E2": "young",
    "E3": "young",
    "G23": "shear_modulus",
    "G31": "shear_modulus",
    "G12": "shear_modulus",
    "mean": "conductivity",
}


def _base(key: str) -> str | None:
    parts = key.split(".")
    if parts[0] in ("bulk_modulus", "shear_modulus", *_TRANSPORT) and len(parts) == 2:
        return parts[0]
    if parts[0] == "stiffness" and len(parts) == 3 and parts[2] != "mean":
        return _BASE.get(parts[2])
    scalar = parts[0].removesuffix("_tensor")  # the mean of the tensor of a transport
    if scalar != parts[0] and scalar in _TRANSPORT and len(parts) == 3 and parts[2] == "mean":
        return scalar
    return None


def normalized_values(
    values: dict, fractions: dict[int, float], materials: dict[int, Material]
) -> dict[str, float]:
    """Solid fraction, effective density, and the relative, normalized and specific
    values (see the module) of the apparent properties in ``values`` (keys
    ``<property>.<bc>``, and ``stiffness.<bc>.E1``... for the entries of tensors)."""
    phi = solid_fraction(fractions, materials)
    rho = effective_density(fractions, materials)
    out: dict[str, float] = {"solid_fraction": phi}
    if rho is not None:
        out["density"] = rho
    solid = [p for p in fractions if not materials[p].void and fractions[p] > 0]
    for key, value in values.items():
        base = _base(key)
        if base is None or not isinstance(value, float):
            continue
        props = [_property(materials[p], base) for p in solid]
        if not props or any(v is None for v in props):
            continue
        voigt = sum(fractions[p] * v for p, v in zip(solid, props, strict=True))
        if voigt > 0 and phi > 0:
            out[f"{key}.relative"] = value * phi / voigt
            out[f"{key}.normalized"] = value / voigt
        if rho:
            out[f"{key}.specific"] = value / rho
    return out
