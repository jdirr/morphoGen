"""Wires of accumulative drawing and bundling: their multiscale homogenization (Gu et al.
2017a, b, 2019), with the size effects of their channels on conduction and strength.

The wire (:class:`~morphogen.models.coextrusion.Coextrusion`) nests its scales: ``H0`` the
polycrystals of each phase (the filaments, the channels ``Cu-k``), ``H1`` the filaments in
their channels ``Cu-0``, ``Hk`` the zones ``H(k-1)`` in the channels ``Cu-(k-1)``, and ``S``
the zone ``Hn`` in its jacket ``Cu-n``. Each scale is transversely isotropic about the axis
of the wire (the axis 3).

**H0.** A phase given as a crystal is a polycrystal of grains elongated along the wire (the
``aspect`` of their length to their width), its texture a set of fibre components (the
``<111>`` and ``<100>`` fibres of drawn copper, the ``<110>`` fibre of drawn niobium),
homogenized by the self-consistent scheme (:mod:`morphogen.homogenization.polycrystal`) and
projected on the transversely isotropic stiffnesses about the axis.

**H1 ... Hn, S.** Each scale is an assemblage of composite cylinders, the zone of the scale
below in the channel of its stage (:func:`~morphogen.homogenization.unidirectional.
composite_cylinders`; the filaments of a co-cylindrical wire, cores in tubes in ``Cu-0``,
those of three phases, :func:`~morphogen.homogenization.unidirectional.coated_cylinders`):
``k``, ``l``, ``n``, ``p`` and the conductivities exact for the assemblage at every scale,
the transverse shear ``m`` of the generalized self-consistent scheme (Christensen & Lo
1979; Hervé & Zaoui 1995): the mean-field chain of Gu et al. (2017a). The wire ``S`` is a
single composite cylinder, the zone ``Hn`` in its jacket: its axial Young's modulus and its
conductivity along its axis (the rule of mixtures, exact) are those of the assemblage;
its transverse moduli are those of a bundle of such wires.

**Size effects on conduction.** The electrons of a channel of width ``delta`` scatter on its
walls: Dingle's law (Dingle 1950) as Thilly (2000) extends it (Gu et al. 2017b), with
``kappa = delta / l`` and ``l`` the mean free path of the electrons in the bulk metal
(``rho l`` a constant of the metal, ``l = (rho l) sigma_bulk``: 6.6e-16 Ohm m^2 for copper,
8.7e-16 for niobium, Thilly's ``l = 66 sigma_bulk`` and ``87 sigma_bulk`` nm with ``sigma``
in micro-ohm^-1 cm^-1),

    sigma / sigma_bulk = kappa - (3/8) kappa^2 (ln(1/kappa) + 1.059)   (kappa < 0.467),
                       = (1 + 1/kappa)^-1                                (0.467 <= kappa <= 3),
                       = 1 - 3 / (4 kappa)                               (kappa > 3),

continuous at both ends (:func:`size_conductivity`). The width of a channel is the mean
width of its walls (the geometry of the stacking), of a filament its diameter, of the tube
of a co-cylindrical filament its wall, of its core its diameter.

**Size effects on strength.** A dislocation crosses a channel of width ``delta`` by bowing
between its walls (Orowan): ``sigma_y = sigma_0 + alpha mu (b / delta) ln(delta / b)``
(Thilly et al. 2009; ``mu`` = 42.5 GPa, ``b`` = 0.256 nm and ``alpha`` = 0.6 for copper,
``sigma_0`` = 350 MPa that of the wide channels of cold-drawn copper), :func:`orowan_strength`.
Along its axis the wire strains as one (iso-strain): each phase elastic with its axial
Young's modulus up to its yield stress, then perfectly plastic, the stress of the wire their
mean (:func:`axial_flow`) and its proof stress at 0.2 % (:func:`proof_stress`). The
niobium stays elastic (above 2 GPa). This bound of the flow ignores the residual stresses
of the drawing, the hardening and the transverse stresses of the phases (Gu et al. 2019
identify residual stresses from the curves of tension).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.materials import Material
from morphogen.homogenization.polycrystal import (
    self_consistent,
    texture_stiffnesses,
    transversely_isotropic,
)
from morphogen.homogenization.unidirectional import (
    Hill,
    Unidirectional,
    coated_cylinders,
    composite_cylinders,
)

#: ``rho l``, the product of the resistivity and of the mean free path of the electrons of
#: the bulk metals (Ohm m^2; Thilly 2000): ``l = (rho l) sigma_bulk``
FREE_PATH_PRODUCTS = {"copper": 6.6e-16, "niobium": 8.7e-16}


def size_conductivity(bulk: float, width: float, free_path: float) -> float:
    """The conductivity of a channel of width ``width`` of a metal of bulk conductivity
    ``bulk`` and mean free path ``free_path`` of its electrons (the same unit of length as
    ``width``): Dingle's law of the size effect (see the module)."""
    width, free_path = float(width), float(free_path)
    if not (width > 0.0 and free_path > 0.0):
        raise ValueError("size_conductivity: a positive width and mean free path")
    kappa = width / free_path
    if kappa < 0.467:
        ratio = kappa - 0.375 * kappa**2 * (math.log(1.0 / kappa) + 1.059)
    elif kappa <= 3.0:
        ratio = 1.0 / (1.0 + 1.0 / kappa)
    else:
        ratio = 1.0 - 0.75 / kappa
    return float(bulk) * ratio


def orowan_strength(width: float, *, bulk: float, shear_modulus: float, burgers: float,
                    alpha: float = 0.6) -> float:  # fmt: skip
    """The yield stress of a channel of width ``width`` (the unit of length of ``burgers``):
    ``bulk + alpha shear_modulus (burgers / width) ln(width / burgers)`` (Orowan's bowing of
    the dislocations between the walls; see the module), in the unit of ``bulk`` and
    ``shear_modulus``."""
    width, burgers = float(width), float(burgers)
    if not (width > burgers > 0.0):
        raise ValueError("orowan_strength: a channel wider than the Burgers vector")
    bowing = float(alpha) * float(shear_modulus) * burgers / width
    return float(bulk) + bowing * math.log(width / burgers)


def _is_transversely_isotropic(stiffness: np.ndarray) -> bool:
    c = np.asarray(stiffness, dtype=float)
    expected = Hill(0.5 * (c[0, 0] + c[0, 1]), c[0, 2], c[2, 2], c[5, 5], c[3, 3]).stiffness
    return bool(np.allclose(c, expected, rtol=0.0, atol=1e-9 * float(np.abs(c).max())))


def polycrystal_material(crystal: Material, texture=None, *, aspect: float = 1.0) -> Material:
    """The polycrystal ``H0`` of a crystal: its grains spheroids of ``aspect`` along the axis
    3 (the wire), in the fibre components of ``texture`` (a list of ``(share, direction,
    spread)``, :func:`~morphogen.homogenization.polycrystal.texture_stiffnesses`; None: a
    random texture), by the self-consistent scheme; a transversely isotropic material about
    the axis 3, its conductivity and expansion those of the crystal (cubic crystals: isotropic
    ones). An isotropic material, or one transversely isotropic about the axis 3 without a
    texture, is returned as it is."""
    if crystal.void or not crystal.elastic:
        raise ValueError("polycrystal_material: an elastic material")
    if crystal.stiffness is None:
        if texture is not None:
            raise ValueError("polycrystal_material: a texture of a crystal (its stiffness)")
        return crystal
    c = np.asarray(crystal.stiffness, dtype=float)
    if texture is None and _is_transversely_isotropic(c):
        return crystal
    components = [(1.0, None, 0.0)] if texture is None else list(texture)
    stiff, weights = texture_stiffnesses(c, components)
    effective = transversely_isotropic(self_consistent(stiff, weights, aspect=aspect).stiffness)
    conductivity = None
    if crystal.conductivities is not None:
        k = np.asarray(crystal.conductivities, dtype=float)
        if not np.allclose(k, k[0, 0] * np.eye(3), atol=1e-12 * abs(k).max()):
            raise ValueError("polycrystal_material: a crystal of isotropic conductivity")
        conductivity = float(k[0, 0])
    elif crystal.conductivity is not None:
        conductivity = float(crystal.conductivity)
    expansion = crystal.expansion
    if expansion is not None and np.ndim(expansion) > 0:
        e = np.asarray(expansion, dtype=float).reshape(-1)
        if not np.allclose(e, e[0]):
            raise ValueError("polycrystal_material: a crystal of isotropic expansion")
        expansion = float(e[0])
    return Material.hexagonal(effective[0, 0], effective[0, 1], effective[0, 2],
                              effective[2, 2], effective[3, 3], conductivity=conductivity,
                              expansion=expansion)  # fmt: skip


def gu_constants(moduli: Hill) -> dict[str, float]:
    """The engineering constants of a transversely isotropic material in the notation of
    Gu et al. (the axis ``x1`` along the wire): ``E1`` the axial Young's modulus, ``nu12``
    the axial Poisson's ratio, ``K23`` the plane-strain bulk modulus, ``mu12`` the axial and
    ``mu23`` the transverse shear moduli (``k``, ``p`` and ``m`` of Hill)."""
    nu = moduli.l / (2.0 * moduli.k)
    return {"E1": float(moduli.n - moduli.l**2 / moduli.k), "nu12": float(nu),
            "K23": float(moduli.k), "mu12": float(moduli.p), "mu23": float(moduli.m)}  # fmt: skip


def from_gu(E1: float, nu12: float, K23: float, mu12: float, mu23: float) -> Hill:
    """Hill's moduli of the constants of Gu et al. (:func:`gu_constants`):
    ``l = 2 K23 nu12``, ``n = E1 + 4 K23 nu12^2``."""
    return Hill(K23, 2.0 * K23 * nu12, E1 + 4.0 * K23 * nu12**2, mu23, mu12)


@dataclass(frozen=True)
class HierarchicalWire:
    """The scales of a wire (see the module): ``levels`` the zones ``H1 ... Hn``, ``wire``
    the zone ``Hn`` in its jacket (``S``), each a
    :class:`~morphogen.homogenization.unidirectional.Unidirectional` (the axis 3 along the
    wire); ``fractions`` those of the filaments and of the channels ``Cu-0 ... Cu-n`` in
    the wire, ``core`` the share of the cores in the filaments."""

    fractions: tuple[float, ...]
    core: float
    levels: tuple[Unidirectional, ...]
    wire: Unidirectional

    @property
    def stages(self) -> int:
        return len(self.levels)

    def constants(self) -> dict[str, dict[str, float]]:
        """For each scale (``H1`` ... ``Hn``, ``S``): Gu's constants (:func:`gu_constants`)
        and the conductivities across and along the wire, when the phases have them."""
        out = {}
        for name, scale in [*((f"H{k + 1}", h) for k, h in enumerate(self.levels)),
                            ("S", self.wire)]:  # fmt: skip
            values = gu_constants(scale.moduli)
            if scale.conductivity is not None:
                values["conductivity_transverse"] = float(scale.conductivity[0])
                values["conductivity_axial"] = float(scale.conductivity[1])
            out[name] = values
        return out


def hierarchical_wire(filament: Material, channels, fractions, *, core: Material | None = None,
                      core_share: float = 0.0,
                      transverse_shear: str = "gscs") -> HierarchicalWire:  # fmt: skip
    """The scales of a wire of ``n`` stages (see the module): ``filament`` the material of
    the filaments (of their tubes when ``core_share > 0``), ``channels`` that of the
    channels ``Cu-0 ... Cu-n`` (one material, or ``n + 1``), ``fractions`` the volume
    fractions of the filaments and of the channels in the wire (``n + 2`` values,
    normalized), ``core`` the material of the cores of co-cylindrical filaments and
    ``core_share`` their share of the filaments. The materials isotropic, or transversely
    isotropic about the axis 3 (:func:`polycrystal_material`)."""
    f = np.asarray(fractions, dtype=float)
    if f.ndim != 1 or len(f) < 3 or np.any(f <= 0.0):
        raise ValueError("hierarchical_wire: the positive fractions of the filaments and of "
                         "the channels Cu-0 ... Cu-n (n >= 1)")  # fmt: skip
    f = f / f.sum()
    n = len(f) - 2
    if isinstance(channels, Material):
        channels = [channels] * (n + 1)
    channels = list(channels)
    if len(channels) != n + 1:
        raise ValueError(f"hierarchical_wire: {n + 1} materials of the channels Cu-0 ... Cu-{n}")
    share = float(core_share)
    if not 0.0 <= share < 1.0:
        raise ValueError(f"hierarchical_wire: core_share in [0, 1), got {core_share!r}")
    if share > 0.0 and core is None:
        raise ValueError("hierarchical_wire: the material of the cores (core_share > 0)")
    if share > 0.0:
        first = coated_cylinders([core, filament, channels[0]],
                                 [f[0] * share, f[0] * (1.0 - share), f[1]],
                                 transverse_shear=transverse_shear)  # fmt: skip
    else:
        first = composite_cylinders(filament, channels[0], f[0] / (f[0] + f[1]),
                                    transverse_shear=transverse_shear)  # fmt: skip
    levels = [first]
    inner = f[0] + f[1]
    for k in range(1, n + 1):
        scale = composite_cylinders(levels[-1].material(), channels[k], inner / (inner + f[k + 1]),
                                    transverse_shear=transverse_shear)  # fmt: skip
        inner += f[k + 1]
        levels.append(scale)
    return HierarchicalWire(tuple(float(x) for x in f), share, tuple(levels[:-1]), levels[-1])


def axial_flow(moduli, strengths, fractions, strains) -> np.ndarray:
    """The axial stress of phases strained as one (iso-strain) at ``strains``: each phase
    ``i`` (its axial Young's modulus ``moduli[i]``, its yield stress ``strengths[i]``,
    ``inf`` for one that stays elastic, its volume fraction ``fractions[i]``) elastic and
    then perfectly plastic, the stress their mean (see the module)."""
    e = np.asarray(moduli, dtype=float).reshape(-1)
    s = np.asarray(strengths, dtype=float).reshape(-1)
    f = np.asarray(fractions, dtype=float).reshape(-1)
    if not (e.shape == s.shape == f.shape) or np.any(f < 0.0) or not f.sum() > 0.0:
        raise ValueError("axial_flow: one modulus, strength and fraction per phase")
    f = f / f.sum()
    eps = np.asarray(strains, dtype=float)
    stress = np.sign(eps)[..., None] * np.minimum(e * np.abs(eps)[..., None], s)
    return stress @ f


def proof_stress(moduli, strengths, fractions, offset: float = 0.002) -> float:
    """The stress of :func:`axial_flow` at the plastic strain ``offset`` (0.2 %): where the
    curve meets the line of the elastic modulus shifted by ``offset``; ``inf`` when every
    phase stays elastic."""
    e = np.asarray(moduli, dtype=float).reshape(-1)
    s = np.asarray(strengths, dtype=float).reshape(-1)
    f = np.asarray(fractions, dtype=float).reshape(-1)
    f = f / f.sum()
    modulus = float(f @ e)
    yields = np.sort(np.unique((s / e)[np.isfinite(s)]))
    if not len(yields):
        return math.inf
    # g(eps) = sigma(eps) - E (eps - offset) is concave and piecewise linear, g(0) > 0
    points = np.concatenate([[0.0], yields])
    for a, b in zip(points, [*points[1:], math.inf], strict=True):
        ga = float(axial_flow(e, s, f, a)) - modulus * (a - offset)
        if math.isinf(b):
            slope = float(f[~np.isfinite(s)] @ e[~np.isfinite(s)]) - modulus
            return float(axial_flow(e, s, f, a - ga / slope))
        gb = float(axial_flow(e, s, f, b)) - modulus * (b - offset)
        if gb <= 0.0:
            root = a + (b - a) * ga / (ga - gb)
            return float(axial_flow(e, s, f, root))
    return math.inf  # pragma: no cover (the last interval returns)
