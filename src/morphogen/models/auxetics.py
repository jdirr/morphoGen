"""Auxetic structures: lattices, rotating units and perforations whose Poisson's ratio is
negative, with the parameter of their mechanism and the closed forms of their ratios.

An auxetic structure widens when stretched: a mechanism of its cell (ribs that unfold,
nodes that turn and wind ligaments, rigid units that counter-rotate, holes that open)
moves its cell in all directions at once. Each model of this module exposes the
parameter of its mechanism, so that a configuration is swept along it at fixed rib
lengths: the angle of re-entrant ribs, the wrap of the ligaments of chiral lattices on
their turning nodes, the opening angle of rotating units. Its theory gives the
periods of the cell, the kinematic Poisson's ratio along the mechanism path (rigid ribs
on hinges, ``nu_ij = -d ln L_j / d ln L_i``) and, where known in closed form, the
small-strain Poisson's ratios and moduli; the frame of beams of each lattice
(:meth:`~morphogen.models.shapes.ShapeStructure.frame`) gives them at low density for any
cell, and the voxels or the implicit functions (FFT and finite elements) at finite
density.

* :class:`AuxeticLattice` (``auxetic_lattice``): ribs of the plane (prisms along an axis)
  and struts of space. Re-entrant honeycombs (Gibson & Ashby 1997; the flexure, hinging
  and stretching of Masters & Evans 1996), double arrowheads (Larsen et al. 1997),
  connected stars (Theocaris et al. 1997; Grima et al. 2005), the missing rib lattice
  (Smith et al. 2000), two cells of inclined ribs more, a hybrid of no Poisson's ratio and a
  stiffened one (§520), and the chiral lattices whose ligaments wind on their turning nodes:
  tetra-, hexa- and trichiral, anti-tetra- and anti-trichiral (Prall & Lakes 1997;
  Alderson et al. 2010). In space: the re-entrant lattice of bow-ties in two planes (Yang
  et al. 2015), the double arrowhead in two planes and a chiral cubic lattice of
  spherical nodes (after Ha et al. 2016).
* :class:`RotatingUnits` (``rotating_units``): rigid squares, rectangles, rhombi and
  triangles joined at their vertices by hinges (Grima & Evans 2000, 2006; Grima et al.
  2005; Attard & Grima 2008).
* :class:`PerforatedAuxetic` (``perforated_auxetic``): sheets cut by orthogonal slits
  (Grima et al. 2016; Shan et al. 2015) or perforated by alternating elliptic or polar
  holes (Grima & Gatt 2010; Bertoldi et al. 2010; Taylor et al. 2014), cubes perforated by
  orthogonal slots (Shen et al. 2014), and the spherical shells with holes of the
  bucklicrystals (Babaee et al. 2013).

The closed forms are derived in the theory notes (``docs/theory.md``, §192 and §193).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain
from morphogen.models import shapes as S
from morphogen.models.base import Model, param, register
from morphogen.models.ribs import corners, fillet_area, fillets
from morphogen.seeding import SeedLike, make_rng

# ----------------------------------------------------------------------------------------
# Closed forms


def reentrant_honeycomb(angle: float, length_ratio: float = 2.0, thickness_ratio: float = 0.1,
                        *, hinging: float = math.inf, stretching: bool = True) -> dict:  # fmt: skip
    """The in-plane elasticity of the honeycomb of Gibson & Ashby (1997) with the three
    mechanisms of Masters & Evans (1996), over the Young's modulus of its walls: inclined
    ribs of length ``l`` at ``angle`` ``θ`` (degrees) from axis 1 (negative: re-entrant
    cells), ribs of length ``h = length_ratio l`` along axis 2, all ``t = thickness_ratio
    l`` thick (per unit depth). The inclined ribs bend (flexure, ``K_f = (t/l)^3``), turn
    about their joints against springs (hinging, the force constant ``hinging = K_h``
    over the modulus; ``inf``: none) and stretch (``K_s = t/l``; the ribs ``h`` stretch
    under a load along 2), each over the modulus of the walls. With ``c_n = 1/K_f +
    1/K_h``, ``c_a = 1/K_s``, ``s = sin θ``, ``c = cos θ``, ``r = h / l``::

        E1 = c / ((r + s)(c_n s^2 + c_a c^2))
        E2 = (r + s) / (c (c_n c^2 + c_a s^2 + 2 r c_a))
        nu12 = s c^2 (c_n - c_a) / ((r + s)(c_n s^2 + c_a c^2))
        nu21 = s (r + s)(c_n - c_a) / (c_n c^2 + c_a s^2 + 2 r c_a)

    (``nu12 / E1 = nu21 / E2``); flexure alone gives Gibson and Ashby's ``nu12 = c^2 / ((r
    + s) s)``, ``nu21 = (r + s) s / c^2``, ``E1 = (t/l)^3 c / ((r + s) s^2)``, ``E2 =
    (t/l)^3 (r + s) / c^3`` and ``G12 = (t/l)^3 (r + s) / (r^2 (1 + 2r) c)``. The kinematic
    ratios of the hinged path (rigid ribs, ``θ`` the free angle) are those of flexure."""
    th = math.radians(float(angle))
    r, k = float(length_ratio), float(thickness_ratio)
    s, c = math.sin(th), math.cos(th)
    if not (-90.0 < float(angle) < 90.0 and r + s > 0.0 and r >= 0.0):
        raise ValueError("reentrant_honeycomb: an angle in (-90, 90) degrees, h / l + sin > 0")
    if not 0.0 < k:
        raise ValueError("reentrant_honeycomb: a positive thickness ratio")
    cn = 1.0 / k**3 + (0.0 if math.isinf(hinging) else 1.0 / float(hinging))
    ca = 1.0 / k if stretching else 0.0
    out = {
        "E1": c / ((r + s) * (cn * s * s + ca * c * c)),
        "E2": (r + s) / (c * (cn * c * c + ca * s * s + 2.0 * r * ca)),
        "nu12": s * c * c * (cn - ca) / ((r + s) * (cn * s * s + ca * c * c)),
        "nu21": s * (r + s) * (cn - ca) / (cn * c * c + ca * s * s + 2.0 * r * ca),
        "G12": k**3 * (r + s) / (r * r * (1.0 + 2.0 * r) * c) if r > 0.0 else math.inf,
    }
    if s != 0.0:
        out["nu12_kinematic"] = c * c / ((r + s) * s)
    out["nu21_kinematic"] = (r + s) * s / (c * c)
    return out


def double_arrowhead(angle: float, length_ratio: float = 0.75, flats: float = 0.0) -> dict:
    """The double arrowhead (double-V) of rigid ribs on hinges (Larsen et al. 1997): two
    nested chevrons of half span ``a``, the outer ribs ``l1`` at ``angle`` ``θ1`` from axis 1,
    the inner ribs ``l2 = length_ratio l1`` at ``θ2``, ``cos θ2 = cos θ1 / length_ratio``,
    their tips joined, the cell ``2a`` wide and ``p = l1 sin θ1 - l2 sin θ2`` high (per
    unit ``l1``). Opening the span at fixed ribs is its mechanism: ``nu12 = -cot θ1 cot
    θ2`` and ``nu21 = -tan θ1 tan θ2``, negative at every angle. ``flats``: the length of the
    flat ribs of a cell, at its tip and at its foot together (over ``l1``): the cell is ``2a +
    flats`` wide, the span opens as before, and ``nu12`` is ``1 + flats / 2a`` times larger,
    ``nu21`` as many times smaller."""
    t1 = math.radians(float(angle))
    q, flat = float(length_ratio), float(flats)
    if not flat >= 0.0:
        raise ValueError("double_arrowhead: flats of at least 0")
    if not (0.0 < float(angle) < 90.0 and math.cos(t1) < q < 1.0):
        raise ValueError(
            "double_arrowhead: an angle in (0, 90) degrees and cos(angle) < length_ratio < 1"
        )
    t2 = math.acos(math.cos(t1) / q)
    a = math.cos(t1)
    p = math.sin(t1) - q * math.sin(t2)
    wider = 1.0 + flat / (2.0 * a)
    return {
        "angle_inner": math.degrees(t2),
        "period_1": 2.0 * a + flat,
        "period_2": p,
        "nu12_kinematic": -wider / (math.tan(t1) * math.tan(t2)),
        "nu21_kinematic": -math.tan(t1) * math.tan(t2) / wider,
    }


def arrowhead_parameters(half_span: float, inner_height: float, period: float) -> dict:
    """The parameters of the double arrowheads of :class:`AuxeticLattice` (``rib_length``,
    ``angle``, ``length_ratio``) from the lengths of a drawing: the ``half_span`` of the
    chevrons (the run of a sloping rib, without the flats), the ``inner_height`` that an inner
    rib climbs, and the ``period`` between two chevrons of one kind; an outer rib climbs the
    sum of both heights."""
    a, h2, h1 = float(half_span), float(inner_height), float(period)
    if not (a > 0 and h2 > 0 and h1 > 0):
        raise ValueError("arrowhead_parameters: positive lengths")
    outer = math.hypot(a, h1 + h2)
    return {
        "rib_length": outer,
        "angle": math.degrees(math.atan2(h1 + h2, a)),
        "length_ratio": math.hypot(a, h2) / outer,
    }


#: The chiral lattices whose rigid-node model has a closed form
_CHIRAL_FORMS = ("hexachiral", "tetrachiral", "anti_tetrachiral")


def chiral_lattice(cell: str, ligament: float, radius: float, thickness: float) -> dict:
    """The rigid-node model of the chiral lattices (Prall & Lakes 1997): rigid nodes of
    radius ``r`` (the mid-line of their rings) that turn by ``φ``, ligaments of free length
    ``L`` tangent to them, ``t`` thick, bending as beams clamped in the nodes (per unit
    depth, over the modulus of the walls), ``D`` the spacing of the nodes (``sqrt(L^2 +
    4 r^2)``, chiral; ``L``, anti-chiral). A ligament does not stretch when the strain
    ``ε`` and the turn satisfy ``e . ε d + 2 r φ = 0`` (``e`` its direction, ``d`` the vector
    of its nodes): the strains that satisfy these constraints for some ``φ`` bend the
    ligaments only (soft), the others stretch them. Thin ligaments (``t / L → 0``) give:

    * hexachiral (three families of ligaments, one soft strain: the dilatation): ``ν = -1``
      and ``E = 4 K = (√3 / 2) (t/L)^3 (D/r)^2``, isotropic;
    * tetrachiral (two families, two soft strains): a stress along an axis of the lattice
      shears it, ``ε12 = -(cos β / 2 sin β)(ε11 - ε22)`` (``β`` the angle of the ligaments
      to the axes, ``tan β = -2r / L``), and its Poisson's ratio vanishes: ``ν12 = 0``,
      ``E1 = (1 / 4) (t/L)^3 (D/r)^2``; with the shear prevented, ``ν12 = -1``;
    * anti-tetrachiral (two families along the axes, neighbours turning the other way):
      ``ν12 = -1`` and ``E1 = (1 / 6) (t/L)^3 (L/r)^2``, the shear soft as well.

    Along the mechanism path (the wrap of the ligaments on the turning nodes, at fixed
    ligament length) the lattices contract isotropically: ``ν = -1`` exactly. The
    trichiral and anti-trichiral lattices have two nodes per cell that move apart: their
    ratios are those of their frames (positive for the trichiral lattice and for long
    anti-trichiral ligaments, as measured by Alderson et al. 2010)."""
    L, r, t = float(ligament), float(radius), float(thickness)
    if not (L > 0.0 and r > 0.0 and t > 0.0):
        raise ValueError("chiral_lattice: positive ligament length, radius and thickness")
    out = {"nu12_kinematic": -1.0, "nu21_kinematic": -1.0}
    if cell not in _CHIRAL_FORMS:
        return out
    k3 = (t / L) ** 3
    spacing = L if cell == "anti_tetrachiral" else math.sqrt(L * L + 4.0 * r * r)
    if cell == "hexachiral":
        young, nu, bulk = math.sqrt(3.0) / 2.0 * k3 * (spacing / r) ** 2, -1.0, None
    elif cell == "tetrachiral":
        young, nu, bulk = 0.25 * k3 * (spacing / r) ** 2, 0.0, 0.125 * k3 * (spacing / r) ** 2
    else:
        young, nu, bulk = k3 * (L / r) ** 2 / 6.0, -1.0, None
    out.update({"E1": young, "E2": young, "nu12": nu, "nu21": nu, "spacing": spacing,
                "bulk": young / 4.0 if bulk is None else bulk})  # fmt: skip
    return out


def reentrant_lattice_3d(angle: float, length_ratio: float = 2.0,
                         radius_ratio: float | None = None) -> dict:  # fmt: skip
    """The re-entrant lattice of space of bow-ties in the planes xz and yz: columns of
    struts ``h = length_ratio l`` along z on a square grid of spacing ``l cos θ``, the top of
    each joined to the bottoms of its four neighbours by struts ``l`` at ``angle`` ``θ``
    from the plane xy (negative: re-entrant), the neighbouring columns shifted by ``h + l
    sin θ``. The two families of inclined struts share the period along z, so that one
    angle moves the cell: ``nu_xy = -1``, ``nu_xz = c^2 / ((r + s) s)`` and ``nu_zx = (r +
    s) s / c^2`` (those of the honeycomb). Thin struts of radius ``radius_ratio l`` bending
    on this mechanism give ``E_x = E_y = 6π (ρ/l)^4 / ((r + s) s^2)`` and ``E_z = 6π
    (ρ/l)^4 (r + s) / c^4`` (over the modulus of the struts)."""
    th = math.radians(float(angle))
    r = float(length_ratio)
    s, c = math.sin(th), math.cos(th)
    if not (-90.0 < float(angle) < 90.0 and r + s > 0.0 and s != 0.0):
        raise ValueError("reentrant_lattice_3d: an angle in (-90, 90) degrees, not 0, and "
                         "h / l + sin > 0")  # fmt: skip
    out = {
        "nu12_kinematic": -1.0,
        "nu13_kinematic": c * c / ((r + s) * s),
        "nu31_kinematic": (r + s) * s / (c * c),
    }
    if radius_ratio is not None:
        k4 = 6.0 * math.pi * float(radius_ratio) ** 4
        out.update({"E1": k4 / ((r + s) * s * s), "E3": k4 * (r + s) / c**4,
                    "nu12": -1.0, "nu13": out["nu13_kinematic"],
                    "nu31": out["nu31_kinematic"]})  # fmt: skip
    return out


def double_arrowhead_3d(angle: float, length_ratio: float = 0.75, flats: float = 0.0) -> dict:
    """The double arrowhead of space, chevrons in the planes xz and yz sharing their tips:
    the half spans along x and y share the period along z, so that ``nu_xy = -1``, ``nu_xz =
    -cot θ1 cot θ2`` and ``nu_zx = -tan θ1 tan θ2`` (those of :func:`double_arrowhead`, with
    its ``flats``)."""
    plane = double_arrowhead(angle, length_ratio, flats)
    return {
        "angle_inner": plane["angle_inner"],
        "nu12_kinematic": -1.0,
        "nu13_kinematic": plane["nu12_kinematic"],
        "nu31_kinematic": plane["nu21_kinematic"],
    }


def _unit_vertices(unit: str, size: float, aspect: float, rhombus_angle: float) -> np.ndarray:
    """The vertices of a rigid unit, centred, counterclockwise, in its closed position:
    a square of side ``a``, a rectangle ``a x b`` (``b = aspect a``), a rhombus of side ``a``
    and acute angle ``rhombus_angle`` (its diagonals along the axes) or an equilateral
    triangle of side ``a``."""
    a = float(size)
    if unit == "squares":
        h = 0.5 * a
        return np.array([[h, -h], [h, h], [-h, h], [-h, -h]])
    if unit == "rectangles":
        hx, hy = 0.5 * a, 0.5 * a * float(aspect)
        return np.array([[hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
    if unit == "rhombi":
        half = math.radians(float(rhombus_angle)) / 2.0
        p, q = a * math.cos(half), a * math.sin(half)
        return np.array([[p, 0.0], [0.0, q], [-p, 0.0], [0.0, -q]])
    if unit == "triangles":
        rho = a / math.sqrt(3.0)
        ang = np.radians([-90.0, 30.0, 150.0])
        return rho * np.column_stack([np.cos(ang), np.sin(ang)])
    raise ValueError(f"unit: one of {UNITS}")


def _rot(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _unit_neighbours(vertices: np.ndarray, psi: float) -> np.ndarray:
    """The vectors from a unit turned by ``ψ`` to its neighbours turned by ``-ψ`` across its
    edges: ``T_k = R(ψ) v_k + R(-ψ) v_{k+1}``, the unit and its neighbour joined at the
    vertex ``v_k`` of the first."""
    n = len(vertices)
    return np.array([_rot(psi) @ vertices[k] + _rot(-psi) @ vertices[(k + 1) % n]
                     for k in range(n)])  # fmt: skip


def rotating_cell(unit: str, size: float, opening: float, aspect: float = 1.0,
                  rhombus_angle: float = 60.0) -> dict:  # fmt: skip
    """The rectangular cell of rigid units joined at their vertices, opened by the angle
    ``opening`` ``θ`` (degrees) between neighbouring units (0: closed, the units tiling the
    plane): the units turn by ``±θ / 2`` from their closed positions, alternately. Gives the
    periods, the centres of the units and their turns (rows) and the vertices of the
    unit."""
    v = _unit_vertices(unit, size, aspect, rhombus_angle)
    psi = 0.5 * math.radians(float(opening))
    t = _unit_neighbours(v, psi)
    if unit == "triangles":
        a1, a2 = t[0] - t[1], t[1] - t[2]  # the lattice of the units turned by +ψ
        length = float(np.linalg.norm(a1))
        period = np.array([length, length * math.sqrt(3.0)])
        # the rectangular cell holds two primitive cells: rotate the lattice so that a1 is
        # along x (the units with it)
        phi = -math.atan2(a1[1], a1[0])
        rot = _rot(phi)
        base = [
            (np.zeros(2), +1),
            (rot @ t[0], -1),
            (rot @ (a1 + a2), +1),
            (rot @ (a1 + a2 + t[0]), -1),
        ]
        turn = phi  # the units turn with the lattice
    elif unit == "rhombi":  # T_0 = (X, Y), T_1 = (-X, Y): a cell 2X by 2Y of two units
        period = 2.0 * np.abs(t[0])
        base = [(np.zeros(2), +1), (t[0], -1)]
        turn = 0.0
    else:  # T_0 along x, T_1 along y: a cell of four units
        period = 2.0 * np.array([abs(t[0][0]), abs(t[1][1])])
        base = [(np.zeros(2), +1), (t[0], -1), (t[1], -1), (t[0] + t[1], +1)]
        turn = 0.0
    centres = np.array([c for c, _ in base])
    signs = np.array([s for _, s in base], dtype=float)
    return {"period": period, "centres": centres, "signs": signs, "psi": psi, "turn": turn,
            "vertices": v}  # fmt: skip


def rotating_units(unit: str, opening: float, aspect: float = 1.0, rhombus_angle: float = 60.0,
                   hinge_stiffness: float | None = None, size: float = 1.0) -> dict:  # fmt: skip
    """The rigid units joined by hinges (Grima & Evans 2000, 2006; Grima et al. 2005; Attard
    & Grima 2008): the periods ``L1``, ``L2`` of their rectangular cell along the opening
    angle ``θ`` (degrees), their kinematic Poisson's ratios ``nu12 = -m2 / m1``, ``m_i = d
    ln L_i / dψ`` (``ψ = θ / 2``, each unit turning by ``±ψ``) and, with hinges of
    rotational stiffness ``k_h`` (per unit depth), the moduli of the single mechanism ``E_i
    = K / m_i^2``, ``K = 4 k_h n_h / (L1 L2)`` (``n_h`` hinges per cell, each turned by
    ``2ψ``). Squares: ``nu = -1`` and ``E = 8 k_h / (a^2 (1 - sin θ))``; rectangles ``a x
    b`` (``b = aspect a``), with half sides ``p = a / 2``, ``q = b / 2``, and rhombi of
    half diagonals ``p``, ``q``: ``nu12 = -(p^2 cos^2ψ - q^2 sin^2ψ) / (q^2 cos^2ψ - p^2
    sin^2ψ)``; triangles: ``nu = -1``."""
    cell = rotating_cell(unit, size, opening, aspect, rhombus_angle)
    period = cell["period"]
    h = 1e-6
    lo = rotating_cell(unit, size, opening - math.degrees(2 * h), aspect, rhombus_angle)
    hi = rotating_cell(unit, size, opening + math.degrees(2 * h), aspect, rhombus_angle)
    m = (np.log(hi["period"]) - np.log(lo["period"])) / (2.0 * h)
    out = {"period_1": float(period[0]), "period_2": float(period[1])}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["nu12_kinematic"] = float(-m[1] / m[0])
        out["nu21_kinematic"] = float(-m[0] / m[1])
    if unit in ("rectangles", "rhombi"):  # the closed form of the ratio
        v = cell["vertices"]
        p, q = (abs(v[0][0]), abs(v[0][1])) if unit == "rectangles" else (v[0][0], v[1][1])
        psi = cell["psi"]
        c2, s2 = math.cos(psi) ** 2, math.sin(psi) ** 2
        den = q * q * c2 - p * p * s2
        if den != 0.0:
            out["nu12_kinematic"] = -(p * p * c2 - q * q * s2) / den
            out["nu21_kinematic"] = 1.0 / out["nu12_kinematic"]
    if hinge_stiffness is not None:
        units = len(cell["centres"])
        hinges = units * len(cell["vertices"]) / 2.0
        stiffness = 4.0 * float(hinge_stiffness) * hinges / float(period[0] * period[1])
        with np.errstate(divide="ignore"):
            out["E1"] = float(stiffness / m[0] ** 2)
            out["E2"] = float(stiffness / m[1] ** 2)
        out["nu12"], out["nu21"] = out["nu12_kinematic"], out["nu21_kinematic"]
    return out


def hinge_stiffness(width: float, length: float | None = None, young: float = 1.0) -> float:
    """The rotational stiffness of a hinge, a neck of ``width`` and ``length`` (default: its
    width) bending as a beam per unit depth: ``E w^3 / (12 l)``."""
    w = float(width)
    return float(young) * w**3 / (12.0 * (w if length is None else float(length)))


def kinematic_poisson(periods) -> np.ndarray:
    """The kinematic Poisson's ratios ``nu_ij = -(d ln L_j) / (d ln L_i)`` of a mechanism
    from the logarithmic rates of its periods ``d ln L_i`` (a vector: ``nu[i, j]``)."""
    m = np.asarray(periods, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -m[None, :] / m[:, None]


# ----------------------------------------------------------------------------------------
# Cells of lattices


@dataclass
class Cell:
    """A cell of a lattice: its graph of beams, its extra shapes (the rings of chiral
    nodes, the spheres of nodes in space) and the logarithmic periods along its mechanism."""

    graph: S.CellGraph
    extra: list
    dimension: int

    @property
    def period(self) -> np.ndarray:
        return self.graph.period


def _ribs(points, pairs) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    return np.array([[pts[i], pts[j]] for i, j in pairs])


def _reentrant(l, h, theta, t, link=None) -> Cell:
    s, c = math.sin(theta), math.cos(theta)
    link = h if link is None else link
    p1, p2 = 2.0 * l * c, h + link + 2.0 * l * s
    a = np.array([0.25 * p1, 0.25 * p2 - 0.5 * h])
    up, right, left = np.array([0.0, h]), np.array([l * c, l * s]), np.array([-l * c, l * s])
    b = a + up
    cc = b + right
    d = cc + np.array([0.0, link])
    ends = [[a, b], [b, cc], [b, b + left], [cc, d], [d, d + right], [d, d + left]]
    return Cell(S.CellGraph.of([p1, p2], ends, t), [], 2)


def _reentrant_hybrid(l, h, theta, t, link) -> Cell:
    """Columns along axis 1 of convex and of re-entrant cells in turn: the ribs ``h`` at ``x1 =
    0`` across each, the links between two columns half a cell further."""
    half, depth = l * math.cos(theta), l * math.sin(theta)
    period = np.array([2.0 * half, 2.0 * (h + link)])
    centres = 0.25 * period[1] * np.array([1.0, 3.0])
    ends = []
    for centre, side in zip(centres, (1.0, -1.0), strict=True):  # convex, then re-entrant
        feet = [np.array([0.0, centre + s * 0.5 * h]) for s in (-1.0, 1.0)]
        ends.append(feet)
        for s, foot in zip((-1.0, 1.0), feet, strict=True):
            knee = np.array([half, foot[1] + s * side * depth])
            ends += [[foot, knee], [knee, foot + np.array([period[0], 0.0])]]
    # the knees of two neighbouring columns move together: the links keep their length
    low = centres[0] + 0.5 * h + depth
    ends.append([np.array([half, low]), np.array([half, low + link])])
    high = centres[1] + 0.5 * h - depth
    ends.append([np.array([half, high]), np.array([half, high + link])])
    return Cell(S.CellGraph.of(period, ends, t), [], 2)


def _reentrant_stiffened(l, h, theta, t, link, skew) -> Cell:
    """Columns along axis 1 of re-entrant cells whose two vertices are moved along it in opposite
    directions by ``skew`` half periods and joined by an inclined rib, each column the image of its
    neighbours in a mirror."""
    half, depth = l * math.cos(theta), l * math.sin(theta)
    pitch = h + link + 2.0 * depth
    period = np.array([2.0 * half, 2.0 * pitch])
    ends = []
    for centre, mirror in ((0.5 * pitch, 1.0), (1.5 * pitch, -1.0)):
        low = np.array([half * (1.0 + skew * mirror), centre - 0.5 * h - depth])
        high = np.array([half * (1.0 - skew * mirror), centre + 0.5 * h + depth])
        foot = np.array([0.0, centre - 0.5 * h])
        head = np.array([0.0, centre + 0.5 * h])
        along = np.array([period[0], 0.0])
        ends += [[foot, head], [foot, low], [low, foot + along], [head, high],
                 [high, head + along], [low, high],
                 [high, high + np.array([0.0, link])]]  # fmt: skip
    return Cell(S.CellGraph.of(period, ends, t), [], 2)


def _arrowhead(l1, ratio, theta, t, tip_flat=0.0, foot_flat=0.0) -> Cell:
    a = l1 * math.cos(theta)
    d1 = l1 * math.sin(theta)
    t2 = math.acos(math.cos(theta) / ratio)
    d2 = ratio * l1 * math.sin(t2)
    p = d1 - d2
    width = 2.0 * a + tip_flat + foot_flat
    tip = np.array([0.25 * width, 0.5 * p])  # the shared tip, inside the cell
    ends = []
    for side in (1.0, -1.0):  # the ribs of each side, from their end of the flat of the tip
        start = tip + np.array([0.5 * side * tip_flat, 0.0])
        ends += [[start, start + np.array([side * a, y])] for y in (d2, d2 + p)]
    if tip_flat > 0.0:
        half = np.array([0.5 * tip_flat, 0.0])
        ends.append([tip - half, tip + half])
    if foot_flat > 0.0:
        foot = tip + np.array([0.5 * tip_flat + a, d2])
        ends.append([foot, foot + np.array([foot_flat, 0.0])])
    return Cell(S.CellGraph.of([width, p], ends, t), [], 2)


#: The sites of a honeycomb in its rectangular cell (fractions; the first and third of one
#: sublattice, bonded along 90, 210 and 330 degrees to the others) and their handedness
_HONEYCOMB_SITES = [((0.25, 1.0 / 12.0), 1), ((0.25, 5.0 / 12.0), -1), ((0.75, 7.0 / 12.0), 1),
                    ((0.75, 11.0 / 12.0), -1)]  # fmt: skip


def _star(arms, e, alpha, link, t) -> Cell:
    """Stars of ``arms`` points, edges ``e`` making ``alpha`` with the radius at each point,
    their re-entrant vertices joined to those of their neighbours by ribs ``link``."""
    half = math.pi / arms
    rho = e * math.sin(alpha) / math.sin(half)  # the re-entrant vertices
    big = e * (math.cos(alpha) + math.sin(alpha) / math.tan(half))  # the points
    spacing = 2.0 * rho + link

    def star(centre, phase):
        out = []
        for k in range(arms):
            g = phase + 2.0 * math.pi * k / arms
            u = np.array([math.cos(g), math.sin(g)])
            inner = centre + rho * u
            for side in (-1.0, 1.0):
                gp = g + side * half
                out.append([inner, centre + big * np.array([math.cos(gp), math.sin(gp)])])
            if link > 0.0:
                out.append([inner, inner + 0.5 * link * u])
        return out

    if arms == 4:
        period = np.array([spacing, spacing])
        ends = star(0.5 * period, 0.0)
    elif arms == 6:
        period = np.array([spacing, spacing * math.sqrt(3.0)])
        ends = star(0.25 * period, 0.0) + star(0.75 * period, 0.0)
    else:  # three points: the stars on the two sites of a honeycomb, facing each other
        period = np.array([spacing * math.sqrt(3.0), 3.0 * spacing])
        ends = []
        for (fx, fy), hand in _HONEYCOMB_SITES:
            phase = 0.5 * math.pi if hand > 0 else -0.5 * math.pi
            ends += star(np.array([fx, fy]) * period, phase)
    return Cell(S.CellGraph.of(period, ends, t), [], 2)


def _missing_rib(c, theta, t) -> Cell:
    a = 2.0 * c * math.cos(theta)
    period = np.array([2.0 * a, 2.0 * a])
    ends = []
    for i in range(2):
        for j in range(2):
            centre = np.array([(i + 0.5) * a, (j + 0.5) * a])
            turn = theta if (i + j) % 2 == 0 else -theta
            for k in range(4):
                g = turn + 0.5 * math.pi * k
                ends.append([centre, centre + c * np.array([math.cos(g), math.sin(g)])])
    return Cell(S.CellGraph.of(period, ends, t), [], 2)


def _chiral(cell, L, r, t, t_ring) -> Cell:
    anti = cell.startswith("anti")
    spacing = L if anti else math.sqrt(L * L + 4.0 * r * r)
    skew = 0.0 if anti else math.atan2(2.0 * r, L)
    if cell in ("tetrachiral", "anti_tetrachiral"):
        if anti:
            period = np.array([2.0, 2.0]) * spacing
            sites = [((0.25, 0.25), 1), ((0.75, 0.25), -1), ((0.25, 0.75), -1),
                     ((0.75, 0.75), 1)]  # fmt: skip
        else:
            period = np.array([1.0, 1.0]) * spacing
            sites = [((0.5, 0.5), 1)]
        bonds = {1: (0.0, 90.0), -1: (0.0, 90.0)}
    elif cell == "hexachiral":
        period = np.array([1.0, math.sqrt(3.0)]) * spacing
        sites = [((0.25, 0.25), 1), ((0.75, 0.75), 1)]
        bonds = {1: (0.0, 60.0, 120.0)}
    else:  # trichiral, anti_trichiral: a honeycomb of nodes, bonds from the first sites
        period = np.array([math.sqrt(3.0), 3.0]) * spacing
        sites = [(f, h if anti else 1) for f, h in _HONEYCOMB_SITES]
        bonds = {1: (90.0, 210.0, 330.0), -1: (90.0, 210.0, 330.0)}
    ends, roles = [], []
    nodes = [np.asarray(f) * period for f, _ in sites]
    hand = [h for _, h in sites]
    tri = cell in ("trichiral", "anti_trichiral")
    for k, (centre, h) in enumerate(zip(nodes, hand, strict=True)):
        if tri and k % 2 == 1:
            continue  # the bonds of a honeycomb leave its first sites only
        for g in bonds[h]:
            gamma = math.radians(g)
            beta = gamma - skew
            n = np.array([-math.sin(beta), math.cos(beta)])
            e = np.array([math.cos(beta), math.sin(beta)])
            side = h if anti else 1.0
            start = centre + side * r * n
            end = start + L * e
            # the other node: the same side of the ligament (anti-chiral) or the other one
            other = end - side * r * n if anti else end + r * n
            ends += [[start, end], [centre, start], [other, end]]
            roles += [S.RIB, S.ARM, S.ARM]
    graph = S.CellGraph.of(period, ends, t, roles)
    extra = [S.annulus(c, r - 0.5 * t_ring, r + 0.5 * t_ring) for c in nodes]
    return Cell(graph, extra, 2)


def _reentrant_3d(l, h, theta, t) -> Cell:
    s, c = math.sin(theta), math.cos(theta)
    step, rise = l * c, h + l * s
    period = np.array([2.0 * step, 2.0 * step, 2.0 * rise])
    ends = []
    for i in range(2):
        for j in range(2):
            base = np.array([(i + 0.5) * step, (j + 0.5) * step, (0.5 + (i + j) % 2) * rise])
            half = np.array([0.0, 0.0, 0.5 * h])
            bottom, top = base - half, base + half
            ends.append([bottom, top])
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ends.append([top, top + np.array([dx * step, dy * step, l * s])])
    return Cell(S.CellGraph.of(period, ends, t), [], 3)


def _arrowhead_3d(l1, ratio, theta, t, tip_flat=0.0, foot_flat=0.0) -> Cell:
    a = l1 * math.cos(theta)
    d1 = l1 * math.sin(theta)
    d2 = ratio * l1 * math.sin(math.acos(math.cos(theta) / ratio))
    p = d1 - d2
    width = 2.0 * a + tip_flat + foot_flat
    period = np.array([width, width, p])
    tip = np.array([0.25 * width, 0.25 * width, 0.5 * p])
    ends = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        along = np.array([dx, dy, 0.0])
        start = tip + 0.5 * tip_flat * along  # the end of an arm of the flat cross of the tip
        foot = start + a * along + np.array([0.0, 0.0, d2])
        ends += [[start, foot], [start, foot + np.array([0.0, 0.0, p])]]
        if tip_flat > 0.0:
            ends.append([tip, start])
        if foot_flat > 0.0 and dx + dy > 0:
            ends.append([foot, foot + foot_flat * along])
    return Cell(S.CellGraph.of(period, ends, t), [], 3)


def _chiral_3d(L, r, t) -> Cell:
    skew = math.atan2(2.0 * r, L)
    spacing = math.sqrt(L * L + 4.0 * r * r)
    period = np.full(3, spacing)
    centre = 0.5 * period
    ends, roles = [], []
    for k in range(3):  # x-ligaments offset in y, y-ligaments in z, z-ligaments in x
        a, b = k, (k + 1) % 3
        e = np.zeros(3)
        n = np.zeros(3)
        e[a], e[b] = math.cos(-skew), math.sin(-skew)
        n[a], n[b] = -math.sin(-skew), math.cos(-skew)
        start = centre + r * n
        end = start + L * e
        ends += [[start, end], [centre, start], [end + r * n, end]]
        roles += [S.RIB, S.ARM, S.ARM]
    graph = S.CellGraph.of(period, ends, t, roles)
    extra = [S.annulus(centre, 0.0, r + 0.5 * t)]
    return Cell(graph, extra, 3)


#: The cells of :class:`AuxeticLattice`: of the plane, and of space
CELLS_2D = ("re_entrant", "double_arrowhead", "star_3", "star_4", "star_6", "missing_rib",
            "tetrachiral", "hexachiral", "trichiral", "anti_tetrachiral",
            "anti_trichiral", "re_entrant_hybrid", "re_entrant_stiffened")  # fmt: skip
CELLS_3D = ("re_entrant_3d", "double_arrowhead_3d", "chiral_3d")
CHIRAL = ("tetrachiral", "hexachiral", "trichiral", "anti_tetrachiral", "anti_trichiral",
          "chiral_3d")  # fmt: skip
#: The cells of the plane of inclined ribs and of ribs ``h`` across their columns, joined by links
RE_ENTRANT = ("re_entrant", "re_entrant_hybrid", "re_entrant_stiffened")
#: The default angle of each cell (degrees)
DEFAULT_ANGLES = {"re_entrant": -30.0, "re_entrant_3d": -30.0, "double_arrowhead": 60.0,
                  "double_arrowhead_3d": 60.0, "star_3": 10.0, "star_4": 12.0, "star_6": 5.0,
                  "missing_rib": 15.0, "re_entrant_hybrid": 20.0,
                  "re_entrant_stiffened": -20.0}  # fmt: skip
#: The default length ratio of each cell: h / l of re-entrant cells, l2 / l1 of arrowheads,
#: the links of the stars over their edges
DEFAULT_RATIOS = {"re_entrant": 2.0, "re_entrant_3d": 2.0, "double_arrowhead": 0.75,
                  "double_arrowhead_3d": 0.75, "star_3": 2.0, "star_4": 2.0,
                  "star_6": 2.0, "re_entrant_hybrid": 1.5,
                  "re_entrant_stiffened": 1.5}  # fmt: skip


def _whole_cells(domain: Domain, period, axes, name: str) -> None:
    """A periodic domain holds whole cells along the axes of the lattice."""
    lengths = np.asarray(domain.lengths, dtype=float)[list(axes)]
    ratio = lengths / np.asarray(period, dtype=float)
    if np.any(np.abs(ratio - np.rint(ratio)) > 1e-6 * np.maximum(ratio, 1.0)) or np.any(
        np.rint(ratio) < 1
    ):
        cell = " by ".join(f"{p:.6g}" for p in period)
        raise ValueError(
            f"{name}: a periodic domain holds whole cells of {cell} along "
            f"{''.join('xyz'[a] for a in axes)} (cell_domain gives one)"
        )


class _Cellular:
    """What the models of periodic cells share: the domain of whole cells, the structure
    of a realization, the measured fraction of a cell."""

    name: ClassVar[str] = ""

    def _cell(self) -> Cell:  # pragma: no cover (each model)
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        return self._cell().dimension

    def _axes(self) -> tuple[int, ...]:
        if self.dimension == 3:
            return (0, 1, 2)
        from morphogen.models.planar import plane_axes

        return plane_axes(self.axis)

    @property
    def period(self) -> np.ndarray:
        """The lengths of the rectangular cell (along the axes of its plane, or x, y, z)."""
        return self._cell().period.copy()

    def cell_domain(self, cells=1, thickness: float | None = None, periodic: bool = True,
                    origin=(0.0, 0.0, 0.0)) -> Domain:  # fmt: skip
        """A domain of ``cells`` whole cells along each axis of the lattice (one number or
        one per axis); for a cell of the plane, ``thickness`` along its axis (default: a
        tenth of its smallest period)."""
        period = self.period
        n = np.broadcast_to(np.asarray(cells, dtype=int), (len(period),))
        size = np.empty(3)
        if self.dimension == 3:
            size[:] = n * period
        else:
            axes = self._axes()
            size[list(axes)] = n * period
            size[self.axis] = 0.1 * float(period.min()) if thickness is None else thickness
        return Domain(tuple(size), origin=origin, periodic=periodic)

    def _structure(self, domain: Domain, shapes, graph, matrix: bool, seed_info,
                   summary: dict) -> S.ShapeStructure:  # fmt: skip
        if domain.periodic:
            _whole_cells(domain, self.period, self._axes(), self.name)
        table = S.ShapeTable.of(self.dimension, self.period, shapes, matrix)
        metadata = {"summary": summary}
        if graph is not None:
            metadata["cell_graph"] = graph.to_dict()
            metadata["framework"] = graph.framework().to_dict()
        return S.ShapeStructure(domain, table, axis=getattr(self, "axis", 2),
                                origin=domain.lower, model=self, seed=seed_info,
                                metadata=metadata)  # fmt: skip

    def cell_fraction(self, samples: int = 1_000_000, seed: int = 0) -> float:
        """The solid fraction of the cell, estimated on ``samples`` random points (unbiased,
        whatever the alignment of the ribs: a standard error below ``0.5 / sqrt(samples)``)."""
        micro = self.generate(self.cell_domain(1, periodic=True), seed=0)
        rng = np.random.default_rng(seed)
        points = micro.domain.lower + rng.random((int(samples), 3)) * micro.domain.lengths
        return float(np.mean(micro.contains(points)))

    def expected_count(self, domain: Domain) -> float:
        """The number of cells in the domain."""
        lengths = np.asarray(domain.lengths, dtype=float)[list(self._axes())]
        return float(np.prod(lengths / self.period))


@register
@dataclass(frozen=True)
class AuxeticLattice(_Cellular, Model):
    """Auxetic lattices of ribs (prisms of the plane) or struts (space), each with the
    parameter of its mechanism: re-entrant honeycombs, double arrowheads, connected stars,
    the missing rib lattice, the chiral lattices of rings and ligaments, and their
    counterparts in space.

    Cells of the plane (the prisms along ``axis``; ``thickness`` the thickness of the ribs):

    * ``re_entrant``: the honeycomb of Gibson & Ashby, inclined ribs ``rib_length`` (``l``)
      at ``angle`` from the first axis (negative: re-entrant cells), ribs ``h =
      length_ratio l`` along the second; every other of these ribs, the links between two
      columns of cells along the first axis, is ``link_ratio l`` long if it is given (as in the
      two cells that follow);
    * ``re_entrant_hybrid``: columns along the first axis of convex and of re-entrant cells in
      turn, the same ribs at ``angle`` and at ``-angle``: one widens as much as the other narrows,
      and the Poisson's ratios are zero;
    * ``re_entrant_stiffened``: columns of re-entrant cells whose two vertices are moved in
      opposite directions along the first axis (by ``skew`` half periods) and joined by a rib,
      each column mirroring its neighbours. Straight (``skew`` 0), this rib holds the mechanism;
      inclined, it lets the ribs ``h`` tilt, and the ratio along the first axis is ``1 -
      skew^2`` times that of the re-entrant cell;
    * ``double_arrowhead``: two nested chevrons sharing their tips, outer ribs ``l1`` at
      ``angle``, inner ribs ``length_ratio l1``; ``tip_flat`` and ``foot_flat`` put a flat
      rib between the two sides of each chevron at its tip, and between the feet of two
      neighbours (:func:`arrowhead_parameters`: the lengths of a drawing);
    * ``star_3``, ``star_4``, ``star_6``: stars of three, four or six points whose
      re-entrant vertices are joined to those of their neighbours by links ``length_ratio``
      edges long (default 2), edges ``rib_length`` making ``angle`` with the radius at each
      point (the half angle of the points: 0 for needles, up to ``90 - 180 / n`` for a
      regular polygon);
    * ``missing_rib``: crosses of four ribs ``rib_length`` turned alternately by ``±angle``,
      their ends joined (crosses on a square grid, the diagonals of every other square of a
      grid of squares and diagonals, the other ribs missing);
    * ``tetrachiral``, ``hexachiral``, ``trichiral``, ``anti_tetrachiral``,
      ``anti_trichiral``: rings of radius ``node_radius`` (``ring_thickness``) joined by
      ligaments ``rib_length`` tangent to them, on opposite sides (chiral) or on the same
      side (anti-chiral), on square, triangular or honeycomb lattices of nodes. ``wrap`` turns
      the nodes, winding each ligament on them by that angle: the free length ``L - 2 r
      wrap``, the mechanism.

    Cells of space (``thickness`` the diameter of the struts): ``re_entrant_3d`` (bow-ties in
    the planes xz and yz, columns ``h`` along z), ``double_arrowhead_3d`` (chevrons in the
    planes xz and yz, the flats of their shared tips crossed) and ``chiral_3d`` (spherical
    nodes on a cubic lattice, the ligaments along x offset along y, those along y along z,
    those along z along x).

    The ribs of the plane have round ends, so that their outer corners are round (half the
    thickness) and their inner ones sharp; ``corner_radius`` rounds the inner corners of the
    cells of straight ribs by circular fillets (:mod:`morphogen.models.ribs`). In cells of
    thick, short ribs a small radius changes the moduli and the Poisson's ratio by much; the
    closed forms and the frame of beams leave it out.

    The lattice is anchored at the lower corner of the domain; a periodic domain holds
    whole cells (:meth:`cell_domain`). The theory gives the periods, the fraction of thin
    ribs to first order, the kinematic Poisson's ratios of the mechanism and the closed
    forms of the small-strain moduli (re-entrant honeycomb: :func:`reentrant_honeycomb`;
    chiral lattices: :func:`chiral_lattice`; re-entrant lattice of space:
    :func:`reentrant_lattice_3d`); the frame of beams of the realizations
    (:meth:`~morphogen.models.shapes.ShapeStructure.frame`) gives them for every cell.
    """

    name = "auxetic_lattice"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "cells"

    cell: str = param(
        "re_entrant",
        doc="Cell: re_entrant, re_entrant_hybrid, re_entrant_stiffened, double_arrowhead, star_3, "
        "star_4, star_6, missing_rib, tetrachiral, hexachiral, trichiral, anti_tetrachiral, "
        "anti_trichiral (plane); re_entrant_3d, double_arrowhead_3d, chiral_3d (space)",
        kind="str",
    )
    rib_length: float = param(
        1.0,
        doc="Length of the ribs of the mechanism: the inclined ribs (re-entrant), the outer "
        "ribs (arrowhead), the edges of the stars, the arms of the crosses (missing rib), "
        "the ligaments (chiral)",
        unit="length",
    )
    angle: float | None = param(
        None,
        doc="Angle of the mechanism (degrees): of the inclined ribs from the first axis "
        "(negative: re-entrant), of the outer chevron, of the points of the stars, of the "
        "turn of the crosses (default per cell)",
    )
    length_ratio: float | None = param(
        None,
        doc="h / l of the re-entrant cells (default 2), inner over outer ribs of the "
        "arrowheads (default 0.75), links over edges of the stars (default 2)",
    )
    thickness: float = param(
        0.1, doc="Thickness of the ribs (plane) or diameter of the struts (space)", unit="length"
    )
    node_radius: float | None = param(
        None,
        doc="Chiral cells: radius of the rings (mid-line), or of the offset of the "
        "ligaments from the nodes in space (default: a quarter of the ligament)",
        unit="length",
    )
    ring_thickness: float | None = param(
        None, doc="Chiral cells: thickness of the rings (default: that of the ribs)", unit="length"
    )
    wrap: float = param(
        0.0,
        doc="Chiral cells: turn of the nodes winding each ligament on them (degrees), the "
        "mechanism: free length L - 2 r wrap",
    )
    axis: int = param(2, doc="Axis of the prisms of a cell of the plane: 0, 1 or 2", kind="int")
    corner_radius: float = param(
        0.0,
        doc="Cells of the plane of straight ribs: radius of the fillets of their inner corners "
        "(0: sharp; the outer corners have the radius of the round ends, half the thickness)",
        unit="length",
    )
    tip_flat: float = param(
        0.0,
        doc="Arrowheads: length of the flat rib between the two sides of a chevron, at its tip "
        "(0: a pointed tip)",
        unit="length",
    )
    foot_flat: float = param(
        0.0,
        doc="Arrowheads: length of the flat rib between the feet of two neighbouring chevrons "
        "(0: they meet at a point)",
        unit="length",
    )
    link_ratio: float | None = param(
        None,
        doc="Re-entrant cells of the plane: length over l of every other rib h, the links between "
        "two columns of cells along the first axis (default: length_ratio)",
    )
    skew: float = param(
        0.0,
        doc="re_entrant_stiffened: the shift along the first axis of the two vertices of a cell, "
        "in opposite directions, over half its period (0: a straight stiffener; below 1)",
    )

    # -- parameters --------------------------------------------------------------------

    def _validate(self) -> None:
        if self.cell not in CELLS_2D + CELLS_3D:
            raise ValueError(f"cell: one of {list(CELLS_2D + CELLS_3D)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        for value, label in ((self.rib_length, "rib_length"), (self.thickness, "thickness")):
            if not value > 0:
                raise ValueError(f"{label}: positive")
        angle, ratio = self.theta, self.ratio
        if self.cell in ("re_entrant", "re_entrant_3d"):
            if not -90.0 < angle < 90.0 or ratio + math.sin(math.radians(angle)) <= 0.0:
                raise ValueError(
                    "angle: in (-90, 90) degrees with length_ratio + sin(angle) > 0 (cells "
                    "that close)"
                )
            if self.cell == "re_entrant_3d" and angle == 0.0:
                raise ValueError("angle: not 0 for the re-entrant lattice of space")
        elif self.cell in RE_ENTRANT:
            if not -90.0 < angle < 90.0 or angle == 0.0:
                raise ValueError("angle: in (-90, 90) degrees, not 0")
            inner = -abs(angle) if self.cell == "re_entrant_hybrid" else angle
            if ratio + 2.0 * math.sin(math.radians(inner)) <= 0.0:
                raise ValueError("angle: length_ratio + 2 sin(angle) > 0 in the re-entrant cells "
                                 "(their two vertices apart)")  # fmt: skip
        elif self.cell.startswith("double_arrowhead"):
            if not 0.0 < angle < 90.0 or not math.cos(math.radians(angle)) < ratio < 1.0:
                raise ValueError(
                    "angle in (0, 90) degrees and cos(angle) < length_ratio < 1 (nested chevrons)"
                )
        elif self.cell.startswith("star"):
            arms = int(self.cell[-1])
            top = 90.0 - 180.0 / arms
            if not 0.0 < angle < top:
                raise ValueError(f"angle: the half angle of the points, in (0, {top:g}) degrees")
            reach = 2.0 * math.cos(math.radians(angle) + math.pi / arms)
            if ratio < reach - 1e-12:
                raise ValueError(
                    f"length_ratio: links of at least {reach:.4g} edges at this angle (the "
                    "points of neighbouring stars apart)"
                )
        elif self.cell == "missing_rib":
            if not 0.0 <= angle < 45.0:
                raise ValueError("angle: the turn of the crosses, in [0, 45) degrees")
        if self.cell in CHIRAL:
            r = self.radius
            if not r > 0.0:
                raise ValueError("node_radius: positive")
            if not self.free_length > 0.0:
                raise ValueError("wrap: leaves a ligament of positive free length")
            if self.ring_thickness is not None and not 0.0 < self.ring_thickness < 2.0 * r:
                raise ValueError("ring_thickness: positive, below the diameter of the rings")
            if self.cell.startswith("anti") and not 2.0 * r < self.free_length:
                raise ValueError("node_radius: rings apart (2 node_radius < free ligament)")
        elif self.wrap != 0.0 or self.node_radius is not None or self.ring_thickness is not None:
            raise ValueError("node_radius, ring_thickness and wrap: chiral cells only")
        if self.length_ratio is not None and self.cell not in DEFAULT_RATIOS:
            raise ValueError("length_ratio: re-entrant and arrowhead cells only")
        if self.link_ratio is not None:
            if self.cell not in RE_ENTRANT:
                raise ValueError(f"link_ratio: {', '.join(RE_ENTRANT)} only")
            closed = self.links + 2.0 * math.sin(math.radians(angle)) <= 0.0
            if not self.links > 0.0 or (self.cell == "re_entrant" and closed):
                raise ValueError("link_ratio: positive, with link_ratio + 2 sin(angle) > 0 in the "
                                 "re_entrant cell (vertices apart)")  # fmt: skip
        if self.skew != 0.0 and self.cell != "re_entrant_stiffened":
            raise ValueError("skew: the re_entrant_stiffened cell only")
        if not 0.0 <= self.skew < 1.0:
            raise ValueError("skew: in [0, 1)")
        if self.angle is not None and self.cell not in DEFAULT_ANGLES:
            raise ValueError("angle: not a parameter of the chiral cells (their mechanism: wrap)")
        if not (self.tip_flat >= 0.0 and self.foot_flat >= 0.0):
            raise ValueError("tip_flat, foot_flat: at least 0")
        if self.tip_flat + self.foot_flat > 0.0 and not self.cell.startswith("double_arrowhead"):
            raise ValueError("tip_flat, foot_flat: arrowhead cells only")
        if self.thickness >= 0.5 * self.rib_length:
            raise ValueError("thickness: below half the rib length")
        if not self.corner_radius >= 0.0:
            raise ValueError("corner_radius: at least 0")
        if self.corner_radius > 0.0:
            if self.cell in CHIRAL or self.cell in CELLS_3D:
                raise ValueError("corner_radius: cells of the plane of straight ribs only")
            fillets(self._cell().graph, self.corner_radius)

    @property
    def theta(self) -> float:
        """The angle of the mechanism (degrees; 0 for the chiral cells)."""
        if self.angle is not None:
            return float(self.angle)
        return DEFAULT_ANGLES.get(self.cell, 0.0)

    @property
    def ratio(self) -> float:
        if self.length_ratio is not None:
            return float(self.length_ratio)
        return DEFAULT_RATIOS.get(self.cell, 1.0)

    @property
    def links(self) -> float:
        """The length of the links of the re-entrant cells of the plane over their ribs."""
        return self.ratio if self.link_ratio is None else float(self.link_ratio)

    @property
    def radius(self) -> float:
        """The radius of the chiral nodes."""
        return 0.25 * self.rib_length if self.node_radius is None else float(self.node_radius)

    @property
    def free_length(self) -> float:
        """The free length of the chiral ligaments, ``L - 2 r wrap``."""
        return self.rib_length - 2.0 * self.radius * math.radians(self.wrap)

    @property
    def mechanism(self) -> str:
        """The parameter of the mechanism: ``wrap`` (chiral cells) or ``angle``."""
        return "wrap" if self.cell in CHIRAL else "angle"

    def _cell(self) -> Cell:
        return _cell_of(
            self.cell,
            self.rib_length,
            self.theta,
            self.ratio,
            self.thickness,
            self.radius,
            self.free_length,
            self.thickness if self.ring_thickness is None else self.ring_thickness,
            (self.tip_flat, self.foot_flat),
            (self.links, self.skew),
        )

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> S.ShapeStructure:
        _, seed_info = make_rng(seed)
        cell = self._cell()
        graph = cell.graph
        radius = 0.5 * self.thickness
        ends = np.stack([graph.nodes[graph.edges[:, 0]],
                         graph.nodes[graph.edges[:, 0]] + graph.vectors()], axis=1)  # fmt: skip
        shapes = [
            S.capsule(a, b, radius)
            for (a, b), role in zip(ends, graph.roles, strict=True)
            if role != S.ARM
        ]
        shapes += cell.extra
        if self.corner_radius > 0.0:
            shapes += fillets(graph, self.corner_radius)
        summary = {"cells": self.expected_count(domain)}
        summary.update({f"period_{k + 1}": float(p) for k, p in enumerate(cell.period)})
        return self._structure(domain, shapes, graph, False, seed_info, summary)

    # -- theory ------------------------------------------------------------------------

    def kinematic_rates(self, step: float = 1e-5) -> np.ndarray:
        """The logarithmic rates ``d ln L_i`` of the periods along the mechanism, per radian
        of its angle (central differences at fixed rib lengths; one-sided at the end of the
        range of the angle). The stiffened re-entrant cell moves along none of its parameters:
        its rates at a unit rate of the first period (zeros for a straight stiffener, which holds
        it)."""
        if self.cell == "re_entrant_stiffened":
            th = math.radians(self.theta)
            # each rib h tilts, the two vertices of a cell keep their distance: with the lengths y
            # and p - y of the two parts of the period p, and the depth d of the vertices, they
            # come together by 2 y (p - y) / (p d) per unit of p
            ratio = (1.0 - self.skew**2) * math.cos(th) ** 2 / (
                math.sin(th) * (0.5 * (self.ratio + self.links) + math.sin(th)))  # fmt: skip
            return np.array([1.0, -ratio]) if self.skew > 0.0 else np.zeros(2)
        key = "wrap" if self.cell in CHIRAL else "angle"
        value = self.wrap if key == "wrap" else self.theta
        return _rates(self, key, value, step)

    def first_order_fraction(self) -> float:
        """The fraction of the solid to first order in the thickness: the length of the
        ribs times their thickness per unit area (plus the rings and the fillets), or the
        volume of the thin struts (and spherical nodes) per unit volume."""
        cell = self._cell()
        length = cell.graph.material_length()
        size = float(np.prod(cell.period))
        t = self.thickness
        if cell.dimension == 2:
            solid = length * t
            if self.cell in CHIRAL:
                ring = self.thickness if self.ring_thickness is None else self.ring_thickness
                nodes = len(cell.extra)
                solid += nodes * 2.0 * math.pi * self.radius * ring
            if self.corner_radius > 0.0:
                solid += float(sum(fillet_area(c.angle, self.corner_radius)
                                   for c in corners(cell.graph)))  # fmt: skip
            return solid / size
        solid = length * math.pi * t * t / 4.0
        if self.cell == "chiral_3d":
            solid += 4.0 / 3.0 * math.pi * (self.radius + 0.5 * t) ** 3
        return solid / size

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The periods of the cell, the fraction of thin ribs to first order, the kinematic
        Poisson's ratios along the mechanism (``nu12_kinematic``: the contraction along the
        second axis of the lattice under a stress along the first) and the closed forms of
        the small-strain moduli over the modulus of the solid (``E1``, ``E2``, ``nu12``,
        ``nu21``, ``G12``; ``E3``, ``nu13``, ``nu31`` in space) where they are known."""
        cell = self._cell()
        out = {f"period_{k + 1}": float(p) for k, p in enumerate(cell.period)}
        out["volume_fraction_first_order"] = self.first_order_fraction()
        m = self.kinematic_rates()
        if not m.any():  # no mechanism
            return out
        nu = kinematic_poisson(m)
        if self.cell == "re_entrant_hybrid":  # axis 2 keeps its length along the mechanism
            out["nu12_kinematic"] = 0.0
        elif cell.dimension == 2:
            out["nu12_kinematic"], out["nu21_kinematic"] = float(nu[0, 1]), float(nu[1, 0])
        else:
            out["nu12_kinematic"] = float(nu[0, 1])
            out["nu13_kinematic"], out["nu31_kinematic"] = float(nu[0, 2]), float(nu[2, 0])
        l, t = self.rib_length, self.thickness
        if self.cell == "re_entrant":
            # the inclined ribs carry the loads of ribs h and links of their mean length
            forms = reentrant_honeycomb(self.theta, 0.5 * (self.ratio + self.links), t / l)
            keys = ("E1", "E2", "nu12", "nu21", "G12")
            out.update({k: forms[k] for k in keys[: 5 if self.links == self.ratio else 4]})
        elif self.cell == "re_entrant_3d":
            forms = reentrant_lattice_3d(self.theta, self.ratio, 0.5 * t / l)
            out.update({k: forms[k] for k in ("E1", "E3", "nu12", "nu13", "nu31")})
        elif self.cell in _CHIRAL_FORMS:
            forms = chiral_lattice(self.cell, self.free_length, self.radius, t)
            out.update({k: forms[k] for k in ("E1", "E2", "nu12", "nu21")})
        return out


def _rates(model, key: str, value: float, step: float) -> np.ndarray:
    """``d ln L_i`` per radian of the parameter ``key`` (degrees) of a model at ``value``."""
    delta = math.degrees(step)
    points = []
    for shift in (-delta, delta):
        try:
            points.append((shift, dataclasses.replace(model, **{key: value + shift}).period))
        except ValueError:  # beyond the range of the parameter: one-sided
            continue
    if len(points) == 2:
        return (np.log(points[1][1]) - np.log(points[0][1])) / (2.0 * step)
    if not points:
        raise ValueError(f"{key}: no neighbouring value along the mechanism")
    shift, period = points[0]
    return np.sign(shift) * (np.log(period) - np.log(model.period)) / step


def _cell_of(cell, l, angle, ratio, t, r, free, t_ring, flats=(0.0, 0.0),
             links=(1.0, 0.0)) -> Cell:  # fmt: skip
    th = math.radians(angle)
    if cell == "re_entrant":
        return _reentrant(l, ratio * l, th, t, links[0] * l)
    if cell == "re_entrant_hybrid":
        return _reentrant_hybrid(l, ratio * l, th, t, links[0] * l)
    if cell == "re_entrant_stiffened":
        return _reentrant_stiffened(l, ratio * l, th, t, links[0] * l, links[1])
    if cell == "double_arrowhead":
        return _arrowhead(l, ratio, th, t, *flats)
    if cell.startswith("star_"):
        return _star(int(cell[-1]), l, th, ratio * l, t)
    if cell == "missing_rib":
        return _missing_rib(l, th, t)
    if cell == "re_entrant_3d":
        return _reentrant_3d(l, ratio * l, th, t)
    if cell == "double_arrowhead_3d":
        return _arrowhead_3d(l, ratio, th, t, *flats)
    if cell == "chiral_3d":
        return _chiral_3d(free, r, t)
    return _chiral(cell, free, r, t, t_ring)


#: The units of :class:`RotatingUnits`
UNITS = ("squares", "rectangles", "rhombi", "triangles")
#: The largest opening of the units (degrees): squares, rectangles and rhombi fully open at
#: 90, triangles at 120 (the kagome lattice)
MAX_OPENING = {"squares": 90.0, "rectangles": 90.0, "rhombi": 90.0, "triangles": 120.0}
#: The part of the disc of a hinge outside its two units: the angles of their vertices at
#: the hinge sum to 180 degrees (quadrilaterals) or 120 (triangles)
_HINGE_OUTSIDE = {"squares": 0.5, "rectangles": 0.5, "rhombi": 0.5, "triangles": 2.0 / 3.0}


@register
@dataclass(frozen=True)
class RotatingUnits(_Cellular, Model):
    """Rigid units of the plane joined at their vertices by hinges, which counter-rotate
    when the structure is stretched: squares (Grima & Evans 2000), rectangles (Grima et al.
    2005), rhombi (Attard & Grima 2008) or equilateral triangles (Grima & Evans 2006),
    prisms along ``axis``.

    In its closed position (``opening`` 0) the units tile the plane; each turns by ``±opening
    / 2`` from it, alternately, so that the angle between the facing edges of two units at
    their hinge is the ``opening``, the parameter of the mechanism (up to 90 degrees for
    quadrilaterals, 120 for triangles: the kagome lattice). Each pair of neighbouring units
    shares one vertex, where a hinge of ``hinge_width`` joins them (a disc of that diameter
    in the realization; in the frame of beams, a neck of that width and length between rigid
    arms). The rectangular cell holds four units (two for rhombi) and is periodic.

    The theory gives the periods of the cell, the kinematic Poisson's ratios of the
    mechanism (:func:`rotating_units`: ``-1`` for squares and triangles at every opening),
    the moduli of hinges of stiffness ``E w^2 / 12`` (:func:`hinge_stiffness`), over the
    modulus of the solid, and the exact solid fraction.
    """

    name = "rotating_units"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "cells"

    unit: str = param("squares", doc="Units: squares, rectangles, rhombi or triangles",
                      kind="str")  # fmt: skip
    size: float = param(1.0, doc="Side of the units (the longer side of rectangles)",
                        unit="length")  # fmt: skip
    opening: float = param(
        30.0,
        doc="Opening angle between neighbouring units at their hinge (degrees), the mechanism: "
        "0 closed, 90 (120 for triangles) fully open",
    )
    aspect: float = param(0.6, doc="Rectangles: the shorter side over the longer one")
    rhombus_angle: float = param(60.0, doc="Rhombi: their acute angle (degrees)")
    hinge_width: float = param(
        0.05, doc="Width of the hinges: the diameter of their discs", unit="length"
    )
    axis: int = param(2, doc="Axis of the prisms: 0, 1 or 2", kind="int")

    def _validate(self) -> None:
        if self.unit not in UNITS:
            raise ValueError(f"unit: one of {list(UNITS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not self.size > 0:
            raise ValueError("size: positive")
        top = MAX_OPENING[self.unit]
        if not 0.0 < self.opening <= top:
            raise ValueError(f"opening: in (0, {top:g}] degrees")
        if not 0.0 < self.aspect <= 1.0:
            raise ValueError("aspect: the shorter side over the longer one, in (0, 1]")
        if not 0.0 < self.rhombus_angle <= 90.0:
            raise ValueError("rhombus_angle: the acute angle, in (0, 90] degrees")
        shortest = self.size * (self.aspect if self.unit == "rectangles" else 1.0)
        if not 0.0 < self.hinge_width < 0.25 * shortest:
            raise ValueError("hinge_width: positive, below a quarter of the shortest side")
        gap = self.clearance()
        if gap <= 0.5 * self.hinge_width:
            raise ValueError(
                f"hinge_width: the hinges touch the other units at this opening (their "
                f"radius must stay below {gap:.4g}): open the units or thin the hinges"
            )

    # -- geometry ------------------------------------------------------------------------

    def _layout(self) -> dict:
        cell = rotating_cell(self.unit, self.size, self.opening, self.aspect, self.rhombus_angle)
        offset = 0.25 * cell["period"]
        psi, turn, v = cell["psi"], cell["turn"], cell["vertices"]
        units, hinges = [], []
        for centre, sign in zip(cell["centres"], cell["signs"], strict=True):
            c = centre + offset
            units.append(c + (_rot(turn + sign * psi) @ v.T).T)
            if sign > 0:  # the hinges of the units turned by +ψ, each with its neighbour
                t = _unit_neighbours(v, psi)
                for k in range(len(v)):
                    point = c + _rot(turn + psi) @ v[k]
                    hinges.append((c, point, c + _rot(turn) @ t[k]))
        return {"period": cell["period"], "units": units, "hinges": hinges}

    def _cell(self) -> Cell:
        layout = self._layout()
        w = self.hinge_width
        ends, roles = [], []
        for a, point, b in layout["hinges"]:
            for centre in (a, b):
                u = point - centre
                tip = point - 0.5 * w * u / np.linalg.norm(u)
                ends += [[centre, tip], [tip, point]]
                roles += [S.ARM, S.HINGE]
        graph = S.CellGraph.of(layout["period"], ends, w, roles)
        extra = [S.polygon(p) for p in layout["units"]]
        extra += [S.annulus(point, 0.0, 0.5 * w) for _, point, _ in layout["hinges"]]
        return Cell(graph, extra, 2)

    def clearance(self) -> float:
        """The smallest distance from a hinge to the units it does not join."""
        layout = self._layout()
        period = layout["period"]
        best = math.inf
        for a, point, b in layout["hinges"]:
            for unit in layout["units"]:
                centre = unit.mean(axis=0)
                near = np.rint((point - centre) / period) * period
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        shift = near + np.array([dx, dy]) * period
                        if any(np.allclose(centre + shift, c, atol=1e-9 * self.size)
                               for c in (a, b)):  # fmt: skip
                            continue  # one of the two units of the hinge
                        best = min(best, _polygon_distance(unit + shift, point))
        return float(best)

    @property
    def unit_area(self) -> float:
        a = self.size
        if self.unit == "squares":
            return a * a
        if self.unit == "rectangles":
            return a * a * self.aspect
        if self.unit == "rhombi":
            return a * a * math.sin(math.radians(self.rhombus_angle))
        return math.sqrt(3.0) / 4.0 * a * a

    # -- realizations ------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> S.ShapeStructure:
        _, seed_info = make_rng(seed)
        cell = self._cell()
        summary = {"cells": self.expected_count(domain)}
        summary.update({f"period_{k + 1}": float(p) for k, p in enumerate(cell.period)})
        return self._structure(domain, cell.extra, cell.graph, False, seed_info, summary)

    # -- theory ------------------------------------------------------------------------

    def kinematic_rates(self, step: float = 1e-5) -> np.ndarray:
        """The logarithmic rates ``d ln L_i`` of the periods per radian of the opening."""
        return _rates(self, "opening", self.opening, step)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The periods of the cell, its exact solid fraction (units and the parts of the
        hinges outside them), the kinematic Poisson's ratios of the mechanism and the moduli
        of hinges of rotational stiffness ``E w^2 / 12`` over the modulus of the solid."""
        layout = self._layout()
        period = layout["period"]
        area = float(period[0] * period[1])
        n_units, n_hinges = len(layout["units"]), len(layout["hinges"])
        r = 0.5 * self.hinge_width
        solid = n_units * self.unit_area + n_hinges * math.pi * r * r * _HINGE_OUTSIDE[self.unit]
        forms = rotating_units(self.unit, self.opening, self.aspect, self.rhombus_angle,
                               hinge_stiffness(self.hinge_width), self.size)  # fmt: skip
        out = {"period_1": float(period[0]), "period_2": float(period[1]),
               "volume_fraction": solid / area}  # fmt: skip
        for key in ("nu12_kinematic", "nu21_kinematic", "E1", "E2", "nu12", "nu21"):
            out[key] = forms[key]
        return out


def _polygon_distance(vertices: np.ndarray, point) -> float:
    """The distance from a point to a convex polygon (0 inside)."""
    p = np.asarray(point, dtype=float)
    v = np.asarray(vertices, dtype=float)
    best = math.inf
    inside = True
    area = 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
    sign = 1.0 if area > 0 else -1.0
    for k in range(len(v)):
        a, b = v[k], v[(k + 1) % len(v)]
        e = b - a
        if sign * (e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])) < 0.0:
            inside = False
        t = float(np.clip(np.dot(p - a, e) / np.dot(e, e), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(a + t * e - p)))
    return 0.0 if inside else best


#: The patterns of :class:`PerforatedAuxetic`: of the plane, and of space
PATTERNS = ("slits", "ellipses", "peanuts", "slots")


@register
@dataclass(frozen=True)
class PerforatedAuxetic(_Cellular, Model):
    """Sheets perforated by a square array of holes oriented alternately along the two
    axes of the plane (prisms along ``axis``), whose ligaments turn the solid between the
    holes as rigid squares: orthogonal ``slits`` (cuts of width ``slit_width`` stopping a
    ``ligament`` short of their neighbours: the rotating squares of side ``cell_size`` at
    their closed position; Grima et al. 2016, Shan et al. 2015), ``ellipses`` of
    ``aspect`` ``a / b`` (Grima & Gatt 2010; Taylor et al. 2014) and ``peanuts``, the
    polar curves ``r = r0 (1 + shape cos 2φ)``, ellipse-like for a ``shape`` below 0.2 and
    pinched beyond (the circles of ``shape`` 0 buckle into this pattern under compression,
    Bertoldi et al. 2010). The holes of the ellipses and peanuts take the ``porosity`` of
    the sheet; those of the slits, the area of their cuts.

    The rectangular cell holds four holes, ``2 cell_size`` wide. The theory gives the
    exact porosity and, for slits, the limit of thin ligaments: the rotating squares, whose
    Poisson's ratio is ``-1``; the small-strain ratios of finite ligaments are those of the
    finite elements or the FFT of the realizations.
    """

    name = "perforated_auxetic"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "cells"

    pattern: str = param("ellipses", doc="Holes: slits, ellipses or peanuts", kind="str")
    cell_size: float = param(1.0, doc="Spacing of the holes (square array)", unit="length")
    porosity: float = param(0.2, doc="Ellipses and peanuts: area fraction of the holes",
                            kind="fraction")  # fmt: skip
    aspect: float = param(4.0, doc="Ellipses: the ratio of their axes a / b (1: circles)")
    shape: float = param(
        0.3, doc="Peanuts: the coefficient of r = r0 (1 + shape cos 2 phi), from 0 (circles)"
    )
    ligament: float = param(
        0.05, doc="Slits: the hinges between the end of a cut and its neighbour", unit="length"
    )
    slit_width: float = param(0.02, doc="Slits: the width of the cuts", unit="length")
    axis: int = param(2, doc="Axis of the prisms: 0, 1 or 2", kind="int")

    def _validate(self) -> None:
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern: one of {list(PATTERNS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not self.cell_size > 0:
            raise ValueError("cell_size: positive")
        a = self.cell_size
        if self.pattern in ("slits", "slots"):
            if not (self.ligament > 0 and self.slit_width > 0):
                raise ValueError("ligament and slit_width: positive")
            if self.ligament + self.slit_width >= 0.5 * a:
                raise ValueError("ligament + slit_width: below half the cell size")
            return
        if not 0.0 < self.porosity < 0.75:
            raise ValueError("porosity: in (0, 0.75)")
        if self.pattern == "ellipses" and not self.aspect >= 1.0:
            raise ValueError("aspect: at least 1 (the longer axis over the shorter)")
        if self.pattern == "peanuts" and not 0.0 <= self.shape < 0.6:
            raise ValueError("shape: in [0, 0.6)")
        long, short = self.hole_axes
        if long + short >= a:
            raise ValueError(
                f"porosity: the holes touch (their half axes {long:.4g} and {short:.4g} reach "
                f"the cell size {a:g}); lower the porosity or the elongation"
            )

    @property
    def hole_axes(self) -> tuple[float, float]:
        """The half extents of a hole along its long and its short axis."""
        a = self.cell_size
        if self.pattern == "ellipses":
            short = math.sqrt(self.porosity * a * a / (math.pi * self.aspect))
            return self.aspect * short, short
        if self.pattern == "peanuts":
            r0 = a * math.sqrt(self.porosity / (math.pi * (1.0 + 0.5 * self.shape**2)))
            return r0 * (1.0 + self.shape), r0 * (1.0 - self.shape)
        half = a - self.slit_width - self.ligament
        return half + 0.5 * self.slit_width, 0.5 * self.slit_width

    def _cell(self) -> Cell:
        a = self.cell_size
        if self.pattern == "slots":
            return self._slots()
        period = np.array([2.0 * a, 2.0 * a])
        holes = []
        for i in range(2):
            for j in range(2):
                centre = np.array([(i + 0.5) * a, (j + 0.5) * a])
                angle = 0.0 if (i + j) % 2 == 0 else 0.5 * math.pi
                u = np.array([math.cos(angle), math.sin(angle)])
                if self.pattern == "slits":
                    half = a - self.slit_width - self.ligament
                    holes.append(S.capsule(centre - half * u, centre + half * u,
                                           0.5 * self.slit_width, hole=True))  # fmt: skip
                elif self.pattern == "ellipses":
                    long, short = self.hole_axes
                    holes.append(S.ellipse(centre, long, short, angle))
                else:
                    r0 = a * math.sqrt(self.porosity / (math.pi * (1.0 + 0.5 * self.shape**2)))
                    holes.append(S.polar(centre, r0, self.shape, 0.0, angle))
        graph = S.CellGraph(period, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)),
                            np.zeros(0), np.zeros(0))  # fmt: skip
        return Cell(graph, holes, 2)

    def _slots(self) -> Cell:
        """Cubes of side ``a`` cut along their faces by three families of slots, prisms
        through the cell along x, y and z whose sections are the slits of the plane across
        them (the slits of the plane yz along x, of zx along y, of xy along z)."""
        a, w = self.cell_size, self.slit_width
        half = a - w - self.ligament
        holes = []
        for axis in range(3):
            b, c = (axis + 1) % 3, (axis + 2) % 3  # the plane of the section
            for i in range(2):
                for j in range(2):
                    centre = np.full(3, a)
                    centre[b], centre[c] = (i + 0.5) * a, (j + 0.5) * a
                    size = np.zeros(3)
                    size[axis] = 1.5 * a  # through the cell
                    size[b if (i + j) % 2 == 0 else c] = half + 0.5 * w
                    size[c if (i + j) % 2 == 0 else b] = 0.5 * w
                    holes.append(S.box(centre, size, rounding=0.5 * w, hole=True))
        period = np.full(3, 2.0 * a)
        graph = S.CellGraph(period, np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3)),
                            np.zeros(0), np.zeros(0))  # fmt: skip
        return Cell(graph, holes, 3)

    def generate(self, domain: Domain, seed: SeedLike = None) -> S.ShapeStructure:
        _, seed_info = make_rng(seed)
        cell = self._cell()
        summary = {"cells": self.expected_count(domain), "porosity": self.hole_fraction}
        summary.update({f"period_{k + 1}": float(p) for k, p in enumerate(cell.period)})
        return self._structure(domain, cell.extra, None, True, seed_info, summary)

    @property
    def hole_fraction(self) -> float:
        """The exact area fraction of the holes (they do not overlap)."""
        a = self.cell_size
        s, half = self.slit_width, a - self.slit_width - self.ligament
        if self.pattern == "slits":
            return (math.pi * s * s / 4.0 + 2.0 * half * s) / (a * a)
        if self.pattern == "slots":  # each face cut but for its corners, to first order in s
            f = (2.0 * half + s) / (2.0 * a)
            return 3.0 * s / a * (1.0 - (1.0 - f) ** 2)
        return float(self.porosity)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The periods, the exact porosity and solid fraction and, for slits, the kinematic
        ratio of their limit of thin ligaments (the rotating squares, ``-1``) and the
        ligament over the cell size."""
        out = {"period_1": 2.0 * self.cell_size, "period_2": 2.0 * self.cell_size}
        if self.pattern == "slots":
            out["period_3"] = 2.0 * self.cell_size
            out["porosity_first_order"] = self.hole_fraction
            out["ligament_ratio"] = self.ligament / self.cell_size
            return out
        out.update({"porosity": self.hole_fraction, "volume_fraction": 1.0 - self.hole_fraction})
        long, short = self.hole_axes
        out["hole_half_length"], out["hole_half_width"] = long, short
        if self.pattern == "slits":
            out["nu12_kinematic"] = out["nu21_kinematic"] = -1.0
            out["ligament_ratio"] = self.ligament / self.cell_size
        return out
