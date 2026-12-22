"""Foam-core tubes: a fibrous cortex around a closed-cell foam (porcupine quills, the rachis
of feathers, the toucan beak).

Porcupine quills are tubes of alpha-keratin, a stiff outer sheath (the cortex) around a core
of closed-cell foam (Wang et al. 2016, Fig. 26). The quills of the African porcupine are 35
to 50 cm long and hold radial stiffeners, walls attached to the cortex that reach towards the
centre, the foam filling the rest; those of the American porcupine are 8 to 10 cm long, with
no stiffeners, their foam cells larger at the centre than near the cortex. Their cortex is
layered: in the American quill, an outer layer of smooth fracture, a middle layer of fibres
along the quill and a thin inner layer (Wang et al. 2016, Fig. 27). Whole quills are stronger
in compression than their cortex alone: 185.2 against 132.3 MPa for the African quill and
62.9 against 20.5 MPa for the American quill; the foam of the African quill has a modulus of
27.4 MPa and a plateau of 1.5 MPa (Wang et al. 2016, Fig. 28, after Yang and McKittrick
2013). The shaft of a flight feather is a hollow circular calamus that turns into a rachis
filled with foam, of rectangular section from about 20 % of its length (Sullivan et al. 2017;
Wang et al. 2016, Fig. 49). Its cortex is a thin outer layer of circumferential fibres over a
thick inner layer of fibres along the rachis, about 6 um across, and its medulla is a foam of
closed cells 20 to 30 um across whose walls are porous and fibrous (Wang et al. 2016, Fig.
50). The foam weighs 0.037 to 0.08 g/cm3 against 0.66 to 0.81 g/cm3 for the cortex, its
modulus is 0.01 to 0.03 GPa against 2.5 to 6.5 GPa, and it provides 96 % of the transverse
compressive rigidity of the rachis (Sullivan et al. 2017). The beak of the toucan is a shell
of keratin scales 0.5 to 0.75 mm thick (Wang et al. 2016, Fig. 56) over a foam of bone whose
closed cells, about 1 mm across, are sealed by membranes between rods about 200 um thick, at
a relative density of 0.06 to 0.07 (Chen et al. 2012, section 5.2).

**Geometry.** The tube runs along ``axis``, centred in the section of the box (``u`` and
``v`` its two other axes, in increasing order). Its outer section is a circle of ``radius``,
or with ``half_widths`` a rectangle of these half-widths whose corners are rounded with
``radius`` (the rachis towards its tip). The cortex (phase 1) is the band of
``cortex_thickness`` ``t`` inside it: its inner boundary, the inner parallel curve at the
depth ``t``, is the rounded rectangle of half-widths ``b - t`` and corner radius ``max(r - t,
0)``. The cortex is made of layers, from the outside inward, of thicknesses
``layer_fractions`` of ``t``, whose fibres wind at ``layer_angles`` from the axis (90 degrees:
circumferential, 0: longitudinal; positive angles right-handed). Each layer is cut into
``sectors`` by the direction of the outward normal of the outer boundary at the nearest
point (the sector ``k`` around the angle ``2 pi k / sectors`` from ``u``: the flat walls of a
rectangle lie in four of them when ``sectors`` is a multiple of 4), each a label whose frame
has its axis 1 along that normal ``n`` and its axis 3 along the fibres ``f = cos(mu) z +
sin(mu) z x n``. ``stiffeners`` radial walls (phase 2) of ``stiffener_thickness`` start on the
cortex at angles ``2 pi k / stiffeners`` (turned at random) and reach ``stiffener_depth`` of
the way to the centre.

**Foam.** The core is a tessellation of its section into cells, prisms along the axis: the
Laguerre cells of germs placed by random sequential addition, each germ the centre of a disc
of radius ``regularity`` times half the jamming distance of the cells of its local size (the
discs never overlap; ``regularity`` 0: Poisson germs and Voronoi cells), its weight the square
of that radius. The local width of the cells is ``cell_size`` next to the cortex and grows
linearly with the depth ``delta`` in the core, ``cell_size (1 + size_gradient delta / D)``
(``D`` the depth of the centre), as the cells of the American quill; the germs are as many as
the hexagons of the local width that tile the core, drawn with a density in proportion. The
points of the core closer than ``wall_thickness / 2`` to an edge shared by two cells are
walls (phase 2), the rest is void (phase 0): the cortex closes the cells beside it
(``cell_size`` 0: a hollow tube). The cells are closed in the section and open along the
axis: the core is a honeycomb of cells of random sizes, the closed cells of the quills and the
rachis seen in their section.

**Closed forms.** The fractions are exact: the cortex and its layers are differences of
rounded rectangles, of area ``4 b_u b_v - (4 - pi) r^2``; each cell is the polygon of its
radical lines, shifted inward by half a wall, intersected with the core (polygons cut by
discs, in closed form) and less the stiffeners. Along the tube, isotropic phases of one
Poisson's ratio carry uniform strains: the axial Young's modulus is the rule of mixtures of
the fractions (:meth:`FoamCoreStructure.axial_modulus`), as along the cells of a honeycomb.
The section of the cortex has the area ``A``, the second moments ``I_u``, ``I_v`` and the polar
moment ``J`` of :func:`section_moments` (Sullivan et al. 2017, Eqs. 6 and 7, for the circle).
Its local buckling under axial compression is ``E / [(a/t) sqrt(3 (1 - nu^2))]`` for a thin
tube, ``a`` the radius of the middle of the wall (Wang et al. 2016, Eq. 9,
:func:`local_buckling_stress`), raised by an elastic core (Karam and Gibson, Chen et al. 2012,
Eqs. 1.6 and 1.7, :func:`foam_filled_buckling`); the modulus of a closed-cell foam follows
Gibson and Ashby (Chen et al. 2012, Eq. 1.2, :func:`closed_cell_modulus`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen._jit import njit
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import pixel_centres, plane_axes
from morphogen.orientations import matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

VOID, CORTEX, FOAM = 0, 1, 2
#: The coverage at which the random sequential addition of identical discs jams (Hinrichsen,
#: Feder and Jossang 1986)
JAMMING = 0.547
#: Area of the hexagon of width 1 between opposite walls: the cells of width ``s`` take
#: ``HEXAGON s^2`` each
HEXAGON = 0.5 * math.sqrt(3.0)
#: The jamming distance of discs as many as the hexagons of width 1 over the same area
_JAMMED = math.sqrt(4.0 * JAMMING * HEXAGON / math.pi)
#: Points of the section per query (bounds the memory of large grids)
_CHUNK = 1 << 18
#: Candidates of the random sequential addition drawn at once, and the most per germ
_BATCH = 4096
_ATTEMPTS = 2000
#: Nearest germs (in power distance) first taken as the neighbours of a cell
_NEAREST = 12
#: Gauss points per panel of the quadratures over the depth of the core
_GAUSS = np.polynomial.legendre.leggauss(48)


# ----------------------------------------------------------------------------------------
# Closed forms


def local_buckling_stress(young: float, ratio: float, poisson: float = 0.3) -> float:
    """The stress at which a thin cylindrical tube buckles locally under axial compression,
    ``E / [(a/t) sqrt(3 (1 - nu^2))]`` (Wang et al. 2016, Eq. 9, after Timoshenko), ``ratio``
    the radius ``a`` of the middle of the wall (the outer radius less half the thickness) over
    the thickness ``t``. The quills: 83.9 MPa for ``E`` = 2.6 GPa and ``a/t`` = 18.76
    (African), 26.0 MPa for 1 GPa and 23.28 (American)."""
    e, a, nu = float(young), float(ratio), float(poisson)
    if not (e > 0.0 and a > 0.0 and -1.0 < nu < 0.5):
        raise ValueError("local_buckling_stress: a positive modulus and ratio, nu in (-1, 0.5)")
    return e / (a * math.sqrt(3.0 * (1.0 - nu * nu)))


def foam_filled_buckling(
    young: float,
    ratio: float,
    core_young: float,
    poisson: float = 0.3,
    core_poisson: float = 0.3,
) -> dict[str, float]:
    """Local buckling of a cylindrical tube filled with an elastic core (Karam and Gibson;
    Chen et al. 2012, Eq. 1.6): with ``A = a/t`` and ``L = lambda/t`` (``lambda`` the half
    wavelength over pi),

        sigma = (E/A) [A / (12 (1 - nu^2) L^2) + L^2 / A + 2 E_c A L / ((3 - nu_c)(1 + nu_c) E)],

    minimal over ``L``. ``stress``: that minimum; ``wavelength``: the ``L`` of the minimum;
    ``foundation``: the ``L`` of the core as an elastic foundation of a flat wall (the limit of
    thin tubes, ``[6 (1 - nu^2) k]^(-1/3) (E/E_c)^(1/3)`` with ``k = 2 / ((3 - nu_c)(1 +
    nu_c))``: ``0.685 (E/E_c)^(1/3)`` for ``nu = nu_c = 0.3``, the 0.69 of Eq. 1.7);
    ``hollow``: :func:`local_buckling_stress`, its limit without a core."""
    e, a, ec = float(young), float(ratio), float(core_young)
    nu, nc = float(poisson), float(core_poisson)
    if not (e > 0.0 and a > 0.0 and ec >= 0.0 and -1.0 < nu < 0.5 and -1.0 < nc < 0.5):
        raise ValueError("foam_filled_buckling: positive moduli and ratio, Poisson's ratios "
                         "in (-1, 0.5)")  # fmt: skip
    c1 = a / (12.0 * (1.0 - nu * nu))
    c2 = 1.0 / a
    k = 2.0 / ((3.0 - nc) * (1.0 + nc))
    c3 = k * ec / e * a

    # d/dL [c1 / L^2 + c2 L^2 + c3 L] = 0: g(L) = 2 c2 L^4 + c3 L^3 - 2 c1 = 0, g increasing
    # for L > 0 from g(0) < 0: one positive root, below the roots of either term alone
    def g(x: float) -> float:
        return 2.0 * c2 * x**4 + c3 * x**3 - 2.0 * c1

    upper = (c1 / c2) ** 0.25
    if c3 > 0.0:
        upper = min(upper, (2.0 * c1 / c3) ** (1.0 / 3.0))
    length = float(brentq(g, 0.0, 1.000001 * upper, xtol=1e-15 * upper, rtol=1e-15))
    stress = e / a * (c1 / length**2 + c2 * length**2 + c3 * length)
    foundation = math.inf
    if ec > 0.0:
        foundation = (6.0 * (1.0 - nu * nu) * k) ** (-1.0 / 3.0) * (e / ec) ** (1.0 / 3.0)
    return {"stress": float(stress), "wavelength": length, "foundation": float(foundation),
            "hollow": local_buckling_stress(e, a, nu)}  # fmt: skip


def closed_cell_modulus(
    relative_density: float,
    edge_fraction: float = 0.0,
    *,
    exponent: float = 2.0,
    gas_pressure: float = 0.0,
    solid_young: float | None = None,
    foam_poisson: float = 1.0 / 3.0,
) -> float:
    """The modulus of a closed-cell foam over that of its solid (Gibson and Ashby; Chen et
    al. 2012, Eq. 1.2): ``phi^2 rho^n + (1 - phi) rho + P_0 (1 - 2 nu*) / [E_s (1 - rho)]``,
    ``rho`` the relative density, ``phi`` the fraction of the solid in the edges of the cells
    (the rest in their faces), ``n`` the exponent of the bending of the edges (2), ``P_0`` the
    pressure of the gas in the cells (with the modulus ``E_s`` of the solid) and ``nu*`` the
    Poisson's ratio of the foam. The faces alone (``phi`` 0, no gas) give ``rho``: the modulus
    of prismatic cells along their axis, exactly."""
    rho, phi = float(relative_density), float(edge_fraction)
    if not (0.0 < rho < 1.0 and 0.0 <= phi <= 1.0):
        raise ValueError("closed_cell_modulus: a relative density in (0, 1), an edge fraction "
                         "in [0, 1]")  # fmt: skip
    out = phi * phi * rho ** float(exponent) + (1.0 - phi) * rho
    if gas_pressure:
        if solid_young is None or not solid_young > 0.0:
            raise ValueError("closed_cell_modulus: the gas pressure needs solid_young")
        out += float(gas_pressure) * (1.0 - 2.0 * float(foam_poisson)) / (
            float(solid_young) * (1.0 - rho))  # fmt: skip
    return float(out)


def _solid_moments(bu: float, bv: float, r: float) -> tuple[float, float, float]:
    """Area and second moments about the axes ``u`` and ``v`` (``int v^2``, ``int u^2``) of
    the rectangle of half-widths ``bu``, ``bv`` whose corners are rounded with ``r``, centred
    on the origin: the rectangle less the four spandrels of its corners."""
    area = 4.0 * bu * bv - (4.0 - math.pi) * r * r

    def spandrel(h: float) -> float:  # int y^2 over the spandrel of a corner at the height h
        c = h - r
        square = r * (h**3 - c**3) / 3.0
        quarter = c * c * math.pi * r * r / 4.0 + 2.0 * c * r**3 / 3.0 + math.pi * r**4 / 16.0
        return square - quarter

    iu = 4.0 * bu * bv**3 / 3.0 - 4.0 * spandrel(bv)
    iv = 4.0 * bv * bu**3 / 3.0 - 4.0 * spandrel(bu)
    return area, iu, iv


def section_moments(radius: float, thickness: float, half_widths=None) -> dict[str, float]:
    """The section of the cortex, exactly: its ``area``, its second moments about the axes of
    the section through its centre, ``I_u`` (``int v^2 dA``, bending about ``u``) and ``I_v``,
    and its polar moment ``J = I_u + I_v``. The circle of outer radius ``R``: ``pi (R^4 -
    R_i^4) / 4`` and ``pi (R^4 - R_i^4) / 2``, ``R_i = R - t`` (Sullivan et al. 2017, Eqs. 6
    and 7); with ``half_widths``, the rectangle whose corners are rounded with ``radius``,
    less its inner parallel set at the depth ``t``. ``J`` is the torsion constant of the
    circular tube, and an upper bound of that of the others."""
    r, t = float(radius), float(thickness)
    bu, bv = (r, r) if half_widths is None else (float(half_widths[0]), float(half_widths[1]))
    if not (r > 0.0 and 0.0 < t < min(bu, bv) and min(bu, bv) >= r * (1.0 - 1e-12)):
        raise ValueError("section_moments: 0 < thickness < half-widths, radius <= half-widths")
    r = min(r, bu, bv)
    a0, iu0, iv0 = _solid_moments(bu, bv, r)
    a1, iu1, iv1 = _solid_moments(bu - t, bv - t, max(r - t, 0.0))
    return {"area": a0 - a1, "I_u": iu0 - iu1, "I_v": iv0 - iv1,
            "J": iu0 - iu1 + iv0 - iv1}  # fmt: skip


# ----------------------------------------------------------------------------------------
# Rounded rectangles and polygons


def _rounded_sdf(pu, pv, bu: float, bv: float, r: float) -> np.ndarray:
    """Signed distance (negative inside) to the rectangle of half-widths ``bu``, ``bv``
    whose corners are rounded with ``r``, centred on the origin: exact."""
    qu = np.abs(pu) - (bu - r)
    qv = np.abs(pv) - (bv - r)
    outside = np.hypot(np.maximum(qu, 0.0), np.maximum(qv, 0.0))
    return outside + np.minimum(np.maximum(qu, qv), 0.0) - r


def _rounded_area(bu: float, bv: float, r: float) -> float:
    return 4.0 * bu * bv - (4.0 - math.pi) * r * r


def _ray_to_boundary(angle: float, bu: float, bv: float, r: float) -> float:
    """The distance from the centre to the boundary of a rounded rectangle along ``angle``:
    on a flat side, or on the arc of a corner (by symmetry, in the first quadrant)."""
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    cu, cv = bu - r, bv - r
    if c > 0.0 and bu / c * s <= cv:
        return bu / c
    if s > 0.0 and bv / s * c <= cu:
        return bv / s
    b = c * cu + s * cv
    return b + math.sqrt(max(b * b - (cu * cu + cv * cv - r * r), 0.0))


@njit(cache=True)
def _clip(vx, vy, n, hx, hy, hc, ox, oy):
    """The convex polygon ``(vx, vy)[:n]`` cut by the half-plane ``hx x + hy y <= hc``,
    written to ``(ox, oy)``: its number of vertices (Sutherland and Hodgman 1974)."""
    m = 0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        si = hx * vx[i] + hy * vy[i] - hc
        sj = hx * vx[j] + hy * vy[j] - hc
        if si <= 0.0:
            ox[m] = vx[i]
            oy[m] = vy[i]
            m += 1
        if (si < 0.0 and sj > 0.0) or (si > 0.0 and sj < 0.0):
            t = si / (si - sj)
            ox[m] = vx[i] + t * (vx[j] - vx[i])
            oy[m] = vy[i] + t * (vy[j] - vy[i])
            m += 1
    return m


@njit(cache=True)
def _shoelace(vx, vy, n):
    a = 0.0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        a += vx[i] * vy[j] - vx[j] * vy[i]
    return 0.5 * a


@njit(cache=True)
def _sector(ax, ay, bx, by, r2):
    """Signed area of the sector of the disc of squared radius ``r2`` from ``a`` to ``b``."""
    return 0.5 * r2 * math.atan2(ax * by - ay * bx, ax * bx + ay * by)


@njit(cache=True)
def _disc_area(vx, vy, n, cx, cy, radius):
    """Area of the convex polygon ``(vx, vy)[:n]`` (counterclockwise) within the disc of
    centre ``(cx, cy)``: the sum over its edges of the signed areas of the triangles they make
    with the centre, cut by the disc (straight where inside, sectors where outside)."""
    r2 = radius * radius
    total = 0.0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        ax = vx[i] - cx
        ay = vy[i] - cy
        bx = vx[j] - cx
        by = vy[j] - cy
        dx = bx - ax
        dy = by - ay
        a = dx * dx + dy * dy
        if a == 0.0:
            continue
        b = ax * dx + ay * dy
        c = ax * ax + ay * ay - r2
        inside_a = c <= 0.0
        inside_b = bx * bx + by * by <= r2
        if inside_a and inside_b:
            total += 0.5 * (ax * by - ay * bx)
            continue
        disc = b * b - a * c
        if disc <= 0.0:
            total += _sector(ax, ay, bx, by, r2)
            continue
        root = math.sqrt(disc)
        t1 = (-b - root) / a
        t2 = (-b + root) / a
        if inside_a:  # leaves the disc at t2
            px = ax + t2 * dx
            py = ay + t2 * dy
            total += 0.5 * (ax * py - ay * px) + _sector(px, py, bx, by, r2)
        elif inside_b:  # enters it at t1
            px = ax + t1 * dx
            py = ay + t1 * dy
            total += _sector(ax, ay, px, py, r2) + 0.5 * (px * by - py * bx)
        elif 0.0 < t1 < 1.0:  # crosses it
            px = ax + t1 * dx
            py = ay + t1 * dy
            qx = ax + t2 * dx
            qy = ay + t2 * dy
            total += _sector(ax, ay, px, py, r2) + 0.5 * (px * qy - py * qx)
            total += _sector(qx, qy, bx, by, r2)
        else:
            total += _sector(ax, ay, bx, by, r2)
    return total


@njit(cache=True)
def _core_area(vx, vy, n, bu, bv, rc):
    """Area of the convex polygon ``(vx, vy)[:n]`` within the rectangle of half-widths ``bu``,
    ``bv`` whose corners are rounded with ``rc`` (centred on the origin): the polygon cut by
    the rectangle, less what of it lies in the squares of the corners outside their discs."""
    cap = n + 8
    ax = np.empty(cap)
    ay = np.empty(cap)
    bx = np.empty(cap)
    by = np.empty(cap)
    m = _clip(vx, vy, n, 1.0, 0.0, bu, ax, ay)
    m = _clip(ax, ay, m, -1.0, 0.0, bu, bx, by)
    m = _clip(bx, by, m, 0.0, 1.0, bv, ax, ay)
    m = _clip(ax, ay, m, 0.0, -1.0, bv, bx, by)
    if m < 3:
        return 0.0
    area = _shoelace(bx, by, m)
    if rc <= 0.0:
        return area
    cu = bu - rc
    cv = bv - rc
    cx = np.empty(cap)
    cy = np.empty(cap)
    for su in (-1.0, 1.0):
        for sv in (-1.0, 1.0):
            k = _clip(bx, by, m, -su, 0.0, -cu, ax, ay)  # su u >= cu
            k = _clip(ax, ay, k, 0.0, -sv, -cv, cx, cy)  # sv v >= cv
            if k < 3:
                continue
            area -= _shoelace(cx, cy, k) - _disc_area(cx, cy, k, su * cu, sv * cv, rc)
    return area


@njit(cache=True)
def _cell_polygon(i, germs, weights, ptr, idx, depth, half, ox, oy, tx, ty):
    """The points of the cell ``i`` farther than ``depth`` from its radical lines with the
    germs ``idx[ptr[i]:ptr[i + 1]]`` (all its neighbours among them), within the square of
    half-width ``half``: a convex polygon written to ``(ox, oy)``, its number of vertices."""
    ox[0] = -half
    oy[0] = -half
    ox[1] = half
    oy[1] = -half
    ox[2] = half
    oy[2] = half
    ox[3] = -half
    oy[3] = half
    m = 4
    gx = germs[i, 0]
    gy = germs[i, 1]
    gi = gx * gx + gy * gy - weights[i]
    for p in range(ptr[i], ptr[i + 1]):
        j = idx[p]
        dx = germs[j, 0] - gx
        dy = germs[j, 1] - gy
        d = math.sqrt(dx * dx + dy * dy)
        if d == 0.0:
            continue
        gj = germs[j, 0] * germs[j, 0] + germs[j, 1] * germs[j, 1] - weights[j]
        m = _clip(ox, oy, m, dx / d, dy / d, (gj - gi) / (2.0 * d) - depth, tx, ty)
        for k in range(m):
            ox[k] = tx[k]
            oy[k] = ty[k]
        if m < 3:
            return 0
    return m


@njit(cache=True)
def _cell_areas(germs, weights, ptr, idx, depth, half, bu, bv, rc, axes, ends, width):
    """For each cell, the area within the core (the rounded rectangle ``bu``, ``bv``, ``rc``)
    of its points farther than ``depth`` from its radical lines, less the stiffeners: the
    half-strips of directions ``axes[k]`` (rows: along, across) from ``ends[k]``, ``width``
    across."""
    n = germs.shape[0]
    deg = 0
    for i in range(n):
        deg = max(deg, ptr[i + 1] - ptr[i])
    cap = deg + 16
    ox = np.empty(cap)
    oy = np.empty(cap)
    tx = np.empty(cap)
    ty = np.empty(cap)
    ux = np.empty(cap)
    uy = np.empty(cap)
    out = np.zeros(n)
    for i in range(n):
        m = _cell_polygon(i, germs, weights, ptr, idx, depth, half, ox, oy, tx, ty)
        if m < 3:
            continue
        area = _core_area(ox, oy, m, bu, bv, rc)
        for k in range(axes.shape[0]):
            q = _clip(ox, oy, m, -axes[k, 0, 0], -axes[k, 0, 1], -ends[k], tx, ty)
            q = _clip(tx, ty, q, axes[k, 1, 0], axes[k, 1, 1], 0.5 * width, ux, uy)
            q = _clip(ux, uy, q, -axes[k, 1, 0], -axes[k, 1, 1], 0.5 * width, tx, ty)
            if q >= 3:
                area -= _core_area(tx, ty, q, bu, bv, rc)
        out[i] = area
    return out


@njit(cache=True)
def _polygons(germs, weights, ptr, idx, half, vx, vy, owner):
    """The vertices of the cells of all germs (``depth`` 0), with their owners: their
    number."""
    n = germs.shape[0]
    deg = 0
    for i in range(n):
        deg = max(deg, ptr[i + 1] - ptr[i])
    cap = deg + 8
    ox = np.empty(cap)
    oy = np.empty(cap)
    tx = np.empty(cap)
    ty = np.empty(cap)
    count = 0
    for i in range(n):
        m = _cell_polygon(i, germs, weights, ptr, idx, 0.0, half, ox, oy, tx, ty)
        for k in range(m):
            vx[count] = ox[k]
            vy[count] = oy[k]
            owner[count] = i
            count += 1
    return count


@njit(cache=True)
def _boundary_distances(q, cell, germs, weights, ptr, idx, out):
    """The distance of each point ``q[p]`` of the cell ``cell[p]`` to the boundary of its
    cell: the smallest of its distances to the radical lines with the neighbours."""
    for p in range(q.shape[0]):
        i = cell[p]
        gx = germs[i, 0]
        gy = germs[i, 1]
        gi = gx * gx + gy * gy - weights[i]
        best = np.inf
        for k in range(ptr[i], ptr[i + 1]):
            j = idx[k]
            dx = germs[j, 0] - gx
            dy = germs[j, 1] - gy
            d = math.sqrt(dx * dx + dy * dy)
            if d == 0.0:
                continue
            gj = germs[j, 0] * germs[j, 0] + germs[j, 1] * germs[j, 1] - weights[j]
            value = (gj - gi) / (2.0 * d) - (dx * q[p, 0] + dy * q[p, 1]) / d
            if value < best:
                best = value
        out[p] = best


@njit(cache=True)
def _hardcore(cand, radii, target, lower, h, nx, ny, head, nxt, pos, rad, placed):
    """Random sequential addition of the candidates in turn (``cand``, of ``radii``): each is
    kept if its disc overlaps none of those placed (a grid of cells ``h`` wide, no smaller than
    the largest diameter, with linked lists), until ``target`` are placed. Returns the number
    placed."""
    for c in range(cand.shape[0]):
        if placed >= target:
            break
        x = cand[c, 0]
        y = cand[c, 1]
        r = radii[c]
        ci = min(max(int((x - lower[0]) / h), 0), nx - 1)
        cj = min(max(int((y - lower[1]) / h), 0), ny - 1)
        ok = True
        for ii in range(max(ci - 1, 0), min(ci + 2, nx)):
            for jj in range(max(cj - 1, 0), min(cj + 2, ny)):
                s = head[ii * ny + jj]
                while s >= 0:
                    dx = x - pos[s, 0]
                    dy = y - pos[s, 1]
                    lim = r + rad[s]
                    if dx * dx + dy * dy < lim * lim:
                        ok = False
                        break
                    s = nxt[s]
                if not ok:
                    break
            if not ok:
                break
        if ok:
            pos[placed, 0] = x
            pos[placed, 1] = y
            rad[placed] = r
            cell = ci * ny + cj
            nxt[placed] = head[cell]
            head[cell] = placed
            placed += 1
    return placed


def _neighbours(germs: np.ndarray, weights: np.ndarray, half: float):
    """Lists of germs (CSR ``ptr``, ``idx``) that hold all the neighbours of each cell in
    the power diagram: the nearest germs in power distance, completed until no germ is nearer
    than its own to a vertex of a cell (the power distance to a germ less that to another is
    affine: a germ that cuts a convex cell is nearer at one of its vertices)."""
    n = len(germs)
    if n < 2:
        return np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    lift = np.sqrt(np.maximum(float(weights.max()) - weights, 0.0))
    tree = cKDTree(np.column_stack([germs, lift]))
    k = min(n, _NEAREST + 1)
    _, near = tree.query(np.column_stack([germs, lift]), k=k)
    lists = [{int(j) for j in row if j != i} for i, row in enumerate(np.atleast_2d(near))]
    floor = 1e-14 * half * half  # (the vertices lie at equal power distances: round-off)
    for _ in range(64):
        ptr = np.concatenate([[0], np.cumsum([len(s) for s in lists])]).astype(np.int64)
        idx = np.fromiter((j for s in lists for j in sorted(s)), dtype=np.int64,
                          count=int(ptr[-1]))  # fmt: skip
        cap = int(ptr[-1]) + 8 * n
        vx, vy, owner = np.empty(cap), np.empty(cap), np.empty(cap, dtype=np.int64)
        count = _polygons(germs, weights, ptr, idx, half, vx, vy, owner)
        vx, vy, owner = vx[:count], vy[:count], owner[:count]
        dist, nearest = tree.query(np.column_stack([vx, vy, np.zeros(count)]), k=1,
                                   workers=settings.workers())  # fmt: skip
        own = (vx - germs[owner, 0]) ** 2 + (vy - germs[owner, 1]) ** 2 + lift[owner] ** 2
        bad = (dist**2 < own * (1.0 - 1e-10) - floor) & (nearest != owner)
        if not bad.any():
            return ptr, idx
        for i, j in zip(owner[bad], nearest[bad], strict=True):
            lists[int(i)].add(int(j))
    raise RuntimeError("foam_core_tube: the neighbours of the cells did not settle")


# ----------------------------------------------------------------------------------------
# Realizations


@register_kind
class FoamCoreStructure(Microstructure):
    """A foam-core tube along ``axis`` (:class:`FoamCoreTube`): its section centred at
    ``centre`` (``u``, ``v``), of half-widths ``half_widths`` and corner radius ``radius``, a
    cortex ``thickness`` thick in layers of fibres at ``layer_angles`` (degrees) taking
    ``layer_fractions`` of it, cut into ``sectors``; the cells of the core, the Laguerre cells
    of ``germs`` (in the section) of ``weights``, their walls ``wall_thickness`` thick (no
    germs: a hollow core); the stiffeners at ``stiffener_angles`` (radians from ``u``),
    ``stiffener_thickness`` thick, reaching ``stiffener_depth`` of the way to the centre.

    Labels: the outside of the tube (0), then the sectors of the layers of the cortex (layer
    by layer from the outside inward, the sectors counterclockwise from ``u``), then the cells
    of the core (each with its walls and the stiffeners that cross it; a hollow core is one);
    ``orientations`` holds their Bunge angles (degrees), ``fibre_directions`` the axes 3 of
    their frames."""

    kind = "foam_core_tube"
    pointwise = True
    has_labels = True

    def __init__(
        self,
        domain,
        axis,
        centre,
        radius,
        half_widths,
        thickness,
        layer_angles=(90.0, 0.0),
        layer_fractions=None,
        sectors=8,
        wall_thickness=0.0,
        germs=(),
        weights=None,
        stiffener_angles=(),
        stiffener_thickness=0.0,
        stiffener_depth=0.5,
        **kwargs,
    ):
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.centre = np.asarray(centre, dtype=float).reshape(2)
        self.radius = float(radius)
        self.half_widths = np.asarray(half_widths, dtype=float).reshape(2)
        self.thickness = float(thickness)
        self.layer_angles = tuple(float(a) for a in layer_angles)
        shares = np.ones(len(self.layer_angles)) if layer_fractions is None else np.asarray(
            layer_fractions, dtype=float).reshape(-1)  # fmt: skip
        if len(shares) != len(self.layer_angles):
            raise ValueError("foam_core_tube: one fraction per layer of the cortex")
        self.layer_fractions = tuple(float(f) for f in shares / shares.sum())
        self.sectors = int(sectors)
        self.wall_thickness = float(wall_thickness)
        self.germs = np.asarray(germs, dtype=float).reshape(-1, 2)
        n = len(self.germs)
        self.weights = np.zeros(n) if weights is None else np.asarray(weights, dtype=float
                                                                      ).reshape(n)  # fmt: skip
        self.stiffener_angles = np.asarray(stiffener_angles, dtype=float).reshape(-1)
        self.stiffener_thickness = float(stiffener_thickness)
        self.stiffener_depth = float(stiffener_depth)
        self._setup()

    def _setup(self) -> None:
        self._u, self._v = plane_axes(self.axis)
        bu, bv = (float(b) for b in self.half_widths)
        r, t = self.radius, self.thickness
        self._outer = (bu, bv, r)
        self._inner = (bu - t, bv - t, max(r - t, 0.0))
        self._depth = min(bu, bv) - t  # the depth of the centre in the core
        self._cuts = t * np.cumsum(self.layer_fractions)[:-1]  # the layers, by depth
        self._local = self.germs - self.centre  # the germs about the centre
        self._half = 2.0 * max(bu, bv)
        n = len(self.germs)
        self.n_cells = max(n, 1)
        self._layers = len(self.layer_angles)
        self._first_cell = 1 + self._layers * self.sectors
        self.n_labels = self._first_cell + self.n_cells
        self._ptr, self._idx = _neighbours(self._local, self.weights, self._half)
        self._tree = None
        if n >= 2:
            lift = np.sqrt(np.maximum(float(self.weights.max()) - self.weights, 0.0))
            self._tree = cKDTree(np.column_stack([self._local, lift]))
        # the stiffeners: half-strips of the core from their inner ends outward
        ns = len(self.stiffener_angles)
        self._axes = np.zeros((ns, 2, 2))
        self._ends = np.zeros(ns)
        for k, angle in enumerate(self.stiffener_angles):
            c, s = math.cos(angle), math.sin(angle)
            self._axes[k] = [[c, s], [-s, c]]
            self._ends[k] = (1.0 - self.stiffener_depth) * _ray_to_boundary(angle, *self._inner)
        self._frames()

    def _frames(self) -> None:
        """The frames (rows: axes 1, 2, 3 in the axes of the sample) of the labels."""
        e = np.eye(3)
        z, eu, ev = e[self.axis], e[self._u], e[self._v]
        frames = np.tile(np.eye(3), (self.n_labels, 1, 1))
        theta = 2.0 * math.pi * np.arange(self.sectors) / self.sectors
        for k, angle in enumerate(self.layer_angles):
            mu = math.radians(angle)
            for s in range(self.sectors):
                n = math.cos(theta[s]) * eu + math.sin(theta[s]) * ev
                f = math.cos(mu) * z + math.sin(mu) * np.cross(z, n)
                frames[1 + k * self.sectors + s] = [n, np.cross(f, n), f]
        self.orientations = matrix_to_euler(frames)
        self.fibre_directions = frames[:, 2, :]

    # -- point queries ---------------------------------------------------------------------

    @property
    def has_cells(self) -> bool:
        """Whether the core is a foam (at least two cells: walls between them)."""
        return self._tree is not None

    def _cells(self, q: np.ndarray) -> np.ndarray:
        """The cell of points of the section (about the centre)."""
        if self._tree is None:
            return np.zeros(len(q), dtype=np.int64)
        _, cell = self._tree.query(np.column_stack([q, np.zeros(len(q))]), k=1,
                                   workers=settings.workers())  # fmt: skip
        return np.asarray(cell, dtype=np.int64)

    def _walls(self, q: np.ndarray, cell: np.ndarray) -> np.ndarray:
        """``min`` of the functions of the walls of the cells and of the stiffeners (negative
        in them), at points of the section about the centre; inf without either."""
        out = np.full(len(q), np.inf)
        if self._tree is not None:
            depth = np.empty(len(q))
            _boundary_distances(np.ascontiguousarray(q), cell, self._local, self.weights,
                                self._ptr, self._idx, depth)  # fmt: skip
            out = depth - 0.5 * self.wall_thickness
        h = 0.5 * self.stiffener_thickness
        for k in range(len(self._ends)):
            along = q @ self._axes[k, 0]
            across = np.abs(q @ self._axes[k, 1])
            a, b = self._ends[k] - along, across - h  # the half-strip from the inner end
            strip = np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0)) + np.minimum(
                np.maximum(a, b), 0.0)  # fmt: skip
            out = np.minimum(out, strip)
        return out

    def _fields(self, q: np.ndarray, cells: bool = True) -> dict:
        """The signed distances to the ``outer`` and ``inner`` boundaries of the cortex and the
        function of the ``cortex`` at points of the section (about the centre); with
        ``cells``, their ``cell`` and the function of the ``walls`` and stiffeners."""
        outer = _rounded_sdf(q[:, 0], q[:, 1], *self._outer)
        inner = _rounded_sdf(q[:, 0], q[:, 1], *self._inner)
        out = {"outer": outer, "inner": inner, "cortex": np.maximum(outer, -inner)}
        if cells:
            out["cell"] = self._cells(q)
            out["walls"] = self._walls(q, out["cell"])
        return out

    @staticmethod
    def _functions(f: dict) -> dict[int, np.ndarray]:
        """The functions of the phases from the fields (:meth:`phase_level_sets_at`)."""
        return {
            VOID: np.minimum(-f["outer"], np.maximum(f["inner"], -f["walls"])),
            CORTEX: f["cortex"],
            FOAM: np.maximum(f["inner"], f["walls"]),
        }

    def _evaluate(self, q: np.ndarray, what: str, phase: int | None = None) -> np.ndarray:
        """``phase``, ``label`` or the ``function`` of a phase at points of the section
        (about the centre)."""
        if what == "function" and phase == CORTEX:
            return self._fields(q, cells=False)["cortex"]
        f = self._fields(q)
        if what == "function":
            return self._functions(f)[phase]
        ring = f["cortex"] < 0.0
        if what == "phase":
            out = np.full(len(q), VOID, dtype=np.uint8)
            out[np.maximum(f["inner"], f["walls"]) < 0.0] = FOAM
            out[ring] = CORTEX
            return out
        label = np.zeros(len(q), dtype=np.int64)
        core = f["inner"] < 0.0
        label[core] = self._first_cell + f["cell"][core]
        if ring.any():
            layer = np.searchsorted(self._cuts, -f["outer"][ring], side="right")
            label[ring] = 1 + layer * self.sectors + self._sector_of(q[ring])
        return label

    def _sector_of(self, p: np.ndarray) -> np.ndarray:
        """The sector of points of the cortex: by the direction of the outward normal of the
        outer boundary at their nearest point."""
        bu, bv, r = self._outer
        c = np.array([bu - r, bv - r])
        d = p - np.clip(p, -c, c)
        flat = (d[:, 0] == 0.0) & (d[:, 1] == 0.0)
        if flat.any():  # within the rectangle of the centres of the corners: the nearest side
            gap = np.abs(p[flat]) - c
            side = np.argmax(gap, axis=1)
            normal = np.zeros((int(flat.sum()), 2))
            normal[np.arange(len(side)), side] = np.sign(p[flat][np.arange(len(side)), side])
            d[flat] = normal
        theta = np.arctan2(d[:, 1], d[:, 0])
        return np.mod(np.rint(theta * self.sectors / (2.0 * math.pi)), self.sectors).astype(
            np.int64)  # fmt: skip

    def _section_points(self, points) -> np.ndarray:
        """Points in the section about the centre (in a periodic box, their images in it)."""
        q = np.asarray(points, dtype=float).reshape(-1, 3)[:, [self._u, self._v]]
        if self.domain.periodic:
            lower = np.asarray(self.domain.lower, dtype=float)[[self._u, self._v]]
            lengths = np.asarray(self.domain.lengths, dtype=float)[[self._u, self._v]]
            q = lower + np.mod(q - lower, lengths)
        return q - self.centre

    def phases_at(self, points) -> np.ndarray:
        """The phases of points (uint8)."""
        return self._evaluate(self._section_points(points), "phase")

    @property
    def label_phases(self) -> np.ndarray | None:
        """The phase of each label: the outside, the sectors of the cortex and the core (None
        for a core of cells, foam walls around voids)."""
        if self.has_cells:
            return None
        phases = np.full(self.n_labels, CORTEX, dtype=np.uint8)
        phases[0], phases[self._first_cell :] = VOID, FOAM
        return phases

    def labels_at(self, points) -> np.ndarray:
        """The labels of points."""
        return self._evaluate(self._section_points(points), "label")

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == CORTEX

    def implicit_phases(self) -> list[int]:
        out = [VOID, CORTEX]
        if self.has_cells or len(self._ends):
            out.append(FOAM)
        return out

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases at points, clipped to ``[-reach, reach]``:
        the cortex, the exact signed distance ``max(d_out, -d_in)`` to it (``d_out`` and
        ``d_in`` those to its outer and inner boundaries); the walls and the stiffeners,
        ``max(d_in, min(w, s))`` (``w`` the distance to the edges of the cells less half the
        wall, ``s`` the signed distance to the stiffeners); the void, ``min(-d_out, max(d_in,
        -min(w, s)))``."""
        functions = self._functions(self._fields(self._section_points(points)))
        return {k: np.clip(functions[k], -reach, reach) for k in self.implicit_phases()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of phase 1 (the cortex): the exact signed distance to it."""
        q = self._section_points(points)
        return np.clip(self._evaluate(q, "function", CORTEX), -reach, reach)

    # -- grids -----------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, what: str, phase: int | None = None) -> np.ndarray:
        """``phase``, ``label`` or the ``function`` of a phase on a grid: the section,
        extruded along the axis."""
        points, (nu, nv) = pixel_centres(grid, (self._u, self._v))
        points = points - self.centre
        dtype = {"phase": np.uint8, "label": np.int32, "function": np.float32}[what]
        flat = np.empty(len(points), dtype=dtype)
        for start in range(0, len(points), _CHUNK):
            stop = min(len(points), start + _CHUNK)
            flat[start:stop] = self._evaluate(points[start:stop], what, phase)
        na = int(grid.shape[self.axis])
        out = np.broadcast_to(flat.reshape(nu, nv)[:, :, None], (nu, nv, na))
        return np.ascontiguousarray(np.moveaxis(out, [0, 1, 2], [self._u, self._v, self.axis]))

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._on_grid(grid, "phase")
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(int(n) * ss for n in grid.shape))
        ph = (self._on_grid(fine, "phase") == CORTEX).astype(np.float32)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels (int32): the outside, the sectors of the layers of the cortex
        and the cells of the core."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "label")
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase at the centres of the voxels of a grid (see
        :meth:`phase_level_sets_at`)."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "function", phase)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of phase 1 (the cortex) on a grid."""
        return self.phase_level_set(CORTEX, shape, voxel_size=voxel_size, grid=grid)

    # -- exact measures --------------------------------------------------------------------

    def _stiffener_area(self) -> float:
        """The area of the stiffeners within the core (they do not overlap)."""
        cap = 16
        total = 0.0
        h = self._half
        for k in range(len(self._ends)):
            vx = np.array([-h, h, h, -h, 0.0, 0.0, 0.0, 0.0] + [0.0] * (cap - 8))
            vy = np.array([-h, -h, h, h, 0.0, 0.0, 0.0, 0.0] + [0.0] * (cap - 8))
            tx, ty = np.empty(cap), np.empty(cap)
            a = self._axes[k]
            w = 0.5 * self.stiffener_thickness
            m = _clip(vx, vy, 4, -a[0, 0], -a[0, 1], -self._ends[k], tx, ty)
            m = _clip(tx, ty, m, a[1, 0], a[1, 1], w, vx, vy)
            m = _clip(vx, vy, m, -a[1, 0], -a[1, 1], w, tx, ty)
            if m >= 3:
                total += _core_area(tx, ty, m, *self._inner)
        return total

    def cell_areas(self, depth: float = 0.0) -> np.ndarray:
        """The area of each cell within the core (``depth``: of its points farther than it from
        the edges shared with the other cells), the stiffeners left out of it: exact."""
        if not len(self.germs):
            return np.array([_rounded_area(*self._inner) - self._stiffener_area()])
        if len(self.germs) == 1:
            depth = 0.0  # a single cell, no edge
        return _cell_areas(self._local, self.weights, self._ptr, self._idx, float(depth),
                           self._half, *self._inner, self._axes, self._ends,
                           self.stiffener_thickness)  # fmt: skip

    def areas(self) -> dict[str, float]:
        """The exact areas of the section: ``tube`` (inside the outer boundary), ``cortex``,
        ``core``, ``stiffeners`` (within the core), ``lumens`` (the void of the cells) and
        ``walls`` (the walls of the cells and the stiffeners: phase 2)."""
        tube = _rounded_area(*self._outer)
        core = _rounded_area(*self._inner)
        lumens = float(self.cell_areas(0.5 * self.wall_thickness).sum())
        return {"tube": tube, "cortex": tube - core, "core": core,
                "stiffeners": self._stiffener_area(), "lumens": lumens,
                "walls": core - lumens}  # fmt: skip

    def phase_fractions(self) -> dict[int, float]:
        """Volume fractions of the phases, exact (to the rounding of the areas of polygons cut
        by circles)."""
        lengths = np.asarray(self.domain.lengths, dtype=float)
        section = float(lengths[self._u] * lengths[self._v])
        a = self.areas()
        out = {VOID: 1.0 - (a["cortex"] + a["walls"]) / section, CORTEX: a["cortex"] / section,
               FOAM: a["walls"] / section}  # fmt: skip
        return {k: out[k] for k in self.implicit_phases()}

    def layer_fractions_of_box(self) -> np.ndarray:
        """The exact fraction of the box in each layer of the cortex, from the outside in."""
        lengths = np.asarray(self.domain.lengths, dtype=float)
        section = float(lengths[self._u] * lengths[self._v])
        bu, bv, r = self._outer
        depths = np.concatenate([[0.0], self._cuts, [self.thickness]])
        sets = [_rounded_area(bu - d, bv - d, max(r - d, 0.0)) for d in depths]
        return -np.diff(sets) / section

    def section_moments(self) -> dict[str, float]:
        """The area, the second moments ``I_u``, ``I_v`` and the polar moment ``J`` of the
        section of the cortex about its centre (:func:`section_moments`)."""
        return section_moments(self.radius, self.thickness, tuple(self.half_widths))

    def axial_modulus(self, materials) -> float:
        """The Young's modulus along the tube by the rule of mixtures of the exact fractions,
        ``materials`` the isotropic materials of the phases (a void or no material for the
        void): exact for one Poisson's ratio."""
        total = 0.0
        for k, f in self.phase_fractions().items():
            m = materials.get(k)
            if m is None or m.void:
                continue
            if m.stiffness is not None:
                raise ValueError("axial_modulus: isotropic materials")
            total += f * float(m.young)
        return total

    def cortex_axial_modulus(self, material, fractions=None) -> float:
        """The Young's modulus of the cortex along the tube as a laminate of its layers
        stretched in their plane: ``material`` that of every layer, its axis 3 along the
        fibres and its axis 1 along the normal of the wall (as the frames of the labels), turned
        by the angle of each layer; ``Q_k`` the plane-stress stiffness of the layer ``k`` in the
        axes (axis, tangent) of the wall, ``A = sum_k phi_k Q_k`` over the shares ``phi_k`` of
        the layers in the cortex (``fractions``; the exact shares of their areas by default)
        and ``E = A_11 - A_12^2 / A_22``: the layers stretch together along the axis and
        contract together around it, free across the wall, and a periodic tube does not twist
        (:func:`morphogen.models.wood.laminate_axial_modulus`). Exact for isotropic layers,
        a thin-wall estimate for the others."""
        from morphogen.models.wood import S2, reduced_stiffness

        if fractions is None:
            fractions = self.layer_fractions_of_box()
        shares = np.asarray(fractions, dtype=float).reshape(-1)
        if len(shares) != len(self.layer_angles):
            raise ValueError("cortex_axial_modulus: one fraction per layer")
        shares = shares / shares.sum()
        a = sum(f * reduced_stiffness(material, angle, S2)
                for f, angle in zip(shares, self.layer_angles, strict=True))  # fmt: skip
        return float(a[0, 0] - a[0, 1] ** 2 / a[1, 1])

    def statistics(self) -> dict:
        """The number of cells, the exact fractions of the box in the ``cortex`` and in the
        ``core``, the ``relative_density`` of the core (its walls and stiffeners over its
        area), the ratio ``a/t`` of the radius of the middle of the cortex to its thickness
        (``radius_to_thickness``, that of Eq. 9 for a circle), the mean width of the cells (of
        the hexagons of their areas), and ``size_ratio``, the mean width of the cells whose
        germs lie in the inner third of the depth of the core over that of those in its outer
        third (NaN without cells in either)."""
        a = self.areas()
        lengths = np.asarray(self.domain.lengths, dtype=float)
        section = float(lengths[self._u] * lengths[self._v])
        out = {
            "n_cells": len(self.germs),
            "cortex": a["cortex"] / section,
            "core": a["core"] / section,
            "relative_density": a["walls"] / a["core"],
            "radius_to_thickness": (self.radius - 0.5 * self.thickness) / self.thickness,
            "mean_cell_size": math.nan,
            "size_ratio": math.nan,
        }
        if len(self.germs) >= 2:
            width = np.sqrt(self.cell_areas() / HEXAGON)
            depth = -_rounded_sdf(self._local[:, 0], self._local[:, 1], *self._inner)
            where = depth / self._depth
            out["mean_cell_size"] = float(width.mean())
            outer, inner = where < 1.0 / 3.0, where > 2.0 / 3.0
            if outer.any() and inner.any():
                out["size_ratio"] = float(width[inner].mean() / width[outer].mean())
        return out

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        return {"n_cells": len(self.germs), "n_stiffeners": len(self._ends),
                "n_labels": self.n_labels}  # fmt: skip

    def _geometry(self) -> dict:
        return {
            "axis": self.axis,
            "centre": self.centre.tolist(),
            "radius": self.radius,
            "half_widths": self.half_widths.tolist(),
            "thickness": self.thickness,
            "layer_angles": list(self.layer_angles),
            "layer_fractions": list(self.layer_fractions),
            "sectors": self.sectors,
            "wall_thickness": self.wall_thickness,
            "germs": self.germs.tolist(),
            "weights": self.weights.tolist(),
            "stiffener_angles": self.stiffener_angles.tolist(),
            "stiffener_thickness": self.stiffener_thickness,
            "stiffener_depth": self.stiffener_depth,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["axis"], g["centre"], g["radius"], g["half_widths"],
                   g["thickness"], g.get("layer_angles", (90.0, 0.0)),
                   g.get("layer_fractions"), g.get("sectors", 8),
                   g.get("wall_thickness", 0.0), g.get("germs", ()), g.get("weights"),
                   g.get("stiffener_angles", ()), g.get("stiffener_thickness", 0.0),
                   g.get("stiffener_depth", 0.5), **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------------
# Model


@register
@dataclass(frozen=True)
class FoamCoreTube(Model):
    """A tube of a fibrous cortex around a closed-cell foam: porcupine quills, the rachis of
    feathers, the toucan beak (Wang et al. 2016; Sullivan et al. 2017; Chen et al. 2012)."""

    name = "foam_core_tube"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {VOID: "void", CORTEX: "cortex",
                                        FOAM: "foam walls and stiffeners"}  # fmt: skip
    count_label = "cells"
    has_level_set: ClassVar[bool] = False

    radius: float = param(
        doc="Outer radius of the tube; with half_widths, the radius of the rounded corners of "
        "its section",
        unit="length",
    )
    cortex_thickness: float = param(doc="Thickness of the cortex (phase 1)", unit="length")
    cell_size: float = param(
        doc="Width of the foam cells next to the cortex (that of the hexagons of their areas, "
        "between opposite walls); 0: a hollow tube",
        unit="length",
    )
    wall_thickness: float | None = param(
        None, doc="Thickness of the walls of the cells (default: a tenth of cell_size)",
        unit="length",
    )  # fmt: skip
    size_gradient: float = param(
        0.0,
        doc="Growth of the cells towards the centre: (1 + size_gradient) times wider at the "
        "centre than next to the cortex, linearly with the depth in the core (above -1)",
    )
    regularity: float = param(
        0.7,
        doc="Least distance between the germs of the cells, in jamming distances of their "
        "random sequential addition (0: Poisson germs; at most 0.9)",
        kind="fraction",
    )
    half_widths: tuple[float, ...] | None = param(
        None,
        doc="Half-widths of the outer section along the two axes of the section: a rectangle "
        "whose corners are rounded with radius (none: a circle)",
        kind="floats",
        unit="length",
    )
    layer_angles: tuple[float, ...] = param(
        (90.0, 0.0),
        doc="Angle of the fibres of each layer of the cortex with the axis, from the outer "
        "layer inward (degrees: 90 circumferential, 0 longitudinal; positive right-handed)",
        kind="floats",
    )
    layer_fractions: tuple[float, ...] | None = param(
        None,
        doc="Thicknesses of the layers of the cortex, as fractions of it, from the outer "
        "layer inward (equal by default)",
        kind="floats",
    )
    sectors: int = param(
        8,
        doc="Sectors of each layer of the cortex, by the direction of its normal, each a label "
        "turned by its fibres",
        kind="int",
    )
    stiffeners: int = param(
        0, doc="Radial stiffeners, walls from the cortex towards the centre", kind="int"
    )
    stiffener_thickness: float | None = param(
        None,
        doc="Thickness of the stiffeners (default: twice wall_thickness; a fifth of the "
        "cortex in a hollow tube)",
        unit="length",
    )
    stiffener_depth: float = param(
        0.5,
        doc="Reach of the stiffeners from the cortex, as a fraction of the distance from its "
        "inner surface to the centre along them",
        kind="fraction",
    )
    axis: int = param(2, doc="Axis of the tube (0: x, 1: y, 2: z)", kind="int")

    # -- parameters ------------------------------------------------------------------------

    @property
    def outer(self) -> tuple[float, float, float]:
        """The half-widths and the corner radius of the outer section."""
        r = float(self.radius)
        if self.half_widths is None:
            return r, r, r
        return float(self.half_widths[0]), float(self.half_widths[1]), r

    @property
    def inner(self) -> tuple[float, float, float]:
        """The half-widths and the corner radius of the inner boundary of the cortex."""
        bu, bv, r = self.outer
        t = float(self.cortex_thickness)
        return bu - t, bv - t, max(r - t, 0.0)

    @property
    def walls(self) -> float:
        """The thickness of the walls of the cells."""
        if self.wall_thickness is not None:
            return float(self.wall_thickness)
        return 0.1 * float(self.cell_size)

    @property
    def stiffener_walls(self) -> float:
        """The thickness of the stiffeners."""
        if self.stiffener_thickness is not None:
            return float(self.stiffener_thickness)
        if self.cell_size > 0.0:
            return 2.0 * self.walls
        return 0.2 * float(self.cortex_thickness)

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not (math.isfinite(self.radius) and self.radius > 0.0):
            raise ValueError(f"radius: a positive length, got {self.radius!r}")
        if self.half_widths is not None:
            if len(self.half_widths) != 2:
                raise ValueError("half_widths: two half-widths, along the two axes of the section")
            if min(self.half_widths) < self.radius * (1.0 - 1e-12):
                raise ValueError("half_widths: no smaller than the radius of the corners")
        bu, bv, _ = self.outer
        if not 0.0 < self.cortex_thickness < min(bu, bv):
            raise ValueError(
                f"cortex_thickness: positive and thinner than the tube ({min(bu, bv):g}), got "
                f"{self.cortex_thickness!r}"
            )
        if not self.size_gradient > -1.0 or not math.isfinite(self.size_gradient):
            raise ValueError(f"size_gradient: above -1, got {self.size_gradient!r}")
        if not 0.0 <= self.regularity <= 0.9:
            raise ValueError(f"regularity: from 0 (Poisson germs) to 0.9, got {self.regularity!r}")
        if not (math.isfinite(self.cell_size) and self.cell_size >= 0.0):
            raise ValueError(f"cell_size: a positive length (0: hollow), got {self.cell_size!r}")
        if self.cell_size > 0.0:
            smallest = float(self.cell_size) * min(1.0, 1.0 + self.size_gradient)
            if not 0.0 < self.walls < smallest:
                raise ValueError(
                    f"wall_thickness: positive and thinner than the smallest cells "
                    f"({smallest:g}), got {self.walls!r}"
                )
        elif self.wall_thickness is not None and not self.wall_thickness > 0.0:
            raise ValueError("wall_thickness: a positive length")
        if not self.layer_angles or not all(-90.0 <= a <= 90.0 for a in self.layer_angles):
            raise ValueError("layer_angles: angles in [-90, 90] degrees, one per layer")
        if self.layer_fractions is not None:
            if len(self.layer_fractions) != len(self.layer_angles):
                raise ValueError("layer_fractions: one fraction per layer (layer_angles)")
            if not all(f > 0.0 for f in self.layer_fractions):
                raise ValueError("layer_fractions: positive fractions")
        if self.sectors < 1:
            raise ValueError("sectors: at least 1")
        if self.stiffeners < 0:
            raise ValueError("stiffeners: a number of stiffeners, 0 or more")
        if not 0.0 < self.stiffener_depth < 1.0:
            raise ValueError(f"stiffener_depth: in (0, 1), got {self.stiffener_depth!r}")
        if self.stiffener_thickness is not None and not self.stiffener_thickness > 0.0:
            raise ValueError("stiffener_thickness: a positive length")
        if self.stiffeners > 0:
            # the inner ends at least (1 - depth) D from the centre, D the depth of the core:
            # each stiffener within its sector of the angle 2 pi / stiffeners, whatever their
            # turn
            depth = min(self.inner[:2])
            end = (1.0 - self.stiffener_depth) * depth
            h = 0.5 * self.stiffener_walls
            if h >= 0.5 * depth:
                raise ValueError("stiffener_thickness: thinner than the core")
            if self.stiffeners >= 2 and math.atan2(h, end) >= math.pi / self.stiffeners:
                raise ValueError(
                    "stiffener_depth: the stiffeners would meet near the centre (fewer, thinner "
                    "or shorter stiffeners)"
                )

    def active_phases(self) -> dict[int, str]:
        out = {VOID: self.phases[VOID], CORTEX: self.phases[CORTEX]}
        if self.cell_size > 0.0 or self.stiffeners > 0:
            out[FOAM] = self.phases[FOAM]
        return out

    # -- the cells -------------------------------------------------------------------------

    def local_size(self, depth) -> np.ndarray:
        """The width of the cells at a ``depth`` in the core (from the inner surface of the
        cortex)."""
        d = min(self.inner[:2])
        return float(self.cell_size) * (1.0 + self.size_gradient * np.asarray(depth) / d)

    def _over_core(self, integrand) -> float:
        """``int_core f(delta) dA`` for a function of the depth: the core is the union of the
        boundaries of its inner parallel sets, of perimeters ``P(delta)`` (Gauss quadrature on
        the two panels either side of the depth of the corner radius)."""
        bu, bv, rc = self.inner
        d = min(bu, bv)
        x, w = _GAUSS
        total = 0.0
        for lo, hi in ((0.0, min(rc, d)), (min(rc, d), d)):
            if hi <= lo:
                continue
            depth = 0.5 * (hi + lo) + 0.5 * (hi - lo) * x
            perimeter = 4.0 * (bu + bv - 2.0 * depth) - (8.0 - 2.0 * math.pi) * np.maximum(
                rc - depth, 0.0)  # fmt: skip
            total += 0.5 * (hi - lo) * float(np.sum(w * perimeter * integrand(depth)))
        return total

    @property
    def expected_cells(self) -> float:
        """The number of hexagons of the local width that tile the core."""
        if not self.cell_size > 0.0:
            return 0.0
        return self._over_core(lambda depth: 1.0 / (HEXAGON * self.local_size(depth) ** 2))

    def _germs(self, rng) -> tuple[np.ndarray, np.ndarray]:
        """Germs of the cells about the centre, and their weights: a random sequential
        addition of discs of radii ``regularity`` times half the jamming distance of the
        local cells, drawn with the density of the cells."""
        n = max(1, round(self.expected_cells))
        bu, bv, rc = self.inner
        d = min(bu, bv)
        smallest = float(self.cell_size) * min(1.0, 1.0 + self.size_gradient)
        kappa = 0.5 * self.regularity * _JAMMED
        largest = float(self.cell_size) * max(1.0, 1.0 + self.size_gradient)
        h = 2.0 * kappa * largest if self.regularity > 0.0 else 2.0 * d
        lower = np.array([-bu, -bv])
        nx, ny = max(1, math.ceil(2.0 * bu / h)), max(1, math.ceil(2.0 * bv / h))
        if nx * ny > 50_000_000:
            raise ValueError("cell_size: far too small for the core")
        head = np.full(nx * ny, -1, dtype=np.int64)
        nxt = np.full(n, -1, dtype=np.int64)
        pos, rad = np.empty((n, 2)), np.empty(n)
        placed, drawn = 0, 0
        while placed < n:
            if drawn > _ATTEMPTS * n + 100_000:
                raise ValueError(
                    f"regularity: no room for the germ {placed + 1} of {n} after {drawn} "
                    "attempts (a lower regularity)"
                )
            cand = lower + rng.random((_BATCH, 2)) * 2.0 * np.array([bu, bv])
            depth = -_rounded_sdf(cand[:, 0], cand[:, 1], bu, bv, rc)
            size = self.local_size(np.clip(depth, 0.0, d))
            keep = (depth > 0.0) & (rng.random(_BATCH) < (smallest / size) ** 2)
            drawn += _BATCH
            cand, radii = cand[keep], kappa * size[keep]
            if self.regularity == 0.0:
                take = min(len(cand), n - placed)
                pos[placed : placed + take] = cand[:take]
                rad[placed : placed + take] = 0.0
                placed += take
                continue
            placed = _hardcore(np.ascontiguousarray(cand), radii, n, lower, h, nx, ny, head,
                               nxt, pos, rad, placed)  # fmt: skip
        return pos, rad**2

    def generate(self, domain: Domain, seed: SeedLike = None) -> FoamCoreStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        u, v = plane_axes(self.axis)
        lower = np.asarray(domain.lower, dtype=float)[[u, v]]
        lengths = np.asarray(domain.lengths, dtype=float)[[u, v]]
        bu, bv, r = self.outer
        if bu > 0.5 * lengths[0] * (1.0 + 1e-12) or bv > 0.5 * lengths[1] * (1.0 + 1e-12):
            raise ValueError(
                f"foam_core_tube: the tube ({2 * bu:g} x {2 * bv:g}) does not fit in the "
                f"section of the box ({lengths[0]:g} x {lengths[1]:g})"
            )
        centre = lower + 0.5 * lengths
        angles = np.zeros(0)
        if self.stiffeners > 0:
            start = rng.random() * 2.0 * math.pi / self.stiffeners
            angles = start + 2.0 * math.pi * np.arange(self.stiffeners) / self.stiffeners
        germs, weights = np.zeros((0, 2)), np.zeros(0)
        if self.cell_size > 0.0:
            germs, weights = self._germs(rng)
        return FoamCoreStructure(
            domain,
            self.axis,
            centre,
            r,
            (bu, bv),
            self.cortex_thickness,
            self.layer_angles,
            self.layer_fractions,
            self.sectors,
            self.walls,
            centre + germs,
            weights,
            angles,
            self.stiffener_walls,
            self.stiffener_depth,
            model=self,
            seed=seed_info,
        )

    def expected_count(self, domain: Domain) -> float | None:
        """The number of cells of the core (the same in any box that holds the tube)."""
        if not self.cell_size > 0.0:
            return None
        return float(max(1, round(self.expected_cells)))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The areas of the cortex and of the core, the ratio ``a/t`` of the radius of the
        middle of the cortex to its thickness, the number of cells, the relative density of
        regular hexagons of the local width with walls ``w`` thick (``1 - (1 - w/s)^2``
        averaged over the core: the random cells hold a few per cent more walls) and, with a
        domain, the fractions of its section in the cortex and in the core."""
        bu, bv, r = self.outer
        core = _rounded_area(*self.inner)
        cortex = _rounded_area(bu, bv, r) - core
        t = float(self.cortex_thickness)
        out = {
            "cortex_area": cortex,
            "core_area": core,
            "radius_to_thickness": (r - 0.5 * t) / t,
        }
        if self.cell_size > 0.0:
            w = self.walls
            out["cells"] = self.expected_cells
            out["hexagonal_relative_density"] = self._over_core(
                lambda depth: 1.0 - (1.0 - w / self.local_size(depth)) ** 2) / core  # fmt: skip
        if domain is not None:
            u, v = plane_axes(self.axis)
            section = float(domain.lengths[u] * domain.lengths[v])
            out["cortex_fraction"] = cortex / section
            out["core_fraction"] = core / section
        return out
