"""Swelling honeycombs: the hygroscopic keels of ice plant seed capsules and their actuators.

The seed capsule of the ice plant *Delosperma nakurense* keeps its seeds under five valves,
which unfold outwards and backwards over about 150 degrees within minutes of wetting
(Harrington et al. 2011). Each valve is moved by a hygroscopic keel, a tissue of cells
elongated along the keel (Z), hexagonal to elliptical in section, whose lignified walls are
lined by a cellulosic inner layer (CIL) that absorbs large amounts of water. The cells are
84.4 x 24.4 um across when wet (X along their long axis, Y along their short axis) and
77.2 x 5.9 um when dry (Harrington et al. 2011, Table 1): they open about fourfold along Y
(4.15) and barely along X (1.09), their sections grow 3.75 times and their perimeters 1.19
times; when wet, the cells attached to the backing of the valve are 20 % lower along Y than
those near the ridge of the keel. Removing the CIL with a cellulase leaves cells that no
longer close on drying (Table 2). For walls of an isotropic material, the honeycomb of
Gibson and Ashby makes the dry keel about 5,500 times stiffer along X than along Y and the
wet keel about 30 times (Eq. 1): the swelling CIL opens the cells along their compliant
axis. Guiducci et al. (2014) model the keel as a diamond honeycomb (walls meeting at 28
degrees, slenderness above 10) pressurized from within: its cells open by bending until
their walls meet at right angles, then their walls stretch. Guiducci et al. (2015) design
actuating honeycombs of nonconvex cells, whose inflation with walls of fixed lengths ends
at the cyclic polygon of their walls; the keels reach directional strains of up to 300 %.

**Geometry.** The cells are prisms along ``axis`` over the hexagons of the honeycomb of
Gibson and Ashby (1997) in the section, whose axes ``u`` and ``v`` are the two others in
increasing order: walls of length ``h`` (``length_ratio`` times ``wall_length``) along
``u``, inclined walls of length ``l`` (``wall_length``) at ``theta`` (``angle``) from
``v``. A cell spans ``h + 2 l sin(theta)`` along ``u`` and ``2 l cos(theta)`` along ``v``
(the X and Y of Harrington et al., whose angle alpha is ``theta``); the columns of cells
are ``h + l sin(theta)`` apart along ``u``, each shifted by half a cell along ``v`` from the
next. Negative angles give re-entrant cells; ``h = 0`` gives the diamond honeycomb of
Guiducci et al. (2014), whose honeycomb angle (between the walls of a joint) is ``180 - 2
theta``. The lattice is translated at random. A periodic box holds whole periods, ``2 (h +
l sin(theta))`` by ``2 l cos(theta)``: the lattice stretches to fit it. With ``gradient``
``g``, the height of the cells varies along ``v`` as ``1 + g (2t - 1)`` (``t`` from 0 to 1
across the box, constant beyond its faces): ``g = 1/9`` makes the cells at the lower face
20 % lower than those at the upper face, as from the backing to the ridge of the wet keel.

The walls (phase 1) are the points closer than ``t / 2`` (``wall_thickness``) to the
boundaries of the hexagons, the mid-lines of the walls; the lumens are lined by the
swelling layer (phase 2), the points of the lumen within ``lining`` of the walls, the rest
of the lumens being void (phase 0); with ``fill``, the layer fills the lumens (a composite
of two phases). Each cell is a label, its walls cut along their mid-lines. All the phases
are given by the distance ``d`` of a point to the boundary of its cell, exact: their
implicit functions are ``d - t / 2`` (walls), ``max(t / 2 - d, d - t / 2 - w)`` (the
layer, ``w`` its thickness) and ``t / 2 + w - d`` (the void).

**Closed forms.** The fractions of a realization are exact: in a cell, the walls take the
hexagon less its inner parallel set at ``t / 2``, a hexagon when the cell is convex (and
cut by the faces of a box that is not periodic), with the arcs of its reflex vertices when
it is re-entrant (then integrated along ``v``). Thin walls bending as beams give the
in-plane moduli of Gibson and Ashby (:func:`gibson_ashby`) and the anisotropy of Harrington
et al. (:func:`stiffness_anisotropy`, their Eq. 1). Inflated with walls of fixed lengths,
a cell ends as the cyclic polygon of its walls (Guiducci et al. 2015, Eq. 1:
:func:`cyclic_polygon`), the hexagon of the honeycomb as that of ``sin(theta*) = (sqrt(r^2
+ 8) - r) / 4`` (``r = h / l``, :func:`inflation_limit`): for the diamond honeycomb, square
cells, the geometric limit of the eigenstrains of the Born lattice of Guiducci et al.
(2014, Eq. 3.6, :func:`born_eigenstrains`). The walls of the square cells then stretch by
the Laplace law of the article (Eq. 3.2, :func:`laplace_wall_strain`), whose strain
diverges at a finite pressure when the walls thin (:func:`laplace_divergence`). A swelling
layer filling the lumens makes a composite of two phases, whose effective swelling follows
from its compliance by Levin's relation (:func:`levin_expansion`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import plane_axes
from morphogen.models.wood import _clipped_area
from morphogen.seeding import SeedLike, make_rng

VOID, WALL, LINING = 0, 1, 2
#: The cells of the hygroscopic keel of *Delosperma nakurense* in section (Harrington et
#: al. 2011, Table 1, means in um and um^2): lengths along their long axis X and short axis
#: Y, perimeters and areas, wet (129 cells) and dry (110 cells)
KEEL_CELLS: dict[str, dict[str, float]] = {
    "wet": {"X": 84.4, "Y": 24.4, "perimeter": 198.1, "area": 1477.4},
    "dry": {"X": 77.2, "Y": 5.9, "perimeter": 166.1, "area": 394.5},
}
#: The gradient of the height of the wet keel cells, 20 % lower at the backing than at the
#: ridge (Harrington et al. 2011): (1 - g) / (1 + g) = 0.8
KEEL_GRADIENT = 1.0 / 9.0
#: Points per query (bounds the memory of large grids)
_CHUNK = 1 << 18
#: Gauss points of the integrals along v of the inner parallel sets of re-entrant cells, in
#: each piece between their critical heights (after a cosine substitution)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


# ----------------------------------------------------------------------------------------
# Closed forms


def gibson_ashby(length_ratio: float, angle: float, thickness_ratio: float = 1.0) -> dict:
    """The in-plane moduli of the honeycomb of Gibson and Ashby (1997, section 4.3), over the
    Young's modulus of its walls: walls of length ``h = length_ratio l`` along the first axis
    ``u``, inclined walls of length ``l`` at ``angle`` (``theta``, degrees) from the second
    axis ``v``, all ``t = thickness_ratio l`` thick and bending as beams (thin walls). With
    ``r = h / l``, ``s = sin(theta)``, ``c = cos(theta)``: ``E_u = (t/l)^3 (r + s) / c^3``
    along the walls ``h`` (the X of Harrington et al.), ``E_v = (t/l)^3 c / ((r + s) s^2)``
    across them, ``nu_uv = (r + s) s / c^2`` (the contraction along ``v`` under a stress
    along ``u``), ``nu_vu = c^2 / ((r + s) s)`` and ``G_uv = (t/l)^3 (r + s) / (r^2 (1 + 2r)
    c)``; inf where the walls do not bend."""
    r, k = float(length_ratio), float(thickness_ratio)
    th = math.radians(float(angle))
    s, c = math.sin(th), math.cos(th)
    k3 = k**3
    if not (-90.0 < float(angle) < 90.0 and r + s > 0.0):
        raise ValueError("gibson_ashby: an angle in (-90, 90) degrees and h / l + sin > 0")
    return {
        "E_u": k3 * (r + s) / c**3,
        "E_v": k3 * c / ((r + s) * s * s) if s != 0.0 else math.inf,
        "nu_uv": (r + s) * s / (c * c),
        "nu_vu": c * c / ((r + s) * s) if s != 0.0 else math.inf,
        "G_uv": k3 * (r + s) / (r * r * (1.0 + 2.0 * r) * c) if r > 0.0 else math.inf,
    }


def stiffness_anisotropy(length_ratio: float, angle: float) -> float:
    """The ratio of the moduli of :func:`gibson_ashby` along and across the walls ``h``,
    ``E_u / E_v = (h/l + sin(theta))^2 sin^2(theta) / cos^4(theta)`` (Harrington et al. 2011,
    Eq. 1: Ex / Ey, ``theta`` their alpha)."""
    th = math.radians(float(angle))
    s, c = math.sin(th), math.cos(th)
    return (float(length_ratio) + s) ** 2 * s * s / c**4


def cell_from_extents(width: float, height: float, length_ratio: float) -> tuple:
    """The walls ``(h, l, theta)`` (theta in degrees) of the hexagon of the honeycomb that
    spans ``width = h + 2 l sin(theta)`` along ``u`` and ``height = 2 l cos(theta)`` along
    ``v`` with ``h = length_ratio l`` (the cells of Harrington et al. 2011, Fig. 3i): with
    ``q = height / width``, ``cos(theta + atan(q)) = q r / (2 sqrt(1 + q^2))``."""
    q, r = float(height) / float(width), float(length_ratio)
    x = q * r / (2.0 * math.sqrt(1.0 + q * q))
    if not (width > 0.0 and height > 0.0 and r >= 0.0 and x <= 1.0):
        raise ValueError("cell_from_extents: no hexagon of these extents and length ratio")
    th = math.acos(x) - math.atan(q)
    wall = 0.5 * float(height) / math.cos(th)
    return r * wall, wall, math.degrees(th)


def cell_for_anisotropy(anisotropy: float, aspect: float) -> tuple:
    """The length ratio ``h / l`` and the angle (degrees) of the hexagon of aspect ``aspect
    = Y / X`` (:func:`cell_from_extents`) whose anisotropy (:func:`stiffness_anisotropy`)
    is ``anisotropy``: the geometry behind a value of Eq. 1 of Harrington et al. (2011)."""

    def excess(r):
        return math.log(stiffness_anisotropy(r, cell_from_extents(1.0, aspect, r)[2]) / anisotropy)

    top = 2.0 / aspect - 1e-9  # the flat walls alone: theta = 90 degrees
    lo, hi = 0.0, top
    if excess(lo) * excess(hi) > 0.0:
        raise ValueError("cell_for_anisotropy: no hexagon of this aspect has this anisotropy")
    r = brentq(excess, lo, hi, xtol=1e-14, rtol=1e-14)
    return r, cell_from_extents(1.0, aspect, r)[2]


def cyclic_polygon(lengths) -> tuple[float, float]:
    """The radius and the area of the cyclic polygon of sides ``lengths`` (in this order,
    its vertices on a circle), the polygon of these sides of the largest area (Guiducci et
    al. 2015, after Legendre and Brewster): its radius ``R`` solves ``sum_i arcsin(l_i / 2R)
    = pi`` (their Eq. 1) when its centre lies inside, ``sum_{i != m} arcsin(l_i / 2R) =
    arcsin(l_m / 2R)`` for its longest side ``l_m`` otherwise; its area is ``sum_i (l_i / 2)
    sqrt(R^2 - l_i^2 / 4)``, the triangle of the longest side counted negative in the
    second case."""
    side = np.asarray(lengths, dtype=float).reshape(-1)
    if len(side) < 3 or np.any(side <= 0.0):
        raise ValueError("cyclic_polygon: three positive sides at least")
    m = int(np.argmax(side))
    longest, others = side[m], np.delete(side, m)
    if longest >= others.sum():
        raise ValueError("cyclic_polygon: the longest side must be shorter than the others")
    least = 0.5 * longest
    inside = np.arcsin(np.minimum(side / (2.0 * least), 1.0)).sum() >= math.pi

    def balance(radius):
        arcs = np.arcsin(np.minimum(others / (2.0 * radius), 1.0)).sum()
        big = math.asin(min(longest / (2.0 * radius), 1.0))
        return arcs + big - math.pi if inside else arcs - big

    hi = 2.0 * least
    while (balance(hi) > 0.0) == inside:
        hi *= 2.0
    radius = brentq(balance, least, hi, xtol=1e-15 * hi, rtol=1e-15)
    heights = np.sqrt(np.maximum(radius * radius - 0.25 * side * side, 0.0))
    triangles = 0.5 * side * heights
    if not inside:
        triangles[m] *= -1.0
    return float(radius), float(triangles.sum())


def inflation_limit(length_ratio: float, angle: float) -> dict[str, float]:
    """The honeycomb of :func:`gibson_ashby` inflated with walls of fixed lengths, its joints
    turning: its cells end as the cyclic hexagons of their walls (Guiducci et al. 2015),
    ``sin(theta*) = (sqrt(r^2 + 8) - r) / 4`` (``r = h / l``), and the honeycomb takes the
    strains ``(r + sin(theta*)) / (r + sin(theta)) - 1`` along ``u`` and ``cos(theta*) /
    cos(theta) - 1`` along ``v``. ``angle``: theta* (degrees); ``area_strain``: the largest
    growth of the cells with walls that do not stretch."""
    r = float(length_ratio)
    th = math.radians(float(angle))
    star = (math.sqrt(r * r + 8.0) - r) / 4.0
    strain_u = (r + star) / (r + math.sin(th)) - 1.0
    strain_v = math.sqrt(1.0 - star * star) / math.cos(th) - 1.0
    return {
        "angle": math.degrees(math.asin(star)),
        "strain_u": strain_u,
        "strain_v": strain_v,
        "area_strain": (1.0 + strain_u) * (1.0 + strain_v) - 1.0,
    }


def born_eigenstrains(alpha0: float, alpha: float, wall_strain: float = 0.0) -> tuple:
    """The eigenstrains of the diamond honeycomb whose honeycomb angle opens from ``alpha0``
    to ``alpha`` (degrees) while its walls stretch by ``wall_strain`` (Guiducci et al. 2014,
    Eq. 3.6): ``eps_x = (1 + eps) cos(alpha / 2) / cos(alpha0 / 2) - 1`` along its long
    diagonal and ``eps_y = (1 + eps) sin(alpha / 2) / sin(alpha0 / 2) - 1`` across it."""
    a0, a = math.radians(float(alpha0)) / 2.0, math.radians(float(alpha)) / 2.0
    e = 1.0 + float(wall_strain)
    return e * math.cos(a) / math.cos(a0) - 1.0, e * math.sin(a) / math.sin(a0) - 1.0


def laplace_wall_strain(pressure: float, young: float, slenderness: float,
                        poisson: float = 0.3) -> float:  # fmt: skip
    """The strain of the walls of square cells inflated by ``pressure``, walls of
    ``slenderness = l / t`` (Guiducci et al. 2014, Eq. 3.2): the Laplace law ``sigma = p R /
    T`` with ``R = (l / sqrt(2)) (1 + eps)``, ``T = (t / 2)(1 - nu eps)`` (the walls thin,
    ``sigma_T = 0``) gives ``E eps = sqrt(2) p (l / t)(1 + eps) / (1 - nu eps)``, the smaller
    root of ``nu eps^2 - (1 - a) eps + a = 0``, ``a = sqrt(2) p l / (E t)``; nan beyond the
    pressure of :func:`laplace_divergence`. (The article prints ``l`` for 1 and ``1 + nu
    eps``, which does not diverge.)"""
    a = math.sqrt(2.0) * float(pressure) * float(slenderness) / float(young)
    nu = float(poisson)
    if nu == 0.0:
        return a / (1.0 - a) if a < 1.0 else math.nan
    disc = (1.0 - a) ** 2 - 4.0 * nu * a
    if disc < 0.0 or a >= 1.0:
        return math.nan
    return 2.0 * a / ((1.0 - a) + math.sqrt(disc))  # the smaller root, without cancellation


def laplace_divergence(young: float, slenderness: float, poisson: float = 0.3) -> float:
    """The pressure beyond which the walls of :func:`laplace_wall_strain` find no equilibrium:
    ``p_c = a_c E / (sqrt(2) l / t)``, ``a_c = 1 + 2 nu - 2 sqrt(nu (1 + nu))``, the double root
    of the quadratic (at the strain ``(1 - a_c) / (2 nu)``); inf for ``nu = 0``."""
    nu = float(poisson)
    if nu <= 0.0:
        return math.inf
    a_c = 1.0 + 2.0 * nu - 2.0 * math.sqrt(nu * (1.0 + nu))
    return a_c * float(young) / (math.sqrt(2.0) * float(slenderness))


def levin_expansion(compliance, materials: dict, fractions: dict) -> np.ndarray:
    """The thermal expansion (Voigt strains 11, 22, 33, 23, 31, 12, engineering shears) of a
    composite of two isotropic phases, from its compliance ``compliance`` (6 x 6, the same
    notation): ``alpha = <alpha> + (S - <S>) (S_1 - S_2)^-1 (alpha_1 - alpha_2)``, ``<.>``
    the means over the phases of ``fractions`` (Levin 1967), exact whatever their
    arrangement. ``materials``: the two phases (an ``expansion`` each, or none)."""
    keys = sorted(materials)
    if len(keys) != 2:
        raise ValueError("levin_expansion: two phases")
    s_k, a_k = [], []
    for k in keys:
        m = materials[k]
        s_k.append(np.linalg.inv(np.asarray(m.matrix("elastic"), dtype=float)))
        a = np.asarray(m.expansion_tensor(), dtype=float)
        a_k.append(np.array([a[0, 0], a[1, 1], a[2, 2], 2 * a[1, 2], 2 * a[0, 2], 2 * a[0, 1]]))
    w = np.array([float(fractions[k]) for k in keys])
    w = w / w.sum()
    mean_s = w[0] * s_k[0] + w[1] * s_k[1]
    mean_a = w[0] * a_k[0] + w[1] * a_k[1]
    s = np.asarray(compliance, dtype=float)
    return mean_a + (s - mean_s) @ np.linalg.solve(s_k[0] - s_k[1], a_k[0] - a_k[1])


# ----------------------------------------------------------------------------------------
# Cells: the distance to their walls and the areas of their parts
#
# A cell of the column U whose side vertices lie at the height vm, its top and bottom walls
# at vt and vb: the vertices R = (U + h/2 + s, vm), (U + h/2, vt), (U - h/2, vt), L = (U - h/2
# - s, vm), (U - h/2, vb) and (U + h/2, vb), counterclockwise (s = l sin(theta), negative for
# re-entrant cells). It is symmetric about the line u = U: the distances of the points of its
# right half (du = |u - U|) are those to its right half.


def _segment_distance(px, py, ax, ay, bx, by):
    """Distances of the points ``(px, py)`` to the segments from ``(ax, ay)`` to ``(bx,
    by)`` (arrays that broadcast)."""
    ex, ey = bx - ax, by - ay
    t = np.clip(((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey), 0.0, 1.0)
    return np.hypot(px - ax - t * ex, py - ay - t * ey)


def _cell_distance(du, v, half, run, vb, vm, vt):
    """Distances of the points at ``du`` from the axis of their cells and at the heights
    ``v`` to the boundaries of the cells (``half = h / 2``, ``run = s``)."""
    over = np.maximum(du - half, 0.0)
    flat = np.minimum(np.hypot(over, v - vt), np.hypot(over, v - vb))
    side = half + run
    up = _segment_distance(du, v, side, vm, half, vt)
    down = _segment_distance(du, v, side, vm, half, vb)
    return np.minimum(flat, np.minimum(up, down))


def _cell_vertices(centre, half, run, vb, vm, vt) -> tuple[np.ndarray, np.ndarray]:
    """The vertices of a cell, counterclockwise from its right vertex."""
    vx = np.array([centre + half + run, centre + half, centre - half, centre - half - run,
                   centre - half, centre + half], dtype=float)  # fmt: skip
    vy = np.array([vm, vt, vt, vm, vb, vb], dtype=float)
    return vx, vy


def _box_planes(box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ulo, uhi, vlo, vhi = box
    return (np.array([1.0, -1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, -1.0]),
            np.array([uhi, -ulo, vhi, -vlo]))  # fmt: skip


def _clip(vx, vy, hx, hy, hc) -> float:
    return float(_clipped_area(np.ascontiguousarray(vx, dtype=float),
                               np.ascontiguousarray(vy, dtype=float),
                               np.ascontiguousarray(hx, dtype=float),
                               np.ascontiguousarray(hy, dtype=float),
                               np.ascontiguousarray(hc, dtype=float)))  # fmt: skip


def _stadium_left(v, x0, y0, x1, y1, r):
    """The smallest abscissa at the heights ``v`` of the points within ``r`` of the segment
    from ``(x0, y0)`` to ``(x1, y1)`` (inf where none): on the circles of its ends or on the
    lines parallel to it at the distance ``r``."""
    out = np.full(np.shape(v), np.inf)
    for x, y in ((x0, y0), (x1, y1)):
        dy = v - y
        near = np.abs(dy) <= r
        out[near] = np.minimum(out[near], x - np.sqrt(np.maximum(r * r - dy[near] ** 2, 0.0)))
    ex, ey = x1 - x0, y1 - y0
    length = math.hypot(ex, ey)
    nx, ny = -ey / length, ex / length
    for sign in (1.0, -1.0):
        t = (v - y0 - sign * r * ny) / ey
        ok = (t >= 0.0) & (t <= 1.0)
        out[ok] = np.minimum(out[ok], x0 + sign * r * nx + t[ok] * ex)
    return out


def _half_width(v, half, run, vb, vm, vt):
    """The half-widths of a cell at the heights ``v`` (between ``vb`` and ``vt``)."""
    return np.where(v >= vm, half + run * (vt - v) / (vt - vm), half + run * (v - vb) / (vm - vb))


def _offset_start(v, half, run, vb, vm, vt, r):
    """Where, from the axis of a cell, the points within ``r`` of its walls begin at the
    heights ``v``: a band from its side that the stadiums of its two right inclined walls
    cover (the half-width of the cell where none reaches)."""
    side = half + run
    start = np.minimum(
        _half_width(v, half, run, vb, vm, vt), _stadium_left(v, side, vm, half, vt, r)
    )
    return np.minimum(start, _stadium_left(v, half, vb, side, vm, r))


def _offset_half_width(v, half, run, vb, vm, vt, r):
    """The half-widths at the heights ``v`` of the points of a cell (its axis at 0) farther
    than ``r`` from its boundary: those of the cell less the band of :func:`_offset_start`
    (the top and bottom walls covering it all within ``r`` of them)."""
    w = _half_width(v, half, run, vb, vm, vt)
    a = np.clip(_offset_start(v, half, run, vb, vm, vt, r), 0.0, np.maximum(w, 0.0))
    a[(np.abs(v - vt) <= r) | (np.abs(v - vb) <= r)] = 0.0
    return a


def _roots(cuts: np.ndarray, fun) -> np.ndarray:
    """``cuts`` with the root of ``fun`` (vectorized) in each piece where it changes sign
    (one at most: ``fun`` is monotonous between the cuts, and evaluated just inside them,
    where it may jump)."""
    eps = 1e-12 * max(1.0, float(np.abs(cuts).max()))
    lo, hi = cuts[:-1] + eps, cuts[1:] - eps
    inner = hi > lo
    out = [cuts]
    for i in np.nonzero(inner & (fun(lo) * fun(hi) < 0.0))[0]:
        out.append([brentq(lambda x: float(fun(np.array([x]))[0]), lo[i], hi[i],
                           xtol=1e-15 * (1.0 + abs(hi[i])), rtol=1e-15)])  # fmt: skip
    return np.unique(np.concatenate(out))


def _chord_area(centre, half, run, vb, vm, vt, r, box) -> float:
    """The area of the points of a cell farther than ``r`` from its boundary (in the
    ``box``, or all): the integral along ``v`` of their chords, by Gauss points after a
    cosine substitution in each piece between the critical heights, which removes the
    singularities of the arcs. The critical heights: the ends of the walls and of their
    parallels at ``r``, and where the chords vanish or reach the faces of the box (the
    roots of monotonous functions between the former)."""
    lo, hi = vb, vt
    if box is not None:
        lo, hi = max(lo, box[2]), min(hi, box[3])
    if not hi > lo:
        return 0.0
    side = half + run
    cuts = [vb, vt, vm, vb + r, vt - r, vm - r, vm + r, lo, hi]
    for x0, y0, x1, y1 in ((side, vm, half, vt), (half, vb, side, vm)):
        ny = (x1 - x0) / math.hypot(x1 - x0, y1 - y0)
        cuts += [y0 + r * ny, y0 - r * ny, y1 + r * ny, y1 - r * ny]
    cuts = np.unique(np.clip(np.asarray(cuts, dtype=float), lo, hi))
    cuts = _roots(cuts, lambda v: _offset_start(v, half, run, vb, vm, vt, r))
    if box is not None:
        for face in (box[0], box[1]):  # either end of the chords on either face
            for sign in (-1.0, 1.0):
                cuts = _roots(cuts, lambda v, f=face, s=sign: centre + s * _offset_half_width(
                    v, half, run, vb, vm, vt, r) - f)  # fmt: skip
    a, b = cuts[:-1], cuts[1:]
    keep = b - a > 1e-15 * (hi - lo)
    a, b = a[keep], b[keep]
    phi = 0.5 * math.pi * (_NODES + 1.0)  # in (0, pi)
    mid, rad = 0.5 * (a + b), 0.5 * (b - a)
    v = (mid[:, None] - rad[:, None] * np.cos(phi)[None, :]).ravel()
    weight = (rad[:, None] * np.sin(phi)[None, :] * (0.5 * math.pi) * _WEIGHTS[None, :]).ravel()
    w = _offset_half_width(v, half, run, vb, vm, vt, r)
    left, right = centre - w, centre + w
    if box is not None:
        left, right = np.maximum(left, box[0]), np.minimum(right, box[1])
    return float(np.sum(weight * np.maximum(right - left, 0.0)))


def _offset_area(centre, half, run, vb, vm, vt, r, box=None) -> float:
    """The area of the points of a cell farther than ``r`` from its boundary, in ``box =
    (u0, u1, v0, v1)`` or all of them: exact for convex cells (the hexagon cut by its walls
    moved inward by ``r``), integrated along ``v`` for re-entrant ones (:func:`_chord_area`;
    their reflex vertices give arcs)."""
    vx, vy = _cell_vertices(centre, half, run, vb, vm, vt)
    planes = _box_planes(box) if box is not None else (np.zeros(0),) * 3
    if r <= 0.0:
        if run >= 0.0:
            return _clip(vx, vy, *planes)
        # re-entrant: the two convex trapezoids above and below the waist
        top = _clip(vx[[0, 1, 2, 3]], vy[[0, 1, 2, 3]], *planes)
        return top + _clip(vx[[3, 4, 5, 0]], vy[[3, 4, 5, 0]], *planes)
    if run < 0.0:
        return _chord_area(centre, half, run, vb, vm, vt, r, box)
    ex, ey = np.roll(vx, -1) - vx, np.roll(vy, -1) - vy
    length = np.hypot(ex, ey)
    ok = length > 0.0
    nx, ny = ey[ok] / length[ok], -ex[ok] / length[ok]  # outward normals
    hc = nx * vx[ok] + ny * vy[ok] - r
    return _clip(vx, vy, np.concatenate([nx, planes[0]]), np.concatenate([ny, planes[1]]),
                 np.concatenate([hc, planes[2]]))  # fmt: skip


def _inradius(half, run, vb, vm, vt) -> float:
    """The largest distance of the points of a cell to its boundary (the radius of its
    largest inscribed circle), on a fine sampling refined around its best point."""
    du = np.linspace(0.0, half + max(run, 0.0), 161)
    v = np.linspace(vb, vt, 161)
    best = 0.0
    centre = (0.0, 0.5 * (vb + vt))
    span = np.array([du[-1], vt - vb])
    for _ in range(4):
        x, y = np.meshgrid(du, v, indexing="ij")
        d = _cell_distance(x.ravel(), y.ravel(), half, run, vb, vm, vt)
        d[x.ravel() > _half_width(y.ravel(), half, run, vb, vm, vt)] = 0.0  # outside the cell
        i = int(np.argmax(d))
        best = max(best, float(d[i]))
        centre = (float(x.ravel()[i]), float(y.ravel()[i]))
        span = span / 8.0
        du = np.clip(np.linspace(centre[0] - span[0], centre[0] + span[0], 41), 0.0, None)
        v = np.clip(np.linspace(centre[1] - span[1], centre[1] + span[1], 41), vb, vt)
    return best


# ----------------------------------------------------------------------------------------
# The heights of the rows: a gradient of the height of the cells


def _profile_integral(t, g):
    """``F(t) = int_0^t dx / (1 + g (2x - 1))``."""
    t = np.asarray(t, dtype=float)
    if g == 0.0:
        return t
    return (np.log1p(g * (2.0 * t - 1.0)) - math.log1p(-g)) / (2.0 * g)


def _profile_inverse(y, g):
    """The inverse of :func:`_profile_integral`."""
    y = np.asarray(y, dtype=float)
    if g == 0.0:
        return y
    return (1.0 - g) * np.expm1(2.0 * g * y) / (2.0 * g)


def _periodic_levels(lower: float, length: float, n: int, phase: float, g: float):
    """``n`` heights over a period ``length`` from ``lower``, ``1 / (1 + g (2t - 1))`` of them
    per unit height (the rows as high as the profile), the first at ``phase`` of a row."""
    total = float(_profile_integral(1.0, g))
    t = _profile_inverse((np.arange(n) + phase) * total / n, g)
    return lower + length * t


def _open_levels(lower: float, length: float, step: float, phase: float, g: float,
                 margin: float):  # fmt: skip
    """Heights ``step (1 + g (2t - 1))`` apart around the box ``[lower, lower + length]``
    (the profile constant beyond its faces), ``margin`` beyond them."""
    inner = length * float(_profile_integral(1.0, g)) / step  # rows across the box

    def rank(v):  # the number of rows from the lower face to v
        if v < lower:
            return (v - lower) / (step * (1.0 - g))
        if v > lower + length:
            return inner + (v - lower - length) / (step * (1.0 + g))
        return length * float(_profile_integral((v - lower) / length, g)) / step

    k = np.arange(
        math.floor(rank(lower - margin)) - 1, math.ceil(rank(lower + length + margin)) + 2
    )
    x = k + phase
    out = np.empty(len(x))
    below, above = x < 0.0, x > inner
    out[below] = lower + x[below] * step * (1.0 - g)
    out[above] = lower + length + (x[above] - inner) * step * (1.0 + g)
    mid = ~(below | above)
    out[mid] = lower + length * _profile_inverse(x[mid] * step / length, g)
    return out


# ----------------------------------------------------------------------------------------
# Realizations


@register_kind
class SwellingStructure(Microstructure):
    """Hexagonal cells along ``axis`` (:class:`SwellingHoneycomb`): columns of cells along
    the second axis ``v`` of the section, the column ``j`` centred at ``origin + j (flat +
    run)`` along its first axis ``u`` (``columns`` of them), walls ``flat`` long along ``u``
    and inclined walls running ``run`` along ``u`` (negative: re-entrant cells) between the
    heights ``levels``; the cell ``(j, k)``, ``j + k`` even, has its side vertices at the
    height ``k`` and its top and bottom walls at the heights ``k + 1`` and ``k - 1``. In a
    periodic box the columns and the heights repeat (``columns`` and the number of heights
    even). The walls are ``thickness`` thick, lined by ``lining`` of the swelling layer (or
    filled with it: ``fill``). Labels: the cells, row by row."""

    kind = "swelling_honeycomb"
    pointwise = True
    has_labels = True

    def __init__(self, domain, axis, origin, flat, run, columns, levels, thickness,
                 lining=0.0, fill=False, **kwargs):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.origin = float(origin)
        self.flat = float(flat)
        self.run = float(run)
        self.columns = int(columns)
        self.levels = np.asarray(levels, dtype=float).reshape(-1)
        self.thickness = float(thickness)
        self.lining = float(lining)
        self.fill = bool(fill)
        self._setup()

    def _setup(self) -> None:
        d = self.domain
        self._u, self._v = plane_axes(self.axis)
        lo, ln = np.asarray(d.lower, dtype=float), np.asarray(d.lengths, dtype=float)
        self._lower = np.array([lo[self._u], lo[self._v]])
        self._lengths = np.array([ln[self._u], ln[self._v]])
        self._periodic = bool(d.periodic)
        self._step = self.flat + self.run
        self._half = 0.5 * self.flat
        if not (self._step > 0.0 and self._half + self.run > 0.0):
            raise ValueError("swelling honeycomb: walls that close the cells")
        if self.columns % 2 or (self._periodic and len(self.levels) % 2):
            raise ValueError("swelling honeycomb: an even number of columns and of rows")
        n = len(self.levels)
        if self._periodic:
            self._rows = np.arange(n)
            self.n_labels = n * self.columns // 2
        else:
            self._rows = np.arange(1, n - 1)  # the side vertices of the cells
            self.n_labels = (n - 2) * self.columns // 2
        self._inner = 0.5 * self.thickness
        self._outer = self._inner + self.lining

    # -- the lattice -----------------------------------------------------------------------

    def _level(self, k):
        """The heights of the levels ``k`` (unwrapped in a periodic box)."""
        k = np.asarray(k, dtype=np.int64)
        if self._periodic:
            q, r = np.divmod(k, len(self.levels))
            return self.levels[r] + q * self._lengths[1]
        return self.levels[np.clip(k, 0, len(self.levels) - 1)]

    def _locate2(self, q: np.ndarray) -> dict:
        """For points ``q`` of the section (``u``, ``v``): their cells ``(j, k)``, the
        distances ``d`` to the boundaries of their cells and the labels of the cells."""
        q = np.asarray(q, dtype=float).reshape(-1, 2)
        u, v = q[:, 0].copy(), q[:, 1].copy()
        n_lev = len(self.levels)
        if self._periodic:
            u = self.origin + np.mod(u - self.origin, self._lengths[0])
            v = self.levels[0] + np.mod(v - self.levels[0], self._lengths[1])
            k = np.searchsorted(self.levels, v, side="right") - 1
        else:
            k = np.clip(np.searchsorted(self.levels, v, side="right") - 1, 1, n_lev - 3)
        v0, v1 = self._level(k), self._level(k + 1)
        tau = (v - v0) / (v1 - v0)
        # the cells of parity k fill the strip above their side vertices, half-width
        # h/2 + s (1 - tau); those of parity k + 1 below theirs
        x = (u - self.origin) / self._step
        j = k + 2 * np.round((x - k) / 2.0).astype(np.int64)
        delta = u - (self.origin + j * self._step)
        out = np.abs(delta) >= self._half + self.run * (1.0 - tau)
        j = np.where(out, j + np.where(delta >= 0.0, 1, -1), j)
        k = np.where(out, k + 1, k)
        if not self._periodic:  # (points far beyond the box: the nearest cells)
            jc = np.clip(j, 0, self.columns - 1)
            kc = np.clip(k, 1, n_lev - 2)
            fix = (jc + kc) % 2 == 1
            jc = np.where(fix, np.where(jc > 0, jc - 1, jc + 1), jc)
            j, k = jc, kc
        centre = self.origin + j * self._step
        dist = _cell_distance(np.abs(u - centre), v, self._half, self.run, self._level(k - 1),
                              self._level(k), self._level(k + 1))  # fmt: skip
        if self._periodic:
            label = np.mod(k, n_lev) * (self.columns // 2) + np.mod(j, self.columns) // 2
        else:
            label = ((k - 1) * self.columns + j) // 2
        return {"j": j, "k": k, "d": dist, "label": label}

    # -- point queries ---------------------------------------------------------------------

    def _phase_of(self, d: np.ndarray) -> np.ndarray:
        phase = np.full(len(d), VOID, dtype=np.uint8)
        if self.fill:
            phase[:] = LINING
        elif self.lining > 0.0:
            phase[d < self._outer] = LINING
        phase[d < self._inner] = WALL
        return phase

    def _functions(self, d: np.ndarray) -> dict[int, np.ndarray]:
        out = {WALL: d - self._inner}
        if self.fill:
            out[LINING] = self._inner - d
            return out
        if self.lining > 0.0:
            out[LINING] = np.maximum(self._inner - d, d - self._outer)
        out[VOID] = self._outer - d
        return out

    def _section_points(self, points) -> dict:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        return self._locate2(p[:, [self._u, self._v]])

    def phases_at(self, points) -> np.ndarray:
        """The phases of points (uint8)."""
        return self._phase_of(self._section_points(points)["d"])

    def labels_at(self, points) -> np.ndarray:
        """The labels of points (their cells)."""
        return self._section_points(points)["label"]

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == WALL

    def implicit_phases(self) -> list[int]:
        out = [] if self.fill else [VOID]
        out.append(WALL)
        if self.fill or self.lining > 0.0:
            out.append(LINING)
        return out

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases at points, from the exact distance to the
        boundary of the cell of each point (see the module), clipped to ``[-reach,
        reach]``."""
        values = self._functions(self._section_points(points)["d"])
        return {k: np.clip(f, -reach, reach) for k, f in values.items()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of phase 1 (the walls)."""
        return self.phase_level_sets_at(points, reach)[WALL]

    # -- grids -----------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, what: str, phase: int | None = None) -> np.ndarray:
        """``phase``, ``label`` or the ``function`` of a phase at the centres of the voxels
        of a grid: the section, extruded along the axis."""
        cu, cv = grid.centers(self._u), grid.centers(self._v)
        uu, vv = np.meshgrid(cu, cv, indexing="ij")
        points = np.column_stack([uu.ravel(), vv.ravel()])
        dtype = {"phase": np.uint8, "label": np.int32, "function": np.float32}[what]
        flat = np.empty(len(points), dtype=dtype)
        for start in range(0, len(points), _CHUNK):
            stop = min(len(points), start + _CHUNK)
            loc = self._locate2(points[start:stop])
            if what == "phase":
                flat[start:stop] = self._phase_of(loc["d"])
            elif what == "label":
                flat[start:stop] = loc["label"]
            else:
                flat[start:stop] = self._functions(loc["d"])[phase]
        na = int(grid.shape[self.axis])
        out = np.broadcast_to(flat.reshape(len(cu), len(cv))[:, :, None], (len(cu), len(cv), na))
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
        ph = (self._on_grid(fine, "phase") == WALL).astype(np.float32)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels (int32): the cells."""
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
        """The function of phase 1 (the walls) on a grid."""
        return self.phase_level_set(WALL, shape, voxel_size=voxel_size, grid=grid)

    # -- exact measures --------------------------------------------------------------------

    def _row(self, k: int) -> tuple[float, float, float]:
        """The heights of the bottom walls, side vertices and top walls of the cells of the
        row ``k``."""
        b, m, t = self._level(np.array([k - 1, k, k + 1]))
        return float(b), float(m), float(t)

    def _parts(self, centre, row, box=None) -> np.ndarray:
        """The areas of a cell (in ``box``): the cell, and its points farther than ``t / 2``
        and ``t / 2 + lining`` from its boundary."""
        vb, vm, vt = row
        args = (centre, self._half, self.run, vb, vm, vt)
        out = [_offset_area(*args, 0.0, box), _offset_area(*args, self._inner, box)]
        out.append(_offset_area(*args, self._outer, box) if self.lining > 0.0 else out[1])
        return np.array(out)

    def _box_rows(self) -> np.ndarray:
        """The rows (of the side vertices of their cells) whose cells meet the box."""
        if self._periodic:
            return self._rows
        vlo, vhi = self._lower[1], self._lower[1] + self._lengths[1]
        rows = [self._row(int(k)) for k in self._rows]
        return np.array([k for k, r in zip(self._rows, rows, strict=True)
                         if r[2] > vlo and r[0] < vhi], dtype=np.int64)  # fmt: skip

    def _areas(self) -> tuple[np.ndarray, int]:
        """The areas in the box of the cells, of their lumens and of their voids, and the
        number of cells that meet the box."""
        total = np.zeros(3)
        if self._periodic:
            for k in self._rows:
                total += (self.columns // 2) * self._parts(0.0, self._row(int(k)))
            return total, self.n_labels
        ulo, vlo = self._lower
        uhi, vhi = self._lower + self._lengths
        box = (ulo, uhi, vlo, vhi)
        reach = self._half + abs(self.run)
        count = 0
        for k in self._box_rows():
            row = self._row(int(k))
            inside_v = row[0] >= vlo and row[2] <= vhi
            whole = None
            for j in range(int(k) % 2, self.columns, 2):
                c = self.origin + j * self._step
                if c + reach <= ulo or c - reach >= uhi:
                    continue
                if inside_v and c - reach >= ulo and c + reach <= uhi:
                    if whole is None:
                        whole = self._parts(0.0, row)
                    parts = whole
                else:
                    parts = self._parts(c, row, box)
                total += parts
                count += int(parts[0] > 0.0)
        return total, count

    def phase_fractions(self) -> dict[int, float]:
        """Volume fractions of the phases, exact (the inner parallel sets of convex cells
        are hexagons; those of re-entrant cells are integrated along ``v``, to about 1e-12)."""
        return self._fractions(self._areas())

    def _fractions(self, areas) -> dict[int, float]:
        """The fractions of the phases from the areas of :meth:`_areas`."""
        cells, lumens, voids = areas[0] / float(np.prod(self._lengths))
        out = {WALL: cells - lumens}
        if self.fill:
            out[LINING] = lumens
        else:
            if self.lining > 0.0:
                out[LINING] = lumens - voids
            out[VOID] = voids
        return {k: float(out[k]) for k in self.implicit_phases()}

    def row_geometry(self) -> dict[str, np.ndarray]:
        """The walls of the realization, row by row (the rows of the side vertices of the
        cells that meet the box, from the lower face): ``flat`` (h), ``run`` (``l
        sin(theta)``), the heights of their upper and lower halves, the lengths and angles
        (degrees, from ``v``) of their upper and lower inclined walls, their widths and
        heights."""
        rows = [self._row(int(k)) for k in self._box_rows()]
        upper = np.array([t - m for _, m, t in rows])
        lower = np.array([m - b for b, m, _ in rows])
        return {
            "flat": np.full(len(rows), self.flat),
            "run": np.full(len(rows), self.run),
            "upper_height": upper,
            "lower_height": lower,
            "upper_length": np.hypot(self.run, upper),
            "lower_length": np.hypot(self.run, lower),
            "upper_angle": np.degrees(np.arctan2(self.run, upper)),
            "lower_angle": np.degrees(np.arctan2(self.run, lower)),
            "width": np.full(len(rows), self.flat + 2.0 * max(self.run, 0.0)),
            "height": upper + lower,
        }

    def statistics(self) -> dict:
        """The number of cells that meet the box, the walls of the realization
        (``flat_length`` h, the mean ``wall_length`` l and ``angle`` theta of the inclined
        walls), the mean ``cell_width`` and ``cell_height`` of the cells (along ``u`` and
        ``v``), their ``aspect`` (height over width), the fraction of the walls and the
        anisotropy of Gibson and Ashby of the mean cell (:func:`stiffness_anisotropy`)."""
        g = self.row_geometry()
        half_height = 0.5 * float(np.mean(g["height"]))
        wall = math.hypot(self.run, half_height)
        angle = math.degrees(math.atan2(self.run, half_height))
        width = float(np.mean(g["width"]))
        height = float(np.mean(g["height"]))
        areas = self._areas()
        fractions = self._fractions(areas)
        out = {
            "n_cells": areas[1],
            "flat_length": self.flat,
            "wall_length": wall,
            "angle": angle,
            "cell_width": width,
            "cell_height": height,
            "aspect": height / width,
            "relative_density": fractions[WALL],
            "anisotropy": stiffness_anisotropy(self.flat / wall, angle),
        }
        if len(g["height"]) > 1:
            out["height_range"] = (float(g["height"].min()), float(g["height"].max()))
        return out

    def gibson_ashby(self, young: float = 1.0) -> dict[str, float]:
        """The moduli of :func:`gibson_ashby` of the mean cell of the realization, its walls
        ``thickness`` thick, of Young's modulus ``young``."""
        s = self.statistics()
        moduli = gibson_ashby(s["flat_length"] / s["wall_length"], s["angle"],
                              self.thickness / s["wall_length"])  # fmt: skip
        return {k: (v * young if k.startswith(("E", "G")) else v) for k, v in moduli.items()}

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        return {"n_cells": self.n_labels, "rows": len(self._rows), "columns": self.columns}

    def _geometry(self) -> dict:
        return {
            "axis": self.axis,
            "origin": self.origin,
            "flat": self.flat,
            "run": self.run,
            "columns": self.columns,
            "levels": self.levels.tolist(),
            "thickness": self.thickness,
            "lining": self.lining,
            "fill": self.fill,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["axis"], g["origin"], g["flat"], g["run"], g["columns"],
                   g["levels"], g["thickness"], g.get("lining", 0.0), g.get("fill", False),
                   **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------------
# Model


@register
@dataclass(frozen=True)
class SwellingHoneycomb(Model):
    """Swelling honeycomb: hexagonal cells whose walls are lined or filled by a swelling
    layer, the hygroscopic keels of ice plant seed capsules (Harrington et al. 2011) and the
    pressurized or swelling honeycombs they inspired (Guiducci et al. 2014, 2015)."""

    name = "swelling_honeycomb"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {VOID: "lumens", WALL: "cell walls",
                                        LINING: "swelling layer"}  # fmt: skip
    count_label = "cells"
    has_level_set: ClassVar[bool] = False

    wall_length: float = param(
        doc="Length l of the inclined walls, between the vertices of their mid-lines",
        unit="length",
    )
    length_ratio: float = param(
        1.0,
        doc="Length h of the walls along the first axis of the section over that of the "
        "inclined walls, h / l (0: the diamond honeycomb)",
    )
    angle: float = param(
        30.0,
        doc="Angle theta of the inclined walls from the second axis of the section (degrees, "
        "in (-90, 90); negative: re-entrant cells; 30 with h = l: regular hexagons)",
        unit="deg",
    )
    wall_thickness: float = param(0.1, doc="Thickness t of the walls (phase 1)", unit="length")
    lining: float = param(
        0.0,
        doc="Thickness of the swelling layer lining the lumens (phase 2), from the walls; "
        "the rest of the lumens is void (phase 0)",
        unit="length",
    )
    fill: bool = param(
        False, doc="The swelling layer fills the lumens (no void; lining is ignored)", kind="bool"
    )
    gradient: float = param(
        0.0,
        doc="Gradient of the height of the cells across the section along its second axis: "
        "(1 + gradient (2t - 1)), t from 0 to 1 (in (-1, 1); 1/9: 20 % lower cells at the "
        "lower face, as at the backing of the wet keel)",
    )
    axis: int = param(2, doc="Axis of the cells (0: x, 1: y, 2: z)", kind="int")

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not self.wall_length > 0.0:
            raise ValueError(f"wall_length: positive, got {self.wall_length!r}")
        if not self.length_ratio >= 0.0:
            raise ValueError(f"length_ratio: nonnegative, got {self.length_ratio!r}")
        if not -90.0 < self.angle < 90.0:
            raise ValueError(f"angle: in (-90, 90) degrees, got {self.angle!r}")
        h, s, c = self._walls()
        if not (h + s > 0.0 and h + 2.0 * s > 0.0):
            raise ValueError(
                "length_ratio, angle: the cells close (h + l sin(theta) and h + 2 l sin(theta) "
                "must be positive)"
            )
        if not -1.0 < self.gradient < 1.0:
            raise ValueError(f"gradient: in (-1, 1), got {self.gradient!r}")
        if not self.wall_thickness > 0.0:
            raise ValueError(f"wall_thickness: positive, got {self.wall_thickness!r}")
        if self.lining < 0.0:
            raise ValueError(f"lining: nonnegative, got {self.lining!r}")
        low = c * (1.0 - abs(self.gradient))  # the lowest cells of a gradient
        if not 0.5 * self.wall_thickness < _inradius(0.5 * h, s, -low, 0.0, low):
            raise ValueError("wall_thickness: walls thinner than the cells (a lumen remains)")

    def _walls(self) -> tuple[float, float, float]:
        """``h``, ``l sin(theta)`` and ``l cos(theta)`` of the cells asked for."""
        th = math.radians(self.angle)
        return (self.length_ratio * self.wall_length, self.wall_length * math.sin(th),
                self.wall_length * math.cos(th))  # fmt: skip

    def active_phases(self) -> dict[int, str]:
        out = {} if self.fill else {VOID: self.phases[VOID]}
        out[WALL] = self.phases[WALL]
        if self.fill or self.lining > 0.0:
            out[LINING] = self.phases[LINING]
        return out

    @property
    def cell_area(self) -> float:
        """The area of a cell, ``2 (h + l sin(theta)) l cos(theta)``."""
        h, s, c = self._walls()
        return 2.0 * (h + s) * c

    @property
    def period(self) -> tuple[float, float]:
        """The period of the honeycomb along the first and second axes of the section, ``2 (h
        + l sin(theta))`` and ``2 l cos(theta)`` (two cells): the periodic boxes of whole
        periods keep the cells asked for."""
        h, s, c = self._walls()
        return 2.0 * (h + s), 2.0 * c

    def generate(self, domain: Domain, seed: SeedLike = None) -> SwellingStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        u, v = plane_axes(self.axis)
        lower = np.asarray(domain.lower, dtype=float)[[u, v]]
        lengths = np.asarray(domain.lengths, dtype=float)[[u, v]]
        h, s, c = self._walls()
        step = h + s  # between the columns
        g = float(self.gradient)
        if domain.periodic:
            if lengths[0] < step or lengths[1] < c:
                raise ValueError(
                    "swelling honeycomb: a periodic box of at least half a period, "
                    f"{2.0 * step:g} by {2.0 * c:g} (the lattice stretches to fit whole periods)"
                )
            columns = 2 * max(1, round(lengths[0] / (2.0 * step)))
            stretch = lengths[0] / (columns * step)
            h, s, step = h * stretch, s * stretch, lengths[0] / columns
            rows = 2 * max(1, round(lengths[1] / (2.0 * c)))
            origin = lower[0] + rng.random() * 2.0 * step
            levels = _periodic_levels(lower[1], lengths[1], rows, rng.random(), g)
        else:
            margin = 2.0 * (step + abs(s) + h)
            origin = lower[0] - margin - rng.random() * 2.0 * step
            columns = 2 * math.ceil((lengths[0] + 2.0 * margin + 2.0 * step) / (2.0 * step)) + 2
            levels = _open_levels(lower[1], lengths[1], c, rng.random(), g,
                                  3.0 * c * (1.0 + abs(g)))  # fmt: skip
        return SwellingStructure(
            domain,
            self.axis,
            origin,
            h,
            s,
            columns,
            levels,
            self.wall_thickness,
            self.lining,
            self.fill,
            model=self,
            seed=seed_info,
        )

    def expected_count(self, domain: Domain) -> float:
        """Mean number of cells in the section of the domain."""
        u, v = plane_axes(self.axis)
        return float(domain.lengths[u] * domain.lengths[v]) / self.cell_area

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The exact fractions of the phases in the regular honeycomb (the cells asked for,
        without the stretch of a periodic box or a gradient), its cells per unit area, their
        width, height and aspect, the moduli of Gibson and Ashby over that of the walls
        (:func:`gibson_ashby`, ``E1`` along ``u``), their anisotropy (Eq. 1 of Harrington et
        al. 2011) and the cyclic hexagons of the walls (:func:`inflation_limit`): the largest
        strains and area strain of cells whose walls do not stretch."""
        h, s, c = self._walls()
        area = self.cell_area
        t, w = 0.5 * self.wall_thickness, 0.5 * self.wall_thickness + self.lining
        lumen = _offset_area(0.0, 0.5 * h, s, -c, 0.0, c, t)
        void = _offset_area(0.0, 0.5 * h, s, -c, 0.0, c, w) if self.lining > 0.0 else lumen
        r, k = self.length_ratio, self.wall_thickness / self.wall_length
        moduli = gibson_ashby(r, self.angle, k)
        limit = inflation_limit(r, self.angle)
        out = {
            "volume_fraction": 1.0 - lumen / area,
            "lining_fraction": 0.0 if self.fill else (lumen - void) / area,
            "lumen_fraction": 0.0 if self.fill else void / area,
            "cells_per_area": 1.0 / area,
            "cell_width": h + 2.0 * max(s, 0.0),
            "cell_height": 2.0 * c,
            "aspect": 2.0 * c / (h + 2.0 * max(s, 0.0)),
            "E1": moduli["E_u"],
            "E2": moduli["E_v"],
            "nu12": moduli["nu_uv"],
            "nu21": moduli["nu_vu"],
            "G12": moduli["G_uv"],
            "anisotropy": stiffness_anisotropy(r, self.angle),
            "limit_angle": limit["angle"],
            "limit_strain_1": limit["strain_u"],
            "limit_strain_2": limit["strain_v"],
            "area_strain_bound": limit["area_strain"],
        }
        if self.fill:
            out["lining_fraction"] = lumen / area
        return out
