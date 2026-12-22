"""Wood cells: prisms along the grain whose layered walls wind at the microfibril angle.

Wood is a cellular solid of long prismatic cells along the grain, the tracheids of
softwoods and the fibres of hardwoods, whose walls are fibre composites: cellulose
microfibrils in a matrix of hemicelluloses and lignin, wound around the cell at the
microfibril angle (MFA) ``mu`` with its axis (Fratzl and Weinkamer 2007; Dunlop and Fratzl
2010). Between two cells the wall is a double wall: the compound middle lamella (the
middle lamella and the two primary walls, shared; Bodig and Jayne 1982, after Malek and
Gibson 2017) and, on the side of each cell, its secondary layers S1, S2 and S3. The S2 is
by far the thickest, its MFA between 0 and about 45 degrees; the fibrils of the S1 run at
70 to 90 degrees to the cell axis (Fratzl and Weinkamer 2007, Figs. 4 and 5), those of the
S3 at about 70 degrees (Malek and Gibson 2017, Table 3, after Bergander and Salmén 2002).
The fibrils of every cell wind as right-handed helices (Fratzl and Weinkamer 2007, Fig.
3): in the frame of a wall, the layers of the two cells it separates have mirrored
angles, an angle-ply. The MFA sets the axial stiffness, which falls by about an order of
magnitude from 0 to 40 degrees (Fratzl and Weinkamer 2007, Fig. 28; Eder et al. 2013,
Fig. 2).

**Cells.** Prisms along ``axis`` (the grain, L) over convex polygons of the transverse
plane, whose first axis is radial (R) and second tangential (T):

* ``rectangular``: radial files ``a_T`` wide of rectangles ``a_R`` long radially, the
  tracheids of softwoods; each file is shifted along R by a fraction of its cells, at
  random (``file_shift`` None) or by a given fraction from the previous file (0: aligned
  cells, 0.5: bricks);
* ``hexagonal``: files of hexagons with flat tangential walls ``a_R`` apart, the
  neighbouring files shifted by half a cell (regular hexagons for ``a_T = sqrt(3) a_R /
  2``), the fibres of hardwoods (Malek and Gibson 2017).

Growth rings (``ring_width``) grade the cells along R as in ``honeycomb``: from earlywood to
latewood, whose cells are ``latewood_size`` times shorter radially and whose secondary
layers are ``latewood_wall`` times thicker (the middle lamella keeps its thickness). The
hexagons of the odd files take the middles of the cells of the even files as their flat
walls and the walls of these cells as their tips, so that graded hexagons still tile the
plane.

**Layers.** A point of a cell at the distance ``d`` from its boundary lies in its half of the
compound middle lamella for ``d < m / 2``, then in its S1, S2 and S3 layers, of thicknesses
``t1``, ``t2``, ``t3``, then in its lumen (void). For a convex cell, ``d`` is the smallest
distance to the lines of its sides, exactly; the side that gives it is the face of the point,
so that each layer is cut at the bisectors of the corners of the cell. Each layer of each face
of each cell is a label, whose frame turns the material of the layer: for the S layers, the
third axis of the material (the axis of a ``Material.hexagonal``) along the fibrils
``f = cos(mu) e_L + sin(mu) e_L x n``, the first along the outward normal ``n`` of the face, the
second ``f x n``; for the middle lamella, the third axis along ``n`` (a hexagonal material is
then isotropic in the plane of the wall: the planar random fibrils of the compound middle
lamella, Malek and Gibson 2017) and the first along the grain. ``e_L x n`` is the direction in
which the face turns around the cell: the same formula in every cell gives right-handed
helices for ``mu > 0`` and mirrored angles in the two halves of each double wall. The labels
and their Bunge angles (``labels(...)``, ``orientations``) are those that ``homogenize(image,
materials, grains=labels, orientations=...)`` takes.

**Rays** (``ray_fraction``) are bands of ray cells across the tangential axis, ``ray_width``
files wide, that run radially across the rings (Malek and Gibson 2017, who model them as
bands of rectangular cells between the fibres): their cells are prisms along R over the
rectangles of the plane (L, T), ``ray_cells`` across a band and ``ray_cell_height`` high
along the grain, stacked in rows (``regular``) or with every other column shifted by half a
cell (``staggered``), with the layers of the fibres times ``ray_wall``, wound around R. The
fibre cells are cut by the planes of the bands, which become faces of their cells.

**Vessels** (``vessel_fraction``) are elliptic channels along the grain of diameters
``vessel_size`` (radial, tangential), voids cut through the fibres outside the rays (Malek and
Gibson 2017, after Borrega et al. 2015), placed at random without overlapping.

**Closed forms.** The points of rectangles of ``a_R x a_T`` deeper than ``r`` take the
fraction ``A(r) = (a_R - 2r)(a_T - 2r) / (a_R a_T)`` of the plane, so that a layer between
the depths ``r_k`` and ``r_(k+1)`` takes ``A(r_k) - A(r_(k+1))``; hexagons and the cells cut
by rays are offset
exactly (their inner parallel polygons), and the fractions of a realization are exact
(:meth:`WoodCellStructure.phase_fractions`). Loaded along the grain, each wall is a laminate
stretched in its plane: with ``Q_k(mu_k)`` the plane-stress stiffness of layer ``k`` turned by
its angle in the frame (L, tangent) of its wall and ``phi_k`` its volume fraction, ``A =
sum_k phi_k Q_k`` and the axial modulus ``E_L = A_11 - A_12^2 / A_22`` (the walls contract
freely across, the shear couplings of the two halves of each double wall cancel and the
prismatic walls of a periodic honeycomb do not twist); a single fibre free to twist has
``1 / (A^-1)_11`` (:func:`laminate_axial_modulus`).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen._jit import njit
from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import plane_axes
from morphogen.orientations import matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

LUMEN, MIDDLE_LAMELLA, S1, S2, S3, VESSEL = 0, 1, 2, 3, 4, 5
ARRANGEMENTS = ("rectangular", "hexagonal")
STACKINGS = ("regular", "staggered")
#: Labels of a face of a cell: its half of the compound middle lamella, its S1, S2, S3
FACE_LABELS = 4
#: Faces of a ray cell: its sides of normals -L, +L, -T and +T
RAY_FACES = 4
#: Phase of a point by the number of layer depths it is past (its lumen past all four)
_LAYER_PHASE = np.array([MIDDLE_LAMELLA, S1, S2, S3, LUMEN], dtype=np.uint8)
#: Sides of the polygons of the same area that stand for the vessels in the exact fractions
_ELLIPSE_SIDES = 4096
#: Points per query of the cells (bounds the memory of large grids)
_CHUNK = 1 << 18


# ----------------------------------------------------------------------------------------
# Kernels


@njit(cache=True)
def _image(v, length):
    """The offset ``v`` brought to its nearest periodic image."""
    return v - length * math.floor(v / length + 0.5)


@njit(cache=True)
def _deepest(q, cand, centres, normals, offsets, n_edges, lengths, periodic, cell, depth, face):
    """For each point (rows of ``q``), the candidate polygon (``cand[p]``, -1: none) in which
    it lies deepest, its depth (the smallest distance to the lines of its sides: positive
    inside, the distance to the boundary of a convex polygon) and the side that gives it."""
    for p in range(q.shape[0]):
        best = -np.inf
        bc = -1
        bf = -1
        for j in range(cand.shape[1]):
            c = cand[p, j]
            if c < 0:
                continue
            vx = q[p, 0] - centres[c, 0]
            vy = q[p, 1] - centres[c, 1]
            if periodic:
                vx = _image(vx, lengths[0])
                vy = _image(vy, lengths[1])
            d = np.inf
            f = -1
            for e in range(n_edges[c]):
                s = offsets[c, e] - normals[c, e, 0] * vx - normals[c, e, 1] * vy
                if s < d:
                    d = s
                    f = e
            if d > best:
                best = d
                bc = c
                bf = f
        cell[p] = bc
        depth[p] = best
        face[p] = bf


@njit(cache=True)
def _clipped_area(vx, vy, hx, hy, hc):
    """Area of the convex polygon of vertices ``(vx, vy)`` (counterclockwise) cut by the
    half-planes ``hx x + hy y <= hc`` (Sutherland and Hodgman 1974)."""
    n = vx.shape[0]
    cap = n + hx.shape[0] + 1
    ax = np.empty(cap)
    ay = np.empty(cap)
    bx = np.empty(cap)
    by = np.empty(cap)
    for i in range(n):
        ax[i] = vx[i]
        ay[i] = vy[i]
    k = n
    for h in range(hx.shape[0]):
        out = 0
        for i in range(k):
            j = i + 1 if i + 1 < k else 0
            si = hx[h] * ax[i] + hy[h] * ay[i] - hc[h]
            sj = hx[h] * ax[j] + hy[h] * ay[j] - hc[h]
            if si <= 0.0:
                bx[out] = ax[i]
                by[out] = ay[i]
                out += 1
            if (si < 0.0 and sj > 0.0) or (si > 0.0 and sj < 0.0):
                t = si / (si - sj)
                bx[out] = ax[i] + t * (ax[j] - ax[i])
                by[out] = ay[i] + t * (ay[j] - ay[i])
                out += 1
        for i in range(out):
            ax[i] = bx[i]
            ay[i] = by[i]
        k = out
        if k < 3:
            return 0.0
    area = 0.0
    for i in range(k):
        j = i + 1 if i + 1 < k else 0
        area += ax[i] * ay[j] - ax[j] * ay[i]
    return 0.5 * area


@njit(cache=True)
def _ellipse_distance(x, y, a, b):
    """Distance of the point ``(x, y)`` (from the centre, along the axes) to the ellipse of
    semi-axes ``a`` and ``b``, inside or outside: the robust bisection of Eberly (2013)."""
    if a >= b:
        e0, e1, y0, y1 = a, b, abs(x), abs(y)
    else:
        e0, e1, y0, y1 = b, a, abs(y), abs(x)
    if y1 > 0.0:
        if y0 > 0.0:
            z0 = y0 / e0
            z1 = y1 / e1
            g = z0 * z0 + z1 * z1 - 1.0
            if g == 0.0:
                return 0.0
            r0 = (e0 / e1) ** 2
            n0 = r0 * z0
            s0 = z1 - 1.0
            s1 = 0.0 if g < 0.0 else math.hypot(n0, z1) - 1.0
            s = 0.0
            for _ in range(256):
                s = 0.5 * (s0 + s1)
                if s == s0 or s == s1:
                    break
                ratio0 = n0 / (s + r0)
                ratio1 = z1 / (s + 1.0)
                gs = ratio0 * ratio0 + ratio1 * ratio1 - 1.0
                if gs > 0.0:
                    s0 = s
                elif gs < 0.0:
                    s1 = s
                else:
                    break
            x0 = r0 * y0 / (s + r0)
            x1 = y1 / (s + 1.0)
            return math.hypot(x0 - y0, x1 - y1)
        return abs(y1 - e1)
    numer = e0 * y0
    denom = e0 * e0 - e1 * e1
    if numer < denom:
        xde = numer / denom
        x0 = e0 * xde
        x1 = e1 * math.sqrt(max(0.0, 1.0 - xde * xde))
        return math.hypot(x0 - y0, x1)
    return abs(y0 - e0)


@njit(cache=True)
def _vessels_at(q, centres, a, b, lengths, periodic, distances, inside, signed):
    """The vessel each point lies in (-1: none) and, with ``distances``, the signed distance
    to the nearest vessel (negative inside)."""
    for p in range(q.shape[0]):
        best = np.inf
        own = -1
        for v in range(centres.shape[0]):
            dx = q[p, 0] - centres[v, 0]
            dy = q[p, 1] - centres[v, 1]
            if periodic:
                dx = _image(dx, lengths[0])
                dy = _image(dy, lengths[1])
            r = (dx / a) ** 2 + (dy / b) ** 2
            if r < 1.0 and own < 0:
                own = v
            if distances:
                d = _ellipse_distance(dx, dy, a, b)
                d = -d if r < 1.0 else d
                if d < best:
                    best = d
        inside[p] = own
        if distances:
            signed[p] = best


# ----------------------------------------------------------------------------------------
# Polygons


def latewood_share(x, latewood_fraction: float) -> np.ndarray:
    """Share of latewood at the positions ``x`` (in rings, from the start of a ring): 0 in
    earlywood, 1 in latewood, linear through a transition of half its width (the profile
    of the growth rings of ``honeycomb``)."""
    f = float(latewood_fraction)
    x = np.mod(np.asarray(x, dtype=float), 1.0)
    return np.clip((x - (1.0 - 1.5 * f)) / (0.5 * f), 0.0, 1.0)


def _polygon_area(v: np.ndarray) -> float:
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _clip(v: np.ndarray, normal, c: float) -> np.ndarray:
    """The part of the convex polygon ``v`` where ``normal . x <= c``."""
    s = v @ np.asarray(normal, dtype=float) - c
    out = []
    n = len(v)
    for i in range(n):
        j = (i + 1) % n
        if s[i] <= 0.0:
            out.append(v[i])
        if (s[i] < 0.0 < s[j]) or (s[j] < 0.0 < s[i]):
            out.append(v[i] + s[i] / (s[i] - s[j]) * (v[j] - v[i]))
    return np.array(out, dtype=float).reshape(-1, 2)


def _clean(v: np.ndarray, tol: float) -> np.ndarray:
    """The polygon without its repeated vertices (closer than ``tol``)."""
    keep: list[np.ndarray] = []
    for p in v:
        if not keep or math.hypot(*(p - keep[-1])) > tol:
            keep.append(p)
    while len(keep) > 1 and math.hypot(*(keep[0] - keep[-1])) <= tol:
        keep.pop()
    return np.array(keep, dtype=float).reshape(-1, 2)


def _sides(v: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals of the sides of a counterclockwise polygon and their distances
    from ``centre``."""
    d = np.roll(v, -1, axis=0) - v
    length = np.hypot(d[:, 0], d[:, 1])
    normals = np.column_stack([d[:, 1], -d[:, 0]]) / length[:, None]
    return normals, np.einsum("ij,ij->i", normals, v - centre)


def _centroid(v: np.ndarray) -> np.ndarray:
    x, y = v[:, 0], v[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = 0.5 * cross.sum()
    return np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (6.0 * area)


def _offset_areas(v: np.ndarray, depths, box=None, inner=None) -> np.ndarray:
    """Areas of the inner parallel polygons of the convex polygon ``v`` at the ``depths``
    (the points of ``v`` farther than each depth from its boundary), cut by the half-planes
    ``box`` ((normals, offsets) in the same coordinates) and intersected with the convex
    polygon ``inner`` (its vertices) if given."""
    centre = v.mean(axis=0)
    normals, offsets = _sides(v, centre)
    shape = (v if inner is None else np.asarray(inner, dtype=float)) - centre
    vx, vy = np.ascontiguousarray(shape[:, 0]), np.ascontiguousarray(shape[:, 1])
    if box is not None:
        bn, bo = box
        normals = np.vstack([normals, bn])
        extra = np.asarray(bo, dtype=float) - np.asarray(bn, dtype=float) @ centre
    hx, hy = np.ascontiguousarray(normals[:, 0]), np.ascontiguousarray(normals[:, 1])
    out = np.empty(len(depths))
    for i, r in enumerate(depths):
        hc = offsets - r
        if box is not None:
            hc = np.concatenate([hc, extra])
        out[i] = _clipped_area(vx, vy, hx, hy, np.ascontiguousarray(hc))
    return out


def _hexagon(a_r: float, a_t: float) -> np.ndarray:
    """The hexagon of a cell of a hexagonal arrangement, about its centre."""
    return np.array(
        [[-0.5 * a_r, -a_t / 3.0], [0.0, -2.0 * a_t / 3.0], [0.5 * a_r, -a_t / 3.0],
         [0.5 * a_r, a_t / 3.0], [0.0, 2.0 * a_t / 3.0], [-0.5 * a_r, a_t / 3.0]]
    )  # fmt: skip


def _inradius(polygon: np.ndarray) -> float:
    """Radius of the largest disc in a convex polygon about its centroid: a bound of the
    depth of its lumen."""
    return float(_sides(polygon, _centroid(polygon))[1].min())


def _ellipse_polygon(a: float, b: float) -> np.ndarray:
    """A polygon of :data:`_ELLIPSE_SIDES` sides of the area of the ellipse of semi-axes
    ``a`` and ``b`` (counterclockwise, about its centre)."""
    n = _ELLIPSE_SIDES
    theta = 2.0 * np.pi * np.arange(n) / n
    scale = math.sqrt(math.pi / (0.5 * n * math.sin(2.0 * math.pi / n)))
    return scale * np.column_stack([a * np.cos(theta), b * np.sin(theta)])


# ----------------------------------------------------------------------------------------
# Laminate theory of the walls


def wall_layer(
    young_axial: float,
    young_transverse: float,
    shear: float,
    poisson_axial: float,
    poisson_transverse: float,
):
    """A layer of the cell wall, microfibrils in their matrix: a transversely isotropic
    material (``Material.hexagonal``) whose third axis runs along the fibrils, from its
    engineering constants: the Young's moduli along the fibrils and across them, the shear
    modulus of the planes that contain them, the Poisson's ratio of a stretch along them
    (the contraction across) and that of the plane across them."""
    from morphogen.homogenization.materials import Material

    s = np.zeros((6, 6))
    s[0, 0] = s[1, 1] = 1.0 / young_transverse
    s[2, 2] = 1.0 / young_axial
    s[0, 1] = s[1, 0] = -poisson_transverse / young_transverse
    s[0, 2] = s[2, 0] = s[1, 2] = s[2, 1] = -poisson_axial / young_axial
    s[3, 3] = s[4, 4] = 1.0 / shear
    s[5, 5] = 2.0 * (1.0 + poisson_transverse) / young_transverse
    c = np.linalg.inv(s)
    return Material.hexagonal(c[0, 0], c[0, 1], c[0, 2], c[2, 2], c[3, 3])


def cell_wall_materials() -> dict:
    """The materials of the phases of the cell wall of Malek and Gibson (2017, Table 5,
    moisture content 6 %; GPa): the S1, S2 and S3 layers made transversely isotropic (their
    two transverse Young's moduli, and their two longitudinal shear moduli, averaged), the
    compound middle lamella isotropic, the lumens and the vessels void."""
    from morphogen.homogenization.materials import VOID, Material

    return {
        LUMEN: VOID,
        MIDDLE_LAMELLA: Material(young=7.08, poisson=0.34),
        S1: wall_layer(43.74, 7.545, 2.905, 0.205, 0.34),
        S2: wall_layer(59.52, 8.585, 3.315, 0.205, 0.34),
        S3: wall_layer(54.49, 7.965, 3.19, 0.205, 0.34),
        VESSEL: VOID,
    }


def _wall_frame(angle: float, phase: int) -> np.ndarray:
    """Axes of the material (rows) of a layer of a wall of outward normal x, the grain
    along z (its tangent y = z x x)."""
    if phase == MIDDLE_LAMELLA:
        return np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def reduced_stiffness(material, angle: float = 0.0, phase: int = S2) -> np.ndarray:
    """Plane-stress stiffness (3 x 3) of a layer of the wall in the frame of the wall: the
    strains along the grain, along the tangent of the wall and their engineering shear (the
    stresses on the planes of the wall vanish). ``angle``: the angle of the fibrils of the
    layer with the grain (degrees), towards the tangent; ``phase``: that of the layer (the
    frame of the middle lamella has its third axis along the normal of the wall)."""
    euler = matrix_to_euler(_wall_frame(angle, phase)[None])[0]
    c = np.asarray(material.matrix("elastic", euler), dtype=float)
    keep = [2, 1, 3]  # zz (grain), yy (tangent), yz (shear)
    return np.linalg.inv(np.linalg.inv(c)[np.ix_(keep, keep)])


def laminate_axial_modulus(fractions, materials, angles, twist: str = "restrained") -> float:
    """Axial Young's modulus of prismatic cells of layered walls loaded along the grain:
    ``A = sum_k phi_k Q_k`` over the layers (``fractions``: phase -> volume fraction;
    ``materials``: phase -> material; ``angles``: phase -> angle of its fibrils, degrees),
    and ``E_L = A_11 - A_12^2 / A_22`` (``twist="restrained"``: walls in a tissue, which
    contract freely across but cannot twist; the shear couplings of the mirrored halves of
    each double wall cancel), or ``1 / (A^-1)_11`` (``"free"``: an isolated fibre, free to
    twist, all its layers winding the same way around it)."""
    if twist not in ("restrained", "free"):
        raise ValueError("twist: restrained (cells in a tissue) or free (isolated fibres)")
    a = np.zeros((3, 3))
    for phase, phi in fractions.items():
        phase = int(phase)
        if phase in (LUMEN, VESSEL) or phi == 0.0:
            continue
        mat = materials[phase]
        if getattr(mat, "void", False):
            continue
        a += float(phi) * reduced_stiffness(mat, float(angles.get(phase, 0.0)), phase)
    if twist == "restrained":
        return float(a[0, 0] - a[0, 1] ** 2 / a[1, 1])
    return float(1.0 / np.linalg.inv(a)[0, 0])


# ----------------------------------------------------------------------------------------
# Microstructure


def _layer_functions(depth: np.ndarray, cuts: np.ndarray) -> dict[int, np.ndarray]:
    """The functions of the phases of points of cells at ``depth`` from their boundary,
    the cumulative depths of their layers ``cuts`` (n, 4): negative in each phase, their
    distance along the normal of the face to its boundary."""
    c0, c1, c2, c3 = cuts.T
    return {
        LUMEN: c3 - depth,
        MIDDLE_LAMELLA: depth - c0,
        S1: np.maximum(c0 - depth, depth - c1),
        S2: np.maximum(c1 - depth, depth - c2),
        S3: np.maximum(c2 - depth, depth - c3),
    }


@register_kind
class WoodCellStructure(Microstructure):
    """Wood cells along ``axis``: fibre cells over convex ``polygons`` of the plane (radial,
    tangential), the depths of their layers ``walls`` (n x 4: half of the compound middle
    lamella, S1, S2, S3), the ``angles`` of the fibrils of S1, S2 and S3 (degrees); ray
    ``bands`` (mappings: ``t0``, ``width``, ``cells`` across, ``height`` of the cells along
    the grain, ``z0`` and ``first`` of their rows, ``rows``, ``stacking``, ``walls``) and
    ``vessels`` (``centres`` in the plane, semi-``axes``).

    Labels: each fibre cell has its lumen and four labels per face (its middle lamella, S1,
    S2, S3); then the ray cells (one lumen and 16 labels each), then the vessels.
    ``orientations`` holds their Bunge angles (degrees), ``cell_phases`` their phases,
    ``fibre_directions`` the third axis of their frames and ``face_normals`` the outward
    normals of their faces (zero for lumens and vessels)."""

    kind = "wood_cells"
    pointwise = True
    has_labels = True

    def __init__(self, domain, axis, polygons, walls, angles, bands=(), vessels=None, **kwargs):
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.polygons = [np.asarray(p, dtype=float).reshape(-1, 2) for p in polygons]
        self.walls = np.asarray(walls, dtype=float).reshape(-1, 4)
        if len(self.walls) != len(self.polygons):
            raise ValueError("wood cells: one row of walls per polygon")
        self.angles = np.asarray(angles, dtype=float).reshape(3)
        self.bands = [
            {
                "t0": float(b["t0"]),
                "width": float(b["width"]),
                "cells": int(b["cells"]),
                "height": float(b["height"]),
                "z0": float(b["z0"]),
                "first": int(b["first"]),
                "rows": int(b["rows"]),
                "stacking": str(b["stacking"]),
                "walls": [float(w) for w in b["walls"]],
            }
            for b in bands
        ]
        vessels = vessels or {}
        self.vessel_centres = np.asarray(vessels.get("centres", []), dtype=float).reshape(-1, 2)
        self.vessel_axes = np.asarray(vessels.get("axes", (1.0, 1.0)), dtype=float).reshape(2)
        self._setup()

    # -- tables ----------------------------------------------------------------------------

    def _setup(self) -> None:
        d = self.domain
        b, c = plane_axes(self.axis)
        self._lower2 = d.lower[[b, c]]
        self._lengths2 = d.lengths[[b, c]]
        n = len(self.polygons)
        vmax = max((len(p) for p in self.polygons), default=3)
        self._centres = np.zeros((n, 2))
        self._normals = np.zeros((n, vmax, 2))
        self._offsets = np.zeros((n, vmax))
        self._n_edges = np.zeros(n, dtype=np.int64)
        for i, v in enumerate(self.polygons):
            centre = _centroid(v)
            normals, offsets = _sides(v, centre)
            self._centres[i] = centre
            self._normals[i, : len(v)] = normals
            self._offsets[i, : len(v)] = offsets
            self._n_edges[i] = len(v)
        self._cuts = np.cumsum(self.walls, axis=1)
        local = self._centres - self._lower2
        if d.periodic:
            local = np.mod(local, self._lengths2)
            local[local >= self._lengths2] = 0.0
        self._local = np.ascontiguousarray(local)
        self._tree = cKDTree(local, boxsize=self._lengths2 if d.periodic else None) if n else None
        self._scale = max((float(np.ptp(p, axis=0).max()) for p in self.polygons), default=1.0)
        # labels: the fibre cells, the ray cells, the vessels
        self._fibre_start = np.concatenate([[0], np.cumsum(1 + FACE_LABELS * self._n_edges)])
        per_ray = 1 + FACE_LABELS * RAY_FACES
        starts = [int(self._fibre_start[-1])]
        for band in self.bands:
            starts.append(starts[-1] + band["cells"] * band["rows"] * per_ray)
        self._ray_start = np.array(starts, dtype=np.int64)
        self._vessel_start = int(starts[-1])
        self.n_labels = self._vessel_start + len(self.vessel_centres)
        self._band_cuts = [np.cumsum(band["walls"]) for band in self.bands]
        self._frames()
        self._cache = None

    def _frames(self) -> None:
        """The frames of the labels (rows: the axes of the material in those of the sample),
        their Bunge angles, phases, cells and faces."""
        e = np.eye(3)
        b, c = plane_axes(self.axis)
        e_l, e_r, e_t = e[self.axis], e[b], e[c]
        mu = np.radians(self.angles)
        frames = np.zeros((self.n_labels, 3, 3))
        normals = np.zeros((self.n_labels, 3))
        phases = np.zeros(self.n_labels, dtype=np.uint8)
        cells = np.full(self.n_labels, -1, dtype=np.int64)
        faces = np.full(self.n_labels, -1, dtype=np.int64)

        def lumen(axis_vector, first):
            return np.stack([first, np.cross(axis_vector, first), axis_vector])

        def layers(axis_vector, n3):
            """Frames (m, 4, 3, 3) of the middle lamella, S1, S2, S3 of faces of normals n3."""
            m = len(n3)
            out = np.empty((m, FACE_LABELS, 3, 3))
            a = np.broadcast_to(axis_vector, n3.shape)
            out[:, 0] = np.stack([a, np.cross(n3, a), n3], axis=1)
            tangent = np.cross(a, n3)
            for k in range(3):
                f = math.cos(mu[k]) * a + math.sin(mu[k]) * tangent
                out[:, k + 1] = np.stack([n3, np.cross(f, n3), f], axis=1)
            return out

        n_cells = len(self.polygons)
        if n_cells:
            starts = self._fibre_start[:-1]
            frames[starts] = lumen(e_l, e_r)
            phases[starts] = LUMEN
            cells[starts] = np.arange(n_cells)
            owner = np.repeat(np.arange(n_cells), self._n_edges)
            local = np.concatenate([np.arange(k) for k in self._n_edges])
            n2 = self._normals[owner, local]
            n3 = n2[:, :1] * e_r + n2[:, 1:] * e_t
            base = starts[owner] + 1 + FACE_LABELS * local
            idx = base[:, None] + np.arange(FACE_LABELS)
            frames[idx] = layers(e_l, n3)
            normals[idx] = n3[:, None, :]
            phases[idx] = _LAYER_PHASE[:FACE_LABELS]
            cells[idx] = owner[:, None]
            faces[idx] = local[:, None]
        ray_normals = np.stack([-e_l, e_l, -e_t, e_t])
        ray_layers = layers(e_r, ray_normals)
        per_ray = 1 + FACE_LABELS * RAY_FACES
        count = n_cells
        for i, band in enumerate(self.bands):
            n_ray = band["cells"] * band["rows"]
            starts = self._ray_start[i] + per_ray * np.arange(n_ray)
            frames[starts] = lumen(e_r, e_t)
            cells[starts] = count + np.arange(n_ray)
            idx = (starts[:, None, None] + 1 + FACE_LABELS * np.arange(RAY_FACES)[None, :, None]
                   + np.arange(FACE_LABELS)[None, None, :])  # fmt: skip
            frames[idx] = ray_layers[None]
            normals[idx] = ray_normals[None, :, None, :]
            phases[idx] = _LAYER_PHASE[:FACE_LABELS]
            cells[idx] = (count + np.arange(n_ray))[:, None, None]
            faces[idx] = np.arange(RAY_FACES)[None, :, None]
            count += n_ray
        if len(self.vessel_centres):
            idx = self._vessel_start + np.arange(len(self.vessel_centres))
            frames[idx] = lumen(e_l, e_r)
            phases[idx] = VESSEL
        self.frames = frames
        self.orientations = matrix_to_euler(frames) if self.n_labels else np.zeros((0, 3))
        self.fibre_directions = frames[:, 2, :].copy()
        self.face_normals = normals
        self.cell_phases = phases
        self.label_cells = cells
        self.label_faces = faces

    @property
    def n_cells(self) -> int:
        """Fibre cells (the pieces of those cut by the rays included)."""
        return len(self.polygons)

    @property
    def n_ray_cells(self) -> int:
        return int(sum(band["cells"] * band["rows"] for band in self.bands))

    @property
    def n_vessels(self) -> int:
        return len(self.vessel_centres)

    # -- points ----------------------------------------------------------------------------

    def _plane_local(self, plane: np.ndarray) -> np.ndarray:
        q = np.asarray(plane, dtype=float).reshape(-1, 2) - self._lower2
        if self.domain.periodic:
            q = np.mod(q, self._lengths2)
            q[q >= self._lengths2] = 0.0
        return np.ascontiguousarray(q)

    def _fibres_at(self, q: np.ndarray):
        """Fibre cell, face and depth of points of the plane (local coordinates)."""
        n, m = len(self.polygons), len(q)
        cell = np.full(m, -1, dtype=np.int64)
        depth = np.full(m, -np.inf)
        face = np.full(m, -1, dtype=np.int64)
        if not n or not m:
            return cell, depth, face
        tol = 1e-9 * self._scale
        for start in range(0, m, _CHUNK):
            todo = np.arange(start, min(m, start + _CHUNK))
            k = min(n, 8)
            while todo.size:
                _, idx = self._tree.query(q[todo], k=k, workers=settings.workers())
                idx = np.asarray(idx, dtype=np.int64).reshape(len(todo), -1)
                idx[idx >= n] = -1
                cc = np.empty(len(todo), dtype=np.int64)
                dd = np.empty(len(todo))
                ff = np.empty(len(todo), dtype=np.int64)
                _deepest(np.ascontiguousarray(q[todo]), np.ascontiguousarray(idx), self._local,
                         self._normals, self._offsets, self._n_edges, self._lengths2,
                         self.domain.periodic, cc, dd, ff)  # fmt: skip
                cell[todo], depth[todo], face[todo] = cc, dd, ff
                missed = dd < -tol
                if not missed.any() or k >= n:
                    break
                todo, k = todo[missed], min(n, 2 * k)
        return cell, depth, face

    def _vessels_at(self, q: np.ndarray, distances: bool):
        """The vessel of points of the plane (local coordinates; -1: none) and, with
        ``distances``, their signed distance to the nearest vessel."""
        m = len(q)
        inside = np.full(m, -1, dtype=np.int64)
        signed = np.full(m, np.inf)
        if self.n_vessels and m:
            centres = np.ascontiguousarray(self.vessel_centres - self._lower2)
            a, b = (float(v) for v in self.vessel_axes)
            _vessels_at(q, centres, a, b, self._lengths2, self.domain.periodic, distances,
                        inside, signed)  # fmt: skip
        return inside, signed

    def _band_of(self, t: np.ndarray):
        """The ray band of tangential coordinates (-1: none) and their position across it."""
        band = np.full(len(t), -1, dtype=np.int64)
        across = np.zeros(len(t))
        for i, b in enumerate(self.bands):
            u = t - b["t0"]
            if self.domain.periodic:
                u = np.mod(u, self._lengths2[1])
            inside = (u >= 0.0) & (u < b["width"])
            band[inside] = i
            across[inside] = u[inside]
        return band, across

    def _rays_at(self, i: int, across: np.ndarray, z: np.ndarray):
        """Ray cell (in its band), face and depth of points of band ``i``: their position
        ``across`` it and their coordinate ``z`` along the grain."""
        b = self.bands[i]
        width = b["width"] / b["cells"]
        h = b["height"]
        col = np.clip(np.floor(across / width).astype(np.int64), 0, b["cells"] - 1)
        u = across - col * width
        shift = 0.5 * h * (col % 2) if b["stacking"] == "staggered" else 0.0
        v = z - b["z0"] - shift
        if self.domain.periodic:
            v = np.mod(v, b["rows"] * h)
        row = np.floor(v / h).astype(np.int64)
        w = v - row * h
        if self.domain.periodic:
            row = np.mod(row, b["rows"])
        else:
            row = np.clip(row - b["first"], 0, b["rows"] - 1)
        gaps = np.stack([w, h - w, u, width - u], axis=1)
        face = np.argmin(gaps, axis=1)
        depth = gaps[np.arange(len(gaps)), face]
        return col * b["rows"] + row, face, depth

    @staticmethod
    def _label(base, face, depth, cuts):
        """Labels and phases of points of cells (``base``: the label of their lumen)."""
        k = (cuts <= depth[:, None]).sum(axis=1)
        label = np.where(k == FACE_LABELS, base, base + 1 + FACE_LABELS * face + k)
        return label, _LAYER_PHASE[k]

    def _fibre_fields(self, plane: np.ndarray, functions: bool):
        """Labels, phases and (``functions``) the functions of the phases at points of the
        plane outside the rays."""
        q = self._plane_local(plane)
        cell, depth, face = self._fibres_at(q)
        cuts = self._cuts[cell]
        label, phase = self._label(self._fibre_start[cell], face, depth, cuts)
        vessel, signed = self._vessels_at(q, functions)
        hit = vessel >= 0
        label[hit] = self._vessel_start + vessel[hit]
        phase[hit] = VESSEL
        phi = _layer_functions(depth, cuts) if functions else None
        return label, phase, phi, signed

    def _ray_fields(self, i: int, across: np.ndarray, z: np.ndarray, functions: bool):
        cell, face, depth = self._rays_at(i, across, z)
        cuts = np.broadcast_to(self._band_cuts[i], (len(depth), 4))
        per_ray = 1 + FACE_LABELS * RAY_FACES
        label, phase = self._label(self._ray_start[i] + per_ray * cell, face, depth, cuts)
        return label, phase, (_layer_functions(depth, cuts) if functions else None)

    def _evaluate(self, points, functions: bool = False):
        """Labels, phases and the functions of the phases (``functions``) at points of space."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        b, c = plane_axes(self.axis)
        d = self.domain
        plane = pts[:, [b, c]]
        q = self._plane_local(plane)
        t = q[:, 1] + self._lower2[1]
        z = pts[:, self.axis]
        if d.periodic:
            lo, length = d.lower[self.axis], d.lengths[self.axis]
            z = lo + np.mod(z - lo, length)
        band, across = self._band_of(t)
        m = len(pts)
        label = np.empty(m, dtype=np.int64)
        phase = np.empty(m, dtype=np.uint8)
        phi = {k: np.empty(m) for k in (LUMEN, MIDDLE_LAMELLA, S1, S2, S3)} if functions else None
        signed = np.full(m, np.inf)
        fibre = band < 0
        if fibre.any():
            lab, ph, fn, sd = self._fibre_fields(plane[fibre], functions)
            label[fibre], phase[fibre] = lab, ph
            if functions:
                signed[fibre] = sd
                for k in phi:
                    phi[k][fibre] = fn[k]
        for i in np.unique(band[~fibre]):
            sel = band == i
            lab, ph, fn = self._ray_fields(int(i), across[sel], z[sel], functions)
            label[sel], phase[sel] = lab, ph
            if functions:
                for k in phi:
                    phi[k][sel] = fn[k]
        if functions and self.n_vessels:
            if (~fibre).any():
                signed[~fibre] = self._vessels_at(q[~fibre], True)[1]
            for k in phi:
                phi[k] = np.maximum(phi[k], -signed)
            phi[VESSEL] = signed
        return label, phase, phi

    def labels_at(self, points) -> np.ndarray:
        """Labels at points of space (see the class)."""
        return self._evaluate(points)[0]

    def phases_at(self, points) -> np.ndarray:
        """Phases at points of space: 0 lumens, 1 compound middle lamella, 2 S1, 3 S2,
        4 S3, 5 vessels."""
        return self._evaluate(points)[1]

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the compound middle lamella (phase 1)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = self.phases_at(pts) == MIDDLE_LAMELLA
        if not self.domain.periodic:
            out &= np.all((pts >= self.domain.lower) & (pts <= self.domain.upper), axis=1)
        return out

    def implicit_phases(self) -> list[int]:
        """The phases of the realization: the lumens, the layers of positive thickness, the
        vessels."""
        depths = [self.walls] + [np.asarray(b["walls"])[None] for b in self.bands]
        present = np.concatenate(depths).max(axis=0) > 0
        out = [LUMEN] + [
            p for p, there in zip((MIDDLE_LAMELLA, S1, S2, S3), present, strict=True) if there
        ]
        return sorted(out + ([VESSEL] if self.n_vessels else []))

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The functions of the phases at points: in a cell at the depth ``d`` from its
        boundary, ``max(r_k - d, d - r_(k+1))`` for the layer between the depths ``r_k`` and
        ``r_(k+1)`` (``d - m / 2`` for the middle lamella, which continues across the cell
        boundary; ``r_4 - d`` for the lumen), the distance along the normal of the face
        to the boundary of the phase; the vessels are cut out of them by their signed
        distance (Eberly 2013); within ``[-reach, reach]`` if finite."""
        _, _, phi = self._evaluate(points, functions=True)
        out = {k: phi[k] for k in self.implicit_phases()}
        if np.isfinite(reach):
            out = {k: np.clip(v, -float(reach), float(reach)) for k, v in out.items()}
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of the compound middle lamella (phase 1) at the points."""
        return self.phase_level_sets_at(points, reach)[MIDDLE_LAMELLA]

    # -- grids -----------------------------------------------------------------------------

    def _planes(self, grid: Grid) -> dict:
        """The sections of a grid that the realization is made of (kept for the grid last
        asked): the fibres in the plane (R, T) of the columns outside the rays, invariant
        along the grain, and each ray band in the plane (L, T) of its columns, invariant
        radially; their labels, phases, depths and layer depths."""
        from morphogen.models.implicit import grid_key

        key = grid_key(grid)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        a = self.axis
        b, c = plane_axes(a)
        r, t, z = grid.centers(b), grid.centers(c), grid.centers(a)
        band, across = self._band_of(t)
        sections = []
        cols = np.flatnonzero(band < 0)
        if cols.size:
            rr, tt = np.meshgrid(r, t[cols], indexing="ij")
            q = self._plane_local(np.column_stack([rr.ravel(), tt.ravel()]))
            cell, depth, face = self._fibres_at(q)
            cuts = self._cuts[cell]
            label, phase = self._label(self._fibre_start[cell], face, depth, cuts)
            vessel = self._vessels_at(q, False)[0]
            hit = vessel >= 0
            label[hit] = self._vessel_start + vessel[hit]
            phase[hit] = VESSEL
            shape = (len(r), len(cols))
            sections.append((False, cols, label.reshape(shape), phase.reshape(shape),
                             depth.reshape(shape), cuts.reshape(*shape, 4)))  # fmt: skip
        for i in np.unique(band[band >= 0]):
            cols = np.flatnonzero(band == i)
            zz, uu = np.meshgrid(z, across[cols], indexing="ij")
            cell, face, depth = self._rays_at(int(i), uu.ravel(), zz.ravel())
            cuts = np.broadcast_to(self._band_cuts[i], (len(depth), 4))
            per_ray = 1 + FACE_LABELS * RAY_FACES
            label, phase = self._label(self._ray_start[i] + per_ray * cell, face, depth, cuts)
            shape = (len(z), len(cols))
            sections.append((True, cols, label.reshape(shape), phase.reshape(shape),
                             depth.reshape(shape), cuts.reshape(*shape, 4)))  # fmt: skip
        planes = {"shape": (len(r), len(t), len(z)), "sections": sections, "signed": None}
        if self.n_vessels:  # the signed distance to the vessels, on the plane (R, T)
            rr, tt = np.meshgrid(r, t, indexing="ij")
            q = self._plane_local(np.column_stack([rr.ravel(), tt.ravel()]))
            planes["signed"] = self._vessels_at(q, True)[1].reshape(len(r), len(t))
        self._cache = (key, planes)
        return planes

    def _assemble(self, grid: Grid, what: str, phase: int | None = None) -> np.ndarray:
        """A field of the grid from its sections: ``label``, ``phase``, or the function of
        ``phase`` (``function``)."""
        planes = self._planes(grid)
        nb, nc, na = planes["shape"]
        signed = planes["signed"]
        dtype = {"label": np.int32, "phase": np.uint8, "function": np.float32}[what]
        out = np.empty((nb, nc, na), dtype=dtype)
        for ray, cols, label, phases, depth, cuts in planes["sections"]:
            if what == "label":
                values = label
            elif what == "phase":
                values = phases
            elif phase == VESSEL:
                out[:, cols, :] = signed[:, cols, None]
                continue
            else:
                values = _layer_functions(depth.ravel(), cuts.reshape(-1, 4))[phase]
                values = values.reshape(depth.shape)
            if ray:  # (L, T) extruded radially
                values = np.broadcast_to(values.T[None], (nb, len(cols), na))
            else:  # (R, T) extruded along the grain
                values = np.broadcast_to(values[:, :, None], (nb, len(cols), na))
            if what == "function" and signed is not None:
                values = np.maximum(values, -signed[:, cols, None])
            out[:, cols, :] = values
        b, c = plane_axes(self.axis)
        return np.ascontiguousarray(np.moveaxis(out, [0, 1, 2], [b, c, self.axis]))

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels (int32): a layer of a face of a cell, a lumen or a vessel."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._assemble(grid, "label")
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._assemble(grid, "phase")
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._assemble(fine, "phase") == MIDDLE_LAMELLA).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase at the centres of the voxels of a grid (see
        :meth:`phase_level_sets_at`)."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._assemble(grid, "function", phase)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of the compound middle lamella (phase 1) on a grid."""
        return self.phase_level_set(MIDDLE_LAMELLA, shape, voxel_size=voxel_size, grid=grid)

    # -- exact measures --------------------------------------------------------------------

    def phase_fractions(self) -> dict[int, float]:
        """Volume fractions of the phases, exact: the inner parallel polygons of the fibre
        cells at the depths of their layers (cut by the box if it is not periodic), the
        rectangles of the ray cells, and the vessels as polygons of :data:`_ELLIPSE_SIDES`
        sides of their area (to about 1e-7)."""
        d = self.domain
        a = self.axis
        b = plane_axes(a)[0]
        periodic = d.periodic
        box = None
        if not periodic:
            lo, hi = self._lower2, self._lower2 + self._lengths2
            box = (np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
                   np.array([hi[0], -lo[0], hi[1], -lo[1]]))  # fmt: skip
        fibre = np.zeros(6)
        ellipse = _ellipse_polygon(*self.vessel_axes) if self.n_vessels else None
        reach = float(np.max(self.vessel_axes)) if self.n_vessels else 0.0
        for i, v in enumerate(self.polygons):
            depths = np.concatenate([[0.0], self._cuts[i]])
            areas = _offset_areas(v, depths, box)
            rings = np.append(-np.diff(areas), areas[-1])  # middle lamella, S1, S2, S3, lumen
            if self.n_vessels:
                centre = self._centres[i]
                radius = float(np.hypot(*(v - centre).T).max())
                for vc in self.vessel_centres:
                    off = vc - centre
                    if periodic:
                        off -= self._lengths2 * np.floor(off / self._lengths2 + 0.5)
                    if np.hypot(*off) > radius + reach:
                        continue
                    cut = _offset_areas(v, depths, box, inner=centre + off + ellipse)
                    rings -= np.append(-np.diff(cut), cut[-1])
                    fibre[VESSEL] += cut[0]
            fibre[_LAYER_PHASE] += rings
        ray = np.zeros(6)
        lo_l, hi_l = d.lower[a], d.upper[a]
        lo_t, hi_t = self._lower2[1], self._lower2[1] + self._lengths2[1]
        for i, band in enumerate(self.bands):
            width = band["width"] / band["cells"]
            h = band["height"]
            col = np.repeat(np.arange(band["cells"]), band["rows"])
            row = np.tile(np.arange(band["rows"]) + band["first"], band["cells"])
            shift = 0.5 * h * (col % 2) if band["stacking"] == "staggered" else 0.0
            z0 = band["z0"] + shift + row * h
            t0 = band["t0"] + col * width
            depths = np.concatenate([[0.0], self._band_cuts[i]])
            areas = np.empty(len(depths))
            for k, r in enumerate(depths):
                if periodic:
                    areas[k] = len(col) * max(h - 2 * r, 0.0) * max(width - 2 * r, 0.0)
                    continue
                along = np.clip(np.minimum(z0 + h - r, hi_l) - np.maximum(z0 + r, lo_l), 0, None)
                across = np.clip(np.minimum(t0 + width - r, hi_t) - np.maximum(t0 + r, lo_t),
                                 0, None)  # fmt: skip
                areas[k] = float(np.sum(along * across))
            ray[_LAYER_PHASE] += np.append(-np.diff(areas), areas[-1])
        volume = fibre * d.lengths[a] + ray * d.lengths[b]
        total = float(np.prod(d.lengths))
        return {k: float(volume[k] / total) for k in self.implicit_phases()}

    def axial_modulus(self, materials, *, twist: str = "restrained") -> float:
        """Closed form of the axial Young's modulus of the realization (laminate theory of
        its walls, :func:`laminate_axial_modulus`) from its exact phase fractions; for the
        fibre cells (no rays)."""
        if self.bands:
            raise ValueError("axial_modulus: the walls of the fibres alone (no rays)")
        angles = {S1: self.angles[0], S2: self.angles[1], S3: self.angles[2]}
        return laminate_axial_modulus(self.phase_fractions(), materials, angles, twist)

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"n_cells": self.n_cells, "n_labels": int(self.n_labels)}
        if self.bands:
            out["n_ray_cells"] = self.n_ray_cells
        if self.n_vessels:
            out["n_vessels"] = self.n_vessels
        return out

    def _geometry(self) -> dict:
        geo = {
            "axis": self.axis,
            "polygons": [p.tolist() for p in self.polygons],
            "walls": self.walls.tolist(),
            "angles": self.angles.tolist(),
        }
        if self.bands:
            geo["bands"] = [dict(b) for b in self.bands]
        if self.n_vessels:
            geo["vessels"] = {
                "centres": self.vessel_centres.tolist(),
                "axes": self.vessel_axes.tolist(),
            }
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["axis"],
            geometry["polygons"],
            geometry["walls"],
            geometry["angles"],
            geometry.get("bands", ()),
            geometry.get("vessels"),
            **kwargs,
        )


# ----------------------------------------------------------------------------------------
# Model


@register
@dataclass(frozen=True)
class WoodCells(Model):
    """Wood cells: prisms along the grain (tracheids, fibres), rectangular in radial files or
    hexagonal, whose double walls are a compound middle lamella and, on each side, the S1, S2
    and S3 layers of the cell, wound at their microfibril angles; growth rings, ray bands and
    vessels.

    Lengths in micrometres. The defaults are those of spruce earlywood tracheids: cells of
    30 um (about 20 um, Fratzl and Weinkamer 2007; 15 to 40 um, Eder et al. 2013), an S2 of
    1.5 um (0.3 to 4 um, Eder et al. 2013) at 10 degrees, the thin layers of Malek and Gibson
    (2017, Table 3: compound middle lamella 0.26 um, S1 0.16 um at -70 degrees, S3 0.12 um at
    70 degrees), and the vessels of balsa (Malek and Gibson 2017 after Borrega et al.
    2015)."""

    name = "wood_cells"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {
        LUMEN: "lumens",
        MIDDLE_LAMELLA: "compound middle lamella",
        S1: "S1 layers",
        S2: "S2 layers",
        S3: "S3 layers",
        VESSEL: "vessels",
    }
    has_level_set = False
    count_label = "cells"

    arrangement: str = param(
        "rectangular", doc="rectangular (radial files: softwood tracheids) or hexagonal "
        "(hardwood fibres)", kind="str",
    )  # fmt: skip
    cell_size: float | tuple[float, ...] = param(
        30.0, doc="Size of the (earlywood) cells: radial, tangential (the width of the files); "
        "one value: squares, or regular hexagons that far between their flat walls",
        kind="vector", unit="length",
    )  # fmt: skip
    middle_lamella: float = param(
        0.26, doc="Thickness of the compound middle lamella (shared by two cells)", unit="length"
    )
    s1_thickness: float = param(0.16, doc="Thickness of the S1 layer of a cell", unit="length")
    s2_thickness: float = param(1.5, doc="Thickness of the S2 layer of a cell", unit="length")
    s3_thickness: float = param(0.12, doc="Thickness of the S3 layer of a cell", unit="length")
    mfa: float = param(
        10.0, doc="Microfibril angle of the S2 layer, to the cell axis (degrees; positive: "
        "right-handed helices)",
    )  # fmt: skip
    s1_angle: float = param(-70.0, doc="Microfibril angle of the S1 layer (degrees)")
    s3_angle: float = param(70.0, doc="Microfibril angle of the S3 layer (degrees)")
    file_shift: float | None = param(
        None, doc="rectangular: radial shift of each file from the previous one, in cells "
        "(default: at random)", kind="fraction",
    )  # fmt: skip
    ring_width: float | None = param(
        None, doc="Width of the growth rings (default: no rings)", unit="length"
    )
    latewood_fraction: float = param(0.3, doc="Fraction of the rings in latewood", kind="fraction")
    latewood_size: float = param(
        0.4, doc="Radial size of the latewood cells, relative to earlywood"
    )
    latewood_wall: float = param(
        2.0, doc="Thickness of the S layers of latewood, relative to earlywood"
    )
    ray_fraction: float = param(
        0.0, doc="Fraction of the volume in ray bands (0: none)", kind="fraction"
    )
    ray_width: int = param(1, doc="Files of fibres that a ray band replaces", kind="int")
    ray_cells: int | None = param(
        None, doc="Ray cells across a band (default: ray_width)", kind="int"
    )
    ray_cell_height: float | None = param(
        None, doc="Height of the ray cells along the grain (default: the tangential cell size)",
        unit="length",
    )  # fmt: skip
    ray_stacking: str = param(
        "regular", doc="regular (rows of ray cells) or staggered (every other column shifted "
        "by half a cell)", kind="str",
    )  # fmt: skip
    ray_wall: float = param(
        1.0, doc="Thickness of the layers of the ray cells, relative to the fibres"
    )
    vessel_fraction: float = param(
        0.0, doc="Fraction of the volume in vessels (0: none)", kind="fraction"
    )
    vessel_size: float | tuple[float, ...] = param(
        (251.0, 320.8), doc="Diameters of the vessels: radial, tangential (one value: circles)",
        kind="vector", unit="length",
    )  # fmt: skip
    axis: int = param(2, doc="Axis of the grain (0: x, 1: y, 2: z)", kind="int")

    # -- sizes -----------------------------------------------------------------------------

    @property
    def cell_sizes(self) -> tuple[float, float]:
        """Radial and tangential sizes of the (earlywood) cells."""
        size = np.atleast_1d(self.cell_size).astype(float)
        if size.size == 1:
            a = float(size[0])
            return (a, 0.5 * math.sqrt(3.0) * a) if self.arrangement == "hexagonal" else (a, a)
        return float(size[0]), float(size[1])

    @property
    def vessel_axes(self) -> tuple[float, float]:
        """Radial and tangential semi-axes of the vessels."""
        size = np.atleast_1d(self.vessel_size).astype(float)
        return 0.5 * float(size[0]), 0.5 * float(size[-1])

    @property
    def layer_thicknesses(self) -> np.ndarray:
        """Depths of the layers of a cell from its boundary: half the compound middle
        lamella, S1, S2, S3."""
        return np.array(
            [0.5 * self.middle_lamella, self.s1_thickness, self.s2_thickness, self.s3_thickness]
        )

    @property
    def layer_angles(self) -> dict[int, float]:
        """Microfibril angles of the S layers, by phase (degrees)."""
        return {S1: self.s1_angle, S2: self.mfa, S3: self.s3_angle}

    def active_phases(self) -> dict[int, str]:
        """The lumens, the layers of positive thickness and the vessels if any."""
        layers = zip((MIDDLE_LAMELLA, S1, S2, S3), self.layer_thicknesses, strict=True)
        kept = [LUMEN] + [p for p, t in layers if t > 0]
        kept += [VESSEL] if self.vessel_fraction > 0 else []
        return {p: self.phases[p] for p in sorted(kept)}

    def _cell(self, a_r: float, a_t: float) -> np.ndarray:
        if self.arrangement == "hexagonal":
            return _hexagon(a_r, a_t)
        return np.array([[-a_r, -a_t], [a_r, -a_t], [a_r, a_t], [-a_r, a_t]]) * 0.5

    def _validate(self) -> None:
        if self.arrangement not in ARRANGEMENTS:
            raise ValueError(f"arrangement: one of {list(ARRANGEMENTS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if np.ndim(self.cell_size) not in (0, 1) or np.size(self.cell_size) not in (1, 2):
            raise ValueError("cell_size: one value, or two (radial, tangential)")
        a_r, a_t = self.cell_sizes
        check_positive(a_r, "cell_size")
        check_positive(a_t, "cell_size")
        for name in ("middle_lamella", "s1_thickness", "s2_thickness", "s3_thickness"):
            check_positive(getattr(self, name), name, allow_zero=True)
        if self.layer_thicknesses.sum() <= 0:
            raise ValueError("wood_cells: walls of positive thickness")
        for name in ("mfa", "s1_angle", "s3_angle"):
            if not -90.0 <= getattr(self, name) <= 90.0:
                raise ValueError(f"{name}: an angle from -90 to 90 degrees")
        if self.file_shift is not None:
            if self.arrangement != "rectangular":
                raise ValueError("file_shift: the files of rectangular cells (hexagons are "
                                 "shifted by half a cell)")  # fmt: skip
            if not 0.0 <= self.file_shift < 1.0:
                raise ValueError("file_shift: from 0 to 1 cell (excluded)")
        if not 0.0 < self.latewood_fraction < 0.6:
            raise ValueError("latewood_fraction: in (0, 0.6), the transition taking half more")
        check_positive(self.latewood_size, "latewood_size")
        check_positive(self.latewood_wall, "latewood_wall")
        rings = self.ring_width is not None
        if rings:
            check_positive(self.ring_width, "ring_width")
            if self.ring_width < 3.0 * a_r:
                raise ValueError("ring_width: at least three cells")
        thick = max(1.0, self.latewood_wall) if rings else 1.0
        deepest = float(self.layer_thicknesses @ np.array([1.0, thick, thick, thick]))
        smallest = self._cell(a_r * (min(1.0, self.latewood_size) if rings else 1.0), a_t)
        if deepest >= _inradius(smallest):
            raise ValueError("wood_cells: walls thinner than the cells (a lumen remains)")
        if not 0.0 <= self.ray_fraction < 0.5:
            raise ValueError("ray_fraction: from 0 (no rays) to 0.5")
        if self.ray_width < 1:
            raise ValueError("ray_width: at least one file")
        if self.ray_cells is not None and self.ray_cells < 1:
            raise ValueError("ray_cells: at least one cell across a band")
        if self.ray_stacking not in STACKINGS:
            raise ValueError(f"ray_stacking: one of {list(STACKINGS)}")
        check_positive(self.ray_wall, "ray_wall")
        if self.ray_cell_height is not None:
            check_positive(self.ray_cell_height, "ray_cell_height")
        if self.ray_fraction > 0:
            across = self.ray_width * a_t / (self.ray_cells or self.ray_width)
            height = self.ray_cell_height or a_t
            if 2.0 * self.ray_wall * self.layer_thicknesses.sum() >= min(across, height):
                raise ValueError("ray cells: wider and higher than their walls are thick")
        if not 0.0 <= self.vessel_fraction < 0.4:
            raise ValueError("vessel_fraction: from 0 (no vessels) to 0.4")
        if np.ndim(self.vessel_size) not in (0, 1) or np.size(self.vessel_size) not in (1, 2):
            raise ValueError("vessel_size: one value, or two (radial, tangential)")
        for v in self.vessel_axes:
            check_positive(v, "vessel_size")

    # -- generation ------------------------------------------------------------------------

    def _ring_cells(self, ring: float) -> np.ndarray:
        """Boundaries of the cells of a ring (in rings, from 0 to 1): steps of the local
        radial cell size, scaled to end on the ring boundary."""
        a_r = self.cell_sizes[0]
        x, bounds = 0.0, [0.0]
        while x < 1.0:
            late = float(latewood_share(x, self.latewood_fraction))
            x += a_r * (1.0 + (self.latewood_size - 1.0) * late) / ring
            bounds.append(x)
        out = np.array(bounds)
        if len(out) > 2 and out[-1] - 1.0 > 0.5 * (out[-1] - out[-2]):
            out = out[:-1]  # the closest whole number of cells
        return out / out[-1]

    def _fibres(self, rng, lower, lengths, periodic: bool):
        """Polygons of the fibre cells over the plane of a box (or a window around it), the
        depths of their layers and the layout of their files."""
        a_r, a_t = self.cell_sizes
        hexagonal = self.arrangement == "hexagonal"
        margin = 0.0 if periodic else 2.0 * max(a_r, a_t)
        lo, size = lower - margin, lengths + 2.0 * margin
        if periodic:
            n_files = max(1, round(size[1] / a_t))
            if hexagonal:
                n_files = max(2, 2 * round(size[1] / (2.0 * a_t)))
            width = size[1] / n_files
        else:
            n_files, width = math.ceil(size[1] / a_t), a_t
        rings = self.ring_width is not None
        ring = float(self.ring_width) if rings else a_r  # no rings: one cell each
        if periodic:
            n_rings = max(1, round(size[0] / ring))
            ring, start = size[0] / n_rings, 0.0
        else:
            n_rings, start = math.ceil(size[0] / ring) + 1, -float(rng.random())
        cells = self._ring_cells(ring) if rings else np.array([0.0, 1.0])
        edges = (start + np.arange(n_rings)[:, None] + cells[None, :-1]).ravel()
        steps = np.diff(np.append(edges, edges[0] + n_rings))  # cell sizes, in rings
        base = self.layer_thicknesses

        def walls(centres):
            late = latewood_share(centres - start, self.latewood_fraction) if rings else 0.0
            out = np.tile(base, (len(centres), 1))
            out[:, 1:] *= (1.0 + (self.latewood_wall - 1.0) * late * np.ones(len(centres)))[:, None]
            return out

        def radial(x):  # rings to the radial coordinate
            return lo[0] + np.asarray(x) * ring

        polygons, depths = [], []
        if hexagonal:
            b = edges + float(rng.random()) * steps
            b = np.append(b, b[0] + n_rings)
            mid = 0.5 * (b[:-1] + b[1:])
            for j in range(n_files):
                tc = lo[1] + (j + 0.5) * width
                if j % 2 == 0:
                    left, tip, right = b[:-1], mid, b[1:]
                elif periodic:
                    left, tip, right = np.append(mid[-1] - n_rings, mid[:-1]), b[:-1], mid
                else:
                    left, tip, right = mid[:-1], b[1:-1], mid[1:]
                rows = np.stack(
                    [np.column_stack([radial(left), np.full(len(left), tc - width / 3.0)]),
                     np.column_stack([radial(tip), np.full(len(left), tc - 2.0 * width / 3.0)]),
                     np.column_stack([radial(right), np.full(len(left), tc - width / 3.0)]),
                     np.column_stack([radial(right), np.full(len(left), tc + width / 3.0)]),
                     np.column_stack([radial(tip), np.full(len(left), tc + 2.0 * width / 3.0)]),
                     np.column_stack([radial(left), np.full(len(left), tc + width / 3.0)])],
                    axis=1,
                )  # fmt: skip
                polygons.extend(rows)
                depths.append(walls(0.5 * (left + right)))
        else:
            for j in range(n_files):
                u = float(rng.random()) if self.file_shift is None else (j * self.file_shift) % 1.0
                bj = edges + u * steps
                bj = np.append(bj, bj[0] + n_rings)
                left, right = bj[:-1], bj[1:]
                t0, t1 = lo[1] + j * width, lo[1] + (j + 1) * width
                k = len(left)
                rows = np.stack(
                    [np.column_stack([radial(left), np.full(k, t0)]),
                     np.column_stack([radial(right), np.full(k, t0)]),
                     np.column_stack([radial(right), np.full(k, t1)]),
                     np.column_stack([radial(left), np.full(k, t1)])],
                    axis=1,
                )  # fmt: skip
                polygons.extend(rows)
                depths.append(walls(0.5 * (left + right)))
        layout = {"origin": float(lo[1]), "width": float(width), "files": int(n_files),
                  "radial_period": float(ring), "n_radial": int(n_rings)}  # fmt: skip
        return polygons, np.concatenate(depths), layout

    def _bands(self, rng, layout: dict, domain: Domain) -> list[dict]:
        """Ray bands over whole files: at least one file of fibres between two bands."""
        ax, periodic = self.axis, domain.periodic
        n_files, width, origin = layout["files"], layout["width"], layout["origin"]
        w = self.ray_width
        lower, length = float(domain.lower[ax]), float(domain.lengths[ax])
        height = float(self.ray_cell_height or self.cell_sizes[1])
        if periodic:
            n = round(self.ray_fraction * n_files / w)
            if n * (w + 1) > n_files:
                raise ValueError(
                    f"ray_fraction: {n} bands of {w} files do not fit in the {n_files} files of "
                    "the box with a file of fibres between them (a wider box, or fewer rays)"
                )
            share = n * w / n_files
            if abs(share - self.ray_fraction) > 0.1 * self.ray_fraction:
                warnings.warn(
                    f"wood_cells: the periodic box holds {n} ray bands of {w} files, "
                    f"{share:.3g} of the volume instead of {self.ray_fraction:.3g}; for the "
                    "asked fraction, make it wider along the tangential axis",
                    RuntimeWarning,
                    stacklevel=3,
                )
            starts = []
            if n:
                free = n_files - n * w  # files of fibres, at least one between two bands
                cuts = np.sort(rng.choice(free - 1, size=n - 1, replace=False)) if n > 1 else []
                gaps = np.diff(np.concatenate([[0], np.asarray(cuts, dtype=int) + 1, [free]]))
                j = int(rng.integers(n_files))
                for g in gaps:
                    starts.append(j % n_files)
                    j += w + int(g)
            rows = max(1, round(length / height))
            h, z0, first = length / rows, lower, 0
            if 2.0 * self.ray_wall * self.layer_thicknesses.sum() >= h:
                raise ValueError(
                    "rays: a periodic box longer along the grain, whose ray cells (a whole "
                    f"number of them, {h:.3g} high) are higher than their walls are thick"
                )
        else:
            n = int(rng.poisson(self.ray_fraction * n_files / w))
            starts, attempts = [], 0
            while len(starts) < n:
                attempts += 1
                if attempts > 1000 * (n + 10):
                    raise ValueError("ray_fraction: the ray bands do not fit (fewer rays)")
                j = int(rng.integers(max(1, n_files - w + 1)))
                if all(abs(j - k) >= w + 1 for k in starts):
                    starts.append(j)
            h = height
            z0 = lower - float(rng.random()) * h
            first = -1
            rows = math.ceil((lower + length - z0) / h) + 2
        walls = (self.layer_thicknesses * self.ray_wall).tolist()
        return [
            {"t0": origin + j * width, "width": w * width, "cells": int(self.ray_cells or w),
             "height": float(h), "z0": float(z0), "first": int(first), "rows": int(rows),
             "stacking": self.ray_stacking, "walls": walls}
            for j in sorted(starts)
        ]  # fmt: skip

    @staticmethod
    def _cut_by_bands(polygons, depths, bands, period: float | None, scale: float):
        """The fibre polygons outside the ray bands: each one cut by the planes of the bands
        that cross it (and of their periodic images)."""
        intervals = []
        for band in bands:
            t0, t1 = band["t0"], band["t0"] + band["width"]
            shifts = (-period, 0.0, period) if period else (0.0,)
            intervals.extend((t0 + s, t1 + s) for s in shifts)
        out, walls = [], []
        tol = 1e-10 * scale
        for v, w in zip(polygons, depths, strict=True):
            parts = [v]
            for t0, t1 in intervals:
                kept = []
                for p in parts:
                    if p[:, 1].max() <= t0 + tol or p[:, 1].min() >= t1 - tol:
                        kept.append(p)
                        continue
                    for q in (_clip(p, (0.0, 1.0), t0), _clip(p, (0.0, -1.0), -t1)):
                        q = _clean(q, tol)
                        if len(q) >= 3 and _polygon_area(q) > tol * scale:
                            kept.append(q)
                parts = kept
            out.extend(parts)
            walls.extend([w] * len(parts))
        return out, np.asarray(walls, dtype=float).reshape(-1, 4)

    def _vessels(self, rng, lower, lengths, periodic: bool, bands: list[dict]) -> dict:
        """Vessels at random outside the ray bands, without overlaps."""
        a, b = self.vessel_axes
        area = math.pi * a * b
        if periodic:
            if 2.0 * a >= 0.5 * lengths[0] or 2.0 * b >= 0.5 * lengths[1]:
                raise ValueError("vessels: a periodic box more than twice as wide as the vessels")
            n = round(self.vessel_fraction * float(np.prod(lengths)) / area)
            share = n * area / float(np.prod(lengths))
            if abs(share - self.vessel_fraction) > 0.1 * self.vessel_fraction:
                warnings.warn(
                    f"wood_cells: the periodic box holds {n} vessels, {share:.3g} of the "
                    f"volume instead of {self.vessel_fraction:.3g}; for the asked fraction, make "
                    "it larger",
                    RuntimeWarning,
                    stacklevel=3,
                )
            lo, size = lower, lengths
        else:
            margin = np.array([a, b])
            lo, size = lower - margin, lengths + 2.0 * margin
            n = int(rng.poisson(self.vessel_fraction * float(np.prod(size)) / area))
        period = lengths if periodic else None
        intervals = []
        for band in bands:
            shifts = (-lengths[1], 0.0, lengths[1]) if periodic else (0.0,)
            intervals.extend((band["t0"] + s, band["t0"] + band["width"] + s) for s in shifts)
        centres, attempts = [], 0
        while len(centres) < n:
            attempts += 1
            if attempts > 2000 * (n + 10):
                raise ValueError("vessel_fraction: the vessels do not fit (fewer, or smaller)")
            p = lo + rng.random(2) * size
            if any(p[1] + b > t0 and p[1] - b < t1 for t0, t1 in intervals):
                continue
            if centres:
                off = np.asarray(centres) - p
                if period is not None:
                    off -= period * np.floor(off / period + 0.5)
                if np.any((off[:, 0] / a) ** 2 + (off[:, 1] / b) ** 2 < 4.0):
                    continue
            centres.append(p)
        return {"centres": np.asarray(centres).reshape(-1, 2).tolist(), "axes": [a, b]}

    def generate(self, domain: Domain, seed: SeedLike = None) -> WoodCellStructure:
        rng, seed_info = make_rng(seed)
        b, c = plane_axes(self.axis)
        lower, lengths = domain.lower[[b, c]], domain.lengths[[b, c]]
        polygons, depths, layout = self._fibres(rng, lower, lengths, domain.periodic)
        bands = self._bands(rng, layout, domain) if self.ray_fraction > 0 else []
        if bands:
            period = float(lengths[1]) if domain.periodic else None
            scale = max(self.cell_sizes)
            polygons, depths = self._cut_by_bands(polygons, depths, bands, period, scale)
        vessels = None
        if self.vessel_fraction > 0:
            vessels = self._vessels(rng, lower, lengths, domain.periodic, bands)
        metadata = {"file_width": layout["width"]}
        if domain.periodic:
            key = "ring_width" if self.ring_width is not None else "radial_cell_size"
            metadata[key] = layout["radial_period"]
        return WoodCellStructure(
            domain,
            self.axis,
            polygons,
            depths,
            (self.s1_angle, self.mfa, self.s3_angle),
            bands,
            vessels,
            model=self,
            seed=seed_info,
            metadata=metadata,
        )

    # -- theory ----------------------------------------------------------------------------

    def cell_fractions(self) -> dict[int, float]:
        """Exact fractions of the plane of uniform cells (no rings) in each phase: the
        inner parallel polygons of a cell at the depths of its layers."""
        a_r, a_t = self.cell_sizes
        cell = self._cell(a_r, a_t)
        areas = _offset_areas(cell, np.concatenate([[0.0], np.cumsum(self.layer_thicknesses)]))
        rings = np.append(-np.diff(areas), areas[-1]) / areas[0]
        out = dict.fromkeys((LUMEN, MIDDLE_LAMELLA, S1, S2, S3), 0.0)
        for phase, value in zip(_LAYER_PHASE, rings, strict=True):
            out[int(phase)] = float(value)
        return out

    @property
    def cells_per_area(self) -> float:
        """Fibre cells per unit area of the fibre tissue (through the rings, if any)."""
        a_r, a_t = self.cell_sizes
        if self.ring_width is not None:
            a_r = self.ring_width / (len(self._ring_cells(self.ring_width)) - 1)
        return 1.0 / (a_r * a_t)

    def expected_count(self, domain: Domain) -> float:
        """Mean number of fibre cells across the domain."""
        b, c = plane_axes(self.axis)
        area = float(domain.lengths[b] * domain.lengths[c]) * (1.0 - self.ray_fraction)
        return area * self.cells_per_area

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """Cells per unit area and, for uniform cells (no rings), the exact fractions of
        the phases and the relative density; those of the fibre tissue alone
        (``fibre_...``) with rays or vessels."""
        out = {"cells_per_area": self.cells_per_area}
        if self.ring_width is None:
            alone = self.ray_fraction == 0 and self.vessel_fraction == 0
            prefix = "" if alone else "fibre_"
            fractions = self.cell_fractions()
            for k, v in fractions.items():
                out[f"{prefix}volume_fraction_{k}"] = v
            out[f"{prefix}relative_density"] = 1.0 - fractions[LUMEN]
        if self.ray_fraction > 0:
            out["ray_fraction"] = self.ray_fraction
        if self.vessel_fraction > 0:
            out["vessel_fraction"] = self.vessel_fraction
        return out

    def axial_modulus(self, materials, *, twist: str = "restrained") -> float:
        """Closed form of the axial Young's modulus of uniform cells (no rings, no rays;
        vessels as prismatic voids): the laminate theory of their walls
        (:func:`laminate_axial_modulus`) with the exact fractions of the phases."""
        if self.ring_width is not None or self.ray_fraction > 0:
            raise ValueError("axial_modulus: uniform fibre cells (no rings, no rays); for a "
                             "realization, WoodCellStructure.axial_modulus")  # fmt: skip
        fractions = {k: v * (1.0 - self.vessel_fraction) for k, v in self.cell_fractions().items()}
        return laminate_axial_modulus(fractions, materials, self.layer_angles, twist)
