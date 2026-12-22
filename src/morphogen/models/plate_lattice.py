"""Plate lattices: closed-cell architected materials made of plates on the closest-packed
planes of the cubic lattices (Berger, Wadley & McMeeking 2017; Tancogne-Dejean,
Diamantopoulou, Gorji, Bonatti & Mohr 2018).

A family of plates is a family of parallel lattice planes ``n . x = c + j d`` (``j`` any
integer), each plate the slab of its thickness ``t`` about its plane: ``|n . x - c - j d| <=
t / 2``. The families are those of the closest-packed planes of the simple cubic, body-centred
and face-centred cubic lattices of the cubic cell of edge ``a``:

* ``cubic``: the {100} planes, three families of spacing ``a``: the faces of cubic cells;
* ``bcc``: the {110} planes, six families of spacing ``a / sqrt 2``: the faces of the
  tetrahedra of the Delaunay tessellation of the bcc lattice (tetragonal disphenoids);
* ``fcc``: the {111} planes, four families of spacing ``a / sqrt 3``: the faces of the
  tetrahedra and octahedra of the octet truss (the octet plates of Berger et al.).

Every plane goes through the nodes of the cubic lattice (the corners of the cells), so that
the families combine (``cubic+fcc``, ``cubic+bcc``...). The plates are infinite and cross
one another: their union, the solid, closes every cell of the arrangement of the planes; the
voids are those cells shrunk by the half-thicknesses of their faces, convex polyhedra. The
geometry is exact: the implicit function ``min_k (|n_k . x - c_k|_d - t_k / 2)`` (the
distance to the nearest plane of each family, less its half-thickness) is the signed
distance to the solid outside it, a lower bound of the distance to the voids inside it near
the junctions of the plates; the relative density and the specific surface follow exactly
from the void cells, and the box is split exactly into convex pieces (:func:`slab_pieces`),
the voids and the panels of the plates between their junctions, for the exact meshes of
:func:`morphogen.mesh.exact.polyhedral_mesh` at any thickness.

At low density the plates carry the macroscopic strain by membrane forces: each family
stretches in its planes as a sheet in plane stress, and the stiffness is the sum of their
plane-stress stiffnesses weighted by their volume fractions (:func:`membrane_stiffness`, the
first order in the thickness). The bulk modulus of every plate lattice is then that of the
upper Hashin–Shtrikman bound, and the mixtures of families of elastic isotropy (``12 f_cubic
= 3 f_bcc + 8 f_fcc`` for the volume fractions of the families, whatever Poisson's ratio)
reach both upper bounds: ``isotropic`` sets the thicknesses of ``cubic+bcc`` and
``cubic+fcc`` in that ratio (docs/theory.md, §125).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
from scipy import optimize

from morphogen._jit import njit, prange
from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.affine import ANISOTROPY, Anisotropy, anisotropic
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.scale_rich_3d import (
    _basis,
    _put,
    _slabs,
    box_polyhedron,
    polygon_area_3d,
    polyhedron_volume,
)
from morphogen.seeding import SeedLike, make_rng

#: The families of plates: the Miller indices of their planes (one per family of parallel
#: planes) and the spacing of the planes in cell edges, the interplanar distance of the
#: closest-packed planes of the simple, body-centred and face-centred cubic lattices
FAMILIES: dict[str, tuple[tuple[tuple[int, int, int], ...], float]] = {
    "cubic": (((1, 0, 0), (0, 1, 0), (0, 0, 1)), 1.0),
    "bcc": (((1, 1, 0), (1, -1, 0), (0, 1, 1), (0, 1, -1), (1, 0, 1), (-1, 0, 1)),
            1.0 / math.sqrt(2.0)),
    "fcc": (((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)), 1.0 / math.sqrt(3.0)),
}  # fmt: skip
#: The area of the mid-planes of the plates of each family per unit volume, in inverse
#: cell edges (planes over spacing): the first-order volume fraction of the family is
#: this times its thickness
MIDPLANE_DENSITY = {name: len(planes) / d for name, (planes, d) in FAMILIES.items()}
#: The defect of isotropy of the membrane stiffness of each family per unit volume fraction,
#: ``(2 C_44 - C_11 + C_12) (1 - nu^2) / E``, whatever Poisson's ratio: a mixture of
#: families of volume fractions ``f`` is isotropic at first order when ``sum f D = 0``,
#: ``12 f_cubic = 3 f_bcc + 8 f_fcc``
ISOTROPY_DEFECT = {"cubic": -1.0 / 3.0, "bcc": 1.0 / 12.0, "fcc": 2.0 / 9.0}
#: The label of the faces of the pieces between two halves of merged slabs (plates thicker
#: than their spacing)
MIDDLE = -2


def parse_cell(cell: str) -> tuple[str, ...]:
    """The families of plates of a cell: ``cubic``, ``bcc`` or ``fcc``, or several joined by
    ``+`` (``cubic+fcc``), in the order given."""
    names = tuple(part.strip() for part in str(cell).split("+"))
    unknown = [n for n in names if n not in FAMILIES]
    if unknown or not names:
        raise ValueError(
            f"cell: families of plates among {list(FAMILIES)}, joined by '+' (cubic+fcc), "
            f"got {cell!r}"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"cell: each family once, got {cell!r}")
    return names


def isotropic_ratio(other: str) -> float:
    """The thickness of the ``bcc`` or ``fcc`` plates over that of the ``cubic`` plates of a
    mixture whose membrane stiffness is isotropic: the volume fractions of the families in
    the ratio ``f_other / f_cubic = -D_cubic / D_other`` (:data:`ISOTROPY_DEFECT`: 4 for
    bcc, 3/2 for fcc), whatever Poisson's ratio; ``sqrt 2`` (bcc) and ``3 sqrt 3 / 8``
    (fcc) in thickness."""
    if other not in ("bcc", "fcc"):
        raise ValueError(f"isotropic: a mixture of cubic and bcc or fcc plates, not {other!r}")
    shares = -ISOTROPY_DEFECT["cubic"] / ISOTROPY_DEFECT[other]
    return shares * MIDPLANE_DENSITY["cubic"] / MIDPLANE_DENSITY[other]


def family_planes(name: str) -> tuple[np.ndarray, float]:
    """The unit normals of the families of parallel planes of a family of plates (rows), and
    their spacing in cell edges."""
    planes, spacing = FAMILIES[name]
    normals = np.asarray(planes, dtype=float)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True), spacing


# -- the plates at points of space ----------------------------------------------------------


@njit(parallel=True, cache=True)
def _plates_field(pts, normals, offsets, spacings, h0, hb):
    """``min_k (|n_k . x - c_k|_{d_k} - h_k(x))`` at points: the distance to the nearest plane
    of each family of parallel planes (``c_k + j d_k``) less its half-thickness ``h_k(x) =
    h0_k + hb_k . x`` (at least 0): negative in the plates."""
    out = np.empty(pts.shape[0])
    m = normals.shape[0]
    for q in prange(pts.shape[0]):
        x, y, z = pts[q, 0], pts[q, 1], pts[q, 2]
        best = np.inf
        for k in range(m):
            s = normals[k, 0] * x + normals[k, 1] * y + normals[k, 2] * z - offsets[k]
            d = spacings[k]
            r = abs(s - d * math.floor(s / d + 0.5))
            h = h0[k] + hb[k, 0] * x + hb[k, 1] * y + hb[k, 2] * z
            if h < 0.0:
                h = 0.0
            if r - h < best:
                best = r - h
        out[q] = best
    return out


# -- the convex pieces of the plates and of the voids ----------------------------------------


@njit(cache=True)
def _clip_convex(verts, fofs, labels, normals, planes, nx, ny, nz, c, label, tol):
    """The part of a convex polyhedron where ``n . x <= c`` (``n`` a unit vector), robust to
    planes through its vertices and edges, as those of the plates where four families meet:
    the vertices within ``tol`` of the plane are on it, the faces are clipped by
    Sutherland-Hodgman, and the section (labelled ``label``) is the polygon of every point
    of the clipped faces on the plane, in the order of their angles about ``n``. A face on
    the plane leaves the polyhedron whole (its outward normal along ``n``) or empty."""
    nf = fofs.shape[0] - 1
    lo = np.inf
    hi = -np.inf
    for i in range(verts.shape[0]):
        d = nx * verts[i, 0] + ny * verts[i, 1] + nz * verts[i, 2] - c
        lo = min(lo, d)
        hi = max(hi, d)
    whole = (verts.copy(), fofs.copy(), labels.copy(), normals.copy(), planes.copy())
    empty = (np.empty((0, 3)), np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int64),
             np.empty((0, 3)), np.empty(0))  # fmt: skip
    if nf == 0 or hi <= tol:
        return whole
    if lo >= -tol:
        return empty
    for f in range(nf):  # a face on the plane
        on = fofs[f + 1] - fofs[f] >= 3
        for i in range(fofs[f], fofs[f + 1]):
            d = nx * verts[i, 0] + ny * verts[i, 1] + nz * verts[i, 2] - c
            if abs(d) > tol:
                on = False
                break
        if on:
            if normals[f, 0] * nx + normals[f, 1] * ny + normals[f, 2] * nz > 0.0:
                return whole
            return empty
    size = verts.shape[0] + 2 * nf
    out = np.empty((size, 3))
    ofs = np.zeros(nf + 2, dtype=np.int64)
    lab = np.empty(nf + 1, dtype=np.int64)
    nrm = np.empty((nf + 1, 3))
    pln = np.empty(nf + 1)
    cap = np.empty((size, 3))
    n_cap = 0
    k = g = 0
    for f in range(nf):
        a = fofs[f]
        m = fofs[f + 1] - a
        start = k
        for j in range(m):
            i0 = a + j
            i1 = a + (j + 1) % m
            d0 = nx * verts[i0, 0] + ny * verts[i0, 1] + nz * verts[i0, 2] - c
            d1 = nx * verts[i1, 0] + ny * verts[i1, 1] + nz * verts[i1, 2] - c
            if d0 <= tol:
                k = _put(out, k, start, verts[i0, 0], verts[i0, 1], verts[i0, 2], tol)
                if d0 >= -tol:
                    cap[n_cap] = verts[i0]
                    n_cap += 1
            if (d0 < -tol and d1 > tol) or (d0 > tol and d1 < -tol):
                t = d0 / (d0 - d1)
                px = verts[i0, 0] + t * (verts[i1, 0] - verts[i0, 0])
                py = verts[i0, 1] + t * (verts[i1, 1] - verts[i0, 1])
                pz = verts[i0, 2] + t * (verts[i1, 2] - verts[i0, 2])
                k = _put(out, k, start, px, py, pz, tol)
                cap[n_cap, 0], cap[n_cap, 1], cap[n_cap, 2] = px, py, pz
                n_cap += 1
        if (k - start >= 2 and abs(out[k - 1, 0] - out[start, 0]) <= tol
                and abs(out[k - 1, 1] - out[start, 1]) <= tol
                and abs(out[k - 1, 2] - out[start, 2]) <= tol):  # fmt: skip
            k -= 1  # the last vertex repeats the first
        if k - start >= 3:
            ofs[g + 1] = k
            lab[g] = labels[f]
            nrm[g] = normals[f]
            pln[g] = planes[f]
            g += 1
        else:
            k = start
    # the section: the distinct points on the plane, in the order of their angles about n
    pts = np.empty((n_cap, 3))
    n_pts = 0
    for i in range(n_cap):
        new = True
        for j in range(n_pts):
            if (abs(cap[i, 0] - pts[j, 0]) <= tol and abs(cap[i, 1] - pts[j, 1]) <= tol
                    and abs(cap[i, 2] - pts[j, 2]) <= tol):  # fmt: skip
                new = False
                break
        if new:
            pts[n_pts] = cap[i]
            n_pts += 1
    if n_pts >= 3:
        e1x, e1y, e1z, e2x, e2y, e2z = _basis(nx, ny, nz)
        gx = gy = gz = 0.0
        for i in range(n_pts):
            gx += pts[i, 0]
            gy += pts[i, 1]
            gz += pts[i, 2]
        gx, gy, gz = gx / n_pts, gy / n_pts, gz / n_pts
        angle = np.empty(n_pts)
        for i in range(n_pts):
            mx, my, mz = pts[i, 0] - gx, pts[i, 1] - gy, pts[i, 2] - gz
            angle[i] = math.atan2(mx * e2x + my * e2y + mz * e2z, mx * e1x + my * e1y + mz * e1z)
        order = np.argsort(angle)
        loop = pts[order]
        area = polygon_area_3d(loop)
        if area > tol * tol:
            out[k : k + n_pts] = loop
            k += n_pts
            ofs[g + 1] = k
            lab[g] = label
            nrm[g, 0], nrm[g, 1], nrm[g, 2] = nx, ny, nz
            pln[g] = c
            g += 1
    return out[:k].copy(), ofs[: g + 1].copy(), lab[:g].copy(), nrm[:g].copy(), pln[:g].copy()


def _clip(poly, normal, c, label, tol):
    v, o, lab, nrm, pln = poly
    return _clip_convex(v, o, lab, nrm, pln, float(normal[0]), float(normal[1]),
                        float(normal[2]), float(c), int(label), float(tol))  # fmt: skip


def _solid(poly, tiny: float) -> bool:
    """Whether a clipped polyhedron is a solid of positive volume."""
    v, o, _, nrm, pln = poly
    return len(o) >= 5 and len(v) >= 4 and polyhedron_volume(v, o, nrm, pln) > tiny


def _unit(v) -> tuple[np.ndarray, float]:
    length = float(np.linalg.norm(v))
    return np.asarray(v, dtype=float) / length, length


def slab_pieces(normals, offsets, spacings, h0, hb, lower, upper, *, plates: bool = True):
    """Convex pieces partitioning the box ``[lower, upper]`` by the slabs of families of
    parallel planes (rows of ``normals``, unit; the planes ``offsets_k + j spacings_k``; the
    half-thicknesses ``h0_k + hb_k . x``): the voids, in a strip between two slabs of every
    family (phase 0, cell 0), and the panels of the plates (phase 1, cell ``1 + k``), the slab
    of a plate of the family ``k`` in strips of the families before it: the plates of the
    first family whole, the junctions with those of the families before. Each piece is a
    ``(vertices, face offsets, labels, normals, planes)`` tuple (faces counter-clockwise
    about their outward unit normals; labels: the family ``k`` of the plate whose face it
    is, :data:`~morphogen.models.scale_rich_3d.BOX` on the faces of the box). Returns the
    pieces, their phases and their cells; ``plates`` false: the voids only."""
    normals = np.asarray(normals, dtype=float).reshape(-1, 3)
    offsets = np.asarray(offsets, dtype=float).reshape(-1)
    spacings = np.asarray(spacings, dtype=float).reshape(-1)
    h0 = np.asarray(h0, dtype=float).reshape(-1)
    hb = np.asarray(hb, dtype=float).reshape(-1, 3)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    scale = float(np.max(upper - lower))
    tol = 1e-12 * scale
    tiny = 1e-14 * scale**3
    m = len(normals)
    faces = []  # per family: the unit normals and their lengths of the faces of its slabs
    for k in range(m):
        up, up_l = _unit(normals[k] - hb[k])  # upper face: up . x <= (c_j + h0) / up_l
        lo, lo_l = _unit(-normals[k] - hb[k])  # lower face: lo . x <= (h0 - c_j) / lo_l
        faces.append((up, up_l, lo, lo_l))
    pieces, phase, cell = [], [], []

    def split(poly, k):
        if k == m:
            pieces.append(poly)
            phase.append(0)
            cell.append(0)
            return
        n, c0, d, a = normals[k], offsets[k], spacings[k], h0[k]
        up, up_l, lo, lo_l = faces[k]
        verts = poly[0]
        s = verts @ n - c0
        reach = max(float(np.max(a + verts @ hb[k])), 0.0)
        j0 = math.floor((float(s.min()) - reach) / d) - 1
        j1 = math.ceil((float(s.max()) + reach) / d) + 1
        for j in range(j0, j1 + 1):
            cj = c0 + j * d
            if plates:  # the slab of the plate j, within half a spacing of its plane
                p = _clip(poly, up, (cj + a) / up_l, k, tol)
                p = _clip(p, lo, (a - cj) / lo_l, k, tol)
                p = _clip(p, n, cj + 0.5 * d, MIDDLE, tol)
                p = _clip(p, -n, 0.5 * d - cj, MIDDLE, tol)
                if _solid(p, tiny):
                    pieces.append(p)
                    phase.append(1)
                    cell.append(1 + k)
            # the strip between the plates j and j + 1
            q = _clip(poly, -up, -(cj + a) / up_l, k, tol)
            q = _clip(q, -lo, (cj + d - a) / lo_l, k, tol)
            if _solid(q, tiny):
                split(q, k + 1)

    split(box_polyhedron(lower, upper), 0)
    return pieces, np.asarray(phase, dtype=np.int64), np.asarray(cell, dtype=np.int64)


def void_measures(pieces) -> tuple[float, float]:
    """The volume of convex pieces and the area of their faces that are faces of plates
    (labelled by their family: not those of the box)."""
    volume = area = 0.0
    for v, o, lab, nrm, pln in pieces:
        volume += polyhedron_volume(v, o, nrm, pln)
        for f in range(len(o) - 1):
            if lab[f] >= 0:
                area += polygon_area_3d(v[o[f] : o[f + 1]])
    return volume, area


def _cell_planes(families: tuple[str, ...], thicknesses) -> tuple[np.ndarray, ...]:
    """The families of parallel planes of a lattice of unit cell anchored at the origin:
    normals, offsets, spacings, half-thicknesses and the family of plates of each."""
    normals, spacings, h0, kind = [], [], [], []
    for i, (name, t) in enumerate(zip(families, thicknesses, strict=True)):
        n, d = family_planes(name)
        normals.append(n)
        spacings += [d] * len(n)
        h0 += [0.5 * float(t)] * len(n)
        kind += [i] * len(n)
    normals = np.vstack(normals)
    m = len(normals)
    return (normals, np.zeros(m), np.asarray(spacings), np.asarray(h0), np.zeros((m, 3)),
            np.asarray(kind, dtype=np.int64))  # fmt: skip


@lru_cache(maxsize=1024)
def cell_measures(families: tuple[str, ...], thicknesses: tuple[float, ...]) -> tuple[float, float]:
    """The relative density and the specific surface (per cell edge) of a plate lattice of
    unit cell, its families of plates of the given thicknesses (in cell edges), exact: the
    volume and the area of the faces of its void cells in a cell."""
    if len(thicknesses) != len(families):
        raise ValueError("one thickness per family of plates")
    normals, offsets, spacings, h0, hb, _ = _cell_planes(families, thicknesses)
    voids, _, _ = slab_pieces(normals, offsets, spacings, h0, hb, np.zeros(3), np.ones(3),
                              plates=False)  # fmt: skip
    volume, area = void_measures(voids)
    return 1.0 - volume, area


def full_scale(families: tuple[str, ...], ratios: tuple[float, ...]) -> float:
    """The thickness of the first family (in cell edges) at which plates in the ratios of
    thickness ``ratios`` fill the cell (the voids vanish): at most the thinnest spacing
    over its ratio, where the plates of that family fill space."""
    return min(FAMILIES[n][1] / r for n, r in zip(families, ratios, strict=True))


@lru_cache(maxsize=256)
def solved_thickness(families: tuple[str, ...], ratios: tuple[float, ...], target: float) -> float:
    """The thickness of the first family (in cell edges) of plates in the ratios of
    thickness ``ratios`` whose relative density is ``target`` (exact: a root of
    :func:`cell_measures`, increasing with the thickness)."""
    top = full_scale(families, ratios)

    def excess(s):
        return cell_measures(families, tuple(float(s * r) for r in ratios))[0] - target

    return float(optimize.brentq(excess, 0.0, top, xtol=1e-14, rtol=4.0 * np.finfo(float).eps))


# -- stiffness at low density ---------------------------------------------------------------

#: Index pairs of the Voigt order 11, 22, 33, 23, 31, 12
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


def plane_stress_stiffness(normal, young: float = 1.0, poisson: float = 0.3) -> np.ndarray:
    """The stiffness of a membrane of normal ``n`` per unit volume fraction (6 x 6, Voigt
    order 11 22 33 23 31 12 with engineering shears): the isotropic solid in plane stress in
    the plane normal to ``n``, ``C_ijkl = E / (1 - nu^2) [nu P_ij P_kl + (1 - nu) / 2 (P_ik
    P_jl + P_il P_jk)]``, ``P = I - n n``. It carries the strains of its plane only."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    p = np.eye(3) - np.outer(n, n)
    nu = float(poisson)
    e = float(young) / (1.0 - nu**2)
    c = np.empty((6, 6))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            shear = p[i, k] * p[j, l] + p[i, l] * p[j, k]
            c[a, b] = e * (nu * p[i, j] * p[k, l] + 0.5 * (1.0 - nu) * shear)
    return c


def membrane_stiffness(normals, fractions, young: float = 1.0, poisson: float = 0.3):
    """The stiffness of plates at low density (6 x 6, Voigt, engineering shears): the sum of
    the plane-stress stiffnesses of their families of parallel planes (rows of ``normals``)
    weighted by their volume fractions, each family carrying the macroscopic strain of its
    planes (the first order in the thickness: the affine strain of the membranes, which the
    junctions and the bending of the plates correct at the next order)."""
    normals = np.asarray(normals, dtype=float).reshape(-1, 3)
    fractions = np.broadcast_to(np.asarray(fractions, dtype=float), (len(normals),))
    out = np.zeros((6, 6))
    for n, f in zip(normals, fractions, strict=True):
        out += f * plane_stress_stiffness(n, young, poisson)
    return out


# -- the realizations -----------------------------------------------------------------------


@register_kind
class PlateLatticeStructure(Microstructure):
    """A plate lattice in a box: the slabs (phase 1) of families of parallel planes
    ``n_k . x = c_k + j d_k`` of half-thicknesses ``h0_k + hb_k . x`` (uniform when ``hb``
    vanishes, graded along an axis otherwise), the voids between them (phase 0)."""

    kind = "plate_lattice"
    pointwise = True

    def __init__(self, domain: Domain, normals, offsets, spacings, h0, hb, family,
                 families: tuple[str, ...], cell_size: float, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.normals = np.ascontiguousarray(np.asarray(normals, dtype=float).reshape(-1, 3))
        self.offsets = np.ascontiguousarray(np.asarray(offsets, dtype=float).reshape(-1))
        self.spacings = np.ascontiguousarray(np.asarray(spacings, dtype=float).reshape(-1))
        self.h0 = np.ascontiguousarray(np.asarray(h0, dtype=float).reshape(-1))
        self.hb = np.ascontiguousarray(np.asarray(hb, dtype=float).reshape(-1, 3))
        self.family = np.asarray(family, dtype=np.int64).reshape(-1)
        self.families = tuple(families)
        self.cell_size = float(cell_size)
        self._fraction: float | None = None

    @property
    def graded(self) -> bool:
        return bool(np.any(self.hb != 0.0))

    @property
    def thicknesses(self) -> np.ndarray:
        """The thickness of the plates of each family (at the centre of the box when they
        are graded)."""
        h = self.h0 + self.hb @ self.domain.center
        return np.array([2.0 * h[self.family == i][0] for i in range(len(self.families))])

    # -- the implicit function -------------------------------------------------------------

    def field(self, points) -> np.ndarray:
        """Negative in the plates, positive in the voids: the signed distance to the plates
        outside them, the depth in the deepest plate inside them (a lower bound of the
        distance to the voids near the junctions)."""
        pts = np.ascontiguousarray(np.asarray(points, dtype=float).reshape(-1, 3))
        return _plates_field(pts, self.normals, self.offsets, self.spacings, self.h0, self.hb)

    @property
    def lipschitz(self) -> float:
        """1 for uniform plates; graded ones add the slope of their half-thickness."""
        return 1.0 + float(np.linalg.norm(self.hb, axis=1).max(initial=0.0))

    def contains(self, points) -> np.ndarray:
        return self.field(points) < 0.0

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """:meth:`field` at the points: exact outside the plates and in them away from the
        junctions (it is not clipped: ``reach`` does not change it)."""
        return self.field(points)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        meta = self.image_metadata()
        if ss == 1:
            data = _slabs(grid, 1, lambda p: (self.field(p) < 0).astype(np.uint8), np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=meta)
        data = _slabs(grid, ss, lambda p: self.field(p) < 0, np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=meta)

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """:meth:`field` at the centres of the voxels."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = _slabs(grid, 1, lambda p: self.field(p).astype(np.float32), np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    # -- the exact pieces ------------------------------------------------------------------

    def convex_pieces(self) -> tuple[list[tuple], np.ndarray, np.ndarray]:
        """The convex pieces that partition the box (:func:`slab_pieces`): the voids (phase 0,
        cell 0) and the panels of the plates (phase 1, cell ``1 +`` the index of their family
        of parallel planes), for the exact meshes of
        :func:`morphogen.mesh.exact.polyhedral_mesh`."""
        return slab_pieces(self.normals, self.offsets, self.spacings, self.h0, self.hb,
                           self.domain.lower, self.domain.upper)  # fmt: skip

    @property
    def whole_cells(self) -> bool:
        """Whether the box holds whole cells of a lattice of uniform plates along its axes
        (shifted or not): its density is then that of a cell."""
        if self.graded:
            return False
        canonical = np.vstack([family_planes(name)[0] for name in self.families])
        if canonical.shape != self.normals.shape or not np.allclose(canonical, self.normals,
                                                                    atol=1e-12):  # fmt: skip
            return False
        ratio = self.domain.lengths / self.cell_size
        return bool(np.all(np.abs(ratio - np.rint(ratio)) <= 1e-9 * np.maximum(ratio, 1.0)))

    @property
    def volume_fraction(self) -> float:
        """The fraction of the box in the plates, exact: that of a cell (:func:`cell_measures`)
        when the box holds whole cells (:attr:`whole_cells`), else one less the volume of the
        voids of the box (:func:`slab_pieces`) over its volume (about 0.02 s per cell for the
        three families)."""
        if self._fraction is None:
            if self.whole_cells:
                t = tuple(float(v) / self.cell_size for v in self.thicknesses)
                self._fraction = cell_measures(self.families, t)[0]
            else:
                voids, _, _ = slab_pieces(self.normals, self.offsets, self.spacings, self.h0,
                                          self.hb, self.domain.lower, self.domain.upper,
                                          plates=False)  # fmt: skip
                self._fraction = 1.0 - void_measures(voids)[0] / self.domain.volume
        return self._fraction

    def summary(self) -> dict:
        """The families, the cells of the box, the thicknesses of the plates and the exact
        relative density of the box (of a box of whole cells, or of at most 64 cells)."""
        cells = self.domain.lengths / self.cell_size
        out = {"families": "+".join(self.families), "cells": "x".join(f"{c:g}" for c in cells)}
        for name, t in zip(self.families, self.thicknesses, strict=True):
            out[f"plate_thickness_{name}"] = float(t)
        if self.whole_cells or float(np.prod(cells)) <= 64:
            out["volume_fraction"] = self.volume_fraction
        return out

    def _geometry(self) -> dict:
        return {
            "families": list(self.families),
            "cell_size": self.cell_size,
            "normals": self.normals.tolist(),
            "offsets": self.offsets.tolist(),
            "spacings": self.spacings.tolist(),
            "half_thickness": self.h0.tolist(),
            "half_thickness_slope": self.hb.tolist(),
            "family": self.family.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, geometry["normals"], geometry["offsets"], geometry["spacings"],
                   geometry["half_thickness"], geometry["half_thickness_slope"],
                   geometry["family"], tuple(geometry["families"]), geometry["cell_size"],
                   **kwargs)  # fmt: skip


# -- the model ------------------------------------------------------------------------------


@register
@anisotropic
@dataclass(frozen=True)
class PlateLattice(Model):
    """Plate lattice: closed cells walled by plates on the closest-packed planes of the cubic
    lattices, the stiffest isotropic architectures at low density.

    Families of plates (``cell``): ``cubic`` (the {100} planes: the faces of cubic cells),
    ``bcc`` (the {110} planes: the faces of the Delaunay tetrahedra of the bcc lattice) and
    ``fcc`` (the {111} planes: the faces of the tetrahedra and octahedra of the octet truss,
    the octet plates of Berger et al. 2017), or several joined by ``+`` (``cubic+fcc``,
    ``cubic+bcc``, ``cubic+bcc+fcc``...), as the plate lattices of Tancogne-Dejean et al.
    (2018). Every plate is an infinite slab about its plane through the nodes of the cubic
    lattice: the plates cross at their junctions and close every cell. Give the
    ``plate_thickness`` (one value for every family, or one per family in the order of
    ``cell``) or the target relative density ``volume_fraction`` (exact: the thickness is
    solved, the ratios of thickness of a list kept). ``isotropic``: the plates of
    ``cubic+bcc`` or ``cubic+fcc`` in the ratio of thickness of an isotropic stiffness at low
    density (``sqrt 2`` and ``3 sqrt 3 / 8`` times the cubic plates), which reaches the
    Hashin–Shtrikman upper bounds; the thickness given is then that of the cubic plates.

    The lattice goes through the origin (``offset``: its translation, in cells: ``[0.5, 0.5,
    0.5]`` puts the centres of the cubic cells at the corners of the box). In non-periodic
    domains it may be turned (``rotation``: Bunge angles of its axes in those of the sample;
    it is then anchored at the centre of the domain) and graded (``thickness_gradient``: the
    thicknesses at the lower and upper faces of the domain along ``gradient_axis``, of the
    first family of ``cell``, the others in their ratio: plates of a thickness that varies
    linearly in space).

    The theory gives the exact relative density and specific surface (the void cells), the
    first-order density (the plates without their junctions) and the thicknesses;
    :meth:`membrane_stiffness` the stiffness at low density, the membranes in plane stress.
    The realizations are meshed exactly from their convex pieces (voids and panels of
    plates), at any thickness.
    """

    name = "plate_lattice"
    family = "Lattices, foams and TPMS"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "plates"}
    count_label = "unit cells"

    cell: str = param(
        "cubic+fcc",
        doc="Families of plates: cubic ({100}), bcc ({110}), fcc ({111}: the octet plates), "
        "or several joined by + (cubic+fcc, cubic+bcc...)",
        kind="str",
    )
    cell_size: float = param(1.0, doc="Edge of the cubic unit cell", unit="length")
    plate_thickness: float | tuple | None = param(
        None,
        doc="Thickness of the plates: one value, or one per family of cell (with "
        "volume_fraction, their ratios)",
        kind="vector",
        unit="length",
    )
    volume_fraction: float | None = param(
        None, doc="Target relative density (exact: the thickness is solved)", kind="fraction"
    )
    isotropic: bool = param(
        False,
        doc="cubic+bcc or cubic+fcc: the plates in the ratio of thickness of an isotropic "
        "stiffness at low density (the thickness given: that of the cubic plates)",
        kind="bool",
    )
    offset: tuple[float, ...] | None = param(
        None, doc="Translation of the lattice, in cells (three values)", kind="floats"
    )
    rotation: tuple[float, ...] | None = param(
        None,
        doc="Bunge angles (degrees) of the axes of the lattice in those of the sample "
        "(non-periodic domains)",
        kind="floats",
    )
    thickness_gradient: tuple[float, ...] | None = param(
        None,
        doc="Thicknesses of the first family at the lower and upper faces of the domain along "
        "gradient_axis: a graded lattice (non-periodic domains)",
        kind="floats",
        unit="length",
    )
    gradient_axis: int = param(0, doc="Axis of the gradient of thickness: 0, 1 or 2", kind="int")
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        families = parse_cell(self.cell)
        check_positive(self.cell_size, "cell_size")
        if self.offset is not None and len(self.offset) != 3:
            raise ValueError("offset: three values, in cells")
        if self.rotation is not None and len(self.rotation) != 3:
            raise ValueError("rotation: three Bunge angles (degrees)")
        if self.gradient_axis not in (0, 1, 2):
            raise ValueError("gradient_axis: 0, 1 or 2")
        if self.isotropic and (len(families) != 2 or "cubic" not in families):
            raise ValueError(
                f"isotropic: a mixture of cubic plates with bcc or fcc plates (cubic+bcc, "
                f"cubic+fcc), not {self.cell!r}"
            )
        given = self.plate_thickness
        listed = given is not None and np.ndim(given) > 0
        if listed:
            if len(given) not in (1, len(families)):
                raise ValueError(
                    f"plate_thickness: one value, or one per family of {self.cell!r} "
                    f"({len(families)}), got {list(given)}"
                )
            if self.isotropic and len(given) > 1:
                raise ValueError("isotropic: the thickness of the cubic plates, one value")
            for t in given:
                check_positive(t, "plate_thickness")
        if self.thickness_gradient is not None:
            if len(self.thickness_gradient) != 2:
                raise ValueError("thickness_gradient: the thicknesses at the lower and upper faces")
            if given is not None or self.volume_fraction is not None:
                raise ValueError(
                    "give the thickness_gradient, or the plate_thickness or volume_fraction"
                )
            for t in self.thickness_gradient:
                check_positive(t, "thickness_gradient")
                self._check_fills(t)
            return
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
            if given is not None and (not listed or len(given) == 1):
                raise ValueError(
                    "give exactly one of 'plate_thickness' and 'volume_fraction', not both: "
                    "they set the same quantity in two ways (a list of thicknesses, one per "
                    "family, may give their ratios)"
                )
            return
        if given is None:
            raise ValueError(
                "give exactly one of 'plate_thickness' and 'volume_fraction' (neither is given)"
            )
        if not listed:
            check_positive(given, "plate_thickness")
        self._check_fills(self.thicknesses[0])

    def _check_fills(self, first: float) -> None:
        """Raise when plates whose first family is ``first`` thick fill the cell."""
        ratios = self.ratios
        scale = float(first) / self.cell_size
        top = full_scale(self.families, ratios)
        fraction = 1.0 if scale >= top else cell_measures(
            self.families, tuple(scale * r for r in ratios))[0]  # fmt: skip
        if fraction >= 1.0 - 1e-12:
            raise ValueError(
                f"plate_thickness: the plates fill the cell (less than {top * self.cell_size:.4g} "
                f"for the first family of {self.cell!r})"
            )

    # -- the families and their thicknesses ------------------------------------------------

    @property
    def families(self) -> tuple[str, ...]:
        """The families of plates of the cell, in its order."""
        return parse_cell(self.cell)

    @property
    def ratios(self) -> tuple[float, ...]:
        """The thicknesses of the families over that of the first one."""
        families = self.families
        if self.isotropic:
            other = next(n for n in families if n != "cubic")
            r = isotropic_ratio(other)
            return (1.0, r) if families[0] == "cubic" else (1.0, 1.0 / r)
        given = self.plate_thickness
        if given is not None and np.ndim(given) > 0 and len(given) == len(families):
            return tuple(float(t) / float(given[0]) for t in given)
        return (1.0,) * len(families)

    @property
    def thicknesses(self) -> tuple[float, ...]:
        """The thickness of the plates of each family (solved from the volume fraction if
        needed; those of the middle of the gradient of a graded lattice)."""
        ratios = self.ratios
        families = self.families
        if self.thickness_gradient is not None:
            first = 0.5 * (self.thickness_gradient[0] + self.thickness_gradient[1])
        elif self.volume_fraction is not None:
            first = solved_thickness(families, ratios, float(self.volume_fraction)) * self.cell_size
        else:
            given = self.plate_thickness
            first = float(given[0]) if np.ndim(given) > 0 else float(given)
            if self.isotropic and families[0] != "cubic":  # the thickness of the cubic plates
                first /= ratios[1]
        return tuple(first * r for r in ratios)

    @property
    def plate_fractions(self) -> tuple[float, ...]:
        """The first-order volume fraction of each family: the area of its mid-planes per
        unit volume times its thickness (the junctions counted in every plate that crosses
        them)."""
        return tuple(MIDPLANE_DENSITY[n] * t / self.cell_size
                     for n, t in zip(self.families, self.thicknesses, strict=True))  # fmt: skip

    def _frame(self, domain: Domain) -> tuple[np.ndarray, np.ndarray]:
        """The rotation ``g`` of the lattice (lattice = g sample) and the point of the sample
        at its origin."""
        offset = np.zeros(3) if self.offset is None else np.asarray(self.offset, dtype=float)
        if self.rotation is None:
            return np.eye(3), offset * self.cell_size
        from morphogen.orientations import euler_to_matrix

        g = euler_to_matrix(np.asarray(self.rotation, dtype=float))[0]
        return g, domain.center + (offset * self.cell_size) @ g

    def planes(self, domain: Domain) -> tuple[np.ndarray, ...]:
        """The families of parallel planes of the lattice in the axes of the sample: their
        unit normals, offsets ``c`` (the planes ``n . x = c + j d``), spacings ``d``,
        half-thicknesses ``h0 + hb . x`` and the family of plates of each."""
        g, origin = self._frame(domain)
        a = self.cell_size
        ratios = self.ratios
        if self.thickness_gradient is not None:
            axis = self.gradient_axis
            t0, t1 = (float(t) for t in self.thickness_gradient)
            slope = (t1 - t0) / float(domain.lengths[axis])
            first = t0 - slope * float(domain.lower[axis])
        else:
            first, slope = self.thicknesses[0], 0.0
        normals, offsets, spacings, h0, hb, kind = [], [], [], [], [], []
        for i, (name, r) in enumerate(zip(self.families, ratios, strict=True)):
            n_lattice, d = family_planes(name)
            for n in n_lattice @ g:  # the normals in the sample: g^T n
                normals.append(n)
                offsets.append(float(n @ origin))
                spacings.append(d * a)
                h0.append(0.5 * r * first)
                b = np.zeros(3)
                if slope:
                    b[self.gradient_axis] = 0.5 * r * slope
                hb.append(b)
                kind.append(i)
        return (np.asarray(normals), np.asarray(offsets), np.asarray(spacings),
                np.asarray(h0), np.asarray(hb), np.asarray(kind, dtype=np.int64))  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None) -> PlateLatticeStructure:
        _, seed_info = make_rng(seed)
        self._check_domain(domain)
        if domain.periodic:
            if self.rotation is not None or self.thickness_gradient is not None:
                raise ValueError(
                    "plate_lattice: rotated and graded lattices need a non-periodic domain"
                )
            ratio = domain.lengths / self.cell_size
            if np.any(np.abs(ratio - np.rint(ratio)) > 1e-6 * np.maximum(ratio, 1.0)):
                raise ValueError(
                    "plate_lattice: a periodic domain must contain a whole number of cells "
                    f"(domain {domain.size}, cell {self.cell_size:g})"
                )
        normals, offsets, spacings, h0, hb, kind = self.planes(domain)
        return PlateLatticeStructure(domain, normals, offsets, spacings, h0, hb, kind,
                                     self.families, self.cell_size, model=self,
                                     seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """Number of unit cells in the domain."""
        return domain.volume / self.cell_size**3

    def membrane_stiffness(self, young: float = 1.0, poisson: float = 0.3) -> np.ndarray:
        """The stiffness of the lattice at low density (6 x 6, Voigt order 11 22 33 23 31 12,
        engineering shears; in the units of ``young``): the plates in plane stress, each
        family of parallel planes carrying the macroscopic strain of its planes, weighted by
        its first-order volume fraction (:func:`membrane_stiffness`), in the axes of the
        sample (turned, mapped by the anisotropy); a graded lattice at the thicknesses of the
        middle of its gradient. Its bulk modulus is the upper Hashin–Shtrikman bound of the
        first order, ``2 E f / (9 (1 - nu))``, for every lattice."""
        domain = Domain.cube(self.cell_size, periodic=False)
        normals, _, spacings, _, _, kind = self.planes(domain)
        thick = np.asarray(self.thicknesses)[kind]
        if self.anisotropy is not None and not self.anisotropy.is_identity:
            mapped = normals @ np.linalg.inv(self.anisotropy.matrix)  # rows: A^-T n
            normals = mapped / np.linalg.norm(mapped, axis=1, keepdims=True)
        return membrane_stiffness(normals, thick / spacings, young, poisson)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        families = self.families
        if self.thickness_gradient is not None:
            # the local density along the gradient, averaged (Gauss-Legendre)
            x, w = np.polynomial.legendre.leggauss(6)
            ratios = self.ratios
            t0, t1 = (t / self.cell_size for t in self.thickness_gradient)

            def local(t):
                return cell_measures(families, tuple(float(t * r) for r in ratios))[0]

            along = [local(t0 + (t1 - t0) * (1 + xi) / 2) for xi in x]
            return {
                "volume_fraction": float(np.dot(w, along) / 2.0),
                "volume_fraction_lower": local(t0),
                "volume_fraction_upper": local(t1),
            }
        thick = self.thicknesses
        fraction, surface = cell_measures(families, tuple(t / self.cell_size for t in thick))
        out = {f"plate_thickness_{n}": float(t) for n, t in zip(families, thick, strict=True)}
        out.update({
            "volume_fraction": fraction,
            "specific_surface": surface / self.cell_size,
            "volume_fraction_first_order": float(sum(self.plate_fractions)),
        })  # fmt: skip
        return out
