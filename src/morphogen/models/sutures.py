"""Sutures: interdigitated seams of soft collagen between bony plates.

The bones of the skull and the plates of the turtle shell meet at sutures: their edges
interdigitate and a seam of unmineralized collagen fibres, some tens of micrometres
thick, joins them. The seam lets the plates move under small loads; when they move
further, the teeth of the two plates press on each other and the joint stiffens (Krauss
et al. 2009; Dunlop, Weinkamer and Fratzl 2011). In the carapace of the red-eared slider
turtle the suture zigzags 800 to 1500 um deep, in segments 150 to 800 um long that run at
35 to 45 degrees to the normal of the shell, its unmineralized zone 50 to 80 um wide; the
collagen fibres cross it obliquely, and the mineral content of the bone rises away from it
(Krauss et al. 2009, whose model takes pitches of 230 and 400 um for depths of 1400 and
1000 um). Sutures loaded in compression are interdigitated, those loaded in tension
flatter (Krauss et al. 2009, citing studies of the skull); the turtle suture is an
interface that lets a stiff material deform (Weinkamer et al. 2013).

The model is a family of such interfaces. In the plane of its cross-section (``x`` along
the suture line, ``y`` across it), the interface follows a periodic waveform of
wavelength ``lambda`` and amplitude ``A`` (half its peak-to-peak height, ``-A <= y <=
A``):

* ``triangle``: a zigzag, flanks at the angle ``beta = atan(4 A / lambda)`` to the line;
* ``trapezoid``: flat tips, each a fraction ``p`` (``plateau``) of a half wavelength;
* ``sine``: ``y = A cos(2 pi x / lambda)``;
* ``jigsaw``: interlocking tabs, a head of radius ``R`` on a neck, alternately on either
  side of the line (as the jigsaw interfaces engraved in glass reviewed by Libonati and
  Buehler 2017);
* ``hierarchical``: self-similar teeth (after Li, Ortiz and Boyce 2012): each straight
  piece of the zigzag, from a zero of the wave to an extremum, carries ``teeth`` teeth of
  the next order with the same ratio of height to base (the same tip angle), the teeth
  next to the corners of the order above on their convex side, over ``orders`` orders.

The seam is the set of the points closer than ``w / 2`` to the waveform (``w``: its
thickness, normal to the waveform), the bone of the plates the rest; the bone within
``w / 2 + g`` of the waveform may be split into ``gradient_steps`` bands of their own
phases (the peri-sutural gradient of mineral). The waveform is extruded along ``axis``
(the thickness of the plates), or along a direction inclined by ``inclination`` from it
toward the normal axis: the cross-section is then normal to the extrusion and its trace
on a face of the plates stretched by ``1 / cos(inclination)`` across the line. Sutures
repeat at the distance ``spacing`` across the line (the width of the plates). The
distance of a point to the waveform is exact: closed forms for the segments and the
circular arcs, Newton's iterations from a scan for the cosine.

The collagen fibres of the seam cross it at ``fiber_angle`` to the local normal of the
waveform: the seam is split into pieces along the waveform, each its own label whose
orientation (Bunge angles) turns the third axis of a crystal along its fibres, so that a
transversely isotropic seam (``Material.hexagonal``) follows them.

Closed forms (per wavelength, per unit length along the extrusion): the arc length ``l``
of the waveform, ``2 sqrt((lambda/2)^2 + (2A)^2)`` for the zigzag, ``2 p lambda / 2 +
2 sqrt(((1 - p) lambda / 2)^2 + (2 A)^2)`` for the trapezoid, ``(2 lambda / pi) sqrt(1 +
a^2) E(a^2 / (1 + a^2))`` for the cosine (``a = 2 pi A / lambda``, ``E`` the complete
elliptic integral of the second kind); the area of the seam ``w l + (w^2 / 4) sum_c
(phi_c / 2 - tan(phi_c / 2))`` over the corners of turning angle ``phi_c`` (the strips of
two straight pieces overlap on the inner side of a corner and leave a sector on the
outer side); its volume fraction that area over ``lambda`` times the spacing of the
sutures normal to their mean plane. The deflection at which the teeth lock in three-point
bending is that of Krauss et al. (2009): :func:`locking_deflection`. The compliance of the
plates and their sutures for thin seams: :meth:`SutureStructure.interface_compliance`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np
from scipy.special import ellipe

from morphogen._jit import njit, prange
from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.orientations import matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

WAVEFORMS = ("triangle", "trapezoid", "sine", "jigsaw", "hierarchical")
BONE, SEAM = 0, 1

#: Points per evaluation of the distances (bounds the memory of large grids)
_CHUNK = 1 << 17
#: Samples per wavelength of the scan that starts the iterations on the cosine
_SCAN = 64
#: Pieces of the seam (labels) per wavelength of a cosine, and per quarter turn of an arc
_COSINE_PIECES = 16
_ARC_PIECE = 0.5 * math.pi / 4.0


# ----------------------------------------------------------------------------------
# Distances to a periodic profile


@njit(cache=True)
def _to_segment(qx, qy, x0, y0, x1, y1):
    """Distance of a point to a segment, the parameter of its foot and the foot."""
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    t = 0.0
    if l2 > 0.0:
        t = ((qx - x0) * dx + (qy - y0) * dy) / l2
        t = min(1.0, max(0.0, t))
    fx, fy = x0 + t * dx, y0 + t * dy
    return math.hypot(qx - fx, qy - fy), t, fx, fy


@njit(cache=True)
def _to_arc(qx, qy, cx, cy, r, a0, sweep):
    """Distance of a point to a circular arc (from the angle ``a0`` over ``sweep``,
    counterclockwise when positive), the parameter of its foot and the foot."""
    two_pi = 2.0 * math.pi
    vx, vy = qx - cx, qy - cy
    ang = math.atan2(vy, vx)
    span = abs(sweep)
    rel = (ang - a0) % two_pi if sweep >= 0.0 else (a0 - ang) % two_pi
    if rel <= span:
        rho = math.hypot(vx, vy)
        if rho > 0.0:
            return abs(rho - r), rel / span, cx + r * vx / rho, cy + r * vy / rho
        return r, 0.0, cx + r * math.cos(a0), cy + r * math.sin(a0)
    sx, sy = cx + r * math.cos(a0), cy + r * math.sin(a0)
    ex, ey = cx + r * math.cos(a0 + sweep), cy + r * math.sin(a0 + sweep)
    ds, de = math.hypot(qx - sx, qy - sy), math.hypot(qx - ex, qy - ey)
    if ds <= de:
        return ds, 0.0, sx, sy
    return de, 1.0, ex, ey


@njit(cache=True)
def _to_cosine(sr, yi, lam, amp, reach):
    """Distance of a point to the cosine ``y = amp cos(2 pi x / lam)``, the position of
    its foot in its period (in periods) and its side (+1 above): the two lowest local
    minima of the squared distance sampled over ``sr +- reach``, each refined by Newton's
    iterations safeguarded by bisection."""
    kk = 2.0 * math.pi / lam
    h = lam / _SCAN
    m = math.ceil(reach / h) + 1
    best1, best2 = np.inf, np.inf
    x1, x2 = sr, sr
    prev2, prev = np.inf, np.inf
    for j in range(-m - 1, m + 2):
        x = sr + j * h
        g = (x - sr) ** 2 + (amp * math.cos(kk * x) - yi) ** 2
        if j > -m and prev <= prev2 and prev <= g:  # a sampled local minimum at x - h
            if prev < best1:
                best2, x2 = best1, x1
                best1, x1 = prev, x - h
            elif prev < best2:
                best2, x2 = prev, x - h
        prev2, prev = prev, g
    best = np.inf
    foot = sr
    for c in range(2):
        if c == 1 and not best2 < np.inf:
            break
        x = x1 if c == 0 else x2
        lo, hi = x - h, x + h
        for _ in range(80):
            f = amp * math.cos(kk * x)
            f1 = -amp * kk * math.sin(kk * x)
            f2 = -amp * kk * kk * math.cos(kk * x)
            gp = (x - sr) + (f - yi) * f1
            gpp = 1.0 + f1 * f1 + (f - yi) * f2
            if gp > 0.0:
                hi = x
            else:
                lo = x
            xn = x - gp / gpp if gpp > 0.0 else 0.5 * (lo + hi)
            if not lo < xn < hi:
                xn = 0.5 * (lo + hi)
            done = abs(xn - x) <= 1e-15 * lam
            x = xn
            if done:
                break
        d = math.hypot(x - sr, amp * math.cos(kk * x) - yi)
        if d < best:
            best, foot = d, x
    gap = yi - amp * math.cos(kk * sr)
    side = 1 if gap > 0.0 else (-1 if gap < 0.0 else 0)
    return best, (foot / lam) % 1.0, side


@njit(cache=True)
def _to_primitives(sr, yi, lam, prim, nstart, nend, reach):
    """Distance of a point to the periodic curve of the primitives of a period, the
    primitive of its foot, the parameter of the foot along it and the side of the point."""
    kp = prim.shape[0]
    copies = math.ceil(reach / lam) + 1
    best = np.inf
    bp, bt, bfx, bfy, bc = 0, 0.0, 0.0, 0.0, 0
    for c in range(-copies, copies + 1):
        qx = sr - c * lam
        for p in range(kp):
            if prim[p, 0] == 0.0:
                d, t, fx, fy = _to_segment(qx, yi, prim[p, 1], prim[p, 2], prim[p, 3],
                                           prim[p, 4])  # fmt: skip
            else:
                d, t, fx, fy = _to_arc(qx, yi, prim[p, 1], prim[p, 2], prim[p, 3], prim[p, 4],
                                       prim[p, 5])  # fmt: skip
            if d < best:
                best, bp, bt, bfx, bfy, bc = d, p, t, fx, fy, c
    if best > reach:  # far from the curve: the side of its mean line
        return best, bp, bt, 1 if yi > 0.0 else -1
    if bt <= 0.0:  # a corner: the pseudonormal
        q = bp - 1 if bp > 0 else kp - 1
        nx, ny = nend[q, 0] + nstart[bp, 0], nend[q, 1] + nstart[bp, 1]
    elif bt >= 1.0:
        q = bp + 1 if bp < kp - 1 else 0
        nx, ny = nend[bp, 0] + nstart[q, 0], nend[bp, 1] + nstart[q, 1]
    elif prim[bp, 0] == 0.0:
        nx, ny = nstart[bp, 0], nstart[bp, 1]
    else:  # an arc: the radial direction, inward when counterclockwise
        sgn = -1.0 if prim[bp, 5] > 0.0 else 1.0
        nx = sgn * (bfx - prim[bp, 1]) / prim[bp, 3]
        ny = sgn * (bfy - prim[bp, 2]) / prim[bp, 3]
    dot = (sr - bc * lam - bfx) * nx + (yi - bfy) * ny
    return best, bp, bt, 1 if dot > 0.0 else (-1 if dot < 0.0 else 0)


@njit(parallel=True, cache=True)
def _profile_distance(s, y, lam, prim, nstart, nend, amp, reach, out_d, out_side, out_prim,
                      out_t):  # fmt: skip
    """Distances of the points ``(s, y)`` to a periodic curve of period ``lam`` along
    ``s``: the primitives of one period (rows of ``prim``: ``0, x0, y0, x1, y1`` for a
    segment, ``1, cx, cy, r, a0, sweep`` for an arc, in their order along the curve; their
    left normals at their ends ``nstart``, ``nend``), or the cosine ``y = amp cos(2 pi s /
    lam)`` when there are none. Exact within ``reach`` of the curve, at least ``reach``
    beyond. ``out_side``: +1 on the left of the curve (``y`` above it), -1 on its right,
    by the normal at the foot (the pseudonormal of a corner); ``out_prim`` and ``out_t``:
    the primitive of the foot and its parameter along it (the cosine: the position of the
    foot in its period, in periods)."""
    for i in prange(len(s)):
        sr = s[i] % lam
        if prim.shape[0] == 0:
            d, t, side = _to_cosine(sr, y[i], lam, amp, reach)
            out_d[i], out_t[i], out_side[i], out_prim[i] = d, t, side, -1
        else:
            d, p, t, side = _to_primitives(sr, y[i], lam, prim, nstart, nend, reach)
            out_d[i], out_t[i], out_side[i], out_prim[i] = d, t, side, p


class Profile:
    """One period of a periodic curve of the plane (``x`` along the suture line, of
    period ``wavelength``; ``y`` across it), made of segments and circular arcs in their
    order along the curve (``("segment", (x0, y0), (x1, y1))``, ``("arc", (cx, cy), r, a0,
    sweep)``, angles in radians, the sweep counterclockwise when positive), the points of
    its period within ``0 <= x <= wavelength``; or the cosine ``y = cosine cos(2 pi x /
    wavelength)``."""

    def __init__(self, wavelength: float, primitives=(), cosine: float = 0.0) -> None:
        self.wavelength = float(wavelength)
        self.cosine = float(cosine)
        rows, starts, ends, subs = [], [], [], []
        for p in primitives:
            if p[0] == "segment":
                (x0, y0), (x1, y1) = p[1], p[2]
                length = math.hypot(x1 - x0, y1 - y0)
                if length <= 1e-14 * self.wavelength:
                    continue
                normal = (-(y1 - y0) / length, (x1 - x0) / length)
                rows.append([0.0, x0, y0, x1, y1, 0.0])
                starts.append(normal)
                ends.append(normal)
                subs.append(1)
            elif p[0] == "arc":
                (cx, cy), r, a0, sweep = p[1], float(p[2]), float(p[3]), float(p[4])
                sgn = -1.0 if sweep > 0 else 1.0  # left normal: inward counterclockwise
                rows.append([1.0, cx, cy, r, a0, sweep])
                starts.append((sgn * math.cos(a0), sgn * math.sin(a0)))
                ends.append((sgn * math.cos(a0 + sweep), sgn * math.sin(a0 + sweep)))
                subs.append(max(1, math.ceil(abs(sweep) / _ARC_PIECE - 1e-9)))
            else:
                raise ValueError(f"profile: unknown primitive {p[0]!r}")
        if not rows and not self.cosine > 0:  # a flat line
            rows, starts, ends, subs = [[0.0, 0.0, 0.0, self.wavelength, 0.0, 0.0]], [
                (0.0, 1.0)], [(0.0, 1.0)], [1]  # fmt: skip
        self.prim = np.ascontiguousarray(np.array(rows, dtype=float).reshape(-1, 6))
        self.nstart = np.ascontiguousarray(np.array(starts, dtype=float).reshape(-1, 2))
        self.nend = np.ascontiguousarray(np.array(ends, dtype=float).reshape(-1, 2))
        self.subdivisions = np.array(subs, dtype=np.int64)
        self.first_piece = np.concatenate([[0], np.cumsum(self.subdivisions)[:-1]]).astype(np.int64)

    @property
    def is_cosine(self) -> bool:
        return len(self.prim) == 0

    @property
    def n_pieces(self) -> int:
        """Pieces of the curve per period (the labels of a seam)."""
        return _COSINE_PIECES if self.is_cosine else int(self.subdivisions.sum())

    # -- geometry ------------------------------------------------------------------------

    def _arc_points(self, row, n: int) -> np.ndarray:
        _, cx, cy, r, a0, sweep = row
        a = a0 + sweep * np.linspace(0.0, 1.0, n)
        return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])

    def points(self, n: int = 64) -> np.ndarray:
        """Points along one period of the curve (vertices, and ``n`` points per arc or per
        period of the cosine)."""
        lam = self.wavelength
        if self.is_cosine:
            x = np.linspace(0.0, lam, 8 * n + 1)
            return np.column_stack([x, self.cosine * np.cos(2 * np.pi * x / lam)])
        out = []
        for row in self.prim:
            if row[0] == 0.0:
                out.append(row[1:5].reshape(2, 2))
            else:
                out.append(self._arc_points(row, n))
        return np.vstack(out)

    @property
    def amplitude(self) -> float:
        """The largest ``|y|`` of the curve (exact: the ends of the primitives, and the
        tops and bottoms of the arcs that pass them)."""
        if self.is_cosine:
            return self.cosine
        seg = self.prim[self.prim[:, 0] == 0.0]
        out = float(np.abs(seg[:, [2, 4]]).max(initial=0.0))
        for _, _, cy, r, a0, sweep in self.prim[self.prim[:, 0] == 1.0]:
            ends = [a0, a0 + sweep]
            for top in (0.5 * math.pi, -0.5 * math.pi):
                rel = (top - a0) % (2 * math.pi) if sweep > 0 else (a0 - top) % (2 * math.pi)
                if rel <= abs(sweep):
                    ends.append(top)
            out = max(out, max(abs(cy + r * math.sin(a)) for a in ends))
        return out

    @property
    def length(self) -> float:
        """The arc length of one period: exact (segments, arcs, the cosine by the complete
        elliptic integral of the second kind)."""
        lam = self.wavelength
        if self.is_cosine:
            a = 2.0 * math.pi * self.cosine / lam
            m = a * a / (1.0 + a * a)
            return float(2.0 * lam / math.pi * math.sqrt(1.0 + a * a) * ellipe(m))
        seg = self.prim[:, 0] == 0.0
        d = self.prim[seg, 3:5] - self.prim[seg, 1:3]
        arcs = self.prim[~seg]
        return float(np.hypot(d[:, 0], d[:, 1]).sum() + np.sum(arcs[:, 3] * np.abs(arcs[:, 5])))

    def _tangents(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit tangents of the primitives at their starts and ends (the left normals
        turned back by a quarter turn)."""
        start = np.column_stack([self.nstart[:, 1], -self.nstart[:, 0]])
        end = np.column_stack([self.nend[:, 1], -self.nend[:, 0]])
        return start, end

    def corners(self) -> np.ndarray:
        """The turning angles (radians, in ``[0, pi]``) of the corners of one period: where
        a primitive ends and the next starts (the last and the first of the next period)."""
        if self.is_cosine:
            return np.zeros(0)
        start, end = self._tangents()
        cos = np.einsum("ij,ij->i", end, np.roll(start, -1, axis=0))
        return np.arccos(np.clip(cos, -1.0, 1.0))

    def seam_area(self, thickness: float) -> float:
        """The area of the points within ``thickness / 2`` of one period of the curve:
        ``w l`` corrected at each corner of turning angle ``phi`` by ``(w^2 / 4)(phi / 2 -
        tan(phi / 2))`` (the sector on the outer side less the overlap of the two strips on
        the inner side); exact while the seam is thinner than the radii of the arcs and of
        the cosine and does not reach other parts of the curve."""
        w = float(thickness)
        phi = self.corners()
        phi = phi[phi > 1e-12]
        return float(w * self.length + 0.25 * w * w * np.sum(0.5 * phi - np.tan(0.5 * phi)))

    def quadrature(self, n: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points along one period of the curve, their unit left normals and their weights
        (arc lengths): the segments by their midpoints (their normal is constant), the
        arcs by Gauss-Legendre points, the cosine by the rule of the trapezoids (exact to
        round-off for its periodic integrands)."""
        lam = self.wavelength
        if self.is_cosine:
            x = (np.arange(n) + 0.5) * lam / n
            k = 2.0 * np.pi / lam
            slope = -self.cosine * k * np.sin(k * x)
            ds = np.sqrt(1.0 + slope**2)
            normal = np.column_stack([-slope, np.ones(n)]) / ds[:, None]
            pts = np.column_stack([x, self.cosine * np.cos(k * x)])
            return pts, normal, ds * lam / n
        nodes, weights = np.polynomial.legendre.leggauss(16)
        pts, normals, w = [], [], []
        for p, row in enumerate(self.prim):
            if row[0] == 0.0:
                pts.append(0.5 * (row[1:3] + row[3:5]))
                normals.append(self.nstart[p])
                w.append(math.hypot(row[3] - row[1], row[4] - row[2]))
                continue
            _, cx, cy, r, a0, sweep = row
            a = a0 + sweep * 0.5 * (nodes + 1.0)
            sgn = -1.0 if sweep > 0 else 1.0
            u = np.column_stack([np.cos(a), np.sin(a)])
            pts.extend(np.array([cx, cy]) + r * u)
            normals.extend(sgn * u)
            w.extend(0.5 * weights * r * abs(sweep))
        return np.array(pts).reshape(-1, 2), np.array(normals).reshape(-1, 2), np.array(w)

    def piece_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """The unit left normal and tangent of the curve at the middle of each piece."""
        lam = self.wavelength
        if self.is_cosine:
            x = (np.arange(_COSINE_PIECES) + 0.5) * lam / _COSINE_PIECES
            k = 2.0 * np.pi / lam
            slope = -self.cosine * k * np.sin(k * x)
            tangent = np.column_stack([np.ones_like(x), slope])
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        else:
            tangent = []
            for p, row in enumerate(self.prim):
                m = int(self.subdivisions[p])
                if row[0] == 0.0:
                    d = row[3:5] - row[1:3]
                    tangent.extend([d / np.linalg.norm(d)] * m)
                    continue
                a = row[4] + row[5] * (np.arange(m) + 0.5) / m
                sgn = 1.0 if row[5] > 0 else -1.0
                tangent.extend(sgn * np.column_stack([-np.sin(a), np.cos(a)]))
            tangent = np.array(tangent).reshape(-1, 2)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        return normal, tangent

    def check_simple(self) -> None:
        """Raise if two segments of the curve that do not follow each other cross (the
        curve of a period and its neighbours)."""
        seg = self.prim[self.prim[:, 0] == 0.0][:, 1:5]
        k = len(seg)
        if k < 3 or len(seg) != len(self.prim):
            return
        lam = self.wavelength
        a = seg.reshape(k, 2, 2)
        b = np.concatenate([a + np.array([c * lam, 0.0]) for c in (-1, 0, 1)])  # (3k, 2, 2)
        idx = np.concatenate([np.arange(k) + c * k for c in (-1, 0, 1)])

        def orient(p, q, r):
            return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                           - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))  # fmt: skip

        p1, p2 = a[:, None, 0], a[:, None, 1]
        q1, q2 = b[None, :, 0], b[None, :, 1]
        cross = (orient(p1, p2, q1) * orient(p1, p2, q2) < 0) & (
            orient(q1, q2, p1) * orient(q1, q2, p2) < 0
        )
        near = np.abs(np.arange(k)[:, None] - idx[None, :]) <= 1
        if np.any(cross & ~near):
            raise ValueError("the waveform crosses itself: smaller teeth or a gentler slope")

    def distance(self, s, y, reach: float):
        """Distances of the points ``(s, y)`` to the curve (exact within ``reach``, at
        least ``reach`` beyond), their side (+1 above, -1 below) and the piece of the curve
        nearest to them."""
        s = np.ascontiguousarray(s, dtype=float)
        y = np.ascontiguousarray(y, dtype=float)
        n = len(s)
        d = np.empty(n)
        side = np.empty(n, dtype=np.int64)
        prim = np.empty(n, dtype=np.int64)
        t = np.empty(n)
        _profile_distance(s, y, self.wavelength, self.prim, self.nstart, self.nend,
                          self.cosine, float(reach), d, side, prim, t)  # fmt: skip
        if self.is_cosine:
            piece = np.minimum(_COSINE_PIECES - 1, (t * _COSINE_PIECES).astype(np.int64))
        else:
            sub = self.subdivisions[prim]
            piece = self.first_piece[prim] + np.minimum(sub - 1, (t * sub).astype(np.int64))
        return d, side, piece


def triangle_profile(wavelength: float, amplitude: float) -> Profile:
    """The zigzag from a peak to a valley and back, its flanks at ``atan(4 A / lambda)``."""
    lam, a = float(wavelength), float(amplitude)
    return Profile(lam, [("segment", (0.0, a), (0.5 * lam, -a)),
                         ("segment", (0.5 * lam, -a), (lam, a))])  # fmt: skip


def trapezoid_profile(wavelength: float, amplitude: float, plateau: float) -> Profile:
    """Flat tips over the fraction ``plateau`` of each half wavelength, straight flanks."""
    lam, a = float(wavelength), float(amplitude)
    top, run = 0.5 * plateau * lam, 0.5 * (1.0 - plateau) * lam
    v = [(0.0, a), (top, a), (top + run, -a), (2 * top + run, -a), (lam, a)]
    return Profile(lam, [("segment", v[i], v[i + 1]) for i in range(4)])


def jigsaw_profile(wavelength: float, amplitude: float, head: float, neck: float) -> Profile:
    """Interlocking tabs on a straight line: a circular head of radius ``R = head
    lambda`` on a neck ``2 neck R`` wide, its top at the amplitude, one tab up at a
    quarter of the wavelength and one down at three quarters."""
    lam, amp = float(wavelength), float(amplitude)
    r = head * lam
    a = neck * r
    c = amp - r
    root = math.sqrt(r * r - a * a)
    ya = c - root
    if not ya > 0:
        raise ValueError(
            "jigsaw: the heads must stand above the line on their necks (a larger "
            "amplitude, a smaller head or a wider neck)"
        )
    x1, x2 = 0.25 * lam, 0.75 * lam
    up_from, up_to = math.atan2(-root, -a), math.atan2(-root, a)
    up = -((up_from - up_to) % (2 * math.pi))  # clockwise over the top
    down_from, down_to = math.atan2(root, -a), math.atan2(root, a)
    down = (down_to - down_from) % (2 * math.pi)  # counterclockwise under the bottom
    return Profile(lam, [
        ("segment", (0.0, 0.0), (x1 - a, 0.0)),
        ("segment", (x1 - a, 0.0), (x1 - a, ya)),
        ("arc", (x1, c), r, up_from, up),
        ("segment", (x1 + a, ya), (x1 + a, 0.0)),
        ("segment", (x1 + a, 0.0), (x2 - a, 0.0)),
        ("segment", (x2 - a, 0.0), (x2 - a, -ya)),
        ("arc", (x2, -c), r, down_from, down),
        ("segment", (x2 + a, -ya), (x2 + a, 0.0)),
        ("segment", (x2 + a, 0.0), (lam, 0.0)),
    ])  # fmt: skip


def hierarchical_pieces(wavelength: float, amplitude: float, orders: int, teeth: int):
    """The straight pieces of the self-similar teeth, from a zero of the wave of their
    order to an extremum: ``(P, Q, end, side)``, ``end`` the end at the extremum (0: P, 1:
    Q), ``side`` the convex side there (+1: the left of the piece, -1: its right)."""
    lam, amp = float(wavelength), float(amplitude)
    ratio = 2.0 * amp / lam  # height of a tooth over its base (a half wavelength)
    v = np.array([(0.0, amp), (0.25 * lam, 0.0), (0.5 * lam, -amp), (0.75 * lam, 0.0),
                  (lam, amp)])  # fmt: skip
    pieces = [(v[0], v[1], 0, 1), (v[1], v[2], 1, -1), (v[2], v[3], 0, -1), (v[3], v[4], 1, 1)]
    for _ in range(int(orders) - 1):
        refined = []
        for p, q, end, side in pieces:
            length = float(np.linalg.norm(q - p))
            e = (q - p) / length
            nu = np.array([-e[1], e[0]])
            base = length / teeth
            height = ratio * base
            zero = p
            for k in range(teeth):
                sign = side * (-1) ** (k if end == 0 else teeth - 1 - k)
                apex = p + (k + 0.5) * base * e + sign * height * nu
                nxt = p + (k + 1) * base * e if k < teeth - 1 else q
                refined.append((zero, apex, 1, sign))
                refined.append((apex, nxt, 0, sign))
                zero = nxt
        pieces = refined
    return pieces


def hierarchical_profile(wavelength: float, amplitude: float, orders: int,
                         teeth: int) -> Profile:  # fmt: skip
    """The zigzag whose straight pieces carry self-similar teeth over ``orders`` orders."""
    pieces = hierarchical_pieces(wavelength, amplitude, orders, teeth)
    return Profile(wavelength, [("segment", tuple(p), tuple(q)) for p, q, _, _ in pieces])


def build_profile(waveform: str, wavelength: float, amplitude: float, *, plateau=0.5,
                  head_radius=0.15, neck_width=0.5, orders=2, teeth=2) -> Profile:  # fmt: skip
    """The profile of a waveform (:data:`WAVEFORMS`)."""
    if amplitude == 0.0 and waveform != "jigsaw":
        return Profile(wavelength)  # a straight seam
    if waveform == "triangle":
        return triangle_profile(wavelength, amplitude)
    if waveform == "trapezoid":
        return trapezoid_profile(wavelength, amplitude, plateau)
    if waveform == "sine":
        return Profile(wavelength, cosine=amplitude)
    if waveform == "jigsaw":
        return jigsaw_profile(wavelength, amplitude, head_radius, neck_width)
    if waveform == "hierarchical":
        return hierarchical_profile(wavelength, amplitude, orders, teeth)
    raise ValueError(f"waveform: one of {list(WAVEFORMS)}")


# ----------------------------------------------------------------------------------
# Locking of the teeth (Krauss et al. 2009)


def krauss_locking(pitch: float, depth: float, epsilon: float) -> dict[str, float]:
    """The angles of the model of the locking of the teeth of Krauss et al. (2009), Eqs. 1
    and 3, in degrees: the half tooth angle ``theta = atan(D / L) / 2``, the angle ``phi =
    atan(D / ((1 - epsilon) L))`` between the edges of two teeth that come into contact,
    and the rotation ``alpha = (phi - 2 theta) / 2`` of each side of the suture before
    they touch (``D``: the pitch, ``L``: the depth of the suture, ``w = epsilon D / 2`` its
    gap)."""
    check_positive(pitch, "pitch")
    check_positive(depth, "depth")
    if not 0.0 <= epsilon < 1.0:
        raise ValueError("epsilon: in [0, 1)")
    theta = 0.5 * math.atan(pitch / depth)
    phi = math.atan(pitch / ((1.0 - epsilon) * depth))
    alpha = 0.5 * (phi - 2.0 * theta)
    return {"theta": math.degrees(theta), "phi": math.degrees(phi), "alpha": math.degrees(alpha)}


def locking_deflection(pitch: float, depth: float, span: float, epsilon: float) -> float:
    """The deflection ``Delta = (T / 2) sin(alpha)`` at the middle of a beam in three-point
    bending (span ``T``) when the teeth of its suture come into contact (Krauss et al. 2009,
    Eq. 2): 70 um and 150 um for their two turtles (``D = 230 um, L = 1400 um`` and ``D =
    400 um, L = 1000 um``, ``T = 10 mm``, ``epsilon = 0.15``)."""
    check_positive(span, "span")
    alpha = math.radians(krauss_locking(pitch, depth, epsilon)["alpha"])
    return 0.5 * span * math.sin(alpha)


# ----------------------------------------------------------------------------------
# Thin seams: the compliance of the plates and their sutures


def _strain_of_jump(n: np.ndarray) -> np.ndarray:
    """The matrix ``N`` (6 x 3) of the strain ``sym(a x n)`` (Voigt order, engineering
    shears) of a vector ``a``; its transpose gives the traction ``sigma n``."""
    n1, n2, n3 = n
    return np.array([[n1, 0, 0], [0, n2, 0], [0, 0, n3], [0, n3, n2], [n3, 0, n1], [n2, n1, 0]],
                    dtype=float)  # fmt: skip


def _free_stresses(n: np.ndarray) -> np.ndarray:
    """A basis (6 x 3, Voigt stresses) of the stresses that leave no traction on the plane
    of normal ``n``: those in the plane."""
    helper = np.eye(3)[np.argmin(np.abs(n))]
    t1 = np.cross(n, helper)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)

    def voigt(a, b):
        m = 0.5 * (np.outer(a, b) + np.outer(b, a))
        return np.array([m[0, 0], m[1, 1], m[2, 2], m[1, 2], m[0, 2], m[0, 1]])

    return np.column_stack([voigt(t1, t1), voigt(t2, t2), voigt(t1, t2)])


def thin_seam_compliance(bone: np.ndarray, seams, normals, fractions, mean_normal,
                         thickness: float, spacing: float) -> dict[str, np.ndarray]:  # fmt: skip
    """The two closed forms of the compliance of plates of stiffness ``bone`` (6 x 6)
    joined by thin seams of thickness ``thickness``, one every ``spacing`` along the
    normal ``mean_normal`` of their mean plane: the pieces ``j`` of the seam, of normals
    ``normals[j]``, stiffnesses ``seams[j]`` and volume fractions ``fractions[j]``.

    * ``uniform_stress``: the bone at a uniform stress, the seam of each piece at the
      stress of a layer of its orientation (the same traction on it as the bone, its
      stresses in its plane free): the least complementary energy of these fields, an
      upper bound of the compliance (up to the corners of the seam, of order ``w^2``);
      for a compliant seam, the bone compliance plus that of each piece of the interface,
      ``w (n . C_s . n)^-1``, normal and shear, turned by its orientation;
    * ``uniform_jump``: the bone at a uniform strain, the two plates of each suture moved
      apart by one jump ``U`` over the whole seam (each piece strained by ``sym(U x n) /
      w``): the least energy of these fields, a lower bound of the compliance (as above).

    Both are exact for a flat seam (a laminate). The jumps of a waveform under the uniform
    stress differ from piece to piece: the true compliance lies between the two, near the
    first when the bone is compliant over a tooth compared with the seam (``E_b w / (E_s
    lambda)`` small), near the second when the seam is far more compliant."""
    cb = np.asarray(bone, dtype=float)
    sb = np.linalg.inv(cb)
    cs = [np.asarray(c, dtype=float) for c in seams]
    ss = [np.linalg.inv(c) for c in cs]
    f = np.asarray(fractions, dtype=float)
    ftot = float(f.sum())
    w = float(thickness)
    # -- uniform stress in the bone; the in-plane stresses tau_j of each piece free
    ts = [_free_stresses(np.asarray(n, dtype=float)) for n in normals]
    g = np.hstack([fj * t for fj, t in zip(f, ts, strict=True)])  # (6, 3m)
    ssum = sum(fj * s for fj, s in zip(f, ss, strict=True))
    hess = (1.0 - ftot) * g.T @ sb @ g + g.T @ ssum @ g
    lin = -(1.0 - ftot) * g.T @ sb - g.T @ ssum
    for j, (fj, t, s) in enumerate(zip(f, ts, ss, strict=True)):
        rows = slice(3 * j, 3 * j + 3)
        tst = t.T @ s
        hess[rows, rows] += fj * tst @ t
        cross = fj * tst @ g
        hess[rows, :] -= cross
        hess[:, rows] -= cross.T
        lin[rows, :] += fj * tst
    s_stress = (1.0 - ftot) * sb + ssum - lin.T @ np.linalg.solve(hess, lin)
    # -- uniform strain in the bone; one jump U over the seam
    mmat = _strain_of_jump(np.asarray(mean_normal, dtype=float)) / float(spacing)
    stiff = (1.0 - ftot) * mmat.T @ cb @ mmat
    coupling = -(1.0 - ftot) * mmat.T @ cb
    mean = (1.0 - ftot) * cb
    for fj, n, c in zip(f, normals, cs, strict=True):
        b = _strain_of_jump(np.asarray(n, dtype=float)) / w - mmat
        stiff += fj * b.T @ c @ b
        coupling += fj * b.T @ c
        mean += fj * c
    c_jump = mean - coupling.T @ np.linalg.solve(stiff, coupling)
    return {
        "uniform_stress": 0.5 * (s_stress + s_stress.T),
        "uniform_jump": np.linalg.inv(0.5 * (c_jump + c_jump.T)),
        "bone": sb,
        "seam_fraction": ftot,
    }


# ----------------------------------------------------------------------------------
# Realizations


def _fiber_frames(fibres: np.ndarray, extrusion: np.ndarray) -> np.ndarray:
    """Bunge angles (degrees) turning the third axis of a crystal along each fibre (rows
    of ``fibres``, normal to ``extrusion``), its first axis along the extrusion."""
    f = fibres / np.linalg.norm(fibres, axis=1, keepdims=True)
    e1 = np.broadcast_to(extrusion, f.shape)
    e2 = np.cross(f, e1)
    g = np.stack([e1, e2, f], axis=1)  # rows: the crystal axes in the sample
    return matrix_to_euler(g)


@register_kind
class SutureStructure(Microstructure):
    """Sutures across the axis ``normal`` of the box, their line along ``line``, their
    waveform extruded along ``axis`` turned by ``inclination`` (degrees) toward ``normal``:
    a point ``p`` has the coordinates ``s = p_line - phase`` along the line and ``y =
    (p_normal - offset) cos(i) - (p_axis - base) sin(i)`` across it in the cross-section,
    and suture ``k`` is the waveform at ``y = k spacing cos(i)`` (``spacing`` along the
    normal axis; None: one suture in a box that is not periodic). Plate ``k`` lies below
    suture ``k`` (above suture ``k - 1``)."""

    kind = "suture"
    pointwise = True

    def __init__(self, domain, line, normal, axis, waveform, wavelength, amplitude, shape,
                 seam_thickness, gradient_width, gradient_steps, inclination, spacing,
                 n_sutures, phase, offset, base, fiber_angle, **kwargs):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.line, self.normal, self.axis = int(line), int(normal), int(axis)
        self.waveform = str(waveform)
        self.wavelength = float(wavelength)
        self.amplitude = float(amplitude)
        self.shape = dict(shape)
        self.seam_thickness = float(seam_thickness)
        self.gradient_width = float(gradient_width)
        self.gradient_steps = int(gradient_steps)
        self.inclination = float(inclination)
        self.spacing = None if spacing is None else float(spacing)
        self.n_sutures = int(n_sutures)
        self.phase, self.offset, self.base = float(phase), float(offset), float(base)
        self.fiber_angle = float(fiber_angle)

    # -- geometry ------------------------------------------------------------------------

    @cached_property
    def profile(self) -> Profile:
        return build_profile(self.waveform, self.wavelength, self.amplitude, **self.shape)

    @property
    def bands(self) -> int:
        """The bands of graded bone (0 without a gradient)."""
        return self.gradient_steps if self.gradient_width > 0 else 0

    @property
    def cycles(self) -> int:
        """The distinct sutures of the box: all of them, except in a periodic box where an
        inclined suture ``k`` continues across the faces normal to the axis as suture ``k +
        b`` (``b``: the spacings by which it shifts through the height of the box), so that
        ``gcd(n, b)`` of them are distinct (and as many plates)."""
        if not self.domain.periodic or self.inclination == 0.0:
            return self.n_sutures
        height = float(self.domain.lengths[self.axis])
        b = round(height * math.tan(math.radians(self.inclination)) / self.spacing)
        return math.gcd(self.n_sutures, abs(int(b)))

    @property
    def n_plates(self) -> int:
        return self.cycles if self.domain.periodic else self.n_sutures + 1

    @property
    def across(self) -> float:
        """The distance of neighbouring sutures normal to their mean plane (the box across
        the line for a single suture)."""
        h = self.spacing if self.spacing is not None else float(self.domain.lengths[self.normal])
        return h * math.cos(math.radians(self.inclination))

    def frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The unit vectors of the line, of the normal to the mean plane of the sutures in
        the cross-section, and of the extrusion."""
        i = math.radians(self.inclination)
        e = np.eye(3)
        along = e[self.line]
        across = math.cos(i) * e[self.normal] - math.sin(i) * e[self.axis]
        extrusion = math.cos(i) * e[self.axis] + math.sin(i) * e[self.normal]
        return along, across, extrusion

    def _local(self, points) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        i = math.radians(self.inclination)
        cos, sin = math.cos(i), math.sin(i)
        s = p[:, self.line] - self.phase
        y = (p[:, self.normal] - self.offset) * cos - (p[:, self.axis] - self.base) * sin
        return s, y

    def _nearest(self, points, reach: float):
        """The distance of the points to the nearest suture (exact within ``reach``), the
        index of that suture (modulo their number in a periodic box), the side of the
        points (+1 above it) and the piece of its seam nearest to them."""
        s, y = self._local(points)
        prof = self.profile
        h = self.across
        amp = prof.amplitude
        reach = max(float(reach), 2.0 * amp + self.seam_thickness)
        n = len(s)
        best = np.full(n, np.inf)
        suture = np.zeros(n, dtype=np.int64)
        side = np.ones(n, dtype=np.int64)
        piece = np.zeros(n, dtype=np.int64)
        single = self.spacing is None and not self.domain.periodic
        kc = np.zeros(n, dtype=np.int64) if single else np.rint(y / h).astype(np.int64)
        for start in range(0, n, _CHUNK):
            sl = slice(start, min(n, start + _CHUNK))
            for shift in (0,) if single else (-1, 0, 1):
                k = kc[sl] + shift
                ok = np.ones(len(k), dtype=bool)
                if not self.domain.periodic and not single:
                    ok = (k >= 0) & (k < self.n_sutures)
                if not ok.any():
                    continue
                idx = np.flatnonzero(ok) + start
                yk = y[idx] - (0.0 if single else k[ok] * h)
                d, sd, pc = prof.distance(s[idx], yk, reach)
                better = d < best[idx]
                at = idx[better]
                best[at], side[at], piece[at] = d[better], sd[better], pc[better]
                suture[at] = k[ok][better]
        far = ~np.isfinite(best)  # beyond the sutures of a box that is not periodic
        best[far] = max(reach, float(np.max(self.domain.lengths)))
        if self.domain.periodic:
            plate = np.mod(suture + (side > 0), self.cycles)
            suture = np.mod(suture, self.cycles)
        else:
            plate = suture + (side > 0)
        return best, suture, plate, piece

    def _phase_of(self, d: np.ndarray) -> np.ndarray:
        half = 0.5 * self.seam_thickness
        out = np.where(d <= half, SEAM, BONE).astype(np.uint8)
        if self.bands:
            width = self.gradient_width / self.bands
            band = np.floor((d - half) / width).astype(np.int64)
            graded = (d > half) & (band < self.bands)
            out[graded] = (2 + band[graded]).astype(np.uint8)
        return out

    def _labels_of(self, d, suture, plate, piece) -> np.ndarray:
        half = 0.5 * self.seam_thickness
        per_plate = self.bands + 1
        band = np.zeros(len(d), dtype=np.int64)
        if self.bands:
            width = self.gradient_width / self.bands
            raw = np.floor((d - half) / width).astype(np.int64) + 1
            band = np.where((d > half) & (raw <= self.bands), raw, 0)
        out = plate * per_plate + band
        seam = d <= half
        first = self.n_plates * per_plate
        out[seam] = first + suture[seam] * self.profile.n_pieces + piece[seam]
        return out

    @property
    def n_labels(self) -> int:
        return self.n_plates * (self.bands + 1) + self.cycles * self.profile.n_pieces

    @property
    def has_labels(self) -> bool:
        return True

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each label: the bone of the plates and its graded bands, then the
        pieces of the seam of each suture."""
        bone = np.tile(np.array([BONE] + [2 + j for j in range(self.bands)]), self.n_plates)
        seam = np.full(self.cycles * self.profile.n_pieces, SEAM)
        return np.concatenate([bone, seam]).astype(np.uint8)

    @cached_property
    def orientations(self) -> np.ndarray:
        """Bunge angles (degrees) of each label: none for the bone; for each piece of the
        seam, the third crystal axis along its collagen fibres, at ``fiber_angle`` to the
        normal of the waveform (toward its tangent), the first along the extrusion."""
        along, across, extrusion = self.frame()
        normal, tangent = self.profile.piece_frames()
        a = math.radians(self.fiber_angle)
        fib2 = math.cos(a) * normal + math.sin(a) * tangent
        fib = np.outer(fib2[:, 0], along) + np.outer(fib2[:, 1], across)
        seam = _fiber_frames(fib, extrusion)
        bone = np.zeros((self.n_plates * (self.bands + 1), 3))
        return np.vstack([bone, np.tile(seam, (self.cycles, 1))])

    # -- point classification ----------------------------------------------------------

    def _reach(self) -> float:
        return 0.5 * self.seam_thickness + self.gradient_width

    def phases(self, points) -> np.ndarray:
        """The phase of each point."""
        d = self._nearest(points, self._reach())[0]
        return self._phase_of(d)

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the seam (phase 1)."""
        return self.phases(points) == SEAM

    def distance(self, points, reach: float = np.inf) -> np.ndarray:
        """The distance of points to the waveform of the nearest suture (exact within
        ``reach``, by default a wavelength beyond the seam, at least ``reach`` farther)."""
        if not np.isfinite(reach):
            reach = self._reach() + self.wavelength
        return self._nearest(points, reach)[0]

    # -- discretization ----------------------------------------------------------------

    def _plane_points(self, grid: Grid) -> tuple[np.ndarray, tuple[int, int]]:
        """The voxel centres of the plane of the line and the normal, at the base."""
        a, b = sorted((self.line, self.normal))
        u = grid.centers(a)
        v = grid.centers(b)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        pts = np.zeros((uu.size, 3))
        pts[:, a], pts[:, b] = uu.ravel(), vv.ravel()
        pts[:, self.axis] = self.base
        return pts, (len(u), len(v))

    def _extruded(self, plane: np.ndarray, grid: Grid) -> np.ndarray:
        a, b = sorted((self.line, self.normal))
        out = np.broadcast_to(plane[:, :, None], (*plane.shape, grid.shape[self.axis]))
        order = [0, 0, 0]
        order[a], order[b], order[self.axis] = 0, 1, 2
        return np.ascontiguousarray(np.transpose(out, order))

    def _field(self, grid: Grid, fn):
        """``fn`` of the voxel centres of a grid, computed in the plane of the line and the
        normal when the sutures are not inclined (they do not vary along the axis)."""
        if self.inclination == 0.0:
            pts, shape = self._plane_points(grid)
            return self._extruded(fn(pts).reshape(shape), grid)
        nx, ny, nz = grid.shape
        out = None
        k_step = max(1, _CHUNK // max(1, nx * ny))
        for k0 in range(0, nz, k_step):
            k1 = min(nz, k0 + k_step)
            val = fn(grid.center_points(k0, k1)).reshape(nx, ny, k1 - k0)
            if out is None:
                out = np.empty(grid.shape, dtype=val.dtype)
            out[:, :, k0:k1] = val
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._field(grid, self.phases)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._field(fine, self.phases) == SEAM).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels: the bone of each plate (and of each of its graded bands),
        each piece of the seam of each suture (see :attr:`orientations`)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)

        def fn(points):
            return self._labels_of(*self._nearest(points, self._reach())).astype(np.int32)

        data = self._field(grid, fn)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def implicit_phases(self) -> list[int]:
        return [BONE, SEAM] + [2 + j for j in range(self.bands)]

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases: ``d - w / 2`` for the seam (``d``: the
        distance to the waveform), ``max(r_j - d, d - r_j+1)`` for the band of graded bone
        between ``r_j`` and ``r_j+1``, ``w / 2 + g - d`` for the bone beyond."""
        if not np.isfinite(reach):
            reach = self._reach() + 0.25 * self.wavelength
        d = self._nearest(points, reach)[0]
        half = 0.5 * self.seam_thickness
        out = {SEAM: d - half, BONE: half + self.gradient_width - d}
        if self.bands:
            width = self.gradient_width / self.bands
            for j in range(self.bands):
                lo, hi = half + j * width, half + (j + 1) * width
                out[2 + j] = np.maximum(lo - d, d - hi)
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of the seam: ``d - w / 2``."""
        return self.phase_level_sets_at(points, reach)[SEAM]

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        from morphogen.models.implicit import band_of

        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = band_of(grid) + self._reach()

        def fn(points):
            return self.phase_level_sets_at(points, band)[phase].astype(np.float32)

        data = self._field(grid, fn)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The implicit function of the seam on a grid."""
        return self.phase_level_set(SEAM, shape, voxel_size=voxel_size, grid=grid)

    # -- closed forms --------------------------------------------------------------------

    def seam_fraction(self) -> float:
        """The volume fraction of the seam (exact for thin seams, :meth:`Profile.seam_area`):
        the area of the seam of a wavelength over the wavelength and the distance of the
        sutures normal to their plane (in a box that is not periodic, the fraction of a
        periodic family of the same spacing; a single suture: one per box)."""
        return self.profile.seam_area(self.seam_thickness) / (self.wavelength * self.across)

    def interface_compliance(self, bone, seam, *, points: int = 128) -> dict[str, np.ndarray]:
        """The compliance (6 x 6, Voigt order 11 22 33 23 31 12, engineering shears) of the
        plates of material ``bone`` joined by sutures whose seam is of material ``seam``
        (:class:`~morphogen.homogenization.materials.Material`; a seam whose material is
        oriented follows the fibres of its pieces, :attr:`orientations`), by the two closed
        forms for thin seams of :func:`thin_seam_compliance` (``uniform_stress`` and
        ``uniform_jump``), the seam of each piece of the waveform a layer of its normal
        (``points``: the quadrature of the curved waveforms)."""
        along, across, extrusion = self.frame()
        _, normals2, ds = self.profile.quadrature(points)
        normals = np.outer(normals2[:, 0], along) + np.outer(normals2[:, 1], across)
        frac = self.seam_thickness * ds / (self.wavelength * self.across)
        if seam.oriented("elastic"):
            tangents2 = np.column_stack([normals2[:, 1], -normals2[:, 0]])
            a = math.radians(self.fiber_angle)
            fib2 = math.cos(a) * normals2 + math.sin(a) * tangents2
            fib = np.outer(fib2[:, 0], along) + np.outer(fib2[:, 1], across)
            stiff = seam.matrix("elastic", _fiber_frames(fib, extrusion))
        else:
            stiff = np.repeat(seam.matrix("elastic")[None], len(ds), axis=0)
        return thin_seam_compliance(bone.matrix("elastic"), list(stiff), list(normals), frac,
                                    across, self.seam_thickness, self.across)  # fmt: skip

    # -- description ---------------------------------------------------------------------

    def summary(self) -> dict:
        return {
            "n_sutures": self.n_sutures,
            "wavelength": self.wavelength,
            "seam_fraction": self.seam_fraction(),
        }

    def _geometry(self) -> dict:
        return {
            "line": self.line,
            "normal": self.normal,
            "axis": self.axis,
            "waveform": self.waveform,
            "wavelength": self.wavelength,
            "amplitude": self.amplitude,
            "shape": self.shape,
            "seam_thickness": self.seam_thickness,
            "gradient_width": self.gradient_width,
            "gradient_steps": self.gradient_steps,
            "inclination": self.inclination,
            "spacing": self.spacing,
            "n_sutures": self.n_sutures,
            "phase": self.phase,
            "offset": self.offset,
            "base": self.base,
            "fiber_angle": self.fiber_angle,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["line"], g["normal"], g["axis"], g["waveform"], g["wavelength"],
                   g["amplitude"], g["shape"], g["seam_thickness"], g["gradient_width"],
                   g["gradient_steps"], g["inclination"], g["spacing"], g["n_sutures"],
                   g["phase"], g["offset"], g["base"], g["fiber_angle"],
                   **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class Suture(Model):
    """Sutures: bony plates joined along an interdigitated waveform by a seam of soft
    collagen (turtle shells, skulls; Krauss et al. 2009).

    The waveform (``triangle``, ``trapezoid``, ``sine``, ``jigsaw`` or ``hierarchical``)
    of ``wavelength`` and ``amplitude`` runs along the axis ``line``, its teeth across the
    remaining axis of the plane normal to ``axis`` (the thickness of the plates), along
    which it is extruded, possibly inclined; the seam is ``seam_thickness`` thick, its
    fibres at ``fiber_angle`` to the waveform's normal; sutures repeat every ``spacing``.
    """

    name = "suture"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {BONE: "bone", SEAM: "seam"}
    count_label = "teeth"

    wavelength: float = param(
        1.0, doc="Wavelength of the waveform along the suture line (the pitch of its teeth)",
        unit="length",
    )  # fmt: skip
    amplitude: float = param(
        0.5, doc="Amplitude of the waveform: half its height from peak to valley (the depth "
        "of the interdigitation is twice it)", unit="length",
    )  # fmt: skip
    seam_thickness: float = param(
        0.05, doc="Thickness of the seam of collagen, normal to the waveform", unit="length"
    )
    waveform: str = param(
        "triangle", doc="triangle, trapezoid, sine, jigsaw or hierarchical (self-similar teeth)",
        kind="str",
    )  # fmt: skip
    plateau: float = param(
        0.5, doc="trapezoid: fraction of each half wavelength taken by the flat tip",
        kind="fraction",
    )  # fmt: skip
    head_radius: float = param(
        0.15, doc="jigsaw: radius of the heads of the tabs, in wavelengths (below 1/4)"
    )
    neck_width: float = param(
        0.5, doc="jigsaw: width of the necks of the tabs, in head diameters", kind="fraction"
    )
    orders: int = param(2, doc="hierarchical: number of orders of teeth", kind="int")
    teeth: int = param(
        2, doc="hierarchical: teeth of the next order on each straight piece", kind="int"
    )
    spacing: float | None = param(
        None, doc="Distance between neighbouring sutures across the line (default: one "
        "suture across the box)", unit="length",
    )  # fmt: skip
    inclination: float = param(
        0.0, doc="Angle of the extrusion of the waveform to the axis, toward the normal "
        "(degrees)",
    )  # fmt: skip
    gradient_width: float = param(
        0.0, doc="Width of the graded bone on each side of the seam (0: none)", unit="length"
    )
    gradient_steps: int = param(
        3, doc="Bands of graded bone, each a phase (2, 3...) from the seam out", kind="int"
    )
    fiber_angle: float = param(
        0.0, doc="Angle of the collagen fibres of the seam to the normal of the waveform "
        "(degrees)",
    )  # fmt: skip
    line: int = param(0, doc="Axis of the suture line (0: x, 1: y, 2: z)", kind="int")
    axis: int = param(
        2, doc="Axis of the thickness of the plates, along which the waveform is extruded",
        kind="int",
    )  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.wavelength, "wavelength")
        check_positive(self.amplitude, "amplitude", allow_zero=True)
        check_positive(self.seam_thickness, "seam_thickness")
        check_positive(self.gradient_width, "gradient_width", allow_zero=True)
        if self.waveform not in WAVEFORMS:
            raise ValueError(f"waveform: one of {list(WAVEFORMS)}")
        if not 0.0 <= self.plateau <= 1.0:
            raise ValueError("plateau: from 0 (a zigzag) to 1 (square teeth)")
        if not 0.0 < self.head_radius < 0.25:
            raise ValueError("head_radius: between 0 and 1/4 of the wavelength")
        if not 0.0 < self.neck_width < 1.0:
            raise ValueError("neck_width: between 0 and 1 head diameter")
        if self.orders < 1 or self.teeth < 1:
            raise ValueError("orders, teeth: at least 1")
        if self.gradient_steps < 1:
            raise ValueError("gradient_steps: at least 1")
        if not -80.0 < self.inclination < 80.0:
            raise ValueError("inclination: between -80 and 80 degrees")
        if not -90.0 <= self.fiber_angle <= 90.0:
            raise ValueError("fiber_angle: between -90 and 90 degrees")
        if {self.line, self.axis} - {0, 1, 2} or self.line == self.axis:
            raise ValueError("line, axis: two different axes among 0, 1, 2")
        prof = self.profile()
        prof.check_simple()
        w = self.seam_thickness
        if w >= 0.5 * self.wavelength:
            raise ValueError("seam_thickness: thinner than half a wavelength")
        if self.waveform == "jigsaw" and self.amplitude > 0:
            r = self.head_radius * self.wavelength
            gap = self.amplitude - r - math.sqrt(r * r - (self.neck_width * r) ** 2)
            if gap <= w:
                raise ValueError(
                    "jigsaw: the seam fills the space under the heads (a thinner seam, a "
                    "larger amplitude or a smaller head)"
                )
        if self.waveform == "hierarchical" and self.orders > 1 and self.amplitude > 0:
            smallest = self.smallest_tooth()
            if 0.5 * w >= smallest:
                raise ValueError(
                    f"seam_thickness: the seam buries the teeth of the last order "
                    f"({smallest:.4g} high); fewer orders or teeth, or a thinner seam"
                )
        if self.spacing is not None:
            check_positive(self.spacing, "spacing")
            if not self.spacing * math.cos(math.radians(self.inclination)) > (
                2.0 * (prof.amplitude + 0.5 * w + self.gradient_width)
            ):
                raise ValueError("spacing: the sutures (and their graded bone) would overlap")

    def active_phases(self) -> dict[int, str]:
        out = dict(self.phases)
        if self.gradient_width > 0:
            for j in range(self.gradient_steps):
                out[2 + j] = f"graded bone (band {j + 1} of {self.gradient_steps})"
        return out

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return not self.gradient_width > 0

    def shape_parameters(self) -> dict:
        """The parameters of the shape of the waveform."""
        if self.waveform == "trapezoid":
            return {"plateau": self.plateau}
        if self.waveform == "jigsaw":
            return {"head_radius": self.head_radius, "neck_width": self.neck_width}
        if self.waveform == "hierarchical":
            return {"orders": self.orders, "teeth": self.teeth}
        return {}

    def profile(self, wavelength: float | None = None) -> Profile:
        """The waveform of one period (at another ``wavelength``: that of a periodic box)."""
        lam = self.wavelength if wavelength is None else float(wavelength)
        return build_profile(self.waveform, lam, self.amplitude, **self.shape_parameters())

    def smallest_tooth(self) -> float:
        """The height of the teeth of the last order of the hierarchical waveform (its
        pieces, all of one length ``l``, rise by ``r l / sqrt(1/4 + r^2)``, ``r = 2 A /
        lambda`` the ratio of the height of a tooth to its base)."""
        if self.waveform != "hierarchical":
            return self.amplitude
        pieces = hierarchical_pieces(self.wavelength, self.amplitude, self.orders, self.teeth)
        length = float(np.linalg.norm(pieces[0][1] - pieces[0][0]))
        ratio = 2.0 * self.amplitude / self.wavelength
        return ratio * length / math.sqrt(0.25 + ratio * ratio)

    # -- generation ----------------------------------------------------------------------

    @property
    def normal_axis(self) -> int:
        """The axis across the suture line in the plane of the plates."""
        return 3 - self.line - self.axis

    def periodic_layout(self, domain: Domain) -> tuple[float, int, float, float]:
        """The sutures of a periodic box: the wavelength (whole wavelengths along the line),
        the number of sutures and their spacing (whole spacings across it: the closest to
        ``spacing``, one without it), and the inclination (a whole number of spacings over
        the height of the box: ``tan(i) = b spacing / L_axis``, ``b`` the closest integer)."""
        lengths = domain.lengths
        a_s, a_n, a_t = self.line, self.normal_axis, self.axis
        lam = float(lengths[a_s] / max(1, round(lengths[a_s] / self.wavelength)))
        target = self.spacing if self.spacing is not None else float(lengths[a_n])
        n_sut = max(1, round(lengths[a_n] / target))
        spacing = float(lengths[a_n] / n_sut)
        shift = round(lengths[a_t] * math.tan(math.radians(self.inclination)) / spacing)
        incl = math.degrees(math.atan2(shift * spacing, lengths[a_t]))
        return lam, n_sut, spacing, incl

    def generate(self, domain: Domain, seed: SeedLike = None) -> SutureStructure:
        rng, seed_info = make_rng(seed)
        a_s, a_n, a_t = self.line, self.normal_axis, self.axis
        lower, lengths = domain.lower, domain.lengths
        lam, incl = self.wavelength, self.inclination
        w, g = self.seam_thickness, self.gradient_width
        metadata: dict = {}
        if domain.periodic:
            lam, n_sut, spacing, incl = self.periodic_layout(domain)
            amp = self.profile(lam).amplitude
            if not spacing * math.cos(math.radians(incl)) > 2.0 * (amp + 0.5 * w + g):
                raise ValueError(
                    "suture: the sutures of the periodic box (and their graded bone) would "
                    "overlap; a larger box across the line, or a wider spacing"
                )
            metadata["scale"] = {"wavelength": lam / self.wavelength}
            if self.spacing is not None:
                metadata["scale"]["spacing"] = spacing / self.spacing
            if incl != self.inclination:
                metadata["inclination"] = incl
            phase = float(lower[a_s] + rng.random() * lam)
            offset = float(lower[a_n] + rng.random() * spacing)
            base = float(lower[a_t])
        else:
            phase = float(lower[a_s] + rng.random() * lam)
            base = float(lower[a_t] + 0.5 * lengths[a_t])
            if self.spacing is None:
                n_sut, spacing = 1, None
                offset = float(lower[a_n] + 0.5 * lengths[a_n])
            else:
                spacing = float(self.spacing)
                amp = self.profile().amplitude
                cos = math.cos(math.radians(incl))
                reach = (amp + 0.5 * w + g) / cos + 0.5 * lengths[a_t] * abs(
                    math.tan(math.radians(incl))
                )
                start = float(lower[a_n] + rng.random() * spacing)
                k0 = math.floor((lower[a_n] - reach - start) / spacing)
                k1 = math.ceil((lower[a_n] + lengths[a_n] + reach - start) / spacing)
                offset = start + k0 * spacing
                n_sut = k1 - k0 + 1
        return SutureStructure(
            domain, a_s, a_n, a_t, self.waveform, lam, self.amplitude,
            self.shape_parameters(), w, g, self.gradient_steps, incl, spacing, n_sut, phase,
            offset, base, self.fiber_angle, model=self, seed=seed_info, metadata=metadata,
        )  # fmt: skip

    # -- theory --------------------------------------------------------------------------

    def locking_deflection(self, span: float, epsilon: float | None = None) -> float:
        """The deflection at which the teeth lock in three-point bending over ``span``
        (Krauss et al. 2009): the pitch ``D`` the wavelength, the depth ``L`` twice the
        amplitude, ``epsilon = 2 w / D`` from the seam thickness unless given."""
        eps = 2.0 * self.seam_thickness / self.wavelength if epsilon is None else epsilon
        return locking_deflection(self.wavelength, 2.0 * self.amplitude, span, eps)

    def expected_count(self, domain: Domain) -> float:
        """Teeth (wavelengths) along the line, times the sutures across the box."""
        a_n = self.normal_axis
        n_sut = 1.0 if self.spacing is None else float(domain.lengths[a_n]) / self.spacing
        return float(domain.lengths[self.line]) / self.wavelength * max(1.0, n_sut)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """Per wavelength: the arc length of the waveform and its ratio to the wavelength
        (the area of the interface per unit area of its mean plane), the area of the seam
        (:meth:`Profile.seam_area`), the angle of the flanks to the line and of the tips
        (degrees); the rotation (degrees) and the deflection per span at which the teeth
        lock (Krauss et al. 2009, ``epsilon = 2 w / lambda``); the seam fraction when the
        spacing of the sutures is known (given, or that of a periodic ``domain``)."""
        prof = self.profile()
        lam, amp, w = self.wavelength, self.amplitude, self.seam_thickness
        out = {
            "arc_length": prof.length,
            "interface_ratio": prof.length / lam,
            "seam_area": prof.seam_area(w),
            "amplitude_max": prof.amplitude,
        }
        if self.waveform in ("triangle", "hierarchical") and amp > 0:
            beta = math.atan(4.0 * amp / lam)
            out["flank_angle"] = math.degrees(beta)
            out["tip_angle"] = 180.0 - 2.0 * math.degrees(beta)
        if self.waveform == "trapezoid" and amp > 0:
            run = 0.5 * (1.0 - self.plateau) * lam
            out["flank_angle"] = math.degrees(math.atan2(2.0 * amp, run))
        if amp > 0:
            krauss = krauss_locking(lam, 2.0 * amp, min(0.99, 2.0 * w / lam))
            out["locking_rotation"] = krauss["alpha"]
            out["locking_deflection_per_span"] = 0.5 * math.sin(math.radians(krauss["alpha"]))
        if domain is not None and domain.periodic:
            lam, _, spacing, incl = self.periodic_layout(domain)
            area = self.profile(lam).seam_area(w)
            out["seam_fraction"] = area / (lam * spacing * math.cos(math.radians(incl)))
        elif self.spacing is not None:
            cos = math.cos(math.radians(self.inclination))
            out["seam_fraction"] = prof.seam_area(w) / (lam * self.spacing * cos)
        return out
