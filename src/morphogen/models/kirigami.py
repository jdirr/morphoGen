"""Kirigami sheets: a sheet cut by a pattern written in the line notation of kirigami
(Hanakata 2026, arXiv:2612.00034; :mod:`morphogen.kirigami`), as a prism along an axis.

The sheet is a rectangle of the plane of the two other axes (in increasing order):
``length`` along the first (the direction of the pull of the notation), ``width`` along
the second, centred in the domain, by default as large as the domain; it fills the
domain along ``axis`` (its thickness). Its material is the rectangle less the holes and
the slots of the cuts, with the solids added back within it (:mod:`morphogen.kirigami.
geometry`): the cuts with a kerf of their own are slots of that kerf, the cuts of zero
width slots of ``cut_width``, the kerf of the cutting tool (a context of the string, as
the size of the sheet is), so that a cut parts the material of the voxels and of the
implicit function. The slot of a cut that starts on a free edge runs ``overcut`` beyond
it, as in the meshes and the cut files.

A realization (:class:`KirigamiSheet`) is a structure of shapes
(:class:`~morphogen.models.shapes.ShapeStructure`) whose table is that of the cut sheet
(:class:`SheetTable`): the rectangle less its holes and slots, split into convex
polygons of at most eight vertices, in a cell larger than the sheet, and the solids added
back, clipped to the rectangle. Its implicit function is exact outside the material
and near its boundary, a lower bound of the distance inside the pieces, of slope 1.
"""

from __future__ import annotations

import dataclasses
import math
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain
from morphogen.kernels import shapes as K
from morphogen.kirigami import notation as N
from morphogen.kirigami.geometry import polygon_crossing
from morphogen.models import shapes as S
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.planar import plane_axes
from morphogen.seeding import SeedLike, make_rng


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (
        b[..., 0] - o[..., 0]
    )


def _cleaned(points, tol: float = 1e-9) -> np.ndarray:
    """A polygon without repeated vertices, closing vertex or flat corners,
    counterclockwise."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(p) > 1 and np.linalg.norm(p[0] - p[-1]) <= tol:
        p = p[:-1]
    changed = True
    while changed and len(p) >= 3:
        changed = False
        keep = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > tol
        if not keep.all():
            p, changed = p[keep], True
            continue
        scale = max(float(np.ptp(p, axis=0).max()), tol)
        flat = np.abs(_cross(np.roll(p, 1, axis=0), p, np.roll(p, -1, axis=0))) <= 1e-12 * scale**2
        if flat.any() and len(p) > 3:
            p = p[~flat]
            changed = True
    if len(p) < 3:
        return np.zeros((0, 2))
    if N._cross2(p) < 0.0:
        p = p[::-1]
    return p


def _ears(p: np.ndarray) -> list[np.ndarray]:
    """The triangles of a simple counterclockwise polygon, by ear clipping."""
    scale = float(np.ptp(p, axis=0).max())
    eps = 1e-12 * scale**2
    ring = list(range(len(p)))
    out = []
    while len(ring) > 3:
        q = p[ring]
        n = len(ring)
        prev, nxt = np.roll(q, 1, axis=0), np.roll(q, -1, axis=0)
        for i in np.flatnonzero(_cross(prev, q, nxt) > eps):
            a, b, c = prev[i], q[i], nxt[i]
            near = np.ones(n, dtype=bool)
            near[[(i - 1) % n, i, (i + 1) % n]] = False
            r = q[near]
            same = (
                (np.linalg.norm(r - a, axis=1) <= 1e-9 * scale)
                | (np.linalg.norm(r - b, axis=1) <= 1e-9 * scale)
                | (np.linalg.norm(r - c, axis=1) <= 1e-9 * scale)
            )
            r = r[~same]
            inside = (_cross(a, b, r) >= -eps) & (_cross(b, c, r) >= -eps) & (
                _cross(c, a, r) >= -eps)  # fmt: skip
            if not inside.any():
                out.append(np.array([a, b, c]))
                del ring[i]
                break
        else:
            raise ValueError("kirigami: a polygon that is not simple")
    out.append(p[ring])
    return out


def convex_parts(points) -> list[np.ndarray]:
    """A simple polygon as convex polygons of at most :data:`~morphogen.kernels.shapes.
    MAX_VERTICES` vertices (counterclockwise): whole if it is convex and small enough, as
    a fan if it is convex, otherwise as the triangles of its ears. A polygon whose sides
    cross is refused (a ValueError)."""
    p = _cleaned(points)
    if len(p) < 3:
        return []
    found = polygon_crossing(p, 1e-9 * max(float(np.ptp(p, axis=0).max()), 1.0))
    if found is not None:
        x, y = found
        raise ValueError(f"kirigami: a polygon that is not simple, its sides cross near "
                         f"({x:.6g}, {y:.6g})")  # fmt: skip
    m = K.MAX_VERTICES
    turns = _cross(np.roll(p, 1, axis=0), p, np.roll(p, -1, axis=0))
    if np.all(turns > 0.0):
        if len(p) <= m:
            return [p]
        out, start = [], 1
        while start < len(p) - 1:
            end = min(start + m - 2, len(p) - 1)
            out.append(p[[0, *range(start, end + 1)]])
            start = end
        return out
    return _ears(p)


def _hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of a few points of the plane (counterclockwise; monotone chain)."""
    pts = sorted(set(map(tuple, np.round(np.asarray(points, dtype=float), 12))))
    if len(pts) < 3:
        return np.asarray(pts, dtype=float)

    def chain(seq):
        out = []
        for q in seq:
            while (
                len(out) >= 2
                and (
                    (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                    - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])
                )
                <= 0.0
            ):
                out.pop()
            out.append(q)
        return out

    lower, upper = chain(pts), chain(pts[::-1])
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def solid_parts(solid: N.Solid) -> list[np.ndarray]:
    """A solid of a pattern as convex polygons: a strip as the hulls of the quadrilaterals
    between the samples of its two sides, any other solid (a polygon, the outline of an
    ellipse) by :func:`convex_parts`."""
    if solid.shape == "strip":
        pts = np.asarray(solid.points, dtype=float)
        k = len(pts) // 2
        left, right = pts[:k], pts[k:][::-1]
        out = []
        for i in range(k - 1):
            hull = _hull(np.array([left[i], left[i + 1], right[i + 1], right[i]]))
            if len(hull) >= 3 and abs(N._cross2(hull)) > 1e-18:
                out.append(hull)
        return out
    return convex_parts(solid.points)


def drawn(pattern: N.Pattern, cut_width: float) -> N.Pattern:
    """The pattern as it is drawn: its cuts of zero width with the kerf ``cut_width``."""
    cuts = tuple(c if c.kerf > 0.0 else N.Cut(c.points, float(cut_width), c.kind)
                 for c in pattern.cuts)  # fmt: skip
    return dataclasses.replace(pattern, cuts=cuts)


class SheetTable:
    """The table of a cut sheet in a cell of ``period`` (larger than the sheet, so that
    the images of its pieces stay apart): ``main``, the rectangle of the sheet (``sheet``:
    its lower and upper corners in the cell) less the holes and the slots, and
    ``islands``, the solids added back, clipped to the rectangle. Its function is
    ``min(f_main, max(f_islands, f_rectangle))`` (:class:`~morphogen.models.shapes.
    ShapeTable` for each part)."""

    dimension = 2

    def __init__(self, main: S.ShapeTable, islands: S.ShapeTable | None, sheet) -> None:
        self.main = main
        self.islands = islands if islands is not None and len(islands) else None
        self.sheet = np.asarray(sheet, dtype=float).reshape(4)

    @property
    def period(self) -> np.ndarray:
        return self.main.period

    @property
    def holes(self) -> np.ndarray:
        return self.main.holes

    @property
    def kinds(self) -> np.ndarray:
        return self.main.kinds

    @property
    def matrix(self) -> bool:
        return False

    @property
    def lipschitz(self) -> float:
        own = self.main.lipschitz
        return max(own, self.islands.lipschitz) if self.islands is not None else own

    def __len__(self) -> int:
        return len(self.main) + (len(self.islands) if self.islands is not None else 0)

    def rectangle(self, points) -> np.ndarray:
        """The signed distance to the rectangle of the sheet."""
        p = np.asarray(points, dtype=float).reshape(-1, 2)
        lo, hi = self.sheet[:2], self.sheet[2:]
        q = np.abs(p - 0.5 * (lo + hi)) - 0.5 * (hi - lo)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        return outside + np.minimum(q.max(axis=1), 0.0)

    def evaluate(self, points, reach: float) -> np.ndarray:
        """The function of the material at points of the cell's frame, clipped to
        ``[-reach, reach]``."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        f = self.main.evaluate(pts, reach)
        if self.islands is not None:
            rect = np.clip(self.rectangle(pts), -reach, reach)
            f = np.minimum(f, np.maximum(self.islands.evaluate(pts, reach), rect))
        return f

    def to_dict(self) -> dict:
        return {
            "main": self.main.to_dict(),
            "islands": None if self.islands is None else self.islands.to_dict(),
            "sheet": self.sheet.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> SheetTable:
        islands = data.get("islands")
        return cls(S.ShapeTable.from_dict(data["main"]),
                   None if islands is None else S.ShapeTable.from_dict(islands),
                   data["sheet"])  # fmt: skip


def sheet_table(pattern: N.Pattern, cut_width: float, overcut: float = N.OVERCUT,
                pad: float | None = None) -> tuple[SheetTable, float]:  # fmt: skip
    """The table of the material of a pattern (:class:`SheetTable`), the sheet at
    ``(pad, pad)`` in its cell, and that ``pad`` (by default, a quarter of the larger side
    of the sheet, at least the reach of its pieces beyond it plus a millimetre)."""
    L, W = pattern.length, pattern.width
    pattern = drawn(pattern, cut_width)
    removed = [np.asarray(h.points, dtype=float) for h in pattern.holes]
    removed = [part for poly in removed for part in convex_parts(poly)]
    removed += [np.asarray(s, dtype=float) for s in pattern.slots(overcut)]
    added = [part for s in pattern.solids for part in solid_parts(s)]

    def meets(part):  # the pieces that reach the sheet
        lo, hi = part.min(axis=0), part.max(axis=0)
        return lo[0] < L and hi[0] > 0.0 and lo[1] < W and hi[1] > 0.0

    removed = [p for p in removed if meets(p)]
    added = [p for p in added if meets(p)]
    if pad is None:
        beyond = 0.0
        for part in (*removed, *added):
            lo, hi = part.min(axis=0), part.max(axis=0)
            beyond = max(beyond, -lo[0], -lo[1], hi[0] - L, hi[1] - W)
        pad = max(0.25 * max(L, W), beyond + 1.0)
    shift = np.array([pad, pad])
    period = (L + 2.0 * pad, W + 2.0 * pad)
    sheet = np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]]) + shift
    shapes = [S.polygon(sheet)] + [S.polygon(p + shift, hole=True) for p in removed]
    main = S.ShapeTable.of(2, period, shapes)
    islands = S.ShapeTable.of(2, period, [S.polygon(p + shift) for p in added]) if added else None
    return SheetTable(main, islands, [pad, pad, pad + L, pad + W]), float(pad)


@register_kind
class KirigamiSheet(S.ShapeStructure):
    """A cut sheet (:class:`Kirigami`): the structure of shapes of its
    :class:`SheetTable`, a prism along ``axis``. The phase 1 is the sheet. Its metadata
    keep the canonical string of the pattern, its geometry key and the size of the sheet
    (``kirigami``)."""

    kind = "kirigami_sheet"

    @property
    def string(self) -> str:
        """The canonical string of the pattern."""
        return self.metadata.get("kirigami", {}).get("string", "")

    @property
    def key(self) -> str:
        """The geometry key of the pattern on its sheet."""
        return self.metadata.get("kirigami", {}).get("key", "")

    def summary(self) -> dict:
        out = {"n_pieces": len(self.table)}
        out.update(self.metadata.get("summary", {}))
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        table = SheetTable.from_dict(geometry["table"])
        return cls(domain, table, axis=int(geometry.get("axis", 2)),
                   origin=geometry.get("origin"), **kwargs)  # fmt: skip


@register
@dataclasses.dataclass(frozen=True)
class Kirigami(Model):
    """A sheet cut by a pattern written in the line notation of kirigami (Hanakata 2026):
    slits, polyline cuts and cracks, holes and solids, placed freely or repeated on a
    lattice (:mod:`morphogen.kirigami.notation`), as a prism along ``axis``. The sheet is
    ``length`` long along the first axis of the plane (the pull of the notation) and
    ``width`` wide along the second, centred in the domain (by default: the extents of
    the domain); its cuts of zero width are slots of ``cut_width``, those with a kerf of
    their own slots of their kerf. The default pattern is the rotating squares of the
    corpus of the notation, on a sheet of 72 by 64 mm."""

    name: ClassVar[str] = "kirigami"
    family = "Auxetic structures"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "sheet"}
    supports_periodic: ClassVar[bool] = False
    count_label: ClassVar[str] = "cuts"

    string: str = param(
        "P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4",
        kind="str",
        doc="the pattern of cuts, written in the line notation of kirigami",
    )
    length: float | None = param(
        None,
        unit="mm",
        doc=(
            "the length of the sheet along the first axis of its plane (the pull); default: "
            "the extent of the domain"
        ),
    )
    width: float | None = param(
        None,
        unit="mm",
        doc=(
            "the width of the sheet along the second axis of its plane; default: the extent "
            "of the domain"
        ),
    )
    cut_width: float = param(
        0.2,
        unit="mm",
        doc=(
            "the width of the slots drawn for the cuts of zero width (the kerf of the cutting tool)"
        ),
    )
    overcut: float = param(
        N.OVERCUT,
        unit="mm",
        doc=("how far beyond a free edge the slot of a cut that starts on it runs"),
    )
    axis: int = param(2, kind="int", doc="the axis normal to the sheet (the prisms run along it)")

    def _validate(self) -> None:
        N.parse(self.string)  # a NotationError (a ValueError) points at the fault
        if self.axis not in (0, 1, 2):
            raise ValueError("kirigami: axis is 0, 1 or 2")
        for name in ("length", "width"):
            value = getattr(self, name)
            if value is not None and not value > 0.0:
                raise ValueError(f"kirigami: a positive {name}")
        if not self.cut_width > 0.0:
            raise ValueError(
                "kirigami: a positive cut_width (the cuts would not part the material)"
            )
        if not self.overcut >= 0.0:
            raise ValueError("kirigami: overcut is not negative")

    @property
    def design(self) -> N.Design:
        """The parsed string (:class:`~morphogen.kirigami.notation.Design`)."""
        return N.parse(self.string)

    def sheet_size(self, domain: Domain | None = None) -> tuple[float, float] | None:
        """The length and width of the sheet (None if they need a domain and none is
        given)."""
        u, v = plane_axes(self.axis)
        size = []
        for value, a in ((self.length, u), (self.width, v)):
            if value is None:
                if domain is None:
                    return None
                value = float(domain.lengths[a])
            size.append(float(value))
        return size[0], size[1]

    def pattern(self, domain: Domain | None = None) -> N.Pattern:
        """The pieces of the pattern on the sheet (:class:`~morphogen.kirigami.notation.
        Pattern`, in the frame of the sheet)."""
        size = self.sheet_size(domain)
        if size is None:
            raise ValueError("kirigami: the size of the sheet needs a domain")
        return self.design.pattern(*size)

    def _lower(self, domain: Domain, length: float, width: float) -> np.ndarray:
        """The lower corner of the sheet in the domain (along the axes of its plane)."""
        u, v = plane_axes(self.axis)
        lo = np.asarray(domain.lower, dtype=float)[[u, v]]
        ext = np.asarray(domain.lengths, dtype=float)[[u, v]]
        return lo + 0.5 * (ext - np.array([length, width]))

    def generate(self, domain: Domain, seed: SeedLike = None) -> KirigamiSheet:
        self._check_domain(domain)
        _, seed_info = make_rng(seed)
        pattern = self.pattern(domain)
        L, W = pattern.size
        table, pad = sheet_table(pattern, self.cut_width, self.overcut)
        u, v = plane_axes(self.axis)
        origin = np.asarray(domain.lower, dtype=float).copy()
        origin[[u, v]] = self._lower(domain, L, W) - pad
        string = self.design.canonical
        summary = {
            "length": L,
            "width": W,
            "n_cuts": len(pattern.cuts),
            "n_holes": len(pattern.holes),
            "n_solids": len(pattern.solids),
            "cut_length": pattern.cut_length(),
        }
        metadata = {"summary": summary,
                    "kirigami": {"string": string, "key": pattern.key(), "length": L,
                                 "width": W, "cut_width": self.cut_width}}  # fmt: skip
        return KirigamiSheet(domain, table, axis=self.axis, origin=origin, model=self,
                             seed=seed_info, metadata=metadata)  # fmt: skip

    def expected_count(self, domain: Domain) -> float | None:
        """The number of cuts of the pattern on the sheet."""
        return float(len(self.pattern(domain).cuts))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The size of the sheet, the number and total length of its cuts, the length of
        cut per unit area of the sheet (``cut_density``, 1/mm) and, when the sheet lies in
        the domain, the exact fraction of the material in it (``volume_fraction``: the
        area of the material, its cuts of zero width as slots of ``cut_width``, over that
        of the domain across ``axis``). Empty without a domain if the size of the sheet
        depends on it."""
        size = self.sheet_size(domain)
        if size is None:
            return {}
        L, W = size
        pattern = self.design.pattern(L, W)
        out = {
            "length": L,
            "width": W,
            "n_cuts": float(len(pattern.cuts)),
            "n_holes": float(len(pattern.holes)),
            "n_solids": float(len(pattern.solids)),
            "cut_length": pattern.cut_length(),
            "cut_density": pattern.cut_length() / (L * W),
        }
        if domain is not None:
            u, v = plane_axes(self.axis)
            ext = np.asarray(domain.lengths, dtype=float)[[u, v]]
            if L <= ext[0] * (1.0 + 1e-12) and W <= ext[1] * (1.0 + 1e-12):
                from morphogen.kirigami.mesh import material_area

                area = material_area(drawn(pattern, self.cut_width), self.overcut)
                out["volume_fraction"] = area / float(math.prod(ext))
        return out
