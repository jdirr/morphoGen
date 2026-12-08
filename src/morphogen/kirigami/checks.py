"""The validity of a pattern of cuts: whether it can be cut and clamped.

Every string that parses describes a definite pattern, but not every pattern can be cut
and tested (Hanakata 2026, Sec. II K). :func:`check` reports, each with a location:

* a piece that reaches a clamped end (``x = 0`` or ``x = L``), or a cut that leaves the
  sheet;
* cuts of zero width that cross or touch (where cuts meet, they must be slots: a kerf),
  or a cut of zero width that runs into a hole or a slot; a hole or a solid whose sides
  cross (a polygon that is not simple);
* a ligament narrower than ``min_width`` (1 mm by default) between two pieces, or between
  a piece and a free edge that it does not open onto;
* clamped ends that are no longer joined through material;
* a piece cut loose from both clamped ends.

Distances are exact (between the segments of the cuts and the sides of the holes and
slots); connectivity is found on pixels of 0.1 mm (finer when ``min_width`` is below
0.4 mm: a quarter of it), the cuts of zero width drawn as lines that part the pixels on
their two sides.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from morphogen.kirigami.geometry import (
    edges_of,
    in_polygon,
    line_segments,
    material_mask,
    polygon_crossing,
    removed_polygons,
    segment_distances,
    segments_cross,
)
from morphogen.kirigami.notation import Design, Pattern, parse

#: The default narrowest ligament (mm)
MIN_WIDTH = 1.0
#: The default pixel of the connectivity check (mm)
PIXEL = 0.1
#: The most pixels of a check (coarser pixels beyond)
MAX_PIXELS = 30_000_000
#: Lengths below this (mm) are contact
_TOL = 1e-6


@dataclass(frozen=True)
class Issue:
    """A fault of a pattern: its kind, its message, where it is (mm, in the frame of the
    sheet) and the pieces involved (``cuts[i]``, ``holes[i]``)."""

    kind: str
    message: str
    location: tuple[float, float] | None = None
    pieces: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "message": self.message,
            "location": None if self.location is None else [round(v, 4) for v in self.location],
            "pieces": list(self.pieces),
        }


#: The kinds of faults
KINDS = {
    "clamped": "a piece reaches a clamped end",
    "outside": "a cut leaves the sheet",
    "crossing": "cuts of zero width cross or touch, or the sides of a hole or a solid cross",
    "into_hole": "a cut of zero width runs into a hole or a slot",
    "ligament": "a ligament narrower than the minimum width between two pieces",
    "edge": "a ligament narrower than the minimum width between a piece and a free edge",
    "split": "the clamped ends are no longer joined through material",
    "loose": "a piece of material is cut loose from both clamped ends",
}


@dataclass(frozen=True)
class CheckReport:
    """The validity of a pattern: ``valid`` where it has no fault, the faults
    (``issues``), and the canonical string and geometry key of the design."""

    valid: bool
    issues: tuple[Issue, ...]
    canonical: str
    key: str
    length: float
    width: float
    min_width: float
    pixel: float
    counts: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.valid

    def kinds(self) -> set[str]:
        return {issue.kind for issue in self.issues}

    def as_dict(self) -> dict:
        return {
            "valid": self.valid,
            "canonical": self.canonical,
            "key": self.key,
            "sheet": [self.length, self.width],
            "min_width": self.min_width,
            "pixel": self.pixel,
            "counts": dict(self.counts),
            "issues": [issue.as_dict() for issue in self.issues],
        }

    def __str__(self) -> str:
        head = (
            f"{self.canonical[:60]}{'...' if len(self.canonical) > 60 else ''} on "
            f"{self.length:g} x {self.width:g} mm (key {self.key}): "
        )
        if self.valid:
            return head + "valid"
        lines = [head + f"{len(self.issues)} fault{'s' if len(self.issues) > 1 else ''}"]
        lines += [f"  - {issue.message}" for issue in self.issues]
        return "\n".join(lines)


def _at(p) -> str:
    return f"near ({p[0]:.1f}, {p[1]:.1f})"


def _width(value: float) -> str:
    return f"{value:.2f} mm"


@dataclass
class _Piece:
    """A piece as segments: the cut of zero width (its segments) or a removed region (its
    polygons, and their sides)."""

    name: str
    line: bool
    polygons: list = field(default_factory=list)
    segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 2)))

    @property
    def points(self) -> np.ndarray:
        return self.segments.reshape(-1, 2)

    def box(self) -> np.ndarray:
        p = self.points
        return np.concatenate([p.min(axis=0), p.max(axis=0)])


def _pieces(pattern: Pattern) -> list[_Piece]:
    out = []
    segs, owner = line_segments(pattern)
    for i in np.unique(owner):
        out.append(_Piece(f"cuts[{i}]", True, segments=segs[owner == i]))
    grouped: dict[str, list] = {}
    for name, polygon in removed_polygons(pattern):
        grouped.setdefault(name, []).append(polygon)
    for name, polygons in grouped.items():
        sides = np.concatenate([edges_of(p) for p in polygons])
        out.append(_Piece(name, False, polygons, sides))
    return out


def _region_contact(line: _Piece, region: _Piece) -> tuple[bool, np.ndarray | None]:
    """Whether a cut of zero width runs into a removed region (a point of it strictly
    inside, or a crossing of its sides), and where."""
    a, b = line.segments[:, 0], line.segments[:, 1]
    sa, sb = region.segments[:, 0], region.segments[:, 1]
    m, k = len(a), len(sa)
    cross = segments_cross(
        np.repeat(a, k, axis=0), np.repeat(b, k, axis=0), np.tile(sa, (m, 1)), np.tile(sb, (m, 1))
    )
    if cross.any():
        i = int(np.flatnonzero(cross)[0])
        _, where = segment_distances(a[i // k], b[i // k], sa[i % k], sb[i % k])
        return True, where
    # sample the segments: a point strictly inside a polygon, away from its sides
    t = np.linspace(0.0, 1.0, 9)
    samples = (a[:, None, :] + t[None, :, None] * (b - a)[:, None, :]).reshape(-1, 2)
    for polygon in region.polygons:
        inside = in_polygon(samples, polygon)
        if inside.any():
            p = samples[inside]
            d, _ = segment_distances(
                np.repeat(p, k, axis=0),
                np.repeat(p, k, axis=0),
                np.tile(sa, (len(p), 1)),
                np.tile(sb, (len(p), 1)),
            )
            deep = d.reshape(len(p), k).min(axis=1) > _TOL
            if deep.any():
                return True, p[np.flatnonzero(deep)[0]]
    return False, None


def _distance(p: _Piece, q: _Piece) -> tuple[float, np.ndarray]:
    a, b = p.segments, q.segments
    m, k = len(a), len(b)
    d, where = segment_distances(
        np.repeat(a[:, 0], k, axis=0),
        np.repeat(a[:, 1], k, axis=0),
        np.tile(b[:, 0], (m, 1)),
        np.tile(b[:, 1], (m, 1)),
    )
    i = int(np.argmin(d))
    dist, at = float(d[i]), where[i]
    # a region within another: in contact
    for inner, outer in ((p, q), (q, p)):
        if not outer.line and dist > _TOL:
            for polygon in outer.polygons:
                if in_polygon(inner.points[:1], polygon).any():
                    return 0.0, inner.points[0]
    return dist, at


def _pairs(boxes: np.ndarray, reach: float) -> list[tuple[int, int]]:
    """The pairs of boxes ``(xmin, ymin, xmax, ymax)`` closer than ``reach`` (sweep along
    x)."""
    order = np.argsort(boxes[:, 0])
    out = []
    active: list[int] = []
    for i in order:
        x0 = boxes[i, 0] - reach
        active = [j for j in active if boxes[j, 2] >= x0]
        for j in active:
            if boxes[j, 1] <= boxes[i, 3] + reach and boxes[i, 1] <= boxes[j, 3] + reach:
                out.append((min(i, j), max(i, j)))
        active.append(i)
    return sorted(out)


def _self_crossings(pattern: Pattern) -> list[Issue]:
    out = []
    for i, cut in enumerate(pattern.cuts):
        if cut.kerf > 0.0 or len(cut.points) < 3:
            continue
        p = np.asarray(cut.points, dtype=float)
        a, b = p[:-1], p[1:]
        n = len(a)
        closed = np.linalg.norm(p[0] - p[-1]) <= _TOL
        found = None
        for s in range(n):
            for t in range(s + 1, n):
                if closed and s == 0 and t == n - 1 and n > 2:
                    # the ends of a closed cut meet: only an overlap beyond them is a fault
                    u, v = b[s] - a[s], a[t] - b[t]
                    if np.dot(u, v) > 0 and abs(u[0] * v[1] - u[1] * v[0]) <= _TOL * np.linalg.norm(
                        u
                    ) * np.linalg.norm(v):
                        found = a[0]
                    continue
                if t == s + 1:
                    u, v = b[s] - a[s], b[t] - a[t]
                    if np.dot(u, v) < 0 and abs(u[0] * v[1] - u[1] * v[0]) <= _TOL * np.linalg.norm(
                        u
                    ) * np.linalg.norm(v):
                        found = b[s]
                    continue
                d, where = segment_distances(a[s], b[s], a[t], b[t])
                if float(d) <= _TOL:
                    found = where
            if found is not None:
                break
        if found is not None:
            out.append(
                Issue(
                    "crossing",
                    f"cuts[{i}] crosses itself {_at(found)}: make it a slot (a kerf)",
                    tuple(map(float, found)),
                    (f"cuts[{i}]",),
                )
            )
    polygons = [(f"holes[{i}]", h.points) for i, h in enumerate(pattern.holes)]
    polygons += [(f"solids[{i}]", s.points) for i, s in enumerate(pattern.solids)
                 if s.shape == "polygon"]  # fmt: skip
    for name, points in polygons:
        found = polygon_crossing(points, _TOL)
        if found is not None:
            out.append(
                Issue(
                    "crossing",
                    f"the sides of {name} cross {_at(found)}: a polygon that is not simple",
                    tuple(map(float, found)),
                    (name,),
                )
            )
    return out


def check(
    design: str | Design | Pattern,
    length: float | None = None,
    width: float | None = None,
    *,
    min_width: float = MIN_WIDTH,
    pixel: float | None = None,
    connectivity: bool = True,
) -> CheckReport:
    """The faults of a design on a sheet of ``length`` (along the pull) by ``width`` (a
    :class:`Pattern` carries its sheet): a :class:`CheckReport`, valid where it has none.
    ``min_width``: the narrowest ligament (mm); ``pixel``: that of the connectivity check
    (0.1 mm, or a quarter of ``min_width`` below 0.4 mm); ``connectivity``: whether to
    check that the clamped ends are joined and that no piece is cut loose."""
    if isinstance(design, Pattern):
        pattern = design
        canonical = design.text or ""
    else:
        if length is None or width is None:
            raise ValueError("a check is made on a sheet: give its length and width")
        d = parse(design)
        pattern = d.pattern(length, width)
        canonical = d.canonical
    if not min_width > 0.0:
        raise ValueError("the minimum width of a ligament must be positive")
    L, W = pattern.length, pattern.width
    if pixel is None:
        pixel = PIXEL if min_width >= 0.4 else 0.25 * min_width
    pixel = max(float(pixel), (L * W / MAX_PIXELS) ** 0.5)
    issues: list[Issue] = []

    pieces = _pieces(pattern)
    # clamped ends and the sheet
    for piece in pieces:
        pts = piece.points
        for x, end in ((0.0, "x = 0"), (L, "x = L")):
            reach = pts[:, 0] <= x + _TOL if x == 0.0 else pts[:, 0] >= x - _TOL
            if reach.any():
                p = (x, float(pts[np.flatnonzero(reach)[0], 1]))
                issues.append(
                    Issue(
                        "clamped",
                        f"{piece.name} reaches the clamped end {end} {_at(p)}",
                        p,
                        (piece.name,),
                    )
                )
    for i, cut in enumerate(pattern.cuts):
        pts = np.asarray(cut.points, dtype=float)
        out = (pts[:, 1] < -_TOL) | (pts[:, 1] > W + _TOL)
        if out.any():
            p = pts[np.flatnonzero(out)[0]]
            issues.append(
                Issue(
                    "outside",
                    f"cuts[{i}] leaves the sheet {_at(p)}",
                    tuple(map(float, p)),
                    (f"cuts[{i}]",),
                )
            )

    # pairs of pieces: crossings, cuts into holes, ligaments
    issues += _self_crossings(pattern)
    if pieces:
        boxes = np.array([np.r_[pc.box()[:2], pc.box()[2:]] for pc in pieces])
        for i, j in _pairs(boxes, min_width):
            p, q = pieces[i], pieces[j]
            names = (p.name, q.name)
            if p.line and q.line:
                dist, at = _distance(p, q)
                if dist <= _TOL:
                    issues.append(
                        Issue(
                            "crossing",
                            f"cuts of zero width {p.name} and {q.name} meet {_at(at)}: "
                            "where cuts meet they must be slots (a kerf)",
                            tuple(map(float, at)),
                            names,
                        )
                    )
                    continue
            elif p.line or q.line:
                line, region = (p, q) if p.line else (q, p)
                into, at = _region_contact(line, region)
                if into:
                    issues.append(
                        Issue(
                            "into_hole",
                            f"{line.name} runs into {region.name} {_at(at)}",
                            tuple(map(float, at)),
                            names,
                        )
                    )
                    continue
                dist, at = _distance(p, q)
            else:
                dist, at = _distance(p, q)
            if _TOL < dist < min_width - 1e-9:
                issues.append(
                    Issue(
                        "ligament",
                        f"ligament of {_width(dist)} < {min_width:g} mm between {p.name} "
                        f"and {q.name} {_at(at)}",
                        tuple(map(float, at)),
                        names,
                    )
                )
        # free edges
        for piece in pieces:
            pts = piece.points
            for edge, gap in (("bottom", pts[:, 1].min()), ("top", W - pts[:, 1].max())):
                if _TOL < gap < min_width - 1e-9:
                    k = int(np.argmin(pts[:, 1])) if edge == "bottom" else int(np.argmax(pts[:, 1]))
                    at = (float(pts[k, 0]), 0.5 * gap if edge == "bottom" else W - 0.5 * gap)
                    issues.append(
                        Issue(
                            "edge",
                            f"ligament of {_width(gap)} < {min_width:g} mm between {piece.name} "
                            f"and the {edge} edge {_at(at)}",
                            at,
                            (piece.name,),
                        )
                    )

    if connectivity:
        issues += _connectivity(pattern, pixel)
    counts = {"cuts": len(pattern.cuts), "holes": len(pattern.holes), "solids": len(pattern.solids)}
    return CheckReport(
        valid=not issues,
        issues=tuple(issues),
        canonical=canonical,
        key=pattern.key(),
        length=L,
        width=W,
        min_width=float(min_width),
        pixel=float(pixel),
        counts=counts,
    )


def _connectivity(pattern: Pattern, pixel: float) -> list[Issue]:
    mask, grid = material_mask(pattern, pixel)
    labels, n = ndimage.label(mask)
    if n == 0:
        return [Issue("split", "no material is left between the clamped ends")]
    left = set(np.unique(labels[:, 0])) - {0}
    right = set(np.unique(labels[:, -1])) - {0}
    issues = []
    if not left & right:
        near = np.zeros(mask.shape, dtype=bool)
        if left and right:
            a = ndimage.binary_dilation(np.isin(labels, list(left)), iterations=3)
            near = a & np.isin(labels, list(right))
        rows, cols = np.nonzero(near)
        if len(rows):
            k = len(rows) // 2
            at = tuple(map(float, grid.centre(rows[k], cols[k])[0]))
            where = " " + _at(at)
        else:
            at, where = None, ""
        issues.append(
            Issue(
                "split",
                "the clamped ends are no longer joined through material: the sheet "
                f"is cut in two{where}",
                at,
            )
        )
    held = left | right
    sizes = ndimage.sum_labels(np.ones_like(labels), labels, index=np.arange(1, n + 1))
    area = grid.dx * grid.dy
    loose = [k for k in range(1, n + 1) if k not in held and sizes[k - 1] >= 4]
    for k in sorted(loose, key=lambda k: -sizes[k - 1])[:20]:
        rows, cols = np.nonzero(labels == k)
        at = tuple(map(float, grid.centre(int(np.median(rows)), int(np.median(cols)))[0]))
        issues.append(
            Issue(
                "loose",
                f"a piece of {sizes[k - 1] * area:.2f} mm² is cut loose from both "
                f"clamped ends {_at(at)}",
                at,
            )
        )
    return issues
