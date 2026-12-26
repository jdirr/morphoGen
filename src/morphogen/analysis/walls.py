"""The shape of a deposited wall, measured on its scan (theory notes §367).

A wall built bead by bead (directed energy deposition of a wire or a powder) is not a plate:
its faces are wavy, it thickens or thins with the height, its ends are thicker than its body,
it leans and bows. :func:`measure_wall` reads the surface of a scan (the triangles of an STL
file, on its substrate or not), finds the directions of the wall and gives a
:class:`WallScan`: the positions of its two faces on a regular grid, and from them

* its **thickness** at each point, and its means: the thickness that weighs as much, and the
  thicknesses of the flat plates as stiff in tension and in bending, between two bounds
  (:meth:`WallScan.equivalent_thickness`);
* its **waviness**: what each face keeps once its tilt and its bow are taken off, and the
  lengths of its waves along the wall and up (:meth:`WallScan.waviness`);
* the **plate that it holds**: the thickest plate with flat and parallel faces that can be
  machined out of it (:meth:`WallScan.machined`), and the share of the metal it keeps.

::

    import morphogen as mg
    from morphogen.analysis.walls import measure_wall

    wall = measure_wall(mg.io.read_stl("wall.stl"))
    print(wall.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["WallScan", "measure_wall"]


@dataclass(frozen=True)
class WallScan:
    """The two faces of a wall on a grid.

    ``along`` and ``up`` are the coordinates (the unit of the scan) of the columns and the
    rows of the grid, along the wall and up from its foot; ``right`` and ``left`` the
    positions of the faces across the wall, arrays ``(len(along), len(up))`` with NaN where
    the scan does not show them. ``axes`` holds the unit vectors along, across and up in the
    frame of the scan and ``origin`` the point of the scan where the three coordinates
    vanish; ``height`` is the height of the top of the wall, ``length`` its length and
    ``volume`` the metal that stands above the part left out at its foot, its ends and its
    top included, less what the holes of the scan hide (NaN when they are not known).
    """

    along: np.ndarray
    up: np.ndarray
    right: np.ndarray
    left: np.ndarray
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    height: float = float("nan")
    length: float = float("nan")
    volume: float = float("nan")

    def __post_init__(self):
        shape = (len(self.along), len(self.up))
        if np.shape(self.right) != shape or np.shape(self.left) != shape:
            raise ValueError(f"WallScan: faces of shape {shape}, as the grid")
        if not np.isfinite(self.thickness).any():
            raise ValueError("WallScan: no point where the two faces are seen")

    @property
    def thickness(self) -> np.ndarray:
        """The distance of the two faces at each point of the grid (NaN if one is missing)."""
        return np.asarray(self.right) - np.asarray(self.left)

    @property
    def coverage(self) -> float:
        """The share of the grid where the two faces are seen."""
        return float(np.isfinite(self.thickness).mean())

    def profile(self) -> np.ndarray:
        """The mean thickness of each row, from the foot to the top."""
        t = self.thickness
        seen = np.isfinite(t)
        count = seen.sum(axis=0)
        return np.where(count, np.where(seen, t, 0.0).sum(axis=0) / np.maximum(count, 1), np.nan)

    def _filled(self, face: np.ndarray) -> np.ndarray:
        """A face with its missing points taken from their nearest neighbour."""
        from scipy.ndimage import distance_transform_edt

        face = np.asarray(face, dtype=float)
        missing = ~np.isfinite(face)
        if not missing.any():
            return face
        nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
        return face[tuple(nearest)]

    def equivalent_thickness(self, loading: str = "tension", axis: str = "up") -> tuple:
        """The thickness of the flat plate as stiff as the wall in ``"tension"`` or in
        ``"bending"`` along ``axis`` (``"up"``, across the layers, or ``"along"``), as a
        lower and an upper bound (for strips without lateral contraction, the mid-plane of
        the wall taken flat).

        The stiffness of the wall at a point goes as ``t`` in tension and ``t³`` in bending.
        Strips side by side that do not share their load give the lower bound, each of them
        its parts in series; sections that stay straight give the upper one.
        """
        if loading not in ("tension", "bending"):
            raise ValueError(f"loading {loading!r}: 'tension' or 'bending'")
        if axis not in ("up", "along"):
            raise ValueError(f"axis {axis!r}: 'up' or 'along'")
        power = 1.0 if loading == "tension" else 3.0
        t = self._filled(self.thickness)
        t = t if axis == "up" else t.T  # the load goes along the second axis
        if not (t > 0).all():
            raise ValueError("equivalent_thickness: a wall thicker than 0 everywhere")
        stiffness = t**power
        lower = np.mean(1.0 / np.mean(1.0 / stiffness, axis=1))
        upper = 1.0 / np.mean(1.0 / np.mean(stiffness, axis=0))
        return float(lower ** (1.0 / power)), float(upper ** (1.0 / power))

    def residual(self, face: str = "right", degree: int = 2) -> np.ndarray:
        """A face (``"right"`` or ``"left"``) less its form, the polynomial of ``degree`` in the
        two coordinates that fits it best; positive outwards."""
        if face not in ("right", "left"):
            raise ValueError(f"face {face!r}: 'right' or 'left'")
        height = np.asarray(getattr(self, face), dtype=float)
        x, z = (_unit(v) for v in (self.along, self.up))
        terms = [np.outer(x**i, z**j).ravel() for i in range(degree + 1)
                 for j in range(degree + 1 - i)]  # fmt: skip
        basis, seen = np.column_stack(terms), np.isfinite(height.ravel())
        if seen.sum() < basis.shape[1]:
            raise ValueError("residual: too few points for this degree")
        fit = np.linalg.lstsq(basis[seen], height.ravel()[seen], rcond=None)[0]
        out = height - (basis @ fit).reshape(height.shape)
        return out if face == "right" else -out

    def waviness(self, face: str = "right", degree: int = 2) -> dict[str, float]:
        """The waviness of a face about its form (:meth:`residual`): ``rms`` (its Sq on the
        grid), ``peak`` (the highest point above the deepest), and the lengths ``along`` the
        wall and ``up`` over which its autocorrelation falls to 0.2, the threshold of the
        autocorrelation length of ISO 25178-2 (NaN if it does not fall that low over half of
        the grid)."""
        rest = self.residual(face, degree)
        seen = rest[np.isfinite(rest)]
        return {"rms": float(np.sqrt(np.mean(seen**2))), "peak": float(np.ptp(seen)),
                "along": _correlation_length(rest, 0, self.along),
                "up": _correlation_length(rest, 1, self.up)}  # fmt: skip

    def machined(self, clear: float = 1.0) -> dict[str, float]:
        """The thickest plate with flat and parallel faces inside the wall (over the grid):
        its ``thickness``, the ``share`` of the mean thickness that it keeps, and its
        ``lean`` and ``turn``, the slopes of its faces up and along the wall. ``clear`` is
        the share of the points of each face that lie outside the plate; below 1 the deepest
        ones are left as marks (a scan has stray points: 0.999 leaves out one in a
        thousand)."""
        from scipy.optimize import linprog

        if not 0.5 < clear <= 1.0:
            raise ValueError("machined: a share of clear points in (0.5, 1]")
        x, z = np.meshgrid(self.along, self.up, indexing="ij")
        faces = []
        for face, sign in ((self.right, 1.0), (self.left, -1.0)):
            depth = sign * np.asarray(face, dtype=float)
            seen = np.isfinite(depth)
            depth, px, pz = depth[seen], x[seen], z[seen]
            if clear < 1.0:  # the deepest points under the mean plane of the face
                plane = np.column_stack([np.ones(len(px)), px, pz])
                below = depth - plane @ np.linalg.lstsq(plane, depth, rcond=None)[0]
                keep = below >= np.quantile(below, 1.0 - clear)
                depth, px, pz = depth[keep], px[keep], pz[keep]
            faces.append(_lowest(px, pz, depth) * np.array([1.0, 1.0, sign]))
        # y0 + b x + c z + w <= right and y0 + b x + c z >= left, w the largest
        (rx, rz, ry), (lx, lz, ly) = (f.T for f in faces)
        above = np.column_stack([np.ones(len(rx)), rx, rz, np.ones(len(rx))])
        under = -np.column_stack([np.ones(len(lx)), lx, lz, np.zeros(len(lx))])
        found = linprog([0.0, 0.0, 0.0, -1.0], np.vstack([above, under]), np.r_[ry, -ly],
                        bounds=[(None, None)] * 4, method="highs")  # fmt: skip
        if not found.success:  # pragma: no cover - the program is always feasible
            raise RuntimeError(f"machined: {found.message}")
        _, turn, lean, gap = found.x
        # across the plate, and not along the axis of the grid
        thickness = max(gap, 0.0) / np.sqrt(1.0 + turn**2 + lean**2)
        return {"thickness": float(thickness), "lean": float(lean), "turn": float(turn),
                "share": float(thickness / np.nanmean(self.thickness))}  # fmt: skip

    def summary(self) -> dict[str, float]:
        """The measures of the wall:

        * its ``height``, ``length`` and ``volume``, and the ``coverage`` of the grid;
        * the mean ``thickness``, its standard deviation (``spread``), its lowest and highest
          5 % (``p5``, ``p95``), and its means over the lowest and the highest tenths of the
          rows (``foot`` and ``top``);
        * the ``waviness``, the root mean square of the two faces, and the lengths of its
          waves (``wave_along`` and ``wave_up``, means of the two faces);
        * the bounds of the equivalent thicknesses up the wall in tension and in bending
          (``tension_low``, ``tension_high``, ``bending_low``, ``bending_high``);
        * the thickness of the plate ``machined`` out of it, one point in a thousand left as
          a mark, and its ``share`` of the mean thickness."""
        t = self.thickness
        seen, rows = t[np.isfinite(t)], self.profile()
        tenth = max(1, len(rows) // 10)
        waves = [self.waviness(face) for face in ("right", "left")]
        tension, bending = (self.equivalent_thickness(k) for k in ("tension", "bending"))
        plate = self.machined(0.999)
        return {
            "height": float(self.height), "length": float(self.length),
            "volume": float(self.volume), "coverage": self.coverage,
            "thickness": float(seen.mean()), "spread": float(seen.std()),
            "p5": float(np.quantile(seen, 0.05)), "p95": float(np.quantile(seen, 0.95)),
            "foot": float(np.nanmean(rows[:tenth])), "top": float(np.nanmean(rows[-tenth:])),
            "waviness": float(np.sqrt(np.mean([w["rms"] ** 2 for w in waves]))),
            "wave_along": float(np.mean([w["along"] for w in waves])),
            "wave_up": float(np.mean([w["up"] for w in waves])),
            "tension_low": tension[0], "tension_high": tension[1],
            "bending_low": bending[0], "bending_high": bending[1],
            "machined": plate["thickness"], "share": plate["share"],
        }  # fmt: skip


def _unit(v) -> np.ndarray:
    """Coordinates brought to [-1, 1]."""
    v = np.asarray(v, dtype=float)
    half = 0.5 * np.ptp(v)
    return (v - v.min()) / half - 1.0 if half > 0 else np.zeros(len(v))


def _correlation_length(rest: np.ndarray, axis: int, along: np.ndarray, level: float = 0.2):
    """The lag along ``axis`` at which the autocorrelation of a field falls to ``level``, over
    the pairs of points that are both seen."""
    rest = np.moveaxis(rest, axis, 1)
    n = rest.shape[1]
    seen = np.isfinite(rest)
    values = np.where(seen, rest - rest[seen].mean(), 0.0)
    size = 2 * n
    pairs, products = (
        np.fft.irfft((np.abs(np.fft.rfft(v, size, axis=1)) ** 2).sum(axis=0), size)[: n // 2 + 1]
        for v in (seen.astype(float), values)
    )
    if not products[0] > 0 or pairs.min() < 0.5:
        return float("nan")
    rho = (products / pairs) / (products[0] / pairs[0])
    below = np.flatnonzero(rho <= level)
    if not len(below):
        return float("nan")
    k = int(below[0])
    lag = k - 1 + (rho[k - 1] - level) / (rho[k - 1] - rho[k])
    return float(lag * (along[1] - along[0]))


def _without_strays(face: np.ndarray, stray: float) -> np.ndarray:
    """A face without the points farther than ``stray`` from the median of the 5 x 5 cells
    around them (the edge of a hole of the scan, the folds of a drop)."""
    from scipy.ndimage import distance_transform_edt, median_filter

    missing = ~np.isfinite(face)
    if missing.all():
        return face
    nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
    filled = face[tuple(nearest)]
    return np.where(np.abs(filled - median_filter(filled, 5, mode="nearest")) > stray, np.nan, face)


def _lowest(x, z, y) -> np.ndarray:
    """The points of the lower convex hull of ``y(x, z)``: the only ones that a plane under
    all of them can touch."""
    from scipy.spatial import ConvexHull, QhullError

    points = np.column_stack([x, z, y])
    # a point far above closes the hull from below
    apex = [x.mean(), z.mean(), y.max() + 1e3 * (np.ptp(y) + np.ptp(x) + np.ptp(z) + 1.0)]
    try:
        kept = ConvexHull(np.vstack([points, apex])).vertices
    except QhullError:
        return points
    return points[kept[kept < len(points)]]


def _frame(centres, normals, areas, up, foot, lower):
    """The unit vectors along, across and up, and the height of the foot of the wall."""
    if up is None:  # the substrate: the direction that the most area faces
        rounded = np.round(normals * 8.0).astype(np.int64)
        _, which = np.unique(rounded, axis=0, return_inverse=True)
        total = np.bincount(which.ravel(), areas)
        up = (normals * areas[:, None])[which.ravel() == total.argmax()].sum(axis=0)
        for _ in range(5):
            up = up / np.linalg.norm(up)
            up = (normals * areas[:, None])[normals @ up > 0.98].sum(axis=0)
    up = np.asarray(up, dtype=float)
    if up.shape != (3,) or not np.linalg.norm(up) > 0:
        raise ValueError("measure_wall: up, a vector of three components")
    up = up / np.linalg.norm(up)
    heights = centres @ up
    if foot is None:  # the highest of the large flat areas (a table may show under it)
        flat = normals @ up > 0.98
        if not flat.any():
            raise ValueError("measure_wall: no face looks up; give the foot of the wall")
        count, edges = np.histogram(heights[flat], 100, weights=areas[flat])
        near = np.convolve(count, np.ones(3), mode="same")
        k = int(np.flatnonzero(near > 0.25 * near.max())[-1])
        k = max(range(max(k - 2, 0), k + 1), key=lambda i: near[i])
        level = flat & (heights >= edges[max(k - 1, 0)]) & (heights <= edges[min(k + 2, 100)])
        foot = float(np.average(heights[level], weights=areas[level]))
    wall = heights - foot > lower
    if wall.sum() < 3:
        raise ValueError(f"measure_wall: nothing stands more than {lower:g} above the foot")
    flat = centres[wall] - np.outer(centres[wall] @ up, up)
    flat = flat - np.average(flat, axis=0, weights=areas[wall])
    _, vectors = np.linalg.eigh((flat * areas[wall, None]).T @ flat)
    along = vectors[:, -1]
    along = along * np.sign(along[np.abs(along).argmax()])
    return along, np.cross(up, along), up, foot


def measure_wall(surface, *, up=None, foot: float | None = None, lower: float = 3.0,
                 margin: float = 15.0, top: float = 4.0, cell: float = 0.5,
                 stray: float = 1.0, height: float | None = None) -> WallScan:  # fmt: skip
    """A wall measured on its ``surface``, a :class:`~morphogen.mesh.surface.SurfaceMesh` of
    triangles whose normals look out of the metal (as :func:`morphogen.io.read_stl` reads
    them), in the unit of the scan (the defaults are in millimetres), and smaller than
    ``cell``, as those of a scan are.

    ``up`` is the direction of the build and ``foot`` the height of the substrate along it;
    by default the scan shows the substrate, and both are found on it: the direction that the
    most area faces, and the highest level with a large area (a quarter of the largest).
    The direction along the wall is that in which what stands more than ``lower`` above the
    substrate reaches farthest. Each face is the mean, in the cells of a grid of side
    ``cell``, of the triangles that look to its side, weighted by their areas; the grid leaves
    out the lowest ``lower`` (the fillet at the substrate), the highest ``top`` (the rounded
    last bead) and ``margin`` at each end, where the beads start and stop and the wall is
    thicker, the points of a face farther than ``stray`` from the median of those around them,
    and those where the wall would be thinner than a quarter of its median thickness (the
    edges of the holes of the scan). ``height`` replaces the height of the top, the
    highest point of the wall. What stands on the substrate beside the wall or beyond its ends
    is left out.
    """
    if not cell > 0:
        raise ValueError("measure_wall: a cell > 0")
    corners = np.asarray(surface.vertices, dtype=float)[surface.faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    kept = areas > 0
    corners, areas = corners[kept], areas[kept]
    normals = cross[kept] / (2.0 * areas[:, None])
    centres = corners.mean(axis=1)
    along, across, up, foot = _frame(centres, normals, areas, up, foot, lower)
    x, y, z = centres @ along, centres @ across, centres @ up - foot
    side = normals @ across
    # what stands beside the wall is left out: the points farther from its middle than four
    # times the distance of its faces
    middle, gap = _middle(y, side, areas, z > lower)
    near = (z > lower) & (np.abs(y - middle) < 4.0 * gap)
    # and what stands beyond its ends: the longest run of columns whose rows are mostly seen
    rows = _edges(lower, z[near].max(), 2.0 * cell)
    columns = _edges(x[near].min(), x[near].max(), 2.0 * cell)
    if len(rows) < 3 or len(columns) < 3:
        raise ValueError("measure_wall: the wall is smaller than two cells of the grid")
    seen = np.ones((len(columns) - 1, len(rows) - 1), dtype=bool)
    for sign in (1.0, -1.0):
        chosen = near & (sign * side > 0.3)
        seen &= np.isfinite(_gridded(x[chosen], z[chosen], y[chosen], areas[chosen], columns, rows))
    shown = seen.mean(axis=1)
    if shown.max() < 0.5:
        raise ValueError(
            "measure_wall: the two faces are not seen together over half of the height: "
            "triangles larger than the cell (refine them, or take a larger cell), or a scan "
            "of one face"
        )
    first, last = _longest(shown > 0.5 * shown.max())
    start, stop = columns[first], columns[last]
    near &= (x > start) & (x < stop)
    summit = float(z[near].max()) if height is None else float(height)
    near &= z < summit
    x0 = 0.5 * (start + stop)
    y0 = float(np.average(y[near], weights=areas[near]))
    x, y = x - x0, y - y0
    rows = _edges(lower, summit - top, cell)
    columns = _edges(start - x0 + margin, stop - x0 - margin, cell)
    if len(rows) < 3 or len(columns) < 3:
        raise ValueError("measure_wall: the wall is smaller than what is left out of it")
    faces = []
    for sign in (1.0, -1.0):
        chosen = near & (sign * side > 0.3)
        face = _gridded(x[chosen], z[chosen], y[chosen], areas[chosen], columns, rows)
        faces.append(_without_strays(face, stray))
    # at the edge of a hole of the scan, a cell may see the inside of the other face
    crossed = faces[0] - faces[1] < 0.25 * gap
    faces = [np.where(crossed, np.nan, face) for face in faces]
    return WallScan(
        along=0.5 * (columns[1:] + columns[:-1]), up=0.5 * (rows[1:] + rows[:-1]),
        right=faces[0], left=faces[1], axes=np.array([along, across, up]),
        origin=x0 * along + y0 * across + foot * up, height=summit, length=float(stop - start),
        # the divergence theorem: what looks up, down or along the wall adds nothing
        volume=float(np.sum((areas * side * y)[near])),
    )  # fmt: skip


def _middle(y, side, areas, chosen) -> tuple[float, float]:
    """The middle of the wall across and the distance of its faces: the medians, by area, of
    the positions of what looks to either side."""
    medians = []
    for sign in (1.0, -1.0):
        face = chosen & (sign * side > 0.3)
        if not face.any():
            raise ValueError("measure_wall: one face of the wall is not in the scan")
        order = np.argsort(y[face])
        total = np.cumsum(areas[face][order])
        medians.append(float(y[face][order][np.searchsorted(total, 0.5 * total[-1])]))
    right, left = medians
    if right <= left:
        raise ValueError("measure_wall: the normals look into the wall (swap the triangles)")
    return 0.5 * (right + left), right - left


def _gridded(x, z, y, areas, columns, rows) -> np.ndarray:
    """The mean of ``y``, weighted by the areas, in the cells of a grid (NaN where none is)."""
    i = np.searchsorted(columns, x, side="right") - 1
    j = np.searchsorted(rows, z, side="right") - 1
    shape = (len(columns) - 1, len(rows) - 1)
    inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    index, size = i[inside] * shape[1] + j[inside], shape[0] * shape[1]
    weight = np.bincount(index, areas[inside], size)
    total = np.bincount(index, (areas * y)[inside], size)
    out = np.divide(total, weight, out=np.full(size, np.nan), where=weight > 0)
    return out.reshape(shape)


def _longest(flags) -> tuple[int, int]:
    """The bounds of the longest run of true flags (the second not in it)."""
    steps = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)))
    starts, stops = steps[::2], steps[1::2]
    k = int(np.argmax(stops - starts))
    return int(starts[k]), int(stops[k])


def _edges(low: float, high: float, cell: float) -> np.ndarray:
    return low + cell * np.arange(int(max(high - low, 0.0) / cell + 1e-9) + 1)
