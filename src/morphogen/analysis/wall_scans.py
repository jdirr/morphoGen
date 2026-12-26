"""Thin walls straightened out of their tomographies: the image of a wall built along a
curved path (a deposited wall, a tube, a shell of revolution cut by its slices) sampled in
its own frame, along the path, across the wall and up; its two faces, its thickness and the
drift of its mid-surface at every point; and the grey levels of its middle as a flat sheet,
in which :mod:`morphogen.analysis.crack_maps` finds the cracks.

**The path in the scan.** The path is that of the toolpath, or any line drawn along the
wall, closed or open. A scan is not in its frame: :func:`register_path` lays the path on
the section of the wall by the iterated closest points (Besl & McKay 1992): each point of
the section is paired with the nearest point of the path, the rotation and translation
that bring the pairs together are those of Kabsch (1976), and the pairs are made again.
The section of a wall of any thickness has its path in the middle, so that the points of
its two faces pull equally. The start is the best of four quarter turns, with the path as
it is or mirrored (the axes of a volume exported by a scanner may be left-handed).

The scatter of the X-rays inside a closed part pulls the section of a threshold inwards.
:func:`register_wall` lays the path so on one slice, finds the two faces of the wall about
it over several slices (below), and lays it again on the points half way between them, with
the lean of the wall in the scan.

**The frame of the wall.** :func:`straighten_wall` samples the slices of the volume at the
points ``p(s) + d n(s)``: ``s`` the length along the path, ``d`` the distance along its
normal ``n``, at the height ``z`` of each slice, by linear interpolation. The map keeps the
lengths on the path itself; at the distance ``d`` from a path of radius ``R`` it stretches
those along it by ``R / (R + d)``: 2.4 % at the faces of a wall 2 mm thick turned at 41 mm.

**The faces.** The grey levels of a dense wall vary: its skin is brighter than its core (the
hardening of the beam) and the air beside it may be half as bright as the metal (the
scatter inside a closed part), so that no single level parts them. A blurred step is
steepest, and passes through the half of its height, at its own place whatever the blur
and the levels on its sides. :meth:`StraightenedWall.faces` finds on each side of the wall the
steepest step of the grey levels averaged along the wall and up it, the first one met from
the middle that is not dwarfed by another, takes the level there as that of the face, and
places the face where the grey levels themselves, not averaged, cross it nearest to that
step, between two samples by linear interpolation.

Besl, P. J., McKay, N. D. (1992). A method for registration of 3-D shapes. IEEE Trans.
Pattern Anal. Mach. Intell. 14, 239-256. Kabsch, W. (1976). A solution for the best rotation
to relate two sets of vectors. Acta Cryst. A32, 922-923.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from morphogen.morphology.segmentation import otsu


def _resampled(path, step: float, closed: bool) -> tuple[np.ndarray, float]:
    """The points of a polyline at equal lengths along it, about ``step`` apart (the last
    point of a closed one left out), and their exact distance."""
    p = np.asarray(path, dtype=float).reshape(-1, 2)
    if closed and np.any(p[0] != p[-1]):
        p = np.vstack([p, p[:1]])
    legs = np.hypot(*np.diff(p, axis=0).T)
    keep = np.concatenate([[True], legs > 0])
    p, legs = p[keep], legs[legs > 0]
    if len(p) < 2:
        raise ValueError("the path of a wall needs two different points")
    s = np.concatenate([[0.0], np.cumsum(legs)])
    n = max(3 if closed else 1, round(s[-1] / step))
    at = np.linspace(0.0, s[-1], n + 1)
    at = at[:-1] if closed else at
    return np.column_stack([np.interp(at, s, p[:, k]) for k in (0, 1)]), float(s[-1] / n)


def _normals(points: np.ndarray, step: float, closed: bool, smooth: float) -> np.ndarray:
    """The unit normals of an equally sampled path, a quarter turn to the left of its
    direction, the direction averaged over a Gaussian of deviation ``smooth``."""
    if closed:
        t = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    else:
        t = np.gradient(points, axis=0)
    if smooth > 0:
        t = ndimage.gaussian_filter1d(
            t, smooth / step, axis=0, mode="wrap" if closed else "nearest"
        )
    t /= np.linalg.norm(t, axis=1)[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


@dataclass(frozen=True)
class PathFit:
    """A path laid on the section of a wall (:func:`register_path`): ``points`` where it lies
    in the scan, the ``rotation`` (2 x 2, a reflection when ``mirrored``) and ``shift`` that
    bring it there (``points = path @ rotation.T + shift``), the root mean square distance
    ``rms`` of the points of the section to it (the thickness over ``2 sqrt 3`` for a wall of
    constant thickness on its path), and, for a path laid on a whole wall
    (:func:`register_wall`), the ``tilt`` of the wall in the scan: the shift of its section
    per unit of height about the height ``middle``."""

    points: np.ndarray
    rotation: np.ndarray
    shift: np.ndarray
    rms: float
    tilt: tuple[float, float] = (0.0, 0.0)
    middle: float | None = None

    @property
    def mirrored(self) -> bool:
        return bool(np.linalg.det(self.rotation) < 0)

    def apply(self, path) -> np.ndarray:
        """Other points of the frame of the path, in that of the scan."""
        return np.asarray(path, dtype=float) @ self.rotation.T + self.shift


def _closest(line, tree, q, r, t, flip: float, iterations: int, precision: float):
    """The rigid motion ``(rms, r, t)`` that lays the points ``line`` (their ``tree``) on the
    points ``q``, from the motion ``(r, t)``: iterated closest points."""
    last = math.inf
    rms = last
    for _ in range(iterations):
        d, i = tree.query((q - t) @ r)  # the points brought back to the line, which stays
        rms = float(np.sqrt(np.mean(d * d)))
        if last - rms < precision:
            break
        last = rms
        a = line[i]
        u, _, vt = np.linalg.svd((a - a.mean(axis=0)).T @ (q - q.mean(axis=0)))
        sign = np.diag([1.0, flip * np.sign(np.linalg.det(vt.T @ u.T))])
        r = vt.T @ sign @ u.T
        t = q.mean(axis=0) - r @ a.mean(axis=0)
    return rms, r, t


def register_path(section, path, *, spacing=1.0, closed: bool = True, mirror: bool = True,
                  points: int = 4000, iterations: int = 200) -> PathFit:  # fmt: skip
    """The path of a wall laid on a section of it.

    ``section``: the points of the wall, ``(n, 2)``, or a binary image of them (first axis x,
    second y, ``spacing`` apart, the centre of its first pixel at the origin); ``path``: the
    points of the path, in the same unit; ``mirror``: try the path mirrored too; ``points``:
    the most points of the section used, drawn evenly.
    """
    q = np.asarray(section)
    if q.dtype == bool:
        q = np.argwhere(q) * np.broadcast_to(np.asarray(spacing, dtype=float), (2,))
    q = np.asarray(q, dtype=float).reshape(-1, 2)
    if len(q) < 3:
        raise ValueError("register_path: the section of the wall has fewer than three points")
    q = q[np.linspace(0, len(q) - 1, min(len(q), points)).astype(int)]
    p = np.asarray(path, dtype=float).reshape(-1, 2)
    span = float(np.hypot(*np.ptp(p, axis=0)))
    line, _ = _resampled(p, span / 2000, closed)
    tree = cKDTree(line)
    fine = 1e-9 * span
    few = q[np.linspace(0, len(q) - 1, min(len(q), 400)).astype(int)]
    starts = []
    for flip in (1.0, -1.0) if mirror else (1.0,):
        for quarter in range(4):
            c, s = (1, 0, -1, 0)[quarter], (0, 1, 0, -1)[quarter]
            r = np.array([[c, -s], [s, c]], dtype=float) @ np.diag([flip, 1.0])
            turned = line @ r.T
            box = 0.5 * (turned.min(axis=0) + turned.max(axis=0))
            t = 0.5 * (q.min(axis=0) + q.max(axis=0)) - box
            starts.append((*_closest(line, tree, few, r, t, flip, iterations, 1e-6 * span), flip))
    # the best of them on few points, then on all; the first of those as good
    starts.sort(key=lambda b: b[0])
    best = None
    for rough, r, t, flip in starts:
        if rough > 1.2 * starts[0][0] + 1e-9 * span:
            break
        found = _closest(line, tree, q, r, t, flip, iterations, fine)
        if best is None or found[0] < best[0] * (1 - 1e-3):
            best = found
    rms, r, t = best
    return PathFit(p @ r.T + t, r, t, rms)


def register_wall(volume, path, *, spacing=1.0, half_width: float,
                  closed: bool = True, mirror: bool = True, slices: int = 9,
                  core: float | None = None) -> PathFit:  # fmt: skip
    """The path of a wall laid on its mid-surface in a scan (see the module).

    ``volume``, ``spacing`` and ``half_width``: those of :func:`straighten_wall`; ``slices``:
    the number of slices read, evenly over the middle 80 % of the height; ``core``: that of
    :meth:`StraightenedWall.faces`."""
    h = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    nz = volume.shape[2]
    k = np.unique(np.linspace(0.1 * (nz - 1), 0.9 * (nz - 1), max(1, slices)).astype(int))
    grey = np.asarray(volume[:, :, nz // 2], dtype=np.float32)
    metal, n = ndimage.label(grey > otsu(grey))
    if n > 1:
        metal = metal == 1 + np.argmax(np.bincount(metal.ravel())[1:])
    fit = register_path(metal > 0, path, spacing=h[:2], closed=closed, mirror=mirror, points=1000)
    p = np.asarray(path, dtype=float).reshape(-1, 2)
    tilt = np.zeros(2)
    for _ in range(2):
        wall = straighten_wall(volume, fit.points, spacing=h, half_width=half_width,
                               closed=closed, tilt=tilt, heights=k)  # fmt: skip
        middle = wall.middle(core=core)
        off = middle - np.nanmedian(middle)
        ok = np.abs(off) <= 3.0 * 1.4826 * np.nanmedian(np.abs(off)) + 1e-9
        if ok.sum() < 10:
            raise ValueError("register_wall: the faces of the wall are not found; try another "
                             "half_width or core")  # fmt: skip
        line, ds = _resampled(fit.points, wall.spacing[0], closed)
        normal = _normals(line, ds, closed, 0.5)
        i, j = np.nonzero(ok)
        # the lean first: the shift of the mid-surface along its normal, linear in height
        level = wall.up[j] - wall.up.mean()
        if len(k) > 1:
            rows = np.column_stack([normal[i] * level[:, None], normal[i]])
            tilt = tilt + np.linalg.lstsq(rows, middle[i, j], rcond=None)[0][:2]
            shift = level[:, None] * np.linalg.lstsq(rows, middle[i, j], rcond=None)[0][:2]
        else:
            shift = 0.0
        points = line[i] + middle[i, j][:, None] * normal[i] - shift
        # moved a little from where it lies: the pairs of nearest points are near the right ones
        points = points[np.linspace(0, len(points) - 1, min(len(points), 2000)).astype(int)]
        dense, _ = _resampled(fit.points, wall.length / 4000, closed)
        rms, r, t = _closest(dense, cKDTree(dense), points, np.eye(2), np.zeros(2), 1.0, 200,
                             1e-9 * wall.length)  # fmt: skip
        r, t = r @ fit.rotation, r @ fit.shift + t
        fit = PathFit(p @ r.T + t, r, t, rms, (float(tilt[0]), float(tilt[1])),
                      float(wall.up.mean()))  # fmt: skip
    return fit


@dataclass
class StraightenedWall:
    """A wall in its own frame (:func:`straighten_wall`): ``grey``, the grey levels ``(along,
    across, up)``; ``along``, ``across`` and ``up``, the positions of its samples (the
    lengths along the path, the distances from it along its normal, the heights);
    ``closed``, whether the wall closes on itself along the path."""

    grey: np.ndarray
    along: np.ndarray
    across: np.ndarray
    up: np.ndarray
    closed: bool
    _faces: dict = field(default_factory=dict, repr=False)

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(float(a[1] - a[0]) if len(a) > 1 else 1.0
                     for a in (self.along, self.across, self.up))  # fmt: skip

    @property
    def length(self) -> float:
        """The length of the path."""
        ds = self.spacing[0]
        return float(ds * len(self.along) if self.closed else self.along[-1] - self.along[0])

    def faces(self, *, core: float | None = None, smooth: float | None = None,
              reach: float | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The distances from the path of the two faces of the wall at each ``(along, up)``,
        the one on the right of the path first (NaN where none is found).

        ``core``: the distance on both sides of the path that is surely in the wall, where no
        face is sought (a quarter of the window sampled by default); ``smooth``: the deviation
        of the Gaussian that averages the grey levels along the wall and up it to find the
        steps (eight samples by default); ``reach``: the farthest that a face lies from the
        step of these averages (four samples across by default)."""
        ds, step, dz = self.spacing
        core = 0.25 * float(self.across[-1]) if core is None else float(core)
        smooth = 8.0 * step if smooth is None else float(smooth)
        reach = 4.0 * step if reach is None else float(reach)
        key = (core, smooth, reach)
        if key not in self._faces:
            q = ndimage.gaussian_filter(
                self.grey, (smooth / ds, 1.0, smooth / dz), output=np.float32,
                mode=("wrap" if self.closed else "nearest", "nearest", "nearest"),
            )  # fmt: skip
            self._faces[key] = tuple(
                _face(self.grey, q, self.across, side, core, reach) for side in (-1, 1)
            )
        return self._faces[key]

    def thickness(self, **options) -> np.ndarray:
        """The thickness of the wall at each ``(along, up)`` (the options of :meth:`faces`)."""
        low, high = self.faces(**options)
        return high - low

    def middle(self, **options) -> np.ndarray:
        """The distance of the mid-surface of the wall from the path at each ``(along, up)``
        (the options of :meth:`faces`)."""
        low, high = self.faces(**options)
        return 0.5 * (low + high)

    def sheet(self, depths=(0.25, 0.75), *, band=None, samples: int = 7,
              flatten: float | None = None, **options) -> np.ndarray:  # fmt: skip
        """The grey levels of the wall averaged through a part of its thickness, as a flat
        image ``(along, up)``.

        ``depths``: the part, from 0 (the face on the right of the path) to 1 (the other
        one), the faces smoothed over 1 mm (:func:`smooth_face`), which the cracks do not
        break; or ``band``: the distances from the path between which to average, for a scan
        that shows only one of the faces; ``samples``: the depths averaged; ``flatten``: divide
        by the mean of the wall over a Gaussian of this deviation, which leaves 1 where the
        metal is sound and takes out the slow drifts of a scan (the hardening of the beam,
        the shades of a dense part). NaN where there is no wall: where a face is missing, or,
        for a ``band``, where the grey level, averaged over 1 mm, falls below half of its
        median. The other options are those of :meth:`faces`."""
        spacing = self.spacing[::2]
        a, b = (float(v) for v in (depths if band is None else band))
        shape = (len(self.along), len(self.up))
        if band is None:
            if not 0 <= a <= b <= 1:
                raise ValueError(f"sheet: depths must rise within [0, 1], got {depths!r}")
            low, high = (smooth_face(f, spacing, closed=self.closed) for f in self.faces(**options))
        else:
            if not self.across[0] <= a <= b <= self.across[-1]:
                raise ValueError(f"sheet: a band within the window sampled, got {band!r}")
            low, high = np.zeros(shape), np.ones(shape)
        d0, step = self.across[0], self.spacing[1]
        out = np.zeros(shape)
        for u in np.linspace(a, b, max(1, int(samples))):
            at = (low + u * (high - low) - d0) / step
            i = np.clip(np.nan_to_num(np.floor(at)), 0, len(self.across) - 2).astype(np.int64)
            f = at - i
            g0 = np.take_along_axis(self.grey, i[:, None, :], axis=1)[:, 0]
            g1 = np.take_along_axis(self.grey, i[:, None, :] + 1, axis=1)[:, 0]
            out += (1 - f) * g0 + f * g1
        out /= max(1, int(samples))
        if band is not None:
            size = [2 * max(1, round(0.5 / s)) + 1 for s in spacing]
            mode = ("wrap" if self.closed else "nearest", "nearest")
            mean = ndimage.uniform_filter(out, size, mode=mode)
            out = np.where(mean >= 0.5 * np.median(mean), out, np.nan)
        if flatten is not None:
            out /= background(out, flatten, spacing, closed=self.closed)
        return out


def background(sheet, width: float, spacing, *, closed: bool = False) -> np.ndarray:
    """The mean of an image ``(along, up)`` over a Gaussian of deviation ``width``, its NaN
    left out (the image wrapped along its first axis when ``closed``)."""
    sheet = np.asarray(sheet, dtype=float)
    ok = np.isfinite(sheet)
    sigma = [width / s for s in spacing]
    mode = ("wrap" if closed else "constant", "constant")
    top = ndimage.gaussian_filter(np.where(ok, sheet, 0.0), sigma, mode=mode)
    share = ndimage.gaussian_filter(ok.astype(float), sigma, mode=mode)
    return np.where(ok, top / np.maximum(share, 1e-12), np.nan)


def smooth_face(face, spacing, *, width: float = 1.0, closed: bool = False) -> np.ndarray:
    """A face of a wall, ``(along, up)``, without its local errors: its median over a square
    of side ``width``, NaN where less than half of that square holds a face. A crack that
    opens a gap in the face, narrower than half of the square, leaves it whole."""
    face = np.asarray(face, dtype=float)
    ok = np.isfinite(face)
    if not ok.any():
        return face
    r = [max(1, round(0.5 * width / s)) for s in spacing]
    near = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    pad = ((r[0], r[0]), (0, 0))
    mode = "wrap" if closed else "edge"
    size = (2 * r[0] + 1, 2 * r[1] + 1)
    full = ndimage.median_filter(np.pad(face[tuple(near)], pad, mode=mode), size, mode="nearest")
    share = ndimage.uniform_filter(np.pad(ok.astype(float), pad, mode=mode), size, mode="nearest")
    keep = slice(r[0], r[0] + len(face))
    return np.where(share[keep] >= 0.5, full[keep], np.nan)


def _face(grey, smooth, across, side: int, core: float, reach: float) -> np.ndarray:
    """The face of a wall on one side of its path (``side`` -1 or 1): see
    :meth:`StraightenedWall.faces`."""
    step = float(across[1] - across[0])
    out_of_core = np.flatnonzero(side * across >= core - 1e-9)[::side]  # going outwards
    if len(out_of_core) < 3:
        raise ValueError("faces: the core leaves fewer than three samples of the window")
    q = smooth[:, out_of_core]
    d = np.abs(across[out_of_core])
    fall = q[:, :-1] - q[:, 1:]  # between two samples, positive where the metal ends
    peak = np.zeros(fall.shape, dtype=bool)
    peak[:, 1:-1] = (fall[:, 1:-1] >= fall[:, :-2]) & (fall[:, 1:-1] > fall[:, 2:])
    strong = peak & (fall > 0.4 * np.where(peak, fall, 0).max(axis=1, keepdims=True))
    found = strong.any(axis=1)
    i = np.argmax(strong, axis=1)
    take = np.take_along_axis
    # the steepest place between the samples: the top of the parabola through three slopes
    i = np.clip(i, 1, fall.shape[1] - 2)
    a, b, c = (take(fall, (i + m)[:, None], 1)[:, 0] for m in (-1, 0, 1))
    bend = a - 2.0 * b + c
    shift = np.clip(
        np.where(bend < 0, 0.5 * (a - c) / np.where(bend < 0, bend, -1.0), 0.0), -0.5, 0.5
    )
    t = i + 0.5 + shift
    m = np.floor(t).astype(np.int64)
    t = t - m
    level = (1.0 - t) * take(q, m[:, None], 1)[:, 0] + t * take(q, m[:, None] + 1, 1)[:, 0]
    place = d[m] + t * step
    # the crossing of that level by the grey levels themselves, nearest to the step
    g = grey[:, out_of_core]
    cross = (g[:, :-1] > level[:, None]) & (g[:, 1:] <= level[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        part = (g[:, :-1] - level[:, None]) / (g[:, :-1] - g[:, 1:])
    spot = d[:-1][None, :, None] + step * part
    far = np.where(cross, np.abs(spot - place[:, None]), np.inf)
    j = np.argmin(far, axis=1)[:, None]
    near = take(far, j, 1)[:, 0] <= reach
    return np.where(found & near, side * take(spot, j, 1)[:, 0], np.nan)


def straighten_wall(volume, path, *, spacing=1.0, half_width: float, step: float | None = None,
                    closed: bool = True, smooth: float = 0.5, tilt=None,
                    heights=None) -> StraightenedWall:  # fmt: skip
    """The image of a wall in its own frame.

    ``volume``: the grey levels, ``(nx, ny, nz)`` (an array, or a memory map: its slices are
    read one at a time), ``spacing`` the size of its voxels, one or three; ``path``: the
    path of the wall in the plane of the slices, in the unit of the spacing, the centre of
    the first voxel at the origin, or the :class:`PathFit` of a toolpath laid on it
    (:func:`register_wall`), with its tilt;
    ``half_width``: the distance sampled on each side of the path; ``step``: the distance
    between the samples along and across (the smaller size of the voxels in the plane by
    default); ``smooth``: the deviation of the Gaussian over which the direction of the
    path is averaged, which opens the corners; ``tilt``: the shift of the path per unit of
    height about the middle of the slices read, of a wall that leans in the scan;
    ``heights``: the slices read, all by default.
    """
    if getattr(volume, "ndim", 0) != 3:
        raise ValueError("straighten_wall: the volume must have three axes")
    h = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    if step is None:
        step = float(min(h[0], h[1]))
    if not (half_width > 0 and step > 0):
        raise ValueError("straighten_wall: half_width and step must be positive")
    middle = None
    if isinstance(path, PathFit):
        tilt = path.tilt if tilt is None else tilt
        path, middle = path.points, path.middle
    tilt = np.zeros(2) if tilt is None else np.asarray(tilt, dtype=float)
    line, ds = _resampled(path, step, closed)
    normals = _normals(line, ds, closed, smooth)
    nd = max(1, math.ceil(half_width / step - 1e-9))
    across = step * np.arange(-nd, nd + 1)
    slices = np.arange(volume.shape[2]) if heights is None else np.asarray(heights, dtype=int)
    up = slices * h[2]
    grey = np.empty((len(line), len(across), len(slices)), dtype=np.float32)
    points = line[:, None, :] + across[None, :, None] * normals[:, None, :]
    middle = float(up.mean()) if middle is None else middle
    for k, i in enumerate(slices):
        lean = tilt * (up[k] - middle)
        at = np.moveaxis((points + lean) / h[:2], -1, 0)
        ndimage.map_coordinates(np.asarray(volume[:, :, i], dtype=np.float32), at,
                                output=grey[:, :, k], order=1, mode="nearest")  # fmt: skip
    return StraightenedWall(grey, ds * np.arange(len(line)), across, up, bool(closed))
