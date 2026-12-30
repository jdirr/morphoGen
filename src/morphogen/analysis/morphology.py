"""Chords, granulometry, local thickness, Euler characteristic and geometric tortuosity.

* *Chord lengths*: lengths of the runs of a phase along the lines of the grid (the
  linear sections of the phase). On periodic images, runs wrap around the faces; on
  other images, runs cut by the faces are left out.
* *Granulometry by openings*: fraction of the phase left by the opening with a ball of
  radius r (erosion then dilation, both exact Euclidean balls through distance
  transforms; Matheron 1975, Serra 1982). Its decrease with r is the size distribution of
  the phase; the *local thickness* of a voxel is twice the largest radius of an opening
  that keeps it (Hildebrand & Rüegsegger 1997): the pore sizes are the local thickness of
  the pores.
* *Euler characteristic* of a phase (6-connected voxels): number of components - tunnels +
  cavities, from the counts of voxels, pairs, squares and cubes of voxels (Ohser &
  Mücklich 2000); its density, with the volume fraction and the specific surface, gives
  three of the Minkowski functionals.
* *Geometric tortuosity*: shortest paths inside the phase (26-connected voxels, Euclidean
  steps) from one face of the box to the opposite face, divided by the distance between
  the faces; or, as a law (Thiedmann et al. 2009), the shortest paths along the skeleton
  of the phase from random points of a face to the opposite face, one length per point,
  with the radius of the largest ball rolled along each path and the area of the
  Voronoi cell of its point on the face (:func:`skeleton_tortuosity`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from morphogen.analysis.basic import indicator
from morphogen.kernels.distances import distance_map


def _periodic(image, periodic) -> bool:
    if periodic is not None:
        return bool(periodic)
    return bool(getattr(image, "periodic", False))


def _spacing(image) -> np.ndarray:
    return np.asarray(getattr(image, "spacing", (1.0, 1.0, 1.0)), dtype=float)


# -- chords ----------------------------------------------------------------------------------


def chord_lengths(image, phase: int = 1, axis: int = 0, *, periodic=None) -> np.ndarray:
    """Lengths of the chords of ``phase`` along ``axis`` (physical units)."""
    data = indicator(image, phase)
    lines = np.moveaxis(data, axis, -1).reshape(-1, data.shape[axis])
    n = lines.shape[1]
    h = _spacing(image)[axis]
    if _periodic(image, periodic):
        full = lines.all(axis=1)
        lines = lines[~full]  # lines inside the phase: chords longer than the box
        if not len(lines):
            return np.zeros(0)
        # start every line on a voxel outside the phase: no run wraps around
        shift = np.argmin(lines, axis=1)
        idx = (np.arange(n)[None, :] + shift[:, None]) % n
        lines = np.take_along_axis(lines, idx, axis=1)
        padded = np.pad(lines, ((0, 0), (1, 1)))
        d = np.diff(padded.astype(np.int8), axis=1)
        starts = np.nonzero(d == 1)
        ends = np.nonzero(d == -1)
        return (ends[1] - starts[1]).astype(float) * h
    padded = np.pad(lines, ((0, 0), (1, 1)))
    d = np.diff(padded.astype(np.int8), axis=1)
    _, s_col = np.nonzero(d == 1)
    _, e_col = np.nonzero(d == -1)
    keep = (s_col > 0) & (e_col < n)  # runs cut by the faces are left out
    return (e_col[keep] - s_col[keep]).astype(float) * h


def mean_chord_length(image, phase: int = 1, *, periodic=None) -> float:
    """Mean chord length of ``phase`` over the three axes (all chords pooled)."""
    chords = np.concatenate([chord_lengths(image, phase, a, periodic=periodic) for a in range(3)])
    return float(chords.mean()) if chords.size else float("nan")


# -- openings, granulometry, local thickness -------------------------------------------------------


def _distance(mask: np.ndarray, spacing, periodic: bool, pad: int) -> np.ndarray:
    """Euclidean distance from every voxel of ``mask`` to the nearest voxel outside it
    (periodic images: through the faces, up to ``pad`` voxels)."""
    if periodic and pad > 0:
        big = np.pad(mask, pad, mode="wrap")
        dist = ndimage.distance_transform_edt(big, sampling=spacing)
        return dist[pad:-pad, pad:-pad, pad:-pad]
    return ndimage.distance_transform_edt(mask, sampling=spacing)


@dataclass
class Granulometry:
    """Openings of a phase by balls of increasing radius."""

    radii: np.ndarray  # physical radii
    fractions: np.ndarray  # volume fraction of the phase kept by the opening of each radius
    thickness: np.ndarray  # local thickness (2 x largest opening radius) of each voxel

    @property
    def size_distribution(self) -> np.ndarray:
        """Volume fraction of the phase whose largest opening radius is each radius."""
        f = np.append(self.fractions, 0.0)
        return f[:-1] - f[1:]

    @property
    def mean_radius(self) -> float:
        """Mean of the radius of the largest ball (of the radii probed) containing a
        point of the phase."""
        dist = self.size_distribution
        return float(np.sum(dist * self.radii) / dist.sum()) if dist.sum() > 0 else float("nan")


def granulometry(image, phase: int = 1, radii=None, *, periodic=None) -> Granulometry:
    """Openings of ``phase`` by balls of the radii given (physical units; default: steps
    of half a voxel up to the largest inscribed ball). The opening of radius r is the
    union of the balls of radius r (the voxels closer than r to their centre) whose centre
    is at least r from the voxels outside the phase, as in the local thickness of
    Hildebrand & Rüegsegger (1997): a layer of n voxels has thickness n voxels. Each voxel
    gets the largest radius whose opening keeps it, so that the fractions kept decrease
    with the radius (discrete Euclidean balls do not make exact granulometries)."""
    mask = indicator(image, phase).astype(bool)
    h = _spacing(image)
    vol = max(int(mask.sum()), 1)
    hmin = float(h.min())
    around = _periodic(image, periodic) and not mask.all()

    def distance(inside):
        """From each voxel of a set to the nearest voxel outside it."""
        if around:
            return distance_map(~inside, h, True)
        return ndimage.distance_transform_edt(inside, sampling=h)

    dist = distance(mask)
    if radii is None:
        radii = hmin * (1.0 + 0.5 * np.arange(max(0, int(2.0 * (dist.max() / hmin - 1.0))) + 1))
    radii = np.sort(np.asarray(radii, dtype=float))
    radius = np.where(mask, 0.5 * hmin, 0.0)  # largest opening radius of every voxel
    for r in radii:
        # balls of radius r centred on voxels at least r from the voxels outside the
        # phase; each covers the voxels closer than r to its centre
        centres = dist >= r
        if not centres.any():
            break
        reach = distance(~centres)  # to the nearest centre
        radius[mask & (reach < r)] = r
    kept = radius[mask]
    fractions = np.array([np.count_nonzero(kept >= r) / vol for r in radii])
    return Granulometry(radii=radii, fractions=fractions, thickness=2.0 * radius)


def local_thickness(image, phase: int = 1, *, periodic=None) -> np.ndarray:
    """Local thickness of every voxel of ``phase`` (0 elsewhere)."""
    return granulometry(image, phase, periodic=periodic).thickness


# -- Euler characteristic ---------------------------------------------------------------------


def euler_characteristic(image, phase: int = 1, *, periodic=None) -> int:
    """Euler characteristic (number of components - tunnels + cavities) of ``phase``,
    6-connected (its complement 26-connected): vertices - edges + squares - cubes of the
    complex whose vertices are the voxels of the phase, edges their pairs of face
    neighbours, squares and cubes their 2 x 2 and 2 x 2 x 2 blocks (Ohser & Mücklich
    2000). Periodic images are counted on the torus. Objects closer than a voxel touch on
    the image: the estimate is biased by their contacts (for random objects, about half
    the number of pairs closer than a voxel)."""
    x = indicator(image, phase)
    if not _periodic(image, periodic):
        x = np.pad(x, 1)

    def nxt(a, axis):
        return np.roll(a, -1, axis=axis)

    vertices = int(x.sum())
    edges = sum(int((x & nxt(x, a)).sum()) for a in range(3))
    squares = 0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pair = x & nxt(x, a)
        squares += int((pair & nxt(pair, b)).sum())
    cubes = x & nxt(x, 0)
    cubes = cubes & nxt(cubes, 1)
    cubes = cubes & nxt(cubes, 2)
    return vertices - edges + squares - int(cubes.sum())


@dataclass
class Minkowski:
    """Densities of the four Minkowski functionals of a phase: ``V_V``, ``S_V``, the
    integral of mean curvature ``M_V`` (``(1/2) int (1/R1 + 1/R2) dS`` per unit volume)
    and the Euler characteristic ``chi_V``."""

    volume_fraction: float
    specific_surface: float
    euler_density: float  # Euler characteristic per unit volume
    mean_curvature: float = float("nan")


def minkowski(image, phase: int = 1, *, periodic=None) -> Minkowski:
    """The Minkowski densities of a phase of an image: its volume fraction, specific surface,
    density of Euler characteristic and density of mean curvature. Of an image one voxel thick
    in a box, the first two and the last are those of an isotropic medium from its section
    (``S_V = 4 L_A / π``, ``M_V = 2 π χ_A``); no section gives the Euler characteristic of a
    volume, and ``euler_density`` stays that of the image, pieces - holes, over its volume. Of a
    periodic one, the four are those of a medium that does not vary along its thickness: ``S_V =
    L_A``, ``M_V = π χ_A`` and ``χ_V = 0``."""
    from morphogen.analysis.surface import specific_surface
    from morphogen.analysis.topology import mean_curvature_density

    volume = float(np.prod(np.asarray(indicator(image, phase).shape) * _spacing(image)))
    return Minkowski(
        volume_fraction=float(indicator(image, phase).mean()),
        specific_surface=specific_surface(image, phase, periodic=periodic),
        euler_density=euler_characteristic(image, phase, periodic=periodic) / volume,
        mean_curvature=mean_curvature_density(image, phase, periodic=periodic),
    )


# -- geometric tortuosity -----------------------------------------------------------------------


def geodesic_distance(image, phase: int = 1, axis: int = 0) -> np.ndarray:
    """Length of the shortest path inside ``phase`` (26-connected voxels, Euclidean steps
    between voxel centres) from the face ``axis = 0`` of the box to every voxel (inf: not
    reached; NaN outside the phase)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    mask = indicator(image, phase)
    h = _spacing(image)
    index = np.full(mask.shape, -1, dtype=np.int64)
    index[mask] = np.arange(int(mask.sum()))
    rows, cols, weights = [], [], []

    def pair(d, n):  # slices of the voxels and of their neighbours at offset d
        return (slice(0, n - d), slice(d, n)) if d >= 0 else (slice(-d, n), slice(0, n + d))

    for offset in np.ndindex(3, 3, 3):
        d = np.array(offset) - 1
        if tuple(d) <= (0, 0, 0):
            continue  # each pair of neighbours once
        sa, sb = zip(*(pair(int(di), n) for di, n in zip(d, mask.shape, strict=True)), strict=True)
        a, b = index[sa], index[sb]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok])
        cols.append(b[ok])
        weights.append(np.full(int(ok.sum()), float(np.linalg.norm(d * h))))
    n = int(mask.sum())
    graph = coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    sources = np.take(index, 0, axis=axis)
    sources = sources[sources >= 0]
    out = np.full(mask.shape, np.nan)
    if sources.size == 0:
        out[mask] = np.inf
        return out
    dist = dijkstra(graph, directed=False, indices=sources, min_only=True)
    out[mask] = dist + 0.5 * h[axis]  # from the face, not from the first voxel centres
    return out


def geometric_tortuosity(image, phase: int = 1, axis: int = 0) -> float:
    """Mean length of the shortest paths through ``phase`` between the faces normal to
    ``axis``, divided by the edge of the box (inf when the phase does not percolate)."""
    dist = geodesic_distance(image, phase, axis)
    outlet = np.take(dist, -1, axis=axis)
    outlet = outlet[np.isfinite(outlet) | np.isinf(outlet)]
    reached = outlet[np.isfinite(outlet)]
    if reached.size == 0:
        return float("inf")
    h = _spacing(image)[axis]
    length = dist.shape[axis] * h
    return float(np.mean(reached + 0.5 * h) / length)


# -- the law of the geometric tortuosity along the skeleton (Thiedmann et al. 2009) --------


@dataclass(frozen=True)
class SkeletonTortuosity:
    """The geometric tortuosity of a phase as a law (Thiedmann et al. 2009, Gaiselmann et
    al. 2012): for each starting point of a face, the length of the shortest path from it
    along the skeleton of the phase to the opposite face, over the distance between the
    faces (``lengths``, inf: no path). Each path also carries the radius of the largest ball
    rolled along it (``capacities``: the smallest distance to the other phase along it) and
    its point the area of its Voronoi cell on the face (``areas``), the two weights of
    Thiedmann et al. (2009)."""

    lengths: np.ndarray
    capacities: np.ndarray
    areas: np.ndarray
    starts: np.ndarray
    thickness: float

    def _weights(self, weights: str | None) -> np.ndarray:
        ok = np.isfinite(self.lengths)
        if weights is None:
            return ok.astype(float)
        if weights == "capacity":
            return np.where(ok, self.capacities, 0.0)
        if weights == "area":
            return np.where(ok, self.areas, 0.0)
        raise ValueError('weights: None, "capacity" or "area"')

    @property
    def reached(self) -> float:
        """Fraction of the starting points with a path to the opposite face."""
        return float(np.mean(np.isfinite(self.lengths))) if len(self.lengths) else 0.0

    def mean(self, weights: str | None = None) -> float:
        """Mean of the relative lengths of the paths (weighted by their ``capacity`` or
        by the ``area`` of their points)."""
        w = self._weights(weights)
        if w.sum() <= 0.0:
            return float("inf")
        return float(np.sum(w * np.where(w > 0, self.lengths, 0.0)) / w.sum())

    def std(self, weights: str | None = None) -> float:
        """Standard deviation of the relative lengths of the paths (weighted)."""
        w = self._weights(weights)
        if w.sum() <= 0.0:
            return float("nan")
        values = np.where(w > 0, self.lengths, 0.0)
        mean = np.sum(w * values) / w.sum()
        return float(np.sqrt(np.sum(w * (values - mean) ** 2) / w.sum()))

    def histogram(self, bins=20, range=None, weights: str | None = None):
        """Density of the relative lengths: ``(edges, density)``."""
        w = self._weights(weights)
        ok = w > 0
        return np.histogram(self.lengths[ok], bins=bins, range=range, weights=w[ok],
                            density=True)[::-1]  # fmt: skip

    def as_dict(self) -> dict:
        return {
            "mean": self.mean(),
            "std": self.std(),
            "capacity_mean": self.mean("capacity"),
            "capacity_std": self.std("capacity"),
            "area_mean": self.mean("area"),
            "area_std": self.std("area"),
            "reached": self.reached,
            "paths": len(self.lengths),
            "thickness": self.thickness,
        }


def _neighbour_pairs(mask: np.ndarray, spacing, wrap) -> tuple:
    """The pairs of voxels of ``mask`` that are neighbours (26-connected, through the faces
    along the axes ``wrap``), their indices among those of ``mask`` (in the order of
    ``np.nonzero``) and the distances between their centres."""
    index = np.full(mask.shape, -1, dtype=np.int64)
    index[mask] = np.arange(int(mask.sum()))
    rows, cols, weights = [], [], []
    for offset in np.ndindex(3, 3, 3):
        d = np.array(offset) - 1
        if tuple(d) <= (0, 0, 0):
            continue  # each pair of neighbours once
        other = np.roll(index, shift=tuple(-d), axis=(0, 1, 2))  # other[i] = index[i + d]
        for k in range(3):
            if d[k] != 0 and not wrap[k]:  # no neighbour across a face that does not wrap
                cut = [slice(None)] * 3
                cut[k] = slice(-1, None) if d[k] > 0 else slice(0, 1)
                other[tuple(cut)] = -1
        ok = (index >= 0) & (other >= 0)
        rows.append(index[ok])
        cols.append(other[ok])
        weights.append(np.full(int(ok.sum()), float(np.linalg.norm(d * spacing))))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)


def _simplified_length(points: np.ndarray, tol: float) -> float:
    """Length of the polyline ``points`` simplified by Douglas and Peucker within ``tol``
    (the polygonal tracks of Thiedmann et al. 2009 instead of the steps of the voxels)."""
    if len(points) < 3 or tol <= 0.0:
        return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = points[i], points[j]
        ab = b - a
        norm = float(np.linalg.norm(ab))
        rel = points[i + 1 : j] - a
        if norm == 0.0:
            dist = np.linalg.norm(rel, axis=1)
        else:
            dist = np.linalg.norm(np.cross(rel, ab / norm), axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    kept = points[keep]
    return float(np.sum(np.linalg.norm(np.diff(kept, axis=0), axis=1)))


def skeleton_tortuosity(image, phase: int = 0, axis: int = 2, *, starts: int = 500,
                        seed=0, start_face: str = "upper", margin: float = 0.0,
                        simplify: float = 1.0, periodic=None) -> SkeletonTortuosity:  # fmt: skip
    """The law of the geometric tortuosity of ``phase`` (by default the pores, phase 0)
    across the axis ``axis``, along its skeleton (Thiedmann, Hartnig, Manke, Schmidt &
    Lehnert 2009).

    The skeleton of the phase (the thinning of Lee, Kashyap & Chu 1994, from scikit-image)
    is continued across the faces: the phase is mirrored across the two faces normal to
    the axis, so that its skeleton crosses them where the phase opens on them, and across
    the side faces too (wrapped if the image is periodic). Its voxels, joined to their 26
    neighbours, are the graph; the shortest paths from its voxels of the bottom slice
    (Dijkstra) give each voxel its distance to the opposite face. ``starts`` points are
    drawn uniformly on the phase of the starting face (the ``upper`` or ``lower`` end of
    the axis), ``margin`` away from its edges (minus sampling), each joined to the nearest
    voxel of the skeleton that reaches the opposite face; its path is then simplified into
    a polygonal track by Douglas and Peucker within ``simplify`` voxels (0: the steps of
    the voxels). The length of the segment from the point to the skeleton, of the track
    and of the half voxel to the face, over the distance between the faces, is its
    relative length; the capacity of a path is the smallest distance from the centres of
    its voxels to the other phase, less half a voxel. Needs scikit-image (``pip install
    'morphogen[surface]'``), whose thinning deletes the components of the phase without
    tunnels whose sections are an even number of voxels wide: the phase of a porous
    medium, open on the faces, keeps its skeleton (each path through a face closes a loop
    with its mirror image)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    try:
        from skimage.morphology import skeletonize
    except ImportError:  # depends on the environment
        raise ImportError(
            "skeleton_tortuosity needs the optional 'scikit-image' package (the 'surface' "
            "extra): pip install 'morphogen[surface]'"
        ) from None

    if start_face not in ("upper", "lower"):
        raise ValueError('start_face: "upper" or "lower"')
    if axis not in (0, 1, 2):
        raise ValueError("axis: 0, 1 or 2")
    mask = np.asarray(indicator(image, phase)).astype(bool)
    if mask.ndim != 3:
        raise ValueError("skeleton_tortuosity: a 3D image")
    h_all = _spacing(image)
    periodic = _periodic(image, periodic)
    order = [k for k in range(3) if k != axis] + [axis]
    mask = np.transpose(mask, order)  # the axis of the paths last
    h = h_all[order]
    if start_face == "lower":
        mask = mask[:, :, ::-1]
    mask = np.ascontiguousarray(mask)
    nx, ny, nz = mask.shape
    thickness = nz * float(h[2])
    if not mask[:, :, 0].any() or not mask[:, :, -1].any():
        raise ValueError("skeleton_tortuosity: the phase does not meet both faces")
    edt = ndimage.distance_transform_edt(mask, sampling=h)
    pad = int(np.clip(np.ceil(edt.max() / h.min()) + 2, 2, max(nx, ny, nz)))
    side = "wrap" if periodic else "symmetric"
    big = np.pad(mask, ((pad, pad), (pad, pad), (0, 0)), mode=side)
    big = np.pad(big, ((0, 0), (0, 0), (pad, pad)), mode="symmetric")
    skeleton = skeletonize(big)[pad : pad + nx, pad : pad + ny, pad : pad + nz] & mask
    nodes = np.argwhere(skeleton)
    if len(nodes) == 0:
        raise ValueError("skeleton_tortuosity: empty skeleton")
    rows, cols, weights = _neighbour_pairs(skeleton, h, (periodic, periodic, False))
    n = len(nodes)
    graph = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    bottom = np.flatnonzero(nodes[:, 2] == 0)
    if bottom.size == 0:
        raise ValueError("skeleton_tortuosity: the skeleton does not reach the far face")
    dist, pred, _ = dijkstra(graph, directed=False, indices=bottom, min_only=True,
                             return_predecessors=True)  # fmt: skip
    centres = (nodes + 0.5) * h
    reach = np.isfinite(dist)
    rng = np.random.default_rng(seed)
    side_len = np.array([nx * h[0], ny * h[1]])
    lo = np.full(2, float(margin))
    hi = side_len - float(margin)
    if np.any(hi <= lo):
        raise ValueError("skeleton_tortuosity: the margin leaves no room on the face")
    face = mask[:, :, -1]
    chosen, tries = [], 0
    while sum(len(c) for c in chosen) < int(starts) and tries < 1000:
        trial = lo + rng.random((int(starts), 2)) * (hi - lo)
        ij = np.minimum((trial / h[:2]).astype(np.int64), np.array([nx - 1, ny - 1]))
        chosen.append(trial[face[ij[:, 0], ij[:, 1]]])  # points on the phase only
        tries += 1
    found = np.concatenate(chosen)
    if len(found) < int(starts):
        raise ValueError("skeleton_tortuosity: the phase barely meets the starting face")
    points = np.empty((int(starts), 3))
    points[:, :2] = found[: int(starts)]
    points[:, 2] = thickness
    lengths = np.full(len(points), np.inf)
    capacities = np.zeros(len(points))
    if reach.any():
        candidates = np.flatnonzero(reach)
        tree = cKDTree(centres[candidates])
        gap, near = tree.query(points)
        node_edt = edt[nodes[:, 0], nodes[:, 1], nodes[:, 2]] - 0.5 * float(h.min())
        tol = float(simplify) * float(h.min())
        for i, (g, k) in enumerate(zip(gap, near, strict=True)):
            v = int(candidates[k])
            path = [v]
            while pred[path[-1]] >= 0:
                path.append(int(pred[path[-1]]))
            track = _simplified_length(centres[path], tol)
            lengths[i] = (float(g) + track + 0.5 * float(h[2])) / thickness
            capacities[i] = float(node_edt[path].min())
    # Voronoi cells of the points on the face (pixels of the face to their nearest point)
    px = (np.arange(nx) + 0.5) * h[0]
    py = (np.arange(ny) + 0.5) * h[1]
    gx, gy = np.meshgrid(px, py, indexing="ij")
    inside = (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])
    _, owner = cKDTree(points[:, :2]).query(np.column_stack([gx[inside], gy[inside]]))
    areas = np.bincount(owner, minlength=len(points)) * float(h[0] * h[1])
    # the points back in the frame of the image
    out = points.copy()
    if start_face == "lower":
        out[:, 2] = 0.0
    frame = np.empty_like(out)
    frame[:, order] = out
    origin = np.asarray(getattr(image, "origin", (0.0, 0.0, 0.0)), dtype=float)
    return SkeletonTortuosity(lengths, capacities, areas.astype(float), frame + origin,
                              thickness)  # fmt: skip
