"""Cellular motifs of the plane: the canonical cells of architected materials as periodic
images of pixels, the morphometric descriptors of a cellular design, and the motif it is
nearest to (Berkovich & Buehler 2026).

**Canonical cells** (:func:`motif_cell`). Walls of uniform thickness, adjusted to a solid
fraction, in a periodic rectangle of ``shape`` pixels: ``hexagon`` (the regular hexagonal
honeycomb: the Voronoi cells of a triangular lattice of seeds, regular in a rectangle of
height ``sqrt(3)`` times its width for ``cells`` hexagons across), ``squashed_honeycomb``
(the Voronoi cells of a staggered square lattice: walls at 90 and +-26.6 degrees, in a
square), ``square``, ``triangular`` and ``kagome`` (the lines of a triangular lattice, through
its points or through the midpoints of its edges: triangles, or triangles and hexagons),
``running_bond`` (courses of bricks, the joints of a course between those of the next, as in
a brick wall or the bricks and mortar of nacre) and ``voronoi`` (a foam: the Voronoi cells of
random seeds).

**Descriptors** (:func:`cellular_descriptors`), of a black-and-white design on its torus,
free of its size: the pores (the components of the void) and their equivalent diameters
(their mean over the width of the cell, and the coefficient of variation), the number of
neighbours of each pore (those beyond a wall: the solid pixels go to their nearest pore) and
its variance ``mu2`` (the topological disorder of Lewis and Aboav; 0 for a regular
honeycomb), the mean valence of the junctions ``2 <n> / (<n> - 2)`` (Euler's relation on a
torus: 3 for a honeycomb, 4 for squares), the thickness of the walls along their ridges (its
mean over the width of the cell and coefficient of variation; the designs of Berkovich and
Buehler have walls of uneven thickness, random foams even ones) and the anisotropy of their
orientations ``(l1 - l2) / (l1 + l2)`` of the structure tensor of the solid (0: no preferred
direction).

**The nearest motif** (:func:`nearest_motif`): the canonical cells drawn at the solid fraction
and on the grid of the design; the descriptors standardized by their spread over the motifs;
the motif at the least Euclidean distance. Berkovich and Buehler also compared their designs
by the embeddings of image models and blind labels of language models; morphoGen keeps to the
morphometric descriptors.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from morphogen.seeding import SeedLike, make_rng

#: The canonical cells of :func:`motif_cell`.
MOTIFS = (
    "hexagon",
    "squashed_honeycomb",
    "square",
    "triangular",
    "kagome",
    "running_bond",
    "voronoi",
)
#: Descriptors compared by :func:`nearest_motif`.
SHAPE_DESCRIPTORS = ("pore_cv", "neighbours", "mu2", "wall_cv", "anisotropy", "pores")


def _centres(shape, h):
    nx, ny = shape
    x, y = np.meshgrid((np.arange(nx) + 0.5) * h, (np.arange(ny) + 0.5) * h, indexing="ij")
    return np.stack([x.ravel(), y.ravel()], -1)


def _voronoi_walls(points, seeds, period):
    """The distance of each point to the boundary of its periodic Voronoi cell (the least
    distance to the bisectors of its nearest seed and the others)."""
    w, h = period
    shifts = np.array([(i * w, j * h) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    tiled = (seeds[None, :, :] + shifts[:, None, :]).reshape(-1, 2)
    out = np.empty(len(points))
    for start in range(0, len(points), 4096):
        p = points[start : start + 4096]
        d2 = ((p[:, None, :] - tiled[None]) ** 2).sum(-1)
        near = np.argmin(d2, axis=1)
        s0 = tiled[near]
        sep = np.linalg.norm(tiled[None] - s0[:, None, :], axis=-1)
        gap = (d2 - d2[np.arange(len(p)), near][:, None]) / np.maximum(2.0 * sep, 1e-300)
        gap[np.arange(len(p)), near] = np.inf
        gap[sep < 1e-12] = np.inf
        out[start : start + 4096] = gap.min(axis=1)
    return out


def _segment_walls(points, segments, period):
    """The least distance of each point to the segments and their periodic images."""
    w, h = period
    a, b = segments[:, 0], segments[:, 1]
    out = np.full(len(points), np.inf)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shift = np.array([i * w, j * h])
            sa, sb = a + shift, b + shift
            ab = sb - sa
            length2 = np.maximum((ab**2).sum(-1), 1e-300)
            for start in range(0, len(points), 4096):
                p = points[start : start + 4096]
                t = np.clip(((p[:, None, :] - sa[None]) * ab[None]).sum(-1) / length2, 0.0, 1.0)
                q = sa[None] + t[..., None] * ab[None]
                d = np.sqrt(((p[:, None, :] - q) ** 2).sum(-1)).min(axis=1)
                out[start : start + 4096] = np.minimum(out[start : start + 4096], d)
    return out


def _triangular(cells, period, rows=None):
    """Points of a triangular lattice in the rectangle (``cells`` across, an even number of
    rows fitted to the height), its vectors."""
    w, h = period
    a = w / cells
    r = rows or max(2, 2 * round(h / (a * math.sqrt(3.0))))
    b = h / r
    pts = np.array([((i + 0.5 * (j % 2)) * a, j * b) for j in range(r) for i in range(cells)])
    return pts, np.array([a, 0.0]), np.array([0.5 * a, b]), a, b


def motif_cell(
    name: str,
    shape=(100, 100),
    *,
    fraction: float = 0.35,
    cells: int = 2,
    seeds: int = 16,
    width: float = 1.0,
    seed: SeedLike = None,
) -> np.ndarray:
    """The canonical cell ``name`` (:data:`MOTIFS`, see the module) on a periodic grid of
    ``shape`` pixels (``(nx, ny)``) of a cell ``width`` wide, at the solid ``fraction``:
    ``cells`` motifs across (the bricks of a course for the running bond, with ``2 cells``
    courses), ``seeds`` random seeds for the Voronoi foam. An array of 0 (void) and 1
    (solid)."""
    if name not in MOTIFS:
        raise ValueError(f"motif: one of {MOTIFS}, got {name!r}")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction: in (0, 1)")
    nx, ny = (int(n) for n in shape)
    h = float(width) / nx
    period = (float(width), ny * h)
    # the walls through the centres of pixels (at the corners of the cell, offset by half a
    # pixel): a wall of a pixel is possible, then three...
    points = _centres((nx, ny), h) - 0.5 * h
    w, hh = period
    if name == "hexagon":
        pts, *_ = _triangular(cells, period)
        dist = _voronoi_walls(points, pts, period)
    elif name == "squashed_honeycomb":
        a = w / cells
        rows = max(2, 2 * round(hh / (2 * a)))
        b = hh / rows
        pts = np.array(
            [((i + 0.5 * (j % 2)) * a, j * b) for j in range(rows) for i in range(cells)]
        )
        dist = _voronoi_walls(points, pts, period)
    elif name == "voronoi":
        rng, _ = make_rng(seed)
        pts = rng.random((int(seeds), 2)) * np.array(period)
        dist = _voronoi_walls(points, pts, period)
    else:
        segs = []
        if name == "square":
            a, b = w / cells, hh / max(1, round(cells * hh / w))
            for x in np.arange(0.0, w - 1e-12, a):
                segs.append(((x, 0.0), (x, hh)))
            for y in np.arange(0.0, hh - 1e-12, b):
                segs.append(((0.0, y), (w, y)))
        elif name == "running_bond":
            courses = 2 * cells
            b = hh / courses
            length = w / cells
            for j in range(courses):
                segs.append(((0.0, j * b), (w, j * b)))
                for i in range(cells):
                    x = (i + 0.5 * (j % 2)) * length
                    segs.append(((x, j * b), (x, (j + 1) * b)))
        else:
            pts, a1, a2, _, _ = _triangular(cells, period)
            if name == "triangular":
                for p in pts:
                    for v in (a1, a2, a2 - a1):
                        segs.append((tuple(p), tuple(p + v)))
            else:  # kagome: the triangles of the midpoints of the edges of each triangle
                for p in pts:
                    for tri in ((p, p + a1, p + a2), (p + a1, p + a1 + a2, p + a2)):
                        mids = [0.5 * (tri[k] + tri[(k + 1) % 3]) for k in range(3)]
                        for k in range(3):
                            segs.append((tuple(mids[k]), tuple(mids[(k + 1) % 3])))
        dist = _segment_walls(points, np.array(segs, dtype=float), period)
    # the thickness of the walls whose pixels come nearest to the fraction (a fraction of
    # pixels jumps from one thickness to the next)
    levels = np.sort(np.unique(dist[np.isfinite(dist)]))
    counts = np.searchsorted(np.sort(dist), levels, side="right") / dist.size
    best = levels[int(np.argmin(np.abs(counts - fraction)))]
    return (dist <= best).reshape(nx, ny).astype(np.uint8)


def _labels(mask: np.ndarray):
    """The components of ``mask`` on the torus (faces): labels 1..n (0 elsewhere), n."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, 0
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for i, j in zip(a, b, strict=True):
            if i and j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n + 1)])
    uniq, inverse = np.unique(roots[1:], return_inverse=True)
    relabel = np.concatenate([[0], inverse + 1])
    return relabel[lab], len(uniq)


def _local_thickness(solid: np.ndarray) -> np.ndarray:
    """The local thickness of the solid pixels on the torus, in pixels."""
    from morphogen.analysis.morphology import local_thickness

    return local_thickness(solid[..., None].astype(np.uint8), 1, periodic=True)[..., 0]


def cellular_descriptors(binary, *, width: float = 1.0) -> dict:
    """The morphometric descriptors of a black-and-white periodic design (``(nx, ny)``, 1 the
    solid; see the module): ``solid_fraction``, ``pores`` (count per cell), ``pore_diameter``
    (mean, over the width of the cell), ``pore_cv``, ``neighbours`` (mean), ``mu2``,
    ``valence``, ``wall_thickness`` (mean, over the width), ``wall_cv``, ``anisotropy`` and
    ``wall_direction`` (degrees, the main direction of the walls)."""
    solid = np.asarray(binary) > 0
    if solid.ndim != 2:
        raise ValueError("binary: an array (nx, ny)")
    nx, ny = solid.shape
    h = float(width) / nx
    out = {"solid_fraction": float(solid.mean())}
    # pores, on a 2 x 2 supercell (a pore is not its own neighbour across a small cell)
    big = np.tile(solid, (2, 2))
    labels, n = _labels(~big)
    out["pores"] = n / 4.0
    if n:
        areas = np.bincount(labels.ravel(), minlength=n + 1)[1:] * h * h
        diam = np.sqrt(4.0 * areas / math.pi)
        out["pore_diameter"] = float(diam.mean() / width)
        out["pore_cv"] = float(diam.std() / diam.mean()) if n > 1 else 0.0
        tiled = np.tile(labels, (3, 3))
        _, (ix, iy) = ndimage.distance_transform_edt(tiled == 0, return_indices=True)
        owner = tiled[ix, iy][2 * nx : 4 * nx, 2 * ny : 4 * ny]
        keys = []
        for axis in (0, 1):
            other = np.roll(owner, -1, axis=axis)
            diff = owner != other
            a, b = owner[diff], other[diff]
            keys.append(np.minimum(a, b).astype(np.int64) * (n + 1) + np.maximum(a, b))
        pair_keys, length = np.unique(np.concatenate(keys), return_counts=True)
        # a wall between two pores, not a contact at a junction: longer than twice the walls
        walls = _local_thickness(solid)
        floor = 2.0 * float(walls[solid].mean()) if solid.any() else 0.0
        keep = length * 1.0 >= max(floor, 2.0)
        counts = np.zeros(n + 1)
        np.add.at(counts, pair_keys[keep] // (n + 1), 1)
        np.add.at(counts, pair_keys[keep] % (n + 1), 1)
        nb = counts[1:]
        out["neighbours"] = float(nb.mean())
        out["mu2"] = float(nb.var())
        mean = nb.mean()
        out["valence"] = float(2.0 * mean / (mean - 2.0)) if mean > 2.0 else float("nan")
    else:
        out.update(pore_diameter=0.0, pore_cv=0.0, neighbours=0.0, mu2=0.0, valence=float("nan"))
    # walls: the local thickness of the solid (the largest disk inside it through a pixel)
    thick = _local_thickness(solid)[solid] * h
    if thick.size:
        out["wall_thickness"] = float(thick.mean() / width)
        out["wall_cv"] = float(thick.std() / thick.mean())
    else:
        out["wall_thickness"], out["wall_cv"] = 0.0, 0.0
    # orientations of the walls: the structure tensor of the solid
    smooth = ndimage.gaussian_filter(solid.astype(float), 1.0, mode="wrap")
    gx = ndimage.sobel(smooth, axis=0, mode="wrap")
    gy = ndimage.sobel(smooth, axis=1, mode="wrap")
    j = np.array([[np.sum(gx * gx), np.sum(gx * gy)], [np.sum(gx * gy), np.sum(gy * gy)]])
    vals, vecs = np.linalg.eigh(j)
    total = float(vals.sum())
    out["anisotropy"] = float((vals[1] - vals[0]) / total) if total > 0 else 0.0
    normal = vecs[:, 1]
    out["wall_direction"] = float((math.degrees(math.atan2(normal[1], normal[0])) + 90.0) % 180.0)
    return out


def nearest_motif(
    binary,
    *,
    width: float = 1.0,
    motifs=MOTIFS,
    cells: int = 2,
    descriptors=SHAPE_DESCRIPTORS,
    seed: SeedLike = 0,
) -> dict:
    """The canonical motif nearest to a black-and-white design (see the module): the
    ``motif``, the standardized ``distances`` to each, the ``descriptors`` of the design and
    those of the ``motifs`` drawn on its grid at its solid fraction."""
    solid = np.asarray(binary) > 0
    fraction = float(np.clip(solid.mean(), 0.02, 0.98))
    own = cellular_descriptors(solid, width=width)
    refs = {
        m: cellular_descriptors(
            motif_cell(m, solid.shape, fraction=fraction, cells=cells, width=width, seed=seed),
            width=width,
        )
        for m in motifs
    }
    keys = [
        k
        for k in descriptors
        if all(np.isfinite(r.get(k, np.nan)) for r in refs.values())
        and np.isfinite(own.get(k, np.nan))
    ]
    table = np.array([[refs[m][k] for k in keys] for m in motifs])
    spread = table.std(axis=0)
    spread[spread <= 1e-12] = 1.0
    x = np.array([own[k] for k in keys])
    dist = np.sqrt((((table - x) / spread) ** 2).sum(axis=1))
    order = np.argsort(dist)
    return {
        "motif": motifs[int(order[0])],
        "distances": {motifs[i]: float(dist[i]) for i in order},
        "descriptors": own,
        "references": refs,
        "compared": keys,
    }
