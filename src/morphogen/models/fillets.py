"""Fillets at the nodes of strut lattices: the smooth union of the struts.

The union of the struts (spherocylinders: segments of radius ``r`` with round ends) has
concave creases where they meet: sharp, they concentrate the stresses (singular in a
linear elastic solid), and printed lattices round them anyway. The smooth union replaces the
least distance by the polynomial smooth minimum of Quilez, of width ``k``::

    smin(a, b) = min(a, b) - k h³ / 6,        h = max(k - |a - b|, 0) / k,

folded over the distances of each point to the struts in increasing order (a symmetric
function of the struts, and the plain union wherever no two distances lie within ``k`` of
each other: along the struts, away from the nodes). Its gradient, a convex combination of
those of the distances, keeps the slope at most 1, and it lies below the least distance by
at most ``k/6`` for each other distance within ``k`` of it: the more struts meet at a node,
the more it fills. Between two faces at right angles, its zero set leaves each face at the
distance ``k`` from the crease and crosses the bisector where the circular fillet of radius
``k / (6 - 3 √2) ≈ 0.569 k`` does: a flatter profile than that arc. Between two struts
meeting at an angle, the fillet widens as the angle closes (after Aebersold, Bräunlich and
Fuge 2026, who round their solids by smooth Booleans). In the octet trusses of Latture et
al. (2018), struts 20 mm long and 1 mm in radius, a width of 2 mm adds the material of their
circular fillets of radius 2 mm (9.9 % against 9.8 %); in the bulk of an octet, whose nodes
join twelve struts, the same width adds far more (43 %).

:class:`FilletedUnion` is the union of spheres and segments of
:class:`~morphogen.models.union.PrimitiveUnion` so rounded, its function exact at any point
(no grid), its voxels the signs of that function at their centres (and at their
sub-samples). :class:`~morphogen.models.lattice.StrutLattice` builds it from ``fillet``, the
width over the radius of the struts.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen.domain import Grid
from morphogen.image import VoxelImage
from morphogen.models.base import register_kind
from morphogen.models.union import PrimitiveUnion

#: The radius of the circular fillet between two faces at right angles, over the width
RIGHT_ANGLE_RADIUS = 1.0 / (6.0 - 3.0 * math.sqrt(2.0))
#: The points evaluated together (their distances to the primitives near them held at once)
CHUNK = 20_000


def smooth_minimum(distances, width: float) -> np.ndarray:
    """The polynomial smooth minimum (see the module) of the columns of ``distances`` (a row
    per point), folded in increasing order; ``inf`` for the missing ones."""
    d = np.sort(np.asarray(distances, dtype=float), axis=1)
    out = d[:, 0].copy()
    if width <= 0.0:
        return out
    for j in range(1, d.shape[1]):
        h = np.clip(1.0 - (d[:, j] - out) / width, 0.0, 1.0)  # out <= d[:, j]: sorted
        if not h.any():
            break
        out -= width * h**3 / 6.0
    return out


@register_kind
class FilletedUnion(PrimitiveUnion):
    """The union of spheres and round-ended segments smoothed at their junctions by the
    polynomial smooth minimum of ``width`` (see the module)."""

    kind = "filleted_union"

    def __init__(self, domain, spheres=None, segments=None, *, width: float, **kwargs) -> None:
        super().__init__(domain, spheres, segments, **kwargs)
        self.width = float(width)
        if self.width < 0.0:
            raise ValueError("width: the width of the smooth union, at least 0")
        if len(self.segments) and not bool(np.all(self.segments.round_caps)):
            raise ValueError("fillets: segments with round ends (spherocylinders)")

    def _primitives(self, margin: float):
        """The ends and radii of the primitives (spheres as segments of length zero) that
        reach the box grown by ``margin``, with their periodic images."""
        spheres, segments = self._covering(margin)
        a = np.concatenate([spheres.centers, segments.start]).reshape(-1, 3)
        b = np.concatenate([spheres.centers, segments.end]).reshape(-1, 3)
        r = np.concatenate([spheres.radii, segments.radii]).astype(float)
        return a, b, r

    def signed_distance(self, points, band: float) -> np.ndarray:
        """The function of the rounded union at the points (see the module), clipped to
        ``[-band, band]``: about the distance near the surface, of slope at most 1."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.domain.periodic:
            pts = self.domain.wrap(pts)
        band = float(band)
        out = np.full(len(pts), band)
        reach = band + self.width
        a, b, r = self._primitives(reach)
        if not len(r) or not len(pts):
            return out
        lo = np.minimum(a, b) - (r + reach)[:, None]
        hi = np.maximum(a, b) + (r + reach)[:, None]
        # the points in boxes of a few strut radii, each against the primitives near it
        size = max(4.0 * float(r.max() + reach), 1e-9)
        cells = np.floor((pts - self.domain.lower) / size).astype(np.int64)
        _, which, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(which.ravel(), kind="stable")
        starts = np.concatenate([[0], np.cumsum(counts)])
        for c in range(len(counts)):
            idx = order[starts[c] : starts[c + 1]]
            p = pts[idx]
            near = np.flatnonzero(np.all((hi >= p.min(axis=0)) & (lo <= p.max(axis=0)), axis=1))
            if not near.size:
                continue
            for s in range(0, len(idx), max(1, CHUNK // max(1, near.size))):
                part = slice(s, s + max(1, CHUNK // max(1, near.size)))
                q = p[part][:, None, :]
                ab = (b[near] - a[near])[None]
                t = np.einsum("ijk,ijk->ij", q - a[near][None], ab)
                t = np.clip(t / np.maximum(np.einsum("ijk,ijk->ij", ab, ab), 1e-300), 0.0, 1.0)
                foot = a[near][None] + t[..., None] * ab
                d = np.linalg.norm(q - foot, axis=2) - r[near][None]
                out[idx[part]] = np.minimum(smooth_minimum(d, self.width), band)
        return np.clip(out, -band, band)

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        if not np.isfinite(reach):
            reach = 0.1 * float(self.domain.lengths.min())
        return self.signed_distance(points, float(reach))

    def contains(self, points) -> np.ndarray:
        return self.signed_distance(points, 1.0) <= 0.0

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None,
                  band: float | None = None) -> VoxelImage:  # fmt: skip
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(grid.spacing.max()) if band is None else float(band)
        data = self.signed_distance(grid.center_points(), band).reshape(grid.shape)
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        band = 2.0 * float(np.max(fine.spacing))
        inside = self.signed_distance(fine.center_points(), band).reshape(fine.shape) <= 0.0
        if ss == 1:
            return VoxelImage.from_grid(inside.astype(np.uint8), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def implicit_pieces(self, depth: float = 0.0):
        """None: the rounded union has no sharp edges to follow."""
        return None

    def summary(self) -> dict:
        return {**super().summary(), "fillet_width": self.width}

    def _geometry(self) -> dict:
        return {**super()._geometry(), "width": self.width}

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        base = PrimitiveUnion._from_geometry(domain, geometry)
        return cls(domain, base.spheres, base.segments, width=geometry["width"], **kwargs)


__all__ = ["RIGHT_ANGLE_RADIUS", "FilletedUnion", "smooth_minimum"]
