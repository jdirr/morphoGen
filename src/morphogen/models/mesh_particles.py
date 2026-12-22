"""Particles given by their closed triangle surfaces: the particles of a phase written for
the discrete element method (:mod:`morphogen.io.dem`), settled by the rigid bodies of
Blender (:mod:`morphogen.interop.blender`), or read from the surfaces of another code, as
a microstructure (phase 1: the particles)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels.meshes import surface_parity
from morphogen.models.base import Microstructure, register_kind
from morphogen.models.implicit import covers, images_on


@register_kind
class MeshParticles(Microstructure):
    """Phase 1 is the union of particles given by closed triangle surfaces (outward or
    inward, the parity of the crossings does not tell), phase 0 the rest; in a periodic
    domain a particle that crosses a face comes back through the opposite one.

    The voxels are those whose centres lie inside a surface (the parity of the crossings
    of their columns); the implicit function of phase 1 is the signed distance of those
    voxels (exact Euclidean distance transforms, the boundary half a voxel from the centres
    on either side), within half a voxel of the distance to the surfaces."""

    kind = "mesh_particles"
    pointwise = True

    def __init__(self, domain: Domain, surfaces=(), **kwargs) -> None:
        # (meshes are a layer above the models: imported where they are used)
        from morphogen.mesh.surface import SurfaceMesh

        super().__init__(domain, **kwargs)
        self.surfaces = [
            s if isinstance(s, SurfaceMesh) else SurfaceMesh(np.asarray(s[0], float),
                                                              np.asarray(s[1], np.int64))
            for s in surfaces
        ]  # fmt: skip

    def _phases_on(self, grid: Grid) -> np.ndarray:
        out, shape = np.zeros(grid.shape, dtype=np.uint8), np.array(grid.shape)
        wrap = self.domain.periodic and covers(grid, self.domain)
        for s, shift in self._particles_on(grid):
            index = (s.vertices + shift - grid.origin) / grid.spacing - 0.5  # (voxel i at i)
            lo = np.floor(index.min(axis=0)).astype(np.int64) - 1
            hi = np.ceil(index.max(axis=0)).astype(np.int64) + 1
            if not wrap:
                lo, hi = np.maximum(lo, 0), np.minimum(hi, shape - 1)
            if np.any(hi < lo):
                continue
            cells = [np.arange(a, b + 1) % n for a, b, n in zip(lo, hi, shape, strict=True)]
            inside = surface_parity(index - lo, s.faces, tuple(int(v) for v in hi - lo + 1))
            out[np.ix_(*cells)] |= inside
        return out

    def _particles_on(self, grid: Grid):
        """The particles, each with the shift of those of its images that come to a part of a
        periodic box (none on the whole box, where the indices wrap)."""
        low = np.array([s.vertices.min(axis=0) for s in self.surfaces]).reshape(-1, 3)
        high = np.array([s.vertices.max(axis=0) for s in self.surfaces]).reshape(-1, 3)
        middle, reach = 0.5 * (low + high), 0.5 * np.linalg.norm(high - low, axis=1)
        images = images_on(middle, reach, grid, self.domain)
        if images is None:
            return [(s, 0.0) for s in self.surfaces]
        return [(self.surfaces[i], c - middle[i]) for i, c in zip(*images, strict=True)]

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        inside = self._phases_on(grid).astype(bool)
        spacing = np.asarray(grid.spacing)
        pad = [min(n, 16) for n in grid.shape] if self.domain.periodic else [0, 0, 0]
        big = np.pad(inside, [(p, p) for p in pad], mode="wrap") if any(pad) else inside
        outer = ndimage.distance_transform_edt(~big, sampling=spacing)
        inner = ndimage.distance_transform_edt(big, sampling=spacing)
        crop = tuple(slice(p, p + n) for p, n in zip(pad, grid.shape, strict=True))
        half = 0.5 * float(spacing.min())
        phi = np.where(inside, -(inner[crop] - half), outer[crop] - half).astype(np.float32)
        return VoxelImage.from_grid(phi, grid, name="level_set", metadata=self.image_metadata())

    def summary(self) -> dict:
        return {"particles": len(self.surfaces)}

    def _geometry(self) -> dict:
        return {
            "particles": [
                {"vertices": s.vertices.tolist(), "faces": s.faces.tolist()} for s in self.surfaces
            ]
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        surfaces = [(p["vertices"], p["faces"]) for p in geometry["particles"]]
        return cls(domain, surfaces, **kwargs)
