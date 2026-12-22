The functions of the phases of the hybrid tokens (`hybrid_tokens`) are those of a periodic box:
their distances stopped at its faces, where they jumped by up to 5.6 voxels. Those of the
Boolean polyhedra, thick slices and box aggregates keep the grains beyond the faces as far as the
band asks (values off by up to 0.5 of the length unit over 2 % of the voxels, 1.7 over 8 % for
the slices), and are the same on a grid and at points beyond the acute corners. A polyhedron
longer than the periodic box is found in all its images by `contains()` and `phases_at()`
(up to 2 % of the points were wrong). The images of voxels are the same.
