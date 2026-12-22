The functions of the phases of the hybrid tokens (`hybrid_tokens`) are those of a periodic box:
their distances stopped at its faces, where they jumped by several voxels (15 in the template).
Those of the Boolean polyhedra, thick slices and box aggregates keep the grains beyond the faces as
far as the band asks (in examples, values off by 0.9 of the length unit over 4 % of the voxels, 1.5
over 14 % for the slices), and are the same on a grid and at points beyond the acute corners. A
polyhedron longer than the periodic box is found in all its images by `contains()` and `phases_at()`
(7 % of the points were wrong in one of them). The images of voxels are the same.
