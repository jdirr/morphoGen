# 243. Series for digital volume correlation and their ground truth (`imaging.series`)

A series is a reference and the images of the same structure deformed by a list of
fields, all on one grid, each recorded with its own draw of the noise (independent streams
of one seed): a deformation of zero gives a static pair, whose measured displacements are
the noise floor of a code. The truth of the image `j` at the voxel `p` of the reference is
`u_j(X_p) / h` in voxels, `X_p` the centre of the voxel, and its gradient `∂u_i/∂X_m h_m /
h_i`; codes measure displacements at the centres of their subsets in the reference, the
same points.

**The cases of the paper** (Section 3.2.1; `challenge_deformations`): eleven translations
of 0 to 1 voxel by 0.1 along an axis, six rotations of 0 to 25° by 5° about an axis through
the centre, seven stretches of 1 to 1.3 by 0.05, and the sinusoidal field whose wavelength
falls linearly from 200 to 10 voxels across the image. The paper gives no amplitude for the
last: 0.5 voxel by default, a gradient `2πA/λ = 0.31` at the shortest wavelength, which
keeps the map invertible.

**Files** (`Series.write`): as the folders of the paper's NIST data, `tiff_files/` (stacks
of z pages, ImageJ's order), optionally `mat_files/` (the arrays as MATLAB reads them,
`vol`) or `npy_files/`, `ground_truth.npz` and `.mat` (the voxel indices sampled every
`truth_step` voxels, their positions, the displacements in voxels and their gradients, per
image), `metadata.json` (the structure, its model and seed, the imaging, the deformations,
morphoGen's version; the nodal fields apart, `nodal_fields.npz`).
