# 246. The volumes of the DVC Challenge 2.0 computed again (`validation.dvc_challenge`)

The paper's 37 datasets are on the NIST Public Data Repository (doi:10.18434/mds2-4129), in
zip archives of 9 MB to 44 GB (205 GB). `fetch` downloads those asked for and checks them
against the SHA-256 sums of the record; `volumes` reads their TIFF stacks (pages `(z, y,
x)`) into arrays `[x, y, z]` with the voxel sizes of their metadata; `TABLE` holds the
values of the paper's Tables 2 to 15, S1 and S2; `noise_results` the noise floors its
authors computed (their subsets and steps, their means and deviations), which give the
parameters of their runs exactly. Their analysis scripts sit on the same record behind a
check of the server that refuses automated downloads: what follows uses the paper's text
and Supplementary Material only. The bundle holds no ground truth for its synthetic sets
(the field of the beads, the finite element field of the fibre network), so that their
fields are measured, not checked.

**Axes.** The paper's MATLAB reads the pages of a stack as rows (y) then columns (x): its x
is then morphoGen's y (`paper_axes`). Birch S2 and the spruce, whose floors differ between x
and y by the anisotropy of their cells, show it: their floors computed again have the
paper's pattern once x and y are exchanged, not otherwise. Birch S1 does not (its floor is
mostly the shifts of the subsets by the clipped mean, which depend on where the subsets
lie, and the paper's grids cover central ranges, ours a random sample).

**Lengths** (`examples/dvc_challenge.py`, on the central cube of the edge of the paper's
representative region, Table S1; in parentheses the paper's Table 5 or 9):

| Volume | `L_{1/e}` (voxels) | `L_{0.10}` (voxels) |
|---|---|---|
| Chen balsa | 19.7 (20.2) | 40.2 (42.5) |
| Chen birch S1 | 9.6 (9.9) | 15.1 (15.1) |
| Chen birch S2 | 3.0 (3.1) | 5.2 (5.3) |
| Chen spruce | 11.1 (11.9) | 21.0 (22.1) |
| Patel beads (128³ voxels) | 2.19 (2.2) | 3.39 (3.4) |

within 0.8 voxel for `1/e` and 2.3 for 0.10: the paper's regions were centred at random,
ours in the middle. The fibre network of Notbohm S2 gives 2.7 voxels at `1/e` (2.9) on a
region of 192 × 192 × 133, and a length at 0.10 that grows with the region, 7 to 50 voxels
from 64 to 383 voxels a side, the paper's 29.0 among them: it does not settle, as the
paper found (no mesoscale region in Table S1). The criterion of the representative region
(§244) on central regions from 20 voxels by 10 gives 120 and 40 voxels for birch S1 (70 and
40) and 60 and 50 for birch S2 (70 and 40); the lengths of birch S1 drift from 10 to 11
voxels between 120 and 160, which restarts its windows. A region of 20 voxels in the middle
of the spruce lies in a lumen, uniform: its lengths are undefined.

**Noise floors** (the paper's procedure: 5 % of the 8-bit scale added to the reference,
clipped and rounded; its subsets and steps; 64 subsets drawn at random, two draws of the
noise; in the paper's axes):

| Volume | subset / step | measured | closed form | paper (its authors' result) |
|---|---|---|---|---|
| birch S2 | 61 / 60 | 0.0002, 0.0006, 0.0002 | 0.0002, 0.0006, 0.0002 | 0.0003, 0.0009, 0.0003 |
| spruce | 121 / 60 | 0.0004, 0.0006, 0.0021 | 0.0004, 0.0006, 0.0020 | 0.0004, 0.0007, 0.0026 |
| birch S1 | 81 / 80 | 0.0022, 0.0028, 0.0027 | 0.0023, 0.0029, 0.0036 | 0.0053, 0.0036, 0.0050 |
| Patel beads | 41 / 20 | 0.0040, 0.0038, 0.0045 | 0.0036, 0.0036, 0.0037 | 0.0045, 0.0046, 0.0048 |
| balsa | 181 / 30 | 0.0012, 0.0013, 0.0026 | 0.0008, 0.0013, 0.0036 | 0.0074, 0.0077, 0.0073 |

The closed form of the clipped noise (§244) follows the measurements, the shift of the
subsets by the clipped mean included (it makes birch S1: the noise alone gives 0.0006 across
the grain). The paper's floors are 1 to 2.4 times ours for the birches, the spruce and the
beads; the draws and the subsets differ (its grids cover central ranges), and its local DVC
stops at a looser tolerance (`ICGNtol` 0.01 in its results). The balsa is 3 to 6 times ours, unexplained: its result alone is named as noise
added without a recorded seed, perhaps by another route. For the fibre network (16-bit
levels of 0 to 924, converted to 8 bits by stretching their range), the closed form gives
0.021 voxel against the paper's 0.008: how the paper converted this volume to 8 bits is
not recorded (the noise is 5 % of the 8-bit scale, so the floor scales with the contrast
the conversion gives).

**The wood against `wood_cells`.** The cells read from the period of the autocorrelation
across the grain (70 voxels for the spruce, 39 for birch S1) and the lumen fraction (0.70
and 0.32) build square tracheids in radial files and hexagonal fibres, their double walls
`a (1 − √φ)` thick, rendered on the paper's voxels: their lengths are 10.3 and 21.4 voxels
against 11.1 and 20.9 for the spruce, 9.8 and 15.2 against 10.5 and 16.1 for birch S1 (on
160 voxels a side), without rays, vessels or rings. The metadata of the spruce gives
voxels of 0.51 µm, the paper's Table 5 0.48 µm.

**Fields.** The beads of Patel (512 × 512 × 192, subsets of 41 every 20, 4 608 nodes, all
kept, median zero-normalized correlation 0.995): only `u_x` varies, along y, within ±0.08
voxel; Eq. 12 averaged over the subsets fits it with an amplitude from 0.113 to 0.033 voxel
and `λ` from 99 to 53 voxels (residual 0.0067 voxel against 0.031 for the field). Subsets of
41 voxels every 20 cannot see wavelengths much shorter than 40 voxels: the paper's "about
200 to 10 voxels" is neither confirmed nor refuted here, and a fit from fewer starts lands in
another minimum (0.106 to 0.064, 107 to 36): the field does not determine it well. The
fibre network sheared by 5 %: subsets of 25 every 12 from the affine guess; 78 % keep a
zero-normalized correlation above 0.7 (median 0.82: the fibres rotate and bend inside the
subsets, and their image, blurred along z, changes with them); the affine part of their
displacements has `∂u_x/∂y = −0.047` and `∂u_y/∂x = 0.020`, a shear of the nominal size
(the paper defines neither its shear nor gives its field). Sheared by 30 %, the affine
guess fails (the images averaged into blocks decorrelate) and subsets of 25 voxels cannot
follow it from the reference.
