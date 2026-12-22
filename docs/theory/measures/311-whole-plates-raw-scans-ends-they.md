# 311. Whole plates from their raw scans, the ends they stand on and the strain their faces show (`validation.alsi_foam`: `plate`, `seat`, `platen_test`)

The tests of the foam of §309 find its plates stiffer along one axis of their plane than the
other by a third; the cores, the paper's computations and the cells say otherwise. The
case study (section 8 of [its page](../../case_alsi_foam.md)) computes the plates whole, from
their raw scans, and the tests as they were made.

**Plates from their scans.** The archives of a scan are downloaded by parallel range
requests, each checked against Zenodo's MD5 sum, and each slice is reduced to its grey levels
averaged over blocks of 4 x 4 pixels and to its metal at 15.1 µm (`fetch_scans`). The
binned scan (60.4 µm, `scan_grey`) holds the plate tilted and turned: its metal, the largest
part of the voxels above the threshold of the scan, gives the angle of its edges (that of
the rectangle of least area that holds its footprint, between the 0.1 and 99.9 percentiles
of its points), the normal of its faces (the mean of the normals of the planes that bear on
its top and its bottom, `bearing_plane`) and the centre of its box (`plate_frame`). The grey
levels interpolated on a grid of the plate in that frame are thresholded where the authors'
core, found in the grid by the largest correlation of the metal with the authors' solid,
holds its share of solid; the axes of the frame are the authors' (no turn or mirror lies
closer). A plane that bears on points is the solution of a linear program: the largest mean
over the points of `a + b u + c w` under `a + b u_i + c w_i ≤ h_i`.

**The camera's face.** The paper's photograph of a plate (its Fig. 1, the face with the
pattern of the correlation) is matched with the depth of the pores of each face of the
plate, under the eight turns and mirrors of the square: the face +z of B, the others below
a tenth of its correlation.

**Seated between parallel platens** (`seat`). The ends of a plate, read at 15.1 µm in its
frame (`plate_ends`: the farthest point of the metal in each bin of 15.1 µm of an end, the
specks outside the plate left out), stand out of the planes that bear on them by tenths of a
millimetre; a test compresses a plate of 22 mm by `ε L`, 2 to 11 µm for strains of 0.1 to 0.5
mstrain. The platens touch an end where it stands out. A plate stood on its end `s` rests on
the plane that bears on it; the upper platen, parallel, touches the other end where the
plate, measured from that plane, is longest. Each end is crushed from its platen until the
bins within the crushed depth `d` carry the force at the flow stress `σ_y` of the walls:
their number is `F / (σ_y h²)`, `h` = 15.1 µm (`FLOW_STRESS`, 160 MPa for cast AlSi10Mg,
not measured by the paper). For a plane wedge the touched bins lie along its longer edge
whichever end the plate stands on; for rough ends they depend on it.

**The platen test with contacts** (`platen_test(..., seating=...)`). In the periodic cell of
§309 the platens are bonded to the columns of voxels (along the axis) whose ends touch them
and kept four coarse voxels clear of the others, which stay free; the platens do not turn
(the cell's mean strain has no shear), as those of a machine with fixed platens.

**Virtual extensometers.** The displacement along the axis of the surface that a face shows,
the first voxel of solid of each column seen from the face, at its outer nodes, is averaged
over a square of 1 mm at each end of a line; the strain of the line is the difference over
the length between them. Six lines, across the face at 0.12 to 0.86 of its width and 3 mm
clear of each platen, are the paper's (its Fig. 4); the modulus a face reads is the force
over the section over the mean of their strains (`EXTENSOMETERS`).

**Results.** The three plates are 22 x 22 x 5.1 to 5.3 mm, their share of solid rising by
half from their face −z to their face +z (the paper names gravity's drainage during foaming
among the causes of anisotropy), and isotropic in their plane: between bonded platens their
moduli along x and y differ by 2 to 6 %, read on the face +z by 1 to 10 %. Crushed at 80 N,
their ends lose 3 to 115 µm where the platens touch them. With these contacts the face +z
reads 0.75 to 2.2 times what bonded platens give, and `E_x / E_y` ranges over the placings
from 0.75 to 0.94 (A), 0.44 to 0.85 (B) and 0.87 to 1.58 (C), against the tests' 1.42, 0.76
and 1.32: B's direction follows from its ends whatever end it stood on, C's ratio lies in its
range, A's does not. The anisotropy of the tests is that of their contacts, which the data
do not fix to the micrometre: the foam is isotropic in its plane.

References: Schlüter, A., et al. (2026), Production Engineering 20, 24,
doi:10.1007/s11740-025-01403-5; Zenodo record 16980358 (CC BY 4.0).
