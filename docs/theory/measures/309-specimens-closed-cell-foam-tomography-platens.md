# 309. Specimens of a closed-cell foam from their tomography, between platens (`validation.alsi_foam`)

The case study [a closed-cell aluminium foam](../../case_alsi_foam.md) computes the stiffness of
three plates of an AlSi10Mg foam from their segmented scans and sets it against their
compression tests, the nanoindentation of their walls and the authors' own computations
(Schlüter et al. 2026; Zenodo record 16980358, CC BY 4.0).

**Members of remote archives.** The record's archives weigh 2.2 GB; morphoGen needs 5.5 MB
of them. A zip archive ends with the record of its central directory (its offset and size),
and the directory gives each member's offset, compressed size and method: `RemoteFile` reads
a file over HTTP as a seekable stream of range requests, so that `zipfile` reads the
directory and then only the members asked for, each checked against the SHA-256 sum that
morphoGen recorded (`fetch`). Where a server ignores ranges, the whole archive is fetched,
checked against the MD5 sum that the record publishes, and the same members extracted.
Workbooks are read without a spreadsheet library (`read_xlsx`): a `.xlsx` is a zip of XML
sheets whose text cells point into a table of shared strings.

**A specimen between platens.** The ends of a specimen's box hold under 1 % of solid: a
periodic cell of it would cut it across. The cell is made as the test is: the specimen, its
rough ends cut, between two platens bonded to its ends (ten times as stiff as the walls), a
layer of void on its sides, which leaves them free; a mean strain imposed along the axis of
the periodic cell compresses the specimen, and its modulus is the cell's mean stress over the
specimen's section divided by the strain over the specimen's length.

**Coarse voxels.** Blocks of `k³` voxels become one voxel whose phase is its fraction of
walls, as stiff as that fraction of the walls' modulus: the mass of the walls and their
connections are kept. Coarse voxels stiffen walls that are a few voxels thick and bridge gaps
that fine ones leave open: on a block of the first specimen the modulus is multiplied by
0.68 from voxels of 182 µm to 60.6 µm, and still falls by 23 % from 121 µm to 60.6 µm, so
that the computations are brought to 60.6 µm by that ratio, an estimate.

**Plates and cores.** The segmented volumes are 3.03 to 3.63 mm thick; the paper cut the
plates 5 mm thick. Raw slices of the scans (`scan_slice`, read out of the archives of DICOM
files by range requests: tags for the rows and columns, the pixels the last bytes) show
each plate tilted by a few degrees in the stack. For a plate of section `S` and thickness
`t`, whatever its tilt, the volume of its metal is `∫ f(z) A dz = f_S A t`, `f(z)` the share
of metal of the slice at `z`, `A` the area of a slice and `f_S` the share of a slice that
holds the whole section: `t = ∫ f dz / f_S` (`scan_thickness`), 4.7 to 5.1 mm. The volumes
are cores, the slabs in which every slice holds the whole section; the tests' 110 mm²
(22 × 5 mm) is the section of the plates.

**The comparison.** The paper's measured moduli are slopes between fixed nominal stresses
(0.2 to 0.6 MPa to 80 N, 0.2 to 3.2 MPa to 350 N), which the workbook gives again within
2.8 % for ten ramps of eleven. Its homogenization (linear displacements on the boundary of
the box, Table 5) is 1.29 to 1.61 times its simulated tests (Table 8), the upper bound of
such conditions; morphoGen's cores between platens at 60.6 µm lie 13 % below to 23 % above
the simulated tests, and the tests 0.95 to 1.91 times morphoGen's. The record's own
numerical archive holds another run, 11 to 34 % stiffer than the paper's tables; a later
record (doi:10.5281/zenodo.17661589) holds Table 5. The anisotropy of the tests is that of the
contacts of their platens, not of the foam (§311).

References: Schlüter, A., et al. (2026), Production Engineering 20, 24,
doi:10.1007/s11740-025-01403-5; L. J. Gibson, M. F. Ashby (1997), *Cellular Solids*.
