# 337. Fibres of public scans measured against their papers (`validation.fibre_scans`)

§325 and §327 are checked on images whose truth is known. Two groups published scans of
carbon fibre composites with what they measured on them, and the settings that measured it.
`validation.fibre_scans` fetches them, reads them, and measures the same things with
morphoGen's functions; `examples/fibre_scans.py` runs it all (about 35 minutes, 5.3 GB of data).

**Jeppesen et al. (2021).** Their pultruded and pre-preg scans (Zeiss Xradia 520, 2.87 µm,
1003 images of 1013 × 992, TXM files of 2 GB; Zenodo 4446499, CC BY 4.0) are read from their
OLE streams (`read_txm`). Their notebooks give the rest: the crop (853 × 658 × 637 and
853 × 582 × 603 voxels, the pre-preg's turned by `np.rot90(k=1, axes=(1, 2))`), the scales
`σ` = 1.275 and `ρ` = 2.55 voxels (half the fibre diameter of 7.3 µm, and the diameter), and
the voxels measured. Those are the reconstructed voxels eroded by the filters' reach (10
voxels, scipy's cross), 25 voxels off every face, above Otsu's threshold on 1024 bins. The
angles are `θ` to the axis of the images `X` and the projections `Θ_XY = arctan(v_Y/v_X)` and
`Θ_XZ = arctan(v_Z/v_X)` (their eq. 6), and `η_o` is the mean of `cos⁴θ` (their eq. 5).
`jeppesen_orientation` measures them with `fibre_orientation` by blocks of 64 images, each
with the filters' reach about it, on all the voxels (188 and 138 million):

| | median `θ` | mean `Θ_XY` | SD `Θ_XY` | mean `Θ_XZ` | SD `Θ_XZ` | `η_o` |
|---|---|---|---|---|---|---|
| pultruded, morphoGen | 1.315° (1.3° in bins of 0.1°) | 0.186° | 1.751° | 0.457° | 1.179° | 0.9973 |
| pultruded, Jeppesen et al. | 1.3° | 0.19° | 1.75° | −0.46° | 1.18° | 0.9973 |
| pre-preg, morphoGen | 1.975° (1.9° in bins) | 0.301° | 3.439° | −0.500° | 2.766° | 0.9924 |
| pre-preg, Jeppesen et al. | 1.9° | | 3.42° | | 2.75° | 0.9924 (notebook) |

Their medians are read from a histogram of 0.1° (the left edge of the bin where the
cumulative share passes one half), which gives theirs exactly. The spreads agree within
0.1 % and 0.6 %. Our Otsu thresholds are 25 161 and 14 416, against 25 181 and 14 463 in
their notebooks (skimage's histogram). The mean of `Θ_XZ` of the pultruded scan has the
paper's magnitude and the opposite sign. Their code (`structure_tensor_workers.py` on the
record) computes it as `arctan(v_Z/v_X)` as here, and the sign of an eigenvector cancels
in the ratio. The difference is therefore one of the direction of the columns, as their TXM
reader returns them, which we cannot check without it; the spreads, `θ` and `η_o` do not
depend on it. 12 and 8.5 minutes on one core.

**Emerson et al. (2017).** Their carbon fibre scan (Zeiss Xradia 410, 0.964 µm, 995 slices
of 1017 × 992, fibres of 7 µm: 7.3 pixels across) is in an archive whose directory is
missing: the file on the server ends at 1 079 099 392 bytes, after 708 whole glass fibre
slices, inside the next.
`streamed_members` reads its entries from their local headers, each checked against its CRC:
the 995 carbon slices, their notes and the labelled images are whole. Their test slice
(300 × 300 pixels, not used to train their classifier) holds 1184 hand-marked centres. On
the 1068 of them more than a diameter from its sides, within half a radius:

| | found | false (no mark within half a radius) | mean distance |
|---|---|---|---|
| sections (Otsu, the watershed) | 0.973 | 92 | 0.55 pixels |
| templates (radius found) | 0.997 | 25 | 0.55 pixels |
| templates (radius 3.5 µm given) | 0.987 | 23 | 0.55 pixels |
| likelihood (Creveling et al.) | 0.744 | 2 | 0.55 pixels |
| Emerson et al.'s classifier (their Fig. 10) | 1.0 | | |

Their Table 2 holds the means of the angles of the local orientation of their fibres: the
differences of their centre lines over `D` = 30 slices (`R` = 4 diameters), after their
processing and in their reference frame. Their centre lines (5635 fibres, 4.34 million points)
are already processed and turned: on them `emerson_orientation` gives 1.609°, 1.235° and
0.790° for `⟨θ⟩`, `⟨|θ_x|⟩` and `⟨|θ_y|⟩`, against their 1.61°, 1.23° and 0.79°, from the
5370 fibres longer than `D`. Their processing is applied to morphoGen's tracks. Fibres are
split where more than 5 slices are missed, those shorter than 10 slices dropped, the slices
missed interpolated, and the trajectories smoothed by a moving mean of 30 slices (the kind of
kernel is not given). Then the frame is turned: the mean of the end-to-end slopes of the
fibres through the whole depth onto `z` (`θ_MF`, `φ_MF`), and about it by `φ_PC`, so that the
principal axis of the slopes lies along `x`.

morphoGen tracked their analysed region (600 × 600 pixels, 900 slices, read from the
archive) by templates of the radius found (3.25 pixels, 3.1 µm, for fibres of 7 µm nominal):
31 807 tracks, 1285 stitches, 13 minutes. After their processing, 6058 fibres, 4166 of them
through the whole depth, against their 5635:

| | `⟨θ⟩` | `⟨\|θ_x\|⟩` | `⟨\|θ_y\|⟩` | `θ_MF` |
|---|---|---|---|---|
| morphoGen's tracks | 1.590° | 1.230° | 0.773° | 2.127° |
| their centre lines, here | 1.609° | 1.235° | 0.790° | |
| Emerson et al., Table 2 and section 5.2 | 1.61° | 1.23° | 0.79° | 2.14° |

The angles agree within 1.3 %, 0 % and 2.2 %, the tilt of the mean direction within 0.6 %.
Its azimuth `φ_MF` and the turn `φ_PC` (108.9° and 74.5° here, 18.85° and 16.60° theirs)
depend on the directions they give to `x` and `y` in their images, which their files do not
state; no one relabelling of the axes maps both, so they are not compared.

*Limits.* Both comparisons are of methods, not against a truth: of the structure tensor
against their structure tensor, of morphoGen's tracks against theirs. Jeppesen et al.'s
results are reproduced on their crop and mask only, with their scales; the glass fibre
fabric of their paper (6.3 GB, its bundles of several directions) is not used. Emerson et
al.'s glass fibre scan is incomplete on their server.
