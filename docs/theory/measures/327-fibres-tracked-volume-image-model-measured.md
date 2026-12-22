# 327. Fibres tracked through a volume image, and the model of the fibres measured (`morphology.fibre_tracking`)

The orientation of §325 is that of the voxels. Tracking follows each fibre through the
slices of a scan, as Czabaj, Riccio & Whitacre (2014) and Emerson et al. (2017) do for
unidirectional composites. They find the centres by matching templates of a fibre (Czabaj
et al.; Whitacre, Wood & Czabaj 2016; Creveling, Whitacre & Czabaj 2019), or by a classifier
trained to mark a small region about each centre, so that the marks of touching fibres do
not merge (Emerson et al.). morphoGen finds them as the sections of a threshold or by
templates (`detect`). Tracking gives the arrangement of a real specimen to the solvers, and
the parameters of `long_fibers` (§95) to the models.

**The sections.** The image is cut by the planes of its voxels normal to `axis`. The fibres
are a phase of a phase image, or the voxels of a grey image above a threshold (Otsu's by
default), the image first smoothed by a Gaussian of `denoise` if asked. In each plane the
8-connected sections are found, those that touch split by the watershed of their distance
map (§39, `analysis.stereology.separate_sections`), and the sections of fewer than
`min_pixels` pixels left out. For a grey image, the grey levels are turned into a fill: 0
at the median of the voxels below the threshold (the matrix), 1 at the median of those
above it (the fibres). The centroid of a section is that of its fill over the section grown
by a pixel, so that the partial volumes of its edge count, and its area is the sum of that
fill. For a phase image the centroid is that of its pixels, and its area their count. The
typical section is the median of all the sections of the image.

**The templates** (`detect="templates"`). Czabaj et al. (2014) match templates of a section
cut from the scan. Whitacre et al. (2016) and Creveling et al. (2019) use synthetic ones, a
disc of the fibre's radius: they fit two Gaussians to the grey levels by expectation
maximization and score each position by the sum over the disc of `log P(F|c)/P(F)`, the
posterior of a fibre over its prior (their eq. 1), positive where the disc is more likely
fibre than not (`score="likelihood"`). That score sees only the disc. Where fibres touch, as
at the fractions of composites, the disc placed between two of them still covers fibre, and
their peaks merge: on the test slice of Emerson et al. it finds 0.74 of the fibres (§337).
Centres found as the ultimate points of eroded sections break where fibres are packed
tight, as Sencu et al. (2016) report, and so does the watershed of sections here (below).
The template of `score="contrast"`, the default, is the fibre against its surround: the fill
correlated with a disc of the fibre's radius less a ring about it, the scale-normalized
Laplacian of a Gaussian of width `σ = r/√2`, `−σ²∇²G_σ`. Its response at the centre of a lone
disc of radius `r` is largest at that width, `2/e = 0.74`; between two touching fibres it is a
saddle. Its peaks above 0.1 (`min_score`), at least a radius apart, are the fibres. Each is
moved twice to the centroid of the positive fill over the pixels within `1.2r` that are
nearer to it than to any other peak (its Voronoi cell). Its area is the sum of the fill over
its cell within `1.5r`. A peak is kept if that area is at least half of the part of the
template's disc inside the frame: a peak in the matrix has none. The cells of the peaks left
out are given back before the areas are read. A section within `1.2r` of the frame is cut.
The radius is `radius`, or it is found: first that of the template of the strongest mean
contrast at its peaks on eight slices, which is small where fibres touch (their neighbours
brighten its surround), then twice `√(φA/πN)`, from the `N` fibres found in the inner part
of the slices and their fill `φ`. Each peak is one fibre: no section is merged or shared.

**The links.** Slice after slice, each fibre still open predicts its centre from its own
motion (its shift per slice over its last five observations). Sections are linked to
fibres within `max_shift` of the predictions (by default half the equivalent radius of the
typical section; times the square root of the slices since the fibre was last seen). The
cost of a pair is the distance plus `max_shift` for every slice skipped, so that continuing
a fibre beats reviving one that paused. Of the one-to-one sets of the most links, the one
of least total cost is taken (Munkres' algorithm, as Czabaj et al. 2014 link theirs; each
cluster of competing pairs alone, as Creveling et al. 2019 split their selections, so that a
slice of thousands of fibres costs little; `assignment="greedy"` takes the pairs in the order
of their costs, which gave the same tracks in every case below: with a gate of half a
radius, links rarely compete). A section
that holds the predictions of two fibres or more and is at least 1.4 times the typical section
is fibres touching that the watershed left as one: its pixels are shared among them, each
to the nearest prediction. A section linked to a fibre that is more than 1.4 times the
typical section is merged with a neighbour's that no prediction split. Its centroid lies
between the two fibres, so the centre line bridges it as a slice missed. A fibre without
a section stays open for `max_gap` slices, then ends; a section left over starts a fibre.
A fibre never branches.

**Stitching** (`stitch`; Creveling et al. 2019, sec. 2.2.4). After the slices, a fibre that
ends before the last slice is joined to one that starts after it, at most `stitch` later (by
default two diameters of the typical section). Both must be seen in at least a diameter of
slices: shorter tracks are mostly false detections, which Emerson et al. (2017) drop. The
motion of each, carried across the gap, must meet the other within `max_shift`. Of the
one-to-one sets of the most stitches, the one of least total distance is taken, and chains of
stitches join several tracks. The gate does not grow with the gap: a fibre's motion carries
it across a few diameters within much less than half a radius. A gate growing with the gap
stitched the fragments of noisy scans to the ends of fibres: 770 stitches and a
misalignment four times too large at 500 photons, before the lengths were required.

**The fibres.** The centre line of a fibre is its centroids in the order of the slices, the
slices it missed interpolated. Its equivalent radius is `√(A cos t/π)`, with `A` the median
area of its sections and `t` its mean tilt: a fibre tilted by `t` cuts a plane in an ellipse
of area `πr²/cos t`. A fibre is *whole* where its centre line stays at least its radius and
a pixel from the sides of the slices. Its sections may be merged with others that reach the
frame, so the sections that touch the frame do not decide it. `structure` makes the fibres
a realization, chains of spherocylinders through their centre lines smoothed along the axis
(by default by their median radius), in the box of the image: they can be voxelized,
meshed and homogenized like any other.

**The model identified** (`identify`), on the whole fibres that span at least 0.8 of the
slices, about their mean direction. A scan is seldom aligned with its fibres: Emerson et al.
(2017) found its mean direction 0.53° and 2.14° off the axis, and turn their scans onto it.
Here the mean of the fibres' local slopes, their shifts over the slices they share divided
by the height, is taken off every centre line (a shear along the axis, the same as a
rotation to second order in the tilt; `mean_tilt`), and each line is smoothed about its own
trend from end to end, so that mirroring its ends does not fold it:
- the fraction (the area of all the sections over that of the slices) and the radii;
- the waviness length `l`, from the correlation along the axis of the fibres' displacements
  `w` from their mean positions, on their raw centre lines. The mean taken over the window
  of `N` slices biases the correlation, so the fit is to its expectation for a stationary
  `w` of covariance `C(Δz) = exp(−Δz²/2l²)`: with `X = C − C̄_row − C̄_col + C̄`, the mean
  of the diagonals of `X` at each lag over the first, by least squares on the lags up to
  `N/2` (Brent's method on `log l`). For morphoGen's own fibres this also accounts for the
  missing mode of zero wave number (§95: no static distortion), which makes their
  correlation fall faster than the Gaussian;
- the transverse correlation `l_t`, from the correlations of the displacements of the pairs
  of fibres against the distance of their mean positions, fitted by `exp(−d²/2l_t²)` over
  all the pairs;
- the misalignment, the RMS angle to the axis of the centre lines smoothed by `s` (by
  default the median radius), where the noise of the centroids is gone. The overlaps of
  §95 are removed after the waviness, and they add bends at the scale of the segments, so
  that a realization's RMS angle exceeds its parameter, and its smoothed one falls below
  it. With `calibrate`, the parameter is the one whose own realization, in a periodic box
  of the image's size and measured the same way on its exact centre lines
  (`model_centrelines`), gives the angle measured: one realization (seed 0), the angle
  being linear in the parameter.

`identify` returns a `LongFibers` of these values. Realizations of it reproduce the
fraction, radius, smoothed misalignment and correlation lengths measured.

**Checked** (`tests/test_fibre_tracking.py`):
- four straight fibres of partial volumes: found whole, their centres within 0.03 of a
  pixel, their radii within 1 %, their angles nil;
- a fibre missing from two slices: bridged with `max_gap = 2`; with 1, broken in two
  without stitching and stitched back with it;
- three wavy fibres missing from six slices: stitched, each spans the image again, joined
  to its own continuation;
- the assignment by clusters: the most links, of least cost, as a search of every set finds
  them (150 random problems);
- the templates on fibres four pixels across, blurred and noisy: 0.98 of the sections found
  within half a radius against 0.94 for the threshold's, nearer to their centres, of the
  right radius; the radius found within 6 % at four and ten pixels across; Creveling et
  al.'s likelihood: the two Gaussians of a mixture found, four separated fibres in noise
  found; a fibre cut by the frame found, flagged cut, of its visible area;
- two fibres drifting into each other, the watershed off: their merged sections shared,
  both kept to the end;
- the frame: a fibre across it not whole, the other whole;
- wavy long fibres (0.45, radius 2.5, RMS 3°, `l` = 12, 80 × 80 × 160 voxels of partial
  volumes) against their exact centre lines: no fibre swapped, centres within 0.1 on
  average, every fibre a radius and two voxels from the frame found whole;
- their parameters identified: the fraction within 2 %, the radius within 1 %, `l` and the
  calibrated misalignment within 15 %;
- the realization of the tracks voxelized against the image: a Dice coefficient above
  0.95, the fraction within 3 %;
- the exact centre lines of a realization giving its RMS angle within 10⁻³;
- the same exact centre lines tilted by 2° as a whole: the tilt found within 0.05°, the
  misalignment, `l` and `l_t` those of the upright ones within 1 %;
- the watershed of sections public, as `section_sizes` uses it.

**Measured** (long fibres of radius 2.5, RMS 3°, a box 40 × 40 × 80 in voxels of 0.5,
seed 4; the scans parallel-beam, 180 views about `x`, attenuations 0.02 and 0.06, filtered
back projection, tracked with `denoise` of a voxel; recall: the share of the sections of the
fibres a radius from the frame found within half a radius; switches: the changes of nearest
true fibre along the whole tracks; about 1 s for 1.0 million voxels):

| | image | recall | centre error | switches | misalignment | `l` | `l_t` | radius | fraction |
|---|---|---|---|---|---|---|---|---|---|
| 0.55, `l` 10, `l_t` 6 | partial volumes | 1.000 | 0.040 | 0 | 2.57° | 10.4 | 4.12 | 2.498 | 0.553 |
| | 2000 photons, blur 0.5 | 1.000 | 0.144 | 0 | 2.80° | 10.2 | 4.00 | 2.489 | 0.534 |
| | 500 photons, blur 1 | 0.982 | 0.247 | 0 | 3.33° | 9.6 | 4.28 | 2.423 | 0.494 |
| 0.45, `l` = `l_t` = 12 | partial volumes | 1.000 | 0.040 | 0 | 2.77° | 12.7 | 15.6 | 2.498 | 0.455 |
| | 2000 photons, blur 0.5 | 0.986 | 0.155 | 2 | 4.21° | 9.5 | 12.6 | 2.521 | 0.455 |
| | 500 photons, blur 1 | 0.956 | 0.251 | 5 | 4.14° | 13.2 | 8.9 | 2.438 | 0.412 |

The truths: misalignment 3° (realized 3.60° and 3.11°, the overlaps removed), fractions 0.553
and 0.455. A partial-volume image gives the misalignment within 8–14 % and `l` within 4–6 %,
as do the scans of the dense fibres. Their `l_t` is 4 for a parameter of 6: at 0.55 the
removal of the overlaps pushes neighbours apart and decorrelates them, and the estimators
on the exact centre lines give 4.3. A coherent waviness (`l_t` = 12) in a box 3.3 `l_t`
wide holds a few transverse modes only (16 found). On its scans the few links taken to the
wrong object kink the centre lines and raise the misalignment by a third. The radius and
the fraction fall with the noise: the threshold of a blurred image erodes the sections, as fibres measured in scans come out too
thin elsewhere (Emerson et al. 2018 against electron microscopy: 2.8 % at about six pixels a
diameter; Creveling et al. 2021, who suggest enlarging the radii when the true size is
known: `structure(radius=...)` and `periodic(radius=...)` take it).
Smoothing the scan by two voxels merges neighbours (recall 0.40 to 0.85); without smoothing,
the watershed splits the noisy sections of 500 photons into a thousand fragments of tracks.

**Sections against templates** (the same two models and scans, the voxels 0.5, 0.7, 1.0
and 1.25: 10 to 4 pixels across a fibre; the sections the better of no smoothing and a
voxel's, the templates of the radius found, or given (*) where it was not found; recall,
misalignment, `l`, `l_t` and the fibres that `identify` used):

| | pixels across | photons | sections | templates |
|---|---|---|---|---|
| 0.55, `l` 10, `l_t` 6 | 10 | 2000 | 1.000; 2.80°, 10.2, 4.0 (26) | 0.999; 2.51°, 10.4, 4.0 (31) |
| | 10 | 500 | 0.982; 3.33°, 9.6, 4.3 (24) | 0.968; 2.79°, 9.8, 3.8 (29) |
| | 7.1 | 2000 | 0.990; 3.31°, 8.5, 4.0 (28) | 0.989; 2.81°, 10.6, 4.1 (27) |
| | 7.1 | 500 | 0.946; 4.77°, 11.4, 11.0 (2) | 0.900; 3.54°, 7.8, 3.6 (20) |
| | 5 | 2000 | 0.970; 3.80°, 7.2, 3.5 (23) | 0.984; 2.75°, 10.0, 3.9 (27) |
| | 5 | 500 | 0.757; 15.5°, 9.5, 0.2 (5) | 0.857*; 4.90°, 4.4, 3.0 (13) |
| | 4 | 2000 | 0.846; 6.22°, 5.5, 3.7 (13) | 0.958; 3.27°, 7.8, 3.5 (25) |
| | 4 | 500 | 0.334; 15.4°, 10.6, 0.2 (4) | 0.561*; 6.23°, 10.3, 3.8 (2) |
| 0.45, `l` = `l_t` = 12 | 10 | 2000 | 0.986; 4.21°, 9.5, 12.6 (21) | 0.993; 2.83°, 13.1, 16.2 (23) |
| | 10 | 500 | 0.956; 4.17°, 13.1, 8.6 (21) | 0.968; 3.00°, 11.8, 12.1 (21) |
| | 7.1 | 2000 | 0.988; 3.32°, 10.7, 9.5 (21) | 0.991; 2.99°, 11.8, 13.5 (22) |
| | 7.1 | 500 | 0.917; 4.55°, 7.7, 7.8 (20) | 0.905; 3.64°, 8.7, 6.4 (15) |
| | 5 | 2000 | 0.947; 3.88°, 9.9, 10.8 (18) | 0.985; 3.30°, 11.8, 12.6 (20) |
| | 5 | 500 | 0.807; 16.3°, 7.9, 5.9 (7) | 0.880*; 4.50°, 5.0, 5.8 (13) |
| | 4 | 2000 | 0.841; 8.15°, 4.4, 9.1 (11) | 0.955; 3.34°, 10.5, 8.8 (19) |
| | 4 | 500 | 0.438; 9.54°, 47.5, 0.1 (3) | 0.665*; 5.14°, 4.8, 6.5 (3) |

The templates link no fibre to the wrong one in any of these scans (the sections up to 25
times along the whole tracks). Below seven pixels across a fibre the sections lose touching
fibres and their tracks kink; the templates keep the misalignment within 0.7° of the
noiseless images' (2.57° and 2.77°) down to four pixels at 2000 photons. At 500 photons and a blur of a voxel
both fail below seven pixels: the radius found by the templates is then wrong (recall 0.20),
and given, the templates still find only 0.56 to 0.88. Creveling et al.'s likelihood finds
0.89 to 0.99 at ten pixels, 0.41 to 0.82 at four and five pixels and 2000 photons. The templates' fraction comes out
8 to 16 % low on the scans, their partial-volume images within 2 %: the noise spreads the
fill beyond the cells. Their radii, from the median sections, are right within 9 %. The
templates take about twice the time of the sections (2.6 s against 1.4 s for the million
voxels of ten pixels across, the radius found), the likelihood five times more; a slice of
Emerson et al.'s scan, 600 × 600 pixels and 4900 fibres, about a second.

*Limits.* The fibres run along an axis, cross the slices once, and never branch; a fibre
that ends (a broken fibre) is two, and so is a track broken for longer than `stitch`, or
whose pieces are shorter than a diameter. The watershed and the merges of touching sections
depend on their shapes: fibres pressed together over long lengths, or flattened, are not
split. The templates are discs: a fibre tilted far from the axis (an ellipse) or of another
size than the others is matched worse. Their areas come out low in noisy scans (below)
while their radii, from the median section, do not. The
identified model is that of `long_fibers`: a Gaussian waviness, one radius. Without
`calibrate` the misalignment is the measured angle at the scale of the smoothing.
