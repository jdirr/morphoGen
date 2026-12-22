# 328. A periodic cell of the fibres measured (`FibreTracks.periodic`)

The periodic solvers (FFT, periodic finite elements) want a cell that repeats along its
three axes. A region of a scan does not: fibres are cut by its sides, and they drift over
its height. Czabaj et al. (2014) cut their fibres out of a box about them, which left a layer
of matrix along its sides, and Creveling et al. (2021) mesh the region with its fibres cut by
its sides and load it without periodicity, shrinking the radii of fibres that touch. `periodic` makes the tracks of §327 such a cell, of the box of the image.

**The fibres kept.** The fibres span at least 0.9 of the slices (`min_fraction`). Their
centres are held at the ends over the slices they miss, and smoothed along the axis by
their median radius. A section cut by a side of the frame has a centroid pulled inside
and an area short of the fibre's. The centre of a disc of radius `r` at the signed
distance `x` from a side has the area `A(x) = r² acos(−x/r) + x√(r² − x²)` inside, so `x`
solves `A(x) = A` (Brent's method). The centre is moved along the normal of the side
nearest the centroid, its tangential coordinate kept. `r` is the fibre's own radius from
the sections clear of the frame; for a fibre whose every section is cut, it is the median
radius of the others.

A fibre is kept whole if its mean centre lies in the box, and left out otherwise. Each
fibre then counts once and whole, and the expected fraction of the cell is the region's.
A fibre seen on both sides of the frame of a periodic image is kept on the side of its
centre. Two lines that still stay, wrapped on the torus of the plane, within half a radius
of each other (median over the slices) are one fibre: the one of larger sections is kept.

**Closing along the axis.** A fibre must close on itself across the faces normal to the
axis. Its drift `D`, from its first slice to its last extrapolated one slice further, is
taken off in proportion to the height, `c(k) − D k/n`. This turns each fibre by the angle
of its drift over the height, `atan(|D|/L)`, whose RMS the summary gives.

**The overlaps.** Fibres near opposite sides of a cropped region meet across the seams of
the torus, and the drifts taken off move fibres into others. They are freed by the steps
of §95 (`kernels.long_fibres.relax_chains`): the pushes of the overlapping segments,
smoothed along each fibre, down to `min_gap`, the nodes taken every `stride` slices (about a
radius). A fibre that cannot be freed is dropped, the one pushed hardest first. The fibres
become closed chains of spherocylinders, a `PrimitiveUnion` of a periodic domain.

**Checked** (`tests/test_fibre_tracking.py`):
- the centre of a disc cut at `x` = −1.5, −0.4, 0, 0.7 and 1.9 radii by each side, found
  again from its area; an uncut disc left alone;
- the image of a periodic realization of `long_fibers` (0.45, radius 2.5, RMS 3°, `l` =
  12, 80 × 80 × 160 voxels), its periodicity forgotten: its 37 fibres rebuilt, none dropped,
  the fraction within 1 %, the drifts below 0.3°, no overlap, the centre lines within 0.15
  of the exact ones on average and 0.3 at most;
- a region of 80 × 80 × 120 cut from a larger periodic specimen (0.5, `l_t` = 6): a periodic
  cell of the region's size, its fraction within 0.04 of the region's, no overlap, fibres
  left out, drifts below 3°.

**Measured.** The periodic specimen of the check rebuilt: 37 fibres (4 copies on the far
sides left out), fraction 0.4532 against 0.4547, the centre lines within 0.094 of the exact
ones on average (0.16 at most). Its conductivity tensor by FFT (fibres 20 times the
matrix's), against the original's on the same voxels: −0.5, −1.3 and −0.2 % along x, y and
z. Regions of 40 × 40 × 60 cut from specimens 80 × 80 × 120: fractions 0.441, 0.435, 0.503
and 0.561 for regions of 0.423, 0.449, 0.498 and 0.537. No fibre dropped, the drifts 0.7
to 1.1° RMS, 7 to 16 steps, 0.1 s.

*Limits.* The fibres held at their ends are straight there. A fibre counted by its centre
leaves the fraction of a small region to chance (±0.025 for 35 fibres). The drift taken off
turns the fibres slightly. The fibres near the seams are moved apart where the region was
not periodic: the cell is a periodic image of the region, not the region.
