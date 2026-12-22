# 213. Kirigami written in one line: the notation and the identity of designs (`kirigami.notation`)

**The sheet and its pieces.** A string of the line notation of kirigami (Hanakata 2026)
describes only what is cut in the sheet `[0, L] × [0, W]` (mm), clamped at `x = 0` and
`x = L`, pulled along `x`, free along `y = 0` and `y = W`. In the free form a point
`(x, y)` of the string is the point `(L/2 + x, W/2 + y)` of the sheet, or `(L/2 + x, d)`
and `(L/2 + x, W − d)` for `b+d` and `t-d`. A slit `V`, `H`, `D`, `A` or `Rθ:` of length
`ℓ` at `c` is the segment `c ± (ℓ/2)(cos θ, sin θ)`, `θ` = 90°, 0°, 45°, 135° or the
angle given; a crack `Kℓ@x` the segment from `(L/2 + x, 0)` to `(L/2 + x, ℓ)` (from the
top edge with `t`); an ellipse the polygon inscribed in it whose chords stray at most
0.01 mm from it; a strip of width `w` along the cubic Bézier curve `B(t)` the polygon of
the points `B(t) ± (w/2) n(t)`, sampled within the same tolerance. A group applies its
operations from left to right about the origin of the string, each adding images to its
pieces: `{mx}` `(x, y) → (−x, y)`, `{my}` `(x, y) → (x, −y)`, `{i}` `(x, y) → (−x, −y)`,
`{tpxn}` the translations `(k − (n − 1)/2) p` along `x`, `k = 0 … n − 1`; a piece that is
its own image (within 1 nm) is kept once.

**The lattice form.** `P px x py S s O o [motif] N n E e` places the points `x_i = x₀ +
i px`, `x₀ = (L − (n − 1) px)/2`, `y_ij = W/2 + o + (i s + j) py` (`i = 0 … n − 1`, every
`j` whose motif reaches the sheet). A slit of the motif written at `(u, v)`, fractions of
the cell, is centred at `(x_i + u px, y_ij + v py)` and kept if its extent along `x` lies
within the band `[x₀, x₀ + (n − 1) px]`, so that solid pads remain at the clamped ends;
any other piece is placed in mm from the point and copied whole. Every cut is clipped
where it crosses a free edge (an edge crack), and every piece of a cut shorter than `e`
is dropped.

**Kerfs.** A cut with a kerf `k` is a slot: each straight segment the rectangle of width
`k` along it, extended by `k/2` at the two ends of the cut (square caps), mitred wedges
where segments meet (bevelled beyond a mitre of four half-widths), the union convex
pieces; an end on a free edge carried `max(overcut, k/2)` beyond it (1 mm by default), so
that the slot opens the edge.

**Canonical string.** The numbers rounded to 1 µm (half away from zero, in whole
nanometres, so that the image of a rounded number is the rounded image), the fractions
reduced, the pieces of every group sorted and those repeated removed: printing the
canonical string again returns it.

**Geometry key.** The pieces in the frame of the centre of the sheet are keyed with
their coordinates rounded to 0.01 mm: a slot or a polyline by its points in the order
that gives the smaller tuple of the two directions, a hole or a solid polygon by its
smallest rotation and direction, extra points along straight stretches left out; an
ellipse by its centre, its semi-axes (the larger first) and its angle modulo 180°; a
strip by its control points and width. The cuts of zero width are keyed as the chains of
their network: their segments split where they meet (their arrangement), joined through
the points where exactly two meet, each chain running between ends, crossings and
junctions or around a loop, so that two slits end to end and the polyline through them,
or two crossing slits and their four arms, have the same chains. The key is the first 12
hexadecimal digits of the SHA-256 of the size of the sheet and of the smallest, among the
sorted keys of the pieces under the four symmetries `(±x, ±y)` of the sheet, of their
texts: the same however the design is written, and under the two mirrors of the sheet.

**Checked** (`tests/test_kirigami_notation.py`): equal keys for designs written in other
orders, with symmetry operations, in the free and the lattice forms, with extra points,
mirrored or split at a junction; different keys for different designs; canonical strings
that parse back to themselves; refused strings with the position of their fault; the
lattice of the rotating squares (65 cuts, 732 mm of cut, its band) and its free form
with the same key; the area of slots (`84 mm²` for a slit of 40 mm of kerf 2, mitred
polylines, the overcut at an edge); the outlines of ellipses within their chord
tolerance; the keys of the twenty designs of the corpus, frozen.
