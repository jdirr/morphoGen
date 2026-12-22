# 214. The material of a cut sheet, its checks and its meshes (`kirigami.geometry`, `kirigami.checks`, `kirigami.mesh`)

**The material.** The sheet less its holes and the slots of its cuts with a kerf, its
solids added back within the sheet; the cuts of zero width have no area. The segments of
all the pieces are split where they meet (their arrangement: the intersections of the
segments, their points closer than `10⁻⁶` mm merged); each sub-segment knows whether the
material lies on its left and on its right (from two points just beside its middle: in
the sheet and in no hole or slot, or in a solid), and the area of the material is that of
its oriented boundary,

$$A = \frac12 \sum_{\text{sub-segments } a \to b} (x_a y_b - x_b y_a),$$

over the sub-segments with the material on one side only, each run with it on its left
(`material_area`).

**Checks.** The distances between the pieces are exact: between segments, zero where
they cross, and between a segment and a polygon. The faults: a piece reaching a clamped
end `x = 0` or `x = L` (within `10⁻⁶` mm), or a cut leaving the sheet; cuts of zero width
that cross or touch (where cuts meet they must be slots); a cut of zero width running
into a hole or a slot; a hole or a solid whose sides meet other than at the vertex they
share (a polygon that is not simple); a ligament narrower than `min_width` (1 mm) between
two pieces, or between a piece and a free edge that it does not open onto, reported at
the middle of its narrowest gap. The connectivity is found on pixels of 0.1 mm
(`min_width/4` below 0.4 mm, coarser beyond `3·10⁷` pixels): the holes and slots removed
(their middle lines too, so that a slot narrower than a pixel still parts the material),
the solids added back, the cuts of zero width drawn as the pixels they cross, the
material labelled by its 4-connected components; the sheet is cut in two if no component
touches both clamped ends, and a piece of four pixels or more is loose if its component
touches neither.

**Meshes.** The size field is the smallest over its sources of

$$h(p) = h_i + (h_{\text{far}} - h_i)\,\min\!\left(1, \frac{\max(0, d(p, S_i) - r_i)}{g}\right),$$

`h_far` far from all: the cuts and the sides of the holes, slots and solids (`h_cut`),
the tips of the cuts within the sheet (`h_tip = h_cut/2`), the necks narrower than `gap`
(`h_hinge` within `r_i = gap/2`), and the short sub-segments and close vertices of the
pattern (by octaves of `h_cut`), `g` the grading (`4 h_far`). The sub-segments of the
arrangement are split at the size of the field, the far field seeded on a hexagonal
lattice of side `h_far`, and the Delaunay triangulation (Qhull) refined in the manner of
Ruppert (1995): a sub-segment whose diametral circle holds another point is split (the
free points within it removed), at its middle or, from an end that is a vertex of the
pattern, at the distance nearest to its middle that is a power of two times 1 µm (the
concentric shells that end the refinement near small angles); then the triangles of the material larger than the field
or with an angle below `min_angle` (25°; not those whose shortest side is already below a
quarter of the field and of the finest size) receive their circumcentres, worst first, unless these encroach a
sub-segment, which is split instead. The triangles of the material are those of the
regions bounded by the sides of the holes, slots and solids and by the outline of the
sheet that lie in the material. The points of the cuts of zero width are then
duplicated: around each point, the corners of the triangles joined across the edges that
are not on a cut make one node, so that a point on a cut has two (its lips, free edges
of the mesh), a junction of `k` arms `k`, and a tip inside the sheet one.

**Checked** (`tests/test_kirigami_checks.py`, `tests/test_kirigami_mesh.py`): each fault
of the paper's Fig. 12 found and located within 0.2 mm, self-crossing holes and solids,
slots that meet, the corpus valid with its hinges; the area of the material from the
arrangement against the sum of the triangles of the mesh (`10⁻¹⁰`), and against the closed
form of a hole, a slot and a solid; the single cut of the paper (79 nodes doubled, its
lips apart, no two triangles of its two lips sharing a node, its angles above 25°), the
pitch cell (its boundary of 1047 mm, as in the paper); every design of the corpus meshed,
its angles above 23° and its area that of the material (`10⁻⁹`; slow).
