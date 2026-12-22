# 118. Seeds of boxes and of rectangles (`models.seeded`)

**Shapes.** `shape: box` (per phase, `phase_shape`) makes the seeds boxes of the half sides
$a \ge b \ge c$ in the ratios $a/b$ and $b/c$ (rectangles in the plane), of the volume of the
sphere of their equivalent diameter, $8abc = \pi d^3/6$ ($4ab = \pi d^2/4$ in the plane).

**Breakdown.** The largest sphere inscribed in a box about a point has the radius of its
least distance to the faces. Those of the radius $c$ fill the slab about the medial rectangle
$|x| \le a - c$, $|y| \le b - c$ of the box (on a lattice of the spacing $0.5\,c$): all of
it but a rounding of the radius $c$ along its edges. A sphere of a radius $r < c$ touching
the two faces of an edge has its centre on the edge of the box eroded by $r$: at the levels
$k = 1, 2$, $r = c/2^k$, spheres along the twelve edges of the eroded boxes (at the spacing
$k\,r$) fill those roundings down to that of the radius $c/4$; the spheres within larger ones
are dropped, and the spacings widen to keep 256 spheres at most (`box_spheres`). They fill
(Monte Carlo) a cube with 53 spheres at 87.7 %, the boxes $(2, 1, 1)$ with 89 at 90.4 %,
$(2, 1.5, 1)$ with 115 at 91.9 %, $(3, 2, 1)$ with 193 at 93.6 %, $(4, 2, 0.5)$ with 238 at
85.6 % (the spacings widened). A rectangle takes the circles of the radius $b$ on its medial
segment $|x| \le a - b$ and, at the levels $k = 1, 2, 3$, one of the radius $b/2^k$ at each
corner of the rectangle eroded by it: 98 to 99 % of it with 13 to 29 circles.

**The grains.** The ellipsoid of the same second moments as a box of half sides $a, b, c$
has the semi-axes $\sqrt{5/3}\,(a, b, c)$, in the ratios of the box: `seed_comparison`
compares the ratios of the boxes with those of their grains, and the diameters with those of
the volumes of the seeds, kept with them. Periodic cubes, seed 1, the equivalent diameter 1:
cubes aligned with the box (edge 4, 123 grains, 6519 spheres), the diameters of the grains
within 7.2 % RMS of their seeds, their ellipsoids of the ratios 1.13 and 1.12 (those of the
cells of spheres 1.15); boxes of the ratios 2 and 1.5 at random (edge 4, 123 grains, 19 557
spheres, placed in 16 s, verified in 135 s), within 8.7 %, the ratios 1.86 and 1.51, the axes
7.0° from those of their seeds. In the plane (squares of edge 10), rectangles of the ratio 2
along $x$, 19.1 % (the ratio 1.97, the axes within 7.5°); squares at random, 15.5 % (the
ratio 1.30); ellipses of the ratio 2 along $x$, 7.3 % (2.31; 4.4°). Polygonal seeds jam the
sequential addition sooner — 43 % of the rectangles crowded for 27 % of the ellipses, the
small circles of their corners counting their overlaps in their own radii — and their grains
deviate more; left out (`crowded: leave`), 54 of the 128 rectangles, the grains of the
others 32.7 % from their seeds. The template `seeded_precipitates` (the cubes of γ′ of a
nickel superalloy aligned with the box, of lognormal diameters about 0.4, 0.6 of the volume,
in a matrix of seeds of 0.12 merged into one region) gives 62 cubes within 1.7 % RMS of their
seeds (a bias of −0.3 %), of the ratios 1.03 and 1.02, and the fractions 0.592 and 0.408: the
small seeds of the matrix, placed last, fill around the cubes without deforming them.

**Phases filled.** The seeds of each phase are drawn until their volumes fill its fraction
of the volume: $q_i V / E[V_i]$ of them on average (the shares $p_i \propto q_i / E[V_i]$
of a phase drawn at random for each seed), the fractions of the seeds
then exact to a seed, where phases drawn at random fluctuate: for the template
`seeded_precipitates`, 0.559 and 0.610 of precipitates in two realizations with the phases at
random, 0.604 to 0.607 in four filled (their grains 0.583 to 0.593).

Checked (`tests/test_seeded_phases.py`): the spheres of a cube and of the boxes $(2, 1, 1)$
and $(3, 2, 1)$ inside them and filling 87 % of them at least, 256 at most, the circles of
rectangles 97 % of them; cubes aligned with the box, their half sides and volumes, their
grains of their volumes within 8 % RMS; rectangles of the ratio 2 along $x$, their grains
of ratios 1.6 to 2.6 along their seeds (within 8°); boxes and ellipsoids of two phases, the
table of the volumes of the seeds; the parameters checked.
