# 119. Meshes of the plane and their finite elements (`mesh.triangles`, `homogenization.plane`)

**Structures of the plane.** A structure invariant along $z$ — the columnar grains of a
tessellation whose germs lie in one plane (the seeds of the plane of §117), the section of
long fibres, a layer whose fields do not vary through its thickness — is meshed in its plane
by triangles (`TriMesh`: three- or six-node elements counterclockwise, a phase each, a grain
each with the orientations of the grains, the rectangle of the box, its periodicity, the
height $z$ of the plane and the thickness of the box). The mesher in space cannot take such a
tessellation: its cells are prisms through the whole thickness of the box, and its facets
across the faces $z$ are the cells themselves.

**Exact polygons.** With all the germs in one plane, the cell of a germ is the prism of its
cell in the power diagram of the plane, the points of least power distance
$|x - x_k|^2 - w_k$. The cell of germ $i$ is the polygon cut from a rectangle about the box
by the half planes of its neighbours $j$,

$$(x_j - x_i)\cdot x \le \tfrac12\,(|x_j|^2 - |x_i|^2 - w_j + w_i),$$

clipped one after the other (Sutherland and Hodgman), the neighbours taken from a k-d tree
of the germs and of their eight periodic images until the farthest of them lies beyond
$\rho + \sqrt{\rho^2 - w_i + w_{\max}}$, $\rho$ the reach of the polygon from its germ — no
farther germ can cut it. In a periodic box, the polygon and its eight translates are cut by
the box; the vertices of the pieces are merged within $10^{-9}$ of the box
(`planar_pieces`). The areas of the pieces are those of the exact cells in space over the
thickness (`grain_shapes`) to $3 \cdot 10^{-14}$.

**Edges graded from the small features.** The edges between grains and those of the sides are
subdivided, then kept as they are while `mmg2d` remeshes the grains (`-nosurf`): left to
`mmg2d`, the interfaces would follow its smooth curves through the corners of the polygons
(the nodes of the boundaries 6·10⁻³ off the polygons, the areas of the grains 0.8 % off).
The grain boundaries of seeds are polylines of short edges (those of the cells of the spheres
of two seeds), and an edge subdivided at the size of the elements next to an edge of 10⁻⁴
gives slivers (angles of 0.04°). The edges are subdivided at a size field

$$h(x) = \min\Big(h_{\max},\ \min_k\,\big(h_k + g\,|x - p_k|\big)\Big), \qquad g = 0.25,$$

over points $p_k$ along the edges every $h_{\max}/4$, whose sizes $h_k$ are their distances to
the nearest edge that does not touch theirs (thin grains, close corners; across the sides of
a periodic box with the vertices of the sides identified with their translates), at most the
lengths of the edges of the vertices among them: the elements grow by at most a quarter from
one to the next away from the small features. Each edge is marched from one end at the sizes
of the field and its steps scaled to end on the other; the edges of the upper sides of a
periodic box are the translates of those of the lower sides, and the opposite sides match
node for node. The 46 grains of seeds of the plane in a periodic square of edge 6
(`size: 0.2`) are meshed by 15 138 triangles in 0.4 s, their areas within 6·10⁻¹⁴ of those of
the exact grains and the smallest angle 7.7°; in a box that is not periodic, 59 grains in
17 391 triangles (6.5°); the 400 cells of a periodic Voronoi mosaic (edge 10, `size: 0.1`) in
38 658 triangles in 0.6 s (5.3°).

**The small features.** The exact polygons of the plane have small features: the short edges
where the cells of the spheres of two seeds meet along a grain boundary, and the thin caps of
the cells that the box cuts near its sides — wedges whose elements are flat whatever their
grading (a cap 10⁻⁶ thick gives angles of 0°). As the cells in space (§10), the features
smaller than `min_feature` (by default a quarter of the size; 0 keeps the exact polygons)
are removed before meshing: the edges between grains or on the sides shorter than it
collapse, their ends merged on the torus of a periodic box (the copies of a vertex on
opposite sides alike, on the side or the corner of a vertex of one); the vertices nearer
than it to a side move onto it, or onto the vertex of the side nearer than it (no short edge
along the sides); the loops lose the vertices where they then turn back along
a side, the pieces left without area vanish, and the vertices of the sides of a periodic box
get their translates on the opposite sides, inserted in the edges there — the sides match,
and the areas sum to the box. The grains of the template `seeded_plane_stiffness` (90 grains
of seeds elongated along $x$ in the unit square, `size: 0.025`, four realizations): 52 000 to
59 000 triangles with the exact polygons, the smallest angles 0 to 9°; 8 200 to 8 500
regularized, the smallest angles 7.7 to 11.1°, the areas of the grains within 0.4 to 0.6 %
of the exact ones on average (2 to 4 % at most). A piece that the regularization leaves not
star-shaped about its centroid is cut into triangles by ear clipping; where the polygons
would fold, the features are removed at half the size, three times at most, before the exact
polygons.

**Sections.** Any other structure is meshed in its plane $z$ from the implicit functions of its
phases (`section_mesh`), as in space (§11): sampled at the nodes of a triangulation of the
rectangle (a grid of squares cut by diagonals that alternate with their parity, symmetric
about the lines of the grid), the values near zero moved away from it, the triangles cut
along the zero line of the function (by the level set of `mmg2d` for two phases), then
remeshed within the Hausdorff distance of the interfaces, the sides of a periodic structure
kept as the cut left them — matching, the functions taking the same values on opposite sides.
Several phases are cut one after another, each out of what the previous ones left and against
the phases not cut yet, $\psi_k = \varphi_k - \min_{l > k} \varphi_l$: against all the others,
the zero line of a phase would run again along its boundaries with the phases cut before,
which it cannot follow exactly, and leave there slivers of the last phase. The triangles are
cut in two or three by the line that is straight in each, a point within a fiftieth of an
edge from a vertex taken at that vertex, not by `mmg2d`, which refuses a line that branches,
as those of more than two phases do where they meet. Of 35 structures of three phases or
more, in two planes and two sizes (140 sections), `mmg2d` refused 60, of 18 structures; all
are meshed, and in the others the area wrongly in the last phase goes from 0.76 % to 0.30 %
on average.

**Curved edges.** The six-node triangles of a section have their nodes of the interfaces on
the curves of the section (`curved_triangles`, by default; `curved: false` keeps the straight
edges of the mesher), as the ten-node tetrahedra in space (§76). The nodes of an edge between
the phases $a$ and $b$ go to the zero of $\varphi_a - \varphi_b$ (of $\varphi_a$ for the wall
of a pore left out of the mesh) along its gradient in the plane, by Newton's method; those of
the sides of the box along the sides, those of opposite sides of a periodic mesh alike; the
nodes where three phases meet stay. The corners move first, by at most 0.3 of their shortest
edge and as far as their straight triangles keep half of their areas and of their qualities,
in three steps; then the middle nodes, by at most 0.3 of their edges and as far as the area
element of each curved triangle keeps 0.3 of that of its straight triangle at its six nodes
and its three integration points. An element is its straight triangle moved by
$\sum_k N_k d_k$, $d_k$ the departures of its middle nodes from the middles of its edges:
its gradients are those of the straight triangle times $F^{-1}$,
$F = I + \sum_k d_k \otimes \nabla N_k$, and its weights times $\det F$ — a polynomial of
the second degree, so that the three integration points give its area exactly. The
structures that give their functions at any point (the unions of spheres and segments, their
coatings, the long fibres) have their nodes put on their curves exactly, the others on the
cubic splines of their functions sampled on a grid of the plane at an eighth of the size of
the elements. The layer in space of curved triangles (`TriMesh.layer`) has the middle nodes
of its edges over the curved edges where those of the triangles are, at their heights: its
faces are the curved edges extruded, the volumes of its phases their areas times its
thickness exactly, its fields independent of $z$ those of the triangles, and its tensors those
of the plane but for the integration points, which differ on curved elements (5·10⁻⁷ for a
coated cylinder meshed at the size 0.15). Checked, on the meshes of their level sets
(`section_mesh`; by their circles below): the fibres of a square array filling 0.4 of
the plane have their area within 9.5·10⁻⁷ at the size 0.1 and 7.3·10⁻⁸ at 0.05 (4·10⁻³ and
2·10⁻³ off with straight edges), the fourth power of the size, and within 3·10⁻⁶ on the
splines of their sampled functions; their conductivity against the series of Perrins,
McKenzie & McPhedran (1979), ten times as conducting as the matrix, within 3.1·10⁻⁵ at the
size 0.1 and 1.2·10⁻⁵ at 0.05 (1.4·10⁻³ off with straight edges), insulating, their walls
curved, within 4.0·10⁻⁵ and 4·10⁻⁶; at the fraction 0.6, where the series is 5·10⁻⁴ off, the
reciprocal theorem of Keller (1964), $\sigma(1, t)\,\sigma(1, 1/t) = 1$ for the ratio $t = 10$,
holds within 6.9·10⁻⁵, 6.2·10⁻⁶ and 6.8·10⁻⁷ at the sizes 0.1, 0.05 and 0.025. A coated
cylinder is neutral (Hashin & Rosen 1964) in a matrix of the conductivity
$\sigma_s\,((1+c)\,\sigma_c + (1-c)\,\sigma_s)/((1-c)\,\sigma_c + (1+c)\,\sigma_s)$ and of the
plane bulk modulus $k_s + c/(1/(k_c - k_s) + (1-c)/(k_s + \mu_s))$ ($c$ the share of the core
in the coated cylinder, $k = \lambda + \mu$): the field about it stays uniform, and the cell
has them under any condition — within 1.5·10⁻⁵ and 6·10⁻⁶ at the size 0.1 and 5·10⁻⁷ and
2·10⁻⁷ at 0.025, under the kinematic, periodic and static conditions alike (10⁻³ and 3·10⁻⁴
off with straight edges).

**Exact discs.** The sections of the straight fibres along $z$ of a union of segments (the
long fibres without misalignment) and those of spheres are discs (`disc_sections`: the cuts
by the plane, of radii $\sqrt{r^2 - d^2}$ at the distance $d$ of the plane from a centre, or
from the axis of a segment beyond its end; the periodic images along $z$ taken, the
concentric discs of the segments of one fibre merged). Those that do not meet are meshed by
their circles (`disc_mesh`, by default for them in `plane_mesh`): each circle discretized
exactly — its nodes on it —, by 24 segments at least and at sizes graded from the gaps,
$h(x) = \min(h_{\max}, \min_k (h_k + g\,|x - p_k|))$ over points $p_k$ of the circles and of the
sides whose sizes $h_k$ are a third of their gaps to the nearest other circle (and to the
sides that a circle does not cross), $h_{\max}/64$ at least: three elements across the
narrowest gap. The points where the circles cross the sides of the box are those of their
images on the opposite sides, the nodes of the upper sides the translates of those of the
lower sides; `mmg2d` meshes the regions within these edges, which it keeps (`-nosurf`), and
each triangle takes the phase of its centroid. The six-node elements have only their middle
nodes to move onto the circles. Coated fibres and spheres, and hollow ones (the model
`coating`, outside or inside), are rings: their concentric circles (`disc_layers`; the cuts
of the members grown by the thickness of the coating, or shrunk by that of the shells), the
band of each centroid giving its phase, and the coatings graded too — three elements across
them. Plain discs that cross each other — the sections of a Boolean model of fibres along
$z$ or of spheres: a Boolean model of discs — are meshed by the boundary of their union. The
circles of two discs at the distance $d$ cross at $c_i + a\,u \pm \sqrt{r_i^2 - a^2}\,u^\perp$,
$u$ the unit vector from $c_i$ to $c_j$ and $a = (r_i^2 - r_j^2 + d^2)/2d$: the corners of the
union where they lie outside the other discs, nodes of both circles. The arcs between the
crossings of a circle with the others and with the sides are kept where their middles lie
outside the other discs, a disc inside another is left out, and the gaps are graded between
the circles that do not cross; the sizes at the corners of the union, where the fields are
singular, are an eighth of what they would be (`CORNER_REFINEMENT`). Discs that touch,
outside or inside, coatings that meet and oblique fibres are left to the level sets. Two fibres of radius 0.2 whose axes are 0.3 apart
have the area of their union, two discs less their lens $2r^2\arccos(d/2r) -
\tfrac{d}{2}\sqrt{4r^2 - d^2}$, within 4.3·10⁻⁶, 3.7·10⁻⁷ and 2.5·10⁻⁸ at the sizes 0.05,
0.025 and 0.0125: the fourth power of the size, the corners of the union nodes (6.2·10⁻³,
1.9·10⁻³ and 5.1·10⁻⁴ off with the chords). Boolean cylinders of radius 0.06 along $z$
filling 0.4 of a periodic cube, cut by its middle plane in 50 discs that cross each other or
their images 107 times, are meshed in 0.6 s at the size 0.04 by 15 860 triangles, the area of
their union within 4·10⁻⁶ of its count on a grid of 4000² points, the precision of the count
(2.1·10⁻³ off with the chords). The reciprocal theorem of Keller, in the form Mendelson
(1975) gave it for the tensors of any microstructure of two phases in the plane,
$K(t)\,R\,K(1/t)\,R^{\mathsf T} = I$ with $R$ the quarter turn, holds there within
4.4·10⁻⁴, 2.2·10⁻⁴ and 9·10⁻⁵ at the sizes 0.04, 0.02 and 0.01; without the grading toward
the corners, 6 940 triangles at 0.04 and 9 254 at 0.02 leave it within 2·10⁻³ and 1.3·10⁻³
only.
The neutral coated cylinder of §119, meshed by its rings, keeps the conductivity and
the plane bulk modulus of its matrix within 2.9·10⁻⁶ and 1.5·10⁻⁶ at the size 0.1, five times
closer than its level sets (1.5·10⁻⁵ and 6·10⁻⁶); shells of fibres have their areas to
10⁻⁶, and coated spheres the coatings of their cuts. The fibres of the square array filling 0.4 of the plane have their area within
6·10⁻⁶ at the size 0.1, 7.9·10⁻⁷ at 0.05 and 5·10⁻⁸ at 0.025, the fourth power of the size
(8·10⁻³, 3·10⁻³ and 8·10⁻⁴ off with the straight edges between the nodes of the circles,
the chords: its square); the cuts of hardcore spheres theirs within 2·10⁻⁶ at the size 0.04;
the conductivity of the array against Perrins et al. within 1.4·10⁻⁵ (conducting) and
9·10⁻⁶ (insulating, the pores left out) at the size 0.05, 2·10⁻³ and 3·10⁻³ off with the
chords, and Keller's product within 6.7·10⁻⁵ and 9.3·10⁻⁶ at 0.1 and 0.05 — as the level sets
do at about half the size, whose remeshing refines the circles beyond the size of the
elements to keep its Hausdorff distance. A random bed of 21 fibres of radius 3.5 filling half
of a periodic square of edge 40, gaps of 0.3 at least, is meshed in 0.35 s by 12 140
triangles at the size 1, its smallest angle 17°, its pores in one part; its level sets need
a grid of 0.1 for that, and 3.6 s (§120). A circle that barely crosses a side of the box, or
passes by one of its corners, leaves a thin cap there, whose sharp tips the elements take:
over twenty realizations of the template `fibre_bed_plane` the smallest angles go from 1°
(a cap 0.002 thick) to 19°, 10° in the median, the elements valid all the same.

**Exact contours.** The sections of oblique and wavy fibres — the chains of spherocylinders
of `long_fibers` with `misalignment`, oblique segments with round caps, and spheres among
them — are not discs: their contours are traced (`mesh.contours`). A point of the plane lies
within a radius of an axis only if the axis comes within a radius of the plane: the axes,
clipped to the slab $|z' - z| \le r$, keep the section (`section_capsules`; their periodic
images along $z$ taken). The capsules whose axes come closer than the sum of their radii are
grouped into bodies (`section_bodies`: the pairs of a k-d tree, the distances of segments by
their closest points, Ericson 2005, §5.1.9), the images across a periodic box apart: the
sections of different bodies, those of disjoint sets, do not meet. Each body's contours are
traced on its own signed distance $d_b(x) = \min_k (\operatorname{dist}(x, a_k) - r_k)$ over
its axes $a_k$, exact outside it: by the marching squares on a grid of its own, of an eighth
of its least radius (`TRACE_CELLS`), the saddles resolved by the mean of their corners, each
vertex then moved along its edge of the grid onto the surface by Newton's method, kept within
the edge by bisection, to round-off: the contours keep the topology of the marching squares,
which do not cross, where steps along the gradient of $d_b$, the least of the distances to
several capsules, can jump from a surface to another. The level sets of the whole section (above) close the
gaps narrower than their background; these stay open, however narrow. `contour_mesh` meshes
them as the discs: the contours cut where they cross the lines of the sides (the crossings
moved onto the surface along the side by Newton's method; where it crosses the line at a
grazing angle, whose steps overshoot, bracketed by the first change of sign from the
chord's crossing outward, then refined within the bracket; near a corner of the box, the
crossings of the two lines in turn along their edge as their points on the surface, which
may come in the other order than along the chord), the pieces inside the box kept,
their nodes on the surfaces at sizes graded from the gaps — the distances $d_b$ of the other
bodies at the vertices of a contour, exact — and from their curvatures, $2\pi\rho/24$ for the
radius $\rho$ of the circle through three vertices; the sides match, `mmg2d` meshes the
regions within the contours, each triangle the phase of its centroid, and the six-node
elements have their middle nodes on the surfaces. The section of a straight fibre of radius
0.2 turned by 0, 30 and 50° is an ellipse of area $\pi r^2/\cos\theta$: across a side of
the periodic box, within 8.4·10⁻⁶, 6.5·10⁻⁶ and 2.1·10⁻⁶ at the size 0.05, 5.2·10⁻⁷,
3.8·10⁻⁷ and 2.3·10⁻⁷ at 0.025 (2.6·10⁻³ to 1.3·10⁻³ off with the chords).

Where the capsules of a body cross, its contours have corners. Where a contour passes from
the surface of a capsule to that of another, the point of both surfaces near its two
vertices, by Newton's method on their two distances, is inserted on the edge near them that
it lengthens the least: a node of the pieces on either side; the sizes are graded toward
the sharp ones (more than 10° between the normals, `CORNER_ANGLE`) as toward the corners of
the unions of discs, and the middle node of each edge of a piece is moved onto the capsule
on whose surface its two ends lie, where the least of the distances would take the other
surface near a corner. Where a contour passes from a capsule to another that it does not
cross, its chord outside the body, it bridges a gap between them narrower than a cell: the
body is traced again on grids four, sixteen and sixty-four times as fine
(`TRACE_REFINEMENTS`, their distances in a band about the surface, four million nodes at
most). The sizes take the gaps within a contour (to its vertices farther
along it than three times their distance: the two sides of a narrow wedge) and between the
contours of a body; where a gap $g$ is narrower than the bulge of chords of the least size,
they fall to $\sqrt{2\rho\,g}$, chords that bulge by a quarter of it; the contours within
three times the least size, holes and the tips of caps, are left out; and the edges are
checked before `mmg2d`: two that cross leave the section to the level sets. Two discs of
radius 0.2 whose centres are 0.3 apart are meshed by their contours as by the union of
discs, within 3.3·10⁻⁶, 3.7·10⁻⁷ and 2.5·10⁻⁸ of their area at the sizes 0.05, 0.025 and
0.0125, their corners to round-off; two discs of radius 0.1 that a third joins, their
circles 0.002 apart, the gap followed on the grid four times as fine, within 6.4·10⁻⁶ and
4.9·10⁻⁷ at 0.05 and 0.0125, as by the union of discs. The sections of Boolean networks of
spherocylinders turned at random (radius 0.03, length 0.4): filling a tenth of a periodic
cube, the twelve meshes of six realizations at the sizes 0.05 and 0.025 within 2.1·10⁻⁶ of
counts on grids of 4000² points; filling a fourth, the twelve within 4.7·10⁻⁶ at both sizes
alike (the errors of the counts), where the level sets are 3.9·10⁻³, 1.3·10⁻³ and
4.3·10⁻⁴ off at the sizes 0.05, 0.025 and 0.0125 for the first. The size field of the
contours is the least over all their points: those of a contour traced finely, on the finer
grids of a body's gaps, would hide among the nearest a smaller size a little farther — the
round tip of a capsule cut by a single chord, 3.4·10⁻⁵ of the box. `mmg2d` (5.7.0) does not
triangulate some inputs the same way from a run to another — the same file of contours,
run six times, gave two meshes, their interior nodes moved —, so that a mesh of the plane
is reproducible to the bit only where it does. Three
features of these sections are narrower than the cells of the grids. A wedge of matrix
between two capsules that cross at a small angle, narrower than a cell about a node of the
grid in it: the marching squares close a loop of their own about the node, inside the
contour that passes around the wedge to its corner; a loop within 16 cells that holds no
other, whose inside is already of the phase of the body there (its distance at the point
of the loop farthest from its edges) between the other loops of the body, is left out.
Three surfaces that meet nearly at a point: the contour passes from the first to the
second along the third for less than a cell (10⁻⁵ in a realization), the point of the
first two covered by the third, whose corners with each of them it then takes. And the
gaps between two capsules of a body narrower than a cell, which the grids four and sixteen
times as fine follow: a grid's distances are computed only in the cells of the last that
the surface may cross and in their neighbours — the distance changes by no more than the
distance between two points, so that a cell with a corner farther from the surface than
its diagonal is of one sign —, the marching squares on the edges between nodes known, and
their contours those of the whole grids, the nodes of a band about the surface: a tenth of
the time on the largest bodies, which span the box (0.86 × 0.57 at the sixteenth of a cell
of 3.75·10⁻³: 9 million nodes for the whole grid).

Every corner of a body, two of its capsules crossing where no other covers them, is also
found on its own: along a polygon of the section of each capsule (its boundary on 64 rays
from the point of its axis nearest to the plane, the section convex), where the distance
to another changes its sign, by Newton's method on the two distances. A corner that the
contours do not take is a feature smaller than a cell, which the finer grids follow; a
corner far from the contour, at the tip of a narrow wedge of matrix that the grid cut, is
inserted where the contour passes from one capsule to the other, sixteen cells away at
most; and a contour may pass from a capsule to another without a corner only where the two
share an end (a joint of a chain) or where its two vertices lie on both surfaces: elsewhere
it is a corner that the grid did not resolve, and the body is traced again.

A ply of fibres of radius 0.05 misaligned by 3° filling half of a periodic cube, 74
sections in its middle plane with gaps down to 4·10⁻⁴: the level sets close its gaps — 7
parts of fibres at the size 0.05 and 15 at 0.025, 2.7·10⁻² and 8·10⁻³ too much fibre —, its
contours keep the 74 apart, their area within 5·10⁻⁶ of a count on a grid of 4000² points,
by 50 006 triangles in 2.4 s (the level sets: 5 982, the narrow gaps not graded), and the
reciprocal theorem of Keller and Mendelson holds within 3.6·10⁻⁴ and 2.7·10⁻⁴ at the sizes
0.05 and 0.025. Its pores stay in one part, which the bridges of the
level sets split into 25: across the fibres, along $x$, its permeability (§120) is 2.0·10⁻⁶
on the contours and 2·10⁻⁹ on the level sets.

**The axial stiffness of misaligned plies.** The section of a ply is solved as that of
straight fibres along $z$: its transverse moduli are those of the ply where the fibres wave
little, its axial ones are not. Its stiffness $C$ turned so that its axis follows each
segment of the fibres, $C_{ijkl}(d) = R_{ip} R_{jq} R_{kr} R_{ls} C_{pqrs}$ for the least
rotation $R$ that takes $e_3$ to the direction $d$ of the segment (about $e_3 \times d$, the
transverse axes kept as near $x$ and $y$ as they can be: `turned_stiffness`), and averaged
with the volumes of the segments (`fibre_directions`), gives the Voigt and Reuss bounds of
the stiffness of the ply, the composite aligned with each segment about it
(`misaligned_stiffness`; Hill 1952): the average of the turned stiffnesses and the inverse
of the average of their compliances. Layers normal to $z$, each of one orientation, the
strains in their plane and the stresses on it continuous (Backus 1962), give the stiffness
of fibres that all wave together, between the two. One direction turned by $\theta$ gives
the modulus of the laminates, $1/E = \cos^4\theta/E_L + \sin^4\theta/E_T + (1/G_{LT} -
2\nu_{LT}/E_L)\sin^2\theta\cos^2\theta$, to round-off. Plies of carbon fibres of radius
3.5 filling 0.45 of a box of 25 × 25 × 100 in epoxy, 1.2 apart at least, against the FFT
solution of their voxels of 0.35 (the gaps three voxels at least: the voxels of the
denser plies, 0.2 apart, bridge their gaps and double their transverse moduli): misaligned
by 3° (RMS), an axial modulus of 96.8 GPa between 94.0 (Reuss) and 100.7 (Voigt), where
the section gives 101.3; by 6°, 86.5 between 78.0 and 99.2 (101.8); aligned, 101.3 and
101.2. Fibres that all wave together, by 4°: 93.8, nearer to the layers and Reuss (89.9)
than to Voigt (100.3). The waviness of the ply of the tutorial, 3°, costs up to 5 % of its
axial modulus (122.6 to 128.5 GPa, its section 129.3). The runs record the three averages
of the stiffness of each section and condition beside it (`homogenization.misaligned`:
`stiffness_voigt.<bc>.<entry>`, `stiffness_reuss`, `stiffness_layers`); the segments of
coated fibres are those of the union the coating covers, those of hollow ones the fibres
about their lumens. So are the conductivities and the tensors of the other transport
phenomena, turned as $K(d) = R K R^T$ (`turned_conductivity`) and averaged the same way
(`misaligned_conductivity`; `conductivity_tensor_voigt.<bc>.<entry>`...): the layers, the
gradient in their plane and the flux across them continuous. Directions in the plane $xz$
give the axial conductivities $k_L \cos^2\theta + k_T \sin^2\theta$, whose mean is that of
Voigt and harmonic mean that of the layers, to round-off. The ply of the template
`misaligned_ply_plane` (3°): an axial conductivity of 5.632 W/m/K for its section, 5.619
(Voigt, the layers) and 5.560 (Reuss) for the ply.

**The thermal expansion of misaligned plies.** The expansion of the composite aligned with
each segment, turned as $a(d) = R a R^T$, and its stiffness $C(d)$ give that of the ply
under a uniform strain, $\langle C \rangle^{-1} \langle C a \rangle$ (the mean stress free),
under a uniform stress, $\langle a \rangle$ (each part free to expand), and that of layers
normal to $z$, each of one orientation (`misaligned_expansion`): the strains in their plane
$e = \langle M \rangle^{-1} \langle M a_t \rangle$, where $M = C_{tt} - C_{tn} C_{nn}^{-1}
C_{nt}$ is the stiffness of a layer in its plane under no normal stress ($t$ the strains 11,
22, 12, $n$ the stresses 33, 23, 31, in Voigt's engineering notation), and the strains
normal to them $\langle a_n + C_{nn}^{-1} C_{nt} (a_t - e) \rangle$. They are estimates, not
bounds. Fibres that void separates bear a stress along themselves only: the inverses are those
of what they bear, a strain that nothing resists is that of the free expansion, and the
expansion of the fibres along their axis is then enough for a uniform strain, not for the two
others. The FFT solution of a laminate of the composite cylinders along four directions, a
voxel each, has the stiffness and the expansion of the layers to round-off. The ply
misaligned by 5° above (carbon at −0.5·10⁻⁶ /K in epoxy at 60·10⁻⁶): along the fibres,
1.05·10⁻⁶ for its section and 1.354·10⁻⁶ by the FFT solution of its voxels of 0.4, within
1 % of the layers (1.366·10⁻⁶) and of a uniform stress (1.369·10⁻⁶), where a uniform strain
gives 0.79·10⁻⁶. Five degrees of waviness raise the axial expansion of the ply by 29 %,
which its section misses: the fibres that lean let the matrix expand along the ply; the
three degrees of the template `misaligned_ply_plane` raise it by 13 % (0.449·10⁻⁶ for its
section, 0.506·10⁻⁶ for the ply). The runs record the three with the stiffness
(`thermal_expansion_layers.<bc>.A33`...).

Coated and hollow fibres (the model `coating`) are meshed by the contours of their layers
(`section_layers`): the union and that grown by the thickness of the coating, or the union
shrunk by that of the shells and the union, the phases between them, the gaps across a
coating the distances of the bodies of the other layer. Coatings that meet, which the rings
leave, are bodies of their own. The core and the coating of an oblique fibre (radius 0.15,
coating 0.05, turned by 30°) are within 3.4·10⁻⁷ and 1.8·10⁻⁷ of their ellipses at the size
0.05; hollow fibres misaligned by 3° (shells 0.015 thick about bores of a third phase),
within 5·10⁻⁶ of counts on grids of 4000² points, where the level sets fail (`mmg2d` takes
their curves for non-manifold); two coated discs whose coatings cross, within 7·10⁻⁷ and
3.7·10⁻⁷. Coatings that percolate across the box, one body with its images: where two of
them barely meet, the grid of 0.016 cut the tips of the wedges of matrix between them
(2.5·10⁻⁵ of the box), which the corners found on their own restore: their cores and
coatings within 1.4·10⁻⁶ and 4.5·10⁻⁶ of counts on grids of 4000² points at the sizes 0.05,
0.025 and 0.0125 alike. Hollow fibres whose lumens are a union of their own (the union of
the fibres less that of their lumens: `hardcore_fibers` and `curved_fibers` with a
`lumen`) are meshed the same way, the lumens a layer within the fibres, of the phase of
the matrix: the walls of dense hardcore fibres (radius 0.04, a fourth of the box, lumens
of six tenths of the radii) within 6.1·10⁻⁶ of counts on grids of 8000² points, twelve
realizations of twelve at the size 0.05.

A combination of unions (`combination` with the operation `union`) is one union, its
capsules those of all: spheres and Boolean cylinders together within 9·10⁻⁷ of a count on
a grid of 4000² points, and, two of its cylinders 4·10⁻⁵ apart, traced on the grid
sixty-four times as fine, within 5.6·10⁻⁶. The difference of a union and of several (the operation
`difference`) is meshed as the union of those removed within the first, the phases 0, 1, 0
from the innermost: where they lie within it, as lumens, and where they cut its contour,
the contours of the two layers crossing. A crossing lies between two vertices of a contour
on either side of the surface of the other body — the chords of the two may miss it,
within their bulges, as they did by a narrow neck of a network —: Newton's method on the
two distances from the crossing of the chord gives the point on both surfaces, a corner of
both contours, shared, on the edge of the other nearest to it; two crossings between two
vertices, a lens thinner than the bulge of the chords, have the point of the arc farthest
across the other surface among the vertices first (`_dips`, as for the lines of the
sides). Of the pieces between the crossings, those between two parts of one phase are left
out (those of the removed outside the first, those of the first inside them), and the gaps
between two bodies that cross grade no sizes, nil at their crossings, where no thin part
is left: they took the elements to a thousandth of the least size there, which `mmg2d`
could not mesh. A disc of radius 0.2 bitten by one of 0.1 whose centre is 0.15 away has
the area of the first less their lens within 4.8·10⁻⁶, 3.7·10⁻⁷ and 4.1·10⁻⁸ at the sizes
0.05, 0.025 and 0.0125, its elements' angles above 23°; bitten by a sliver 10⁻⁵ deep (its
crossings 2.3·10⁻³ apart, between two vertices of each trace, at 1°), within 3·10⁻⁸ at the
size 0.0125, a fourth of the lens, its angles above 19°; Boolean cylinders bitten by
spheres, within 1.1·10⁻⁶ of counts on grids of 8000² points.

The angle of a corner is that of the normals of the two contours in the plane, those of
the surfaces of the capsules projected onto it and normalized: unnormalized, the normals
that tilt out of the plane made it larger (a corner where two contours are tangent came
out at 53°). Two contours that meet within half a degree (`TANGENT`) are tangent, not a
corner: where a chain of capsules bends, the round end of a capsule and the side of the
next meet tangentially, at a point that Newton's method places poorly (the trace and the
pairs of capsules 4·10⁻⁸ apart, where they should agree to 4·10⁻⁹), and the check of the
corners of the contours against those of the pairs of capsules took it for a corner that
the trace missed, leaving the chain to the level sets.
Curved fibres, worm-like chains of short segments (radius 0.03, ten segments of 0.04 that
bend by some 16° at each joint, a tenth of the box), solid or hollow, apart or overlapping,
are meshed by their contours within 2.6·10⁻⁶ of counts on grids of 8000² points at the
sizes 0.05 and 0.025, the noise of the counts (the same mesh differs from counts on grids
of 4000², 8000² and 16000² points by 3·10⁻⁷, 2.5·10⁻⁶ and 1.4·10⁻⁶).

**Contours that graze a side.** A contour that crosses the line of a side at a grazing
angle dips across it by little: by less than the bulge of the chords of its trace (up to a
256th of its radius, the cells an eighth of it), its two crossings then between two
vertices on the same side of the line. Between two such vertices, nearer to the line than
their chord is long, the point of the surface farthest across the line (golden sections
over the chord, each point projected onto the capsule or the face of both ends) is taken
among the vertices where it lies across: the chords then cross the line twice, the piece of
the contour in the box ends on it, and the lens of its image across the side is meshed.
Each crossing is the root between the points of the line beside the ends of its edge, where
the distance has their signs: the root nearest to the crossing of a chord with one vertex
in the dip may be that of the other side of it. Along a side that it crosses, a contour
that runs within 15° of it (`GRAZING`) is graded by its gap to the side, as by the gaps to
the sides it does not cross: the wedges between the contour and the side and the lens of
its image are thin, and their triangles, spanning them flat, folded with their curved
edges, which were then straightened. An oblique fibre (10°, radius 0.2) whose ellipse dips
10⁻⁵ across a side — the nodes of its piece fell out of the box, and the section to the
level sets — is within 5.5·10⁻⁶ of its area at the size 0.05, relatively (8.3·10⁻⁶ away
from the sides); dense hardcore fibres (radius 0.04, a fourth of the box), twelve
realizations meshed by their contours where one fell to the level sets, within 3.2·10⁻⁶ of
counts on grids of 8000² points (1.4·10⁻⁵ before, one crossing at 10° whose lens was a
single flat triangle). Capsules that touch in space (the fibres of random walks, rolled
against each other) have sections apart unless the point of contact is in the plane: they
are bodies of their own, the narrow gap between their sections graded as any, and only
those whose point of contact is within a thousandth of their radius of the plane (or that
touch along a line, parallel) leave the section to the level sets — two oblique capsules
that touch 0.02 below the plane, within its slab, their sections 0.0029 apart, within
9·10⁻⁶ of the area of their two ellipses, relatively (1.4·10⁻⁵ for one alone, its contour
in 24 arcs a circle at both sizes 0.05 and 0.025); random walks of fibres in contact, solid
and hollow, within 3.2·10⁻⁶ of counts on grids of 8000² points, the bias of the counts (one
within 5.1·10⁻⁶, 2.9·10⁻⁶ and 1.4·10⁻⁶ of counts on grids of 4000², 8000² and 16000²
points). A vertex of a contour on the line of a side (a corner on the side, where the
distance along the line is not smooth) is the crossing itself, and a corner where a contour
crosses a side is that crossing, a node of the side: the lattices of struts, whose nodes
lie on the faces of their cells, are meshed by their contours, every cell of
`strut_lattice` solid and hollow, cut at two heights, its areas within 10⁻⁶ at the sizes
0.05 and 0.0125 (within 10⁻⁸ through the middle of the cells, their struts there mostly cut
along their axes) — the section of the octet cell through its middle, its diagonal strips,
$4\sqrt{2}\,r - 8 r^2$ to round-off. `mmg2d` inserts the nodes in their order and may fail
among many collinear ones, the straight sides of struts cut along their axes: it is run
once more with the nodes in another order. Features too small for the finest grid and
contours tangent to a side, two of their crossings within a hundredth of the least size,
are left to the level sets.

**Flat caps.** A cylinder whose flat cap reaches the slab of the plane keeps that end (the
ends clipped to the slab are round, which keeps the section): its distance is that of the
finite cylinder between the planes of its flat ends, exact — the radial excess $u = \rho -
r$ and the axial one $s$ beyond the nearer plane, $\max(u, s)$ inside and along a face,
$\sqrt{u^2 + s^2}$ beyond the rim —, and of the balls of its round ends, the least. Its
section is that of the lateral surface cut by the lines of its caps, with the corners of
its rims where the contour passes from a face to another: Newton's method on the lateral
distance and on that of the plane of the cap, the faces of the vertices of the trace those
of the pieces of the distance. The nodes of a piece of contour, and the middle nodes of the
six-node elements, go onto the face of both ends of their edge — the lateral surface (as
if the ends were round) or the plane of the cap, where they stay straight —, not onto the
cylinder, whose larger face would take the nodes of a thin wedge across to the cap. Where
the corner of two capsules lies on a cap, the rim between it and the vertex of the trace
on the lateral surface is taken too, the corners of one change inserted in turn on the
edge that their path lengthens the least; a contour that its corners knot is traced on a
finer grid. One oblique cylinder (40°, radius 0.15) whose flat end cuts the plane, its
section an ellipse cut by a line: within 5.6·10⁻⁶, 7.4·10⁻⁷ and 4.9·10⁻⁸ of the area of the
segment of the ellipse at the sizes 0.05, 0.025 and 0.0125, the corners of its rim nodes
of the mesh. Boolean networks of cylinders with flat caps (radius 0.03, length 0.4), which
all fell to the level sets: filling a tenth and a fourth, the twelve meshes of six
realizations at the sizes 0.05 and 0.025 of each by their contours, within 1.6·10⁻⁶ and 7·10⁻⁶ of counts
on grids of 8000² points (those of 4000² points are off by up to 6·10⁻⁶ along the straight
edges of the caps). The coating of flat caps is the union grown by its thickness $t$, the
points within $t$ of it: its distance that of the union less $t$, its caps moved out by
$t$ and its rims round, a surface without corners whose nodes and middle nodes go onto that
distance (not onto round caps of the radius grown, which bulge into the matrix); the cores
of shells are the union shrunk, the caps moved in and the rims sharp, their faces moved
with them. Boolean cylinders (radius 0.04, filling a tenth) coated and hollowed by 0.012:
the fractions inside each union within 4.6·10⁻⁶ of counts on grids of 4000² points, at the
sizes 0.05 and 0.025.

**Exact sections of tessellations.** The power distance of a point $(x, y, z)$ of the plane
$z$ to a germ $(x_k, y_k, z_k)$ of weight $w_k$ is $|(x, y) - (x_k, y_k)|^2 - (w_k - (z -
z_k)^2)$: the section of a Laguerre (or Voronoi) tessellation in space by the plane is the
power diagram of the plane of the germs projected on it with the weights
$w_k - (z - z_k)^2$ (`section_weights`), the nearest image of each germ along $z$ in a
periodic box — the farther ones, at the same point of the plane with smaller weights, have
empty cells, as have the germs whose cells the plane misses. `plane_mesh` meshes the sections
of the tessellations (and of the grains of seeds in space) by these exact polygons, those of
other structures by their level sets: the section at $z = 0.37$ of a Laguerre tessellation of
60 cells in a periodic unit cube has the areas of its 19 cells to round-off, which 200 000
points of the plane sampled in the cells find within their standard errors.

**Honeycombs.** The walls of prismatic cells (the model `honeycomb`: hexagonal, square and
Voronoi cells, their prisms along $z$) are the points of each cell nearer to its sides than
half its wall $t_i$; in a convex cell the distance to its boundary is the least of those to
the lines of its sides, so that its lumen is the intersection of its half planes moved in
by $t_i/2$, an exact convex polygon (`mesh.cells.cell_lumens`), and the walls the rest of
the box. `plane_mesh` meshes them by these polygons (`cells_mesh`): the edges of the lumens
graded across the thinnest wall (three elements) and from their gaps to the sides of the
box that they do not touch, the side nodes of a periodic box matching, `mmg2d` within them,
run once more in another order of the nodes where it fails. The prisms do not vary along
$z$: the mesh of their plane is the structure itself, and its stiffness and conductivity in
space are those of generalized plane strain. Square and hexagonal honeycombs (cells of 1,
walls of 0.1) in periodic boxes of whole cells have their walls $1 - (1 - t/d)^2 = 0.19$ to
round-off; Voronoi ones, in periodic boxes or with free sides, within 4.6·10⁻⁶ of counts of
their own distance on grids of 4000² points (10⁻⁵ on those of 2000²). A hexagonal honeycomb
of a solid, its lumens empty, has along its prisms the uniform strain for its field, its
axial modulus and conductivity those of the solid times the fraction of its walls, to
round-off (13.3 = 0.19·70 GPa); across them it is isotropic as its hexagonal symmetry has
it (its moduli $E_1$ and $E_2$ within 2·10⁻⁴), $E_1/E_s = 0.0129$ for walls of a sixth of
their length, within 2.1 % of the beams of Gibson and Ashby in bending,
$4/\sqrt{3}\,(t/l)^3$, of the modulus of plates in plane strain, $E_s/(1 - \nu^2)$: the
walls of long prisms bend as plates. Under the shears along its prisms the displacement
along them $w$ is the only unknown (the phases isotropic), and it solves the equation of
the temperature, $\nabla \cdot (G_s \nabla w) = 0$ in the walls, free on the lumens:
its shear moduli $G_{31}$ and $G_{23}$ are the conductivity of walls of conductivity
$G_s$, to round-off. Its walls shear in their planes, without bending, as Kelvin's two
bounds have it, which coincide for regular hexagons at $(t/l)\,G_s/\sqrt{3}$ (Gibson &
Ashby 1997): the elements are 3.8 % above them for walls of a sixth of their length, the
nodes (1.9 % for walls half as thick), the kinematic conditions 0.9 and 2.6 % stiffer
only. The template `honeycomb_plane` (aluminium, walls of
0.05 in cells of 1): its axial modulus and conductivity 0.0975 of aluminium's, its
transverse modulus 1.7·10⁻³ of it, within 2.4 % of the plates in bending for these thinner
walls ($t/l = 0.087$), its shear modulus a fourth of it, as for a Poisson's ratio near one;
kinematic conditions on the walls that the window cuts make it three times stiffer. So is
softwood without rays (`arrangement: wood`): the lumens of its radial files of rectangular
cells, earlywood and latewood, are the rectangles shrunk by half their walls, within
1.7·10⁻⁶ of counts on a lattice of 3000 points across turned by an irrational angle — a
lattice along the sides errs alike at every point along each side of the rectangles, by
2·10⁻⁴ in all. The vertices of the lumens nearer to a side of the box than a 16th of the
least size are moved onto it: a lumen that a side cuts 4·10⁻⁶ from its edge leaves out the
sliver, which `mmg2d` could not mesh. Wood with rays, which vary along the prisms, and
prisms along another axis are left to the level sets.

**Maps of grains.** An orientation map (EBSD, the model `ebsd`: a lattice of one cell
through the thickness of the box, the label of a grain and its mean orientation per cell) is
meshed in its plane by its pixels (`lattice_mesh`): two triangles per pixel along the
diagonals that alternate with its parity, each the grain of its pixel, the grain boundaries
the edges of the pixels as the map measures them; the configurations of the model mesh it so
by default (`mesh.plane: auto`), the finite elements of the plane turning the crystals by the
orientations of their grains — where the tetrahedra of the lattice field, meshed by its
phases, had none. A window of 32 × 24 points of the demonstration map of nickel (20 grains,
1 536 six-node triangles) gives the bulk modulus of the crystals, 180.367 GPa, under every
condition (the mesher in space extrudes the same triangles through the box, each tetrahedron
the grain of its pixel), and the Young's modulus $E_1$ 206.6 GPa under kinematic conditions, 196.6 GPa under
static ones, about the 203.2 GPa of the FFT solver on its voxels.

**Elasticity of the plane.** The fields of a structure invariant along $z$ under a uniform
macroscopic loading do not vary along $z$: $u = E\,x + w(x, y)$, the strain
$\varepsilon = E + \operatorname{sym}\nabla w$ with $\partial_z = 0$, so that
$\varepsilon_{33} = E_{33}$ is uniform and the anti-plane component $w_3$ gives the shears
$2\varepsilon_{13} = 2E_{13} + w_{3,1}$ and $2\varepsilon_{23} = 2E_{23} + w_{3,2}$. In
*generalized plane strain* (`plane: generalized`, the default) the three components of $w$ are
unknowns, and the six components of $E$ give the 6 × 6 apparent stiffness of the structure in
space: the anti-plane shears couple to the plane through the crystals whose axes leave it. In
*plane strain* (`plane: strain`) $w_3 = 0$: the block 11, 22, 12 is the stiffness of plane
strain, stiffer (the shears 13 and 23 uniform). Conduction: $T = G\cdot x + w(x, y)$, the
3 × 3 tensor of the structure. Under periodic conditions $w$ takes the same values at the
facing nodes of opposite sides, the corners one node; under kinematic ones $w = 0$ on the
sides; under static ones the tractions $\Sigma n$ (the flux $Q\cdot n$) load the sides, the
displacement (temperature) is the unknown, its rigid motions removed — the three translations
and the rotation about $z$ —, and the uniform components that no field of the plane gives are
unknowns of their own, dual to their stresses: $E_{33}$ (and $E_{13}$, $E_{23}$ in plane strain)
loaded by the area times $\Sigma_{33}$ ($\Sigma_{13}$, $\Sigma_{23}$), $G_3$ by $-A\,Q_3$. The
elements are integrated exactly on straight triangles (one point, or three of degree 2 for the
six-node elements), and the problems take the macroscopic loadings of the solvers in space —
mixed components condensed (§25), changes of temperature, named loadings — and give their
averages, energies, statistics of the phases and fields.

**The layer in space.** `TriMesh.extruded` cuts the prism over each triangle into three
tetrahedra along the diagonals of its sides from their least node — the cuts of neighbouring
prisms then match —, a layer periodic across its thickness. A function of the plane, linear
on a triangle, is linear on each tetrahedron of its prism and takes the values of the nodes
there: the four-node elements of the layer, its nodes tied across it, span the three-node
elements of the plane, and the periodic problems in space are those of the plane.

**Loading paths.** The nonlinear behaviours of the solvers in space (plasticity, crystal
plasticity, damage, finite strains...) follow the loading paths of a mesh of the plane on its
layer in space (`TriMesh.layer`): one layer of prisms of the thickness of its mean edge, cut
into tetrahedra (ten-node ones for six-node triangles), its faces $z$ tied as those of the
other axes — the fields do not vary across it, the thickness drops out of the averages, and the
periodic problems of the layer are those of the structure in generalized plane strain. Kinematic
conditions on the layer would clamp its faces $z$: its paths run under periodic conditions only
(the others skipped), and in generalized plane strain (not with `plane: strain`); their
tangents are factorized (`solver: auto`), the algebraic multigrid converging poorly on a layer
tied across its thickness — the tension of 658 six-node triangles of two phases in 22 s
instead of 207 s. A uniaxial
tension of a square of an elastoplastic matrix about a stiff disc gives the same response on
the mesh of the plane as on its layer itself, to round-off.

**Verification.** A homogeneous square gives its stiffness and conductivity under every
condition, for both orders and both hypotheses, to 10⁻¹². Three layers across $x$ of two
turned cubic crystals and an isotropic phase give the stiffness of the laminate — the
components 11, 12, 13 harmonic means across the layers, the others their corrected averages —
to 3·10⁻¹⁶, the strains being uniform in each layer. The checkerboard of two conductivities 1
and 10 tends to the geometric mean $\sqrt{10}$ of Dykhne from above, slowly, as the field is
singular at the corners of the squares: 13.9, 7.9 and 4.5 % above it on grids of 16, 32 and 64
squares of three-node elements, 5.4, 3.1 and 1.8 % of six-node elements; across the plane, the
arithmetic mean 5.5 exactly. The grains of seeds of the plane of cubic crystals
($c_{11} = 168$, $c_{12} = 121$, $c_{44} = 75$) give the same stiffness and conductivity in the
plane and on their extruded layer by the finite elements in space, to 10⁻¹⁵; their bulk
modulus is that of the crystals, 136.667, under every condition, and their stiffnesses are
ordered, kinematic above periodic above static ($C_{11}$ 196.3, 195.0 and 191.7).

**Files.** The meshes of the plane are written as plane elements of Abaqus and CalculiX (CPE3
and CPE6 in plane strain, CPS3 and CPS6 in plane stress; the sets of the phases, of the grains
and of the nodes of the sides; the crystals of each grain turned into the axes of the box,
`TYPE=ANISOTROPIC`, since a plane element takes no orientation out of its plane), as Gmsh
files (triangles of types 2 and 9, the edges of the sides as lines of types 1 and 8), VTK
files (cell types 5 and 22) and Medit files of dimension 2, and read back with their grains,
orientations, rectangle, periodicity, plane and thickness; the periodic equations of their
plane elements tie the two degrees of freedom of each node of the upper sides to those of its
image and of the reference nodes `REF_X` and `REF_Y`, the forces of a macroscopic stress
those of the areas of the sides times the thickness.

**In space and in the runs.** The mesher in space takes the columnar grains too
(`conforming_mesh`): their exact polygons extruded through the box in layers of about the
size of the elements, the faces of a periodic box matching, the faces $z$ among them — the
volume of each grain its area times the thickness to round-off —, for what only the
tetrahedra do (loading paths, Code_Aster, OpenFOAM). A configuration meshes the realizations
of seeds of the plane in their plane by default (`mesh.plane: auto`), the section of any
structure at `mesh.z` with `plane: true`, writes the triangles (`<stem>_tri.<format>`, the
plane elements of Abaqus with the crystals of the grains) and solves them by the finite
elements of the plane (`homogenization.plane`); its figures draw the triangles in the
colours of their phases and the fields of the solutions on them, deformed by their
displacement. `morphogen homogenize` meshes a geometry in its plane with `--plane` (by
default for the columnar grains), reads the meshes of the plane it wrote, and solves them.

Checked (`tests/test_plane_meshes.py`): the triangles counterclockwise, their sides, six-node
elements and layers of tetrahedra (three per triangle, the volume of the area times the
thickness); the columnar grains in space, the volumes of the grains, the faces matching; the power diagram of coplanar germs against the exact cells, periodic or not;
the grains of seeds of the plane meshed with the areas of the exact grains, angles above 3°,
matching sides; their small features removed (half the elements at most, angles above 5°,
the areas within 8 % and 1 % on average); the section of spheres against their level set on a fine grid; the files read
back; the uniform fields, the laminates, the checkerboard and the layer in space; `homogenize`
of a mesh of the plane (moduli, tensors, thermal expansion, named loadings, fields, porous
meshes), what it does not solve refused; the loading paths on the layer in space, under
periodic conditions only; an orientation map meshed by its pixels (two triangles each, their
grains and orientations, the bulk modulus of the crystals, a run); a run of seeds of the plane (its files of
triangles, the bulk modulus of the crystals), the keys of the configurations and what the
meshes of the plane do not take, the command line, the figures.
