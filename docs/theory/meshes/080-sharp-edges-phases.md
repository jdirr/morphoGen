# 80. Sharp edges of the phases: meshes that follow them (`models.pieces`, `mesh.conforming`, `mesh.curved`)

**Why.** The implicit function of a union of spheres and segments is the smallest of
the distances to its primitives, $\varphi = \min_i d_i$: smooth where one primitive is
the nearest, folded where two are as near. Its zero level, the boundary of the union,
has a *sharp edge* along the line where the surfaces of two overlapping primitives
meet — the bottom of the groove between two spheres, the line where two fibres cross,
the grooves of coatings that overlap. A function sampled at the nodes of a grid and
taken linear between them cannot hold a fold: the cut of §11 rounds the edge over a
cell, no node of the mesh lies on it, and the faces across it fill the groove — a
volume in excess that falls only as the square of the size of the elements, and that
the curved elements of §76 cannot recover, their nodes moving along the normal of one
surface.

**Pieces.** Each primitive alone is smooth. The primitives are therefore grouped into
*pieces* such that two primitives that overlap are never in the same piece. Two
primitives overlap when the distance of their axes (points, for spheres; the closest
points of two segments, Ericson 2005) is less than the sum of their radii by more than
a depth $\delta$, through the faces of a periodic box as well; the pieces are the
colours of a colouring of the graph of these overlaps, the vertices of largest degree
first, each with the smallest colour that its neighbours do not have (Welsh & Powell
1967): 5 pieces for a Boolean model of spheres of volume fraction 0.3, 8 for 0.6. The
distance to a piece, $g_c = \min_{i \in c} d_i$, is smooth near its zero, and $\varphi =
\min_c g_c$. A coating of thickness $t$ is the union of the same primitives with their
radii increased by $t$, the bore of a hollow member that of the primitives with smaller
radii: other pieces, coloured again, since thicker primitives overlap more. A structure
gives the list of its pieces with the phase of each (`implicit_pieces`), in an order
such that a point belongs to the phase of the first piece that holds it, or to the
phase of what they leave: the inclusions, then their coatings; the bores, then the
members.

**Cuts.** The tetrahedra of the background mesh, all of the last phase at first, are
cut by the zero of $g_1$, then those that are left by the zero of $g_2$, and so on (the
level sets of several materials of MMG, without remeshing), each $g_c$ taken *exactly*
at the vertices that the previous cuts made. Where two pieces of the same phase
overlap, the second cut ends on the surface of the first: the line where they meet is
made of edges of the mesh, with a vertex on each edge of the first surface that it
crosses — within $O(h^2/R)$ of the sharp edge, the error of a function taken linear
along an edge of length $h$. The values closer to zero than a share of their variation
along the edges are moved away from it, as in §11, by 0.05 instead of 0.2 inside the
box: the lines where two cuts meet then stay within the Hausdorff distance of the
remeshing, which is free to space its nodes along them (with 0.2 the groove of two
spheres keeps edges of a sixth of the size asked; with 0.05, of a third). On the faces
of the box, whose triangles a periodic mesh keeps, the share stays 0.2.

**Remeshing.** The pieces of a phase are merged — the surface between two of them is
no interface — and the mesh is remeshed with its ridges *declared*: the edges where the
surfaces of two pieces meet, each with a reference that tells the two pieces; the
edges of the box and the lines where an interface meets a face of the box. The
detection of ridges by their angle is turned off: the facets that the cuts leave on a
smooth surface are no edges, and a detection by angle makes ridges of some of them and
corners of the turns of a sharp edge, which pin the mesh there (34 corners along the
groove of two spheres, none without it). MMG keeps the declared ridges, moves and splits
their vertices along them, and gives them back with their references: `mesh.sharp` and
`mesh.sharp_pieces`. Opposite faces match as in §11.

**Curved elements.** A node of a sharp edge between the pieces $a$ and $b$ is put where
both surfaces are: Newton's method on $(g_a, g_b)$ with the smallest move at each step,

$$x \leftarrow x - J^+ g,\qquad J = \begin{pmatrix}\nabla g_a^T\\ \nabla g_b^T
\end{pmatrix},$$

$J^+$ the pseudo-inverse — within the faces of the box for the nodes that lie on them.
A node where sharp edges of three pieces join solves the three equations: a point. The
nodes of the middles of the sharp edges are put on the edge in the same way, so that
the curved edges of the elements follow it. A node that its elements hold back from
its sharp edge goes to the surface of its two phases instead (§76).

**Validation** (`tests/test_sharp.py`). The overlaps of a periodic Boolean model
against the search of every pair; the smallest of the distances to the pieces equal to
the distance to the union ($10^{-12}$). *Two overlapping spheres* (radii 1 and 0.9,
centres 1.245 apart, in a general position), whose union has an exact volume and whose
sharp edge is a circle:

| elements (10 nodes) | groove | elements | nodes of the interface off their surfaces | volume of the union | time |
|---|---|---:|---:|---:|---:|
| 0.3 | rounded | 41,853 | 46 of 4,810 | $+4.7\cdot10^{-4}$ | 5.8 s |
| 0.3 | followed | 29,406 | 1 of 4,242 | $-1.2\cdot10^{-5}$ | 8.1 s |
| 0.15 | rounded | 199,557 | 111 of 14,726 | $+1.5\cdot10^{-4}$ | 29 s |
| 0.15 | followed | 157,696 | 1 of 10,058 | $-2.1\cdot10^{-6}$ | 36 s |

The error of the rounded groove falls as $h^{1.6}$; with the groove followed it is that
of the quadratic faces, 40 to 70 times smaller, with a quarter fewer elements (the
cuts being smoother, the remeshing has less to follow). The sharp edges make the whole
circle once, 54 edges whose nodes, corners and middles, are on it to $10^{-9}$ but for
one that its elements hold back. *Three spheres* that overlap two by two: three sharp
edges that join at the two points where the three surfaces meet, a node at each, on the
three spheres to $10^{-16}$. *Two spheres that overlap through a face of a periodic
box*: the faces match, the sharp edge ends at two nodes of the face and at their images
on the opposite one, and the volume of the union is exact within $1.5\cdot10^{-6}$.
*Random coated spheres* (those of §76 and of the tutorial on exact geometry; elements
of 0.5, three phases, four pieces, 270 sharp edges):

| | spheres | interphase | nodes on their surfaces | bulk modulus |
|---|---:|---:|---:|---:|
| grooves rounded | $+0.15$ % | $+0.86$ % | 84 % | 5.725 |
| grooves followed | $+0.04$ % | $-0.10$ % | 87 % | 5.691 |

for a modulus of 5.69 as the three solvers of the tutorial converge. Fibres with round
caps that cross, and a Boolean model of 44 spheres in a periodic cube (five pieces,
2,000 sharp edges, 369,000 elements) are meshed with matching faces.

**Without a background grid** (§94). The exact meshes follow the same edges, by
default where two pieces of a phase meet (`sharp_edges`, as on the grid): the octree of
§94 is refined on the surfaces of the pieces (each smooth near its zero) instead of
those of the phases, and the box is cut by each in turn exactly as above, on the
tetrahedra of the octree instead of those of the grid (the same cuts, the same declared
ridges, the same remeshing). Then the nodes move onto the exact surfaces, whatever the
order of the elements: those of the sharp edges onto both surfaces of their pieces (the
Newton's method above, three equations where three edges join), the others onto the
surface of their two phases, those of the faces of the box within them and alike on
opposite faces. Two primitives that enter each other by less than the Hausdorff distance
(rather than half the spacing of a grid) are in the same piece: their groove, shallower
than the tolerance, is rounded within it. The two spheres above, in a cube of 3 and
elements of 0.3: 91 sharp edges whose nodes lie on both spheres to $2\cdot10^{-16}$ with
4-node elements (0.011 off on the grid, whose corners stay where the cut put them), the
volume of the union $-7.6\cdot10^{-3}$ with 4-node elements ($-1.8\cdot10^{-2}$ on the
grid) and $-2.1\cdot10^{-4}$ with curved 10-node ones ($-3.3\cdot10^{-4}$), in twice the
time of the grid (the octree resolves the surfaces to the Hausdorff distance, where the
grid samples them at half the size of the elements); through the faces of a periodic
box, the faces matching, $-9.5\cdot10^{-5}$ (`tests/test_exact_phases.py`).

**Cost and limits.** A cut per piece, each a run of MMG on the whole mesh: the meshes
of overlapping primitives take 40 to 80 % longer (156 s for 87 s for the Boolean model
above); `sharp_edges=False` cuts by the function of each phase as before, and a failure
of the cuts falls back on it with a warning. The surfaces cut are smoother than those
of §11, whose larger share of snapping left bumps that the remeshing followed: MMG now
uses the whole Hausdorff distance, and a mesh of 4-node elements, a polyhedron inscribed
in its phases, loses more volume than before at the same sizes (spheres of radius 1,
elements of 0.5: 3.5 % for 1.3 %) — tighten `hausdorff` for such meshes; the 10-node
elements, whose nodes go to the surfaces, gain instead. Followed are the edges where
two primitives enter each other by more than half the spacing of the background grid
(the Hausdorff distance without a grid); the shallower overlaps, the rims of cylinders with flat caps, and the sharp edges of
the structures whose functions are those of a grid (the other models: their pieces are
not known) are rounded as before, as are the gaps thinner than the grid between two
primitives of a piece. The nodes that the elements hold back (§76) are fewer, not
none: 6 % of those of a Boolean model meshed with elements of 0.4 of its radius, for
9 %.
