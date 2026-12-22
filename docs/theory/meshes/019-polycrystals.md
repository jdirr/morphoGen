# 19. Polycrystals: exact cells and conforming meshes (`mesh.polyhedra`, `mesh.polycrystal`)

**Exact cells.** The cell of germ $g_i$ in a Laguerre tessellation is the polyhedron
$\{x : 2x\cdot(g_j - g_i) \le |g_j|^2 - w_j - |g_i|^2 + w_i\ \forall j\}$. morphoGen
computes it as the intersection of the half-spaces of nearby germs (Qhull), then checks
it: no other germ may be closer, in power distance, to one of its vertices; otherwise
the missing germs are added and the cell computed again. Restricted to the box, the
cells form a complex of convex pieces sharing their facets exactly (vertices merged
within $10^{-9}$ of the box size); the cells of a periodic tessellation that cross the
faces of the box give one piece per periodic image, and the facets of opposite faces
are translates of each other. Qhull starts from a point inside each cell: its germ, or
the centre of its largest ball, by a linear programme, whose tolerances are absolute.
Cells less than 0.0017 apart, or a box above $10^4$, are therefore computed in another
unit, a power of two (which rounds nothing) that brings their spacing near one: the same
cells for grains of micrometres given in metres.

**Regularization** (`mesh.regularize`, after the idea of Quey, Dawson & Barbe 2011).
Exact cells have edges and facets far smaller than the element size, which would force
tiny elements. With a length $\delta$ (`min_feature`, default a quarter of the element
size):

1. caps of cells on the faces of the box thinner than $\delta$ (a piece with one facet on
   a face and little volume) are flattened onto the face, or given to the neighbour
   sharing their largest facet; on periodic faces, the opposite facet is split into the
   translates of the new facets so that the faces stay translates of each other;
2. clusters of vertices (up to six) within $\delta$ of their centre are contracted to one
   point, constrained to the faces, edges and corners of the box it lies on, with its
   periodic images moved alike.

Each change is kept only if every piece it touches stays a valid star polyhedron:
closed, the cones from its centroid over its facets of positive volume, touching the
faces of the box by facets rather than along lines. The facets become slightly
non-planar.

With $\delta$ a quarter of the element size, the meshed cells keep their volumes within
0.3–0.5 % (median relative error over 30 to 300 cells; a few percent for the smallest
cells); $\delta = 0$ meshes the exact cells (volumes to $10^{-6}$), at the price of flat
elements next to their small features.

**Meshing.** Each piece is split into tetrahedra (a cone from its centroid over its
triangulated facets), which conforms at the grain boundaries; MMG (`mmg3d`) remeshes this
mesh as subdomains (one reference per grain), keeping the interfaces, their triple lines
and quadruple points. For periodic tessellations, each pair of opposite faces is meshed
in the plane: the traces of the grain boundaries on the face (subdivided at the element
size), split at their intersections, are triangulated (constrained Delaunay
triangulation: the Delaunay triangulation of the points, each missing segment recovered
by flipping the edges that cross it (Sloan 1993) with exact orientation tests (Shewchuk
1997), then Lawson's flips), `mmg2d` remeshes this triangulation keeping the traces, and
its output is made canonical by the same flips (it is not deterministic). The same
triangles are used on both faces and kept by the volume remeshing, so that opposite
faces match node for node.
