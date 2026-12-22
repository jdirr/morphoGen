# 24. Whole periodic grains (`mesh.polycrystal`, `cells: whole`)

Periodic polycrystals are periodized at the design, not at the mesh: each cell of the
periodic tessellation is taken whole, around its germ brought into the box
(`periodic_cells`), instead of being cut by the faces of the box into pieces. The union
of the whole cells is a fundamental domain of the torus: it has the volume of the box,
and its boundary is made of pairs of facets that are translates of each other by a
period. Each pair is meshed once — the corners of the facet (its vertices where the
boundary turns), the subdivision points of its edges added by fans, a constrained
Delaunay triangulation and Lawson flips, lifted onto the facet — and its translate takes
the same triangles, reversed: every node of the boundary has its translates, the
periodic conditions link nodes to nodes, and no cell is cut into slivers by a face of
the box. A facet warped by the regularization whose triangulation would be seen from
behind from the centroid of its cell is meshed as a fan from its centre instead. The
germs may also be repeated by another lattice than that of the box, oblique: the whole
cells are then those of §207.

The faces of the elements on the boundary of the union are recorded (`TetMesh.outer`),
through subsets and exports; the boundary faces, the periodic links (node, image,
shift) and the pairs of translated faces derive from them. Kinematic and static
conditions apply on that boundary with its geometric normals; the mixed conditions,
defined on the faces of a box, do not. On a sweep of 210 periodic Voronoi and Laguerre
tessellations of 20 to 200 cells, every mesh is valid and fills the volume of the box.
