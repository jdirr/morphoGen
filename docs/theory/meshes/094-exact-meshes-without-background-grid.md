# 94. Exact meshes without a background grid (`mesh.exact`, `mesh.octree`)

Every microstructure that knows its geometry is meshed from it, without a
background grid (`exact_mesh`, `conforming_mesh(..., method="exact")`, `mesh: {method:
exact}`, `morphogen homogenize --mesh-method exact`). The grid route of §11 samples the
level set at the nodes of a regular grid: the interface is as accurate as the grid is
fine, and a sheet thinner than its spacing is lost. The exact mesh is the default
(`method: auto`, of `conforming_mesh`, of the configurations and of the command line)
wherever the microstructure has an exact route: structures of two phases or more, the
phases kept by a list, the sharp edges of §80 (asked, or where two smooth pieces of a
phase meet), the grains of tessellations; the 10-node elements of a level set are those
of its 4-node mesh, curved as in §76 (`curved_mesh`, the one curvature of both routes).
The grid serves the microstructures without an exact route (see *Limits*), and those
whose exact mesh fails (MMG) or whose periodic faces do not match, with a warning. The
finite elements on the conforming mesh are the default solver of the homogenizations
(`homogenization.method: auto`, with a light mesh when none is described: 10 elements
along the shortest edge of the domain, the interfaces within an eighth of an element,
none below a third of one), the FFT solver on voxels the last resort, for what only
it does (`config.voxels_only`).
Three routes, chosen by `exact_route`:

* **cells**: Voronoi and Laguerre tessellations, their exact cells (§19, §24), meshed by
  `polycrystal_mesh(exact=True)`: not regularized (`min_feature` 0), the edges where
  their facets bend given to MMG as ridges and their ends as corners, its Hausdorff
  distance a millionth of `size` (see the convex pieces below), so that every cell keeps
  its volume to rounding (10⁻¹⁶; 10⁻⁸ off with MMG's usual `size/20`, whose smoothing
  moves the nodes of the facets);
* **pieces**: faceted microstructures, their exact convex pieces (`convex_pieces()`):
  the plates and voids of scale-rich networks (§93.1), the prisms of planar ones (§93),
  the boxes of fractal sponges (the cubes of the finest level merged greedily into boxes
  of one phase);
* **level_set**: the others, the exact functions of their phases at any point
  (`phase_level_sets_at(points, reach)`, §75; two phases: $\varphi_1$ of
  `level_set_at(points, reach)` and its opposite): the signed distance to unions of spheres and
  spherocylinders (fibres, lattices, packings, networks), to fibres of Bouligand
  structures, to the faces of plates and to beams, to the walls of prismatic cells and to
  the boundaries of grains; the minima and maxima of distances of laminates (slabs and
  holes), nacre (slabs and the sides of the cells), coatings, combinations, the visible
  parts of dead leaves (each leaf minus those above it, `min_i max(d_i, −min_{j<i} d_j)`
  over the leaves of the phase) and of osteons (their canals, lamellae and cement lines
  minus the later osteons); the first-order distance `(φ − t)/|∇φ|` of TPMS; `(t − Y)ℓ` of Gaussian fields (the sum of their
  modes at the points); the trilinear interpolant of lattice fields; the function of level-
  set foams; the inner level set at the preimages of affine maps. Each agrees with the
  level set on grids at the voxel centres to rounding, and its sign with the phases.
  Partitions of several phases give the function of each phase, by the formulas of
  §75 at the points: dead leaves of any number of phases, osteons (lamellar bone, cement
  lines, canals and the interstitial bone that no osteon covers), inclusions over a
  matrix of any phases (cross-linked fibres: each inclusion minus the later ones, the
  matrix where none covers it) and nested structures, the coatings and shells of unions
  of spheres and segments (functions of their exact signed distance; hollow members, the
  union less its bores), clustered spheres with their aggregates, tessellations with a
  grain-boundary phase or meshed by their phases (`grains=False`: the power distances to
  the germs of each phase, the layer along the faces of the cells), the cells of tilings
  (their gauges), and the images of these by affine maps.

**Convex pieces.** The faces of the pieces are grouped by plane (normals and offsets
within 10⁻⁸ of the box); the faces facing each other across a plane are overlaid (each
clipped by those of the other side, Sutherland–Hodgman on the plane), so that every facet
of the face-to-face complex is shared by two pieces or lies on a face of the box, and the
vertices lying on the edges of a facet (T-junctions) are inserted into its loop. Cones
from the centroids of the pieces over their fanned facets make the first tetrahedra; MMG
remeshes them with one reference per piece (with one per phase, its swaps cross some
interfaces between pieces of different phases), the edges where facets of two planes meet
as ridges and their ends as corners (its detection by angles misses small dihedral
angles), within a Hausdorff distance of a millionth of `size`: the facets have nothing to
approximate, and MMG's smoothing moves the nodes of surfaces within that distance (with
the usual `size/20`, it bends the ridges into curves: nodes 2·10⁻⁴ off the faces of the
box for plates at `size` 0.2). The interfaces are the exact planes, sharp edges and
corners included, at any thickness. Periodic structures: opposite faces of the box are meshed once by `mmg2d`
(the traces of both merged) and kept. Thin pieces get flat elements (one through the
thickness, of aspect ratio `size` over the thickness); `thin = k` bounds the elements of a
piece by `k` times its width (twice the radius of its largest ball), at the price of
`(size/width)²` times as many elements per unit area.

**The octree of a level set.** The box is split into root cells about `size` wide, and
a cell is split into eight where, along one of its 27 lines of three points `a`, `m`, `b`
(edges, middle lines of the faces, axes), the level set

1. crosses zero twice (`sign φ_a = sign φ_b ≠ sign φ_m`): a feature thinner than the cell;
2. crosses it once at a point that its linear interpolation misplaces by more than the
   Hausdorff distance `h`: with `e = φ_m − (φ_a + φ_b)/2` the deviation at the middle of
   the parabola through the three values and `t = φ_a/(φ_a − φ_b)` the linear zero, the
   shift `4 t (1 − t) |e| l / |φ_b − φ_a| > h` (`l` the length of the line);
3. does not cross but bends toward zero by more than `h` (`e φ_a < 0`, `|e| > h`) while
   the interface may be near: `|φ_a| + |φ_m| < L l/2` or `|φ_m| + |φ_b| < L l/2`, `L` the
   slope of the level set (1 for a distance, and for minima and maxima of distances; 1.5
   for the first-order distance of TPMS and the level set of foams; the largest slope of
   the trilinear interpolant of lattice fields; three times the root mean square gradient
   of Gaussian fields times their correlation length; that of the inner realization times
   the largest stretch of the inverse map of affine ones): a feature hidden between the
   samples. A distance bends away from zero on the medial surfaces of the phases (the
   middle of a sheet, the bisector of two grains), where this case refines nothing;
4. crosses it along a segment that may be an edge of the tetrahedra of the cell or of its
   children (the 158 segments between neighbours of the lattice, diagonals included, and
   the 28 between its corners: its edges and the diagonals of its faces and its own) at a
   zero `x₀` of their linear interpolation where `|φ(x₀)| > h` (one more evaluation per
   crossing): a kink between the samples that the parabola of case 2 misses, the medial
   surface of a sheet between a point and the zero. Without it, a sheet 0.02 thick at
   `size` 0.2 and `h` = 0.004 lost 60 % of its volume, and the sheet of a gyroid 0.03
   thick (`h` = 0.01) was pinched to its medial surface at 2 % of the nodes of its
   interface (its volume 2.6 % short, against 0.8 % over with it, at four times as many
   tetrahedra in the octree and twice the time);

down to cells of `min_size` (default `h`). A sheet thinner than the cells is found as the
cells come: a line across it either straddles it (case 1) or has a node in it (a
crossing). The octree is then balanced: two leaves that touch, by a face, an edge or a
corner (across the periodic faces too), differ by one level at most.

**Its tetrahedra.** A leaf whose six faces are plain (no finer neighbour, no node in the
middle of a side) takes the six tetrahedra of the Kuhn triangulation (the paths from a
corner to the opposite one along the axes, reflected where its index is odd); the others
are cones from their centres over their faces, each face (or quarter of a face, where
the neighbour is finer) a fan from its centre over its corners and the nodes in the
middle of its sides, or split by the Kuhn diagonal when it has none. The diagonal of a
plain face joins its corner of parities `(i_b mod 2, i_c mod 2)` (its indices in its
plane) to the opposite one — that of the Kuhn triangulations on both sides — so every
face is split alike from both sides: the mesh is conforming (the faces of one element are
the boundary of the box), positive, and its elements are shaped like the Kuhn tetrahedra
and the cones of a cell (quality above 0.63 in the tests), about nine per leaf.

**The cut.** MMG discretizes the zero level set on these tetrahedra (`mmg3d -ls`) and
remeshes the result to `size`, `min_size`, `h` and the gradation, in one pass; values
within `10⁻³ h` of zero are moved off it (no interface through a node). MMG does not
detect ridges by angles (`-nr`; the edges of the box are given as ridges and its corners
as corners): the facets of the cut bend at the scale of the octree, and the ridges MMG
would see there keep its tiny edges, in flat elements (below a quality of 10⁻³: 0.5 % of
those of a sheet gyroid, none without; 291 of 85,000 for dead leaves of three phases, 9
of 51,000 without, in 40 % less time); the sharp edges of the geometry (the intersections
of spheres, the rims of leaves) are rounded within `h` instead, unless `ridges=True`.
Several phases are cut in turn out of the rest without remeshing (MMG's multi-material
references: the phases already cut are not split), each by its function taken exactly at
the vertices that the previous cuts made, and the mesh is remeshed once, the lines where
three phases meet kept as ridges (the cuts of the pieces of §80, a piece per phase;
`mesh.metadata["cut_once"]`); the octree is refined for all the level sets at once, the
phases cut in increasing order and phase 0 the rest (the last phase, for a partition
without a phase 0). Phase `k` is cut by `(φ_k − min_j φ_j)/2`, the minimum over the
phases cut after it and the rest: zero on its boundaries with these, and clearly negative
on its boundaries with the phases cut before, where `φ_k` itself vanishes (cut by `φ_k`,
the rest would be split along the interfaces it already has, into slivers). Cut and
remeshed phase after phase, as in the first version of these meshes, a sphere and its
coating in a periodic cube kept five to seven times less of their volumes with elements
of half the quality, and dead leaves of three phases in a periodic box took twice as long,
their faces not matching after three octrees (MMG remeshes a face where a phase touches
itself, "boundary triangles in the closed shell of a manifold edge"). A structure of two
phases is cut and remeshed in one pass, and should MMG fail there, cut first and remeshed
once in the same way. The octree evaluates the functions within the length of the lines of each level only
(the tests of a line do not look further), and the nodes moved onto the surfaces within
a few Hausdorff distances: the functions of structures of many objects, leaves or
primitives, cost as the cube of that reach. Then the nodes of
the interface are moved onto the exact zero level set: Newton's method along the gradient
(central differences of `min(h, min_size)/10`), four steps, in the plane of the faces of
the box they lie on, onto the interface of the two phases that meet there (half the
difference of their level sets; the nodes where three phases meet stay); a move is undone
when it exceeds a quarter of `size`, and halved when it flips an element or flattens it
below a quality of 0.02 and a fifth of its own, four times at most before it is undone
(the node as near the surface as its elements allow). With 10-node elements (`order: 2`),
the elements are curved by `curved_mesh` (§76) with the exact functions of the phases:
the middles of the edges of the interfaces moved onto them, the corners too, the
Jacobians checked at the nodes and the integration points, the images across the box
moved alike; the interface is an interpolation of the exact one of the second order.
**Phases kept by a list** (`phases=[...]`, any structure): the whole partition is cut,
its nodes moved and its elements curved, then the elements of the phases kept are taken,
their faces against the phases left out those of the whole mesh (two phases: MMG keeps
one, as `"solid"` and `"matrix"`). The cells and the convex pieces are kept in the same
way. **Sharp edges** (§80): the octree refined on the surfaces of the smooth pieces, the
box cut by each in turn and remeshed once, the lines where two pieces of a phase meet
kept as ridges, their nodes moved onto both surfaces. **Periodic meshes**: the octree balanced across the periodic
faces gives opposite faces the same triangles; before MMG, the edges of these faces that
the interface crosses are split at its exact zeros (bisection of the level set along the
edge; or one of their ends moved onto the zero when it lies within 15 % of the edge, along
the edge and on its faces of the box; one end per crossed edge, and none whose sign
would vanish from its neighbourhood, nor one that makes a zero edge between two triangles
of one sign — the trace would touch itself, and MMG resolve the contact by remeshing the
face), alike on the translated faces, the tetrahedra around a split edge split in two. MMG then keeps the faces as they are (required
triangles and vertices): no triangle of a face crosses the interface, the faces match,
and their nodes on the interface lie on it. A split edge is split in all its
translates in the same round (the order of the edges would otherwise decide), and a node
is not moved where the sign changes more than twice around it (a saddle of the trace).
The edges of tetrahedra between nodes of two faces of the box (near its edges) that the
level set crosses are split at their zeros too, and around a node of a trace the nodes
of each sign form one component (otherwise MMG moves the zero off the node where two
sheets of the interface touch, and remeshes the faces it keeps). Should the faces still
not match (the vertical faces of prisms of a tiling, whose traces run along the edges of
the octree), the phases are cut at once on the same octree, then on octrees of one more
root cell per side (`retries`, two by default). The cuts made at once (several phases, sharp edges) cut the
faces as on the grid (§11): the values of opposite faces equal, the vertices numbered in
the order of their coordinates so that MMG splits matching faces alike, the faces kept
through the remeshing; their nodes then move onto the interfaces within their faces,
alike on opposite faces.

**Accuracy.** The nodes of the interface lie on the exact surface to rounding (`|φ| ≤ 5 ·
10⁻¹⁶` on spheres, periodic or not, and on a sheet gyroid), but for the few whose move
would flip or flatten an element, near the sharp edges of unions (the intersections of
spheres, of fibres), and the lines where three phases meet, which stay within the
Hausdorff distance (99 % of the nodes within 10⁻⁶ for Boolean spheres at `h` = 0.01,
within a quarter of `h` for dead leaves of three phases); the volume is that of inscribed
facets, short of the exact one by about the area times half the sagitta of the triangles:
−0.16 % for a sphere of radius 0.3 with `h` = 10⁻³ (`size` 0.1, 242,000 elements, quality
above 0.26, 18 s), −0.9 % with `h` = 5·10⁻³ (39,000 elements, 2 s); a periodic sphere
across the corners of the box, `h` = 2·10⁻³: −0.4 %, faces matching, quality above 0.07
(7 s); the sheet gyroid below: +0.8 % at `h` = 0.01, +0.2 % at 0.004 (against 0.1010,
sampled at 400³ points). Partitions (`tests/test_exact_phases.py`): a sphere of radius 1
and its coating of 0.3 in a periodic cube of 3.4, elements of 0.5 curved by `curved_mesh`,
the faces matching, quality above 0.24: the sphere at $-1.7\cdot10^{-5}$ of its volume and
the coating at $-4\cdot10^{-6}$ of its own (the flat faces of the grid lose more than 2 %
of both, §76); two overlapping spheres keep the volume of their union within
$2.1\cdot10^{-4}$, their groove followed (§80); in periodic boxes, against images of 128
voxels a side, dead leaves of three phases of radius 0.25 with elements of 0.3 within
0.002 of their fractions (258,000 elements, 226 s, most of them in MMG), of radius 0.3
with elements of 0.35 and `h` = 0.035 within 0.003 (41 s), cells of two phases with
grain boundaries 0.1 thick, elements of 0.25, within 0.014 (49 s), the hexagonal prisms
of a tiling within 0.001 (11 s). Planes are exact: a sheet 0.02 thick between the nodes of the
root cells (`size` 0.2) keeps its volume to rounding. The scale-rich plates of §93.1 meshed from their pieces have the
volumes of their plates to rounding (and no node off the planes of its piece: 2·10⁻⁴ off
with MMG's usual Hausdorff distance), fractal sponges those of their cubes, and the
cells of tessellations theirs.

**Limits.** Without an exact route (`exact_route` returns `""`), on the grid of §11
or from the voxel images: transparent dead leaves, whose function is built on the grid
from the order of the leaves that cover each voxel (at a point, it would take the leaves
around it in that order, a kernel of its own); the coatings and shells of structures that
are not unions of spheres and segments, whose distance is the distance transform of
their voxels (an exact distance to an implicit surface at each point takes a search of
its nearest point, an iteration per evaluation; the first-order distance of a minimal
surface, or the field of a Gaussian excursion, would give the coating another
thickness); cells carrying crystal orientations but tessellations (dead leaves of
crystals, polycrystals with inclusions: they need a mesh by cell, which neither route
gives); tessellations of one phase without their grains (no interface); objects with
level sets on grids only (`ImplicitBody`, the parts of mirrored meshes, whose symmetry
is that of their background grid). The cost of the exact route is that of the geometry
resolved: thin layers take elements of their thickness (the grain boundaries of
tessellations, which a grid at half the size of the elements loses), and partitions of
many objects an octree refined along all their interfaces and rims (the dead leaves
above). Should MMG fail on the cuts, or the faces not match after all, the grid
follows, with a warning, after the time of the failed attempts. The sharp edges of
level sets without smooth pieces (the rims of leaves, the lines where three cells or
three phases meet) are rounded within `h` (or kept with `ridges=True`, at the price of
flat elements); MMG leaves a few flat elements where three phases meet
(9 below a quality of 10⁻³ of 51,000 for dead leaves of three phases); the convex pieces
and the cells keep the tiny edges of the exact geometry (two plate edges 10⁻³ apart make
elements of that size). For 30 Voronoi cells at `size` 0.2, 0.6 % of the elements fall
below a quality of 0.05 in a periodic box (whole cells), but 12 % in a non-periodic one,
whose faces cut thin caps off the cells; `min_feature` removes the small features of the
cells, which are then no longer exact, for better elements: at `size/20`, the volumes of
the cells change by 0.02 % in the median (0.8 % at most) and no element falls below 10⁻³
(periodic); at `size/4`, the default of the grid method, by 3 % in the median (10 % at
most). The cost is that of the geometry
resolved: a sheet gyroid of one cell, 10 % of the volume (a sheet 0.03 thick), periodic,
at `size` 0.2 and `h` = 0.01 takes 196,000 elements (quality above 0.06) and 81 s, most
of them in MMG (400,000 elements and 132 s at `h` = 0.004); the grid route at its default
background (half the size) does not resolve that sheet.
