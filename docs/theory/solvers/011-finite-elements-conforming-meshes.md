# 11. Finite elements on conforming meshes

**Conforming meshes** (`mesh.conforming`).

1. The level set $\varphi$ of the microstructure (negative in phase 1) is sampled at the
   nodes of a grid that covers the box exactly (spacing `background`, default half the
   element size), split into six tetrahedra per cube along a main diagonal (Kuhn
   triangulation: the faces of the box are exactly represented), reflected in the
   cubes of odd index so that no diagonal direction is preferred. With a single
   direction, the discretized interface of a sheet gyroid gave a spurious normal–shear
   coupling of 1.2 % of $C_{11}$ in its stiffness (10-node elements); with the
   reflected triangulation and the same resolution, 0.06 %.
2. Values closer to zero than 20 % of the variation of $\varphi$ along a grid edge are
   moved away from zero ("snapping"): the zero level set then never cuts an edge close
   to a node, which avoids slivers; the interface moves by at most 20 % of the spacing.
3. MMG (`mmg3d -ls`) cuts the background mesh along the zero level set (phases 1 and
   0 become two subdomains, the interface a surface), then remeshes: edge lengths
   bounded by `size`, interface within the Hausdorff distance `hausdorff` (default
   `size`/20) of the discrete interface, gradation `gradation`.
4. **Periodic microstructures.** The level set is made identical on opposite faces of
   the background grid, MMG cuts it without remeshing (the cut faces match), then
   remeshes the inside with the triangles and vertices of the box faces kept
   unchanged. Opposite faces therefore have matching nodes (along all the axes, or
   along some of them: `periodic=(False, False, True)`).
5. Porous media are meshed without their pores (`phases: solid`).
6. **Mirrored meshes** (`mirrored_mesh`). A microstructure symmetric about the mid-planes
   of its box (a level set with `φ(x) = φ(R x)` for the reflections `R` across them,
   checked on a sample) is meshed in the irreducible part of the box, halved along
   each mirrored axis (matching faces along the others), and reflected across the
   mid-planes: the nodes of a plane are their own images, so that the halves join
   conformingly whatever the triangulation of the plane, and the reflected elements
   are turned back to a positive orientation. The mesh is symmetric to the rounding
   (2·10⁻¹⁶), where an unstructured mesh of the whole box has no symmetry at all; a
   periodic microstructure symmetric about its mid-planes is also symmetric about the
   faces of its box (the composition of the mirror and a period), so that the reflected
   faces match: the opposite faces of the mesh match along every axis. Copies side by
   side (`cells`) make a cell of several primitive cells, whose translations are exact
   too. These are the meshes of the analyses by group theory (section 45), whose
   operations must map nodes onto nodes: the square array of circular holes in a 2 × 2
   cell has its group of 32 operations (mmm and four translations) on the mirrored
   mesh, none on a mesh of the whole box. `ImplicitBody(domain, function)` makes a
   microstructure of any level-set function.
7. **Diagonal mirrors** (`mirrored_mesh(diagonals=...)`). The diagonal planes `x_i - c_i =
   x_j - c_j` of a box with equal edges along `i` and `j` join the mirrors: the group of
   the square, 4/mmm (16 operations with the mirror along z), or of the cube, m-3m (48),
   all signed permutations of the axes about the centre (`point_group`). Its chamber, a
   fundamental domain bounded by mirror planes, is the part of the box quarter (or
   octant) where `u_0 ≥ u_1 (≥ u_2)` (`u = x - lower`): a triangular prism or a
   tetrahedron. The diagonal planes through the corner are unions of faces of the
   background mesh, reflected or not in its cubes (the Kuhn tetrahedra of a cube are the
   orderings of its coordinates, and a reflection in one axis exchanges two of them only
   along that axis), so that the chamber is the union of the background tetrahedra whose
   centroids satisfy the inequalities, its boundary triangles referenced by their planes.
   MMG cuts and remeshes it (matching faces along the axes without mirror); the
   vertices of its boundary triangles are moved exactly onto their planes (alternating
   projections where two planes meet), and the chamber is mapped by every operation of
   the group, the copies merged: adjacent copies differ by the reflection across their
   common face, whose nodes it fixes, so that they join conformingly. The square array of
   holes in a 2 × 2 cell is invariant under the 16 operations to 1.6·10⁻¹⁶ and its group
   of 64 operations (4/mmm and the translations) is detected on the mesh; a simple cubic
   array of spherical holes under the 48 operations to 10⁻¹⁶, with its group of 48 (384
   for a cell of 2 × 2 × 2), its faces matching, its elements positive (quality above 0.2
   with MMG's default sizes). A level set without the diagonal symmetry is refused
   (sampled on a grid of equal steps, the transposition of two axes of the samples is the
   reflection across the diagonal plane).

Thin features must be resolved by the background grid and by the elements: a sheet of
thickness $t$ needs a background spacing below about $t/2$, and an element size about
$t$ with 10-node tetrahedra (smaller with 4-node ones). Degenerate elements are reported.

**Elements.** 4-node tetrahedra (P1, constant strain, one integration point) and 10-node
isoparametric tetrahedra (P2, four-point rule, exact for the stiffness of those with
straight edges; their edges may follow the interfaces: §76). The
element stiffness of an isotropic phase is
$K_{ab}^{ij} = \int \lambda\, \partial_i N_a \partial_j N_b + \mu\,(\partial_j N_a \partial_i N_b + \delta_{ij}\nabla N_a\cdot\nabla N_b)$.
The affine field is represented exactly, so a homogeneous medium gives the exact
moduli under every condition (tested), and so does a laminate under PBC (Backus
formulas, tested). Results agree with scikit-fem to 10 digits (tested).

**Constraints.** The fluctuations are $w = T\,x$, where $x$ are the free unknowns:

* KUBC, MBC: $T$ selects the unconstrained components;
* PBC: each node of an upper face takes the value of its image on the lower face (or,
  for non-matching faces, the value interpolated in the lower face element containing
  the image: an approximation, reported in the log); edges and corners are resolved
  recursively; one node is fixed (translations). On porous meshes whose opposite faces
  differ (the voxel meshes of a pore phase, e.g. a gyroid cut off-centre), a node whose
  image falls in a pore of the opposite face, or on a face without any element, stays free (it
  was tied to the nearest element of that face, which stiffened the cell: a lattice of bars
  shifted by two voxels lost 1.9 % of its bulk modulus, and the stiffness did not commute with
  the symmetries of the cell), unless another node lies at the same place through an edge
  or a corner of the box, with which it is merged;
* SUBC: three nodes fixed in 3-2-1 fashion; consistent nodal loads
  $\int_{\partial V} N_a\,\Sigma\cdot n$.

The reduced system $T^T K T\, x = -T^T K\,(E\cdot x)$ is solved, and the averages are
integrated element by element with the same quadrature.

**Porous media.** Solid clusters touching no face of the box carry no load: they are
removed. Clusters held only by mixed or periodic conditions may keep rigid motions; a
shift of $10^{-12}$ times the mean diagonal makes the system definite without changing
strains or stresses. A sample without load-carrying material has zero properties.

Layers, fibres or grains that void separates leave macroscopic strains free of any stress.
What a solver gives to such a strain is an error: the stiffness of the shift, of the order of
$10^{-12}\,(L/h)^2$ times that of the material ($L$ the length of the sample, $h$ that of an
element), or the tolerance of an iterative solver. No threshold on the apparent stiffness
tells it from a true modulus, as that of thin walls in bending, of a gel that holds stiff
fibres or of a foam relaxed at low frequency may be smaller. The connections of the solid do,
for every linear solver (`homogenization.connections`).

A part of the solid, whose elements are joined by faces, follows a free strain $E$ as a rigid
body, $u = a + r \times X$; its fluctuation is $w = a + r \times X - E \cdot X$. Two parts
that share an edge or a corner (two voxels, their nodes) have the same $w$ there; under
periodic conditions $w(X) = w(X + L)$ for each period $L$, under antipodal ones $w$ is the same
at $X$ and at its antipode, and under kinematic ones it is zero on the boundary. $E$ is free
when these linear equations have a solution $(a, r)$, which their least squares tell: the
residual is that of the round-off for a free strain, of the size of the periods for another
one. LSMR (Fong & Saunders 2011) solves them in a few iterations where many links tie the parts.
A noisy picture near the threshold at which its pixels meet is a loose network of thousands of
hinges, whose slow motions would take thousands of iterations: a sparse factorization of the
normal equations then solves them, corrected until the residual stops. A network whose factors
would not fit in some 1.5 GB is not solved: all the strains count as held, with a warning. On
faces that do not match, $w$ at a node is that of the point of the opposite face that it is tied
to, moved by the part that holds this face.
A single part that meets its translates along $L_1, L_2, \dots$ leaves $E$ free when
$r \times L_i = E \cdot L_i$: it holds the strains that work with the stresses
$L_i \otimes L_j + L_j \otimes L_i$, which are those of their plane for layers, that of their
axis for fibres, none for grains. In conduction the potential of each part is uniform, and the
gradients held are those along the $L_i$.

With $H$ the orthogonal projector on the strains held, the apparent stiffness is $H C H$, whose
other entries are exactly zero, and the sample bears the stresses $\Sigma = H\,\Sigma$ only.
The modulus of another one is zero, and the strain along it has no value. The strains under a
stress that is borne are $E = C^{+} \Sigma$, the inverse of $C$ among the strains held.

**Linear solvers** (`homogenization.solvers`, `homogenization.amg`). Small systems
(up to 6 000 unknowns) are factorized. Larger ones are solved by conjugate gradients
preconditioned by smoothed-aggregation algebraic multigrid (Vaněk, Mandel & Brezina
1996), with the rigid-body modes (constants in conduction) as near-null space:
aggregation of the matrix graph, tentative prolongator from a QR factorization of the
modes on each aggregate, one damped Jacobi smoothing step, Galerkin coarse matrices,
V-cycles with Gauss–Seidel sweeps. For 10-node elements the preconditioner has two
levels: a Gauss–Seidel sweep on the quadratic system, and the multigrid cycle on the
system of the corner nodes, obtained by Galerkin projection with the interpolation of
4-node functions into 10-node ones (it equals the 4-node stiffness). Typical
iteration counts are 25–70, independent of the mesh size.

*Several threads.* A Gauss–Seidel sweep relaxes the unknowns one after the other, each
with the latest values of those coupled with it: as written, it runs on one thread, and
the two sweeps of the preconditioner took more than half of the time of an iteration of
the conjugate gradients. On large systems (200 000 stored values or more)
the unknowns are *coloured* so that no stored value couples two unknowns of a colour (a
greedy colouring of the graph of the matrix, Saad 2003, §12.4: each unknown takes the
smallest colour that its neighbours do not have; some 50 colours for 10-node
tetrahedra), and the unknowns of a colour, which do not see each other, are relaxed
together. This is the Gauss–Seidel sweep of the unknowns taken in the order of the
colours: its backward sweep is the adjoint of the forward one, so the preconditioner
stays symmetric; it smooths as well as the sweep of the unknowns in their own order
(the iterations of the conjugate gradients change by 1 % on the linear analyses below,
by 4 % at most on the loading paths); and its result is the same for any number of
threads. The graph is that of the couplings on both sides of the diagonal: the products
of sparse matrices that reduce a stiffness drop the values that are exactly zero, and
round-off leaves a few on one side only (283 of the 6.5 million of the matrix of the
example below, reduced in this way), which must separate their two unknowns as the
others do.

A sweep is bound by the memory that it reads, not by the arithmetic: the rows of a
colour, scattered through the matrix, are read no faster by four threads than all the
rows in their order by one. The sweeps therefore read a copy of the matrix made for
them: its rows and columns sorted by colour; its values in single precision and its
column indices on 32 bits (a preconditioner needs no more, and this is half of the
memory); the parts below and above the diagonal apart, $A = L + D + U$ — the forward
sweep from zero, $x = (D + L)^{-1} b$, reads $L$ only, and the residual that follows
it, $b - A x = -U x$, reads $U$ only; the backward sweep reads both. The whole cycle
runs in the order of the colours (the rows of the interpolation are sorted with it):
the right-hand side is sorted once, and the solution sorted back once. The products of
the matrix and a vector in the Krylov iterations, in double precision, share the rows
between the threads, each row summed in the order of its stored values — the same
product to the bit as on one thread. For the tangent of a volume element of 76 398
unknowns (6.5 million stored values, 54 colours), on four threads:

| | one thread | four threads |
|---|---|---|
| a Gauss–Seidel sweep | 11 ms | 3.9 ms (7.7 ms on the rows of the colours where they are) |
| the two-level preconditioner, once | 32 ms | 10.8 ms |
| a product of the matrix and a vector | 3.6 ms | 2.7 ms |

with 49 iterations of the conjugate gradients in both cases. The product gains little:
it is bound by the memory as well, and reads in double precision what the iterations
need to that precision. The linear analyses of the templates, on four threads:

| template | unknowns | iterations | solves | run |
|---|---|---|---|---|
| `homogenization_spheres` | 368 577 | 1 034 for 1 021 | 106 s for 248 s | 192 s for 342 s |
| `homogenization_gyroid` | 304 977 | 603 for 596 | 54 s for 125 s | 124 s for 200 s |
| `homogenization_polycrystal` | 47 319 | 1 478 for 1 475 | 17 s for 27 s | 24 s for 34 s |

*The reduced tangent of a loading path.* Each linearization of a path (§31) reduces
its tangent, $T^T K T$, with a $K$ whose pattern does not change. Where $T$ has one
stored value per row at most (matching periodic faces, kinematic conditions), each
stored value of $K$ goes to one place of the reduced matrix: the places are found once
(`fe.Reduction`), and a linearization adds the values at their places, where the two
products of sparse matrices and their conversions took ten times longer (17.5 s over
the 69 linearizations of `homogenization_viscoplastic`, now 1.3 s). With the sweeps and
the products on four threads, that path runs in 86 s for 129 s, and that of
`homogenization_crystal_plasticity` in 21 s for 32 s, with the same Newton iterations
and the same curves to the tolerance of the equilibria.

*By nodes.* The unknowns of a mechanical problem are the three components of the
displacements of the nodes, and the stored values of its matrix are the 3 × 3 blocks
of the couplings of the nodes. The sweeps then work by nodes: the nodes are coloured
(a third of the colours: 18 for 54), the copy of the matrix holds the blocks — one
column index for nine values, 4.4 bytes a value for 8 — and a row reads the three
components of a neighbour together, in one place of the memory. The nodes of a colour
are relaxed in parallel, the three components of a node one after the other: this is
again a Gauss–Seidel sweep, and *the same one* as that of the unknowns coloured one by
one. The three components of a node have the same neighbours, so that the greedy
colouring gives them three colours that follow each other, $3c$, $3c + 1$ and
$3c + 2$ where the node has the colour $c$: two coupled unknowns come in the same
order in both sweeps, and the preconditioner is the same operator. The iterations are
the same, the properties the same to $10^{-15}$; on the matrix of the example above a
forward sweep takes 0.9 ms for 1.8 ms, the residual 0.6 ms for 1.3 ms, a backward sweep
1.8 ms for 3.4 ms, and one application of the two-level preconditioner 4.9 ms for
9.0 ms. The solver is given the degree of freedom, $3\,\mathrm{node} +
\mathrm{component}$, that each unknown stands for: a condition that holds some of the
components of a node (mixed conditions, the six components that the static conditions
hold) leaves their places empty in the blocks, and the four kinds of conditions work
by nodes. The part of the matrix above the diagonal, which the residual reads, is full
for the first colour and empty for the last: its rows are shared between the threads
by equal numbers of stored values, not of rows.

*The threads of BLAS.* The compiled kernels run on their own threads; NumPy's BLAS
(OpenBLAS) has its own. A product of BLAS between two kernels — the norm of a residual,
the dense matrix of the coarsest level of a multigrid cycle, a small factorization of
GMRES — wakes them, and they then stay busy for a tenth of a second, waiting for the
next product: as many threads as cores, which take the cores of the kernels that
follow. A product of the sparse matrix of the example takes 3.7 ms alone and 11.7 ms
after a dot product of BLAS, which costs the kernels that follow it some 80 ms of
their work in all; a multigrid cycle whose coarsest level was a product of
BLAS kept them awake throughout a solve. The conjugate gradients had their dot products
taken out of BLAS for this reason; the rest follows: the coarsest level, the norms of
the solves, the products of the condensation and of the merit of a path are summed in
a single thread or on the threads of the kernels (`solvers.dot`, `solvers.times`,
`amg.dense_product`), and a loading path, like a Krylov solve, runs with the BLAS on one
thread (`settings.blas_on_one_thread`: the number of its threads is restored
afterwards), which the small dense algebra of these loops — 6 × 6 systems, the
Hessenberg matrices of GMRES — does not need.

*A busy machine.* A parallel region — one per colour of a sweep, one per product —
costs a few microseconds where its threads have cores to run on. Where other processes
keep the cores busy, it waits until each of its threads has been given a core, a slice of
the scheduler: 8 ms, against 5 µs on an idle machine, for an empty region that follows
another. A two-level preconditioner on threads holds a hundred regions: with three busy
processes on four cores, the stiffness of a cell of 2 370 unknowns (six solves of 39
iterations) took 6.9 s for 0.27 s on the idle machine, and one thread alone 0.2 s. The
threads now serve only where they pay:

* the unknowns (nodes) of a colour are relaxed on threads only where they give each
  thread 4 000 stored values (`amg.SHARED`), those of a smaller colour on the calling
  thread: the sweep is fastest so, a sixth faster than with every colour on the threads
  for 5 445 unknowns;
* the cycles and the products of the Krylov iterations time themselves, on threads and
  now and then on one thread, and take the faster way (`amg.Pace`): a way is left as soon
  as its mean duration exceeds that of the other when last timed, and the other is tried
  again once the current one has taken twice the time that this took, then four times,
  and so on up to 64 — the trials of the slower way cost a 64th of the time at most;
* the threads are not tried while the cores are crowded (`amg.crowded`): a call on them
  would cost 40 to 200 times one on the calling thread. Two empty regions in a row, the
  second one timed, tell: 5 µs on an idle machine, 4 to 8 ms on a busy one, from one busy
  process on — the first one wakes the threads, and a sleeping thread is given a core at
  once. The probe costs 0.3 ms idle, 12 ms busy, and holds for a second;
* the loops over the elements and the nodes of a mesh of fewer than 5 000 elements — the
  sums and the fields of each solution, the pattern of the matrix — run on the calling
  thread (0.2 ms for the sums of 593 10-node tetrahedra, 15 ms busy on threads), and those
  of any mesh while the cores are crowded. Their helpers hold no array expression: in a
  kernel with parallel loops, each would be a parallel region of its own, at each point of
  each element of a loop on the calling thread;
* the multigrid hierarchy is built with the BLAS on one thread: the dense eigenproblem of
  its coarsest level, 500 unknowns, took 3 s on the threads of OpenBLAS on the busy
  machine, 69 ms on one.

A small system relaxed in the order of its unknowns (`amg.gauss_seidel`) would lose: on
one thread, the sweeps of the copy by colours are 2.3 to 2.8 times as fast. Every kernel
gives the same result to the bit on the calling thread as on threads, and the iterations
and the properties do not change. The stiffness tensors of periodic polycrystals of copper
(10-node tetrahedra, two-level multigrid), on four cores, idle and with three busy
processes (medians; before, the times under load varied widely from a run to the next:
3.7 to 15 s for 2 370 unknowns):

| unknowns | idle, before | idle, after | busy, before | busy, after |
|---|---|---|---|---|
| 2 370 | 0.27 s | 0.18 s | 6.9 s | 0.19 s |
| 5 445 | 0.31 s | 0.31 s | 10 s | 0.45 s |
| 33 999 | 1.52 s | 1.54 s | 27 s | 2.1 s |

A loading path assembled its tangents and its forces by colours on threads, one region
per colour (below), and integrated its points on threads: eight steps of a plastic path
on 5 445 unknowns (1 360 10-node tetrahedra, 42 colours of 1 to 58 elements) took 0.5 s
idle and 8 to 10 s busy, four fifths of which in that assembly. The kernels of an
iteration now choose their way at each call: on the calling thread while the cores are
crowded; otherwise the loops over the points and the elements on threads, and a colour
of elements on threads where it gives each thread 4 000 values to add, as the sweeps
relax theirs (at each point of a 10-node tetrahedron, 900 values for the tangent, 180
for the couplings with the macroscopic strains, 30 for the nodal forces), the smaller
colours on the calling thread. On the calling thread, a kernel runs its parallel loops
on one thread (`amg._threads_of`), then gives them their threads back: a region on one
thread waits for no core (5 µs busy, against 1 ms on four threads), and it is the code
that runs on threads. A loop of its own on the calling thread would cost twice: each row
that it took of an array that the compiled code manages would count its references
atomically, where the body of a parallel loop takes its arrays as plain memory (the
5 440 plastic points of the path took 4.9 ms so, against 1.9 ms in the parallel loop on
one thread, 0.5 to 0.7 ms on four threads); and its body would be compiled a second
time (with an empty cache, the first paths of a process, in small and finite strains,
compiled in 220 s so, against 160 s). A kernel that raises gives the threads back to its
calling thread through the functions that run it (`amg._keeps_threads`).
The path now takes 0.5 s idle and 0.63 s busy (medians), the same results to the bit as
before, idle or busy; most of what it spends busy, 0.44 s, is the multigrid, on the
calling thread.

The plasticity of the ductile damage laws, Lemaitre's and Kachanov's, integrates its
points by the same loop and on the same rule as the paths: on threads where there are
128 points or more (two chunks of 64) and the cores are not crowded, on the calling
thread otherwise. Their points were integrated on threads however few: the one point of
a test waited for cores at each iteration, and pulled in 100 increments it took 25 ms
idle and 0.8 s busy; it now takes 20 ms either way, the same to the bit.

*The assembly by colours.* The tangent of a path is assembled at each linearization:
each element adds its matrix at the places of its nodes, and two elements with a
common node write at the same places — one thread, as written. The elements are
coloured so that two elements of a colour have no node in common (the same greedy
colouring, on the graph of the elements: 56 colours for 19 025 10-node tetrahedra), and
the elements of a colour are assembled in parallel, by chunks that have their own work
arrays. A place receives the contributions of its elements colour by colour: the sums
are the same for any number of threads, and those of the elements taken one by one to
round-off ($10^{-16}$ of the largest value). The nodal forces and the couplings with the
macroscopic strains are assembled in the same way; their sums over all the elements
(the mean stress, the scale of the forces) are kept chunk by chunk and added in the
order of the chunks. The tangent of the example is assembled in 42 ms for 158 ms.

On four threads, with these three changes (the times of the linear analyses include
their meshing, which does not change):

| template | analysis | before | after |
|---|---|---|---|
| `homogenization_viscoplastic` | path, 10-node tetrahedra, 76 398 unknowns | 93 s | 49 s |
| `homogenization_crystal_plasticity` | path in finite strains, 9 542 unknowns | 22 s | 16 s |
| `homogenization_ductile_damage` | path on voxels, porous plasticity | 59 s | 30 s |
| `homogenization_crystal_plasticity_fft` | path on voxels | 86 s | 74 s |
| `homogenization_rubber` | path on voxels | 67 s | 58 s |
| `homogenization_polycrystal` | linear, 47 319 unknowns | 26 s (solves: 18 s) | 15 s (9 s) |
| `homogenization_gyroid` | linear, 304 977 unknowns | 128 s (57 s) | 103 s (35 s) |
| `homogenization_spheres` | linear, 368 577 unknowns | 198 s (107 s) | 160 s (72 s) |

The iterations are those of before (one more of 1 033 for the spheres), and the curves
the same to $10^{-12}$ of the stresses. On the paths on voxels the gain is that of the
threads of BLAS alone.

*The product by nodes.* The products of the Krylov iterations read the matrix by the
same 3 × 3 blocks of nodes, in double precision (`amg.NodeBlocks`): one column index
for nine values, the three components of a neighbour read once, the rows of the nodes
shared between the threads by equal numbers of blocks. Each component of a row is
summed term by term in the order of the columns, as the product of the stored values
sums it — a value that is not stored adds a zero —: the same product to the bit, and
with it the same iterations and the same results. On the matrix of the example the
product takes 1.2 ms for 3.9 ms alone, and 2.2 ms for 7.0 ms between the sweeps of an
iteration, where it shares the memory with them. The blocks are held with the stored
values of the matrix, which the setups read: 70 % of its memory more. On the large
linear analyses, bound by the memory that an iteration reads (the product and the
sweeps: some 430 MB for 520 MB with 305 000 unknowns), the solves take a fifth less.

*The preconditioner along a path.* A path built its preconditioner again at the first
Newton iteration of each step — an eighth of the time of `homogenization_viscoplastic`
— and kept it, as built, for the other iterations of the step. Its two parts are now
treated apart. The pattern of the tangent does not change along a path: the place of
each stored value in the blocks is found once, as is that of each block in the copy
of the sweeps, and at each linearization the blocks take the values of the tangent
(`NodeBlocks.refresh`: 10 ms for 6.5 million values) and the sweeps follow
(`Smoother.refresh`: 3 ms). The sweeps are those of the tangent as it is at every
Newton iteration, for a tenth of what building them costs. The interpolation and
the coarse levels — the stiffness of the corner nodes and its multigrid hierarchy —
are kept from a step to the next while they serve: at the start of a step they are
built again if the solves of the last step took 1.3 times the iterations per decade of
their residual that those of the step for which they were built took
(`LinearSolver.worn`: building them costs a step what a third more iterations cost
it). The preconditioner stays symmetric positive definite whatever the age of its
coarse levels: with $S = (D + L)^{-1}$ the forward sweep of the tangent $A = L + D +
L^T$ as it is and $B$ the cycle of the coarse levels, symmetric positive definite,

$$M^{-1} = S^T D\,S + (I - S^T A)\,P B P^T (I - A S),$$

the symmetric Gauss–Seidel preconditioner of $A$ plus a positive semi-definite term:
old coarse levels can slow the iterations, not break them. `homogenization_viscoplastic`
builds two preconditioners for its 25 steps, `homogenization_crystal_plasticity` four
for 67, and their linear iterations are fewer, since the sweeps follow the tangent:
1 867 for 1 917, and 3 937 for 4 071, with the same Newton iterations and the same
curves to the tolerance of the equilibria ($10^{-8}$ of the stresses). The reduction of
the tangent sums at each place of the reduced matrix the stored values that go there,
the places shared between the threads (16 ms for 23 ms).

On four threads, back to back (a session in which the machine ran a fifth slower than
for the table above):

| template | analysis | before | after |
|---|---|---|---|
| `homogenization_viscoplastic` | path, 76 398 unknowns | 61 s | 41 s |
| `homogenization_crystal_plasticity` | path in finite strains, 9 542 unknowns | 20 s | 14 s |
| `homogenization_fatigue` | elastic cycles, multigrid | 25 s | 21 s |
| `homogenization_polycrystal` | linear, 47 319 unknowns | 18 s (solves: 11 s) | 14 s (7 s) |
| `homogenization_gyroid` | linear, 304 977 unknowns | 116 s (42 s) | 107 s (33 s) |
| `homogenization_spheres` | linear, 368 577 unknowns | 190 s (85 s) | 170 s (68 s) |

The paths solved by factorization (cracks along grain boundaries, contact, debonding:
small meshes) keep their times.
