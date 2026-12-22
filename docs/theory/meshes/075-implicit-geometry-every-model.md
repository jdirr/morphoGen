# 75. The implicit geometry of every model (`models.implicit`, `mesh.conforming`)

Every realization describes each of its phases by an implicit function $\varphi_k$:
negative in the phase, positive outside, zero on its boundary
(`Microstructure.phase_level_set`; the phase 1 of a structure of two phases keeps
`level_set`, and the other phase has its opposite). The interfaces that are exported —
conforming meshes, surfaces, sections — are the zero sets of these functions at the
resolution asked, not the faces of the voxels of an image: the geometry of the model
itself. The functions are exact on the interfaces and around them (distances, or
functions that vanish there with a gradient of order one), and clipped to a band of four
voxels:

* *unions of spheres and segments* (grains, fibres, struts, networks): the signed
  distance; *fields* (Gaussian excursions, minimal surfaces, foams of distance fields,
  fields on square lattices): the field minus its threshold;
* *set operations*: the minimum (union), the maximum (intersection), the opposite
  (complement). *Inclusions* $i = 1, 2, \dots$ of functions $\psi_i$ and phases $q_i$ over a
  matrix of functions $\varphi^0_k$, the later ones covering the earlier ones:
  $\varphi_k = \min\big(\max(\varphi^0_k, -\min_i \psi_i),\ \min_{q_i = k} \max(\psi_i,
  -\min_{j > i} \psi_j)\big)$. *Nested* structures, each filling the phase 1 of the
  previous ones: $\varphi_k = \min_m \max(\psi^m_k, \max_{l < m} \psi^l_1)$;
* *objects that cover one another* (the leaves of the dead leaves, the first on top; the
  osteons of a section, the last on top): the visible part of the object $i$ of function
  $d_i$ is $\max(d_i, -\min_{j\ \mathrm{above}\ i} d_j)$, and a phase the minimum over
  its objects (the rings of an osteon — canal, lamellae, cement line — are differences
  of distances to its axis); what no object covers, $-\min_j d_j$, is the background, or
  is shared between the phases by the nearest centre, as in the images. Spheres give
  distances; a spheroid of radius $r$ and aspect $a$ the function $r(\sqrt{q} - 1)$,
  $q = (|v|^2 - t^2)/r^2 + t^2/(a r)^2$ ($t$: the coordinate of $v$ along its axis);
* *transparent leaves*: the function $Z$ is constant between the spheres of the leaves, and
  the boundary of $\{Z > s\}$ is made of the parts of these spheres across which $Z$
  passes $s$. With $A$ and $w$ the sum and the weight left by the leaves above the leaf
  $i$ at $x$, the value of $Z$ on the other side of its sphere is $A + (Z - A - w \alpha
  v_i)/(1 - \alpha)$ where it covers $x$ and $A + w \alpha v_i + (1 - \alpha)(Z - A)$
  where it does not; the function is the distance to the nearest sphere whose leaf
  changes the side of $x$, with the sign of that side (opaque leaves: the dead leaves);
* *cells of a tessellation*: $\varphi_k = \big(\min_{i \in k} \pi_i - \min_{j \notin k}
  \pi_j\big) / 2\ell$ with the power distances $\pi_i = |x - g_i|^2 - w_i$ and the mean
  spacing $\ell = (V/N)^{1/3}$ of the germs: zero where the nearest germ of the phase and
  the nearest of the others are at the same power distance — the faces between cells of
  the phase and cells of another —, near which it is the distance to the face times
  $|g_i - g_j| / \ell$. A grain-boundary phase of thickness $t$ is $\delta - t/2$, $\delta$
  the distance to the nearest face of the cells, which the cells lose: $\max(\varphi_k,
  t/2 - \delta)$;
* *cells of a tiling* (automata on triangles, hexagons, rhombi, prisms, truncated
  octahedra, rhombic dodecahedra, golden rhombohedra): the cells are convex, each the
  points $n_f \cdot (x - c_i) \le h_f$ within its faces; with the gauge $g_i(x) = \max_f
  \big(n_f \cdot (x - c_i) - h_f\big)$, $\varphi_k = \tfrac12 \big(\min_{i \in k} g_i -
  \min_{j \notin k} g_j\big)$ over the cell of $x$ and those that share a vertex with it:
  the distance to the face between a cell of the phase and another, near it;
* *cells of a square lattice* (automata, grown grains, geodesic cells, orientation maps):
  with the indicators $\chi_k$ of the phases of the cells interpolated between their
  centres, after a smoothing of $s$ cells if any, $\varphi_k = \tfrac{h}{2} \big(\max_{l
  \ne k} \chi_l - \chi_k\big)$, $h$ the edge of the cells (times $\sqrt{2\pi}\, s$ if
  larger): $h\,(\tfrac12 - \chi_1)$ for two phases, and the function of an image (§107)
  for more;
* *fractal sponges*: the solid is a union of cubes of edge $h = a / k^n$; the function is
  the signed distance in the maximum norm to the nearest cube of the other state among
  the 26 around that of the point (the largest of its distances to the faces towards
  that cube), clipped to $h$;
* *coatings and shells*, from the signed distance $d$ to the phase 1 of the structure:
  a coating of thickness $t$ is $\max(-d, d - t)$, a shell $\max(d, -d - t)$ and its core
  $d + t$ ($d$ is exact for unions of spheres and segments; for the other structures it
  is the distance of their voxels on the grid, as in their images).

**On grids and at any point.** The same functions are given at any point of space, not
only at the centres of the voxels of a grid: `phase_level_sets_at(points, reach)` gives
$\{k: \varphi_k\}$ for every phase, exact within `reach` of the interfaces and at least
`reach` beyond, by the formulas above (the grids only clip them to their band). It is one
interface: `phase_level_set` on a grid and `phase_level_sets_at` at points, the same
values at the centres of the voxels; `level_set` and `level_set_at` are the function of
phase 1, `implicit_at(phase, points, band)` one phase of `phase_level_sets_at` clipped to
a band (None for a structure without point-wise functions), `lipschitz` a bound of their
slopes, `implicit_pieces` the smooth pieces of §80; a structure of two phases gives
$\varphi_1$ (`level_set_at`) and its opposite. The exact meshes cut these functions (§94),
and the curved elements put their nodes on their zeros (§76). Every structure above gives
them at points, but two: transparent leaves, whose function is built on the grid from the
order of the leaves that cover each voxel, and the coatings and shells of structures that
are not unions of spheres and segments, whose distance $d$ is that of their voxels (the
first-order distance of a minimal surface or the field of a Gaussian excursion would
give the coating another thickness). A tessellation of one phase has no interface, and
no function either.

*Meshes of several phases* (`conforming_mesh`). A structure of more than two phases, or
of other phases than 0 and 1, is meshed conforming to the interfaces of all its phases:
by default from the exact functions of its phases at any point, without a grid (§94); on
the background grid (`method="grid"`), the tetrahedra of the background mesh are cut by
the function of each phase but the last, one after the other, where they are not of a phase cut before (MMG's level sets of
several materials: the references that a level set splits and those it leaves), without
remeshing; the cut mesh is then remeshed, its interfaces kept (and the faces of the box
along the periodic axes, which match). The function cut for the phase $k$ is $\psi_k =
\varphi_k - \min_l \varphi_l$ over the phases $l$ not cut yet, negative where $\varphi_k$ is
the smallest of those left: the same set where the functions are resolved by the grid, and
still a partition where they are not (layers thinner than its spacing, the lines where three
phases meet); its boundaries with the phases cut before are theirs, not cut again beside
them. After
the first cut, a function is taken at the vertices of the cut mesh by the interpolation
that is linear in each tetrahedron of the background mesh — in the cube of a point,
mirrored along the axes where its index is odd, the tetrahedron of the order of its
coordinates —; its values closer to zero than a fifth of their variation along the edges
are moved away from it (the next interface does not cut an edge close to a vertex of the
previous one), and the vertices that face each other on opposite faces keep equal values.
Cells of several phases are meshed by their grains (§19), each element with the phase of
its cell.

Checked (`tests/test_implicit.py`): for every model of the registry, the shapes of Microgen and other
configurations of several phases (among them cells of two and three phases with and without grain
boundaries, leaves of three phases, spheroids, finite coverage, leaves and cells mapped by an
anisotropy, opaque transparent leaves, osteons along x, coatings of hard spheres, of a lattice and of a gyroid,
clustered spheres with their aggregates, inclusions of two kinds in cells of two phases,
a lattice nested in a gyroid, automata on the FCC and icosahedral tilings), on grids of
37³ and 29³ points, every phase has its function, whose sign is that of the voxel image
at every point but those exactly on an interface (of the grids aligned with a tiling),
and the phases partition the points; the Menger sponge on the grid of its smallest
cubes: $(20/27)^2$ exactly, and the distance $1/18$ at the first point beside a hole;
two cells and their boundary layer against their planes ($10^{-6}$); two leaves, one
over the other, and a transparent leaf against the distances to their spheres
($10^{-6}$); the interpolation on the background mesh against the barycentric means
($10^{-12}$). At any point (`tests/test_exact_phases.py`): for thirteen structures of
several phases (leaves of three phases, cells of three phases with their grain
boundaries, Laguerre cells with theirs, cells of two phases and the same mapped by an
anisotropy, a coating of spheres, shells with a core, hollow struts, inclusions of two
kinds over leaves, leaves nested in a gyroid, clustered spheres with their aggregates,
osteons, a tiling of hexagons), the functions at the centres of the voxels of a grid are
those of the grid within $2\cdot10^{-8}$ of its band (the rounding of the grids, in single
precision), of the same signs, which are those of the phases of the image. On the grid
(`method="grid"`): a sphere of radius 1.2 with a coating of 0.6 in a periodic cube of edge 5,
elements of 0.6: 23,610 elements in 6 s, of quality 0.26 at least, the faces matching,
the volumes of the sphere and of the shell at 0.948 and 0.994 of the exact ones (0.965
and 0.987 with elements of 0.45: the chords of the elements and the Hausdorff
tolerance); by finite elements on it, three phases of the same material give its moduli
to round-off, and three different ones $K = 1.096$ and $G = 0.512$ for 1.105 and 0.514
by FFT on 64³ voxels (0.8 % and 0.25 %). Hard spheres of radius 1 with a coating of 0.3,
a layer thinner than the elements: with elements of 0.8, 0.5 and 0.35 (76,000 to 345,000
elements, 19 to 98 s), the spheres at 0.977, 0.987 and 0.987 of their volume and their
coatings at 0.951, 0.986 and 1.001 of theirs — the sum of the shells less the lenses
that the coatings of spheres closer than 0.6 share, 4.1 % of it in this cell (an earlier
version of these notes compared with the sum of the shells, and read that overlap as a
loss of the mesh). Dead leaves of three phases with elements of
0.5 (325,000 elements, 214 s): the fractions within 0.012 of the voxels; cross-linked
fibres (432,000 elements, 351 s). Where three phases meet at a small angle (a sphere
that grazes a grain boundary, a link on a fibre) the elements are thin: 0.03 to 0.1 % of
them have a quality below 0.01.

**Sections and exports.** A section drawn at a resolution takes the fraction of each
phase in each pixel from the functions of the phases at the pixel centres
(`viz.sections.phase_coverages`): the coverage of the pixel by each function (its value
over its variation across the pixel, `pixel_coverage`), $c_k =
\operatorname{clip}\big(\tfrac12 - \varphi_k / (|D_u \varphi_k| + |D_v \varphi_k|), 0,
1\big)$, exact for a straight interface along an axis, then $c_k / \sum_l c_l$ so that
they sum to one where three phases meet in a pixel; the image is the mean of the colours
of the phases weighted by them. Where no function covers a pixel (functions clipped to
their band, away from every interface), the phase of its centre takes it. Three phases
in bands whose interfaces stand at 0.25 and 0.6 of a pixel: these shares exactly; on the
sections of coatings, leaves, osteons, cells of three phases and inclusions, the phase
of the centre of a pixel has the largest share everywhere, and the mean shares are the
fractions of the pixels within 0.002 (`tests/test_sections.py`). The exports write the
function and the surface (its zero level, closed on the faces of the box) of each
phase, the surface of the last phase being that of the others together
(`models.implicit.implicit_functions`).
