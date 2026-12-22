# 202. Aperiodic tilings as strut lattices (`aperiodic_tiling`)

**The struts.** The edges of an aperiodic tiling become struts: spherocylinders of radius
$r$ along every edge, spheres of `node_ratio` $\times\, r$ at the vertices, as the open
foams of §30; the radius is given, or solved on each realization for a volume fraction (a
distribution draws one radius per strut, its scale solved). The nodes and struts form a
framework, kept in the metadata, whose frame of beams (§23, §45) gives the stiffness of
the periodic approximants (`frame_stiffness`). The tilings are those of §14, by the dual
method (Penrose rhombi, Ammann–Beenker squares and rhombi, golden rhombohedra), and the
substitution tilings below (pinwheel triangles, hats and spectres). The edges of a tiling of §14 (`Tiling.edges`) are the sides of
its rhombi and the twelve edges of its rhombohedra, each once: their ends are numbered by
their integer indices in $\mathbb Z^n$, without tolerance, on the torus of an approximant
too, whose bars then carry the periods they cross. A planar tiling is a network in the
middle plane $z$ of the domain, as the planar networks of `delaunay_network` (§23), or a
stack of copies `layer_height` apart joined at every vertex (`dimension: 3`): prisms over
the tiles, quasi-periodic in their planes and periodic along their axis, the struts of
decagonal and octagonal quasicrystals.

**Stationary windows.** Write $T_\gamma = \{\sum_j \lceil x \cdot e_j + \gamma_j \rceil
e_j\}$ for the tiling of offsets $\gamma$. Offsets moved by integers $m_j$ move it by
$\sum_j m_j e_j$; moved by $(u \cdot e_j)_j$ they leave it unchanged (the grid moves under
itself, and the meshes keep their vertices). The translate $T'_\gamma = T_\gamma - \sum_j
\gamma_j e_j$ therefore depends on $\gamma$ modulo $\mathbb Z^n$ only, and a translation of
space by $\frac{n}{d}\,u$ moves $\gamma$ by $-(u \cdot e_j)_j$ on the torus $\mathbb
R^n/\mathbb Z^n$: a linear flow, whose only invariant law is the uniform one when no
integer vector $m$ but those of the constraint has $\sum_j m_j e_j = 0$ (the four vectors of
Ammann–Beenker and the six of the icosahedron are independent over $\mathbb Q$; the five of
the pentagrid sum to 0, and only their multiples). Offsets drawn uniformly on $[0, 1)^n$
thus give the translation-invariant law of the tiling, whose windows in a fixed domain are
stationary samples. Penrose tilings keep $\sum_j \gamma_j = 0$: four offsets uniform on
$[0, 1)$ and the fifth their opposite sum, uniform on the torus of that hyperplane, which
holds the flow since $\sum_j e_j = 0$. A realization is $\ell\,T'_\gamma$ (`offsets_of`),
generated over the domain enlarged by two edges and the translation. The centred offsets
of §14 ($u - \bar u$) alone keep the origin of the grid at the centre of the domain and
sample the translations unevenly: the length of the struts per unit volume of icosahedral
patches then depends on the size of the cube; with the translation it does not.

| Cube (edges) | Centred offsets: $L_V / L_V^\infty$ | With the translation |
|---|---|---|
| 8 | 0.998 ± 0.002 | 0.993 ± 0.006 |
| 10 | 1.045 ± 0.003 | 1.006 ± 0.004 |
| 12 | 1.016 ± 0.003 | 1.005 ± 0.004 |
| 16 | 0.975 ± 0.002 | 1.000 ± 0.002 |

(means of 8 and 10 realizations, ± their standard errors; $L_V^\infty = 4.617$ per squared
edge). On planar patches of 10, 14 and 20 edges (12 realizations), the length per unit area
lies within 0.3 % of its value for Penrose and Ammann–Beenker rhombi, and the tiles per
unit area within 0.8 %. An approximant is shifted uniformly on its torus.

**Closed forms.** A tiling by tiles of mean area $a$ and perimeter $P$ shares each side
between two tiles: its edges are $L_A = P/2a$ long per unit area. A rhombus tiling has as
many vertices as tiles and four edges at a vertex on average ($E = 2F$ and Euler's $V - E +
F = 0$ per unit area); the golden rhombohedra six (§14: the 24 stars give the coordination
6), $L_V = 3\ell/v$ for a mean volume $v$; layers $h$ apart, $L_V = 2\ell/(ah) + 1/a$, six
edges at a vertex. For unit edges: Penrose rhombi $a = (\tau\sin 72° + \sin 36°)/(1 +
\tau) = 0.8123$, $L_A = 2.462$; Ammann–Beenker tiles $a = 2/(1 + \sqrt2) = 0.8284$, $L_A
= 2.414$; golden rhombohedra $v = 0.6498$, $L_V = 4.617$; pinwheel triangles $a = 1$, $P =
3 + \sqrt5$, $L_A = \tau^2 = 2.618$. Thin struts take the fraction $\pi E[R^2] L_V$ of the
volume to first order, and $2E[R] L_A$ of the section of a planar network (`theory`: the
values of the infinite tiling; an approximant differs by its phason strain).

**Approximants.** The struts of an approximant make a periodic framework: per period, as
many nodes as tiles and two struts per rhombus or three per rhombohedron (Penrose order 3:
94 tiles, 58 thick and 36 thin, 188 struts; Ammann–Beenker order 2: 41 tiles, 82 struts; the
cubic approximant 1/1: 32 rhombohedra, 20 prolate and 12 oblate, 96 struts), the counts of
§14. Rhombus and rhombohedron tilings are linkages: the tiles of a zone (those that share
an edge direction $e_j$, the dual of the lines or planes of the grid $j$) keep their shapes
when the edges $e_j$ of the zone turn together, which strains the frame without stretching
a strut. Four struts at a vertex in the plane and six in space are half Maxwell's counts
(§23): the frames carry these strains by the bending of their struts (pin-jointed, the
Penrose approximants have zero moduli, Stenull & Lubensky 2014; the struts of Penrose
tilings are bending-dominated, the struts joining the centres of their tiles
stretching-dominated, Rosa et al. 2025). For struts of radius
0.03 edge, the frame of the approximant 1/1 has $C_{11} = 6.96$, $C_{12} = 5.53$ and
$C_{44} = 0.98 \times 10^{-5} E_s$ ($E_s$ the modulus of the struts), a bulk modulus six to
eight times its shear moduli, 0.3 % of the energy of a uniaxial stress in stretching; the
approximant 2/1, a Zener ratio $2C_{44}/(C_{11} - C_{12})$ of 0.83 against 1.37 for the 1/1.
The rectangular Penrose approximants approach the fivefold symmetry of their limit, which is
isotropic in the plane: $C_{22}/C_{11} = 1.59$, 0.84, 1.07 and 0.97 for the orders 2 to 5.

**The pinwheel tiling** (Radin 1994, after Conway). The right triangle of legs 1 and 2
(`edge` the short leg) splits into five triangles $1/\sqrt5$ as large: the altitude from
its right angle cuts off one of them, and the other part, twice as large, is two isosceles
triangles, each split along its axis into a pair of mirror images (`pinwheel_children`).
Each triangle has two children of its hand and three of the other (the substitution matrix
$\begin{pmatrix}2 & 3\\3 & 2\end{pmatrix}$, whose Perron vector gives the two hands equal
frequencies), and the angle $\arctan\frac12$ between a child and its parent, irrational
with $\pi$, makes the orientations of the tiles infinitely many (Radin 1994). A realization
is a supertile of the level whose inscribed disc holds twice the half-diagonal of the
domain, substituted level by level (the triangles whose circumscribed disc misses the
domain dropped), its centre drawn uniformly in that disc and the tiling turned by a uniform
angle: the law of the realizations is isotropic, and their windows are those of a large
supertile. The tiling is not edge to edge (the short leg of a triangle meets half the long
leg of another): the sides are split at the vertices of their neighbours, where struts end
on others (T-junctions, `polygon_framework`). Measured on 16 × 16 patches (6 realizations):
the tiles and the length of the struts per unit area within 0.8 % and 0.4 % of $1$ and
$\tau^2$; each point of a patch in exactly one triangle; the hands in equal shares within
the sampling error.

**The hat and the spectre** (Smith, Myers, Kaplan & Goodman-Strauss 2024a, 2024b). The
hat, eight kites of the [3.4.6.4] Laves tiling (sides 1 and $\sqrt3$, area $8\sqrt3$ for unit
short sides), tiles the plane only aperiodically, with reflected copies. Its metatiles H,
T, P and F hold four, one, two and two hats; a substitution glues 29 metatiles side to side
into a patch, through whose key points the outlines of the next level are drawn (their
shapes converge, the inflation $\tau^2$ in length): 4, 25, 169 and 1156 hats per H (squares
of Fibonacci numbers), 1, 3, 22 and 147 of them reflected. The substitution matrix
$\begin{pmatrix}3&1&2&2\\1&0&0&0\\3&0&1&1\\3&0&2&3\end{pmatrix}$ (rows and columns H,
T, P, F), of eigenvalue $\tau^4$, gives the frequencies $\frac13 : \frac76 - \frac{\sqrt5}2 :
\sqrt5 - 2 : \frac{3 - \sqrt5}2$ of the metatiles and the share $\frac12 - \frac{\sqrt5}6 =
0.127$ of the reflected hats ($\tau^4$ hats for one reflected). The spectre, Tile(1,1) of
fourteen unit edges and area $3 + 3\sqrt3$, tiles the plane only aperiodically without its
mirror image: the Mystic (two spectres, the second turned by 30° about the eighth vertex of
the first) and eight single spectres are placed by four key points and seven turns, each
level the mirror image of the one below (mirrored back at the end): 9, 71, 559 and 4401
spectres per cluster ($x_{n+1} = 8x_n - x_{n-1}$, the inflation $4 + \sqrt{15}$ in area),
those turned by 30° a share $(5 - \sqrt{15})/10 = 0.113$. The data of the metatiles,
clusters, turns and key points are those of Kaplan's programs hatviz and spectre (BSD
license); the code is written anew. Both tilings are edge to edge (the hat with the middle
of its side of length 2 as a vertex): $L_A = P/2a = (4 + 3\sqrt3)/8\sqrt3 = 0.664$ and
$7/(3 + 3\sqrt3) = 0.854$ per unit short side. Most of their vertices join two tiles and two
struts at an angle (seven in ten): their networks are chains of kinked struts, of mean
coordination 7/3 for spectres (six vertices and seven struts per tile). A realization is a
supertile substituted until a disc of the half-diagonal of the domain fits in it (its
boundary the sides of a single tile), centred on a tile drawn among those that leave room
for it, and turned by a uniform angle, as for the pinwheel. Checked: each point of a patch
in exactly one tile; the counts above; the length of the struts per unit area of 8 windows
of 24 × 24 edges within 0.4 % of its value for both; the reflected hats of 60 discs of
radius 12, 0.122 of 2,019 hats against 0.127. Lattices of hats, turtles and spectres have
nearly isotropic moduli (Naji & Abu Al-Rub 2024), and their samples a size of their own to
represent them (Clarke, Moat & Jowers 2024).
