# 161. Tesserae: the tessellated cartilage of sharks and rays (`models.tesserae`)

**The structure.** The skeleton of sharks and rays is of unmineralized cartilage wrapped
in a mat of mineralized tiles, the tesserae, some 200 to 500 µm wide in adults, four- to
twelve-sided and mostly hexagonal (square in the jaws of some rays), joined by narrow
intertesseral joints: contact zones of 1 to 5 µm and fibrous zones of 20 to 30 µm whose
collagen fibres run normal to the edges of the tiles (Jayasankar et al. 2017, after Seidel
et al. 2016). It is a "true tessellation", without gaps, overlaps or interdigitation;
Dunlop, Weinkamer & Fratzl (2011) count it among the interfaces that let stiff biological
materials deform. Jayasankar et al. (2017) estimate the in-plane modulus of regular tilings
by a rule of mixtures modified for the orientation of the joint fibres.

**The model.** A mat in the plane normal to `axis`. In the plane, the tiles are the cells
of a tessellation shrunk by half the joint width $g$: the points of a cell farther than
$g/2$ from its sides, so that the joint between two tiles is $g$ wide and Jayasankar's
joint thickness $t = g/2$ surrounds each tile. The cells are

* `hexagonal`, `square`, `triangular`: the regular tilings, the Voronoi cells of the
  triangular lattice (flat-topped hexagons), of the square lattice, and of the honeycomb
  lattice (triangles with horizontal bases: its three nearest neighbours bound each point
  by a triangle, the bisectors of the next ones passing through its vertices), one family of
  edges along the first axis of the plane as in the figures of Jayasankar et al.; their
  germs displaced at random by up to `disorder` cell; a periodic box holds whole cells (the
  lattice stretched to fit it: regular tiles in a box of whole periods,
  $(\sqrt3 s, s)$ for hexagons of spacing $s$, $(s, \sqrt3 s)$ for triangles of side $s$);
* `voronoi`: the cells of germs at least `regularity` times the jamming distance of their
  random sequential addition apart (Poisson germs for 0), as the tablets of `nacre`;
* `laguerre`: the power cells of the discs of a random sequential addition of discs of
  lognormal radii (coefficient of variation `size_dispersion`), placed from the largest at
  the coverage of equal discs at the same regularity ($0.547\,r^2$ for `regularity` $r$):
  the cell of a disc grows with it, so that the tiles are of unequal sizes.

`tile_size` is the square root of the mean area of the cells (one germ per
`tile_size`$^2$). Along `axis`, from the lower face of the box: the cartilage core
(`core_thickness`, phase 2), the tiles and joints (`tile_thickness`, phases 1 and 0; by
default up to the perichondrium, at the top of the box), the perichondrium
(`perichondrium_thickness`, phase 3) and, if the box is taller, the outside (phase 4); in a
box that is not periodic the first layer extends below it and the last above it.

**Exact geometry.** A point $x$ belongs to the cell of the germ of least power $p_i =
|x - g_i|^2 - w_i$ ($w_i = r_i^2$ for Laguerre cells, 0 for Voronoi cells). Its distance to
the side shared with germ $j$ (the line where $p_i = p_j$, normal to $g_j - g_i$) is
$(p_j - p_i)/(2|g_j - g_i|)$, and the least over $j$ is its distance to the boundary of its
convex cell. With the germs lifted to $(g_i, \sqrt{W - w_i})$, $W = \max w$, the power is
the squared distance in space less $W$, so that the cell is that of the nearest lifted germ,
and a germ whose side lies within $\rho$ of the point satisfies $D_j < D_i + 2\rho$ ($D$ the
lifted distances; $p_j - p_i < 2\rho|g_j - g_i| \le 2\rho(D_i + D_j)$): the nearest germs
suffice, as for Voronoi cells. In a periodic box the germs are taken with their eight
neighbouring images and a cell is bounded by its own images too (a tile and its image are
two tiles of the periodic mat): a box of one square cell holds one tile and two joints.
The germ across the nearest side gives the joint of a point: each side is keyed by its two
germs and the shift of the image of the second. The cells and the tiles are also computed
as polygons, the half-planes of the nearest germs clipped in turn (Sutherland & Hodgman)
until the farthest vertex $\rho_c$ of the cell rules out the others ($|q - g_i| > \rho_c +
\sqrt{\rho_c^2 + W - w_i}$), the tiles by the half-planes moved in by $g/2$: the areas of a
realization are exact. The implicit functions are $\max(\text{slab}, g/2 - d)$ for the
tiles and $\max(\text{slab}, d - g/2)$ for the joints ($d$ the distance to the sides of the
cells, slab the signed distance to the layer of the tiles along the axis), the signed
distances to their layers for the others.

**Labels and fibres.** Each tile is a label, each joint between two tiles (each side of the
tessellation) another, then the core, the perichondrium and the outside. The orientation
of a joint turns the third axis of a crystal along the normal to its side, from one germ
to the image of the other, the direction of its collagen fibres, and the first along the
normal to the mat: a transversely isotropic joint (`Material.hexagonal`, its axis $c$ along
the fibres) follows them in the FFT solver (`grains`, `orientations`; the pipeline passes
them for oriented materials). Where three joints meet, each point belongs to the joint of
its nearest side.

**Area fractions (Jayasankar et al. 2017, Table A.1).** For regular tiles of side $L$ the
composite cell, the tile with the joint $t$ around it, has the side $L + 2t/\tan 30°$
(triangles: their inradius grows by $t$), $L + 2t$ (squares) and $L + t/\sin 60°$
(hexagons: their apothem grows by $t$), so that the tiles take

$$\frac{L^2}{(L + 2t/\tan30°)^2}, \qquad \frac{L^2}{(L + 2t)^2}, \qquad
\frac{L^2}{(L + t/\sin60°)^2}$$

of the mat. The model's cells have the area `tile_size`$^2$: $L = s - 2t/\tan 30°$, $s -
2t$, $s - t/\sin 60°$ from the side $s$ of the cell. Table A.1 rounds $\tan 30°$ and $\sin
60°$ to 0.57 and 0.86 (the model takes them exact) and prints the joint of a triangle as
$3(2L + t/0.57)\,t/2$: the composite less the tile is $\sqrt3\,h_1(L + h_1) = 3(2L +
2h_1)\,t/2$ ($h_1 = t/\tan 30°$), as its Appendix A.1 computes it. Theory: the side of the
tiles, $t$, Jayasankar's ratio $t/\sqrt A$ ($A$ the area of a tile), the fractions of the
tiles and of the joints; for Poisson germs, the joints take $g L_A = 2g\sqrt\lambda$ of the
mat to first order ($L_A$ the length of the sides per unit area of a Poisson-Voronoi
tessellation).

**The modified rule of mixtures (Jayasankar et al. 2017).** A joint whose fibres make the
angle $\theta$ with the load is mixed with the tile by

$$E = \cos^2\theta\,\frac{E_1E_2^{0}}{E_1(1 - a) + E_2^{0}a} + \sin^2\theta\,\big(E_1a +
E_2^{90}(1 - a)\big)$$

($a$: the area fraction of the tile, $E_1$ the tile, $E_2^0$ and $E_2^{90}$ the joint along
and across its fibres; their Eq. 1): a Reuss element for fibres along the load, a Voigt
element for fibres across it. Each composite cell is split into sections (their scheme A,
Appendix A), loaded normal to one family of edges: the square into the tile with its two
joints along the load (a Voigt element, $a = L/(L + 2t)$) in series with the joints across
it; the triangle into two halves of the tile, each with one oblique joint (Eq. 1 at
$\theta = 60°$, $a$ the half tile over the half tile and its trapezoidal joint $(2L +
2h_1)t/2$), in series with the joint of its base; the hexagon into four quarters of the
tile, each with one oblique joint (Eq. 1 at 60°, the joint $(2L + a_h)t/2$, $a_h = t/\sin
60°$), in series with the joints of its top and bottom. `rule_of_mixtures(tiling, L, t,
E1, E2_0, E2_90)`. At $t/\sqrt A = 0.002$ and $E_1/E_2^0 = 23.3$ ($E_2^{90}/E_2^0 = 1/30$:
35 GPa, 1.5 GPa and 50 MPa), the formulas as printed give 90.69 % (triangles), 91.51 %
(squares) and 92.22 % (hexagons) of the modulus of the tiles; the article's text gives
90.77, 91.45 and 92.22 %. The hexagons agree; the triangles and the squares differ by 0.08
and 0.06 point whatever the convention tried (the area $A$ of the tile or of the composite
cell, $E_1/E_2^0 = 23.3$ or 35/1.5, uniform joints, $\tan 30°$ and $\sin 60°$ rounded as in
Table A.1), the square depending on nothing but $t/L$. Over $t/\sqrt A \le 0.01$ and
$E_1/E_2^0 \le 25$ its conclusions find the hexagons at least 70.8 % and the squares 66.7 %
as stiff as the tiles; the formulas give 70.8 and 67.1 % at $t/\sqrt A = 0.01$, $E_1/E_2^0 =
25$.

**Where the rule holds, and where it does not.** Loaded normal to their edges, square
tiles put the joints across the load in series with the tiles and those along it in
parallel, and shear none. Without Poisson's effect the columns of tiles and joints across
the load carry it (the joints along it, $E_2^{90}$, almost nothing), $1/E = 1/E_1 + (g/L)/
E_2^0$, while the rule gives $1/E \approx 1/E_1 + (g/(L + g))/E_2^0$: the same to first
order in $t/\sqrt A$, their difference $\delta = (E_1/E_2^0)(g/L)(g/(L + g))/(1 +
(E_1/E_2^0)\,g/(L + g))$ relative. Hexagons and triangles shear their oblique joints under
the same load, which Eq. 1 ignores ($E_2^0$ and $E_2^{90}$ only): the rule overestimates
them, the more so as the joints shear more easily, and triangles, whose joints run in
straight lines across the mat in three directions, slide along them. Jayasankar et al.'s
Fig. A.7 compares their formulas with finite elements at "$t/\sqrt A \approx 0.07$" and
uniform joints of 1.5 GPa, but its analytic bars at $E_1/E_2 = 23.3$ (about 9.4, 8.1 and
9.6 $E_2$ for triangles, squares and hexagons) do not follow from its printed formulas at
that ratio (6.9, 6.0 and 7.7 with uniform joints), nor at half of it (9.9, 9.2 and 10.8):
its thickness convention is unclear, and its bars are not used as a check. Its finite
element moduli (about 7.3, 8.3 and 7.4 $E_2$) lie between those of the FFT solver at
$t/\sqrt A = 0.07$ and 0.035 (isotropic joints, $\nu = 0.3$: 5.10, 7.00, 6.28 and 7.98,
10.56, 9.66 $E_2$), in the same order: under a load normal to their edges, squares are the
stiffest tiling, as the rule, which puts the hexagons first, does not have it.

**Checked** (`tests/test_tesserae.py`, 26 tests, 10 s). The regular tilings in boxes of 3
× 3 periods: the cells of the area `tile_size`$^2$ and the tiles regular of side $L$ to
$10^{-12}$, the composite cells of Table A.1 of unit area to $10^{-12}$, the joint fraction
of the polygons that of Table A.1 to $10^{-10}$ and against Monte Carlo ($3\cdot10^5$
points, within four standard errors), the joint of a triangle $3(2L + 2h_1)t/2$. The
distances to the sides of Voronoi and Laguerre cells against brute force over all the
images (and against the planar cells of `nacre`), their joint fractions exact on the
polygons against Monte Carlo; the radii of the discs and the areas of the Laguerre cells
correlated (0.70 at a dispersion of 0.5: their areas spread by 0.49, those of Voronoi cells
of the same germs by 0.24); for Poisson germs, the joints take 0.019961 ± 0.00007 of the
mat at $g = 0.01$ `tile_size` (four boxes of 400 cells) against $2g\sqrt\lambda = 0.02$.
The rule of mixtures: 92.22 % for the hexagons as printed, 90.69 and 91.51 % for the
triangles and the squares, 70.8 and 67.1 % at $t/\sqrt A = 0.01$, $E_1/E_2^0 = 25$; the
tiles' modulus without joints, the joints' with equal moduli. The fibres of every joint
normal to its side to $10^{-9}$ and in the plane of the mat, every joint of a regular
tiling in its image; the layers of a mat of a core, tiles, a perichondrium and the outside,
periodic or not, their implicit functions negative in their phase only; a box of two germs
(four joints, two of them between a tile and its own image) and of one square tile.

The FFT solver (`homogenize` with the labels and the orientations of the joints; tiles
$E_1 = 23.3$, joints $C_{33} = E_2^0 = 1$ along their fibres, $C_{11} = E_2^{90} = 1/30$,
no Poisson's effect, $G_{LT} = C_{44}$; the in-plane Young's moduli of a mat through the
box, five voxels across the joints, tolerance $10^{-6}$):

* square tiles, $t/\sqrt A = 0.026$ (2 × 2 tiles, 200 × 200 voxels, $G_{LT} = 1/2$): $E_y =
  10.533$, 0.979 times the rule (10.763), within $\delta = 2.8$ % (+0.5 % for the voxels);
  the columns 10.466; $E_x = E_y$ to $6\cdot10^{-4}$; between the bounds of Reuss and Voigt
  of the oriented phases (0.645 and 21.08). At $t/\sqrt A = 0.021$ and 0.056: 0.983 and
  0.946 times the rule ($\delta$ = 2.0 and 7.8 %);
* hexagonal tiles, $t/\sqrt A = 0.055$ (4 tiles, 93 × 107 voxels): $E_y = 4.99$ and 6.33 for
  $G_{LT} = 1/60$ and $1/2$, 0.574 and 0.729 times the rule (8.69), between the bounds (0.29
  to 19.2 and 0.47 to 19.3); $E_x$ and $E_y$ equal to 2.6 and 4.1 % (the staircase of the
  voxels on the oblique joints: the hexagonal tiling is isotropic in its plane). At
  $t/\sqrt A = 0.021$, 0.689 and 0.859 times the rule.

Beyond the tests: triangles at $t/\sqrt A = 0.056$ and 0.021, 0.081 and 0.120 times the rule
for $G_{LT} = 1/60$ (they slide along their straight joints), 0.692 and 0.821 for $G_{LT} =
1/2$. The template of a ray's tesserae (hexagons of 400 µm, joints of 20 µm, tiles of 35
GPa, joints of 1.5 and 0.05 GPa along and across their fibres, $G_{LT} = 0.025$ GPa): the
joints take 9.1 % of the mat, its in-plane moduli are 12.6 and 12.2 GPa, two thirds of the
rule (18.3 GPa), 31.8 GPa through it, and it shears out of its plane at 0.5 GPa.
