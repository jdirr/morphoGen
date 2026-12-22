# 160. Wood cells: layered walls wound at the microfibril angle (`wood_cells`)

**The material.** Wood is a cellular solid of long prismatic cells along the grain (L), the
tracheids of softwoods and the fibres of hardwoods, about 15 to 40 μm wide (Fratzl &
Weinkamer 2007; Eder et al. 2013). Their walls are fibre composites: cellulose microfibrils
about 2.5 nm thick in a matrix of hemicelluloses and lignin, wound around the cell at the
microfibril angle (MFA) $\mu$ with its axis (Fratzl & Weinkamer 2007; Dunlop & Fratzl 2010).
Between two cells the wall is a double wall: the compound middle lamella (the middle
lamella and the two primary walls; Bodig & Jayne 1982 after Malek & Gibson 2017), shared,
and on the side of each cell its secondary layers S1, S2 and S3. The S2 is by far the
thickest (0.3 to 4 μm, Eder et al. 2013), its MFA from 0 to about 45°; the fibrils of the S1
run at 70 to 90° to the axis (Fratzl & Weinkamer 2007, Figs. 4 and 5; Malek & Gibson 2017,
Table 3, $-70°$), those of the S3 at about 70° (Malek & Gibson 2017 after Bergander &
Salmén 2002). The fibrils of every cell wind as right-handed helices (Fratzl & Weinkamer
2007, Fig. 3). The MFA sets the axial stiffness: from 0 to 40° it falls by about an order of
magnitude while the extensibility rises as much (Fratzl & Weinkamer 2007, Fig. 28).

**The cells.** Prisms along `axis` over convex polygons of the transverse plane, radial
(R, its first axis) and tangential (T, the second). `rectangular`: radial files $a_T$ wide
of rectangles $a_R$ long radially, the tracheids of softwoods; file $j$ is shifted along R
by a fraction $u_j$ of its cells, at random or $u_j = j\,s$ (`file_shift` $s$: 0 aligns
the cells, 0.5 makes bricks). `hexagonal`: files of hexagons with flat tangential walls,
the cell of the even file $j$ between the radial bounds $b_i$ and $b_{i+1}$ having the
vertices $(b_i, t_j \mp a_T/3)$, $(m_i, t_j \mp 2a_T/3)$, $(b_{i+1}, t_j \mp a_T/3)$,
$m_i = (b_i + b_{i+1})/2$, $t_j$ the centre of the file; the odd files take the $m_i$ as their
flat walls and the $b_i$ as their tips. Any increasing bounds tile the plane this way, and
uniform bounds give the hexagons of Malek & Gibson (2017), regular for $a_T = \sqrt3\,a_R/2$
(the area of a cell is $a_Ra_T$ in both arrangements). Growth rings (`ring_width`) grade the
bounds as in `honeycomb` (§30): from the start of a ring the latewood share $\ell(x) =
\mathrm{clip}((x - 1 + \tfrac32 f)/(\tfrac12 f), 0, 1)$ ($x$ in rings, $f$ =
`latewood_fraction`) sets the radial size $a_R(1 + (\lambda_s - 1)\ell)$ of the next cell
and the thickness $t_k(1 + (\lambda_w - 1)\ell)$ of the S layers of a cell at its centre
($\lambda_s$ = `latewood_size`, $\lambda_w$ = `latewood_wall`; the middle lamella keeps its
thickness), the cells scaled to end on the ring boundary. A periodic box holds whole files
(an even number of them for hexagons) and whole rings or cells radially, their sizes
stretched to fit (`metadata`); a window around a box that is not periodic is two cells
wider on each side, the rings starting at a random phase.

**The layers.** For a convex cell of outward unit normals $n_e$ and support distances $h_e$
from its centroid $c$, the depth of a point $x$ inside it,
$$d(x) = \min_e\,\big(h_e - n_e\cdot(x - c)\big),$$
is its distance to the boundary of the cell, exactly, and the side $e$ that gives it is the
face of the point: the layers are cut at the bisectors of the corners. With the depths $r_1 =
m/2$, $r_2 = r_1 + t_1$, $r_3 = r_2 + t_2$, $r_4 = r_3 + t_3$ ($m$: the compound middle
lamella, $t_k$: the S layers of the cell), the point lies in the half of the middle lamella
of its cell for $d < r_1$, then in its S1, S2, S3, and in its lumen for $d \ge r_4$; a double
wall is $m + \sum_k(t_k + t'_k)$ thick. The cell of a point is the candidate of largest
depth among the nearest centroids (a k-d tree, the nearest periodic images; the containing
cell is the only one of positive depth, and the candidates are doubled until one is
found). The functions of the phases are $\varphi_0 = r_4 - d$ (lumen), $\varphi_1 = d - r_1$
(middle lamella, continuous across the boundary of two cells), $\varphi_k = \max(r_{k-1} - d,
d - r_k)$ for the S layers: negative in the phase, zero on its boundary, the distance along
the normal of the face to it (exact towards the cell boundary; near the corners of the
inner polygons, a lower bound). `contains`, `level_set_at` and the voxels compare the same
$d$ with the same depths: they agree point by point.

**The labels and their frames.** Each layer of each face of each cell is a label ($1 + 4E_c$
labels for a cell of $E_c$ sides: its lumen, then for each face its half of the middle
lamella, S1, S2, S3), whose frame turns the material of its phase. A face of outward normal
$n$ turns around the cell along $t = e_L\times n$, and the fibrils of its layer $k$ run along
$$f_k = \cos\mu_k\,e_L + \sin\mu_k\,e_L\times n,$$
in the plane of the wall at the angle $\mu_k$ to the axis: a right-handed helix for $\mu_k >
0$, the same formula in every cell. The frame of an S layer (rows: the axes of its material)
is $(n, f_k\times n, f_k)$, so that a `Material.hexagonal` (axis 3) is transversely isotropic
about the fibrils; that of the middle lamella $(e_L, n\times e_L, n)$, its axis 3 along the
normal (a hexagonal material is then isotropic in the plane of the wall, as the planar
random fibrils of the compound middle lamella, Malek & Gibson 2017). Across a double wall the
normals are opposite, $t' = -t$, and $f'_k = \cos\mu_k\,e_L - \sin\mu_k\,t$: in the frame of
the wall the two halves are mirrored, an angle-ply. `orientations` holds the Bunge angles of
the frames, which `homogenize(image, materials, grains=labels, orientations=...)` takes.

**Rays and vessels.** Ray bands (`ray_fraction`) replace `ray_width` whole files and run
radially across the box (Malek & Gibson 2017, bands of rectangular ray cells between the
fibres): in a periodic box $n = \mathrm{round}(\varphi_r N/w)$ bands of $w$ files among $N$,
at least one file of fibres between two of them (random gaps $g_i \ge 1$ of sum $N - nw$),
their share $nw/N$ exact; elsewhere a Poisson number, placed at random. Their cells are prisms
along R over the rectangles of the plane (L, T), `ray_cells` across a band and
`ray_cell_height` high (whole cells along L in a periodic box), in rows or staggered by half
a cell every other column, with the layers of the fibres times `ray_wall`, wound around R
($f = \cos\mu\,e_R + \sin\mu\,e_R\times n$). The fibre cells that the planes of a band cross
are cut by them (Sutherland & Hodgman 1974), which become faces of their cells: the walls
along a band are double walls of a fibre and a ray cell. Vessels (`vessel_fraction`) are
elliptic channels along the grain of diameters `vessel_size`, voids cut through the fibres
outside the rays (Malek & Gibson 2017 after Borrega et al. 2015), placed one after the other
at random without overlapping (two equal aligned ellipses overlap when their centres are
closer than 2 in the coordinates scaled by the semi-axes); in a periodic box
$\mathrm{round}(\varphi_v A/\pi ab)$ of them. Their function is the signed distance to the
ellipse, by the robust bisection of Eberly (2013), and they are cut out of the other phases
($\varphi_k \leftarrow \max(\varphi_k, -\varphi_v)$).

**Exact fractions.** The points of a convex cell deeper than $r$ form its inner parallel
polygon, the intersection of its half-planes moved inward by $r$; a layer between the depths
$r_k$ and $r_{k+1}$ takes $A(r_k) - A(r_{k+1})$. For a rectangle and for a regular hexagon
($d$ between flat walls, Steiner's formula $A(r) = A - pr + r^2\sum_i\cot(\theta_i/2)$):
$$A(r) = (a_R - 2r)(a_T - 2r), \qquad A(r) = \frac{\sqrt3}{2}(d - 2r)^2;$$
the other cells (stretched or graded hexagons, cells cut by rays, cells cut by the box of a
domain that is not periodic) are clipped exactly. The ray cells are rectangles of $(w - 2r)(h -
2r)$, the vessels polygons of 4096 sides of their area. `phase_fractions` sums them: the
volume of the fibres is their area times the length of the box along L, that of the rays
their area in the plane (L, T) times its length along R. The relative density is $1 -
\varphi_0 - \varphi_v$.

**The axial stiffness.** The structure is invariant along L and the problem periodic: the
fluctuation of the displacement does not depend on the coordinate along L, so that the axial
strain $\varepsilon_{LL} = E_{LL}$ is uniform and the walls can neither bend along L nor
twist ($\kappa_{LL} = \kappa_{Lt} = 0$). Loaded along the grain, each wall is a laminate
stretched in its plane, in plane stress (its faces are free, the stresses on the planes of a
flat wall vanish through its thickness). The plane-stress stiffness of a layer of fibre axis
$f$ in the frame (L, $t$) of its wall is that of a transversely isotropic ply turned by
$\mu$ (Jones 1999):
$$\bar Q_{11} = Q_{11}c^4 + 2(Q_{12} + 2Q_{66})s^2c^2 + Q_{22}s^4,\quad
\bar Q_{22} = Q_{11}s^4 + 2(Q_{12} + 2Q_{66})s^2c^2 + Q_{22}c^4,$$
$$\bar Q_{12} = (Q_{11} + Q_{22} - 4Q_{66})s^2c^2 + Q_{12}(s^4 + c^4),$$
$c = \cos\mu$, $s = \sin\mu$, $Q_{11} = E_f/(1 - \nu_{ft}\nu_{tf})$, $Q_{22} = E_t/(1 -
\nu_{ft}\nu_{tf})$, $Q_{12} = \nu_{ft}Q_{22}$, $Q_{66} = G_{ft}$; $\bar Q_{16}$ and $\bar
Q_{26}$ are odd in $\mu$. (`reduced_stiffness` computes $\bar Q$ for any material: its
stiffness turned by the frame of the label, the compliance restricted to the strains in the
plane of the wall, inverted.) Over a double wall, $A = \sum_k t_k\bar Q_k$: the mirrored
halves cancel $A_{16}$ and $A_{26}$, and their coupling of extension and twist ($B_{16}$,
$B_{26}$) is resisted, the walls not twisting. All the walls then contract freely across
($N_{tt} = 0$) by the same $\varepsilon_{tt} = -(A_{12}/A_{22})\,\varepsilon_{LL}$ when they
have the same layers, a uniform contraction of the section, compatible at the junctions;
they work in parallel. With $\bar A = \sum_k\varphi_k\bar Q_k(\mu_k)$ over the phases of the
walls ($\varphi_k$: their volume fractions; the components 11, 12 and 22, even in $\mu$),
$$E_L = \bar A_{11} - \frac{\bar A_{12}^2}{\bar A_{22}}.$$
Isotropic walls of one material give $E_L = \varphi E_s$ exactly (the result of §30). The
approximation is that of the junctions, a fraction $O(t/d)$ of the walls where the frames of
two walls meet and the stress is not plane. An isolated fibre free to twist (all its layers
winding the same way: a uniform shear of its walls) has $E_L = 1/(\bar A^{-1})_{11}$ with the
couplings $\bar A_{16}$, $\bar A_{26}$ of its layers, softer at intermediate angles: the
difference between single fibres free to twist and fibres in a tissue that restrains them
(Eder et al. 2013 after Salmén & de Ruvo 1985; Pagano et al. 1968). `axial_modulus` gives
both (`twist`: `restrained` or `free`), from the exact fractions of a realization or of the
unit cell of uniform cells.

**Checked.** (i) The fractions of the layers of rectangles and regular hexagons against the
closed forms above (to $10^{-14}$), those of realizations in periodic boxes of whole cells
against them (to $10^{-12}$), and the exact fractions of realizations with growth rings, rays
and vessels (periodic or not) against the phases of 400 000 points drawn at random, within
4.5 standard deviations of the binomial estimator. (ii) The relative density of the
hexagonal fibres of balsa (Malek & Gibson 2017, Table 6: double walls $t = 0.9$ μm, lumens
regular hexagons of side $l$, the free length of the walls; our cells $\sqrt3\,l + t$ between
flat walls), $1 - (l/(l + t/\sqrt3))^2$: 0.273, 0.217, 0.153, 0.118, 0.096, 0.050 and 0.034
for $l$ = 3, 4, 6, 8, 10, 20 and 30 μm, the values printed to two decimals (0.27, 0.22, 0.15,
0.12, 0.10, 0.05, 0.03). (iii) The axial modulus by the FFT solver (§12) against the closed
form, the layers transversely isotropic (those of Malek & Gibson 2017, Table 5, at a
moisture content of 6 %, their two transverse moduli and their two longitudinal shear moduli
averaged; compound middle lamella isotropic, 7.08 GPa): square cells aligned with the voxels,
one cell in a periodic box, each layer whole voxels thick (on each side of a wall, half the
middle lamella 1 voxel, S1 1, S2 3, S3 1; the fractions of the voxels are then exact):

| $\mu$ (S2) | 0° | 10° | 20° | 30° | 40° | 50° |
|---|---|---|---|---|---|---|
| $t/d = 0.2$ (60 voxels), FFT / closed form | 0.9999 | 0.9990 | 0.9967 | 0.9937 | 0.9923 | 0.9950 |
| $t/d = 0.1$ (120 voxels), FFT / closed form | 1.0000 | 0.9996 | 0.9986 | 0.9972 | 0.9964 | 0.9977 |

The difference halves with $t/d$: that of the junctions. Isotropic walls (hexagons, layers of
one isotropic material, $\mu = 25°$): $E_L = \varphi E_s$ to $10^{-15}$. Regular hexagons with
layered walls ($t/d = 0.2$, $\mu = 30°$; the closed form with the fractions of the voxels):
0.969, 0.977 and 0.982 for 6, 9 and 12 voxels across each half wall, the staircase of the inclined
layers converging slowly. The `wood_cells` template (latewood, $t/d$ about 0.47 radially, $\mu
= 10°$): 26.54 GPa by FFT, 26.54 GPa in closed form. (iv) The orientations of the labels:
for every S layer, $f\cdot n = 0$, $f\cdot a = \cos\mu_k$ and $f\cdot(a\times n) = \sin\mu_k$
($a$: the axis of the cell, $e_L$ for the fibres, $e_R$ for the ray cells), the first axis of
the frame along $n$, the axis of the middle lamella along $n$, to $10^{-12}$ through the Bunge
angles; across the double walls of two fibres, opposite normals, the same angle to the grain
and opposite components along the tangent. (v) The point queries against the voxels (phases,
labels, the signs of the functions of the phases, their values on grids), and the round trips
of the configurations and of the realizations (JSON), periodic or not.

**The fall with the MFA (a comparison).** The closed form for the default spruce earlywood
(squares of 30 μm, compound middle lamella 0.26 μm, S1 0.16, S2 1.5, S3 0.12 μm: relative
density 0.238), the S2 at $\mu$, with the dry layers above, and with their transverse and
shear moduli softened as by water ($E_t = 3$, $G_{ft} = 1$ GPa, $\nu_{tt} = 0.4$; middle
lamella 3 GPa), the axial moduli unchanged (the cellulose is almost unaffected by water,
Eder et al. 2013):

| $\mu$ | 0° | 5° | 10° | 20° | 30° | 40° | 50° |
|---|---|---|---|---|---|---|---|
| tissue, dry (GPa) | 11.47 | 11.29 | 10.77 | 8.70 | 5.85 | 3.51 | 2.31 |
| tissue, wet (GPa) | 11.23 | 11.04 | 10.45 | 7.97 | 4.55 | 2.05 | 0.98 |
| wall of a tissue, dry (GPa, $E_L/\rho$) | 48.1 | 47.4 | 45.2 | 36.5 | 24.5 | 14.7 | 9.7 |
| single fibre free to twist, wet (GPa, per wall area) | 47.1 | 39.0 | 25.9 | 11.3 | 6.1 | 4.1 | 3.2 |

The measured spruce (Fratzl & Weinkamer 2007, Fig. 28, after Reiterer et al. 1999; the
moisture of the specimens is not stated there) goes from about 14 GPa at 5° to about 1 GPa at
50°, a factor of about 14: the dry estimate falls by a factor of 4.9, the softened one by 11
(11.0 to 0.98 GPa), the steep fall at large angles coming from the matrix, which carries the
shear between the fibrils (Eder et al. 2013, the stiffness of wet fibres of large MFA falling
most). Single fibres (Eder et al. 2013, Fig. 2): about 20 to 38 GPa at 5 to 10°, 1 to 5 GPa at
40 to 45°, against 39 to 26 and 4.1 to 3.5 GPa for the wet fibres free to twist; wood strips,
stresses on the wall area (Cave & Hutt 1969 in Eder et al. 2013): about 40 to 55 GPa at 10 to
15°, about 10 GPa near 38°, against 45 to 41 and about 16 GPa for the dry walls of the tissue,
stiffer than the free fibres at intermediate angles (by a factor of 1.7 at 20°, dry). These
comparisons are documented, not tight tests: the tests check the monotonic fall, its ratio
between 5 and 50° (4 to 6 dry, 9 to 14 wet), the softened modulus at 5 and 50° (9 to 14 and
0.7 to 1.4 GPa) and the wet single fibres per wall area at 10 and 45° (20 to 40 and 1 to 5
GPa).
