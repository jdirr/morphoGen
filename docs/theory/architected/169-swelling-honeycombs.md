# 169. Swelling honeycombs: the hygroscopic keels of ice plant seed capsules (`models.swelling`)

**The structure.** The seed capsule of the ice plant *Delosperma nakurense* keeps its seeds
in five chambers under five valves, which unfold outwards and backwards over about 150 degrees
within minutes of wetting (Harrington et al. 2011). Each valve is moved by a hygroscopic keel,
a tissue of cells running along the keel (Z), hexagonal to elliptical in section, collapsed
along their short axis Y when dry. Their walls are lignified and lined by a cellulosic inner
layer (CIL) that fills the lumens and absorbs large amounts of water, in thin lamellae parallel
to the long axis X; on drying, the CIL retracts towards the walls and stays attached to them.
The cells are 84.4 × 24.4 µm when wet and 77.2 × 5.9 µm when dry (X × Y, means of 129 and 110
cells, Harrington et al. 2011, Table 1): they open about fourfold along Y (4.15) and barely
along X (1.09), their sections grow 3.75 times and their perimeters 1.19 times; when wet, the
cells attached to the backing of the valve are 20 % lower along Y than those near the ridge of
the keel. Without the CIL, removed by a cellulase, the wet cells relax (Y lower, X longer) and
no longer close on drying (Table 2). For walls of an isotropic material, the honeycomb of
Gibson & Ashby (1997) makes the dry keel about 5,500 times stiffer along X than along Y and
the wet keel about 30 times (their Eq. 1): the CIL opens the cells along their compliant axis.
Guiducci et al. (2014) model the keel as a diamond honeycomb whose cells are pressurized by
the swollen CIL (up to 95 % water): walls 41 mm long and 3 mm thick meeting at 28 degrees, of
1 GPa and $\nu = 0.3$ (moist cell walls). Its cells open by bending until their walls meet at
right angles, then the walls stretch (from about $p/E = 0.002$); the strains scale with $p/E$.
Guiducci et al. (2015) design actuating honeycombs of nonconvex cells (the L and T tiles of
four squares), whose inflation with walls of fixed lengths ends at the cyclic polygon of their
walls, and recall that the keels reach directional strains of up to 300 %. The articles give
the cells, closed forms of their geometry and finite element results; the model draws the
honeycomb exactly and checks the closed forms, the FFT solver its moduli and its swelling.

**The model.** In the section, whose axes $u$ and $v$ are the two others than `axis` in
increasing order, the cells are the hexagons of Gibson & Ashby (1997): walls of length $h$
(`length_ratio` times `wall_length`) along $u$ and inclined walls of length $l$
(`wall_length`) at $\theta$ (`angle`) from $v$, so that a cell spans $X = h + 2l\sin\theta$
along $u$ and $Y = 2l\cos\theta$ along $v$ (the X, Y and $\alpha$ of Harrington et al., Fig.
3i). Negative angles give re-entrant cells; $h = 0$ the diamond honeycomb of Guiducci et al.
(2014), whose honeycomb angle (between the two walls of a joint) is $180 - 2\theta$ degrees:
$\theta = 76$ degrees for their 28. The columns of cells are $a = h + l\sin\theta$ apart along
$u$; the cell $(j, k)$, $j + k$ even, is centred at $u_0 + ja$, its side vertices at the height
$v_k$, its top and bottom walls at $v_{k\pm1}$. The lattice is translated at random ($u_0$
uniform over $2a$, the heights over one row). A periodic box holds whole periods, $2a$ by
$2l\cos\theta$ (`SwellingHoneycomb.period`): $M = 2\,\mathrm{round}(L_u/2a)$ columns and $N =
2\,\mathrm{round}(L_v/2l\cos\theta)$ rows, the lattice stretched to fit (the walls of the
realization in its statistics). With `gradient` $g$, the height of the cells varies along $v$
as $p(t) = 1 + g(2t - 1)$, $t$ from 0 to 1 across the box and constant beyond its faces: the
heights $v_k$ solve $H(v_k) = k + \varphi$ with $H(v) = \int dv/(l\cos\theta\,p)$, in closed form
($\int_0^t dx/p = [\ln(1 + g(2t-1)) - \ln(1-g)]/2g$), normalized to $N$ rows over a periodic box.
$g = 1/9$ makes the cells at the lower face 20 % lower than at the upper face, the keel from its
backing to its ridge; in a periodic box, the low and high ends meet across the face.

A point of the section lies in the strip between two heights $v_k \le v < v_{k+1}$, where the
cells of parity $k$ (their upper halves) are $h/2 + l\sin\theta\,(1-\tau)$ wide on either side
of their axes and those of parity $k+1$ (their lower halves) fill the rest ($\tau$ the height in
the strip): its cell follows. Its distance $d$ to the boundary of its cell is exact: the cell
is symmetric about its axis, so that $d$ is the smallest distance to the two half walls $h$ and
to the two inclined walls of the side of the point. The walls (phase 1) are $d < t/2$
(`wall_thickness` $t$), the swelling layer (phase 2) $t/2 \le d < t/2 + w$ (`lining` $w$), the
void of the lumen (phase 0) beyond; with `fill`, the layer fills the lumens (no void). The
implicit functions are distances: $d - t/2$ for the walls, $\max(t/2 - d,\ d - t/2 - w)$ for the
layer and $t/2 + w - d$ for the void. Each cell is a label, its walls cut along their mid-lines.

**Exact fractions.** In a cell $P$, the walls take $P$ less its inner parallel set $P_{-t/2} =
\{d > t/2\}$, the layer $P_{-t/2}$ less $P_{-t/2-w}$. A convex cell ($\theta \ge 0$) has a
hexagon for its inner parallel set at $r$, the cell cut by the half-planes of its walls moved
inward by $r$, and by the faces of a box that is not periodic (the clipping of Sutherland and
Hodgman, exact). A re-entrant cell has reflex vertices, whose parallel sets are arcs: its area
is the integral along $v$ of its chords $(U - a(v), U + a(v))$, $a(v)$ where the stadiums of
radius $r$ of the two inclined walls of its side begin (0 within $r$ of its top and bottom
walls), by 24 Gauss points after the substitution $v = \bar v - \delta\cos\phi$ in each piece
between the critical heights: the ends of the walls and of their parallels at $r$, and where
the chords vanish or reach the faces of the box (the roots of functions monotonous between the
former). Whole cells tile a periodic box: the fractions are the sums over its rows of $M/2$
times the parts of a cell.

**Closed forms.** Thin walls bending as beams give the in-plane moduli (Gibson & Ashby 1997,
section 4.3; $r = h/l$, $E_s$ the modulus of the walls; `gibson_ashby`),

$$\frac{E_u}{E_s} = \left(\frac tl\right)^3\frac{r + \sin\theta}{\cos^3\theta},\quad \frac{E_v}{E_s} = \left(\frac tl\right)^3\frac{\cos\theta}{(r + \sin\theta)\sin^2\theta},\quad \nu_{uv} = \frac{(r + \sin\theta)\sin\theta}{\cos^2\theta},\quad \nu_{vu} = \frac{\cos^2\theta}{(r + \sin\theta)\sin\theta},$$

and $G_{uv}/E_s = (t/l)^3(r + \sin\theta)/(r^2(1 + 2r)\cos\theta)$: their ratio is Eq. 1 of
Harrington et al. (`stiffness_anisotropy`),

$$\frac{E_x}{E_y} = \frac{(h/l + \sin\alpha)^2\sin^2\alpha}{\cos^4\alpha}.$$

The hexagon of lengths $X$, $Y$ and ratio $r$ has $\cos(\theta + \arctan q) = qr/2\sqrt{1 + q^2}$,
$q = Y/X$ (`cell_from_extents`); `cell_for_anisotropy` finds the $r$ of an aspect whose Eq. 1 has
a given value. Inflated with walls of fixed lengths, its joints turning, a polygon ends as its
cyclic polygon, its vertices on a circle, the polygon of its sides of the largest area
(Guiducci et al. 2015, after Legendre and Brewster): its radius solves (`cyclic_polygon`)

$$\sum_{i=1}^n \arcsin\frac{l_i}{2R} = \pi$$

(their Eq. 1) when its centre lies inside, $\sum_{i\ne m}\arcsin(l_i/2R) = \arcsin(l_m/2R)$ for
its longest side $l_m$ otherwise; its area is $\sum_i (l_i/2)\sqrt{R^2 - l_i^2/4}$, the triangle
of the longest side counted negative in the second case. A cell of the honeycomb, of sides $h$,
$l$, $l$, $h$, $l$, $l$, is cyclic when $(h/2)^2 + (l\cos\theta^*)^2 = (h/2 + l\sin\theta^*)^2$:

$$\sin\theta^* = \frac{\sqrt{r^2 + 8} - r}{4},\qquad \varepsilon_u = \frac{r + \sin\theta^*}{r + \sin\theta} - 1,\qquad \varepsilon_v = \frac{\cos\theta^*}{\cos\theta} - 1$$

(`inflation_limit`): the largest strains and growth of cells whose walls do not stretch. The
diamond honeycomb ($r = 0$) ends with square cells, the limit of the eigenstrains of the Born
lattice of Guiducci et al. (2014, Eq. 3.6, `born_eigenstrains`),

$$\varepsilon_x = (1 + \varepsilon_r)\frac{\cos(\alpha_r/2)}{\cos(\alpha_0/2)} - 1,\qquad \varepsilon_y = (1 + \varepsilon_r)\frac{\sin(\alpha_r/2)}{\sin(\alpha_0/2)} - 1,$$

at $\alpha_r = 90$ degrees and $\varepsilon_r = 0$; their Poisson's ratio $\nu_{21} =
\tan^2(\alpha_p/2)$ (Eq. 3.8) is the $\nu_{vu}$ of Gibson and Ashby for $h = 0$. Then the walls
of the square cells stretch: the Laplace law $\sigma_L = pR/T$ with $R = (l/\sqrt2)(1 +
\varepsilon_L)$, $T = (t/2)(1 + \varepsilon_T)$ and, $\sigma_T = 0$ in plane stress,
$\varepsilon_T = -\nu\varepsilon_L$, gives (Eq. 3.2; the article prints $l$ for 1 and $1 +
\nu\varepsilon_L$, which does not diverge)

$$E\varepsilon_L = \sqrt2\,p\,\frac lt\,\frac{1 + \varepsilon_L}{1 - \nu\varepsilon_L},$$

the smaller root of $\nu\varepsilon^2 - (1 - a)\varepsilon + a = 0$, $a = \sqrt2\,pl/Et$
(`laplace_wall_strain`): its roots merge at $a_c = 1 + 2\nu - 2\sqrt{\nu(1 + \nu)}$, the
pressure $p_c = a_cEt/\sqrt2\,l$ beyond which the walls find no equilibrium
(`laplace_divergence`; none for $\nu = 0$). A swelling layer filling the cells makes a
composite of two phases, whose effective swelling follows from its compliance $S$ by Levin's
relation (Levin 1967, §110; `levin_expansion`):
$\alpha = \langle\alpha\rangle + (S - \langle S\rangle)(S_1 - S_2)^{-1}(\alpha_1 - \alpha_2)$.

**Checked** (`tests/test_swelling_honeycomb.py`, 22 tests, 4 s, and one slow test, 45 s).
Eq. 1 is the ratio of the moduli of Gibson and Ashby (to $10^{-12}$), their Poisson's ratios
reciprocal; regular hexagons are isotropic, $2.309(t/l)^3E_s$ and $0.577(t/l)^3E_s$ in shear,
$\nu = 1$. Table 1: the ratios 1.093, 1.193 and 3.745 of the means (printed 1.09, 1.19 and
3.75), and 4.14 for Y, which the printed 4.15 meets within the rounding of the means; the aspects
0.289 and 0.0764. The article gives neither $h/l$ nor $\alpha$: at these aspects, Eq. 1 is 5,500
for $h/l = 5.821$ at 72.81 degrees (walls of 58.12 and 9.98 µm) and 30 for $h/l = 3.764$ at
42.36 degrees (62.15 and 16.51 µm). Between these cells, the long walls grow by 7 % (X by 9 %),
the inclined walls by 65 %; inflated with walls of fixed lengths, the dry hexagon would end as
its cyclic hexagon, 2.949 times larger (measured: 3.75) and 11.7 % narrower (measured: 9 %
wider): the walls of the keel stretch as its cells open. Guiducci et al. (2014): $p_c$ = 24.82
MPa for $E$ = 1 GPa, $l/t$ = 10 and $\nu$ = 0.3, the wall strain 0.737 at 30 MPa for $\nu = 0$
(their Fig. 3f: about 0.74, and a divergence near 25 MPa), 1.082 at the divergence; the
eigenstrains of the honeycomb angle opened from 28 to 90 degrees $-0.2712$ and $+1.9229$, an
area $1/\sin 28°$ = 2.130 times larger, those of the cyclic diamond cells ($\theta = 76$
degrees, $\theta^* = 45$ degrees); $\nu_{21}$ = 0.0622 at 28 degrees, 1 at 90. Guiducci et al.
(2015): the T tile of four squares of side $l$ as a hexagon $l, l, 3l, l, l, 3l$ (three-fold
nodes) ends as a cyclic hexagon of radius $(3 + \sqrt{17})l/4$ = 1.7808$l$ and area
6.2976$l^2$, 57.4 % larger than the tile, as a rectangle $2l \times 3l$ (four-fold nodes) of
radius $\sqrt{13}l/2$, 50 % larger: the hexagon encloses more, as the article states; regular
polygons, and an obtuse triangle (its centre outside) its own cyclic polygon (Heron's area);
the cells of the honeycomb at $\theta^*$ are the cyclic hexagons of their walls (to
$10^{-12}$).

The lattice: 24 cells in a periodic box of $3 \times 4$ periods, whose fractions are those of
the theory to $10^{-12}$; boxes of 2.7 by 4.2 periods stretch it to 6 columns and 8 rows. The
exact fractions of six realizations (periodic or not; convex, re-entrant at $-25$ degrees,
diamond cells filled, rectangular cells along $x$; gradients of 0.1 and $-0.3$) against
$3\cdot10^5$ random points within 4.5 standard errors. The inner parallel sets: those of convex
cells by the clipped hexagons and by the integral of the chords agree to $10^{-12}$; those of
re-entrant cells meet $A - rL + r^2(\sum_{\rm convex}\cot(\phi_i/2) - \sum_{\rm reflex}(\phi_j -
\pi)/2)$ ($\phi$ the interior angles, $L$ the perimeter; exact while the set keeps all its
edges) to $10^{-12}$, and their parts on either side of a line add up to the whole to
$10^{-12}$. The gradient $g = 1/9$ in a box 60 high (about 40 cells): the rows near the lower
face 0.825 times as high as near the upper face (the profile there: 0.824), their mean height
$2l\cos\theta$ within 1 %; in a periodic box an even number of rows, the highest 1.24 times the
lowest ($(1 + g)/(1 - g)$ = 1.25). No seam: the points at $10^{-9}$ on either side of the faces
of a periodic box lie in the same cell. The voxels, the labels and the implicit functions agree
with the point queries, the functions of slope 1 at most.

The FFT solver (`homogenize`; walls of 4 voxels): regular hexagons at $t/l = 0.2$, the lumens
void and the walls of $\nu = 0$, give 0.905 and 0.900 of the modulus of Gibson and Ashby along
$x$ and $y$; at $t/l$ = 0.2, 0.1 and 0.05, the Poisson's ratio rises to their 1 (0.86, 0.96,
0.99) and the moduli stay between 0.86 and 0.91 of theirs (the slow test). With 8 voxels
across the walls the moduli are 0.865, 0.925 and 0.919 of theirs; at $t/l = 0.1$, 0.67, 0.82,
0.865, 0.90 and 0.925 with 2, 3, 4, 6 and 8 voxels, the inclined walls drawn in steps of voxels
being too compliant on coarse grids. The empty wet keel cells ($h/l = 3.764$ at 42.36
degrees): $E_1/E_2$ = 26.1 and 29.1 at $t/l$ = 0.1 and 0.05, against the 30 of Eq. 1. Filled
by a layer of 0.01 times the modulus of the walls and $\nu = 0.45$ swelling by a unit strain
($h/l = 3.76$ at 42.4 degrees, $t/l = 0.2$): the effective swelling of the FFT solver is Levin's
relation of its own compliance to $5\cdot10^{-13}$ (uniform strains are admissible in the
discrete problem), $-0.140$ along $x$, 1.935 along $y$ and 0.079 along $z$.

**Beyond the tests.** The template `swelling_honeycomb` (the wet keel cells above, 84.4 × 24.4
µm, walls taken 2 µm thick, $t/l = 0.12$, the CIL filling them; walls of 1 GPa and 0.3, the
CIL of 10 MPa and 0.45 swelling by a unit strain; one period, four cells, voxels of 0.5 µm; 5
s): $E$ = 69.7 MPa along $x$, 26.0 MPa along $y$ and 114 MPa along $z$, and the swelling strains
$-0.117$, 2.17 and 0.121: the walls turn the isotropic swelling of the CIL into an opening of
the cells across their long axis, twice the free swelling of the CIL, while the cells shorten
slightly along it; Levin's relation of the stiffness gives the same strains to $2\cdot10^{-12}$
(at a tolerance of $10^{-10}$). Empty, these cells are 24.9 times stiffer along $x$ than along
$y$ (17.3 and 0.695 MPa; Gibson and Ashby: 19.6 and 0.652 MPa, Eq. 1: 30); the CIL brings the
ratio to 2.7.

The shape of the cells sets the anisotropy of the swelling ($t/l = 0.1$, walls of $\nu = 0.3$,
the CIL 0.01 times as stiff as the walls and of $\nu = 0.45$): the wet cells swell by
$-0.082$, 2.19 and 0.142, the dry cells of Eq. 1 ($h/l = 5.821$ at 72.81 degrees) by 0.035,
2.05 and 0.052; with a CIL 0.001 times as stiff, by $-0.347$, 2.21, 0.019 and $-0.021$, 2.08,
0.006: across their long axis about twice the free swelling in both, along it about the
contraction that the Poisson's ratio $\nu_{vu}$ of Gibson and Ashby gives (0.18 for the wet
cells: $-0.40$; 0.013 for the dry ones: $-0.03$). A lining $0.1l$ thick around a void swells
the wet cells by only 0.20 across their long axis: the layer swells into the lumen instead of
pressing on the walls; in the flat dry cells, which it nearly fills, by 1.37. For the empty
dry cells (walls of $\nu = 0.3$), the FFT solver gives $E_1/E_2$ = 1,326 and 3,675 at $t/l$ =
0.1 and 0.05 (Eq. 1: 5,500; the wet cells 25.9 and 29.0): their walls, 17 degrees from $x$,
stretch rather than bend along it ($E_1$ 0.52 and 0.92 of Gibson and Ashby) and their thick
nodes stiffen them across it ($E_2$ 2.2 and 1.4 times theirs). The model is linear: its swelling strains are proportional to the free swelling of the
layer, whereas the keel cells open fourfold (Table 1); such strains, the opening of the
pressurized cells by bending and the divergence of the Laplace law need finite strains (the
loading paths of the nonlinear solvers) and are not reproduced.
