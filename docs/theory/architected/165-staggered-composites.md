# 165. Staggered composites: the tension-shear chain of nacre and of the mineralized collagen fibril (`models.staggered`)

**The structure.** Stiff tablets or platelets staggered in rows and bonded by thin layers of a
compliant matrix carry a tensile load along their length by the shear of the matrix between the
rows: the tension-shear chain. Nacre is made of polygonal aragonite tablets about 5 to 8 µm
wide and 0.5 µm thick held together by 20 to 30 nm of organic layers; the tablets of gastropods
such as the abalone are arranged in columns (columnar nacre), those of bivalves such as mussels
and oysters more at random (sheet nacre) (Espinosa et al. 2009, section 2.2). Barthelat, Yin &
Buehler (2016) give tablets 0.2 to 1 µm thick and 5 to 10 µm wide, interfaces 20 to 40 nm
thick, and shells at least 95 % mineral by volume. In the mineralized collagen fibril, collagen
molecules about 300 nm long and 1.5 nm thick (Buehler et al. 2008, section 3.2) are staggered
by the D-period of 67 nm, which splits the fibril into gap zones of about 40 nm and overlap
zones of about 27 nm (their Fig. 44, after Landis et al.); mineral crystals of about 28 × 1.4
nm fill the gap zones (section 3.6.2). The mineral platelets themselves form a staggered array
in the collagen: the model of Jäger and Fratzl as given by Fratzl & Weinkamer (2007, section
5.3). Abid, Mirkhalaf & Barthelat (2018) study the arrangements of such tablets and the effect
of their positional disorder with a discrete model of one degree of freedom per tablet.

**The model.** Rows of tablets along x (the load) of mean length $L$ and thickness $t$,
stacked along y with matrix interfaces of thickness $t_i$ between them ($\phi = t/(t + t_i)$),
an end gap $g$ of matrix between the tablets of a row (pitch $P = L + g$), a plane lattice
extruded along z. The nodes of row $j$ lie at

$$x_{i,j} = d_j + iP + \Delta x_{i,j}$$

(Abid et al., Eq. 19; $d_j$ the offset of the row); the cell of node $i$ spans from the
midpoint of the node and the previous one to the midpoint of the node and the next, of length
$(x_{i+1,j} - x_{i-1,j})/2$ (their Eq. 20), and the tablet is the cell less $g/2$ at each end.
Arrangements:

* `running_bond`: offsets 0 and $P/2$ on alternate rows ($\kappa = 1/2$);
* `columnar`: offsets 0 and $(1 - \kappa)P$, the tablet ends aligned in columns (Abid et al.
  take $\kappa = 1/4$);
* `stepped`: each row shifted by $\kappa P$ from the previous one. With $\kappa = 0.2$ and
  $g = 0.12P$ it is the Hodge-Petruska array of collagen: molecules of $0.88P$ in a pitch of
  $5D$, so that each D-period holds a gap zone of $0.6D$ (one molecule in five missing) and an
  overlap zone of $0.4D$, the 40 and 27 nm of $D = 67$ nm;
* `sheet`: offsets uniform at random, independent from row to row (Abid et al.: $d_j$ uniform
  over a pitch).

`disorder` is $\Delta\rho/\bar\rho$: the nodes move by independent Gaussian displacements of
standard deviation $\sqrt2\,\Delta\rho\,t$, so that the aspect ratios $\rho = \ell/t$ of the
tablets spread by $\Delta\rho$ (Eq. 22: the length of a cell is half the difference of two
nodes). The truncation: the two nodes that bound a tablet no longer than its end gap are
drawn again until there is none; every tablet then overlaps at least one tablet of each
neighbouring row (the gaps of a row are $g$ long). Abid et al. crop the normal law at $\rho >
0$ and keep $\Delta\rho/\bar\rho \le 0.125$, where the cropping makes no difference. A
periodic box holds whole tablets along each row and whole periods of the arrangement across
the rows (an even number of rows for the running bond and the columnar stack, a multiple of
the rows that repeat the steps), the pitch and the gaps stretched by one factor and the
thicknesses by another, the first row from the lower face of the box (on the faces of the
voxels when the thicknesses are whole numbers of voxels), the nodes from a random origin; a
box that is not periodic is a window cut from a larger arrangement. `fill_gaps` makes the end
gaps a phase 2 (the mineral of the gap zones of collagen). In 3D (`dimension: 3`) the tablets
are `tablet_width` wide along z and the lines of tablets lie on a rectangular lattice of the
section, the matrix $t_i$ thick between them in both directions, each line with its own offset
(the running bond and the columnar stack on a checkerboard, the steps $(j + k)\kappa P$, the
sheet at random). Phases: 0 the matrix, 1 the tablets, 2 the fillers; each tablet is a label,
then the matrix and each filler. `regular_cell()` gives the smallest periodic box of a regular
arrangement, aligned on the voxels.

The model differs from `nacre`, which stacks layers of tablets whose cells tile each layer
(Voronoi polygons, or bricks each over four) as a geometry: here the tablets form the
tension-shear chain along one axis, in the arrangements and with the disorder of Abid et al.,
and each periodic realization gives its statistics and its shear-lag modulus.

**Exact geometry and fractions.** A point belongs to the row of its period along y, and to the
cell of that row that holds it along x (the starts of the cells of all the rows sorted in one
array, one search for all the points). The signed distance to the tablets is exact: in a
tablet, its distance to the faces and (with gaps) to the ends; outside, the least distance to
the tablets of the cells over the point in the rows around it, the rows within $\sqrt{(g/2)^2 +
(t_i/2)^2}$ (the farthest a point lies from the tablet of its own cell) or within the reach of
the query. With fillers, the bands of the rows are continuous: the matrix is $-s$ ($s$ the
signed distance to the band of the row), the tablets $\max(s, -d)$, the fillers $\max(s, d)$
($d$ the signed distance along x inside the tablet of the cell). The tablets of a periodic row
take its length less one gap per tablet whatever the disorder (the lengths of the cells add up
to the period), so that the fractions are exact for every realization:

$$\varphi_{\rm tablets} = \phi\left(1 - \frac gP\right), \qquad \varphi_{\rm fillers} = \phi\,\frac gP$$

(times $w/(w + t_i)$ in 3D), and the mean aspect ratio is $L/t$ exactly.

**The statistics of a realization (Abid et al., Eqs. 20 to 22).** The aspect ratio of a
tablet is its length over its thickness; its overlap ratio is its overlap with the tablet of
the row above on the side of the short nominal overlap (the left one at $\kappa = 1/2$),
signed, plus the end gap, over the length of its cell. Eq. 21 as printed, $(x_{i+1,j} -
x_{i,j+1})/(x_{i+1,j} - x_{i-1,j})$, a difference of two nodes over twice the cell, gives
$\kappa/2$ on the rows of offset zero. The overlap of a tablet is half the difference of two
pairs of nodes, so that its standard deviation is, to first order,

$$\Delta\kappa = \sqrt2\,\frac{\Delta\rho}{\bar\rho}\left(1 - \frac{\kappa(1-\kappa)}2\right)^{1/2}$$

(the length of the cell in the denominator shares a node with the overlap).

**The modulus of rigid tablets (Abid et al. 2018, Eqs. 1 to 9).** With rigid tablets and
interfaces in pure shear (modulus $G$), the stress is $\sigma = \phi\kappa\rho\tau_1$ and the
strain $\varepsilon = (1/\rho)((1-\phi)/\phi)(\gamma_1 + \gamma_2)$ (their Eqs. 1 and 4, $\kappa
\tau_1 = (1 - \kappa)\tau_2$), so that

$$E = \frac{\phi^2}{1 - \phi}\,\kappa(1-\kappa)\rho^2 G, \qquad \frac E{E_0} = 4\kappa(1 -
\kappa), \qquad \frac{\sigma_y}{\sigma_0} = 2\kappa$$

(Eqs. 8 and 9; $E_0$ and $\sigma_0$ those of the running bond, the short overlap yielding
first). With end gaps a tablet overlaps the row above by $\ell_1 = \kappa P - g$ and $\ell_2 =
(1 - \kappa)P - g$, and per unit width

* running bond, columnar: the two overlaps in series, $E = G P\ell_1\ell_2/(t_i(t + t_i)(\ell_1
  + \ell_2))$, and $\sigma_y/\sigma_0 = (\kappa P - g)/(P/2 - g)$;
* stepped: a periodic staircase forbids the rows to slide on each other (the screw symmetry
  makes every row slide by the same amount on the next, and their sum over the period
  vanishes), so that the overlaps are not in series: $E = G P[\kappa(1-\kappa)P - g(1 -
  2\kappa(1-\kappa))]/(t_i(t + t_i))$, stiffer than the series once $g > 0$, the same without
  gaps;
* sheet: straight rows of relative offsets $\delta_j P$ shear each pair of rows on its own;
  the modulus of a realization is the mean of those of its pairs (exact without gaps), whose
  mean over uniform offsets is $E = G(P - 2g)^2/(6t_i(t + t_i))$: $E/E_0 = \langle 4\delta(1 -
  \delta)\rangle = 2/3$ without gaps.

In 3D the side faces ($t$ high) of the lines shear the matrix between them too: $E$ times $(w +
t)/(w + t_i)$ for interfaces of one thickness.

**Platelets of finite stiffness (Jäger and Fratzl, Fratzl & Weinkamer 2007, Eqs. 4 and 5).**
Platelets of length $L$, thickness $D$ and spacing $d$ ($\Phi = D/(D + d)$, $\rho = L/D$),
their stress rising linearly from their ends to $F/D$ at the middle, the matrix uniformly
sheared along each overlap:

$$E_C = (1 - \Phi)E_M + \frac{\Phi E_P}k, \qquad k = 1 + \frac4{\rho^2}\,\frac{1 - \Phi}\Phi\,
\frac{E_P}{G_M}.$$

Their worked example ($E_P \approx 100$ GPa, $E_M \approx G_M \approx 1$ GPa, $\rho \approx
30$, $\Phi \approx 0.5$) prints $k \approx 5.4$ and $E_C \approx 10$ GPa, but these inputs give
$k = 1.44$ and $E_C = 35.1$ GPa; $k = 5.4$ needs $E_P/G_M \approx 1000$ ($G_M = 0.1$ GPa: $k =
5.44$, $E_C = 9.7$ GPa). Their remark that $\rho = 30$ makes up for a ratio of 900 between
$E_P$ and $G_M$ ($k = 5$) follows Eq. 5. With overlaps $\kappa L$ and $(1 - \kappa)L$ the same
steps give $\kappa\tau_1 = (1-\kappa)\tau_2$, the mean stress of a platelet still $F/(2D)$ (a
triangle peaking at the joint of the neighbouring rows), and the opening of the gap $d(\gamma_1 +
\gamma_2)$:

$$k = 1 + \frac1{\kappa(1 - \kappa)\rho^2}\,\frac{1 - \Phi}\Phi\,\frac{E_P}{G_M},$$

whose term $\Phi E_P/k$ tends to Eq. 8 for rigid platelets. With end gaps each platelet
carries its peak force over the gap of the rows next to it, and the path from a platelet to
the next of its row crosses that gap in the platelet above: $k = 1 + 2g/P + \Phi E_P/E_s$, $E_s$
the shear-lag modulus above (`tension_shear_modulus`, `StaggeredComposite.tension_shear`;
the running bond and the columnar stack). With $\lambda = (E_P\,t\,t_i/2G_M)^{1/2}$ the
shear-lag length, $k - 1 = 2(2\lambda/L)^2$: Eq. 5 holds when the platelets are short against
$\lambda$, where the shear is uniform along the overlaps.

**The shear-lag network (Abid et al. 2018, section 3).** Each tablet of a periodic realization
is a node of one degree of freedom, its axial displacement $u = \varepsilon X + w$ ($X$ its
middle); each overlap of two tablets of neighbouring rows (with the images across the period)
is a spring of stiffness $G\ell w/t_i$ ($\ell$ the overlap, $w$ the width it shears: 1 per unit
width in 2D, $w$ or $t$ for the faces of the lines in 3D) whose extension is $\varepsilon\Delta X +
w_2 - w_1$. Under a unit macroscopic strain along x the fluctuations $w$ minimize the energy:
a sparse symmetric system (one tablet held in each connected cluster), and $E$ is twice the
energy per unit volume (`StaggeredStructure.shear_lag`). Beyond the elastic limit each spring
follows the shear law of Abid et al. (Fig. 2b; `InterfaceLaw`): elastic of modulus $G$ up to
$\tau_y$, hardening $\tau = \tau_y + H\gamma^{(p)}$ ($\gamma^{(p)} = \gamma - \tau/G$, the slope
$H/(1 + H/G)$) until $\gamma^{(p)} = \gamma_s^{(p)}$, then softening linearly to zero at
$\gamma_u$, unloading at the slope $G$ below the largest strain reached. The macroscopic
strain grows by steps from the first yield (displacement control), Newton's iterations balance
the tablets, a step is halved when they fail or when an interface strains by more than 5 % of
$\gamma_u - \gamma_y$ and grown back after a success; the run stops when the iterations fail at
the smallest step (the snap-back of a localization, where the runs of Abid et al. stop too),
when the stress has fallen below half its peak, or at 1.5 times the strain at which the most
strained interface would reach $\gamma_u$ (`StaggeredStructure.tension`). The ductility ratio
is the mean plastic strain of the interfaces at the peak over $\gamma_s^{(p)}$ (their Eq. 26).
For the two-row cell the closed forms are the criterion of their Eq. 10, the long overlap
yielding too when $H\gamma_s^{(p)}/\tau_y > (1 - 2\kappa)/\kappa$ (`spreads`), and Eq. 17, $r
= 1/2$ otherwise and $r = \frac12\{1 + [\kappa/(1-\kappa)][1 - ((1 - 2\kappa)/\kappa)\,\tau_y/
(H\gamma_s^{(p)})]\}$ in that case (`ductility_ratio`).

**Checked** (`tests/test_staggered_composite.py`, 25 tests, 13 s; and one slow test, 2 min). The
fractions: the regular cells of the running bond, the columnar stack and the steps in whole
voxels give $\phi(1 - g/P)$ and $\phi g/P$ to $10^{-14}$, each tablet its label; disordered
boxes (2D and 3D, $\Delta\rho/\bar\rho = 0.1$, filled gaps) their exact fractions to
$10^{-12}$ and the Monte Carlo fractions within four standard errors ($4\cdot10^5$ points), a
window of a larger arrangement within 3 %. The arrangements: the offsets of the four; the
relative offsets of consecutive rows of the sheet uniform (mean 1/2, variance 1/12 within 10 %
over 5000 rows); the Hodge-Petruska array: one molecule in five missing at most along the
fibril, a gap zone of 40.2 nm in each D-period of 67 nm. The statistics on 60 × 60 tablets of
$\bar\rho = 10$: the mean aspect ratio 10 to $10^{-9}$, its spread 0.0503 and 0.1257
$\bar\rho$ for $\Delta\rho/\bar\rho = 0.05$ and 0.125 (within 3 %); the mean overlap ratio
0.500, 0.249 and 0.199 at 0.05 for $\kappa = 1/2$, $1/4$ and 0.2 (0.500, 0.246, 0.195 at
0.125), its spread within 5 % of $\Delta\kappa$ above; Eq. 21 as printed giving $\kappa/2$.
The truncation: no redraw at 0.125 (gaps up to $0.1L$); with gaps of $0.2L$ the spread falls
by 2, 8 and 17 % at 0.3, 0.4 and 0.5 (23 % at 0.5 with gaps of $0.3L$), the mean staying
exact and no tablet shorter than its gaps.

The network gives the closed forms to $10^{-10}$ for the regular arrangements, with and
without gaps: Eq. 8 and $E/E_0 = 4\kappa(1-\kappa)$ (0.75 for the columnar nacre of $\kappa =
1/4$), the two overlaps in series, the steps (stiffer than the series with gaps), the sheet
without disorder the mean over its pairs of rows (10 realizations of 60 rows: $0.677 \pm
0.039$, the spread of a mean of 60 uniform pairs, against 2/3), the faces of the lines in 3D.
Statistical volume elements of 60 × 60 tablets (10 realizations each, $E/E_0$) against Abid
et al., Fig. 13a (read from the figure):

| $\Delta\rho/\bar\rho$ | 0 | 0.0125 | 0.025 | 0.05 | 0.125 |
|---|---|---|---|---|---|
| running bond, network | 1.000 | 0.999 | 0.996 | 0.983 | 0.887 |
| running bond, Fig. 13a | 1.00 | 1.00 | 1.00 | 0.99 | 0.88 |
| columnar ($\kappa = 1/4$), network | 0.750 | 0.748 | 0.744 | 0.725 | 0.664 |
| columnar, Fig. 13a | 0.75 | 0.75 | 0.74 | 0.74 | 0.68 |
| sheet, network | 0.677 | 0.676 | 0.675 | 0.672 | 0.674 |
| sheet, Fig. 13a | 0.67 | 0.67 | 0.67 | 0.67 | 0.66 |

The spread over the realizations of the running bond at 0.05 is 0.0007 (that of the sheet
0.039, its random offsets). Fig. 8 of Abid et al. does not reproduce: at $\Delta\rho/\bar\rho =
0.05$ it gives about 0.88 at 60 × 60 (read from the figure; "0.9" in its text), falling from
0.93 at 5 × 5, while the network gives 0.983 at every size (0.981 ± 0.005 at 5 × 5, 20
realizations) and agrees there with Fig. 13a of the same article (0.99); the network gives
0.887 at 0.125, the value that Fig. 8 shows at 0.05.

The two-row cell beyond the elastic limit, with the law of Abid et al., Fig. 5c ($G = 100$ MPa,
$H = 6$ MPa, $\tau_y = 3.5$ MPa, $\gamma_s^{(p)} = 1.5$, $\gamma_u = 2$, $\rho = 4$; $\phi =
0.9$, which their figure implies through Eq. 1): the first yield at $2\kappa\sigma_0$ (Eq. 9)
to round-off; the peaks $\phi\kappa\rho(\tau_y + H\gamma_s^{(p)})$, 4.50, 11.25 and 18.00 MPa
for $\kappa = 0.1$, 0.25 and 0.4 (about 4.5 and 18 MPa on Fig. 5c, read from the figure); the
ductility ratios 0.499, 0.537 and 0.769 against Eq. 17, 0.5 (mode 1, $H\gamma_s/\tau_y = 2.57
< 8$), 0.537 and 0.769 (mode 2); 0.998 for the running bond (1). Running bonds of 30 × 16
tablets with $H\gamma_s^{(p)}/\tau_y = 0.1$, as in Abid et al., Fig. 9 (30 × 15 tablets; $G =
100$ MPa, $\tau_y = 1.3$ MPa, $\gamma_s^{(p)} = 2$, $\gamma_u = 3$, those of their Fig. 8, $H =
0.065$ MPa, $\rho = 10$): without disorder every interface yields and softens together, $r =
0.994$ (1 on Fig. 9a); the disorder precipitates the localization, the iterations failing at
the peak where it starts, $r = 0.21$ at $\Delta\rho/\bar\rho = 0.025$ (0.26 on Fig. 9b; the
slow test, peak 0.985 $\sigma_0$) and 0.047 at 0.125 (0.04 on Fig. 9c; peak 0.67
$\sigma_0$).

The FFT solver (`homogenize`, $\nu = 0$, $G_M = 1$; regular cells in whole voxels, $t = 12$,
$t_i = 2$ and $g = 2$ voxels unless said otherwise, tolerance $10^{-8}$):

* rigid tablets ($E_P/G_M = 10^5$), the gaps void (phase 2): the FFT exceeds Eq. 8 (with the
  gaps) by about $2t_i/\ell$, 1.148, 1.071 and 1.028 for $t_i/\ell = 0.069$, 0.034 and 0.017
  ($L = 60$, 120, 240 voxels): the matrix is sheared beyond each end of an overlap over about
  an interface thickness. The excess converges with the voxels (1.071, 1.061, 1.058 at one, two
  and three times the resolution); at $L = 480$ the tablets are no longer rigid against the
  shear ($k = 43$) and the tension-shear form takes over (1.010). The columnar cell ($\kappa =
  1/4$, $L = 238$) keeps 0.756 of the running bond (0.742 by the closed forms, the gaps
  included; 0.75 without);
* rigid tablets, the gaps of matrix: their tension adds about $\phi E_M P/g$ in parallel with
  the chain, 1.885, 1.47, 1.27 and 1.19 times Eq. 8 for $g = 2$, 4, 8 and 16 voxels ($L = 120$),
  within 3 % of that sum;
* platelets of finite stiffness ($E_P/G_M = 100$ to 1000), the gaps void, against Eq. 5 with
  the gaps: 0.876, 0.947 and 1.018 for $\rho = 10$ ($k = 1.7$, 3.0, 7.7), 0.917 for $\rho = 20$
  at 1000 ($k = 2.7$), 0.856 for $\rho = 30$ at 100 ($k = 1.09$), 1.115 for $\rho = 5$ at 1000
  ($k = 28$). For long platelets ($k$ near 1, $L \gg \lambda$) the shear gathers within
  $\lambda$ of the ends of the overlaps and Eq. 5, which spreads it uniformly, overestimates the
  modulus by up to 16 %; for $k \gg 1$ the fringes of the rigid limit take over. The two errors
  offset each other between $k \approx 3$ and 8, where the FFT lies within about 5 % of Eq. 5.
  The gap term of $k$ counts: at $g = 16$ ($E_P/G_M = 300$), 0.954 with it and 0.886 without.
  A Poisson's ratio of 0.3 in both phases raises the FFT by 2 to 4 %.

The remaining differences have three sources, which the closed forms leave out: the end gaps
(their matrix carries load in tension beside the chain), the shear spread beyond the overlaps
and concentrated at their ends (non-uniform along them unless $L \ll \lambda$), and the
tension of the matrix layers.

**Beyond the tests.** The template `staggered_composite` (mineral platelets of the collagen
fibril, 2 nm thick and 60 nm long, $\Phi = 0.5$, gaps of 2 nm, $\Delta\rho/\bar\rho = 0.05$,
3 × 46 platelets, mineral of 100 GPa and collagen of 0.26 GPa, $G_M = 0.1$ GPa; 30 s): the
tablets take 0.4839 of the volume; the FFT gives 12.94 GPa along the platelets, 0.68 GPa
across them and 0.20 GPa in shear, against 9.3 GPa by Eq. 5 as printed ($k = 5.44$) and 9.2
GPa with the gaps ($k = 5.51$): the collagen of the gaps (about $\phi E_M P/g = 4$ GPa for
rigid platelets) and the short overlaps (15 times the interfaces) count. The shear-lag network
of the realization gives 11.1 GPa, 0.989 of the regular running bond. Beyond the elastic
limit, a second realization of each of the running bonds above: $r = 0.23$ at
$\Delta\rho/\bar\rho = 0.025$ (peak 0.996 $\sigma_0$) and 0.043 at 0.125 (peak 0.70
$\sigma_0$). A run at 0.025 takes about two minutes: the soft hardening ($H/G = 6.5\cdot
10^{-4}$) asks for some 10 000 steps, while the localization comes after some 300 to 800 steps
at 0.125.
