# 343. Layouts of trusses: plastic design on ground structures, its members added (`lattices.layout`)

**The ground structure.** The nodes are those of a grid of a box in two or three dimensions
(`ground_structure`: `divisions` steps along each axis) or any set of nodes
(`ground_structure_of`). On a grid, the candidate bars join every pair of nodes at most
`level` steps apart along each axis (all of them by default) whose offset $o$, in steps, has
greatest common divisor 1: no node lies on them, and the bar along $2o$ would be the chain
of two bars along $o$, which carries what it carries for the same volume. Among nodes given,
the bars of all the pairs (or of those within a radius) are kept but the longer of two
collinear bars from a node. In a periodic box of periods $Y_a$ (a cell, of volume
$Y = \prod_a Y_a$), a bar joins a node $p$ to the image of a node $r$ shifted by $s$
periods, its vector $x_r + Y s - x_p$; on a grid each bar once, the first non-zero component
of its offset positive.

**Plastic design** (Dorn, Gomory & Greenberg 1964). A bar $i$ of length $L_i$, unit vector
$t_i$ and area $a_i$ carries an axial force $q_i$ (tension positive) within its strengths,
$-\sigma_C a_i \le q_i \le \sigma_T a_i$. The least volume of the bars that carry the loads
$f^c$ of the load cases $c$ is the linear program

$$V = \min_{a \ge 0,\; q^c} \sum_i L_i a_i \quad\text{subject to}\quad B q^c = f^c,\quad
-\sigma_C a \le q^c \le \sigma_T a,$$

$B$ the equilibrium matrix of the free degrees of freedom (bar $i$ puts $-t_i$ on the rows
of its first node and $t_i$ on those of its second; the supports remove their rows). For one
load case, $q = q^+ - q^-$ with $q^\pm \ge 0$:
$V = \min \sum_i L_i (q_i^+/\sigma_T + q_i^-/\sigma_C)$ subject to $B(q^+ - q^-) = f$, and
$a = q^+/\sigma_T + q^-/\sigma_C$. The programs are solved by HiGHS (Huangfu & Hall 2018)
through `scipy.optimize.linprog`, on sparse matrices. Its tolerances are absolute
($10^{-10}$ here, its smallest), so it receives the lengths over that of the bars between the
nearest neighbours (the step of a grid), the strengths over the larger of the two and the
loads of each case over its largest force (or stress), $10^{-9}$ of that of the largest case
at least: the program does not depend on the units, and its solution is multiplied back.
HiGHS leaves out the coefficients below $10^{-9}$: under several load cases, a strength that
small beside the other is none, the bars ties alone, or struts. Its interior point finds
infeasible some programs of two strengths $10^4$ apart or more that are not: the dual simplex
solves them. The virtual displacements of a load case less than a millionth of the largest
are approximate, its areas and forces are not.

**The duals.** The multipliers of the equilibrium rows are the virtual displacements $u^c$
of the nodes, zero at the supports (the marginals $\partial V/\partial f^c$ of HiGHS). Since
$f^c \cdot u^c = \sum_i q_i^c L_i \varepsilon_i^c$, with
$\varepsilon_i^c = (u^c_r - u^c_p)\cdot t_i / L_i$ the virtual strain of the bar $i$ from
$p$ to $r$, and $q\,\varepsilon \le a \max(\sigma_T \varepsilon, -\sigma_C\varepsilon)$
within the strengths,

$$\sum_c f^c\cdot u^c \le V \quad\text{whenever}\quad \sum_c \max(\sigma_T\varepsilon_i^c,
-\sigma_C\varepsilon_i^c) \le 1 \ \text{on every bar},$$

with equality at the optimum (He, Gilbert & Song 2019, Appendix A). For one load case the
condition is $-1/\sigma_C \le \varepsilon \le 1/\sigma_T$, its limits reached on the bars
in compression and in tension; for equal strengths it is Michell's (1904),
$|\varepsilon| \le 1/\sigma_0$ on every bar and $\pm 1/\sigma_0$ on the members with the
sign of their forces (the optimality criteria of Lewiński, Zhou & Rozvany 1994, eqs 43 and
44, for one permissible stress). `violation()` is the largest left-hand side over the whole
ground structure, and `bound()`, $\sum_c f^c\cdot u^c / \max(1, \text{violation})$, the
work of the loads on the virtual displacements scaled to be admissible: a lower bound of
the least volume of the whole ground structure.

**Member adding** (Gilbert & Tyas 2003; He, Gilbert & Song 2019). The program is solved on
the bars between near neighbours first (`neighbours()`: no longer than $\sqrt d$ times the
median over the nodes of their shortest bar, on a grid the sides and diagonals of its
squares or cubes; twice as long while they cannot carry the loads). The virtual strains of
the bars left out are computed from its duals; of the $m_V$ bars whose left-hand side
exceeds $1 + 10^{-6}$ (`tolerance`) the most violated are added,
$\lceil \min(m_V, \alpha \max(\beta m_P, m_V))\rceil$ of them, $m_P$ the bars left out and
$\alpha = \beta = 0.05$ (He et al., eq. 7), and the program is solved again. When none
exceeds it, $u^c/(1 + 10^{-6})$ is admissible for every bar: the least volume of the whole
ground structure lies within $[V/(1 + 10^{-6}), V]$. These programs are solved by the
interior point method of HiGHS, IPX (Schork & Gondzio 2020), without its crossover to a
vertex. The optimal duals of a degenerate program form a face, and those of a vertex of it
violate bars that the optimum does not need, so that the adding drags on: on the cantilever
below at 40 × 20 divisions, 26 and 35 programs with the vertices of the dual simplex and of
the interior point and its crossover, 8 with central duals. The program of the bars added is
then solved once more for a vertex (`method`: IPX and its crossover by default), whose
members are at their limits; its duals are left central, both optimal, together a
certificate.

**Periodic cells** (`cell_layout`). The forces of the bars carry the macroscopic stresses,
every node in equilibrium (the rows of one node dropped, their sum vanishing):

$$\rho = \min \frac{1}{Y}\sum_i L_i a_i \quad\text{subject to}\quad \Sigma^c =
\frac{1}{Y}\sum_i q_i^c L_i\, t_i\otimes t_i,\quad B q^c = 0,\quad -\sigma_C a \le q^c\le
\sigma_T a.$$

The multipliers $y^c$ of the rows of $\Sigma^c$ (in the Voigt order `11, 22, 12` in the
plane, `11, 22, 33, 23, 31, 12` in space) give a virtual macroscopic strain,
$E^c_{aa} = y^c_{aa}$ and $E^c_{ab} = y^c_{ab}/2$, and those of the nodes, times $Y$,
periodic virtual displacements $w^c$. The virtual strain of a bar is
$\varepsilon_i^c = t_i\cdot E^c t_i + (w_r^c - w_p^c)\cdot t_i/L_i$; the work of the
internal forces on periodic displacements vanishes, and $\rho = \sum_c \Sigma^c : E^c$ under
the condition of the parts.

**Michell's bound for a uniform stress.** For one stress
$\Sigma = \sum_k \sigma_k\, n_k \otimes n_k$, the strain
$E^* = \sum_k e_k\, n_k\otimes n_k$, $e_k = 1/\sigma_T$ where $\sigma_k > 0$ and
$-1/\sigma_C$ where $\sigma_k < 0$, gives every direction $t$ the strain
$t\cdot E^* t = \sum_k e_k (t\cdot n_k)^2$, a mean of the $e_k$, within the limits. With
$w = 0$ it is admissible for every bar of every ground structure, and

$$\rho \ \ge\ \Sigma : E^* = \sum_k \max\left(\frac{\sigma_k}{\sigma_T},
-\frac{\sigma_k}{\sigma_C}\right), \qquad \frac{|\sigma_1| + |\sigma_2| +
|\sigma_3|}{\sigma_0} \ \text{for}\ \sigma_T = \sigma_C = \sigma_0$$

(`least_density`). In the plane and for equal strengths it is the integrand, at a uniform
stress, of Michell's problem posed on the stress fields in equilibrium,
$\min \int_\Omega (|\sigma_1| + |\sigma_2|)\,d\Omega$ for $\sigma_0 = 1$ (Lewiński, Zhou &
Rozvany 1994, eq. 46). Bars along the principal directions, of densities
$\sigma_k/\sigma_T$ or $-\sigma_k/\sigma_C$, reach it: the material of Michell's structures,
whose density along each principal direction is in proportion to the magnitude of its
principal stress and whose total density is their sum (Sigmund, Aage & Andreassen 2016). In
the plane, under principal stresses of opposite signs, $t\cdot E^* t$ lies strictly within
the limits off the principal directions, so that by complementary slackness no optimum
holds other bars; a ground structure without bars along a principal direction exceeds the
bound.

**The two-bar cantilever.** A load $P$ parallel to a wall at the distance $L$ from it,
carried to it by a tie along $e_1$ and a strut along $e_2 \perp e_1$: the uniform virtual
strain $e_1\otimes e_1/\sigma_T - e_2\otimes e_2/\sigma_C$ and the rotation
$1/\sqrt{\sigma_T\sigma_C}$ make a displacement gradient $M$ of zero determinant, whose null
direction $e_1 + \sqrt{\sigma_C/\sigma_T}\,e_2$ is that of the wall: $u = M(x - x_A)$
vanishes on the wall and is admissible everywhere. The tie and the strut at the angle
$\alpha$ from the normal to the wall, $\tan\alpha = \sqrt{\sigma_T/\sigma_C}$, of forces
$P\sin\alpha$ and $-P\cos\alpha$, are at their limits, and their volume
$PL(\tan\alpha/\sigma_T + \cot\alpha/\sigma_C) = 2PL/\sqrt{\sigma_T\sigma_C}$, the work of
$P$ on $u$, is the least of any truss of any ground structure that holds them:
$2PL/\sigma_0$ at ±45° for equal strengths. The field, constant along the third axis, holds
in space as well. On a support $RN$ of finite depth, $R$ its upper end, two bars parallel
to $RA$ and $NA$ carry the loads that lie in the right triangle $RAN$ (Graczykowski &
Lewiński 2010, domain I): its angle at $N$ is $\gamma_1 = \arctan\sqrt{\kappa}$, $\kappa =
\sigma_T/\sigma_C$, so that the tie, along $RA$, leans at $\gamma_1$ from the normal, as
$\tan\alpha = \sqrt{\sigma_T/\sigma_C}$ above.

**The cantilever of He et al.** (2019): a rectangle of length $2L$ and height $L$, its side
$x = 0$ pinned and the load $P$ at the middle of the opposite side, the nodes on a grid of
$2N \times N$ divisions (their script pins every node of $x = 0$). It is the cantilever of
a half strip $x > 0$, $|y| \le a/2$, supported along $x = 0$ and loaded on its axis at
$x_p = 2a$, $a = L$, whose least truss lies within $x \le x_p$, so that the rectangle has
its least volume: $7.024707829\,PL/\sigma_0$ in the tables of Graczykowski & Lewiński
(2010, Table 2: $\sigma_T = \sigma_C$, $x_p = 2a$, $y_p = 0$, subdomain DHJG), the value He
et al. compare with (their Table 2). Lewiński, Zhou & Rozvany (1994) give this layout in
closed form: the cantilever with a horizontal axis of symmetry, of depth $h$ along its
support (their Fig. 4; $\theta = \pi/4$ in a rectangle). With

$$G_n(\alpha, \beta) = \left(\frac{\alpha}{\beta}\right)^{n/2}
I_n\big(2\sqrt{\alpha\beta}\big) = \alpha^n \sum_{k \ge 0} \frac{(\alpha\beta)^k}{k!\,(k+n)!},
\qquad F_n(\alpha, \beta) = \sum_{m \ge 0} (-1)^m\, G_{2m+n}(\alpha, \beta)$$

(their eqs 1 to 3), the point $\alpha = \beta$ of the axis of their Hencky net lies
$s = x/r + 1/2$ depths from the support, $h = r\sqrt2$ (eqs 84 and 138, $\varphi = 0$ on
the axis), with

$$\frac{x}{r} = F_1(\alpha, \alpha) + F_2(\alpha, \alpha) - \left[F_1 + 2F_2 +
F_3\right](\alpha - \theta, \alpha + \theta),$$

and the volume is the work of $P$ on the virtual deflection $w$ of its point (eq. 157),
$V\sigma_0/(Ph) = w/h$, with (eqs 161 and 162)

$$\frac{w}{h} = (1 + 2\alpha)\,G_0(\alpha, \alpha) + 2\alpha\,G_1(\alpha, \alpha) -
\left[2(\alpha - \theta)\,G_0 + 4(\alpha + 1)\,G_1 + 2(\alpha + \theta)\,G_2 -
4F_1\right](\alpha - \theta, \alpha + \theta),$$

the brackets only in the region DHJG, beyond the point $D$ ($\theta < \alpha \le 2\theta$);
up to the point $A$, $s = 1/2$, the two bars at ±45° give $w/h = 2s$ (eq. 160). The span 2
falls at $\alpha = 0.8840966$, where $V = 7.0247078278\,Ph/\sigma_0$, in double precision
and at 50 digits alike: the 7.024707829 of Graczykowski & Lewiński is one unit high in its
last digit, and their whole axis (Table 2, $y_p = 0$, $x_p$ from $a$ to $3.25a$) agrees
within $1.6 \times 10^{-9}$, relative. The same formulas place $D$ at $s = 1.82196$ and
$J$, the end of the region DHJG, at $s = 3.35889$ with $w/h = 16.44136$, as Fig. 6 of
Lewiński et al. marks them (16.44137), and give their 13.5972 at the span 3
($\alpha = 1.39272760$, their Section 9.2); at $D$ their Fig. 6 prints 6.07386, where
eq. (161) gives 6.073964.

**Half strips of unequal strengths** (Graczykowski & Lewiński 2010). The half strip of
depth $a$, $R$ the upper end of its support and $N$ the lower, the load $P$ downward at
$(x_p, y_p)$, $y$ from the axis, and the strengths $\sigma_T = \kappa\,\sigma_C$: their
Tables 2 to 7 give $V/V_0$, $V_0 = Pa/\sigma_T$, for $\kappa = 1$, 2, 3, 5, 7 and 9 at the
points $x_p = na/4$, $y_p = \pm ma/4$ ($n \le 13$, $m \le 2$) of the subdomains of their
nets, from their closed forms: the fans $RBA$ and $NAC$, then $ABDC$, $BDH$, $CDG$ and
$DHJG$ (their Table 1 places the points), the two-bar layouts left out. The ground structure
of the rectangle $[0, x_p] \times [-a/2, a/2]$, $x = 0$ pinned, takes $\sigma_T = \kappa$
and $\sigma_C = 1$. On the axis at $x_p = 2a$, the cantilever of He et al. ($V/V_0$ and its
excess over theirs):

| $\kappa$ | Graczykowski & Lewiński | 20 × 10 | 40 × 20 | 60 × 30 |
|---|---|---|---|---|
| 1 | 7.024707829 | 7.0747 (0.71 %) | 7.0454 (0.30 %) | 7.0376 (0.18 %) |
| 2 | 10.49966444 | 10.5712 (0.68 %) | 10.5317 (0.31 %) | 10.5192 (0.19 %) |
| 3 | 13.93605154 | 14.0375 (0.73 %) | 13.9814 (0.33 %) | 13.9630 (0.19 %) |
| 5 | 20.76569836 | 20.9318 (0.80 %) | 20.8301 (0.31 %) | 20.8063 (0.20 %) |
| 7 | 27.5736446 | 27.7945 (0.80 %) | 27.6625 (0.32 %) | 27.6273 (0.19 %) |
| 9 | 34.37285187 | 34.6451 (0.79 %) | 34.4854 (0.33 %) | 34.4423 (0.20 %) |

For $\kappa = 3$ (their Table 4), a load in each subdomain, the depth in 12 or 10
divisions, then twice as many:

| $(x_p, y_p)/a$ | subdomain | Graczykowski & Lewiński | coarse | fine |
|---|---|---|---|---|
| (0.5, 0) | $RBA$ | 1.889624179 | 1.8933 (0.20 %), 6 × 12 | 1.8928 (0.17 %), 12 × 24 |
| (0.5, −0.5) | $NAC$ | 1.913222955 | 1.9359 (1.19 %), 6 × 12 | 1.9202 (0.37 %), 12 × 24 |
| (1, 0) | $ABDC$ | 4.774132805 | 4.8063 (0.67 %), 10 × 10 | 4.7866 (0.26 %), 20 × 20 |
| (1.5, 0.5) | $BDH$ | 9.908893565 | 9.9656 (0.57 %), 18 × 12 | 9.9384 (0.30 %), 36 × 24 |
| (2, −0.25) | $CDG$ | 13.83152805 | 13.9155 (0.61 %), 24 × 12 | 13.8677 (0.26 %), 48 × 24 |
| (2, 0.25) | $DHJG$ | 14.28482994 | 14.3758 (0.64 %), 24 × 12 | 14.3210 (0.25 %), 48 × 24 |

Every volume lies above theirs, by about as much as with equal strengths, and falls toward
it on a grid that holds the nodes of the coarser one (20 × 10 within 40 × 20 and 60 × 30, a
coarse grid of the second table within its fine one): no ground structure tried falls below
an exact volume, as none may, its truss lying in the half strip. A grid that does not hold
them need not lower the volume: the fan $RBA$ takes 0.26 % on 10 × 20 divisions, more than
on 6 × 12.

**Checked** (`tests/test_lattice_layout.py`): the bars of a grid of 3 × 2 divisions are the
pairs of nodes with no third node on their segment, counted pair by pair, and those of
`ground_structure_of` on its nodes; the grids of He et al. have their 231 nodes and 16 290
bars (20 × 10 divisions), 225 848 bars (40 × 20) and 1 086 938 (60 × 30); a periodic grid of
4 × 4 nodes has the 64 bars of its level 1, the same from its nodes and their reach. The
two-bar cantilever weighs $2PL/\sigma_0$ to $10^{-12}$ on grids of 1, 2 and 4 divisions
along $L$, with and without the adding, its wall pinned or the two supports of its bars
alone, its members at ±45° of forces $\pm P/\sqrt2$ and of virtual strains $\pm 1/\sigma_0$,
the violation at most $1 + 10^{-6}$ and the bound within $10^{-6}$ of the volume, also when
started from the sides of the squares alone (a mechanism, enlarged); with $\sigma_T = 4$ and
$\sigma_C = 1$ it weighs $2P$ for $L = 2$ (to $10^{-10}$), its tie of force $2P/\sqrt5$ at
the slope 2 and its strut of $P/\sqrt5$ at the slope 1/2; in space $2PL/\sigma_0$ too, under
a load along $y$ and along $z$ (heavier in a domain too thin along $z$ for the bars at 45°).
The three-bar truss below supports at $(-1, 1)$, $(0, 1)$ and $(1, 1)$, loaded at 45° to
either side in turn, takes the areas $P/2\sigma_0$, $P/\sqrt2\sigma_0$ and $P/2\sigma_0$ and
the volume $3P/\sqrt2\sigma_0$ to $10^{-12}$, each case alone $\sqrt2 P/\sigma_0$; the
virtual displacements $(1, -1/2)/\sigma_0$ and their mirror are admissible (the largest
$\sum_c |\varepsilon^c|$ is 1) and do the work $3P/\sqrt2\sigma_0$. The cantilever of He et
al. gives their volumes to the four decimals they print, 7.0747, 7.0454 and 7.0376
$PL/\sigma_0$ at 20 × 10, 40 × 20 and 60 × 30 divisions, 0.71, 0.30 and 0.18 % above the
exact one, as they find; the adding programs 8 % of the 16 290 bars of 20 × 10 (11 programs,
half a second), and 40 × 20 takes about 5 seconds, 60 × 30 about 30. The closed form of
Lewiński, Zhou & Rozvany gives 7.0247078278 at the span 2 (to $10^{-10}$), the axis of
Graczykowski & Lewiński's Table 2 within $2 \times 10^{-9}$, the points $A$, $D$ and $J$
and 13.5972 at the span 3. The half strips of unequal strengths give the volumes of the two
tables above to $10^{-4}$, each above the exact one and the finer of two nested grids
lower (40 × 20, 60 × 30 and the fine grids of $BDH$, $CDG$ and $DHJG$ in the slow tests:
8 to 12 seconds on 40 × 20, 45 to 80 on 60 × 30). The adding gives the
volume of the program on the whole ground structure within $10^{-8}$ (with a tolerance of
$10^{-9}$): on 53 random nodes under one load case and two, $\sigma_C = 0.6\,\sigma_T$; on a
grid of 10 × 5 divisions under the two load cases of He et al.'s Fig. 9, started from the
near neighbours and from the bars of 2.5 steps; in a periodic cell of 14 random nodes. The
forces of the two cases are in equilibrium with their loads node by node within $10^{-9}$,
and within their strengths; those of the cell hold every node in equilibrium and average to
its stress within $10^{-9}$, by the periodic compatibility of `design.frames` (an
implementation of its own), its density above the bound. In cells, the least density is the
bound to $10^{-9}$ where the ground structure holds the principal directions: 4, and 3.5
with $\sigma_T = 2$ and $\sigma_C = 1/2$, under $3\,n_1 \otimes n_1 - n_2\otimes n_2$,
$n_1 = (2, 1)/\sqrt5$, with the bars of one node at the level 2, the members along $n_1$ and
$n_2$ alone; 3.5 in space under the principal stresses 1, −2 and 1/2 along $(1, 2, 2)/3$,
$(2, 1, -2)/3$ and $(2, -2, 1)/3$ (level 2); 2 under a pure shear. $\sigma_{11} = 1$,
$\sigma_{12} = 1/2$, whose principal directions lie at 22.5° and −67.5°, takes 2 with the
bars of level 1, by hand the densities $1 - m$, $-m$ and $m \pm 1/2$ along $x$, $y$ and the
diagonals, of total 2 for every $m$ in $[0, 1/2]$, against $\sqrt2$; and 3/2, 10/7, 17/12
and 58/41 at the levels 2, 3, 6 and 8. Uniaxial stresses along $x$ and along $y$ as two
cases need $2\sigma/\sigma_0$, the virtual strains $e_1\otimes e_1/\sigma_0$ and
$e_2\otimes e_2/\sigma_0$ admissible together, each alone $\sigma/\sigma_0$. The two-bar
cantilever as struts of radius $\sqrt{a/\pi}$ keeps its volume, and its frame of beams
carries the load with the axial forces of the program within $(r/L)^2$ ($r/L = 0.011$);
saved, read back and voxelized. The frame of beams of a cell under $\sigma_{11} = 1$,
$\sigma_{22} = -1/2$ has the density of the program to $10^{-12}$ and
$C_{11} = E\rho_x = 1$, $C_{22} = 1/2$; that of a cube under the principal stresses 1, 2 and
3, the density 6. The two bars, the three bars and the cells keep their closed forms in eight
systems of units, parts of 50 µm to 30 m in millimetres, metres or micrometres, with
strengths in MPa, Pa or N/µm²: the volumes, the densities, the areas and the forces of the
two bars within $10^{-9}$, their virtual displacement under the load within $10^{-6}$; a
cantilever on 4 × 2 divisions has there the bound of its virtual displacements within
$2 \times 10^{-6}$ of its volume. A load case $10^{-12}$ times the other has the areas and
the forces of its own closed form.
