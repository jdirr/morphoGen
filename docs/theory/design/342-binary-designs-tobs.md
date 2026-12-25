# 342. Binary designs by sequential integer linear programs: TOBS (`optimization.tobs`)

**The method.** The designs of §18 and §323 relax their variables, densities or presences in
$[0, 1]$, and project them back toward 0 and 1 by continuation; BESO (§18) keeps them binary
and ranks them by their sensitivities. TOBS, the topology optimization of binary structures
(Sivapuram & Picelli 2018; for microstructures, Sivapuram, Picelli & Xie 2018; with its
code, Picelli, Sivapuram & Xie 2021), keeps every variable $x_j \in \{0, 1\}$ at every
iteration and takes each step by an integer linear program. At the design $x^k$ the
objective $f$ and the constraints $g_i \le \bar g_i$ are linearized, and the step solves

$$\min_{\Delta x}\; c \cdot \Delta x \quad \text{subject to} \quad a_i \cdot \Delta x \le
\Delta \bar g_i, \qquad \sum_j w_j\, |\Delta x_j| \le \beta \sum_j w_j, \qquad \Delta x_j \in
\{-x_j, 0, 1 - x_j\}$$

with $c_j$ and $a_{ij}$ the changes of $f$ and $g_i$ estimated for $x_j$ going from 0 to 1
(the flip estimates, below) and $w_j$ the voxels of variable $j$, an orbit of the symmetry of
the cell (§18; `Symmetry.orbits`, 1 for units). For binary $x$, $|\Delta x_j| = (1 - 2x_j)\,
\Delta x_j$: the truncation limit, which bounds the flips and keeps the linearization valid,
is linear. It is the 1-norm of the step, $\beta$ times the number of variables, flips either
way summed (Picelli et al. 2021, eqs. 6, 28 and 29; Sivapuram et al. 2018, eq. 4, which
replaced the two limits of Sivapuram & Picelli 2018, eq. 12, on the additions and the
removals apart). Under a symmetry the papers solve for the variables of a half or a quarter of
the domain (Picelli et al. 2021, §4.4; two or three mirror planes in Sivapuram et al. 2018,
§6.2), each counting once, which counts the voxels when the orbits are of one size; the
weights $w_j$ count them when the sizes differ (the orbits of 4 and 8 voxels of the square
group). The constraints are relaxed (Sivapuram & Picelli 2018, eq. 4; Sivapuram et al. 2018,
eq. 5; Picelli et al. 2021, eq. 8):

$$\Delta \bar g_i = \min\!\big(\max(\bar g_i - g_i,\, -\delta s_i),\, \delta s_i\big), \qquad
s_i = \max(|g_i|, |\bar g_i|)$$

The papers take $s_i = g_i$, the value at the current design ($|g_i|$ in the listing of
Picelli et al. 2021, line 85, after the scaling of each constraint by its largest
coefficient, lines 79 and 80): a constraint below its bound by more than $\delta g_i$ may
grow by $\delta g_i$, one above it by more than that must come down by $\delta g_i$ at least
(a fraction of its value, not of its distance to the bound, as the text of Picelli et al.
2021, §4.2, has it), and a nearer bound is the limit. The larger of $|g_i|$ and $|\bar g_i|$
differs only below a positive bound, where it keeps a constraint at 0 free to move (the
published rule freezes it there): on the cells below it changed nothing where the volume is
the only constraint, and the conductor insulated across reached 0.299 along x with 35 % of
the cell, 31 % under the published rule. The volume of a cell, linear and exact, comes down
from the start by $\delta$ of itself an iteration, "2 % of the current value" in Sivapuram
et al. (2018, §6.1), as that of BESO comes down by its evolutionary rate (they took $\beta =
\delta = 0.04$ once, to match the rate of a design by BESO). The program, a knapsack of a
few rows, is solved to optimality by HiGHS (Huangfu & Hall 2018; `scipy.optimize.milp`, to a
relative gap of $10^{-9}$), its rows scaled by their largest coefficients (`binary_step`);
the papers call MATLAB's `intlinprog` (Sivapuram & Picelli 2018, §2.2; Picelli et al. 2021,
listing lines 94 to 99: intermediate cuts, the primal simplex at the root, at most $10^5$
nodes) or CPLEX (Sivapuram et al. 2018, §2). None of them says what to do when no step meets
the relaxed constraints within the truncation limit: $\delta$ is to be small enough for a
step to exist (Sivapuram & Picelli 2018, after eq. 4; Picelli et al. 2021, after eq. 8;
Sivapuram et al. 2018, after eq. 5 and in §6.1, where too large a $\delta$ makes the
programs infeasible), and the listing adds the solver's answer as it comes (line 100). The
scripts of the authors' repository (github.com/renatopicelli/tobs) multiply the relaxed
limits, the flip limit with them, by 0.3 and solve again. Here the step is that of the least
sum of the violations, and of the best objective among those (two more programs, the
violations as continuous variables). $\beta$ is 0.02 (`flip_limit`; two orbits at least, an
exchange), as in every microstructure of Sivapuram et al. (2018) but one (0.04) and in the
MBB beam of Sivapuram & Picelli (2018; 0.05 to 0.2 in their other examples); the examples of
Picelli et al. (2021) take 0.05. $\delta$ is 0.02 (`relaxation`), as for the volume in
Sivapuram et al. (2018; 0.04 and 0.01 once each), who give each constraint its own, 0.003 to
0.005 for moduli and conductivities and 0.1 to 0.2 for the violations of isotropy; Picelli
et al. (2021) take 0.01 for the volume, 0.0025 to 0.01 for a compliance and 0.05 for a
displacement. With $\beta = 0.05$, the first steps of the conductor insulated across below
cut every path at once, as first-order estimates underrate what cutting a path costs, and
the design lost its conduction.

**The flip estimates.** A voxel conducts or stiffens as $s_e = \varepsilon + (1 - \varepsilon)
x_e$ (§18, $\varepsilon = 10^{-3}$). Removing a solid voxel changes $f$ by $-(1 - \varepsilon)
\,\partial f / \partial s_e$ to the first order, its mutual energies (§18): its estimate is
$c_e = (1 - \varepsilon)\, \partial f / \partial s_e$, not the derivative of SIMP, $p\,
x_e^{p-1}$ times as much, which would count every flip $p$ times over in the linearized
constraints. A void voxel has none of its own. There the tangent overestimates a flip by far:
the homogenized energies are concave in the scales (minima over the fluctuations of functions
linear in them), so that every tangent bounds the changes from above, and the tangent of a
void voxel weighs the large strains of the void with the moduli of the solid, whereas a voxel
added among voids, in series with them, conducts or stiffens little. With the tangents of the
void, the bulk modulus of the cell of 32² voxels below reached 38 to 79 % of the bound of
Hashin and Shtrikman with 80 to 320 hinges (checkerboards), and its conductivity 57.5 and
64.2 % with 144 and 132 hinges (filters of 1.5 to 3 voxels); without them, 95 to 97 % and
none. On the cell of 100² voxels of Sivapuram et al. (2018) below, with their filter of 5
voxels, the tangents gave 29 and 46 % (no symmetry, square symmetry) with 130 and 264 hinges,
against 96 and 97 % without. As in BESO (Huang & Xie 2007), the filter of radius
`filter_radius` gives the void voxels near the solid the estimates of the solid around them,
the estimates of the constraints are filtered alike (not the volume, exact), and all are
averaged with those of the iteration before. The filter is the periodic linear hat of §18,
the weights of Picelli et al. (2021, eqs. 25 and 26) made periodic as Sivapuram et al. (2018,
§5) make theirs, which is BESO's, averages at the nodes and then weights over the radius
(also Sivapuram & Picelli 2018, eqs. 10 and 11). Its radius, 1.5 voxels by default for every
method, is 5 % of a cell of 32 voxels; Sivapuram et al. (2018) take radii of 4 to 12
elements on cells of 100 and of 4 on 40.

The papers all make the void a soft solid: 0.001 of the stiffness of the solid in
Sivapuram & Picelli (2018, §2.3) and in Sivapuram et al. (2018, §6.1, $D_e =
\max(0.001, \rho_e)\, \bar D$), as $\varepsilon$ here, and $10^{-9}$ under SIMP's penalty $p
= 3$ in Picelli et al. (2021, eq. 18, listing line 4). The estimates of the solid follow the
first two, the energy of the strains of the element in the moduli of the solid (Sivapuram &
Picelli 2018, eq. 5; Sivapuram et al. 2018, eq. 10), and not the derivative of SIMP of the
third, $p$ times as much (Picelli et al. 2021, eq. 19, listing line 54). Those of the void
follow BESO, whose analysis Sivapuram & Picelli (2018, §1) say theirs resembles, with the
sensitivities extrapolated to the void by the filter, and the listing of Picelli et al.
(2021), where $p\, x_j^{p-1}$ vanishes on the void ($p \ge 2$, they note, keeps $x_j$ in their
eq. 19) and the filter extrapolates the field into it (§2.4). Equations 5 and 10 do not say
what a void element takes; read for every element, they give it the tangent of the void with
the moduli of the solid, which the numbers above rule out here. The mean over two iterations
is the time stabilization of Picelli et al. (2021, eq. 27, listing line 58, after Huang & Xie
2007), which they turn off in their example of two constraints, a volume and a displacement
(§4.6), citing Sivapuram et al. (2018) for sensitivities left unaveraged under several
constraints; neither of the other two papers mentions one. Here it is kept whatever the
constraints: without it, the conductor insulated across below lost its paths (a conductivity
of $10^{-14}$ along x in 29 iterations, against 0.299).

For units (§323), the estimate of unit $i$ is

$$c_i = \sum_e \big[(\rho_e^+)^p - (\rho_e^-)^p\big]\, \bar c_e$$

with $\rho_e^+$ and $\rho_e^-$ the coverage of voxel $e$ with and without unit $i$, the
others as they are, $1 - (1 - a_{ie}) \prod_{j \ne i} (1 - a_{je} y_j)$ and $1 - \prod_{j \ne
i} (1 - a_{je} y_j)$, whose difference is $\partial \rho_e / \partial y_i$ (the coverage is
affine in each presence; for grains, the sum of the others and $a_{ie}$ more;
`Coverage.flip`), and $\bar c_e$ the filtered estimate of the voxel, its own where the units
cover it whole. TOBS works on the presences themselves: no projection, whose derivative
vanishes at 0 and 1, and an absent unit near the units kept has an estimate. The volume of a
unit flipping alone is exact; units that overlap make a sum of flips inexact (two removed
take more than their sum, two added give less, an exchange gives more than its estimate),
which the relaxation corrects the next iteration. With the tangents of the void here too (the
coverage derivative times the $\partial f / \partial s_e$ of the voxels uncovered), the 36
spheres below reached 0.75 to 0.92 of the largest $k_x$ of MMA in place, exchanging units at
the bound for the gains that the tangents promise and the next solve takes back, against
0.93 to 0.97 with the filtered estimates. Motions, turns and weights are continuous variables:
TOBS refuses them (MMA moves units). For units, `flip_limit` is 0.05 by default (two units
at least, an exchange) and `filter_radius` the radius of the median unit: a unit flips whole,
and the filter must carry the estimates of the units kept into the absent units around them.
On the 100 grains of §323 (4.3 voxels of radius on 40³), for the largest $k_x$, a filter of
1.5 voxels and two flips an iteration gave 0.51 of the bound of Wiener, the radius of the
grains 0.64, and with five flips 0.73 (ten: 0.75).

**The stop.** The objective has settled when the sum of its last 5 values (`window`) lies
within `tolerance` (0.001 for TOBS) of that of the 5 before (Huang & Xie 2007), the
constraints met: the volume exactly, the others within 0.1 % of their bounds (`SLACK`). The
listing of Picelli et al. (2021, lines 45 and 64 to 65; §3.3) compares the same windows
within $10^{-4}$, of the objective alone; the other two papers state no rule. The tolerance of
0.001 and a constraint met at 1.001 times its bound are those of the scripts of the authors'
repository; $10^{-4}$ took 1 and 7 iterations more on the cells of 32² below, for the same
designs. Every iterate is a design, and the one returned is the best evaluated that meets
the constraints: binary steps cross a target back and forth, and a target may not settle. A
design whose variables do not flip is not solved again. A cell starts as BESO does (the void
ball, solid elsewhere; `uniform`: all solid, whose estimates are uniform: Sivapuram et al.
2018, §6.1, start from the solid with a small hole at its centre for that reason), units
from all those of the ground set (its grains of phase 1; `random`: each kept with the
uniform presence).

**Checked** (`tests/test_optimization.py`, `tests/test_unit_design.py`). The integer step
against the enumeration of all the flips of 120 random programs of 3 to 9 variables (one or
two constraints, weights, flip limits): the same optimum, and the least violation where no
step meets the constraints (5 programs or more). The relaxation and the stopping rule against
values computed by hand; the orbits of the square group of 32² voxels, 16 of 4 voxels (the
diagonals) and the others of 8, the average over the group the mean over each orbit. On 32²
voxels (square symmetry, filter of 1.5 voxels), the bulk modulus at 50 % solid: binary at
every iteration, the volume coming down by 2 % of itself an iteration to exactly 512
voxels, at most 2 % of them flipping, 96.1 % of the bound (92.6 % on a grid twice as fine)
in 36 iterations, against 96.1 % (93.0 %) for BESO at 0.504 and 98.1 % (95.6 %) for MMA at
its thresholded volume of 0.520; the conductivity at 40 % (408 voxels: 409.6 is no sum of
orbits), 96.4 % (94.6 %) in 33 iterations against 98.3 % (BESO), 98.1 % (HCA) and 98.7 %
(MMA); no hinges. The conductor of 0.3 along x kept below 0.05 across (orthotropic, filter
of 2 voxels, at most 40 % of the cell): 0.299 and 0.000 with 35 % of the cell, as MMA's
0.302 and 0.000 with 31 %; crossing its target back and forth it did not settle in 120
iterations. The objective `target_conductivity` is beyond it from its default start: of 18 cells of
16² to 48² voxels (same symmetry, filter and volume; targets of 0.3 and 0.1, of 0.2 and 0.05, and of
0.25 along x alone), 14 ended without a path along x and 3 more without one along y, settled there,
as the estimates no longer say where to lay one again; MMA kept them all in 17. A warning says so.
Units: 26 Boolean spheres (radius 0.15 of the box, 40 %, seed 3) on 20³, the
largest $k_x$ at the volume of the design of MMA in place (0.256, bounded by 0.25): the
presences 0 or 1 at every step, two flips at most, 21 spheres kept and 1.007 of MMA's $k_x$
in 13 iterations (a filter of 3 voxels, their radius); on two other realizations (36 and 32
spheres), 0.969 and 0.977 (0.946 and 0.984 with a filter of 1.5 voxels).

**Against the papers** (`tests/test_optimization.py`, slow). Of the problems of Sivapuram et
al. (2018), those of their §6.1 that a volume bounds are posed as theirs: 100² voxels, from
the solid with a hole of 2² voxels at its centre (bulk modulus and $D_{33}$) or of 8² voxels
(conductivity; their Fig. 2), their filter radius, $\beta = \delta$, no symmetry, and their
solid, $E = 1$ and $\nu = 0.3$ in plane stress (here the in-plane block of a prismatic cell of
$E = 1.6/1.69$ and $\nu = 0.3/1.3$, which is the same), conducting 1. Their values against
those of TOBS here, as fractions of the bound of Hashin and Shtrikman where there is one
(0.1852 for the bulk modulus at 50 %, which they round to 0.18; 1/3 for the conductivity),
and the iterations from the start, as their figures count them:

| problem (filter, $\beta = \delta$) | theirs | no symmetry | square symmetry | the defaults here |
| --- | --- | --- | --- | --- |
| bulk modulus, $V \le 0.5$ (5, 0.02) | 0.1794 (96.9 %), 39 | 0.1779 (96.1 %), 47 | 0.1792 (96.7 %), 46 | 0.1799 (97.1 %), 36, 40 hinges |
| $D_{33}$, $V \le 0.45$ (5, 0.02) | 0.1249, 42 | 0.1256, 56 | 0.1268, 47 | 0.1228, 32 |
| conductivity, $V \le 0.5$ (12, 0.04) | 0.3322 (99.7 %), 21 | 0.3303 (99.1 %), 26 | 0.3305 (99.2 %), 26 | |
| conductivity, $V \le 0.5$ (12, 0.02) | 0.3327 (99.8 %), 38 | 0.3306 (99.2 %), 43 | 0.3314 (99.4 %), 45 | 0.3282 (98.5 %), 26 |

The defaults are the start from the void ball, a filter of 1.5 voxels, the square symmetry
and $\beta = \delta = 0.02$; two mirror planes gave the bulk modulus 0.1775 (95.8 %). Posed
as theirs, every value lies within 0.9 % of theirs, the bulk modulus and the conductivities
below and $D_{33}$ above; with the square symmetry within 1.5 %, with the defaults 1.7 %. The
volume comes down as theirs, at its bound after 35, 40, 17 and 34 iterations (theirs after
34, 39, 17 and 34, read off their figures 3 to 6), and the window of 5 iterations then takes
9 to 16 more, where they stopped after 3 to 5 by a rule they do not give. The designs of
$D_{33}$ are theirs, a diamond with four slits along the diagonals; the bulk moduli have more
and smaller holes than theirs, as the filter of the papers, averages at the nodes and then
weights over the radius (their eqs. 20 and 21, that of BESO), smooths more than the linear
hat of the same radius; the conductors with $\delta = 0.04$ have a grid of four holes a cell
where theirs have one hole and voids at the corners, and those with $\delta = 0.02$ that hole
and those voids where theirs have one large hole. With the tangents of the void (above), the
bulk modulus fell to 0.0537 and 0.0847. Their bulk modulus at 20 % under constraints of
isotropy (figure 7: 120² voxels from a hole of 2², a filter of 6 voxels, $\beta = 0.02$,
$\delta = 0.01$; 0.0566 against a bound of 0.0575) cannot be posed, as `CellOptimization`
takes no such constraints; with the square symmetry in their place, TOBS here reached 0.0566
too (98.5 %, 163 iterations, 17 minutes: not a test), with their design, an octagon held by
two bars to each side, which meets their constraints as they bound them (the violation of
square symmetry 0, that of isotropy $(C_{11} + C_{22} - 2C_{12} - 4C_{66})^2 = 1.2 \cdot
10^{-5} \le 10^{-4}$), its $C_{66}$ though 1.4 times the $(C_{11} - C_{12})/2$ of isotropy:
a bound of $10^{-4}$ on the square of a difference of moduli of 0.05 is loose. Open: the
other problems of the paper minimize the volume under bounds of the bulk and shear moduli,
$D_{33}$ and the conductivity, with the violations of square or cubic symmetry and of
isotropy as constraints (§6.2 and §6.3, figures 8 to 40, in the plane and on 40³ voxels):
`CellOptimization` has no objective of the volume and no such constraints.

**Units in place, binary and relaxed.** `examples/unit_designs.py --kinds binary` sets TOBS
on the three ground sets of §323 against their designs in place by MMA (its table), at the
same volumes and evaluated alike from their geometry on grids twice as fine. For the largest
$k_x$ over the bound of Wiener: the 397 particles 0.241 (267 kept; MMA 0.24), not settled in
300 iterations (with a filter of 1.5 voxels or 2 % of flips, 0.241 and 0.239 in 25); the 85
fibres 0.299 (54 kept, 26 iterations; MMA 0.31); the 100 grains 0.734 (29 kept, 18
iterations; MMA 0.65), in 6, 1 and 0.3 minutes on two cores. The method that keeps every unit
whole at every step does as well as the relaxed one on the particles, a little less well on
the fibres and better on the grains: a choice among whole units has local optima, which each
method meets in its own way.

The conductors insulated across of the same script (a target along x and maxima across,
§323) part the methods more. TOBS meets the maxima everywhere, but of the targets along x
the particles reach 0.41 with 0.207 of the cell (MMA in place: 0.96 with 0.237), the fibres
0.64 with 0.161 (0.79 with 0.178) and the grains 1.03 with 0.258 (0.88 with 0.288; 36, 130
and 300 iterations, the last not settled). Its first steps bring the conductivities
across down from those of the whole ground set, as the relaxation asks of the constraints
violated, by removing the units that the first-order estimates find the cheapest along x,
and these cut the paths along x with them. On 54 Cox particles on 20³ (a target of 0.0488
along x, at most 0.0037 across), TOBS ends at 0.004 along x where MMA reaches 0.040, whatever
its relaxation (0.02 or 0.1) and flip limit (0.05 or 0.2). The voxels of the cell above,
which start from a void ball, kept their paths. Constraints far from met at the start favour
the relaxed designs, which thin every unit at once before choosing.

**In space, and limits.** On 24³ voxels at 30 % (cubic symmetry), the bulk modulus by TOBS
reaches 85.9 % of the bound (83.1 % twice as fine; filter of 2 voxels), by BESO 88.0 %
(86.1 %) and by MMA 96.8 % (93.4 %; projection up to 8): the binary designs, which follow the
volume down, trail in space. Filters of 1.5 voxels give the binary designs hundreds of hinges
there (192 to 504). TOBS found no auxetic cell of 32² voxels from the void ball (Poisson's
ratios of 0.03 to 0.09 at 35 %, where MMA reaches −0.87 to −0.89 on finer grids, §18): its
authors design microstructures for the least volume under constraints of moduli and
conductivity (Sivapuram, Picelli & Xie 2018).
