# 323. Designs of units: particles, fibres and grains kept or removed whole (`optimization.units`)

**The units.** A design of voxels (§18) turns the clusters of a Cox model, a network of
fibres or the grains of a polycrystal into free shapes; a design of units keeps them made of
their units, as the ground structures of trusses keep their bars (Dorn, Gomory & Greenberg
1964). The units are those of the morphology it starts from, its ground set: its spheres
(the particles of Boolean or Cox models and of packings); its segments, a chain of
segments being one fibre (consecutive segments joined end to start, within the periods of
the box, of the same radius, at a joint that no third segment shares: a curved fibre;
the joints of lattices, of three struts or more, end the chains, so that each strut is a
unit); or the grains of a tessellation (its cells; a grain of seeds gathers several).
`groups` gathers spheres and segments otherwise, into the particles of an aggregate, say.

**The density.** Every unit $i$ has a presence $x_i \in [0, 1]$, projected by
$y_i = H_\beta(x_i)$ (the Heaviside function of §18 at 1/2, its sharpness doubled from 1
up to `projection`, 32 by default). With $a_{ie}$ the fraction of voxel $e$ inside unit
$i$ (4³ samples per voxel, the periodic images of the unit included, a sample inside two
of its primitives counted once), units that may overlap give

$$\rho_e = 1 - \prod_i \left(1 - a_{ie}\, y_i\right), \qquad \frac{\partial \rho_e}{\partial
y_i} = a_{ie} \prod_{j \ne i} \left(1 - a_{je}\, y_j\right)$$

the probability that the voxel is covered when every unit is kept independently with
probability $y_i$: the relaxation is the coverage of an independent thinning of the units,
a random set, and at presences of 0 or 1 the coverage of the units kept (exact in the
voxels that one unit covers; where several share a voxel, the product takes them as
independent). The products are sums of logarithms, the factors that vanish (a voxel inside
a unit present) counted apart. Grains tile the cell, and their sum is exact:

$$\rho_e = \sum_i a_{ie}\, y_i, \qquad \frac{\partial \rho_e}{\partial y_i} = a_{ie}.$$

The voxels conduct or stiffen as $\varepsilon + (1 - \varepsilon) \rho_e^p$ times the
units, the matrix (or the grains removed) at $\varepsilon$; the derivatives of the
objectives (§18, §322) and of the volume reach the presences through these maps, checked
against finite differences to $10^{-5}$ for particles, fibres and grains, presences of 1
included. The method of moving asymptotes updates the presences; the volume fraction
bounds that of the units kept (that of the start by default: no bound when all its units
are there); a random set has no symmetry, and the units, their own scale, need no filter.
The design is the units of presence above 1/2, every one whole, a morphology of the kind
of the start (`UnitDesign.to_microstructure`: the spheres and segments kept, or the
tessellation with the grains kept in phase 1 and the others in phase 0). The grid is in
space, its voxels cubic. Removing units only lowers the conductivities, since the
homogenized tensor grows with the conductivity of every voxel (its variational
principle): a target above the conductivities of all the units along an axis is told,
and the design comes as close as it can.

**Partly covered voxels.** The contacts of the units carry the flux, and near their rims
they are thinner than a voxel. The $p$-th power of the coverage ($p = 3$) is the rule of
the optimization and of the tensor of the design: on a Cox model of 397 particles (radius
0.07 of the cell, in aggregates of radius 0.2 at 50 %, 60 % of particles within them; 3.4
voxels per radius on 48³), it overestimates the conductivities of the particles voxelized
three times finer (144³, thresholded) by 3 to 12 % (−1 to 6 % on 64³), where the threshold
of the coverage at 1/2 overestimates them by 23 to 39 % (16 to 27 %). The check on a grid
twice as fine (`refined_properties`) keeps the rule and the matrix, with as many samples
per unit of length. Below 2 voxels per radius (for grains, half the edge of the cube of
their mean volume) a warning asks for a finer grid.

**Checks.** The target conductivities are a conductor along x insulated across, in units
of those of the units, the cells periodic boxes of side 1 cut into 48³ voxels (40³ for the
grains).

| Units | Ground set | Target | Kept | Design | Twice as fine |
|---|---|---|---|---|---|
| particles | Cox model above, seed 11 | (0.06, 0.005, 0.005) | 268 of 397 | (0.0605, 0.0050, 0.0050): 12.2 | (0.0575, 0.0042, 0.0044): 13.6 |
| fibres | curved fibres: radius 0.045, length 0.6, persistence 1, 4 segments, 30 %, seed 1 | (0.054, 0.006, 0.006) | 56 of 85 | (0.0493, 0.0068, 0.0085): 7.2 | (0.0523, 0.0062, 0.0069): 8.4 |
| grains | Voronoi, 100 cells, seed 3, at most 35 % | (0.2, 0.01, 0.01) | 37 of 100 | (0.199, 0.0041, 0.0026): 77 | (0.206, 0.0037, 0.0025): 84 |

The conductivities of the design are given with their anisotropy, the largest over the
least; 111, 189 and 71 iterations (about 4, 8 and 1 min on 4 cores). The fibres kept lean
toward x: the mean of $(e \cdot x)^2$ over their directions $e$ from end to end rises from
0.31 to 0.37 (1/3 for isotropic fibres), while those along y and z fall. The grains kept,
28 % of the cell (the bound of 35 % is not needed), form paths along x. The target (0.06, 0.02, 0.02) of the
particles is reached too, (0.060, 0.019, 0.020) with 235 of them, but gives (0.055, 0.014,
0.014) on 96³: a weak conduction across runs through few contacts thinner than a voxel,
which the finer grid narrows. Targets that keep the contacts whole or cut them, as the
conductors insulated across, are robust; the others call for a finer grid.

**Moving units.** With `motion`, every unit that is not a grain also moves, whole (a
fibre with all its segments): its translation $t_i$, within `travel` of its start along
each axis (a quarter of the box by default) and by `step` voxels at most an iteration
(half a voxel; MMA with a move limit of its own for each variable), joins its presence.
The coverage is then smoothed across the surfaces of the units over a voxel $w$,

$$a_{ie} = \frac{1}{S} \sum_{s \in e} H_w\!\left(r_i - d_{is}\right), \qquad
\frac{\partial a_{ie}}{\partial t_i} = \frac{1}{S} \sum_{s \in e} H_w'\!\left(r_i -
d_{is}\right) \frac{p_s - q_{is}}{d_{is}}$$

over the $S$ samples $p_s$ of the voxel, $d_{is}$ their distance to the centre or the axis
of the unit and $q_{is}$ its point nearest to them ($H_w$ a smooth step of width $w$; for
flat caps, a radial step times an axial one), so that the derivatives
$\partial \rho_e / \partial t_i = y_i \prod_{j \ne i}(1 - a_{je} y_j)\, \partial
a_{ie} / \partial t_i$ exist (checked against finite differences to $10^{-5}$ for
spheres and for segments of round and flat caps); the smoothing adds about 3 % to the
volume of a particle of 2.4 voxels of radius. Units that move may conduct more than at the
start: no target is told out of reach. A `hard_core` $\lambda$ (particles) keeps the
centres of two particles present $\lambda (r_i + r_j)$ apart, by the constraint
$\sum_{i<j} y_i y_j (1 - d_{ij} / \lambda (r_i + r_j))_+^2 \le 0.02^2$ (a pair 2 % short
at most): $\lambda = 1$ for particles that touch without entering each other. The design
is the units kept where they moved, their tensor that of their exact coverage, the move
of each unit the history's `moved` (in voxels).

With `turn`, the units turn too, rigidly about their pivots (the mean of their centres and
ends): a rotation vector $\theta_i$ per unit that can turn (fibres, struts, groups of
particles; a lone sphere turns into itself), within `turn_limit` degrees about each axis
(90 by default: a fibre reaches any direction), its ends moving by `step` voxels at most an
iteration. An end $p$ of a primitive goes to $c_i + R(\theta_i)(p - c_i) + t_i$
(Rodrigues' formula), and the smoothed coverage has its derivatives with respect to the two
ends of each primitive (a sample's nearest point on the axis, a fraction $1 - \tau$ of the
way from the end $b$, gives $(1 - \tau)$ of the derivative to $a$ and $\tau$ to $b$; for
flat caps, the radial and the axial steps each their own), carried to the rotation vector
by

$$\frac{\partial\, R(\theta) v}{\partial \theta} = -R(\theta)\, [v]_\times\,
\frac{\theta \theta^T + (R(\theta)^T - I) [\theta]_\times}{|\theta|^2}$$

($-[v]_\times$ at $\theta = 0$; Gallego & Yezzi 2015), all checked against finite
differences to $10^{-6}$ for straight fibres of round and flat caps, curved fibres and
groups of spheres. The segments of a curved fibre are first brought into one periodic image,
joined end to start, so that it turns rigidly: its joints stay joined and its segments keep
their lengths. On 18 curved fibres (radius 0.07 of the box, length 0.6, three segments,
17 %), for the largest $k_x$ on 24³: 0.014 in place, 0.101 moving, 0.136 moving and turning
(on 48³), the mean of $(e \cdot x)^2$ over their segments rising from 0.31 to 0.66. This is the place of the feature mapping
methods, which move and size a few components of a design (moving morphable components,
Guo, Zhang & Zhong 2014; geometry projection, Norato, Bell & Tortorelli 2015), here every
unit of a random microstructure.

**Moving grains.** Grains move by their germs (all the germs of a grain of seeds by its
translation), and their faces follow. The cells are then soft, every face blurred over a
voxel. With

$$d_{ck}(x) = \frac{\pi_k(x) - \pi_c(x)}{2\, |g_c - g_k|}, \qquad \pi_c(x) = |x - g_c|^2 - w_c$$

the distance of a sample $x$ to the face of cells $c$ and $k$ (the plane of equal power
distances, positive on the side of $c$; $w_c$ the weight of a Laguerre cell, 0 for Voronoi
cells), cell $c$ weighs

$$p_c(x) = \frac{q_c}{\sum_k q_k}, \qquad q_c = \prod_{k \ne c} S\!\left(\frac{d_{ck}(x)}
{\varepsilon}\right)$$

with $S$ rising from 0 at −1 to 1 at 1 by a smooth step ($S(-t) = 1 - S(t)$) and
$\varepsilon$ half a voxel, and $\rho(x) = \sum_c p_c(x)\, y_c$, a voxel the mean over its
2³ samples. Deep in a cell a sample weighs 1 there and 0 elsewhere. Across a face of two
cells alone, $p_c = S(d_{ck}/\varepsilon)$, symmetric about 1/2, so the soft cells tile
the box and keep the volume of each cell, but near its edges (within 2.3 % of the exact
cells of 40 Voronoi grains on 20³, 5.5 % once moved). No minimum enters the weights, which
are smooth, and a
sample sees only the germs within $4\varepsilon$ of its nearest one (in the distances of a
k-d tree, lifted to four dimensions for Laguerre cells, §4): one inside a cell, a few near
its faces and edges. Then, for each ordered pair of cells near a sample,

$$\frac{\partial \rho}{\partial d_{ab}} = \frac{y_a - \rho}{\sum_k q_k}\,
\frac{S'(d_{ab}/\varepsilon)}{\varepsilon} \prod_{k \ne a, b} S\!\left(\frac{d_{ak}}
{\varepsilon}\right), \qquad \frac{\partial d_{ab}}{\partial g_a} = \frac{v_a - d_{ab}\,
e_{ab}}{|g_a - g_b|}, \qquad \frac{\partial d_{ab}}{\partial g_b} = \frac{d_{ab}\, e_{ab} -
v_b}{|g_a - g_b|}$$

($v = x - g$, to the nearest image, and $e_{ab} = (g_a - g_b)/|g_a - g_b|$): nothing but at
the faces between grains of different presences, checked against finite differences to
$10^{-8}$ for Voronoi and Laguerre cells and for grains of seeds. Two other weights failed.
A softmax of the power distances never vanishes, and needs 15 to 48 germs a sample to be
exact: keeping the nearest made jumps. Weights by the power distance beyond the least had
kinks where the nearest germ changes, and turned over a band of width inversely
proportional to the distance of the germs: two germs brought close together blurred their
face over many voxels, and the volume of a soft cell strayed from that of its exact cell
(by 80 % for one grain). The design is the tessellation of the germs moved, brought back
into the box (with the centres of the seeds of grains of seeds), its tensor that of its
exact cells. A start of grains all of one phase, a polycrystal, is a uniform density that
no derivative makes uneven: the presences then start at random about the volume fraction.

Moving a germ reshapes its grain and those around it, a grain growing where the germs
around it move away: the design is a tessellation of the same kind and of as many cells,
its grains of other sizes. `size_limit` $f$ keeps the volume $V_u$ of every grain $u$,
kept or not, within a factor $f$ of its volume at the start $V_u^0$, one constraint a grain,

$$\left(\frac{\ln(V_u / V_u^0)}{\ln f}\right)^2 \le 1, \qquad \frac{\partial V_u}{\partial
d_{cb}} = \frac{1}{S} \sum_s \sum_{a \in u} \left([a = c] - p_a\right) \frac{\partial
q_c / \partial d_{cb}}{\sum_k q_k}$$

(the volumes those of the soft cells, in voxels, over the samples $s$, $S$ per voxel), the
derivatives of the volumes with respect to all the germs summing to 0 over the grains, as
they fill the box whatever the germs. Constraints that aggregate the grains failed: the sum
of the squares of the excesses over the bounds has no derivative until a grain meets its
bound, and their soft maximum mixes the grains; MMA let the grains overshoot by 20 to 50 %.
Germs that move come together: of 100 Voronoi grains on 40³, 9 to 12 pairs of germs ended
closer than a voxel (0.01 at least; one pair at the start, 0.55 voxel apart), the optimizer
splitting a region by the face of two nearly coincident germs, of an orientation free to
choose. The volumes of their cells then jump at the slightest move (a grain at 5.3 times its
volume, the derivatives of its constraint at 2·10⁴), and no bound holds them. Under a size
limit the germs of two grains therefore come no closer than a quarter of the mean spacing of
the germs, or than they were at the start: $\big(\sum (1 - d_{ij}/d^{min}_{ij})_+^2
\big)^{1/2} \le 0.02$ over the pairs of germs of different grains. Its square, as for the
hard cores of particles, gave constraints of 600 and more for pairs half their distance
short (pairs of fine grains both removed, which nothing in the objective holds apart),
whose subproblem MMA's interior points no longer solved in reasonable time; the norm has
bounded slopes. The continuation steps of the projection restart the asymptotes of the presences alone:
restarting those of the translations let every germ take a full step at once, the volumes
past their bounds. The first iterations still overshoot the bound (to 1.42 for 1.25), before
the constraints hold it, and the design is the last point evaluated, as the step after it,
never evaluated, may throw sizes past their bounds. On 40 Voronoi grains, 35 % of them in
phase 1 at random, for the largest $k_x$ at a volume of 0.35 on 20³: 0.21 in place (0.58 of
the bound of Wiener), 0.33 moving (0.94), the conductivities across falling from 0.08 and
0.10 to 0.003, but a grain 3 times its volume; within 1.25 or 1.5 of their volumes, 0.33
still (0.94), the exact cells within 1.30 and 1.57. The weights of Laguerre cells, which
size the grains, are variables of the same kind (below).

**How large a bound.** Grain sizes spread widely in polycrystals: the Poisson–Voronoi cells
of the start already span a factor of 8 in volume (a coefficient of variation of 0.42),
lognormal laws of grain sizes more, and bimodal polycrystals and the harmonic structures of
metals sintered from milled powders (§179) hold coarse and fine grains 5 to 10 times apart
in diameter, 100 to 1000 times in volume. A bound relative to each grain's start keeps such
a start in kind, its modes apart while $f^2$ stays below the ratio of their volumes, and
lets grains of one size turn bimodal up to $f^2$ in volume. On the 100 grains of the
comparison below, for the largest $k_x$, every bound from 1.25 to 8 gives 0.97 of the bound
of Wiener, as free grains do, the grains using what the bound allows (1.25, 2.00, 3.99 and
4.31 at most for 8). On a bimodal start, 100 Laguerre cells of packed spheres of radii 1 and
3 (15 coarse grains of 5.2 times the volume of the 85 fine ones, half of the volume each),
35 % of them in phase 1 at random, on 24³: 0.53 in place, 0.96 free but the modes mixed
(the smallest coarse grain 0.43 of the largest fine one) and a grain emptied (193 times
smaller: a Laguerre cell may vanish), 0.95 within 4 or 2, the modes kept apart (1.14 and
1.00). Bounds of 2 to 10 suit polycrystals; 1.25 keeps the sizes nearly as they are.

**Weighing grains.** With `weights`, the weight of each grain varies too (that of its
Laguerre cells, 0 at first for Voronoi cells, all the cells of a grain of seeds by the
same), within `weight_limit` times $D^2$ (1 by default). A face of cells $a$ and $b$ lies
where $\pi_a = \pi_b$, so that a cell weighing more pushes its faces away,

$$\frac{\partial d_{ab}}{\partial w_a} = \frac{1}{2\, |g_a - g_b|} = -\frac{\partial d_{ab}}
{\partial w_b},$$

carried by the kernels of the germs (checked against finite differences to $10^{-8}$; all
the weights raised alike move no face, and the derivatives of the volumes sum to 0 along
that direction). A face moves by the changes of weight of its two cells over twice the
distance of their germs, so that the weight of each grain changes an iteration by the
distance to the nearest germ of another grain times `step` at most: a step fixed by the
mean spacing emptied, at the first iteration, a grain whose germ had a neighbour a voxel
away, and a cell once empty has no derivative left to bring it back. The design is the
Laguerre tessellation of the weights found, all raised alike to be none negative (which
changes no cell). On the 40 Voronoi grains above, for the largest $k_x$ on 20³: the weights
alone, the germs where they are, 0.90 of the bound of Wiener (0.58 in place), but four
grains emptied (a Laguerre cell vanishes once its weight falls far enough below those
around it); the weights and the germs, 0.94, as the germs alone, two grains emptied; within
4 of their volumes, 0.95, the exact cells within 4.38, the weights moving faces by 0.76
voxels.

**Units against voxels.** `examples/unit_designs.py` sets each ground set of the checks
against designs of voxels of the same volume (that of its units kept in place for a first
form of the conductor insulated across, below: 0.270, 0.202 and 0.287) and of features of
the size of the units (a filter of their radius), started from the densities of the
ground set (the grains from a mosaic of 35 % of them in phase 1 at random, as a solid of
grains alone gives the voxels a uniform start, which no gradient breaks), all evaluated
alike from their geometry on a grid twice as fine. Two problems: the conductor insulated
across, a target along x and maxima across (`max_conductivity`, §322: 0.06, 0.054 and 0.2
along x, at most 0.005, 0.006 and 0.01 across; the volume each design needs and the
conductivity it reaches along x), and the largest $k_x$ at the volume of the comparison,
over the bound of Wiener (the volume fraction: rods along x). The units in place take the
better of two starts for the largest $k_x$, the ground set and their design insulated
across, as a choice among whole units has local optima. The particles also move freely,
and apart (hard cores of 0.9); the fibres move whole, and move and turn; the grains move by
their germs, freely, and within a factor of 4 of their volumes (`size_limit` 4), their
Laguerre weights varying too or not (`weighted`).

| Ground set (volume) | Insulated: in place | moving | apart / turning / bounded | weighted | voxels | Largest $k_x$: in place | moving | apart / turning / bounded | weighted | voxels |
|---|---|---|---|---|---|---|---|---|---|---|
| particles (0.270) | 0.237 (0.96) | 0.138 | 0.207 (0.83) | | 0.071 | 0.24 | 0.94 | 0.65 | | 0.99 |
| fibres (0.202) | 0.178 (0.79) | 0.143 | 0.134 | | 0.063 | 0.31 | 0.64 | 0.83 | | 0.97 |
| grains (0.287) | 0.288 (0.88) | 0.214 | 0.238 | 0.221 (0.96) | 0.206 | 0.65 | 0.97 | 0.97 | 0.98 | 0.99 |

The volume each insulated conductor uses, every one below its maxima across (at 0.17 to
0.91 of them), and, where it falls short of its target along x by more than 3 %, the
fraction of it reached; the others reach 0.97 to 1.09 of it. A first form of the problem,
targets of three conductivities, $(0.06, 0.005, 0.005)$ and the like, missed: the least
squares of §322 weigh the targets across 400 times less than the one along x, so that
designs ended 20 to 70 % above them (the grains within bounds), or 80 % below (the free
grains), at little cost to the objective, which a target counts alike.

The voxel designs reach the bound of Wiener with rods along x and meet the insulated
conductors with 30 to 72 % of the material of the units in place, which fall short along x
(by 4 to 21 %) to stay below the maxima across. The units in place, a choice among what one
realization holds, reach a quarter (particles) to two thirds (grains) of the bound: what
keeping the units where they are costs. Moving them takes most of it back: the particles
gather into rods along x, of spheres entering each other (0.94 of the bound) or held apart
by their hard cores (0.65); the fibres reach 0.64 when they translate and keep their
directions, 0.83 when they also turn, the mean of $(e \cdot x)^2$ over their segments
rising from 0.32 (the network) and 0.39 (moving) to 0.63; the grains, moving their germs,
form a slab along x (0.97), freely (24 of the 100 grains, one 4 times its volume, 12 pairs
of germs less than a voxel apart) or within a factor of 4 of their volumes (0.97 still, the
exact cells within 4.06), and 0.98 weighing too (within 4.38). The units that move also
meet the insulated conductors with less material than in place: the particles 0.138 (0.207
apart, 17 % short along x), the fibres 0.143 and 0.134 turning, the grains 0.214 free,
0.238 within a factor of 4 of their sizes and 0.221 weighing too (4 % short along x, 16
grains kept of 1.5 times the volume of the others), the voxels 0.206. The designs that move
stop at 300 iterations, not converged, but the grains within bounds for the largest $k_x$
at 208 to 300 (4 to 25 min each at 48³, the grains 3 to 30 min at 40³). The largest $k_x$
of the grains in place was 0.73 from the first insulated design as a start, 0.65 from the
ground set, the better of the two starts now: one more sign of the local optima of the
choice among whole units.

**Toward the design of random models.** The presences of the relaxation are the
probabilities of an independent thinning of the units of one realization. Thinning the
germs of a model with a probability that varies in space is a model of its own (an
inhomogeneous Boolean or Cox model): designing that probability, the intensity of the
model, for the properties of its realizations, rather than one realization, is the step
that this design of units prepares; §324 takes it.
