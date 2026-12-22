# 55. Percolation thresholds (`analysis.percolation`)

**Criteria.** A phase percolates along an axis when one of its components, through 6
(faces), 18 (and edges) or 26 (and corners) neighbours, joins the two faces normal to the
axis inside the box: the flags of `connected_components` and the measures
`percolates_<axis>` (the periodic merging of components changes their number and sizes,
not these flags). On a periodic image `percolation_threshold` asks instead whether a
component wraps around the box: the components labelled inside the box are joined by the
pairs of neighbours across the faces, each with the shift $s \in \{-1, 0, 1\}^3$ of the
box it reaches, and a union-find keeps the box $t$ of the copy of each component relative
to that of its root (as Newman & Ziff (2001) follow the displacements of the sites); a
pair within one component whose copies differ, $w = t_u + s - t_v \neq 0$, closes a cycle
around the torus, and the component tiles into a cluster unbounded along the axes where
$w_i \neq 0$, an infinite cluster of the periodic medium. Neither criterion implies the
other: a staircase joins the faces normal to $x$ without wrapping, a helix through the
faces wraps along $x$ and $y$ with no component joining them. `axis` takes one axis, or
`"any"` or `"all"` of the three.

**Forest fire.** `burn(image, phase, axis)` is the burning algorithm of Herrmann, Hong &
Stanley (1984), the forest fire of Stauffer & Aharony (1994): the phase voxels of the face
at 0 normal to the axis catch fire at time 0, and at each step the fire spreads to the
unburnt phase voxels among the 6, 18 or 26 neighbours of those burning, the transverse
directions wrapping around a periodic image, never the axis. The phase percolates along
the axis when the fire reaches the opposite face, at the step $t$ that is the chemical
distance between the faces, the number of steps of the shortest path through the phase:
$n - 1$ for a straight channel $n$ voxels long, $2n - 3$ for a staircase through faces
and $n - 1$ through edges, $n + m - 2$ for a corridor $m$ voxels across the box and $n$
through its periodic faces (the tests). A compiled breadth-first search queues each voxel
once (flat indices; the offsets of the neighbours precomputed, flat for the voxels off the
faces; one array of times, $-1$ in the unburnt phase) and stops at the end of the step at
which the opposite face is reached, unless `full` asks for the whole clusters lit on the
face and their burning times; `front[t]` counts the voxels that catch fire at step $t$.
It costs the voxels burnt, where the labels label the whole image: on $128^3$ voxels
through faces, 6 ms against 45 ms below $p_c$ (0.30), 9 ms against 47 ms at $p_c$ (the
fire across in 486 steps), 17 against 49 at 0.33 and 30 against 53 at 0.40 (31 against
61 for the wrapping on periodic images). With `method="fire"`, `percolation_threshold`
takes it as the criterion: face to face along the axis, through the transverse faces of a
periodic image, a cluster crossing the slab that the image tiles transversally. On open
boundaries it decides exactly as the labels (the same bisection, 0.3162 on $48^3$ voxels;
checked on 200 small lattices, and against scipy's components of the graph wrapping
transversally on periodic ones). On periodic images the wrapping implies it: along the
lift of a cycle winding around the box along the axis, whose coordinate along the axis
changes by at most one a step, the stretch from the last visit to $kn - 1$ before the
first to $kn + n - 1$ stays within $[kn, kn + n - 1]$, a path from face to face of one
box; not conversely (the staircase), so that the estimate of the fire lies at or below
theirs, 0.3084 against 0.3162 on $48^3$ voxels (seed 0).

**Estimator.** For a family `generate(fraction, rng)` of images (site percolation, each
voxel in the phase with probability $p$; a Boolean model at a volume fraction), $P_N(f)$
is the fraction of $N$ images that percolate, and the threshold is where $P_N$ crosses
1/2: from bounds on either side of 1/2 ($P_N$ rising or falling), the bracket is halved
until it is narrower than `tol`, and the estimate is its middle. Realization $i$ gets the
same random stream at every fraction (common random numbers, seeds
`SeedSequence(entropy, spawn_key=(..., i))`): a family that grows with $f$ for a given
stream, such as `rng.random(shape) < p`, percolates above a threshold $f_i$ of its own,
$P_N$ is monotone, and the estimate is the median of the $f_i$ (the
$\lceil N/2 \rceil$-th smallest: $P_N = 1/2$ counts as percolating).

**Finite-size bias.** On images $L$ voxels across, the $f_i$ spread over a window of
width $\propto L^{-1/\nu}$ ($\nu \approx 0.88$ in 3D; Stauffer & Aharony 1994), and the
1/2-crossing of a criterion lies off $p_c$ by a shift of the same order, whose sign
follows the crossing probability at $p_c$: below 1/2 along one axis and for all three
(the estimate above $p_c$), nearer 1/2 for any axis. The estimate is $p_c +
O(L^{-1/\nu})$, with a statistical error of the spread over $\sqrt N$. On site
percolation of the simple cubic lattice, $p_c = 0.3116080$ through faces (Lorenz & Ziff
1998) and $0.0976$ through 26 neighbours (Kurzawski & Malarz 2012), 9 realizations of
$48^3$ voxels give 0.3162 along $x$, open or periodic, and 0.0998 (seed 0, the tests);
over four seeds, the shift is about +0.003 along one axis (+0.0025 through 26
neighbours), -0.002 for any axis (+0.0005) and +0.006 for all three, the median of 9
spreads by 0.003 (0.002) from seed to seed, and single realizations by 0.007 (0.005 on
$64^3$ voxels). For a Boolean model of spheres ($\varphi_c = 0.2895$ in the continuum;
Rintoul & Torquato 1997) the voxels add a bias of their own: spheres closer than about a
voxel touch on the image (as for the Euler characteristic, §21), which lowers the
threshold, to 0.27 on $64^3$ voxels of a periodic box 16 radii across (4 voxels per
radius) and 0.28 on $96^3$ voxels (6 per radius), and to 0.26 on $96^3$ voxels of a box
24 radii across (4 per radius: the bias of the voxels, not that of the box, dominates).

The command `morphogen percolation CONFIG` estimates the threshold of the model of a run
configuration against one of its parameters (the volume fraction by default:
`analysis.percolation.family_from_config` draws the realizations in its domain and
voxelizes them on its grid), and the tool "Percolation threshold" of the tab Statistics
that of the model of a morphology of the workspace, with the curve of the probabilities
against the fraction; `--method fire` and the field "algorithm" of the tool take the
forest fire as the criterion.

The finite-size scaling (`analysis.percolation.percolation_scaling`) extrapolates the
threshold to the infinite medium. Near p_c the probability that a box L voxels across
percolates depends on the fraction through (p − p_c) L^{1/ν} only (Stauffer & Aharony
1994, ch. 4), so that it crosses 1/2 at p½(L) = p_c + a L^{−1/ν}. The amplitude a depends
on the criterion, the shape of the box and its boundaries: it is positive for one pair of
faces of an open cube (joined at p_c with a probability below 1/2), larger for the three
pairs, and slightly negative for any pair. The realizations' thresholds spread over a
width of the same order, and p½, their median under common random numbers, scatters by
about √(π/2) times that spread over √(realizations). The thresholds of several sizes are
fitted by least squares weighted by L^{2/ν}, the inverse variance of p½, with ν = 0.8765
(0.8765(16), Ballesteros et al. 1999; 0.88 in Stauffer & Aharony; universal, shared by the
lattices and by continuum percolation) or with ν fitted too. The variance of p_c adds that
of the fit, from its residuals, to that of the bisection (width²/12 per threshold). The
extrapolation trades the shift of the largest box for an amplified scatter, and pays where
the shift exceeds the scatter. For the sites of the cubic lattice from 16 to 48 voxels
(forest fire, tolerance 0.002), the three pairs of faces of an open cube are joined at p_c +
0.008 on 48³ voxels, and 9, 25 or 99 realizations extrapolate within 0.0034, 0.0022 or
0.0015 of p_c = 0.3116 (the scatter over 16 seeds, which the standard error matches). One
pair of faces, joined at p_c + 0.0036, needs a hundred realizations or more for as clear a
gain, and four sizes leave ν undetermined (1.0 ± 1). For the model of a configuration
(`family_from_config(..., sized=True)`, `morphogen percolation --sizes`, the field "box
sizes" of the tool), the box grows at the voxel size of the configuration, its domain
scaled: refining the grid of a fixed domain would converge to the threshold of that
domain, not to p_c, and the parameters of the model must be intensive. For periodic
images, the measure `connectivity` also reports the wrapping of phase 1 around the box
along each axis (`wraps_x`, `wraps_y`, `wraps_z`; `analysis.connectivity.wrapping`), which
is the percolation of the periodic medium. It sits beside the joining of the faces inside
the box (`percolates_*`), which neither implies it (a staircase) nor follows from it (a
helix).

**Two dimensions.** A planar image (one voxel along $z$, the 2D images of morphoGen)
percolates in its plane, along $x$ or $y$ (`"any"` and `"all"` over these two, never
trivially along $z$), through 4 (`connectivity` 4, or 6: the faces of a voxel one voxel
thick are its edges) or 8 (8, 18 or 26) neighbours, by the labels and by the fire. On a
rectangle of the square lattice the phase joins the sides normal to $x$ through 8
neighbours exactly when the other phase does not join those normal to $y$ through 4 (the
matching lattices of Sykes & Essam 1964; checked on 300 rectangles), whence $p_c = 1 -
0.592746 = 0.407254$ through 8 neighbours for $p_c = 0.59274621(13)$ through 4 (Newman &
Ziff 2000). A square is joined at $p_c$ with the probability 1/2 in the scaling limit (by
the same duality; Ziff 1992), and its 1/2-crossing lies off $p_c$ by much less than the
spread of the realizations: over four seeds, 99 realizations by the fire give $p_c -
0.0019 \pm 0.0010$ on $64^2$ sites, $-0.0004 \pm 0.0020$ on $128^2$ and $+0.0004 \pm
0.0012$ on $256^2$ through 4 neighbours, $+0.0004$, $+0.0002$ and $-0.0004$ ($\pm 0.002$)
through 8, the labels deciding as the fire. The exponent is $\nu = 4/3$ (exact; den Nijs
1979, Nienhuis 1982), the default of `percolation_scaling` for planar images: the
realizations' thresholds spread as $L^{-0.72}$ from 32 to 256 sites ($L^{-3/4}$), squares
from 32 to 256 sites (49 realizations, six seeds) extrapolate within 0.002 of $p_c$ ($a
\approx 0$), and rectangles twice as long as wide, joined the long way (with a probability
below 1/2 at $p_c$), cross 1/2 above $p_c$ by 0.006 on 256 sites across ($a \approx 0.36$)
and extrapolate within 0.002 of it, as their standard error (0.0018). A fitted $\nu$ stays
loose (1.6 ± 0.5 through 4 neighbours, 1.0 ± 0.15 through 8, from 8 sizes of 24 to 256
and 99 realizations). The sized family of a configuration one voxel thick grows in its
plane.

**Anisotropy.** Along a direction $n$ (in physical units for anisotropic voxels; in the
plane of a planar image), `burn_along` lights the fire across the core of the box along
$n$: the cylinder (in 2D the square) of the voxels whose centres lie within $R$ of the
axis through the centre of the box along $n$ and within $R$ of the centre along it, $R =
D/(2\sqrt 2)$ for the diameter $D$ of the ball inscribed in the box (its smallest edge).
This equilateral cylinder of the inscribed ball is congruent for every direction, so that
a medium isotropic in law crosses alike along all (up to the voxels of the core) and the
differences between directions are those of the medium, not of the box: the planes of
the box normal to a diagonal touch it at corners only, and a rotated image, resampled,
would change the topology of the phase. The phase voxels of the core within a step of a
neighbour of crossing its lower cap catch fire (one layer along an axis, as the face of
`burn`; ties, systematic along the diagonals, decided alike), and the phase percolates
along $n$ when the fire reaches those of the upper one, at the chemical distance across
the core. The core lies inside the box (the periodicity unused), spans $1/\sqrt 2$ of its
smallest edge and has the aspect of a cube (of a square, crossed at $p_c$ with the
probability 1/2); a direction and its opposite cross alike. The chemical distance follows
the metric of the lattice, which is not isotropic: through 4 neighbours a diagonal of the
square lattice is crossed by many staircases of one length, which the phase seldom blocks
all (on sites at $p = 0.65$ on $128^2$, 1.03 times the distance across the full core along
the diagonals against 1.34 along the axes). `directional_percolation` gives, along each
direction, the crossing, the chemical distance and the geometric tortuosity, which
compares them: as `geometric_tortuosity`, the mean Euclidean length of the shortest paths
through the phase (26 neighbours, 8 in 2D) from the lower cap to the voxels of the upper
one they reach, over that across the full core. Its detours stay a little cheaper along
the diagonals, whose steps they replace by shorter ones: 1.12 along the axes and 1.07 to
1.08 along the diagonals there (1.06 and 1.03 at $p = 0.8$; on $48^3$ sites at 0.4, 1.17
to 1.18, 1.11 and 1.09 to 1.10 along the axes, the face and the body diagonals). The
measure `directional_percolation` reports the crossings and tortuosities along the
lattice directions (`percolates_1-10`, `tortuosity_1-10`: 4 directions in 2D, 13 in 3D).

For a family, `percolation_anisotropy` bisects each realization (seeded as by
`percolation_threshold`) along every direction to a threshold of its own, the directions
bracketed alike sharing the images (a direction's thresholds do not depend on the others
bisected), and the thresholds are their medians (the estimate of `percolation_threshold`),
with the standard errors $\sqrt{\pi/2}\, s/\sqrt N$ of the median of $N$ normal values of
standard deviation $s$; samples beyond the bounds are $\pm\infty$ (layers never percolate
across). The directions are compared within each realization (common random numbers): the
deviations are the medians of the differences of a realization's thresholds from their
mean over the directions, and the ratio is that of its thresholds along the directions of
the extreme deviations, with the standard errors of these paired differences. A difference
of the medians along two directions would keep the scatter they share, the same
realization tending to be the median of both: on $32^3$ sites of the cubic lattice and 15
realizations it put the threshold along $y$ four (paired) standard errors below the others.
The threshold tensor $T$, $p(n) = n \cdot T \cdot n$, is fitted by least squares to the
paired thresholds (the median of the realizations' means plus the deviations; diagonal on
the axes alone), its eigenvalues (with the standard errors of the tensors of the
realizations projected on its principal directions, the shared scatter included) and
principal directions summarizing the anisotropy. In the infinite medium a homogeneous
medium of a finite range of correlation percolates from one threshold along every
direction, its infinite cluster unbounded along all; a box crosses sooner along the
elongation of the clusters, along which it is shorter in units of their correlation
length, and the thresholds of a box $L$ across differ by the order of their shift from
$p_c$, $L^{-1/\nu}$: the anisotropy of percolation of a specimen or an RVE of that size,
which vanishes with it unless the medium is disconnected along some directions.

Site percolation of the square lattice ($128^2$, 49 realizations; through 4 or 8
neighbours, along the 4 lattice directions or 8 sampled), of the cubic lattice ($48^3$, 25
realizations, the 13 lattice directions), Boolean discs (the sections of spheres of a slab
one voxel thick, $128^2$, 25 or 49 realizations, three seeds) and Boolean spheres ($48^3$,
25) have paired deviations within 1.7 standard errors and ratios within theirs of 1 (1.000
± 0.006 on the square lattice; thresholds 0.587 to 0.593 there, 0.318 to 0.324 on the
cubic lattice). Sites of $2 \times 1$ voxels (clusters elongated along $x$; $128^2$, 49
realizations) cross at 0.570 along $x$, 0.607 along $y$ and 0.589 to 0.590 along both
diagonals (alike, by the symmetry about $x$), deviations of $-6.8$ and $+6.4$ standard
errors along the axes and within 1.3 along the diagonals, the ratio $1.064 \pm 0.008$ and
the tensor smallest along $x$. Layers of sites separated by walls of the other phase
($48^3$, 25 realizations) percolate along the layers (0.53 to 0.54, below the 0.5927 of a
layer, any of about 17 sufficing) and along the body diagonals, within 45° of them (0.567
to 0.574), never across nor at 45° (infinite thresholds, the tensor undefined). Boolean
fibres aligned along $x$ (radius 0.5, length 6 in a box of 12, $48^3$ voxels, 25
realizations) cross from a volume fraction of 0.099 along $x$ against 0.40 to 0.42 across
(ratio $5.0 \pm 0.8$; eigenvalues 0.087, 0.40 and 0.45, the first along $x$), and their
sections (strips, $192^2$) from 0.25 against 0.90 (ratio $3.5 \pm 0.4$). The command
`morphogen percolation CONFIG --directions axes|lattice|N` and the field "anisotropy" of
the tool "Percolation threshold" (a rose of the thresholds against the angle in 2D, bars
per direction in 3D, with the quadratic form of the tensor) give them.

**Critical exponents of the effective properties.** Above $p_c$ the conductivity of the
percolating phase grows as $K \propto (p - p_c)^t$ and its elastic moduli as $(p -
p_c)^f$, the other phases insulating or void; the exponents are universal for lattices
and for continuum models whose contacts have no singular distribution: $t \approx 2.0$
($2.003 \pm 0.047$, $t/\nu = 2.276$; Gingold & Lobb 1990) and $f \approx 3.75$ in 3D, $t
\approx 1.30$ ($t/\nu = 0.9745 \pm 0.0015$; Grassberger 1999) and $f \approx 3.96$ in 2D
(the bond-bending model; Sahimi 1994), whose moduli vanish at the threshold of the
connectivity; networks of central forces become rigid above it, at a threshold of their
own and with exponents of their own (Jacobs & Thorpe 1995; Arbabi & Sahimi 1993), as the
voxels of the solvers do (below). In the Swiss cheese (a conducting matrix around
overlapping spherical voids) the narrow necks of the matrix between the voids, whose
widths have a density finite at zero, raise them in the continuum: $t + 1/2$ and $f +
5/2$ in 3D, $f + 3/2$ in 2D, $t$ unchanged in 2D (Halperin, Feng & Sen 1985).
`percolation_exponent(generate, sizes, threshold)` measures $t$ or $f$ by the
finite-size scaling at the threshold: at
$p_c$, in boxes $L$ across, the correlation length is cut by $L$ and the mean property
over the realizations scales as $\langle K \rangle \propto L^{-t/\nu}$ ($L^{-f/\nu}$;
Derrida & Vannimenus 1982). For each box size (at least 3; the sized family of
`percolation_scaling`, `family_from_config(..., sized=True)` for a configuration) the
realizations are drawn at the threshold, the phase conducting with $K = 1$ (bearing with
$E = 1$, $\nu = 0.3$) and the other phases at `contrast` times its properties; the
periodic FFT solver (§12, on the GPU with `device="auto"`, §35) gives the conductivity
along the axis, or the modulus $C_{xxxx}$ of a uniaxial strain along it (all the moduli
share $f$; Young's modulus would take six solutions). The logarithms of the means are
fitted against $\ln L$ by least squares weighted by their inverse variances, $(s /
\sqrt N)^2 / \langle K \rangle^2$, and the slope times $\nu$ (0.8765 in 3D, 4/3 in 2D) is
the exponent; its standard error is that of the weights, scaled by the root of the
reduced chi-square of the residuals when it exceeds 1 (corrections to scaling), and
`threshold_stderr` adds the error that the threshold's own leaves: the same images (common
random numbers) at $p_c \pm \sigma$ give two more exponents, half of whose difference is
`threshold_error`. A sweep (`fractions`, above $p_c + \sigma$) fits $\ln \langle K \rangle$
against $\ln(p - p_c)$ on every size, for comparison. The finite-size scaling is the
choice of the literature: every box contributes at the threshold, where the property is
critical, and the corrections are those of $L$ alone, where a sweep needs boxes much
larger than the correlation length over a window that ends with the critical region, so
narrow on images of a few hundred voxels that its exponent drifts with it (Kirkpatrick
1973 found $t = 1.6 \pm 0.1$ in 3D from such sweeps). Its price is the threshold, on
which the slope depends: an error $\sigma$ shifts $\ln \langle K \rangle$ by about
$\sigma\, \partial_p \ln \langle K \rangle \propto \sigma L^{1/\nu}$, more in the largest
boxes.

*The threshold of the solver.* The trilinear voxels of the FFT solvers join two voxels
through the nodes they share, a face, an edge or a corner: on $8^3$ voxels a staircase of
voxels touching at their corners conducts along $x$ as $2.6 \cdot 10^{-3}$ (through
edges $7.8 \cdot 10^{-3}$, a straight channel $1/64 = 1.6 \cdot 10^{-2}$) and bears a
uniaxial strain with $7.2 \cdot 10^{-4}$ ($3.9 \cdot 10^{-3}$, $1.6 \cdot 10^{-2}$), and
in 2D a diagonal of pixels conducts as $1/16$ against $1/8$ for a row. The conductivity
of the solver percolates through 26 neighbours (8 in 2D), and its threshold is that of
`percolation_scaling` with `connectivity=26` (the criteria extrapolate alike: the fire
face to face, faster than the wrapping of the labels on large planar images, 3.3 s on
$512^2$ pixels against 10 ms). In elasticity a corner is a ball joint and an edge a
hinge, about which the voxels turn: the moduli vanish where the joined voxels become
rigid, between the thresholds through 26 and 6 neighbours (8 and 4 in 2D), which no
connectivity gives and `rigidity_threshold` finds from the moduli (below). The corner
contacts lower the thresholds of the voxel images well below those of the continuum:
periodic Boolean discs of radius 4 pixels (squares of 64 to
512, 49 realizations, the fire, tolerance 0.002) percolate from an area fraction of $0.600
\pm 0.005$ through 8 neighbours and $0.633 \pm 0.006$ through 4 (continuum 0.6763; Mertens
& Moore 2012), the matrix around such discs from $0.367 \pm 0.006$ through 8 (continuum
$1 - 0.6763 = 0.3237$), spheres of radius 3 voxels (cubes of 24 to 96) from a volume
fraction of $0.186 \pm 0.004$ through 26 neighbours and $0.245 \pm 0.004$ through 6
(continuum 0.2895).

*The rigidity threshold.* Only a face (an edge in 2D) welds two voxels: the clusters
welded by their faces are rigid bodies, pinned together at the corners and edges between
them, and the moduli of the phase, the others void, do not vanish when bodies and joints
make a rigid network around the periodic box. This is the rigidity percolation of a
network of central forces (bodies and joints, or bars and joints; Jacobs & Thorpe 1995),
whose threshold lies above that of the connectivity, where the bond-bending forces of the
elastic lattices of the literature make every connected cluster rigid and the two
thresholds coincide. `rigidity_threshold(generate, sizes, lower, upper)` finds it from the
moduli: a realization bears when its modulus $C_{xxxx}$ of a uniaxial strain along the
axis, the other phases void (`contrast` 0), exceeds the `cut` (of the Young's modulus
of the phase); the fraction $p_{1/2}(L)$ at which half the realizations of the
boxes $L$ voxels across bear is bisected as for the connectivity (with common random
numbers, the median of the realizations' own thresholds; the realizations of
`percolation_scaling` from the same seed) and extrapolated as $p_{1/2}(L) = p_c + a
L^{-1/\nu}$ by its fit. The criterion is that of the moduli themselves, from the energy
of each solution, $\langle \sigma : \varepsilon \rangle$, which equals the stress average
$\langle \sigma_{xx} \rangle$ at the exact solution but is stationary: an upper bound of
the modulus whose error is of second order in that of the solution, where the stress
average's is of first order. A realization does not bear when its energy is at or under
the cut; above it, it bears when its stress average agrees with its energy within half of
it (the modulus resolved), and otherwise (`unresolved`) when two more solutions, the
element matrices perturbed at their round-off ($2.2 \cdot 10^{-16}$ of their entries),
leave the energy within 1 % (the voxels factorized; by the FFT solver, whose iterations
stop short of the round-off, when its stress average exceeds the cut). The criterion
wants solutions that have resolved the soft modes of the floppy images: the voxels
factorized iterate to $10^{-10}$ (`SOLVER_TOLS`; $10^{-8}$ for the FFT solver), and an
energy that bears under $1000$ times the cut is decided again by a solution at
$10^{-11}$, near the floor of the residual ($3 \cdot 10^{-12}$ to $1.2 \cdot 10^{-11}$;
`confirmed`). At $10^{-8}$, the tolerance of the first 3D measurements by the energies
(below), one to three iterations leave floppy images at energies of $10^{-13}$ to $2
\cdot 10^{-8}$ whose stress averages agree with them, which bear by the cut $10^{-12}$:
23 of 32 realizations of $32^3$ to $80^3$ voxels of the sites of the cubic lattice bore
from fractions lower by 0.0003 to 0.003 than at $10^{-10}$, where such energies fall to
$10^{-21}$ to $10^{-14}$. At $10^{-10}$ a few keep $10^{-12}$ to $3 \cdot 10^{-11}$, their
stress averages and their perturbations at the round-off agreeing with them (the
iterates, not the mechanisms, carry them), and fall under the cut at $10^{-11}$ ($7
\cdot 10^{-15}$ to $6 \cdot 10^{-13}$ on $64^3$ and $80^3$ voxels) or take stress averages
of the opposite sign (unresolved, then scattered by the perturbations), while a modulus
of $2.0 \cdot 10^{-12}$ on $64^3$ voxels stays to three digits at $10^{-11}$ and
$10^{-12}$. The moduli of the
realizations that bear spread down to that round-off on the large boxes, without the gap
of the small ones (below): the cut is the round-off of the moduli of the solver,
$10^{-8}$ by the FFT solver and $10^{-12}$ by the voxels factorized (`CUTS`), and a cut
too high biases $p_{1/2}(L)$ up as the moduli come down with the box. A cut that is a
multiple of a contrast $\delta$ would not do either: the realizations that do not bear
then take $\delta$ times an
enhancement that rises steeply as they approach their own rigidity (up to 650 on $32^2$
pixels and 4,400 on $64^2$), while those that have just become rigid bear as little as $2
\cdot 10^{-6}$ ($32^2$), which leaves no multiple of $\delta = 10^{-8}$ between the two.
The median is robust where the moduli spread over decades and needs no exponent; the
crossing of the curves $L^{f/\nu} \langle C(p) \rangle$ presupposes $f$, the exponent
sought, and averages moduli that scatter by tens of percent. The images are decided
without the solver when they can be: no component wrapping around the box along the axis
through 26 neighbours (8 in 2D), the phase does not bear (its components translate
freely); a component joined by faces (6; 4) wrapping, it bears; and, the moduli growing
with the stiffness of the voxels, an image that contains a bearing image of the same
realization bears, one contained in a floppy one does not (the images of a family growing
with the fraction). The solutions near the threshold take up to $45 L$ iterations, beyond
the default bound of the solver, $20 L + 1000$: the moduli take $50 L + 1000$, here and
in `percolation_exponent`.

*The solver of the voxels.* Near the rigidity threshold, void around, the Fourier
preconditioner of a homogeneous medium is a poor one: its energy spreads the displacements
of the voxels over the void, while the clusters pinned at their corners and edges turn
about them at energies that vanish with their rigidity. At $p_r$ the conjugate gradients
take 1,310 to 2,665 iterations on $64^2$ pixels (2.8 to 7.8 s, on the CPU and the GPU
alike, the GPU at 420 to 465 MHz on these small solutions) and 7,000 to 7,400 on $128^2$,
most stopping at the bound with residuals of $3 \cdot 10^{-5}$ (52 to 58 s on the CPU, 16
to 17.5 s on the GPU); in 3D they do not converge (sites of the cubic lattice at $p_r$: on
$12^3$ voxels 957 iterations to the bound, 1,600, with residuals up to $2 \cdot 10^{-4}$,
0.9 to 2 s on the CPU and 1.9 to 5.6 s on the GPU; on $16^3$ every realization at the
bound, 1,800), the moduli off by up to 16 % and floppy realizations above the cut ($1.5
\cdot 10^{-8}$ on $12^3$ voxels, $7 \cdot 10^{-8}$ on $128^2$ pixels, $2 \cdot 10^{-15}$
and $2 \cdot 10^{-11}$ solved exactly). With `solver="fe"` (`--solver fe`, the field
"solver" of the tool) the same trilinear voxels are assembled on those of the phase, the
operator of the FFT solver as a sparse matrix on their nodes (the stiffness and
conductivity tensors of the two agree to $10^{-8}$, planar or not, the other phase void or
soft), and solved by conjugate gradients preconditioned by the sparse factorization
(SuperLU, the pivots on the diagonal) of the matrix shifted by $10^{-12}$ of its mean
diagonal (`homogenization.voxel_fe`). The floating and floppy clusters make the matrix
singular (at least 400 mechanisms on $24^3$ voxels at $p_r$), but the loads are orthogonal
to its null space, which the shifted factorization maps onto itself: it only
preconditions, the iterates stay in the range, and one to three iterations suffice (0.08
to 0.15 s on $64^2$ pixels, 0.6 s on $128^2$, 4 s on $256^2$, 0.04 s on $12^3$ voxels,
0.09 s on $16^3$, 0.35 s on $24^3$, 1.3 to 2 s on $32^3$), the floppy moduli within $6
\cdot 10^{-10}$ of zero up to $64^2$ pixels and $32^3$ voxels (larger planar boxes:
below). A larger shift is not safer: at $10^{-10}$ one image of $24^3$ voxels in 558
stalled at a residual of $5 \cdot 10^{-7}$ after 2,200 iterations (its modulus off by
0.1 %), which $10^{-12}$ solves in 3 iterations to $10^{-8}$ and 10 to $10^{-10}$, the
iterations restarting from the true residual every 100. The smoothed-aggregation multigrid
of the finite elements, the translations for near-null modes, does not converge on these
matrices (4,200 iterations, residual $6 \cdot 10^{-3}$, on $64^2$ pixels at $p_r$). Only
the voxels that bear are assembled (`load_bearing`, exact): cut at the nodes that alone
join them, the voxels fall into parts meeting at single nodes, which form a tree, any part
translating as a whole to follow the node by which it hangs; a part through which no cycle
winds around the box along the axis takes the macroscopic strain as a rigid translation
of its lift, single-valued, and bears nothing, whether it dangles, floats or lies between
parts that bear (79 to 82 % of the voxels of the sites of the cubic lattice at $p_r$ are
kept, 75 to 79 % of the degrees of freedom, 15 to 25 % of the time saved; the parts hinged
at two nodes, an edge, may bear as bars and stay). The factors fill in with the fraction
of the voxels: on one process, otherwise idle, the factorization of the voxels that bear
takes 0.30 s on $32^3$ voxels at $p_r$, 1.1 s on $48^3$ (0.10 GiB) and 3.5 s on $64^3$
(0.24 GiB), the assembly 0.1 to 0.9 s, finding the voxels that bear 0.1 s on $64^3$ and
0.7 s on $96^3$ (2.5 s on $64^3$ while the union of their parts, a plain forest, grew
chains as long as the parts), but 2.8 s on $48^3$ voxels at a fraction of 0.15,
12.8 s at 0.17 and 122 s (1.28 GiB) at 0.2096, the upper bound of the first bisections,
whose images far above $p_r$ made their 7 s per solution on $40^3$ voxels and 30 s on
$48^3$: the bisection of the rigidity threshold now tries its bounds last, only when the
bracket reaches them. The ordering is minimum degree on $A^T + A$, the matrix symmetric
(diagonal pivots: 1.2 million entries in 0.45 s on $24^3$ voxels at $p_r$, against 3.8
million in 1.2 s by COLAMD, 1.8 million in 1.0 s by minimum degree on $A^T A$, and 13.7
million in 12.8 s by a nested dissection by planes of nodes, which cut through the sparse
random structure that minimum degree follows). The factors of one image of a bisection do
not precondition the next, a few hundred voxels apart (500 to 2,500 iterations on $48^3$
voxels without converging, against new factors and one iteration in 0.7 to 3.7 s): the
voxels added or removed change the mechanisms, which the shifted factors amplify by the
inverse of the shift. A planar box costs about as much as a cubic one of as many degrees
of freedom (Boolean discs of 4 pixels of radius at 0.61: 4.8 s on $256^2$ pixels, 22 s
on $512^2$, the machine loaded), and on a dense phase ($p = 0.5$) 12.8 s on $16^3$ voxels,
where the FFT solver takes 53 iterations and 0.14 s, more than 8 min and 3.6 GB on $32^3$
(73 iterations, 0.81 s on the CPU, 0.27 s on the GPU); a contrast assembles every voxel
(more than 6 min on $24^3$ voxels at $p_r$ with $10^{-8}$, where the FFT solver stops at
its bound, 2,200 iterations, in 4.3 s on the GPU). Better near the rigidity threshold with
void around but not everywhere, it is not the default. SuperLU commits its first guess of
the fill, 20 times the entries of the matrix in four arrays (37 bytes per entry: 9.1 GiB on
$64^3$ voxels at $p_r$, 31 GiB on $96^3$), of which the factors fill 1.5 to 1.8 times the
entries in 3D and 2.1 to 2.4 in 2D: Windows charges the untouched pages against the commit
of the machine, and a factorization that fails for want of memory does not free its arrays
(SciPy 1.18), so that the processes of the measurements below ran with the commit of each
factorization limited (a job object of the process) between the guesses of 2.5 and 5
times the entries, which SuperLU meets by halving its guess (the same factors; processes
of 2.9 GiB on $64^3$ voxels and 5.5 GiB on $80^3$).

For the sites of the square lattice (96 realizations, $16^2$ to $256^2$ pixels, tolerance
0.0035, the voxels factorized), $p_{1/2}(L) = 0.4409$, 0.4566, 0.4597, 0.4566, 0.4597,
0.4597, 0.4628, 0.4628 and 0.4597 extrapolate to $p_r = 0.4627 \pm 0.0016$ ($\nu = 4/3$;
$0.4623 \pm 0.0015$ with the $\nu = 1.21 \pm 0.06$ of central-force rigidity percolation
in 2D, Jacobs & Thorpe 1996; $0.4618 \pm 0.0019$ without the $16^2$ and $24^2$ pixels), a
quarter of the way from the threshold of the connectivity through 8 neighbours, $1 -
0.5927 = 0.4073$, to that through 4, 0.5927 (32 realizations of $16^2$ to $64^2$ pixels by
the FFT solver gave $0.4647 \pm 0.0056$; on the same images the two solvers decide alike).
Those moduli were stress averages, at the cut $10^{-8}$: the floppy ones stayed within
$3 \cdot 10^{-12}$ of zero up to $24^2$ pixels and $2.2 \cdot 10^{-10}$ on $64^2$, the
rigid ones above $2.2 \cdot 10^{-4}$ on $16^2$, $8.1 \cdot 10^{-8}$ on $64^2$ and $1.3$ to
$1.8 \cdot 10^{-8}$ from $96^2$, where the gap closes. On the same realizations (the 96 of
each size at the five fractions tried near $p_{1/2}$, 0.455 to 0.4675, all joined through 8
neighbours and none through 4: 1,920 solutions at the tolerance $10^{-10}$ on $96^2$ to
$256^2$ pixels), the 927 whose stress averages stray from their energies by more than half
of these are floppy: their stress averages lie between $-6.1 \cdot 10^{-7}$ and $-8 \cdot
10^{-14}$ and their energies between $10^{-21}$ and $3.7 \cdot 10^{-9}$ (one at $2 \cdot
10^{-7}$), their mechanisms taking displacements of 50 to $7 \cdot 10^5$ for a unit strain,
which the round-off of the element matrices, the same in every voxel, strains. Solved again
to the floor of the residual ($4 \cdot 10^{-15}$ to $3 \cdot 10^{-11}$), the stress
averages stay where they were ($-1.30 \cdot 10^{-7}$ at $10^{-10}$ as at $5 \cdot
10^{-12}$ for an image of $128^2$ pixels whose mechanisms take $2 \cdot 10^5$), and with
the element matrices perturbed at their round-off (four perturbations of the 89 solutions
between $10^{-10}$ and $10^{-6}$ by either estimate) the energies of the 48 floppy ones
scatter by 17 to 50 %, those of the 41 others by $1.4 \cdot 10^{-3}$ at most, their stress
averages within 30 % of their energies, and the voxels that bear alone (`load_bearing`)
give these energies to 4 digits. The energy decides as the stress average did in 1,919 of
the 1,920: the other, on $192^2$ pixels, bears by its energy, $1.02 \cdot 10^{-8}$, which
the perturbations leave unchanged, against a stress average of $7.3 \cdot 10^{-9}$; the
floppy image at $2 \cdot 10^{-7}$ ($256^2$ pixels, its mechanisms at $7 \cdot 10^5$) is
unresolved by its stress average, $-6 \cdot 10^{-7}$, and does not bear by the round-off
(1.5 to $2.4 \cdot 10^{-7}$). Four rigid images of $256^2$ pixels have moduli under the
cut, $1.3 \cdot 10^{-10}$ to $8 \cdot 10^{-9}$ resolved within 6 %: from these sizes the
moduli of the realizations that have just become rigid reach below $10^{-8}$, as in 3D
(below). The
connectivity and the inclusions decided 64 % of the images on $16^2$ pixels and 22 % on
$256^2$; the sizes took 7 s to 7 min (15.5 min in all) with ten processes on the CPU,
shared with other jobs, the solutions at most 34 iterations. The FFT solver took 1 to 9
min per size up to $64^2$ pixels with 32 realizations, and its boxes of $96^2$, whose
solutions reach the bound of 5,800, were stopped after 40 min.

By the energies at the cut $10^{-12}$, at the tolerance $10^{-10}$ with the confirmations
(above), 400 realizations of $16^2$ to $128^2$ pixels and 300 of $192^2$ and $256^2$, each
bisected to its own threshold (to 0.0031 on $16^2$ down to 0.0005 on $256^2$, its images
nested, decided by the energies: 22,404 solutions, 25 of them confirmed and 3 of these
under the cut or scattered at $10^{-11}$), give $p_{1/2}(L) = 0.4397$, 0.4564, 0.4547,
0.4559, 0.4595, 0.4611, 0.4614, 0.4617 and 0.4612 (standard errors 0.0028 on $16^2$ to
0.0003 on $256^2$, by resampling the realizations), flat from $96^2$ on: the form $p_c +
a L^{-3/4}$ does not fit them ($\chi^2 = 34$ for 7 degrees of freedom, $0.4635 \pm
0.0007$), the exponent fitted does ($p_c + a L^{-\theta}$, $\theta = 1.5 \pm 0.2$), and
they extrapolate to $p_r = 0.4617 \pm 0.0004$ ($0.4617 \pm 0.0003$ from $32^2$; the means
$0.4620 \pm 0.0003$, and $0.4617 \pm 0.0002$ from $32^2$). The widths of the
realizations' thresholds, 0.047 to 0.0043 on $16^2$ to $256^2$, fall as $L^{-0.879 \pm
0.017}$: $\nu = 1.14 \pm 0.02$, near the $1.21 \pm 0.06$ of central-force rigidity
percolation in 2D (Jacobs & Thorpe 1996) and far from the 4/3 of the connectivity. The
shares that bear at $p_r$, 0.525, 0.520, 0.498 and 0.553 ($\pm 0.025$ to 0.029) on $96^2$
to $256^2$ pixels, stay at about one half from $96^2$ on, where the medians stop moving:
the median sits near the crossing of the shares, its leading term
$L^{-1/\nu}$ nearly cancels, and the corrections of the small boxes, whose shares at $p_r$
run 0.59 to 0.65, make the drift from $16^2$ to $64^2$. The first measurement, $0.4627 \pm
0.0016$, lies within its error: its medians, bisected to 0.0035 between fractions 0.0031
apart, took the three values 0.4566, 0.4597 and 0.4628 from $24^2$ on, and its fit
assumed $\nu = 4/3$, while the energies decide as the stress averages did (above).

For the sites of the cubic lattice the first measurement (96 realizations, $8^3$ to
$32^3$ voxels, bisected between 0.0976 and 0.2096 down to 0.00175, the stress averages at
the cut $10^{-8}$, the shift $10^{-10}$) gave $p_{1/2}(L) = 0.1370$, 0.1317, 0.1335,
0.1317 and 0.1317 and $p_r = 0.1307 \pm 0.0009$. By the energies, with 192 realizations
of $8^3$ to $48^3$ voxels bisected between 0.1046 and 0.1606 down to 0.000875 (tolerance
0.0015, the bounds tried last), $p_{1/2}(L) = 0.13916$, 0.13566, 0.13304, 0.13216,
0.13129, 0.13041 and 0.13041 extrapolate to $p_r = 0.12904 \pm 0.00029$ at the cut
$10^{-12}$ ($\nu = 0.8765$; $0.12861 \pm 0.00031$ with $\nu = 1$, $0.12904 \pm 0.00035$
without the $8^3$ voxels, $0.12913 \pm 0.00045$ without the $8^3$ and $12^3$; $\nu$
fitted, $0.12901 \pm 0.0011$ and $\nu = 0.88 \pm 0.29$), and to $0.13018 \pm 0.00032$ at
the cut $10^{-8}$, whose $p_{1/2}(L)$ are the same up to $24^3$ voxels and a step of the
bisection higher from $32^3$ (0.13216, 0.13129 and 0.13129): the moduli of the
realizations that bear spread without a gap from $10^{-4}$ down to $10^{-14}$, resolved by
their stress averages (on $40^3$ voxels near $p_{1/2}$, 137 of the 375 solutions resolved
lie between $10^{-14}$ and $10^{-8}$; at $10^{-10}$ with the confirmations none bears under
$1.2 \cdot 10^{-12}$, below), while the energies of the floppy ones stay under $1.5 \cdot
10^{-11}$. The threshold lies between those of the connectivity through 26 and
18 neighbours, $0.0975 \pm 0.0008$ and $0.1383 \pm 0.0009$ for realizations of the sites
wrapping around boxes of $16^3$ to $64^3$ voxels (`percolation_scaling`, 96 realizations),
and far below that through the faces, 0.3116: the corners alone, ball joints, hold the
voxels (one pinned at three corners not in a line is held). Maxwell's count of the
constraints, $p\,(6 \cdot 6 + 12 \cdot 5 + 8 \cdot 3)/2$ shared faces, edges and corners
against the 6 degrees of freedom of a voxel, balances at $p = 0.1$ ($p\,(4 \cdot 3 + 4
\cdot 2)/2 = 3$ at 0.3 in 2D), below the rigidity thresholds measured, as such counts are:
they ignore the redundant constraints of the clusters welded by their faces. The sizes
took 4 s to 6.7 min (12 min in all, 16 processes on the CPU, the laptop on mains): 286 to
891 solutions per size, 0 to 7 of them unresolved and decided by the round-off, at most 6
iterations but one image of $32^3$ voxels whose iterations stalled at a residual of $2.5
\cdot 10^{-7}$ after 300 (unresolved, decided by the round-off), the stress averages of
the images that bear within half of their energies. The boxes of $64^3$ voxels, 4 s per
factorization alone but 34 s with ten processes sharing the memory bandwidth, were stopped
after their first fraction (11 min). The FFT solver does not converge on these images
(above).

Those solutions stopped at the tolerance $10^{-8}$, where floppy images bear by the cut
(above). At $10^{-10}$ with the confirmations, 1,725 realizations of $8^3$ to $80^3$
voxels (200 of each size, 300 of $32^3$ and 25 of $80^3$), each bisected to its own
threshold (to 0.0025 on $8^3$ down to 0.0002 on $80^3$: 10,111 solutions, 252 of them
confirmed and 39 of these under the cut or scattered at $10^{-11}$), give $p_{1/2}(L) =
0.1356$, 0.1338, 0.1332, 0.1316, 0.1321, 0.1314, 0.1313, 0.1309 and 0.1308 on $8^3$ to
$80^3$ voxels (standard errors 0.0019 on $8^3$ to 0.00015 on $64^3$, 0.0003 on $80^3$)
and means 0.1374, 0.1334, 0.1333, 0.1316, 0.1316, 0.1313, 0.1312, 0.1308 and 0.1309,
which extrapolate to $p_r = 0.1304 \pm 0.0002$ ($\nu = 0.8765$, $\chi^2 = 5.6$ for 7
degrees of freedom; 0.1304 without the $8^3$ and $12^3$ voxels, $0.1300 \pm 0.0003$ from
$32^3$; the means $0.1303 \pm 0.0001$, $0.1302 \pm 0.0002$ from $32^3$; the exponent
fitted, 0.1300 to 0.1304 with errors of 0.0002 to 0.0005; the shares of $48^3$, $64^3$
and $80^3$ voxels cross at 0.1302); the widths of the realizations' thresholds, 0.024 on
$8^3$ to 0.0014 on $64^3$ (0.0009 on $80^3$), fall as $L^{-1.38 \pm 0.03}$ ($L^{-1.32 \pm
0.04}$ from $16^3$: $\nu = 0.76 \pm 0.03$, under the 0.8765 of the connectivity). At
$10^{-8}$ the same realizations bear from fractions lower by 0.0003 to 0.003 (23 of 32 on
$32^3$ to $80^3$ voxels), and 24 to 57 realizations of $32^3$ to $80^3$ voxels give
$p_{1/2} = 0.1312$, 0.1301, 0.1298 and 0.1294, which extrapolate to $0.1285 \pm 0.0004$,
the 0.12904 of the measurement above: the bias grows with the box (their medians 0.0010
lower on $64^3$ voxels and 0.0013 on $80^3$), as the share of the images left floppy
near the cut does. The shares that bear at $p_r$, 0.39, 0.38, 0.35, 0.40, 0.36, 0.33,
0.31, 0.37 and 0.36 on $8^3$ to $80^3$ voxels ($\pm 0.03$, $\pm 0.1$ on $80^3$), stay at
about a third, as at a threshold, while at 0.12904 they fall from 0.38 to 0.11 on $64^3$
and to none of the 25 of $80^3$: the threshold of the first measurement lay 0.0014 low,
which its falling share showed and which steepened its exponent (below). The sizes took
13.4 h of processes (seven to nine at a time, with the moduli below).

For Boolean discs of 4 pixels of radius (nested in the fraction, a Poisson process thinned,
64 realizations of $32^2$ to $256^2$ pixels, tolerance 0.0015, the cut $10^{-12}$),
$p_{1/2}(L) = 0.5906$, 0.6056, 0.6056, 0.5944, 0.6169, 0.6006 and 0.6069 extrapolate to
$p_r = 0.608 \pm 0.006$ ($0.607 \pm 0.005$ with $\nu = 1$), between their thresholds
through 8 and 4 neighbours, $0.596 \pm 0.003$ and $0.624 \pm 0.005$ (the same family, 49
realizations of $64^2$ to $512^2$ pixels by the fire); for Boolean spheres of 3 voxels of
radius (64 realizations of $24^3$ to $48^3$ voxels) $p_{1/2}(L) = 0.2244$, 0.2219, 0.2144
and 0.2131 extrapolate to $p_r = 0.202 \pm 0.004$ ($0.200 \pm 0.004$ with $\nu = 1$),
between their thresholds through 26 and 6 neighbours, $0.1815 \pm 0.0025$ and $0.236 \pm
0.004$ ($24^3$ to $96^3$ voxels, 49 realizations), the $p_{1/2}(L)$ within 0.007 of those
through 26 neighbours at the same sizes (0.2317, 0.2255 and 0.2114 on $24^3$, $32^3$ and
$48^3$). Unlike the sites, which meet mostly at single corners, the grains meet at several
nodes, which brace them, and at the resolution of 3 or 4 voxels per radius no neck is
narrower than a node: their connectivity and inclusions decided 73 to 98 % of the images
(9 to 122 solutions per size), the floppy moduli stayed under $2.3 \cdot 10^{-13}$ and the
rigid ones above $1.1 \cdot 10^{-7}$, six decades apart, and the sizes took 4 s to 5.6
min with eight processes.

*The contrast.* With the other phases at $\delta$ times the properties of the phase
(`contrast`, $10^{-8}$ by default; 0: void), the property follows the crossover of Efros
& Shklovskii (1976) and Straley (1976), $\langle K \rangle = L^{-t/\nu} \Phi(\delta
L^{(t+s)/\nu})$, $s$ the exponent of a superconducting phase (0.73 in 3D, 1.30 in 2D):
at $p_c$ it shifts the mean by about $\delta (L/\ell)^{(t+s)/\nu}$ of itself, $\ell$ the
size of the grains, and a sweep within $\delta^{1/(t+s)}$ of $p_c$; at $10^{-8}$, below
$10^{-3}$ and 0.002 for boxes up to 40 grains across in 3D and 300 in 2D, where
$10^{-6}$ would shift the means of spheres 32 radii across by 5 %. The realizations that
do not percolate conduct as $\delta$ times an enhancement, known to the tolerance of the
solver only, and count for little in the mean. The conjugate gradients converge with the
same iterations at $10^{-8}$ and $10^{-6}$ as for voids (308 to 400 on $64^3$ voxels of
spheres at 0.26, 150 to 200 on $256^2$ pixels of discs at 0.66, the GPU taking 0.8 and
0.3 s); dilute phases take many more (sites of the cubic lattice at their threshold
through 26 neighbours, 0.0976, need 800 to 1,000 iterations on $32^3$ voxels and more
than 2,280 on $64^3$, the default bound; 480 to 610 at $10^{-4}$).

*Measurements.* On the GPU of §35, at the thresholds above, the contrast $10^{-8}$,
squares of 64 to 512 pixels (48 realizations each) and cubes of 24 to 96 voxels (32):

| family (conducting phase) | threshold | $t$ | universal |
|---|---|---|---|
| discs, radius 4 pixels (inverted Swiss cheese, 2D) | $0.5997 \pm 0.0054$ (extrapolated) | $1.13 \pm 0.16 \pm 0.21$ | 1.30 |
| | $0.6001 \pm 0.0011$ (mean of the crossings) | $1.13 \pm 0.16 \pm 0.04$ | |
| matrix around such discs (Swiss cheese, 2D) | $0.3672 \pm 0.0063$ (extrapolated) | $1.80 \pm 0.15 \pm 0.24$ | 1.30 |
| | $0.3715 \pm 0.0028$ (mean of the crossings) | $1.58 \pm 0.14 \pm 0.13$ | |
| spheres, radius 3 voxels (inverted Swiss cheese, 3D) | $0.1861 \pm 0.0040$ (extrapolated) | $2.37 \pm 0.36 \pm 0.32$ | 2.0 |

(statistical error, then that of the threshold). The exponents lie within 0.6 to 1.8 of
their combined errors of the universal values, measured to 0.2 to 0.5 only. The
threshold weighs most: the slope moves as $dt/dp_c \approx -40$ for the discs (1.43 at
0.5943, 1.01 at 0.6051, 1.30 at 0.5967) and for their matrix (1.96 at 0.3609, 1.47 at
0.3735), $-80$ for the spheres (2.71 at 0.1821, 2.07 at 0.1901, 2.0 at 0.191), so that
$t$ within 0.05 wants $p_c$ within 0.001 in 2D and 0.0006 in 3D. In 2D the crossings
of squares are unbiased ($a \approx 0$, above), and the mean of
their estimates, weighted by $N L^{2/\nu}$, is a tighter threshold than the extrapolation
with a free amplitude: for the discs seven of them (49 and 149 realizations, 64 to 512
pixels, tolerance 0.001 for the latter) give $0.6001 \pm 0.0011$, where $t$ follows from
the means interpolated in $\ln \langle K \rangle$ between the three thresholds computed.
The means themselves scatter: their relative standard errors are 14 to 24 % in 2D and 35
to 54 % in 3D (the property at $p_c$ is broadly distributed, many realizations not
percolating), and their logarithms leave residuals of $\pm 0.17$ (discs) to $\pm 0.3$
(spheres), so that the root of the reduced chi-square scales the statistical errors. A
sweep of the discs over $p = 0.62$ to 0.75 (0.02 to 0.15 above $p_c$) gives $0.79 \pm
0.09$, $0.95 \pm 0.10$, $1.23 \pm 0.08$ and $1.26 \pm 0.04$ ($\pm 0.08$ to 0.10 from the
threshold) on $64^2$ to $512^2$ pixels: the effective exponent of the window rises with
the box towards 1.30, the smaller boxes cutting the correlation length near $p_c$, and
reaches it within its errors on 128 radii. The runs took 7 min (discs, with the sweep: 7
fractions), 5 min (their matrix) and 11.5 min (spheres, at most 1,096 iterations), a
solution about 2 s on $512^2$ pixels at the threshold (440 iterations).

*The elastic exponent.* At the rigidity thresholds above, void around, the voxels
factorized, give

| family (bearing phase) | threshold | $f$ | $f/\nu$ | bond bending |
|---|---|---|---|---|
| sites of the square lattice (2D), $16^2$ to $256^2$ pixels | $0.4617 \pm 0.0004$ (rigidity, energies at $10^{-10}$) | $3.01 \pm 0.10 \pm 0.06$ | $2.26 \pm 0.07 \pm 0.05$ | 3.96 ($f/\nu = 2.97$) |
| the same, $32^2$ to $256^2$ | | $3.28 \pm 0.08 \pm 0.10$ | $2.46 \pm 0.06 \pm 0.07$ | |
| sites of the square lattice (2D), $16^2$ to $256^2$ pixels | $0.4627 \pm 0.0016$ (rigidity, stress averages at $10^{-8}$) | $2.88 \pm 0.12 \pm 0.23$ | $2.16 \pm 0.09 \pm 0.17$ | |
| discs, radius 4 pixels (inverted Swiss cheese, 2D), $32^2$ to $256^2$ | $0.608 \pm 0.006$ (rigidity, extrapolated) | $3.20 \pm 0.19 \pm 0.24$ | $2.40 \pm 0.14 \pm 0.18$ | |
| sites of the cubic lattice (3D), $8^3$ to $80^3$ voxels | $0.1304 \pm 0.0002$ (rigidity, energies at $10^{-10}$) | $3.93 \pm 0.08 \pm 0.08$ | $4.48 \pm 0.09 \pm 0.09$ | 3.75 ($f/\nu$ about 4.3) |
| the same, $16^3$ to $80^3$ | | $4.15 \pm 0.15 \pm 0.14$ | $4.73 \pm 0.17 \pm 0.16$ | |
| sites of the cubic lattice (3D), $8^3$ to $32^3$ voxels | $0.1307 \pm 0.0009$ (rigidity, stress averages) | $3.23 \pm 0.30 \pm 0.25$ | $3.69 \pm 0.34 \pm 0.29$ | |
| sites of the cubic lattice (3D), $8^3$ to $48^3$ voxels | $0.12904 \pm 0.00029$ (rigidity, energies at $10^{-8}$) | $4.58 \pm 0.19 \pm 0.07$ | $5.23 \pm 0.22 \pm 0.08$ | |
| spheres, radius 3 voxels (inverted Swiss cheese, 3D), $24^3$ to $48^3$ | $0.202 \pm 0.004$ (rigidity, extrapolated) | $4.65 \pm 0.59 \pm 0.05$ | $5.30 \pm 0.67 \pm 0.06$ | |

(statistical error, then that of the threshold, half the change of the slope over $p_r \pm
\sigma$; $\nu = 4/3$ and 0.8765). The sites at $10^{-10}$, with the confirmations, are
realizations of their own (400 of $16^2$ to $128^2$ pixels, 300 of $192^2$, 200 of
$256^2$; 400 of $8^3$ to $32^3$ voxels, 300 of $40^3$, 200 of $48^3$, 100 of $64^3$ and 20
of $80^3$), their moduli solved at five fractions about $p_r$ in 2D and six in 3D (0.4600
to 0.4640, 0.1287 to 0.1312), from the top down, those under a fraction where they do
not bear vanishing, and the logarithms of the means interpolated to the threshold: 11,050
and 7,023 solutions, 1.6 h and 3.8 h of processes. In 2D the slope rises with the box:
between successive sizes $f/\nu = 1.55$ ($16^2$ to $24^2$), 1.95, 2.09, 2.84, 2.21, 2.52,
2.65 and $2.93 \pm 0.68$ ($192^2$ to $256^2$), the power law over all the sizes leaving
$\chi^2 = 28.5$ for 7 degrees of freedom, $2.39 \pm 0.05$ from $24^2$ and $2.46 \pm 0.06
\pm 0.07$ from $32^2$; with a correction to scaling, $\langle C \rangle = A L^{-f/\nu} (1 +
B L^{-\omega})$, $f/\nu = 2.63 \pm 0.07 \pm 0.08$ for $\omega = 1$ ($B = -10$, $\chi^2 =
1.9$ for 6), 2.55 and 2.51 for $\omega = 1.5$ and 2, the data not fixing $\omega$ (fitted,
$0.2$, $f/\nu = 2.9 \pm 2.7$); at the threshold of the first measurement, 0.4627, the
same moduli give $2.15 \pm 0.06$ over all the sizes, its $2.16$, and at 0.4635 ($\nu =
4/3$ imposed) $2.07$ to $2.21$. The typical moduli of those that bear, $\exp \langle \ln C
\rangle$, scale alike ($2.51 \pm 0.06$, $2.67 \pm 0.08$ from $32^2$). In 3D the power law
fits all the sizes ($\chi^2 = 6.4$ for 7): $f/\nu = 4.48 \pm 0.09 \pm 0.09$, $4.60 \pm
0.13$ from $12^3$, $4.73 \pm 0.17 \pm 0.16$ from $16^3$, $4.77 \pm 0.27$ from $24^3$ and
$4.27 \pm 0.43$ from $32^3$, between successive sizes 4.27, 3.86, 4.38, 5.72, 4.73, 2.75,
5.08 and $4.50 \pm 3.25$ ($64^3$ to $80^3$, 20 realizations), with a correction $4.85 \pm
0.21 \pm 0.18$ ($\omega = 1$, $B = -4.3$, $\chi^2 = 3.9$ for 6, which one more parameter
does not lower significantly), 4.78 and $4.73 \pm 0.17$ for $\omega = 1.5$ and 2, $4.8 \pm
1.1$ with $\omega$ fitted (1.25); the typical moduli give $4.92 \pm 0.11$. At the
threshold of the first measurement, 0.12904, the same moduli steepen as its did: $5.04 \pm
0.18$ over all the sizes ($\chi^2 = 19.6$ for 7), 5.73 from $16^3$, 6.15 from $24^3$; at
$p_r$ they do not. At $p_r$ the moduli of the realizations scatter by 2.4 to 4 times their
means on $8^3$ to $80^3$ voxels (relative standard errors of the means of 12 % on $8^3$ to
36 % on $64^3$ and 68 % on $80^3$), a third of them bearing.

The first measurements: the sites by the stress averages with 64 realizations per size, 3
min and 1 min with ten processes on the CPU, at most 100 and 300 iterations; by the
energies at $10^{-8}$, 128 realizations of the cubic lattice and 64 of the discs and
spheres, 16.5, 5.6 and 6.2 min with eight processes each, two runs sharing the CPU, at most
500 iterations. In 2D the slope moves as
$df/dp_c \approx -146$ (3.08 at 0.4612, 2.62 at 0.4643) and rises without the smallest
boxes ($2.98 \pm 0.16 \pm 0.28$ without $16^2$, $3.13 \pm 0.17 \pm 0.34$ without $16^2$
and $24^2$; $f = 2.61$ with $\nu = 1.21$), the realizations scattering by 1.3 to 2.6 times
their means (standard errors of 16 to 33 %) and the logarithms of the means leaving
residuals of up to $\pm 0.35$; 48 realizations of $16^2$ to $64^2$ pixels by the FFT
solver gave $2.47 \pm 0.21 \pm 0.34$ at its threshold, 0.4647, within the errors. In 3D
$df/dp_c \approx -270$ (3.44 at 0.1297, 2.93 at 0.1316), $3.33 \pm 0.47 \pm 0.32$ without
the $8^3$ voxels and $4.04 \pm 0.52 \pm 0.34$ ($f/\nu = 4.6 \pm 0.7$) without $8^3$ and
$12^3$, the realizations scattering by 1.9 to 3.5 times their means, the residuals up to
$\pm 0.36$. By the energies at the threshold of the energies, $0.12904$, $f = 4.58 \pm
0.19 \pm 0.07$ on $8^3$ to $48^3$ voxels ($df/dp_c \approx -240$: 4.64 at 0.12875, 4.50 at
0.12933), $4.64 \pm 0.31 \pm 0.07$ without the $8^3$ voxels, $4.84 \pm 0.39 \pm 0.07$
without $8^3$ and $12^3$ and $5.68 \pm 0.55 \pm 0.20$ on $24^3$ to $48^3$, the realizations
scattering by 2.8 to 5.4 times their means (standard errors of 25 to 48 %), while the
share of those that bear at the threshold falls from 33 % on $8^3$ voxels to 16 % on
$48^3$: the slopes steepen as a threshold too low makes them ($df/dp_c \approx -690$ on
$24^3$ to $48^3$), by as much as a shift of 0.001, the distance between the thresholds of
the two cuts, so that no correction to scaling can be told from the threshold's error. The
first measurement, 3.23 at 0.1307 on $8^3$ to $32^3$, differs by its threshold (0.4 by
$df/dp_c$) and its boxes. The discs give $f = 3.20 \pm 0.19 \pm 0.24$ ($df/dp_c \approx
-38$; $3.44 \pm 0.20 \pm 0.27$ without $32^2$), 0.8 combined errors from the sites of the
square lattice, and the spheres $4.65 \pm 0.59 \pm 0.05$ on $24^3$ to $48^3$ voxels (8 to
16 radii), within the errors of the sites of the cubic lattice: at a fixed resolution the
voxels do not resolve the necks narrower than a voxel, the grains meeting at the nodes,
edges and faces of the voxels as the sites do, and the exponents stay those of the
voxels, as $t$ did (above). The abstract of Halperin, Feng & Sen (1985) states that the
exponents of the conductivity, the elastic constants and the permeability of continuum
Swiss-cheese models, the medium around randomly placed spherical holes, are
significantly larger than their lattice counterparts, except the conductivity in 2D, and
gives no value; that of Feng, Halperin & Sen (1987) gives none either (variational and
scaling bounds on the raised exponents, of bonds whose strengths are widely distributed);
neither abstract mentions the inverted Swiss cheese, the grains bearing, measured here.
The bond-bending lattices, every connected cluster of which is rigid, have $f
\approx t + 2\nu$ (the bending of the singly connected bonds; Kantor & Webman 1984) at the
threshold of their connectivity. As their abstracts give them, bond bending has $f/\nu$
about 4.3 in 3D (Arbabi & Sahimi 1993, part I) and $f \approx 3.75$ (Sahimi & Arbabi 1993,
part II, for the physical gels it describes), and central forces on the bcc lattice $f/\nu
\approx 2.1$, "distinctly different" (part I); the 2D bond-bending 3.96 is that of Sahimi
(1994) quoted above, not read again here. In 3D the voxels' $f/\nu = 3.69$ of the
stress averages lay 1.4 combined errors below the bond-bending 4.3, and that of the
energies at $10^{-8}$, $5.23 \pm 0.22 \pm 0.08$, 4.0 above it, steepening as the smallest
boxes were left out because its threshold lay 0.0014 low. At $10^{-10}$ with the
confirmations, $f/\nu = 4.48 \pm 0.09 \pm 0.09$ on $8^3$ to $80^3$ voxels lies 1.4
combined errors above the bond-bending 4.3 and 18 above the central-force 2.1 of the bcc
lattice, and $4.73 \pm 0.17 \pm 0.16$ from $16^3$ or 4.73 to $4.85 \pm 0.28$ with a
correction to scaling 1.8 to 2.0 above 4.3: in 3D the exponent of the voxels' rigidity is
that of bond bending within two errors, not that of central forces. In 2D $f/\nu$ rises
from 2.26 over all the sizes to $2.46 \pm 0.09$ from $32^2$ and $2.63 \pm 0.11$ with a
correction, 3 to 8 combined errors below the bond-bending 2.97, the slope between the two
largest boxes $2.93 \pm 0.68$: still rising, it does not tell, and no central-force
exponent was read for comparison. Their thresholds, distinct from those of the
connectivity, and the exponents of their widths, $\nu = 1.14 \pm 0.02$ in 2D (1.21 ± 0.06
for central forces) and $0.76 \pm 0.03$ in 3D, against 4/3 and 0.8765 for the
connectivity, make the rigidity of the voxels, rigid bodies pinned at their corners and
hinged at their edges, a percolation of its own, as for central-force networks, whose
ratio $f/\nu$ is in 3D that of bond bending: neither class as these lattices define them
(with the $\nu$ of the widths, $f = 3.4 \pm 0.2$ in 3D against the bond-bending 3.75, and
$3.0 \pm 0.1$ in 2D with the correction). By the FFT solver (the previous measurement, on $24^2$ pixels at 0.4647, 16
realizations), the contrast $10^{-8}$ raised the mean by $4 \cdot 10^{-5}$ of that of
void, $10^{-6}$ by 0.4 % and $10^{-4}$ by 30 %, the realizations that do not bear taking
$\delta$ times 14 to 58, and the solutions reached $45 L$ iterations near $p_r$ (1,703 on
$48^2$ pixels, 2,885 on $64^2$), hence the bound of $50 L + 1000$ of the moduli; its sizes
of $16^2$ to $64^2$ took 3 to 12 min on the CPU (the GPU of the laptop, saturated by
twelve processes and then throttled to 210 MHz, ran slower than the CPU on these boxes).

*What the laptop leaves out.* The boxes span 16 to 128 radii in 2D and 8 to 32 in 3D;
the corrections to scaling show in the residuals, and the boxes of 24 and 32 voxels (8
and 11 radii) are small for the 3D exponent. Within an hour of the GPU, $t$ is known to
0.2 (2D) and 0.5 (3D), the threshold's part reducible by a few hundred realizations of its
crossings (cheap: the fire costs 10 ms on $512^2$ pixels), the statistical part by a few
hundred realizations of the property per size (half the error for four times the time).
The elastic exponent is measured on the sites of the square and cubic lattices, on boxes
of 16 to 256 pixels and 8 to 80 voxels, and on discs and spheres of 32 to 256 pixels and
24 to 48 voxels, by the voxels factorized: the FFT solver takes $45 L$ iterations near the
rigidity threshold in 2D and does not converge in 3D (above). The energies decide on the
large boxes, the cut at their round-off, once the iterations have resolved the soft modes
(the tolerance $10^{-10}$ and the confirmations at $10^{-11}$); with nine processes
sharing the memory bandwidth a solution takes 10 to 25 s on $64^3$ voxels near $p_r$
(1.5 to 5 s alone), 60 to 90 s on $80^3$, and 35 to 60 s on $96^3$ with two of them (27
s alone), and SuperLU's guess of the fill, committed though untouched, bounds the
processes on large
boxes (above), so that the $80^3$ voxels have 25 realizations of their thresholds and 20
of their moduli and the $96^3$ none, the $384^2$ and $512^2$ pixels none either. In 3D
the exponent is that of bond bending within two errors (above); the $80^3$ voxels weigh
little in it (a mean known to 68 %), and more realizations of $64^3$ to $96^3$ voxels
would tell whether the correction to scaling that the fits allow (4.48 to 4.85) is there.
In 2D the slope still rises at $256^2$ pixels ($2.93 \pm 0.68$ between the two largest
boxes), and the $\nu$ of the widths, 1.14 rather than 4/3, makes the extrapolation of the
threshold rest on boxes from $96^2$ on, where its median no longer moves: boxes of $384^2$
and $512^2$ pixels (13 s per solution of $512^2$ with eight processes) would tell both. The
thresholds of the discs and spheres want more realizations (64 here, within 0.006 and
0.004), and their energies the tolerance $10^{-10}$. The
3D Swiss cheese percolates at a matrix fraction of 0.034 in the
continuum (Elam, Kerstein & Rehr 1984), whose necks no voxel resolves at the sizes that
fit in the 8 GB of the GPU; on
voxels the grid cuts the distribution of the widths of the necks, which brings the
exponents back to those of lattices, and its continuum $t + 1/2$ (Halperin, Feng & Sen
1985) is out of reach, as is the 2D $f + 3/2$. In 2D, where the continuum keeps $t$, the
matrix around discs of 4 pixels gives $1.58 \pm 0.19$, 1.5 combined errors above 1.30:
more realizations would tell whether its necks, a few pixels wide near $p_c$, still
raise it on these boxes.

The command `morphogen percolation CONFIG --sizes L1,L2,... --rigidity [--cut C]` gives
the rigidity threshold over the sizes; `--exponent thermal|elastic` extrapolates the
threshold over the sizes (for $t$ through 26 neighbours and wrapping around the box by
default, for $f$ by the moduli as `--rigidity` does; refused when it leaves the bounds
within its error), or takes `--threshold` and `--threshold-stderr`, then fits the
exponent over the same sizes, with a sweep over `--fractions`, the other phases at
`--contrast`, by the FFT solver on `--device` or, with `--solver fe`, by the voxels
factorized: `critical_exponent(generate, sizes, lower, upper)` in Python, which the
interface calls too. The field "rigidity threshold" of the tool "Percolation threshold" (with its
cut) draws the shares of the realizations that bear and their moduli against the
fraction, with the finite-size scaling; the field "critical exponent" draws the means of
the boxes against their size on logarithmic axes with the fitted power law, at the
rigidity threshold for $f$ when none is given; the field "solver" chooses between the
two.
