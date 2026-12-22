# 153. Cells designed for their fracture: stochastic fracture topology optimization, their dependence on the direction and their motifs (`optimization.fracture`, `fracture.directions`, `analysis.motifs`)

**The design** (Berkovich & Buehler 2026). The variables $x \in [10^{-3}, 1]$ of the pixels
are filtered (periodic linear hat of radius 2.5 pixels) and projected (Heaviside of
threshold 1/2 and sharpness $\beta$) into the densities of §152. Each iteration draws fresh
realizations of the disorder — and, for a cell alike in every direction, a direction of
loading for each, uniform on $[0, 180°)$ — and minimizes

$$
L = \mathrm{CVaR}_{0.5}\Big(-\frac{J_s}{J_{ref}}\Big) + 0.04 \cdot 4\,\overline{\rho(1-\rho)},
$$

the mean of the losses of the weakest half of four realizations (the conditional value at
risk; Rockafellar & Uryasev 2000) plus a penalty of the grey densities, $J_{ref}$ the
objective of a fixed realization at the initial design. The derivatives of each realization
(§152), through the projection and the filter, are smoothed by the filter (the sensitivity
filter); the method of moving asymptotes moves each variable by at most 0.012 under the
volume constraint, and a uniform shift of the variables restores the volume of the densities
exactly. $\beta$ grows by 1.5 from 1 once the design has settled (8 iterations at least,
then a step of the variables below $5\cdot10^{-3}$, or 20 iterations). An optional minimum of
the local volume — the mean density over the disks of 6 pixels, a smooth minimum of exponent
16, at least 0.15 (Wu, Aage, Westermann & Sigmund 2018) — keeps any wall from standing
alone. The initial design is uniform with a Gaussian dip at the centre (a uniform cell under
a uniform strain has nothing to break first), or a canonical motif (a warm start). The
realizations of a batch run in processes of their own.

**The dependence on the direction.** A cell is run along twelve directions (0 to 165°) on
the same realizations of its disorder: they differ by the loading alone. For the values
$Y_{ki}$ of the direction $k$ and the realization $i$, $X = \ln Y$, the variance of the means
of the directions, $V = \overline{(m_k - \bar m)^2}$, holds the noise of the realizations,
$N = \overline{R_{ki}^2}/(n - 1)$ with $R$ the residuals $X - m$ centred over the directions,
realization by realization (what the pairing removes); $D^2 = V - N$, $D = \sqrt{\max(D^2,
0)}$: the spread of the log means over the directions, corrected for the noise of $n$
realizations (0.1: about 10 %), with a bootstrap of the realizations for its interval
(centred, widened by $t_{0.975,n-1}/z_{0.975}$). A deterministic quantity (the modulus) has
its plain spread. The swing is the largest mean over the smallest. Berkovich & Buehler found
their cell designed in random directions with $D = 0.075$, 0.02 and 0.10 for the modulus,
the peak stress and the work, every reference cell (hexagons, honeycombs, Voronoi foams...)
above 0.19 for one of them at least — without any point symmetry — and their prints
confirmed it (12 directions).

**Motifs.** The canonical cells are drawn on the pixels of the design at its solid fraction:
walls of uniform thickness about the boundaries of Voronoi cells of lattices of seeds (the
regular honeycomb, on a rectangle $\sqrt 3$ times as high as wide; the squashed honeycomb of
a staggered square lattice; a foam of random seeds) or about segments (squares, triangles,
kagome — the triangles of the midpoints of the edges of a triangular lattice — and the
courses of bricks of a running bond), their thickness that whose fraction of pixels comes
nearest to the target. The descriptors of a black-and-white cell: its pores (the components
of the void on the torus, counted on a 2 × 2 supercell), their diameters (mean and
coefficient of variation), the neighbours of each pore beyond a wall longer than twice the
mean wall (the solid pixels given to their nearest pore), their variance $\mu_2$ (the
topological disorder of Lewis and Aboav) and the mean valence of the junctions $2\langle
n\rangle/(\langle n\rangle - 2)$ (Euler on the torus), the local thickness of the walls (mean
and coefficient of variation) and the anisotropy $(\lambda_1 - \lambda_2)/(\lambda_1 +
\lambda_2)$ of the structure tensor of the solid. The nearest motif is the least distance in
the descriptors standardized by their spread over the motifs. Berkovich & Buehler compared
their designs to the canonical motifs and to random structures by such morphometrics, by the
embeddings of an image model and by the blind labels of language models: closed-cell,
trivalent, polydisperse foams, of walls of uneven thickness; morphoGen keeps to the
morphometric descriptors.

**What runs here.** The descriptors tell the motifs apart: six neighbours and junctions of
valence 3 for honeycombs and the running bond ($\mu_2 = 0$), four of valence 4 for squares,
three of valence 6 for triangles, four for kagome ($\mu_2 = 2$, its triangles and hexagons),
a Voronoi foam disordered ($\mu_2 \approx 1$, the diameters of its pores dispersed by 25 %)
and nearest to the foam. The work of a cell is a rugged function of its design: a crack
takes another path, and the objective jumps; the stiffness, smooth, rises steadily under the
same optimizer (nearly fivefold in 25 iterations on 16 × 16 pixels). Berkovich & Buehler ran 1000
iterations on 100 × 100 pixels on graphics processors. On 32 × 32 pixels and one or two
hundred iterations, from a uniform grey, the design stays grey, or turns into walls that no
longer cross the loading: the pixels of low density hold the 2 % of the window without
breaking — their strength floor $0.02 f_0$ over their stiffness $\rho^3 E_0$ — and store
elastic energy, which the sharper projection then takes away. A warm start from a squashed
honeycomb at $\beta = 8$ keeps the network of walls, whose junctions the optimization rounds
into fillets. The template `optimize_fracture` (32 × 32 pixels, $\ell$ = 2.5 pixels, a
hundred iterations in random directions, 2.4 minutes on four processes), certified in twelve
directions on eight realizations shared with its start: per unit area of solid, its modulus
+12 %, its peak stress +1 %, its work −2 % (its CVaR −6 %), D of the work 0.18 [0.11, 0.25]
against 0.15 [0.09, 0.23] — the work no better than that of its start within the noise of so
short a run. From the uniform start of the paper on 48 × 48 pixels ($\ell$ = 2.5 pixels,
600 iterations in random directions, 35 minutes on four processes), the objective rises from
0.66 to about 2.7 of its reference once $\beta$ reaches 128, and a closed-cell, polydisperse
foam grows: 8 pores per cell, their diameters dispersed by 50 %, $\mu_2$ = 5.3, its walls of
uneven thickness (coefficient of variation 0.24) — the motifs that Berkovich & Buehler
describe. Certified in twelve directions on eight realizations, per unit area of solid: its
work depends on the direction as little as a Voronoi foam's (D 0.100 against 0.101; the
squashed honeycomb 0.154, squares 0.192), but it is 10 % below the foam's and 22 % below the
honeycomb's (CVaR −9 % and −23 %), above that of squares (+15 %), and its modulus and peak
stress depend more on the direction (D 0.22 and 0.12, against 0.03 and 0.01 for the foam).
The rivalry with the bioinspired cells that the paper reports is not reached at this size.

**At the size of the paper.** On 100 × 100 pixels ($\ell$ = 2.5 pixels), from the uniform
start, 1000 iterations in random directions (the defaults otherwise; 4 h 32 min on four
processes, with a checkpoint every ten iterations), the objective (its mean over 25
iterations) falls from 0.86 of its reference to about 0.6 while the projection sharpens,
rises once $\beta$ reaches 128 (at the 241st iteration) and levels off at about 3.1 over the
last 300 iterations; 1.4 % of the pixels stay grey. The cell is a closed-cell foam of 27 pores, large ones ringed by small
ones — their diameters dispersed by 60 %, $\mu_2$ = 4.5 — on walls of uneven thickness
(coefficient of variation 0.25), without symmetry: none of its rotations and reflections
covers more than 51 % of its solid under any translation, as for a Voronoi foam of random
seeds (55 %), against 100 % for the honeycombs. Certified in twelve directions on eight
realizations against the canonical cells at its solid fraction (the regular honeycomb on
100 × 173 pixels, the squashed honeycomb, a Voronoi foam), per unit area of solid: its work
is the largest, 22 % above the regular honeycomb's, 10 % above the squashed honeycomb's and
14 % above the foam's, its CVaR 34 %, 14 % and 15 % above theirs, the mean of its worst
direction 63 %, 38 % and 22 % above theirs; and it depends the least on the direction (D
0.086 [0, 0.16], a swing of 1.33; the honeycombs 0.236 [0.13, 0.33] and 0.178 [0.13, 0.22],
the foam 0.106 [0.02, 0.17]: the design and the foam alike within the noise of eight
realizations), as in the paper (D 0.10). The design pays for its work in stiffness and
strength, which its objective ignores: its modulus is 28 % below the honeycombs' and 15 %
below the foam's, its peak stress 27 to 29 % and 12 % below, and both depend on the
direction more than those of the canonical cells (D 0.15 and 0.07, against 0.01 to 0.04;
0.075 and 0.02 for the cell of the paper). By the descriptors its nearest motif is kagome
(a distance of 5.0; the foam 5.8): its small pores, between walls shorter than twice the
mean wall, lower the count of neighbours and the valence (4 each).
