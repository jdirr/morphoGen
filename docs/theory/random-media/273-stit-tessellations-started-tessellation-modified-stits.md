# 273. STIT tessellations started from a tessellation, modified STITs and the trees of their divisions (`models.stit`)

**Started from a tessellation** (Jeulin 2021, Remark 7.2; `initial`). The divisions of the
STIT (§271) start at time 0 from the cells of Poisson planes or of a STIT of surface density
`γ_0` (`initial_density`) instead of the window. A set `K` lies in one cell when no initial
plane and no later division meets it: `exp(−(γ_0 + γ) b(K))`, the STIT inside a cell being
that of space seen through it. The cells have the typical cell of Poisson planes of density
`γ_0 + γ`, with its covariance, chords, cell counts and openings; started from a STIT they
make the STIT of density `γ_0 + γ` (the stability under iteration). Started from Poisson
planes, the arrangement is neither face to face nor that of a STIT.

**Modified STITs** (León et al. 2020): the plane of a division has its offset drawn from a
Gaussian about the middle of the projection of the cell, of standard deviation `spread`
times its width, truncated to it (`division: gaussian`), or a cell lives an exponential time
of rate `N_V` times its volume (`lifetime: volume`, `N_V = γ³ζ_3/6` the cells per unit volume
of the STIT of the same `γ`). The total rate of division is then `N_V V` whatever the cells,
so that the window holds `E N_0 + N_V V` cells exactly. These are no longer STITs: their
cells are more regular (the coefficient of variation of the volumes falls from 3.3 to 1.8,
1.3 and 0.8 for the Gaussian division, the lives by volume and both).

**The tree of the divisions** (`stit_tree`; Remark 7.2, end). The divisions make a binary
tree, each cell a node, its two halves its children, the lives of the cells (exponential, of
rate `Λ([C])`) the lengths of the branches in time: a Markov branching process whose rates
fall as the cells shrink (§5.9.2). The book leaves its embedding open; here the root sits at
the centre of the window, every other node at a point of its cell (uniform, or the centre of
its vertices), and a branch joins the node of a cell to those of its halves, inside the cell
(it is convex). The branches are tubes tapering by generations. There are `2(N − 1)` branches
for `N` leaves, the cells of the STIT.

**Checked:** the one-cell probabilities of the started STITs against `exp(−(γ_0 + γ)h/2)`, the
counts of the lives by volume against `E N_0 + N_V V`, the regularity of the modified cells,
the tree (`tests/test_tessellation_variants.py`).
