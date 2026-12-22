# 322. Cells of a target conductivity: anisotropic conductors (`optimization.topology`)

**The objective.** `objective="target_conductivity"` reaches conductivities $T_{ij}$
given along the axes of the cell (`target=[k_x, k_y]` in the plane, `[k_x, k_y, k_z]` in
space) or as the whole tensor (2 × 2 or 3 × 3), the entries left free (NaN, None)
ignored:

$$f = \sum_{(i,j) \in T} \left(K^H_{ij} - T_{ij}\right)^2 \Big/ \sum_{(i,j) \in T} T_{ij}^2,
\qquad \frac{\partial K^H_{ij}}{\partial s_e} = \frac{1}{|Y|}\, \theta^{i\,T}_e K^0
\theta^j_e$$

with $\theta^i$ the temperatures of the cell under the unit gradient along $i$ (§18). This
misfit weighs small targets little: 0.01 across a conductor of 0.2 along x counts 400
times less, a design 40 % above it, or 80 % below, costing next to nothing. With
`target_error="relative"` every entry counts relative to its target,
$f = \frac{1}{|T|} \sum_{(i,j) \in T} \big((K^H_{ij} - T_{ij}) / \sqrt{T_{ii} T_{jj}}\big)^2$
(the mean of the diagonal targets standing for a free one). A conductor insulated across is
better posed with maxima than with targets across: `max_conductivity` bounds the
conductivities along some axes from above, constraints $K^H_{ii} \le M_i$ of MMA (their
derivatives those of the entries, $\theta^{i\,T}_e K^0 \theta^i_e / |Y| M_i$), so that a
design 80 % below a maximum meets it where a target would count it a miss as large as 80 %
above. The
objective is not monotone in the densities: the method of moving asymptotes. A cubic
(square) symmetry makes the conductivities along the axes equal and the mirror planes of
the orthotropic symmetry make the off-diagonal entries zero: targets that need otherwise
are refused. The conductivities of the thresholded design are given along each axis with
their ratio, the largest to the least (`anisotropy`).

**What a cell can reach.** The principal conductivities $k_i$ of a composite of two
isotropic phases $k_0 < k_1$, $k_1$ at volume fraction $f$, in dimension $d$, form its
G-closure (Lurie & Cherkaev 1984; Murat & Tartar 1985):

$$\sum_i \frac{1}{k_i - k_0} \le \frac{1}{\lambda_- - k_0} + \frac{d-1}{\lambda_+ - k_0},
\qquad \sum_i \frac{1}{k_1 - k_i} \le \frac{d-1}{k_1 - \lambda_+} + \frac{1}{k_1 -
\lambda_-}$$

with $\lambda_+$ and $\lambda_-$ the arithmetic and harmonic means of the phases, which
bound every $k_i$ (Wiener). The simple laminate ($d - 1$ conductivities $\lambda_+$ along
its layers, $\lambda_-$ across) lies on both; the isotropic composites at the bounds of
Hashin and Shtrikman (1962) lie on one each, the lower on the first, the upper on the
second (`conductivity_bounds`, checked in the plane and in space). The void of the
optimization is the floor of SIMP, $\varepsilon k_1$ ($\varepsilon = 10^{-3}$): the
harmonic mean is nearly zero and the second inequality decides. A target outside is told
(a warning) and the design comes as close as it can. When the off-diagonal entries are
free, the diagonal of the target is checked: the bounds are convex and the diagonal of a
symmetric tensor is majorized by its eigenvalues (Horn 1954), so the diagonals of the
reachable tensors obey them as well.

**Checks.** Planar cells of 32² voxels at 40 % solid, orthotropic, filter radius 2 voxels,
projection up to 32: the targets (0.30, 0.08) and (0.25, 0.12), in units of $k_1$, are
reached by the thresholded designs at (0.299, 0.084) and (0.248, 0.121), and on the grid
twice as fine at (0.299, 0.084) and (0.253, 0.126), in 169 and 174 iterations (about 5 s).
With a filter radius of 1.5 voxels the first design meets its target through grey bridges
across $y$, which thresholding breaks ($k_y = 0$): a radius of 2 voxels keeps them. From
the section of a Cox nanocomposite on 48² voxels (clusters of particles in the grains of a
Boolean model of aggregates; 26.5 % solid), without symmetry, the target (0.16, 0.06)
gathers the clusters into paths along $x$: (0.159, 0.059) thresholded and (0.158, 0.057)
on the finer grid, in 145 iterations (6 s), at 22 % solid, since the volume fraction is a
bound that the target does not need to reach.
