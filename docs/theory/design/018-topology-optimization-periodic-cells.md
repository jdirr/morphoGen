# 18. Topology optimization of periodic cells (`optimization`)

**Homogenization of graded cells.** Voxel $e$ has the stiffness $s_e K^0$ of the base
material scaled by the SIMP interpolation $s_e = \varepsilon + (1-\varepsilon)\rho_e^p$
(Bendsøe 1989; $p = 3$, $\varepsilon = 10^{-3}$). For each unit macroscopic strain
$E^i$ the periodic fluctuation solves $K w^i = -\sum_e s_e K^0_e u^i_{aff}$ (FFT
solver of §12, warm-started from the previous design). With $u^i = u^i_{aff} + w^i$,

$$C^H_{ij} = \frac{1}{|Y|} \sum_e s_e\, u^{i\,T}_e K^0 u^j_e, \qquad
\frac{\partial C^H_{ij}}{\partial s_e} = \frac{1}{|Y|}\, u^{i\,T}_e K^0 u^j_e$$

since the problem is self-adjoint (Sigmund 1994; Andreassen & Andreasen 2014). The
derivatives match finite differences to $10^{-8}$; laminates match the Backus formulas
to round-off.

**Regularization.** Densities are the design variables filtered by a periodic linear
hat of radius $r$ (Bruns & Tortorelli 2001; Bourdin 2001), then projected by
$\bar\rho = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde\rho - \eta))}{\tanh(\beta\eta) +
\tanh(\beta(1-\eta))}$ with $\beta$ doubled from 1 (Wang, Lazarov & Sigmund 2011), and
averaged over a symmetry group (mirror planes; with the permutations of the axes for
cubic or square symmetry). Gradients follow by the chain rule (the filter and the
symmetry projection are self-adjoint).

**Objectives** (normalized by the base modulus): the mean of the normal block of
$C^H$ (bulk modulus of a cubic material), the mean shear modulus, the mean diagonal
conductivity, a least-squares target tensor, and the Poisson's ratio
$\nu = \overline{C_{ij}}_{i \ne j} / \overline{C_{ii}}$ with a constraint
$\overline{C_{ii}} \ge c_{min}$ (5 % of the Young's modulus by default), which prevents
the collapse of the structure into a mechanism of vanishing stiffness. The uniform
design is a stationary point (uniform strains, uniform sensitivities), so the initial
design has a void ball (disc) of radius 0.3.

**Methods.**

* Optimality criteria: $\rho \leftarrow \rho \sqrt{-\partial_\rho f / (\lambda
  \partial_\rho V)}$ within move limits, $\lambda$ by bisection on the projected volume.
* Method of moving asymptotes (Svanberg 1987): convex separable approximations on
  asymptotes moved by the oscillations of the iterates, solved by a primal–dual
  interior-point method; it reproduces SLSQP on Svanberg's test problem. The
  asymptotes are reset at each continuation step: tightened by earlier oscillations,
  they would hold a grey design in place and stop the iterations as if converged.
* BESO (Huang & Xie 2010; Huang, Radman & Xie 2011): solid or void voxels; filtered
  sensitivity numbers averaged with the previous iteration; the volume decreases by 2 %
  per iteration to the target, keeping the voxels of highest sensitivity.
* Hybrid cellular automaton (Tovar et al. 2006): each voxel's density moves by
  $m\,(\bar S_e / S^* - 1)$, with $\bar S_e$ the mean stimulus ($-\partial f / \partial
  \rho$) of its Moore neighbourhood and the set point $S^*$ fixed by the volume
  constraint (bisection); the neighbourhood rule replaces the density filter.

**Checks.** Black-and-white designs (densities above 1/2, true voids) are compared
with the Hashin–Shtrikman upper bounds (Hashin & Shtrikman 1963) for a solid of moduli
$(k, \mu)$ and voids at solid fraction $f$: $k\mu f/((1-f)k + \mu)$ for the
plane-strain bulk modulus ($k = \lambda + \mu$), $4\mu k f / (4\mu + 3k(1-f))$ in 3D,
and $(d-1)f/(d-f)$ times the conductivity. Trilinear voxels overestimate the stiffness
of thin members, and two solid voxels that touch only along an edge or at a corner form
a hinge that carries forces through a single node, which a continuum cannot do. Sharp
projections let the optimizer exploit them: a 32² design with 28 such contacts reached
100.03 % of the bound on its own grid, but 93.6 % and 91.0 % on grids two and four
times as fine. Designs are therefore checked for hinges (2 × 2, or 2 × 2 × 2, blocks
whose solid voxels form several face-connected groups) and re-evaluated on a grid twice
as fine, voxelized from the level set of the densities.

Bulk modulus at 40 % solid in 2D, in percent of the bound, on the design grid (and on
the finer grid):

| Method | 32² voxels | 48² voxels |
|---|---|---|
| MMA, β doubled up to 32 | 96.3 (93.5) | 94.3 (91.8) |
| OC, β doubled up to 8 | 96.8 (94.4) | 95.0 (91.9) |
| BESO | 96.3 (91.9) | 93.7 (88.0) |
| HCA | 93.9 (90.1) | 93.9 (92.4) |

The 2D conductivity reaches 98–99 % of its bound (96–97 %; 48², all methods); in 3D at
30 % solid on 24³ voxels, the bulk modulus reaches 97 % (93 %, MMA) and the
conductivity 88 % (87 %, HCA). With β = 8, MMA leaves 20–28 % of intermediate
densities in stiffness designs, and their thresholded volume exceeds the target by 10
to 20 %; with β = 32 they are black and white at the target volume, without hinges.
Auxetic cells reach Poisson's ratios of −0.87 to −0.89 at 35 % solid (MMA, β = 8,
filter radius 2 on 48² voxels, 3 on 64²), within 0.01 on the finer grid, with a Young's
modulus about 1 % of the solid's. Sharper projections or smaller filters give
mechanisms with hinges: Poisson's ratios down to −0.98, Young's moduli three to six
times lower.
