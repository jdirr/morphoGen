# 239. Dense packings of spheres by the force-biased algorithm (`models.hardcore`, `kernels.force_biased_spheres`)

Random sequential addition jams near 0.38 for equal spheres. The Lubachevsky–Stillinger
algorithm grows the spheres of a hard-sphere fluid to their radii (§38). The force-biased
algorithm of Mościński and Bargieł (Mościński et al. 1989; Bargieł & Mościński 1991) is a
collective rearrangement instead. Spheres placed at random in the box overlap, and the
algorithm pushes them apart while it shrinks them, until no two overlap.

Bezrukov, Bargieł & Stoyan (2002) give the algorithm for any law of the diameters and
measure its packings. It reaches densities from loose to ultradense, and its packings are
the germs of the Laguerre models of foams of Redenbach (2009, §240).

**Inner and outer spheres.** The spheres have relative diameters `δ_i`. Lengths are in units
of the smallest outer diameter at the start, so the smallest `δ_i` is 1. The centres are
uniform in a periodic box. Each sphere carries two diameters:
- the inner diameter `δ_i d_in`, the largest that leaves no overlap;
- the outer diameter `δ_i d_out`, which starts at `d_out = 1`, where the outer spheres fill
  the nominal fraction `V_V,nom` (Eq. 1 of the paper).

$$d_{\text{in}} = \min_{i\neq j}\frac{|x_i-x_j|}{\sigma_{ij}},\quad
\sigma_{ij}=\tfrac12(\delta_i+\delta_j),\qquad
V_{V,\text{nom}} = \frac{\pi}{6V}\sum_i \delta_i^3,\quad
V_{V,\text{act}} = V_{V,\text{nom}}\,d_{\text{in}}^3$$

`V_V,act` is the fraction of the inner spheres.

**A step.** Each step first pushes apart the spheres whose outer spheres overlap (Eqs. 2–4).
With `D_i = δ_i d_out`, each overlapping pair has the potential and the force

$$p_{ij} = D_iD_j\left(\frac{|x_i-x_j|^2}{\tfrac14(D_i+D_j)^2}-1\right),\qquad
F_{ij} = \rho\,p_{ij}\,\frac{x_j-x_i}{|x_j-x_i|}.$$

For equal spheres the potential reduces to `p_ij = |x_i − x_j|² − D²`, the original one.
Each sphere moves by `Σ_j F_ij / (2δ_i)`, all spheres together. A small sphere moves by
about `2ρ` times the overlap, and a large one by little.

The step then shrinks the outer spheres (Eq. 5):

$$d_{\text{out}} \leftarrow d_{\text{out}} - \Big(\frac12\Big)^{k}\frac{1}{2\tau},\qquad
k = \big\lfloor -\log_{10}(V_{V,\text{nom}} - V_{V,\text{act}})\big\rfloor.$$

The contraction slows by halves as the inner spheres come within a tenth of the nominal
fraction, then a hundredth, and so on. The packing ends when `d_in ≥ d_out`. The inner
spheres are then the packing: their diameters keep the proportions of the `δ_i`, they fill
`V_V,act`, and the closest pair touches.

**The implementation.** Each pair is found once, from its larger sphere, in linked cells of
about the median outer diameter. The larger sphere searches the cells within its own outer
diameter, the farthest a smaller sphere can overlap it, so wide laws of the diameters cost
little. The run is a numba loop: 1000 equal spheres take about a millisecond a step.

`force_biased_packing(radii, box, rng, nominal=..., scaling=ρ, contraction=τ, target=...)`
returns:
- the centres;
- the packed radii: the given radii times the largest factor without overlap;
- the fraction and the number of steps.

`contact_numbers` counts the neighbours of each sphere whose gap is below a tolerance. The
paper counts gaps below 1 % of the mean diameter as contacts.

**The nominal fraction and the density.** The paper does not give `V_V,nom`. A nominal
fraction of 1 reproduces its Fig. 3: the outer spheres start by filling the box, and they
shrink linearly (`k = 0`) until they meet the inner spheres. The density then depends on the
product `ρτ`. In the paper, curves 2 (`τ` = 6400, `ρ` = 0.3) and 3 (3200, 0.6) coincide;
here, with 1000 equal spheres, they give 0.6328 and 0.6329. With 2000 spheres and lognormal
diameters of geometric standard deviation `σ_g`:

| σ_g | curve (τ, ρ) | morphoGen | Fig. 3 | steps |
|---|---|---|---|---|
| 1.0 | 1 (102 000, 0.6) | 0.649 | 0.649 | 27 400 |
| 1.0 | 2 (6400, 0.3) | 0.632 | 0.636 | 1800 |
| 1.0 | 3 (3200, 0.6) | 0.630 | 0.636 | 910 |
| 1.0 | 4 (3200, 0.3) | 0.625 | 0.631 | 930 |
| 1.4 | 1 | 0.677 | 0.674 | 24 900 |
| 1.4 | 2 | 0.660 | 0.660 | 1650 |
| 1.4 | 3 | 0.657 | 0.660 | 840 |
| 1.4 | 4 | 0.651 | 0.651 | 850 |

Beyond `σ_g = 1.4` the packings are denser than the figure: +0.007 at 1.6, +0.015 at 1.8, and
+0.03 at 2.0 (0.699 for both curves 3 and 4, against 0.674 and 0.662). The paper does not
say how many spheres it packed, nor whether its laws were truncated. With 6000 spheres of
`σ_g = 2`, the largest sphere holds 4 % of the volume of all the spheres. The experimental
points of the figure lie above both, at 0.70 to 0.72.

The paper's lognormal case of Figs. 7–9 (`s` = 1.667, `τ` = 4.1·10⁵, `ρ` = 0.6, a porosity
of 0.30) gives 0.707 after 89 500 steps.

For equal spheres, counting 1 % gaps as contacts:

| τ | fraction | contacts per sphere | steps | paper |
|---|---|---|---|---|
| 3200 | 0.633 | 5.4 | 900 | |
| 102 000 | 0.650 | 6.6 | 27 000 | 0.651 and 6.70 after 2·10⁴ iterations |
| 2.5·10⁵ | 0.692 | 7.6 | 58 000 | 0.674 and 7.45 after 1.5·10⁵ iterations |

The densest packings order, as the paper's do; ours densify in fewer steps.

**Packing to a fraction.** A model asks for spheres of given radii filling a given fraction.
`pushed_packing` runs the algorithm from a nominal fraction of 1 and stops as soon as the
inner spheres reach the radii (its `target`). The spheres are then separated by gaps, none
in contact. If the outer spheres meet the inner ones first, the packing has jammed below the
target, and the run raises an error. Equal spheres jam near 0.63 at the default `τ = 3200`
(`ρ = 0.6`), and near 0.65 for a contraction 32 times slower.

`pushed_packing` serves three models:
- `hardcore_spheres` takes `method: force_biased`;
- `penetrable_spheres` takes it too, for their cores;
- `laguerre` takes `packing_method: force_biased` for its packed germs, which may then fill
  up to 0.74 (0.6 with random sequential addition).

Stopping at the target is what gives the light packings of Redenbach's foams their regular
cells (§240). If the algorithm instead starts from a nominal fraction equal to the target,
it only removes the overlaps of random positions. Its packings at 30 % then stay close to
random sequential addition: 15.2 faces per Laguerre cell, against Redenbach's 13.95.

**Laws of the volumes.** `{type: gamma, mean, std}` is the gamma law of shape
`k = (mean/std)²` and scale `θ = std²/mean`. Its moments of any real order are
`E[X^a] = θ^a Γ(k + a)/Γ(k)`.

`{type: radius_of_volume, volume: {...}}` is the radius `r = (3V/4π)^{1/3}` of a sphere of
random volume `V`, with `E[r^k] = (3/4π)^{k/3} E[V^{k/3}]`. These are Redenbach's laws of
the spheres: lognormal or gamma volumes, of coefficient of variation `c`.
