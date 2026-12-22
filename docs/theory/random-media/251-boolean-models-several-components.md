# 251. Boolean models of several components (`models.multi_boolean`)

In a Boolean model of `m` components, each point of a Poisson process of intensity `θ`
carries a multiple grain `A' = (A'_1, …, A'_m)` (Jeulin 2021, §6.14, pp. 211–214).
Additional Poisson germs of intensity `θ_i` carry the grain of component `i` alone. The
component `A_i` is the union of the grains `A'_i`. In `multi_boolean`, the grains of a germ
are concentric balls of independent radii `R_i`, one law per component.

**Capacity and covariances.** The components are dependent. Their joint capacity (6.59,
p. 212) is that of a single Boolean model:

$$P(K_1\subset A_1^c,\dots,K_m\subset A_m^c) =
\exp\Big(-\theta\,E\mu\big(\cup_i A'_i\oplus\check K_i\big) - \sum_i\theta_i\,E\mu(A'_i\oplus\check K_i)\Big).$$

So the cross covariances of the complements (6.61, p. 212) are

$$Q_{ij}(h) = P(x\notin A_i,\ x+h\notin A_j) = q_i q_j\exp\big(\theta\,E\mu(A'_i\cap(A'_j-h))\big),\quad i\ne j,$$

where `q_i = exp(−(θ + θ_i) E μ(A'_i))`. `E μ(A'_i ∩ (A'_j − h))` is the lens of two balls
of radii `R_i` and `R_j` whose centres are `|h|` apart, averaged over both laws. For
`|R_i − R_j| < d < R_i + R_j`:

$$|B_a\cap(B_b+d)| = \frac{\pi\,(a+b-d)^2\,\big(d^2+2d(a+b)-3(a-b)^2\big)}{12\,d}.$$

Further properties:
- The components are independent if and only if every grain is single, i.e. `θ = 0`
  (Prop. 6.7, p. 212).
- Each component, and every union of components, is a Boolean model (Eq. 6.62, Prop. 6.8,
  p. 213). `A_i ∪ A_j` is the Boolean model of the balls of radius `max(R_i, R_j)` of the
  multiple grains, plus the single grains of both components.

**Phases.** Phase `i` (`1..m`) is component `i` outside the components before it. Phase 0
is the complement of their union. This is the multiphase construction of §4.5.1 (p. 129),
here on dependent components:

$$P(x\notin A_1\cup\dots\cup A_k) = \exp\Big(-\theta\,E V\big(\max_{j\le k}R_j\big) - \sum_{j\le k}\theta_j\,E V(R_j)\Big),$$

and the fraction of phase `i` is the difference of two consecutive such probabilities.
`E max(R_j)³` is computed from the product of the distribution functions of the radii.

`generate` draws the germs and lays the components as inclusions: component 1 covers
component 2, and so on (`Combined` with the operation `inclusions`). The model is given by
`intensity`, or by `volume_fraction` (the fraction of the union).

**Checked.**
- Each component is a Boolean model of intensity `θ + θ_i`, and `Q_ii` is the covariance of
  `boolean_spheres`.
- With single grains only, `Q_ij = q_i q_j` (Prop. 6.7).
- The union of components with equal radii is the Boolean model of their balls.
- The lens formula holds for nested balls, separate balls, and two equal balls
  (`π(4R + d)(2R − d)²/12`).
- Realizations, slow test: radii U(0.8, 1.4) and U(0.6, 1.6), union fraction 0.35,
  `θ_2 = 0.02`, 8 periodic boxes of 16 at 80³ voxels.

  | quantity | theory | realizations |
  |---|---|---|
  | phase 0, 1, 2 | 0.6500, 0.1873, 0.1627 | 0.6536, 0.1863, 0.1602 (± 0.006, 0.005, 0.004) |
  | `C_12(0)` | 0.1447 | 0.1467 ± 0.0040 |
  | `C_12(0.8)` | 0.1140 | 0.1148 ± 0.0031 |
  | `C_12(1.6)` | 0.0732 | 0.0739 ± 0.0024 |
  | `C_12(3.2)` | 0.0576 | 0.0583 ± 0.0021 |
