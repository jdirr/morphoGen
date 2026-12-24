# 83. Damage: coupled to plasticity, of concrete, and the unilateral effect (`homogenization.laws`)

The isotropic damage of quasi-brittle solids (§61), the nonlocal damages of the
micromorphic continua, brittle and ductile (§50), porous plasticity (§49: Gurson,
Rousselier), the phase field (§64) and the cohesive zones are the damage that morphoGen
had. Four laws of continuum damage mechanics complete them at the material point, for
every solver
of the loading paths (finite elements, FFT, extended finite elements, the material
point), in small strains and, in the logarithmic strain space, in finite strains.

**Damage coupled to plasticity** (`DuctileDamage`; `damage: {law: lemaitre | kachanov}`
beside the `plasticity` of a material). The strain equivalence of Lemaitre & Chaboche:
the elasto-(visco)plasticity is that of the effective stress `σ̃ = σ / (1 − D)`, and the
stress is `(1 − D) σ̃`. The plasticity of the effective stress does not see the damage: it
is integrated by the kernel of von Mises of §31 as it stands (isotropic and kinematic
hardenings, Norton's flow), or by that of Hill's criterion, which gives `σ̃`, its
consistent tangent `C̃` and the increment of the cumulated plastic strain — that of the
norm dual to the criterion, `dp = sqrt(dε^p · a⁺ · dε^p)` with `J² = x · a · x` (`a = 3/2 P
diag(h) P` for Hill, `sqrt(2/3 dε^p : dε^p)` for von Mises), whose derivative enters the
tangent; the damage follows, and

$$
\sigma = (1 - D)\,\tilde\sigma, \qquad
\frac{\partial \sigma}{\partial \varepsilon} = (1 - D)\,\tilde C
- \tilde\sigma \otimes \frac{\partial D}{\partial \varepsilon} .
$$

*Lemaitre (1985): ductile damage.* `dD = (Y / S)^s dp` beyond a cumulated plastic strain
`p_D`, with the energy release rate of the effective stress

$$
Y = \frac{\tilde\sigma_{eq}^2 R_\nu}{2E}, \qquad
R_\nu = \tfrac23 (1 + \nu) + 3 (1 - 2\nu) \Big(\frac{\tilde\sigma_m}{\tilde\sigma_{eq}}\Big)^2 ,
$$

the triaxiality function `R_ν` being 1 in a uniaxial tension. With the closure `h` of the
microcracks (Ladevèze & Lemaitre 1984), `Y = (1 + ν) / (2E) Σ g(σ̃_i) − ν / (2E) g(tr σ̃)`,
`g(x) = <x>₊² + h <x>₋²` of the principal stresses: compressions count for `h` of
themselves (0.2 for metals). Over a step, `ΔD = (Y / S)^s Δp` with `Y` at its end; `Δp =
sqrt(2/3 Δε^p : Δε^p)` (the direction of the flow is that of the end of the step), so that
`∂Δp/∂ε = (2/3) (Δε^p / Δp) : (I − C⁻¹ C̃)` and `∂D/∂ε = s (Y/S)^(s−1) (Δp / S) (∂Y/∂σ̃ :
C̃) + (Y/S)^s ∂Δp/∂ε`, `∂Y/∂σ̃` by the principal stresses. A perfectly plastic bar: `D =
(R0² / (2 E S))^s (p − p_D)`; with a linear hardening `H`: `D = [(R0 + H p)^(2s+1) − (R0 +
H p_D)^(2s+1)] / (H (2s + 1) (2 E S)^s)`; cycles of a plastic strain range `Δε_p`: a
damage `2 Δε_p (Y/S)^s` per cycle, the law of Manson and Coffin with the exponent −1.

*Kachanov (1958), Rabotnov (1969): creep damage.* `dD/dt = (χ(σ) / A)^r (1 − D)^(−k)`,
with Hayhurst's (1972) stress `χ = α σ_I + 3 β σ_m + (1 − α − β) σ_eq` of the largest
principal stress, the mean stress and von Mises' stress (its positive part). In terms of
the effective stress, `dD/dt = (χ(σ̃) / A)^r (1 − D)^(r − k)`: integrated exactly over a
step for the effective stress of its end, `(1 − D)^q = (1 − D_n)^q − q (χ̃ / A)^r Δt`, `q
= k − r + 1` (a point whose right-hand side vanishes is broken). Under a constant
uniaxial stress the time to rupture is `t_R = 1 / ((k + 1) (σ / A)^r)`, the damage `D = 1
− (1 − t / t_R)^(1/(k+1))`, and Norton's flow of the effective stress, `ε̇ = (σ / ((1 − D)
K))^N`, gives the tertiary creep `ε = σ / ((1 − D) E) + (σ / K)^N t_R / (1 − q') (1 − (1
− t / t_R)^(1 − q'))`, `q' = N / (k + 1)`.

A point whose damage reaches `critical` is broken (it keeps the `residual` fraction of
its stress). These laws are local: once the stress falls, the strain localizes in bands
of the size of the elements and the incremental problems of a cell lose their solution
(a composite of 20 % of particles whose matrix follows Lemaitre's law stops converging
at 2.5 % of strain). A `viscosity` `η` delays the damage that degrades the stress
behind that of the law, `dD/dt = (D_law − D) / η` (`D ← D + (D_law − D) Δt / (η +
Δt)`), which keeps them well posed; the width of the bands remains that of the elements
(the micromorphic ductile damage has its own).

**Concrete** (`Mazars`; `damage: {law: mazars, threshold, tension: [A_t, B_t],
compression: [A_c, B_c], beta}`). Mazars (1984, 1986): `κ` the largest value of the
equivalent strain `ε_eq = sqrt(Σ <ε_i>₊²)`, and

$$
D = \alpha_t^\beta D_t(\kappa) + \alpha_c^\beta D_c(\kappa), \qquad
D_i = 1 - \frac{\kappa_0 (1 - A_i)}{\kappa} - A_i\, e^{-B_i (\kappa - \kappa_0)} ,
$$

`α_t = Σ ε^t_i <ε_i>₊ / ε_eq²` the share of the positive strains made by the tensions of
the effective stress (`ε^t`: the strains of its positive principal stresses), `α_c = 1 −
α_t`: 1 and 0 in a uniaxial tension, 0 and 1 in a uniaxial compression, whose equivalent
strain is `sqrt(2) ν |ε|`. The damage and its shares are isotropic functions of the
strain: their derivatives are sums over its principal axes, `∂f/∂ε = Σ (∂f/∂ε_i) n_i ⊗
n_i`. The damage does not heal when the shares change (`D` is the largest reached).

**The unilateral effect** (`damage: {split: spectral}` of the quasi-brittle law). The
stress of the negative principal strains keeps its stiffness (Miehe et al. 2010): `σ =
(1 − d) σ⁺ + σ⁻`, `σ± = λ <tr ε>± I + 2μ ε±`, with the tangents `λ H(±tr ε) I ⊗ I + 2μ
∂ε±/∂ε` (the isotropic functions of the principal strains of §61's hyperelastic laws):
a crack that closes carries the compression across it. A strain of zero counts among the
negative ones: a sound point has its elastic stiffness at any strain.

*Checked* (material points against closed forms). Lemaitre: the perfectly plastic bar to
1e-12, the hardening bar to the order of the steps (the error divided by 4 with 4 times
the steps), `R_ν` in shear, in tension and under a mean tension, a compression that
damages `h` times a tension, five cycles (the damage of a reversal within 3 %), a point
that breaks at its critical damage. Kachanov: the damage within 5 % of `1 − (1 − t /
t_R)^(1/(k+1))` up to 0.9 `t_R` and the strain of the tertiary creep within 4 % with 100
steps (first order). Mazars: the uniaxial tension and compression to 1e-9 (a strength of
`E κ_0` in tension, some ten times more in compression). The spectral split: a bar
damaged in tension has the stiffness of the sound material in compression and the
damaged one in tension again. The tangents of the four against differences of the
stresses (1e-6). In the solvers: stiff particles in a matrix of Lemaitre, by FFT in small
and finite strains; the template `homogenization_ductile_damage` (SiC particles in an
aluminium matrix, a delayed damage): the strength at 3.6 % of strain, the softening to
6 %, the unloading along the damaged modulus.

*Limits.* No source for MFront, no material file of Z-set, no reduced model (NTFA) of a
damaged plastic phase; the damage is a scalar (no anisotropic damage, for which an MFront
behaviour remains the way). With Hill's criterion the plasticity is anisotropic, the
damage and its energy release rate (that of an isotropic elasticity) are not: a bar of
Hill pulled along an axis yields at `R0 / c`, `c = sqrt((4 h_11 + h_22 + h_33) / 6)`, its
cumulated plastic strain is its plastic strain along the axis over `c`, and its damage
`(Y / S)^s (p − p_D)` is checked to `1e-11`.
