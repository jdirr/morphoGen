# 57. Behaviours learned from data (`learning`)

A learned behaviour is a network fitted to the responses of a behaviour of morphoGen (or
of a microstructure) along random loading paths, then integrated in its place. NumPy and
Numba only: the gradients are written out, no automatic differentiation.

**Data.** A random path joins `segments` strains linearly from the natural state, each
segment in `increments` steps: a random walk (steps of the tensor components uniform, of
standard deviation `amplitude/√segments`, held within ±`amplitude`) or independent
strains (`kind: linear`); the volumetric part is scaled by `volumetric` (0.2: the
volumetric strains of metals are elastic and small; 1 for porous media), the components
not `components` are held at zero strain or free (`free`), the segments last a unit time
or the time of a strain rate. The responses come from `simulate_point` or from a path
solver of a microstructure (the homogenized response, `NonlinearFFTProblem.run`), at the
planned steps. In finite strains the data are the Green-Lagrange strain `E = (FᵀF - I)/2`
and the second Piola-Kirchhoff stress `S = J F⁻¹ σ F⁻ᵀ`, objective and conjugate. The
paths are split into training and validation sets; the networks see `x = ε/s_ε` and give
`y = σ/s_σ` with the scalar scales `s` of the training set (root mean squares): scalars,
so that the isotropy of the data and the potential of the stress survive the
normalization. A model learns the responses to the components its data drive only: a
learned law can solve for a free stress only if its data drive that component by strain
(the data of a stress-free component lie on `σ_ij = 0` and say nothing of `∂σ_ij/∂ε_ij`,
which Newton's method needs).

**Models.** Each has a linear term started at the least-squares fit of the data:

* `FeedForward`: `y = L x + N(x)`, `N` a perceptron of `tanh` layers; path-independent;
  its tangent is the Jacobian of the network, not symmetric in general.
* `Potential`: `y = ∇W(x) - ∇W(0)` with `W(x) = ½ xᵀ L Lᵀ x + w · z_K`, an input-convex
  network (Amos, Xu & Kolter 2017): `z_1 = g(U_1 x + b_1)`, `z_k = g(W_k z_{k-1} + U_k x +
  b_k)`, `W_k = softplus(V_k) ≥ 0`, `w = softplus(v) ≥ 0`, `g` the softplus (convex,
  increasing). `W` is convex as a sum of nonnegative combinations of convex increasing
  functions of convex functions; `ψ(ε) = s_σ s_ε (W(x) - W(0) - ∇W(0)·x)` is then convex,
  zero with its gradient at the natural state and nonnegative, the stress `σ = ∂ψ/∂ε`
  derives from it (hyperelasticity: no dissipation on a closed path), and the tangent
  `∂²ψ/∂ε²` is symmetric and positive semi-definite by construction, whatever the
  parameters. The tangent is a forward derivative of the backward gradient (the
  Hessian, exact).
* `Recurrent`: a gated recurrent unit (Cho et al. 2014) over the steps, of input `u_n =
  (x_{n+1}, Δε_n/s_Δε)` (and `Δt_n/s_t` with `rate`), of state `h` (`hidden` learned
  internal variables): `r, z = sigmoid(...)`, `c = tanh(W_c u + b_c + r ⊙ (U_c h + b_h))`,
  `h_{n+1} = c + z ⊙ (h_n - c)`, and `y_{n+1} = V h_{n+1} + Q x_{n+1} + q`. The consistent
  tangent of a step is the derivative of its stress with respect to the strain at its end,
  the state at its start held (forward derivatives through the gates).
* `Standard`: a generalized standard material of `internal` learned internal variables, a
  convex free energy and a convex dissipation potential of them, the state of a step the
  minimizer of its incremental potential (below: thermodynamically consistent by
  construction).

In finite strains every model sees the logarithmic strain `½ ln C` and gives the stress
conjugate to it (`strain: logarithmic`, the default), or sees `E` and gives `S`
(`green-lagrange`): below, *The other learned laws in the logarithmic strain*.

**Losses and gradients.** The objective is the mean square of the gaps of the normalized
stresses: over the points for the path-independent models, over whole paths from the
natural state for the recurrent one (backpropagation through time, compiled by Numba
over time-major arrays with the products of a step by BLAS: three times NumPy's speed).
The potential is fitted through its gradient only: the gradient of the objective with
respect to the parameters is that of `G = Σ_n r_n · ∇W(x_n)` (the gaps `r_n`, minus their
sum at `x = 0`), and `G` is the derivative of `W` along `r_n`, a forward pass of
tangents `(a_k, ȧ_k)` differentiated backward: second derivatives without a Hessian.
All gradients and tangents are checked against central differences (`test_learning.py`,
to 1e-6 of the largest entry).

**Training.** Adam on shuffled mini-batches (points, or paths), the gradient clipped to
a global norm of 1, the rate falling geometrically to a tenth over the epochs; the
parameters kept are those of the least validation loss (early stopping after `patience`
epochs without a better one). With `rotate` (isotropic behaviours), each mini-batch is
turned by uniform random rotations at each epoch (strains and stresses by the 6 x 6
matrices of `R t Rᵀ`): data of every direction without more responses, which removes the
overfitting of small sets. With `rotate: cubic` (a cubic crystal, its data in its axes)
the rotations are drawn among the 24 of the cube (the signed permutation matrices of
determinant 1), the symmetries of the crystal: its responses along the turned paths are
its responses, 24 times the data for nothing. The seeds of the model and of the training
make it reproducible to the bit.

**Learned laws.** `learned: model.npz` in a material (beside its elastic constants, for
the linear problems and the reference medium; `learned_material` takes them from the
initial tangent) integrates its points by the model, along the seam of the MFront
behaviours: points of the kind skipped by the kernels and integrated after them, at a
material point, by finite elements and on voxels. The internal variables of a point hold
the strain at the end of its step and the state of the network; every step starts from
them, so that divided steps and Newton's iterations need no care. The tangent is exact at
a material point; in volume elements it is symmetrized for the conjugate gradients when
the laws are all symmetric (the potential, the standard model) and kept whole for GMRES
otherwise (the perceptron, the recurrent network: §31). In finite
strains the law of `E` (of `½ ln C` within it, below) gives `P = F S` and `∂P/∂F = I ⊠ S +
F · ∂S/∂E · ∂E/∂F`; `E = (H + Hᵀ + HᵀH)/2` of `H = F - I`, which keeps the digits that
`(FᵀF - I)/2` cancels.

**Turned laws** (crystals turned). A learned law runs in the axes of its material, as the
crystal laws do: the orientation of its point (`crystal = g sample`: the Bunge angles of
`simulate_point(..., orientation=...)`, those of the grain of each point in polycrystals,
by finite elements on the meshes of grains and on voxels with the labels of the grains)
turns the strain in, `ε_g = g ε gᵀ`, and the stress and the tangent back, `σ = Tᵀ σ_g`,
`C = Tᵀ C_g T` (`T`: the 6 x 6 matrix of `t ↦ g t gᵀ` on engineering strains; `Tᵀ` is the
inverse of the matrix of the stresses, so that the work and the energy are unchanged). In
finite strains the Lagrangian measures turn alike, `E_g = g E gᵀ` and `S = Tᵀ S_g`, before
`P = F S`: this is the rotation of the reference configuration, `F_g = g F gᵀ` as at the
MFront seam. A material with a learned law is oriented (`Material.oriented`), so that the
solvers pass it the orientations of the grains; `learned: {model: ..., oriented: false}`
keeps the law in the axes of the sample. A law learned once in the axes of a crystal then
serves every grain. *Order of the components at each interface*: morphoGen's Voigt order
11, 22, 33, 23, 31, 12 (engineering shears of the strains) in the data, the models, the
6 x 6 rotations, the internal variables (the strain of the model, in the axes of its
material) and the arrays of the points; in finite strains `F` and `P` row by row. The
learned points sit beside the MFront points of the seam but never pass TFEL's order 12,
13, 23 (with its factors √2), which only `MFrontPoints` converts to. *Checks* (orthotropic
stiffness of shear moduli 60, 40 and 20 GPa, so that an exchange of shears shows: 13 % on
the turned stiffness for 23 and 12): its linear fit (the linear term of every model, the
network silenced) turned by (30°, 50°, 70°) gives the stresses of the crystal turned by
the same angles along a path of the six components to 1.2·10⁻¹⁵ and its tangent to
7·10⁻¹⁶; the turned laws are equivariant to round-off (below 10⁻¹² in the tests, the
rotations as 3 x 3 tensors): a recurrent law with its state along steps, `σ(g; ε) = gᵀ
σ(I; g ε gᵀ) g`, and a potential of `E` in finite strains, `P(g; F) = gᵀ P(I; g F gᵀ) g`
and its tangent as a fourth-order tensor, the tangents of the turned laws the derivatives
of their stresses (10⁻⁶); a polycrystal of 6 grains of copper (6³ voxels, FFT) with the
linear fit of the cubic crystal gives the response of its crystals to 4·10⁻¹¹ (stresses)
and 2·10⁻¹⁰ (strains), the solver at 10⁻⁸, and not oriented (every grain along [100]) an
apparent modulus of 67 GPa instead of 131 GPa. Crystal plasticity (Méric & Cailletaud,
octahedral systems, `τ0 = 80`, `Q = 20` and `K = 25` in MPa, `b = 10`, `n = 10`, cubic
elasticity 250, 160, 120 GPa) learned at a material point in its axes by a recurrent
network of 32 states with the time step as an input (random walks of the six components
at 10⁻³ s⁻¹, 4 x 8 steps, to 1 %), then turned grain by grain in a periodic Voronoi
polycrystal of 8 grains on 8³ voxels (FFT, B-bar), along a tension to 1 % at 10⁻³ s⁻¹
(the other stresses free), against the crystal law itself:

| Data, training | Validation paths (at a point) | Uniaxial tensions at a point, three orientations | Polycrystal, S11 along the path (end) |
|---|---|---|---|
| 256 walks, 300 epochs | 10.4 % (best epoch 37: overfitting) | 14 %, 19 %, 24 % | 10.8 % (-3.4 %) |
| 256 walks, 300 epochs, rotations of the cube | 5.2 % | 8.2 %, 14 %, 18 % | 6.7 % (+7.7 %) |
| 512 walks, 500 epochs, rotations of the cube | 3.9 % | 8.4 %, 14 %, 25 % | 5.9 % (+6.8 %) |

The homogenized response is within the error of the law at a point (it averages the
errors of the grains): the error is that of the learned law, not of its turning, which
the linear crystal checks to round-off. The data take 5.5 s and the training 31 s (512
walks); the polycrystal runs in 8.3 s with the learned law against 1.3 s with the
kernel of the crystal.

**Thermal strains.** morphoGen's own behaviours depend on the temperature through the
thermal expansion only (their parameters do not depend on it), and so do learned laws: the
model sees the mechanical strain, the stress-free thermal strain `α ΔT` of the material
(`expansion`: one coefficient, principal values or a tensor in the axes of the material;
`ΔT` from the stress-free state) taken out before the law, `ε_m = g ε gᵀ - α ΔT`, and the
internal variables keep `ε_m`. In finite strains the split is that of the Hencky points
(§33): the mechanical logarithmic strain `H_m = ½ ln C - α ΔT` (in the axes of the
material: `C` of `g F gᵀ`), the stress `T` conjugate to `H = ½ ln C`, the free energy per
unit reference volume. A law of `ln C` sees `H_m`; a law of `E` sees the Green-Lagrange
strain of `H_m`, `E_m = ½ (exp(2 H_m) - I) = ½ (exp(ln C - 2 α ΔT) - I)` (`expm1` of the
eigenvalues of `2 H_m`), the only strain whose logarithmic strain is `H_m`: a law of `E` of
Hencky's elasticity, `ψ(E_m) = ½ H_m : ℂ : H_m`, then gives the stresses of the Hencky
points, and laws of `ln C` and of `E` of the same elastic response agree. The stress `S_m`
of the model gives the stress conjugate to `H`, `T = J_m⁻ᵀ S_m`, and its tangent `K = ∂T/∂H
= J_m⁻ᵀ (∂S_m/∂E_m - T : ∂²H/∂E²|_{E_m}) J_m⁻¹` (`J = ∂H/∂E`, `J_m` at `E_m`: `S_m = J_mᵀ
T` differentiated); the stress conjugate to `E` is `S = Jᵀ T`, its tangent `Jᵀ K J + T :
∂²H/∂E²` (the kernels of the laws of `ln C`, `learning/logarithmic.py`), since `S : δE = T
: δH = S_m : δE_m` at a given temperature. The seam treats every model as a law of `E_m`
(`thermal_split`, `thermal_conjugate`): a law of `ln C` computes `H(E_m) = H_m` and its
`J_m`, which the seam undoes, to round-off. The tangent is symmetrized when that of the
model is symmetric to the bit (a potential, a standard model); a heated point fails where
`C` is not positive definite, as a Hencky point does. The split costs 10 µs a point (NumPy
around the kernels of `ln C`: a step of a potential 16-16 of `ln C` takes 32 µs a point
heated, 23 µs unheated). For an isotropic expansion `E_m = A (E + I/2) A - I/2` with `A =
exp(-α ΔT)` and `S = A S_m A`: the multiplicative split `F = F_m F_th`, `F_th = exp(α
ΔT)` (Lu & Pister 1975), with the free energy per unit reference volume. For an
anisotropic one the logarithms add only where `C` and `α` commute (and their derivatives
not even there), so that this split is off the Hencky points: 2.8·10⁻⁵ of the stress of
the turned crystal below along the heated gradient, for a law of `E` of Hencky's
elasticity (8·10⁻¹⁶ with `E_m` above). Until now the learned laws took the multiplicative
split with the free energy per unit volume of the heated configuration, `S = J_th A S_m A`
(`J_th = det F_th`): `J_th` times the stresses of the Hencky points, 1.1 % at `α ΔT =
3.6·10⁻³` (isotropic) and 1.8 % for the turned crystal. Small strains are unchanged;
without an expansion a change of temperature leaves the law unchanged; the expansion of a
reference material goes to its learned material (`path_errors`, the `paths` of `morphogen
learn`, the tool). *Checks* (the
linear fit of elastic data, `α =
1.2·10⁻⁵ K⁻¹`, `ΔT = 300 K`): free heating at a material point, `ε = α ΔT` and `σ = 0` to
2.5·10⁻¹⁶ (relative to `α ΔT` and `E α ΔT`); constrained heating (`σ = -E α ΔT/(1 - 2ν) =
-1800 MPa`) and a heated tension against the elastic material with the same expansion, to
10⁻¹⁵; the orthotropic crystal of expansions 1, 2 and 3·10⁻⁵ K⁻¹ turned by (30°, 50°, 70°),
heated free and constrained, gives the strains and stresses of the crystal to 10⁻¹⁵. In
finite strains: free heating gives `F = exp(α ΔT) I` exactly, as the Hencky points do
(10⁻¹⁶); a law that is Hencky's elasticity (the potential of `ln C` started on Hencky's
data, its network silenced, Hencky's law to 4·10⁻¹⁵; a law of `E` that computes `S = Jᵀ ℂ
H`), with the isotropic expansion and as the turned crystal (its orthotropic stiffness and
three expansions), gives the stresses of the Hencky points under constraint, along a
heated gradient of the six components (0.02 to 0.06) and along a heated tension to 5 %
(its lateral stresses free), to 1.3·10⁻¹⁶ to 8.5·10⁻¹⁵ (before: 1.1 % and 1.8 %), and
their strains to 3·10⁻¹⁵; heated free, no stress (10⁻¹⁵ of `E α ΔT`) and the logarithmic
strain the thermal strain `ΔT gᵀ α g` to 1.6·10⁻¹⁵; homogeneous cells on voxels (the
crystal turned by its grain) and by finite elements give the material point to 2·10⁻¹⁰ and
6·10⁻¹⁶; every model in both strains, its parameters moved, turned with the three
expansions and heated, has `∂P/∂F` the derivative of `P` along two steps to 3.4 to
7.1·10⁻⁹, and the potential and the standard model have no stress at the free stretch
`exp(ΔT gᵀ α g)` (4·10⁻¹⁴ of the constrained stress); unheated or without an expansion in
finite strains, and in small strains with or without one, every model in both strains
gives the stresses, tangents and states of the previous commit to the bit. A material
point now converges on such solutions at zero stress: its Newton iterations stop at the
round-off of the stresses of the strain (10³ machine epsilons times the stiffness times
the strain), where the relative tolerance asked for exact zeros (which the linear
elasticity of the kernels happens to give, and a network does not).

**Thermodynamically consistent laws** (`Standard`, `learning/standard.py`; `kind:
standard`; in small strains, and in finite strains below). A generalized standard
material (Halphen & Nguyen 1975; Germain, Nguyen &
Suquet 1983) has internal variables `α`, a free energy `ψ(ε, α)` and a dissipation
potential `φ(α̇)`, convex, nonnegative and zero at zero: `σ = ∂ψ/∂ε` and the thermodynamic
forces `A = -∂ψ/∂α ∈ ∂φ(α̇)`. Its steps follow the incremental variational principle
(Ortiz & Stainier 1999; Miehe 2002), `α_{n+1} = argmin_α ψ(ε_{n+1}, α) + Δt φ((α -
α_n)/Δt)`. The model learns both, in the normalized variables (`x = ε/s_ε`, `α`
dimensionless, `z = (x, α)`):

* the free energy `ψ = s_σ s_ε (W(z) - W(0) - ∇W(0)·z)`, `W(z) = ½ zᵀ L Lᵀ z + Σ_i w_i
  g(u_i·z + b_i)`: an input-convex network of one layer of `hidden` softplus ridges (`w =
  softplus(·) ≥ 0`) and a quadratic term, convex in `(ε, α)` jointly, zero with its
  gradient at the natural state (no stress, no force);
* the dissipation of a step `Φ(Δα) = φ₁(Δα) + Δαᵀ M Mᵀ Δα/(2τ)` (`τ = Δt/s_t`): with
  `plastic` (the default) a rate-independent part taken on the increment, positively
  homogeneous of degree 1 beyond the smoothing `δ` (`smoothing`: 0.01 of the normalized
  increments), so that the time step drops out, `φ₁(v) = Σ_k [S(t_k) - S(0) - ½ c_k·v]`,
  `t_k = Σ_j P_kj n_j(v) + c_k·v`, `n_j = (|B_j v|² + δ²)^½ - δ` (smoothed norms), `S(t) =
  (t + (t² + δ²)^½)/2` (a smoothed ramp), `P = softplus(·) ≥ 0`, `internal` norms and
  ridges; with `rate` a viscous part, quadratic in the rate. `φ₁` is convex (`S` convex and
  increasing of the convex `t_k`, less a linear form) and zero with its gradient at zero,
  hence nonnegative; its elastic domain is the convex set of which it is the support
  function (an ellipsoid for one norm), sharpened at the scale `δ`, and the ridges of
  norms and linear forms give cones such as `ṗ ≥ |ε̇_p|_eq`, the constraint of isotropic
  hardening in the standard form of von Mises' law.

The incremental problem is convex in `α` (strictly, `L Lᵀ` being positive definite):
Newton's method on its gradient from `α_n`, with Armijo's backtracking on the potential
far from the solution, to a residual of the normalized forces of 10⁻¹⁰ (2 to 7 iterations
a step below). By construction, whatever the parameters: the dissipation of a step `D Δt
= -∂ψ/∂α·Δα = ∇Φ(Δα)·Δα ≥ Φ(Δα) - Φ(0) ≥ 0` (`Φ` convex and least at zero), to the residual
of Newton's method; the consistent tangent, by the implicit function theorem on `∇_α J =
0`, is the Schur complement `C = (s_σ/s_ε)(W_xx - W_xα K⁻¹ W_αx)` with `K = W_αα + ∇²Φ`,
symmetric (symmetrized to the bit) and positive definite, the Hessian of the condensed
incremental energy `min_α J(ε, α)`, convex: the law is stable, and a material point or a
solver sees a monotone stress. A step depends on the strain at its end and on `α` at its
start only (the internal variables of a point). *Training*: the stresses along whole
paths, as the recurrent network, the gradients through the minimizations by implicit
differentiation. With `r_n` the gaps of the stress of step `n`, the adjoint of its state
`λ_n = W_αx r_n + λ'_{n+1}` solves `K μ_n = λ_n`; the parameters receive `∂_θ(v_n·∇W(z_{n+1})) -
∂_θ(μ_n·∇Φ(Δα_n))` with `v_n = (r_n, -μ_n)` (and `-Σ_n v_n` at `z = 0`, for `∇W(0)`), and
the previous state `λ'_n = ∇²Φ(Δα_n) μ_n`, the next state depending on it through the
dissipation only: derivatives of `W` and `Φ` along the adjoint directions, written out and
compiled by Numba with the Newton steps (Cholesky's factorization of the small matrices
by hand; 0.2 s an epoch of 96 paths of 32 steps). Its start: the quadratic term the
symmetric positive part of the linear fit for `x`, the internal variables coupled to `x` at
random; the viscous part of relaxation times log-spaced from one mean time step to the
length of the paths, as a Prony series (with relaxation times far below the steps, the
training of the standard linear solid below stalls at 4 % near its relaxed response).

*Checks*: the gradients of the objective against central differences (rate-independent,
viscoplastic and viscoelastic models) to 10⁻⁶ of the largest entry; a model whatever its
parameters (moved off their start), along paths 1.5 times beyond its data: the
dissipation of every step nonnegative, the tangent symmetric to the bit, positive definite
and the derivative of the stress of a step to 10⁻⁶, `σ = ∂ψ/∂ε` and `D Δt = A·Δα` from the
derivatives of its free energy to 10⁻⁶. A standard linear solid (`ψ = ½ ε:C_r:ε + ½ (ε -
a):C_b:(ε - a)`, `φ = ½ τ_r ȧ:C_b:ȧ`; `E = 100 GPa` both, `ν = 0.3` and 0.25, `τ_r = 0.5 s`)
is a standard model of 6 internal variables: its parameters set, the model gives its
responses to 1.2·10⁻¹⁵ in one Newton iteration a step, and its dissipation `τ_r ȧ:C_b:ȧ Δt`
to 10⁻¹⁰; learned from 18 random walks at random rates (3 × 6 steps, paths of 5 s; 600
epochs, 1.7 s), 0.11 % on the validation paths and 0.43 % along an unseen relaxation (a
strain reached in 0.05 s, then held 3 s). Integrated as a learned law: at a material point
with free lateral stresses (Newton's method with its symmetric tangent), on voxels and by
finite elements, the homogeneous cells give the response of the point to 10⁻⁶. *Against
the recurrent network*, von Mises plasticity (`σ_y = 200 MPa`, `H = 10 GPa`; the data of
the recurrent network in the table below: 96 walks of 11, 22, 33 and 12, 4 × 8 steps,
rotated, 300 epochs; 8 internal variables and 32 ridges, trained in 63 s against 8 s):

| Model | Validation paths | Tension-compression ±1 % (strains) | Shear cycle in 23 (strains) | Tension then shear (strains) | Tangent | Dissipation of the steps |
|---|---|---|---|---|---|---|
| Recurrent 32 | 4.1 % | 7.9 % (10.5 %) | 11 % (6.0 %) | 12 % (1.7 %) | not symmetric: 4 to 5 % of its largest entry | none defined (no free energy) |
| Standard, 8 internal variables | 2.3 % | 7.4 % (0.7 %) | 4.8 % (0.5 %) | 8.4 % (0.3 %) | symmetric, eigenvalues 2.6 to 500 GPa | ≥ 0 at every step: 7.7·10⁻⁵ MPa the least of 1024 validation steps |

The strains of the free components (solved for at zero stress) are 5 to 15 times closer to
the reference's, its lateral stresses being better learned. Along the cycle the work of the learned
law is the reference's, 11.11 MPa (to 3·10⁻⁵), and its cumulated dissipation, 8.72 MPa,
lies between the reference's dissipation `σ_y p` = 6.03 MPa and its plastic work `σ_y p +
H p²/2` = 10.57 MPa (5.35 MPa within 4.36 and 6.73 along the shear cycle, 2.41 MPa within
2.13 and 2.69 along the turn): the stresses fix the work, not its split between stored and
dissipated energies. Von Mises' law in its standard form stores the energy of its
hardening (`ψ ∋ ½ H p²`), the learned law dissipates about half of it: the fraction of the
plastic work it dissipates along the cycle is 0.82, that of the reference's split 0.57 (a
Taylor-Quinney coefficient, which calorimetry would measure). Its internal variables are
not `ε_p` and `p`.

*In finite strains* (data of the Green-Lagrange strain `E` and the second Piola-Kirchhoff
stress `S`) the free energy is of an objective Lagrangian strain `H` and the internal
variables, `ψ(H, α)`, and the incremental problem is that of small strains with `H` in
place of `ε`; the stress conjugate to `E` follows from `S : δE = T : δH`, `T = ∂ψ/∂H`.
`strain` chooses `H`:

* `logarithmic` (the default): `H = ½ ln C`, `C = I + 2E`, the space of morphoGen's elastic,
  von Mises and porous points in finite strains (§33; Miehe, Apel & Lambrecht 2002). Then
  `S = Jᵀ T` with `J = ∂H/∂E` (6 x 6), `J_ij = w_i Σ_ab D^i_ab f[c_a, c_b] D^j_ab` in the
  eigenbasis of `C` (eigenvalues `c_a`, `D^j = Qᵀ (∂C/∂E_j) Q`, `w_i` ½ for the normal
  components and 1 for the shears, `f[·,·]` the divided differences of `½ ln`), and the
  tangent `∂S/∂E = Jᵀ (∂T/∂H) J + T : ∂²H/∂E²`, its geometric term `2 Σ_abc f[c_a, c_b,
  c_c] T̃_ca D^j_ab D^k_bc` (`T̃ = Qᵀ T Q`, the second divided differences;
  Daleckii–Krein), both exact for equal eigenvalues with the divided differences of §33.
  Internal variables additive in `ln C` are the plasticity additive in the logarithmic
  strain, which represents the isochoric multiplicative plasticity of isotropic metals and
  is exactly that of the reference here;
* `green-lagrange`: `H = E`, `S = ∂ψ/∂E`, the tangent the Schur complement (positive
  definite: `ψ` is convex in `E`); internal variables additive in `E` are Green and
  Naghdi's plastic strain, in which an isochoric flow is not linear.

Either way the law is thermodynamically consistent, objective and symmetric by
construction: the dissipation `S : Ė - ψ̇ = T : Ḣ - ψ̇ = -∂ψ/∂α · α̇` of a step is the same
nonnegative `-∂ψ/∂α·Δα`, `S` derives from `ψ(H(E), α)`, the tangent is the Hessian of the
condensed incremental energy of `E` (symmetric; in `ln C` its geometric term may make it
indefinite under large stresses, where it is positive definite in `H`), and the law is a
function of `C`: a rotation superposed on `F` leaves `S` and the state unchanged and turns
`P = F S`. The training sees the gaps `r` of `S` through `J`, which does not depend on the
parameters: the adjoint of the stress of a step is `J r`, the rest as in small strains;
the linear fit that starts `L Lᵀ` is that of `T = J⁻ᵀ S` against `H`. The law integrates
as the other learned laws in finite strains (`P = F S`, `∂P/∂F`, turned in the axes of its
material, heated as the Hencky points: *Thermal strains* above). Newton's method now
backtracks only while the decrease it predicts is above the round-off of the incremental
potential (10⁻¹² of it): below, Armijo's test fails whatever the step, and the iterations
stalled at a residual of 10⁻⁶ (2 of the 1024 validation steps below, before). *Checks*
(`test_learning.py`), whatever the
parameters, along paths of gradients to 15 %: the gradients of the objective against
central differences to 10⁻⁶ (both strains; `J` and the geometric term to 3·10⁻¹⁰ and
7·10⁻⁹ in the scratch checks); the dissipation of every step nonnegative, `S = ∂ψ/∂E`,
`D Δt = A·Δα` and `∂S/∂E` the derivative of the stress of a step to 2.5·10⁻⁹, 3.4·10⁻⁹ and
1.8·10⁻⁹ (logarithmic; 4·10⁻¹⁰, 8·10⁻¹⁰ and 1.5·10⁻¹⁰ in `E`), the tangent symmetric to the
bit (with a negative eigenvalue at 34 of 90 steps in `ln C`, none in `E`); at the points
`∂P/∂F` to 5·10⁻⁹; a rotation superposed on two steps of gradients turns `P` and `∂P/∂F` to
3·10⁻¹⁵; the small strain model of the same parameters, at gradients `λ h` and scales `λ
s`, recovered to the first order of `λ`: Cauchy stresses within 3.1·10⁻², 3.1·10⁻⁴ and
3.1·10⁻⁶ of it at `λ` = 1, 10⁻² and 10⁻⁴ (`h` its data, to 1 %; 12.5 %, 0.13 % and 1.3·10⁻⁵
in `E`); a tension to 8 % at a material point, its lateral stresses solved for, on voxels
and by finite elements to 10⁻⁶; turned, the law of the turned gradient turned back to
10⁻¹²; heated free, `F = exp(α ΔT) I`.

*Against the recurrent network at large strains*: von Mises plasticity in finite strains
(the Hencky points; `σ_y = 200 MPa`, `H = 2 GPa`), 128 random walks of the logarithmic
strains 11, 22, 33 and of the simple shear 12 to 10 % (4 × 8 steps, a step a segment, the
diagonal of the gradient `exp(e) - 1` so that the volume change is that of the walk,
`volumetric: 0.01`; Green-Lagrange strains to 22 %, `J` within 0.3 % of 1, `S` to 906
MPa), 96 for the training, rotated, 300 epochs; unseen paths within the strains of the
data, the lateral stresses free: a tension–compression cycle `F_11 - 1` = ±0.1, a shear
cycle ±0.15 in 23 (not driven) and a tension of 0.06 then a shear of 0.12:

| Model | Validation paths (training paths) | Cycle ±10 % (strains) | Shear cycle in 23 (strains) | Tension then shear (strains) | Dissipation along the cycle |
|---|---|---|---|---|---|
| Recurrent 32, `E` | 64 % (63 %) | no solution (from 0.41 of the path) | no solution (from 0.68) | 34 % (26 %) | none defined |
| Recurrent 32, `ln C` (below) | 11.2 % (11.7 %) | 11 % (2.2 %) | 10 % (6.8 %) | 12 % (1.2 %) | none defined |
| Standard, `ln C`, 8 internal variables | 11.4 % (10.9 %) | 19 % (0.56 %) | 11 % (0.80 %) | 29 % (0.41 %) | 180 MPa, between 77 (`σ_y p`) and 225 (`σ_y p + H p²/2`) |
| Standard, `E`, 8 internal variables | 64 % (62 %) | 56 % (48 %) | 12 % (10 %) | 36 % (24 %) | 108 MPa |
| (small strains, the same walks: Recurrent 32, Standard) | 10.9 %, 10.6 % | | | | |

The measures decide: in `E` and `S` the response of a metal at 20 % is far from that of
its small strains (`S = Jᵀ T`, `J` of the stretches: the second Piola-Kirchhoff stress of
a flow at constant Kirchhoff stress falls as `1/λ²`), and the recurrent network and the
standard model of `E` do not even fit their training paths (63 % and 62 %), where in `ln
C` the problem is that of small strains: the standard model fits the large strains as the
small strain models fit the same walks in small strains (10.9 % and 10.6 %); along the
cycle and the shear, the material point finds no lateral strains of zero stress with the
recurrent law (after four divisions of a step), and those of the standard model of `E` are
10 to 48 % off, its tangent positive definite (95 MPa to 99 GPa). These walks reach 200
times the yield strain (10 at 1 % above) and the hardening is large (the yield stress 4.9
times its start at the end of the cycle, `p` = 0.38): harder than the small strain test,
which 300 epochs leave under-fitted (the best epoch the last; 1000 epochs give 8.8 % on
the validation paths, 8.4 % on the training paths, the best epoch 611). The dissipation of
the 1024 validation steps is nonnegative (2.5·10⁻² MPa the least) and the tangent
symmetric, with a negative eigenvalue at 14 steps (-385 MPa against 585 GPa, the geometric
term). Along the unseen paths the learned work is within
6 %, 6 % and 20 % of the reference's and the cumulated dissipation of the cycle and of the
shear between its dissipation and plastic work (92 MPa within 51 and 115), that of the
turn 4 % above (43 MPa, its work 20 % too large). It trains in 70 s against 6 s for the
recurrent network.

*The other learned laws in the logarithmic strain* (`strain` of `FeedForward`, `Potential`
and `Recurrent`, in the `model` section of `morphogen learn` and the tool). In finite
strains they see `H = ½ ln C` of the Green-Lagrange strains of their data (normalized by
`s_ε`, as `E`) and give the stress `T` conjugate to it (normalized by `s_σ`): `S = Jᵀ T`
and `∂S/∂E = Jᵀ (∂T/∂H) J + T : ∂²H/∂E²`, by the kernels of `Standard`
(`learning/logarithmic.py`; `J` and the geometric term of the divided differences of §33).
With `x = H/s_ε`, the perceptron is `T/s_σ = L x + N(x)`; the potential `ψ(H) = s_σ s_ε
(W(x) - W(0) - ∇W(0)·x)`, `T = ∂ψ/∂H`, so that `S = ∂ψ(H(E))/∂E`: hyperelastic, its tangent
the Hessian of `ψ(H(E))` (symmetric, symmetrized to the bit; convex in `H`, not always in
`E`, the geometric term), and Hencky's energy `½ H : ℂ : H` is its quadratic term: its
start, the symmetric positive part of the linear fit of `T = J⁻ᵀ S` to `H`, is Hencky's law
on Hencky's data. The recurrent network is driven by `H` and its increments, `u_n =
(H_{n+1}/s_ε, ΔH_n/s_Δε)` (and `Δt_n/s_t`), and gives `T_{n+1}/s_σ = V h_{n+1} + Q
H_{n+1}/s_ε + q` (`h` its state), its tangent `∂T/∂H_{n+1}` (the state at the start held)
pulled back as above. The training sees the gaps `r` of `S`, which reach `T` as `J r` (`J`
of the data, computed for each mini-batch after its rotations: `H(R C Rᵀ) = R H(C) Rᵀ`), in
the compiled backpropagation through time for the recurrent network; the linear terms start
at the fit of `T` to `H`. A law of `ln C` is a function of `C`: objective. `green-lagrange`
is the law of `E` of before, to the bit: the losses, parameters, stresses, tangents and
states of the five models in small and finite strains (118 arrays, the material points
among them) are those of the previous commit, and the files written before the option,
whose options do not name the strain, load as laws of `E` and run to the bit. A new model
sees `ln C` by default: the space of morphoGen's Hencky points (elastic, von Mises,
porous), where Hencky's elasticity is linear and isotropic plasticity is that of small
strains, the space of `Standard`, both measures agreeing at small strains; the measures
below decide it. *Checks* (`test_learning.py`, whatever the parameters, along gradients to
15 %): the gradients of the objectives against central differences to 10⁻⁶ (1.7·10⁻⁹,
2.4·10⁻⁷ and 1.5·10⁻⁹ for the perceptron, the potential and the recurrent network); the
tangents `∂S/∂E` the derivatives of the stresses (of a step) to 1.6·10⁻⁹, 1.6·10⁻⁹ and
1.7·10⁻⁹, `S = ∂ψ/∂E` to 1.3·10⁻⁹, the steps of points the recurrence of the paths to the
bit; at the points `∂P/∂F` to 4.6·10⁻⁹ and a rotation superposed on two steps of gradients
turning `P` and `∂P/∂F` to 3·10⁻¹⁵; the small strain model of the same parameters recovered
to the first order of `λ` (3.5 %, 4.0 % and 2.8 % at `λ = 1`, a hundred times less at 10⁻²,
10⁴ times at 10⁻⁴); a potential of `ln C` turned, the law of the turned gradient turned
back to 4·10⁻¹⁵, and at a material point, on voxels and by finite elements to 9·10⁻⁸ and
5·10⁻⁹; heated free, `F = exp(α ΔT) I`. The linear law of `ln C` of Hencky's data being
Hencky's law, heated under constraint and along a heated tension it gives the stresses of
the Hencky points to 1.7·10⁻¹⁴ and their strains to 5·10⁻¹⁵, their split `T = ℂ : (½ ln C -
α ΔT)` being now that of the learned laws (*Thermal strains* above); with the split of
before, the free energy per unit volume of the heated configuration (`S = J_th A S_m A`),
it gave `J_th = exp(3α ΔT)` times their stresses, 1.1 % apart at `α ΔT = 3.6·10⁻³`.

*Measured.* On the large-strain walks above (the table: 300 epochs, rotated), the logarithmic
strain fixes the recurrent network: 11.2 % on the validation paths and 11.7 % on its
training paths where that of `E` misses its own (63 %), as on the same walks in small
strains (10.9 %); it finds the lateral strains of the unseen cycle and shear where that of
`E` finds none, and it trains in 6 s (5 s in `E`). A second seed gives 10.7 % (`E`: 63 %),
and 1000 epochs 8.3 % (8.7 % on its training paths; the cycle, the shear and the turn at
5.2 %, 5.9 % and 8.2 %, their strains 5.7 %, 4.4 % and 2.5 %; 20 s) where the network of
`E` stays at 63 % (58 % on its training paths, the cycle 70 %). Along the unseen paths its
stresses are closer than the standard model's (7.8 to 12 % against 11 to 29 %, two seeds),
its lateral strains farther (1.2 to 13 % against 0.4 to 0.8 %: the free energy of the
standard model gives better lateral stresses, as in small strains), and it has no
dissipation inequality. Trained on these walks it runs on voxels as at a material point
(5·10⁻⁷, the tolerance of the solver; the material point 12 % from the reference along a
tension to 8 % and back), its tangent symmetrized for the conjugate gradients; a recurrent
network of 6 states after 20 epochs on 8 paths did not converge there with its symmetrized
tangent, nor in `E`, and does with its full one (GMRES, §31).
Hencky's elasticity (`E = 200 GPa`, `ν = 0.3`; 24 walks of the six components, 18 for the
training, `volumetric: 0.3`, 300 epochs, unrotated; a uniaxial tension at a material point,
its lateral stresses free; relative root mean squares of the gaps):

| Walks | Model | Validation paths, `E` | Validation paths, `ln C` | Tension (lateral strains), `E` | Tension (lateral strains), `ln C` |
|---|---|---|---|---|---|
| to 4 % (`E` to 9 %), tension to 3 % | linear fit (the start, network silenced) | 25 % | 4·10⁻¹⁵ | | |
| | Potential 16-16 | 4.2 % | 0.017 % | 0.81 % (3.2 %) | 0.022 % (0.017 %) |
| | FeedForward 16-16 | 12.5 % | 0.027 % | 3.7 % (4.6 %) | 0.004 % (0.03 %) |
| to 10 % (`E` to 25 %), tension to 10 % | linear fit | 54 % | 3·10⁻¹⁵ | | |
| | Potential 16-16 | 16 % | 0.022 % | 4.5 % (6.4 %) | 0.022 % (0.018 %) |
| | FeedForward 16-16 | 30 % | 0.025 % | 6.4 % (34 %) | 0.008 % (0.014 %) |

In `ln C` the networks learn the law to 0.02 % whatever the strains (their linear terms
start at the law itself, their networks at small weights that the training reduces); in
`E` the potential is two to three times better than the perceptron, and both degrade with
the strains.

**MFront sources** (`learning/mfront.py`, §37). A learned law goes to the codes that
MFront serves (Abaqus, Cast3M, Code_Aster, AMITEX_FFTP) as morphoGen's own behaviours do:
`morphogen mfront`, `morphogen.io.mfront_source` and the AMITEX and Abaqus exports take a
learned material and write an MFront behaviour whose constants are the trained parameters
(to the bit) and whose integrator is morphoGen's C++ port of the model
(`learning/learned.cpp`, the forward passes and tangents above written out: no runtime of
NumPy, Numba or a learning framework in the solver). The measures are those of the
models: in finite strains MFront's Hencky strain is `½ ln C` and its stress the `T`
conjugate to it, so that a law of `ln C` gives MFront its `T` and `∂T/∂H` without the
pull-back `S = Jᵀ T` (MFront computes its own), and a law of `E` uses MFront's
Green-Lagrange measure. The state of the recurrent network and the internal variables of
the standard model are auxiliary state variables of the behaviour, zero at the natural
state; the thermal split is that of the Hencky points (`½ ln C - α ΔT`, the strain at the
start of the step too), the expansion in the axes of the material; a law in the axes of
its material is an orthotropic behaviour, turned by the solver with the grains. The
compiled laws follow morphoGen's integration of the same laws to the round-off (5.6·10⁻¹⁶
of the stress in small strains, 1.9·10⁻¹⁴ in finite strains, heated and turned; the
tangents the central differences of the stresses to 1.3·10⁻¹⁰; the umat and abaqus
interfaces called as AMITEX and Abaqus call them, to 9·10⁻¹³: §37). Not exported: a law
of `E` that expands in finite strains (its split `E_m = ½ (exp(2 H_m) - I)` with its
derivatives is not written in the source) and a law in the axes of the sample with an
anisotropic expansion.

**The interface** (tab Learning, `gui/tools/learning.py`). The tool *Learn a behaviour*
takes its data from a behaviour at a material point (the behaviours of Mechanics, a
material of the configurations, or a behaviour of the workspace) or from the homogenized
responses of a morphology of the workspace (its phases' materials, the behaviour of one
phase, FFT on its voxels, its grains turned); the fields of the random paths, of the model
(the standard model among them: its internal variables, the time step for a viscous
dissipation; the strain that every model sees in finite strains, logarithmic by default)
and of the training are generated from the sections `data`, `model` and
`training` of `morphogen learn` with their defaults. The job runs in the thread of the tools, reports
the paths of the data and then the losses of each epoch, and stops at the next of them;
it draws the learning curves (the best epoch marked) and the learned law along a
validation path at a material point (a preset or custom path, turned by an orientation for
a crystal) against the reference, tabulates them with the errors of the validation paths,
and writes `learned.npz`, the data, `material.json` and the `learning.yaml` that learns it
again. The learned law joins the workspace as a behaviour (B) that names its model in its
folder (saved and opened with the workspace); the loading paths of morphologies give it to
a phase (a behaviour of the workspace), the material point of Mechanics turns it by an
orientation. Measured: isotropic elasticity (10 walks, a perceptron 8-8, 50 epochs) 0.16 %
on the validation paths and 0.09 % along a uniaxial tension (its lateral strains 0.24 %),
the learned matrix of a morphology the response of the elastic one to 0.04 %; a cubic
crystal learned with the rotations of the cube, checked turned by (30°, 50°, 70°), 0.08 %
and 0.06 %; von Mises plasticity with the defaults of the form but 96 walks, rotated (5 s
in all): 6.0 % on the validation paths, 13.5 % along a tension-compression cycle.

**Measured accuracies** (relative root mean square of the stress gaps along a path;
`E = 200 GPa`, `ν = 0.3`):

| Behaviour, data | Model | Validation paths | Unseen paths, at a material point |
|---|---|---|---|
| isotropic elasticity, 7 walks | FeedForward 8-8, Potential 8-8 (50 epochs) | 0.2 %, 0.08 % | uniaxial stress < 1 % |
| Hencky, finite strains (`E` up to 9 %), 18 walks of 6 components | Potential 16-16 of `E` (300 epochs) | 4.3 % (FeedForward 12.5 %, the linear fit 25 %) | uniaxial tension to 3 %: 0.9 % |
| the same, and walks to 10 % (`E` up to 25 %) | Potential 16-16 of `ln C` (300 epochs) | 0.017 %, 0.022 % (FeedForward 0.027 %, 0.025 %; the linear fit, Hencky's law: 4·10⁻¹⁵) | uniaxial tensions to 3 % and 10 %: 0.022 % (of `E`: 0.81 % and 4.5 %; the 0.9 % above its largest gap) |
| von Mises, `σ_y = 200 MPa`, `H = 10 GPa`, 96 walks of 11, 22, 33, 12 (32 steps) | Recurrent 32, rotated (300 epochs) | 4.1 % | tension-compression to ±1 % (free lateral stresses): 7.9 % (strain 10.5 %); shear cycle in 23 (not driven): 11 %; tension then shear: 12 % |
| the same | Recurrent 32, not rotated | 6.6 % (training loss 13 times below) | 20 %, 129 %, 15 % |
| the same | FeedForward 32-32 | 33 % | 104 %, 110 %, 51 %: a function of the strain has no hysteresis |
| the same | Standard, 8 internal variables, 32 ridges, rotated (300 epochs) | 2.3 % | 7.4 % (strain 0.7 %), 4.8 %, 8.4 %; the dissipation nonnegative, the tangent symmetric |
| standard linear solid, 18 walks at random rates | Standard, 6 internal variables, viscous (600 epochs) | 0.11 % (its parameters set: 1.2·10⁻¹⁵) | relaxation of a held strain: 0.43 % |
| von Mises in finite strains, `H = 2 GPa`, 128 walks of the logarithmic strains 11, 22, 33 and the shear 12 to 10 % (`E` to 22 %) | Standard of `ln C`, 8 internal variables, rotated (300 epochs) | 11.4 % (Recurrent 32 of `E`: 64 %; Standard of `E`: 64 %) | cycle ±10 % (free lateral stresses): 19 % (strain 0.56 %); shear cycle in 23: 11 %; tension then shear: 29 % |
| the same | Recurrent 32 of `ln C`, rotated (300 epochs) | 11.2 % (1000 epochs: 8.3 %) | cycle: 11 % (strain 2.2 %); shear cycle in 23: 10 % (6.8 %); tension then shear: 12 % (1.2 %) |

The plasticity test trains in about 5 s on one core (2.8 s of data), 63 s with the
standard model (a Newton solve at each step of each path). Limits: the
accuracy of the path-dependent law is that of the data and of the training (a few % in
distribution, about 10 % on cycles and directions it has not seen; six components
driven need more paths: 10 % on validation paths with 192 walks without rotations); a
recurrent law depends somewhat on the size of the steps (train with the increments it
will run); its internal variables have no physical meaning (no cumulated plastic strain
in the outputs) and no dissipation inequality is imposed, which the standard model
imposes by construction (its internal variables have no physical meaning either, and the
split of the plastic work between stored and dissipated energies is not identified by
stress data); a feed-forward law is
path-independent. A crystal needs the rotations of its group or many more paths, and its
uniaxial tensions at a point (whose free lateral stresses Newton's method solves with the
learned tangent) stay at 8 to 25 % with 512 walks. The temperature is not an input of the
models: morphoGen's behaviours have no parameter that depends on it, so that data at
several temperatures would teach nothing (an MFront behaviour of the temperature would:
then the temperature, or its change, an input of the networks, with data at several
temperatures). Left for later: a
dissipation potential of the state (an isotropic hardening `σ_y(p) |ε̇_p|` explicit in the
state of the step, as Ortiz & Stainier's updates allow) and deeper input-convex networks
of the free energy, the temperature as an input for MFront data, the symmetry groups of
other lattices (hexagonal) in the training, training on the responses of the solvers
on the GPU, and in the MFront sources the thermal split of the laws of `E` in finite
strains (`E_m = ½ (exp(2 H_m) - I)` and its first and second derivatives, the divided
differences of the exponential).
