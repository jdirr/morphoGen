# 245. Digital volume correlation: subsets on a grid, their compatible field, strains and series (`imaging.correlation`)

**Subsets on a grid** (`correlate`). Nodes every `step` voxels, as far into the image as a
subset and the reach of its derivatives allow (§244); each subset matched by the inverse
compositional Gauss-Newton method, started from a guess and optionally from the integer
peak of the cross-correlation about it. The guesses: the affine map of the whole images
(`affine_guess`: the two images averaged into blocks to about 64 a side, matched as one
subset spanning 80 % of them, started from the peak of their cross-correlation, the map
then written about the centre in voxels), a field already measured (trilinear between its
nodes), or given parameters. A node is kept when its subset converges, its zero-normalized
cross-correlation reaches `min_zncc` (0.7) and it passes the normalized median test of
Westerweel & Scarano (2005) against its 26 neighbours, `|u_i − med u_j| / (med |u_j − med
u_j| + 0.1) ≤ 2` for each component. The subsets are matched on threads (SciPy's
interpolation runs in parallel on them).

**The compatible field** (`compatible`). Each node `i` has the twelve parameters `p_i =
(u_i, G_i)` of its subset and the Hessian `H_i` of its cost in grey levels. The field `û`
on the nodes, with its gradient at the nodes by central differences (one-sided on the
faces), `A_i û`, minimizes

$$\sum_i (A_i\hat u - p_i)^\mathsf T H_i (A_i\hat u - p_i) + \alpha \lVert D_2 \hat u\rVert^2,$$

the kept nodes only, `D₂` the second differences along each axis at the inner nodes (zero
for affine fields; `α` 1e-8 of the mean `H_uu` by default, enough to determine the nodes
of rejected subsets from their neighbours). Its normal equations are sparse, solved by
SuperLU. Why this objective: ALDVC (Yang et al. 2020) minimizes `Σ C_i(p_i)` under `p_i =
A_i û` by an augmented Lagrangian, alternating subsets penalized towards `A_i û` and a
global fit; with each cost replaced by its model of the second order about its minimum,
`C_i(p) ≈ C_i* + (p − p_i)ᵀ H_i (p − p_i)/Δf_i²`, the constrained minimum is the weighted
least squares above, with `H_i/Δf_i²`. Weighing by `H_i` instead (the inverse of the
covariance of the subset up to the variance of the noise, §244) makes it the best linear
unbiased fit for a noise uniform over the image. The subsets can be matched again from `û`
and its gradient and the fit repeated (`iterations`).

Checks. An affine field given at the nodes, with random positive Hessians, is its own fit
to 1e-8; a node rejected and corrupted by 3 voxels takes the affine value from its
neighbours. Rendered beads (48 voxels a side) rotated by 3°, stretched by 1.02 and 0.99 and
translated: the affine guess within 0.15 voxel and 0.01 of gradient, the measured field
within 0.01 voxel (RMS), its mean gradient within 2e-3, locally or compatibly. A wave
`u_x = sin(2π z / λ(z))` (λ from 160 to 128 voxels over 64), subsets of 15 every 4: without
noise both fields err by 0.02 voxel, the bias of an affine subset in a curved field,
`½ u'' ⟨ξ²⟩` with `⟨ξ²⟩ = M(M + 1)/3`; with 5 % of noise, the compatible field lowers the
error of the gradients from 3.4e-3 to 2.4e-3 and raises that of the displacements from
0.017 to 0.019 voxel (presumably because the errors of overlapping subsets are correlated,
which the fit takes as independent). The local field is the default.

**Resolution.** A subset measures the field averaged over it. The sinusoid of the paper
(Eq. 12), `A(s) sin(2π s / λ(s))` with `λ` linear in `s`, has the phase `θ = 2π s/λ(s)`,
`θ' = 2π (λ − s λ')/λ²`: its local wavelength `2π/θ'` is shorter than `λ` (16 voxels where
`λ` is 32, `s = 51`, for `λ` from 64 to 24 over 64 voxels), and subsets of 15 voxels
average it out there.

**Strains and series.** `ε = (G + Gᵀ)/2` and `E = (G + Gᵀ + GᵀG)/2`. Cumulative series:
each image against the reference, started from the field of the one before; incremental:
each against the one before, `u_k(X) = u_{k−1}(X) + Δu_k(X + u_{k−1}(X))` and `I + G_k =
(I + ΔG_k)(I + G_{k−1})`, `Δu_k` trilinear between its nodes. Beads translated by 1.5, 3 and
4.5 voxels are found within 0.01 voxel either way.
