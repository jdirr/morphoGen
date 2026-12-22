# 244. The texture of images and the noise floor of the correlation of subsets (`imaging.autocorrelation`, `imaging.registration`)

**Autocorrelation** (Tong et al. 2026, Supplementary Material S1). On a region of `N`
voxels the grey levels less their mean, `Ĩ`, padded with zeros to at least `2s_i − 1` along
each axis so that the correlation is linear, give `AC(r) = Σ Ĩ(x)Ĩ(x + r) / Σ Ĩ²` by the
theorem of Wiener and Khinchin; the paper's estimator is not divided by the number of
pairs `n(r) = Π(s_i − |r_i|)` (`normalization="pairs"` divides by it). The radial curve
averages `AC` over the shells `k ≤ |r| < k + 1` (the half space `r_z ≥ 0` weighted 2 off
its plane, by symmetry), with the standard deviation over each shell. The paper labels a
shell by `k` (`r_bin = ⌊|r|⌋`, S1): its lags reach `k + 1`, their mean radius lies about half
a voxel beyond `k`, and lengths read on `k` are shorter by about that much than those of
the curve (`on="radii"`). Checked on white noise filtered by a Gaussian of 1.5 voxels: its
autocorrelation is that of the kernel, the product of the autocorrelations of its three 1D
Gaussians, averaged over the same shells, found to 0.02. The lengths at `1/e`, 0.10 and
0.01 are those of the main text (Table 1), interpolated between the two lags around the
threshold, or the first lag at or below it (S2.1).

**The representative volume of the texture** (S2.2). Cubic regions of growing edges about
one centre; the window of the regions `i − 3` to `i` is stable when the coefficient of
variation of its lengths (sample deviation over mean) is at most `ε` — 0.05, 0.10 and 0.20
at `1/e`, 0.10 and 0.01 — or its deviation at most 0.5 voxel; the representative region is
the first of the first window from which all later windows are stable (the persistence of
S2.2), which gives the smallest regions of the paper's Table S1. The paper's subsets follow
the feature size, `subset ≈ 7.14 L_{1/e} + 23.7` (Fig. 24a, `R² = 0.66`), rounded here to
the nearest odd number.

**Subsets** (Eqs. 6–11; `register`). A cubic subset of `2M + 1` voxels about `c` is matched
by the affine map `W(ξ; p) = ξ + u + Gξ` minimizing the zero-normalized sum of squared
differences, by the inverse compositional Gauss-Newton method (Baker & Matthews 2004; Pan,
Li & Tong 2013): `SD = ∇f ∂W/∂p` and `H = SDᵀSD` from the reference once; each iteration
`Δp = −H⁻¹ SDᵀ[(f − f_m) − (Δf/Δg)(g(c + W) − g_m)]` and `W ← W(p) ∘ W(Δp)⁻¹` (4 × 4
matrices), until `|Δu| + M|ΔG| < 10⁻⁴`; `g` by cubic B-splines, `∇f` by central differences
of the fourth order; the start given, or the integer peak of the cross-correlation over a
window (Eq. 6, by FFT). The derivatives reach two voxels beyond a subset, which must lie in
the image: on its faces the stencil would hold the voxel itself, correlated with its noise,
and bias the subset. Errors against the truth (Eqs. 1–2, S10): the bias `μ` (the mean error), the noise
floor `σ` (the deviation about it, `1/N`), `u_rms = (|μ|² + |σ|²)^{1/2}`.

**The noise floor in closed form.** Images `f = F + a`, `g = F + b` of the same clean image
`F` with white noises of deviation `σ_n`. To first order the fixed point of the iterations
is `δp = H⁻¹ SDᵀ(a − b)`: its covariance is `2σ_n² H⁻¹`, `σ_n² H⁻¹` with the noise in `g`
only (the paper's synthetic noise added to a single reference), and the noise floor of a
component over the subsets the root mean square of `√(n) σ_n [H⁻¹]_ii^{1/2}` (`noise_floor`).
The noise of `f` also enters its gradients, `δp ⊃ H⁻¹ S_aᵀ a`, whose covariance
`σ_n⁴ H⁻¹ Q H⁻¹` depends on the subset and the stencil alone (`Q = Σ_i Σ_o d_o² [Σ_ξ J_i J_iᵀ −
Σ_{ξ, ξ+o e_i} J_i(ξ) J_i(ξ + o e_i)ᵀ]` by Isserlis' theorem, `d_o` the weights of the
derivative, checked on 4 000 draws): below one percent of the floor on the beads of the
tests. Checked on beads of 1.2 voxel imaged at 56 voxels a side, subsets of 15 voxels and
`k = 5 %` in one image or both, six draws: the measured floor is the closed form within
12 % (about thirty independent subsets). Subsets that overlap correlate their errors, and
their deviation about their own mean falls short (about 10 % for subsets of 15 voxels every
6); noise clipped at zero on a black background lowers it too (15 %, subsets of 15).

**Clipped noise.** The paper's second image is `clip(round(f + n), 0, 255)`: where `f` is
near a bound, the noise is censored. The censored normal law gives each voxel the mean
`E = a Φ(α) + b (1 − Φ(β)) + f (Φ(β) − Φ(α)) + σ (φ(α) − φ(β))` and the second moment
`a² Φ(α) + b² (1 − Φ(β)) + (f² + σ²)(Φ(β) − Φ(α)) + σ[(f + a) φ(α) − (f + b) φ(β)]`,
`α = (a − f)/σ`, `β = (b − f)/σ` (`clipped_variance` and `clipped_mean`, checked against
400 000 draws to 1 %). The noise floor of a subset is then `[H⁻¹ (Σ_x v(x) J Jᵀ) H⁻¹]_ii`
with the variance `v(x)` of each voxel (the noise is independent from voxel to voxel). The
mean is shifted too, by `+σ/√(2π)` at 0 and `−σ/√(2π)` at 255 and not elsewhere: on an
image of the two bounds only it is an affine change of contrast, which the
zero-normalization removes; on an image of intermediate levels as well (the partial
volumes of walls), it is not, and it moves each subset by a fixed amount, `δp = H⁻¹ Jᵀ e`,
`e` the residual of the expected image at zero displacement. A measurement over the
subsets counts the spread of these shifts in its noise floor, and so does the closed form
(added in quadrature). Beads on a black background, imaged at 56 voxels a side, subsets of
15: the measured floor is the clipped closed form within 12 %, below the unclipped one.
The paper's birch S1 (levels of 0, 255 and between, subsets of 81): the clipped noise alone
predicts 0.0006 voxel across the grain, the shifts of the subsets 0.0030 and 0.0026, the
two 0.0029 and 0.0023 against 0.0028 and 0.0022 measured (§246).

A subset whose Hessian does not determine its twelve parameters (its eigenvalues, the
parameters scaled to the displacements at its faces, more than `10¹⁰` apart: no texture
along some direction) is left out of the measurement and of the closed form.

**Round trips.** Rendered beads translated by (0.3, −0.2, 0.45) voxel are found with a bias
below `2 × 10⁻³` and `u_rms < 5 × 10⁻³` voxel by subsets of 21, noise-free: the error of the
partial volumes and of the cubic interpolation; stretched by (1.03, 1, 0.98) about their
centre, their gradient within `10⁻³`. The translations of the paper (`examples/
dvc_synthetic.py`, 112 voxels a side, subsets of 31) show the bias of the interpolation,
odd about half a voxel: 0 at 0, 0.5 and 1 voxel, ± 0.0007 voxel at 0.2 and 0.8. The elastic
field of a packing of stiff spheres (30 %, contrast 20) stretched by 2 %, rendered and
measured by subsets of 15: `u_rms` 0.03 voxel for displacements up to 0.76 voxel, the error
of an affine subset in a field that varies within it (the paper's model mismatch).

**Against the paper.** Beads one per hundred voxels, at least 3 voxels apart, imaged
through a Gaussian of 1.6 voxels in 8 bits (112 voxels a side): `L_{1/e}` = 2.43 and
`L_{0.10}` = 3.83 voxels, the paper's synthetic beads 2.4 and 3.9 (Table 9; the Patel beads
2.2 and 3.4); their ratio 1.58 is near the `√(ln 10) = 1.52` of a Gaussian autocorrelation,
`exp(−r²/4σ²)`, that of Gaussian beads at random; the representative region of their texture 12 voxels at
`1/e`, the paper's 12 to 18 (Table S1); their noise floor with subsets of 31 and `k = 5 %`
added to the 8-bit reference, 0.0025 voxel measured and 0.0024 in closed form, the paper's
0.002 (its bead density and brightness are not given). A model of the syntactic foam of
the DVC Challenge 1.0 — hard spheres of lognormal radii (mean 27.5 µm, deviation 7 µm),
37 % of the volume, at 10 µm voxels, blurred by 0.5 to 0.8 voxel — gives 1.7 to 1.9 and 2.7 to
2.8 voxels against 2.2 and 4.2 for the paper's scans (DVC1 S4, Table 2): the model has no
glass walls, no clustering of the balloons and no artefacts of reconstruction, which the
scans carry at the longer lags.
