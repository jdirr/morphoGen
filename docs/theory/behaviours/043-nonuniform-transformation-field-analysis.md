# 43. The nonuniform transformation field analysis (`homogenization.ntfa`)

The NTFA of Michel & Suquet (2003, 2004), a reduced model of
the nonlinear response of a periodic voxel microstructure whose phases follow the von
Mises model of §31 with isotropic and kinematic hardening (rate-independent or Norton
viscous).

*Modes.* The plastic strain of each plastic phase `r` is sought as
`ε_p(x) = Σ_k ξ_k μ_k(x)`, the modes `μ_k` supported by `r`. `train_ntfa` computes them
from snapshots: full-field simulations along training paths
(`NonlinearFFTProblem`, `integration: full`, the plastic strain of every voxel at the
end of every step), whose proper orthogonal decomposition phase by phase (an SVD of the
snapshots, weighted so that the Euclidean product is the double contraction of strain
tensors) gives orthogonal modes; snapshots of rank one (uniform fields) give one mode.
Each mode is normalized as Michel & Suquet's, `<μ_eq>_r = 1` (`μ_eq` its von Mises
equivalent strain): a mode concentrated where the stress has reached the yield stress
then has a reduced stress equal to it. (The quadratic normalization `<μ:μ>_r = 3/2`,
`normalization="rms"`, delays yielding: errors 16 to 18 % against 7 to 9 % on the
example below at 16³ voxels.)

*Influence.* Linear elastic solves on the same voxels (the FFT solver of §16: trilinear
voxels, full integration) give the strain fields `A_j` of the six unit macroscopic
strains and `D_k` of the modes taken as eigenstrains (the element loads
`−∫ B^T C μ_k`), so that `ε = A E + Σ D_k ξ_k` and `σ = C(ε − ε_p)`:

`Σ = L E + Σ_k ρ_k ξ_k`, `τ = a E + d ξ`, `τ_k = <σ : μ_k>_r`,

with `L = <C A>` (the apparent stiffness), `ρ_k = <C (D_k − μ_k)>`,
`a_kj = <C A_j : μ_k>_r` and `d_kl = <C (D_l − μ_l) : μ_k>_r`. Hill's lemma gives
`ρ_k = −c_r a_k` and the symmetry of `c_r d` (checked to 1e-8).

*Reduced laws.* The law of each phase is written for its reduced variables:
`f_r = ‖τ_r‖ − R0 − R(p_r)`, `Δξ_r = Δp_r τ_r/‖τ_r‖`, `p_r` the cumulated reduced plastic
strain, with `f_r = 0` (plasticity) or `Δp_r = Δt <f_r/K>^N` (Norton): for one uniform
mode, exactly the law of the phase. Each step is integrated by backward Euler: Newton's
method on the reduced variables, the unknowns `q_r` of the active phases (`Δp_r`, or the
viscous overstress `K (Δp_r/Δt)^(1/N)`, better conditioned near the yield surface) and
the free macroscopic strains (mixed control), with an analytic Jacobian and
backtracking; the active set is corrected until consistent (unloading phases elastic).
*Kinematic hardening.* Each Armstrong–Frederick term `(C_k, D_k)` of a phase has a
reduced backstress `x_k` (a vector over its modes): `f_r = ‖τ_r − x_r‖ − R0 − R(p_r)`
with `x_r = Σ_k x_k`, `Δξ_r = Δp_r (τ_r − x_r)/‖τ_r − x_r‖`, and over a step
`x_k = (x_k^n + C_k Δξ_r)/(1 + D_k Δp_r)` (backward Euler; `D_k = 0`: Prager): for one
uniform mode, exactly the backstress of the phase (`X = (2/3) C ε_p` gives `x = C ξ`).
Checked: uniform fields along a load-reverse-reload cycle within 1e-7 (1e-6 with
viscosity, the tolerance of the full field); a stiff sphere in a matrix with
Armstrong–Frederick hardening, trained on one cycle, along two cycles of another
amplitude: largest error 4.9 %, 0.9 % at the end.

No field is computed online; `local_fields` rebuilds the strain, plastic strain and
stress fields of a reduced state (`keep_fields=True`), `save` and `load` store the model.
The mean stress and strain of every phase follow from phase averages of the influence
fields (their weighted sums are the macroscopic ones, to 1e-8). In configurations,
`homogenization: ntfa: {training: {paths}, modes, save, full_field}` trains the model
on the voxel image and follows the `paths` with it (`<name>.ntfa`), the full field too
with `full_field: true` (`homogenize(..., ntfa=...)`; template `homogenization_ntfa`).

*Checks* (`tests/test_ntfa.py`). One phase: the reduced model is the full field to the
tolerance of the latter, with or without viscosity, along a load-unload path. A stiff
sphere (fraction 0.11) in an elasto-plastic matrix (yield 100 MPa, linear and Voce
hardening), 20³ voxels, six modes trained on uniaxial tension and shear: `L` equal to
the apparent stiffness of the FFT solver (1e-9); largest errors on the stress of 2.5 %
(tension), 4.3 % (shear) and 7.7 % just after the reversal of a load-unload cycle (2.7 %
at its end), the lateral stresses free. The errors fall with the resolution of the
image (tension: 14 % at 8³, 6.4 % at 16³, 1.9 % at 24³, 2.3 % at 32³): the full field
yields at the eight Gauss points of each voxel, the modes are voxel means. A loading
direction absent from the training (shear after tension alone) is not represented by
the modes: the paths of training must span those of use. An evaluation of the exact
local laws on the voxels with the plastic increments projected on the modes was tried
and dropped: no more accurate at these resolutions (3.2 % at 32³), slower and fragile
at the elastic-plastic switches.
