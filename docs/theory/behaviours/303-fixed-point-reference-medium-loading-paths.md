# 303. The fixed point of a reference medium along loading paths, and the work of a path (`homogenization.nonlinear`, `scheme="fixed_point"`)

Newton's method solves each step of a path (§31) with the consistent
tangent: a linearization per iteration, assembled or applied, and solved by LU,
multigrid-preconditioned conjugate gradients, or FFT-preconditioned conjugate gradients on
voxels. The fixed point of a homogeneous reference medium of stiffness `C_0` keeps one
operator for the whole path:

    K_0 Δx = −R(x_k),     x_{k+1} = x_k + Δx,     K_0 = ∫ Bᵀ C_0 B dV,

the macroscopic components prescribed as stresses condensed with the reference too
(`K_0 Y = K_wE⁰`, the Schur complement `K_EE⁰ − K_Ew⁰ Y`, both once for the path). On
voxels `K_0⁻¹` is the Fourier inverse of the reference stiffness of the whole grid, one pair
of transforms a correction: the basic scheme of Moulinec & Suquet (1998) in the form of the
displacement (the gradient descent preconditioned by the reference, as Kabel, Böhlke &
Schneider 2014 write it). On meshes `K_0` is factorized once (LU), or its multigrid built
once, for the path. `C_0` is isotropic, the means of the extreme bulk and shear moduli of the
elastic matrices of the materials present (`fft.reference_moduli`, the reference of the FFT
solvers). With `C_0` above every tangent of the path and a symmetric tangent, the
eigenvalues of `K_0⁻¹ K_t` lie in `(0, 2)` and the iteration contracts, at a rate set by the
softest of them. Plastic flow makes that rate slow, and Anderson's acceleration (§302,
depth `acceleration`, 5 by default) corrects it. The convergence test, the scales of the
residuals, the division of the steps and the outputs are those of Newton's method. The
tangents of the points are computed but never used, so the scheme also serves laws whose
tangent is poor or missing. It does not serve the problems whose own state follows the
solution (the phase field, the microdamage of cleavage planes, contacts, interfaces), nor
the GPU.

**The work of a path.** The results of both schemes count their work: the integrations of
the points (`evaluations`, line searches and rejected candidates included) and their time
(`local_s`), the linearizations, the linear solves (`linear_solves`) and their time
(`linear_s`), after the accounting of the time of a path into its local integrations and its
linear algebra. The fixed point adds the extrapolations, rejections and resets of its
acceleration (`anderson_extrapolations`...).

**Checked.** The scheme follows the material point of a homogeneous element exactly along a
cyclic path that mixes strains, a shear stress and a change of temperature, under periodic
and kinematic conditions, and the exact response of a laminate of an elasto-viscoplastic and
an elastic layer (`tests/test_fixed_point.py`). On a random composite of 30 % elastic
inclusions in a plastic matrix (yield 100 MPa, hardening 2 GPa, the inclusions 5 times
stiffer), pulled to 1 % in 10 steps with free lateral stresses, it reaches the stresses of
Newton's method within 3 x 10⁻⁷, in small and in finite strains and with cubic crystals.
The times (alternated runs of a warm process, medians; the container was loaded):

| sample, linear solver | Newton | fixed point (depth) | ratio |
|---|---|---|---|
| 16³ voxels | 1.23 s, 26 iterations | 1.40 s, 210 (10) | 0.88 |
| 24³ voxels, contrast 20 | 16.5 s | 18.0 s (10) | 0.92 |
| 10-node mesh, 5,186 unknowns, LU | 9.18 s, 18 factorizations | 2.45 s, one (10) | 3.7 |
| the same, contrast 20 | 9.30 s | 3.91 s (10) | 2.4 |
| 10-node mesh, 12,290 unknowns, LU | 66.6 s | 10.7 s (10) | 6.2 |
| the same, multigrid | 3.39 s | 9.19 s (10) | 0.37 |

On voxels the plain fixed point takes 862 iterations of the 16³ cell, depth 5 256 and depth
10 210. The scheme wins where Newton factorizes at each iteration, as the meshes solved by LU
(by default those of up to 6,000 unknowns), and the more so as they grow; with multigrid or on
voxels, Newton's few linearizations cost less than the many corrections of the fixed point.
Newton's method stays the default.
