# 69. Electromagnetic Bloch waves of three-dimensional crystals (`homogenization.photonic`)

In a periodic medium of permittivity `ε(x)` and permeability `μ(x)` without sources, a
harmonic field obeys `curl(ε⁻¹ curl H) = ω² B` with `B = μ H` and `div B = 0`. At the
wave vector `k` the induction of a Bloch wave is a sum of plane waves over the reciprocal
vectors `G` of the cell,

    B(x) = Σ_G (b¹_G e¹_G + b²_G e²_G) exp(i (k + G)·x),

with two amplitudes per plane wave on unit vectors `e¹, e²` normal to `q = k + G` (Ho,
Chan & Soukoulis 1990): the fields are divergence-free by construction, and the gradients,
which the curl ignores and which fill the spectrum of nodal discretizations with zero
frequencies, are left out. With `P` the map of the amplitudes to the plane waves and `C =
i q ×` the curl, the frequencies are those of the Hermitian pencil

    Pᴴ μ⁻¹ C ε⁻¹ C μ⁻¹ P b = ω² Pᴴ μ⁻¹ P b,

which a uniform permeability reduces to `Pᴴ C ε⁻¹ C P h = ω² μ h`, the problem of the
dielectric crystals (for the transverse wave `c¹ e¹ + c² e²`, `C` gives `i |q| (c¹ e² − c²
e¹)`). The Galerkin projection on the transverse waves is exact: the residual `R = curl
ε⁻¹ curl μ⁻¹ B − ω² B` of an eigenvector is transverse, and orthogonal to the transverse
waves in the product of `μ⁻¹`, hence zero.

*Solution.* The curls are taken on the plane waves and the products by `ε⁻¹` and `μ⁻¹` on
the grid of the cell, a pair of fast Fourier transforms apart (Johnson & Joannopoulos
2001); the matrices are never formed. The lowest frequencies are found by a block
Davidson method: the Rayleigh–Ritz values of a subspace extended at each step by the
preconditioned residuals of the waves not yet converged, restarted from the current waves
and those of the step before, started from the waves of the previous wave vector (with a
part of random long waves: a block that misses one of the lowest waves altogether would
never find it). The preconditioner is the operator of the inverse medium, `Pᴴ μ C⁻¹ ε C⁻¹ μ
P` with `C⁻¹ = i q × / |q|²`: the inverse of the operator but for the projections,
whatever the contrast of the phases (28 steps against 69 with the inverse of `|q|²` for
the first ten bands of the diamond lattice below). Cells of up to 900 plane waves are
diagonalized. At the centre of the zone the two uniform fields have a zero frequency.

*Interfaces.* The grid of the plane waves is that of the voxels, or one `coarsen` times
coarser whose cells hold several voxels. A cell that an interface cuts then takes the
tensor of Meade et al. (1993), as averaged by Johnson & Joannopoulos (2001),

    ε̃⁻¹ = <ε⁻¹> n ⊗ n + <ε>⁻¹ (1 − n ⊗ n),

the effective tensor of the layers that the interface draws in the cell: the harmonic
mean for the field normal to it, the arithmetic mean along it. The normal `n` is the sum
of the gradients of the permittivity over the voxels of the cell (central differences:
the normal of a plane that cuts the cell, whatever its stairs; the principal direction of
their products, which does not see their signs, is biased towards the axes by 5° on a
plane of slope 1/2 and left 1 % of error at any resolution) or, where they cancel (a
layer thinner than the cell), that principal direction. The stairs of the voxels cost
the frequencies an error of first order in the size of the cells; the average brings it
back to the second order, with three or four voxels per cell along each axis.

*Units.* With relative permittivities and permeabilities the frequencies are in units of
the speed of light over the unit of length (`ω a / 2π c`). The tolerance `tol` bounds
the residuals of the bands in units of the square of the first reciprocal vector: the
squares of the frequencies are within about its square.

Checked (`tests/test_photonic.py`): the light cones `ω = |k + G| / √(εμ)` of a
homogeneous medium and the ordinary and extraordinary waves of a uniaxial crystal (`ω² =
q_z² / ε_o + (q_x² + q_y²) / ε_e`) to round-off; the Bragg mirror of permittivities 1 and
12 against the exact dispersion of both polarizations, at normal and oblique incidence
(Yeh, Yariv & Hong 1977: `cos(KΛ) = cos(k₁d₁) cos(k₂d₂) − ½ (p + 1/p) sin(k₁d₁) sin(k₂d₂)`,
`p` the ratio of `k_i / μ_i` or of `k_i / ε_i`): 6e-4 on 40 plane waves and 1.5e-4 on 80,
the second order; magnetic layers (the pencil) to 5e-4, as the stack of permittivities
and permeabilities exchanged (the duality of the two fields); an interface in the middle
of a cell: 8e-5 with the averaged tensor, 1.1 % when it is moved to a face of the cell;
layers oblique to the grid (slopes 1, 1/2 and 1/3): 0.2 to 0.4 % on 32 plane waves with
four voxels per cell; alumina rods on a square lattice: the waves in the plane are the
two scalar polarizations of §66 together, within 1 % of the finite elements of the same
voxels, and those out of the plane lie above the light line of the alumina; long waves:
the arithmetic and harmonic means of layers (1e-8) and the homogenized permittivity of a
cubic lattice of spheres (0.5 %); the complete band gap of the diamond lattice of
spheres (`ε = 11.56`, radius `a/4`; Ho, Chan & Soukoulis 1990), between the bands 8 and 9
of its cubic cell: from 0.3973 to 0.4424 `c/a` on 16³ plane waves of a 64³ image (8 s
for nine wave vectors), for 0.3963 to 0.4408 in the tutorial of MPB, and within 1 % of
them from 12³ to 32³; the iterative solver against the diagonalized matrices (1e-6),
whose operators are Hermitian and positive.
