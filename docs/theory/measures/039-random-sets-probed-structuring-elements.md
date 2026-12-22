# 39. Random sets probed by structuring elements (`analysis.random_sets`, `analysis.topology`)

The measures of mathematical morphology of the appendix of a
thesis (Dirrenberger 2012, "Basics of mathematical morphology", after D. Jeulin's
courses at the École des Mines de Paris; Matheron 1975; Serra 1982).

**Structuring elements.** A compact set `K` placed at every point `x` probes a set `A`:
the dilation `A ⊕ Ǩ = {x : K_x ∩ A ≠ ∅}` ("does `K` hit `A`?") and the erosion
`A ⊖ Ǩ = {x : K_x ⊂ A} = (A^c ⊕ Ǩ)^c` ("is `K` inside `A`?"); the opening
`(A ⊖ Ǩ) ⊕ K` and the closing `(A ⊕ Ǩ) ⊖ K`. `dilation`, `erosion`, `opening` and
`closing` take balls (radius), segments and pairs of points along a direction of the
grid (`(1, 0, 0)`, `(1, 1, 0)`, `(1, 1, 1)`...), and cubes (edge).

**Choquet capacity.** A random closed set is characterized by `T(K) = P(K ∩ A ≠ ∅) =
1 − Q(K)`; for an ergodic set, `T(K)` is the volume fraction of `A ⊕ Ǩ` in one
realization (`choquet_capacity`). Periodic images are probed on the torus, others by
minus sampling (only the positions where `K` lies in the box). Particular elements:
`T({x}) = p`; pairs of points give the covariance, `T({0, h}) = 2p − C(h)`; segments
the lineal path of the complement, `Q(l) = L_{A^c}(l)`; balls the spherical contact
distribution `H_s(r) = 1 − Q(B_r)/q`, the distribution of the distance from a point of
`A^c` to `A` (`Capacity.contact_distribution`; segments give the linear one). Balls go
through the Euclidean distance map of the complement (all radii at once), segments and
pairs through products of shifted indicators, cubes through separable minimum filters.

Closed forms. The Boolean model of primary grain `A'` and intensity `θ` has
`T(K) = 1 − exp(−θ E|A' ⊕ Ǩ|)`: for spheres of radius `R`, balls of radius `r` give
`|A' ⊕ Ǩ| = (4/3) π (R + r)^3` and segments of length `l` the sphere swept along the
segment, `(4/3) π R^3 + π R^2 l` (`BooleanSpheres.choquet_capacity`). For Poisson fibres
of radius `R` on isotropic Poisson lines of length density `L_V`, the lines hitting a
convex body of surface `S` are Poisson of mean `L_V S/4` (Cauchy), and those hitting
the fibres hit `A' ⊕ Ǩ`: `T(B_r) = 1 − exp(−L_V π (R + r)^2)`, `T(l) = 1 − exp(−L_V
(π R^2 + π R l/2))` (`PoissonFibers.choquet_capacity`). Measured (96³ voxels, spheres
of 5.8 voxels): `−log Q(l)/−log q = 1 + 3l/4R` within 3 % along x and (1, 1, 1);
`−log Q(B_r)` follows `(R + r)^3` with an effective radius a third of a voxel smaller
than `R` (the digital dilation of the digitized set: the outer voxel centres lie inside
the spheres), 0.7 voxel at 8 voxels; Poisson fibres likewise, by minus sampling.

**Morphological covariance.** A grey-level image `Z` (a random function) is probed by
its erosion by pairs of points: `K(h) = E[min(Z(x), Z(x + h))]`
(`morphological_covariance`, the dilation `E[max]` too); for a binary image it is the
covariance. For a Gaussian field of mean `m`, standard deviation `s` and correlation
`ρ(h)`, `K(h) = m − s √((1 − ρ(h))/π)`: measured within 0.02 `s`.

**Minkowski functionals.** In `R^3`, `W_0 = V`, `3W_1 = S`, `3W_2 = M = (1/2) ∫ (1/R_1 +
1/R_2) dS` and `3W_3 = 4π χ` (`χ = N − G`, components minus genus). `minkowski` gives
their densities `V_V`, `S_V`, `M_V` and `χ_V`; `M_V = 2π χ_A` (Crofton), `χ_A` the Euler
characteristic per unit area of the plane sections normal to the three axes, counted
like `χ` in 3D (pixels − pairs of 4-neighbours + 2 × 2 blocks; exact on average for
isotropic structures, the mean of three planes otherwise). `minkowski_curves` gives the
four densities of the excursion sets `{Z > u}` of a grey-level image. Closed forms:
Miles' formulae for Boolean models of convex grains, `S_V = q θ S̄`, `M_V = q (θ M̄ −
(π^2/32) θ^2 S̄^2)`, `χ_V = q (θ − θ^2 M̄ S̄/4π + π θ^3 S̄^3/384)` (as in Chiu et al. 2013,
Eqs. 3.45–3.48, `M̄` the integral of the mean curvature `(1/R₁ + 1/R₂)/2`); Adler's Gaussian
kinematic formulae for the excursions of a Gaussian field of unit variance and second
spectral moment `λ = −ρ''(0)` (`1/l^2` for `exp(−h^2/2l^2)`): `S_V = (2/π) √λ e^{−u²/2}`,
`M_V = λ u e^{−u²/2}/√(2π)` and `χ_V = λ^{3/2} (u^2 − 1) e^{−u²/2}/4π^2`. Measured
(96³ voxels, `l` = 4 voxels, `u` = −1, 0, 1): `S_V` within 1 %, `M_V` and `χ_V` within
6 % of their scales; Arns et al. (2001, Fig. 10) measured these densities on the voxels of
excursions of a shell spectrum within 1 to 4 % of the formulae, the zeros of `χ_V` at the
fractions 0.159 and 0.841 (`u = ±1`). For Boolean spheres of 5 to 10 voxels, `S_V` within
4 % and `M_V` 5 to 10 % low: spheres closer than a voxel touch on the image; their `χ_V`
is biased at any resolution (§21: 16 to 28 % at a porosity of 0.5) and is not a check of
the estimator. One ball of 20 voxels: `M` within 1 % of `4πR`.

**Topology.** `betti_numbers` gives `b0` (6-connected components), `b2` (cavities: the
26-connected components of the complement that do not reach the faces) and, by
Euler–Poincaré, `b1 = b0 + b2 − χ` (independent tunnels, the "connectivity" of bone
morphometry; `connectivity_density` = `b1/V`), for the box seen as a part of space;
checked on a solid torus (1, 1, 0), a spherical shell (1, 0, 1), two balls (2, 0, 0)
and two joined tori (1, 2, 0). Configurations and the command line: the measures
`minkowski` (`V_V`, `S_V`, `M_V`, `chi_V`) and `betti`.

**Fabric.** Along a direction `d`, test lines cross the boundary of a phase `P_L(d)` times
per unit length, and its mean intercept length `MIL(d) = 2 V_V / P_L(d)` is the mean
length of its chords along `d` (`4 V_V / S_V` over isotropic lines, §21). The MIL of an
affine image `A X` of an isotropic structure follows an ellipsoid (`P_L(d)` is
proportional to `|A^{-1} d|`); `fabric_tensor` fits `1 / MIL(d)^2 = d · M · d`
(Whitehouse 1974; Harrigan & Mann 1984) by least squares over the 13 directions of the
grid (the axes, the face and the body diagonals, in physical units for anisotropic
voxels) and gives the principal MILs `1/√m_i` (decreasing), their axes, their ratios to
the smallest (`c/a`, the degree of anisotropy of Degdeg & Dirrenberger) and
`DA = 1 − MIL_min / MIL_max`. Harrigan and Mann's MIL, `1 / P_L`, differs by the factor
`2 V_V`: the ratios and the axes do not depend on it, and both phases share them.
Checked (96³ voxels): Boolean spheres, `DA` = 0.02, the MIL along the axes equal to the
mean chords; the same voxels with spacings 1, 1.5 and 2, an affine image, ratios 2.05
and 1.54 along z and y (2.4 % above the stretch: the anisotropy of the digital
estimator, as for the spheres). The copper foam of §42 (two realizations, 25 µm
voxels): with their covariance shape factors (1.22, 3.22) for the seeds, pore MIL
ratios 1.19 and 2.82, against 1.34 and 1.80 for the tomography (the MIL of Doube et al.
2010): the reference model is more elongated than the real foam, as they found; with
their MIL shape (1.34, 1.80), 1.29 and 1.69, within 4 and 7 % of the tomography, the
pores slightly rounder than their seeds. Configurations and the command line: the
measure `anisotropy` (`mil_1` to `mil_3`, decreasing, and `degree_of_anisotropy`).

**Hole effect.** The covariance of a cellular phase passes through a first minimum below
its plateau `p²` before reaching it, at a lag of the order of the cell radius along the
direction: Degdeg & Dirrenberger take the lags along the three axes as a second measure
of the aspect of the cells. `covariance_minima` gives, along each axis, the first local
minimum of the covariance after it falls below `p²` (the lag refined by the parabola
through three lags; NaN where there is none) and the ratios of the lags. Checked: the
egg crate `cos(2πx/16) cos(2πy/24) cos(2πz/32) > 0`, minima at half the periods (exact,
the covariance vanishing there); lamellae, a minimum across them, none along them. The
copper foam of §42 (solid, two realizations): with the covariance shape factors (1.22,
3.22) for the seeds, minima at 132–134, 161–162 and 415–434 µm, ratios 1.21–1.22 and
3.14–3.23, the shape factors of the seeds, which the covariance of the cells follows
while their MIL (1.19, 2.82) falls below them; the tomography gives 122, 150 and 394 µm
(a shallow minimum along x, near 350 µm in their model). With the MIL shape (1.34,
1.80): ratios 1.33 and 1.75–1.78. In small samples the lag of a shallow minimum is
noisy (`b/a` from 1.12 to 1.56 over realizations of a box of about ten cells), the MIL
much less (1.16 to 1.19). The measure `covariance_minima` (`covariance_minimum_x`, `_y`,
`_z`).

**Stereology.** `section_sizes` gives the sections of a phase by the planes of voxels
normal to an axis (8-connected pixels, equivalent radii `√(A/π)`): on periodic images
each section once, whole across the faces; on others the sections cut by the frame are
dropped and the others weighted by `n1 n2 / ((n1 − 1 − w1)(n2 − 1 − w2))`, `w` their
extents in pixels (Miles–Lantuéjoul), which leaves the counts unbiased. `separate`
splits touching sections by a watershed of their distance map (Meyer's flooding) from
its maxima of prominence at least half a pixel (a union-find over the pixels in
decreasing distance), in the manner of the binary watershed that Degdeg &
Dirrenberger used. A plane normal to `n` at the distance `d` from the centre of the
ellipsoid `x · M x = 1`, `M⁻¹ = R diag(a², b², c²) Rᵀ`, cuts it in an ellipse of area
`π abc (s − d²)/s^{3/2}`, `s = n · M⁻¹ n`: for uniformly placed particles the
equivalent radius `r = κ a √(1 − u²)`, `u` uniform over `[−1, 1]`, follows the law of a
sphere, `F(v) = 1 − √(1 − v²)` for `v = r / κa`, with `κ = √(λ1 λ2) / ŝ^{1/4}` and
`ŝ = n · R diag(1, λ1², λ2²) Rᵀ n` for the shape factors `λ1 = b/a`, `λ2 = c/a`
(`section_scales`), and the planes cut the particles in proportion to their height
`H = 2 a √ŝ`. On classes of width `δ`, the 3D class `I` (`κ a = I δ`) gives sections in
the 2D class `J ≤ I` with the probability `P_IJ = (√(I² − (J − 1)²) − √(I² − J²)) / I`
(the Scheil–Schwartz–Saltykov matrix, `saltykov_matrix`), and `unfold_sections` inverts
`N_A,J = Σ_I P_IJ H_I N_V,I` from the largest class (Saltykov 1967) as Degdeg &
Dirrenberger: in each direction the sections up to the 99th percentile `r_max` of their
radii fall in `bins` classes, the `classes` largest 3D classes have the short semi-axes
`(I / bins) r_max / κ`, their densities are averaged class by class over the
directions, and the number of classes minimizes the L1 error of refolding the mean
through each direction. The shape enters only through `κ` and `H`: the mean section
radius over `κ`, `(π/4) m2/m1` of the short semi-axes, is the same in every direction
for the right shape (`shape_consistency`), and the common value of `r_D⁴ ŝ_D` is a
linear system in the squared shape factors (`consistent_shape`; ill-conditioned for
axes far from those of the grid). Checked: exact sections of spheres of three sizes,
and of turned ellipsoids 1 : 1.3 : 2 in three directions, the densities within 3 % and
one scale; with their Table 1 and Eq. (4), the ratio varies by 6.9 % for the MIL shape
and 33.6 % for the covariance shape between the directions (7 and 34 % in the paper)
and is constant for 1 : 1.400 : 2.065 ("about 1.00 : 1.40 : 2.07"); hard spheres of
6, 8 and 10 voxels, at least 2 voxels apart lest their sections touch on the image:
sections within 1 % of `2 r̄ N_V` per unit area, `a_max` within 1 % of 10 voxels; the
frame weights exact on average over the offsets of a lattice of discs. On the copper
foam of §42 (pores, the watershed, sections above 54.3 µm as theirs, 25 µm voxels):
the shape consistent with the sections is 1 : 1.16 : 2.80 with the covariance seeds
and 1 : 1.27 : 1.70 with the MIL seeds, the MIL shape of the image (1.19, 2.82 and
1.29, 1.69) rather than that of the seeds; with nine classes the recovered short
semi-axes span 112–188 and 100–167 µm against 87–145 µm for the seeds, and the numbers
per unit volume are 35 and 13 % below those of the seeds (22.1 and 36.1 per mm³): the
chain measures the pores, larger than their seeds (the cells of a packing of fraction
0.6 are `(1/0.6)^{1/3}` = 1.19 times larger), not the seeds.
