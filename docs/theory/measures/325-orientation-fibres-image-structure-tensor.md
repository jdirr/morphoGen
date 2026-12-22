# 325. The orientation of fibres in an image by the structure tensor (`analysis.fibre_orientation`)

A scan of a composite shows how its fibres are misaligned; the models of §2, §95 and §241
need that misalignment as a law. The structure tensor measures it voxel by voxel (Bigün &
Granlund 1987), as Krause et al. (2010) do for short-fibre and woven composites and
Jeppesen et al. (2021) for unidirectional ones.

**The tensor.** The grey levels `I` vary across the fibres and little along them. Their
gradient, by derivatives of a Gaussian of standard deviation `σ` (`noise_scale`), and its
outer product averaged by a Gaussian window of `ρ` (`integration_scale`),
$$S = G_\rho * \big(\nabla (G_\sigma * I)\,\nabla (G_\sigma * I)^T\big),$$
have the fibre direction as the eigenvector of the smallest eigenvalue: the direction along
which the grey levels vary least (Krause et al. 2010, eqs. 6–10; Jeppesen et al. 2021, eq.
4, who call `σ` and `ρ` the noise and the integration scales). The scales are lengths of the image, `σ/h_a` and `ρ/h_a`
voxels along each axis `a` (the spacing may differ along the axes), and the gradient is
that of space (each derivative divided by `h_a`), so that the directions are too. The
derivative of a Gaussian sampled at the voxels underestimates slopes when the Gaussian is
narrow: its response to a unit ramp is 0.086 at 0.3 voxel, 0.86 at half a voxel, 0.99993 at
one. Each derivative is divided by that response, so that the gradient of a linear field is
exact at any scale; without it, a tube on voxels twice as long along `z` came out turned by
1.8°. The filters are truncated at four standard deviations. The volume is processed by
slabs of the first axis, each padded by the reach of the two filters plus a voxel, so that
the result does not depend on the slabs; a periodic image wraps around its faces, another
repeats its edge voxels, which stands for what lies beyond only where the fibres run on
straight: `trim` drops the voxels within that reach of the faces. The eigenvectors are
those of the voxels of a mask (the fibres of a segmentation, a phase, or all), signed
towards their mean direction.

**What the directions give.** The orientation tensors of the voxels' directions (Advani &
Tucker 1987), `a2 = <u u>` and `a4 = <u u u u>` (`orientations.orientation_tensors`), even
in `u`; the mean direction, the eigenvector of `a2` of its largest eigenvalue; the angle of
each voxel to it (the misalignment, its RMS and its law in bins of 0.1°); and the signed
angles of the projections of `u` on two planes through the mean direction `d`,
`atan2(u·e_1, u·d)` and `atan2(u·e_2, u·d)`, `e_1` the projection of a reference (in a ply,
its normal: the misalignment through the thickness, then in its plane) and `e_2 = d × e_1`.

**The laws fitted.** Von Mises–Fisher, beta and girdle laws (§2, `orientations`) are fitted
by maximum likelihood (`orientations.fit_orientation`). The axes have no sign, so that each
law is folded on the half sphere: with `c = |cos t|`, `t` the angle to the law's axis, its
azimuth uniform,
$$f_{\mathrm{vMF}}(c) = \frac{\kappa\cosh\kappa c}{\sinh\kappa}, \qquad
f_\beta(c) = \frac{\beta}{(1 + (\beta^2 - 1)c^2)^{3/2}}, \qquad
f_\sigma(c) = \frac{2}{Z}\,e^{-(\arccos c - \pi/2)^2/2\sigma^2},$$
`Z = 2∫_0^{π/2} cos s e^{−s²/2σ²} ds` (128 Gauss–Legendre nodes over `[0, min(π/2, 10σ)]`;
the logarithm of the first written `log κ + κ(c − 1) + log(1 + e^{−2κc}) − log(1 − e^{−2κ})`,
which holds for any `κ`). The axis is the principal axis of `a2` of the largest eigenvalue
for the von Mises–Fisher law, of the smallest for the girdle, the likelier of the two for
the beta law (`β < 1` gathers the axes about it, `β > 1` about the plane normal to it); the
logarithm of the parameter is found by Brent's method in bounds that hold every law short of
a single direction. The density of each law on the sphere is `f(c)/2π`: the mean
log-likelihoods of the three laws compare them. The Kolmogorov–Smirnov distance of `c`
measures the fit of the marginal only, which a girdle and a direction in its plane can
share. The voxels of an image are not independent draws: these numbers measure the fit,
they test nothing. At most 200 000 voxels drawn without replacement are fitted.

**The bounds of a ply.** A transversely isotropic tensor of axis `p`,
$$C_{ijkl} = B_1 p_ip_jp_kp_l + B_2(p_ip_j\delta_{kl} + \delta_{ij}p_kp_l) +
B_3(p_ip_k\delta_{jl} + p_ip_l\delta_{jk} + p_jp_k\delta_{il} + p_jp_l\delta_{ik}) +
B_4\delta_{ij}\delta_{kl} + B_5(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk}),$$
has, with `p` along `x`, `B_4 = C_2233`, `B_5 = C_2323`, `B_2 = C_1122 − C_2233`, `B_3 =
C_1212 − C_2323` and `B_1 = C_1111 − 2B_2 − 4B_3 − B_4 − 2B_5`: Advani & Tucker's eq. 28
and their A11–A15 in the contracted constants, the same since `C_2323 = (C_2222 −
C_2233)/2` (a stiffness given as a 6 × 6 matrix must be so, or is refused). Linear in `pp`
and `pppp`, its mean over the directions replaces them by `a2` and `a4`, exactly (their eq.
29):
Voigt's bound of a ply whose fibres follow the directions is that mean of its stiffness,
Reuss's the inverse of that mean of its compliance tensor (converted through Mandel's
notation, where the tensors are matrices), Voigt's the stiffer (Hill 1952; Advani & Tucker average the stiffness only, and note that the
compliance has the same symmetries). The ply is a
6 × 6 stiffness, its fibres along `x`, or its constants `E1`, `E2`, `G12`, `ν12`, `G23`. Both
bounds ignore where the voxels lie: they take the whole law of the directions, and only it.

**The measure.** `fibre_orientation` of the registry measures phase 1 of a phase image: the
structure tensor of its indicator at one voxel for the noise and two for the window, the
mean direction, the RMS, median and 95th percentile of the misalignment, the standard
deviations of its two tilts (Jeppesen et al. 2021 report the median angle and these), the
eigenvalues of `a2`.

**Checked** (`tests/test_fibre_orientation.py`): the tensor of a linear ramp `g · x`, `g gᵀ`
within 10⁻⁵ at the noise scales of one and half a voxel, the same by slabs of 5 planes as
whole; tubes of partial volumes along `z`, tilted by 10° and along the diagonal of the cube,
their directions within 0.05° inside the box and the same by slabs; a tube on voxels twice as
long along `z`, within 0.1°; a tube across the faces of a periodic image, within 0.001°,
and the faces trimmed by the reach of the filters; wavy long fibres (§95, RMS 4°, radius 2,
`waviness_length` 16) against the direction of the segment nearest each voxel, the mean
error below 0.8° and their RMS angles within 6 %; Poisson fibres of a beta law (`β = 0.3`)
against the orientation tensor of their own segments (each weighted by its length in the
box), `a2` within 0.01 and `β` within 8 %; `a2` of unit trace, `a4` contracting to it,
fully symmetric and even in `u`; von Mises–Fisher (`κ = 30` and 2), beta (0.2 and 4) and
girdle (0.3) laws fitted to 20 000 of their own draws, their parameters within 4 %, their
axes within 2.6°, the law drawn the likeliest of the three, the Kolmogorov–Smirnov distance
below 0.015; the tilts of a tube tilted 5° in the `xz` plane, 5° and 0 within 0.1°; Voigt's
mean against 400 rotations of the stiffness of AS4/3501-6 summed one by one (10⁻¹⁰), the
invariants rebuilding the tensor, Voigt above Reuss, both the ply when the fibres are
aligned; the measure of the registry; a virtual scan (§301, 2000 photons, a blur of half a
pixel) of wavy fibres, their RMS angle to the axis within 10 % (where TomoJAX is installed).

**Measured** (long fibres of radius 2.5 at 0.55, RMS 3°, voxels of 0.5, a box of 45 × 45 ×
80, the 38 × 38 × 108 voxels inside at least 26 from the faces; the truth the segment nearest
each voxel; the angles to the axis of the box, since a region a few correlation lengths wide
tilts as a whole; parallel-beam scans of 180 views about `x`, the attenuations 0.02 and 0.06,
reconstructed by filtered back projection). The voxels of partial volumes and the noiseless
scan agree to 0.05°: the reconstruction adds nothing. What decides is how fast the fibres
wave against the window, and the noise against it:

| `waviness_length` | scan | RMS true | `ρ` = 0.4 r | 0.6 r | 1.0 r | mean error at 0.6 r |
|---|---|---|---|---|---|---|
| 4 r | none | 3.54° | 2.90° | 2.52° | 2.06° | 1.5° |
| 8 r | none | 2.92° | 2.86° | 2.80° | 2.72° | 0.47° |
| 8 r | 2000 photons, blur 0.5 | 2.91° | 3.26° | 2.86° | 2.70° | 0.84° |
| 8 r | 500 photons, blur 1 | 2.91° | 5.21° | 3.48° | 2.84° | 2.3° |
| 16 r | none | 3.22° | 3.17° | 3.15° | 3.10° | 0.27° |
| 16 r | 2000 photons, blur 0.5 | 3.22° | 3.44° | 3.09° | 2.99° | 0.81° |
| 16 r | 500 photons, blur 1 | 3.22° | 5.20° | 3.47° | 2.86° | 2.3° |

The window averages the waviness away (a fifth of it when the fibres wave over 4 radii, 7 %
over 8 at a window of a radius), and the noise adds a spread of its own that a narrow window
keeps: noise inflates the misalignment, the window deflates it. A clean scan wants a window
of 0.4 to 0.6 radius (within 2 % of the truth); a scan of 500 photons a window of a radius
(within 2 to 11 %). These are fibres of 5 voxels of radius and a noise scale of one voxel.
Jeppesen et al. (2021, Table 1) took `σ` = 1.275 and `ρ` = 2.55 voxels for carbon fibres of
about 1.25 voxels of radius (7.0 and 7.4 µm at 2.87 µm), about a radius and a diameter, at a
resolution where the window cannot be narrower than the fibre: they report that a larger `ρ`
smooths the law of the angles (p. 11). About 0.6 s per 90 000 voxels of a mask (`ρ` of 1 to 2.5 voxels) on 4
vCPUs, the eigenvectors included.

*Limits.* The fibre direction of a voxel is that of the grey levels about it within the
window: misalignment that varies over less than the window is lost, and a fibre crossing
another (Poisson fibres) gives the voxels of the crossing an average of the two; the window
carries the orientation of the fibres into the matrix about them and between bundles
(Krause et al. 2010, p. 894; Jeppesen et al. 2021, p. 9). The bounds
of the ply are those of its orientations alone. The fitted laws are those of the voxels,
weighted by volume: for fibres of one radius, by length.
