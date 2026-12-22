# 242. Synthetic images of structures: optics, partial volumes, the deformed geometry and beads (`imaging.optics`, `imaging.render`, `imaging.deformations`)

Digital volume correlation (DVC) measures displacements inside a solid by matching two
volumes of it. Its codes are tested on volumes of known displacement; Tong et al. (2026)
gather such volumes in the DVC Challenge 2.0, a few of them synthetic: beads moved
rigidly, stretched or waved, wood models without deformation, a fibre network sheared by
finite elements, each from a code of its own. `morphogen.imaging` makes them from any
structure of morphoGen, rendered from its exact geometry.

**Intensity.** Each phase `k` has a grey level `g_k`, a fraction of the full scale. The
object is `o(x) = g_{k(x)}`; the image of a voxel `V` is the mean `(1/|V|) ∫_V (G * o)`,
`G` the point spread function. The mean of `o` over each voxel is that of `s³` points at
the centres of its sub-voxels (`supersampling`); a voxel whose centre lies deeper in a
phase than `1.5 L h_d / σ_min(I + ∇u)` is in it whole and takes `g_k` at once, `h_d` the
half diagonal of the voxel, `L` the Lipschitz constant of the implicit functions (§104: 1
for distances) and `1/σ_min` a bound of how much the inverse map lengthens a segment (the
factor 1.5 for its curvature over the voxel). These means are then convolved with the
Gaussian on the voxels of a grid extended by `⌈4σ⌉` voxels beyond the image, cut back
afterwards: the faces of the image see the structure beyond them. Convolving the means
stands for the mean of the convolution: they commute for the continuous fields, and the
voxels discretize the convolution with the error of a sum of the means (small for blurs
wider than a voxel). The rendering of the reference is morphoGen's own partial volume
(`voxelize` with the same `supersampling`), checked equal to `1e-6`; a translation by whole
voxels shifts the image exactly (`1e-12`).

**Point spread.** A Gaussian of standard deviations `(σ_x, σ_y, σ_z)`. Matched at half
maximum to the patterns of diffraction: across the optical axis the Airy pattern `[2 J₁(v)
/ v]²`, `v = 2π NA r / λ`, is at half maximum at `v = 1.61634`, so `FWHM = 0.51450 λ / NA`;
along it the paraxial intensity of a widefield microscope `[sin(u/4) / (u/4)]²`, `u = 2π
NA² z / (n λ)`, at `u/4 = 1.39156`, so `FWHM = 1.77179 n λ / NA²` (both roots computed
again in the tests); `σ = FWHM / (2 √(2 ln 2))`. A confocal microscope of ideal pinhole
multiplies the patterns of excitation and emission: the Gaussians multiply, `σ⁻² = σ_ex⁻² +
σ_em⁻²` per axis.

**The deformed geometry.** A deformation maps `X` to `x = X + u(X)` (Lagrangian, as DVC
measures). A point `x` of the deformed image takes the phase of the structure at `X =
φ⁻¹(x)`: exactly for affine maps (`X = c + F⁻¹(x − c − t)`), otherwise by Newton's
iterations `X ← X − (I + ∇u(X))⁻¹(X + u(X) − x)` from `X = x − u(x)`, which converge while
`|∇u| < 1` (to `10⁻¹⁰` of the box). The deformed geometry is that of the structure, not of
the reference image resampled: neither image inherits an interpolation error. The fields:

* affine, `x = c + F(X − c) + t`: translations, rotations by Rodrigues' formula `R = I + sin
  θ K + (1 − cos θ) K²`, and stretches `F = diag(λ₁, λ₂, λ₃)` (Tong et al. 2026, Eq. 13);
* sinusoidal (Eq. 12): `u_i = A(s) sin(2π s / λ(s))`, `s` the coordinate along an axis from
  the edge, `A` and `λ` linear in `s` over a length and held beyond it, so that `∂u_i/∂s =
  A' sin θ + A cos θ · 2π(λ − s λ')/λ²`;
* nodal: values at the nodes of a grid, trilinear between them, plus a uniform gradient
  `H`, `u(X) = H(X − X₀) + w(X)`; its gradient is the derivative of the trilinear form,
  checked against finite differences (`10⁻⁷`), and its evaluation and inverse are compiled.

**The elastic field of a microstructure** (`elastic_field`). The FFT solver of §10 solves
the periodic elasticity of a voxel image under a macroscopic strain `E` for the fluctuation
`w` of `u = E x + w` at the corners of the voxels (`FFTElasticProblem.fluctuation`): the
nodal field `H = E`, `w`. Checked on a laminate of layers normal to z, of moduli 1 and 3
(Poisson's ratio zero), under `E_zz = 0.01`: the stress is uniform, `σ = 0.01 / (½ + ⅙)`,
and the displacement piecewise linear of slopes `σ` and `σ/3`, found to `10⁻¹⁶`.

**Beads.** Fluorescent particles smaller than the resolution are point sources: each adds
`b Π_i [Φ((β_i − c_i)/σ_i) − Φ((α_i − c_i)/σ_i)] / Π_i erf(h_i / (2√2 σ_i))` to the voxel
`[α, β]`, `c` its centre, cut five deviations away; the denominator makes a bead at the
centre of a voxel give it its brightness `b`. The image of one bead has the moments of a
Gaussian integrated over the voxels: its centroid at `c` and its variances `σ_i² + h_i²/12`
(checked to `10⁻⁵` and `10⁻⁴`, the cut). Deformed, the beads move with the medium, `c = X +
u(X)`, and keep their image; in a periodic box the beads near its faces are copied across
them, as far as the displacements and the blur reach, so that a rotation leaves no empty
corner. Their centres come from random sequential addition at a minimum distance, the
Poisson-disc sampling of the paper's beads, up to a quarter of the box filled by the
excluded spheres (it jams near 0.38).

**Recording.** The intensity `I ∈ [0, 1]` becomes `round(clip(I (2^b − 1) + n, 0, 2^b −
1))`, `n` a white Gaussian noise of standard deviation `k (2^b − 1)` (Eq. 3; `k = 5 %` in
the paper), after an optional shot noise `Poisson(I N) / N` of `N` counts per full scale
(variance = mean, checked). `add_noise` adds the noise of Eq. 3 to an image already
recorded, as the paper makes the second image of a static pair from a single reference.
