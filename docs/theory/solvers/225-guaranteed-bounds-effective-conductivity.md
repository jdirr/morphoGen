# 225. Guaranteed bounds of the effective conductivity: primal and dual fields on voxels, inner and outer media (`homogenization.guaranteed`)

The apparent conductivity of a voxel image (§12) is the energy of a trilinear temperature:
an upper bound of the effective conductivity of the voxel medium once the solver has
converged, which says nothing of its distance to it, nor of the finer medium the voxels
stand for. The bounds of Wiener, and of Hashin & Shtrikman (1962) for an isotropic medium,
know only the fractions of the phases. `homogenization.guaranteed` brackets the effective
tensor of the given geometry from both sides, by two variational principles each evaluated
exactly on a conforming discretization of the voxels, so that the bounds hold on any grid
and after any number of iterations; the inner and outer media carry them over to a finer
image, or to the geometry of a model.

**The two principles.** In a periodic cell `Y` of conductivity `K(x)`, symmetric positive
definite, of resistivity `R = K⁻¹` (Hill 1963),

$$G\cdot K^*G = \min_{\varphi\ \text{periodic}} \big\langle (G + \nabla\varphi)\cdot
K\,(G + \nabla\varphi)\big\rangle,\qquad Q\cdot K^{*-1}Q = \min_{q\ \text{periodic},\
\operatorname{div} q = 0,\ \langle q\rangle = Q} \langle q\cdot R\,q\rangle.$$

Fields `φ_i` computed for the gradients `G = e_i` give the matrix `U_ij = ⟨(e_i + ∇φ_i) ·
K (e_j + ∇φ_j)⟩`; as `Σ G_i φ_i` is admissible for any `G`, `G · K* G ≤ G · U G`: `K* ≤ U`
in the order of Loewner (`U − K*` positive semidefinite). Fluxes `q_i` of means `e_i`, free
of divergence, give `V_ij = ⟨q_i · R q_j⟩` and `K*⁻¹ ≤ V` the same way, so that `V⁻¹ ≤ K*`.
The bounds are guaranteed when the fields are exactly admissible and their energies exactly
integrated: neither a residual of divergence nor an error of quadrature may remain, and
the distance of the fields to the minima only loosens them.

**The primal field** is trilinear (Q1) on the voxels, one value per node of the periodic
grid: the discretization of the FFT solver of §12 (Schneider, Merkert & Kabel 2017). With a
conductivity constant in each voxel, the energy density is at most quadratic along each
axis, and the 2 × 2 × 2 Gauss points integrate it exactly; converged, `U` is the apparent
conductivity of that solver.

**The dual field** is `q = Q + curl_h A`, `A` in the lowest-order edge space of Nédélec
(1980): one value along each edge of the voxels, the staggered grid of Yee. Its curl has one
value on each face, the circulation of `A` around the face over its area,

$$(\operatorname{curl}_h A)_x\big(i, j + \tfrac12, k + \tfrac12\big) = \frac{A_z(i, j + 1,
k + \tfrac12) - A_z(i, j, k + \tfrac12)}{h_y} - \frac{A_y(i, j + \tfrac12, k + 1) - A_y(i, j
+ \tfrac12, k)}{h_z},$$

and cyclically. In each voxel the flux is the field of Raviart & Thomas (1977) of lowest
order, on hexahedra that of Nédélec (1980): `q_x` linear in `x` between its values `m_x`
and `p_x` on the two faces normal to `x`, constant in `y` and `z`, and cyclically. Its
divergence in a voxel, `Σ_a (p_a − m_a)/h_a`, is the discrete divergence of a discrete
curl, zero identically (each edge of a voxel enters two of its faces, with opposite
signs); its normal component is the one value of each face, continuous across it. The flux
is thus free of divergence in the whole periodic cell, in the sense of distributions, and
its mean is `Q` (the face values of the curl of a periodic edge field add up to zero along
each line of the grid), whatever `A`. Its complementary energy in a voxel of resistivity
`R` is exact, as `q_a` depends on `x_a` alone:

$$\int_\text{voxel} q\cdot R\,q = h_xh_yh_z\Big[\sum_a R_{aa}\,\frac{m_a^2 + m_a p_a +
p_a^2}{3} + \sum_{a \ne b} R_{ab}\,\bar q_a\,\bar q_b\Big],\qquad \bar q_a = \frac{m_a +
p_a}{2}.$$

Guaranteed bounds of both kinds were computed with Fourier–Galerkin discretizations by
Vondřejc, Zeman & Marek (2015), and with exact integration by Vondřejc (2016); here both
fields are the conforming finite elements of the voxels themselves, the primal one that of
the solver of §12.

**Solution.** Each principle is a quadratic minimization over the fluctuations, solved by
conjugate gradients from zero for the three unit loads side by side (one product by the
operator per iteration serves the three), without a matrix: compiled kernels of the
periodic operators, each node or face gathering from its voxels (no atomic operations),
the voxels grouped by their conductivity (one 3 × 3 tensor per group). The preconditioner
is the inverse of the operator of a homogeneous medium, diagonal in Fourier space: of the
mean conductivity `⟨K⟩` for the primal field (the periodic Q1 Laplacian, as in §12), of the
mean resistivity `⟨R⟩` for the dual one, `curl_hᵀ M_0 curl_h` with `M_0` the mass of the
fluxes, a Hermitian 3 × 3 block per frequency. That operator vanishes on the kernel of the
curl, the discrete gradients and the three uniform edge fields (`N + 2` dimensions for `N`
nodes: the discrete de Rham complex of the torus), which the term `γ d dᴴ` fills (`d` the
symbol of the forward differences, `γ = h_xh_yh_z tr⟨R⟩/3`) without changing the action of
its inverse on the residuals, all orthogonal to that kernel; the zero frequency is left
out. A load stops when an iteration lowers its energy by less than `tol` times it (`10⁻⁸`
by default), or after `maxiter` iterations (`20 max(n) + 1000`). The iterations follow the
contrast of the phases, not the number of voxels. The kernels run on threads, or on the
calling thread alone while other processes keep the cores busy (`amg.Pace` for the
products of the iterations, `amg.crowded` for the others, as in §11), with the same result
to the bit; they hold no array expression, which in a kernel with parallel loops would be
a parallel region of its own.

**The best combination, integrated exactly.** The three computed fluctuations and the
three unit fields have a 6 × 6 Gram matrix of energies, integrated exactly; the combination
of the fluctuations of least energy for the load `e_i` has the coefficients of the column
`i` of `C = −W_ff⁺ W_fe`, linear in the load, so that the combined fields are the best of
the span for every `G` (or `Q`) at once. Their energies, integrated exactly again, are `U`
and `V`. As the zero fluctuation lies in the span, `⟨R⟩⁻¹ ≤ V⁻¹` and `U ≤ ⟨K⟩`: after zero
iterations the bounds are those of Wiener, after a few they are looser than at
convergence, never wrong, up to the round-off of the sums.

**Exact cases, and refinement.** A homogeneous medium needs no iteration, and both bounds
are its tensor. In a laminate whose layers are voxels, the exact temperature is linear in
each layer and continuous (trilinear on the voxels), the exact flux constant in each layer
with a continuous normal component (a field of Raviart and Thomas): both bounds are the
exact tensor, the harmonic mean across the layers and the arithmetic one along them, or the
closed form of anisotropic layers. Splitting each voxel into `r³` voxels of the same
conductivity (`refine=r`) leaves the medium unchanged and nests the spaces (a trilinear
field of the coarse voxels is trilinear on the fine ones, a flux of Raviart and Thomas
likewise): the upper bound decreases, the lower one increases.

**Inner and outer media.** When the true medium is finer than the voxels, a phase image
coarsened `s` times or a model, each voxel takes the smallest (the inner medium) and the
largest (the outer medium) conductivity of the phases present in it (`inner_outer`); with
anisotropic phases, a voxel of one phase and orientation keeps its tensor, and a voxel of
several takes `λ_min I` and `λ_max I`, the extreme principal values over them. Pointwise
`K_in ≤ K ≤ K_out`, and the energies are monotone in the conductivity, so that

$$V^{-1}(K_\text{in}) \le K^*_\text{in} \le K^* \le K^*_\text{out} \le U(K_\text{out}).$$

The spaces of the coarse voxels nest in those of the fine ones: the bounds of the inner and
outer media on the coarse grid bracket those of the fine voxels themselves, and every
coarsening loosens them without crossing. A model is sampled at `s³` points per voxel, the
centres of the voxels of a grid `s` times finer (`guaranteed_conductivity(micro, materials,
shape=n, factor=s)`): the bounds are guaranteed for that fine image, and for the continuous
geometry when every phase that meets a voxel is seen by at least one of its sub-samples. A
feature that slips between them (a layer thinner than their spacing, a particle smaller,
the tip of an inclusion within a voxel) is not counted, and can then break them. When the
voxels can be classified exactly (inside a phase, outside, or cut: for a sphere, by the
nearest and farthest points of each voxel from its centre), the two media given to
`conductivity_bounds` bound the continuous geometry itself.

**Voids.** A voxel that does not conduct admits no flux, its resistivity infinite. The dual
field is not constrained to vanish in it: the lower bound is then zero, `V` infinite. The
upper bound holds, zero when the voids cut the cell.

**Observed** (4 vCPUs shared with other work, a load average of 13 to 14; `tol` `10⁻⁸`; the
best of three runs; the apparent conductivity of the FFT solver of §12 on the same image for
comparison). Two phases of conductivities 1 and `c`, 40 % of the voxels drawn independently
(white noise, the hardest case for voxel bounds: each voxel a feature):

| voxels | `c` | iterations primal / dual | lower (tr/3) | upper (tr/3) | gap | bounds | FFT solver |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32³ | 10 | 12 / 15 | 2.5089 | 3.7520 | 0.3315 | 0.50 s | 3.1 s |
| 32³ | 100 | 20–22 / 44 | 7.7246 | 27.544 | 0.7155 | 1.0 s | 4.8 s |
| 64³ | 10 | 12 / 15 | 2.5057 | 3.7472 | 0.3316 | 3.8 s | 7.6 s |
| 64³ | 100 | 22–23 / 44 | 7.7377 | 27.479 | 0.7173 | 10.1 s | 15.6 s |

(gap: the largest eigenvalue of `upper − lower` over that of `upper`; Wiener: 1.56 to 4.60
and 1.65 to 40.6). The upper bound is the tensor of the FFT solver within `5·10⁻⁹` (`c` =
10) and `4·10⁻⁷` (100), and the iterations do not grow with the grid. On these crowded cores
the kernels of the bounds ran on the calling thread (`amg.crowded`), those of the FFT solver
on threads, as it always does: the times compare the two in these conditions only. The
fields of the lower bound take about 850 bytes per voxel, those of the upper one 250 (212
and 62 MB on 64³ voxels). On such a medium one voxel per feature is coarse: refining its
voxels (8³, `c` = 10) closes the gap from 0.355 to 0.192, 0.107 and 0.060 at `refine` 2, 4
and 8, about as `h^0.86`. Unconverged (32³, `c` = 100), the bounds (tr/3) after 0, 1, 2, 5,
10 and 20 iterations are [1.65, 40.56] (those of Wiener), [2.65, 30.86], [3.91, 28.67],
[6.23, 27.59], [7.52, 27.54] and [7.72, 27.54], as at convergence. Against references:

| medium | voxels | lower | upper | reference |
|---|---|---:|---:|---:|
| checkerboard, `c` = 10 | 2 × 2 | 1.818 | 5.500 | √10 = 3.1623 |
| | 8 × 8 | 2.728 | 3.666 | |
| | 32 × 32 | 3.009 | 3.323 | |
| | 128 × 128 | 3.110 | 3.216 | |
| | 256 × 256 | 3.131 | 3.193 | |
| cubic array of spheres, 27 %, `c` = 10, exact media | 16³ | 1.448 | 2.272 | 1.7645 |
| | 32³ | 1.612 | 1.990 | |
| | 64³ | 1.687 | 1.877 | |
| the same, `c` = 0.1 | 16³ | 0.582 | 0.795 | 0.6896 |
| | 32³ | 0.635 | 0.738 | |
| | 64³ | 0.661 | 0.713 | |

(the checkerboard of Keller 1964 and Dykhne 1971, its columns along `z`, one layer of
voxels: the bounds of Wiener on 2 × 2 voxels, then a gap closing as `h^0.78`. The
temperature is singular at the corners of the squares, as `r^α` with
`cos(απ/2) = (c − 1)/(c + 1)`, `α = 0.39` (the angular modes of the four quadrants), and the
energies converge as `h^{2α}`. The series of Sangani & Acrivos 1983 for the spheres.) The
sample of the guide to the physics (Boolean spheres of radius 1 in a cube of 6, 20 %,
conductivities 0.2 and 30): its 16³ voxels are bounded by [0.328, 0.422] along `x` (gap
0.28; 0.13 on 32³ voxels, 0.06 on 48³ and 0.08 on 64³, each grid voxelizing the spheres
anew, its own medium); its spheres, sampled at 64³ points and bounded on 32³ voxels, by
[0.291, 0.456], and at 128³ points on 64³ voxels by [0.301, 0.352]: the voxels the
interfaces cut, conductive in the outer medium, join the spheres at a contrast of 150.

**Checked** (`tests/test_guaranteed.py`): the discrete curl and its transpose are adjoint
(10⁻¹²), the curls free of divergence and of zero mean (10⁻¹³); the complementary energy of
a flux of Raviart and Thomas in a voxel is that of the 2 × 2 × 2 Gauss points (10⁻¹²); on
threads and on the calling thread alone, the kernels and the bounds are the same to the bit;
the operator of the dual field has a kernel of dimension `N + 2`, and its minimum by
conjugate gradients is that of a direct least-squares solution (10⁻⁹); homogeneous media,
scalar and tensor, are exact to 10⁻¹⁰ without iterations; laminates of voxels normal to each
axis are exact, of isotropic layers (the harmonic and arithmetic means, 10⁻⁹) and of
anisotropic layers off the axes of the voxels (the closed form, 10⁻⁸); random media of
contrast 10 and 100 lie between the bounds of Wiener, `lower ≤ upper`, with the tensor of
the FFT solver between them and equal to the upper bound (10⁻⁶), also with an anisotropic
crystal; refining the voxels by 2 lowers the upper bound, raises the lower one and shrinks
the gap by a quarter at least, as the medium of repeated voxels does; the checkerboard of
Keller and Dykhne at 2, 4 and 8 voxels per square: `√(k1 k2)` between the bounds in the
plane, the gap shrinking, the arithmetic mean along the columns exact (10⁻¹²); bounds after
1 and 3 iterations bracket the converged ones and those of Wiener bracket them, after zero
they are those of Wiener, and a side computed alone is the same (10⁻⁶); the inner and outer
media of a sphere and of a random image coarsened by 2 and 4 are the minima and maxima of
the blocks, and their bounds bracket those of the fine image; with anisotropic phases a
voxel of one phase keeps its tensor and a voxel of two the extreme principal value; a cubic
array of spheres classified exactly on the voxels: the series of Sangani & Acrivos between
the bounds for spheres 10 and 0.1 times as conducting as the matrix, on 8³ and 16³ voxels,
the bounds of 16³ within those of 8³ and more than twice as close; a model sampled at 2³
points per voxel gives the bounds of its fine image, electrical conduction its own Wiener
bounds, and a layer of void an upper bound of zero across, a lower bound of zero and a gap
of 1, its energies written as JSON; wrong inputs are refused (an image of phases, negative
or non-symmetric conductivities, a side, a refinement, a factor that does not divide the
image, a phase without conductivity). The snippet of the guide
(`tests/test_physics_guide.py`): the apparent conductivity of its voxels is their upper
bound (10⁻⁴), above the lower one, and the bounds of its spheres lie within those of Wiener.
