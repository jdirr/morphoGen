# 253. Boolean models of polyhedra: the Poisson Boolean model and random parallelepipeds (`models.polyhedra`)

**Poisson polyhedra.** The cells of isotropic Poisson planes are the Poisson polyhedra
(Jeulin 2021, §7.6, pp. 245–247; §14.2.3, pp. 515–516). Let `λ` be their chord intensity,
the number of planes met per unit length of a line. In the book's notation, `λ = π λ₃`.

For the typical cell `Π` (each cell weighted by one) and any compact `K` (14.21, p. 516):

$$\frac{E\,\mu(\Pi\ominus\check K)}{E\,\mu(\Pi)} = \exp\big(-\lambda_3 A(C(K))\big),$$

where `A` is the norm of the convex hull, `4πr` for a ball and `πl` for a segment. It
follows that (7.29–7.31, p. 247; 14.22–14.24, p. 516):

$$E V = \frac{6}{\pi\lambda^3},\quad E S = \frac{24}{\pi\lambda^2},\quad E M = \frac{3\pi}{\lambda},\qquad
K(h) = E V\,e^{-\lambda|h|},\qquad s(h_1,h_2) = e^{-\lambda(|h_1|+|h_2|+|h_1-h_2|)/2}.$$

In the book's `λ₃`, these are `6/(π⁴λ₃³)`, `24/(π³λ₃²)` and `3/λ₃`. On average, the typical
cell has 6 faces, 12 edges and 8 vertices (Miles 1972; Schneider & Weil 2008, Thm 10.3.1).

**Exact sampling of the typical cell.** Every cell has exactly one lowest vertex, so the
typical cell is the cell above the typical vertex. At a typical vertex:
- the planes not through it are those of the process (Slivnyak's theorem);
- three planes pass through it, with normals of joint density `∝ |det(u₁, u₂, u₃)|` (the
  Palm law of the vertices), drawn by rejection.

The three planes make eight cones. The cell lies in the one above the vertex, whose edges
`sign(·)·u_j × u_k` point upward, intersected with the half-spaces of the other planes on
the side of the vertex. The planes are drawn in shells about the vertex, with the radius
doubled until a box of that half-side holds the cell. The cell is then the intersection of
half-spaces, from a Chebyshev interior point (a linear programme).

**The Poisson Boolean model.** Germs of intensity `θ` carry independent Poisson polyhedra
(§6.10.2, p. 183: the WC grains of WC–Co cermets). Then:
- `q = exp(−θ E V)`;
- `Q(h) = q^{2 − e^{−λ|h|}}` (6.48 with `r(h) = e^{−λ|h|}`);
- a segment of length `l` misses the union with probability `P(l) = q^{1 + λl}`;
- `S_V = θ q E S`;
- the Euler density follows Miles's formula for isotropic convex grains.

**Random parallelepipeds** (§14.2.2, p. 514). The edges `L₁, L₂, L₃` have independent
laws, and the boxes lie along the axes (`aligned`) or turn isotropically (`isotropic`):

$$E V = \prod_i E L_i,\quad E S = 2\sum_{i<j}E L_i\,E L_j,\quad E M = \pi\sum_i E L_i.$$

Aligned boxes have the covariogram `K(h) = Π_i E(L_i − |h_i|)⁺`. For exponential edges of
rates `λ_i`, this is `Π_i λ_i⁻¹ e^{−λ_i|h_i|}`: the Poisson parallelepipeds, cells of Poisson
planes normal to the axes. For turned boxes, the covariogram is the mean of the aligned one
over the directions of `h` in the frame of the box (the double integral of §14.2.2). It is
computed by a quantile rule over the laws of the edges.

**Realizations.**
- `PolyhedronUnion` stores each grain by its faces `n·x ≤ d`. Its level set is
  `min_g max_f (n_f·x − d_f)`.
- In a periodic box, grains are stored once and their images return through the faces. A
  grain must be smaller than the box.
- Non-periodic windows are dilated by `8/λ`. The probability that a cell reaches farther
  than that from its vertex is 1.25·10⁻⁴.
- Boxes are vectorized; Poisson cells are drawn one by one.

**Checked.**
- The typical Poisson polyhedron, 3000 cells at `λ = 2`:

  | | theory | sampled |
  |---|---|---|
  | `E V` | 0.2387 | 0.2310 ± 0.0132 |
  | `E S` | 1.9099 | 1.8772 ± 0.0584 |
  | `E M` | 4.7124 | 4.6875 ± 0.0678 |
  | faces | 6 | 5.988 ± 0.030 |
  | vertices | 8 | 7.975 ± 0.060 |

  The test uses 1500 cells at `λ = 2`, within 4 standard errors.
- For aligned exponential edges, `K(h)` matches its closed form. For turned boxes,
  `K(0) = E V` and `K'(0) = −E S/4`.
- For Poisson polyhedra, `Q(h)` and `P(l)` match their closed forms.
- For turned and aligned boxes, the volume fraction and the covariance along x of
  realizations match the theory. The faces of the realizations agree with their points.
- The Poisson Boolean model at a fraction of 0.3, from 16 periodic boxes of 10, lies within
  4 standard errors + 0.005 (slow test). The polyhedra are sometimes large: their
  volume-weighted mean volume is `8π/λ³`.
