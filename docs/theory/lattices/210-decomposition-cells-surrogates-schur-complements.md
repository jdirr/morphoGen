# 210. The decomposition into cells and the surrogates of their Schur complements (`lattices.decomposition`, `lattices.reduced`)

**The decomposition.** A strut is *inner* to a cell when that cell alone holds it and its
middle lies strictly inside the box of the cell; the others are *interface struts*. A
node is on the interface when it lies on the box of a cell, belongs to struts of two cells
or to an interface strut, or carries a condition. The inner struts of a cell condense on
its interface nodes `b`, their interior nodes `i` eliminated:

$$S_c = K_{bb} - K_{bi}K_{ii}^{-1}K_{ib},\qquad g_c = f_b - K_{bi}K_{ii}^{-1}f_i,$$

and the interface problem `(Σ_c B_cᵀ S_c B_c + K_Γ) u_B = Σ_c B_cᵀ g_c + f_Γ` (`B_c` the
assembly of the interface of cell `c`, `K_Γ` the interface struts), its prescribed degrees
of freedom eliminated, is solved by conjugate gradients preconditioned by the inverses of
its 6 × 6 blocks of the nodes (or directly); then `u_i = K_ii⁻¹(f_i − K_ib u_b)` cell by
cell. It is the primal, BDD-like method of Cadart et al. (2026) (Mandel 1993; Gosselet &
Rey 2006), exact to the tolerance of the solver. Without interior loads, the derivative of
the compliance with respect to a parameter `μ` of cell `c` is `−u_bᵀ(∂S_c/∂μ)u_b` (Cadart
et al. 2026, eq. 5) plus that of the interface struts.

**Scaling.** The interface of a cubic cell holds the nodes of its box in the order of
their positions: the cells of the same families have the same interface, and the Schur
complement of a cell of edge `a`, Young's modulus `E` and radii `r` is

$$S(r) = E\,a\,D\,\tilde S(r/a)\,D,\qquad D = \operatorname{diag}(1, 1, 1, a, a, a)\ \text{on each node},$$

`S̃` that of the unit cell of unit modulus (forces scale as `E a²`, moments as `E a³`,
displacements as `a`, rotations as 1), the joints those of the cell in a periodic lattice
of its own radii.

**The reduced basis.** Snapshots `S̃(μ_j)` at training radii `μ_j` (a grid in `log μ`, or
Halton points) are written as vectors of their upper triangles, the terms off the diagonal
times `√2`, so that `‖vec S‖₂ = ‖S‖_F`, and normalized: `ŝ_j`. The greedy algorithm (Cadart
et al. 2026, eq. 4) adds to the orthonormal basis `Φ_N` the normalized residual
`r_j = ŝ_j − Φ_N Φ_Nᵀ ŝ_j` of the largest `‖r_j‖_∞`, until `max_j ‖r_j‖₁ ≤ ε max_j ‖ŝ_j‖₁`.

**The interpolation.** The Schur complements vary as powers of the radii, `r²` in tension
and `r⁴` in bending, over decades across the box; their coefficients on the basis are
therefore interpolated for the normalized snapshots, `c_j = Φᵀŝ_j`, with the logarithm of
their norms `ℓ_j = log‖vec S̃_j‖`, in the coordinates `x = (log μ − log μ_lo)/(log μ_hi −
log μ_lo)` of the unit cube:

$$\tilde S(\mu) = e^{\ell(x)}\sum_k c_k(x)\,\Phi_k,$$

by thin-plate splines `φ(ρ) = ρ² log ρ` with a linear tail (Duchon 1977; Wendland 2004),
piecewise linear functions (barycentric in the Delaunay simplices of the snapshots) or the
nearest snapshot. The derivatives follow, `∂S̃/∂μ = e^ℓ Σ_k (∂c_k/∂x + c_k ∂ℓ/∂x)Φ_k ·
dx/dμ`, `dx/dμ = 1/(μ(log μ_hi − log μ_lo))`. Every snapshot annihilates the rigid motions of
the cell, and so does any combination of them. Interpolating the normalized coefficients
and the logarithms, rather than the coefficients of the snapshots themselves, divides the
largest error by more than ten on a cell of BCC and cubic struts ([lattice
structures](../../lattices.md), §3, gives the errors).

**Checked** (`tests/test_lattice_decomposition.py`): the cell by cell solution of hybrid
cells of random radii is the whole frame's (displacements to 1e-9, compliance to 1e-9),
by conjugate gradients and directly, with conditions on interior nodes; its gradient
with respect to the radii of the cells is the frame's; the symmetric vectors keep the
Frobenius norm, the greedy basis of snapshots of a space of dimension 3 is orthonormal, of
three vectors, and represents them; the interpolations are exact at their snapshots and
their derivatives agree with central differences (1e-5); the surrogate of a cell of BCC
and cubic struts is exact at its snapshots (1e-9), within 5e-3 between them, annihilates
the six rigid motions (1e-12), its derivatives agree with central differences (1e-6), and
it is saved and read back the same; a structure solved with it is within 1e-2 of the
exact cells (the joints of a surrogate's cell are those of its own periodic lattice, not
those its neighbours set), and its gradient is that of its compliance (1e-5).
