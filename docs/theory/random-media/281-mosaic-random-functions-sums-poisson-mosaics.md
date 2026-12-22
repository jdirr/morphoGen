# 281. Mosaic random functions and sums of Poisson mosaics (Jeulin 2021, ch. 8)

A mosaic random function gives each cell of a random tessellation an independent value of
law `G` (Definition 8.1). With `r(h)` the probability that `x` and `x + h` lie in one cell
and `s(h_1, h_2)` the probability that `x`, `x + h_1` and `x + h_2` do:

* `P(Z(x) < z) = G(z)`;
* `P(Z(x) ≥ z_1, Z(x + h) ≥ z_2) = r(h) T(z_1 ∨ z_2) + (1 − r(h)) T(z_1) T(z_2)`, with
  `T = 1 − G` (8.11); `P(Z(x) < z_1, Z(x + h) < z_2) = r(h) G(z_1 ∧ z_2) + (1 − r(h)) G(z_1)
  G(z_2)` (8.12);
* the central covariance `W_2(h) = D²[Z] r(h)` (8.14) and the third-order central
  correlation `W_3(h_1, h_2) = s(h_1, h_2) E[(Z − E Z)³]` (8.19): only points of one cell
  contribute.

For the cells of Poisson planes of surface density `γ` (`poisson_mosaic`), a segment of
direction `v` meets `λ(v) = γ E|u·v|` planes per unit length: `γ/2` for isotropic planes,
`γ w_a` along the axis `a` for planes normal to the axes with the shares `w_a`. Two points
share a cell when no plane separates them, three when no plane cuts their triangle, and a
plane that cuts a triangle cuts two of its sides: `r(h) = exp(−λ|h|)` and `s(h_1, h_2) =
exp(−λ (|h_1| + |h_2| + |h_2 − h_1|) / 2)` for isotropic planes ((8.22); the book's `πλ_3`
is our `λ`); for planes normal to the axes, `s = exp(−γ Σ_a w_a e_a)`, `e_a` the extent of
the three points along the axis `a`. Along a segment of length `l` the planes are a
Poisson process of intensity `λ`, the segment meets `1 + N` cells of independent values,
and `E[u^{1+N}] = u exp(−λ l (1 − u))` gives the laws of the supremum and of the infimum
over it: `P(Z^∨(l) < z) = G(z) exp(−λ l (1 − G(z)))` (8.28) and `P(Z^∧(l) ≥ z) = T(z)
exp(−λ l G(z))` (8.29).

A sum of independent Poisson mosaics, `Z = Σ_i Z_i` of densities `γ_i` and laws `G_i`, is
not a mosaic, but its central moments of orders two and three add over the terms:
`W_2(h) = Σ_i D²[Z_i] r_i(h)` (8.26) and `W_3(h_1, h_2) = Σ_i E[(Z_i − E Z_i)³] s_i(h_1,
h_2)` (8.27). Its law at a point is the convolution of the `G_i`, taken from 10⁶ draws
to set the thresholds of the phases. The integral range of the isotropic covariance is
`Σ_i D²[Z_i] 8π/λ_i³ / D²[Z]`.

Simulation: the planes of each term are those of `poisson_mosaic` (keys of 64 bits per
plane, a cell's key the exclusive or of those of the planes on its positive side); the
value of a cell is the quantile, in a table of 2¹⁶ sorted draws of `G_i`, of the uniform
given by its key mixed with a salt of the realization. A cell keeps its value on any grid
and at any point without listing the cells, and the geometry stores the planes, keys,
laws and salts only. Planes normal to the axes wrap around a periodic box; isotropic
planes need a non-periodic one.
