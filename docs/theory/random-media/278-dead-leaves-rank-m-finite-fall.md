# 278. Dead leaves of rank m in a finite fall, Cox dead leaves, and the components of the multi-component sequential Cox model (`models.deadleaves`, `models.sequential`)

**Rank m in a finite fall** (`dead_leaves`, `rank` with `coverage`; §11.7): a point short of
`m` leaves is background, with the probability `Σ_{k<m} e^{-c} c^k / k!` (the leaves over a
point are Poisson of mean `c`); the phases share the rest in the proportions of the marks.

**Cox dead leaves** (`dead_leaves`, `cox`, `cox_phase`, `contrast`; §11.2.10, (11.24),
p. 341–342): the leaves fall at the intensity `θ` in the phase of another model and
`contrast θ` out of it, a multiscale tessellation (the cells smaller where the fall is denser,
cut along the boundaries of the phase). The marks keep their fractions; for a given
intensity `θ(x)`, a compact set lies in one leaf with the probability `θ(A' ⊖ Ǩ) / θ(A' ⊕ Ǩ)`
(11.24), whose expectation over the random set has no closed form. With `contrast: 0` the
tessellation is incomplete, and needs a finite coverage.

**The components of the multi-component sequential Cox Boolean model**
(`conditional_dead_leaves`, `output: components`; §12.2.6, p. 436–437): the grains of the
colours are those of the conditional dead leaves, each germ kept by the colour (first or
last) over it, but the phases are the sets of the colours whose grains cover a point (bit
`i - 1` for the colour `i`, 2ⁿ phases): the overlapping components `A_i(t)` of Definition 12.4.
At the first order of Theorem 12.6, the grains of colour `i` over a point are Poisson of
mean `E_i = ∫_0^1 Σ_k c_ki P_k(u) du`, so that `A_i` covers `1 - exp(-E_i)` and the sets of
colours are those of independent components: exact without conditions, 0.01 to 0.06 off the
simulations with them.
