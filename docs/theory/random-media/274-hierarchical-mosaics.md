# 274. Hierarchical mosaics (`models.hierarchical_mosaic`)

A hierarchical mosaic (Jeulin 2021, §8.9.3) fills each cell of a tessellation with an
independent realization of a model whose parameter is drawn for the cell (`parameter`, of
law `law`): two scales. With `r_1(h)` the probability that two points lie in one cell, the
fraction `p_θ` and covariance `C_θ(h)` of the model of parameter `θ`, and `p = E_θ p_θ`, the
covariance is (Eqs 8.44, 8.52)

    C(h) = p² + r_1(h) (E_θ C_θ(h) − p²):

within a cell the points share a realization, across cells they are independent. The
tessellation is a STIT (or Poisson planes, `initial: poisson`), whose `r_1(h) = exp(−λ(h)|h|)`;
`E_θ` is a quadrature over the law. Each realization is made in the box of its cell. Iterated
with mosaics of fixed parameters (Eqs 8.48–8.51), the second and third order correlations are
those of a Poisson mosaic of the summed intensities.

**Checked:** the fraction and the covariance of realizations (slow test).
