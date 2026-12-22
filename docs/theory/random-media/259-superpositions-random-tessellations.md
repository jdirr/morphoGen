# 259. Superpositions of random tessellations (`models.superposition`)

The classes of independent tessellations superposed are the intersections of their cells
(Jeulin 2021, Exercise 7.10.1, p. 255–256). The components can be Voronoi, Laguerre, Poisson
planes, STIT, Cauwe or geodesic tessellations. A set lies in one class when it lies in one cell
of each component:

$$P(K) = \prod_k P_k(K).$$

The mosaic built on the classes has the covariance `p² + pq Q(h)` ((8.40), p. 271), with
`Q(h) = Π_k Q_k(h)`:
- **Poisson planes and STITs:** `Q_k = exp(−λ_k(h)|h|)`. Superposed, they are, class by
  class, the Poisson polyhedra of `Σ_k γ_k`, the union of Poisson planes being Poisson. Their
  classes have the intensity and means of Poisson planes of the summed densities (Remark 7.1:
  the intersection of STITs is no STIT, the hierarchy of its nesting lost). Their mosaic has
  the second- and third-order functions of the Poisson mosaic (§8.6, p. 267).
- **Cauwe tessellations:** Theorem 7.5. They are not stable under superposition.
- **Voronoi cells of Poisson germs:** Theorem 7.1 for two points (Gilbert 1962), the flower
  the union of two balls, `θ∫exp(−θ|B(x₁, r₁) ∪ B(x₂, r₂)|)dy`, integrated by quadrature.

**Realizations.** Each component is a realization of its own model, with seeds derived from
that of the superposition. A point's class is a 64-bit key mixing the keys of its cells, which
also draws its phase, so the same class has the same phase at any point and on any grid. The
labels come from the keys, so sections and slices agree. The implicit functions come from the
voxels (signed distances).

**Checked:**
- two STITs (1.0 and 0.6): 0.794, 0.536, 0.309 against `exp(−0.8h)` = 0.787, 0.527, 0.301 at
  `h` = 0.3, 0.8, 1.5;
- a STIT on Voronoi cells (0.5): 0.580, 0.183, 0.013 against 0.586, 0.188, 0.014;
- Theorem 7.1 against Poisson–Voronoi cells: 0.6065, 0.2349, 0.0282 against 0.6069, 0.2331,
  0.0289 at `h` = 0.3, 0.7, 1.2.
