# 295. Boolean aggregates of boxes (`models.box_aggregates`)

In the Boolean model of aggregates of §14.2.5, let the grains `A'` be boxes of edges `a_i` and
the germs of an aggregate fall in a box `B'` of edges `b_i` at the intensity `θ`, the edges
parallel (Jeulin 2021, exercise 14.3.1, p. 529–530, in the plane; in space "with additional
terms"). An aggregate `A` dilated by a box `K` of edges `c_i` has, by (14.33), the measure
`E μ(A ⊕ Ǩ) = ∫ (1 − exp(−θ μ(B' ∩ (A' ⊕ Ǩ)ˇ_x))) dx`, and the overlap is the product along
the axes of trapezoidal profiles (14.72): with `A_i = a_i + c_i` and `m_i = min(A_i, b_i)`, a
plateau `m_i` over `|A_i − b_i|` and two ramps of length `m_i`. Splitting the integral on the
plateaus and the ramps, with `λ = θ Π m_i`,

    E μ(A ⊕ Ǩ) = Π (A_i + b_i) − Σ_S Π_{i ∈ S} 2 m_i Π_{i ∉ S} |A_i − b_i| S_|S|(λ),

over the sets `S` of the axes on a ramp, `S_k(λ) = ∫_[0,1]^k exp(−λ u_1 … u_k) du =
Σ_n (−λ)^n / (n! (n + 1)^k)`: `S_0 = e^−λ`, `S_1 = (1 − e^−λ) / λ`, `S_2 = Ein(λ) / λ`, `S_3`
by quadrature. In the plane, with `b_i < a_i`, this is (14.73),

    E μ2(A ⊕ Ǩ) = (a_x + b_x + c_x)(a_y + b_y + c_y) − (a_x + c_x − b_x)(a_y + c_y − b_y) e^−θ b_x b_y
                  − (2/θ)(1 − e^−θ b_x b_y)((a_x + c_x)/b_x + (a_y + c_y)/b_y − 2)
                  + (4/θ) Σ_n≥1 (−θ b_x b_y)^n / (n n!),

and (14.74) for `A' = B'`. The capacity of a box is `T(K) = 1 − exp(−θ_a E μ(A ⊕ Ǩ))`,
segments included; the covariance is `C(h) = 1 − 2q + q² exp(θ_a E μ(A ∩ A_h))`, the
covariogram of an aggregate the integral of `P(x ∈ A, x + h ∈ A)`, itself made of the
profiles of the two grains and of their intersection along each axis. `box_aggregates`
extrudes the planar model through the thickness (`dimension: 2`, the exercise) or lays boxes
in space (`dimension: 3`).

*Checks.* The closed form against the quadrature of (14.33) to 2e-4, (14.74) to 1e-9; on
realizations the fraction, the capacities of segments and rectangles within 0.0035 and the
covariances within 0.003, in the plane and in space.
