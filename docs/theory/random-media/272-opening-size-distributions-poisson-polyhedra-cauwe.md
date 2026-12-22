# 272. The opening size distributions of Poisson polyhedra and of Cauwe cells (`models.poisson_mosaic`, `models.cauwe`)

Opening each cell of a tessellation by the balls of radius `r` keeps the union of the balls
inside it. The share of the volume removed is the size distribution `G(r)` (Jeulin 2021,
§7.6.5). For Poisson polyhedra, the typical cell eroded by a ball has, when not empty, the
law of the typical cell (§7.6.4), so that (Eqs 7.33–7.34)

    1 − G(r) = Q(B_r) E V(Π ⊕ B_r) / E V(Π),

`Q(B_r) = exp(−4λr)` the probability that the ball lies in one cell and Steiner's formula
`V(Π ⊕ B_r) = V + S r + M r² + 4πr³/3` with Eq. 7.31 (`λ` the planes met per unit length,
`S_V = 2λ`):

    3D:            1 − G(r) = (1 + 4λr + (π²/2) λ²r² + (2π²/9) λ³r³) e^(−4λr);
    plane section: 1 − G(r) = (1 + L_A r)² e^(−2 L_A r),  L_A = π S_V / 4;
    line:          1 − G(l) = (1 + λl) e^(−λl).

The book prints `π⁴/6` for `π⁴/2` in the coefficient of `λ_3² r²` (its `λ_3 = λ/π`: the
binomial of `W_2 = M/3` dropped) and `λ_1 l e^(−λ_1 l)` on the line, zero at `l = 0`. The
STIT has the typical cell of Poisson planes and the same distribution; started from Poisson
planes or a STIT of density `γ_0` (§271), that of the summed density.

For the plane sections of a Cauwe tessellation, Matheron (Jeulin 2021, p. 252) gives `1 −
G(r) = [1 + L r (2 − F_2(2r))]² exp(−L ∫_0^2r (2 − F_2(x)) dx)` (printed as `G(r)`): `L =
π γ_e / 4` the lines of the doublets per unit area of the section and `F_2` the law of the
distance between the two lines of a doublet in the section, from that in space by Eq. 7.36
(`k = 1`), a single plane a doublet of zero distance. Without doublets it is the formula of
Poisson polygons. Its analogue on a line is exact; on sections of realizations it lies 0.03
to 0.06 above the openings measured at `r ≥ 0.4` (its squared factor is no Steiner polynomial).

**Checked:** exact typical Poisson polyhedra (the volume of each kept by the opening, by
Steiner's formula on its inner parallel body), 0.71 to 0.73 at `λr = 0.4` against 0.713
(the book: 0.606); the openings of the cells of plane sections of Poisson and Cauwe
realizations by discs (slow).
