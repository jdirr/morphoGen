# 233. Panels whose stiffness varies over them: the state before buckling, buckling and vibrations (`shells.fields`, `shells.panel`)

The panels of §132 carry the homogenized plate of one cell everywhere and a uniform
prestress. A graded architecture (its cell changing from point to point, periodic around
each: the separation of scales) or a laminate of steered plies (its fibres along curved
paths, its tows thickened where they are sheared) has a stiffness that varies over the
panel, and so do the forces it carries under a uniform load: the stiffer regions take
more of it. Its buckling depends on that distribution, which a static analysis gives
first (Gürdal & Olmedo 1993; Groh & Weaver 2014).

**The field of the plate.** At the points `(x, y)` of the panel `[0, a] × [0, b]`, the
stiffness `C(x, y) = [[A, B], [Bᵀ, D]]`, the transverse shear `F(x, y)`, the moments of the
mass and the resultants of the plate held flat under a unit change of temperature or of
content (§122). A graded architecture interpolates the plates `C(p_k)` of its cell
computed at a few values `p_k` of one of its parameters (a density, a thickness of struts
or of a sheet) where its field `p(x, y)` takes its value, each entry by the monotone cubic
of Fritsch and Carlson (PCHIP) or linearly, within the range of the `p_k`. A laminate sums
its plies at each point, from the bottom up, `z_k` the heights of their interfaces about
the reference plane (the middle, the bottom or the top of the stack):

$$A = \sum_k \bar Q_k\,(z_{k+1} - z_k), \quad B = \sum_k \bar Q_k\,\frac{z_{k+1}^2 - z_k^2}{2},
\quad D = \sum_k \bar Q_k\,\frac{z_{k+1}^3 - z_k^3}{3}, \quad F = \kappa \sum_k \bar G_k\,(z_{k+1} - z_k),$$

`Q̄ = T Q Tᵀ` the reduced stiffness of plane stress of a ply (its 6 x 6 stiffness with
`σ₃₃ = σ₂₃ = σ₃₁ = 0` condensed out) turned by its angle `θ(x, y)` (`T` the rotation of the
stresses `11, 22, 12`), `Ḡ = R G Rᵀ` its transverse shear turned as a vector, `κ = 5/6`;
the resultants held flat `N^T = −Σ Q̄ α t`, `M^T = −Σ Q̄ α (z²)/2` of its expansions turned
as strains. The path of Gürdal and Olmedo steers a ply along a line, `θ = φ + T₀ + (T₁ −
T₀)|d|/(L/2)`, `d` the distance from the line, `T₀` on it and `T₁` at `L/2`: the plies `φ ±
⟨T₀|T₁⟩` are a pair of them. A tow sheared by continuous tow shearing keeps its volume of
fibres, its width falling as `cos θ` and its thickness rising, `t = t₀ / cos(θ − φ)` (Kim,
Potter & Weaver 2012); cured on a flat tool the laminate is flat on one face, and about
that face `B ≠ 0` wherever it thickens: the membrane and the bending couple. The slope of
the path and of the thickness jumps on the line: the quadratures split their intervals
there.

**The space of Ritz.** As in §132, each field — `u₁`, `u₂`, `w`, and with the transverse
shear `θ₁`, `θ₂` — is a sum of `P_i(2x/a − 1) P_j(2y/b − 1)` times the powers of `x`, `a −
x`, `y`, `b − y` that hold its essential conditions; the conditions out of the plane are
those of §132 (`S`, `C`, `F`). In the plane each edge has its own: free (`F`), its normal
displacement held (`N`), its tangential one (`T`), both (`H`), kept straight (`S`: the
normal displacement uniform along the edge, free to move as a whole: the shape `1 − ξ` or
`ξ` of the normal coordinate, uniform along the edge, an unknown more, the force on the
edge zero on average), displaced (`D`: the normal displacement prescribed, a *lift*
`u₁ = λ Δ (½ − x/a)` added to the space when both edges are displaced, `λ Δ` at the one
displaced), or displaced and held along (`L`). An edge kept straight or displaced needs the
edges across it free to slide along it; the rigid motions in the plane that the edges
allow (found as the motions the space represents exactly) are left out of the unknowns,
orthogonally, so that the loads in the plane must balance.

**The state before buckling.** The energy of the generalized strains `E = (e, κ, γ)`,
`e = (u₁,₁, u₂,₂, u₁,₂ + u₂,₁)`, `κ = (θ₁,₁, θ₂,₂, θ₁,₂ + θ₂,₁)` (Kirchhoff and Love: `θ =
−∇w`), `γ = ∇w + θ`, with the resultants `N = C E + λ N₀`,

$$\Pi = \int_\Omega \left(\tfrac12 E\cdot C E + E\cdot\lambda N_0\right) \mathrm d\Omega -
\lambda\,f\cdot c,$$

integrated by Gauss and Legendre (`n + 6` points per interval, the intervals split at the
breaks of the field), gives `K c = λ (f − g)`: `N₀` the resultants held flat of the
changes of temperature and content, `g` the forces of the lifts, `f` those of the
resultants applied along the edges where the plate moves freely, of a pressure (a number
or a function of the points) and of point forces. The state at `λ = 1` has its resultants
`N(x, y)` at every point, not uniform when the stiffness varies across the load, nor when
the edges hold the plate (the transverse compression `N₂₂ = ν N₁₁` of a plate that cannot
widen).

**Buckling and vibrations.** The geometric stiffness of those resultants,

$$K_G = \int_\Omega \nabla w\cdot N(x, y)\,\nabla w\;\mathrm d\Omega,$$

and the factors of `(K + λ K_G) φ = 0` (`−K_G φ = μ K φ`, `λ = 1/μ` of the positive `μ`) are
the buckling loads of the panel, the loads times them; its natural frequencies solve
`(K + K_G) φ = ω² M φ`, loaded or not, `M` that of the moments of the mass (§132).

**Checked** (`tests/test_shells_panel.py`). The plate of one cell everywhere gives the
panels of §132 to round-off (the buckling of a plate of Kirchhoff and Love and of
Reissner and Mindlin under uniform resultants on its free edges, simply supported,
clamped, mixed; the deflection under pressure, 0.00406235 and 0.00126532 `q a⁴/D`;
the frequencies; the critical heating of a panel held, `π²h²/(6(1 + ν) α a²)`). Shortened
between its displaced edges, the plate carries the uniform `N₁₁ = −E h Δ/a` (its other
edges free or kept straight) or, held across, the biaxial `N₂₂ = ν N₁₁` with `N₁₁ = −E h
Δ/(a(1 − ν²))`, and buckles at the closed forms of the uniaxial and biaxial compression,
`min (m b/a + a/(m b))²` and `min π²D(m²/a² + n²/b²)²(1 − ν²)/(E h (m²/a² + ν n²/b²))`,
within `10⁻⁸`; under half its critical shortening the square of its first frequency is
halved. A plate whose modulus varies across the load, `E(y) = 1 + 0.6 sin(πy/b)` (`ν = 0`),
carries `N₁₁ = −E(y) h Δ/a` at every point within `10⁻⁸`, and buckles at the shortening of
the separated problem `w = sin(mπx/a) f(y)` solved by a sine series of 40 terms (an
independent solution) within `10⁻⁶`. A cross-ply `[0/90]s` has the `A` and `D` of its plies
(`10⁻¹²`), no coupling; about its bottom face `B = A h/2`; an isotropic layer heated and
held, `N = −E α h/(1 − ν)`. The panels A and B of tow-sheared plies of Oliveri and Weaver
(§236) buckle where the differential quadrature of Groh and Weaver does.
