# 110. Woven textiles: the variability of the tows, 3D architectures, the tows as unidirectional composites (`woven_textile`, `homogenization.unidirectional`)

**The variability of the tows.** The tomography of textile composites shows the tows
wandering about their nominal paths and their sections changing along them: the centroids
of the sections, their widths and thicknesses measured slice by slice along the tows of a
2/2 twill laminate (Vanaerschot, Cox, Lomov & Vandepitte 2013) deviate from the mean
path of the repeat by random fields correlated along the tows (the in-plane deviation the
largest), and those of neighbouring tows of a ply are correlated with one another
(Vanaerschot et al. 2014); Blacklock, Bale, Begley & Cox (2012) generated virtual specimens
of the same statistics by Markov chains. The model describes four quantities of each tow
as functions of the coordinate `s` along the direction of its family (the position of the
slices): the deviation of its centreline across the tow in the plane of the fabric,
`δ_n = s_n G_n(s)`, and through its thickness, `δ_z = s_z G_z(s)` (`deviation_in_plane`,
`deviation_through`), and the factors of its half width and half thickness, `f_w = exp(σ_w
G_w − σ_w²/2)` and `f_t = exp(σ_t G_t − σ_t²/2)`, lognormal of mean 1 and of the
coefficients of variation `cv` (`width_variation`, `thickness_variation`; `σ = √ln(1 +
cv²)`), the logarithms correlated by `ρ_s` at a point (`size_correlation`). Each `G` is a
stationary Gaussian process of unit variance, periodic of the period `P` of the box along
the direction of the tow, by its spectral representation

    G(s) = Σ_{k=0..K} √w_k (A_k cos ω_k s + B_k sin ω_k s),   ω_k = 2πk/P,

`A_k`, `B_k` independent standard normal variables, of covariance `Σ_k w_k cos ω_k d`. The
weights are those of the periodization of the covariance `C`: `w_0 = c_0`, `w_k = 2 c_k`,
`c_k = Ĉ(ω_k)/P`, `Ĉ` its Fourier transform — `ℓ√(2π) exp(−ω²ℓ²/2)` for the gaussian
covariance `exp(−d²/2ℓ²)`, smooth paths, and `2ℓ/(1 + ω²ℓ²)` for the exponential one
`exp(−|d|/ℓ)`, the Markov process (`variation_covariance`) —, truncated at `K` and
normalized to sum to 1, so that the standard deviations are those prescribed exactly
(`process_spectrum`). `K` reaches `ωℓ = 7.2` for the gaussian covariance (the weights left
out below 10⁻¹¹; the covariance exact to 10⁻⁹ on a circle ten correlation lengths long)
and three modes per correlation length for the exponential one, the Nyquist frequency of
the segments of the polylines, a sixth of `ℓ`: its cusp is smoothed (the covariance within
0.045 of `exp(−|d|/ℓ)`, the largest departure at an eighth of `ℓ`, and within 0.025 from
`ℓ/2` on) and the variance of the roughness that the segments cannot follow is given back
to the modes kept. The correlation length `ℓ` is one for the centrelines and one for the sections
(`correlation_length`, by default twice the warp spacing). The weight `w_0` of the mean
of a tow over the period (its whole offset, the mean of its sizes) is that of the
periodized covariance, `ℓ√(2π)/P`. A window of the infinite fabric takes processes of the
period of the window and six correlation lengths (ten for the exponential covariance),
that its ends do not correlate.

The tows of a ply (2D weaves) or of a layer (3D weaves; the binders of a column level of a
layer-to-layer weave), side by side in the order of their transverse coordinates, have the
coefficients `L W`, `W` independent between the tows and `L` the Cholesky factor of the
correlations `ρ^d` of tows `d` apart (`neighbour_correlation`), periodized on the ring of
the `n` tows of a periodic box, `(ρ^d + ρ^(n−d))/(1 + ρ^n)` (`neighbour_correlations`:
positive definite, the covariance of the periodization of a Markov sequence); the
thickness takes `ρ_s W_w + √(1 − ρ_s²) W_t`, so that the logarithms of the sizes correlate
by `ρ_s` at every point. The four sets of coefficients are drawn after those of the
nominal textile, all four whenever one quantity varies: the same seed gives the nominal
textile and its variations, and a quantity switched on does not change the others.

A tow that varies is sampled with segments of a sixth of the shorter correlation length at
most along `s` (the straight tows of 3D weaves with them; the vertical lines of orthogonal
binders, constant in `s`, move as a whole). Its nodes move by `δ_n n_0 + δ_z e_z` (`n_0`
the horizontal width axis of the nominal tow, `e_z` the stacking axis); its tangents turn
by the slopes of the deviations, `t ∝ t_0 + t_s (δ_n' n_0 + δ_z' e_z)` (`t_s = ds/dσ` the
component of the nominal tangent along `s`), its width axes stay normal to them, turned
from `n_0` by the slope of the deviation across the tow, `n = (n_0 − (n_0·t) t)/|n_0 −
(n_0·t) t|`, `b = t × n`; its half sizes at the nodes are
those of the tow times the factors (`Yarn.widths`, `thicknesses`), linear between the nodes
in the kernels (`a = a_0 + τ (a_1 − a_0)` at the parameter `τ` of the closest point of the
segment, exactly `a_0` for the constant sections), so that the point-wise functions of the
phases, the partition of the tows, their labels and orientations and the exact meshes
follow the varying tows. A segment of linearly varying sizes has the volume of its length
times the mean area of its section (Gauss–Legendre, four points: exact for the ellipse
and the power ellipse, whose areas are bilinear in `a` and `c`); the points of the
interpenetration are drawn in the segments by their volumes, along them by the area of
their sections (rejection) and in the sections there. With the variability at zero the
realizations are those of the nominal model, bit for bit: the nodes, frames, sizes,
voxels, labels, point-wise functions, summaries and theories of six textiles (a plain
weave of interpenetrating tows, a two-ply twill shifted with resin between its plies, an
orthogonal weave, layer-to-layer and through-thickness angle interlocks of lenticular
sections, a window of a satin of power-ellipse tows of drawn widths; 525 arrays) are
identical to those of the version without variability.

The summary gives the deviations, the coefficients of variation and the correlation of the
logarithms realized at the nodes, each weighted by its share of the length along `s`. The
theory gives the nominal fractions with the mean area of the varying sections, `exp(ρ_s σ_w
σ_t)` times the area at the mean sizes for the ellipse and the power ellipse (`E[f_w f_t] =
exp(ρ_s σ_w σ_t)`), a Gauss–Hermite quadrature of 16 × 16 nodes of the correlated
logarithms for the lens; and the lengths of the tows lengthened by the deviations of their
centrelines, to the second order in them,

    E|dX/dσ| = 1 + (λ₂/2)(t_s² s_n² + t_s⁴ s_z²),

`λ₂ = Σ w_k ω_k²` the second spectral moment of the process of the centrelines (`1/ℓ²` for
the gaussian covariance; finite for the exponential one by its truncation), integrated
along the pieces of the nominal paths (Gauss–Legendre, 32 points each): the deviation
across the tow, normal to it, lengthens it by `δ_n'²/2`, the deviation through the
thickness by its part normal to the tow. The processes of the theory have the period of
the periodic box of the domain given, or of one repeat.

Checked (`tests/test_textile.py`): the spectra of unit variance, the gaussian covariance
and its second moment `1/ℓ²` exact, 2,000 drawn processes of variance 1 within 0.03, of
covariances at 2, 4 and 8 within 0.03 of `Σ w_k cos ω_k d`, of slopes of variance `1/ℓ²`
within 5 %; the periodized correlations of a ring of six tows positive definite and in
closed form; an orthogonal weave of 40 × 40 × 2.4 (40 straight warps) of deviations 0.06
and 0.03, coefficients of variation 0.1 and 0.12 and size correlation −0.5 against the same
weave without variability: the standard deviations of the deviations of the warps within
8 %, their correlations along the warps at lags of 2, 4 and 8 (`ℓ/2`, `ℓ` and `2ℓ`) within
0.08 of the covariance of their spectrum, the coefficients of variation within 10 %, the
correlation of the logarithms within 0.06, the summary likewise, the tows closed across the
period (no segment 2 % longer than the median), their frames orthonormal, the fractions of
the warps and wefts within 2 % of the theory and the union of the tows against Monte Carlo
(600,000 points); the neighbouring warps of a layer at `ρ = 0.7` correlated at distances
1, 2 and 5 within 0.12 of the periodized `ρ^d` (four realizations), the two layers
independent (below 0.15); a straight tow whose half width grows linearly from 0.4 to 0.8:
its boundary at the half width of every station (points at 0.999 and 1.001 of it inside
and outside, its function there `−0.001 a` to 10⁻⁶), its volume `π c ∫ a` to 10⁻¹²; the mean
area of lenses of coefficients of variation 0.2 and 0.25 correlated by 0.4 against Monte
Carlo (10⁶ draws); straight tows deviating by 0.3 and 0.2 with `ℓ = 2`, lengthened by
`(s_n² + s_z²)/2ℓ²` = 1.6 % in the theory and in three realizations (within 0.4 %). Over 24
realizations of a twill of 16 × 16 mm (deviations 0.05 and 0.02, coefficients of variation
0.08 and 0.1, `ρ_s = −0.5`, `ℓ` = 3 and 2, `ρ` = 0.6) the volumes of the warps and wefts are
1.002 ± 0.008 and 0.996 ± 0.007 times their theory; one realization departs by 3.5 % rms, the
weight of the mean of the tows over the period and the neighbours that vary together
leaving few independent samples in a box of eight tows.

**3D architectures.** The binding depth of a 3D warp interlock, the number of weft layers
that a binder ties together (Boussu, Cristian & Nauman 2015), `D = binder_depth`: a binder of
the level `l` passes from the slot `l` (below the weft layer `l`) to the slot `l + D` (above
the weft layer `l + D − 1`) from one weft column to the next, adjacent columns out of phase.
A layer-to-layer angle interlock has `N + 2 − D` binders per column, all in phase, one slot
apart (`D = 2` by default: a binder per warp layer, as before; `D = N + 1`: from the bottom to
the top at each column); an orthogonal weave, a binder per column through the thickness by
default (`D = N + 1`), or, shallower, the binders of the columns in turn between the
`N + 2 − D` pairs of slots `D` apart (the column `i` at the level `i mod (N + 2 − D)`), lest
the vertical lines of two binders in one gap overlap: its repeat across the warps is then
the least common multiple of 2 and `N + 2 − D` rows. An angle interlock without stuffers
(`stuffers: false`, Ansar et al. 2011) has no straight warps: its weft layers are a binder
and a weft apart, the fabric `N (t_b + t_f) + t_f + 2 t_b` thick, its binders of the sizes of
the warps by default, side by side within the warp spacing. Checked: layer-to-layer binders
of depth 3 in three layers spanning the slots 0–3 and 1–4, their crimp that of half cosines
of those rises over the spacing (`(2L/π) E(−(πΔz/2L)²)`, 10⁻⁹), their union against Monte
Carlo (their steep half cosines graze the wefts: 1.9 % of the volume of the tows shared);
depth 4, two binders from the bottom to the top; depth 2 the layer-to-layer weave of
before; an orthogonal weave of depth 2 in three layers, a repeat of 2 × 6, its binders at
the levels 0, 1, 2 in turn, no overlap, their fraction against Monte Carlo; a
through-thickness interlock without stuffers, its phases (matrix, wefts, binders), its
thickness and its union against Monte Carlo; the counts of tows of `expected_count`.

**The tows as unidirectional composites.** A tow is a unidirectional composite of fibres in
the matrix at the fibre fraction of the tows (`fibre_fraction_in_yarns`), transversely
isotropic about its axis 3, which the orientations of the segments turn along the paths. In
Hill's (1964) notation its stiffness has the plane-strain bulk modulus `k`, the coupling
`l`, the axial modulus `n`, the transverse and axial shear moduli `m` and `p` (`C11 = k + m`,
`C12 = k − m`, `C13 = l`, `C33 = n`, `C44 = p`, `C66 = m`; an isotropic phase `λ + μ`, `λ`,
`λ + 2μ`, `μ`, `μ`). The composite cylinder assemblage (Hashin & Rosen 1964; Hashin 1979 for
transversely isotropic fibres) gives, with `D = (k_f + m_m) v_m + (k_m + m_m) v_f`,

    k = [k_m (k_f + m_m) v_m + k_f (k_m + m_m) v_f] / D,
    l = [l_m (k_f + m_m) v_m + l_f (k_m + m_m) v_f] / D,
    n = v_m n_m + v_f n_f − v_m v_f (l_f − l_m)² / D,
    p = p_m [p_m v_m + p_f (1 + v_f)] / [p_m (1 + v_f) + p_f v_m],

exact for the assemblage (`n` written so that phases of equal `k` raise no division), `k`
and `p` the Hashin–Shtrikman lower bounds of fibre composites of any transverse geometry
(Hashin 1965) when the fibres are stiffer. The transverse shear modulus is that of the
generalized self-consistent scheme (Christensen & Lo 1979; Christensen 1990), the fibre in
its shell of matrix embedded in the effective medium: the positive root of `A x² + 2B x + C
= 0`, `x = m/m_m`, with `g = m_f/m_m`, `η = 1 + 2m/k` (`3 − 4ν` of an isotropic phase; the
transverse plane of a transversely isotropic fibre is isotropic, of moduli `k`, `m`),
`w = g η_m − η_f` and `d = 3 v_f (1 − v_f)² (g − 1)(g + η_f)`,

    A = d + [g η_m + η_f η_m − w v_f³][v_f η_m (g − 1) − (g η_m + 1)],
    B = −d + ½ [g η_m + (g − 1) v_f + 1][(η_m − 1)(g + η_f) − 2 w v_f³]
           + ½ v_f (η_m + 1)(g − 1)[g + η_f + w v_f³],
    C = d + [g η_m + (g − 1) v_f + 1][g + η_f + w v_f³];

or Hashin's lower or upper bound, `m_m + v_f / (1/(m_f − m_m) + v_m (k_m + 2m_m)/(2 m_m
(k_m + m_m)))` and the same with the phases exchanged (`transverse_shear`). Along the fibres
the axial conductivities add, across them the transverse ones give `K_T = K_m,T + v_f /
(1/(K_f,T − K_m,T) + v_m/2K_m,T)` (Hashin's assemblage, Maxwell's form in two dimensions;
a matrix may be transversely isotropic, §156). The thermal expansions follow from
the compliance by Levin's relation for two phases (Levin 1967; Rosen & Hashin 1970), `α =
⟨α⟩ + (S − ⟨S⟩)(S_f − S_m)⁻¹(α_f − α_m)` (a pseudo-inverse: phases of equal moduli give
`⟨α⟩`). Glass in epoxy (72 GPa, 0.22; 3.5 GPa, 0.35) at 0.5: `E_L` = 37.8, `E_T` = 9.67,
`G_LT` = 3.49 and `G_TT` = 3.42 GPa (Hashin's bounds 3.13 and 8.62), `ν_LT` = 0.277.

Checked (`tests/test_unidirectional.py`): the matrix and the fibres at the fractions 0 and
1; Hill's universal relations — `(l − l_m)/(k − k_m) = (l_f − l_m)/(k_f − k_m)` and, with
isotropic phases, `E_L = Σ v E + 4(ν_f − ν_m)²/(1/k_f − 1/k_m)² (v_f/k_f + v_m/k_m − 1/k)`
and `ν_LT = Σ v ν + (ν_f − ν_m)/(1/k_m − 1/k_f) (v_f/k_f + v_m/k_m − 1/k)` — to 10⁻¹² for the
assemblage (with isotropic and transversely isotropic fibres) and to 10⁻⁶ for the FFT
solution of an array of fibres, where a uniform strain is admissible as well; `k` and `p`
the lower bounds to 10⁻¹²; the self-consistent `m` between Hashin's bounds and of their
dilute slope `(m − m_m)/v_f` (within `2v_f` relatively at 10⁻⁴ and 10⁻⁵); the conductivities;
the expansions of phases expanding alike, of phases of equal moduli, the axial expansion
between Schapery's estimate and 1.1 times it, and Levin's relation on the FFT expansion of
an array of fibres to 10⁻⁵. Against the FFT stiffness of `long_fibers` realizations, which
the staircase of the voxels overestimates by an error of the first order in the voxel size
(a hexagonal array at 0.6545: `p` 10.0 % and 5.8 % above the assemblage on 192² and 384²
voxels, 8 and 16 voxels per radius), extrapolated linearly from two resolutions: the
hexagonal array within 0.95 % (`k`), 0.72 % below (`m`), 1.6 % (`p`) and 0.3 % (`n`) of the
assemblage and of the self-consistent scheme, `p` 0.6 % above Rayleigh's multipole solution
of the antiplane problem of a hexagonal array (Perrins, McKenzie & McPhedran 1979; 1.0 %
above the assemblage); a random array at 0.5 whose fibres keep 0.4 radius apart within
2.1 % (`k`), 1.2 % (`m`) and 4.4 % (`p`) — fibres 0.2 radius apart, in clusters of close
fibres, stiffen it to 5.8, 6.7 and 12.1 % above, which the assemblage of separate cylinders
does not describe; the clustering of the filaments within real tows (Gommer, Endruweit &
Long 2016) is a variability of that kind. A tow of carbon fibres (E_L 230, E_T 15.7 GPa) in
epoxy at 0.6: `E_L` = 139, `E_T` = 8.2, `G_LT` = 3.9 GPa. In configurations, a material
`{unidirectional: {fibre, matrix, fibre_fraction, transverse_shear}}`; on the model,
`WovenTextile.tow_material(fibre, matrix)` at its `fibre_fraction_in_yarns`.
