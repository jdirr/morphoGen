# 50. Micromorphic continua: the microfoam model and micromorphic damage (`micromorphic`)

*Mixed elements.* The displacement on the ten nodes of quadratic tetrahedra, the
generalized degrees of freedom (the nine components of the microdeformation, or a scalar)
on their corners, one order lower: with equal orders the penalty on the relative
deformation `∇u - χ` locks (a gradient constant in each element against a continuous
linear field). Four Gauss points (degree two), where the internal variables live; the
degrees of freedom numbered node by node, the sparse pattern from the node graph, the
element matrices (66 × 66 with the full microdeformation) added in place by chunks
computed in parallel. Newton's method with a line search and divided steps; the LU
factors (SuperLU) may be kept while each iteration divides the residual by more than
four (hardening bodies), never through a bifurcation: with stale tangents a softening bar
converged once to a diffuse branch instead of the localized one. The dense rows make the
direct solver the cost (7 s per factorization for 18 000 degrees of freedom; incomplete
LU preconditioners met zero pivots).

*Microfoam* (Dillard, Forest & Ienny 2006; the model is named so in the article, whose
file on S. Forest's page is `microfoam06.pdf`). Small strains; orthotropic elasticity;
the anisotropic compressible criterion `σ_eq² = (3c/2) σ' : H : σ' + F (P : σ)²` (Hill's
when `F = 0`, the elliptic criterion of powders and foams when `H = 1`, `P = 1`; Badiche
et al. 2000), associative flow, Voce hardening; the implicit update reduced to one scalar
equation, `σ = (C⁻¹ + λM)⁻¹ : (ε - ε^p_n)` and `σ_eq(λ) = Y(p_n + λ σ_eq(λ))` (`λ = Δp /
σ_eq`), solved by a safeguarded Newton method, with its consistent tangent. The
micromorphic continuum (Eringen & Suhubi 1964, Mindlin 1964; Forest & Sievert 2003):
`ε`, `e = ∇u - χ` and `K = ∇χ` with the power `σ : ε̇ + s : ė + S ⋮ K̇`, the balances
`div(σ + s) = 0` and `div S + s = 0`, `s = λ_s tr(e) 1 + 2μ_s e^sym + 2μ_c e^skew` and
`S_ijk = l_c² (λ δ_ij K_llk + 2μ K_ijk)`. Checks: the article's Table 2 gives the plastic
contraction ratios 0.485 and 0.467 in tension along RD, 0.170 and 0.223 along TD (its eq.
8: 0.49, 0.47, 0.17, 0.22); the tangents of the point and of the elements within 10⁻⁸ and
10⁻¹⁰ of finite differences; a bar along `x2` (`ν = 0`, `F = c/2`: one-dimensional) with
`χ22` held at an end follows `1 - exp(-ωx)` within 0.3 %, `ω² = k_s E_t / ((k_s + E_t) A
l_c²)` (`k_s = λ_s + 2μ_s`, `A = λ + 2μ`), in elasticity (`E_t = E`) and for the
increments of linear hardening (the article's Appendix A, its (A.6) when the moduli are
those of elasticity; three times longer here); in softening (`E_t < 0`) a band of the
predicted sine arc, its width at 5 % of the top 0.86 of `2π / |ω|` (`2 acos(-0.9) / π =
0.857`), the same on two meshes (0.412, 0.400) and twice as wide for twice the length.
The hole size effect (the article's figures 6 to 8): a quarter of a nickel foam plate
(half-width 6 R, half-thickness 0.4 R with its mid-plane, symmetry planes and free faces:
nearly plane stress; the components of `χ` odd under each reflection held on its plane)
pulled along TD to 0.02: the strain concentration at the equator is 5.47 in the classical
continuum, 3.47, 2.35 and 1.59 with `l_c = 0.1` mm for R = 4, 1 and 0.5 mm, and the stress
concentration 1.25 for R = 1 mm (the article's figure 8: 1.2). The article finds R = 4 mm
close to the classical field and the strain almost homogeneous for R ≤ 1 mm: our mesh
(2274 elements, edges of 0.15 R at the hole) resolves `l_c / R = 0.025` poorly and keeps
more concentration at R = 1 mm. Not done: the cracked panels of its section 5 (a softening
branch is provided, but the article's is not given in closed form), the microstrain and
Cosserat reductions.

*Microfoam in finite strains* (`kinematics="finite"`, `micromorphic.finite`; Forest &
Sievert 2003, Forest 2009). Total Lagrangian. The behaviour of a point acts on the
logarithmic strain `ε = ½ ln C` and its conjugate stress `T` as on the small strain and
the Cauchy stress (§33, after Miehe, Apel & Lambrecht 2002): the orthotropic elasticity,
the criterion, the flow and the hardening unchanged, the plastic strain additive in `ε`
and `tr ε^p` the logarithm of the plastic change of volume (the densification of the
foam); `S = T : 2 ∂ε/∂C`, `P = F S`, their derivatives by the first and second divided
differences of `½ ln` at the eigenvalues of `C`. The microdeformation `χ = 1 + χ̃` (the
degrees of freedom `χ̃`, zero at rest) maps the directions of the cells from the reference
configuration to the current one, and a superposed rotation turns it as `F`, and its
gradient `G = Grad χ` too: the Lagrangian relative deformation `Υ = χ⁻¹ F` (`e = Υ - 1`)
and microdeformation gradient `K = χ⁻¹ G` are objective and reduce to `∇u - χ̃` and `∇χ̃`
in small strains; the energy `½ e : D : e + ½ K ⋮ A ⋮ K` keeps the moduli of small
strains. Its derivatives by `F`, `χ` and `G` are exact (`χ⁻ᵀ s`, `-χ⁻ᵀ (s Υᵀ + S : Kᵀ)`
and `χ⁻ᵀ S`), its Hessian (45 × 45 at a point) their central differences (the energy is
rational in `χ`), the vector and matrix of an element `Bᵀ g` and `Bᵀ H B` with the linear
map `B` of its 66 degrees of freedom to `(F, χ, G)` at a point. Checks: the gradient of
the micromorphic energy within 1.4·10⁻¹⁰ of finite differences, invariant under a
superposed rotation (4·10⁻¹⁴); `P` the derivative of the elastic energy within 6·10⁻¹⁰,
its tangent within 3·10⁻¹⁰; the tangents of the elements within 2·10⁻⁹ (every point
plastic, micromorphic and classical); a superposed rotation turns the forces within
5·10⁻¹⁵ and leaves the internal variables unchanged; displacements of 10⁻⁷ give the
forces of small strains within 7·10⁻⁷. A block of the nickel foam compressed to half its
height (`examples/microfoam.py`): along TD its volume falls to 0.656, `0.5^0.61` (the
plastic contraction ratios 0.17 and 0.22 of the logarithmic strains; lateral stretches
1.13 and 1.16, the relative density from 0.035 to 0.053), along RD to 0.962 only (0.49
and 0.47); the microdeformation follows the deformation, `χ = F` within 10⁻¹⁵; small
strains give `1 + tr ε` = 0.696 and 0.972 and less than half the nominal stress (2.42
MPa against 6.31 along TD, 6.25 against 16.7 along RD). The hardening of the article
grows with `p`, not with the density: the steep rise of the stress when the cells of a
densified foam come into contact is not in the model.

*Micromorphic damage* (Forest 2009; Peerlings, de Borst, Brekelmans & de Vree 1996). A
scalar micromorphic `χ` with `ψ = (1 - d(κ)) w(ε) + H/2 (χ - ε_eq)² + H ℓ²/2 |∇χ|²`, `a =
H (χ - ε_eq)`, `b = H ℓ² ∇χ` and `div b - a = 0`: `χ - ℓ² Δχ = ε_eq` whatever `H`; `κ = max
χ`, `d = 1 - (κ0 / κ) (1 - α + α exp(-β (κ - κ0)))`, the modified von Mises equivalent
strain (de Vree et al. 1995). The stress is that of Peerlings et al., `(1 - d) C : ε`: the
derivative of `ψ` adds `-H (χ - ε_eq) ∂ε_eq/∂ε`, the stiffness of a penalty that does not
degrade, and with `H = E` a bar then damaged throughout instead of localizing (stress
locking). Finite strains: the compressible neo-Hookean `w` and the equivalent strain of
the Green-Lagrange strain. Checks: the tangents within 10⁻⁸ of finite differences
(damage growing, both kinematics, with and without the coupling); a bar with a weaker
zone: the band of `κ` (its width at half maximum) and the softening curve the same on two
meshes, wider for twice the length, the same in finite strains, `d → 1`; a notched plate
(a notch of 0.3, `ℓ = 0.08`): the band of damage crosses the ligament and the
force-displacement curves of elements of 0.05 and 0.04 agree within 2 % (peaks 0.712 and
0.726). A uniform bar damages diffusely before it localizes (it reaches `κ0` everywhere at
once; the damage zone of the implicit gradient model widens, Geers et al. 1998), and a
load step that carries every point beyond the threshold at once may pick another band:
the bar localized at its end in finite strains until its weak zone damaged alone first.

*Micromorphic ductile damage* (`micromorphic.ductile`; Forest 2009; the implicit gradient
ductile models of Engelen, Geers & Baaijens 2003). Von Mises elasto-(visco)plasticity of
the effective stress `σ̃ = C : (ε - ε^p)`, `R(p) = σ0 + H p + Σ Q_i (1 - exp(-b_i p))`,
rate-independent or with Norton's overstress `σ̃_eq - R = K ṗ^(1/N)`: the radial return,
its consistent tangent and `∂p/∂ε = 2μ θ n` (`θ = 1 / (3μ + R' + ∂V/∂Δp)`). A scalar
micromorphic `χ`, the counterpart of `p`, with the generalized balance `H (χ - p) - div(H
ℓ² ∇χ) = 0`: `χ - ℓ² Δχ = p` and `∇χ · n = 0`, the nonlocal cumulated plastic strain of
the ductile models; `κ = max χ`, `d = d_max (1 - exp(-(κ - κ0) / κ_c))` and `σ = (1 - d)
σ̃` (as in the damage model, the derivative of the energy would add a stiffness that does
not degrade). The plasticity hardens and stays a stable local problem; the softening
comes from the damage, nonlocal through `χ`: the band of damage has the width that `ℓ`
sets, and a crack is the band where `d` reaches `d_max`. In finite strains the plasticity
acts on the logarithmic strain, `P = (1 - d) P̃` and `∂p/∂F` pulled back alike. The
tangent is not symmetric (`∂d/∂χ` in the balance of momentum, `∂p/∂ε` in the equation of
`χ`); a viscous step lasts its fraction of the `duration` of `run`. The iterations of a
step start from the increment that the last converged tangent predicts for the
prescribed one (`K_ff Δu_f = -K_fd Δu_d`, the `predictor` of `run`): from the converged
values with only the prescribed ones moved, the elements along the pulled end yielded
and the iterations stalled, the steps divided down to 10⁻³ of the load (in small and
finite strains alike, the tangents exact); after a failure the step starts again from
the converged values (at the onset of the localization, the iterations from the predictor
failed even for steps of 4·10⁻⁵ of the load). Checks: the tangent of the point within
5·10⁻¹¹ of finite differences and `∂p/∂ε` within 2·10⁻¹⁰ (viscous: 3·10⁻¹¹), the
tangents of the elements within 4·10⁻⁹ and 1.5·10⁻⁸ (small, finite: every point plastic
and damage growing). A bar (`E = 200`,
`ν = 0`, `σ0 = 0.4`, 0.36 in a weaker zone of 0.1 at its middle, `H = 10`, `κ0 = 0.002`,
`κ_c = 0.02`, `ℓ = 0.05`) pulled to 0.02: the band of `κ` (its width at half maximum)
0.150, 0.127 and 0.121 on elements of 0.05, 0.025 and 0.0125 (converging at second
order: elements of `ℓ/2` at most), the plastic zone 0.079 and 0.077 on the two finer
meshes, their softening curves within 3.4 %, `d` 0.987 (`d_max = 0.99`): the bar is
cracked, its stress 9 % of the peak; 1.9 times as wide for `ℓ = 0.1` (0.258, 0.239 and
0.234); in finite strains (plastic strains of 29 % in the band) 0.120 and 0.111, the
softening curve within 5 % of small strains. With a weaker zone of 0.38, the rest of the
bar yields before the zone damages, and its free end damaged too in finite strains
(elements of 0.05): a band at a boundary where `∇χ · n = 0` is half a band (Simone,
Askes & Sluys 2004). The notched plate of the damage model's check (a notch of 0.3, one
layer of voxels: nearly plane stress), here with `E = 200`, `ν = 0.3`, `σ0 = 0.4`, `H =
10`, `ℓ = 0.1`, `κ0 = 0.002` and `κ_c = 0.02`, pulled to 0.03 in finite strains
(`examples/microfoam.py`): the ligament yields
before the peak, then two bands leave the notch tip at about 45°, the shear bands of plane
stress (the damage follows `p` alone, without the triaxiality of void growth), and cross
the ligament to the gripped corners, `d` up to 0.95 along them; elements of 0.05 and 0.04
give the peak forces 0.298 and 0.305 (2.2 %) and the final ones 0.093 and 0.092 (15 and
26 minutes on the shared machine).

*Triaxiality* (`triaxiality`; Rice
& Tracey 1969, Johnson & Cook 1985, Lemaitre 1985). The damage may follow, rather than `p`,
the plastic strain weighted by the triaxiality `η = σ̃_m / σ̃_eq` of the effective stress (in
finite strains, of the stress conjugate to the logarithmic strain, nearly Kirchhoff's): `ė =
w(η) ṗ` and `χ - ℓ² Δχ = e`, `w = ε_f(1/3) / ε_f(η)` the ratio of the strains to failure in
uniaxial tension and in the current state, so that `e` is the plastic strain of uniaxial
tension that would damage as much and `κ0`, `κ_c` keep their meaning in tension (`w(1/3) =
1`). `"rice_tracey"`: `w = exp(β (η - 1/3))`, the growth rate of a void in a perfectly
plastic matrix (`β = 3/2`); `"johnson_cook"`: `ε_f = D1 + D2 exp(D3 η)`, the triaxial factor
of their law (0.05, 3.44 and -2.12 for their 4340 steel); `"lemaitre"`: `w = R_ν = 2/3 (1 +
ν) + 3 (1 - 2ν) η²`, the triaxiality function of the elastic energy that drives the damage;
`"none"`: `e = p`, the law above. The increment `Δe = w(η) Δp` takes the triaxiality at the
end of the step (backward Euler), and the consistent tangent `∂e/∂ε = w ∂p/∂ε + Δp w'(η)
∂η/∂ε` with `∂η/∂ε = (∂σ̃_m/∂ε - η ∂σ̃_eq/∂ε) / σ̃_eq`, pulled back to `∂e/∂F` in finite
strains as `∂p/∂F` was. Checks: `∂e/∂ε` of the point within 10⁻¹⁰ of finite differences
for the three laws, the tangents of the elements within 3·10⁻⁸ (Rice & Tracey's weight,
small and finite strains); `e = p` in uniaxial tension and `e / p = w(0)` in pure shear,
0.607 for Rice & Tracey, 0.500 for Johnson & Cook's steel and 0.867 for Lemaitre (`ν =
0.3`); the bar above with Rice & Tracey's weight (uniaxial tension) has the same band and
softening curve within 5 %. The notched plate in plane strain (one layer of voxels, `u_z =
0` at every node; `E = 200`, `ν = 0.3`, `σ0 = 0.4`, `H = 10`, `ℓ = 0.125`, `κ0 = 0.002`,
`κ_c = 0.02`; the notch 0.3 deep and 0.1 wide at mid-height), the bottom held and the top
pulled to 0.016 in small strains (`examples/ductile_triaxiality.py`), on elements of 0.0625
and 0.05: the triaxiality ahead of the notch is about 0.7 (at most 0.9 and 1.0). Without the
triaxiality, the damage spreads over the ligament, most at the root of the notch and on the
far side that the grips stretch (`d` up to 0.75; the most damaged element of the sections
`x` = 0.4, 0.5, 0.6 and 0.7 at `|y - 0.5|` = 0.03, 0.09, 0.34 and 0.48 on elements of
0.0625), and the plate keeps 68 % of its peak force; with Rice & Tracey's weight, the damage
concentrates ahead of the notch about the mid-plane and a band of full damage runs from the
notch across the ligament, mode I (the most damaged element of the sections `x` = 0.4 to 0.8
within 0.031 of the mid-plane; `d > 0.9` to `x` = 0.78 and 0.81 on the two meshes, 69 % and
73 % of the ligament, the slopes of these elements against `x` -0.07 and -0.11), the force
falling to 13 % and 12 % of the peak. The band is as wide as `ℓ` makes it (`d > 0.9` within
0.27 and 0.33 of the mid-plane), `ℓ` an eighth of the plate: a sharp crack, and the shear
bands at 45° that the plastic strain alone follows (the nearly plane-stress plate above),
need `ℓ` and the elements several times smaller against the plate, beyond these runs. The
peak forces 0.332 and 0.339 (2.0 %) with the triaxiality, 0.340 and 0.348 (2.1 %) without,
the final ones 0.044 and 0.040, 0.230 and 0.235 (2 and 4 minutes with the triaxiality on the
shared machine). The first cracked elements, at a pull of 0.012, are on the mid-plane just
ahead of the notch (`x` ≈ 0.41); in finite strains, at the same place, the peak and final
forces within 0.3 % and 1.1 % of small strains (0.4 % and 1.4 % without the triaxiality).
Pulled to 0.025, the ligament is broken with the triaxiality (3.6 % and 3.3 % of the peak),
not without (45 %, `d` up to 0.92); the damaged zone has then widened across the plate, the
spreading of the implicit gradient models of a constant length (Geers et al. 1998).
