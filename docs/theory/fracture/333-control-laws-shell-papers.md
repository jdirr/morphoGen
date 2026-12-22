# 333. The control, the laws and the shell against their papers (`fracture.control`, `fracture.cohesive`, `laminates.delamination`)

§329 to §332 were written from the open papers (Remmers 2006; May et al. 2016; Singh et al.
2016; Camanho and Dávila 2002) and from the forms the others are known by; the papers
themselves were then read.

**The constraint.** Gutiérrez (2004), equation 18, is `½ [λ₀ Δa − Δλ a₀]ᵀ f̂ = Δτ`, the
expression of §329 under forces; he solves it with the secant stiffness, switches from the
control of the load when a step needs more Newton iterations than the optimum `n_d` (5),
and scales the steps by `n_d/n_j`. morphoGen switches when a step dissipates more than a
threshold (Remmers' `τ_init`) and scales by `0.5^((k − k_opt)/4)` (Riks; Remmers' 5.51).
Verhoosel, Remmers and Gutiérrez (2009) give the same constraint for geometrically linear
damage (their 24) and two more: for geometrically linear plasticity `Δaᵀ(λ₀ f̂ − f₀*) = Δτ`,
`f* = ∫ Bᵀ Cᵀ D_e⁻¹ σ` (their 30–32), and for geometrically nonlinear damage (small strains,
large rotations, secant unloading in `S`–`E`)

$$\tfrac12\,\Delta a^T(\lambda_0\hat f - f_0^*) = \Delta\tau,\qquad f^* = \int_{\Omega_0}
B^T C\,E\;d\Omega_0$$

(their 47–49), `C` the material tangent: `f* = f` where nothing damages, so that the large
rotations of an elastic body dissipate nothing, where the secant expression of §329 sees an
area. morphoGen implements the last (`DissipationControl(measure="nonlinear")`): the
system gives its dissipative forces `f − f*` at each converged state; for the laminates
the shells are elastic with `S = C E` (`f* = f`: nothing) and each point of a bonded
interface contributes `t − D_t δ`, `D_t δ` the derivative of the traction along the
separation, forwards (`[t((1 + ε)δ) − t(δ)]/ε`: the loading of a point on its surface of
damage, the secant, nothing, elsewhere). The constraint is linear in the displacements,
`∂g/∂a = ½ (f₀ − f₀*)`. Forward Euler counts in a step only the points damaging at its
start: the switch is decided by the secant measure (which counts the step's new damage),
and a step that fails under the nonlinear measure (few points damaging) is tried again
under the secant one. The double cantilever beam of AS4/PEEK on elements of 1 mm
dissipates 9.6 % less than `G_Ic B Δa` by this sum (the secant one, within 5 %); a
laminate that bends without damage gives forces `f − f*` of 10⁻⁸ of its forces (the
derivatives by differences); on the tests of §332 the mixed-mode bending at 20 % refuses no
step (58 under the secant measure) and returns once to the forces (19), in 19 s (117 s).
Not implemented: plasticity (the integral form, their 58–60; the inelastic bulks of §51
stay refused under the control). Lorentz and Badel (2004) control the path by the
largest elastic predictor of the damage criteria (their constraint of an elastic
prediction), which needs the criterion of each law: not implemented.

**The laws.** Xu and Needleman (1993), their equations 4.7 to 4.11, write the potential and
the tractions (with the opposite sign, `T = −∂φ/∂Δ`), `q = φt/φn`, `r = Δn*/δn`, `φn = e
σmax δn`, `φt = √(e/2) τmax δt`: as §330. Van den Bosch, Schreurs and Geers (2006), their
equations 12, 16 and 17: as §330, a law whose tractions follow no potential; they show that
Xu and Needleman's law gives a total work of separation that is not monotonic between `φt`
and `φn` when `q ≠ 1` (their Figures 7, 8) and theirs a monotonic one (11, 12), reversible
as they write them (morphoGen unloads both along secants). Tvergaard and Hutchinson
(1992) is in mode I (§330). Camacho and Ortiz (1996, equations 29–37), Yang and Thouless
(2001, equations 1–3) and Jansson and Larsson (2001): §336.

**The shell.** Remmers, Wells and de Borst (2003) repeat the slip of the thesis: their (88)
and (C1) take `E₂₃` from the tying points A and C, `E₁₃` from B and D, their (C7) the other
way, as Bathe and Dvorkin. Swapping the two in morphoGen's element locks the strip of
§331: it deflects 0.025 of Euler–Bernoulli's `P L³/(3EI)` (0.987 as built). Parisch
(1995) keeps the internal stretches at the corners (four per element, as here). Betsch
and Stein (1995) also tie the thickness strain at the corners of the element, against an
artificial thickness straining of curved shells: not implemented (the laminates of §331
are flat).
