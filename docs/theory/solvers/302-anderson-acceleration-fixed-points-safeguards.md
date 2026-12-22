# 302. Anderson's acceleration of fixed points, with safeguards (`homogenization.anderson`)

Several solvers of morphoGen iterate a fixed point `x = G(x)`: the alternate minimization of
the phase field (the displacement at fixed damage, then the damage at fixed displacement:
§64, in small and finite strains; the bending of §220 and the sections of §224), the
microdamage of regularized cleavage planes (§91), the fixed point of a reference medium
(§303). Their plain iteration `x_{k+1} = x_k + ω r_k`, with the residual
`r_k = G(x_k) − x_k`, converges linearly, at the rate of the slowest mode of `G`.

**Type II.** Anderson (1965) mixes the last `m_k + 1 ≤ m + 1` iterates. In its type-II
form (Fang & Saad 2009; Walker & Ni 2011) the coefficients minimize the residual of the mix
in a weighted norm `||r||² = Σ w_i r_i²` (the volumes of the elements or nodes of a field),

    γ = argmin || r_k − ΔR γ ||,     ΔR = [r_{i+1} − r_i],   i = k − m_k … k − 1,

and the same coefficients mix the plain updates `g_i = x_i + ω r_i`:
`x_{k+1} = g_k − ΔG γ`, `ΔG = [g_{i+1} − g_i]`. It is a multisecant method: `ΔG γ`
extrapolates the plain update along the secants of the last iterates, with an approximate
inverse of the Jacobian of the residual and no Jacobian formed. On a linear map it spans the
Krylov space of GMRES. At depth one it is the secant extrapolation of the last two updates,
which the microdamage used before (§91, `γ = ⟨Δr, r_k⟩ / ⟨Δr, Δr⟩`). The
least squares are solved by their normal equations, the columns of `ΔR` scaled by the
largest of their norms, with a ridge `ε = 10⁻¹⁰` on the diagonal, which keeps them solvable
when the residuals become nearly dependent.

**Safeguards.** An extrapolation is a guess, and away from a fixed point, or where `G` is not
smooth (a damage at its bound, a plane that breaks), it can go far astray. Five devices:

* a correction `ΔG γ` beyond `reach` (30) plain steps, or least squares that are not finite,
  clears the history and the plain update is taken;
* a candidate is projected on the admissible set (`project`: for a damage, between that of
  the last converged step and 1, the nodes held broken at 1);
* a candidate is checked at its evaluation: if its merit (the weighted norm of its residual,
  unless the solver gives its own) exceeds `growth` (1.15) times that of the iterate it came
  from, or is not finite, it is rejected, the iteration goes back to the plain update of
  that iterate and the history is cleared. The rejected evaluation counts as work;
* with `wait` `w`, a candidate is proposed only after `w` evaluations in a row whose merit
  decreased, and a merit that grows clears the history (the rule of the microdamage, §91):
  where the plain iteration crosses a snap, as a crack that runs across a cell at a
  fixed load, there is no fixed point nearby, and an extrapolation jumps to another one;
* the solver clears the history where its map changes (a new step, a plane broken through).

**In the phase field.** `PhaseFieldProblem` accelerates its alternate minimization by
default (`acceleration=5`, `wait=1`); `FinitePhaseFieldProblem` and the bending and section
specimens of the phase-field cohesive zone model on request (`acceleration`). In finite
strains each alternation is a Newton solution of the step, and an extrapolated damage made
those of a crack that runs across a strip of rubber at a fixed stretch fail (the pure shear
test of Rivlin & Thomas of §64: no convergence at a stretch of 1.73 after ten divisions of
the step), where the plain alternations follow it. The convergence test is unchanged: the largest change of the damage between an
iterate and its update, below `staggered_tol`.

**Checked.** On a symmetric linear map of 200 unknowns whose rates spread over
`[0, 0.995]`, the plain iteration takes 3,171 evaluations to a residual of 10⁻⁸ and Anderson
1,293, 925, 467, 292 and 152 at depths 1, 2, 5, 10 and 20; depth one with a ridge of 10⁻¹⁵
lands on the fixed point of a map of one rate at its third evaluation (the secant). In the
phase field (`staggered_tol` 10⁻⁴; 2 x 10⁻³ for the slit):

| cell | plain | depth 5 | strength | fracture energy |
|---|---|---|---|---|
| stiff inclusion, 24 x 24 voxels, AT2, 20 steps | 209 alternations | 171 | 1.20151, 1.20146 | 0.0161, 0.0162 |
| row of slits, 32 x 32, AT1, 30 steps | 97 | 77 | 0.7832, 0.7825 | 0.0119188, the same |
| bar of 80 voxels, AT1, 30 steps | 50 | 53 | 2.59448, the same | 0.010944, the same |

Without the wait the extrapolations followed cracks that run: on the bar the damage went to
another fixed point (a mean damage of 0.72 against 0.08), and on the inclusion four steps
ended at 600 alternations unconverged. In bending (a beam of 44 x 10 pixels with a notch of
half its depth, `staggered_tol` 10⁻³), depth 5 takes 225 alternations against 331 (linear
softening) and 221 against 306 (Cornelissen); at twice the pixels, 230 against 360 and 220
against 306. Its peaks are the closer to those of a tolerance a hundred times tighter (the
reference: 0.92193 and 0.78344): plain +0.13 % and +0.29 %, accelerated +0.06 % and −0.01 %;
at that tolerance, 349 alternations against 731, and 372 against 733. The validation of the
mortar beams (§220) keeps the plain alternations it was computed with. In the
microdamage, depths 3 and 5 on the bar of its tests took 177 passes against 181 at depth one,
with one step divided and a work of fracture 0.9969 of the exact against 0.9989: it stays at
depth one, through the same class.
