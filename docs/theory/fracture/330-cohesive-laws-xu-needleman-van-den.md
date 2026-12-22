# 330. The cohesive laws of Xu and Needleman, of van den Bosch et al., and the trapezoid (`fracture.cohesive`)

§46 had the bilinear law and the exponential law of Ortiz and Pandolfi. Two laws much used
for interfaces and delamination are added, both potential-based in loading and
irreversible by secants, so that the dissipation control of §329 measures exactly the
energy they dissipate.

**Xu and Needleman** (1993; as written by Remmers 2006, equations 5.23 to 5.25). With the
normal and shear openings `Δn`, `Δt`, the characteristic openings `δn`, `δt`, the works of
separation `φn = e σmax δn` and `φt = √(e/2) τmax δt` (`τmax` reached at `Δt = δt/√2`),
`q = φt/φn` and `r` the normal opening after a complete shear separation over `δn`, the
potential is

$$\phi = \phi_n + \phi_n e^{-\Delta_n/\delta_n}\left[\left(1 - r + \frac{\Delta_n}{\delta_n}
\right)\frac{1 - q}{r - 1} - \left(q + \frac{r - q}{r - 1}\frac{\Delta_n}{\delta_n}\right)
e^{-\Delta_t^2/\delta_t^2}\right],$$

and the tractions its gradient, `T_n = φn/δn e^{−Δn/δn} [Δn/δn e^{−Δt²/δt²} + (1 − q)/(r − 1)
(1 − e^{−Δt²/δt²}) (r − Δn/δn)]`, `T_t = 2 φn/δt² Δt [q + (r − q)/(r − 1) Δn/δn] e^{−Δn/δn}
e^{−Δt²/δt²}`. In mode I, `T_n = σmax (Δn/δn) e^{1 − Δn/δn}`. With `q ≠ 1` the law keeps a
normal traction under a complete shear (`(1 − q) σmax` at `Δn = δn` for `r = 0`): van den Bosch,
Schreurs and Geers (2006) replace it (`variant="modified"`) by `T_n = φn/δn (Δn/δn)
e^{−Δn/δn} e^{−Δt²/δt²}`, `T_t = 2 φt/δt² Δt (1 + Δn/δn) e^{−Δn/δn} e^{−Δt²/δt²}`, where
the shear vanishes under a large opening and the opening under a large shear (not from a
potential: path-dependent, as van den Bosch et al. show).

**The trapezoid** of Tvergaard and Hutchinson (1992, in mode I: `σ̂` reached at `δ₁`, held to
`δ₂`, nothing at `δ_c`, their computations at `δ₁/δ_c = 0.15` and `δ₂/δ_c = 0.5`, the
defaults here), in mixed modes by the effective separation as van den Bosch et al. (2006)
describe it: with `λ = √((Δn/δnc)² + (Δt/δtc)²)`
and `σ(λ)` rising linearly to `σ̂` at `λ1`, held to `λ2`, falling to 0 at 1, the potential
`φ = δnc ∫₀^λ σ(λ') dλ'` gives `T_n = σ(λ)/λ Δn/δnc` and `T_t = σ(λ)/λ δnc/δtc² Δt`; the
work of separation is `½ σ̂ δnc (1 − λ1 + λ2)` in every mode, and the shear peak `τ̂ = σ̂
δnc/δtc`. Its plateau is the plastic yield of an adhesive layer (Yang and Thouless 2001
use one trapezoid a mode, with a mixed-mode criterion; not implemented).

**Irreversibility.** With the normalized effective opening `λ = √(<Δn>²/δn² + |Δt|²/δt²)`
and its largest value `κ`, a separation below `κ` carries `λ/κ` times the traction of the
envelope at `Δ κ/λ`, the secant to the origin along its direction (the trapezoid: the
secant `σ(κ)/κ`); a compression meets a penalty (ten times the initial normal stiffness by
default); the broken share `1 − e^{−κ}` (Xu and Needleman) or `1 − σ(κ) λ1/(σ̂ κ)` (the
trapezoid) rubs with Coulomb's friction as in §81. Both laws are named by
`fracture.periodic.interface_law` (`"xu_needleman"`, `"trapezoidal"`).

**Checks.** The curve of mode I equals `σmax (Δ/δn) e^{1−Δ/δn}`, its work `φn` and that of
mode II `φt` (within 10⁻⁶); the tractions equal the gradient of the potential by central
differences for `(q, r) = (1, 0), (½, 0), (2, 0.3)` in mixed modes (10⁻⁵); the modified law
leaves `10⁻⁶ σmax` of normal traction under a shear of `4 δt` where the original keeps
`(1 − q) σmax`; the trapezoid has its corners, its work in modes I, II and mixed (10⁻⁴) and
its shear peak; a separation brought back carries the secant, reloads along it and goes on
along the curve; the bar of §329 snaps back with each law, its peak `N A` (0.2 %) and the
energy it dissipates `G_c A` (1 %).
