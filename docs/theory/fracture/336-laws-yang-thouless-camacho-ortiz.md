# 336. The laws of Yang and Thouless and of Camacho and Ortiz (`fracture.cohesive`)

**Yang and Thouless (2001)** keep the two modes apart: a trapezoid of the opening
(`σ̂`, `Γ_I0`) and an unrelated one of the sliding (`τ̂`, `Γ_II0`), the plateau of each
from `λ1` to `λ2` of its separation at failure (`YangThouless`; by default the plateau of
the sliding that of the opening, as §330), so that the toughness of the two modes may
differ, as they measured for an adhesive (`Γ_I0 = 1.0`, `Γ_II0 = 5.4` kJ/m² at
the interface of XD4600 and an aluminium). The works of each mode along the path,

$$G_I = \int_0^{\delta_n} \sigma\,d\delta_n,\qquad G_{II} = \int_0^{\delta_t} \tau\,d\delta_t,$$

(their 2) fail the point when `G_I/Γ_I0 + G_II/Γ_II0 = 1` (their 3; Wang and Suo 1990):
its tractions vanish there at once, the lips then pressed by a penalty and rubbing. Each
mode unloads along the secant of its largest separation (the history: the largest
opening and the largest sliding, `|δt|` the norm of the two components), so that the
work of the path is a function of the state: `G = δc [W(κ) − ½ s(κ) (κ² − x²)]`, `W` the
integral of the trapezoid to the largest separation `κ` (over `δc`), `s` its secant, `x`
the separation now. The damage reported is `1 − (1 − d_n)(1 − d_t)`, `d` the loss of the
secant of each mode (1 once failed).

**Camacho and Ortiz (1996)** start rigid: a point stays bonded until the effective traction
reaches `σ_fr`, `√(σ² + β_τ τ²)` in tension and `√β_τ ⟨|τ| − μ |σ|⟩` in compression (their 29
and 30, which meet at `σ = 0`: pure sliding starts at `σ_fr/√β_τ`). Here the interfaces
are in the mesh from the start, and the rigid branch is a stiffness (`stiffness`, by
default `100 σ_fr/δσcr`: an opening at the onset of 1 % of `δσcr`, the work of the law
1 % above `G_c`). The tractions of the onset are kept: in the tensile case, opening, both
fall linearly with the opening `δσ` beyond that of the onset, to nothing `δσcr = 2 G_c/σ_fr`
further (their 32, 33), and back along secants (34, 35):

$$\sigma = \sigma_0\Big(1 - \frac{\delta_{\sigma 1}}{\delta_{\sigma cr}}\Big)\frac{\delta_\sigma}{\delta_{\sigma 1}},\qquad
\tau = \tau_0\Big(1 - \frac{\delta_{\sigma 1}}{\delta_{\sigma cr}}\Big)\frac{\delta_\sigma}{\delta_{\sigma 1}}\,\mathrm{sgn}(\delta_\tau),$$

`δσ1` the largest opening (their 33 reads `τ = τ0 (δσ/δσcr) sgn(δτ)`, a slip: the text,
their figure 7 and their 35 make it `τ0 (1 − δσ/δσcr)`); in the compressive case the
shear falls with the sliding to nothing at `δτcr` (their 36, 37), the lips pressed and
rubbing with the same `μ`. `sgn(δτ)` is the direction of the sliding, linear below the
sliding of the onset. Papoulia, Sam and Vavasis (2003) show that a rigid law is
continuous in time only if it keeps (encodes) the tractions of its onset, as Camacho and
Ortiz's does, and take them on the criterion between those before and after the step
where it is reached: so here, the bonded point keeping its sliding for that (the
normal separation is kept by every law). A point opened in pure tension keeps no shear
(`τ0 = 0`), whatever its sliding, and one that opened in tension keeps the shear of its
onset while it slides without opening (their traction locking): an implicit solution
whose part is held by such points alone is singular (the bar of the tests is held
sideways). `CamachoOrtiz`; by name `"camacho_ortiz"` in the mappings of the cells, its
stiffness then the penalty of the cell.

**Not implemented.** Jansson and Larsson (2001) regularize the discontinuity by a band and
couple damage to plasticity in it: a quadratic yield function of the effective tractions
(`σ̂_f`, the ratio `c` of the strengths, a parameter of compression), a damage driven by
the plastic multiplier through a polynomial fitted to the measured toughness at each
ratio of the modes (their 14, 17): the role of the bilinear law of Camanho et al. with the
criterion of Benzeggagh and Kenane (§46, §332), with more parameters and a return mapping.

*Tests* (`tests/test_cohesive_laws.py`): Yang and Thouless's law in pure modes, its peaks
and works (`10⁻⁴`), the modes apart (an opening on its plateau under a sliding); along
proportional paths of three ratios the point fails where the works of the path meet the
criterion (`2·10⁻³`), before either trapezoid ends; the secant of unloading. Camacho and
Ortiz's in tension: the peak `σ_fr`, the work `G_c (1 + δ_onset/δσcr)` (`10⁻⁴`), the line
of softening; a mixed onset on the criterion, `τ/σ` kept as it falls, the secant back; in
compression the onset at `σ_fr/√β + μ p` along a path of constant pressure, the shear then
falling to the friction `μ p`; pure sliding at `σ_fr/√β`. Both in the bar of §329,
snapping back under the control of the dissipation, its peak (0.2 %) and the work of
separation dissipated (1 %); by name, and in the configuration.
