# 90. Cleavage that the slip nucleates (`homogenization.crystal`)

In body-centred cubic and hexagonal metals the stress that cleaves a crystal falls as
the crystal slips: the slip piles dislocations against obstacles, and the microcracks
start there (Parisot et al. 2004 for zinc). The planes of §87 have a constant strength
`Y₀`: a crystal that yields below it never cleaves, and one that does not yield cleaves
at `Y₀` whatever it has gone through. Aslan, Cordero, Gaubert & Forest (2011) couple the
two in the free energy of the crystal, with a term `σ_c⁰ d exp(−Θ γ_cum)` of its damage
`d` and of its cumulated slip `γ_cum = Σ_s v^s`: the threshold of the damage is `σ_c⁰
exp(−Θ γ_cum) + H d`, and the resistance of the slip systems loses `σ_c⁰ Θ d exp(−Θ
γ_cum)`.

**With the planes of §87** (`cleavage: {coupling: Θ}`). Each plane `p` softens with its
own damage `d_p`, exponentially; the energy that the planes store,

```
ψ_c = exp(−Θ γ_cum) Σ_p (Y₀ / w) (1 − exp(−w d_p)),
```

is the term of the reference for a damage that has just started (`w d_p ≪ 1`: `Y₀ d_p`),
and gives the two thresholds,

```
Y_p = ∂ψ_c/∂d_p = Y₀ exp(−w d_p) exp(−Θ γ_cum)                      (the planes: opening; s Y_p: accommodation),
r^s = τ₀ + Q Σ_r h_sr (1 − exp(−b v^r)) − Θ exp(−Θ γ_cum) Σ_p (Y₀ / w) (1 − exp(−w d_p))     (the slip systems).
```

The slip lowers the strength of every plane, broken or not, at the rate `Θ`: a plane
under the normal stress `σ_n` opens once the crystal has slipped by `γ_cum = ln(Y₀ /
σ_n) / Θ` — the slip nucleates the cleavage. In return the damage of the planes eases
the slip, by `Θ Y₀ / w` per plane broken through at most (the energy `Y₀ / w` that a
plane dissipates, §87, times `Θ`): the slip localizes where the crystal is damaged. The
cumulated slip is that of the slip systems; the twins neither lower the strength of the
planes nor are eased by their damage. A crystal whose slip systems would be left without
resistance, `Θ Σ_p Y₀ / w ≥ τ₀`, is refused, with the bound.

**Integration.** The two thresholds are those of the implicit step of §32, with their
derivatives in its Jacobian: `+Θ Y_p` (times `s` for an accommodation system) for a
system of a plane with respect to each slip; for a slip system, `−Θ` times what the
damage takes off its resistance with respect to each slip, and `+Θ Y_p` with respect to
each system of the plane `p`. The consistent tangent follows. The softening of the
planes by the slip makes the local step harder: where it is divided (§32) the tangent is
that of its last part.

**Verification** (`tests/test_slip_cleavage.py`):

| Check | Result |
|---|---|
| crystal of 100 MPa pulled along [001], planes of 600 MPa, `Θ = 8`: it slips at 245 MPa by its flow rule; its plane opens at `γ_cum = ln(Y₀/σ)/Θ = 0.111`, and from there by `σ = Y₀ exp(−w d − Θ γ_cum) + K dδ/dt`; without the coupling it slips on and never cleaves | flow rules to 10⁻⁶; the onset within two steps |
| the same pulled until its plane is half broken, then pushed: it slips at `−σ m = τ₀ − Θ exp(−Θ γ_cum) (Y₀/w)(1 − exp(−w d)) + K γ̇^{1/n}`, a resistance 9 MPa below that of the sound crystal (it yields at 226 MPa for 245) | 10⁻⁷ |
| the Jacobian of the local residual (slips and systems of the planes active together) against its finite differences | 10⁻⁶ |
| consistent tangent against finite differences, a crystal that slips and cleaves over a step; small and finite strains; warm start | 2·10⁻⁶ |
| homogeneous cells (voxels, mesh; small and finite strains) against the point, the whole strain prescribed | 10⁻⁹ |
| a coupling that would leave no resistance to the slip | refused, with the bound |

A polycrystal of iron on 8³ voxels (slip of 150 MPa that hardens by 100 MPa, planes of
800 MPa and 0.1 N/mm) yields below the strength of its planes, hardens to 648 MPa at
2.4 % and breaks across a section where the stress of a grain has come to it. With `Θ =
5` the slip of its grains weakens their planes: it breaks at 576 MPa, at 1.6 %, after
two thirds of the plastic strain. On 10³ voxels (the template
`homogenization_slip_cleavage`: planes of 0.08 N/mm): 594 MPa at 1.6 % for 682 MPa at
2.4 %.

**Limits.** One rate `Θ` for the planes of a crystal; the cumulated slip of all the slip
systems, wherever they are (no pile-up against a boundary, no length); the twins do not
count. The strength of the planes falls without bound as the crystal slips (the
reference has the same exponential). The damage field `cleavage_damage` is that of the
opening alone, `1 − exp(−w d)`. The softening is that of the crack band of §87, unless
the planes are regularized by their microdamage (§91), which the coupling then goes
with.
