# 91. Cleavage planes regularized by their microdamage (`homogenization.crystal`)

The crack band of §87 dissipates the fracture energy of a plane in one element: its
softening is that of the size of the elements, and a crack is one element wide, along a
path that the grid chooses with the crystal. Aslan & Forest (2009) give the damage of
the planes a length instead. A field follows the damage `d` of a point, its
*microdamage* `χd`, and the free energy of the crystal has the terms `½ H d² + ½ χH (d −
χd)² + ½ A |∇χd|²`: the threshold of the damage takes off what the damage is ahead of
its microdamage, and the microdamage follows the damage over the length `ℓ = √(A / χH)`,

```
Y = Y₀ + H d + χH (d − χd),            χd − ℓ² Δχd = d,
```

with a softening modulus `H < 0` and a micromorphic modulus `χH > |H|`: at a fixed
microdamage a point hardens, and it softens as its microdamage follows it — over a band
whose width is that of the model, not of the grid.

**The law of the planes** (`cleavage: {regularization: {modulus: χH, length: ℓ}}`, with
their linear `softening` `w`: `H = −w Y₀`). The planes of a point have one threshold, as
in the reference, for the damage `d` of them all (the sum of the cumulated slips of
their opening and accommodation systems),

```
Y = Y₀ (e^{−Θ γ_cum} − w d) + χH (d − χd)        (opening; s Y: accommodation),
```

down to nothing (a floor of 10⁻⁶ Y₀): planes that harden alike at a fixed microdamage,
none against the others, so that the step of a point has one solution. The first term
has the coupling with the slip of §90 (`Θ = 0` without it). A modulus `χH ≤ w Y₀` is
refused. A material point (`simulate_point`) has no gradient: its microdamage is its
damage, and its planes soften linearly, `Y₀ (1 − w d)`.

**The band of a plane that breaks.** A bar normal to a plane, pulled to the stress `σ`
past the strength: with `s = Y₀ − σ`, `r = |H| / χH`, `ω = √(r / (1 − r)) / ℓ` and `θ = π
− atan √(r / (1 − r))`, the damage and its microdamage are

```
d(x) = s/|H| + β cos ωx,   χd(x) = s/|H| + (1 − r) β cos ωx      (|x| < b/2),      β = ω ℓ s / (|H| sin θ),
d = 0,                     χd(x) = (s / χH) e^{−(|x| − b/2)/ℓ}    (beyond),
```

over the width `b = 2θ / ω`, which the stress does not change: `2θ √((1 − r)/r)`
lengths, 7.1 for `r = 1/3`. The band opens by `∫ d = s (b + 2ℓ) / |H|`: the bar softens
linearly, `ε = σ/E + (Y₀ − σ)(b + 2ℓ) / (|H| L)`, and the work that breaks it is the
fracture energy of the planes,

```
G_c = Y₀² (b + 2ℓ) / (2 |H|).
```

As the stress comes to nothing the damage of the middle of the band is `(Y₀/|H|) (1 + 1/√(1
− r))`, ahead of its microdamage by `(Y₀/χH) / √(1 − r)`. These relations are inverted for
`cleavage: {energy: G_c, regularization: {width: b, ratio: r}}` (`r = 1/3` by default:
`microdamage_parameters`, `microdamage_band`): the planes are given their fracture energy
and the width of their band, some elements, and no size of elements.

**The equation of the microdamage, and the alternate scheme.** The solvers of the
loading paths (§32) solve the equilibrium of a step at a fixed microdamage — a problem
of hardening points —, then the microdamage of the damage reached, and again until it
settles: its largest change below `10⁻³ / w`, in 200 passes at most (`nonlinear:
{microdamage: {tolerance: 1e-3, passes: 200}}`; beyond, the step is kept and the
microdamage goes on with the next one: a crack that runs across the cell at a fixed
loading takes some passes per element that it crosses). The source of the equation is the mean damage of each element,
and its points share its microdamage. On voxel images the equation is solved in Fourier
space with the seven-point Laplacian of the grid (a positive microdamage, which keeps
the integral of the damage; it spreads through the voxels of the other phases and of the
pores); on meshes, by finite elements of the order of the mesh, periodic with the cell
and with no flux through its other boundaries. Crystals of the same length share one
field. Where planes break, the stresses of a cell fall within one correction of
Newton's iteration, and its residuals with them: the merits of the line search keep the
largest scales of the iterates of the step, the condensation of the macroscopic unknowns
is computed again after a correction that brought little, and a cell cut through keeps
10⁻³ of the largest scales of the path to compare its residuals with.

**Acceleration** (`microdamage: {acceleration: true}`, the default). The alternate
scheme is a fixed-point iteration `χd ← T(χd)`, `T` the microdamage of the damage of an
equilibrium: slow where a band softens (its residual `T(χd) − χd` falls by 0.5 to 0.85
a pass in a bar, 0.97 ahead of a crack), and one that takes off where a crack starts to
run. Three devices, after the accelerated staggered scheme of Storvik et al. (2021) for
the phase field:

* *the updates*. Where the residual has fallen over two passes, Anderson's acceleration
  of depth one (Anderson 1965; Walker & Ni 2011; the class of §302) — the secant extrapolation of the last
  two updates, `χd ← T_k − γ (T_k − T_{k−1})` with `γ = ⟨Δf, f_k⟩ / ⟨Δf, Δf⟩` for the
  residuals `f` of the elements weighted by their volumes —, within ten residuals of
  the plain update; where it has grown over three passes (no fixed point close by: a
  crack runs), a relaxation of the update, `χd ← χd + 1.6 f`; the plain update
  otherwise, and after a pass that has broken planes through (another fixed point). No
  plane is broken through where the microdamage of an equilibrium had been extrapolated
  beyond that of the damage reached: it was ahead of the damage;
* *the equilibria*. Between two updates an equilibrium is solved to a tenth of the last
  change of the microdamage over `1/w` (10⁻² at most), by one correction at least: the
  damage of an equilibrium is known to about the error of its residual, which the next
  update takes over. The last equilibrium of a step is solved to the tolerance of
  Newton's iteration;
* *the macroscopic unknowns*. Their condensation (§32) is kept from a pass to the next
  — its block computed again with the tangents as they are, which costs no solution —
  and solved again, loosely, after a correction that brought little or none.

`acceleration: false` gives the plain scheme: every equilibrium solved to the tolerance,
the microdamage updated as it is (the condensation is kept from a pass to the next
either way: it changes the cost of an equilibrium, not its solution).

**Planes broken through.** A plane without strength that opens on has a damage that
runs ahead of its microdamage: at a fixed microdamage it would take its strength back,
and the microdamage that followed its opening would take the strength of its
neighbours, a band that widens as the crack opens. After each equilibrium the planes
that have come to nothing are therefore *broken through*, for good: those that end the
equilibrium without strength, for its microdamage or for the one that follows (nothing:
what the tolerance of the microdamage resolves of a strength, `χH · tol / w`), and those
that have opened with a damage further ahead of the microdamage than the middle of the
band as it breaks — planes that a crack forces open in the element beside those that it
has broken, which the microdamage of one element does not follow. A plane broken through
keeps no strength, whatever it opens, and the microdamage keeps the damage that it had:
what it opens since is the opening of a crack. The field `cleavage_damage` of these
planes is the share of their strength that the damage and the microdamage have taken,
`w d − χH (d − χd) / Y₀` between 0 and 1, and 1 where they are broken through;
`cleavage_microdamage` is the microdamage.

**Verification** (`tests/test_microdamage.py`):

| Check | Result |
|---|---|
| closed form of the band: `χd − ℓ² χd″ = d`, `Y = σ` in the band and above it beyond, `∫ d = s (b + 2ℓ)/|H|`; the parameters back from `G_c`, `b` and `r` | 10⁻⁶; 10⁻¹² |
| a crystal strained along [001] at a prescribed microdamage: the opening of its plane `(C₁₁ ε − Y₀ + χH χd) / (C₁₁ + H + χH + K/Δt)`, its stress; a point alone; two planes that open alike, `((C₁₁ + C₁₂) ε − Y₀ + χH χd) / (C₁₁ + C₁₂ + 2 (H + χH) + K/Δt)` | 10⁻¹⁰ |
| a plane broken through: no strength whatever it opens; the other planes of its point, with the damage that it had | 10⁻⁹ |
| consistent tangent against finite differences: a crystal that slips, with the coupling of §90, and whose planes open; small and finite strains | 2·10⁻⁶ |
| a material point: `Y₀ (1 − w d)` down to nothing; planes that soften faster than the crystal unloads | exact; refused |
| the equation of the microdamage for the damage of a slab against its closed form (`ℓ` of 2.2 voxels): voxels; linear and quadratic tetrahedra; the integral of the damage | 0.9 %; 0.9 % and 0.3 % of the damage; 10⁻¹⁰ |
| a bar of 64 voxels (band of 16) pulled to twice the strain that breaks it, 48 steps: softening branch; damage and microdamage of the band half-way; voxels that open; work against `G_c` | 0.4 %; 0.5 %; 16; −0.11 % |
| the same broken through: stress left; the microdamage and the planes broken through as the crack opens | below 10⁻⁴ Y₀; unchanged |
| grids of 32, 64 and 128 voxels (8, 16 and 32 across the band; microdamage settled to `10⁻⁴ / w`): work against `G_c` | −1.3 %, −0.30 %, −0.07 % |
| the bar on meshes of linear tetrahedra, 32 and 64 slabs: work against `G_c` | +8.0 %, +1.9 % |
| the updates of the microdamage for maps with a known fixed point: a contraction of one rate (the third update lands on the fixed point); a rate of 0.99 (ten residuals past the plain update); a residual that grows (relaxed after three passes) | 10⁻¹³; exact; exact |
| the bar with the plain scheme, the accelerated one, and the plain one settled ten times closer: equilibria; work against `G_c`; largest difference of the stresses of the first two | 379, 181, 639; +0.02 %, −0.11 %, −0.31 %; 0.2 % of the strength |
| a step whose passes are spent (two a step) | kept, and counted (`microdamage_unsettled`) |
| homogeneous cells (voxels, mesh; small and finite strains) against the point | 2·10⁻⁴ |
| the loading paths of the extended finite elements | refused, before the first step |

The work comes to `G_c` at the second order of the size of the voxels. With the plain
scheme the microdamage lags the damage by its tolerance at every step, and the work of
the bar of 64 voxels is 0.36 % above its settled value at the default tolerance; with
the accelerated one, 0.10 % above, in 346 equilibria for 588 (95 steps). On meshes the
elements that a band crosses side by side have each their microdamage, and break one
after the other: the work is above `G_c`, by less as the mesh is refined (+0.6 % with
128 slabs; +3.6 % and +1.0 % with quadratic tetrahedra of 32 and 64 slabs, whose steps
are divided as the bar is cut).

A columnar polycrystal of iron on 32 × 32 voxels (the template
`homogenization_cleavage_band`: planes of 500 MPa and 0.05 N/mm, a band of five voxels)
is elastic up to 510 MPa, then a crack crosses its grains within a step, in a band that
winds a little from grain to grain: 190 equilibria for the path, no step divided, and a
work of 1.7 times the fracture energy times the section of the cell. The path takes 25
s, for 49 s with the plain scheme (210 equilibria, each solved to the tolerance: the
same peak and the same work to 0.2 %), and a third of its linear iterations: the crack
still crosses the cell at a row of voxels a pass, which the acceleration does not
change — it shortens what comes before and after, and makes each pass cheaper.

**Limits.** One modulus and one length for the planes of a crystal; the planes of a
point have one threshold: a point broken on a plane is broken on the others of its
family, and the band of a crack carries no tension along it. On voxels the microdamage
crosses the pores and the other phases. The rules that break the planes through are
those of this implementation, not of the reference, whose band widens as the crack
opens. A crack that runs across the cell is followed pass by pass: some equilibria per
element crossed. The band has to be resolved: eight elements across it for a work
within 1 % on voxels, more on meshes. The crystals with planes are integrated on the
CPU; the extended finite elements have no solver of the microdamage.
