# 316. Strain–life: Coffin, Manson and Basquin's curve and three criteria of a critical plane (`homogenization.strain_life`)

Where a cycle passes the yield, the stress criteria of §85, which judge an elastic
shakedown, no longer hold: the life is read from the strains of the cycle, and from its
stresses where cracks open. The strain–life curve sums the elastic and the plastic parts
of the strain amplitude against the reversals `2N` (Basquin 1910; Coffin 1954; Manson
1953; Morrow 1965):

$$
\varepsilon_a = \frac{\sigma'_f}{E} (2N)^b + \varepsilon'_f (2N)^c,
\qquad
\gamma_a = \frac{\tau'_f}{G} (2N)^{b_0} + \gamma'_f (2N)^{c_0},
$$

the torsion curve by default after von Mises (`τ'_f = σ'_f/sqrt(3)`,
`γ'_f = sqrt(3) ε'_f`, the same exponents, `G = E/(2(1 + ν))`; Socie & Marquis 2000). A
mean stress lowers the elastic part (Morrow: `σ'_f − σ_m`); Smith, Watson and Topper's
parameter takes the largest stress, `σ_max ε_a = σ'_f²/E (2N)^{2b} + σ'_f ε'_f (2N)^{b+c}`.
A life is the root of a sum of two decreasing powers of `2N`, found by bisection on
`log 2N` (60 halvings from 1 to 10¹⁶ reversals). The cyclic curve that the two laws imply
(`n' = b/c`, `K' = σ'_f / ε'_f^{n'}`), or one given, `ε_a = σ_a/E + (σ_a/K')^{1/n'}`,
gives the stress of an amplitude (`StrainLife.stress`).

**Fits** (`fit_strain_life`). On the failures of strain-controlled tests, as ASTM E606:
with their stress amplitudes, `log σ_a` and `log ε_pa` against `log 2N` by least squares
(`ε_pa = ε_a − σ_a/E`, the tests whose plastic part is above a thousandth of their
amplitude) and `log σ_a` against `log ε_pa` for the cyclic curve; with the strains
alone, the four constants by least squares on `log ε_a`, the exponents bounded to those
of metals (`b` in `[−0.2, −0.02]`, `c` in `[−1, −0.3]`).

**A plasticity that follows the cyclic curve** (`cyclic_plasticity`). Von Mises with four
nonlinear kinematic hardenings (Armstrong & Frederick 1966; Chaboche 1986): on stabilized
symmetric cycles the amplitude of the stress is `σ_y + Σ (C_i/D_i) tanh(D_i ε_pa)`,
fitted to `K' ε_pa^{n'}` between `ε_pa = 10⁻⁵` and `2 × 10⁻²` by non-negative least
squares on the relative error, the `D_i` the inverses of four plastic strains spread over
that range. It is the Masing behaviour of a stabilized material, without the additional
hardening that non-proportional cycles give some alloys.

**Criteria of a critical plane** (Socie & Marquis 2000), on the strains (tensor
components) and the stresses of the points along a cycle. On the plane of normal `n`:
the normal strain `ε_n = n·εn`, its half range `Δε_n/2`; the shear strain vector
`εn − ε_n n`, its engineering amplitude `γ_a` twice the radius of the smallest circle
that holds its path (§85); the largest normal stress `σ_n,max`.

| criterion | parameter | plane | against |
|---|---|---|---|
| Smith, Watson and Topper (1970) | `σ_n,max Δε_n/2` | its largest | `σ'_f²/E (2N)^{2b} + σ'_f ε'_f (2N)^{b+c}` |
| Fatemi and Socie (1988) | `γ_a (1 + k σ_n,max / σ_y)` | of the largest `γ_a` | the torsion curve |
| Brown and Miller (Kandil et al. 1982) | `γ_a + S Δε_n` | of the largest `γ_a` | `(1 + ν_e + (1 − ν_e)S) σ'_f/E (2N)^b + (1 + ν_p + (1 − ν_p)S) ε'_f (2N)^c` |

`ν_e` the elastic Poisson's ratio and `ν_p = 1/2`: Brown and Miller's right-hand side is
their parameter for a uniaxial cycle of the curve, its transverse strains those of its
elastic and plastic parts. The planes are searched as in §85 (a spiral of normals, then
grids three times finer around the best six, four times); for the criteria of the
largest shear, among the planes found within a thousandth of it (the cone of a tension),
that of the largest parameter, as for Matake's criterion. A period of the history is one
cycle (`counting="block"`); with `counting="rainflow"` the history of each plane is
counted (ASTM E1049, the period started at its largest value so that repeated periods
count whole cycles): the normal strain for Smith, Watson and Topper, the shear strain
projected on twelve directions of the plane for the others (Bannantine & Socie 1991),
with the largest normal stress and the range of the normal strain of the whole period,
and Miner's sum of the damages of the cycles gives the life, the plane that of the
largest damage (among those of the largest shear within half a per cent for Fatemi and
Socie and for Brown and Miller). In `fatigue` and `path_fatigue` the criteria of strain
read the fields `strain` and `stress` of the steps: their parameter is the equivalent,
compared with its value at their design life `cycles` (10⁶ by default), and each point
has its life; in a configuration, `criterion: fatemi_socie` with its `curve` (a mapping
of the five constants), `yield_stress`, `k`, `counting`.

*Checked.* The curve and its inverse (`1e-9`), Morrow's mean stress, the torsion curve
after von Mises, the cyclic curve; the fit with stresses finding the four constants and
the cyclic curve again (`1e-9`), with strains alone (`1e-5`), a run-out left out.
Rainflow: a sine one cycle, two small cycles inside a large one (`{2: 2, 6: 1, 20: 1}`),
a sine twice as fast two cycles. The plasticity of the cyclic curve driven at a material
point: its stabilized amplitudes within 2 % of the curve at `ε_a` = 0.002, 0.006, 0.015.
A uniaxial cycle of the curve: Smith, Watson and Topper's life `1e-4` from its curve,
the plane normal to the axis; Brown and Miller's `1e-3` from the strain–life curve. A
torsion: Fatemi and Socie without `k` the torsion curve (`1e-5`), with `k` the same
(`3e-3`, the normal stress nought on the planes of the largest shear) and shorter in a
tension. Any frame (`2e-3`). The rainflow count the block's life for a proportional
cycle (1 %) and half of it for a torsion twice as fast (2 %). A cell of two phases, one
that yields, under a cycle of strain: the lives of the points, shorter in the phase that
yields.

*Limits.* The plasticity of the cyclic curve has no additional hardening under
non-proportional cycles (Tanaka 1985; Benallal & Marquis 1987), no ratcheting beyond
Armstrong and Frederick's, and no mean stress relaxation of its own. Brown and Miller's
mean stress correction is not applied. The rainflow count of the shear projects a path of
the plane on directions: its multiaxial cycles are not counted as such (Wang & Brown
1993).
