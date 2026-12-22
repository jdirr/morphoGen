# 89. Cracks that close, twins that shear back and turn the lattice (`homogenization.crystal`)

Two systems of §86–87 flow in one sense: the twin, and the opening of a cleavage plane.
Under a stress that is reversed both go back, and no further than where they started:
the twins of a crystal shear back until none is left (detwinning), the opening of a
plane until the plane is closed, which then carries the pressure as the sound crystal
does (the unilateral condition). And a crystal that has twinned is another crystal: its
lattice is that of the twin.

**Cleavage planes that close.** The opening of a plane follows the sign of its normal
stress `σ_n = n·σ·n` (Aslan & Forest 2009, the damage systems of Marchal et al. 2006),

```
dδ/dt = ⟨ (|σ_n| − Y) / K_d ⟩^{n_d} sign(σ_n),        δ ≥ 0,
```

with the strength `Y = Y₀ exp(−w d)` of §87, `d` the opening and the slips of the plane
cumulated in both senses: a plane that is broken through (`Y ≈ 0`) closes under no
pressure but its viscous stress, and opens again as freely; one that is not takes the
pressure of the strength that it has left to close, and is damaged further by it, as by
its opening (the fatigue of a plane that opens and closes; no healing). Once closed (`δ
= 0`) under pressure the opening system does not flow: the strain of the plane is taken
back, and the crystal is as stiff across it as it was. Without it (`closure: false`)
the opening is a strain that stays, and the lattice alone is pressed as soon as the
strain goes down: a crystal opened by 0.6 % and brought back to −0.4 % carries −1283
MPa for −521 with the closure, the stress `E ε` of the sound crystal.

The reference closes a plane at the strength at which it opens. A crack that is not
broken through has lips that come back together as the load is taken off, under no
pressure to speak of: `closure: ρ` closes the plane at the share `ρ` of its strength,

```
dδ/dt = − ⟨ (−σ_n − ρ Y) / K_d ⟩^{n_d}        (σ_n < 0, δ > 0),
```

the opening unchanged (`ρ = 1` by default, the reference; near 0: a plane that closes
freely, at its viscous stress).

**Friction of the lips.** The reference stops the accommodation systems of a plane that
is closed and pressed (`dδ_i/dt = 0`: lips that stick whatever the shear). The stress is
then discontinuous where the normal stress of a plane changes sign — its shear stress is
released on one side, held on the other — and the equilibrium of a polycrystal with
cohesive boundaries (the template `homogenization_grain_fracture`) was not found, after
ten divisions of the step. The lips of a plane under pressure rub instead, with
Coulomb's friction,

```
dδ_i/dt = ⟨ (|n·σ·l_i| − s Y − μ ⟨−σ_n⟩) / K_d ⟩^{n_d} sign(n·σ·l_i),
```

continuous in `σ_n` (`friction: μ`, 0 by default: the lips slide freely; the reference
is the limit of a large `μ`). A plane that is not broken is as much stronger in shear
under pressure, a criterion of Coulomb for its modes II and III.

**Twins that shear back.** The second variable of a twin system is its net shear `γ^t ≥
0`, the fraction `f^t = γ^t / γ_tw` that has twinned, in place of a cumulated one; it
goes down when the resolved shear stress is reversed,

```
dγ^t/dt = ⟨ (τ^t − x^t − r^t − b τ₀ F / (F_sat − F)) / K ⟩ⁿ − ⟨ (−(τ^t − x^t) − r^t) / K ⟩ⁿ,      γ^t ≥ 0,
```

the barrier of the saturation being that of the twinning alone (twins near the
saturation shear back freely), and the hardening of the systems that of the net shears
(twins that shrink harden the crystal less). The resistance is the same both ways by
default (`twin_detwinning: false`: the twins of §86, which stay). A twin that shears
back has no twin to nucleate, only a boundary to move: magnesium sheets untwin under a
lower stress than they twin (Lou et al. 2007; Hama et al. 2016), and `twin_detwinning:
ρ` gives the way back the share `ρ` of the resistance,

```
dγ^t/dt = ⟨ (τ^t − x^t − r^t − b τ₀ F / (F_sat − F)) / K ⟩ⁿ − ⟨ (−(τ^t − x^t) − ρ r^t) / K ⟩ⁿ.
```

A crystal of magnesium pulled
along `c` to a twinned fraction of 0.47 and pushed back shears back at the same Schmid
stress, its twinned fraction `(ε − σ/E) / (m γ_tw)` there and back to 10⁻⁹, and is as it
was when none is left; without detwinning it would slip at once on its pyramidal
systems, at nearly seven times the stress.

**Integration.** A system that goes back is an active system of the implicit step of
§32 with the sign −1, whose magnitude is at most what it has at the start of the step
(the opening, the net shear). A Newton step that would take it beyond is not shortened —
several twins that came to nothing together stalled the line search, six of them in the
test below, and the step fell back on substeps, whose tangent is that of the last one:
20 % off the differences — but the system is *held* at nothing: its slip of the step is
fixed, it leaves the active set, the others are solved again, and it is released if
they leave its flow rule short of it. The Jacobian has the derivatives of the net
shears (the sign of a twin in the terms of the hardening and of the barrier), the share
`ρ` of the hardening and of the softening of a system on its way back, and those of the
friction, `μ sign_r ∂σ_n/∂γ_r`; the consistent tangent of a system that rubs has `−(sign
C : m + μ C : n⊗n)` on its right-hand side. A system held at nothing has no tangent: the
crystal is elastic across a closed plane.

**The lattice of a twin** (`twin_reorientation: F_r`). The twinned part of a crystal has
the lattice of the twin: that of the parent turned by half a turn about the normal of
the twin plane,

```
Q = 2 n ⊗ n − I,
```

and it slips and twins as that lattice does: under a tension along `c` the {10‑12} twins
of magnesium bring `c` across the load, 86.3° off, where the easy systems are no longer
loaded as they were — the stress rises once the twins have spread, the sigmoidal curve
of twinning. A point cannot hold two lattices: following the predominant twin
reorientation of Van Houtte (1978) and Tomé, Lebensohn & Kocks (1991), applied at each
integration point as the full-field models of twinning do, when the twinned
fraction `F = Σ_t f^t` of a point comes to the threshold `F_r` at the end of a step its
lattice becomes that of its predominant twin, the system of the largest fraction: its
systems are turned, `l → Q l`, `n → Q n`, with its elasticity and its thermal strain,

```
C' = K C Kᵀ,      (Q a Qᵀ) = K a   for the six components of a symmetric tensor a,
```

and its twins start again from nothing (their shear stays in the plastic strain; the
hardening variables of the slips are kept, system by system). Rotations compose, `R ← Q
R`, with eleven internal variables more: the rotation, the twin that undoes it, and the
twinned fraction that the point had when it was turned. Twins whose fractions are within
10⁻⁶ of the largest are as predominant, and the first of them turns the lattice: the
variants that the symmetry of a loading makes equal differ by their round-off from a
point to the next, and the points of a crystal must turn alike. In finite strains the
lattice is turned in the intermediate configuration, and the orientation of an element
is `g Rᵀ R_eᵀ`.

**Grain by grain** (`twin_reorientation: {threshold: A₁, growth: A₂}`). At one threshold
for every point, the lattices of a grain whose points twin alike all turn in the same
step: the whole grain is a twin when a fraction `F_r` of it has twinned. The predominant
twin reorientation of Tomé, Lebensohn & Kocks (1991) turns the grains of an aggregate so
that the volume of those turned follows the volume that has twinned; here the points of
a grain (its integration points, each with its volume) stand for the grains of the
aggregate. After each step, in each grain, with

```
V_acc = ⟨F⟩ (its twinned volume, by the shears of its twins),     V_eff (the volume of its turned points),
F_T = min(1, A₁ + A₂ V_eff / V_acc),
```

the points whose twinned fraction has grown over the step past `F_T` take the lattice of
their predominant twin, the most twinned first, while `V_eff < V_acc`: the turned volume
of a grain is its twinned volume, to a point, as long as it has points past the
threshold (the grains of the aggregate are visited at random; the most twinned points
first leaves nothing to chance). `A₂` raises the threshold as the turned volume comes to
the twinned one (0 by default: the points turn as soon as they are past `A₁`). When the
twins shear back the lattices come back by the same rule: the points whose twin has
been undone the most first, by `A₁` at least, while `V_eff > V_acc`; and a point whose
twin is undone altogether in any case. A material point is a grain of one point: its
lattice turns at `A₁`, as at a constant threshold.

**Detwinning of a turned lattice.** In the lattice of a twin the system of that twin is
`(n, −l)`: it shears the other way, and when its fraction comes to `F_r` the lattice is
turned back, `Q Q = I`: the lattice of the grain, exactly, with what is left of its twin
(the fraction that the point had when it was turned, less what was undone since) as the
shear of that system, which goes on shearing back: a point that has twinned and
untwinned is as it was. The other systems of the family are held in a turned lattice. For a twin of small shear the second undistorted
plane `K₂` is nearly normal to `K₁`, and the conjugate variant `(n', l') ≈ (l, n)`
strains the crystal as the twin does: for {10‑12} in magnesium `m : m' = −cos(4φ)/2 =
0.496` for `m : m = 1/2` (`φ` = 43.2° the angle of `K₁` and the basal plane). In the
lattice of the twin the image of the conjugate is then loaded as the detwinning is,
within 1 %: left free it took the shear, and the lattice ended as a twin of the twin,
7.4° off that of the grain, instead of the grain. The two share the twinning of the
grain as well — which of them is predominant makes no difference to the strain.

**Fields.** `twin_misorientation`: the disorientation of the lattice of a point from
that of its grain, the smallest angle of the rotations that bring the one onto the
other over the symmetries of the lattice (degrees; 0 for a lattice that has not turned);
its mean over the crystals in the curves. For a twin plane at the angle `φ` of the basal
plane, `min(2φ, 180° − 2φ)`: 86.3° for {10‑12} in magnesium (`tan φ = γ/√3`), 56.1° for
{10‑11} (`2γ/√3`), 63.2° for {11‑22} (`γ`), 34.2° for {11‑21} (`2γ`); 60° for the twins
of the cubic crystals (the boundary Σ3). `twin_reoriented`: 1 where the lattice of a
point is that of a twin (its mean over an element, over the crystals in the curves: the
turned volume). `twin_fraction` is the twinned fraction by the shears of the twins, which
a turn does not change: of a turned point, the fraction that it had when it was turned,
less that of the twin that brings its lattice back (and with those of the twins of its
new lattice). The fields of a path have the `orientation` of the lattices (Bunge angles)
where twins turn them, in small strains too: of an element whose points do not have the
same lattice, that of most of them (of the grain, unless more than half are turned).
`cleavage_opening` is the opening of the planes now, `cleavage_damage` that of the
strength as before.

**Cleavage planes of a turned lattice.** The criterion of Beremin (§88) takes the
cleavage planes of the lattice as it is at each time, where the fields have its
orientation: the basal plane of a twin of magnesium is 86° off that of its grain, nearly
along a tension that was across it.

**Verification** (`tests/test_closure_reorientation.py`):

| Check | Result |
|---|---|
| crystal pulled along [001], unloaded and pushed: the plane closes at the pressure of its softened strength, by `σ = −(Y₀ exp(−w d) + K |dδ/dt|)` at the end of each step, `d` cumulated in both senses | 10⁻⁷ |
| closed: the stress `E ε` of the sound crystal, the damage kept; pulled again: opens at the strength left, by the flow rule | 10⁻⁹; 10⁻⁷ |
| work of the cycle: `(Y₀/w)(1 − Y/Y₀)`, the elastic energy left and the viscous work | 1 % |
| broken (001) plane closed under a pressure `p`, sheared: the lips slide at `τ = μ p` (freely without friction); pulled open, the shear is released | 0.2 % of `Y₀` |
| basal plane of zinc, sound, sheared under pressure and under tension: `τ = s Y₀ exp(−w δ_i) + μ p` | 0.2 % |
| magnesium along `c`: twins there and back at Schmid's stress, `F = (ε − σ/E)/(m γ_tw)`; untwinned, no strain left | 10⁻⁹ |
| disorientations of the six twin modes at `c/a` = 1.587, 1.624, 1.856 against `min(2φ, 180° − 2φ)`; cubic twins | 10⁻⁹ degree; 60° |
| stiffness of a turned lattice against the rotation of its fourth-order tensor | 10⁻¹² |
| magnesium 8° off `c`, `F_r = 0.6`: the crystal of §86 up to the threshold; then the twin, at 86.31°, elastic under the Schmid law of its systems, its twinned fraction unchanged by the turn; pushed back: detwinning at the stress of the twinning, the lattice of the grain again when the twin has undone `F_r`, no twin left two steps later; small and finite strains | stresses within 2 % (6 % in finite strains) |
| fcc crystal sheared along one {111}⟨11‑2⟩ system and back, `F_r = 0.2`: 60°; no plastic strain left but the overshoot of the thresholds | 2.5 steps of shear |
| twins that harden, shearing back at the share 0.4 of their resistance: `τ = r + wall + K γ̇^{1/n}` there, `−τ = 0.4 r + K γ̇^{1/n}` back, `r = τ₀ + Q Σ_t (1 − exp(−b γ^t))` | 10⁻⁹ |
| cleavage plane closing at the share 0.2 of its strength: `σ = −(0.2 Y₀ exp(−w d) + K |dδ/dt|)`; closed: `E ε`; opens again at the whole strength left | 10⁻⁷; 10⁻⁹ |
| the rule of the grains on ten points of given fractions: the three most twinned turn (0.3 of the grain for 0.285 twinned), by their volumes, grain by grain; none while the turned volume is not below, nor of twins that do not grow; the threshold that grows; back: the twin undone altogether, the one undone past the threshold; the fraction left on the system that had turned the lattice | exact |
| a material point with `{threshold, growth}`: that of the constant threshold | 10⁻⁶ of the stress |
| a grain of 64 voxels (512 points), `A₁ = 0.1`: the turned volume above the twinned one by less than a point, all along the tension (a constant threshold: every point at 0.1); back: within 0.08, no lattice turned at the end | 1/512 |
| basal plane of a twinned magnesium under the criterion of Beremin: `σ cos²` of the angle of the tension to the axis `c` of the grain, then of the twin (`Q c`, 86.31° off) | 10⁻⁶ |
| consistent tangents against finite differences, small and finite strains: a plane that closes (at its strength, at a share of it), held closed, whose lips rub; twins that shear back near their saturation (at a share of their resistance), undone in the step; a turned lattice, and the step that turns it | 2·10⁻⁶ |
| warm starts (the slips of the iterate, of the step before, across a turn) | the same state to 10⁻¹¹ |
| homogeneous cells (voxels, mesh; small and finite strains) follow the material point: iron that opens, closes and rubs, magnesium whose lattice turns there and back (its points choose the same twin of two that are equal) | 2·10⁻⁵; orientation of the elements at 86.3° ± 2° |

A polycrystal of iron on 8³ voxels (the template `homogenization_crack_closure`: the
crystals of §87, a friction of 0.3) breaks at 679 MPa, a crack crossing its six grains;
pushed back, the opening of its planes goes down with the strain under less than 20
MPa, to nothing near zero strain, and at −0.2 % of strain the cell carries −438 MPa,
the stress of the sound polycrystal within 1 %. Without the closure the stress is −485
MPa as soon as the strain is back to 0.7 %, the lattice yields, and the planes break
further in shear (without friction: 154 voxels broken for 86, and a computation 2.7 times
as long). A textured magnesium on 12³ voxels (the template `homogenization_detwinning`: the
crystals of §86, their lattices turned grain by grain, `A₁ = 0.2`) flows at 63 MPa when
its grains start to twin and hardens as their lattices turn, to 93 MPa at 2 % and 134
MPa at 4 %: 43 % of its points are then turned (a mean disorientation of 37°) for a
twinned volume of 0.43, grain by grain. Brought back, it flows at −102 to −131 MPa as
its twins shear back, its twinned volume going down to 0.05 and its turned volume to
0.09. At a constant threshold of 0.5 the same polycrystal has 65 % of its points turned
at 4 % for a twinned volume of 0.47 — on 8³ voxels, from 0.30 below the twinned volume
of a grain to 0.36 above — and 55 % still turned when the strain is back to zero, for a
twinned volume of 0.11. On 8³ voxels the same polycrystal without turned lattices is
back at a twinned fraction of 0.04 under −89 MPa; at half of the resistance on the way
back (`twin_detwinning: 0.5`), under −60 MPa; without detwinning it keeps its twins and
slips at −155 MPa.

**The material point at no stress.** A crack that has closed again brings a crystal back
to its unstrained state, without stress but for the round-off of its plastic gradient.
The tolerance of the material point (§32: relative to its stress, with a floor at the
round-off of the stiffness times the strain) then asked for a zero in finite strains,
where the floor vanished with the strain: no convergence after twelve divisions of the
step. The floor is now that of the gradient `I + H`, which does not vanish with `H`.

**Limits.** A turned point is a twin altogether: the shear that its twin had left to
give, `(1 − F) γ_tw`, is not applied (the points that are not turned stand for it, grain
by grain: on the average, not point by point), and the fractions of its other variants
no longer count once its lattice has come back (their shear stays). At a constant
threshold the turned volume of a grain is not its twinned volume. The points of the
rule of the grains are integration points (eight to a voxel): the lattice of an element
may be that of some of its points only. No twin of the family of its twin in a turned
lattice, but the one that brings it back. The share of the resistance on the way back is
a constant, for a twin as for a plane; a plane is damaged by its closing as by its
opening, at any share. The friction is that of the smeared plane; the cleavage planes of
a turned lattice keep their damage, system by system. The GPU kernels and the MFront
sources do not have these systems.
