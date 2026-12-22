# 87. Cleavage of crystals; cracks through the grains and between them (`homogenization.crystal`, `fracture.periodic`)

**Damage systems.** A crystal cleaves on crystallographic planes: {100} in body-centred
cubic metals, the basal plane in zinc. Following Marchal, Forest, Rémy & Duvinage (2006)
and Aslan & Forest (2009), the crack of a plane of normal `n` is a strain of the crystal,

```
ε^d = δ n ⊗ n + Σ_i δ_i sym(n ⊗ l_i),
```

an opening `δ` and slips `δ_i` along directions `l_i` of the plane (the accommodation
systems, modes II and III): systems of the crystal beside its slip systems, with the
Schmid tensors `n ⊗ n` and `sym(n ⊗ l_i)`. They flow as slip systems,

```
dδ/dt   = ⟨ (n·σ·n − Y) / K_d ⟩^{n_d},                          (opening; under pressure: §89)
dδ_i/dt = ⟨ (|n·σ·l_i| − s Y) / K_d ⟩^{n_d} sign(n·σ·l_i),      (accommodation)
```

with a strength that falls as the plane opens and slips,

```
Y = Y₀ exp(−w d),      d = δ + Σ_i |δ_i|,
```

`s` (`shear`) the ratio of the strength of the accommodation systems to that of the
opening: a plane opens at the normal stress `Y₀` (`strength`), and its shear stresses
are released as it softens. The softening is exponential (the reference has `Y = Y₀ + H
d`, `H < 0`): no threshold to cross at `Y = 0`, and the residual strength of a broken
plane is its viscous stress. Under pressure the plane closes, and then carries the
pressure (§89; without `closure` its opening stays, and the lattice alone is pressed).

**Planes.** `cube` {100} (3 planes, accommodation along the two ⟨010⟩ of each),
`dodecahedral` {110} (6; ⟨001⟩ and ⟨1‑10⟩), `octahedral` {111} (4; the three ⟨1‑10⟩),
`basal` (0001) (1; the three ⟨11‑20⟩) and `prismatic` {10‑10} (3; ⟨11‑20⟩ and ⟨0001⟩):
the directions of a plane are those of the lattice, so that the planes of a family are
equivalent.

**Fracture energy.** A plane that breaks dissipates `∫ Y dd = Y₀ / w` per unit volume.
In a model without internal length the opening localizes in one layer of elements, of
thickness `h`: the energy dissipated per unit area of crack is `h Y₀ / w`, and

```
w = Y₀ h / G_c
```

makes it the fracture energy `G_c` of the planes, whatever the size of the elements
(the crack band of Bažant & Oh 1983; `energy` and `length` in place of `softening`).
The state of a point must follow its strain: the opening `δ` of a point held at a strain
releases the stress `(n⊗n):C:(n⊗n) δ`, and the strength must fall more slowly,

```
w Y₀ < (n⊗n) : C : (n⊗n),        i.e.   h < C_nn G_c / Y₀²,
```

and likewise for the accommodation systems (`s w Y₀ < sym(n⊗l):C:sym(n⊗l)`): a
material whose planes soften faster is refused, with the bound. A cell longer than `E
G_c / Y₀²` snaps back when the crack crosses it; the viscosity of the systems (`K`, `n`)
lets the steps through, as that of the interfaces of §84.

**Slip and cleavage.** The systems of the planes are unknowns of the implicit step of
§32 with the slips and the twins; the Jacobian has the softening, `+ w Y` between the
systems of a plane, and the tangent is not symmetric. The cumulated plastic strain `p`
counts the slips and the twins only. A crystal that flows below `Y₀` never opens its
planes (slip shields cleavage); hardened up to `Y₀` it cleaves, and unloads its slip
systems. The fields of a path have the `cleavage_opening` (the opening strain of the
planes of a point) and the `cleavage_damage`, `1 − Y/Y₀` of its most damaged plane; its
curves their means.

**Through the grains or between them.** With the cohesive boundaries of §84 (`interfaces:
{faces: grains}`), a polycrystal has both: boundaries that debond at their strength,
with their fracture energy, and grains that cleave on their planes, each with its
orientation. The crack takes the weaker path: along the boundaries (intergranular
fracture, the grains whole) or through the grains from plane to plane (transgranular
fracture), as in the cells of Musienko & Cailletaud (2009); twinning and cleavage
compete inside the grains of zinc coatings (Parisot et al. 2004).

**Verification** (`tests/test_twinning_cleavage.py`):

| Check | Result |
|---|---|
| numbers of planes and systems, openings along the normals, directions in the planes and spanning them | exact |
| crystal pulled along [001], {100} planes: elastic to `Y₀`, then `σ = Y₀ exp(−w δ) + K dδ/dt` at the end of each step | 10⁻⁷ |
| work that breaks the crystal | `Y₀/w` to 2 % |
| unloading: elastic, the opening kept; loading again: flow at the softened strength; compression: no opening | slope `E` to 10⁻⁸ |
| plane at 30° of the tension: opens at `Y₀/cos²30°`, then no stress (accommodation, `shear` 1 and 4) | peak within 5 % below (steps), end < 2 % |
| slip of 100 MPa below planes of 600 MPa: no opening; hardened by 400 MPa: cleaves at 600 MPa | peak within 5 % |
| planes that soften faster than the crystal unloads | refused, with the bound |
| crack band: a bar of one crystal with a weaker layer of voxels, 8 and 12 voxels long: the layer breaks alone, the work is `G_c` | 3 % |
| consistent tangent, homogeneous cells | see §86 |

A polycrystal of iron on 12³ voxels (the template `homogenization_cleavage`: slip of 300
MPa, planes of 500 MPa and 0.05 N/mm) is elastic to 635 MPa, the strength of its best
oriented planes over `cos²` of their angle to the load, then a crack crosses its eight
grains: 188 voxels broken for a section of 144, the stress falling to 80 MPa (bridges
between planes that do not meet), and a work of 3.6 times `G_c` times the section. The
template `homogenization_grain_fracture` (the same crystals meshed grain by grain, with
cohesive boundaries of 300 MPa and 0.5 N/mm) breaks along its boundaries: a debonded
area of 1.44 for a section of 1, no damage of the cleavage planes, and a work of 0.75,
the fracture energy of the boundaries times that area within 4 % (the rest is the
viscosity of the planes and the plastic strain of the grains); with boundaries of 3000
MPa no boundary debonds and the crack cuts through the grains (the stress peaks at 633
MPa and 358 of the 1958 elements break).

**Limits.** A local softening: the path of the crack follows the voxels or the
elements, and the energy dissipated by an inclined or tortuous crack is above `G_c`
times its area (2 to 4 times in the polycrystals above; exact for a crack along a layer
of elements); elements below `C_nn G_c / Y₀²`; the
viscosity that lets a snap-back through adds its dissipation; the strength `Y₀` is a
constant unless the slip lowers it (`coupling`, §90: the slip then nucleates the
cleavage; the twins do not); the
GPU kernels and the MFront sources do not have these systems.
