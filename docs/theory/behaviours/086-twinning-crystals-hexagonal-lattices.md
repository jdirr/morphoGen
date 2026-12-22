# 86. Twinning of crystals, and hexagonal lattices (`homogenization.crystal`)

**Hexagonal lattices.** The crystal plasticity of §32 has the slip systems of hexagonal
crystals beside those of cubic ones. In the axes of the crystal — `a₁` along the first,
`c` along the third, lengths in units of `a` — a direction `[uvtw]` and the normal of a
plane `(hkil)` of Miller–Bravais indices are

```
[uvtw] = ( (u − t) − (v − t)/2 ,  (√3/2)(v − t) ,  w c/a ),
(hkil) ∝ ( h ,  (h + 2k)/√3 ,  l / (c/a) ),
```

and the systems of a family are those that the twelve rotations of the hexagonal prism
make of one of them (once each, up to the signs of the normal and of the direction):
`basal` (0001)⟨11‑20⟩ (3 systems), `prismatic` {10‑10}⟨11‑20⟩ (3), `pyramidal_a`
{10‑11}⟨11‑20⟩ (6), `pyramidal_ca` {10‑11}⟨11‑23⟩ (12) and `pyramidal2_ca`
{11‑22}⟨11‑23⟩ (6). The ratio `c_over_a` is that of the crystal (1.624 for magnesium,
1.587 for titanium, 1.856 for zinc); its elasticity is `hexagonal: [c11, c12, c13, c33,
c44]`, in the same axes.

**Twins.** A twin of plane `K₁` (normal `n`) and direction `η₁` (`l`) shears the part
of the crystal that twins by `γ_tw l ⊗ n`. The shear is the one that leaves the second
plane `K₂` undistorted: a direction `η₂` of it keeps its length, `|η₂ + γ_tw (η₂·n) l| =
|η₂|`, so that

```
γ_tw = −2 (η₂·l) / (η₂·n),
```

taken positive: its sign is the sense of `l`, a twin does not form the other way. From
the elements `K₁, η₁, η₂` of each mode (Christian & Mahajan 1995; Yoo 1981):

| Family | `K₁`, `η₁` (`η₂`) | Systems | Shear `γ_tw` (`γ = c/a`) |
|---|---|---|---|
| `twin111` (fcc) | {111}⟨11‑2⟩ (⟨112⟩) | 12 | `1/√2` |
| `twin112` (bcc) | {112}⟨‑1‑11⟩ (⟨111⟩) | 12 | `1/√2` |
| `twin1012` | {10‑12}⟨10‑1‑1⟩ (⟨10‑11⟩) | 6 | `|γ² − 3| / (√3 γ)` |
| `twin1011` | {10‑11}⟨10‑1‑2⟩ (⟨30‑32⟩) | 6 | `(4γ² − 9) / (4√3 γ)` |
| `twin1122` | {11‑22}⟨11‑2‑3⟩ (⟨22‑43⟩) | 6 | `2(γ² − 2) / (3γ)` |
| `twin1121` | {11‑21}⟨‑1‑126⟩ (⟨11‑20⟩) | 6 | `1/γ` |

The {10‑12} twin lengthens the axis `c` below `c/a = √3` (magnesium: `γ_tw = 0.129`;
titanium) and shortens it above (zinc: 0.138): the direction of its shear turns over at
`√3`, where the shear vanishes.

**Flow.** A twin system is a slip system that flows in one sense (the pseudo-slip of
Kalidindi 1998): when the fraction `f^t` of the crystal has twinned on it, it has
sheared by `γ^t = γ_tw f^t`, and its strain is `γ^t sym(l ⊗ n)` (in finite strains the
twins add `dγ^t l ⊗ n` to `dF_p F_p⁻¹`). With the resolved shear stress `τ^t`, the
hardening variables of §32 and the twinned fraction of the crystal `F = Σ_t γ^t / γ_tw^t`,

```
dγ^t/dt = ⟨ (τ^t − x^t − r^t − b τ₀ F / (F_sat − F)) / K ⟩ⁿ,      b = 10⁻³,
```

without absolute value: the sense of the twinning (under a stress that is reversed the
twins shear back, §89). The last term is a barrier
that stops the twins at the saturation `F_sat` (`twin_saturation`, 1 by default: the
whole crystal): 1 % of `τ₀` at 90 % of the saturation, `τ₀` at 99.9 %, without bound
beyond, so that the implicit step always has a solution below `F_sat` whatever the
stress (a flow that stops abruptly at `F_sat`, as in Kalidindi's model, has none in a
step that crosses it). Slip systems and twins harden each other through the interaction
matrix (their shears `v`). Unless told (`twin_reorientation`, §89), the lattice of the
twinned fraction is not turned and does not slip on its own systems: the model follows
the twins until they have consumed the crystal, not the slip of the twinned crystal
afterwards.

**Integration.** The twins are unknowns of the same implicit step as the slips (§32):
their residual has no sign to find, its Jacobian has the terms of the barrier, `−b τ₀
sat_r / φ²` between two twins (`φ = 1 − F/F_sat`, `sat_r = 1/(γ_tw^r F_sat)`), and a
slip that would exhaust the crystal is refused, which the line search of the local
iteration shortens. The consistent tangent is not symmetric. The fields of a path have
the `twin_fraction` of each element or voxel, and its curves the mean over the crystals.

**Textures.** The twins of a polycrystal depend on its texture: `texture`, a law of
directions (those of the fibres, §2: von Mises–Fisher, planar, girdle...), is that of the axis
`c` of the grains of a tessellation, each crystal turned about it by a uniform angle (a
fibre texture; `fibre_orientations`).

**Verification** (`tests/test_twinning_cleavage.py`):

| Check | Result |
|---|---|
| shears of the six modes at `c/a` = 1.587, 1.624, 1.856 against their formulas; `η₂` keeps its length | 10⁻¹² |
| numbers of systems, `n·l = 0`, the families closed under the rotations of the lattice | exact |
| {10‑12}: lengthens `c` for magnesium, shortens it for zinc | sense of every system |
| crystal strained along `c`, {10‑12} twins only: twins one way (magnesium pulled, zinc compressed), elastic the other way | `σ = E ε` to 10⁻⁹ the other way |
| the flow rule at the end of each step (stress × Schmid factor = resistance + barrier + viscous stress) | 10⁻⁶ |
| strain of the twins: `ε − σ/E = m γ_tw F` | 10⁻⁹ |
| saturation at `F_sat = 0.9`: `F` ends within 0.1 % below it, then the elastic slope | slope `E` to 0.2 % |
| fcc crystal along [001], {111}⟨11‑2⟩ twins: Schmid factors `√2/3` (4 systems, compression) and `√2/6` (8, tension): twins at half the stress in compression | ratio 2 to 1 % |
| basal slip at 45° of `c`: two systems of Schmid factor `√3/4` | flow stress to 10⁻⁶ |
| consistent tangent of a crystal that slips, twins at 98.5 % of its saturation and cleaves, against finite differences, small and finite strains | 2·10⁻⁶ |
| homogeneous cells (voxels, mesh; small and finite strains) follow the material point | 5·10⁻⁶ |
| fibre texture of von Mises–Fisher (`κ = 40`): mean of `1 − cos` of the angle of `c` to the axis | `1/κ` to 5 % |

A textured magnesium (the template `homogenization_twinning`: 20 grains on 16³ voxels,
axes `c` within some 15° of the axis 3, basal, prismatic and pyramidal slip of 10, 60
and 100 MPa, {10‑12} twins of 25 MPa) flows at 65 MPa when pulled along 3, a third of
its grains twinned at 3 % (`F = 0.39`: the twins give `m γ_tw F ≈ 2.5 %` of the 3 %),
and at 179 MPa when compressed, without twins (`F = 0.001`): the tension–compression
asymmetry of textured magnesium.

**Limits.** The lattice of the twins is turned, and slips, with `twin_reorientation`
only (§89); one saturation for the crystal, not one per family; the twins are those of
the families
listed; the GPU kernels and the MFront sources do not have them (the solvers of the CPU
only).
