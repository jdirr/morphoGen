# 88. Cleavage by the local approach: the Weibull stress of Beremin (`homogenization.beremin`)

**The criterion.** The cleavage planes of §87 follow a crack; the local approach asks
how likely one is to start. Cleavage starts at microcracks that the plastic strain
nucleates (broken carbides, grain boundaries), of random sizes: a volume `V₀` under a
stress `σ` holds one that gives way with the probability `1 − exp(−(σ/σ_u)^m)`, and a
part breaks when its weakest link does (Beremin 1983). For the stresses of the points
of a cell, of volumes `V_i`,

```
P_f = 1 − exp(−(σ_w / σ_u)^m),        σ_w = ( Σ_i ⟨σ_i⟩^m V_i / V₀ )^{1/m},
```

`σ_w` the Weibull stress, `m` the modulus of Weibull (the scatter: some 20 for a
ferritic steel), `σ_u` the scale of the cleavage stresses of the reference volume `V₀`
(a few grains: `(50 µm)³` in Beremin's work, with `σ_u` near 2600 MPa). The sum is over
the plastic zone: the points whose cumulated plastic strain has passed `plastic` (they
stay in it, whatever happens later; left out: every point counts), and the compressed
points do not count. `path_beremin` evaluates it on the fields of each step of a
loading path; a cell that has survived a Weibull stress has survived the smaller ones,
so that the probability at a time is that of the largest Weibull stress reached (an
unloading does not lower it).

**The stress that drives a point.** In Beremin's criterion it is the largest principal
stress: the points are those of a continuum, each with grains of every orientation.
Where the points are those of the grains of a polycrystal, the plane that cleaves is one
of the cleavage planes of the grain, and the stress that drives it is their largest
normal stress (`planes`: {100} for ferrite, the basal plane for zinc; those of §87, with
the orientations of the grains of the mesh or of the voxels), as in the micromechanical
models of the cleavage of bainitic steels (Mathieu et al. 2010): `max_p n_p·σ·n_p ≤ σ_I`.
Where the fields of the path have the orientation of the lattices at each time (finite
strains; twins that turn them, §89), the planes are those of the lattices as they are.

**A cell and a part.** The cell stands for a point of a part: `N` cells under the same
loading are `N` times as many links, `σ_w` multiplied by `N^{1/m}` — `V₀/N` in place of
`V₀` (`volume`). In a configuration, `homogenization: {beremin: {modulus: 22, scale:
1550, volume: 1.25e-10, planes: cube, plastic: 1e-4}}` adds the curves
`beremin_weibull` and `beremin_probability` to those of the path (quantities of the RVE
studies too) and writes the field `beremin_stress`, the stress that drives each point
at the time of the largest Weibull stress.

**Verification** (`tests/test_beremin.py`):

| Check | Result |
|---|---|
| largest principal stress against the eigenvalues of the tensors | 10⁻¹² |
| normal stress of {100} and of the basal plane of crystals turned by 0, 30, 45 and 70° under a tension: `max(cos², sin²)` and `cos²` of it; {111} along [001]: a third | 10⁻¹² |
| the normal stress of a plane below the largest principal stress; unchanged when the sample and the crystal turn together | random states |
| uniform stress: `σ_w = σ (V/V₀)^{1/m}`; two regions; compressed points and points outside the plastic zone left out; a modulus of 60 without overflow | 10⁻¹² |
| the weakest link: the survival of two volumes is the product of theirs; 63.2 % at `σ_w = σ_u` | 10⁻¹² |
| homogeneous cell pulled, unloaded and pulled again: `σ_w = σ (V/V₀)^{1/m}` once it has yielded, zero before; the probability does not fall when it unloads | 10⁻⁹ |
| crystals at 45°: half the Weibull stress of the principal stress | 10⁻⁹ |
| in a configuration: the curves, the field (the Weibull stress of the field written is that of the curve), the planes below the principal stress | 10⁻⁵ |

The template `homogenization_beremin` (a ferritic polycrystal of 20 grains on 12³
voxels, slip of 250 MPa, pulled to 3 %; the cell a point of a gauge of 10⁶ cells) has a
Weibull stress twice its tensile stress (1630 MPa for 810 MPa at 3 %: the 8·10⁶
reference volumes of the gauge, and the heterogeneity of the stresses of the grains)
and a probability of failure that rises from 10⁻⁴ at 1 % to a half at 2.2 % and 0.95
at 3 %.

**Limits.** A criterion on the fields of a path that it does not change: no crack, no
redistribution (the cleavage planes of §87 for that); the two parameters `m` and `σ_u`
are those of a material and a temperature, to identify on notched bars; the original
criterion has a correction of the stress by the plastic strain, which is not included.
