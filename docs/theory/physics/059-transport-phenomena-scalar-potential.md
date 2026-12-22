# 59. Transport phenomena of a scalar potential (`homogenization.materials`, `apparent`)

Heat conduction, electrical conduction, dielectrics, magnetostatics and diffusion are one
problem: a potential `u` whose flux `q = −a grad u` is divergence-free, with the
coefficient `a` of each phase (a scalar, or a symmetric positive tensor in the axes of a
crystal),

| physics | potential `u` | flux | coefficient (`Material`) |
|---|---|---|---|
| `thermal` | temperature | heat flux `q = −k grad T` | `conductivity` |
| `electrical` | electric potential | current density `j = −σ grad V` | `electrical_conductivity` |
| `dielectric` | electric potential | electric displacement `D = −ε grad V` | `permittivity` |
| `magnetic` | magnetic scalar potential | induction `B = −μ grad ψ` | `permeability` |
| `diffusion` | concentration | flux of matter `j = −D grad c` | `diffusivity` |

(the table `TRANSPORT`). The problems of a volume element are those of §10–§12 for the
thermal case, with the coefficient of the physics: a macroscopic gradient `G` (KUBC,
periodic conditions) or flux `Q` (SUBC), the apparent tensor `a*` of `Q = −a* G` from
three loadings, the scalar property its trace over three, with the energy estimate
`<q·grad u>` and the isotropy criteria of §10. A phase whose coefficient is zero is
*inert* for that physics (an insulator in a conducting composite, an impermeable
inclusion): it is treated as a pore of that problem only — its elements are left out of a
mesh, its voxels carry no flux — while a `void` is a pore for every physics. The bounds of
Wiener, `(Σ f_i / a_i)⁻¹ ≤ a* ≤ Σ f_i a_i`, and of Hashin and Shtrikman for isotropic
phases come with each property; the normalized values, the mean tensors of RVE studies
(§13; the mean of `a*` and of its inverse per size and boundary condition) and the
window method apply to every transport tensor.

Checked: each physics gives the results of the thermal solver to the last bit for the
same coefficients (FFT and finite elements); layers under periodic conditions give the
arithmetic and harmonic means exactly; the apparent conductivities of random blocks lie
within the bounds of Hashin and Shtrikman; an insulating layer across a conductor gives
a zero flux across it and the mean along it.
