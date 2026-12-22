# 61. Viscoelasticity, hyperelasticity and damage (`homogenization.laws`)

These behaviours are integrated for all the points of a phase at once, by the seam of
the laws integrated outside the compiled kernels (§36, §57): the same code serves the
material point, the finite elements, the voxels of the FFT solver (CPU and GPU), the
bulk of the crack solvers (§51) and the identification (§53). The elastic constants of
the material are the instantaneous ones.

**Viscoelasticity.** The generalized Maxwell model: Prony series of the shear and bulk
relaxation moduli relative to the instantaneous ones, `G(t) = G0 (1 − Σ g_i (1 −
exp(−t / τ_i)))`, `K(t)` likewise. The deviatoric stress is `s = 2 G∞ e + Σ q_i`, each
branch `dq_i/dt + q_i / τ_i = 2 g_i G0 de/dt`, integrated exactly for a strain that
varies linearly over the step (Taylor, Pister & Goudreau 1970): `q_i ← exp(−x) q_i + 2
g_i G0 φ(x) Δe`, `x = Δt / τ_i`, `φ(x) = (1 − exp(−x)) / x`; the consistent tangent is
the elasticity of the moduli `G∞ + Σ g_i G0 φ(x_i)`. Thermo-rheologically simple
materials divide their times by the shift `a_T`: `log10 a_T = −C1 ΔT / (C2 + ΔT)`
(Williams, Landel & Ferry) or `ln a_T = (E_a / R)(1 / T − 1 / T_ref)` (Arrhenius). The
complex moduli of a frequency are `G*(ω) = G0 (1 − Σ g_i + Σ g_i iωτ_i / (1 + iωτ_i))`
(§62). In finite strains the law holds in the logarithmic strain space (§33); with a
hyperelasticity it is the finite linear viscoelasticity of Simo (1987): the branches
relax the isochoric and volumetric second Piola–Kirchhoff stresses of the hyperelastic
law, `Q_i ← exp(−x) Q_i + g_i φ(x) (S_iso^{n+1} − S_iso^n)`.

**Hyperelasticity** (finite strains). `W = ψ(Ī1, Ī2) + U(J)` with the isochoric
invariants `Ī1 = J^{−2/3} I1`, `Ī2 = J^{−4/3} I2` of `C = Fᵀ F`:

* neo-Hookean `μ/2 (Ī1 − 3)`;
* the polynomial of Rivlin `Σ c_ij (Ī1 − 3)^i (Ī2 − 3)^j` (`polynomial`: any `c_ij` up to
  the sixth order; shear modulus `2 (c10 + c01)`), of which Mooney–Rivlin are the forms
  of two, three, five and nine parameters (`c10`, `c01`, then `c11`, `c20`, `c02` and
  the third order: Biderman, Isihara, James–Green–Simpson) and Yeoh the powers of `Ī1`
  alone, `Σ c_i0 (Ī1 − 3)^i`;
* Arruda–Boyce, the five-term series of the eight-chain model (locking stretch `λ_m`),
  and the eight chains themselves (`eight_chain`), `ψ' = μ / (6 x) L⁻¹(x)` with the
  stretch of the chains over their locking stretch `x = √(Ī1 / 3) / λ_m` and Cohen's
  approximant `L⁻¹(x) ≈ x (3 − x²) / (1 − x²)` of the inverse Langevin function: `ψ' =
  μ/6 (3 − x²) / (1 − x²)`, which locks at `x = 1` where the series does not;
* Gent `−μ J_m / 2 ln(1 − (Ī1 − 3) / J_m)`;
* van der Waals (Kilian) `μ [−(λ_m² − 3)(ln(1 − η) + η) − ⅔ a ((Ĩ − 3)/2)^{3/2}]`, `η =
  √((Ĩ − 3) / (λ_m² − 3))`, `Ĩ = (1 − β) Ī1 + β Ī2`: `∂ψ/∂Ĩ = μ [1 / (2 (1 − η)) − a/2
  √((Ĩ − 3)/2)]`, the locking of the chains and their interaction `a`;
* Fung–Demiray `μ / (2b) (exp(b (Ī1 − 3)) − 1)` (soft tissues);
* Ogden `Σ_p μ_p / α_p (λ̄1^{α_p} + λ̄2^{α_p} + λ̄3^{α_p} − 3)` of the isochoric principal
  stretches (shear modulus `Σ μ_p α_p / 2`), in spectral form;
* Holzapfel–Gasser–Ogden: a neo-Hookean matrix and families of fibres of directions `a`,
  each of energy `k1 / (2 k2) (exp(k2 ⟨E⟩²) − 1)` of its strain `E = J^{−2/3} C : H − 1`,
  `H = κ I + (1 − 3κ) a ⊗ a` (`κ = 0`: aligned fibres, `E = Ī4 − 1`; `κ = 1/3`:
  isotropic), where it is positive: the fibres carry no compression. `∂E/∂C = J^{−2/3} (H
  − (C : H) / 3 C⁻¹)`, and the tangent adds `ψ'' ∂E/∂C ⊗ ∂E/∂C + ψ' ∂²E/∂C²`;
* Saint-Venant–Kirchhoff.

Volumetric energies: `K/2 (J − 1)²`, `K/2 (ln J)²` or `K/4 (J² − 1 − 2 ln J)`. Two
compressible laws have no split and take their Poisson's ratio from the bulk modulus,
`β = ν / (1 − 2ν)`, `K = μ (2/3 + 2β)`: Blatz–Ko, `W = μ f / 2 [I1 − 3 + (J^{−2β} − 1) /
β] + μ (1 − f) / 2 [I2 / J² − 3 + (J^{2β} − 1) / β]` (`f = 0`, `ν = 1/4`: their foamed
rubber, `μ/2 (I2/I3 + 2 √I3 − 5)`), and the hyperfoam of Ogden, Hill and Storåkers, `Σ_p
2 μ_p / α_p² [λ1^{α_p} + λ2^{α_p} + λ3^{α_p} − 3 + (J^{−α_p β} − 1) / β]` (shear modulus
`Σ μ_p`). The law returns `S = 2 ∂W/∂C` and the symmetric tangent `4 ∂²W/∂C²` in closed
form, which the points turn into the first Piola–Kirchhoff stress and `∂P/∂F`.

*Softening of Mullins* (`mullins: [r, m, β]`; Ogden & Roxburgh 1999). The isochoric
stress of any of these laws is multiplied by `η = 1 − erf((W_m − W̃) / (m + β W_m)) / r`,
`W̃` the isochoric energy and `W_m` the largest it has had: 1 on the virgin curve, down
to `1 − 1/r` on the way back, and the virgin curve again beyond `W_m`. The tangent adds
`∂η/∂E ⊗`: `η C_iso + 2 exp(−x²) / (r √π (m + β W_m)) S_iso ⊗ S_iso` while unloading,
symmetric.

*Tests of rubbers* (`Hyperelasticity.law().nominal_stress`). For an incompressible solid
of energy `ψ(I1, I2)`, with `ψ1`, `ψ2` its derivatives: uniaxial tension `P = 2 (λ − λ⁻²)
(ψ1 + ψ2 / λ)`, equibiaxial `2 (λ − λ⁻⁵)(ψ1 + λ² ψ2)`, planar (pure shear) `2 (λ −
λ⁻³)(ψ1 + ψ2)`, simple shear `τ = 2 γ (ψ1 + ψ2)`; for Ogden `Σ μ_p (λ^{α_p − 1} − λ^{c
α_p − 1})` with `c = −1/2`, `−2` and `−1`, and in shear `Σ μ_p (t^{α_p} − t^{−α_p}) / (t +
1/t)`, `t − 1/t = γ`. With its bulk modulus the law is solved for the lateral stretches
that cancel the lateral stresses (Newton on its tangent). `fit_hyperelasticity` fits the
parameters of a law to such tests by least squares on the stresses (or on their ratios
to the measures): one linear solve for the polynomials, which are linear in their
coefficients; Levenberg–Marquardt-type iterations for the others.

**Damage.** `σ = (1 − d) C : ε`, the damage a function of the largest equivalent strain
`κ` reached: the energy norm `√(ε : C : ε / E)`, Mazars' `√(Σ <ε_i>₊²)` or the modified
von Mises strain of de Vree et al. (1995) with the ratio of the compressive to the
tensile strength. Softening: linear, `d = κ_u (κ − κ_0) / (κ (κ_u − κ_0))`, or
exponential, `d = 1 − (κ_0 / κ) exp(−(κ − κ_0) / (κ_f − κ_0))`. A local softening law
dissipates in a band one element wide, hence less and less as the mesh is refined; given
the fracture energy `G_f` and the size `h` of the elements, the ultimate strain is set so
that the band dissipates `G_f` per unit area (the crack band of Bažant & Oh 1983): `κ_u =
2 G_f / (σ_0 h)` (linear), `κ_f = κ_0 / 2 + G_f / (σ_0 h)` (exponential), `σ_0 = E κ_0`.
The dissipation is that of a band in uniaxial stress; a band whose lateral strains are
prevented dissipates `(1 − ν) / ((1 + ν)(1 − 2ν))` times more. A viscosity delays the
damage, `d_v ← (d_v + d Δt / η) / (1 + Δt / η)`, which keeps the incremental problems
well posed through the snap-backs of softening microstructures; the volumetric split of
Amor et al. (2009) keeps the bulk stiffness of a closed crack. The consistent tangent
`(1 − d) C − d'(κ) (C : ε) ⊗ ∂κ/∂ε` is not symmetric (but for the energy norm). The
nonlocal alternative is the micromorphic damage of §50.

Checked: the relaxation of a point against its Prony series to 3e-12, the harmonic
regime against the complex moduli, the relaxation of viscoelastic layers by FFT and by
finite elements against the exact laminate to 1e-11; the stresses of the hyperelastic
laws against the derivatives of their energies and the tangents against finite
differences (14 laws, the three volumetric energies), the uniaxial tensions of
incompressible rubbers against their closed forms to 5e-5 (ten laws, a bulk modulus of
1e6 shear moduli) and their four tests with a bulk modulus of 1e7 to 2e-4; the foam of
Blatz and Ko in tension, `P = μ (λ^{−1/2} − λ⁻³)` with the lateral stretch `λ^{−1/4}`
(1e-8), and a hyperfoam without lateral contraction, `Σ 2 μ_p / α_p (λ^{α_p − 1} − 1/λ)`
(1e-9); fibres of Holzapfel along the tension, `μ (λ − λ⁻²) + 2 k1 λ (λ² − 1) exp(k2 (λ²
− 1)²)` (1e-3 with a bulk modulus of 1e6), no stress from them in compression nor across
them; a cycle of Mullins against `η` times the virgin curve (1e-5) and its tangent
against finite differences; the parameters of the ten laws recovered from their own
stresses in three tests (1e-5); the softening curves and the dissipation of a damaged bar, 0.1106, 0.1107 and
0.1108 for three sizes of voxels (crack band); the identification of a Prony series
from a relaxation curve.
