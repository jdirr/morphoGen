# 60. Strong couplings (`homogenization.coupled`)

**Laws.** A *layout* lists the fields solved together, each a displacement `u` (its
generalized gradient: the strain `ε`, six Voigt components; its flux: the stress `σ`) or
a scalar potential (its gradient, three components; a flux vector). The generalized
gradient `Z` stacks those of the fields, the generalized flux `S` their fluxes, and each
phase has the symmetric law `S = L Z`:

* piezoelectric (`u`, electric potential `φ`, `E = −grad φ`): `σ = C ε − eᵀ E`,
  `D = e ε + κ E`, i.e. `Z = (ε, grad φ)`, `S = (σ, D)`, `L = [[C, eᵀ], [e, −κ]]` with the
  stiffness at constant field, the piezoelectric matrix `e` (3 × 6, stress–charge form)
  and the permittivity at constant strain;
* piezomagnetic (`u`, magnetic potential `ψ`, `H = −grad ψ`): the same with `q` and `μ`;
* magneto-electro-elastic (`u`, `φ`, `ψ`): `L = [[C, eᵀ, qᵀ], [e, −κ, −α], [q, −αᵀ, −μ]]`,
  with the magnetoelectric tensor `α`; a composite of a piezoelectric phase and of a
  piezomagnetic one is magnetoelectric though neither is (a product property);
* magnetoelectric (rigid phases): `L = [[κ, α], [αᵀ, μ]]`;
* thermoelectric, linearized about the mean temperature `T0`: `j = −σ (grad V + s grad
  T)` and the entropy flux `j_s = q / T0 = s j − (k / T0) grad T` (Kelvin's relation
  `Π = s T0`), i.e. `L = [[σ, σ s], [sᵀ σ, k / T0 + sᵀ σ s]]`, symmetric positive
  definite by Onsager's reciprocity.

The energy-conserving laws are symmetric but indefinite: their potentials are saddle
points of the electric enthalpy.

**Solver.** `CoupledProblem` solves the periodic fluctuations of all the fields on the
trilinear voxels of the FFT solver (§12): `K w = f` with the element matrices
`∫ Bᵀ L B` (`B`: the generalized gradients of the shape functions, eight Gauss points) by
MINRES — conjugate gradients when every block is positive — preconditioned block by
block by the inverse of a homogeneous reference medium in Fourier space (the isotropic
reference of §12 for a displacement; the mean of the extreme eigenvalues of its block
for a potential). The unknowns of each field are scaled by the square root of its
reference, so that the blocks have the same magnitude whatever the units (stiffnesses of
10¹¹ Pa beside permittivities of 10⁻⁹ F/m). The unit loadings of `Z` give the effective
law `L*`, split (`split_law`) into the tensors of the coupling and the constants derived
from them: the strain–charge matrix `d = e C⁻¹`, the permittivity at constant stress
`κ^σ = κ^ε + d eᵀ`, `g33 = d33 / κ^σ_33`, the hydrostatic coefficients `d_h = d31 + d32 +
d33` and `g_h`, the coupling factors `k33 = d33 / √(s33^E κ^σ_33)` and `k_t = e33 /
√(C33^D κ^ε_33)` (`C33^D = C33^E + e33² / κ^ε_33`); the power factor `s² σ` and the figure
of merit `ZT = s² σ T0 / k` of a thermoelectric law along each axis. A uniform change of
temperature with the thermal stresses `β = C α` and the pyroelectric coefficients of the
phases, `S = L Z − λ dT`, gives the effective `λ*` (the generalized relation of Levin).

**Exact laminates.** For layers normal to `x3`, the components of `Z` continuous across
the layers are the in-plane ones (`p`: `ε11, ε22, γ12` and the in-plane gradients), those
of `S` the normal ones (`n`: `σ33, σ23, σ31` and the normal fluxes). With the blocks of
`L` in that partition, `L*_nn = <L_nn⁻¹>⁻¹`, `L*_np = L*_nn <L_nn⁻¹ L_np>` and
`L*_pp = <L_pp − L_pn L_nn⁻¹ L_np> + <L_pn L_nn⁻¹> L*_nn <L_nn⁻¹ L_np>` (`laminate`: the
formula of Backus for any symmetric law, real or complex).

Checked: layers of every coupling against the exact laminate, to 3.5e-14 in SI units; the
solution against the dense system of a small grid; uncoupled phases against the elastic
and dielectric problems of the FFT solver; the product property of a
piezoelectric–piezomagnetic laminate; the theorem of uniform thermal strains and Levin's
relation; a uniform Seebeck coefficient, which the composite keeps whatever its
conductivities.
