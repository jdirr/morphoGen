# 138. Micromagnetics of microstructures: magnetic domains and their evolution in a field (`homogenization.micromagnetics`)

**The energy.** A ferromagnetic phase has a saturation magnetization `Ms`, an exchange
stiffness `A` and a magnetocrystalline anisotropy `K1`, uniaxial along the third axis of
the crystal frame of each grain or cubic along its three axes. Its magnetization `M = Ms
m`, `|m| = 1`, takes the states of least energy (Brown 1963; Aharoni 1996)

    E = ∫ [A |∇m|² + f_K(m) − μ0 Ms m·H_a − (μ0/2) Ms m·H_d] dV,

`f_K = K1 (1 − (m·u)²)` (uniaxial, `u` the easy axis) or `K1 (m1²m2² + m2²m3² + m3²m1²)`
(cubic, in the axes of the crystal), `H_a` the applied field and `H_d` the demagnetizing
field, which the magnetization itself makes: `curl H_d = 0`, `div(H_d + M) = 0`. Its
lengths are the exchange length `l_ex = sqrt(2A / μ0 Ms²)` and the width of Bloch's wall
`δ = sqrt(A / K1)`; the voxels must be finer than both.

**The voxels.** On the voxels of a periodic cell the exchange is the discrete Laplacian
`(2 / μ0 Ms) Σ_faces A_f (m_j − m_i) / h²`, `A_f` the harmonic mean of the stiffnesses of
the two voxels of a face, zero where one of them is not magnetic and a fraction
`coupling` of it between two grains (the exchange through their boundary). The
demagnetizing field is the projection of the magnetization on the gradients, in Fourier
space

    Ĥ_d(k) = −k (k·M̂(k)) / |k|²   (k ≠ 0),    H̄_d = −N ⟨M⟩,

the operator of Moulinec and Suquet's magnetostatics, symmetric, its energy `(μ0/2) Σ_k
|k·M̂|² / |k|²` positive; its mean that of the specimen, `N` its demagnetizing tensor
(zero for an infinite medium or a long rod along the field, `1/3` for a sphere, `diag(0,
0, 1)` for a thin film normal to z). The effective field `H_eff = −(1 / μ0 Ms) δE/δm` is
their sum with the anisotropy field (`(2K1 / μ0 Ms) (m·u) u`, uniaxial) and the applied
field.

**Relaxation and dynamics.** The Landau-Lifshitz-Gilbert equation

    dm/dt = −γ0 / (1 + α²) [m × H_eff + α m × (m × H_eff)]

is integrated by adaptive steps of Bogacki and Shampine (third order, the error estimate of
the embedded second order kept below a tolerance on `m`, `m` normalized after each step):
the precession and the damping of the domains in time. Its damping alone, `dm/dτ = (m ×
H_eff) × m`, is the steepest descent of the energy on the sphere; the steps of Barzilai and
Borwein (alternately `s·s / s·y` and `s·y / y·y`, `s` the change of `m` and `y` that of the
gradient) and the update of Exl et al. (2014)

    m ← [(1 − τ² |m × H|² / 4) m + τ (m × H) × m] / (1 + τ² |m × H|² / 4),

which keeps `|m| = 1`, relax the domains to a state of least energy until the torque `|m ×
H_eff|` is a tolerance of `Ms`. A hysteresis loop relaxes the domains at each field from
those of the field before: the magnetization along the field, its remanence `M_r` (at zero
field on the descending branch) and its coercive field `H_c` (where the magnetization along
the field vanishes).

**Thermal fluctuations.** At a temperature `T`, the effective field of each voxel has a
thermal part (Brown 1963): `H_th = η sqrt(2 α k_B T / (γ0 μ0 Ms V Δt))`, `η` a normal
vector independent from voxel to voxel and from step to step, `V` the volume of the voxel
— the fluctuations that the damping `α` dissipates. The stochastic equation is
integrated by the scheme of Heun (the same `H_th` in the predictor and the corrector,
`m` normalized after each step), which converges to Stratonovich's calculus, whose
equilibrium is Boltzmann's distribution `exp(−E / k_B T)` (García-Palacios & Lázaro
1998). The steps `Δt` turn `m` by 0.01 in the largest initial field and by 0.05 (rms) by
the fluctuations: the weak error of the scheme, of the order of `Δt`, is then near half a
percent of the averages. Without the magnetostatic interaction of the voxels (`dipolar`
false: the mean field of the specimen alone), voxels without exchange are independent
macrospins.

**Magnetostriction.** A magnetostrictive phase strains freely with its magnetization; in
the axes of its crystal, `α` the direction cosines of `m` (Becker & Döring 1939;
Chikazumi 1997),

    ε*_ii = (3/2) λ100 (α_i² − 1/3),   ε*_ij = (3/2) λ111 α_i α_j  (i ≠ j),

`λ100` and `λ111` the strains along [100] and [111] of a crystal magnetized along them
(one `λs` for isotropic magnetostriction: `ε* = (3/2) λs (m ⊗ m − I/3)`, no change of
volume). The strain of a state is the mean of the free strains of the voxels, turned to
the axes of the sample: exact for a cell of uniform elasticity, whose mean stress
vanishes whatever the incompatibility of the free strains, an estimate for grains of
anisotropic elasticity. Saturated along `d`, a crystal strains along it by `(3/2) λ100
(Σ α_i⁴ − 1/3) + 3 λ111 Σ_{i<j} α_i² α_j²`, and the polynomials of degree four averaged
over random orientations give a polycrystal `λs = (2 λ100 + 3 λ111) / 5`; demagnetized,
its domains in all the directions of its easy axes leave no strain. Along a loop, the
strain along the field draws the butterfly of magnetostriction. A uniform applied stress
`σ` adds the energy `−σ : ε*(m)` and its field `(1 / μ0 Ms) ∂(σ : ε*)/∂m`, in the axes of
the crystal `(3 / μ0 Ms) [λ111 σ·α + (λ100 − λ111) diag(σ) α]`: under a uniaxial stress
along `s`, isotropic magnetostriction is the uniaxial anisotropy `K = (3/2) λs σ` along
`s` (the Villari effect: easy for `λs σ > 0`). Without more, the free strains of the
voxels are free of each other.

*Their interaction.* With a homogeneous isotropic elasticity `C` (`elasticity`), the free
strains of the domains interact by the stresses of their incompatibility (Khachaturyan's
microelasticity, 1983): the strain `ε = ε̄ + sym ∇u` balances `div C : (ε − ε*) = 0` with
`⟨σ⟩ = σ_a` (`ε̄ = ⟨ε*⟩ + C⁻¹ : σ_a`), solved in one step in Fourier space, `û = −i
K⁻¹ (σ̂* · k)`, `σ* = C : ε*`, `K = μ |k|² I + (λ + μ) k ⊗ k` the acoustic tensor,
`K⁻¹ = [I − (λ + μ)/(λ + 2μ) k̂ ⊗ k̂] / μ |k|²` (on a grid of even size, the Nyquist
component of a wave vector that has another one is set to zero: its conjugate reads it
with the other sign; the waves of Nyquist components alone are kept). The Gibbs energy
`½ ∫ σ : C⁻¹ : σ − V σ_a : ε̄` is the least over the compatible strains, and its
derivative against the free strain of a voxel is `−σ` there: the field of the stress
field, `(1 / μ0 Ms) σ(x) : ∂ε*/∂m`, the applied stress included. Domains of free strains
compatible across their walls (`[ε*] = sym(a ⊗ n)`, `n` the normal to the wall) leave no
stress: the 90° walls of a cubic magnet on {110} planes; across other planes, the
stresses of constrained layers.

**First-order reversal curves.** From the saturation, the domains relax down the
descending branch on a regular grid of fields `H_k` (step `ΔH`); from the domains at each
of them, the reversal field `H_r`, they relax back up the same grid to the saturation
(`reversal_curves`: `n + n (n − 1) / 2` relaxations of `n` fields). The FORC distribution
`ρ(H_a, H_r) = −½ ∂²M/∂H_a ∂H_r` (Mayergoyz 1986; Pike, Roberts & Verosub 1999), `M` over
the saturation, is the mixed difference of the grid at the centre of each cell, `−½
(M_{k,j} − M_{k+1,j} − M_{k,j+1} + M_{k+1,j+1}) / ΔH²`, in the coordinates `H_c = (H_a −
H_r) / 2` and `H_u = (H_a + H_r) / 2`. A particle of a square loop switching at `±H_s`
puts its volume fraction in the cell of `(H_c, H_u) = (H_s, 0)`: the differences of the
grid telescope, and `Σ ρ ΔH²` is the irreversible share of the magnetization; the
interactions between the parts of a magnet shift and spread its distribution along `H_u`
and toward lower `H_c`.

**Checked** (`tests/test_micromagnetics.py`). The effective field against the derivatives
of the energy by finite differences, every term together (two phases, uniaxial and cubic,
grains, a demagnetizing tensor; `10⁻⁵`). A uniform uniaxial cell in a field at 10° and 30°
from its easy axis: the switching field of Stoner and Wohlfarth `H_K (cos^(2/3) ψ + sin^(2/3)
ψ)^(−3/2)` within a step of the loop, its remanence `cos ψ`. Two domains along a row of
voxels: two Bloch walls of the energy `4 sqrt(A K1)` each (1 %, four voxels a width `δ`),
without magnetic charge, of the profile `tanh(x / δ)` (0.03). Layers magnetized across
them: the demagnetizing field `−Ms (1 − f)` inside and `Ms f` outside, to the rounding;
with the tensor of a thin film, `−Ms` and 0. A uniform magnet tilted by 30° in a field: its
precession at `γ0 H / (1 + α²)` and its damping, `tan(θ/2)` decaying as `exp(−α γ0 H t /
(1 + α²))`, after three turns (`2 × 10⁻⁵`). Thirty grains of Nd₂Fe₁₄B of random easy axes
(the guide to the physics): decoupled (`coupling = 0`), the remanence of independent
particles of Stoner and Wohlfarth, 0.52 against 1/2, and a coercive field of 0.41 `H_K`
(0.48 for infinitely many); coupled by their exchange, the enhanced remanence of
nanocrystalline magnets (0.67) and a coercive field of a tenth of `H_K`, the reversal
nucleated at the boundaries of the grains (Kneller & Hawig 1991). At 300 K, 4096
independent macrospins: their mean magnetization along a field that of Langevin, `coth ξ
− 1/ξ` at `ξ = μ0 Ms V H / k_B T = 2` (0.05 %), and with a uniaxial anisotropy `σ = K V /
k_B T = 3` and no field, `⟨m_z²⟩` that of Boltzmann, `∫ x² e^(σx²) / ∫ e^(σx²)` (0.2 %);
the steps of Heun converge to it as their length (4 % at a fiftieth of the period of the
precession, 0.7 % at a four-hundredth). Magnetostriction: a crystal magnetized along
[100] and along [111] strains by `λ100` and `λ111` along them (`10⁻¹²`); sixty grains
turned by the rotations of the icosahedron (whose orbits are spherical designs of degree
five: they average the polynomials of degree four as the sphere does) saturated along z
strain by `(2 λ100 + 3 λ111) / 5` along z and half as much the other way across, to the
rounding; domains along ±x, ±y, ±z in equal shares leave none; under a uniaxial stress,
the field and the changes of energy of the uniaxial anisotropy `(3/2) λs σ` (`10⁻¹⁰`), a
loop at 30° switching at its field of Stoner and Wohlfarth, its strain along the field at
remanence `(3/2) λs (cos² ψ − 1/3)` (`10⁻⁴`); for cubic crystals turned at random, the
field of a stress against the derivative of its energy (`10⁻⁶`). Their interaction:
layers of domains along z and x normal to x, the stresses of constrained layers (none
across them, `−E / (1 − ν²) [(1 − ν) Δε + ν tr(Δε) I]` in their plane; to the rounding);
the same domains across walls on (101), compatible, free of stress; a uniform state free
of stress; the mean stress the applied one; the field against the derivative of the
Gibbs energy on grids of even and odd sizes (`10⁻⁶`; `4 %` off on even grids without the
treatment of the Nyquist waves). First-order reversal curves: independent uniaxial
particles of two anisotropies, the field at 10° to their axes, every point of the curves
the mean of the branches of Stoner and Wohlfarth that the particles followed (`10⁻⁷`),
their switching in the FORC distribution at their switching fields (within half a cell)
on `H_u = 0`, in the ratio of their volumes (1 %).

**The runs.** The property `hysteresis` of `homogenize` and of the configurations: the
loop of the voxel image of each realization, the phases whose material has a
`ferromagnet` magnetic and the others not, the crystal axes those of the grains of the
microstructure (`homogenization.micromagnetics`: the fields of the loop, the coupling of
the grains, the demagnetizing tensor of the specimen, `length_unit` the unit of length of
the image, that of its domain by default, `stress` a uniform applied stress). Its scalar
results (the coercive field, the remanence, the field and the magnetization of each step; with
magnetostriction, its strain along the field at saturation, at remanence and at each
step) are those of the statistics of RVE studies; the loop is written as a table (with
the six components of the strain of each step) and the domains of its steps as images.
The property `reversal_curves`: the first-order reversal curves of the same domains on the
grid of the `amplitude` and the `steps`, written as a table with their FORC distribution;
its results the coercive field and the remanence of the descending branch, the coercive
and the interaction fields of the peak of the distribution and the irreversible share of
the magnetization. Checked: the switching
field of Stoner and Wohlfarth at 30° through `homogenize` (its image in nanometres), a run
of a polycrystal of cobalt (its loop, its domains of unit norm, the results of its
remanence).
