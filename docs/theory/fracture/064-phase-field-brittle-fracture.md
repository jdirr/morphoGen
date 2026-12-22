# 64. Phase field of brittle fracture (`fracture.phasefield`)

A field `d` (0: sound, 1: broken) regularizes the cracks over a length `l` (Francfort &
Marigo 1998; Bourdin, Francfort & Marigo 2000). The energy of the cell is

    E(u, d) = ∫ g(d) ψ(ε(u)) dV + ∫ G_c γ(d, grad d) dV,    g(d) = (1 − d)² + k,

with the crack density `γ = d² / (2l) + l |grad d|² / 2` (AT2: the damage grows from the
first load) or `γ = 3/8 (d / l + l |grad d|²)` (AT1: an elastic domain), whose integral
tends to the area of the cracks as `l` vanishes. In a homogeneous uniaxial extension of
modulus `M` and energy `ψ = M ε² / 2`: `d = 2ψ / (G_c / l + 2ψ)` and the peak stress
`(9/16) √(M G_c / (3l))` for AT2; no damage below `ψ = 3 G_c / (16 l)`, i.e. the stress
`√(3 M G_c / (8l))`, then `d = 1 − 3 G_c / (16 l ψ)` for AT1. The optimal profile of a
crack is `exp(−|x| / l)` (AT2) or `(1 − |x| / (2l))²` up to `2l` (AT1).

**Algorithm.** Alternate minimization at each step of a loading path, until the damage
no longer moves (`staggered_tol`; accelerated by Anderson, §302): (1) the displacement at fixed damage, the periodic
elastic problem of the voxels of §12, each voxel with its stiffness times `g` of its
damage (the macroscopic components prescribed as stresses condensed; conjugate gradients
from the last solution, preconditioned by the Fourier inverse of the reference medium
between two scalings by `1/√g` of the nodes, `g` their mean degradation: the stiffness
of a damaged cell is that of the sound one times `g`, which the reference alone ignores
— six times fewer iterations across broken voxels); (2) the damage at
fixed displacement, `(G_c / l + 2ψ⁺) d − G_c l Δd = 2ψ⁺` (AT2) on trilinear elements with
a lumped reaction term, by conjugate gradients, under the bound `d ≥ d_n` of
irreversibility imposed by a primal–dual active set — for AT1 an obstacle problem, whose
damage is exactly zero away from the cracks. The alternative `irreversibility="history"`
replaces the bound by the largest `ψ⁺` reached at each voxel (Miehe, Hofacker &
Welschinger 2010): simpler, but it widens the cracks and over-estimates their energy.
The stress is degraded as a whole, `σ = g(d) C : ε` (the hybrid formulation of Ambati,
Gerasimov & De Lorenzis 2015, linear at fixed damage), while the energy that drives the
damage is its tensile part: all of it (`split="none"`), the spectral part `λ <tr ε>₊² / 2 +
μ Σ <ε_i>₊²` (Miehe et al.) or the volumetric–deviatoric one `K <tr ε>₊² / 2 + μ dev ε
: dev ε` (Amor et al. 2009), so that compression does not break. Each phase has its
toughness; a phase without one does not break; voids carry neither stress nor cracks;
initial cracks are voxels whose nodes are held at `d = 1`.

**Discretization.** A crack one voxel wide adds the energy of its broken voxels to that
of its two half profiles: its regularized area per unit of true area is `1 + h / (2l)`
(AT2) or `1 + 3h / (8l)` (AT1), `h` the size of the voxels — the effective toughness of
the discrete model; at least two voxels per length.

Checked: the homogeneous responses of both models and of the three splits against the
closed forms above (1e-8); the profiles and the areas `1 + h / (2l)`, `1 + 3h / (8l)` of
a plane of broken voxels (0.5 %); the fracture energy of a bar with a weak voxel, `G_c
(1 + 3h / (8l))` on 40 as on 80 voxels (1 %), which the history field over-estimates by
about 20 %; no damage in compression with the splits; a periodic row of slits, which
cross their cell at 0.85 (AT1) and 0.71 (AT2) of Griffith's stress `√(E' G_c / (W tan(πa
/ W)))` (the regularized cracks are longer than the slits by a length of the order of
`l`), the regularized crack length that of the period times `1 + 3h / (8l)` within
8 %; a section of a composite of unbreakable particles, whose strength is the same on
24² and 32² voxels within 1 %.

**Finite strains** (`fracture.phasefield_finite`). For the solids that stretch much
before they break (rubbers, foams, soft tissues), the energy of the cell is that of the
deformation gradient over the reference configuration, `E(u, d) = ∫ g(d) ψ(F) dV₀ + ∫ G_c
γ(d, ∇₀d) dV₀`: the damage and its gradient are Lagrangian fields and the toughness an
energy per unit reference area (Miehe & Schänzel 2014). The phases that break are
hyperelastic (the strain energies of §61) or elastic (the energy of Hencky, `λ (tr e)² / 2 +
μ e : e` of the logarithmic strain `e`). A step is solved by the same alternate
minimization: the displacement at fixed damage by the nonlinear FFT solver of the loading
paths (§34: total Lagrangian, F-bar voxels, the nominal stress `P = g(d) ∂ψ/∂F` and its
tangent degraded as a whole, the Fourier preconditioner scaled by the degradation of the
nodes), then the damage of the driving energy of the state reached, by the damage problem
above; a step that Newton's method cannot solve is divided, and its damage starts again
from that of the last converged step. The driving energy is all of `ψ` (`none`); or the
isochoric energy and the volumetric one in expansion, `ψ⁺ = W(C̄) + U(J) [J > 1]`
(`volumetric`: a hydrostatic compression does not break); or, for the elastic phases
only, the tensile part of Hencky's energy in the principal logarithmic strains
(`spectral`). The strains and stresses of the path are the nominal ones of the loading
paths in finite strains (§33, §34), with the true ones beside them. Where a crack runs
at a fixed load, the F-bar voxels of its band are sheared far (shears of the order of one,
stretches of several across the crack): from an equilibrium where every Jacobian is above
0.99, a correction of Newton's method may turn some of them inside out, its merit growing
by three to six orders of magnitude along the full correction, and dividing the step only
replays the run of the crack. The compressible solids, which do not lock, are better solved
on fully integrated voxels (`integration="full"`): the pure shear test below breaks on
them, and stops on the F-bar ones.

Checked (`tests/test_phasefield_finite.py`): a cell of rubber (neo-Hookean) and of an
elastic solid stretched to 1.5 in uniaxial strain, the damage `2ψ / (G_c / l + 2ψ)` of
its energy and the nominal stress of the sound solid times `(1 − d)²` (1e-8), the
degraded strain energy and `G_c d² / (2l)`; in uniaxial stress, the sides contracting as
those of the sound rubber (1e-6); a hydrostatic compression to `J = 0.51`, which breaks
without a split and not with one, and a dilatation, which does; a cracked plate that
breaks at a strain of 0.1 %: the strength of the small strains within 4 % (1.3 % with 40
steps: the F-bar voxels are softer at the tip than the fully integrated ones), broken at
the same step, the same area of crack within 1 %. The pure shear test of rubbers (Rivlin
& Thomas 1953): a strip of height `H` with a crack over half its length, stretched across
it with its length held and its thickness free; the energy released per unit area of
crack is `W(λ) H`, `W` the energy of the strip stretched far from the crack, so that with
`G_c (1 + 3h / (8l)) = W(1.5) H` the crack runs at `λ = 1.5`: on 48 × 16 fully integrated
voxels it starts at 1.44 (the largest nominal stress) and has crossed the cell at 1.51,
leaving the area of the section times 1.00 `(1 + 3h / (8l))`.
