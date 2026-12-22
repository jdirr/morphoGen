# 67. Flow through the pores: Darcy's permeability (`homogenization.flow`)

A fluid of viscosity `η` creeps through the pores of a rigid solid under a macroscopic
pressure gradient `G`: the Stokes problem `η Δv − grad p = G`, `div v = 0` in the pores,
`v = 0` on their walls, with `v` and the fluctuation `p` periodic. Its mean velocity over
the whole cell obeys Darcy's law, `<v> = −(k / η) G`, with the permeability tensor `k`
(a squared length), symmetric and positive. This section solves it on voxels; the finite
elements of Taylor and Hood solve it on conforming meshes, whose walls follow the
interfaces: in the plane (§120) and in space (§121).

**Method.** The lattice Boltzmann method with two relaxation times (Ginzburg 2005) on
the voxels themselves, lattice D3Q19: populations `f_i` move along the 19 velocities
`c_i` (weights 1/3, 1/18, 1/36) and relax towards the linear equilibrium of a Stokes
flow, `w_i (ρ + 3 c_i·j)` — their symmetric parts `(f_i + f_ī)/2` at the rate `1/τ⁺`,
which sets the viscosity `ν = (τ⁺ − 1/2)/3`, their antisymmetric parts at `1/τ⁻`:

    f_i(x + c_i, t + 1) = f_i − (f_i⁺ − w_i ρ)/τ⁺ − (f_i⁻ − 3 w_i c_i·j)/τ⁻ + (1 − 1/(2τ⁻)) 3 w_i c_i·g,

with the momentum `j = Σ c_i f_i + g/2` and the body force `g` (the pressure gradient).
A population that would enter a solid voxel bounces back into the node it left (no
slip). The product `Λ = (τ⁺ − 1/2)(τ⁻ − 1/2)` is kept at 3/16: the wall of a channel
along the lattice then lies exactly midway between the last fluid node and the first
solid one, and the steady solution, in the variables `j/ν`, does not depend on the
viscosity — the permeability is a property of the voxels alone, and `τ⁺ = 4` (a large
viscosity, `ν = 7/6`) shortens the march to the steady state, whose number of steps
goes as `w²/ν` for pores `w` voxels wide. The mean velocity is the mass flux of the
populations that move between two nodes of the pores, which the scheme conserves
exactly: the same through every section at the steady state, and zero where the pores
are closed (the mean of the nodal momenta is not, next to walls that the force pushes
on). Its changes between two checks decay geometrically: their ratio gives the error
left and the limit (Aitken's extrapolation), accepted when the tolerance holds at two
checks in a row. Curved walls are stairs: a few percent of error for pores ten voxels
wide.

Checked: the flow between two planes `H` voxels apart, a parabola at the nodes to 1e-9
and the permeability `H²/12 + 1/24` (the mean of the parabola at its nodes) to 1e-8, for
`τ⁺` 1 and 4; the same steady permeability of a simple cubic array of spheres for `τ⁺`
from 1 to 8 (six digits), in 1650 to 300 steps; a square duct of side `a`, `0.035144 a²`
(0.4 %); square arrays of cylinders on 48² voxels, across them against the drag of
Sangani & Acrivos (1982) at the fractions 0.2 and 0.3 (within 5 %) and along them
against Drummond & Tahir (1984), `a² (−ln c − 1.476 + 2c − c²/2)/(4c)` (1 to 2 %); simple
cubic arrays of spheres against Zick & Homsy (1982), `k = 2a²/(9cK)` with `K` = 2.810,
4.292, 7.442 and 15.4 at the fractions 0.064, 0.125, 0.216 and 0.343 (1 to 4 % on 24³ and
40³ voxels); a cavity and a slab closed across, without flow. A random medium of 48³
voxels takes 10 to 30 s for its three flows.
