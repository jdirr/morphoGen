# 40. Couplings: diffusion, thermal oxidation, ageing, hygromorphs (`coupling`)

Properties that evolve with chemical ageing (Ernault,
Dirrenberger, Richaud & Fayolle 2019; Vibert, Dupont, Dirrenberger et al. 2024) and the
coupling of diffusion with mechanics (Mou, Dirrenberger & Le Duigou 2025).

**Transient diffusion** (`transient_diffusion`). The activity `u` of the mobile species
(relative humidity, oxygen pressure over its outside value) is continuous across
interfaces; a phase holds `c = S u` (`S` its solubility) and lets it through with the
permeability `P = D S`: `S ∂u/∂t = ∇·(P ∇u) − k S u` (`k` a first-order consumption).
Finite volumes on the voxels, the conductance of a face the harmonic mean of `P` over a
voxel (exact for layers in series), exposed faces held at `u` (a value or a function of
time) half a voxel from their centres, the other faces impermeable or periodic;
implicit Euler, the first interval in geometrically growing steps (the `√t` start),
sparse LU up to 4096 voxels (one factorization per length of step), Jacobi-preconditioned
conjugate gradients beyond.
Checked: a slab against Crank's series (`slab_uptake`, `slab_profile`: Crank 1975,
eq. 4.17 and 4.18), `M/M∞` within 2 % from `t = 0.002 L²/D` and the profile within
0.005; a periodic plate of 40³ voxels exposed on z equal to the line within 1e-6;
partition between phases of solubilities 1 and 5 (`c = S` at equilibrium). The
homogenized diffusivity and swelling of a microstructure are those of the thermal
problems: `Material(conductivity=D S, expansion=β)`. In configurations, a `diffusion`
section (`phases` with their diffusivities, solubilities and consumptions, `exposed`
faces, an `activity` constant or piecewise linear in time, output `times`, `fields`)
runs it on the voxel image of each realization: the uptake curve
(`<stem>_diffusion.csv`: the mean concentration, its ratio to saturation and the mean
of each phase), the concentration fields (`.vti`), the relative uptakes in the table of
results (template `diffusion`: hollow fibres in a polymer).

*With FEniCSx* (`coupling.fenicsx`, Linux or WSL): `swelling(mesh, phases, times,
exposed=...)` solves the same diffusion on a tetrahedral mesh (Lagrange elements of the
order of the mesh, `S du/dt = div(D S grad u)`, the exposed faces held at the activity,
implicit Euler with one MUMPS factorization per length of step), and at each output time
the free swelling of the sample: `div σ = 0`, `σ = C(ε − β c I)`, free of tractions, held
by 3-2-1 supports at three corners of its box; `strip_curvature` fits the deflection of
the mid-plane of a strip (positive towards its lower face). Checked (WSL): the uptake of
a slab within 2 % of Crank's; uniform saturation gives `u = β S (x − x_A)` to 1e-10 (no
stress); a strip of two layers whose upper one swells (`h1 = 0.04`, `h2 = 0.06`,
`E1/E2 = 3`, quadratic tetrahedra) bends more and more as the moisture enters from its
upper face, to Timoshenko's curvature within 0.3 % at saturation. In finite strains
(`kinematics="finite"`): `F = F_e F_s` with the swelling stretch `F_s = (1 + β c) I`
(Mou et al. use the same decomposition), Saint Venant–Kirchhoff's law of `F_e` per unit
volume of the swollen state, `P = (1 + β c) F S_e`; SNES Newton iterations, each output
reached by continuation of the concentration field (a quarter first, increments grown
by half on success, halved on failure). `arc_curvature` fits a circle to the deformed
mid-plane. Checked: a strip three times longer (`κL ≈ 1.3`) curls into an arc of
curvature within 5 % of Timoshenko's (3 % swelling strains), its end coming closer by
0.223 for a geometric shortening of the chord of 0.221; in small strains it moves by
0.019. (The Flory–Huggins chemical potential of gels is not included.)

*Oxidation stresses* (`oxidation_stresses`, FEniCSx), the method of Ernault et al. (2019),
who did it in plane strain with Abaqus: the amide profile of the diffusion-limited
oxidation of a plate (`ClosedLoopOxidation.profile`, the thin-film value at the surface)
is given to each element at its depth below the nearest exposed face; a `PropertyLaw` of
the amide concentration gives its Young's modulus and its shrinkage (`expansion`, a
strain); the free sample (3-2-1 supports, Poisson's ratio 0.37 as theirs) is solved in
linear elasticity under these eigenstrains, and its element stresses returned. Checked
(WSL): a plate 3 mm thick oxidized on both faces for 240 h at 110 °C, at its centre,
against the free symmetric laminate `σ(z) = E(z)/(1 − ν) (ε0 − ε*(z))`,
`ε0 = <E ε*>/<E>`, within 5 %: tension in the oxidized skin, compression in the core.
With an illustrative law (shrinkage 1 % and modulus 2.4 to 4 GPa over 2 mol/l of
amides; their measured correlations are figures of the paper), the skin is in tension
at 8.8 MPa after 111 h and 29.4 MPa after 240 h. The depth to the nearest face
underestimates the oxidation of corners (two faces); the behaviour is elastic, not
their elasto-plastic one.

**Thermal oxidation** (`ClosedLoopOxidation`). The closed-loop scheme of Colin and
Verdu: `POOH → 2P• + P=O + V` (k1), `P• + O2 → POO•` (k2), `POO• + PH → POOH + P•` (k3),
`P• + P•` (k4), `POO• + P•` (k5) and `POO• + POO• → inactive + γ6 P=O + O2` (k6)
terminations, the amides `P=O` tracing the oxidation, the sites `PH` consumed by the
propagation; in thick samples `∂[O2]/∂t = D ∂²[O2]/∂z² − k2[P•][O2] + k6[POO•]²` with
`[O2] = S p` on the faces (Henry). Defaults: Ernault et al.'s constants for DGEBA/IPDA
at 110 °C in air (k1 = 1e-5 s⁻¹, k2 = 1e6, k3 = 2.25, k4 = 2.5e10, k5 = 2.25e10,
k6 = 2e3 l mol⁻¹ s⁻¹, γ6 = 0.5, [PH]0 = 5.8 and [POOH]0 = 1e-3 mol/l,
S = 2.3e-7 mol l⁻¹ Pa⁻¹, D = 7.3e-13 m²/s). `thin_film` integrates the homogeneous
kinetics (Radau), `profile` the diffusion-limited oxidation of a plate (method of
lines on half the thickness, sparse Jacobian). Results: amides 0.29 and 0.87 mol/l
after 111 h and 240 h of a thin film (measured: about 0.2 and 0.7), the fastest
oxidation near 200 h, after which the sites run out (as observed); a 3 mm plate keeps
an oxidized layer of 120 to 150 µm (the depth where the amides fall to a tenth of
their value near the face; about 200 µm observed), its core below 5 % of the surface.

**Ageing laws** (`PropertyLaw`, `graded_materials`, `Hydrolysis`). Measured
correlations (Ernault et al.: the volumetric shrinkage and Young's modulus against the
amide concentration; Vibert et al.: the properties of papers against the degree of
polymerization, which fall faster below DPc ≈ 750) are piecewise linear tables of the
tracer, constant beyond. `graded_materials` bins the tracer field of each ageing phase
into classes of equal width, each a phase with the law at its middle, so that all the
solvers and exports take it; a shrinkage or swelling `ε*` is the expansion of the
graded phases under a unit change of temperature. Checked: equal stiffnesses give the
apparent expansion of the mean eigenstrain (exact). `Hydrolysis` is Ekenstam's law,
`1/DP(t) − 1/DP(0) = k t` with Arrhenius' `k`, the scissions `DP(0)/DP − 1` and the time
to a given DP (the critical one by default).

**Hygromorph plates** (`Multilayer`, `Layer`). A free multilayer, isotropic layers
(plane stress) with swelling `β_x`, `β_y` per unit concentration, moisture entering
through a face by Fick's law across the thickness (finite volumes, the activity
continuous between layers, implicit Euler), the swelling strains `β c(z, t)` as
eigenstrains: the laminate theory `[A B; B D][ε0; κ] = [N*; M*]` gives the mid-plane
strains and the curvatures `κx(t)`, `κy(t)` of the free plate, the bending sequence of
Mou et al.'s analytical model (its Föppl–von Kármán selection of cylindrical shapes at
large deflections is left to finite element models, their FEniCS simulations).
Checked: a bilayer of equal Poisson's ratios swelling uniformly equals Timoshenko's
bimetal curvature (1925) to 1e-9; the uptake of one layer equals Crank's; an active
layer swelling more along y bends the plate more along y, monotonically to the curvature
of saturation.

*Orthotropic layers and layers from microstructures.* A layer may give its plane-stress
stiffness `Q` (3 x 3, components xx, yy, xy, engineering shear) and a shear swelling
`beta_xy`: the laminate matrices `A`, `B`, `D` are then 3 x 3 and the free plate may twist
(`deformation(..., full=True)`: the shear strain and `κxy`). `Layer.from_microstructure`
takes them from a microstructure (an image or a mesh) by periodic homogenization: `Q` is
the inverse of the in-plane block of the apparent compliance, `beta` the in-plane block of
the apparent expansion (each material giving its swelling strain per unit concentration
as `expansion`), the diffusivity through the thickness the apparent conductivity across it
(each material giving its permeability `D S`) over the mean solubility of the phases: the
chain microstructure → layers → bending of a 4D-printed hygromorph. Checked: a layer of
fibres along x bends across them, as the same layer turned by 90° bends along (the
curvatures exchanged to 1e-12), and twists with fibres at 45°; a homogeneous image gives
its material back; a laminate of layers normal to the thickness gives `Q = Σ φ Q_i` and
the harmonic mean of the permeabilities across it (exact, to 1e-6).
