# 108. Thermo-chemo-elastic couplings in time (`coupling.thermochemoelastic`)

The temperature, a diffusing species and the strains they cause evolve together in the
volume of a microstructure: three-dimensional fields at each output time.

**The problem.** In each phase (`ThermoChemoMaterial`), with the temperature `T`, the
activity `u` of the species (its concentration `c = S u`, `S` the solubility of the
phase; `u` continuous across the interfaces, as in §40) and the displacement `x`:

    C ∂T/∂t = ∇·(k ∇T) + H k_r S u
    S ∂u/∂t = ∇·(P ∇u − P u (Ω / R T) ∇σ_h) − k_r S u,    P = D S
    ∇·σ = 0,    σ = C_el : (ε − ε*),    ε* = α (T − T_ref) + β S (u − u_ref)

with the volumetric heat capacity `C`, the conductivity `k` and the diffusivity `D` (one
value, principal values along the axes or tensors), the rate `k_r` of a first-order
consumption of the species and the heat `H` released per unit of concentration
consumed, the thermal and chemical expansions `α` and `β`, the partial molar volume `Ω`
of the species and the hydrostatic stress `σ_h = tr σ / 3`. The flux of the species is
`−(D c / R T) ∇μ` for the chemical potential `μ = μ_0 + R T ln u − Ω σ_h` (stress-assisted
diffusion: Larché & Cahn 1985; Sofronis & McMeeking 1989): at equilibrium in a closed
body, `u ∝ exp(Ω σ_h / R T)`. The diffusivity and the rate follow Arrhenius' law about
the reference temperature, `D(T) = D exp(−(Q_D / R)(1/T − 1/T_ref))` (`arrhenius`),
likewise `k_r` with `Q_r`. `T_ref` is the temperature without thermal strain and `u_ref`
the activity without chemical strain (by default the initial one).

**Discretizations.** *Voxels*: `T` and `u` at the centres of the voxels (finite volumes);
the conductance of a face between two voxels is the harmonic mean of their coefficients
along its normal times its area over the spacing (exact for layers in series), a face of
the box held at a value holds it half a voxel from the centres of its voxels, the other
faces are insulated or periodic; these are the operators of §40 (`transient_diffusion`
gives the same concentrations to round-off). The drift is the exponential fitting of
Scharfetter & Gummel (1969): through a face of conductance `g`, `F_ij = g (B(−w) u_i −
B(w) u_j)` with `B(x) = x / (e^x − 1)` and `w = Ω (σ_h,j − σ_h,i) / R T` (the means of `Ω`
and `T` of the two voxels); `B(−w) = e^w B(w)`, so that the flux vanishes exactly when
`u_j / u_i = exp(w)`: the discrete equilibrium is Boltzmann's distribution of the discrete
stress, and the matrix an M-matrix whatever the drift (no oscillation). The displacement
lives at the corners of the voxels, trilinear hexahedra (§12) integrated at 2 × 2 × 2
points, each loaded by the eigenstrain of its voxel, `f_e = V B̄ᵀ C_el ε*_e` (`B̄` the mean
of the strain matrix); the stress of a voxel is `C_el (B̄ x_e − ε*_e)`. *Meshes of linear
tetrahedra*: `T`, `u` and `x` at the nodes, linear in each element; the capacities
lumped (`V_e / 4` to each node), the concentration and the eigenstrain of an element from
the mean of its nodes, the drift `−∫ P u (Ω / R T) ∇σ_h · ∇v` (Galerkin) with the
hydrostatic stress averaged at the nodes by the volumes of their elements; the faces held
hold their values at their nodes (the face listed first where two meet).

**Boundary conditions of the displacement.** Faces clamped (`x = 0`), planes of symmetry
(the normal component zero) or free. Along the periodic axes of a voxel image the nodes
of the last plane are those of the first and `x = E · X + w`, `w` periodic, with the
components of the mean strain `E` between periodic axes as unknowns of their own: the
coupling of `w` with `E` is `Σ_e V B̄ᵀ C_el` and the equation of `E` that the mean stress
is `Σ̄` (zero by default: the cell expands freely), `Σ_e V C_el (B̄ w_e + E − ε*_e) = V_box
Σ̄`, solved by the Schur complement of the factorized `K_ww` (one solve per free
component, once); or components of `E` imposed (`mean_strain`). The rigid motions that
remain (the translations, and the rotations about an axis whose two companions are not
periodic) are the combinations of these modes that vanish on the fixed degrees of
freedom (a singular value decomposition), removed by fixing as many components of the
displacement of nodes near the corners, the middles and the centre of the box, chosen by
a QR factorization with column pivoting of the modes there: statically determinate
supports, which bear no reaction to the self-equilibrated loads of the eigenstrains.

**Time.** Each interval between output times is split into `steps` steps, those of the
first interval growing geometrically (ratio 1.25) from about a ten-thousandth of it (the
`√t` start of a diffusion from a face), as in §40. Implicit Euler, or TR-BDF2 (Bank et
al. 1985; Hosea & Shampine 1996): a trapezoidal stage to `t + γ dt` and a second-order
backward difference to `t + dt`, `γ = 2 − √2`, L-stable, whose two stages solve with the
same matrix `C / τ + K`, `τ = γ dt / 2 = (1 − γ) dt / (2 − γ)`. Each stage solves the
temperature (the heat of the reaction at the last iterate), then the species (at that
temperature, in the stress of the last iterate), then, where the species feels the
stress, the displacement: a map `G` whose fixed point is the stage. Coupled one way, one
pass is exact (the displacement solved at the output times only); coupled both ways (a
reaction that heats, a drift by the stress), `z ← z + w_k (G(z) − z)` with Aitken's
dynamic relaxation `w_k = −w_(k−1) r_(k−1)·(r_k − r_(k−1)) / |r_k − r_(k−1)|²` of the
residuals `r = G(z) − z` scaled by the largest values of the fields (Irons & Tuck 1969;
Küttler & Wall 2008), to a relative change `tol`. The systems are solved for the change
of the field from the last iterate: with insulated faces and steps far longer than the
time of diffusion, `C / τ` alone fixes the uniform field, and the round-off of a solution
for the field itself would move it at every step. Fields that nothing can move (no face
held, no source, no sink, no drift) are not solved.

**Results.** The fields at the output times (the temperature, the activity, the
concentration, the displacements of all the corners of the voxels or of the nodes, the
stresses), the mean strain of the periodic axes, and the history of the mean temperature,
the uptake (the mean concentration over the box), the mean stress and the displacements
of chosen points; `curvature` fits `w = −κ s²/2 + a s + b + c y` to the deflection of the
nodes of the plane nearest to the mid-plane of a strip (positive towards its lower face,
as `strip_curvature`); `write_xdmf` writes an XDMF time series (raw binary arrays, a grid
per time) for ParaView; `beam_curvature(z, E, ε*)` is the curvature `κ = (A M* − B N*) /
(A D − B²)` of a free beam of fibres of moduli `E(z)` and eigenstrains `ε*(z)` (`A, B, D =
∫ E (1, z, z²) dz`, `N*, M* = ∫ E ε* (1, z) dz`).

Checked (`tests/test_thermochemoelastic.py`): the concentrations of `transient_diffusion`
to 1e-12 (two phases of solubilities 1 and 3, two faces held); a slab heated on both
faces against Crank's series (eq. 4.18; 24 voxels: within 8e-3 by Euler and 6e-3 by
TR-BDF2 with 40 steps per interval) and its profile (eq. 4.17, within 2e-3); in time,
against 400 steps of TR-BDF2, Euler of the first order (errors 9.5e-3, 4.8e-3 and 2.4e-3
with 10, 20 and 40 steps per interval) and TR-BDF2 of the second (7.4e-5, 1.8e-5,
4.5e-6); a body heated by 50 K, free: no
stress (1e-12 of `3 K α ΔT`) and the strain `α ΔT` to 1e-14, on voxels and meshes;
clamped on every face, `σ = −3 K α ΔT` to 1e-10; a periodic laminate of two phases free of
mean stress, its in-plane strain the mean of the expansions weighted by the biaxial
moduli `E / (1 − ν)` and its strain across that of free layers, to 1e-10, and held in its
plane the stresses `−E α ΔT / (1 − ν)` of each layer with `σ_33 = 0`; a free bilayer (`E2
/ E1 = 3`, `ν = 0`, four voxels per layer) bends within 1.5 % of Timoshenko's curvature
(the stiffness in bending of fully integrated hexahedra); a strip that a species enters
by its upper face only (twelve voxels through it) bends and unbends as the profile of
Crank's half slab, within 3 % of the curvature of the beam of that profile at six times
(2.6 % at the first, when the profile is steepest, 0.5 % at the last); an adiabatic
reaction that heats with Arrhenius' rate keeps `C (T − T_0) = H (c_0 − c)` to 1e-8 (both
schemes), and without activation `c = c_0 e^(−k t)` within 2e-5 (TR-BDF2, 100 steps); a
diffusion at 330 K with an activation of 50 kJ/mol is that at 300 K with the times
scaled by the Arrhenius factor 6.19, to 1e-13; a closed bilayer bent by its thermal
expansion draws a species of `Ω = 2·10⁻⁶ m³/mol` to its tensile parts, `u ∝ exp(Ω σ_h /
R T)` to 1e-12 of the spread of `ln u` (and to 1e-7 when the species swells by 0.02 per
unit concentration, a coupling `Ω σ / R T ≈ 1` that the relaxed fixed point reaches in
about twenty iterations, where the plain staggered iteration diverges), its content kept
to 1e-10; on a mesh, the uptake of a slab within 1 % of Crank's (sixteen elements
through it) and the content of a closed bilayer kept to 1e-10 while the stress draws it
to the tensile side; the supports of a free body bear no force (1e-10 of the loads); the
planes of symmetry; the time series (a grid per time, the arrays of their sizes).
