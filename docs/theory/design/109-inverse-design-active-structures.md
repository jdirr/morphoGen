# 109. Inverse design of active structures (`optimization.morphing`)

Where to put two materials that expand differently with a stimulus — or one of them and
voids — in a structure, so that it takes target shapes when it is stimulated: at
equilibrium, or at chosen times while the stimulus diffuses into it. Materials that
absorb a species or heat at different rates fold a printed structure one way and then
another (the fourth dimension of 4D printing: Tibbits 2014; Mao et al. 2015, sequential
folding by polymers of different glass transitions; Maute et al. 2015, level sets of
printed active composites; Hamel et al. 2019, layouts of active voxels found by
evolutionary search; Geiss et al. 2019, density and level-set designs in large
deformations).

**Design.** A box of voxels (trilinear hexahedra, the mechanics of §108), held by
supports on some faces; the density `ρ_e ∈ [0, 1]` of a voxel is its share of the
material 1, interpolated between the two solids (SIMP, Bendsøe & Sigmund 1999; three
phases: Sigmund & Torquato 1997): the elasticity `C(ρ) = C_0 + ρ^p (C_1 − C_0)`, the
eigenstrain per unit of the stimulus `a(ρ) = a_0 + ρ^q (a_1 − a_0)`, and when the stimulus
diffuses its capacity and conductivity linearly. With voids (`void=True`), a second
density `ρ_s`, that of the solid, scales the element by `ε + (1 − ε) ρ_s^p`. The design
variables are filtered by the linear hat of radius `r` voxels, cut at the faces of the
box (`hat_filter`, rows normalized; Bruns & Tortorelli 2001), projected (Heaviside of
threshold 0.5 whose sharpness doubles from 1 every `continuation` iterations or when the
design settles, up to `projection`; Wang, Lazarov & Sigmund 2011), extruded along an
axis when asked, and updated by the method of moving asymptotes (§18) under the volume
constraints `mean(ρ) ≤ V_1` (with voids: `mean(ρ ρ_s) ≤ V_1`, `mean(ρ_s) ≤ V_s`).

**Objective.** Targets are displacements of points (the nodes nearest to them) at output
times, `J = Σ_k w_k Σ_i (x_k,i − v_k,i)² / Σ_k w_k Σ_i v_k,i²` (1 for a structure that
does not move). `bending_target(κ)` gives the deflections `−κ s² / 2` of the line of
nodes in the middle of the section of a strip clamped at `s = 0`.

**States and adjoints.** At equilibrium the stimulus rises by `Δθ` everywhere: `K(ρ) x =
f(ρ)`, `f = Σ_e F_e(ρ) a_e(ρ) Δθ` with `F_e = V B̄ᵀ C(ρ_e)`; with `K λ = ∂J/∂x`, `dJ/dρ_e =
λ_e · (∂f_e/∂ρ_e − ∂K_e/∂ρ_e x_e)`. In time, the stimulus `θ` diffuses from faces held at
values (the finite volumes of §108, implicit Euler: `A_n θ^n = B_n θ^(n−1) + b_n`, `A_n = V
C / dt_n + K_D`, `B_n = V C / dt_n`, `b_n` the loads of the faces held) and the
displacement follows it at each output time, `K x_k = f(θ^(n_k))`. The adjoint of the
displacements `K λ_k = ∂J/∂x_k` loads that of the stimulus, `r_(n_k) = Σ_e λ_k,e · F_e a_e`,
which runs backwards from `μ_(N+1) = 0`, `A_n μ_n = r_n + B_(n+1) μ_(n+1)`; and `dJ/dρ_e`
gains `−Σ_n μ_n^T (∂A_n/∂ρ_e θ^n − ∂B_n/∂ρ_e θ^(n−1) − ∂b_n/∂ρ_e)`: the capacity, `μ_e V
ΔC (θ^n_e − θ^(n−1)_e) / dt_n`; the harmonic conductances `g = 2 P_i P_j / (P_i + P_j)`
of the faces of the voxel, `(∂g/∂ρ_e)(μ_i − μ_j)(θ_i − θ_j)` with `∂g/∂P_i = 2 P_j² /
(P_i + P_j)²`; those of the faces of the box that it touches, `(∂l_e/∂ρ_e) μ_e (θ_e −
θ_held)`. One factorization of `K` serves the states and the adjoints, one of `A_n` per
length of step the diffusion and its adjoint. `verify` solves the black-and-white layout
(densities above 0.5) with `ThermoChemoElastic`, its voids true pores.

Checked (`tests/test_morphing.py`): the derivatives against central differences (steps
of 1e-6) within 1e-6 of the largest, at equilibrium (thermal and chemical stimuli, a
design extruded along y with `q = 2`, voids) and in time (a face held at a value and
another at a function of time; outputs at 0 and later); the displacements of a random
layout of the two materials are those of `ThermoChemoElastic` to 1e-12, at equilibrium
and while the species diffuses; a strip clamped at one end (24 × 1 × 6 voxels), an active
material expanding in a passive one: from uniform densities the layout for the
deflections of the strip whose upper sixth is active (0.556 of the curvature of the
bilayer of equal halves, by Timoshenko) puts the active material in the upper half and
reaches them within 5 %, and so does its black-and-white layout solved by the coupled
solver (the problem has many solutions on so few voxels through the thickness: thinner
layers near the clamp, columns near the free end); two materials taking up a species
from both faces of a strip (24 × 1 × 8), one fast that swells little (`D = 1`, `β =
5·10⁻⁴`), one slow that swells more (`D = 0.02`, `β = 1.5·10⁻³`): for the tip displacements
of the strip whose upper half is the fast material, down at `t = 2` and up at `t = 100`,
the layout found from uniform densities puts the fast material on top and reaches both
within 3 %, its black-and-white layout within 10 % (slow test).
