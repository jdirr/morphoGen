# 310. The tortuosity factor of the pores of a voxel image, and fourteen battery electrodes (`homogenization.tortuosity`, `validation.battery_electrodes`)

**Definitions.** A species diffuses through the phases of an image, each with its
diffusivity relative to the free medium (`D0 = 1`; zero for a phase it cannot cross). With
the concentration held at 1 on one face of the image and at 0 on the opposite face, and no
flux through the four others, the steady flux `J` gives the effective diffusivity along the
normal of these faces, `D_eff / D0 = J L / (A ΔC)`, `L` the length and `A` the section of the
image, and the three numbers in use: the MacMullin number `N_M = D0 / D_eff` (the formation
factor of rocks, §232), the tortuosity factor `τ = ε N_M` with `ε` the porosity, and the
exponent `p` of Bruggeman's relation `D_eff = ε^p D0`, `τ = ε^(1 − p)`; Archie's law with a
prefactor, `τ = γ ε^(1 − α)`, generalizes it (`bruggeman_fit`). The same numbers hold for the
ionic conductivity of an electrolyte in the pores.

**Scheme** (`tortuosity_factor`): finite volumes on the voxels, the concentration constant
over each; two voxels that share a face exchange `g (c_i − c_j)` with the conductance `g =
(h_b h_c / h_a) 2 D_i D_j / (D_i + D_j)` (the harmonic mean of their diffusivities, zero if
either is zero, `h_a` the voxel's edge along the normal of the face); voxels that share only
an edge or a corner exchange nothing; the fixed concentrations hold on the outer faces of the
first and last layers, half a voxel from their centres. These are the scheme and the
conditions of TauFactor (Cooper et al. 2016). Trilinear voxels (the periodic FFT solver,
§12) let the flux through the edges and corners that pores share, and give lower factors on
pores a voxel or two wide. The voxels that conduct but are not joined by faces to both faces
of an axis carry no flux along it and are left out of its problem. The symmetric system is
solved by conjugate gradients preconditioned by smoothed aggregation, one hierarchy per axis.

**The flux from the energy.** With `A` the matrix of the free voxels, `b` the loads of the
fixed faces and `g_in` the conductances to them, the energy `W(x) = xᵀ A x − 2 bᵀ x + Σ g_in`
equals `J ΔC` at the solution `x*` and exceeds it by `‖x − x*‖²_A` at an iterate `x`: an upper
bound of the flux whose relative error is of the order of the square of the residual, where
the flux summed over a face is of the order of the residual itself.

**The smoothing of the prolongators** weighs `4 / (3 ρ)`, `ρ` the spectral radius of
`D⁻¹ A`. Lanczos's estimate of it took 60 s of the 75 of a hierarchy of 8 million unknowns;
Gershgorin's bound, the largest row sum of `|D⁻¹ A|`, takes none (`SmoothedAggregation(...,
radius="bound")`). On the first level of a conduction on voxels, whose graph is bipartite,
the bound is 2 and the radius close to it; on the coarser levels the bound is a little above
the radius, and the cycles take a few more iterations (20 for 15). The default remains the
estimate.

**Checks.** The factor is exact on a uniform medium (`τ = 1`), on layers in series and in
parallel and on straight channels; on the fourteen electrodes below it gives TauFactor's
values of the pores and carbon-binder together within 0.25 %, the rounding of the published
table.

**The electrodes** (`validation.battery_electrodes`, the [case study](../../case_electrodes.md)):
seven NMC532 cathodes and seven graphite anodes, calendered or not, imaged by X-ray
tomography (398 and 126 nm voxels) and completed with a carbon-binder domain generated in
their pores, published by NLR (formerly NREL); Usseglio-Viretta et al. (2018) measured their
through-plane tortuosity factors by impedance on symmetric cells with a blocking
electrolyte and computed them on the same volumes. Five of the 28 volumes store the
through-plane axis along the columns of their stacks, the others along the pages: only the
through-plane axis gives TauFactor's values for all fourteen, which settles each volume's
orientation, and `read_volume` turns them so that `z` is through-plane. The carbon-binder,
impermeable, multiplies the factors of the pores by 1.11 to 1.86, the corrective factors the
paper found; its morphology moves them by another 6 to 21 %. Against the measurements, in the
terms of V&V 20, the computed factors agree with three electrodes and miss the others both
ways: the uncalendered graphites are measured 1.5 to 1.8 times as tortuous, the thinnest
cathode a quarter less. The resolution (a grid convergence index of 6 % for the first NMC
electrode, 18 % for a graphite one), the wetting of the electrodes, the heterogeneity of a
coating of 4 cm² that a volume of 32 to 100 µm does not sample, and the porosities that
turned the measurements into factors (not given in the paper) are left as the candidate
causes, which the comparison cannot separate.

References: D. A. G. Bruggeman (1935), Ann. Phys. 416, 636; E. A. MacMullin, G. A. Muccini
(1956), AIChE J. 2, 393; S. J. Cooper, A. Bertei, P. R. Shearing, J. A. Kilner, N. P.
Brandon (2016), TauFactor, SoftwareX 5, 203; F. L. E. Usseglio-Viretta et al. (2018),
J. Electrochem. Soc. 165, A3403.
