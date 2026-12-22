# 72. Thermal oxidation in a microstructure (`coupling.oxidation_field`)

The closed-loop scheme of §40 was solved in a thin film (no gradient) and through the
thickness of a plate (one dimension). In a microstructure the same scheme runs in every
voxel of an image, each phase with its constants: a polymer that oxidizes, an inert phase
that lets oxygen through (no reactive site), an impermeable one (fibres, fillers). The
five species that do not move obey `d[X]/dt = r_X` in each voxel, and oxygen diffuses
between the voxels from the exposed faces of the image: with its activity `u` (the
partial pressure at equilibrium, `[O2] = S u`, continuous across the interfaces),

    S du/dt = div(D S grad u) + r_O2,        u = p on the exposed faces,

on the finite volumes of the transient diffusion (the flux between two voxels through
the harmonic mean of their permeabilities `D S`; faces that are not exposed impermeable,
or periodic).

*Integration.* The radicals live for milliseconds and the oxidation for thousands of
hours. The system is integrated by TR-BDF2 (Bank et al. 1985): a trapezoidal stage over
`γh`, `γ = 2 − √2`, then the backward difference of second order to `h`, both with the
matrix `I − d h J`, `d = γ/2`; second order, L-stable, with the embedded estimate of the
error of Hosea & Shampine (1996), filtered by the same matrix, for the steps (their
errors relative to `rtol |y|` plus an absolute tolerance per species: the radicals are
at 1e-10 to 1e-7 mol/l). Each Newton iteration eliminates the five local species voxel
by voxel (Gauss's elimination of their 5 × 5 blocks, on all the voxels at once), which
leaves one symmetric system for the oxygen of all the voxels,

    (diag(V S s) + d h K) δu = b,

`K` the conductances of the faces and `s` the local Schur complements, solved by
conjugate gradients (a sparse factorization for small images). The cost of a step grows
as the number of voxels, in one, two or three dimensions: about 150 steps for 400 hours,
5 s on 16³ voxels and 34 s on 32³.

Checked (`tests/test_oxidation_field.py`): one voxel of a nanometre (oxygen at
equilibrium) against the thin film: every species within 6e-4 over 400 hours, in 89
steps; a plate of 3 mm against the profile of the method of lines (241 nodes through its
half): 3.8 % of the amides of the surface on 120 voxels and 1.0 % on 240 (second order;
the oxidized layer is 104 µm thick: 104.1 for 103.7), the two faces alike to round-off; a
block uniform across the diffusion: the plate in each voxel (1e-15); impermeable fibres
along the diffusion: the matrix between them oxidizes as the plate (4e-6), since they
take no oxygen and bar none of its way; an impermeable layer across the diffusion: behind
it the polymer makes the amides of the oxygen it was stored with and no more (5e-3
mol/l), and oxidizes more before it; an inert skin: no amide in it, and more oxidation
behind it than under the same depth of polymer, which consumes the oxygen; a cube
exposed on its six faces: the same field along its three axes, corners more oxidized
than faces. The tool *Thermal oxidation of a morphology* of the interface gives the
fields, the mean profile from the exposed face against the plate of the polymer alone,
and the number of voxels across the oxidized layer (four at least resolve it).
