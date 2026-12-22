The tortuosity factor of the pores of a voxel image, `morphogen.homogenization.
tortuosity_factor`: the effective diffusivity between two faces of an image, no flux
through the four others, by finite volumes on the voxels (fluxes through their faces
only, the harmonic mean of the diffusivities of two neighbours, the concentrations held
half a voxel outside) — the scheme and the conditions of TauFactor —, the phases at any
diffusivity, boxes for voxels, closed pores and dead ends left out; the MacMullin
number, the tortuosity factor, Bruggeman's exponent, the anisotropy and the porosity
that percolates along each axis (`Tortuosity`). Conjugate gradients and smoothed
aggregation solve it, the flux read from the energy of the field: 20 to 40 s per axis on
a volume of 16 million voxels on four cores. `bruggeman_fit` fits Bruggeman's relation,
or Archie's with a prefactor, to factors at several porosities. On the fourteen
electrodes below it gives the factors of TauFactor within 0.25 %, the rounding of the
published table.
