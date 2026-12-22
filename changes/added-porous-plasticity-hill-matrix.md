Porous plasticity of a Hill matrix ([theory notes](../docs/theory.md) §334): the potentials
of Gurson–Tvergaard–Needleman and of compaction take Hill's equivalent stress
(`porous_plasticity: {..., hill: {11: …, 22: …, 12: …}}`, the coefficients of
`Plasticity`), the criterion of Benzerga & Besson (2001) with `q2 = 2 / h`
(`anisotropy_factor`). Their points are updated by a closest point projection on the
plastic strain increment, `Δp` and the porosity, with its analytical Jacobian and
consistent tangent (whole: within 1e-9 of the differences of the stress), in small and
finite strains, on the CPU. The coefficients all 1 give the isotropic update within
1e-10, and a dense matrix Hill's plasticity within 1e-13. The MFront sources write them as
TFEL 5.2's `GeneralisedGursonTvergaardNeedleman` of the brick (an orthotropic behaviour,
Hill's criterion its equivalent stress), which MGIS integrates within 1e-10 of morphoGen
along triaxial paths with coalescence and nucleation, viscous, and in finite strains.
Rousselier's criterion (its vertex), kinematic hardening, the GPU and Z-mat's files refuse
a Hill matrix. The revision of the kernels compiled into `update_points` and
`update_points_finite` changes (`_KERNELS`), so that Numba's caches are compiled again.
