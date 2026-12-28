The behaviour of thermoplastic polymers, viscoelastic and viscoplastic
(`Material(thermoplastic=...)`, `morphogen.homogenization.thermoplastics`; [theory
notes](../docs/theory.md) §376), after Nguyen et al. (2016): Maxwell branches in volume and
in shear, yield stresses of their own in tension and in compression, a flow that depends
on the pressure and on the rate, a kinematic hardening. It works in small and finite
strains, at a material point, by finite elements and on voxels. Two published sets
describe laser-sintered polyamide 12 along its layers' normal and across it
(`pa12_vertical`, `pa12_horizontal`; Wu et al. 2023). `identify_references` finds its
parameters by their names, and `Thermoplastic.uniaxial` runs a tension or a compression
in about a millisecond.
