The heat of a part that grows bead by bead on a substrate, as in directed energy
deposition of a wire or a powder (`morphogen.laser.GrowingPart`, `Bead`, `straight_wall`,
`Fixture`, `MetalProperties`; [theory notes](../docs/theory.md) §365): implicit finite
volumes in enthalpy on the cells deposited so far, with properties that depend on the
temperature (`CARBON_STEEL`, the laws of EN 1993-1-2), latent heat, radiation and a
fixture. It gives the temperature histories of chosen points, the interpass
temperatures, the peak temperatures and the balance of the energy; `follow` runs a model
of metallurgy along the histories.
