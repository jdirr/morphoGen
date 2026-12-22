Persistent homology of images (`morphogen.analysis.persistence`): the components,
tunnels and cavities of the sublevel sets of a field, or of the signed distance of a
phase (`persistence(image, phase=1)`: its erosions below zero, its dilations above), each
with the level at which it appears and the one at which it merges or is filled, as
persistence diagrams. The complex is that of `euler_characteristic` and `betti_numbers`
(the phase 6-connected), in planes and volumes, periodic along any axes; at every level
its Betti numbers and Euler characteristic are those of the sublevel set. Components by
a union-find, the top dimension by the same on the dual complex, the tunnels of a volume
by a reduction with clearing, in compiled kernels: a 64³ field in a second, the
diagrams of GUDHI to the last digit in about half its time. `Persistence` gives Betti and
Euler curves, landscapes, persistence images, total persistence and entropy;
`bottleneck` and `wasserstein` compare diagrams. The measure `persistence` (configuration
files, `morphogen analyze --measure persistence`, the interface) writes, per dimension,
the pairs that last longer than a voxel per unit volume, their mean and longest
lifetimes and their entropy ([measures](../docs/measures.md#persistent-homology),
[theory notes](../docs/theory.md) §312).
