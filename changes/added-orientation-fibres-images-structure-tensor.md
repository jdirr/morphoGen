The orientation of fibres in images by the structure tensor
(`morphogen.analysis.fibre_orientation`; [theory notes](../docs/theory.md) §325; [the page
of measures](../docs/measures.md#the-orientation-of-fibres)): `structure_tensor`
(derivatives of a Gaussian, exact on linear fields at any scale, by slabs, periodic or
not, anisotropic voxels) and `fibre_orientation`, the direction of each voxel of a mask,
with the mean direction, the misalignment and its tilts in two planes, the orientation
tensors and Voigt's and Reuss's stiffness of a ply whose fibres follow the directions
(`orientation_average`, through the invariants of Advani & Tucker; a stiffness that is
not transversely isotropic refused); in `orientations`, `orientation_tensors` and
`fit_orientation`, the von Mises–Fisher, beta and girdle laws fitted to axes by maximum
likelihood; the measure `fibre_orientation` (with the median angle and the spreads of
the two tilts that Jeppesen et al. 2021 report). Against wavy long fibres of known
directions and their virtual scans: a clean scan gives their RMS misalignment within 2 %
at a window of 0.4 to 0.6 fibre radius; noise inflates it and the window deflates it.
