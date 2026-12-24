The frame of beams of a lattice that has lost its struts across a plane of its cell (`random_lattice`
with `removal_fraction` or a low `coordination`) has a stiffness exactly zero for the strains that
nothing holds, a modulus zero for a stress that it does not bear and no compliance (NaN). A
realization with `frame_stiffness: true`, `morphogen frame-stiffness` and the tool Stiffness of the
frame of beams stopped by `Singular matrix`, or gave moduli, ratios, energies, axial forces and
softening coefficients read in the inverse of round-off. The softening along an axis whose stress is
not borne is an error that names the axis; a lattice without any strut left, one that says so.

A lattice left with chains of struts along one axis turns about it at no energy. Its moduli were 1e10 or
more, or it stopped by an error on mechanisms that it does not have; they are now those of its chains.
Its motions (`frame_nonaffinity`) are the least among these rotations, and the axial forces of its beams
no longer depend on them. Its buckling loads (`buckling`, `bloch_buckling` for a wave across the chain,
`post_bifurcation`) were often those of the rotation itself, round-off; they are those of the chain held
in its mean displacement, for a plane zigzag those of the plane frame. Each of several chains in
the same cell is held in this way (`Frame`, `SpaceFrame`).
