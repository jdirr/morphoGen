The closed surfaces of each phase (`outputs.surface` with `phases: all`, `phase_surfaces` of
`morphogen.mesh.surface`) have no open edge, for voxels of any size. For some sizes, voxels of 0.2
or 0.16 for instance but not of 0.25 or 0.125, one body of the structure, rarely two, had open
edges along those of the box, 6 to 24 in all, where nodes that should meet were some 5e-8 of the
box apart. The bodies of a `fractal_sponge`, and others whose faces pass through the corners of
voxels, had some on these faces too, up to hundreds. Write these files again if a program refuses
such a body as a solid. The nodes move by less than 1e-7 of the box, and the volumes change by less
than 2e-7 of theirs; the default surfaces, without `phases`, are unchanged.
