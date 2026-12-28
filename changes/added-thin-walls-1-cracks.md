Cracks measured in the tomography of a thin wall (`morphogen.analysis`; [theory
notes](../docs/theory.md) §360; [the page of
measures](../docs/measures.md#cracks-found-in-the-tomography-of-a-wall)). `register_wall` lays the
toolpath of a wall on its scan, `straighten_wall` samples the wall in its own frame
(`StraightenedWall`: its faces, its thickness, the flat sheet of its middle), and `find_cracks`
finds the cracks of the sheet, narrower than a voxel, with their lengths, angles and
openings (`CrackMap`); `false_cracks` counts what noise alone would give,
`openings_through` and `crack_limits` follow the cracks through the thickness. The map gives
its density, the model `cracks` fitted to it (`CrackMap.model`) and the stiffness left to
the wall (`CrackMap.stiffness`, §361): the cracks as they lie, through the wall or inside it,
by the FFT solver, extrapolated to cracks without width.
