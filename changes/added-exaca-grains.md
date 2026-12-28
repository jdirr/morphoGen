The grain structures of printed parts computed by ExaCA, read as polycrystals
(`morphogen.io.read_exaca`, `GrainVolume`; [measures](../docs/measures.md), [theory
notes](../docs/theory.md) §92): its volumes (`.vtk`, or `.vti` as the workflow Myna writes
them) with the table of their orientations. A volume gives its parts (`crop`, `trim`), its
grains with their numbers, orientations, sizes and origins (nucleated in the liquid or
not), their profile along the height, their pole figures, its horizontal sections as the
grains of an EBSD map, and the polycrystal for the solvers. Checked on the six volumes of
the dataset of Knapp, Coleman & Rolchigo (2025), of about 90 million voxels each.
