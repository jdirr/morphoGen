An image of one voxel through its box (`shape: [256, 256, 1]`) has the resolution of its pixels: the
functions of its phases (`level_set`, `phase_level_set`) are clipped to four of them, and a hierarchy
shows the levels that they resolve. The thickness of the box counted as that of a voxel: for 24 × 24
pixels, the function of a strand of 19 wires took 5 s (and asked for 9 GB of memory in another box),
that of Cox spheres 3 s, that of a hierarchical lattice 20 s for 16 × 16; each now takes 0.1 s or less.
The band is never longer than the box (a grid of three voxels or fewer along a side).
