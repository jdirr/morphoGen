Printed beads (`models.PrintedBeads`, the model `printed_beads`, and `BeadStructure`;
[theory notes](../docs/theory.md) §373): the solid that the beads of material extrusion leave,
gaps included. Beads of a width and a height, their section a rectangle with rounded
corners, lie along rasters turned from layer to layer (density or air gap, stagger) or along
infill patterns, in periodic cells or free boxes. The volume fractions of the lines and of
the grid are exact. `printing.printed_solid` gives the same solid for a toolpath or for a
file of G-code, whose bead heights it finds from what lies under each path, and their
widths from the filament pushed.
`homogenization.gaps.gap_sample` keeps, in the stiffness and the conductivity by the FFT, the
gaps beside the contacts of the beads that are thinner than the voxels, which an image alone
closes; the runs of a configuration do it by themselves. `bonded_width` and `bonded_height`
set how far touching beads fuse, beyond or short of the flats that touch, and
`PrintedBeads.with_voids` the rounding that then leaves the voids of a part.
