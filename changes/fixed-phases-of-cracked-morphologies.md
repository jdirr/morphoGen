The crack meshes (`crack_mesh`, `with_phases`), `Toughness` and the growths of cracks give
each element its own phase in the structures of three phases or more. The phase 2 and those
after it were taken for the phase 0 in the tessellations (Voronoi, Laguerre, dead leaves,
mosaics), the combinations and the hierarchies; the other structures were read in an image
of 128 voxels per edge, wrong for 3 to 4 % of the elements, next to the interfaces, and for
nearly half of them beyond the first period of a periodic box. Structures of two phases
keep their results. `phase_mesh` and `crack_mesh(conforming=True)`, which follow the
interface of the phase 1 alone, now refuse a structure of more than two phases.
