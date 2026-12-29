The thermal resistance of the joint between two different cells
(`morphogen.optimization.cell_joint`; [theory notes](../docs/theory.md) §417). Two cells optimized
apart can miss each other and insulate together. `CellOptimization` now takes voxels held solid or
void (`held_solid`, `held_void`), with all its methods: designed around the same frame
(`cell_frame`), the two cells keep their conductivities and the joints lose 3 %.
