Designs of units: the topology optimization of a cell whose variables are the units of
a microstructure, each kept or removed whole, so that the design stays made of them: the
particles of Boolean or Cox models and packings, the fibres of networks (the chain of
segments of a curved fibre at once), the struts of lattices, the grains of tessellations
(`morphogen.optimization.UnitOptimization`, `UnitDesign`, `UnitSet`, `unit_coverage`,
`fibre_chains`; [theory notes](../docs/theory.md) §323). The voxels are covered by the union
of the units present (an independent thinning of them), or by the sum of the grains,
with exact derivatives; the partly covered voxels conduct as the cube of their coverage,
checked against finer grids; the design is a morphology of the same kind (the spheres
and segments kept, the tessellation with the grains kept in phase 1). A target above the
conductivities of all the units is told (removing units only lowers them). In
configuration files, `start` (a morphology, also the initial densities of a design of
voxels) and `design: units`; `morphogen optimize` tells the units kept. In the tab
Topology optimization of the interface, the choice *Design* for the morphologies of
units, whose items have the trait `units`, a 3D view of the designs in space, and the
warnings of an optimization (targets out of reach) under its progress.
