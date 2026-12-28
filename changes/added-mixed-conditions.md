Mixed boundary conditions along loading paths (`NonlinearFEProblem(mesh, materials,
"mixed")`; [theory notes](../docs/theory.md) §350): on each face of the box the normal
displacement follows the macroscopic strain and the tangential one is free, so that a
specimen meshed in a box wider than itself is compressed between frictionless platens;
the rigid motions that its faces leave free are held at three nodes, each the one that
holds most firmly. Every component of such a path is a strain, its shears zero.
