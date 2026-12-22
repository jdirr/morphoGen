Cells of a target conductivity: the topology optimization reaches the conductivities
asked along the axes of a cell, or its whole conductivity tensor, for anisotropic
conductors (`objective="target_conductivity"`, `target=[k_x, k_y]`; [theory
notes](../docs/theory.md) §322), from a morphology of the workspace too (in the interface,
the clusters of a Cox model gathered into paths along x). The targets are checked
against the bounds of two-phase conductors of Lurie & Cherkaev and Murat & Tartar
(`morphogen.optimization.conductivity_bounds`): a target that no cell reaches at the
volume fraction is told. The conductivities of a design are given along each axis with
their anisotropy; the objective is in the tab Topology optimization of the interface.
