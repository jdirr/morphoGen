The `units` written among the `materials` of an architecture ([parts](../docs/structures.md)) are those
of its materials: `materials: {units: GPa, 0: void, 1: epoxy}` was read in pascals, or in the units of
the `material` around it. The units nearest to the values count: those of the materials, else those of
the architecture, else those of the material that has it. The heat capacities of an architecture
(`thermal: true`) are found in the `libraries` that its materials name too.
