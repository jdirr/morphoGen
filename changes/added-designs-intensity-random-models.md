Designs of the intensity of random models: the retention field of an independent
thinning of the units of a model (particles, fibres, struts, grains), its values at the
nodes of a periodic grid, designed for the properties of several realizations of the
model at once (`morphogen.optimization.IntensityOptimization`, `IntensityDesign`;
[theory notes](../docs/theory.md) §324). Every unit is kept by the projection of the
designs of units with a threshold of its own, uniform, instead of 1/2: soft at first (the
mean coverage of the thinned realizations), sharp at last (the realizations thinned);
exact derivatives; the realizations that it never saw are checked
(`IntensityDesign.validate`). The design is a random model, the new model `thinned` (the
units of a model kept with the probability of a field at their centres: for Poisson
germs, an inhomogeneous Boolean model), which draws the realizations that trained it from
the same seeds and new ones at will. In configuration files (`design: intensity`,
`model`, `realizations`, `controls`, `validation`; the model designed written for
`morphogen generate`) and in the interface (*the intensity of its model*, for the
realizations of a model of units). `UnitSet.anchors` (the centres of the units);
`UnitSet.realize` records the model and seed of a realization.
