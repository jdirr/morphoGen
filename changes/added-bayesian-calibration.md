Bayesian calibration (`morphogen.behaviours.posterior`; §378; a section of [the
guide](../docs/bricks.md)): `infer_behaviour` gives the distribution of the parameters of a
behaviour of bricks given its tests, `infer` that of any model, by sequential Monte
Carlo, with priors `Uniform`, `LogUniform`, `Normal` and `LogNormal`, a noise given or
inferred, the evidence of the model and the agreement of independent runs.
