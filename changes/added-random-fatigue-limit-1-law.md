The random fatigue limit (`morphogen.homogenization.random_fatigue_limit`; [theory
notes](../docs/theory.md) §389): the model of Pascual and Meeker (1999),
`ln N = β0 + β1 ln(S − γ) + e` with a fatigue limit `γ` of each specimen, Weibull,
lognormal, normal, constant or none, fitted by maximum likelihood with the run-outs kept
(`fit_random_limit`, `RandomLimit`, `RandomLimitFit`): strengths at a life with their
quantiles, mean and scatter over the specimens, intervals by the profile of the
likelihood, specimens of several sizes by the weakest link; and the staircase of Dixon and
Mood (`staircase`). Checked against the preprint of Pascual and Meeker on their laminate
panels, to the digits printed.
