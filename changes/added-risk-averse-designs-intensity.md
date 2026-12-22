Risk-averse designs of intensity: `risk="cvar"` makes a design of intensity for the
worst of the realizations that train it rather than for their mean, its objective the
mean of the objectives of the `ceil(alpha N)` worst (their conditional value at risk, as
in `optimization.fracture`; `alpha` 1/2 by default, `1/N` the worst alone), with exact
derivatives; the history of a design of intensity keeps the mean and the worst of the
objectives of its realizations. In configuration files (`risk`, `alpha`), in the
interface (*Made for* their worst, *Worst fraction*) and in
`examples/intensity_designs.py` (`--cvar`).
