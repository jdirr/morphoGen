An optimization of a [laser treatment](../docs/laser.md) takes whole numbers of tracks and of layers
however their range is written: `pattern.count: [1.0, 8.0]`, or `{low: 1, high: 8}`, tried 3.67
tracks, drawn as four off the centre of the sheet; only `[1, 8]` was right. The option
`integrality` of the differential evolution, which tried the two ends of each range alone, is
refused, as any option that a method does not have, by the function `optimize` too:
`[1, 8, true]` says that a parameter is a whole number (so did the third number of
`[100, 300, 600]`, which is refused). The Bayesian optimization of whole numbers alone evaluates
every design where there are no more of them than `evaluations`; it looked for another one for ever
(`[1, 8]` and 40 evaluations). An endless number of `evaluations` (`.inf`) lets the method of Nelder
and Mead go on until it converges; the methods that draw as many designs refuse it (the genetic
algorithm stopped at its first generation, the Bayesian optimization never did).
