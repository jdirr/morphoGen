An optimization of a [laser treatment](../docs/laser.md) takes whole numbers of tracks and of layers
however their range is written: `pattern.count: [1.0, 8.0]`, or `{low: 1, high: 8}`, tried 3.67
tracks, drawn as four off the centre of the sheet; only `[1, 8]` was right. The option `integrality`
of the differential evolution, which tried the two ends of each range alone, is refused, as any
option that a method does not have, by the function `optimize` too: `[1, 8, true]` says that a
parameter is a whole number (so did the third number of `[100, 300, 600]`, which is refused), from
the first to the last between its bounds: `[1.5, 4.5]` tries 2, 3 and 4 tracks. The constraints, the
targets and the objective that the test of the sheet does not measure (the load of a bending in
tension, `yield_strength_90` without this direction) are refused when the file is read, and no
longer at the end of the first evaluation. The Bayesian optimization of whole numbers alone
evaluates every design where there are no more of them than `evaluations`; it looked for another one
for ever (`[1, 8]` and 40 evaluations), as it did in a range too narrow to hold as many values told
apart to nine decimals. The method of Nelder and Mead starts from designs that differ by a whole
number at least: from 1 to 3 tracks, it tried 2 alone and gave it as the best.

No method that draws its designs evaluates more of them than `evaluations`, which is one at least:
with a budget of three, the genetic algorithm evaluated 11 and the differential evolution 24, and the
method of Nelder and Mead as many as its own option `maxfev` said. An endless number (`.inf`) lets
the method of Nelder and Mead go on until it converges; the others refuse it (the genetic algorithm
stopped at its first generation, the Bayesian optimization never did). The options `workers` and
`vectorized` of the differential evolution, which stopped it by an error, are refused by name.
