A design of moving particles with a `hard_core` (`morphogen.optimization.units`; *Optimize* in
the interface) is the last one evaluated whose particles kept are apart, to the 2 % allowed, if
one of the last ten is and no later one keeps more than twice its particles, with its own
objective and history. It was the step after the last iteration, never checked: of nine designs of
four particles stopped after 40 iterations, four had particles up to 17 % closer than asked. Make
again the designs with a `hard_core` stopped at their number of iterations. Those of tens of
particles, where the hard cores are not reached (the nearest of three sets at 0.81 to 0.85 for 0.9
asked), are the same, with a warning.
