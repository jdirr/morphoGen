Tolerances of printed lattices (`morphogen.lattices.ToleranceStudy`;
[theory notes](../docs/theory.md) §346): the probability that a lattice structure whose
struts are printed with random radii (a tolerance and a mean deviation per family, per
strut or shared by the family) misses a limit of its compliance or of a displacement, by
Monte Carlo with a smoothed indicator and its pathwise derivatives with respect to the
tolerances, the deviations and the nominal radii (`failure`; after Aebersold, Bräunlich
and Fuge 2026), beside the count of failures and the likelihood ratio, which is far
noisier; by FORM (`form`); and the loosest tolerances for a target probability
(`allocate`, by MMA or bisection).
