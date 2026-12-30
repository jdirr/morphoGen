The arc length of a structure whose nonlocal damage breaks it (`control=ArcLength()`,
[theory notes](../docs/theory.md) §351) no longer ends its path with a step of its elastic
unloading. Such a step was given up only if no point yielded at all: one where a few points still
strained, by a thousandth of what they did in the step before, was taken for a step of the
fracture.
