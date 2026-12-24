Measures in the studies: `rve.properties` and `morphogen fit --property` take the name of a measure for
all the columns that it gives (`connectivity`: `percolates_x`, `spanning_fraction`...; `cells`:
`mean_neighbors`...). The pages said so, but the whole study ran, then stopped at its report (*unknown
result columns*), for all of them but `volume_fraction` and `specific_surface`. The measures of
`analysis` beside `rve` are in the table of the study (in `run.json` for the windows): they were
computed nowhere, without a word. A realization that does not have a phase counts for a zero fraction
of it, in the tables and in the means, where its cell was empty and the mean that of the others.
`anisotropy` and `scattering` no longer stop a study at a realization without the phase 1, nor its
report two sizes of the same variance (a division by zero): the law of a variance that does not
decrease with the volume (`ScalingLaw`) gives no size (NaN). A quantity without a finite value in any
realization, the chords of a phase that is nowhere for instance, is left out of the report of the study
and of that of `morphogen fit`, with a warning that names it, where it stopped them both.
`morphogen fit --group-by` refuses a column that the tables lack, and lists those that they have, as
`--property` does: it gave the report without the groups.
