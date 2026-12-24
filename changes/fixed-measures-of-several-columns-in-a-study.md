Measures in the studies: `rve.properties` and `morphogen fit --property` take the name of a measure for
all the columns that it gives (`connectivity`: `percolates_x`, `spanning_fraction`...; `cells`:
`mean_neighbors`...). The pages said so, but the whole study ran, then stopped at its report (*unknown
result columns*), for all of them but `volume_fraction` and `specific_surface`. The measures of
`analysis` beside `rve` are in the table of the study (in `run.json` for the windows): they were
computed nowhere, without a word. A realization that does not have a phase counts for a zero fraction
of it, in the tables and in the means, where its cell was empty and the mean that of the others.
`anisotropy` and `scattering` no longer stop a study at a realization without the phase 1, nor its
report two sizes of the same variance (a division by zero): the law of a variance that does not
decrease with the volume (`ScalingLaw`) gives no size (NaN). Values that are all equal have no scatter,
to the round-off of their mean, and their size is left out of the fit: three porosities of 0.1 had a
variance of 3e-34, hence an RVE size of zero, or an `OverflowError` in place of the report. So it is
in the resamples of the confidence intervals that draw one realization several times: the intervals of
a study of three realizations a size change, with the same means, fits and RVE sizes. A quantity
without a finite value in any realization, the chords of a phase that is nowhere for instance, is left
out of the report of the study and of that of `morphogen fit`, with a warning that names it, where it
stopped them both. `morphogen fit --group-by` refuses a column that the tables lack, and lists those
that they have, as `--property` does: it gave the report without the groups. So does `--property` in a
table with one property per row (`property`, `volume`, `value`), where it left out without a word a
name that the table lacks, once it had found another. The column of `--volume-column` is not a property
of the report any more, unless it is asked for (it is named `volume` there), and the tool *RVE fit of a
table of results* of the [interface](../docs/interface.md), without the name of a property, analyses the
columns that the command does: it left out one whose first cell is empty, without a word, and refused
the tables with one property per row.
