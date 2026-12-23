A folder or a file given as a `pathlib.Path` in a configuration made in Python is written in the
record of the run (`run.json`, `optimization.json`, `lattice.json`...). It stopped the run by a
`TypeError` once the results were computed, and the record was lost.
