`morphogen status` and `morphogen merge` find the files that a configuration names (a library of
materials, the source of a law...) in the folder of the configuration, which `run.json` keeps
(`base`): they looked for them in the folder of the run, so that the tasks of such a study were
all computed and could not be merged. `status` works from the start of a run and after a stop
(`run.json` is written first, with the names of the realizations expected), without loading the
configuration; `morphogen db add` refuses a run that has not ended. `merge` writes what the run
at once writes: also the tables in the formats of `outputs.tables`, and `run.json`. In a folder
where runs followed one another, both read the last one, and `merge` leaves out the records of
the others, which it mixed with those of the run: each record carries the mark of its run
(`run`), a digest of its configuration and seed. `--resume` still keeps the realizations
computed with another configuration, now with a warning. The folders of earlier versions are
read as before.
