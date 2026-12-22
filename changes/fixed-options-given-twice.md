An option of the [command line](../docs/running.md#the-command-line) that takes several
values keeps those of each of its uses: `--loading A --loading B` is `--loading A B`.
`morphogen amitex` and `morphogen periodic` computed the last loading and the last path
alone, without a message, where `morphogen homogenize` computes them all; 46 options of the
commands (`--material`, `--phases`, `--where`, `--measure`...) lost their first values in the
same way. Two loadings, or two paths, of the same name are now refused: the last one
replaced the first.
