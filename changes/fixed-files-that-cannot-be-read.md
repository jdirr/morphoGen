The files given to the [command line](../docs/running.md#the-command-line) (`--materials`,
`--paths`, the tests of `morphogen behaviour`, the results of `morphogen benchmark check`, the
alloys of `morphogen alloy`, `morphogen learn`) are read like the configurations: YAML, JSON or
TOML. A folder, a binary file or a file with a missing brace gives a message that names the
file, and the exit code 2, where the traceback of the reader was printed; `--materials` in
TOML was one of them.
