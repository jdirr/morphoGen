A command given the [configuration file](../docs/configuration.md#configuration-files) of
another one names it (`this is a laser-architectured sheet: run it with 'morphogen laser'`).
`morphogen run` sent the laser sheets that have an `optimization` to `morphogen optimize`,
which refused them; `optimize`, `laser`, `lattice`, `structure` and `learn` answered to every
other file with a list of unknown keys. `morphogen.config.FILE_KINDS` lists the kinds of
files with the command of each, `morphogen.config.file_kind` tells the kind of a mapping.
