A run whose domain is in a unit that 3MF lacks (`domain.unit`: `nm`, `px`; `morphogen.config`,
`morphogen.pipeline`) writes the struts of `outputs.beams` and the part made printable of
`printability.fixes` in millimetres, as its surfaces: a box of 6 nm opens as 6 mm, and a warning
says so when the configuration is read. Such a run stopped at its first realization. So did a
toolpath (`outputs.toolpath`) in these units, and the checks of a `process` in `px`, which is no
length: every command that reads such a configuration now refuses it at once, with the key and the
unit. A `unit` given in `printability` is that of its checks, as before, and the files in other
units are the same.
