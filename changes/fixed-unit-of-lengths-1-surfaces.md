The unit of the lengths: the 3MF, STEP and 3DM surfaces of a run (`outputs.surface`,
`morphogen.config`) are in the unit of its domain, as its struts and its toolpath are. They were
marked in millimetres whatever `domain.unit` said: a box of 6 µm opened as 6 mm. Write again
those of a domain in `um`, `cm`, `m`, `in` or `ft`; if you scale such files by hand after opening
them, stop, or give `unit: millimeter` in `outputs.surface`, which is kept. A domain without a
unit stays in millimetres, and so does one whose unit the format lacks (`nm`, `px`; `in` and `ft`
in STEP), with a warning.
