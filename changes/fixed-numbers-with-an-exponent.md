`2e-2` and `70e9` are numbers in every text of YAML that morphoGen reads: the configurations, the
files of materials, of loading paths and of printing processes, the libraries of materials, the
behaviours typed in the interface. They are numbers in JSON, in TOML and in YAML 1.2, but texts for
YAML 1.1, whose numbers with an exponent have a point and a sign (`70.0e+9`): most options
converted these texts, others refused them or stopped the run by a `TypeError`. The Young's modulus
of the fibres of the template `fibre_bed_plane` was one of them. Where a value may have a unit (the
limits of a printing process, the section `coextrusion`), such a number without one is in the units
of the file, as every number: `350e6` was read in pascals and `8e-4` in metres, as texts with a unit
are, and are now written `350 MPa` and `0.8 mm`. What names something stays as it is written: a
loading path `1e-2`, an output `7162e57`, a folder `1e-3`, a material or its library, the files of
`morphogen learn`, in the records of a run (`run.json`, the database) as in the names of its files;
so do a version, a number or a date that name a run, a file, a material or a variant (`1.10`, whose
files were those of `1.1`, `007`, `2026-12-23`), a name that is a key too: `1.1` and `1.10` under
`compare:` were one variant of a laser sheet. The phases of `materials` stay numbers, however they are
written (`1`, `1.0`, `0x1`), and so do those of the criteria of a fatigue and of the heat `capacity`
of an architecture, which took a phase `1.5` for the phase 1 and stopped on `1e0` or on a name without
saying which key was wrong.
