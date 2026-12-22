`2e-2` and `70e9` are numbers in every text of YAML that morphoGen reads: the configurations, the
files of materials, of loading paths and of printing processes, the libraries of materials, the
behaviours typed in the interface. They are numbers in JSON, in TOML and in YAML 1.2, but texts for
YAML 1.1, whose numbers with an exponent have a point and a sign (`70.0e+9`): most options
converted these texts, others refused them or stopped the run by a `TypeError`. The Young's modulus
of the fibres of the template `fibre_bed_plane` was one of them. A name such as `1e5` takes quotes,
as `12` does: morphoGen writes them.
