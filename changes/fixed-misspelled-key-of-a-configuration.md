A misspelled key of a [configuration file](../docs/configuration.md#configuration-files) is
refused when the file is read, wherever it is. The `span` or the `sections` of the bending of a
laser sheet and the `axis` or the `origin` of a simple part and of its holes, misspelled, were
replaced by their default without a word. The keys of the patterns and of the tests of a laser
sheet, the parameters and the constraints of its optimization, the layers of a sandwich, the
model, the materials and the rotation of an architecture and the options of a toolpath
(`outputs.toolpath`) stopped the run later, some after its first computations and by the traceback
of a `TypeError`. The options of another method of optimization (`popsize` with `nelder_mead`)
and the keys that the law of a material does not have are refused too. Every refusal says which keys
are allowed there. A test misspells every key of every template, and those that no template has
(`tests/configurations.yaml`).
