The API reference no longer lists "package." and "written." as the last parameters of
`write_3mf` and `write_xypt`: they ended the sentences on what these functions return, which have
a section of their own now. `effective_index` names the modules of the photonic bands,
`morphogen.homogenization.photonic` and `morphogen.homogenization.bloch`, in place of a module
that does not exist, and `morphogen.models.auxetics` no longer announces a model of re-entrant
foams, which morphoGen does not have, nor `morphogen.models.grains` a function `slab_index`.
`morphogen.laminates.plies` refers to its function `catalog`, not to a constant `CATALOG`, and
`Behaviours` to the plastic parameters in its `data`, not to an attribute `params`. A test checks
that every full name of a reference in the docstrings is that of an object.
