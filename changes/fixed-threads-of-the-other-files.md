The key `threads` sets the number of threads of the run in every kind of
[configuration file](../docs/configuration.md#configuration-files): laser sheets, lattices, parts,
optimizations and designs against fracture accepted it and ran on all the cores, as did the files of
`morphogen learn`, which passed over every key beside their section `learning`. `--threads` goes before
the key, for `morphogen laser`, `morphogen lattice` and `morphogen learn` too, which did not have it.
The processes that a design against fracture or a toughness by directions starts share the threads
set by `morphogen.set_num_threads`, and no longer all the cores.
