MFront configuration files (TFEL 5.2's `--configuration-file`: the compiler, its flags,
the options of the interfaces), named by `MORPHOGEN_MFRONT_CONFIGURATION` or given to
`compile_mfront(configuration=...)`, passed to every compilation. Where `tfel-config`
prints its flags with NUL bytes (conda-forge's TFEL 5.1.0, `broken_compiler_flags`),
which broke every compilation, `compile_mfront` compiles with `CXXFLAGS="-O2
-std=c++20"` unless `CXXFLAGS` or a configuration file gives the flags.
