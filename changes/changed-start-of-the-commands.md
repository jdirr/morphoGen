The commands answer at once: `morphogen --help`, `morphogen run --help` or `morphogen
status` take 0.3 s where they took 3 s, and `import morphogen` 0.02 s for 1.7 s. A package of
the library loads when it is first used (`mg.models`, `mg.homogenization`, `mg.Domain`...:
the names are the same), a command loads what it runs, and SciPy's statistics and signal
processing come with the functions that need them, which each process of a run no longer
waits for. The command line itself, one module of 6400 lines, is a package with a module
per subject (`morphogen.cli`, not public).
