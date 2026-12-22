The commands answer at once: `morphogen --help`, `morphogen run --help` or `morphogen
status` take 0.3 s where they took 3 s, and `import morphogen` 0.02 s for 1.7 s. A package of
the library loads when it is first used (`mg.models`, `mg.homogenization`, `mg.Domain`...:
the names are the same), a command loads what it runs, and SciPy's statistics and signal
processing come with the functions that need them, which each process of a run no longer
waits for. Every public module is reached from `mg`, `mg.homogenization.fenicsx` too, where
a hundred had to be imported by their names. In a program with several threads the first use
loads all the packages, and the interface before its first answer: two threads that load
parts of one package stop each other in Python 3.13.18. The command line itself, one module
of 6400 lines, is a package with a module per subject (`morphogen.cli`, not public).
