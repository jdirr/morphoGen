The commands answer at once: `morphogen --help`, `morphogen run --help` or `morphogen status`
take 0.2 s where they took 2 s. A command loads the packages that it uses, and each process of a
run too; SciPy's statistics and signal processing come with the functions that need them. A
Python program still loads the library when it imports it, now with all its packages, in the same
time: two threads that load parts of one package when they first call its functions can stop each
other (Python 3.13). Every public module is reached from `mg`, `mg.homogenization.fenicsx` too,
where a hundred had to be imported by their names. The command line itself, one module of 6400
lines, is a package with a module per subject (`morphogen.cli`, not public).
