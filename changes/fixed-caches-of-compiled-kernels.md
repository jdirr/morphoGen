The compiled kernels follow the code that they were compiled with. Numba keeps on the disk
the machine code of each kernel, stamped by the file that defines it only: after an upgrade
that corrected a kernel, those of other modules that call it (36 modules did) went on with
the old code compiled into them, and the results were those of neither version. The kernels
now take `njit` from `morphogen._jit`, whose caches also follow the kernels and the
constants that a kernel compiles in, through all the modules; nothing needs to be cleared.
