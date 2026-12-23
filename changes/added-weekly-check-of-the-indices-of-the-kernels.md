A weekly job runs the quick tests with each index of the compiled kernels checked
(`NUMBA_BOUNDSCHECK=1`, `.github/workflows/programs.yml`): a kernel reads and writes beyond an array in
silence, and the values that follow it in memory are lost. The kernels compiled so have caches of their
own (`morphogen._jit`). It found one, in the images of the strands of several phases.
