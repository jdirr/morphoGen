A material point drawn by its stress beyond what its material bears (a perfectly plastic metal beyond
its yield, a hardening beyond its saturation) has no solution, and `simulate_point` says so, with the
time where the path ends: half of these paths were given strains of 10¹⁰, with another stress than
the one prescribed, or stopped by `Singular matrix`. Paths that have a solution did the same near the
saturation of a law, or did not converge where the loading turns back with a hardening far below the
modulus (one in twenty): the search of a point goes as far as it must there. A trial strain that has
gone far divides the step, at a point as in a cell: a division by zero ended the program there in
finite strains, and the damage of a plastic or creeping metal (Lemaitre, Kachanov) ended it with
`the plasticity of the effective stress failed`, most of all with Hill's criterion. A creep held to
its rupture tells its time. A point loaded within its elastic domain and unloaded to a stress of zero
is back to no strain after one or two corrections of Newton's method: twenty went down to strains of
10⁻³⁰⁰, where a porous metal of Gurson ended the program with a `SystemError`.
