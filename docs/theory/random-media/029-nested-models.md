# 29. Nested models

Model parameters may be models: a model fills the phase 1 of another, or decorates it.

**Cox spheres** (`cox_spheres`). Spheres whose germs fall in the phase 1 $A$ of another
model (the aggregates): a Poisson process of intensity $\theta_1$ in $A$ and $\theta_0$
outside, directed by the random set $A$ — a Cox process (Jeulin 1996; Jean et al. 2011
for carbon black in rubber). For spheres of radius $r$ and aggregates of fraction $p_A$
much larger than the spheres, the fraction of spheres is close to
$p_A f_1 + (1 - p_A) f_0$, with the fractions $f_1 = 1 - e^{-\theta_1 V}$ and $f_0 = 1 -
e^{-\theta_0 V}$ of a Boolean model inside and outside the aggregates ($V$: the mean
volume of a sphere), given as `local_fraction` and `outside_fraction` (or $\theta_1$ as
`intensity`). With `hardcore`, as many non-overlapping spheres as these fractions
require are placed in each region by random sequential addition. The aggregates may form a phase of their own
around the spheres; nested Cox models (aggregates of aggregates) follow.

**Coatings and hollow members** (`coating`). A layer of thickness $t$ around the phase 1
of a model (an interphase: the points within $t$ of it), or inside it (a shell, the core
becoming another phase or void). Unions of spheres and segments are treated exactly:
the coating is the union dilated by $t$, a hollow member each sphere or segment minus a
thinner copy (bores of radius $r - t$, which join where members meet). Other structures
go through the signed Euclidean distance transform of their voxels (periodic: on a copy
wrapped over the thickness; for a plane or a block of the box: on the voxels within the
thickness around it). For a Boolean model of spheres the coated set is the
Boolean model of the dilated spheres:
$1 - e^{-\theta\,\frac{4}{3}\pi E[(r + t)^3]}$.

**Hierarchical lattices** (`hierarchical_lattice`; Rayneau-Kirkhope, Mao & Farr 2012). A
frame of generation 1 between two nodes is a column of $n$ regular octahedra closed by
two tetrahedra, of length $\sqrt{2/3}\,(n+2)\,a$ for an edge $a$; under compression the
edges of its triangles carry tension and its lateral and end edges compression. A frame
of generation $G$ replaces each compressed edge by a frame of generation $G-1$ of the
same length; a frame of generation 0 is a tube. The nodes of a face-centred cubic
lattice are joined to their 12 nearest (the octet truss) and 6 next-nearest neighbours
by such frames, of solid or hollow tubes, with radii per generation. For hollow tubes the
volume of material carrying a load index $f$ without buckling scales as
$f^{(G+2)/(G+3)}$, against $f^{1/2}$ for solid struts. Generation 1 with $n = 3$
octahedra per frame makes 1296 tubes per cubic cell.

**Fractal sponges** (`fractal_sponge`). An iterated function system on a cubic grid:
each kept sub-cube of a $k\times k\times k$ subdivision is subdivided again, `level`
times; a point is solid when all the base-$k$ digits of its coordinates fall in kept
cells. With $N$ kept sub-cubes the solid fraction is $(N/k^3)^{\ell}$ and the
self-similarity dimension $\ln N/\ln k$: the Menger sponge ($N = 20$, $k = 3$,
$D = 2.727$), the Vicsek fractal ($N = 7$, $D = 1.771$), the Cantor dust ($N = 8$,
$D = 1.893$), or any pattern. Box counting on the voxels gives the dimension back.

**Hollow strut lattices.** The struts of `strut_lattice` may be tubes of wall $t$: the
union of the struts minus that of their bores. The solid fraction then peaks when the
bores begin to fill the cell, and the radius for a target density is taken below the
peak (exact for cubic cells: $3\pi r^2 - 8\sqrt2 r^3$ minus the same at $r - t$; voxel
estimates otherwise, on a grid offset from the symmetries of the cell so that it samples
the struts as at random rather than in aligned batches).

**Nested combination** (`combination`, `operation: nested`): each model fills the phase
1 of the previous one, keeping the other phases: a gyroid made of an octet lattice,
spheres within the struts of a foam. For independent stationary models the fraction is
the product of the fractions.
