# 116. Seeds of several phases and the verification of their grains (`models.seeded`, `mesh.polyhedra`, `kernels.seeds`)

**Phases of their own seeds.** Each phase has its fraction of the volume, the laws of its
seeds and its kind (crystalline, amorphous, void; Hart & Rimoli 2020b). `seeded_laguerre`
takes the laws of each phase (`phase_diameter`, `phase_aspect_ratio`, `phase_flatness`,
`phase_orientation`, instead of the shared ones). The phase of each seed drawn at random,
the phase $i$ with the probability

$$p_i = \frac{q_i / E[V_i]}{\sum_j q_j / E[V_j]},\qquad E[V_i] = \frac\pi6 E[d_i^3],$$

would fill its fraction $q_i$ of the volume in expectation (Hart & Rimoli 2020b); here
the seeds of each phase are drawn until they fill it (§118: the fractions of the seeds exact
to a seed), the mean volume of the seeds $1/\sum_i q_i/E[V_i]$; the seeds of all the phases
are placed together, the largest first. The template `seeded_matrix` (a glass of seeds of
diameter 0.08, laths of 0.22 and of ratio 3, equiaxed crystals of 0.16, in the fractions 0.4,
0.4 and 0.2) gives 0.397 to 0.402, 0.396 to 0.403 and 0.200 to 0.202 in three periodic cubes
of edge 1 (about 1650 seeds), 0.402, 0.398 and 0.200 in a cube of edge 2 (13 224 seeds);
with the phases of the seeds drawn at random, 0.353 to 0.386 for the glass in cubes of edge
1, the fluctuation of some seventy laths.

**Amorphous phases.** The seeds of an amorphous phase (`amorphous_phases`) are merged into
one region: the cells of their spheres make a single grain — one label, no grain boundary
inside, no seed of its own (its row of the table NaN, `null` in the files), the identity
orientation —, the grains of the other phases being crystals, one per seed. The distance to
the grain boundaries inside the region is that to the crystals: the faces between its cells
are no boundaries (a lower bound, its sign exact, §115). A void is an amorphous phase that
the meshes leave out: the mesh of the polycrystal keeps the phases it is given
(`phases: [1, 2]`), the region of the matrix one subdomain otherwise.

**The exact shapes of the grains.** The cells are convex polyhedra. A tetrahedron
$(0, a, b, c)$ has the volume $V = \det[a, b, c]/6$, the first moment $V(a + b + c)/4$ and
the second moment $\frac{V}{20}(aa^T + bb^T + cc^T + ss^T)$, $s = a + b + c$; summed over the
fans of the facets of a piece from one of its vertices, signed by the orientation of the
facets, they give its volume, centroid and central second moment exactly
(`CellComplex.piece_moments`: the pieces of a tessellation of a box sum to the moments of the
box within $10^{-12}$). A grain gathers its pieces — in a periodic box its whole cells, each
translated next to its first one — by the parallel-axis theorem, and the ellipsoid of the
same second moments has the semi-axes $\sqrt{5\lambda_i}$, $\lambda_i$ the eigenvalues of
the covariance $S/V$ (a solid ellipsoid of semi-axes $a, b, c$ has the covariance
$\mathrm{diag}(a^2, b^2, c^2)/5$), along their eigenvectors (`Tessellation.grain_shapes`, for
any tessellation; the grains cut by the faces of a box that is not periodic marked).

**The grains against their seeds.**
`SeededTessellation.seed_comparison` compares the seed of each crystal with the ellipsoid
of its grain — the equivalent diameter, the ratios $a/b$ and $b/c$, the angle between their
distinguished axes (the long one, or the short one of a flat seed) —: the bias, the mean
absolute, RMS and largest errors, $R^2 = 1 - \mathrm{MSE}/\mathrm{var}$ (of the grains; for
seeds of one size it measures nothing), and the Kolmogorov–Smirnov distance
$\sup |F_n - F|$ of the grains of each phase to the law of its seeds (a continuous law, the
distribution functions in closed form, `Distribution.cdf`); and the fractions of the
phases, realized and asked. The named measure `exact_grains` gives them as columns of a run:
the number of grains, the mean and the coefficient of variation of their diameters, the
medians of their ratios, the fractions of the phases; the relative RMS error of the
diameters, the RMS errors of the ratios, the mean angle, the largest distance of
Kolmogorov–Smirnov.

Periodic cubes, seed 1: seeds of one sphere (edge 4, 123 grains), the diameters of the grains
within 5.6 % RMS of those of their seeds, their ellipsoids of ratios 1.15 (the facets of the
cells); seeds of aspect ratio 3 at random (edge 6, 413 grains), the diameters within 5.0 %,
the ratios $a/b$ within 0.36 RMS (a bias of +0.12), the long axes 2.9° from those of their
seeds on average and 7.6° at most; lognormal diameters (coefficient of variation 0.2) and
$a/b$ uniform on $[1.5, 2.5]$ (edge 5, 228 grains), $R^2$ 0.977 for the diameters, the
distances of Kolmogorov–Smirnov 0.083 and 0.091 (the critical value at 5 % is 0.090 for 228
grains: the ratios at its edge); the crystals of the template `seeded_matrix` (seed 2), their
diameters within 1.0 %, their ratios within 0.050, their axes within 0.68°: the small seeds
of the glass, placed last, fill around the crystals without deforming them.

**Seeds of very different sizes.** One grid of cells of twice the largest radius (§115) puts
every sphere of a matrix of small seeds in the 27 cells about a candidate. The levels
$l = 0, 1, \dots$ hold the spheres of radii up to $r_{max}/2^l$ in cells at least
$2 r_{max}/2^l$ wide (at most 8 levels of $2^{22}$ cells); a sphere of radius $r$ meets
those of the level $l$ within $\lceil (r + r_l)/h_l \rceil$ cells of its own, $r_l$ the
largest radius placed there (the empty levels skipped). The search starts at the level of
the sphere, then the coarser and the finer ones, from its own cell outwards — the overlaps
that end a test, its excess beyond the least found, are with the spheres of its size about
it —, and the spheres of a seed the largest first. The placements are those of the single
grid, in: three phases (a glass of seeds of 0.08, laths of 0.25 on average and crystals of
0.2, 1509 seeds), 31.6 s before and 5.3 s after; seeds of aspect ratio 3, 3.7 s and 1.9 s;
the template `seeded_matrix` in a cube of edge 2 (13 154 seeds, 4634 of them crowded), 96 s
and 34 s — the seeds of the glass, placed last into a full box, try their 10 000 positions
each, and fewer `attempts` make them faster.

Checked (`tests/test_seeded_phases.py`, `tests/test_polydispersity.py`): the distribution
functions of the five laws against 40 000 draws (within 0.01) and against their quadratures,
the distance of Kolmogorov–Smirnov that of SciPy; the moments of the cells of a box that is
not periodic summing to those of the box (to $10^{-12}$), their volumes those of the cell
complex; the cell of a single germ, the box, of semi-axes $\sqrt{5/12}\,L$; the grains of a
periodic tessellation filling the box, those cut by the faces of a box marked; seeds of
lognormal diameters and uniform ratios against their grains (the diameters within 5 % RMS,
the ratios within 0.3, the axes within 10°, $R^2$ above 0.9, Kolmogorov–Smirnov below 0.15),
the columns of `exact_grains`; two phases of their own sizes, their shares, fractions
(within 0.08) and diameters, aligned seeds, the parameters checked; an amorphous matrix, one
region without a seed and with the identity orientation, the distance to the crystals inside
it (beyond the faces of its cells for a fifth of the points at least, a lower bound of the
distance to them), saved without NaN and read back, meshed as one subdomain or left out;
seeds of radii 0.02 to 0.6 placed in boxes periodic or not, the seeds that clear within the
tolerance of those before them by brute force.
