# 106. The model of an image (`morphology.identification`)

The measures of a phase of an image — a volume of voxels, a stack of sections, or one
section (an image one voxel thick along z) — are its fraction `p`, its specific surface
`S_V` (in a section the length of its boundary per unit area `L_A = (π/2) P_L`, the
crossings per unit length over the axes and the diagonals of the pixels, and `S_V = 4 L_A
/ π`, Saltykov, for an isotropic medium), its covariance `C(h)` (the mean over the axes of
the image, §21), the capacities of balls (discs in a section: the Euclidean distance map
of its complement, §39) and of segments along the axes, and the density of its Euler
characteristic (`χ_V`, or `χ_A` from its pixels).

Each candidate is fitted to `p` and `S_V` by the closed forms of its model (a method of
moments, Serra 1982 ch. XIII; Jeulin 2021): Boolean spheres of radius `R`, `S_V = θ q 4π
R²` and `−log q = θ 4π R³/3`, so `R = 3q(−log q)/S_V`; with random radii, `−log Q(B_r) +
log q = θ (4π/3) E[(R + r)³ − R³]`, a cubic in `r` fitted to the capacity of balls,
whose coefficients give `θ` and `E[R]`, `E[R²]` (a lognormal law of them; in a section the
discs of the plane, `θ (π² r E[R²] + 2π r² E[R])`, a quadratic); hard spheres, `S_V =
3p/R`; the excursion of a Gaussian field of covariance `exp(−h²/2l²)` above `u =
Φ⁻¹(1 − p)`, `S_V = (2/π) e^{−u²/2}/l` (§5); Poisson fibres, `S_V = 2q(−log q)/R` (§2); a
mosaic of Poisson–Voronoi cells, each of the phase with the probability `p`, `S_V = 2pq c
θ^{1/3}` (its faces between cells of the two phases, `c` of Meijering, §4).

The fitted models are simulated in the box of the image — a slab as thick as the section
is wide for a section, of which the plane at mid-thickness is sampled on its pixels —
and their realizations measured as the image is, on voxels of its size: the bias of the
discretization is that of the image itself. Their length parameter (the radius, the
correlation length, the cube root of the volume of the cells) is first scaled twice by
`S_V(simulation)/S_V(image)`, so that their images have the specific surface of the
image. The score of a model sums the root mean squares of the differences of the
correlation functions `ρ(h) = (C(h) − p²)/pq` and of the contact distributions `1 − (1 −
T)/q` of balls and segments (each of the fraction of its own image: the fluctuation of
the fraction of a realization does not count), the relative difference of the specific
surfaces and half the difference of the Euler densities times the cube (the square in a
section) of the mean chord `4p/S_V`, at most 1. The model of the smallest score
reproduces best what it was not fitted to — the shape of the covariance, the contact
distributions — and is proposed with its parameters, ready to generate realizations of
any size; the same seeds serve every model (common random numbers).

Checked (`tests/test_model_identification.py`), on images of 64³ voxels of realizations
of a cube of 12, two realizations per candidate: Boolean spheres (radius 1, fraction
0.3), hard spheres (radius 1, 0.25), a Gaussian excursion (correlation length 0.8, 0.35)
and a Voronoi mosaic (150 cells, 0.4) are each found first, of the scores 0.028, 0.018,
0.029 and 0.059 against 0.116, 0.160, 0.138 and 0.112 for the next (less than half for
the first three), with the radii 0.984 and 0.996 and the correlation length 0.818; from one
section of 256² pixels of Boolean spheres (radius 1, 0.3), Boolean spheres again, of
radius 1.077 (its section has a fraction of 0.36), in 2.5 s; the fitted candidates hold
the fraction (and the specific surface of the closed forms) of the image. The volume of
§107, segmented: hard spheres of radius 1.31 and fraction 0.22 (made of spheres of 1.2 at
0.2, blurred), Boolean spheres second.
