# Performance

Generation and voxelization at 256³ voxels (16.8 M voxels), 4-core container,
`python examples/benchmark.py 256`:

| Model | Setting | Voxelization |
|---|---|---|
| boolean_spheres | 5 452 spheres | 0.18 s |
| boolean_cylinders | 1 657 fibres | 0.18 s |
| poisson_fibers | 322 fibres | 0.13 s |
| hardcore_spheres | 1 934 spheres, p = 0.3 | 0.14 s |
| strut_lattice | octet, 3 300 struts | 0.18 s |
| plate_lattice | isotropic cubic and octet plates, 125 cells | 0.6 s |
| tpms | sheet gyroid, 125 cells | 0.39 s |
| gaussian_excursion | 59 756 Fourier modes | 1.9 s |
| voronoi / laguerre | 5 000 cells | 5.0 s / 6.3 s |

Memory goes mostly into the outputs: 1 byte per voxel for phase images (512³ = 134 MB),
4 bytes for labels and fields.

Lattice models, simulated on 128³ cells and voxelized at 256³ (same command):

| Model | Setting | Generation | Voxelization |
|---|---|---|---|
| cellular_automaton | annealing rule, 30 steps | 4.2 s | 0.8 s |
| activator_inhibitor | 15 steps (FFT neighbourhood sums) | 1.1 s | 0.4 s |
| reaction_diffusion | labyrinth, 4 000 steps | 14 s | 0.5 s |
| nucleation_growth | site saturation, 4 850 grains, 20 Potts sweeps | 3.4 s | 0.5 s |
| nucleation_growth | continuous nucleation, 1 157 grains | 1.8 s | 0.6 s |
| aggregation | DLA, 20 clusters, 105 k particles | 16 s | 0.5 s |
| tile_assembly | 16³ polarized blocks (wave function collapse) | 0.01 s | 0.4 s |

Polycrystal meshes (Voronoi, periodic; regularization at a quarter of the element size;
MMG):

| Grains | Element size | Elements | Time | Quality (mean / 0.1 % quantile) |
|---|---|---|---|---|
| 30 | 0.08 | 27 500 | 2.6 s | 0.72 / 0.10 |
| 100 | 0.05 | 108 000 | 9.5 s | 0.74 / 0.10 |
| 300 | 0.04 | 212 000 | 20 s | 0.74 / 0.11 |

Topology optimization (`python examples/topology_optimization.py` and the templates):
48² planar cells in 10–20 s (150–300 iterations), 64² in about a minute, 24³ cells in
about a minute (130 iterations).

Homogenization (`python examples/homogenization.py`, same container):

| Sample | Discretization | Meshing | Solve (per loading) |
|---|---|---|---|
| Boolean spheres, 6³, both phases | 96 k tetrahedra (P1), 43–56 k unknowns | 19 s | 0.7–3.3 s, 31–66 iterations |
| sheet gyroid cell, solid only | 62 k tetrahedra (P2), 305 k unknowns | 72 s | 15–25 s, 50–80 iterations |
| Voronoi mosaic, contrast 20 | 64³ voxels (FFT) | none | 3–3.5 s, 37–38 iterations |

The gyroid's stiffness comes out cubic to 0.01 % (normal–shear couplings below
10⁻⁴ C11), with its solid fraction within 0.6 % of the target.

Bloch waves and the Bloch buckling of plates (`band_structure`, `plate_band_structure`,
`plate_buckling`; 10-node elements, same container): a factorization and the Arnoldi
iterations of ARPACK per wave vector, the wave vectors on threads (`set_num_threads`),
the same values to the bit on any number of them. In parentheses, the symmetric Lanczos
of the real form of the Hermitian problem, of twice the size, used before:

| Cell | Computation | 1 thread | 4 threads |
|---|---|---|---|
| trampoline plate of Bilal and Hussein, 8 577 nodes (24 300 unknowns) | 6 bands at 9 wave vectors of Γ–X | 38 s (69 s) | 15 s (28 s) |
| same | 2 buckling modes at 9 wave vectors of Γ–X–M | 82 s (250 s) | 34 s (93 s) |
| sphere in a cell of 8³ voxels, 4 913 nodes (12 288 unknowns) | 10 bands at 17 wave vectors of Γ–X–M–Γ–R | 176 s (701 s) | |

FFT solvers on the GPU (`python examples/gpu_benchmark.py`; a laptop with an Intel
i9-13900H, 20 threads, and an NVIDIA RTX 3000 Ada laptop GPU, 8 GB):

| Problem | Voxels | CPU | GPU |
|---|---|---|---|
| bulk modulus, Boolean spheres (30 %, contrast 10) | 64³ / 128³ / 192³ / 256³ | 1.4 / 11.1 / 38.6 / 103 s | 0.23 / 2.0 / 5.5 / 29 s |
| crystal plasticity, 12 grains, 1 % in 10 steps | 24³ / 32³ / 48³ | 8.9 / 22 / 125 s | 5.6 / 10 / 44 s |
| stiff spheres in a GTN matrix, tension to 1 % in 10 steps (`--porous`) | 32³ / 48³ / 64³ | 11.5 / 51 / 161 s | 4.8 / 15 / 46 s |

The linear solves are 5 to 7 times faster up to 192³ voxels (3.5 times at 256³); the
loading paths of the polycrystal 1.6 to 2.8 times and those of the porous composite 2.4
to 3.5 times, the integration of the behaviours on the GPU being bound by the double
precision of this laptop GPU ([theory notes](theory.md), §35).

The behaviours of the integration points on the CPU
(`python examples/behaviour_benchmark.py`, the same laptop, 20 threads): an increment
in the middle of a loading, per point:

| Behaviour | Small strains | Finite strains |
|---|---|---|
| elasticity | 10 ns | 254 ns |
| von Mises (Voce and Armstrong-Frederick hardenings) | 88 ns | 302 ns |
| Hill's criterion (the same hardenings) | 345 ns | 542 ns |
| Gurson-Tvergaard-Needleman, with a nucleation | 522 ns | 701 ns |
| crystal plasticity, fcc (12 slip systems) | 1.4 µs | 2.6 µs |

An update of the points of 128³ voxels (2.1 M points) thus takes 0.2 s in a von Mises
matrix and 1.1 s in a porous one; finite strains add the logarithmic strain and its
tangent, about a quarter of a microsecond per point.

**The scheme of the steps.** Newton's method linearizes at each iteration; the fixed point of a
reference medium (`scheme="fixed_point"`, [theory notes](theory.md) §303) keeps one operator
for the whole path and takes more, cheaper iterations. Its count of the work (`evaluations`,
`linearizations`, `linear_solves`, `local_s`, `linear_s` in the `info` of the results) says
where the time of a path goes. Measured on composites of plastic matrices pulled to 1 % in
10 steps (medians of alternated runs):

| Sample, linear solver | Newton | Fixed point (Anderson, depth 10) |
|---|---|---|
| 10-node mesh, 5,186 unknowns, LU | 9.2 s (18 factorizations) | 2.5 s (one) |
| 10-node mesh, 12,290 unknowns, LU | 66.6 s | 10.7 s |
| the same, multigrid (the default above 6,000 unknowns) | 3.4 s | 9.2 s |
| 16³ voxels | 1.2 s | 1.4 s |

Choose the fixed point for meshes solved by LU, and for laws whose tangent is poor; keep
Newton's method with multigrid and on voxels.

The magnetoelastic cells (`magnetization_curve`, `magnetostriction`, `field_stiffening`;
10-node elements, the displacement and the magnetic potential at each node, the same
container): each iteration of Newton's method factorizes the tangent of the whole cell
(SuperLU), the factorization reused while the iterations converge fast, so that the cost
grows faster than the number of unknowns:

| Cell | Unknowns | Computation | Time |
|---|---|---|---|
| one iron sphere, coarse (the tool *Magnetorheological elastomer*) | 16 k | the magnetization, the rod and the rheometer at three fields | 100 s |
| one sphere: a cubic lattice and chains (the [tutorial](tutorial_mre.md)) | 16 k each | the same at four fields, and the dynamic moduli at four frequencies | 4 min in all |
| eight spheres in four chains (the template `magnetorheological_elastomer`) | 48 k | the magnetization, the rod and the rheometer at three fields | 24 min |

The study of the template `rve_poisson_fibers_fe` (25 realizations, KUBC and MBC, three
properties) takes about 7 minutes in one process. Realizations are independent: run
them in processes (`-j`) or in cluster job arrays (`morphogen submit`).
