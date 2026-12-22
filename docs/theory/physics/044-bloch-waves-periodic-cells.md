# 44. Bloch waves in periodic cells (`homogenization.bloch`)

A Bloch wave `u(x) = û(x) exp(i k·x)`, `û` periodic, is a free vibration of the periodic
medium at the wave vector `k`: `u(x + n∘L) = u(x) exp(i k·(n∘L))` for the periods
`n∘L` of the cell. On a cell meshed by tetrahedra (4 or 10 nodes; an image is cut into
six tetrahedra per voxel by the Kuhn triangulation of its grid, `voxel_tet_mesh`, whose
opposite faces match), it ties each node of the upper faces to its image on the lower
ones: `w = T(k) w_masters`, the periodic map of the fluctuations (§25; the
interpolation of non-matching faces included), each of its weights times the phase
`exp(i k·(n∘L))` of the period `n∘L` between the node and that master (rounded from
their positions, so that edges and corners take the phases of two or three periods).
The angular frequencies are those of the Hermitian problem
`T(k)^H K T(k) φ = ω² T(k)^H M T(k) φ`, `K` the stiffness of the cell and `M` its
consistent mass, `∫ ρ N_i N_j dV`: `ρ V (1 + δ_ij)/20` for 4-node elements, and for
10-node ones the exact integrals of the products of their shape functions,
`∫ λ0^a λ1^b λ2^c λ3^d dV = 6 V a! b! c! d! / (a + b + c + d + 3)!` (420 `M/ρV`: 6 and 1
between corners, −4 and −6 between a corner and an edge through it or not, 32, 16 and
8 between edges, identical, adjacent or opposite). The lowest frequencies come from
shift-invert Arnoldi on the Hermitian problem itself, in complex arithmetic (ARPACK has no
Lanczos for complex Hermitian matrices; the eigenvalues of its Arnoldi iterations are real
to their rounding), below a negative shift that keeps the translations of `k = 0` (three
zero frequencies) out of the factorization and the shifted matrix positive definite: its
factors keep their pivots on its diagonal, those of its Cholesky factorization, in the
minimum degree ordering of `A + Aᴴ` (a quarter of the fill of SuperLU's default ordering,
six times faster on a cell of 6³ voxels; partial pivoting took 1.4 times the fill and 1.6
to 1.8 times the time on the plates of §127). ARPACK's symmetric Lanczos on the real form
`[[A, −B], [B, A]]` of `A + iB`, of twice the size and each frequency twice, took four
times as long on a sphere in a cell of 8³ voxels (10-node elements, the same frequencies
within 2·10⁻¹³) and 1.8 times on the trampoline plate of §127. More values than the bands
are asked, with forty Arnoldi vectors at least, from a starting vector that is the same on
every run and every
platform: at the corners of the zone the modes of `k` and `−k`, or the images of a wave
folded into the zone, are alike, and a copy that the iterations missed would shift the
bands above it; a cell of fewer unknowns than ARPACK needs has all its values from the
dense problem. The wave vectors are solved on threads, each alone from that vector, so
that the bands do not depend on their number: the first alone, whose factorization bounds
the memory, then as many threads as those of the computation (`set_num_threads`) and half
the free memory (within the limit of the cgroup of the process: containers, the jobs of
clusters) over twice the bytes of that factorization allow, SuperLU and ARPACK leaving
the interpreter while they compute and the BLAS of NumPy on one thread for all (its own
threads would compete with them, and change the rounding of the results) — 2.5 times
faster on four cores for the bands of that plate. `band_structure` follows the
edges of the irreducible Brillouin zone of an orthorhombic cell (Γ–X–M–Γ–R by default,
corners in units of `π/L` per axis, `brillouin_path`); `BandStructure.gaps` gives the
ranges between two bands where no wave propagates along the path (complete band gaps
when the path holds the extrema of the bands), `plot` draws them. Void phases are left
out, as for the static problems.

Checked: a homogeneous isotropic cell (`E = 1`, `ν = 0.25`, `ρ = 1`, `L = 1`, 4³ voxels,
10-node elements) against the folded branches of a homogeneous medium, `ω = c_T |k + G|`
(twice) and `c_L |k + G|` for the reciprocal vectors `G ∈ 2π Z³`: the ten lowest
frequencies within 0.64 % at X, 0.37 % at `k = π (0.3, 0.2, 0.1)` and 0.26 % at Γ (8 to
14 % with 4-node elements); a bilayer (`E` 1 and 10, `ρ` 1 and 2, layers of 1/2)
against Rytov's relation for the waves along its normal, `cos(qL) = cos(ω d1/c1)
cos(ω d2/c2) − ½ (Z1/Z2 + Z2/Z1) sin(ω d1/c1) sin(ω d2/c2)`, `Z = ρ c`, for the
longitudinal and the (twice) transverse waves: the ten lowest bands within 0.4 % at
`qL = π` and `π/2`, the first gap along Γ–X between the bands 3 and 4 (the edges of the
first longitudinal and second transverse branches at X). A simple cubic array of stiff
heavy cubes in a soft matrix (Young's modulus 100 and density 10 times those of the
matrix, Poisson's ratios 0.3 and 0.35, volume fraction 0.30, 6³ voxels) has a complete
gap between the bands 6 and 7, from 0.60 to 1.15 times `2π c_T / L` (`c_T` of the
matrix), in four minutes along Γ–X–M–Γ–R (33 wave vectors).
