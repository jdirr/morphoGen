# 35. The FFT solvers on the GPU (`morphogen.gpu`, `homogenization.gpu`)

**What runs on the GPU.** With `device: gpu` (or `auto`: the GPU when CuPy finds one;
Okuta et al. 2017), the conjugate gradients of the FFT solvers (§12, §34) run on an
NVIDIA GPU, in double precision, and so does everything that concerns the integration
points of the loading paths: the iterates and residuals stay in its memory, and only the
right-hand sides and the solutions cross the bus. Each product by the stiffness is a
CUDA kernel compiled at run time (NVRTC), one thread per node gathering the forces of its
8 voxels as the CPU kernels do, so that no atomic operation is needed. The
preconditioner transforms the residual by real FFTs (cuFFT), multiplies each frequency by
the inverse of the symbol of the reference medium ($3\times3$ blocks in elasticity,
computed once on the GPU from the 27 blocks of its stencil) and transforms back. The dot
products are reductions and the updates of the iterates fused element-wise kernels; no
dense linear algebra (cuBLAS) is used.

**Loading paths.** The arrays of the integration points (measures of strain, stresses,
tangents, two sets of internal variables) stay on the GPU, where CUDA kernels compute the
measures of the voxels (B-bar or F-bar), integrate the behaviours, replace the stresses by
those conjugate to the measures, gather the nodal forces and apply the tangent operator of
§34 with the columns of its coupling with the macroscopic strain. The behaviours (von
Mises elasto-(visco)plasticity and Hill's criterion, porous plasticity of GTN,
Rousselier and the elliptic criterion, crystal plasticity in small and finite strains,
the space of the logarithmic strain) are ports, line by line, of the Numba kernels,
which stay the reference, one thread per point: the local Newton iterations, the active sets and the
substeps of a point run in its thread, with its work arrays in local memory (13 kB for 12
slip systems). Each launch takes as many points as its duration allows (about 0.2 s,
from $2^{10}$ to $2^{20}$ points), far below the watchdog of the display drivers of
Windows even when the points take long. The Newton iterations of the periodic element,
the condensation of the macroscopic block and the line search stay on the CPU; they
exchange with the GPU the nodal unknowns and residuals (three values per voxel), the
integrals of the stresses and the norms of convergence, and the outputs of each step take
back the stresses, the measures and the cumulated plastic strain of the points (the whole
state for the fields).

**Agreement.** The linear solutions of the GPU equal those of the CPU to $10^{-10}$
(apparent moduli, conductivity and a mixed thermo-elastic loading of a porous image),
with the same numbers of iterations. The products by the tangent operators (small and
finite strains, B-bar, F-bar and full integration, anisotropic crystals), the coupling
columns and the solutions of the corrections agree to round-off (a few $10^{-15}$ of
their largest values). Point by point, the behaviours of the GPU give the stresses and
the internal variables of the Numba kernels to $10^{-15}$ of their largest values and the
tangents to $10^{-12}$ (every behaviour, in small and finite strains, steps from zero,
from the current iterate and from the previous step, changes of temperature, substeps);
at strains where the integration fails, rounding may change the verdict at a few points
(49 failures on the GPU for 47 on the CPU among 1,408 points with random gradients of
0.16), which the division of the steps treats alike. The porous points (GTN with its
nucleation and its coalescence, viscous GTN, Rousselier, the elliptic criterion) follow
the Numba kernel to 10⁻¹² of the largest stresses and internal variables and 10⁻¹⁰ of
the tangents, and the path of a porous matrix around an inclusion that of the CPU. The
paths of a polycrystal with crystal plasticity, and of a composite with a viscoplastic
matrix under a mixed loading with a change of temperature, give the same curves, phase
averages and fields within the tolerance of the Newton iterations.

**Cost.** `python examples/gpu_benchmark.py` on a laptop (Intel i9-13900H, 20 threads;
NVIDIA RTX 3000 Ada laptop GPU, 8 GB; CuPy 14, CUDA 13), the kernels compiled:

| Problem | Voxels | CPU | GPU | Speed-up |
|---|---|---|---|---|
| bulk modulus of a Boolean model of spheres (30 %, contrast 10) | 64³ | 1.41 s | 0.23 s | 6.1 |
| | 96³ | 5.09 s | 0.76 s | 6.7 |
| | 128³ | 11.1 s | 2.04 s | 5.4 |
| | 160³ | 21.9 s | 3.39 s | 6.5 |
| | 192³ | 38.6 s | 5.54 s | 7.0 |
| | 256³ | 103 s | 29.4 s | 3.5 |
| Voronoi polycrystal of 12 grains, crystal plasticity, 1 % in 10 steps | 24³ | 8.85 s | 5.56 s | 1.6 |
| | 32³ | 21.8 s | 10.4 s | 2.1 |
| | 48³ | 125 s | 44.0 s | 2.8 |
| stiff spheres (20 %) in a GTN matrix (1 % of voids), tension to 1 % in 10 steps | 32³ | 11.5 s | 4.77 s | 2.4 |
| | 48³ | 51.5 s | 14.9 s | 3.5 |
| | 64³ | 161 s | 45.6 s | 3.5 |

The linear solves gain 5 to 7 times up to $192^3$ voxels, and 3.5 times at $256^3$ (16.8
M voxels, which still fit in the 8 GB of this GPU). The paths of the polycrystal gain 1.6
to 2.8 times, those of the porous composite 2.4 to 3.5 times, with the same stresses,
porosities and iterations. Before the crystal kernel computed the exponentials of its
hardening once per family (§32), the paths of the polycrystal took 11.2, 27.6 and 123 s
on the CPU and 7.8, 15.2 and 64.5 s on the GPU: on $48^3$ voxels (885,000 points), the
integration of the crystals took then 47 s on the GPU against 113 s on the CPU in the
same run, the conjugate gradients 17 s against 65 s: the
integration is two thirds of the time of a path on the GPU, bound by its double precision,
which this GPU computes at 1/64 of the rate of single precision (with 255 registers and
13 kB of local memory per thread, neither the size of the blocks nor a limit on the
registers changes its time). The first version of the backend, which integrated the
behaviours on the CPU and copied the tangents to the GPU, took 136 s on the GPU for the
same path. GPUs with full-rate double precision (A100, H100) should gain much more on the
integration; this was not measured. The times of the CPU of this laptop vary from one run
to the next (123 s, then 190 s on $48^3$ voxels before the faster crystal kernel; 125 s
and 44 s, then 139 s and 50 s after it), so that these speed-ups are known only roughly.
A porous composite whose lateral strains are held (a uniaxial strain, high stress
triaxialities) made the conjugate gradients of some Newton iterations stall at the
indefinite tangent of its softening points, which MINRES now solves (§34, on both
devices); the benchmark pulls it with free lateral stresses.
