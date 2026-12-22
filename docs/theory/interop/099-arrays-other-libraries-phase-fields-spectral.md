# 99. Arrays of other libraries and phase fields for spectral solvers (`interop.arrays`)

**Arrays without copies.** A voxel image hands its array over by the DLPack protocol
(`__dlpack__`, `__dlpack_device__`): JAX, PyTorch, CuPy and NumPy read the voxels where they
are. XLA, the compiler of JAX, takes a buffer of the CPU in place only when its address is a
multiple of 64 bytes, and copies it otherwise; NumPy's allocator aligns its buffers on 16
bytes. `aligned_empty(shape, dtype)` allocates $n + 64$ bytes and starts the array at the
first multiple of 64 in them; `aligned(a)` is `a` itself when it is such a buffer, else an
aligned copy; `to_jax(image)` gives the image an aligned buffer once (the same values), which
the image and the JAX array then share (the address of JAX's buffer that of the image).
JAX works in single precision unless `jax_enable_x64` is set: an array of doubles is
converted, hence copied; the phase fields are single.

**The signed distance.** The point-wise implicit function of the phase (§94, `implicit_at`),
exact within a reach $\rho$ (12 voxels, or $8\varepsilon$ below) for the structures that know
their distances, is evaluated at the centres of the voxels by slabs of $2^{20}$ points; where
$|\phi| = \rho$, the points are far from the interface ($d = \pm\infty$). A function that is
not a distance (the trigonometric sums of TPMS, Gaussian fields) is divided by the norm of
its gradient, $d \approx \phi/|\nabla\phi|$: exact for linear functions, and near the
interface within $\frac12 d^2|\partial_n\ln|\nabla\phi||$ (the variation of its slope across
it); the gradient by central differences of the fourth order on periodic axes,
$[8(\phi_{i+1} - \phi_{i-1}) - (\phi_{i+2} - \phi_{i-2})]/12h$ (error $h^4\phi^{(5)}/30$; of
the second order elsewhere). A function whose gradient has a
median norm within 1 % of 1 over the voxels within 1.5 voxels of its zero is a distance
already and is left as it is: the differences of a distance are wrong at its ridges (the
medial surfaces between objects), where the profile below is saturated anyway. The
structures without point-wise functions give their function on the grid, its clipped values
(the edges of its band) taken as far; a phase image its indicator smoothed by a Gaussian of
one voxel, then the same.

**The profile.** $u = m + a\tanh\left(-d/(\sqrt2\,\varepsilon)\right)$, $m = (u_{in} +
u_{out})/2$, $a = (u_{in} - u_{out})/2$ (1 in the phase, −1 outside by default). A plane
interface at rest of Allen–Cahn's equation $u_t = \nu\Delta u + u - u^3$ (Exponax's
`AllenCahn`: the diffusivity $\nu$, the coefficients 1 and −1 of $u$ and $u^3$) solves
$\nu u'' + u - u^3 = 0$ with $u(\pm\infty) = \pm1$: $u = \tanh(x/\sqrt{2\nu})$, the profile
for $\varepsilon = \sqrt\nu$. Cahn–Hilliard's $u_t = \nu\Delta(u^3 - u - \gamma\Delta u)$
(`CahnHilliard`: the coefficients −1 and 1 of $u$ and $u^3$ in its potential) conserves the
mass, and its chemical potential vanishes on
$\gamma u'' + u - u^3 = 0$: $\varepsilon = \sqrt\gamma$ (Allen & Cahn 1979; Cahn & Hilliard
1958). By default $\varepsilon$ is 1.5 voxels: the interface, $|u| < \tanh 1$, spans
$2\sqrt2\,\varepsilon \approx 4.2$ voxels, which spectral solvers resolve; beyond
$8\varepsilon$ the phases are pure, $1 - \tanh(8/\sqrt2) = 2.4\cdot10^{-5}$ left out.

**The grids.** The values are those of the centres of the voxels, $x_i = o + (i + \frac12)h$;
Exponax's grid is $x_i = iL/N$, the right face left out (Koehler et al. 2024). The state is
the image on that grid shifted by half a voxel, its origin at the centre of the first voxel:
the equations are invariant by translation, nothing is interpolated, and
`from_dlpack(state, like=image, channel=0)` gives a field of the solver back on the voxels of
the image, to measure or to homogenize. `spectral_grid` gives the arguments of the steppers
(`num_spatial_dims`, `domain_extent`, `num_points`) of a periodic cube of cubic voxels (one
length and one number of points per axis), in two dimensions for a planar image; `state` is
the view $(1, N, N, N)$, and `realizations(model, domain, seeds, shape)` the aligned array
$(B, 1, N, N, N)$ of the phase fields of the realizations of the seeds, the initial
conditions of ensemble rollouts (`jax.vmap` of a stepper; the ensembles of the stochastic
Allen–Cahn equation of exponax-spde, a noise per member).

**Verification** (`tests/test_arrays.py`). The profile of a sphere against the tanh of its
exact distance: within $10^{-6}$ in the six voxels about the interface, within
$2.4\cdot10^{-5}$ everywhere (the pure phases beyond $8\varepsilon$); the distance estimated
for a gyroid of unit slope at its interface (median within 0.05); the buffers shared (NumPy
by DLPack, the address of JAX's buffer). Motion by curvature: in the sharp-interface limit
an interface of Allen–Cahn moves with the velocity $\nu\kappa$ (Allen & Cahn 1979), so that a
disc of radius $R_0$ shrinks as $dR/dt = -\nu/R$, $R^2 = R_0^2 - 2\nu t$. A disc of morphoGen
($R_0 = 0.3$, $64^2$ voxels, $\varepsilon = 1.5$ voxels) in Exponax's `AllenCahn` (ETDRK of
the second order, Cox & Matthews 2002; $dt = 0.05$), its area $\int(1 + u)/2$, follows it
within 1 % (0.7 % measured; 0.2 % and 0.4 % on $128^2$ voxels at $dt = 0.1$ and 0.05, where
$\varepsilon/R_0$ is halved; at $dt = 0.5$ it lags by 9 %, the error of the time step);
Cahn–Hilliard keeps the mean of $u$ to $10^{-7}$ (the rounding of single precision); the phase
fields of the realizations of a model roll out together.
