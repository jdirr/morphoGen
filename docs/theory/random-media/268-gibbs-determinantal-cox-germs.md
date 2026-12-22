# 268. Gibbs, determinantal and Cox germs (`kernels.point_processes`, `models.germ_grain`)

Points that repel or attract one another give germs that Poisson points cannot (Jeulin 2021,
§5.7–5.8). `germ_grain` puts spheres on them, and `voronoi` takes them as germs.

**Strauss and hard-core Gibbs processes** (Strauss 1975; Kelly & Ripley 1976). The density
with respect to Poisson points of unit intensity is `β^n γ^{s(x)}`, `s(x)` the pairs closer
than `R`, `0 <= γ <= 1`: Poisson points of intensity `β` at `γ = 1`, the hard-core Gibbs
process (no pair closer than `R`) at `γ = 0`. A birth–death Metropolis–Hastings chain (Geyer &
Møller 1994) proposes, with probability 1/2 each, a birth at a uniform point `u`, accepted
with `β |W| γ^{t(u, x)} / (n + 1)`, or the death of a point of the pattern, accepted with
`n / (β |W| γ^{t})`, `t` the neighbours within `R`, distances periodic in a periodic box; 60
proposals per expected point. The intensity has no closed form. The Poisson–saddlepoint
approximation (Baddeley & Nair 2012), `λ = β e^{-λ G}`, `G = (1 - γ) |B_R|`, i.e. `λ = W(βG)/G`,
sets `β` from the intensity asked; it is within 3 % at `γ = 0.5` and overshoots by 10 % at
the hard core at moderate densities, more at high ones (0.375 for 0.5 asked at a packing of
hard balls of 0.26).

**Determinantal processes, Gaussian kernel** (Macchi 1975; Lavancier, Møller & Rubak 2015).
The kernel `C(h) = ρ exp(-|h|²/α²)` gives the intensity `ρ` and the pair correlation `g(r) = 1 -
exp(-2 r²/α²)` exactly, for `α <= α_max = 1/(√π ρ^{1/d})`. On a periodic box of sides `L`
the kernel's eigenfunctions are the waves `e^{2πi k·x/L}`, its eigenvalues `φ(k/L)`, `φ(ω) =
ρ (√π α)^d e^{-π² α² |ω|²}` its Fourier transform. Each wave is kept with the probability of
its eigenvalue; the points are drawn one by one from the projection kernel of the kept waves
(Hough et al. 2006), each by rejection: a uniform point is kept with the share of its wave
vector left orthogonal to those of the points drawn. `range` is `α / α_max`.

**Varying and Cox germs.** Poisson points of an intensity `θ (1 + g (z - z_c)/H)` along `z`
(`g` in `[-1, 1]`, `z_c` and `H` the middle and half height of the domain), by thinning; and
Poisson points of intensity `θ` in the phase 1 of a directing model and `θ × ratio` outside:
a Cox process directed by a random set (§5.5, §6.12). Their Voronoi cells are the Cox–Voronoi
tessellation of §7.4.1 (Fig. 7.2), of mean intensity `θ (p + (1 - p) ratio)`, `p` the fraction
of the directing phase.

**Checked** (`tests/test_point_processes.py`):
- Strauss: Poisson at `γ = 1` (mean and variance of the count); the saddlepoint intensity
  at `γ = 0.5` (6 %) and at the hard core (15 %); no pair within `R` at `γ = 0`;
- determinantal: the intensity (4 %), Ripley's `K` at 0.5, 1 and 1.5 `α` against the closed
  form (12 %; 200 boxes give the pair correlation averaged over shells within 0.03);
- the Voronoi cells of determinantal germs more regular than Poisson–Voronoi cells (the
  variance of their volumes over the squared mean below 0.8 × 0.179);
- gradient germs in the ratio of their intensities; Cox germs in their phase.
