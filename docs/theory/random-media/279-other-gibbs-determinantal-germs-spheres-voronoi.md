# 279. Other Gibbs and determinantal germs, of spheres, Voronoi and Laguerre cells (`kernels.point_processes`, `models.germ_grain`, `models.tessellation`)

Jeulin (2021, §5.7) writes a Gibbs point process by its pair potential: the density
`f(x_1, …, x_n) ∝ β^n Π_{i<j} e^{-Ψ(x_i - x_j)}` with respect to the Poisson process, and the
Papangelou intensity `λ(u | x) = β Π_i e^{-Ψ(u - x_i)}`. The Strauss process (§279) is one
step. Other potentials:

* **Steps** (multiscale Strauss): `e^{-Ψ(r)} = γ_k` for `r_{k-1} < r ≤ r_k`, `γ_k ∈ [0, 1]`,
  and 1 beyond the last radius. A hard core (`γ_1 = 0`) is allowed for the first step only.
* **Soft core** (Ogata & Tanemura 1984): `Ψ(r) = (σ/r)^{2/κ}`, `0 < κ < 2/d` (in 3D, κ < 2/3),
  cut where `Ψ < 10^-3`, at `σ 10^{3κ/2}`. Small κ approaches a hard core of diameter σ.
* **Saturation** (Geyer 1999): `f ∝ β^n Π_i γ^{min(s, t_i)}`, with `t_i` the number of other
  points within `r` of `x_i`. It is a proper density for any `γ > 0`: γ < 1 inhibits and
  γ > 1 clusters. With `s` above every `t_i`, it is the Strauss process of interaction `γ²`
  (each pair counts twice). At a high activity every point has `s` neighbours or more and
  `λ(u | x) → β γ^s`: close to a Poisson process of that intensity, so the clusters only
  show at a low activity. The models' `intensity` is then the activity β.

**The chain.** A birth–death Metropolis–Hastings chain (Geyer & Møller 1994) on the window
`W`, started empty, periodic or not. A birth at a uniform `u` is accepted when
`log U < log β + log|W| + log λ(u | x) - log(n + 1)`. The death of a uniform point is
accepted when `log U + log β + log|W| + log λ(x_i | x \ x_i) < log n`. The run lasts 60
sweeps of the expected number of points.

**The activity of an intensity.** The Poisson–saddlepoint approximation (Baddeley & Nair
2012) gives `λ ≈ W(β G)/G`, with `W` Lambert's function and
`G = ∫ (1 - e^{-Ψ(h)}) dh`. Its inverse is `β = λ e^{λ G}`. For steps,
`G = Σ_k (1 - γ_k) |B_1| (r_k^d - r_{k-1}^d)`. For the soft core, with `t = (σ/r)^{2/κ}` and
an integration by parts:

`G = |B_1| σ^d ∫_0^∞ (1 - e^{-t}) (κd/2) t^{-κd/2-1} dt = |B_1| σ^d Γ(1 - κd/2)`.

The models flag this intensity as approximate (`intensity_is_approximate`). It is 0.2788
against 0.2788 simulated for one step, 3.5 % off for the soft core and 6 % off for a hard
core followed by a step.

**Determinantal kernels.** A stationary determinantal process is defined by its covariance
`C` (§5.8, after Lavancier, Møller & Rubak 2015). It exists if and only if its spectral
density `φ(ω) = ∫ C(h) e^{-2πi ω·h} dh` lies in `[0, 1]`. This bounds the range `α` by
`α_max`, where `φ(0) = 1`. With `r = |h|` and `w = |2π α ω|`:

| kernel | `C(r)` | `φ(ω)` | `α_max` |
| --- | --- | --- | --- |
| Gaussian | `ρ e^{-(r/α)²}` | `ρ (√π α)^d e^{-(π α |ω|)²}` | `ρ^{-1/d}/√π` |
| Whittle–Matérn (ν) | `ρ 2^{1-ν}/Γ(ν) (r/α)^ν K_ν(r/α)` | `ρ Γ(ν + d/2) (2√π α)^d / (Γ(ν) (1 + w²)^{ν+d/2})` | `[Γ(ν)/(Γ(ν + d/2) ρ)]^{1/d} / (2√π)` |
| Cauchy (ν) | `ρ (1 + (r/α)²)^{-ν-d/2}` | `ρ (√π α)^d 2^{1-ν} w^ν K_ν(w) / Γ(ν + d/2)` | `[Γ(ν + d/2)/(Γ(ν) ρ)]^{1/d} / √π` |

The intensity is `ρ` and the pair correlation `g(r) = 1 - (C(r)/ρ)²`: 0 at contact and 1 far
away. Whittle–Matérn with ν = 1/2 is exponential. Large ν and Cauchy's large ν both approach
the Gaussian kernel. The models set `α = dpp_range · α_max` (0.9 by default).

**Simulation.** The spectral algorithm on a periodic box of sides `L`: the Fourier
coefficients `φ(k/L)`, `k ∈ Z^d`, each wave kept with probability `min(φ(k/L), 1)`, then the
points drawn by the projection algorithm of Hough et al. (2006). The frequencies are cut
where the expected number of kept waves beyond them falls under 0.5 % of the points. The
intensity is therefore exact to 0.5 %, and to machine precision for the Gaussian kernel,
whose tail is negligible.

**Cells.** `voronoi` and `laguerre` take the same germs (`strauss`, `multiscale`,
`soft_core`, `saturation`, `determinantal`, `cox`), with the interaction radius defaulting
to half the mean spacing `θ^{-1/3}/2`. The Laguerre weights are `r²`, drawn from the law of
radii. The mean cell volume is `1/θ`: exact for determinantal germs, approximate (flagged)
for Gibbs germs, and the mean intensity for Cox germs.
