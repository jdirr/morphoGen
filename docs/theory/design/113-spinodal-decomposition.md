# 113. Spinodal decomposition (`spinodal`)

A mixture quenched inside its spinodal separates into two phases by the Cahn–Hilliard
equation (Cahn & Hilliard 1958; Cahn 1961) of the composition `c` (`−1` and `1` the phases
at equilibrium), of the free energy `∫ f(c) + (κ/2)|∇c|²`, `f(c) = (c² − 1)²/4`:

    ∂c/∂t = ∇²(f'(c) − κ∇²c),        f'(c) = c³ − c

(the mobility and the scales of time and of `κ` taken as units). About the mean composition
`c̄`, inside the spinodal (`f''(c̄) = 3c̄² − 1 < 0`, `|c̄| < 1/√3`), the fluctuations of the
wave number `k` grow at the rate `ω(k) = −k²(f''(c̄) + κk²)`, the fastest at `k_m =
√(−f''/2κ)`, of the wavelength `λ_m = 2π/k_m` and the rate `ω_m = f''²/4κ`; the phases then
separate, their pattern coarsening as `t^{1/3}` (Lifshitz & Slyozov 1961; Huse 1986),
and the fraction of the phase 1 tends to the lever rule `p = (1 + c̄)/2`. The equation is
integrated on a periodic grid by the semi-implicit Fourier spectral method with a
linear stabilization `S = 2` (Chen & Shen 1998; Zhu, Chen, Shen & Tikare 1999),

    ĉ^{n+1} = (ĉ^n (1 + Δt S k²) − Δt k² F[f'(c^n)]) / (1 + Δt S k² + Δt κ k⁴),

of the steps `0.01/ω_m` at first (the linear stage resolved) growing by 2 % a step up to
`1/ω_m`; the mean composition, the mode `k = 0`, is kept exactly. The model takes the
fraction of the lever rule (0.212 to 0.788: the spinodal), the wavelength `λ_m` as the
unit of length (`resolution` points of the grid, `κ = |f''| (resolution/2π)²/2` in grid
units), the age of the pattern (`coarsening`, the time in units of `1/ω_m`) and the
amplitude of the initial fluctuations; a domain that is not periodic is a window of a
periodic box larger by a wavelength on each side. The realization is the composition on
its grid, interpolated between its points: the phase 1 is `c > 0`, its implicit function
`−c` over the median of the gradient of `c` across the interfaces, as the images of §107;
the summary gives the length `2π/k*` of the pattern from the peak `k*` of its radially
averaged structure factor.

Checked (`tests/test_spinodal.py`): on 96³ points of a symmetric mixture at the age 3,
the peak of the structure factor at `k_m = 2π/12` within a bin (0.505 for 0.524); the free
energy decreasing at every step and the mean composition kept to `10⁻¹²`; from the age 20
to the age 160 the length of the pattern doubling, `8^{1/3}`, within 10 % (2.005); the
fraction of a realization at the age 10 within 0.02 of 0.5 (0.5007), its pattern 1.19
wavelengths long; a window of an off-critical mixture (0.4); round trips.
