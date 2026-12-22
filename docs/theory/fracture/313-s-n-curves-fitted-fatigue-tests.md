# 313. S–N curves fitted to fatigue tests whose run-outs are kept (`homogenization.sn_curves`)

A fatigue test gives a stress `S` and the number of cycles `N` its specimen lasted, or
the number after which it was stopped unbroken: a *run-out*. Over the range of finite
lives, `log N` is linear in `log S` and scattered about the line normally (Basquin 1910;
ASTM E739):

$$
y = \log_{10} N = a - m \log_{10} S + e, \qquad e \sim \mathcal{N}(0, s^2),
$$

`m` the slope of the curve (3 for welded joints, 5 to 15 for plain metals) and `s` the
scatter of the lives. `SNCurve(strength, slope, cycles, knee, after)` is the stress
`S(N) = strength (cycles / N)^{1/m}` that lasts `N` cycles, given at `cycles` (2 × 10⁶ by
default); beyond a `knee` the stress falls with a second slope `after` or stays at the
endurance limit, below which the life is infinite.

**Run-outs kept** (`fit_sn`). A run-out stopped at `N_r` says that the life at its stress
exceeds `N_r`: it enters the likelihood by the survival function of its life, where a
failure enters by the density of its own (a right-censored observation, the model of
Tobin 1958),

$$
L = \prod_{\text{failures}} \frac{1}{s}\,\varphi\!\left(\frac{y_i - \mu_i}{s}\right)
\prod_{\text{run-outs}} \left[1 - \Phi\!\left(\frac{y_i - \mu_i}{s}\right)\right],
\qquad \mu_i = a - m \log_{10} S_i .
$$

Dropping the run-outs, or taking them for failures, biases the lives down at the low
stresses where most tests run out, the stresses that design reads. The posterior of
`(a, m, s)` is drawn by Gibbs' sampler with the lives of the run-outs as unknowns (data
augmentation: Tanner & Wong 1987; Chib 1992): given `(a, m, s)`, each such life is drawn
from the normal law of its life truncated below at its run-out (by the inverse of its
survival function, in logarithms: `-Φ⁻¹(log u + log Φ(-z))`, with no underflow in the far
tail); given the lives, `(a, m)` is drawn from the normal law of the linear regression
and `s²` from `SSR / χ²_n`. The priors are flat on `a` and on `m`, or normal on `m`
(`slope_prior`), or `m` held (as the IIW holds 3 for welds), and Jeffreys' on the scatter,
`p(s²) ∝ 1/s²`. Without run-outs and with `m` free and flat, the posterior is the
normal–inverse-χ² law on `n − 2` degrees of freedom and is drawn exactly. The draws
follow from the seed: the same at each call. The `estimate` is the maximum of the
censored likelihood (times the prior of the slope), found by the simplex then BFGS.

**Survival and confidence.** At a stress `S`, the life that a share `p` of the specimens
outlast is `log N_p = μ(S) − z_p s`; read with a confidence `γ` it is the `1 − γ`
quantile of its posterior (`SNFit.life`). The characteristic curve of the IIW and of
EN 1993-1-9 is that of `p = 0.95` read with `γ = 0.75`, drawn parallel to the median
through its strength at 2 × 10⁶ cycles, the FAT class of a weld (`SNFit.characteristic`,
`SNFit.strength`). With the flat priors and no run-out, the posterior of
`(ŷ_0 − (μ_0 − z_p s))/ŝ` is that of the pivot of the frequentist, so that the posterior
quantile is the one-sided tolerance limit exactly (Owen 1968):

$$
\log N_{p,\gamma}(x_0) = \hat{y}_0 - K \hat{s}, \qquad
K = \sqrt{h}\; t'_{n-2,\; z_p/\sqrt{h}}(\gamma), \qquad
h = \frac{1}{n} + \frac{(x_0 - \bar{x})^2}{S_{xx}} .
$$

**ASTM E739** (`astm_e739`). The least-squares line of the failures,
`log N = A + B log S`; the scatter `ŝ` on `n − 2` degrees of freedom; the intervals of `A`
and `B` (Student's t); the band of the whole median line (Working and Hotelling),
`± sqrt(2 F_{2, n−2}(P)) ŝ sqrt(h)`; the replication `100 (1 − l/n)` of `l` stress levels;
and the test of linearity, the scatter of the means of the levels about the line against
that of the replicates about their means,
`F = [Σ n_i (ȳ_i − ŷ_i)² / (l − 2)] / [ΣΣ (y_ij − ȳ_i)² / (n − l)]` against
`F_{l−2, n−l}(P)`.

*Checked.* The curve and its inverse to `1e-12`, its knee, its endurance limit and its
second slope. Without run-outs, on twenty tests drawn from a known curve: the estimate is
the least-squares line with `s` on `n` degrees of freedom (`1e-6`), and the
characteristic life at three stresses is the noncentral-t limit above within `2e-3` in
`log N` (40 000 exact draws). With 16 run-outs among 50 tests stopped at 3 × 10⁶ cycles:
the slope found within 2.5 posterior deviations of the truth, the strength at 2 × 10⁶
within 3 %, the life at the lowest stress within 25 %, where dropping the run-outs or
taking them for failures underestimates it by half; the estimate is a maximum of the
censored likelihood (its gradient below `1e-2`, every neighbour lower). The slope held
and a tight prior on it. E739 against scipy's least squares, its band, the replication,
the test passed by a line and failed by a curved set of tests.

*Limits.* The scatter is the same at all stresses (no heteroscedastic model); the knee
is given, not fitted; the random fatigue-limit model of Pascual and Meeker (1999), which
lets each specimen have its own endurance, is not implemented.
