# 223. Trusting a learned law: held-out paths, its domain, conformal bands and its break-even count (`learning.trust`)

A learned law (§57) gives a stress for every strain, whether its data held such strains
or not, and the error of its validation paths is not that of new paths: these paths chose
the parameters kept. `learning.trust` adds four checks: the errors of paths held out of
the whole training, the domain of the training strains with a guard on the points of the
law, a conformal band of its stresses over whole paths, and the number of new paths from
which the law costs less than the behaviour it learned.

**Held-out paths.** `Dataset.partition(validation, test, calibration, seed)` draws one
permutation of the `n` paths (`numpy.random.default_rng(seed)`) and takes, from its
start and in this order, the validation, test and calibration paths: `max(round(f n), 1)`
paths for each positive fraction `f`, the validation paths at most `n - 1`. The training
keeps the rest, at least one path (and the fractions sum to less than 1). The validation
paths come first, as many as `split(validation, seed)` took, so that `split` is
`partition` without test nor calibration paths and the configurations without them
train the same models as before, to the bit. The validation error is the least
validation loss over the epochs (early stopping, §57): the minimum of a noisy curve,
biased low, and more so when it also chooses among models. The test paths, which neither
the gradients nor the stopping see, give an unbiased estimate of the error of the law on
new paths drawn by the same generator (`summary["test"]`, and `model.metadata["test"]`).

**The domain of the training strains.** Of the strains `e_i` of all the points of the
training paths (Voigt's components, engineering shears; in finite strains the
Green-Lagrange strain, which the seam passes to every model, §57), `Domain.from_data`
keeps the box `[l_c, h_c]` of each component and the ellipsoid of their mean `m` and
covariance `Σ`. The excess of a strain over the domain is

$$\chi(e) = \max\left(\max_c \frac{\max(l_c - e_c,\ e_c - h_c,\ 0)}{w_c},\ \frac{d(e)}{R} - 1\right), \qquad d(e) = \sqrt{(e - m)^{\mathsf T}\, \Sigma_\phi^{-1}\, (e - m)},$$

with `R = max_i d(e_i)`, the distance of the farthest training strain, the widths `w_c =
max(h_c - l_c, φ max_k (h_k - l_k))` and the covariance `Σ_φ = Σ + φ² λ_max M`, where `φ
= 10⁻³` (`FLOOR`), `M = diag(1, 1, 1, 2, 2, 2)` and `λ_max` is the largest variance of
`Σ` in Mandel's components (the largest eigenvalue of `M^{-1/2} Σ M^{-1/2}`): a variance
`c` in each of Mandel's components, of shears `√2 ε_ij`, is a variance `2c` of the
engineering shears `2 ε_ij`, so that `φ² λ_max M` is isotropic. The excess is zero
inside the box and the ellipsoid, 1 at twice the distance of the farthest training
strain (or a width beyond the box), and NaN for a strain that is not finite
(`Domain.excess`; `contains(e, margin)` is `χ ≤ margin`). The box catches a component
beyond its range; the ellipsoid catches the strains inside the box but across the
correlations of the data. Isochoric paths (`volumetric: 0`) fill a box that holds a
swelling of the size of their deviators, while their covariance has no variance along
the volumetric strain: with `Σ_φ` this direction is thin (a standard deviation of `φ
√λ_max`) rather than missing, and a swelling of 0.2 % in each direction has an excess
above 10. A component that the data never drive has a box of width `φ` times the largest
and the variance `φ² λ_max`: its round-off passes, any strain of it does not. The domain
goes to the metadata of the model (`model.metadata["domain"]`, JSON), and the share of
the points of each held-out set outside it to the summary of `learn`.

**Turned domains.** With `rotate` the training turns its paths (§57), and the domain is
that of the turned strains. With `rotate: cubic`, the 24 rotations of the cube turn the
`m` training strains (`24 m` points). With `rotate: true`, every rotation, in closed form.
A turned strain `R ε Rᵀ` has its normal components between its least and largest
principal strains, `ε_III ≤ ε_jj ≤ ε_I`, and its engineering shears within `±(ε_I -
ε_III)`, the largest shear of the strain, so that the box of all the turned strains is
`[min ε_III, max ε_I]` for the normal components and `±max(ε_I - ε_III)` for the shears,
over the training strains. Over uniform rotations, the turned strain `v I + R D Rᵀ` (`v =
tr ε/3`, `D` the deviator) has the mean `v̄ I` and the isotropic covariance

$$\operatorname{cov}(\varepsilon_{ij}, \varepsilon_{kl}) = \operatorname{var}(v)\,\delta_{ij}\delta_{kl} + \frac{s}{10}\left(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk} - \frac{2}{3}\,\delta_{ij}\delta_{kl}\right), \qquad s = \overline{D : D},$$

since the mean of `R D Rᵀ ⊗ R D Rᵀ` is the isotropic tensor of trace `D : D` that
vanishes when `i = j` is contracted (a deviator). In Voigt's components the normal
variances are `var(v) + 2s/15`, the covariances of two normal components `var(v) -
s/15` and the variances of the engineering shears `2s/5`. The regularization being
isotropic too, the distance of a strain to the mean depends on its volumetric strain
and on the norm of its deviator only, and the radius is that of the training strains
themselves. Both domains hold every turned training strain, to round-off, and more:
they bound the turned strains, they do not describe them.

**The guard.** The points of a learned law check the strain that its model sees, the
thermal strain taken out and in the axes of the material (§57), at every integration:
`Domain.outside` counts, in one compiled loop over the points, those of an excess above
`τ = 10⁻³` (`TOLERANCE`), and returns the largest excess. The points keep the count
(`LearnedPoints.outside`) and the largest excess (`LearnedPoints.excess`). With `guard:
warn`, the default, they warn once (`DomainWarning`: the number of points outside, of
the points integrated and the largest excess); with `raise` they raise a `ValueError`
at the first evaluation outside; with `off` they keep silent; a model without a domain
(trained outside `learn`) is not guarded. The count is that of the evaluations, not of
the converged states: the iterations of Newton's method and the divided steps count, and
the first iteration of a step starts at the strain of the step before. A step that heats
a free point by `ΔT` thus shows its model the mechanical strain `-α ΔT` at its first
iteration: a free thermal expansion of 5 % in one step trips the guard (an excess of
23), in steps of 0.05 % it does not. The guard costs 1.2 µs a call at one point, against
43 µs for a step of a recurrent network of 32 states (3 %), and 6.7 ms for 10⁵ points,
against 1.5 s (0.5 %).

**Conformal bands.** The score of a path is its largest gap relative to the scales `λ_c`
of the stress components,

$$s = \max_{t,\ c} \frac{|\hat\sigma_c(t) - \sigma_c(t)|}{\lambda_c},$$

over its points `t` and the components `c` (`path_scores`), infinite where the model
gives a stress that is not finite; `λ_c` is the root mean square of the component over
the training paths (`stress_scales`: a component unloaded, below `φ` times the largest,
takes the largest). Of the scores of the `n` calibration paths, sorted `s_(1) ≤ … ≤
s_(n)`, the band at the level `1 - α` is

$$q = s_{(k)}, \qquad k = \lceil (n + 1)(1 - \alpha) \rceil, \qquad |\hat\sigma_c(t) - \sigma_c(t)| \le q\,\lambda_c \ \text{ at every point } t \text{ and in every component } c,$$

and `q = ∞` when `k > n`, that is for `n < (1 - α)/α` (fewer than 9 paths at 0.9, 19 at
0.95, 99 at 0.99), which a warning says. If the calibration paths and a new path are
exchangeable (drawn alike by the same random generator, none of them among the
training and validation paths, which give the model and the scales), the rank of the
new score among the `n + 1` is uniform, and

$$1 - \alpha \ \le\ P\big(s_{n+1} \le q\big)\ =\ \frac{k}{n + 1}\ <\ 1 - \alpha + \frac{1}{n + 1}$$

for scores without ties (ties raise the probability): split conformal prediction (Vovk,
Gammerman & Shafer 2005; Lei, G'Sell, Rinaldo, Tibshirani & Wasserman 2018). The score
is the largest gap of a whole path, so that the band holds at all its points and in all
its components at once: the points of a path are not exchangeable (each follows from the
ones before), the paths are. The guarantee is marginal, over the draws of the
calibration paths and of the new path. For given calibration paths, the coverage of the
band is `F(q)`, `F` the law of the scores; for a continuous `F` it is distributed as
`Beta(k, n + 1 - k)`, of mean `k/(n + 1)` and of standard deviation 0.090 for 9
calibration paths at 0.9, 0.065 for 19 and 0.049 for 32. The band says nothing of a
given path, nor of paths of another kind: other amplitudes, components, rates or
histories, the paths of the points of a structure. With the scales of the calibration
paths themselves (`conformal_band` without `scales`), each score depends on all the
calibration paths and the guarantee is approximate; `learn` takes the scales of the
training paths, fixed beforehand. The coverage of the test paths (`Band.covers`,
`summary["band"]["coverage"]`) checks the band on paths that it did not see.

**The break-even count.** For `N` new paths the model costs `n_s t_s + t_train + N
t_inf`, its data `n_s` paths solved in `t_s` each, its training `t_train` and its
prediction of a path `t_inf`, against `N t_s` for the behaviour it learned. It pays off
beyond

$$N^* = \frac{n_s\, t_s + t_{\mathrm{train}}}{t_s - t_{\mathrm{inf}}} \qquad (N^* = \infty \ \text{ for } t_{\mathrm{inf}} \ge t_s)$$

(`break_even`). `learn` measures `t_s` as the time of its data over their number of
paths, `t_train` as that of the training and `t_inf` as that of the prediction of all the
paths of the data at once over their number (`summary["cost"]`). For `t_s ≫ t_inf`, `N*
≈ n_s + t_train/t_s`: the model pays off once it has answered as many new paths as it
learned from, and the paths that could have been solved during its training. The von
Mises material point of the page on behaviours (160 paths, `t_s = 3.7 ms`, `t_train =
2.5 s`, `t_inf = 57 µs`) pays off beyond `N* ≈ 840` paths, about five times its data,
since its training takes as long as some 660 solutions. `t_inf` is the time of the model
along given strain paths, not that of a learned law in a solver, which calls its model
at each iteration of Newton's method.

**Checked** (`tests/test_learning_trust.py`): the partition is disjoint and whole, each
path with its strains and stresses, reproducible by its seed, one path at least in each
set, its validation paths unmoved by test and calibration paths and, without them, the
sets of `split` for four fractions and seeds; fractions that leave no training path are
refused. The domain of 400 strains, two of their components correlated, holds them (the
farthest on the ellipsoid, an excess below 10⁻¹²) and the points halfway to their mean,
gives a strain beyond the box its excess over the width (10⁻¹²) and a strain inside the
box but across the correlation an excess above 5; read back from JSON it gives the same
excesses, NaN for the strains that are not finite, and `outside` gives the number and
the largest of the excesses above a margin; with 33 and 23 never driven, a strain of 33
of 10⁻⁴ has an excess above 1 and the round-off (10⁻¹⁶) none to speak of (below 10⁻⁹);
isochoric walks give a swelling of 0.2 % inside their box an excess above 10. The cubic
domain holds the strains turned by the 24 rotations of the cube (10⁻¹²) and the
isotropic one randomly turned strains (10⁻⁹), which the domain of the strains themselves
does not (an excess above 1); 50 turnings of a strain have the same distance to the
isotropic mean (10⁻⁹). The quantiles of four scores at the levels 0.5, 0.6, 0.75 and 0.8
are the `⌈(n + 1) level⌉`-th scores, the largest gaps of the paths, of either sign; four
paths give an infinite band at 0.9, with the warning; bands, infinite ones too, are read
back from JSON; a recurrent model scores each path from its natural state. Over 1000
draws of 9 and of 19 calibration paths, against 100 new paths each (gaps of a scale
drawn from a lognormal law path by path), the bands at 0.9 hold over 0.8995 and 0.9028
of the new paths on average (0.8986 and 0.9021 with the scales of the calibration
paths), `k/(n + 1) = 0.9` within 0.015. `learn` with 30 paths (9 for the training, 6
for the validation, 6 for the test and 9 for the calibration) gives the errors of the
test paths of its partition, the 8th of the 9 scores as the quantile at 0.8 in the
scales of the training paths, the domain, the band and the test errors in the file of
the model, and the break-even count of its times; without test nor calibration paths it
trains the parameters of before, to the bit; its command prints the test errors, the
band and the cost. A perceptron learned on walks of 1 % warns once along a tension to
10 % at a material point, raises with `raise`, and keeps silent with `off`, inside its
domain, along a free thermal expansion of 5 % in 100 steps and without a domain; its
points count 4 points outside after two integrations of 3 points of which 2 lie
outside, with a single warning and the largest excess; heated by 500 K at 10⁻⁴ K⁻¹, a
strain of 5 % in each normal direction is inside (its mechanical strain zero) and a zero
strain outside (a mechanical strain of -5 %). The break-even count is `500/3` for 100
paths of 2 s, a training of 50 s and 0.5 s a prediction, and infinite when a prediction
costs as much as a solution.
