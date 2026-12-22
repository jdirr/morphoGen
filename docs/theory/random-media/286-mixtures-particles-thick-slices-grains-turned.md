# 286. Mixtures of particles in thick slices, and grains turned by a Fisher law (`models.thick_slice`)

The image in transmission of a thick slice is a dilution random function of the chords of its
grains (§264). With several kinds of grains, independent, of intensities `θ_i` and absorptions
`μ_i`, the image is the sum of the images of the kinds, its mean `Σ θ_A,i μ_i E V_i` and its
centred covariance `C(h) = Σ_i θ_A,i μ_i² g_i(h)` (15.16, 15.17): with one absorption, the
transitive covariograms averaged over the frequencies of the kinds, as Jeulin (2021, §15.6.3)
says. `slice_mixture` is the union of independent `thick_slice` models (its `kinds`); its
default two kinds, large flat boxes and small rods, follow the two sizes of boehmite particles
of Fig. 15.3, "not uniformly oriented". The orientation `fisher` turns the edge `e` of a grain
about the beam by a Fisher law of concentration `κ`, `cos θ = 1 + ln(u + (1 − u) e^{−2κ}) / κ`
(`u` uniform), `E cos θ = coth κ − 1/κ`, the azimuth and the twist uniform; `κ = 0` is isotropic.
Checked: `E cos θ` within 0.005 of `coth κ − 1/κ` (κ = 0, 3, 30); the mean and covariance of the image of six
realizations within 1 % and 3 %.
