# 264. Images in transmission of thick slices: a dilution random function of chords (`models.thick_slice`)

Grains deposited at random in a slice absorb the electrons that cross it along `z`; the
logarithm of the intensity is `Z(x) = μ ∫ 1_A(x, z) dz` (Jeulin 2021, §15.6, p. 537–539: TEM
images of boehmite nanoparticles). Counting each grain on its own, `Z(x) = μ Σ_k t_k(x − x_k)`,
`t_k` the chord of the grain `k` along `z` (15.15): a dilution random function of the plane of
intensity `θ_A = θ e`. Its mean is `θ_A μ E[V]` (the chords integrate to the volume) and its
centred covariance `C(h) = θ_A μ² g(h)` (15.16), `g(h) = E ∫ t(x) t(x + h) dx` the transitive
covariogram of the chords (15.17):
- aligned boxes of edges `L, l, e`: `E[e²] E(L − |h_x|)^+ E(l − |h_y|)^+`;
- spheres: a quadrature of `∫ t(x) t(x + h) dx` over the disc, `g(0) = 2π R^4`;
- boxes turned about `z` or at random: the numerical method of §15.6.3, the chords of 400
  drawn grains on a fine grid and the autocorrelation of each image by Fourier transforms.

`thick_slice` draws the grains (boxes or spheres) on Poisson points of the slice, the domain's
thickness along `z`; `projection` gives the image, the chords of every grain (overlaps counted
twice, as the dilution model has them).

**Checked**: the chords of a box (its thickness on its footprint; their integral its volume);
the mean and the covariance at 0 and 1 of images of aligned boxes, boxes turned about `z` and
spheres within 4 % and 8 % (`tests/test_jeulin_applications.py`); turned at random, the
numerical covariogram within 0.01 of the images.
