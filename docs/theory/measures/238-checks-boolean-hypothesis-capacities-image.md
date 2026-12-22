# 238. Checks of the Boolean hypothesis on the capacities of an image (`morphology.boolean_checks`)

The envelope test of §232 tests a fitted model against an image by its realizations.
Jeulin (2021, §6.8) tests the hypothesis of a Boolean model otherwise: by properties that
its Choquet capacity must have, whatever the grains. They can only reject. The book allows
no probability of rejection ("We will not use here tests based on a probability of
rejection", p. 178). `boolean_checks` runs them on an image in seconds, without
simulations.

A Boolean model of intensity `θ` and primary grain `A'` leaves a compact set `K` outside its
grains with the probability

$$Q(K) = P(K \subset A^c) = \exp\left(-\theta\,\mathbb{E}\,\mu(A' \oplus \check K)\right),$$

`q = Q(\{x\})` (Jeulin 2021, Eq. 6.3). The checks fall in four classes, each a necessary
condition within a class of models:
- **Convex grains** (§6.8.1). For convex `A'` and `K`, `-log Q(λK)` is a polynomial in `λ`
  of the degree of `K` (Steiner): 1 for segments, 2 for discs and squares, 3 for balls and
  cubes. Its coefficients are mixed volumes of `A'` and `K`, non-negative, and its value at
  0 is `-log q`. The checks:
  - the term of the next degree vanishes;
  - the coefficients are non-negative;
  - the polynomial fitted with a free constant gives `-log q` at size 0.
- **Isotropic convex grains.** The coefficients are `θ` times the mean Minkowski
  functionals of the grain, the same for every convex `K` (Eq. 11.152 in the plane):

  $$-\log Q(K) = \theta\bar V + \theta\bar S\,\frac{M(K)}{4\pi} + \theta\bar M\,\frac{S(K)}{4\pi} + \theta V(K),\qquad
  -\log Q(K) = \theta\bar A + \theta\bar L\,\frac{L(K)}{2\pi} + \theta A(K).$$

  A segment of length `l` has `M = πl`, so `θS̄ l/4` (Eq. 6.13); in the plane `L = 2l`, so
  `θL̄ l/π`. The checks:
  - segments, balls and cubes give one `θS̄` (`θL̄`);
  - balls and cubes give one set of coefficients. This is the finite form of the asymptotic
    test of §6.8.2 (Eq. 6.22), which needs sizes far beyond the grains. There `Q` cannot be
    measured: Boolean spheres at 0.3 give `Q ≈ 10⁻¹⁰` at three radii.
  - the Euler density equals Miles' formula (Eq. 6.16 in the plane, 6.18 in space):

    $$\chi_V = q\left(\theta - \frac{\theta\bar M\,\theta\bar S}{4\pi} + \frac{\pi}{6}\left(\frac{\theta\bar S}{4}\right)^3\right).$$

  - in space, the Euler density of the sections equals Miles' formula for them (Eq. 6.17):

    $$N_A = q\left(\frac{\theta\bar M}{2\pi} - \frac{\pi}{4}\left(\frac{\theta\bar S}{4}\right)^2\right).$$

    This needs no `θ`, the coefficient that the capacities give worst ("sensitive to
    noise", p. 172).
- **Any Boolean model** (infinite divisibility, §6.8.3, Matheron). The checks:
  - `log Q(l)` convex (Eq. 6.25);
  - on points, the inequalities of the second and third order:

    $$q\,Q(h+h') \ge Q(h)\,Q(h'),\qquad q\,Q(h_1,h_2) \ge Q(h_1)\,Q(h_2),\qquad q^3\,Q(h_1,h_2) \le Q(h_1)\,Q(h_2)\,Q(h_2-h_1)$$

    (6.26–6.28), `Q(h₁, h₂)` that of the triplet `{0, h₁, h₂}`;
  - no negative correlation (p. 169): `Q(h) ≥ q²` and `Q(h₁, h₂) ≥ q³`.

  These hold for every infinitely divisible random set, the Poisson varieties included
  (Poisson fibres, §2).
- **Any stationary set:** `Q(l)` convex (Eq. 6.25), a check of the estimates.

The verdict is the widest class that a failed check rejects: not a stationary set, not a
Boolean model, not a Boolean model of convex grains, not one of isotropic convex grains.

**The probes.** The capacities are measured on the image:
- segments of 1, 2, 3... voxels along each axis;
- digital balls (discs in a section): the voxels within a radius, through the distance map;
- cubes (squares) of `n` voxels a side;
- pairs of points along the axes, and triplets `{0, a e_i, b e_j}` in each plane of the axes.

The sizes run while `Q(K)/q` stays above 0.05, within a third of the box for segments and a
quarter for balls and cubes. The lags run to twice the range of the correlations, the first
lag where `|ρ(h)| < 0.05`, within half a block (below).

A digital ball is not the ball of the Steiner formula. At a radius of 5 voxels its hull
has 14 % less volume than the ball. The fits therefore use the Minkowski functionals of
the convex hull of the digital set: volume, surface and integral of mean curvature, the
last summed over the edges of the hull, `M = Σ l_e (π − α_e)/2` with `α_e` the dihedral
angle. On Boolean spheres of 5 voxels a radius, the capacities of digital balls match the
hull's Steiner formula within 4 %, against 5 to 33 % for the nominal radius.

Segments are exact on the lattice. For a convex grain, each translate by one step along a
segment adds the same measure: the overlap of the translates `k` and `j < k` lies in the
translate `k − 1`, by convexity. `-log Q` of digital segments is then linear in their
number of points.

In an image that is not periodic, every term of a check is estimated on the same anchors,
those of its largest configuration of points (a family of sizes on those of its largest
member). Estimated each on its own anchors, the terms do not cancel as they should, and a
Boolean volume failed the third order at 5.1 errors; on common anchors, its margin is 1.9.

**Errors and tolerance.** No p-value is computed. But an image gives estimates, and the
equalities hold only up to their noise. Each check reports its worst point, the margin by
which the property holds there in standard errors, and its tolerance:
- **The errors** are those of the block jackknife (Künsch 1989). The anchors of the
  probes are split into 4 × 4 blocks in a section, 3 × 3 × 3 in a volume, one block left
  out in turn. Every statistic, fits included, is computed again.
- **Their calibration:** on 16 Boolean volumes, the spread of a third-order statistic over
  the realizations is 0.8 to 1.1 times its mean jackknife error, whatever the blocks
  (2³, 3³ or 4³).
- **The tolerance of a check of `n` points** is the quantile of Student's law of `m − 1`
  degrees of freedom (`m` the blocks) that its worst point would exceed by noise alone
  with the probability `10⁻³/n` (Bonferroni; two-sided for an equality). A Boolean image
  fails each check by noise at most once in a thousand: 3.7 errors for one point of a
  volume, 4.1 in a section, 5.1 for the 75 triplets of a volume.
- **Why not a plain number of errors:** beyond the range of the correlations most
  inequalities are equalities, and their points scatter both ways. Over 30 Boolean volumes,
  the 2250 third-order points follow Student's law (3.1 per mille below −3, against 2.9),
  and the worst of the 75 points of an image fell below −3 in six of them (−4.0 once). At a
  fixed 3 errors, one Boolean image in five would fail on its triplets alone.
- **The allowance of the lattice** is added to the tolerance:
  - 5 % of the scale of a check on digital balls and cubes (`rtol`), for the dents between
    the translates of a grain over their points;
  - 25 % of `qθ` for the Euler densities (`euler_rtol`), whose estimates on voxels are
    biased (Jeulin 2021, p. 172; §21).

  Segments, pairs and triplets have none.

**Boolean models pass.** 40 Boolean images: spheres of 5 voxels a radius at 0.3 on 96³
voxels, periodic; spheres of 5.3 voxels on 64³, not periodic; discs of 5 pixels at 0.4 on
300², periodic or not. None fails a check. Their parameters come back within their errors:
- `θS̄` within 0.4 to 6 % on 64³ voxels, its error 4 to 7 %;
- `θM̄` within some 12 %;
- `θ`, the cubic coefficient, from 0.4 to 1.9 times the truth over four volumes. It is the
  coefficient that the book calls sensitive to noise, and Miles' formula in space inherits
  it through its error.

**Other models fail what their structures break** (64³ voxels):

| Image | Verdict | Checks failed (margin, in errors) |
|---|---|---|
| Hard spheres, radius 5.3 voxels, at 0.25 | not a Boolean model | the third order (6.27), −9.2; balls not a cubic, −4.3; Miles' formula, −7.7 |
| Gaussian excursion, at 0.35 | not a Boolean model of convex grains | balls not a cubic, −5.3; Miles' formula, −32.6 |
| Voronoi mosaic, 150 cells, at 0.4 | not a Boolean model of isotropic convex grains | Miles' formula alone, −17.4 |

A binary mosaic keeps the inequalities of infinite divisibility on these images. The
Boolean model is the limit of unions of independent mosaics (Proposition 6.1). But the
mosaic's Euler density is not that of Boolean grains.

**Images** (`examples/boolean_checks.py`):

| Image | Checks | Envelope test (§232) |
|---|---|---|
| The tutorial's scan of hard spheres (segmented) | not a Boolean model: third order −9.9, `Q(h₁, h₂) ≥ q³` −6.0, Miles' formula −24.5 | Boolean spheres rejected (p = 0.05) |
| Boolean spheres through the same imaging | Miles' formula alone fails, −4.2 | — |
| Diggle's heather, Diggle's 10 cm | not rejected | Boolean discs not rejected (p = 0.50) |
| The heather, 256 × 512 and 778 × 1570 | not a Boolean model of convex grains: `-log Q(l)` along x extrapolates below `-log q`, −4.8 and −5.1; `log Q(l)` stays convex | Boolean discs rejected on 256 × 512 (p = 0.025) |
| The sphere pack, grains | not a Boolean model: negative correlations, `Q(h) ≥ q²` −13.6 at 4.2 (1.2 radii), third order −16.6, `Q(h₁, h₂) ≥ q³` −18.5 | Boolean spheres rejected (p = 0.025) |
| The sphere pack, pores | not a Boolean model: eleven of the sixteen checks fail | — |
| The Fontainebleau sandstone, pores (central 160³) | not a Boolean model: `log Q(l)` concave at small lengths along the three axes (−4.4, −3.8 and −6.3 errors at a step of 8 voxels); also `-log Q` at 0, −5.0, one set of coefficients for balls and cubes, −4.7, and Miles' formula, −27.8 | Poisson fibres not rejected (p = 0.075) |
| The Fontainebleau sandstone, grains | Miles' formula alone fails, −5.4 | — |

What the table shows:
- **Hard spheres and the sphere pack** fail where their grains repel: a negative
  correlation is something no Boolean model has. The envelope test rejects their Boolean
  models on their Euler densities; the checks say why.
- **The heather:** both agree on the digitizations. The finer ones resolve chords of the
  gaps that are not exponential at small lengths, `log Q(l)` convex but not linear. A
  Boolean model of non-convex grains is not rejected; one of discs is.
- **The pores of the Fontainebleau sandstone:** `Q(l)` is the lineal path of the quartz.
  It is log-concave at small lengths: fewer short chords of quartz than any infinitely
  divisible set has. Every Boolean model and every Poisson variety of the pores is
  rejected, the Poisson fibres included, which the envelope test (two-point functions and
  capacities, compared with realizations) let pass.
- **Its grains** are not rejected as a Boolean model of grains that need not be isotropic
  or convex: few probes fit in the pores (`q = 0.147`), no cube at all.
- **Through an imaging**, the Euler density is that of the segmented image, not of the
  structure. The blur and the threshold bridge and erode the grains, and Boolean spheres
  fail Miles' formula alone (−4.2). With a segmented scan, read the verdict of the class
  "isotropic convex grains" with care.

Run times: 2 to 5 s on 96³ voxels, 20 to 35 s on 160³, 9 s on the 778 × 1570 heather.

**Checked** (`tests/test_boolean_checks.py`):
- **The hulls:** the digital ball of radius 1, a regular octahedron of edge √2 (`M = 12√2
  (π − arccos(−1/3))/2`, `S = 4√3`, `V = 4/3`); a cube, a square, segments and a flat
  square in space; the boxes in closed form.
- **The Euler terms:** anchored at their first voxel, they sum to the library's Euler
  characteristic, in a volume and in a section, periodic or not.
- **The block jackknife:** the estimates without each block; the error of a mean of equal
  blocks is that of the means of its blocks; the anchors of a probe that leaves a box that
  is not periodic.
- **Boolean models pass:** discs in a section, periodic or not; spheres in a periodic
  volume, and in one that is not, which failed the third order when its terms had their
  own anchors. They give back `θL̄`, `θ` and `θS̄` within three of their errors.
- **The other models fail:** hard spheres the third order (not a Boolean model); the
  Gaussian excursion the cubic of balls (not of convex grains); the Voronoi mosaic Miles'
  formula alone (not of isotropic convex grains).
- **The report:** its checks and classes; the tolerances, larger for more points, or fixed
  (`z`); the table and the dictionary; refusals (a phase absent or everywhere, fewer than
  two blocks); a small image leaves checks undecided.
