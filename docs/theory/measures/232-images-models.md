# 232. From images to models: the imaging, the global envelope test, spheres from their sections, and public benchmarks (`morphology.identification`, `validation.digital_rocks`, `validation.mechanical_mnist`, `validation.heather`)

The identification of §106 fits candidate models to an image and ranks them. Four additions
link it to the images of experiments.

**The Poisson mosaic among the candidates.** The cells of isotropic Poisson planes of area
`S_V^h` per unit volume, each of the phase with the probability `p` (§227): their interfaces
are the facets between cells of the two phases, `S_V = 2pq S_V^h`. The fit is
`S_V^h = S_V/(2pq)`, which scales as the inverse of a length. Its realizations are not
periodic, isotropic planes not wrapping around a periodic box.

**Models measured through the imaging.** A segmented scan is not the structure: the blur of
the partial volumes and of the beam, the noise and the thresholds round the particles off
and bias the fraction and the specific surface. A model fitted to them would be fitted to
the bias. `identify(..., imaging=f)` passes each realization through the same chain `f`
before measuring it, and calibrates the fraction of the model with its length:

$$p_{\text{model}} \leftarrow p_{\text{model}} + p_{\text{image}} - p_{\text{simulated}},\qquad
\ell \leftarrow \ell\,\frac{S_V(\text{simulated})}{S_V(\text{image})}.$$

Take a scan of hard spheres of radius 1.2 at 0.2 (96³ voxels of 0.25), blurred by a Gaussian
of 0.8 voxel, a noise of 12 grey levels, then smoothed and thresholded by Otsu's method:
- 98.5 % of its voxels are right, but its fraction is 0.214;
- fitted directly, the hard spheres come first with a radius of 1.29 and a fraction of
  0.214;
- through the imaging, they come first with a radius of 1.2018 and a fraction of 0.2010,
  their score 0.008 against 0.060 for the Boolean spheres.

**The global envelope test.** A ranking does not say whether the best model is right.
`envelope_test` follows Myllymäki et al. (2017).

Four functions of the image are compared with those of `s` realizations of the model
(imaged as the image was): its covariance and its capacities of balls and segments, their
values at 0 left out, and the density of its Euler characteristic, one number. For each
function, the `s + 1` vectors `T_i` have the two-sided pointwise ranks

$$R_{ik} = \min\left(1 + \#\{j: T_{jk} < T_{ik}\},\ 1 + \#\{j: T_{jk} > T_{ik}\}\right),$$

and each vector is ordered by its extreme rank length: the ranks sorted increasingly,
compared lexicographically, the smallest the most extreme. The share of the vectors at least
as extreme as `T_i` is its p-value `p_i^f` for the function `f`.

The functions are combined in a second step (Mrkvička et al. 2017; the default of the GET
package for several functions). Each image `i` has its vector of p-values `(p_i^f)_f`, ranked
one-sided, the smallest the most extreme, `R'_{if} = 1 + #{j: p_j^f < p_i^f}`, and ordered
again by its extreme rank length. The p-value of the test is the share of the images at
least as extreme as the image measured. The band returned is that of the images left once
the `α(s + 1)` most extreme are set aside, the image among them when the model holds, so
that an image of a model not rejected lies inside it everywhere. Where a rejected image
leaves it (`outside`), it departs from the model.

Concatenated into one vector, the Euler density would be one point among forty, and an
extreme rank there is common among forty vectors. It would weaken the test: on the scan below,
the Gaussian excursion's p-value rose from 0.025 to 0.05. Combined in two steps, it has the
weight of a whole function. It measures the connectivity of the phase, which the two-point
functions leave free (Arns et al. 2001): two models with one covariance can connect their
pores otherwise, as the sphere pack below shows.

Jeulin (2021, §6.8–6.9) tests a Boolean model otherwise: by properties that its capacities
must have (`−log Q(λK)` a polynomial in `λ` of the degree of the space for convex grains,
`log Q(l)` convex and the inequalities of infinite divisibility for any grains), checks
that can only reject, without a p-value. They are in `morphology.boolean_checks` (§238). The
test here compares an image with realizations of a fitted model, any model.

With 39 realizations:
- **A Boolean image** (spheres of radius 2.5 at 0.3, 96³ voxels, seed 12):
  - the fitted Boolean model gets p = 0.375 and the generating model 0.15, nothing outside;
  - the hard spheres and the Gaussian excursion are rejected (0.025), their Euler densities
    outside the band (p = 0.05 each for that function alone).
- **Another realization (seed 11):** its own model is rejected (p = 0.05). Its capacities of
  balls and segments are the most extreme of the forty images, which happens to a fixed image
  one time in twenty; the Boolean model fitted to it gets 0.40.
- **The scan of hard spheres above, through its imaging:** hard spheres 0.725, the image
  inside the band everywhere; Boolean spheres rejected (0.05), their Euler density outside
  with a quarter of their covariance; the Gaussian excursion rejected (0.025). With the
  three functions of the first version alone, the Boolean spheres passed (0.10).
- **A scan of 48³ voxels** (some fifty spheres): nothing rejected (hard spheres 0.23,
  Boolean spheres and Voronoi mosaics 0.10); the test needs enough of the structure.
- **Without the imaging:** the right model is rejected (p = 0.025): its Euler density, a
  quarter of its covariance and a third of its capacities of segments lie outside. The
  segmentation's bias of the fraction, counted twice, separates it from its realizations.

**Spheres from their sections.** A micrograph cuts spheres in circles. The sizes of the
sections unfold into the number of spheres per unit volume in classes of radii (Saltykov's
recursion with the matrix of Scheil, Schwartz and Saltykov, §39; one direction, all its
classes), and the fraction of the spheres is that of the section (Delesse). From these,
`spheres_from_sections` builds hard spheres (or Boolean spheres above the random close
packing) of the unfolded law:
- **Hard spheres of radius 3 at 0.25**, one section of 600² pixels of 0.2: their number per
  unit volume within 3 % (0.00222, 0.00221 and 0.00214 at three heights, against 0.00221),
  their fraction within 0.013, their mean radius 2.6 to 2.8 (the unfolding spreads one
  radius over the classes below it).
- **A micrograph of 1000² pixels of the scan's spheres**, imaged as the scan: 0.0284 spheres
  per unit volume (0.0276), a mean radius of 1.11 (1.2).

**The digital rock physics benchmark** (Andrä et al. 2013). Its public data are fetched at
run time from the supplement of the paper and checked against their MD5 sums:
- **The Fontainebleau sandstone:** 288 × 288 × 300 voxels of 7.5 µm, porosity 0.1467, the
  paper's 0.147.
- **The sphere pack:** 621 grains of radius 3.5 (10⁻⁴ m) packed by granular dynamics in a
  periodic box of 55.19 × 55.40 × 55.54, overlapping at their contacts. Its exact union,
  voxelized at 158³, has a porosity of 0.3433, the paper's 0.343. (Part I calls 350 µm
  their diameter, but its 100 voxels of 7 µm a diameter, its box and its porosity make it
  their radius.)

`REFERENCES` holds Table 2 of Part II: for each property (moduli, permeability, formation
factor) the value of each code, their mid-range and half-range. `LABORATORY` holds what
Part I quotes beside the images. The Fontainebleau sandstone was measured in the
laboratory: a porosity of 0.152, about 1100 mD and a formation factor of 32. The pack's
moduli from its granular dynamics, with Hertz–Mindlin contacts at 10 MPa, are 1.15 and
1.25 GPa; its image, whose grains overlap at their contacts, gave the codes 3.5 to 5.1 GPa.

The pack, a known structure, measures the identification. Its grains fill 0.657 of the box,
above a random close packing, so hard spheres cannot be fitted. Poisson fibres and Boolean
spheres come first (scores 0.132 and 0.138), then the Gaussian excursion. The envelope test
rejects all three (p = 0.05, 0.025 and 0.025). The covariances of the first two pass (0.43
and 0.15 for that function alone), their Euler densities do not (0.05). The grains of the
pack have an Euler density of −0.0165 per cubic unit (of 10⁻⁴ m), their pores −0.0178. The
realizations of the fitted models give −0.011 to −0.013 for the grains, and for the pores
−0.0136 (Boolean spheres), −0.0128 (Gaussian excursion) and −0.0093 (Poisson fibres), with
a scatter of 3 to 7 %. With the three functions of the first version alone, the test had
rejected neither of the first two (0.25 and 0.175).

The formation factor of its image, by the periodic FFT solver at 10 voxels a radius (the
grains of conductivity 10⁻⁶), is 4.58. The codes of the paper found 4.3 to 4.8 (mid-range
4.55) on images five times finer. The realizations of the first two models give 8.78
(Poisson fibres) and 5.96 (Boolean spheres): their pores conduct less, in the order of their
Euler densities, the most negative the most connected. Two-point functions do not fix the
connectivity of a pore space (Manwart et al. 2000 found the same for reconstructions of the
Fontainebleau sandstone); the Euler density measures part of it (Arns et al. 2001).

Other results of the example:
- **A section of the pack**, at 50 pixels a radius: 0.00346 grains per unit volume
  (0.00366) and a mean radius of 2.97 (3.5).
- **The pores of the Fontainebleau sandstone**, on a cube of 160 voxels: modelled best as
  the union of Poisson fibres (score 0.135, the Poisson mosaic next at 0.142), not rejected
  (p = 0.075; their Euler density at the edge, 0.05 alone). The pores of the rock span the
  cube, 99 % of them in the spanning cluster, and so do those of the model.

**The formation factor and the moduli of the Fontainebleau sandstone** (`formation_factor`,
`dry_moduli`, `mirrored`, `subsamples`, `arns`; `examples/digital_rocks.py`). The FFT
solver of trilinear voxels, with periodic conditions, computes them on the whole image of
288 × 288 × 300 voxels:
- **The formation factor:** the pores conduct (unit conductivity) and the grains are void.
  The conjugate gradients converge in 126 to 151 iterations per direction (to 10⁻⁶), the
  grains insulating as they are. The conductivities of the three axes are averaged, as in
  the paper.
- **The moduli of the dry rock:** the pores are void and the grains are quartz (37 and
  44 GPa). Six loadings (to 10⁻⁴: on a cube of 96 voxels the moduli are those of 10⁻⁶ to
  four digits) give the stiffness, and its isotropic projection the moduli.

The image does not match itself across the box. Part II says how its codes treated the
faces normal to the voltage: FEM-C put a layer of conducting fluid at the far face,
FEM-F mirrored the sample along the voltage, and the finite differences did nothing.
The authors "speculate that the different choices of boundary conditions in part
explain" the spread of the codes. `formation_factor` treats the faces in the three ways
(`boundary`):

| Faces normal to the voltage | F along x, y, z | F | The code of the paper treated so |
|---|---|---|---|
| joined across the box (`periodic`) | 32.9, 33.7, 30.9 | 32.5 | explicit jumps, 41.6 |
| mirrored (`mirrored`) | 27.9, 30.1, 27.5 | 28.5 | FEM-F, 29.6 |
| joined by a layer of brine (`layer`) | 29.0, 30.9, 28.5 | 29.4 | FEM-C, 29.4 |

The discretization matters as much. Trilinear voxels let the current through the edges
and the corners that two voxels of pore share; fluxes across the faces alone, as in an
explicit-jump or a finite-volume scheme on the voxels, do not. The guaranteed bounds of the
voxel medium (§225; its grains at 10⁻⁴ of the brine, since the bound by fluxes vanishes
with insulators) measure the gap. On the eight octants, the formation factor of the fluxes
of Raviart and Thomas is 1.20 ± 0.02 times that of the trilinear temperatures (1.17 to
1.24). For the whole image joined across the box, that gives about 39 (38 to 40), where the
explicit jumps found 41.6. The boundaries and the discretization thus account for most of
the spread of the codes, 29.4 to 41.6, and the true formation factor of the voxel medium
lies between the two bounds. (The fluxes of the whole image need more than 13 GB.)

The measurements: 32 in the laboratory (Fredrich et al. 1993, as Part I quotes it, at a
porosity of 0.152), and 37.7 on the specimen of the tomogram (`1/F = 0.0265`, Schwartz et
al. 1994 as Coker, Torquato & Dunsmuir 1996 quote it). Arns, Knackstedt, Pinczewski &
Lindquist (2001) extrapolate the conductivity of Fontainebleau sandstones imaged at 5.7 µm
to the continuum: 33.9 at
0.147 (`arns`), the images of 5.7 µm conducting 11 % less than the continuum at these
porosities, those of 7.5 µm presumably more so.

The moduli of the dry rock, 24.15 and 26.41 GPa, are those of the two finite element codes
of the paper (24.1 and 24.3; 26.6 and 26.6), whose discretization is that of the FFT
solver: trilinear voxels. Its Lippmann–Schwinger solver found 22.6 and 29.1, and the
propagation of pulses 23.6 and 23.5. Arns et al. (2002) extrapolate to the continuum 23.9
and 25.8 GPa at 0.147 (`arns`), the moduli of finite voxels lying above those of the
continuum, by 2.4 % at 5.7 µm for the bulk modulus of the saturated rock at 0.15.

**The octants** (144 × 144 × 150 voxels; `subsamples`) measure the heterogeneity of the
rock:

| Octant | Porosity | F, periodic | F, mirrored | K (GPa) | G (GPa) |
|---|---|---|---|---|---|
| 0 | 0.153 | 33.4 | 26.3 | 23.44 | 25.56 |
| 1 | 0.139 | 42.7 | 32.4 | 25.07 | 27.59 |
| 2 | 0.164 | 28.4 | 21.8 | 22.68 | 24.55 |
| 3 | 0.151 | 34.8 | 26.8 | 23.83 | 26.10 |
| 4 | 0.144 | 37.2 | 30.5 | 24.52 | 26.88 |
| 5 | 0.141 | 39.2 | 30.3 | 24.82 | 27.27 |
| 6 | 0.137 | 42.2 | 32.6 | 25.04 | 27.53 |
| 7 | 0.144 | 35.5 | 27.9 | 24.57 | 26.93 |
| mean ± sd | 0.147 ± 0.009 | 36.7 ± 4.7 | 28.6 ± 3.6 | 24.25 ± 0.85 | 26.55 ± 1.07 |

Their porosities, 0.137 to 0.164, set their formation factors and moduli (correlations
of −0.97 to −0.99). Mirrored, the octants give the formation factor of the whole image on
average (28.6 against 28.5), and joined across the box 13 % more (36.7 against 32.5): a
block that does not match itself across its faces blocks its paths there, the more so the
smaller it is, and mirroring removes that. Their moduli average those of the whole image
(24.25 and 26.55 GPa against 24.15 and 26.41).

**The pore networks of Lindquist et al. (2000)** (`LINDQUIST`). Andrä et al. credit the image
of the benchmark to Lindquist with ExxonMobil, and Lindquist, Venkatarangan, Dunsmuir & Wong
(2000) measure the pores and throats of Fontainebleau sandstones, but on other images: the
images of 5.7 µm of four blocks (laboratory porosities 7.5 to 22 %; their "15 %" block images
at 18 %) that Arns et al. also used. Their networks follow the medial axis of the pores,
trimmed to its backbone. The mean coordination numbers run from 3.37 to 3.75, the channels
from 198 to 131 µm and the throats (the radii of their areas) from 18 to 25 µm, rising or
falling with the porosity; near the benchmark's 0.147, about 3.55, 157 µm and 22 µm.
morphoGen extracts no such network, and its local thickness gives inscribed radii, not the
radii of equal areas: the values are kept as references, not compared.

**Diggle's heather** (Diggle 1981; `validation.heather`, `examples/heather.py`). The mosaic of
the heather in a plot of 10 × 20 m near Jädraås is a planar binary image. Its three
digitizations come with the R package spatstat.data (GPL ≥ 2): fetched from CRAN at run
time, they are read without R, by a reader of R's serialization (vectors, lists, pairlists,
attributes and references, the subset that spatstat's windows need). They are Diggle's own,
100 × 200 cells of 10 cm (`coarse`), one of 256 × 512 (`medium`) and one of 778 × 1570
(`fine`). Diggle split his into two squares and fitted Boolean models of discs to their
covariances: 2.21 and 2.11 discs per m² of mean radius 31 cm (a Weibull law of the radii
shifted by about 2.5 cm). He noted fewer separate patches in the data than in his model.
Ripley (1988) argued from openings and closings that Boolean discs do not fit. The candidates
of the identification are models of space measured on their sections: a section of Boolean
spheres of radius `R` and intensity `θ` is a Boolean model of discs, `2Rθ` per unit area, of
mean radius `πR/4`.
- **Diggle's digitization:** heather 0.5006, `L_A` 1.87 m⁻¹, `χ_A` 0.26 m⁻². The Voronoi
  mosaic, the Gaussian excursion and the Boolean discs come first (scores 0.082, 0.084 and
  0.100), and none is rejected (p = 0.10, 0.20 and 0.50). The Boolean discs number 2.03 per
  m², of mean radius 31.8 cm (standard deviation 9.0 cm), as in Diggle's fits.
- **The digitization of 256 × 512:** the Gaussian excursion comes first (0.059), the Boolean
  discs fourth (0.13). The test rejects the discs (p = 0.025; their capacities of discs and
  segments 0.025 and 0.05 alone) and none of the first three (0.10 to 0.125). Its pixels of
  3.9 cm resolve the edges of the patches that Diggle's cells of 10 cm round off.

**Mechanical MNIST** (Lejeune 2020). Blocks of 28 × 28 pixels whose moduli follow the grey
levels of handwritten digits, `E = 1 + 99 b/255`, `ν = 0.3`, in plane strain, are pulled by
their top, their bottom fixed. The published reaction forces come from quadratic triangles
and a compressible neo-Hookean law. At a displacement of 0.01, a strain of 3.6·10⁻⁴, the
response is linear. The sections of pixels of morphoGen (§224; the phases of the grey levels
elastic, the top and the bottom driven) give the reaction forces of the first 100 test
samples:

| Elements a pixel | Mean error |
|---|---|
| 1 | 1.6 % |
| 2 × 2 | 0.5 % |
| 4 × 4 | 0.07 % (mean absolute 0.09 %, largest 0.40 %) |

The energy `F d / 2` against the published one is within 0.27 %. The data (CC BY-SA 4.0,
21 MB) are fetched at run time.

**Checked** (`tests/test_model_identification.py`, `tests/test_validation.py`,
`tests/test_tutorial.py`):
- **The Poisson mosaic:** its fit giving back the fraction and the specific surface, rescaled
  as a length, found first from an image of one of its realizations (its cells small against
  the box: large cells make the fractions of its realizations scatter, which the ranking, a
  comparison of means, penalizes).
- **The envelope test:**
  - the pointwise ranks and the order of extremeness on a small case;
  - the Boolean image against its fitted and generating models (not rejected, inside the
    band), and against hard spheres and a Gaussian excursion (rejected, their Euler
    densities outside; slow);
  - one function alone: the test of its extreme rank length;
  - fewer than 9 realizations refused.
- **Spheres from their sections:** the hard spheres from one section, their number per unit
  volume (5 %), fraction (0.02) and radius (15 %).
- **The heather read without R** (`tests/test_validation.py`): an R data file written in the
  test as R writes one (XDR, references to symbols), its windows and logical masks read, the
  axes of the image those of spatstat, the archive fetched and checked as below (a second
  URL tried).
- **The fetchers of both benchmarks,** on archives made in the test (no network):
  - their MD5 sums checked, a wrong one refused and the file removed;
  - the files kept when already there;
  - the Fontainebleau image read in the order of its axes, the box and the centres of the
    pack, the fraction of a pack of three spheres;
  - the bitmaps and the reactions read from inside the archives, the moduli on the grid of
    the section.
- **The table of the paper:** its mid-ranges and half-ranges recomputed from the values of
  its codes, to the precision of the table.
- **The reaction of a uniform block:** with ν = 0, `E d W/L` exactly; with ν = 0.3, between
  the free and the confined plane strains.
- **The tutorial from images to models:** the hard spheres first through the imaging (radius
  within 8 %, fraction 0.015), not rejected; the spheres of the micrograph unfolded; the
  conductivity of the scan from its model (3 %).
