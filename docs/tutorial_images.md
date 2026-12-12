# Tutorial: from tomographies and micrographs to stochastic models

A micro-tomography (a stack of sections) or a micrograph (one section) measures one piece
of a microstructure. A stochastic model of it gives:
- realizations of any size, in any number;
- the scatter of the properties from one realization to the next;
- parameters to design with.

This tutorial turns images into models with `morphogen.morphology`:
1. segment a tomography and measure its phases;
2. fit the candidate models to the measures and rank them;
3. test whether the best is good enough (a global envelope test);
4. recover the sizes of spheres from one section;
5. check that the model gives the property of the image.

The imaging is part of the measure: the models are measured as the image was made, through
the same blur, noise and thresholds. The images here are synthetic, so that each step can be
checked against the truth. §6 turns to real images: the digital rock benchmark of Andrä et
al. (2013), whose data `examples/images_to_models.py` fetches.

The snippets follow each other in one session and take about three minutes in all.

## 1. A tomography and its phases

A scan of a particulate composite: hard spheres of radius 1.2 at a fraction of 0.2, in a
cube of 24 imaged on 96³ voxels. The scanner blurs the phases (partial volumes, the spread
of the beam) and adds a noise. The segmentation smooths the grey levels and thresholds them
by Otsu's method (`morphology.segmentation`). `imaging` is that chain, from a structure to
the phases one would segment from its scan:

```python
import numpy as np
from scipy import ndimage

import morphogen as mg
from morphogen.morphology import identification as ident
from morphogen.morphology.segmentation import segment

VOXELS = 96  # along the edge of the scan
rng = np.random.default_rng(7)


def imaging(phases):
    """What the scanner and the segmentation make of a structure: its phases blurred (a
    Gaussian of 0.8 voxel), a noise of 12 grey levels, Otsu's threshold after a smoothing."""
    grey = 60.0 + 110.0 * ndimage.gaussian_filter(phases.data.astype(float), 0.8, mode="wrap")
    grey += rng.normal(0.0, 12.0, grey.shape)
    scan = mg.VoxelImage(grey, spacing=phases.spacing, periodic=phases.periodic)
    return segment(scan, sigma=1.0)


truth = mg.models.HardcoreSpheres(radius=1.2, volume_fraction=0.2)
exact = truth.generate(mg.Domain.cube(24.0), seed=7).voxelize(shape=VOXELS)
phases = imaging(exact)  # what the experiment gives
desc = ident.describe(phases)
print(np.mean(phases.data == exact.data))  # 0.985 of the voxels right
print(desc.volume_fraction, desc.specific_surface)  # 0.214 (0.2), 0.50 (0.5)
```

The segmentation is right on 98.5 % of the voxels, but its errors are not random: the blur
rounds the spheres off, and the fraction comes out 7 % too high. A scan of one's own is read
with `mg.io.load_image` (`.tif`, `.mhd`/`.raw`, `.npz`, `.vti`) and segmented the same way.

## 2. The candidates, fitted and ranked

Each candidate is fitted to the fraction and the specific surface by its closed forms:
- Boolean spheres, of one radius or of a lognormal law;
- hard spheres;
- a Gaussian excursion;
- Poisson fibres;
- mosaics of Voronoi cells;
- Poisson mosaics.

Each is then simulated in the box of the image, imaged by the same chain, calibrated (its
length and, through the imaging, its fraction), and scored on the measures it was not
fitted to: the shape of the covariance and the capacities of balls and segments (theory
notes §106 and §232).

```python
found = ident.identify(phases, imaging=imaging)
print(found.table())
best = found.best.model
print(best.name, best.radius, best.volume_fraction)  # hard spheres, radius 1.20, 0.201
```

The hard spheres come first, by far. The calibration through the imaging gives back their
radius, 1.20, and their fraction, 0.201: those of the truth. Without `imaging`, the model
would be fitted to the biased fraction and to a radius 7 % too large.

## 3. Is the best model good enough? The global envelope test

A ranking orders the candidates; it does not say whether the first is right. The global
envelope test answers that. 39 realizations of the model are imaged as the scan was and
measured. Their functions and the image's are ranked point by point: the covariance, the
capacities of balls and segments, and the density of the Euler characteristic, which
measures how the phase is connected (two models can share their two-point functions and
connect their phases differently, Arns et al. 2001). The image is rejected when it is among
the most extreme by its extreme rank length (Myllymäki et al. 2017):

```python
tests = {}
for candidate in found.candidates[:3]:
    tests[candidate.name] = ident.envelope_test(
        phases, candidate.model, simulations=39, imaging=imaging
    )
    print(candidate.name, tests[candidate.name].p_value, tests[candidate.name].outside)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

test = tests[found.best.name]
part = test.parts["covariance"]
lags = desc.lags[1:]
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.fill_between(
    lags, test.lower[part], test.upper[part], color="#9ecae1", label="39 realizations of the model"
)
ax.plot(lags, test.observed[part], color="#08306b", lw=2, label="the image")
ax.set_xlabel("lag")
ax.set_ylabel("covariance C(h)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("images_envelope.png", dpi=120)
```

![The covariance of the image within the band of the realizations of the hard
spheres](_static/tutorial/images_envelope.png)

Each function gives a p-value of its own (`p_values`); the test combines them in a second
step (Mrkvička et al. 2017), so that the Euler density, one number, weighs as much as a
whole curve. The results, for the first three candidates:
- **Hard spheres:** not rejected (p = 0.73), the image inside the band at every point.
- **Boolean spheres:** rejected (p = 0.05). Their Euler density lies outside the band, with
  a quarter of their covariance and of their capacities of balls: their spheres overlap,
  and connect differently.
- **Gaussian excursion:** rejected (p = 0.025).

The band is that of the images left once the most extreme are set aside, the image among
them when the model holds; where a rejected image leaves it (`outside`), it departs from
the model. Two cautions:
- The test needs images large enough to tell the models apart. On a scan of 48³ voxels and
  some fifty spheres, none of the candidates is rejected (hard spheres 0.23, Boolean
  spheres and Voronoi mosaics 0.10).
- The imaging matters. Measured on their exact voxels, the realizations of the right model
  differ from a segmented scan, and the test rejects it.

**Without simulations: Jeulin's checks.** Whether the phase can be a Boolean model at all is
checked on the image alone, in seconds, by the properties that the capacities of a Boolean
model must have (Jeulin 2021, §6.8; `morphology.boolean_checks`, theory notes §238):

```python
from morphogen.morphology.boolean_checks import boolean_checks

checks = boolean_checks(phases)
print(checks.table())
print(checks.verdict)  # not a Boolean model
```

What they find:
- **The scan:** it fails where hard spheres differ from any Boolean model, its negative
  correlations of the third order (−9.9 errors). Each check gives its worst point, its error
  by the block jackknife and its tolerance.
- **Boolean spheres** pass them all on their exact voxels.
- **Through the same imaging**, Boolean spheres fail Miles' formula for the Euler density:
  the segmentation changes how the grains connect.

## 4. A micrograph: spheres from their sections

A micrograph cuts the particles in circles smaller than they are, the more so as the plane
passes further from their centres (Wicksell's problem). Saltykov's unfolding recovers the
number of spheres per unit volume in each class of radii from the sizes of their sections
(`morphogen.analysis.stereology`). Their fraction is that of the section, by Delesse's
principle. Here the micrograph is a section of a large realization, 1000 pixels across and
imaged as the scan was:

```python
MICROGRAPH = 1000  # pixels along each side
large = truth.generate(mg.Domain.cube(100.0), seed=8)
plane = mg.Domain((100.0, 100.0, 0.1), origin=(0.0, 0.0, 50.0), periodic=False)
micrograph = imaging(large.voxelize(grid=mg.Grid(plane, (MICROGRAPH, MICROGRAPH, 1))))
spheres, unfolding = ident.spheres_from_sections(micrograph, bins=12)
law = unfolding.distribution()
radii, weights = np.array(law.values), np.array(law.weights)
print(spheres.name, spheres.volume_fraction)  # hard spheres, 0.20
print(unfolding.density.sum(), 0.2 / (4 / 3 * np.pi * 1.2**3))  # 0.028 per unit volume
print(radii @ weights / weights.sum())  # the mean radius, 1.1 (1.2)
```

The number of spheres per unit volume comes back within a few percent, and their mean radius
within a tenth: the unfolding spreads one radius over the classes below it. The model
`spheres` (hard spheres of the unfolded law of radii) is tested on sections of its
realizations as the volume was: `ident.envelope_test(micrograph, spheres, imaging=imaging)`.

## 5. The property of the image and of its model

A model is good for what it predicts. Take the conductivity of the composite, the spheres ten
times as conductive as the matrix (the periodic FFT solver), on the scan and on realizations
of the best model:

```python
from morphogen.homogenization import Material, homogenize

materials = {0: Material(conductivity=1.0), 1: Material(conductivity=10.0)}


def conductivity(image):
    out = homogenize(image, materials, properties=["conductivity_tensor"])
    return float(np.trace(out["conductivity_tensor.periodic"]["tensor"]) / 3.0)


k_scan = conductivity(phases)
k_model = [
    conductivity(imaging(best.generate(mg.Domain.cube(24.0), seed=s).voxelize(shape=VOXELS)))
    for s in (1, 2, 3)
]
print(k_scan, np.mean(k_model), np.std(k_model))  # within a percent
```

The model gives the conductivity of the scan within a percent, and the scatter of its
realizations is the scatter of a scan of that size.

## 6. Real images: the digital rock benchmark

`examples/images_to_models.py` takes these steps on the images of the digital rock physics
benchmark (Andrä et al. 2013), fetched at run time (`morphogen.validation.digital_rocks`,
1.1 MB, checked against their MD5 sums; the data are public, without a licence, so they are
not shipped).

**The sphere pack.** 621 grains of radius 3.5 (10⁻⁴ m) packed by granular dynamics. They
overlap a little at their contacts, which puts their fraction, 0.657, above that of a random
close packing:
- **Identification:** the hard spheres cannot be fitted. Poisson fibres and Boolean spheres
  come first, and the test rejects both (p = 0.05 and 0.025): their covariances pass, their
  Euler densities do not. The pack's grains connect more than theirs (−0.0165 per cubic
  unit, against −0.011 to −0.013).
- **Formation factor:** 4.58 for the image of the pack, by the FFT solver at 10 voxels a
  radius. The codes of the benchmark found 4.3 to 4.8 on images five times finer.
- **The models' formation factor:** their realizations give 8.78 and 5.96. They reproduce
  the two-point functions of the pack, not the connectivity of its pores, which the Euler
  density showed.
- **A section of the pack:** 0.00346 grains per unit volume (0.00366), a mean radius of 2.97
  (3.5).

**The Fontainebleau sandstone** (288 × 288 × 300 voxels of 7.5 µm, porosity 0.1467, the
paper's 0.147):
- **Identification:** its pores, on a cube of 160 voxels, are modelled best as Poisson
  fibres (channels; p = 0.075, not rejected, their Euler density at the edge of the band).
- **Connectivity:** its pores span the cube, and so do those of the model. A model fitted to
  two-point functions need not keep that (Manwart et al. 2000).
- **Properties** (`examples/digital_rocks.py`): its formation factor is 29.4 to 32.5 as its
  faces are treated (the paper's finite elements: 29.4 and 29.6), and its dry moduli 24.15
  and 26.41 GPa (24.1 to 24.3 and 26.6). Fluxes across the faces alone give 1.20 times the
  formation factor, near the 41.6 of the paper's explicit jumps (theory notes, §232).

**Jeulin's checks** (`examples/boolean_checks.py`):
- **The heather:** it passes on Diggle's digitization. The finer digitizations fail the
  Steiner polynomial of convex grains: a Boolean model of discs is rejected, as the
  envelope test found.
- **The sphere pack:** its grains fail on their negative correlations (−13.6 errors at 1.2
  radii): packed grains repel, which no Boolean model does.
- **The Fontainebleau sandstone:** its pores fail the convexity of `log Q(l)` along the
  three axes. No Boolean model and no Poisson variety fits them, not even the Poisson fibres
  that the envelope test let pass.

Other public images to start from:
- Diggle's heather (Diggle 1981), the classic planar mosaic of the Boolean models of discs,
  fetched from the R package spatstat.data and read without R
  (`morphogen.validation.heather`, `examples/heather.py`);
- the Digital Rocks Portal (tomographies of rocks and of porous materials, a licence per
  project);
- the micrographs of ultrahigh-carbon steels of DeCost et al. (2017), whose spheroidized
  cementite is the case of §4.

Check the terms of each before use. `morphogen identify scan.npz -o model.yaml` fits and
ranks the candidates from the command line, without an imaging chain, and writes the best
model as a configuration.

## References

* Andrä, H., Combaret, N., Dvorkin, J., Glatt, E., Han, J., Kabel, M., Keehm, Y.,
  Krzikalla, F., Lee, M., Madonna, C., Marsh, M., Mukerji, T., Saenger, E. H., Sain, R.,
  Saxena, N., Ricker, S., Wiegmann, A., Zhan, X. (2013). Digital rock physics benchmarks —
  part I: imaging and segmentation; part II: computing effective properties. *Comput.
  Geosci.* 50, 25–32 and 33–43.
* Arns, C. H., Knackstedt, M. A., Pinczewski, W. V., Mecke, K. R. (2001). Euler-Poincaré
  characteristics of classes of disordered media. *Phys. Rev. E* 63, 031112.
* DeCost, B. L., Hecht, M. D., Francis, T., Webler, B. A., Picard, Y. N., Holm, E. A.
  (2017). UHCSDB: UltraHigh Carbon Steel micrograph DataBase. *Integr. Mater. Manuf.
  Innov.* 6, 197–205.
* Diggle, P. J. (1981). Binary mosaics and the spatial pattern of heather. *Biometrics* 37,
  531–539.
* Manwart, C., Torquato, S., Hilfer, R. (2000). Stochastic reconstruction of sandstones.
  *Phys. Rev. E* 62, 893–899.
* Mrkvička, T., Myllymäki, M., Hahn, U. (2017). Multiple Monte Carlo testing, with
  applications in spatial point processes. *Stat. Comput.* 27, 1239–1255.
* Myllymäki, M., Mrkvička, T., Grabarnik, P., Seijo, H., Hahn, U. (2017). Global envelope
  tests for spatial processes. *J. R. Stat. Soc. B* 79, 381–404.
* Saltykov, S. A. (1967). The determination of the size distribution of particles in an
  opaque material from a measurement of the size distribution of their sections. In
  *Stereology*, Springer, 163–173.
* Wicksell, S. D. (1925). The corpuscle problem. *Biometrika* 17, 84–99.
