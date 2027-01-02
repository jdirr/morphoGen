# Measures and theory

The measures of `morphogen.analysis` work on voxel images, of a model or of any other
origin (a tomography, a section). Each model gives its closed forms beside them, so that a
measure is checked against theory; the [tutorial](tutorial.md#3-characterize-it) measures
a composite and its percolation.

```python
import morphogen as mg

model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
image = model.generate(mg.Domain.cube(20.0, periodic=True), seed=42).voxelize(shape=128)
print(mg.analysis.volume_fraction(image), model.theory()["volume_fraction"])
print(mg.analysis.specific_surface(image), model.theory()["specific_surface"])
```

## The theory of the models

Each model knows its closed-form characteristics when they exist: volume fraction,
specific surface, covariance, integral range, variance exponent, cell statistics. The
formulas and their sources are in the [theory notes](theory.md).

## Measures of the implicit geometry

A realization is described exactly, and so are its phases at any point of space: the
measures of `morphogen.morphology` ask the realization itself, not a voxel image of it, so
that their only errors are those of their sampling (which they give) and the fluctuation
of the realization — never the bias of a grid ([theory notes](theory.md) §104, §105):

* **Probes**: points (the fraction), pairs of points (the covariance, along a direction or
  over all directions), segments (the Choquet capacity and the linear contact
  distribution, by marching along them without ever crossing an interface), balls (the
  capacity and the spherical contact distribution, from the distance to the phase), and
  lines (the chords of each phase and the specific surface by Crofton's formula), with
  the standard deviations of their estimators.
* **Exact Minkowski functionals** of the unions of spheres (the Boolean models, the
  packings): the volume, the surface, the integral of mean curvature and the Euler
  characteristic of the union, on the torus of a periodic box, from the power diagram of
  the spheres and its dual complex; and those of the sections of the union by a plane,
  unions of discs (area, perimeter, Euler characteristic) — the densities that Miles'
  formulae and the stereological identities `L_A = (π/4) S_V`, `χ_A = M_V / 2π` give.
* **Operations**: the dilation of a union of spheres and fibres by a ball, exactly; the
  measures of a realization beside the closed forms of its model (`compare_with_theory`).

```python
from morphogen import morphology as mm

micro = model.generate(mg.Domain.cube(16.0, periodic=True), seed=1)
print(mm.minkowski_functionals(micro).densities())  # V_V, S_V, M_V, χ_V of the union
print(model.theory()["euler_density"])  # Miles' formula
print(mm.capacity(micro, "segment", [0.0, 1.0, 2.0]).values)  # T(l), exact probes
print(mm.compare_with_theory(micro).table())
```

The [tutorial of mathematical morphology](tutorial_morphology.md) follows the theory step
by step with these measures: the Choquet capacity and Matheron's tests of a Boolean model,
the morphological operations, the Minkowski functionals, stereology.

The same measures run by name from a configuration (`analysis: [exact_fraction,
exact_surface, exact_chords, exact_minkowski, exact_grains]`, which need no voxels: their
columns join `results.csv`), from the command line on a geometry (`morphogen analyze
spheres_0000.json --measure exact_minkowski`, beside the theory of its model), and in the
tool *Morphological measures* of the interface, whose table of the theory then gives the
exact densities beside the closed forms. `exact_grains` measures the grains of a
tessellation on its exact cells — their number, equivalent diameters, the ratios of the
ellipsoids of their second moments, the fractions of the phases — and the grains of seeds
against their seeds ([theory notes](theory.md) §116).

## The model of an image

An image — a volume of voxels, a stack of sections, or a single section — is turned into
its phases by Otsu's thresholds (one or several, after a smoothing of its noise), its
particles split and measured with the ellipsoids of their moments, and the scores of a
segmentation against a reference given (`morphology.segmentation`). Its morphological
model is then identified among candidates — Boolean spheres (of one radius or of a
lognormal law of radii), hard spheres, a Gaussian excursion, Poisson fibres, mosaics of Voronoi
cells and of Poisson polyhedra — each fitted to the fraction and the specific surface of the image
by its closed forms (the law of the radii to its covariance), simulated on voxels of the size of the
image, calibrated, and ranked by how well it reproduces the shape of the covariance, the contact
distributions and the Euler curve of the image (`morphology.identification`, §106 and §442): from a
volume, or from one section (stereology). Each model is ranked on two realizations, then the first,
and those too near it to tell, on eight. The lognormal candidate is left out, with the note "no
law of radii found", when the standard deviation found is a fifth of the mean or less, a law too
near one radius to be told from it, and in images of a few spheres or of spheres under two voxels
wide. Four more links to the images of experiments (§232; the
[tutorial from images to models](tutorial_images.md)):
- **The imaging:** the models are measured through the imaging and the segmentation of the
  image (`identify(..., imaging=...)`), so that the bias of a segmented scan is not fitted.
- **The test:** the best model is tested against the image by a global envelope test
  (`envelope_test`), not only ranked. Its Euler curve, the Euler characteristic of the phase
  eroded and dilated, tests how the phase is connected, which two-point functions leave free.
- **Micrographs:** the spheres of a micrograph come from the sizes of their sections
  (`spheres_from_sections`).
- **Jeulin's checks:** whether a phase can be a Boolean model at all, from its capacities
  alone (`morphology.boolean_checks`, §238): Steiner polynomials, Miles' formulas, infinite
  divisibility, no negative correlation.

The image itself is also a microstructure of morphoGen, the model `image`:
its phases described by implicit functions at any point (the iso-surfaces of its
interpolated grey levels), in windows at the origin or drawn at random for the size of its
representative volume, ready for the probes, the meshes and the solvers (§107).

```python
from morphogen.models.image import ImageModel
from morphogen.morphology import identification, segmentation

grey_image = ImageModel().image()  # a tomography that comes with morphoGen
phases = segmentation.segment(grey_image, sigma=1.0)  # Otsu, after a smoothing
found = identification.identify(phases)  # candidates fitted and ranked
print(found.table())
larger = found.best.model.generate(mg.Domain.cube(50.0), seed=0)
```

## Structures rebuilt from their descriptors

A structure can also be rebuilt from descriptors alone, without a model of its own: the
cells of a periodic grid, relaxed to values between 0 and 1, descend the gradient of the
gap between their two-point probability at every lag (and their lineal paths along the
axes) and the targets, by L-BFGS-B, then are thresholded at the fraction
(`morphology.reconstruction`, after Seibert et al. 2022; §114). The targets are the closed forms of a model
— the exact covariance of a Boolean model of spheres or of a Gaussian excursion, the lineal
path of the pores from the Choquet capacity — or the measures of an image; a single
section gives a volume, its two-point probability imposed on the three coordinate planes of
the grid. The covariance alone gives the fraction and the specific surface, not the
connectivity, which the lineal paths constrain: the pores of a Boolean model rebuilt from
their covariance miss their lineal path by 7 %, within 0.5 % with it.

```python
import morphogen as mg
from morphogen.morphology import reconstruction as rc

spheres = mg.models.BooleanSpheres(radius=4.0, volume_fraction=0.3)
target = rc.descriptors_of_model(
    spheres, (96, 96, 1), (1.0, 1.0, 1.0), phase=0, max_lag=16.0, lineal=True
)  # exact, from the closed forms
done = rc.reconstruct(target, lineal_weight=1.0, seed=0)
print(done.errors)  # the gaps of the two-point probability and of the lineal paths
# as a model: a volume from the exact covariance of a reference
model = mg.models.Reconstruction(reference=spheres, cell_size=1.0, method="gradient")
```

## Measures of images

* **Geometry**: volume fraction, specific surface (Cauchy–Crofton, 13 directions),
  covariance, cell volumes and neighbours, fractal dimension (box counting), chord
  lengths, granulometry by openings, local thickness and pore sizes, Euler
  characteristic and Minkowski densities, geometric tortuosity; the mean intercept
  length and its fabric tensor (degree of anisotropy), the first minima of the
  covariance (hole effect).
* **Connectivity and percolation**: connected components and percolation (labels, or a
  forest fire and its chemical distance), percolation thresholds of families of
  microstructures and their finite-size scaling to the infinite medium, in 2D and 3D;
  the anisotropy of percolation (along any direction across a core of the box, the
  thresholds of a family along directions, their ratio and threshold tensor); the
  rigidity threshold where the elastic moduli of the voxels vanish, and the critical
  exponents of the conductivity and of the elastic moduli at the threshold (t and f, by
  the finite-size scaling of the FFT solutions, or of the voxels assembled and factorized
  near the rigidity threshold, with their errors).
* **Torquato's descriptors**: lineal-path, two-point cluster and pore-size functions,
  radial distribution function and structure factor (hyperuniformity) of point
  patterns.
* **Order of point patterns** (`analysis.order`): the bond-orientational order `ψ_k` of
  points of the plane and its laws, the exact areas of their periodic Voronoi cells, the
  peaks of `g(r)`, Steinhardt's `q_l` and `ŵ_l` of spheres (with the averages of Lechner &
  Dellago) and the spheres in crystals; the exact vertices of the Archimedean, Pythagorean
  and gyrated tilings, and the tiling nearest to a pattern — the descriptors of Lin et al.
  (2026) for the superlattices of patchy particles ([theory notes](theory.md) §297).
* **Mathematical morphology**: Choquet capacities of balls, segments, pairs and cubes,
  dilations, erosions, openings, closings and contact distributions, the morphological
  covariance of grey-level images, the four Minkowski functionals (with the integral of
  mean curvature) and their curves, for the excursion sets of a grey-level image and for a
  phase eroded and dilated by balls ([below](#the-curves-of-a-phase-eroded-and-dilated);
  [theory notes](theory.md) §441), Betti numbers.
* **Persistent homology** (`analysis.persistence`): the components, tunnels and cavities
  of the sublevel sets of a grey-level field, or of the signed distance of a phase (its
  erosions below zero, its dilations above), each with the level at which it appears and
  the one at which it merges or is filled: the persistence diagrams, on the voxels of
  morphoGen's Euler characteristic and Betti numbers, periodic or not; Betti and Euler
  curves, landscapes, persistence images, total persistence and entropy, the bottleneck
  and Wasserstein distances between diagrams ([below](#persistent-homology); [theory
  notes](theory.md) §312).
* **Struts of a foam** (`analysis.strut_network`): the nodes, the struts and the section of each
  strut of an open foam or of a printed lattice, from its skeleton. With the share of solid of each
  voxel as `content`, struts a few voxels wide are measured on the gray levels of a scan, which a
  threshold thickens. `StrutNetwork.frame` makes them a frame of beams for the solvers of
  `morphogen.lattices` ([theory notes](theory.md) §409).
* **Orientation of fibres** (`analysis.fibre_orientation`): the fibre direction of each
  voxel of a scan or of a phase by the structure tensor, the mean direction, the
  misalignment (its RMS, its law, its tilts in two planes), the orientation tensors `a2` and
  `a4`, the von Mises–Fisher, beta or girdle law of `orientations` fitted to them, and
  Voigt's and Reuss's stiffness of a ply whose fibres follow them ([below](#the-orientation-of-fibres);
  [theory notes](theory.md) §325; the measure `fibre_orientation` of configurations);
  the fibres tracked one by one through the slices of a scan
  (`morphology.fibre_tracking`), their centre lines, a realization of them for the solvers
  and the parameters of `long_fibers` identified ([below](#fibres-tracked-through-a-scan);
  §327).
* **Stereology**: section sizes and Saltykov's unfolding of the size distribution of
  spheres or oriented ellipsoids.
* **Small-angle scattering** (`analysis.scattering`): the intensity that a phase scatters
  (the Fourier transform of its covariance), its invariant (exact on the voxels) and
  Porod's law, the T parameter of the mineral particles of bone (`T = 4 phi (1 - phi) /
  S`, the thickness of plates at `phi = 1/2`), the image of a detector normal to a beam
  along an axis and its azimuthal profile, which gives the orientation of fibres and
  platelets ([theory notes](theory.md) §163; the measure `scattering` of configurations).
* **Particles**: the particles of a phase measured one by one in the volume
  (`analysis.particle_sizes`: touching particles split by a watershed of their distance
  map, their sizes and number per unit volume, with the frame correction of images that
  are not periodic).
* **Grains and their seeds**: the grains of a tessellation measured on their exact cells
  (`Tessellation.grain_shapes`: volumes, equivalent diameters, the ellipsoids of their
  second moments — the ellipses of their sections for the columnar grains of the plane),
  and the grains of seeds against their seeds (`SeededTessellation.seed_comparison`:
  errors, Kolmogorov–Smirnov distances to the laws of the
  seeds, fractions of the phases; `morphogen.viz.figures.seed_figure` draws them; the tool
  *Grains and their seeds* of the interface; [theory notes](theory.md) §116, §117).

The [benchmark of descriptors](benchmarks.md#descriptors-of-random-structures) compares fourteen
descriptors made of these measures, on images of one volume fraction and one specific surface:
how often each recognizes the structure, and how well it predicts the conductivity.

### The surface of an image one voxel thick

`specific_surface` and `minkowski` read an image one voxel thick in its plane, and so does
`boundary_density` for the labels of grains (measure `cells`). What the image stands for depends
on its faces:

| The image | It stands for | Surface | Integral of mean curvature |
|---|---|---|---|
| In a box: a micrograph, one slice of a scan | a section of an isotropic medium | `S_V = 4 L_A / π` | `M_V = 2π χ_A` |
| Periodic: the cell of a planar structure or of parallel fibres | a medium that does not vary along its thickness | `S_V = L_A` | `M_V = π χ_A` |

`L_A` is the length of the boundaries per unit area, `χ_A` the Euler characteristic (pieces minus
holes) per unit area. No section gives the Euler characteristic of a volume: in a box, `χ_V` stays
that of the voxels, `χ_A` over their thickness; it is zero for a periodic image.

`layer()` keeps the periodicity of the volume, so that a layer of a periodic volume is read as a
section with `periodic=False`:

```python
import morphogen as mg
from morphogen.analysis import specific_surface

model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
volume = model.generate(mg.Domain.cube(24.0, periodic=True), seed=0).voxelize(shape=128)
section = volume.layer(axis=2)
print(model.theory()["specific_surface"], specific_surface(volume))  # 0.749, 0.721
print(specific_surface(section, periodic=False))  # 0.748, from this one section
print(specific_surface(section))  # 0.586: its walls, repeated along z
```

The measures of configurations and of `morphogen analyze` follow the faces of the image too:

* An image read from a file is in a box, hence a section; only `.npz` keeps the periodicity.
* A run that studies one layer of a periodic model (`voxels: {section: z}`) gives the surface of
  its walls, `π/4` of that of an isotropic volume.
* Walls, parallel fibres or planar cells in a box are no section of an isotropic medium: take `π/4`
  of `S_V` and of `boundary_density`, and half of `M_V` for them. So it is for the planar lattices
  of the templates `hat_lattice`, `penrose_lattice` and `scale_rich_network`, and for the marks of
  `microcracks`.

`describe`, `identify`, `envelope_test` and `parallel_sets` read an image one voxel thick along z
as a section, whatever its faces ([theory notes](theory.md) §8, §39, §106, §441).

The voxels of `describe`, `identify` and `envelope_test` need not be cubic: a scan with thick slices
is given its three spacings (`VoxelImage(data, spacing=(0.25, 0.25, 1.0))`, or `morphogen identify
scan.tif --voxel-size 0.25 0.25 1`). The models are simulated on the same voxels. The capacities of
segments are averaged over the axes at the same lengths, the covariance at the same numbers of
voxels: the `lags` of the descriptors are those of the axis of the smallest spacing (§106).

### Persistent homology

`persistence(image, phase=1)` filters a phase by its signed distance: minus the distance to
the other phases inside it, the distance to it outside. Below zero its sublevel sets are
the phase eroded by balls, above zero the phase dilated, and the persistence diagrams follow
every component, tunnel and cavity through them. A grain is born at minus the radius of the
largest ball inside it and dies at the neck that joins it to a larger one, or at half the
gap between them; a pore that the dilations enclose is filled at the radius of the largest
ball inside it. Without `phase`, the levels are those of the field itself (a grey-level
image, a Gaussian field).

```python
import morphogen as mg
from morphogen.analysis import bottleneck, persistence

domain = mg.Domain.cube(64.0, periodic=True)
spheres = mg.models.BooleanSpheres(radius=4.0, volume_fraction=0.2).generate(domain, seed=1)
ph = persistence(spheres.voxelize(shape=64), phase=1)  # about a second and a half
print(ph[0][:3])  # components: a sphere born at -4.1 joins another through a neck at -3.7
print(ph.betti(0.0))  # the spheres themselves: 50 clusters, 16 tunnels, no cavity
print(ph.euler_curve([-2.0, 0.0, 2.0]))
print(ph.summary())  # what the measure `persistence` writes
denser = mg.models.BooleanSpheres(radius=4.0, volume_fraction=0.3).generate(domain, seed=1)
print(bottleneck(ph[1], persistence(denser.voxelize(shape=64), phase=1)[1]))
```

The complex is that of `euler_characteristic` and `betti_numbers`, the phase 6-connected
and its complement 26-connected: at every level, the diagrams give the Betti numbers of the
sublevel set, and their alternating sum is its Euler characteristic. A periodic image is a
torus (the whole box: one component, three tunnels, three cavities and one cell of
dimension 3). The diagrams are those of GUDHI's cubical complexes built on the vertices,
computed in about half its time: a 64³ field in a second, 128³ in 9 s, with about 500 bytes
of memory per voxel (1.3 GB at 128³). `Persistence` turns them into
numbers for statistics and learning: `betti_curve`, `euler_curve`, `landscape` (Bubenik's
landscapes), `image` (the persistence images of Adams et al.; give fixed ranges to compare
images), `total_persistence` and `entropy`; `bottleneck` and `wasserstein` compare two
diagrams, the bottleneck distance never more than the largest difference of their fields.
The measure `persistence` of configuration files writes, for each dimension, the pairs that
last longer than a voxel per unit volume, their mean and longest lifetimes and their
persistent entropy.

### The curves of a phase eroded and dilated

`parallel_sets(image, phase=1)` erodes and dilates a phase by balls of growing radius and
gives the four Minkowski functionals of each of these sets, per unit volume: the volume
fraction, the specific surface, the integral of mean curvature and the Euler characteristic
(pieces − tunnels + cavities). The curve of the Euler characteristic tells at which sizes
the phase splits, connects and closes. All the radii are counted in one pass over the image:
a tenth of a second for 96³ voxels, the distances included.

```python
import morphogen as mg
from morphogen.analysis import measure, parallel_sets

domain = mg.Domain.cube(64.0, periodic=True)
spheres = mg.models.HardcoreSpheres(radius=6.0, volume_fraction=0.25).generate(domain, seed=1)
image = spheres.voxelize(shape=64)
curves = parallel_sets(image)  # by steps of a voxel, from nothing left to the box filled
print(curves["radii"])  # -6 to 11: the erosions below zero, the dilations above
print(curves["euler_density"] * 64**3)  # 72 at -5, 56 at 0, -93 at 3, 14 at 7, 0 at 11
print(measure(image, ["parallel_sets"]))  # negative from 0.88 to 5.32
```

Eroded, the 72 spheres count one each. At the radius 0 they count 56, the voxels joining
those that nearly touch. Dilated by 3 they are a single network, and by 7 they leave 16
pores, closed on all sides. Persistent homology follows the same sets and counts the pieces,
the tunnels and the cavities apart, in more time.

The radii are lengths, in any order; in a section one voxel thick the curves are those of its
plane. `minkowski_curves(image, thresholds)` gives the same four curves for the excursion sets
of a grey-level image. Of the local thickness of a phase, they are the functionals of what is wider
than each threshold, as Vogel et al. (2010) describe the pores of soils:

```python
import numpy as np

from morphogen.analysis import local_thickness, minkowski_curves

width = mg.VoxelImage(local_thickness(image, phase=0), spacing=image.spacing, periodic=True)
wide = minkowski_curves(width, np.arange(0.5, 12.0))
print(wide["volume_fraction"][[1, 4, 7]])  # 0.75, 0.73, 0.67 in pores wider than 1.5, 4.5, 7.5
```

The measure `parallel_sets` of configuration files writes the smallest
Euler characteristic per unit volume, where the phase is the most connected, with its radius,
and the radii between which it is negative. These radii settle as the voxels are refined; the
smallest value does not, and is compared between images of one voxel size
([theory notes](theory.md) §441).

### The orientation of fibres

`fibre_orientation(image, mask=...)` takes the gradient of the grey levels by derivatives of
a Gaussian at `noise_scale`, averages its outer product over a Gaussian window of
`integration_scale`, and gives each voxel of the mask the eigenvector of the smallest
eigenvalue: the direction along which the image varies least. Both scales are lengths of
the image.

```python
import morphogen as mg
from morphogen.analysis import fibre_orientation
from morphogen.laminates.plies import catalog

domain = mg.Domain(size=(20.0, 20.0, 32.0), periodic=True)
fibres = mg.models.LongFibers(
    volume_fraction=0.55, radius=2.0, misalignment=4.0, waviness_length=16.0
).generate(domain, seed=5)
image = fibres.voxelize(shape=(40, 40, 64), supersampling=4)  # partial volumes
o = fibre_orientation(image, mask=image.data > 0.5, noise_scale=0.5, integration_scale=1.0)
print(o.mean_direction, o.misalignment)  # along z, about 4 degrees RMS
through, across = o.tilts(reference=(1.0, 0.0, 0.0))  # signed angles in xz and yz
fit = o.fit("von_mises_fisher")  # a law for the fibre models
print(fit.law.to_config(), fit.log_likelihood)
bounds = o.ply_bounds(catalog()["as4_3501_6"])  # Voigt and Reuss, 6 x 6
print(bounds["voigt"][2, 2], bounds["reuss"][2, 2])
```

The scales are a compromise that the theory notes measure on virtual scans of wavy fibres
of known directions (§325): the window averages away the waviness shorter than itself, the
noise adds a spread of its own that a narrow window keeps. On a clean scan, a window of 0.4
to 0.6 fibre radius gives the RMS misalignment within 2 %; on a noisy one (500 photons per
pixel), a window of a radius. `trim=True` drops the voxels near the faces of an image that
is not periodic, where the filters see past its edge; `fit` compares the von Mises–Fisher,
beta and girdle laws by their mean log-likelihoods. The measure `fibre_orientation` of
configuration files writes the mean direction, the RMS misalignment and its 95th
percentile, and the eigenvalues of `a2`.

### The pores of a stack of layers, by their height

The pores of a printed concrete lie one way near the bottom of each layer and another way in its
middle. Measured over the whole scan, the two hide each other. `orientation_profile` folds the scan
on the height of a layer, cuts that height into slabs, and measures each.

```python
import numpy as np

import morphogen as mg
from morphogen.morphology.profiles import orientation_profile

across = {"type": "planar_von_mises", "direction": [0, 1, 0], "order": 0.6}
along = {"type": "planar_von_mises", "direction": [1, 0, 0], "order": 0.6}
model = mg.models.LayeredPores(
    layer_height=8.0,
    porosity=0.03,
    zones=[
        {"height": 35, "orientation": across, "porosity": 0.05},
        {"height": 50, "orientation": along},
        {"height": 15, "orientation": across},
    ],
)
wall = model.generate(mg.Domain(size=(16.0, 16.0, 16.0), periodic=True), seed=2)
scan = wall.voxelize(voxel_size=0.125)  # two layers; the pores are the phase 0
found = orientation_profile(scan, 0, slabs=[0.0, 2.8, 6.8, 8.0], layer=8.0, min_radius=0.25)
print(np.round(found.fractions, 3))  # the porosity of each slab
print(np.round(found.orders, 2))  # 0: no direction prevails, 1: all along one
print(np.round(found.directions))  # the mean direction, in degrees from x
print(found.p_values)  # the probability of such an order by chance
print(found.change)  # and that of slabs as different by chance
```

Each slab gives the fraction of the phase, the number of particles and how many of them count once
weighted by their volumes (`effective`), the orientation tensor of their longest axes, the shares of
their angles to the `reference` axis from 0 to 30, 30 to 60 and 60 to 90 degrees, and the order with
its `p_values`. Read the two together. A few large pores carry most of a porosity, and give an order
of 0.3 or more without any preferred direction.

Leave out the particles of a few voxels (`min_radius`): they have no direction to measure. The angles
come from the second moments of the particles and not from their Feret diameters, which prefer some
directions of the grid ([theory notes](theory.md), §488). `layer` and the bounds of the `slabs` are
in the unit of the spacing of the image, and `origin` is the height where a layer begins. The result
gives the zones of the model [`layered_pores`](models.md#flat-pores-in-layers): `order` in the law
`planar_von_mises` is the order measured here.

### Fibres tracked through a scan

`track_fibres(image)` follows each fibre of a unidirectional composite through the slices
of an image normal to its `axis` (z by default). It takes a phase of a phase image, or a
grey image above a threshold (Otsu's by default). Touching sections are split by the
watershed. The centroids of each slice are linked to the predictions of the fibres, slices
missed are bridged, and sections merged with a neighbour's are shared or passed by. Tracks
broken for up to two diameters are stitched back (`stitch`).

`detect="templates"` finds the fibres of each slice by a template instead: a section of the
fibre's `radius` (found if not given) against a darker surround, matched to the grey levels. The
section is a disc, or for fibres at more than some 36° to the axis the ellipse of their direction,
read from the shift of the image from slice to slice; plies of several directions have a template
each.
It finds touching fibres that the watershed merges, and it holds at four pixels across a
fibre, where the sections fail. On the hand-marked slice of Emerson et al. (2017) it finds
99.7 % of the fibres against 97.3 % for the sections (§337). `score="likelihood"` is the
score of Creveling et al. (2019), which merges touching fibres. On their synthetic scans, whose
fibres are known, the templates follow every fibre whole from 8.8 pixels across, up to 60° from the
axis, and 91 to 98 % of them at 4.1 pixels (§383).

The sides of the image cut fibres, and the centroid of a cut section is that of its part in the
image. `tracks.centre` holds the centre of the whole section instead, found from the fibre's radius
and direction (§327); it may lie out of the image. `tracks.centroid` holds the centroids measured,
and `tracks.cut` marks these sections.

A fibre seen once has no known motion: its next section is looked for within `first_shift`, by
default the radius of a fibre. Fibres are then followed from two pixels across at 45° to the axis,
and from 3.5 at 60°.

```python
import morphogen as mg
from morphogen.morphology.fibre_tracking import track_fibres

domain = mg.Domain(size=(40.0, 40.0, 80.0), periodic=True)
model = mg.models.LongFibers(
    volume_fraction=0.45, radius=2.5, misalignment=3.0, waviness_length=12.0
)
fibres = model.generate(domain, seed=4)
image = fibres.voxelize(shape=(80, 80, 160), supersampling=4)  # partial volumes
tracks = track_fibres(image, threshold=0.5)
tracks.count, tracks.centreline(0)[:3]  # the fibres, a centre line (x, y, z)
measured = tracks.structure()  # the fibres measured, a realization
found = tracks.identify()  # long_fibers identified from them
found["misalignment"], found["waviness_length"], found["radius"]
more = found["model"].generate(domain, seed=1)  # more of the same, periodic
```

For a scan, `denoise` smooths it first: about a voxel removes the noise that would make the
watershed split its sections, and more merges neighbours (§327 measures both). The templates
need no smoothing: they average the noise over the disc. `identify`
uses the fibres that span most of the slices and stay clear of the frame. The waviness
length is fitted to the correlation of their displacements along the axis, once their means
are taken off. The transverse correlation is fitted across pairs of fibres. The
misalignment is measured on centre lines smoothed by a radius and calibrated on a
realization of the model. `model_centrelines` gives the exact centre lines of a realization
of `long_fibers`, the truth against which §327 checks the tracks.

`tracks.periodic()` makes the fibres measured a cell periodic along its three axes, for the
FFT solver and the periodic element. Sections cut by the frame are put back whole, and the
fibres whose centre lies in the box are kept, each once. Each fibre's drift over the
height is taken off so that it closes on itself, and the overlaps that the seams of the
torus bring are removed. The cell is a periodic image of the region, not the region; its
summary says what was moved or left out (§328).

### Cracks found in the tomography of a wall

A thin wall built along a curved path (a deposited wall, a tube) is a curved sheet in its
scan. `register_wall` lays its toolpath on it, whatever the axes of the scan, and
`straighten_wall` samples it in its own frame: along the path, across the wall and up.
`faces` and `thickness` measure it at every point, and `sheet` averages the grey levels of
its middle into a flat image, in which `find_cracks` finds the dark lines, narrower than a voxel
or not, and measures their lengths, openings and angles (§360):

```python
import numpy as np
import morphogen as mg

# a tube 3 mm thick in voxels of 0.2 mm, three cracks across its wall
h, turn = 0.2, np.linspace(0, 2 * np.pi, 200, endpoint=False)
path = 12.0 * np.column_stack([np.cos(turn), np.sin(turn)])  # mm, that of the laser
x, y, z = np.meshgrid(*(h * (np.arange(n) + 0.5) for n in (140, 140, 80)), indexing="ij")
r, s = np.hypot(x - 14, y - 14), 12.0 * np.arctan2(y - 14, x - 14)
scan = 1.0 * (np.abs(r - 12) < 1.5)
for place, height, half in ((8.0, 6.0, 2.0), (20.0, 9.0, 1.5), (-15.0, 8.0, 2.5)):
    scan[(np.abs(s - place) < 0.1) & (np.abs(z - height) < half)] *= 0.4
scan += np.random.default_rng(0).normal(0.0, 0.1, scan.shape)  # the noise of the scan

fit = mg.analysis.register_wall(scan, path, spacing=h, half_width=2.6)
wall = mg.analysis.straighten_wall(scan, fit, spacing=h, half_width=2.6)
np.nanmedian(wall.thickness())  # 3.0 mm
cracks = mg.analysis.find_cracks(wall.sheet(), (wall.spacing[0], wall.spacing[2]), closed=True)
len(cracks), cracks.lengths, cracks.density  # three; mm; the sum of a² over the area
false = mg.analysis.false_cracks(wall.sheet(), (wall.spacing[0], wall.spacing[2]), cracks,
                                 closed=True)  # fmt: skip
cracks.moduli()["young_along"]  # the modulus left along the wall, without interactions
solved = cracks.stiffness(0.2)  # with them, by the FFT solver
model = cracks.model()  # the model of cracked media with these sizes and directions
```

`false_cracks` counts the *bright* lines found by the same search: what noise alone would give.
`openings_through` and `crack_limits` follow each crack through the thickness, and
`stiffness(thickness=..., depths=...)` solves cracks that do not cross the wall, which cost much less
(§361). The [case study of thirteen walls](case_ded_walls.md) uses all of it on public scans.

A straight wall scanned by its surface only (triangles, no grey levels) is measured by
[`measure_wall`](printing.md#walls-as-deposited).

## Printability for additive manufacturing

`morphogen.analysis.printability.printability(micro or image, build="+z", min_wall=...,
min_hole=..., overhang_angle=45)` checks a part before printing it
([theory notes](theory.md) §147): the thinnest walls against the process and the
resolution of the voxels, the narrowest holes against the drainage of powder or resin, the
overhangs (and the direction of the six that has the fewest), the islands of the solid
that do not reach the build plate and the closed cavities that trap powder; `printable`,
`needs_supports` and the warnings that say why. A run does it for each realization with a
section `printability:` (the report as JSON, its values in the results). With a process
(`printability(part, "lpbf")`), the limits are those of the process, with their
references, and the report gives the findings of its checks, the map of the voxels at
fault and the part made printable ([printing](printing.md), [theory notes](theory.md)
§203).

## Crystallographic textures and orientation maps

`morphogen.texture` and `morphogen.io.ebsd` handle the orientations of polycrystals: the
symmetries of the eleven Laue classes, disorientations (against Mackenzie's distribution
for cubic crystals), mean orientations, pole figures in multiples of a random texture,
inverse pole figures and their colours; EBSD maps read and written (`.ang`, `.ctf`, with
the axes of each acquisition system), their grains, and the polycrystal of a map for
every solver (the model `ebsd`); the texture of a map given to the cells of a
tessellation of space (`texture: {type: measured, file: map.ctf}`); the volumes of serial
sectioning written by DREAM.3D, and their grains (`morphogen.io.dream3d`); `morphogen texture`
for the numbers, the tables and the figures of a map. Along a loading path in finite
strains, the lattices that slip turns (`PathResult.texture`, the `orientation` of a
material point), checked against Schmid and Boas in single slip and against the fibres of
Taylor's polycrystal. The [tutorial on textures](tutorial_texture.md) goes from an
orientation map to a textured polycrystal.

## Grain structures computed by ExaCA

ExaCA, the cellular automaton of Oak Ridge National Laboratory, computes the grains of a
part printed layer by layer from its thermal history. `morphogen.io.read_exaca` reads its
volumes (`.vtk`, or `.vti` as the workflow Myna writes them) with the table of their
orientations. The dataset of Knapp, Coleman & Rolchigo (2025,
[doi:10.13139/ORNLNCCS/2526204](https://doi.org/10.13139/ORNLNCCS/2526204)) has six of them,
of 316L:

```python
from morphogen import io

volume = io.read_exaca("r1_P61_grainid_rgbz.vti", "GrainOrientationVectors.csv")  # in um
part = volume.trim(sides=125, bottom=435, top=300)  # without the edges and the first layers
numbers = part.summary()  # 1360 grains; {100} poles 6.2 times random; 4.4 % of nucleated volume
section = part.section(z=897.5)  # its 225 grains, 2517 um2 on average, as those of an EBSD map
profile = volume.profile()  # the grains, their mean area, the nucleated share, layer by layer
cell = part.microstructure()  # the polycrystal, for the solvers
grains = cell.labels((60, 60, 56))  # its grains on fewer voxels
```

`section.summary()` gives the numbers of an orientation map, to compare with a measured one,
and `io.write_table("grains.csv", part.table())` writes the grains. A volume of 90 million
voxels is read in 2 to 4 seconds with 1.3 GB of memory. These volumes are computations:
those of this dataset do not have the texture of the parts they stand for ([theory
notes](theory.md) §92).

The melting histories that ExaCA starts from (`.csv`, `.catemp`) are read by
`io.read_melting_history`: `history.tracks()` measures the pool of each track, and
`LaserGrains.grow` grows the grains from them ([theory notes](theory.md) §403). A history of 64
million lines is read in a minute, from inside its archive if need be, and only the part asked for
is held in memory.

## From the command line

```bash
morphogen analyze out/tpms/gyroid_0000.vti --measure volume_fraction specific_surface
morphogen analyze out/tpms/gyroid_0000.vti --measure persistence  # its persistent homology
morphogen identify scan.tif --sigma 1 -o model.yaml   # the model of a tomography, ranked
morphogen texture map.ctf -o texture/      # grains, pole figures, disorientations of an EBSD map
morphogen texture out/polycrystal_0000_tension_periodic_4.vti -o texture/  # lattices of a path
morphogen percolation spheres.yaml --lower 0.15 --upper 0.45  # percolation threshold
morphogen percolation fibres.yaml --lower 0.02 --upper 0.6 --directions lattice  # anisotropy
morphogen percolation spheres.yaml --lower 0.1 --upper 0.4 --sizes 24,32,48,64 \
    --exponent thermal --realizations 49   # the exponent t of the conductivity at p_c
morphogen percolation discs.yaml --lower 0.4 --upper 0.8 --sizes 32,48,64 \
    --exponent elastic --contrast 0        # f at the threshold of the moduli (--rigidity)
```
