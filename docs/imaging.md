# Synthetic images for digital volume correlation

Digital volume correlation (DVC) measures the displacement inside a solid by matching two
volumes of it, a reference and a deformed one, scanned by X-ray tomography or a
microscope. To test a code, or to choose a subset and a speckle before an experiment, one
needs volumes whose displacement is known exactly. `morphogen.imaging` makes them from any
structure of morphoGen: it renders the grey levels of the structure through the optics and
the detector of an instrument, in its reference configuration and deformed by a known
field, and writes them with their ground truth as the datasets of the DVC Challenge 2.0
(Tong et al. 2026) are written. It also measures their texture as the paper does, and
checks them by a correlation of subsets whose noise floor it predicts in closed form.
The theory is in the theory notes, §242 to §244.

* The **rendering** (`render`, `acquire`) averages the grey levels of the phases over each
  voxel, blurs them by a Gaussian point spread function and records them in 8 or 16 bits
  with noise. A deformed image takes, at each of its points, the phase of the structure at
  the point that the deformation brings there: the deformed geometry is exact, never
  resampled from the reference image.
* The **structures** are realizations of any model, voxel images of phases (a segmented
  scan), or fluorescent beads (`Beads`), point sources imaged through the point spread
  function, as in confocal microscopy of hydrogels.
* The **deformations** are translations, rotations and stretches, the sinusoidal field of
  the paper, and fields on grids, among them the elastic field of the microstructure itself
  under a macroscopic strain, computed by the FFT solver: a ground truth that follows the
  phases, as the finite element fields of the paper's synthetic fibre networks do.

## Beads and their texture

Fluorescent beads one per hundred voxels, at least 3 voxels apart, on a dim background,
imaged through a Gaussian of 1.6 voxels, in 8 bits:

```python
import morphogen as mg
from morphogen.imaging import optics
from morphogen.imaging.autocorrelation import autocorrelation, subset_size
from morphogen.imaging.render import Beads, Imaging, acquire, bead_centres

domain = mg.Domain.cube(48.0, periodic=True)  # lengths in voxels here
beads = Beads(
    bead_centres(domain, density=0.01, min_distance=3.0, seed=1),
    domain,
    brightness=0.6,
    background=0.2,
)
imaging = Imaging(psf=optics.PointSpread(1.6), acquisition=optics.Acquisition(bits=8))
reference = acquire(beads, imaging=imaging, shape=48)  # uint8 grey levels
curve = autocorrelation(reference)
lengths = curve.lengths()
print(f"{lengths['feature']:.1f} {lengths['mesoscale']:.1f}")  # 2.3 3.7
print(subset_size(lengths["feature"]))  # 41
```

The autocorrelation of the grey levels falls to `1/e` at 2.3 voxels and to 0.10 at 3.7
(2.4 and 3.8 on a volume of 112 voxels a side): the feature size and the mesoscale of the
paper, whose synthetic beads give 2.4 and 3.9 (its Table 9). The subset its fit proposes for that feature size (its Fig. 24a) is 41
voxels. `texture_rve` grows cubic regions about a centre until these lengths settle, by
the criterion of the paper's Supplementary Material (windows of four regions whose
coefficient of variation stays below 5 % at `1/e`).

## A series and its ground truth

The cases of the paper are lists of deformations: translations of 0 to 1 voxel by 0.1,
rotations of 0 to 25 degrees, stretches of 1 to 1.3, the sinusoidal field. A series
renders the reference and each deformed image, each with its own draw of the noise, and
writes them:

```python
from morphogen.imaging import dvc

grid = mg.Domain.cube(48.0).grid(48)
cases = dvc.challenge_deformations("translation", grid)  # 11 shifts along x
series = dvc.synthetic_series(beads, cases, imaging=imaging, grid=grid, seed=2)
print(series.truth(4, [[24, 24, 24]]))  # [[0.4 0.  0. ]]
series.write("beads_translation", formats=("npy",))
```

`write` puts the volumes in `tiff_files/` (stacks of z pages, as ImageJ and Fiji read
them; `formats=("tiff", "mat")` adds MATLAB files), the true displacements and their
gradients at the centres of the voxels (every `truth_step` voxels) in
`ground_truth.npz` and `ground_truth.mat`, and the structure, the imaging, the
deformations and the seeds in `metadata.json`.

Any structure is imaged the same way: a realization of a model, its phases given grey
levels. A packing of stiff spheres in a soft matrix, stretched by 2 % along x, deformed by
its own elastic field:

```python
import numpy as np
from morphogen.homogenization import Material
from morphogen.imaging import deformations

micro = mg.models.HardcoreSpheres(radius=2.0, volume_fraction=0.3).generate(
    mg.Domain.cube(16.0, periodic=True), seed=3
)
materials = {0: Material(young=1.0, poisson=0.45), 1: Material(young=20.0, poisson=0.3)}
field = deformations.elastic_field(micro.voxelize(16), materials, np.diag([0.02, -0.005, -0.005]))
imaging = Imaging(levels={0: 0.25, 1: 0.75}, psf=optics.PointSpread(0.4))
pair = dvc.synthetic_series(micro, [field], imaging=imaging, shape=32, seed=1)
```

## Checking the images: subsets and the noise floor

`registration.register` matches subsets of the reference in a deformed image, by the
inverse compositional Gauss-Newton method with an affine shape function (the twelve
parameters of the paper's Eq. 11); `displacement_errors` gives the bias and the noise floor
of the measured displacements against the truth (its Eqs. 1-2). It is a check of the
images, not a replacement for the codes of DVC. For a white noise in the images,
`registration.noise_floor` gives the noise floor of the subsets in closed form, from the
Hessian of each subset:

```python
from morphogen.imaging import registration

points = registration.grid_points(reference.shape, 15, 16)  # subsets apart
second = optics.add_noise(reference, 0.05, seed=3)  # Eq. 3 of the paper: k = 5 %
found = registration.register(reference, second, points, subset=15)
measured = registration.displacement_errors(found.displacement).noise_floor
closed = registration.noise_floor(reference, 0.05 * 255, points, subset=15, noisy_images=1)
```

The two agree within the scatter of the subsets: a few percent with some thirty
independent subsets (the tests check them within 12 %). Subsets that overlap make their
errors correlated, and their spread about their own mean then falls short of the closed
form, by about 10 % for subsets of 15 voxels every 6 voxels. Where the noise is clipped
(beads on a black background, the second image of the paper), the dark voxels lose part of
their noise and the measured floor is lower too. Beads twice as bright on a black
background, subsets of 31 voxels and `k = 5 %` give 0.0025 voxel measured and 0.0024 in
closed form (112 voxels a side); the paper reports 0.002 for its beads (Table 9).

`examples/dvc_synthetic.py` runs the three parts at larger sizes: the texture and the
noise floor of the beads against the paper, the translation case written and measured
back (the bias of the cubic interpolation, ± 0.0007 voxel, zero at whole and half
voxels), and the elastic field of the packing measured through its images (an error of
0.03 voxel for displacements up to 0.76 voxel: affine subsets of 15 voxels in a field that
varies within them).
