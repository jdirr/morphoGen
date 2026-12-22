# 301. Virtual X-ray tomography: attenuation, projections, photon counts and reconstruction (`imaging.tomography`)

The images of §242 are the voxel means of a structure blurred by a Gaussian, with white
noise. A tomograph gives something else: the reconstruction of projections, whose noise is
correlated from voxel to voxel and whose artefacts follow the geometry of the scan. A
virtual scan makes that image from the exact structure, with TomoJAX (Manchester 2026) as
the projector and the solver.

**The object.** Each phase `k` has a linear attenuation coefficient `μ_k` per unit length of
the structure. The truth is `μ` averaged over the voxels of a grid `o` times finer than the
reconstruction (`oversampling`), each fine voxel from `s^3` points (`supersampling`, the
partial volumes of §242), so that the data are not made by the discrete operator that
inverts them. The box of the structure lies in air (`μ = 0`) and turns about one of its
axes (`axis`). The axes of the structure map cyclically onto TomoJAX's `(x, y, z)`, `z` the
rotation axis, and the arrays are transposed to TomoJAX's `(z, y, x)` order.

**The projections.** TomoJAX's Joseph projector (Joseph 1982) gives the line integrals
`p = ∫ μ ds` of the fine truth through the centres of the pixels of a detector `o` times
finer than the reconstruction pixels. A pixel records the mean of the transmissions of its
`o^2` sub-pixels, `t = <exp(-p)>`, not the exponential of the mean line integral: an edge
across a pixel gives the nonlinear partial volume of real detectors. A Gaussian blur of
`blur` pixels (focal spot, scintillator) acts on `t`. With `N_0` counts per pixel in the
open beam (`photons`), the counts are `N ~ Poisson(N_0 t)` and the measured line integral
is `-ln(max(N, 1) / N_0)`, of variance `1 / (N_0 t)` to first order: four times larger
behind a line integral of `ln 4`.

**The geometries.** Rays along `+y`, the detector in the `(x, z)` plane.
- `parallel`: the object turns about `z`, views over 180° by default.
- `laminography`: the axis is tilted by `tilt` from `z` towards the beam, views over 360°;
  for sheets and plates, their normal along the axis. Laminography leaves a cone of
  frequencies about the axis unmeasured, and the reconstruction is blurred along it.
- `cone`: a source at `a` from the axis and a detector at `b = M a` (`magnification`),
  pixels of `M h` for voxels of `h`. `a = ρ / sin(α / 2)` puts the cone of opening `α`
  (`cone_angle`) tangent to the cylinder of radius `ρ` about the axis that holds the box.
  Far from the central plane, filtered backprojection (FDK, Feldkamp et al. 1984) leaves
  the artefacts of the cone.

The detector covers the eight corners of the box at every view, plus two pixels on each
side: the scans are never truncated.

**Reconstruction.** By TomoJAX: filtered backprojection (FDK in a cone beam), CGLS, SIRT,
FISTA with total variation and others (`method`, `"auto"` for TomoJAX's choice). The
reconstruction and the truth share the grid of the structure. Grey levels stretch a
window of attenuations over the full scale of 8 or 16 bits; by default the window spans
the coefficients of the phases, widened by a quarter of their range on each side. In a
series (§243), each image is a scan of its own, with its own draw of the counts.

Tested (`tests/test_imaging_tomography.py`):
- the measured line integrals of a sphere against its chords `2 μ sqrt(R^2 - d^2)`
  averaged in transmission over 8 x 8 points of each pixel, at every view, in the three
  geometries: within 1.5 % of the longest chord (`o = s = 3`), the error of the partial
  volumes of the fine truth;
- the variance of the measured line integrals: `1 / N_0` in air within 3 %, `exp(p) /
  N_0` behind the sphere within 5 %;
- an off-centre sphere reconstructed in parallel beam about `z` and about `x`, in a cone
  beam about `y` (FBP and FDK) and in laminography (CGLS): its centroid within 0.1 voxel
  of its centre, the mean attenuation inside it within 3 % of `μ`.

In laminography, filtered backprojection moves the centroid of the attenuation of an
off-centre sphere by one to two voxels, while the cross-correlation of the reconstruction
with the truth peaks at zero shift: the missing cone spreads attenuation across the box,
unevenly when the sphere lies off-centre in it. CGLS puts the centroid back within 0.02
voxel.

**Limits.** The beam is monochromatic (no beam hardening), absorbing only (no phase contrast,
no scattered photons), and the flat field is exact. The noise of the pixels is independent
before the blur. Region-of-interest scans, in which the sample is wider than the field of
view, are not made.
