# 107. Images as microstructures: segmentation and the model `image` (`morphology.segmentation`, `models.image`)

**Thresholds.** Otsu's threshold of the grey levels is the level that maximizes the
variance between the two classes of the histogram, `ω_0 ω_1 (μ_0 − μ_1)²`; for `k` classes
the `k − 1` levels that maximize `Σ_c ω_c μ_c²` (the same criterion, Liao, Chen & Chung
2001), by dynamic programming over the bins (`best[c, j] = max_i best[c − 1, i] +
score(i, j)`, `score` the class of the bins `i` to `j − 1`; each threshold the lower edge
of the first bin of its class). A Gaussian smoothing first removes the noise (its width
in voxels; wrapped across the faces of a periodic image, the plane of a section kept);
the histogram may be equalized for display. The scores of a segmentation against a
reference, voxel by voxel for a phase: accuracy, precision, recall, intersection over
union (Jaccard) and the Dice coefficient.

**Particles.** The particles of a phase are its 26-connected parts, those that touch
split by the watershed of their distance map (§70), with the weights of Miles and
Lantuéjoul for those that the frame does not cut; the moments of the voxels of each
(their own moments `h²/12` added: a voxel is a cell, not a point) give the ellipsoid of
the particle, `a²/5, b²/5, c²/5` along its axes for a solid ellipsoid (an ellipse in a
section: `a²/4, b²/4`). The laws of the sizes that models take: a lognormal law of the
first two number moments of the equivalent radii, their mean, or their empirical law.

**The model `image`.** A volume or a section of a file, segmented into its phases (an image
of integers from 0 to `classes − 1` holds them; the other images are grey levels split by
the thresholds given or by Otsu's), is a structure of implicit functions at any point:
the image is interpolated trilinearly between the centres of its voxels and

* for grey levels `g` and thresholds `t_1 < … < t_{n−1}` the phase `k` is `t_k <= g <
  t_{k+1}`, of the function `max(t_k − g, g − t_{k+1})/s`, `s` the median of the gradient of
  the levels at the voxels next to a threshold (a distance near the interfaces): the
  interfaces are the iso-surfaces of the interpolated levels at the thresholds, those that
  marching cubes draws;
* for phases, the indicator `χ_k` of each (smoothed by `sigma` voxels if asked) and the
  function `(max_{l≠k} χ_l − χ_k) h/2` (`h` the smallest spacing): negative where the phase
  has the largest share, zero half-way between the centres of two voxels of different
  phases.

The functions partition space, and their slopes are bounded by `√(Σ_a d_a²)`, `d_a` the
largest difference between neighbouring voxels along the axis `a` over the spacing (times
`2/s`): the probes of §104, the exact meshes (§94) and the sections take the image as they
take a model. A realization is a window of the image of the size of the domain, at its
first voxels or drawn at random for each seed (the windows of a large image as
realizations of the medium it shows, for the size of its representative volume, Kanit et
al. 2003); a periodic domain takes the whole image, its faces wrapped. The image that
comes with morphoGen (`example_image.npz`, 48³ voxels of 0.25): the grey levels that a
tomography of hard spheres (radius 1.2, fraction 0.2; levels 170) in a matrix (levels 60)
would give, blurred by a Gaussian of 0.8 voxel and noisy (a Gaussian of 12 levels),
written by `models.image.write_example_image` from its seed.

Checked (`tests/test_model_identification.py`): Otsu's threshold of two classes against
the criterion over every bin (`10⁻¹²`), three classes; the volume segmented after a
smoothing of a voxel against the spheres it was made of, intersection over union above
0.8, Dice above 0.9 (0.887 and 0.94); hard spheres of radius 3 voxels, the mean
equivalent radius within 3 %, the semi-axes 3 within 8 %, the number per unit volume within
5 %; an ellipse of semi-axes 60 and 25 pixels within 1 %; the phases of the structure at the
centres of the voxels of the image exactly those of its thresholded levels, the functions
a partition at random points; random windows, round trips; an image of phases read back
as its own phases, of slope `√3`; the windows wider than the image or periodic but not
the whole image refused. The opening and the closing of §39 now take the size of the
voxels for their second step as for their first (a ball of 0.5 on voxels of 0.25 is a
ball of 2 on voxels of 1: the same images), and the capacity of balls pads a section in
its plane only.
