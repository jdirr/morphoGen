# 320. Critical distances: the stresses of fatigue read near a stress raiser (`homogenization.critical_distance`)

At the root of a notch, or at a node of a lattice, the elastic stress peaks over a region
that can be small beside the grains and the defects from which fatigue cracks grow. The
criteria of §85 and §314 read at the peak then overrate the damage: a sharp notch lowers the
fatigue strength by much less than its stress concentration factor. The theory of critical
distances (Taylor 1999, 2007) reads the stress over a length of the material instead, the
length at which a crack stops behaving as a short one (El Haddad, Topper & Smith 1979):

$$
L = \frac{1}{\pi} \left( \frac{\Delta K_{th}}{\Delta \sigma_0} \right)^2,
$$

`ΔK_th` the threshold range of the stress intensity factor of long cracks and `Δσ_0` the
range of the plain fatigue limit at the same load ratio (`critical_length`).

**Methods** (`CriticalDistance(length, method)`): the stress at the distance `L/2` from the
hot spot (`"point"`) or its mean over `2L` (`"line"`), both along the direction into the
material in which it decays, the bisector of a notch (`CriticalDistance.along`, the line by
Gauss and Legendre's rule); or its mean over the ball of radius `1.54 L` about the hot spot
that the solid holds (`"volume"`, a half ball at a flat surface; Bellett et al. 2005). That
radius is the one at which, in the singular field of a crack at its threshold
(`K = σ_0 sqrt(π L)`), the mean of the largest principal stress
`K / sqrt(2 π r) cos(θ/2) (1 + sin(|θ|/2))` over the half ball ahead of its front is the
plain limit, as the point and the line read it: 1.535 `L` (1.320 `L` over the half disc of
the plane). The stress tensors are read or averaged component by component and instant by
instant, and the criteria judge the history of the tensor so obtained, as Susmel & Taylor
(2003) read the modified Wöhler curve at a critical distance.

**Inverse searches.** The length is found from the plain fatigue strength `σ_0` and the
nominal strength `σ_n` of a notch: that at which a method reads `σ_0` in the field of the
notch under `σ_n` (`inverse_length`: Brent's method on `log L`, its bracket widened until it
holds the root; Susmel & Taylor 2008; Santus et al. 2018). From two notches of different
sharpness and no plain specimen (`two_notches`), the length and the strength at which both
read one stress: where plain specimens fail from defects that the small volumes stressed at
notches do not hold, as in thick-walled cast irons, the strength so found is the intrinsic
one of the material (Benedetti et al. 2021; Pedranz et al. 2023). In finite life the length
depends on the life (Susmel & Taylor 2007): the lengths found at two lives or more give a
power law `L(N) = A N^B` (`length_of_life`).

**Fields of a cell.** In `fatigue` and `path_fatigue` a critical `distance` (the volume
method) replaces the history of each point by its mean over the ball of radius `1.54 L`
about it, over the points of its own phase that have stresses (the voids, NaN, left out),
before the criterion judges it (`mean_of_support`, `ball_mean`): the stresses, and the
strains for the criteria of strain. On a voxel image the mean is a convolution, by FFT on a
periodic image and on an image padded with zeros otherwise, each voxel weighted by the share
of its volume within the ball (`5³` sub-samples) and divided by the same convolution of the
indicator of the phase; on a mesh, over the elements whose centroids lie in the ball,
weighted by their volumes, periodic across the box of a periodic mesh. In a configuration,
`homogenization.fatigue.distance` gives the length (or a mapping of it and of the method).

*Checked.* El Haddad's length of Santus et al.'s 42CrMo4+QT at `R = 0.1` (7.2 MPa √m, `2 ×
337` MPa): 0.0363 mm. The point and the line read a field `1 + 2 / sqrt(1 + r / a)` exactly
(`1e-12`, `1e-9`); the radius of the volume method found again by integrating the crack's
field (1.535 `L`, within `2e-3`); the inverse searches find the length of that field again
(`1e-8`), and two notches of scales 0.02 and 0.2 the length and the strength at which both
were built (`1e-8`); the power law through three lengths. Over balls: a linear field is its
mean inside a padded grid to the round-off; the mean of a periodic cosine over a ball of
radius `R` is `3 (sin kR - kR cos kR) / (kR)³` times its value, found within `2e-3` on a
grid of 40³ voxels and within `1e-2` over the centroids of a coarser periodic cloud; two
phases side by side keep their values; voids stay NaN and are left out of the means. A hot
voxel in a uniform cycle loses more than half its utilization when read over balls, the
uniform part of the cell keeps its own; in the pipeline, the largest utilization of a matrix
about a stiff sphere falls when read over balls of radius 1.54, and stays above that of the
matrix alone.

*Limits.* The volume method averages the components of the tensor, where Bellett et al.
averaged the largest principal stress: the two agree where the principal directions do not
turn over the ball, as on the bisector of a notch. On a mesh the ball is resolved to the
size of the elements (their centroids). The point and the line read a hot spot along a
direction that is given; the fields of a cell are read by the volume method only. One length
serves every load (§321 shows the length of torsion ten times that of tension in a steel);
no size effect of the stressed volume or of its defects is modelled beyond the length.
