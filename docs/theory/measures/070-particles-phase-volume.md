# 70. Particles of a phase in a volume (`analysis.particles`)

The stereology of §39 recovers the sizes of particles from their sections; in the volume
of an image they are measured one by one. The distance `d(x)` of each voxel of the phase
to the other phase is highest at the heart of the particles and low in the necks where
two of them touch or overlap. Its maxima of prominence at least `h` (the descent from a
maximum to the saddle towards a higher one: a neck, not the roughness of a surface; found
by a union-find over the voxels in decreasing distance) are the markers of the
particles, and the watershed of `−d` (Meyer's flooding: the voxels conquered from the
markers in decreasing order of the lowest distance on their path) shares the phase
between them: two overlapping balls are cut by the plane of their neck. The kernels of
the sections (`kernels.watershed`) now take volumes: 26-connected voxels (8-connected
pixels in a plane, as before: the sections are volumes one voxel thick), through the
faces of a periodic image, where the distance is that of the wrapped image. Without the
watershed, or with a prominence that no neck reaches, the particles are the connected
parts of the phase.

In an image that is not periodic, a particle cut by the frame is known in part only. It is
left out, and a particle of extents `w_i` voxels in an image of `n_i` voxels counts for

    Π n_i / Π (n_i − 1 − w_i),

the inverse of the fraction of its positions that keep it whole in the frame (Miles 1974;
Lantuéjoul 1980): the number of particles per unit volume and the distribution of their
sizes are then unbiased, where the count of the whole particles misses the large ones
most. `particle_sizes` returns the labels, the volumes (radii of the balls of the same
volume), the centres and the weights; the measure `particles` gives their number per
unit volume, the mean and the coefficient of variation of their radii, also to the
statistics of representative volumes.

Checked (`tests/test_particles.py`): two balls of radius `R` whose centres are `d` apart,
one of them across a face of the periodic box: two particles of volume `4πR³/3 − πh²(3R −
h)/3`, `h = R − d/2` (the ball less its cap), to 0.7 % on 64³ voxels, their centres on
the axis; one particle without the watershed; a packing of 155 hard spheres of radii
0.05 to 0.1 that touch in the voxels (fewer connected parts than spheres): 155 particles
at the centres of the spheres (a quarter of a voxel), with their radii (0.5 %); in its
eight windows of half its edge, taken as images that are not periodic, 154.5 particles
per unit volume with the weights for 155, and 49 for the whole particles alone; discs
of a planar image: the sections of §39, to round-off.
