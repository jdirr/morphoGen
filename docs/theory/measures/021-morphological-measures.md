# 21. Morphological measures (`analysis.morphology`)

**Chords.** The chords of a phase are its runs along the lines of the grid. With the
mean chord lengths $\bar\ell_1$ and $\bar\ell_0$ of the phases along isotropic lines,
$\bar\ell_1 = 4p/S_V$ and $\bar\ell_0 = 4(1-p)/S_V$; on a grid, along one direction, the
chords of the two phases alternate on every line that crosses both, so that on periodic
images $\bar\ell_1/\bar\ell_0$ is exactly the ratio of the volumes of the phases on those
lines ($p/(1-p)$ when every line crosses both phases). For a Boolean model of
spheres the chords of the pores are exponential with mean $1/(\theta\pi E[r^2])$.

**Granulometry and local thickness.** The opening of a phase $X$ by a ball of radius
$r$ is the union of the balls of radius $r$ inside $X$. On an image, as in the local
thickness of Hildebrand & Rüegsegger (1997), the balls are centred on the
voxels at distance at least $r$ from the complement (Euclidean distance transform, in
half-voxel steps of $r$) and cover the voxels closer than $r$ to their centre. Each voxel
gets the largest radius whose opening keeps it, so that the kept fractions decrease
(discrete balls do not make exact granulometries); the local thickness is twice that
radius, and the pore sizes are the local thickness of the pores. A layer of $n$ voxels
has thickness exactly $n$ voxels; a ball of radius $R$ voxels has a mean radius within
about a voxel and a half of $R$.

**Euler characteristic.** For 6-connected voxels (their complement 26-connected),
$\chi = V - E + F - C$, counts of the voxels, of their pairs of face neighbours, and of
their $2\times2$ and $2\times2\times2$ blocks (Ohser & Mücklich 2000), on the torus for
periodic images. It is the number of components minus tunnels plus cavities: 1 for a
ball, 0 for a ring, 2 for a hollow ball, $-1$ for a ring with a bar. With the volume
fraction and the specific surface it gives three Minkowski densities. Objects closer
than a voxel touch on the image, and the thin lens of two objects that barely overlap
breaks into pieces. For Boolean models the bias does not vanish as the voxels shrink: the
pairs within a voxel of tangency become fewer, their lenses longer and of more pieces.
For Boolean spheres at a porosity of 0.5, `χ_V R³` is −0.061, −0.065 and −0.067 at 4, 8
and 12 voxels a radius (three realizations each, a scatter of 0.001 to 0.007), against
−0.0525 by Miles' formula (§39). Arns et al. (2001) compare their images with formulas
of the lattice for the same reason. A model is therefore compared with an image through
its realizations, measured on the same voxels (§232), not through the closed form.

**Geometric tortuosity.** Shortest paths inside a phase (26-connected voxels, Euclidean
steps, Dijkstra's algorithm) from one face of the box to the opposite face, divided by
the distance between the faces; infinite when the phase does not percolate.
