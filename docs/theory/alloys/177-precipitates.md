# 177. Precipitates (`models.precipitates`, `distributions.LSW`)

The model `precipitates` places particles of a shape (§176) in a matrix: their
**equivalent diameters** $d$ (the diameter of the sphere of the same volume) of any law,
the semi-axes of a particle $s\,(\alpha, \beta, \gamma)$ with $s^3 V_1 = \pi d^3/6$ ($V_1$
the volume of the shape at the unit scale), and its proportions an aspect ratio (a plate,
a rod or a lens: its thickness or length over its diameter; a needle, a capsule, its whole
length over its diameter) or its relative semi-axes. Their number comes from the volume
fraction (sizes drawn until their volumes come closest to $f V$), a number density or a
number.

**Coarsened sizes.** Ostwald ripening drives the radii towards the law of Lifshitz &
Slyozov (1961) and Wagner (1961): $u = r/\bar r$ of density

$$
h(u) = \tfrac49\,u^2\Big(\frac{3}{3+u}\Big)^{7/3}\Big(\frac{3/2}{3/2-u}\Big)^{11/3}
\exp\Big(-\frac{u}{3/2-u}\Big), \qquad 0 \le u < 3/2,
$$

whose integral and mean are 1: the law `lsw` of a mean (of radii or of diameters alike),
drawn by the inverse of its distribution function on 4097 nodes, its moments by
Gauss–Legendre quadrature.

**Orientations.** `random` draws uniform rotations (unit quaternions uniform on the
3-sphere); `aligned` gives each particle the axes of the crystal of the matrix
(`crystal`, Bunge angles: the axes $g^T$ for $g$ the passive rotation, crystal $= g$
sample) or of the box; a family of the cubic crystal ($\{100\}$, $\{110\}$, $\{111\}$,
$\{112\}$, $\langle uvw\rangle$...) puts the third axis of each particle (the normal of a
plate, the axis of a needle) along one of its variants with equal probabilities, its
first axis along a cube axis or a $\langle110\rangle$ of the plane of the variant — the
$\theta'$ plates of Al–Cu and the $\gamma''$ discs of Inconel 718 on $\{100\}$ (three
variants), the T1 and $\eta'$ plates on $\{111\}$ (four), the $\beta''$ needles of
Al–Mg–Si along $\langle100\rangle$; a law of directions (`axis_law`) draws the third axes
instead (a fibre texture), each particle turned at random about it; `spread` turns every
particle by a normal law of angles about a random axis.

**Placements.** `random`: random sequential addition with the gap $g$ (§176), the
smallest distance between the surfaces of two precipitates; `boolean`: independent
centres; `lattice`: the sites of a cubic, bcc, fcc or hexagonal lattice of whole cells in
the box, each moved by up to half the `disorder` times the side of the cells along each
axis and kept $g$ away from the others, the sizes scaled together to the fraction;
`clustered`: a Matérn cluster process, each particle uniform in the ball of `cluster_radius`
about the centre of its cluster (`cluster_size` particles each on average; a particle
that finds no room in its cluster after a thousand trials goes to another); `rows`: along
lines parallel to an axis placed at random across it, at a mean `spacing` along them
(precipitates on dislocations, stringers); `bands`: in slabs across an axis, of period
`spacing` and width `band_width` (segregation bands). The non-periodic windows are cut from a
periodic box larger by two bounding radii and the gap.

**Theory.** For the number density $n_V = f/E[v]$, $E[v] = \pi E[d^3]/6$:

* the specific surface $S_V = n_V\,A_1\,(\pi/6V_1)^{2/3}E[d^2]$ ($A_1$ the area at the unit
  scale; the shapes of a closed-form area), and the mean free path of the matrix, its mean
  chord, $\lambda = 4(1-f)/S_V$;
* the mean width $\bar w$, the mean caliper diameter ($2/4\pi$ times the integral of the
  support function over the directions: on a Fibonacci sphere of 5810 points, exact for
  polyhedra within $10^{-4}$; $d$ for spheres, $3\ell/2$ for cubes of edge $\ell$,
  $(\pi r + H)/2$ for cylinders, $2r + H/2$ for capsules), and the number of sections per
  unit area of a plane, $N_A = n_V\,E[\bar w]$ (exact for isotropic orientations, or
  averaged over the directions of the planes), whose spacing is $N_A^{-1/2}$ (the spacing
  of the obstacles of Orowan in a slip plane);
* the mean distance from a point of a Poisson process to the nearest other,
  $\Gamma(4/3)(4\pi n_V/3)^{-1/3} \approx 0.554\,n_V^{-1/3}$ (dilute random precipitates);
* a Boolean placement: the fraction $1 - e^{-n_V E[v]}$ and the surface
  $n_V E[A]\,e^{-n_V E[v]}$ (§1).

The realization gives its exact fraction (the volumes of its bodies), the distance of each
precipitate to its nearest neighbour, centre to centre and surface to surface (GJK among
its eight nearest centres): the spacing and the gaps of the realization.

Validated in `tests/test_precipitates.py`: spheres at 15 % with a gap of 0.01 within half a
sphere of the fraction, no gap below 0.01, their voxels at their exact volume, their
specific surface within the discretization of their number, the mean free path and the
nearest distance of the theory; random plates whose calipers along the axes average to the
mean width within 3 %, cut by planes as many times as the sections per unit area within
6 %; plates on $\{100\}$ of a turned crystal, their normals on its three cube axes, all
three used, cuboids aligned with the crystal, needles on the six $\langle110\rangle$,
scattered plates within their spread; an fcc lattice of whole cells whose centres stay
within the disorder of its sites at the fraction, clusters whose neighbours are closer
than those of random precipitates, rows on few lines, bands holding every centre, a
Boolean model at $1 - e^{-f}$; the law LSW (its integral and mean 1, its third moment,
drawn sizes within a Kolmogorov distance of 0.01, scaled), the largest equivalent diameter
3/2 of the mean; a window that is not periodic at the fraction, a configuration and the
errors of the parameters.
