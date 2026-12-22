# 170. Graded models: functional gradients of biological materials (`models.graded`)

**The structure.** Biological materials vary their composition and their structure across
their sections: the arrangement, the distribution, the dimensions and the orientation of their
building units (Liu et al. 2017, Fig. 2c to g). The fibrous vascular bundles of bamboo grow
denser from the interior of the stem to its periphery, the tubules of the hoof wall of the
horse from its inner face to its outer one (Fig. 7c, d); the concentric layers of silica of the
spicules of sponges thin from about 1.5 µm near the core to 0.2 µm at the periphery (Fig.
8b); the microfibrils of a branch of spruce turn from about 40 degrees from its axis on its
lower side to almost parallel to it on its upper side (Fig. 9a). The local properties change
gradually or stepwise through the material, or across the interface between two components
(Fig. 2a, b), and two relations describe the gradual changes: a power law $P = P_0 z^k$, $k$
between 0 and 1, and an exponential $P = P_0 e^{az}$ of the distance $z$, increasing for $a >
0$ (p. 472). In the stem of the palm *Iriartea gigantea* the relative density grows as the
square of the distance $r$ to the axis, the local strength as $r^4$ (the square of the density)
and the local modulus as $r^5$; the flexural rigidity of the stem is about 2.5 times that of a
section of the same radius and mass of uniform density, and the stress of the stem bent by the
wind, which grows as $r^6$, stays just below the strength across the section (Liu et al. 2017,
p. 485 and Fig. 14a, after Gibson 2012).

**The model.** A graded model takes a model of the registry (`model`) and one of its numbers
(`parameter`: a float or a fraction; a vector as one value along the three axes; a
distribution as a constant), whose value follows a profile of a variable $t$ from 0 to 1:
along `axis`, from the lower face of the box to the upper one, or, `radial`, away from the
axis through the centre of the section normal to `axis`, $t = r/R$ (`radius` $R$, half the
smallest edge of the section by default; $t = 1$ beyond it, in the corners). With $P_0$ and
$P_1$ the `values` at both ends,

$$P(t) = P_0 + (P_1 - P_0)\,t,\qquad P_0 + (P_1 - P_0)\,t^k,\qquad P_0\left(\frac{P_1}{P_0}\right)^t,\qquad P_0 + (P_1 - P_0)\,\frac{g(t) - g(0)}{g(1) - g(0)},\quad g(t) = \tanh\frac{t - c}{w}$$

(`linear`, `power` of `exponent` $k$, `exponential` and `sigmoid` of `centre` $c$ and `width`
$w$): the power law of Liu et al. from $P_0 = 0$, their exponential with $a = \ln(P_1/P_0)$
per unit of $t$, and an interface at $c$ across which the value passes from 12 to 88 % of the
jump over $2w$ (a narrow interface); `steps` takes the `values` one after another over steps
of equal width. The domain is cut into `bands` slabs, or rings, of equal width in $t$ (8 by
default, one per step). The band $b$ is a realization of the model, in the whole domain, at
the value $P(t_b)$ of the middle $t_b = (b + 1/2)/N$ of the band, restricted to the band: a
point takes the phase of the realization of its band, and its label, offset by the labels of
the bands before it (the orientations and the phases of the labels of the bands one after
another, for `homogenize(image, materials, grains=labels, orientations=...)`). With `seeds:
shared` (the default) the bands have one seed, derived from that of the realization, so that
the models whose random draws do not depend on the parameter keep their germs, cells and
fields from band to band: the struts of a foam thicken, an excursion of one Gaussian field
rises with its threshold, a lattice or a TPMS keeps its cells, and only the parameter jumps
where the bands meet; with `independent` each band has a seed of its own.

With $\phi_k^b$ the implicit function of the phase $k$ of the band $b$ ($+\infty$ where the
band has not the phase), $s_b$ the signed distance to the band (negative in it: to the slab
between its faces, an arc of the circle of a periodic axis, or to its ring; the first and
last bands unbounded beyond the faces of the box and the radius) and $d_j$ the distance to the
face $j$ between the bands $j - 1$ and $j$ (and to the faces of a periodic box between the last
band and the first),

$$\phi_k = \min\Big(\min_b \max(\phi_k^b, s_b),\ \min_j \max(\phi_k^{j-1}, \phi_k^j, d_j - w)\Big),\qquad w = \min\Big(\frac{h}{2}, \text{reach}\Big)$$

($h$ the width of a band). The first terms are the phase of each band within it; in the band
$b$, the sign of $\phi_k$ is that of $\phi_k^b$. The second glue two bands along their face where
both have the phase, so that a phase that continues across a face has no interface there:
the zero set of $\phi_k$ is the boundary of the phase, the faces of the bands where the phase
stops at them included. The structures of two phases take $\phi_0 = -\phi_1$. On a grid, each
band is evaluated on the whole grid, its values kept in its band. On large grids, the bands
that evaluate the centres of any grid (those whose sections are sampled on their planes) are
evaluated plane by plane: the phases of a gradient along an axis, one band per plane, and the
functions, each plane by the bands within the band of the grid (little memory). The values are
the same, and a slab one voxel thick, the grid of a section, gives the slice of the image.

**Closed forms.** About a diameter, a circular section of modulus $E(r)$ has the flexural
rigidity $EI = \int E y^2\,dA = \pi\int_0^R E(r)\,r^3\,dr$ and the mass per unit length $m =
2\pi\int_0^R\rho(r)\,r\,dr$; a uniform section of the same radius and mass has the density
$\bar\rho = m/\pi R^2$ and $EI_u = E(\bar\rho)\,\pi R^4/4$. With $E = E_{max}(\rho/\rho_{max})^n$
and $t = r/R$,

$$\frac{EI}{EI_u} = \frac{4\int_0^1\rho^n t^3\,dt}{\left(2\int_0^1\rho\,t\,dt\right)^n},$$

(`flexural_rigidity_ratio`, by Gauss-Legendre over 64 panels for a profile, exact for the
staircase of $N$ rings, $\sum_b\rho_b^n(t_{b+1}^4 - t_b^4)/[\sum_b\rho_b(t_{b+1}^2 - t_b^2)]^n$),
and for $\rho = \rho_{max}t^k$

$$\frac{EI}{EI_u} = \frac{4}{kn + 4}\left(\frac{k + 2}{2}\right)^n,\qquad k = 2:\ \frac{2^{n+1}}{n + 2}$$

(`power_law_rigidity_ratio`). The palm stem, $\rho \propto r^2$ and $E \propto r^5$ ($n = 2.5$),
gives $2^{3.5}/4.5 = 2.514$, the factor of 2.5 of Liu et al.; open foams ($n = 2$) give 2. The
staircase of the middles of $N$ rings approaches it as $N^{-2}$: 2.298, 2.459, 2.500 and 2.514
for 4, 8, 16 and 96 rings. `GradedStructure.bending_gain` takes the fractions of phase 1 of
the rings of a realization, measured on voxels (`band_fractions`), or given.

No structure gives its fractions in a part of the domain. `phase_fractions` sums over the bands
their shares of the domain (equal slabs; the rings of a rectangular section by the area of a
disc within a rectangle in closed form, the corners in the last ring) times the fractions of
their realizations: those of the whole domain when the realization gives them exactly
(tubules, wood cells, crossed lamellae), else those expected of its model (the volume fraction
of its theory, or the `volume_fraction` that some models reach on each realization).

**Where the bands meet.** The bands are cut at their faces. Across a face, the phases of two
points at the distance $h$ on either side differ with the probability $p_b + p_{b+1} - 2P_{11}$,
$P_{11}$ the probability that both are in phase 1. For an excursion $\{Y > \lambda\}$ of one
Gaussian field (shared seeds) at the thresholds $\lambda_b$ and $\lambda_{b+1}$ of the
fractions $p_b$ and $p_{b+1}$, $P_{11} = P(Y_1 > \lambda_b, Y_2 > \lambda_{b+1})$ for standard
normal variables of correlation $\rho(h) = e^{-h^2/2\ell^2}$, which tends to $\min(p_b,
p_{b+1})$ as $h$ vanishes: the nested excursions differ across the face only where the field
lies between the two thresholds, $|p_{b+1} - p_b|$, risers of a staircase whose total area over
the faces does not grow with the number of bands. Within a band the same formula gives $2(p -
C(h))$. Independent bands give $P_{11} = p_b p_{b+1}$: a plane of interfaces over $p_b(1 -
p_{b+1}) + p_{b+1}(1 - p_b)$ of each face, about half, that no gradient of the structure has,
and whose area grows with the number of bands. Shared seeds help as far as the random draws
of the model do not depend on the parameter: Boolean spheres from 20 to 60 % in 4 bands keep
the first germs of one another, the denser bands adding germs to those of the sparser ones, and
differ across a face at 0.17 to 0.20 of it, against 0.43 to 0.50 for independent seeds (0.43 to
0.51 in closed form; 4 realizations of 16 × 16 × 8, radii 0.5, voxels of 0.125). Within a band,
a structure keeps its own morphology, but its objects (spheres, struts, cells) are cut at the
faces, and the specific surface, the chords and the connectivity near the faces are those of
the cut.

**Checked** (`tests/test_graded.py`, 20 tests, 16 s; 13 s without the slow one).

* The profiles: the power law from 0 is $P_1t^k$, the exponential $P_0e^{at}$ with $a =
  \ln(P_1/P_0)$, increasing or decreasing; the sigmoid takes $P_0$ and $P_1$ at the ends, half
  the jump at $c$ and 12 and 88 % of it at $c \mp w$ to $10^{-3}$; the bands take the values of
  the middles (0.15, 0.25, 0.35 and 0.45 for 4 bands from 0.1 to 0.5) and the steps their own.
* The closed forms: $2^{3.5}/4.5 = 2.514157$ and 2 for $n = 2$; the quadrature of $t^k$ against
  the closed form to $10^{-12}$ ($k$ = 1, 2, 3; $n$ = 1, 2, 2.5); a tube (the outer of four
  rings) $175/112$; the staircases of 4, 8, 16 and 96 rings 2.2982, 2.4586, 2.5002 and 2.5138.
* The palm stem realized: a gyroid of solid fraction $0.6(r/R)^2$ in a periodic box of 16 × 16
  × 1 cells ($R$ = 8 cells), measured on 151 × 151 × 9 voxels (9.4 per cell): its 4 and 8 rings
  within $4\cdot10^{-4}$ and $1.2\cdot10^{-3}$ of the profile, and $EI/EI_u$ = 2.2973 and 2.4557
  against 2.2982 and 2.4586 for the staircase of the profile (2.2982 from the expected
  fractions of the gyroids, their theory); in 24 × 24 × 1 cells (slow), 16 rings within
  $1.6\cdot10^{-3}$, 2.4982 against 2.5002, and 32 rings, 0.375 cell wide, within
  $3.2\cdot10^{-3}$, 2.5095 against 2.5107, the closed form being 2.5142. Voxels commensurate
  with the cells (8 per cell) sample every cell at the same points, and the fractions of the
  rings jump between the few values of the gyroid on that lattice (0.094, 0.219, 0.5).
* Through the thickness: Boolean spheres from 10 to 50 % in 4 bands along z (a box of 16, radii
  0.5, voxels of a quarter of the radius): the bands at 0.163, 0.258, 0.352 and 0.460 (periodic)
  and 0.157, 0.266, 0.348 and 0.464 (not periodic), the fluctuation of a band about 0.007 over 8
  seeds; the expected fraction 0.3; $10^5$ random points against the voxels within $6\cdot
  10^{-3}$. A gyroid whose cell shrinks from 2 to 1 along z at a fraction of 0.3 (4 bands, a
  box of 8 that is not periodic): the bands at 0.299 to 0.302 and $S_Va$ = 2.847 to 2.869 ($a$
  the cell), constant within 0.8 %.
* Where the bands meet: an excursion of a Gaussian field ($\ell$ = 0.5) from 20 to 60 % in 8
  bands along z of a periodic box of 24 × 24 × 8, voxels of $\ell/4$: the layers within the
  bands differ at 0.0728 of their voxels against 0.0732 ($2(p - C(h))$); across the faces, shared
  seeds 0.0849 against 0.0845 (each face within 0.013), independent seeds 0.468 against 0.461
  (each within 0.025), 5.5 times more. Over 10 seeds (4 bands, 16 × 16 × 8): shared 0.112,
  0.120, 0.115 against 0.110, 0.115, 0.116; independent 0.425, 0.479, 0.504 against 0.425,
  0.485, 0.505.
* The implicit functions of a gyroid graded along z (periodic), Boolean spheres in rings,
  spheres whose radius grows along x (not periodic, independent seeds), coated spheres (three
  phases) and coated gyroids (the distance transform of their voxels: functions on grids
  only): their signs are the phases of the voxels on grids of $37^3$ and $29^3$, but at ties
  (below 2 % of the voxels: the planes of centres exactly on a face), and the phases partition
  the points; the functions at the centres of the voxels are those of the grid within $2\cdot
  10^{-6}$; a gyroid at 0.2, 0.3 and 0.4 along z (one cell): on the faces, the points of the
  solid on both sides lie inside it, those of the solid on one side only on its boundary
  (exactly 0), the others outside. The JSON of a realization gives it back, and the same seed
  the same realization.
* Sections: the slabs one voxel thick of a grid of $24^3$ along the three axes give the slices of
  the phases and of the functions, exactly; evaluated plane by plane, the bands give the values
  of the whole grid. Labels: Voronoi grains whose boundaries thicken along y in 3 bands, 90
  labels, 30 per band, those of each band offset by 30, the orientations and the phases of the
  labels those of the bands one after another; the labels of the slabs, those of the grid.
* The fractions against $4\cdot10^5$ random points: a gyroid along z (bands of one cell) 0.2998
  against 0.2998, in rings 0.3263 against 0.3261; tubules whose fraction grows from 0.15 to 0.4
  across x (the fractions of the realizations of the bands, in the whole domain) 0.2498 and
  0.0247 against 0.2493 and 0.0239 for the walls and the lumens. The shares of rings of radius 7
  in a section of 12 × 8 (cut by the box) against $2.9\cdot10^6$ pixels within $2\cdot10^{-4}$.
* Shared seeds: one seed for the bands, the excursions of one field nested (the solid of a band
  within that of the next); independent: one each. The errors: a parameter that the model has
  not (the message lists its numbers), a string, a distribution that is not a constant, a vector
  of unequal components, a band whose model refuses its value (the band and the value named),
  steps whose bands are not one per value, an exponential through zero, a radius without rings.

**Beyond the tests.** The template `graded` (the palm stem: an excursion of one Gaussian field,
$\ell$ = 0.25 mm, its solid fraction $0.6(r/R)^2$ in 16 rings, $R$ = 10 mm, in a periodic box of 20
× 20 × 2 mm, voxels of 0.1 mm; 2 s): a solid fraction of 0.3567 against 0.3560 expected (the
rings and the corners). Its rings lie within 0.028 of the profile, the fluctuations of one field
over rings 2.5 correlation lengths wide, and give $EI/EI_u$ = 2.444 ($n = 2.5$) and 1.958 ($n =
2$) against 2.500 and 1.992 for the staircase of the profile and 2.514 and 2 in closed form;
other realizations give 2.43 to 2.57. An open foam whose struts thicken linearly with the radius
(the density as $r^2$ at first order) falls short of it: the struts overlap at the nodes, which
the first order counts twice, and leave the outer rings at about 0.18 instead of 0.27; the
realization tried (400 cells in 20 × 20 × 4 mm, 12 rings) gives 2.19.
