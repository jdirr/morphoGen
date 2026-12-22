# 186. Pre-cracked media: networks of cracks (`models.cracks`, `distributions.PowerLaw`)

Rocks, concretes and ceramics hold cracks long before they break: the microcracks of a granite,
the joints of a rock mass in sets of one orientation, the fractures that carry the flow of an
aquifer. The model `cracks` draws them as flat convex bodies in a matrix, with the measures
that rock mechanics and the mechanics of cracked solids use: their density, the intersections
of their network, its percolation and the moduli of the cracked solid.

**Cracks.** A crack is an oblate spheroid of semi-axes $a$, $b = e\,a$ and $c$ (the
penny-shaped crack of Eshelby and of Budiansky & O'Connell, elliptic for an elongation
$e < 1$), a flat cylinder (a disc) or a flat prism on a regular polygon inscribed in the
circle of radius $a$ (the polygonal fractures of discrete fracture networks, Dershowitz &
Einstein 1988), its aperture $2c$ a part of its diameter $2a$. Its normal follows a law of
axes (§2): isotropic, the law of Fisher (1953) about the pole of a set of
joints, of density $\kappa e^{\kappa\cos\theta}/(4\pi\sinh\kappa)$ in the angle $\theta$ to
the pole, or a mixture of several sets (Priest 1993); it is turned at random about its normal.
The diameters follow any law, in particular the truncated power law of the fractures of rocks
over decades of sizes (Bonnet et al. 2001): the density $C x^{-\alpha}$ on $[x_0, x_1]$, with
$C = (1-\alpha)/(x_1^{1-\alpha} - x_0^{1-\alpha})$ and the moments
$E[X^k] = C\,(x_1^{k+1-\alpha} - x_0^{k+1-\alpha})/(k+1-\alpha)$ ($C\ln(x_1/x_0)$ when
$k + 1 = \alpha$; log-uniform for $\alpha = 1$), drawn by inverting its distribution function
$F(x) = (x^{1-\alpha} - x_0^{1-\alpha})/(x_1^{1-\alpha} - x_0^{1-\alpha})$
(`{type: power_law, exponent, low, high}`). The centres are a Poisson process, the cracks
free to intersect, or a random sequential addition, no two cracks closer than a gap (the
distance of their bodies by the algorithm of Gilbert, Johnson & Keerthi, §176).

**Density.** With $A$ and $P$ the area and perimeter of the midplane of a crack, the crack
density of Budiansky & O'Connell (1976) is $\varepsilon = (2/\pi V)\sum A^2/P$, which is
$N\langle a^3\rangle/V$ for circular cracks of radii $a$; the area of the cracks per unit
volume (one face) $P_{32} = \sum A/V$; their porosity $\sum v/V$ ($1 - e^{-n E[v]}$ for a
Poisson network of $n$ cracks per unit volume). A realization of a target $\varepsilon$ or
$P_{32}$ draws sizes until the sum of the measures of its cracks reaches the target times the
volume (within the last crack), so that the density of every realization is the target. The
perimeter of an ellipse of semi-axes $a$ and $b$ is that of Ramanujan's second formula,
$\pi(a+b)\,[1 + 3h/(10 + \sqrt{4 - 3h})]$ with $h = ((a-b)/(a+b))^2$.

**Intersections.** Two cracks meet when the centre of one falls in the excluded volume of the
other, the volume of the Minkowski sum of the first and of the reflection of the second. For
flat convex cracks of normals at the angle $\gamma$, the mixed volumes of the sum give
$V_{ex} = A_1 w_2(n_1) + A_2 w_1(n_2)$, $w_2(n_1)$ the width of the second crack along the
normal of the first: $\sin\gamma$ times its width in its plane along the line of the planes,
whose mean over the turns of the crack in its plane is $P_2/\pi$ (Cauchy), so that $V_{ex} = \sin\gamma\,(A_1P_2 + A_2P_1)/\pi$ — $4\pi a^3\sin\gamma$ for two discs of
radius $a$, $\pi^2a^3$ on average over isotropic normals ($\langle\sin\gamma\rangle = \pi/4$;
Charlaix 1984). A crack of a Poisson network of $n$ cracks per unit volume, of sizes and
normals independent, meets on average
$$\rho' = n\,\frac{2\langle\sin\gamma\rangle}{\pi}\,E[A]\,E[P]$$
others ($n\pi^2\langle a\rangle\langle a^2\rangle$ for isotropic discs), $\langle\sin\gamma
\rangle = E|n_1\times n_2|$ over two normals of the law (by its rule of quadrature). Expressed
by $\rho'$, the threshold of percolation of random convex fractures barely depends on their
shape: near $\rho'_c \approx 2.3$ (Huseby, Thovert & Adler 1997; de Dreuzy, Davy & Bour 2000 for
laws of sizes). The theory gives $\rho'$ for cracks of no thickness; an aperture adds a little.

**Clusters and percolation.** The intersections found exactly (the bodies closer than a
billionth of their radius, by GJK) join the cracks into clusters (a search through their
graph). In a periodic box, each crack reached by the search takes a position, that of the crack
it was reached from plus the displacement between their nearest images; a cluster that reaches
a crack again at a position that differs by a period wraps around the box along that axis: an
infinite cluster of the periodic medium, which percolates (the criterion of wrapping of Newman
& Ziff 2001). In a box that is not periodic, a cluster percolates along an axis when it holds
cracks across each of its two faces.

**Moduli of the cracked solid.** A circular crack of radius $a$ in an isotropic matrix of
Young's modulus $E_0$ and Poisson's ratio $\nu_0$ opens under a normal traction $\sigma$ by
$\langle b\rangle = 16(1-\nu_0^2)a\sigma/(3\pi E_0)$ on average over its area, and slides under
a shear traction $\tau$ by $32(1-\nu_0^2)a\tau/(3\pi(2-\nu_0)E_0)$. Without interactions
between the cracks (Kachanov 1992), their extra compliance is
$$\Delta S_{ijkl} = h\left[\tfrac14(\delta_{ik}\alpha_{jl} + \delta_{il}\alpha_{jk} +
\delta_{jk}\alpha_{il} + \delta_{jl}\alpha_{ik}) - \tfrac{\nu_0}{2}\beta_{ijkl}\right],\quad
h = \frac{32(1-\nu_0^2)}{3(2-\nu_0)E_0},$$
with the crack density tensors $\alpha = (1/V)\sum a^3 n\otimes n$ and $\beta = (1/V)\sum a^3
n\otimes n\otimes n\otimes n$ (the cracks of other shapes counted as circular cracks of the
same $A^2/P$). For isotropic normals ($\alpha = \varepsilon I/3$),
$E_0/E = 1 + 16(1-\nu_0^2)(10-3\nu_0)\varepsilon/(45(2-\nu_0))$, $G_0/G = 1 +
32(1-\nu_0)(5-\nu_0)\varepsilon/(45(2-\nu_0))$ and $K_0/K = 1 + 16(1-\nu_0^2)\varepsilon/
(9(1-2\nu_0))$, the last for any law of normals (it depends on $\mathrm{tr}\,\alpha =
\mathrm{tr}\,\beta = \varepsilon$ alone); across parallel cracks $E_0/E_n = 1 +
16(1-\nu_0^2)\varepsilon/3$, along them $E = E_0$. The summary of a realization gives the
moduli of its own tensors along the axes; the theory those of the law of the model. The
self-consistent scheme of Budiansky & O'Connell (1976) puts each crack in the cracked solid:
its Poisson's ratio $\bar\nu$ solves
$\varepsilon = 45(\nu_0-\bar\nu)(2-\bar\nu)/(16(1-\bar\nu^2)(10\nu_0 - 3\nu_0\bar\nu - \bar\nu))$
(by bisection on $[0, \nu_0]$), then $\bar E/E_0 = 1 - 16(1-\bar\nu^2)(10-3\bar\nu)\varepsilon/
(45(2-\bar\nu))$, $\bar G/G_0 = 1 - 32(1-\bar\nu)(5-\bar\nu)\varepsilon/(45(2-\bar\nu))$,
$\bar K/K_0 = 1 - 16(1-\bar\nu^2)\varepsilon/(9(1-2\bar\nu))$, all vanishing at
$\varepsilon = 9/16$.

Validated in `tests/test_cracks.py`: the crack density of a realization the target within the
last crack, its $P_{32}$ and porosity the sums over its cracks, the porosity of polygonal
cracks that of random points within 15 %; the mean number of intersections of Poisson networks
of spheroids, elliptic pentagons and discs of a set of Fisher's law that of the excluded volume
within 8 %; a dense network percolating along the three axes and a sparse one along none,
cracks kept apart that never meet, a ring of three cracks wrapping around the box; the
isotropic moduli of non-interacting cracks from the tensors of an isotropic rule within 1e-3,
the bulk modulus of any law exact, the modulus across parallel cracks exact; the Poisson's ratio
of the self-consistent scheme that of its bulk and shear moduli, its dilute limit that of
non-interacting cracks; the moments, distribution function and draws of the power law.
