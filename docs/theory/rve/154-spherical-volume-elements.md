# 154. Spherical volume elements: antipodal conditions, the anisotropy of the shape (`mesh.ball`, `rve.spherical`, the condition `antipodal`)

**The conditions** (Glüge, Weber & Bertram 2012, who call them periodic; Glüge & Weber
2013, antipodic). A volume element $\Omega$ symmetric with respect to its centre $c$ has, at
each point $x^+$ of its boundary, an antipode $x^- = 2c - x^+$ whose normal is opposite,
$n^- = -n^+$ — on a sphere, the only point with that normal. The antipodal conditions,

$$
u(x^+) - u(x^-) = E\,(x^+ - x^-), \qquad t(x^+) + t(x^-) = 0,
$$

give the fluctuation $w = u - E(x - c)$ the same value at antipodes. The mean strain is
then the macroscopic one, $\langle\varepsilon\rangle = E + \frac{1}{V}\int_{\partial\Omega^+}
\mathrm{sym}\big((w^+ - w^-)\otimes n^+\big)\,dA = E$, and
$\langle\sigma:\varepsilon\rangle - \Sigma:E = \frac1V\int_{\partial\Omega}(t - \Sigma n)
\cdot w\,dA = 0$ by the opposite tractions: Hill's lemma holds whatever the
microstructure, periodic or not. The admissible fluctuations hold the constants
(translations: one node fixed) and no rotation ($W(x - c)$ is odd). Their spaces nest —
$w = 0$ on $\partial\Omega$ (kinematic) within the antipodal ones within all fields (static:
tractions $\Sigma n$) — and so do the energies: $C_{subc} \le C_{antipodal} \le C_{kubc}$ as
quadratic forms. On a box, the periodic conditions pair a point with its translate, the
antipodal ones with its reflection through the centre: another set of conditions on the
same cube, with the same lemma.

**A microstructure symmetric about the centre.** If $C(2c - x) = C(x)$, the antipodal
conditions are the kinematic ones: with $w$, $-w(2c - x)$ solves the problem too (the
affine part is odd), so that $w(x) = w_0 - w(2c - x)$ up to a constant, and with
$w^+ = w^-$ the fluctuation is constant on the boundary. The antipodal conditions relax
the kinematic ones only through the part of the microstructure that is not centrosymmetric:
a ball about a centred inclusion is solved as under kinematic conditions (to round-off), an
off-centre inclusion falls strictly between the static and the kinematic stiffness.

**The meshes.** The ball is the image of the cube $[-1, 1]^3$ meshed by its Kuhn
triangulation (six tetrahedra per cube of a grid, the diagonal reflected along the odd
cubes, §11) by the radial map $x \mapsto x\,|x|_\infty / |x|_2$, which sends each cube centred
at the origin onto the sphere of its radius. The triangulation is symmetric with respect to
the centre for any number of divisions $n$: the reflection of the cube of index $i$ is that
of index $n - 1 - i$, whose diagonal is the reflection of the first one's (the parities of
$i$ and $n - 1 - i$ differ for $n$ even, agree for $n$ odd, and either way the two diagonals
coincide). The grid coordinates $(2i - n)/n$ are exact opposites and the map is odd: the
nodes of the sphere come in exact antipodal pairs. Of the maps of the cube onto the ball,
the radial one keeps the elements of the corners fattest: the smallest quality stays about
0.25 under refinement (0.30, 0.26, 0.24 at 8, 16, 24 divisions), where the elliptic map
falls to 0.05 at 16 divisions and Laplacian smoothing raises the mean quality but lowers
the smallest. With 10-node elements the mid-edge nodes of the sphere are projected onto it:
the volume of a mesh of 10 divisions is that of the ball to $2\cdot10^{-5}$ (4-node: 1.2 %).
The averages are taken over the volume of the mesh, recorded with it (and that of its
elements when they are moved), over which the mean strain is exactly $E$: the integral of
$\mathrm{sym}(u \otimes n)$ over the surface of a heterogeneous ball gives it to $10^{-13}$.

**The map of the conditions.** The nodes of the boundary on the positive side of the
centre (the first coordinate of $x - c$ that is not zero is positive) are slaves; a slave
with a node at its antipode takes its value (the balls, and the Kuhn triangulation of a box,
symmetric as well). The others are interpolated with the shape functions of the face of the
boundary nearest to their antipode (the closest point of each candidate triangle), and the
slaves interpolated on faces that hold other slaves — about the plane that separates the two
sides — are resolved together: $w_s = A w_s + B w_m$, $w_s = (I - A)^{-1} B w_m$. A slave
whose antipode lies off the boundary (a pore meets the surface there) stays free.
Interpolated conditions are approximate, as are periodic conditions on faces that do not
match: the mean of $w \otimes n$ over the surface no longer vanishes, and a homogeneous ball
whose upper cap is turned by 0.02 rad is off by 2 % (exact under kinematic conditions). The
reduction $w = T w_m$ is that of the periodic conditions, for the elastic and transport
problems and for the loading paths (plasticity, finite strains; the damage regularized on
the reduced unknowns). A ball refuses periodic and mixed conditions, defined on the faces of
a box.

**Anisotropy.** Glüge et al. measure the anisotropy of a stiffness by the direction of its
logarithm: in an orthonormal basis of the symmetric tensors (Mandel), $\tilde C = C /
\det(C)^{1/6}$ and $D = \ln\tilde C / |\ln\tilde C|$,

$$
a = \Big|D - (P_1 :: D)\,P_1 - \tfrac15 (P_2 :: D)\,P_2\Big|, \qquad
a_c = \Big|D - (P_1 :: D)\,P_1 - \tfrac12 (P_2^c :: D)\,P_2^c - \tfrac13 (P_3^c :: D)\,P_3^c\Big|,
$$

with the isotropic projectors $P_1 = \frac13 I \otimes I$, $P_2 = \mathbb I - P_1$ and the
cubic eigenprojectors of axes $d_i$, $P_2^c = \sum_i d_i^{\otimes 4} - P_1$ (rank 2: the
deviatoric strains along the axes) and $P_3^c = \mathbb I - \sum_i d_i^{\otimes 4}$ (rank 3:
their shears) — the factors 1/2 and 1/3 are their ranks. $a$ lies in $[0, 1]$ and is the
same for $C$, $\alpha C$, $C^{-1}$ ($D \to -D$) and any rotation of $C$; $a_c \le a$, and
$a / a_c$ tells how much of the anisotropy is cubic. For a cubic stiffness the eigenvalues
are $k_1 = C_{11} + 2C_{12}$, $k_2 = C_{11} - C_{12}$, $k_3 = 2C_{44}$ and the Zener ratio
$Z = k_3 / k_2$. Copper ($C_{11}, C_{12}, C_{44}$ = 168.4, 121.4, 75.4 GPa): $a = 0.690$,
$a_c = 0$ in its axes, $Z = 3.2$.

**The windows.** `spherical_window` and `cubic_window` cut a ball (diameter $D$) or a cube
(edge $D$, or of the ball's volume) out of one realization of a microstructure, each element
in the phase at its centroid, as Glüge et al. assign the materials at the integration points
of a mesh blind to the interfaces: at the same element size, what differs is the shape and
the conditions. `shape_study` solves the balls (antipodal, kinematic, static) and the cubes
(periodic, antipodal, kinematic, static) at the same random centres, optionally keeping the
centres whose ball holds the target fraction within a tolerance (0.3 within 0.005 in the
paper), and gives, per shape, condition and size, the statistics of the isotropic moduli,
the mean anisotropy of a window and the measures of the mean stiffness — the anisotropy
left once the windows are averaged, that of the shape and the conditions. Its rows feed the
statistical analysis of §13 (one series per shape and condition).

**What runs here.** The case of Glüge et al.: a matrix ($E$ = 5000, $\nu$ = 0.4) holding
30 % of stiff spheres ($E$ = 50 000, $\nu$ = 0.3) of diameter 1, hard-core in a box of edge
12, cut into balls and cubes of size $D$ = 1, 2, 3 (diameter, edge) at ten common centres,
six 4-node elements per unit length: 210 problems in 97 s. The mean Young's moduli are ordered
as the energies — at $D$ = 3, 9410 (static), 10 824 (antipodal), 12 703 (kinematic) for the
balls, 9628, 10 958 and 12 931 for the cubes, 11 027 under periodic conditions — and their
dispersion falls with the volume: 7.3 % for the ball of $D$ = 3 (volume 14), between the
9.1 % and 5.6 % of the periodic cubes of volume 8 and 27. Averaged over the ten windows, the
stiffness of the periodic cube of $D$ = 1 is anisotropic, and its anisotropy is cubic:
$a$ = 0.163, $a_c$ = 0.032, $Z$ = 0.82 (Glüge et al., for their smallest periodic cube:
0.198, 0.019, 0.765); that of the ball under antipodal conditions is not: $a = a_c$ = 0.039,
$Z$ = 1.00. At $D$ = 2 and 3 the periodic cube keeps $a / a_c$ = 1.3 and 2.0, $Z$ = 0.97 and
0.95, where the antipodal ball has $a \approx a_c \approx 0.02$ and $Z$ = 1.00 and 0.99 —
what is left in the mean of ten windows. The other conditions on the same cubes leave $Z$
between 0.97 and 0.99 ($a$ = 0.025, $a_c$ = 0.022 under antipodal conditions at $D$ = 1):
the cubic anisotropy of the small periodic cube comes from the pairing of faces that differ
more than from its shape.

Glüge and Weber (2013) weighed the cost: at the same volume the sphere has 19.4 % less
surface, hence fewer coupled nodes; with a direct solver, periodic or antipodal coupling
multiplied the time of an iteration by about 3 (sphere) to 5 (cube) over kinematic
conditions, an iterative solver hardly noticed it (1.2 and 1.1), and the faster convergence
of the coupled conditions paid for it with either solver and shape. Their hexahedral meshes
of the sphere needed 1.7 times more nodes per volume, which almost cancelled its advantage
but for the small volume elements. Here the ball of diameter $D$ and the cube of edge $D$ are
the same grid of $n^3$ cubes of six tetrahedra, the ball's elements smaller in the ratio of
the volumes, $\pi / 6$.
