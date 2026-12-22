# 176. Convex particles and their clumps: implicit functions, GJK, placement and packing (`models.particles`, `kernels.convex`)

The particles of the models of alloys and of discrete assemblies (§177–§188) are bodies made
of one convex primitive or a clump of several, each a shape in its own frame,
$x = c + R\,y$ ($c$ its centre, the columns of $R$ its axes in the sample): a sphere, an
ellipsoid of semi-axes $(a, b, c)$, a superellipsoid
$|y_1/a|^p + |y_2/b|^p + |y_3/c|^p \le 1$ ($p \ge 2$: a cuboid rounded at its edges, a box
as $p \to \infty$), a box, a cylinder (a disc, a rod), a capsule (a needle), a biconvex
lens (the intersection of two balls of radius $R = (a^2 + c^2)/2c$, of rim radius $a$ and
half thickness $c$), or a convex polyhedron of a table (the five Platonic solids, the
cuboctahedron, the truncated octahedron, the rhombic dodecahedron, or one's own),
stretched by $(a, b, c)$ along its axes. A primitive of a clump is placed in the frame of
its body ($c_b + R_b o_p$, axes $R_b Q_p$).

**Implicit functions.** Each shape has a function $\varphi$ negative inside, zero on its
surface and 1-Lipschitz (§11): the signed distance for spheres, boxes, cylinders and
capsules; for lenses and polyhedra, the largest of the signed distances to the balls and
half-spaces they are the intersection of (the distance inside, a lower bound outside); for
ellipsoids and superellipsoids $\varphi = \min(a, b, c)\,(\|y/s\|_p - 1)$, 1-Lipschitz since
$\|u\|_p \le \|u\|_2$ for $p \ge 2$ (a lower bound of the distance outside). The function of
the phase of a set of bodies is the smallest over them, that of the matrix minus the
smallest over all. Since a primitive holds the ball of its inner radius $r_\mathrm{in}$
about its centre and its function is a largest of signed distances to sets that hold that
ball, the set $\{\varphi \le t\}$ lies in the primitive scaled by $1 + t/r_\mathrm{in}$
about its centre: the functions below a band $t$ are found within
$r\,(1 + t/r_\mathrm{in})$ of the centres ($r$ the bounding radius), and those of the
points and of the voxels near the interfaces are exact whatever the elongation of the
shapes.

**Distances (Gilbert, Johnson & Keerthi 1988).** The support function of a convex set $K$
gives its point farthest along a direction $u$, $s_K(u) = \arg\max_{x\in K} u\cdot x$: in
closed form for every shape (a superellipsoid: $y_i = s_i\,\mathrm{sgn}(w_i)|w_i|^{q-1}/
\|w\|_q^{q-1}$, $w = s\circ u$, $q = p/(p-1)$; a lens: the point of a cap or of the rim
circle by the angle of $u$ to the axis; a polyhedron: its farthest vertex). The distance
of two convex sets $A$ and $B$ is the norm of the point of $A - B$ nearest the origin,
$s_{A-B}(u) = s_A(u) - s_B(-u)$; GJK approaches it by simplices of support points, the
point $v$ of each simplex nearest the origin (Ericson 2005, §5.1) and $w = s_{A-B}(-v)$
giving the bounds $v\cdot w/|v| \le d \le |v|$: a test against a gap $g$ ends as soon as one
of them settles it, a distance as soon as they agree within $10^{-10}$ (or 5 % for the
lower bounds of the packing), and two shapes overlap when a tetrahedron of the simplex
holds the origin. The distance of two bodies is the smallest over the pairs of their
primitives, the pairs whose inner balls overlap at once 0 and those whose bounding balls
are farther than the gap skipped.

**Random sequential addition.** The bodies of fixed axes are placed one after another (the
largest first), each at the first trial centre where it comes no closer than $g$ to those
already placed (linked cells at least as large as the largest distance of interaction;
the nearest periodic images): a hard-core process whose gap is exact for any shapes; the
trials are uniform in the box, or drawn about the centre of a cluster, along a row or in a
band (§177).

**Packing by growth.** Denser assemblies come from hard-particle Monte Carlo: placed at
random at the scale $s_0$ that fills a quarter of the box, the bodies are moved (a random
translation and a rotation about a random axis, rejected when it brings the body into
contact with another; the steps adapted to an acceptance near a third) and grown, each by a
part $\gamma$ of its clearance $d$ (a lower bound of its distance to the nearest body)
over its bounding radius $r$, $s' = s + \gamma\,(d - \varepsilon)/r$: scaled about its
centre by $s'/s$, the body moves within $(s' - s)\,r < d$ of itself, so that no growth
needs a test ($\varepsilon = 10^{-9}\,r_\max$ above the round-off of the distances). Each
body grows as its neighbours leave it room, and no single contact holds the others back as
an affine compression of the box does; slow growths ($\gamma$ small) let the assembly
rearrange and pack denser, fast ones jam it sooner (cubes: 0.56 at $\gamma = 0.02$, 0.46
at 0.1, for 200 cubes). The packing stops when every body has its size, or when the mean
scale has not grown by $10^{-5}$ in a number of sweeps (jammed; the bodies left smaller).
A uniaxial compaction compresses the box along one axis instead, by trial affine
compressions $e^{-u\delta}$ rejected when they make two bodies overlap (the isobaric moves
of an infinite pressure), $\delta$ adapted to their acceptance.

**Rasterization.** The voxels whose centres a body's primitives hold take its label (the
bodies, then the matrix); a periodic box sees the images of the bodies through its faces.

Validated in `tests/test_convex_particles.py`: the distances of spheres, boxes (turned
too), ellipsoids, cylinders, capsules and lenses whose nearest points are known; 150
random pairs of Platonic solids: overlapping exactly when the linear programme of their
half-spaces has an interior point, at the distance of the quadratic programme over the
convex combinations of their vertices within $10^{-6}$; the volumes and areas of the
Platonic solids by their edges, the mean widths of the tetrahedron ($3\ell\arccos(-1/3)/
2\pi$), the cube, the cylinder and the capsule, the volumes of the lens and of the rounded
cuboid between its ellipsoid and its box, the areas of ellipsoids against Legendre's
closed form of the spheroid; bodies of seven shapes placed with a gap of 0.1: no two
closer than 0.099, the voxels at their exact volumes within 1 % (supersampled too), the
functions of the points negative exactly on them, 1-Lipschitz, those of the grid of the
sign of its voxels, the geometry back from its dictionary; equal spheres grown to 0.5
without overlap, their contacts at the distances of their centres; cubes compressed along
one axis, the box shorter along it only, without overlap; the variants of the cubic
families.
