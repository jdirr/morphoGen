# 117. Seeds of the plane and the figures of the verification (`models.seeded`, `viz.figures`)

**Seeds of the plane.**
`seeded_laguerre` with `dimension: 2` draws elliptical seeds in the middle plane $z$ of the
box: their equivalent diameter $d$ is that of the disc of their area, $\pi a b = \pi d^2/4$,
with their ratio $a/b$ and their long axis at a uniform angle in the plane or along $x$
(`aligned`); they fill the area of the box, the seeds of each phase with
$p_i \propto q_i/E[A_i]$, $E[A_i] = \pi E[d_i^2]/4$. An ellipse is broken down as the
section through its axis of the prolate spheroid $(a, b, b)$: the circles centred on its
medial segment $|x| \le (a^2 - b^2)/a$, each the largest of the ellipse about its centre
(§115: the spheres of the spheroid cut by the plane), at the spacing $0.5\,b$. The
positions tried lie in the middle plane (the kernel draws $x$ and $y$), and the tolerance
is the fit of Hart and Rimoli (2020b) in the plane,

$$t(v) = \frac{0.362954\,v^2 - 0.419069\,v + 0.184959}{v^2 - 1.05989\,v + 0.365096},$$

0.507 for seeds of one size, $v$ the coefficient of variation of their areas. With all the
germs in one plane, the power distance of a point $(x, y, z)$ to a germ $(x_k, y_k, z_0)$ is
that of the plane plus $(z - z_0)^2$, the same for every germ: the Laguerre cells are the
prisms of the power diagram of the circles in the plane through the thickness — in a
periodic box too, the images of the germs in $z$ being no nearer — and the grains are
columnar, the same labels on every layer of voxels. A box that is not periodic is widened in
the plane only.

**Their verification.** The grains of the plane are measured by their sections: the area
$V/L_z$ of each, the diameter of the disc of that area and the ellipse of the same second
moments in the plane, the covariance of a solid ellipse being $\mathrm{diag}(a^2, b^2)/4$
(`grain_shapes`, two semi-axes); `seed_comparison` and `exact_grains` compare the diameters,
the ratios $a/b$ and the long axes. Seeds of lognormal diameters (coefficient of variation
0.2) and of $a/b$ uniform on $[1.5, 3]$ in a periodic square of edge 12 (184 grains): the
diameters within 6.7 % RMS ($R^2$ 0.925, Kolmogorov–Smirnov 0.083), the long axes 3.5°
from those of their seeds on average. The ratios of the grains exceed those of their seeds
(a bias of +0.42, Kolmogorov–Smirnov 0.26): a cell of a partition is no ellipse, and discs
give grains whose ellipses have the ratio 1.31 on average (1.15 for the grains of spheres in
space), seeds of the ratio 2 grains of 2.37. The template `seeded_plane` (the section of a
rolled sheet: grains of lognormal sizes and of $a/b$ uniform on $[2, 3.5]$ along $x$, among
the equiaxed grains of a second phase, 0.8 and 0.2 of the area) gives the fractions 0.814
and 0.186, the diameters within 7.0 %, the axes within 2.0°, the distances of
Kolmogorov–Smirnov 0.070 and 0.097 (138 grains, 6 s).

**The figures.** `seed_figure` draws for
each quantity the distribution functions of the grains of each phase (solid), of their seeds
(dotted) and the law of the seeds of the phase (black, `Distribution.cdf`), on the bulk of
the values (to 1.1 times the 98th percentile of the grains: a few slivers do not stretch the
axis); the histogram of the angles between the axes of the grains and of their seeds; the
fractions of the phases, asked and realized. The tool *Grains and their seeds* of the
interface (Statistics) gives the tables of the errors and of the fractions and this figure
for a realization of `seeded_laguerre` of the workspace (the trait `seeds` of its items).

Checked (`tests/test_seeded_phases.py`, `tests/test_gui_tools.py`): elliptical seeds in the
middle plane of a thin periodic box, the germs in that plane, the tolerance of the plane for
seeds of one size, the same labels on four layers, the areas of the grains summing to that
of the box, two semi-axes and no ratio b/c, the diameters within 8 % RMS and the axes within
8°, the columns of `exact_grains`, the number of grains within 15 % of the theory; in a box
that is not periodic, the seeds about it in the plane only and the grains cut by its sides,
not by its faces $z$; the parameters checked; the figure, five panels for two phases in
space and four in the plane; the tool, the trait of the items grown from seeds, its tables
and its figure, a polycrystal of germs refused.
