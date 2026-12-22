# 115. Grains grown from seeds (`models.seeded`, `kernels.seeds`)

The cells of a Laguerre tessellation are convex polyhedra, and the tessellation of the germs
of a packing of spheres (§4) gives grains of the sizes of the spheres, not of chosen shapes.
Hart and Rimoli (2020a, 2020b) grow the grains from seeds of any shape
instead: each seed is broken down into spheres, the spheres of all the seeds are the germs
of one Laguerre tessellation, their weights the squares of their radii, and the grain of a
seed is the union of the cells of its spheres — not convex in general, its shape that of
its seed where the seeds fill the box. The model `seeded_laguerre` grows them from
ellipsoidal seeds.

**The seeds.** A seed has an equivalent diameter $d$ (that of the sphere of its volume) and
the ratios $a/b \ge 1$ and $b/c \ge 1$ of its semi-axes, each drawn from its law, so that
$c = \tfrac d2\,[(a/b)(b/c)^2]^{-1/3}$ and $abc = (d/2)^3$. The seeds are drawn until their
volumes $\pi d^3/6$ fill the box (a box that is not periodic dilated by the largest diameter,
so that its faces cut grains), their axes turned by uniform rotations or aligned with those
of the box, their phases drawn with the fractions of the phases.

**Breakdown.** The ellipsoid $x^2/a^2 + y^2/b^2 + z^2/c^2 \le 1$ ($a \ge b \ge c$) holds, about
each point of its medial surface — the ellipse of semi-axes $(a^2 - c^2)/a$ and
$(b^2 - c^2)/b$ in the plane $z = 0$, a segment for a prolate spheroid — a largest sphere,
which touches it at the nearest points of its surface: from $(x, y, 0)$ they are
$(a^2 x/(a^2 - c^2),\, b^2 y/(b^2 - c^2),\, \pm z)$, where the normal points back to the
centre, which gives its radius in closed form ($c$ at the centre, the radius of curvature
$c^2/a$ at the ends of the long axis). The spheres are centred on a triangular lattice of the
medial ellipse and on its rim, at the spacing `spacing` times $c$ (widened to keep at most
256 spheres per seed); their union fills the ellipsoid as follows (Monte Carlo):

| Semi-axes $a, b, c$ | Spacing 0.25 | 0.5 (default) | 1 |
|---|---|---|---|
| 2, 1, 1 | 13 spheres, 99.0 % | 7, 95.9 % | 4, 83.3 % |
| 4, 1, 1 | 31, 99.2 % | 16, 96.7 % | 9, 88.3 % |
| 2, 2, 1 | 161, 98.4 % | 52, 94.3 % | 17, 80.5 % |
| 3, 2, 1 | 284, 98.6 % | 88, 95.0 % | 27, 80.1 % |
| 6, 3, 1 | 1014, 98.7 % | 283, 94.8 % | 84, 79.7 % |

Each sphere is inscribed in the seed and touches it.

**Placement.** The seeds are placed the largest first, each at the first of uniform positions
where its spheres overlap those of the seeds already placed by at most a tolerance $t$: for
every sphere $k$ of the seed at $c$ (its centre $c + o_k$) and every sphere $q$ placed,
$|c + o_k - x_q| + t \min(r_k, r_q) \ge r_k + r_q$ — the depth of their overlap at most $t$
times the smaller radius (0: none; 1: the centre of the smaller on the surface of the
other), across the faces of a periodic box. The default tolerance is the rational fit of
Hart and Rimoli (2020b), in 3D, to the tolerances that they plot against the coefficient of
variation $v$ of the volumes of the seeds (2020a, Fig. 10),

$$t(v) = \frac{0.471115\,v^2 - 0.602324\,v + 0.297562}{v^2 - 1.08469\,v + 0.428216},$$

0.695 for seeds of one size, 0.86 at $v = 0.4$, 0.48 at $v = 1$ (the default of `overlap`).
The positions are drawn 32 per seed for 64 seeds at a time, and the rest of its attempts
(10 000 in all) for a seed that clears at none of them; the spheres placed
are kept in grids by levels of sizes (§116), so that a position is tested against the
spheres within reach, its test stopping as soon as its overlap exceeds the least found so
far for the seed.

**Crowded seeds.** The sequential addition of elongated seeds jams before they fill the box.
A seed that clears at none of its positions is placed at the position of its
least excess of overlap, $\max_{k,q} (r_k + r_q - |c + o_k - x_q|)/\min(r_k, r_q) - t$, by
default (`crowded: place`): every seed has its grain, of its volume on average;
`crowded: leave` leaves it out, its volume going to the grains of its neighbours, larger
than their seeds.

**The grains.** A point belongs to the sphere of least power distance $|x - x_k|^2 - r_k^2$
(the k-d tree of the tessellation, exact at any point) and to the grain of its seed
(`SeededTessellation`: the labels of the grains, `grain_of`, their exact volumes from the
cells, their phases and crystal orientations, the table of their seeds). The implicit
function of a phase takes the distance to the faces between the cells of different grains:
the distance to the boundary of the grain where the cell of the point holds its nearest
part, a lower bound otherwise, its sign exact. The conforming mesh of a polycrystal (§19)
merges the cells of each grain in the complex of the cells (`CellComplex.merged`): the facets
between them are no longer between cells, MMG meshes the grain as one subdomain, its
elements with the phase and the orientation of the grain. With the exact facets of whole
periodic cells (§24), MMG did not end with the merged grains (more than 300 s for 6 grains
of 42 spheres, which their cells cut by the box mesh in 3 s): those are meshed cell by cell,
then relabelled by grain (2 s), their volumes exact to $10^{-14}$. The surfaces of the cells are
drawn grain by grain, and the elements of the crack meshes of a polycrystal take the grains
of their centroids. The tessellations of Neper, of convex cells, do not describe them: its
export refuses them.

**Grains and seeds.** A periodic cube of edge 6, seeds of equivalent diameter 1 (413 of
them), the tolerance of the fit (0.695). Spheres: all placed, the grains of the volumes of
their seeds on average (0.999), the coefficient of variation of their volumes 0.147. Seeds
of aspect ratio 3 at random: `crowded: leave` keeps 276 of them (1.5 s), their grains 1.495
times the volume of their seeds on average, the coefficient of variation of their volumes
0.104; `crowded: place` places all of them (156 crowded) in 2.0 s, the grains of the
volumes of their seeds (0.999; 0.148). The shapes of the grains, from the second moments of
their labels (120³ voxels, the coordinates about their seeds), medians: seeds of aspect
ratio 3, the grains $a/b$ 3.08 and $b/c$ 1.16, their long axes along those of their seeds
($|\cos|$ 0.999) — 2.77 when the crowded seeds are left out, their grains swollen by the
volume of the others —; seeds of ratios $a/b = b/c = 2$, the grains 2.11 and 2.08 ($|\cos|$
0.998; 118 spheres a seed, 48 734 in all, 241 seeds crowded, placed in 69 s); spheres, 1.14
and 1.15 (the facets of the cells), their axes at random.

Checked (`tests/test_seeded_grains.py`): each sphere of the breakdown of five ellipsoids
touches it at the nearest points in closed form (on the surface within $10^{-12}$, at the
distance of its radius, the normal through its centre) and no point of a sampling of 180 000
points of the surface is nearer; their union at least 93 % of the ellipsoid at the spacing
0.5 and 97 % at 0.25; the fit of the tolerance at three variations; seeds of one sphere and
of two placed in a periodic box within the tolerance, those of a box too small left out or
placed crowded, the seeds that clear within the tolerance of each other; seeds of one size:
one grain per seed, the volumes of the grains summing to that of the box (to $10^{-9}$) and
their mean that of the seeds (2 %), in a box that is not periodic too; seeds of aspect ratio
2.5 at random give grains of ratio 2 to 3 along their seeds' axes ($|\cos|$ > 0.98), flat
seeds flat grains; elongated seeds placed crowded or left out; the parameters checked, the
labels those of the grains, the realization saved and read back, the table, the export to
Neper refused; the exact surfaces by grain, their regions the grains with their phases; the
elements of a mesh in the grains of their centroids; the mesh of the grains, their volumes
those of the grains within 2 %, their phases and orientations, and with the exact facets of
whole and cut cells to $10^{-9}$.
