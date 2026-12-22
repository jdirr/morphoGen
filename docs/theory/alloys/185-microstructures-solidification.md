# 185. Microstructures of solidification: dendrites and cells (`models.dendrites`)

Metals solidify by dendrites whose arms grow along the ⟨100⟩ of their crystal (of cubic
metals): trunks or primary arms, secondary arms on their four sides at the secondary arm
spacing $\lambda_2$, tertiary arms on these at $\lambda_3$; columnar dendrites grow from the
walls of a mould along the thermal gradient at a primary spacing $\lambda_1$, equiaxed ones
from nuclei in the melt until they meet (Kurz & Fisher 1998; Dantzig & Rappaz 2016). The
spacings measure the cooling: $\lambda_2$ coarsens as the cube root of the local solidification
time, $\lambda_1$ falls with the gradient and the velocity of the front. The model `dendrites`
draws each dendrite as a clump of capsules (§176) and its interdendritic space, where the
last liquid becomes eutectic or shrinkage pores, as the phase 0.

**Columnar dendrites.** Their trunks cross the box along the axis of growth, their centres in
the section a random sequential addition of discs none closer than $0.75\lambda_1$, as many as a
hexagonal array of spacing $\lambda_1$ holds ($2/\sqrt3\lambda_1^2$ per unit area); the trunks of
a columnar grain (the Voronoi cells of germs of the grain size in the section) share its
crystal, its ⟨001⟩ along the axis, turned about it at random (scattered by a misalignment in a
box that is not periodic). Every $\lambda_2$ along a trunk (from a random phase), four
secondary arms along $\pm[100]$ and $\pm[010]$ of the crystal reach a part of half the primary
spacing towards the neighbouring dendrites; every $\lambda_3$ along them, tertiary arms reach
a part of half the secondary spacing. The trunks are cut in pieces of $\lambda_2$ (short
primitives, quick queries).

**Equiaxed dendrites.** Their nuclei are a random sequential addition of spheres of 0.3 times
the grain size (as many as the box holds grains of that size), each with a random crystal and
six primary arms along $\pm\langle100\rangle$; each arm, secondary and tertiary arm ends short
of the boundary of the grain of its nucleus (its Voronoi cell) by a gap along its direction:
the distance $t$ from a point $o$ of the cell along a unit $u$ to the cell's boundary is the
smallest positive $(|a|^2 - 2a\cdot o)/(2a\cdot u)$ over the germs $a$ of the other cells seen
from its own ($a\cdot u > 0$; in a periodic box, every image of every germ about the cell), so
that the dendrites of neighbouring grains impinge on their boundaries.

**Solid fraction.** A target fraction of solid scales the radii of all the capsules by a
common factor, found by bisection on the fraction of the voxels of a grid of 64 along the
box (12 halvings of the logarithm of the factor between 0.05 and 5); the summary gives the
fraction at 50 000 random points.

**Cells.** Rapid solidification (welding, additive manufacturing) grows cells rather than
dendrites: columnar prisms at a spacing $\lambda_1$, the Voronoi cells of the discs of the
columnar trunks in the section (coplanar germs of a tessellation: prisms along the axis),
separated by walls of segregated phase 0 (§22: the points within half their thickness of a
face between two cells), the cells of a columnar grain sharing its crystal. To first order in
the thickness $t$ of the walls, their fraction is half the perimeter of a cell times $t$ over
its area; for the hexagonal cells of spacing $\lambda_1$ (perimeter $2\sqrt3\lambda_1$, area
$\sqrt3\lambda_1^2/2$) $2t/\lambda_1$ (the cells of random discs a little longer in perimeter).

Validated in `tests/test_dendrites.py`: columnar trunks along z as many as the hexagonal
density gives, none closer than $0.75\lambda_1$, their secondary arms along the [100] and
[010] of their crystal at levels exactly $\lambda_2$ apart, their pieces summing to the length
of the box, the dendrites of a grain sharing its crystal, the solid fraction of the summary
that of the voxels; equiaxed dendrites whose arms lie in the grains of their nuclei short of
their boundaries by the gap along them, along the ⟨100⟩ of their crystals; a solid fraction of
0.5 within 0.02; cells as prisms along z, their walls at $2t/\lambda_1$ within 15 %, the
geometry back from its dictionary.
