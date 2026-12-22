# 158. Tissue grown in the pores of scaffolds (`tissue_growth`)

*The law.* Pre-osteoblasts (MC3T3-E1) cultured in the prismatic channels of hydroxyapatite
plates lay down bone-like tissue first in the concave corners of the pores, never on their
flat or convex parts, and the surface of the tissue rounds off as it grows (Rumpler et al.
2008; Bidan et al. 2013); on a convex surface only a monolayer of cells forms (Bidan et
al. 2012). The surface of the tissue, the boundary of the medium that still fills the pore,
moves into the medium at the normal speed (Rumpler et al. 2008; Bidan et al. 2013, Eq. 1)

$$v = \lambda\,\kappa^+, \qquad \kappa^+ = \max(\kappa, 0),$$

$\kappa$ the curvature of the boundary of the medium, positive where the pore is locally
convex. Cells that pull as tensile chords of length $l$ across a curved surface lay down
a layer $\delta = l^2\kappa/8$ (the chord model, Bidan et al. 2012, Eq. 3): $\alpha$ layers
a day give $\lambda = \alpha l^2/8$. In the plane, for pores that are channels, $\kappa$ is
the curvature of the section; in space, the sum $\kappa_1 + \kappa_2$ of the principal
curvatures, so that a channel grows as in the plane. A thermodynamically consistent
growth law of the tissue in a circular pore, with its stresses, is derived by Dunlop et
al. (2010); the model does not describe the stresses.

*Closed forms.* The area $A$ of the medium in a section changes at
$\dot A = -\oint v\,ds = -\lambda \oint \kappa^+ ds$. The tangent of a closed convex curve
turns once, $\oint \kappa\,ds = 2\pi$ (Fenchel 1929, as used by Bidan et al. 2013), so that
every convex pore loses area at $2\pi\lambda$, whatever its shape and size; a convex curve
moved at the speed $\lambda\kappa$ stays convex until it vanishes (Gage & Hamilton 1986),
so that the rate holds until closure, at $t = A_0/(2\pi\lambda)$, and the tissue of the pore
is $\min(A_0, 2\pi\lambda t)$. A pore that is not convex grows at $2\pi\lambda\kappa^{+*}$,
$\kappa^{+*} = \frac{1}{2\pi}\oint\kappa^+ ds$ (Bidan et al. 2013, Eq. 2): the eight convex
right angles of a cross give $\kappa^{+*} = 2$, its four concave ones do not grow, and the
rate falls to $2\pi\lambda$ once its surface has become convex. A circle keeps its shape,
$\dot R = -\lambda/R$: $R^2 = R_0^2 - 2\lambda t$, closed at $R_0^2/(2\lambda)$, which is
$4/(l^2\kappa_0^2\alpha)$ with the chord model (Bidan et al. 2012, Eq. 6 to 8); the surface
passes the radius $r$ at $(R_0^2 - r^2)/(2\lambda)$. A sphere, $\dot R = -2\lambda/R$:
$R^2 = R_0^2 - 4\lambda t$. Over an array of $n$ pores per unit area, the fraction of
tissue grows at first at $2\pi\lambda\kappa^{+*} n$, Eq. 8 of Bidan et al. (2013) written
with the circularity $C = 4\pi A/P^2$ of the pores. By comparison, a disc of radius $D$ in
the medium shrinks at the speed $\lambda/r$ and survives $D^2/(2\lambda)$ (a ball,
$D^2/(4\lambda)$): after the time $t$ the surface is at most $\sqrt{2(d - 1)\lambda t}$
from where it started ($d$: the dimension).

*Pores.* Built-in arrays of channels along `axis` (sections: circles of diameter `pore_size`,
squares and equilateral triangles of side `pore_size`, hexagons `pore_size` wide across
their flats, crosses `pore_size` wide from tip to tip with arms `arm_width` as wide, 1/3 by
default: five equal squares) on a square array of `spacing`, or spheres on a cubic array.
A periodic box holds whole periods (the spacing fitted to it, each period whole cells); a
window holds the array from its lower corner (the spacing rounded to whole cells). The
pore is centred in its period, shifted by $(\sqrt2 - 1)/2$ of a cell along each axis so
that its walls do not pass through the centres of the cells. Otherwise the pores are
those of the realization of another model (`scaffold`: its phase 1 is the scaffold, or
`pore_phase` the pore space): honeycombs, TPMS, lattices, the canals of osteons.

*Level sets.* The law is solved by a level-set method (Osher & Sethian 1988): $\varphi$,
the signed distance to the boundary of the medium (negative in it), evolves by
$\varphi_t = \lambda \min(\kappa^+, (d - 1)/h)\,|\nabla\varphi|$, $\kappa =
\nabla\cdot(\nabla\varphi/|\nabla\varphi|)$ by central differences on a lattice of cells
$h$ (the cap $(d - 1)/h$ is the largest curvature a lattice resolves), in explicit steps
$\Delta t \le h^2/(2d\lambda)$, below the parabolic limit of the curvature term. The speed
is never negative: the scaffold never moves, the tissue never recedes, and the time at
which $\varphi$ changes sign at a cell, interpolated in the step, is the arrival of the
surface there (the age of the tissue is the culture time minus it). $\varphi$ is not
reinitialized: it starts as a signed distance and its level sets move by their own
curvature, smooth near the surface. For the built-in pores the distance is exact
(analytic: the pore of a period and its neighbours); one period is computed and tiled over
the lattice of the domain. For a scaffold, the implicit function $f$ of the phase gives
it: $f/|\nabla f|$ at the cells beside the boundary, beyond the distance to the closest of
the segments (discs in space) half a cell wide tangent to the boundary at the feet of
those cells near the nearest one (Euclidean distance transform), exact to $\kappa h^2/8$,
within the reach of the growth above; a window of a scaffold is computed on the domain
enlarged by $2\sqrt{2\lambda t}$ (at most 32 cells), mirrored at its faces. The
realization (`TissueStructure`) keeps on the lattice of the domain the distances to the
scaffold and to the medium left at the end, and the arrival times: its phases are the
medium (0), the scaffold (1) and the tissue (2), with the implicit functions $\varphi_T$,
$-\varphi_0$ and $\max(-\varphi_T, \varphi_0)$ interpolated between the cells (smooth
interfaces at any resolution, conforming meshes); its age, interpolated between the cells
(the arrival times extended to the start of the growth in the scaffold and to the end in
the medium), grades the properties of the tissue, the youngest along the surface, where
its cells and fibres are aligned with it (Bidan et al. 2012; Kollmannsberger et al. 2018).

*Checks* (`tests/test_tissue_growth.py`, pores 40 cells across unless stated). Circles:
$R^2 = R_0^2 - 2\lambda t$ within $7\cdot10^{-4} R_0^2$ up to $0.95$ of the closure; the
arrival times at the cells (6 cells from the centre at least) within $4\cdot10^{-4}$ of the
closure time; every cell but the
last filled by $1.001$ of it, the last one late (its curvature capped): by 6.8, 2.4 and
1 % of the closure time with 24, 40 and 60 cells across. Convex pores: the area rate
$0.9994$, $1.0002$ and $0.9992$ times $2\pi\lambda$ for squares, triangles and hexagons
(fitted from 5 to 80 % of the closure), the same for pores 2.5 times smaller, the tissue
at 85 % within 0.25 % of $2\pi\lambda t$. Crosses: $1.988 \times 2\pi\lambda$ from 1 to 7 %
and $0.997 \times 2\pi\lambda$ from 48 to 66 % of the closure time of a convex pore of the
same area, filled at 76 % of it; the convex hull of the medium is 1.33 times its area at first, less
than its area once the rate has fallen to $2\pi\lambda$. Spheres (24 cells across):
$R^2 = R_0^2 - 4\lambda t$ within $4\cdot10^{-3} R_0^2$; a channel computed in space grows as
in the plane, cell for cell. Scaffolds: the square pores of a honeycomb gain
$2\pi\lambda t$ each within 0.2 %; spheres of a hard-core model taken as the pores (12
cells across) within 0.2 % of the law of spheres; the same spheres taken as the scaffold,
convex, four cells apart at least, grow no tissue. The distance computed from an
implicit function: within $3\cdot10^{-4}h$ beside the boundary, $7\cdot10^{-3}h$ over eight
cells, $0.1h$ beyond. The fraction of tissue along the culture never decreases, none
grows before the lag; the age is the oldest in the corners, about zero at the surface;
the configuration and the geometry make round trips through JSON, the same seed giving the
same realization.

*The experiments* (in millimetres and days). Between days 4 and 14, 0.020 mm²/day in
squares and 0.036 in crosses of perimeter 6.28 mm (about 0.020 and 0.026 in those of
4.71 mm), the crosses faster (Bidan et al. 2013, Fig. 4); 0.0284 mm²/day in circles of
1 mm between days 7 and 14 (Bidan et al. 2012). $\lambda = 0.020/(2\pi) = 3.2\cdot10^{-3}$
mm²/day fits the squares, and gives 0.040 mm²/day in the crosses (11 % above the
measure); $0.0284/(2\pi) = 4.5\cdot10^{-3}$ mm²/day the circles, after a lag of about 4 days
while the cells settle. With the chord model, $\alpha = 17.0$ layers a day of cells $l =
47$ µm long ($\lambda = 4.7\cdot10^{-3}$ mm²/day) close a circle of curvature 2.047 mm⁻¹ in
25.4 days (Bidan et al. 2012). These are an example (checked to 3 % for the squares and
the circles, 15 % for the crosses), not a validation: the growth slows down
after about 18 days in every pore, which the law does not describe (Bidan et al. 2012,
2013), and the surface of the tissue in a channel of finite depth bulges, its second
curvature slowing it down (Bidan et al. 2013, Eq. 3 and 4), which the channels of the
arrays, invariant along their axis, do not have.

*Limits.* A gap between two surfaces of the scaffold narrower than about two cells is
not resolved and fills: in a section through the spheres of a hard-core model (30 % of
the volume), 0.77, 0.055 and 0 % of tissue with 20, 40 and 80 cells across a diameter;
two surfaces in contact leave a crevice that fills at any resolution, as the law has it
(1.9 % of tissue in another realization, at the three resolutions). The fraction of
the cells in the tissue underestimates a layer thinner than half a cell along the walls:
by 9 % in square pores 14 % filled with 50 cells across, where the area from the level set
(the `pore_tissue` of the kinetics) is within 0.3 %.
