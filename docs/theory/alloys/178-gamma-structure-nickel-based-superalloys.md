# 178. The γ/γ' structure of nickel-based superalloys (`models.superalloy`)

The strength of nickel-based superalloys at high temperature comes from the precipitates of
γ' (Ni₃Al, ordered L1₂) that fill 60 to 70 % of their volume, coherent with the γ matrix
(face-centred cubic) and cube on cube with it: cuboids aligned with the cube axes of the
crystal, arrayed along them and separated by thin channels of γ, through which the
dislocations must bow (Reed 2006; Pollock & Tin 2006). The model `superalloy` draws this
array.

**The cuboids.** Each γ' is a superellipsoid $|x/a|^p + |y/a|^p + |z/a|^p \le 1$ of an
`exponent` $p$ (§176: 8 for the rounded cubes of a single crystal after its heat treatment,
2 for spheres, $\infty$ for sharp cubes), of edge $e = 2a$ drawn from a law (`edge`), on
the sites of a simple cubic array of period $P = e + w$, $w$ the width of the channels.
The volume of the superellipsoid over that of its cube is

$$
V_p = \frac{\Gamma(1 + 1/p)^3}{\Gamma(1 + 3/p)} \qquad (1 \text{ for } p = \infty,\
\pi/6 \text{ for } p = 2),
$$

so that the perfect array of the mean edge has the fraction $f = (e/P)^3 V_p$: a
`volume_fraction` sets the channel width $w = e\,[(V_p/f)^{1/3} - 1]$ (below the fraction
$V_p$ of touching cuboids), a `channel_width` the fraction. Its specific surface is
$A_p(e)/P^3$, $A_p$ the area of the superellipsoid: by the midpoint rule over three patches
of each octant, where $|w|$, $|u|$ or $|v|$ is the largest coordinate of the unit surface
$|u|^p + |v|^p + |w|^p = 1$ (each a graph over the two others of slopes
$(u/w)^{p-1} \le 1$), mapped by the semi-axes (within 0.2 % of marching cubes; exact for
the sphere and the ellipsoids within $10^{-4}$); the mean free path in γ is
$4(1-f)/S_V$ (§177).

**Realizations.** In a periodic box the array has whole cells along each side, its period
adjusted to the box and its origin at a random place of it; the cuboids keep the
proportion $e/P$ of their cells (a fraction given: the fraction of the theory exactly) or
the channel width (a width given). In a box that is not periodic, the array runs along the
axes of the crystal (`crystal`, Bunge angles). Each cuboid is scaled by its edge over the
mean and displaced along each axis within half the `disorder` times the channel width; it is
kept within its cell less half `min_channel` on each side (its edge clipped if need be), so
that no two cuboids come closer than `min_channel`. Every label carries the orientation of
the crystal.

**Rafting.** Under a load at high temperature the cuboids coalesce into rafts: plates across
the load in alloys of negative misfit under tension (N-type), rods along it (P-type) (Reed
2006). The cells of the array are then `raft_length` periods long across the load axis, or
along it, the γ' of each filling it but for the channels: the fraction
$\prod_k (r_k P - w)\,V_p / (r_x r_y r_z P^3)$, $r_k$ the lengths of the cells in periods.

**Tertiary γ'.** Spheres of `tertiary_diameter` at `tertiary_fraction` of the box are placed
at random among themselves (§176), their trial centres drawn from points of the channels
whose clearance from the cuboids — the function of the cuboids, a lower bound of their
distance — is at least their radius plus `min_channel`; the realization refuses to begin
when the channels leave no room for a few times their volume. They are of the phase 2 by
default (1 merges them with the cuboids).

Validated in `tests/test_superalloy.py`: an array of rounded cubes at 65 % in a box of five
cells: the channel width of the closed form, every gap between neighbours equal to it
(GJK), the fraction of the realization that of the theory exactly and that of 200 000
random points within 0.005, the specific surface the areas of its 125 cuboids over the box,
the fraction and surface of sharp cubes; a turned crystal in a window, each cuboid and label
along it; N- and P-type rafts, the half sides of their cells less the channels, the fraction
of the theory; cuboids scattered in size and position, none two closer than the smallest
channel, each within the displacement of its site; tertiary spheres at 1 %, all at their
radius and the channel from the cuboids and apart, three phases in the image; the errors.
