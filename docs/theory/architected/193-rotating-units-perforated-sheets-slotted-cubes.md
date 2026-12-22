# 193. Rotating units, perforated sheets and slotted cubes (`models.auxetics`)

**Rotating units.** Rigid units tile the plane in their closed position; neighbouring units
share one vertex, where a hinge joins them, and turn in turn by $\pm\psi$, $\psi = \theta/2$, the
opening $\theta$ being the angle between their facing edges at the hinge (Grima & Evans 2000).
For a unit of vertices $v_k$ (counterclockwise, about its centre), the neighbour across the edge
$k$, joined at $v_k$, lies at

$$T_k(\psi) = R(\psi)\,v_k + R(-\psi)\,v_{k+1},$$

the same vector from either kind of unit, so that the centres form the lattice of the $T_k$
with the units of one kind on a sublattice. Squares and rectangles $a \times b$ (half sides
$p$, $q$) give the rectangular cell $2(p\cos\psi + q\sin\psi)$ by $2(p\sin\psi + q\cos\psi)$
(per unit of $2p$, $2q$), as do rhombi of half diagonals $p = a\cos(\phi/2)$, $q = a\sin(\phi/2)$
on their axes (Attard & Grima 2008), whence

$$\nu_{12} = -\frac{p^2\cos^2\psi - q^2\sin^2\psi}{q^2\cos^2\psi - p^2\sin^2\psi},$$

$-1$ for squares at every opening, a pole where the cell stops widening, positive beyond.
Equilateral triangles give the twisted kagome lattice, its constant $2a\cos(60° - \psi)$ from
the closed triangular tiling to the open kagome lattice at $\theta = 120°$: $\nu = -1$ (Grima &
Evans 2006). Hinges of rotational stiffness $k_h$ each turned by $2\psi$ store $2k_h\,
\mathrm{d}\psi^2$: with $n_h$ hinges in a cell of area $A$ and the rates $m_i = \mathrm{d}\ln
L_i/\mathrm{d}\psi$, the single mechanism has $K = 4k_hn_h/A$ and $E_i = K/m_i^2$; for squares,
$E = 8k_h/(a^2(1 - \sin\theta))$ (Grima, Alderson & Evans 2005). A neck of width $w$ as long as
wide bends with $k_h = Ew^2/12$ per unit depth, the hinge of the frame (rigid arms from the
centres to the necks). The solid is the units and the parts of the discs of the hinges outside
them, $\pi w^2/8$ for quadrilaterals (the angles of their vertices at a hinge sum to $180°$)
and $\pi w^2/6$ for triangles, exactly while the discs touch no third unit (checked: the
`hinge_width` must stay below the clearance).

**Perforated sheets.** A square array of holes of spacing $a$, oriented in turn along the two
axes, leaves between them squares that turn on the ligaments (Grima & Gatt 2010). Orthogonal
`slits` (Grima et al. 2016; Shan et al. 2015) are capsules of width $s$ centred on the array,
their ends $w$ short of the side of their neighbours: half length $a - s - w$ between the
centres of their caps, porosity $(\pi s^2/4 + 2(a - s - w)s)/a^2$; as $w \to 0$ the sheet is the
rotating squares in their closed position, $\nu \to -1$. `ellipses` of aspect $a_e/b_e$ take the
porosity $\phi = \pi a_eb_e/a^2$; `peanuts` are the polar curves $r = r_0(1 + c\cos 2\varphi)$ of
area $\pi r_0^2(1 + c^2/2)$, their curvature changing sign at $\varphi = 90°$ when $r^2 + 2r'^2 -
rr'' < 0$, that is for $c > 1/5$ (pinched). Circular holes ($c = 0$) buckle under compression
into the alternating elongated pattern (Bertoldi et al. 2010); elongated holes give it at
small strain (Taylor et al. 2014). The finite elements of the plane (six-node triangles,
plane strain, a solid of Poisson's ratio 0) give, at a porosity of 0.15, $\nu_{12} = 0.075$,
$0.031$, $-0.057$, $-0.168$ and $-0.406$ for aspects 1, 2, 3, 4 and 6, and for slits 0.02 wide
$-0.914$, $-0.974$ and $-0.992$ as the ligament thins from 0.16 to 0.04 of the spacing.

**Slotted cubes.** Cubes of side $a$ on a cubic grid are cut along their faces by three
families of slots through the cell, along x, y and z, whose sections are the slits of the
planes across them (after Shen et al. 2014). A face normal to x is cut by the slots along z
that cross it as strips along z and by those along y as strips along y, each of a share
$f = (2(a - s - w) + s)/2a$ of the face: all but $(1 - f)^2$ of it, the ligaments near its
corners on which the cubes turn. To first order in $s$ the porosity is $3(s/a)(1 - (1 -
f)^2)$: 0.177 for $w = 0.1a$ and $s = 0.06a$, against 0.174 on voxels. The FFT of $64^3$ voxels
(a solid of Poisson's ratio 0.3) gives $\nu = -0.501$ in every direction of the cubic cell
for these slots, $-0.505$ for ligaments of $0.05a$.

Validated in `tests/test_auxetics.py`: the kinematic ratios of squares and triangles $-1$; the
frames of rigid units and necks of $0.01a$ against the kinematic ratios and the moduli of
hinges of stiffness $Ew^2/12$ within 2 % for the four units at 35 degrees; the solid fraction
of the triangles exact at random points (0.5 %), the porosities of slits, ellipses and peanuts
within 1 %, of the slots within 5 % of their first order.
