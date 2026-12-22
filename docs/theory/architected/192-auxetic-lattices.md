# 192. Auxetic lattices: mechanisms, kinematic Poisson's ratios and closed forms (`models.auxetics`, `models.shapes`)

An auxetic lattice widens when stretched because a mechanism of its cell, a motion of rigid
ribs on hinges, moves the cell in every direction at once. The parameter of the mechanism (an
angle of the ribs, the turn of the nodes) sets the cell at fixed rib lengths; along it, the
periods $L_i$ of the rectangular cell give the kinematic Poisson's ratios
$\nu_{ij} = -\,\mathrm{d}\ln L_j/\mathrm{d}\ln L_i$ (central differences in the code, one-sided at the
ends of the range). For thin ribs bending on a single mechanism, the compliance of the
lattice is $S = m\,m^\mathsf{T}/K$, $m$ the rates of the strains along the mechanism and $K$ its
bending stiffness, so that the small-strain ratios are the kinematic ones; when the ribs
admit several soft strains, the bending energies choose among them.

**Structures and frames.** The ribs of the plane are capsules of the thickness $t$ about their
mid-lines, prisms along an axis; the struts of space, capsules of diameter $t$; the rings of
chiral nodes, annuli; the units of rotating structures, convex polygons joined by discs at
their hinges; the holes of perforated sheets, ellipses, polar curves and capsules
subtracted from the solid. The implicit function of the solid is $\max(d_s, -d_h)$, the
smallest signed distances to the solids and the holes (exact for capsules, annuli, polygons,
boxes and cylinders; the first-order distance $(\rho - r)/\sqrt{1 + (r'/\rho)^2}$ to a polar
curve $r(\varphi)$), evaluated in the periodic cell from the images of the shapes registered
in bins. The frame of a cell is the periodic frame of Euler-Bernoulli beams along its ribs
(§23): rectangular sections $t \times 1$ in the plane, $EA = Et$ and $EI = Et^3/12$ per unit
depth, circular sections in space; rigid nodes and units are arms as thick as they are long
and $10^4$ times stiffer.

**Re-entrant honeycomb.** Inclined ribs $l$ at the angle $\theta$ from axis 1 (negative:
re-entrant cells), ribs $h = rl$ along axis 2, all $t$ thick (Gibson & Ashby 1997); the cell
is $2l\cos\theta$ by $2(h + l\sin\theta)$. Masters & Evans (1996) let the inclined ribs bend
(force constant $K_f = E(t/l)^3$), turn on hinges ($K_h$) and stretch ($K_s = Et/l$), the ribs
$h$ stretch under a load along 2. With the normal and axial compliances $c_n = 1/K_f + 1/K_h$
and $c_a = 1/K_s$ (per unit depth), $s = \sin\theta$, $c = \cos\theta$:

$$E_1 = \frac{c}{(r + s)(c_n s^2 + c_a c^2)},\quad
E_2 = \frac{r + s}{c\,(c_n c^2 + c_a s^2 + 2 r c_a)},$$
$$\nu_{12} = \frac{s c^2 (c_n - c_a)}{(r + s)(c_n s^2 + c_a c^2)},\quad
\nu_{21} = \frac{s (r + s)(c_n - c_a)}{c_n c^2 + c_a s^2 + 2 r c_a},$$

with $\nu_{12}/E_1 = \nu_{21}/E_2$. Flexure alone (or hinging alone) gives the ratios of the
hinged ribs, $\nu_{12} = c^2/((r + s)s)$ and $\nu_{21} = (r + s)s/c^2$: at $\theta = -30°$ and
$r = 2$ both are $-1$. The frame of beams through the nodes is this model of flexure and
stretching, exactly: its moduli and ratios agree to $10^{-5}$ at every angle.

**Double arrowhead.** Two chevrons of half span $a$ share their tips (Larsen et al. 1997): outer
ribs $l_1$ at $\theta_1$, inner ribs $l_2$ at $\theta_2$, $l_1\cos\theta_1 = l_2\cos\theta_2 = a$;
the cell is $2a$ by $p = l_1\sin\theta_1 - l_2\sin\theta_2$. Opening the span at fixed ribs,
$\mathrm{d}(l\sin\theta)/\mathrm{d}a = -\cot\theta$, so that $\mathrm{d}p/\mathrm{d}a =
\cot\theta_2 - \cot\theta_1 > 0$ and

$$\nu_{12} = -\frac{a}{p}(\cot\theta_2 - \cot\theta_1) = -\cot\theta_1\cot\theta_2,
\qquad \nu_{21} = -\tan\theta_1\tan\theta_2,$$

negative at every angle. The frame of ribs $0.004\,l_1$ thick reproduces $\nu_{12}$ within
0.2 % at 45 and 70 degrees.

**Stars and missing ribs.** Stars of $n$ points (3, 4, 6), edges $e$ making the angle $\alpha$
with the radius at each point: re-entrant vertices at $\rho = e\sin\alpha/\sin(\pi/n)$, points at
$R = e(\cos\alpha + \sin\alpha\cot(\pi/n))$; their re-entrant vertices are joined to those of
their neighbours by links of length $c$ (square, triangular and honeycomb lattices of
spacing $2\rho + c$), the points of neighbouring stars apart when $c \ge 2e\cos(\alpha +
\pi/n)$. Opening the stars at fixed edges moves every period alike: $\nu = -1$ along this
breathing. Their edges admit other soft modes: the frames of thin ribs give, for four
points, $-0.98$ at $\alpha = 3°$, 0 near $26.5°$ and $+0.58$ at $44°$; for six points $-0.31$ at
$3°$ and positive beyond $11°$; three-pointed stars are not auxetic ($+0.64$ to $+0.71$). The
missing rib lattice (Smith, Grima & Evans 2000) is a square grid of crosses of four ribs
turned alternately by $\pm\theta$, the arms of neighbouring crosses meeting at their ends
(spacing $2c\cos\theta$): rigid crosses on hinges are the rotating squares, $\nu = -1$; thin
ribs bending at the rigid joints give $\nu = -0.600$ at every turn from 2 to 44 degrees, and
the straight grid ($\theta = 0$) is stretched, $\nu = 0$.

**Chiral lattices.** Rigid nodes of radius $r$ (the mid-line of their rings) are joined by
ligaments of free length $L$ tangent to them, on opposite sides (chiral: the nodes $D =
\sqrt{L^2 + 4r^2}$ apart, the ligaments at $\beta = \gamma - \arctan(2r/L)$ from the line of the
nodes $\gamma$) or on the same side (anti-chiral: $D = L$, neighbours of opposite handedness,
on bipartite lattices). Under a strain $\varepsilon$ and a turn $\varphi$ of the nodes (Prall &
Lakes 1997), a ligament of direction $e$ between nodes $d$ apart stretches by $e\cdot\varepsilon
d + 2r\varphi$, slides across by $\delta = n\cdot\varepsilon d$ and is clamped in nodes turned by
$\varphi$, both alike (chiral: energy $6EI(L\varphi - \delta)^2/L^3$) or in turn (anti-chiral:
$EI(2L^2\varphi^2 + 6\delta^2)/L^3$). Thin ligaments do not stretch: the strains that satisfy the
constraints for some $\varphi$ bend them, the others stretch them.

* Hexachiral (three families of ligaments): one soft strain, the dilatation, $\varphi =
  -\varepsilon L/2r$; the bulk modulus $K = (\sqrt3/8)\,E(t/L)^3(D/r)^2$ against a shear
  modulus of stretching, so that $\nu \to -1$ and $E \to 4K = (\sqrt3/2)\,E(t/L)^3(D/r)^2$.
* Tetrachiral (two families): two soft strains, $\cos\beta(\varepsilon_{11} -
  \varepsilon_{22}) + 2\sin\beta\,\varepsilon_{12} = 0$; on them $L\varphi - \delta =
  -\varepsilon_{11}D^2/2r$ for the ligaments along 1 and $-\varepsilon_{22}D^2/2r$ for those
  along 2, an energy without cross term: a free stress along 1 shears the lattice
  ($\varepsilon_{12} = -(\cos\beta/2\sin\beta)(\varepsilon_{11} - \varepsilon_{22})$) and
  $\nu_{12} = 0$, $E_1 = (1/4)E(t/L)^3(D/r)^2$; with the shear prevented, $\nu_{12} = -1$.
* Anti-tetrachiral (two families along the axes): the dilatation and the shear are soft, the
  normal strains tied ($\varepsilon_{11} = \varepsilon_{22}$): $\nu_{12} = -1$ and $E_1 =
  (1/6)E(t/L)^3(L/r)^2$.
* Trichiral and anti-trichiral: two nodes per cell that move apart; their frames give $\nu$
  from $+0.86$ to $+0.21$ (trichiral) and from $+0.61$ to $-0.49$ (anti-trichiral) as $r/L$
  goes from 0.1 to 0.35 at $t/L = 0.02$, as measured on rapid-prototyped honeycombs (Alderson
  et al. 2010): the trichiral lattice is not auxetic, the anti-trichiral one for short
  ligaments only.

Winding the ligaments on the nodes by the turn $\varphi$ (the parameter `wrap`) shortens their
free length to $L - 2r\varphi$ and contracts the lattice isotropically: $\nu = -1$ along this
path, for the five lattices. The frames of rigid nodes give $-0.995$ (hexachiral) and $-0.999$
(anti-tetrachiral) at $t/L = 0.01$, their moduli within 0.4 % and 0.1 % of the closed forms,
and the tetrachiral modulus within 0.1 % with $\nu_{12} = 0$.

**Lattices of space.** The re-entrant lattice of bow-ties in the planes xz and yz (after Yang et
al. 2015): columns of struts $h$ along z on a square grid of spacing $l\cos\theta$, the top of
each joined to the bottoms of its four neighbours by struts $l$ at $\theta$, the neighbouring
columns shifted by $h + l\sin\theta$. Both families of inclined struts share the period along
z, so that one angle moves the cell: $\nu_{12} = -1$, $\nu_{13} = c^2/((r + s)s)$ and $\nu_{31}
= (r + s)s/c^2$. Struts of radius $\rho$ clamped in nodes that do not turn (by the symmetry of
the mode) store $6EI\,\mathrm{d}\theta^2/l$ each, which gives $E_1 = E_2 = 6\pi(\rho/l)^4
E/((r + s)s^2)$ and $E_3 = 6\pi(\rho/l)^4E\,(r + s)/c^4$; the frame of struts $0.02\,l$ thick
agrees within 1 %. The double arrowhead of space puts the chevrons in the planes xz and yz,
sharing their tips and the period along z: $\nu_{12} = -1$, $\nu_{13} = -\cot\theta_1\cot\theta_2$
and $\nu_{31} = -\tan\theta_1\tan\theta_2$, to which its frames tend as the struts thin. The
chiral cubic lattice (spherical nodes, the ligaments along x offset along y, along y offset
along z, along z offset along x, after Ha, Plesha & Lakes 2016) has, like the tetrachiral
lattice, a soft strain per family: a free uniaxial stress twists it and its frame gives no
lateral strain.

Validated in `tests/test_auxetics.py`: the closed forms of the honeycomb reciprocal, their
flexure that of the swelling honeycomb (the forms of Gibson and Ashby of §169), the kinematic ratios
of the honeycomb, the arrowhead and the rotating rectangles those of the periods of their
cells, the chiral lattices contracting as their ligaments wind; the frames against the forms
of Masters and Evans ($10^{-5}$), the arrowheads (0.2 %), the chiral lattices (0.5 %), the
re-entrant lattice of space (1 %), the stars, the missing rib, the trichiral and anti-trichiral
signs; the fractions of thin ribs against their first order, the finite elements of the plane
of the honeycomb at $t/l = 0.1$ against its frame (within 0.05 of the ratio).
