# 340. Frames of struts: their limit analysis (`homogenization.limit_analysis`)

**Statics of a strut.** Without loads along it, a strut of a frame carries a constant
axial force $N$, a constant torque $T$ in space and a shear force, so that its moment is
linear along it. The forces that its two nodes apply at its ends balance, $F_a = -F_b$
and $C_a + C_b + l \times F_b = 0$, $l$ the vector of the strut. In the plane, with the
end moments $M_a$ and $M_b$, the shear force is $V = -(M_a + M_b)/L$. The node forces of
the struts are in equilibrium at every node, periodic through the shifts of the struts
across the cell (:class:`~morphogen.homogenization.frames.Frame`,
:class:`~morphogen.homogenization.frames.SpaceFrame`). The macroscopic stress is the
virial $\Sigma = \frac{1}{|Y|}\sum \operatorname{sym}(F_b \otimes l)$ of the forces
transmitted along the struts, symmetric when the nodes are in equilibrium of moments. A
convex domain of the section that holds at both ends holds along the whole strut: the
static program over the forces of the struts is exact for the frame, and its bounds come
from the domain of the section alone. The forces of one node of each connected part of
the frame follow from the others and are dropped.

**The domains of the sections.** A wall of rectangular section, thickness $t$ (from its
$EI$ and $EA$) and area $A$ (`Frame.lattice_of`), has the exact domain
$(N/N_p)^2 + |M|/M_p \le 1$, with $N_p = \sigma_0 A$ and $M_p = \sigma_0 A t/4$. That domain
is two second-order cones, so the bound is exact, `lower = upper`. A solid circular
section of radius $r$ (rods, space frames) carries $N$ and $|M|$ together within the
domain bounded, for the plastic neutral axis at $c r$ from the centre ($c \in [-1, 1]$),
by $n = (2(\arccos c - c\sqrt{1 - c^2}) - \pi)/\pi$ and $m = (1 - c^2)^{3/2}$, with
$N_p = \sigma_0\pi r^2$ and $M_p = 4\sigma_0 r^3/3$; its outward normal there is
$(-\pi c, 4/3)$ (`disk_interaction`). The polygon through 25 points of the boundary lies
inside the domain, which is convex, and the tangents at the same points lie outside it.
The torque, of plastic value $T_p = 2\pi r^3\sigma_0/(3\sqrt3)$, joins them inside by the
convex hull $(n, |m|) \in (1 - |t|)\,G^-$ and outside by $|t| \le 1$. The static program
over the inner domain is a lower bound, and over the outer domain, which contains the
exact one, an upper bound. Shear forces do not enter the domain (slender struts). The
programs hold the lengths over the size $\ell = |Y|^{1/d}$ of the cell, the moments over the
largest $M_p$ and the forces over $M_p/\ell$, and a small limit is found again in a unit of its
size (§338). A static program bounds the limit from above by its optimum alone, not by the
field found: `upper` is the optimum that the dual objective tells, and `nan`, with a warning,
when the solver stops more than 1 % short of it.

**Checked** (`tests/test_limit_analysis.py`). The regular honeycomb of walls $t/l = 0.01$
carries $0.999925$ and $0.999992$ times Gibson and Ashby's $\frac23 (t/l)^2\sigma_0$ along
$x$ and along $y$ (Gibson & Ashby 1997). The value is just below theirs because its
inclined walls also stretch, and at $t/l = 0.05$ it is 0.19 % below. In isotropic tension
the honeycomb carries half its relative density, as does the square lattice along its
walls. The triangular and Kagome lattices carry a third of their relative density
pin-jointed, and 0.58 % and 0.29 % more with their rigid joints: their affine stretching
turns the chords of the struts against their nodes. In space ($r = 0.02$, cells of
edge 1) the cubic lattice carries a third of its relative density along its struts and
$2M_p/l^3$ in shear (its struts bent between hinges at their ends). The octet truss
carries a third of its relative density along a cube axis (Deshpande, Fleck & Ashby
2001), both bounds within $10^{-6}$. The Kelvin cell in tension bends and twists its
struts, and its bracket is 0.73 % wide ([3.388, 3.413]·10⁻⁴); the bcc lattice's is
0.21 % wide. In isotropic tension every one of them carries a third of its relative
density, its struts all fully stretched. Every point of the boundary of the disk's domain
lies inside the outer polygon.
