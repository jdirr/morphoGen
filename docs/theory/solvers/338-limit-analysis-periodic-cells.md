# 338. Limit analysis of periodic cells: the static and kinematic bounds of their domains of strength (`homogenization.limit_analysis`)

**The domain of strength of a cell.** The phases of a periodic cell $Y$ are rigid and
perfectly plastic, each with a convex domain of strength $G(y)$ that contains the zero
stress: von Mises's criterion, Drucker and Prager's, or nothing but zero in a pore. The
macroscopic domain of strength gathers the mean stresses of the periodic fields in
equilibrium that the phases can carry (Suquet 1983; de Buhan 1986; Suquet 1987):

$$G^{hom} = \{\langle\sigma\rangle : \operatorname{div}\sigma = 0 \text{ in } Y,\
\sigma n \text{ antiperiodic},\ \sigma(y) \in G(y)\},$$

and its support function, the macroscopic dissipation, is the least mean power that the
phases dissipate in a velocity $D y + v$ of mean strain rate $D$, $v$ periodic,

$$\pi^{hom}(D) = \inf_v \langle \pi(D + \nabla^s v)\rangle,\qquad
\pi(d) = \sup\{\sigma : d,\ \sigma \in G\}.$$

Along a direction $S$ of macroscopic stress (some components of which may be left free) the
limit factor $\lambda^* = \max\{\lambda : \lambda S \in G^{hom}\}$ is also
$\inf\{\pi^{hom}(D) : S \cdot D = 1,\ D = 0 \text{ on the free components}\}$, $S \cdot D$
the power of the stresses (strain rates in Voigt's notation, engineering shears). The
limit depends on the strengths alone. §133 approaches it by loading an elastic and
perfectly plastic cell until its load settles; here two convex programs bound it from
both sides on the same mesh of simplices, without a path.

**The static bound.** The stress is linear in each element and discontinuous between
elements: its values at the vertices are the unknowns. A linear field has a constant
divergence, which is set to zero in each element. Its tractions are linear on a face, so
that the tractions of the two sides are equal on the whole face when they are equal at
its vertices. The same holds across the faces of the cell that are periodic images of
each other, while the tractions vanish on the free faces: those of a pore, and the faces
of the cell normal to an axis that is not periodic. A convex criterion that holds at the
vertices holds in the whole element. The field is then admissible, its mean is in
$G^{hom}$, and the largest such $\lambda^- \le \lambda^*$ (Sloan 1988; Makrodimopoulos &
Martin 2006). Some rows of tractions depend on the others. At the centre of a pixel cut
into four triangles, the faces lie on two lines and the rows there are one too many. At
the corner of a free face of an element, the two faces' rows on the same symmetric stress
are also one too many. The rows at a vertex involve the stresses at that vertex alone, so
these dependencies are found vertex by vertex, by a QR factorization with pivoting of
their block. The equilibrium of one element of each connected part of the solid follows
from the others and the tractions, and its rows are dropped as well.

**The kinematic bound.** The fluctuation $v$ is periodic, continuous and quadratic in each
element (6-node triangles, 10-node tetrahedra), so that the strain rate is linear in each
element. The flow rule of the criterion (no change of volume for von Mises's, the
dilatancy of Drucker and Prager's) holds everywhere when it holds at the vertices. The
power dissipated in an element, the integral of a convex function of a linear field, is
at most $\frac{|e|}{d+1}\sum_{k} \pi(d_k)$ over its $d + 1$ vertices (Jensen's inequality
on the barycentric coordinates). The least such power is therefore an upper bound,
$\lambda^+ \ge \lambda^*$ (Makrodimopoulos & Martin 2007). It is computed again from the
strain rates of the velocity found, rather than read from the solver's objective. A
translation of each part of the solid connected through its nodes is fixed.

**The criteria as cones.** Von Mises's criterion is $|\operatorname{dev}\sigma| \le
\sqrt{2/3}\,\sigma_0$ in Mandel's components. In plane strain $\sigma_{33}$ is an unknown
of each vertex; plane stress has the ellipse $\sigma_{11}^2 - \sigma_{11}\sigma_{22} +
\sigma_{22}^2 + 3\sigma_{12}^2 \le \sigma_0^2$. Its dissipation is
$\sqrt{2/3}\,\sigma_0|d|$ under $\operatorname{tr} d = 0$, with $d_{33} = 0$ in plane strain;
in plane stress, where $d_{33} = -(d_{11} + d_{22})$, it is $\frac{2}{\sqrt3}\sigma_0
\sqrt{d_{11}^2 + d_{22}^2 + d_{11}d_{22} + d_{12}^2}$. Drucker and Prager's criterion is
$\sqrt{J_2} + \alpha\operatorname{tr}\sigma \le k$, with $J_2 = s : s / 2$; its dissipation
is $k\operatorname{tr} d/(3\alpha)$ on the cone $\operatorname{tr} d \ge 3\sqrt2\,\alpha
|\operatorname{dev} d|$ (Krabbenhøft, Lyamin & Sloan 2007), and $\alpha = 0$ is von
Mises's criterion of strength $\sqrt3 k$. Both programs are second-order cone programs,
solved by the interior point method of Clarabel (Goulart & Chen 2024; the optional
dependency `conic`) with the supernodal factorization of faer. A direction that the cell
carries without limit (a mean pressure on a dense cell of von Mises's phases) leaves the
static program unbounded and the kinematic one infeasible: both bounds are infinite. The
kinematic one alone may be infinite on a coarse mesh that has no flow along the direction.

**Units.** The tolerances of the solver are absolute for small numbers. The programs
therefore hold the stresses over the largest strength, the lengths over the longest side of
the cell and the direction over its largest component. The same program is then solved in any
units, and its results come back in those given. A limit far below the largest strength
(slender walls, a weak matrix) is a small number on these scales too. A value found below
$10^{-2}$ is found again with the macroscopic stress in a unit of its size.

**Fields that the solver leaves.** The solver returns fields that satisfy their equations to
its tolerance only, and it may stop short of the optimum. A bound needs an admissible field,
not the best one. The stresses found are replaced by the closest ones in equilibrium, over
how far these exceed the criteria, for the domains hold the stress zero. The velocity found is
replaced by the closest one of the direction that follows the flow rule, and its power is
computed again. The equations then hold to $10^{-9}$ of the smallest strength, or to the
round-off. The dual objective tells how far a bound is from the optimum of its program (`gap`,
in `info`). Beyond $10^{-2}$, the program is solved again with its rows scaled in another way,
for the scaling of the solver fails on some meshes of very different elements. A distance
still beyond it is told in a warning, unless the two bounds are that close. The solver may stall
on inclusions $10^5$ times stronger than their matrix and more. The distance told is then itself
too small at times: $4 \cdot 10^{-4}$ in place of $4 \cdot 10^{-2}$ on $6^2$ pixels sheared in
plane stress, at a contrast of $10^7$.

**The cells.** An image of phases is meshed by its pixels cut into four triangles by their
centres (or two by a diagonal), or by its voxels cut into the six tetrahedra of their Kuhn
triangulation. `refine` cuts each pixel or voxel further before, keeping the geometry
exact. A mesh of triangles or tetrahedra whose opposite faces have matching nodes is read
by its corners, its nodes on opposite faces in one class. A part of the solid joined to
its own images by no chain of faces whose periods add up to more than zero is an island,
held by nothing but pores. Its stresses, free of tractions all around, average to zero,
and its velocities are free, so it is left out with a warning.

**Checked** (`tests/test_limit_analysis.py`). Homogeneous cells, both bounds within
$10^{-7}$: in plane strain $2/\sqrt3$ in tension and $1/\sqrt3$ in shear and in pure shear;
in plane stress 1 in tension and in equibiaxial tension, $1/\sqrt3$ in shear; in space 1
and $1/\sqrt3$. With Drucker and Prager's criterion ($k = 1$, $\alpha = 0.2$): $k/3\alpha$
in isotropic tension, $k/(1/\sqrt3 \pm \alpha)$ in tension and in compression, $k$ in
shear. A mean pressure on dense cells gives both bounds infinite. A laminate of two
layers (fractions 0.75 and 0.25, strengths 1 and 3, interfaces on edges of the mesh) has
the exact limits within $10^{-6}$: $\frac{2}{\sqrt3}(c_1 s_1 + c_2 s_2)$ along the layers
and across them in plane strain (across them, the stresses along the layers balance),
$\min(s_1, s_2)/\sqrt3$ in shear, and $c_1 s_1 + c_2 s_2$ along them in plane stress. These
limits are the same in mm-N-MPa, in µm-µN-MPa and in m-N-Pa, for cells of a few micrometres
to a few kilometres and directions of any size.

A square pore half the period wide, in plane strain, was computed on nested meshes (the
crossed triangles of a coarse image are unions of those of the fine one). The static
bound rises and the kinematic one falls. In tension the static bound is the net section
of the ligaments, $\frac12\frac{2}{\sqrt3} = 0.57735$, and the kinematic one is 0.5944,
0.5830 and 0.5791 on 8, 16 and 32 pixels across. In shear the bracket is [0.2096, 0.2357],
[0.2153, 0.2279] and [0.2164, 0.2225]. A mesh of tetrahedra whose interior nodes are moved
at random keeps the criterion of a homogeneous cell. A solid island is left out, the
strength of the strip that holds the cell unchanged.

A cubic pore of an eighth of a cell of $6^3$ voxels gives [0.7697, 0.8232] in tension
(the other stresses zero) and [1.052, 1.326] under a mean stress. Along paths of the
elastic and perfectly plastic matrix, the FFT solver of voxels (§34; trilinear elements
with B-bar, another discretization) reaches 0.8179 and 1.257, both inside the brackets.
On $4^3$ voxels the same pore gives [0.763, 0.835] and [1.033, 1.452], and [0.774, 0.816]
and [1.066, 1.273] with each voxel cut in eight (`refine=2`).

**Against Gurson's criterion** (§49; `examples/limit_analysis_porous.py`). A spherical pore
of $8^3$ voxels (a porosity of 0.1094) was loaded along rays $(1, a, a)$ of axisymmetric
stress, from uniaxial tension to a mean stress. Gurson's criterion was evaluated at the
same porosity, with $q_1 = q_2 = 1$ (the hollow sphere) and with Tvergaard's $q_1 = 1.5$:

| ray $(1, a, a)$ | triaxiality | static | kinematic | Gurson | $q_1 = 1.5$ |
|---|---|---|---|---|---|
| $a = 0$ | 0.33 | 0.7877 | 0.8374 | 0.8785 | 0.8191 |
| $a = 0.25$ | 0.67 | 0.9805 | 1.0588 | 1.1241 | 1.0294 |
| $a = 0.5$ | 1.33 | 1.1424 | 1.3316 | 1.4452 | 1.2644 |
| $a = 0.75$ | 3.33 | 1.1482 | 1.4337 | 1.6240 | 1.3466 |
| $a = 0.9$ | 9.33 | 1.1482 | 1.4320 | 1.5628 | 1.2790 |
| $a = 1$ | ∞ | 1.1255 | 1.3884 | 1.4753 | 1.2050 |

Gurson's criterion lies above the kinematic bound of the cell on every ray, by 5 % in
tension and up to 13 %. The periodic cell is weaker than the hollow sphere, whose velocity
field Gurson's criterion takes. Tvergaard's $q_1 = 1.5$ falls inside every bracket. The
static bound is flat at 1.1482 at high triaxialities: on $8^3$ voxels the linear stresses
are too coarse there, and it rises with `refine`.

**Costs.** In plane strain a cell of $32 \times 32$ pixels (4096 triangles) takes about
1.5 s for the static bound and 3 s for the kinematic one on one thread. The cell of a plate
of $8 \times 8 \times 4$ voxels (1536 tetrahedra) takes 12 s and 7 s; the spherical pore of
$8^3$ voxels (3072 tetrahedra) one to two minutes per ray.
