# 79. Isogeometric shape optimization (`iga.optimization`)

**The design.** The control points of a NURBS geometry are the natural variables of a
shape optimization (Wall, Frenzel & Cyron 2008; Qian 2010): moving them moves the
boundary exactly and smoothly, without remeshing. Three levels: the variables $x$, each
of which moves some control points of the design along given directions, $P(x) = P_0 +
M x$ (`ShapeDesign.variable`; `radial` scales the control points of a hole about its
centre, one variable per control point or per orbit of the symmetries of the cell); the
design, a coarse assembly; the analysis, its refinement, whose control points are $Q = T
P$ (§78). Few variables, an accurate analysis, one geometry. Control points that could
slide along the boundary are left out of the variables: tangential moves change the
shape at the second order only, and make the problem ill-conditioned (with two
variables per control point the hole of the plate below reaches the same compliance to
six digits with control polygons 0.3 apart).

**Symmetries.** A pattern is designed with its symmetries: a variable given with the
operations that map the design onto itself, $x \mapsto R x + t$ (`mirror`, `rotation`),
moves the images of its control points as well. The operations generate a group $G$,
finite up to the periods of the lattice of the design; a control point $P$ with the
direction $v$ gives to each of its images $gP$ the direction

$$\frac{1}{|G_P|}\sum_{g\,:\, gP = P'} R_g\, v,$$

$G_P$ the operations that leave $P$ in place: the move is the symmetric part of the one
asked for (a control point on a mirror keeps the part of its direction along the
mirror), and the control points of the boundary of a cell that are a period apart move
together. The eight operations of the sheet with alternating holes — its mirrors through
a hole, the quarter-turn about the centre of a grain — thus tie the half-axes of all its
holes to two variables, each of 53 control points. The control points inside the
assembly that stand between two moving boundaries follow them (the middle of a ligament
moves by half the move of the tip that faces it), so that the patches keep their shape.

**Sizes.** The control points being linear in the variables, so are the sizes of the
geometry measured between them: the width of a ligament or of a slit, the thickness of
a member. They are kept by bounds on the variables and by linear constraints $A x \le
b$ (`linear`), which the optimizers treat exactly.

**Sensitivities.** Let $A(u, v) = \int (E_u + \varepsilon(u)) : D : (E_v +
\varepsilon(v))\, d\Omega$ for two fields of given unknowns and uniform strains. Moving
the control point $a$ by $\delta Q$ moves the points by $V = R_a\,\delta Q$, and at given
unknowns $\delta(d\Omega) = \mathrm{div}\,V\, d\Omega$, $\delta(\nabla u) = -\nabla u\,
\nabla V$, so that

$$\frac{\partial A}{\partial Q_a} = \int \Sigma\,\nabla R_a\, d\Omega,\qquad \Sigma =
(\varepsilon_u : D : \varepsilon_v)\,1 - \nabla u^T\sigma_v - \nabla v^T\sigma_u,$$

the energy-momentum tensor of Eshelby (1975) for the pair: one integral, no further
solution. For a structure under given loads ($K u = f$), the compliance $c = f\cdot u$
has $\partial c/\partial Q = -\partial A(u, u)/\partial Q$; for a periodic cell, $C_{IJ} =
A(\chi_I, \chi_J)/|Y|$ and $\partial C_{IJ}/\partial Q = (\partial A/\partial Q)/|Y|$,
each fluctuation making its energy stationary; the area of the material has $\partial
|\Omega|/\partial Q_a = \int\nabla R_a\, d\Omega$. The chain $\partial/\partial x = M^T
T^T \partial/\partial Q$ brings them to the variables. The objectives and constraints of
a cell are functions of its tensor and of its fraction of material (a modulus, Poisson's
ratio, the distance to a target), differentiated numerically with respect to these few
numbers.

**Optimization.** Sequential quadratic programming (SLSQP) or the moving asymptotes of
§18 (`method="mma"`), with bounds on the variables. SLSQP starts from the steepest
descent with a unit Hessian: its objective is scaled so that this first step is a given
share of the bounds (`move`, 0.2), the later ones following its estimate of the
curvature. A design *folds* where the Jacobian of a patch is negative — at the boundary
of the patch first, where the points of integration do not look: it is checked on grids
of parameters that hold the ends of the elements (`Multipatch.jacobians`). A trial step
that folds counts as a large value, which the line search of SLSQP turns down, and the
step of MMA is halved; the history holds the points that the iterations kept.

**Validation** (`tests/test_iga_optimization.py`). The derivatives of the tensor and of
the fraction of a cell with respect to 24 free variables, of the compliance and of the
area of a plate: equal to central differences to $10^{-6}$ (their agreement is
$4\cdot10^{-10}$), in elasticity and conduction. *The hole of largest bulk modulus.* A
square cell with a hole of 40 % of its area: Vigdergauz (1994) showed that one hole
shape attains the upper bound of Hashin and Shtrikman, $K^* = K G (1 - f)/(G + f K)$ in
the plane ($K$, $G$ the plane bulk and shear moduli of the solid, $f$ the porosity). From
a circle, 1.39 % below the bound, three radial variables with the symmetries of the
square reach it within 0.05 % in 6 iterations of SLSQP (0.5 s), the porosity kept — a
rounded square, flatter than the circle along the axes. *The hole of a plate under
biaxial tension.* For a hole of given area in an infinite plate pulled by $\sigma_1$ and
$\sigma_2$, the compliance is smallest for the ellipse whose half-axes are in the ratio
of the tensions (Cherepanov 1974; Banichuk 1983). A quarter plate twelve radii wide, $\sigma_1
= 2\sigma_2$, seven radial variables: half-axes 1.4217 and 0.7080 for $\sqrt2$ and
$1/\sqrt2$, a ratio of 2.008, the hole within 0.7 % of an ellipse, its area kept to
$10^{-12}$ (43 iterations, 5 s).

*The auxetic sheet* (the sheet with alternating holes of §78, plane stress; two
variables: the half-axes of its holes, tied by the symmetries; derivatives equal to
central differences to $10^{-6}$). *Inverse design with a known answer*: Young's modulus
and Poisson's ratio of the holes 0.7 by 0.07 as the goal, $(E_1/E^\star - 1)^2 +
(\nu_{12} - \nu^\star)^2$ as the objective; from the holes 0.6 by 0.1 the optimizer
finds the half-axes again to $10^{-6}$ and the goal to $10^{-17}$ (19 iterations, 3 s).
*The lowest Poisson's ratio at a given stiffness*: $\nu_{12}$ minimized under $E_1 \ge
E/20$, slits at least 0.06 wide and ligaments at least 0.05. From the holes 0.6 by 0.1
($\nu_{12} = -0.530$, $E_1 = 157$) the slits take their least width and lengthen until
the modulus is at its bound: 0.751 by 0.03, $\nu_{12} = -0.814$ in 8 iterations
(3 s); a finer analysis of the design (3,482 unknowns) gives $-0.816$ and a modulus 1 %
lower. Two more variables for the fullness of the tips and of the flanks of the holes,
tied in the same way, bring the ratio to $-0.8142$ from $-0.8141$: at a given stiffness
the ratio of this pattern is that of its ligaments, whatever the outline of the holes
away from them — what the sheet can do is set by the widths that the process can cut.
