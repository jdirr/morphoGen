# 133. Periodic plates: their collapse (`homogenization.plate_collapse`)

**The loading paths of a plate.** The loading paths of §31 on meshes carry over to the
cell of a plate: its fluctuation periodic along $x$ and $y$ and free on its faces (§122),
its macroscopic unknowns its six generalized strains rather than the six components of a
macroscopic strain — the displacement $u = \sum_r E_r U_r + w$, $U_r$ those of the unit
membrane strains and curvatures of §122 (exact on 10-node elements) — and their conjugates
its resultants, $A\,\Sigma_r = U_r \cdot f$, the work of the nodal forces $f$ on those
displacements ($A$: the area of the cell). Newton's method solves its equilibrium and its
resultants together, each component driven (its generalized strain given) or held (its
resultant given), the curvatures times the thickness so that one tolerance serves its
forces and its moments. A combination of resultants is held by a change of the basis of the
generalized strains: in the plane of the resultants $i$ and $j$, the displacements
$\tilde U_i = (p U_i + q U_j)/(p^2 + q^2)$ and $\tilde U_j = p U_j - q U_i$ have the
conjugates $(p\Sigma_i + q\Sigma_j)/(p^2 + q^2)$ and $p\Sigma_j - q\Sigma_i$: the second
held at zero, the first driven, the plate is loaded along the ray $(p, q)$.

**The collapse.** Its phases elastic and perfectly plastic — von Mises's criterion at the
strengths of §129, those given or the yield stresses of their plasticity —, the resultants
of the plate rise with its generalized strains toward its limit loads: those of its cell
in limit analysis, between the static bound (stresses in equilibrium within the criteria of
the phases) and the kinematic one (a mechanism of plastic flow) — the domain of strength of
the homogenized plate (Suquet 1987, Salençon 1983). Each resultant alone (the others held at
zero) is driven from the strain of its first yield (§129), doubled at each segment of four
steps, until it rises by less than $10^{-4}$ of itself over a doubling: its limit,
approached from below (the load of a perfectly plastic solid rises toward its limit), and
its plastic reserve, its ratio to its elastic limit. The boundary of the domain of the
limit loads in the plane of two resultants, the others zero, follows the rays of the ellipse
through their limits, each driven from its own first yield. The limit loads depend on the
strengths alone, not on the elasticity of the phases, which sets the path to them: an
anisotropic elastic phase takes the isotropic moduli of the Voigt average of its stiffness
(von Mises's plasticity holds for isotropic elasticity). B-bar (the mean dilatation of each
10-node element, §31) keeps the isochoric plastic flow from locking. The generalized strain
and the six resultants of each step are recorded (`PlateCollapse.paths`).

**The interface and the runs.** The tool *Plate buckling and strength*, option *collapse of the plate*
(with its elastic limits, von Mises's criterion): the table of the limit load of each
membrane force and moment alone, its elastic limit and its reserve, the figure of their
paths (each resultant over its elastic limit against its strain over that of its first
yield) and, with *domain of the limit loads*, the boundary of the domain in the plane of
$N_{11}$ and $M_{11}$ around the elastic one. In `homogenize`, the runs and the RVE studies,
the property `plate_collapse` (`homogenization.collapse`: `strengths`, `resultants`) gives
`N11` ... `M12` and `reserve_N11` .... The yield lines of the plate and the collapse of its
panels: §134.

**Checked** (`tests/test_plate_collapse.py`). A homogeneous plate: its forces $\sigma_y h$
and $\sigma_y h/\sqrt3$ at their elastic limits (reserve 1) within the tolerance of Newton's
iteration (its other resultants held to it), its moments at the
plastic moments of its section, $\sigma_y h^2/4$ and $\sigma_y h^2/(4\sqrt3)$ (Ilyushin's
condition), within $3 \times 10^{-6}$ on 8 layers of elements — a reserve of 1.5 —; the
boundary of its domain in the plane of $N_{11}$ and $M_{11}$, the parabola $(N/N_0)^2 +
|M|/M_0 = 1$, within $1.7 \times 10^{-3}$ on 8 layers, $3 \times 10^{-4}$ on 16 and $1.2
\times 10^{-4}$ on 32 (the plastic neutral axis within an element, its jump of stress
smeared), the rhombus of its elastic domain within it. A sandwich, its skins and its core
plastic: its force and its moments those of its skins and core fully plastic, $\sigma_y
t(c + t) + \sigma_c c^2/4$ in bending, within $4 \times 10^{-4}$, whatever the stiffness of
its core (ten times stiffer: the same limits, its reserve in bending 1.74 rather than 1.20).
An unsymmetric bilayer: its limits those of its uniaxial flow — statically and kinematically
admissible, so exact for a layered plate: the least, over the plastic neutral axes $z_c$, of
$\int \sigma_y |z - z_c|\,dz$ over the power of the loads —, its force along $x$ alone at
0.4392 rather than its squash load 0.6 (its moment about the middle held at zero compresses
the lower part of its strong layer; within $6.5 \times 10^{-4}$), its moment alone at its
neutral axis on its interface ($3 \times 10^{-6}$), the rays of the plane of $N_{11}$ and
$M_{11}$ within $2.1 \times 10^{-3}$ on 8 layers of elements. A plate with square holes half
its period wide: its tension above the net section of its ligaments (a lower bound: the
strips between its rows of holes at their yield stress) by 2.7 % on $4 \times 4$ cells of
elements, its reserves above 1.3. A cubic phase given its strength: the limits of the
isotropic plate. The property `plate_collapse` in homogenize and in a run (its row that of
`plate_collapse` on the cell of its realization); the tool *Plate buckling and strength*
(`tests/test_gui_tools_mechanics.py`).
