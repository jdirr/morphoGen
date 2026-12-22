# 77. Nearly incompressible phases: the mean dilatation of the 10-node tetrahedra (`homogenization.dilatation`)

**Why.** As a phase becomes incompressible — an elastomer, whose Poisson's ratio nears
1/2; a plastic flow — the energy of its volume changes dwarfs the rest, and a
displacement element must keep $\mathrm{div}\,u = 0$ wherever it integrates it. The
divergence of a 10-node tetrahedron is linear: four constraints per element, when a mesh
has about 24 degrees of freedom per corner node and 6 tetrahedra around each — as many
constraints as unknowns. The element *locks*: it is too stiff, by an amount that falls
only slowly with its size, and its pressures oscillate. (The 4-node tetrahedron, with one
constraint for half a degree of freedom, locks outright; the fully integrated voxels of
§31 too.) The remedy of this section is the *selective reduced integration* of the
volumetric part: the volume change of each element is taken as its mean, one constraint
per element, the rest of the strain at the four points (Nagtegaal, Parks & Rice 1974;
the $\bar B$ of Hughes 1980). It is the displacement form of a mixed element with a
pressure and a dilatation uniform in each element (Simo, Taylor & Pister 1985), and what
`integration: bbar` already does on the voxels of the loading paths (§31).

**Small strains ($\bar B$).** With $w_g$ the weights of the points of an element of
volume $V$,

$$\bar\varepsilon_g = \varepsilon_g + \tfrac13\big(\bar\theta - \mathrm{tr}\,
\varepsilon_g\big)\,1,\qquad \bar\theta = \frac1V\sum_g w_g\,\mathrm{tr}\,\varepsilon_g .$$

The behaviours are integrated with $\bar\varepsilon$; the forces are the derivatives of
their energy, $\sum_g w_g \bar B_g^T\sigma_g$, which the usual sum gives with the
conjugate stresses $s_g + \bar p\,1$ (the deviator of the point, the mean pressure of the
element). With $P = I - \tfrac13 1\otimes1$, the mean $c = \frac1V\sum_g w_g B_g^T 1$ of
the divergence operator and $k_g = 1\cdot C_g 1$,

$$K_e = \sum_g w_g B_g^T (P C_g P) B_g + q_L c^T + c\,q_R^T + \Big(\sum_g w_g
\frac{k_g}{9}\Big) c\,c^T,\qquad q_L = \tfrac13\sum_g w_g B_g^T\big(C_g 1 - \tfrac{k_g}{3}
1\big)$$

($q_R$ with $C_g^T$): the usual matrix of the moduli $P C P$ and a term of rank two.

**Finite strains ($\bar F$;** de Souza Neto, Perić, Dutko & Owen 1996**).** The gradient
of each point is scaled to the geometric mean of the Jacobians of the element,

$$\bar F_g = \alpha_g F_g,\qquad \alpha_g = (\bar J/J_g)^{1/3},\qquad \ln\bar J =
\frac1V\sum_g w_g \ln J_g ,$$

with the weights of the reference configuration. The forces are again the derivatives
of the energy $\sum_g w_g W(\bar F_g)$: the stresses conjugate to the gradients of the
points are $P^*_g = \alpha_g\bar P_g + (\bar\tau - \tau_g) F_g^{-T}$, $\tau_g = \tfrac13
\alpha_g \bar P_g : F_g$ (the Kirchhoff pressure of the point; $\bar\tau$ its mean), as
on the voxels. The tangent is the second derivative of that energy; with $f = F^{-T}$,
$A = \partial P/\partial F$ at $\bar F$ ($9\times9$), $a = A F$, $b = A^T F$, $s = F\cdot
a$ and $\mathbb B_{(ci)(ab)} = f_{ai} f_{cb}$ (minus the second derivative of $\ln J$),

$$M_g = \alpha^2\Big(A - \tfrac13 a\otimes f - \tfrac13 f\otimes b + \tfrac{s}{9}
f\otimes f\Big) - \tfrac{\alpha}{3}\big(f\otimes\bar P + \bar P\otimes f\big) +
\tfrac{\tau}{3} f\otimes f + (\tau - \bar\tau)\,\mathbb B,$$

$$K_e = \sum_g w_g G_g^T M_g G_g + q_L c^T + c\,q_R^T + \Big(\sum_g w_g\big(\tfrac{\alpha^2
s}{9} + \tfrac{\tau}{3}\big)\Big) c\,c^T,$$

with $G_g$ the gradient operator of a point, $c = \frac1V\sum_g w_g G_g^T f_g$ and $q_L =
\sum_g w_g G_g^T\big(\tfrac{\alpha^2}{3}(a - \tfrac{s}{3} f) + \tfrac{\alpha}{3}\bar P -
\tfrac{\tau}{3} f\big)$ ($q_R$ with $b$): symmetric whenever the tangents of the points
are, geometric terms included. The macroscopic columns of the periodic element are that
matrix applied to the displacements of the unit macroscopic strains.

**Use.** `homogenize(mesh, materials, integration="bbar")` (also written `"reduced"`;
`homogenization: {integration: bbar}` in a configuration, `morphogen homogenize
--integration bbar`, a choice of the loading-path tools of the interface) for the
elastic problems and the loading paths of a mesh of 10-node tetrahedra, with straight or
curved edges; `nonlinear: {integration: ...}` for the paths alone. The default stays
`full`, and a run warns when a phase has a Poisson's ratio of 0.49 or more. A 4-node
tetrahedron has one point — its strain is its mean — and nothing changes for it;
conduction has no volume change. The dilatation and the pressure of an element are
uniform: where no phase is nearly incompressible the full integration, whose pressures
are linear, is the more accurate.

**Validation** (`tests/test_dilatation.py`). A homogeneous solid of Poisson's ratio
0.499 has its stiffness with either integration ($10^{-9}$ with straight edges), and a
neo-Hookean rubber stretched by 20 % follows its material point in small and finite
strains ($10^{-5}$). The tangents of $\bar B$ and $\bar F$ on curved elements of two
phases are symmetric to round-off and equal to the central differences of the forces
and of the macroscopic stress, with respect to the fluctuation and to the macroscopic
strain ($10^{-10}$). *A thick-walled cylinder under internal pressure* in plane strain,
$\nu = 0.4999$, against Lamé's solution $u_r = (1+\nu)\,p\,a^2\,[(1-2\nu) r + b^2/r] /
[E (b^2 - a^2)]$, with 1, 2 and 4 elements across the wall: the largest error of the
radial displacement is 3.2, 0.54 and 0.10 % with the mean dilatation, 6.4, 1.1 and
0.21 % with every point. *Stiff spheres in a nearly incompressible matrix* (a cubic
array of 11 % of spheres, $E = 70$, in a matrix $E = 3$, $\nu = 0.4999$; elements of the
radius and finer):

| nodes | $C_{44}$, every point | $C_{44}$, mean dilatation | $(C_{11}-C_{12})/2$, every point | mean dilatation |
|---:|---:|---:|---:|---:|
| 4,836 | 1.2801 | 1.2497 | 1.4571 | 1.3728 |
| 9,458 | 1.2663 | 1.2496 | 1.4075 | 1.3716 |
| 17,687 | 1.2611 | 1.2498 | 1.3971 | 1.3726 |
| 39,997 | 1.2562 | 1.2502 | 1.3874 | 1.3738 |

The moduli of the mean dilatation are those of the finest mesh within 0.1 % from the
coarsest one; integrated at every point, the elements are 2.4 and 6 % too stiff there
and still 0.5 and 1 % with eight times the nodes.
