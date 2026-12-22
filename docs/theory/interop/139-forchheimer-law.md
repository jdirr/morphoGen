# 139. Forchheimer's law: the inertia of the flow through the pores, by OpenFOAM (`io.openfoam.forchheimer`)

**The law.** In the pores of a periodic cell the steady flow of a Newtonian fluid obeys
the Navier–Stokes equations, $(\mathbf u \cdot \nabla)\,\mathbf u = -\nabla p +
\nu\,\Delta\mathbf u + G\,\mathbf e$, $\nabla \cdot \mathbf u = 0$ (kinematic: $p$ the
pressure over the density, $\nu$ the kinematic viscosity), no slip on the walls,
$\mathbf u$ and $p$ periodic, $G$ the mean pressure gradient along the axis $\mathbf e$,
which drives the flow as a uniform force per unit mass. Its filtration velocity $U$ is the
flow rate over the area of the section of the cell. At vanishing Reynolds numbers
$Re = U \sqrt k / \nu$, Darcy's law $G = \nu U / k$ defines the permeability $k$ (§67);
as $Re$ grows, inertia adds a drag, and the apparent permeability $k_{app} = \nu U / G$
falls below $k$. At small Reynolds numbers the first correction is of the order of
$Re^2$, cubic in the velocity: $k / k_{app} - 1 = A\,Re^2$, the weak inertia of the
homogenization of Mei and Auriault (1991) and of the computations of Firdaouss, Guermond
and Le Quéré (1997). Beyond, the drag grows as the square of the velocity, Forchheimer's
law (1901),

$$
G = \frac{\nu}{k_F}\,U + \beta\,U^2 ,
$$

which Whitaker (1996) derived by volume averaging; $c_F = \beta \sqrt k$ is the
dimensionless coefficient that Ward (1964) found near 0.55 for many granular media, and
$F = \beta k U / \nu = c_F\,Re$ Forchheimer's number. Lasseux, Abbasian Arani and Ahmadi
(2011) followed both regimes through ordered and disordered media: where they meet, and
whether the quadratic one is reached at all before the flow becomes unsteady, depend on
the structure. The exponent $n$ of $k / k_{app} - 1 \sim Re^n$, from one flow to the next,
tells them apart: 2 for the weak inertia, 1 for Forchheimer's law.

**The periodic cases.** A sample driven by a pressure drop from an inlet to an outlet
(§111) adds to the drag of the medium the losses of the entry into its pores and of the
exit from them: negligible for a creeping flow, they grow as the square of the velocity,
like Forchheimer's term itself. Run by OpenFOAM v2412, a sample of four cells of square
rods in line lost a third of its pressure drop at its inlet and outlet at $Re \approx 2.8$
(the mean pressures of its cells fell by 1648, the pressure drop over a cell being
2500). The cases of the law are therefore periodic along the axis too
(`write_openfoam(..., velocity=U)`): the faces `<axis>MIN` and `<axis>MAX` a cyclic pair,
the pressure fixed at one cell (`pRefCell`), and OpenFOAM's source `meanVelocityForce`
(OpenCFD's `fvOptions`; the Foundation's `fvConstraints`, in `system` for its versions 11,
12 and dev, in `constant` for 9 and 10, its cells selected by `selectionMode`, `select` or
`cellZone`, each version reading its own; `Allrun` puts in place the one of the line it
runs, by `WM_PROJECT_VERSION` and `foamRun`) adds the uniform gradient $G$ that gives the
cells of the pores the mean velocity $U / \phi_c$ ($\phi_c$ their fraction of the box),
adjusting it at each iteration of SIMPLE. $G$ is the last value that the source prints in
the log of the solver (`Pressure gradient source: ... pressure gradient = G`, the same
words in both lines); $U$ the flow rate through the face `<axis>MAX` over its area. The
cells start at the mean velocity: from rest, the source starts from a zero gradient, the
residuals of the first iteration vanish and SIMPLE stops at once. The convection is
central (`linear`, second order) or `linearUpwind` (bounded at larger Reynolds numbers of
the cells).

**Convergence.** SIMPLE converges when its residuals fall below the tolerance. A flow
invariant along the axis (a slit) has no pressure at all besides $G$: its pressure
equation is round-off, whose normalised residual never falls; such a flow counts as
converged when its gradient and its flow rate have not changed, within ten times the
tolerance, over the last 5 % of its iterations (at least twenty). A flow that does neither
by the last iteration is reported as not converged: the steady laminar flow lost to an
unsteady one, as through the staggered rods below at $Re = 30$, or too few iterations.

**The sweep** (`forchheimer`). A creeping flow first, at $Re = 10^{-3}$: its velocity from
Carman and Kozeny's permeability $\phi r_h^2 / 5$ ($r_h$ the volume of the pores over the
area of their walls), run again from its own permeability if its Reynolds number is off by
more than ten; it gives Darcy's $k$, and the ratio of the flow rate to the mean velocity
of the cells that the source imposes (a little below 1 on voxels: the fluxes interpolated
to the faces), by which the next velocities are divided. Then one flow per Reynolds number
asked for, at $U = Re\,\nu / \sqrt k$ (0.1, 0.3, 1, 3 and 10 by default), each its case
`re_<Re>`; a flow that OpenFOAM fails to run is reported, the others go on. The flows that
converged give the laws (`fit_forchheimer`): Forchheimer's from the Reynolds number
`fit_from` (1 by default, less 5 %: the numbers reached are a little below those asked
for), $G/U = \nu/k_F + \beta U$ by least squares, with $c_F$ and the largest relative
deviation of $G$; the weak inertia below it, $A$ by least squares through the origin; and
the exponents from flow to flow. The flows and the laws are written to `forchheimer.json`
and `forchheimer.csv`.

**Verification.** *The law alone*: flows that follow the weak inertia below $Re = 1$ and
Forchheimer's law above give back $A$, $k_F$, $\beta$ and the exponents 2 and 1 within
$10^{-10}$, in any order; a sweep whose runs a law stands in for (the flow rate 2 % below
the velocity imposed) reaches the Reynolds numbers asked for within $10^{-9}$ and gives
back $k_F$ and $\beta$ within $10^{-9}$; the flows that fail or do not converge are left
out. *OpenFOAM itself* (v2412, `test_forchheimer_with_openfoam`): through a slit of eight
voxels the developed flow of Poiseuille has no inertia, and its apparent permeability is
that of the finite volumes on the voxels, $0.8\,(8^2/12 + 1/6)$, at $Re = 10^{-3}$, 0.3,
3 and 30, within $10^{-6}$ (stationary flows: the pressure vanishes). Through a staggered
array of square rods (cells of $16 \times 16$ voxels, rods of 6, porosity 0.72),
$k / k_{app} - 1$ grows as $Re^{1.995}$ and $Re^{1.97}$ from 0.1 to 1, the weak inertia,
then as $Re^{1.82}$ and $Re^{1.42}$ up to 10, towards Forchheimer's law (fitted from 3:
$c_F = 0.29$, $k_F = 1.73\,k$); the steady flow is lost by $Re = 30$. Square rods in line
show the weak inertia too ($Re^{1.99}$), then a drag that grows ever more slowly
($Re^{0.66}$, then $Re^{0.24}$ between 10 and 30): the fluid runs through the straight
channels between the rows, and Forchheimer's regime is not reached.

References: P. Forchheimer, Z. Ver. Dtsch. Ing. 45 (1901) 1782; J. C. Ward, J. Hydraul.
Div. ASCE 90 (1964) 1; C. C. Mei, J.-L. Auriault, J. Fluid Mech. 222 (1991) 647;
S. Whitaker, Transp. Porous Media 25 (1996) 27; M. Firdaouss, J.-L. Guermond,
P. Le Quéré, J. Fluid Mech. 343 (1997) 331; D. Lasseux, A. A. Abbasian Arani,
A. Ahmadi, Phys. Fluids 23 (2011) 073103.
