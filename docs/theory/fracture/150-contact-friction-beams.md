# 150. Contact and friction between beams: intermediate geometries (`beams.contact`)

The contact between fibres is that of Durville (2010, 2012, 2021): linear between the
surfaces of the beams, discrete along an *intermediate geometry* — the mean of the two
portions of fibres in contact — whose normal planes pair the sections of the two fibres
symmetrically, whether they cross at a point or touch along a line.

**Elements.** Two fibres (or a fibre and the piece of a wire in an image of a periodic
cell, §151) are close where their centrelines are nearer than $\delta_{prox} = 1.25\,(r_I +
r_J)$. Contact elements stand at fixed abscissas of the first fibre of the pair, half the
shorter element of the two fibres apart (two quadratic centrelines meet twice at most per
element): at an anchor close to the other fibre, the mean of the two points and of the two
tangents define the intermediate point $x_{int}$ and its tangent $t_{int}$, and the plane
normal to $t_{int}$ through $x_{int}$ cuts each centreline at a section ($(r(s) -
x_{int})\cdot t_{int} = 0$, by Newton's method; beyond an end of a fibre, on the wire that
continues it across the face of the cell). On each section, the particle of the contour
farthest toward the centre of the other section — the support point of the deformed
section, an ellipse, $\xi = \rho\,(g_1\cdot D, g_2\cdot D)/|(g_1\cdot D, g_2\cdot D)|$, $D$
the vector between the centres (Durville) — is the candidate: the pair of particles is the
element. Along the direction between the centres, and not along the normal, so that two
sections side by side across a crossing do not touch: measured along the normal of a
crossing, the distance between helices on coaxial cylinders, at an angle $\Delta\theta$
apart about the axis, falls short of the difference of their radii by $(R_2 - R_1)(1 -
\cos\Delta\theta/2)$ — overlaps of 3 % of the radii, at rest, between the crossing layers
of a strand. Anchored elements keep their number from one configuration to the next: the
fixed point below converges.

**Crossings.** Where two fibres cross, or roll over one another nearly parallel, they touch
at a point that the spacing of the anchors misses: on each run of the elements of a pair,
the one where the distance between the centrelines dips is moved to the exact point of
least distance (Newton's method on the two abscissas with the curvatures of the
centrelines, which alone fix the point along fibres nearly parallel; a step of
Gauss-Newton where the Hessian is not positive; the best point when the steps go back and
forth over a node, where the tangents of quadratic elements jump; across a face, onto the
wire that continues it). The runs of a line contact, of a constant distance, keep their
anchors.

**Normal.** The direction between the centres $N_1$ suits parallel fibres; the cross
product of the tangents $N_2$ suits fibres that cross; $N_3 = (t\times D)\times t$ ($t$ the
mean tangent, $D$ the vector between the centres) stays normal to both as they become
parallel. The normal is $N_3$ below the angle $\theta_1$ (10°) between the fibres, $N_2$
beyond $\theta_2$ (30°), a linear blend between; the gap is $g_N = (x_J - x_I)\cdot N$.

**Contact.** A regularized penalty: no force for $g_N \ge 0$, $k\,g_N^2/(2p_{reg})$ below
the depth $p_{reg}$, $k(|g_N| - p_{reg}/2)$ beyond. Durville controls each zone by a
depth: its stiffness is adapted so that its largest penetration is a target $p_{max}$ (1 %
of the radius), robust under the forces of entangled media. In the homogenization of a
strand at small strains, that depth exceeds the elastic motions of the wires (a tenth of a
micrometre at $10^{-4}$): the stiffness of the penalty is by default that of a line contact
between elastic cylinders, about $E$ per unit length ($k = E\,h$, $h$ the spacing of the
elements), the regularization $10^{-6}$ of the radius, the adaptation an option
(`penetration`).

**Friction.** Coulomb's law regularized: the relative tangential displacement of the
particles over a step, added to the reversible part $g_{T,rev}$ of the step before, is
elastic up to $u_{rev}$ ($10^{-4}$ of the radius), $R_T = \mu R_N g_T/u_{rev}$, and slides
beyond, $R_T = \mu R_N\,g_T/|g_T|$; the reversible part, stored at the end of a step in the
frame of the element with the abscissas of its particles, is interpolated onto the
elements of the next step. The tangent of the friction holds its dependence on the normal
force ($-\mu k\,\hat g_T\otimes N$, not symmetric); in sliding it keeps only the restoring
term $\mu R_N/|g_T|\,(I - N\otimes N)$ (the adapted tangent of Durville), which damps the
onset of the slips.

**Algorithm.** The elements and their normals come from geometric constructions without
derivatives: they are fixed during the iterations of Newton, determined again after each
solution, the friction from the start of the step (a fixed point, Durville 2021 §3.4).
Only the elements that press enter the forces and the tangent; the tangent of the contact
is exact for fixed elements (checked against finite differences).
