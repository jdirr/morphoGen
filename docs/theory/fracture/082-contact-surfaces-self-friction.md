# 82. Contact of surfaces, self-contact and friction (`contact`)

*Discretization.* The contact of two surfaces of a mesh is enforced at the integration
points of the faces of one of them, the slave (three per face of three nodes, six per face
of six: the rules of the interface elements of §46), each with its share `w` of the
reference area. For a point at `x_s`, the nearest point `x_m` of the other surface, the
master, gives the outward normal `n` of the master there and the gap `g = (x_s - x_m) · n`.
The point presses by `p = <λ - ε g>`, with the penalty `ε` (a pressure per unit of
penetration; by default ten times the stiffest Young's modulus over the size of the faces)
and the multiplier `λ` of the augmented Lagrangian (zero for the penalty alone); the force
`w (p n - t)`, `t` the friction, goes to the nodes of its face by their functions and its
opposite to those of the master face by theirs at `x_m`: the forces of a point balance,
and the work of a frictionless contact is the energy `1/2 ε <-g>²` of its penalty. The
tangent of the forces of a point is taken by central differences on the nodes of its two
faces (18 dofs, or 36); it agrees with the differences of the forces to 1e-7 and is
symmetric to 1e-9 without friction.

*The nearest point.* On a triangle, the regions of its corners, edges and face (Ericson
2005, §5.1.5). On a face of six nodes, which may be curved, Newton's method on the surface
from the nearest point of the triangle of its corners (the second derivatives of the
position are constant; a Gauss-Newton step where the Hessian is not positive), then, where
it leaves the face, on the three edges (clamped Newton's method on each parabola). The
master faces tried for a point are the nearest by their centroids (a k-d tree, 12 by
default, within the reach of the deepest penetration and of two faces), searched again at
each evaluation of the forces.

*Which face.* A face counts for a point if it faces it (the cosine of the angle of the two
outward normals below -0.25: faces at right angles along an edge of a body, a little
distorted, do not), if the point has not passed it by more than a given depth (half a
face by default: a point further behind a face is across a wall, not through it; steps
that move a surface by more than this depth would go through), and if the point is over
it: the foot of its perpendicular on the face, or on an edge that two faces share (a
ridge), the point then within 60° of the normal; a point whose nearest point is on the rim
of a surface (an edge of one face only) is beyond the surface, and a point beside a face,
a little further than the corner where the rim meets a shared edge, was taken for one over
a ridge before the test of 60° (a track pressed by a slider counted 7.5 of area for a
footprint of 4). A surface against itself also leaves out the faces that share a node
with that of the point. The nearest of these faces is taken; a point as near two faces
keeps that of the last step, or the first of them.

*A surface against itself.* Two more rules tell the walls that may touch from those
that only look like it. *Across a wall.* The two sides of a thin ligament, back to back,
look like two surfaces that went through each other by its thickness, and the depth
looked for does not part them where the mesh is fine (a ligament thinner than half the
mean size of the faces: 144 of 13,746 points pressed at rest in a cell of three flat
pores meshed with faces of 0.012 to 0.14, and its first step did not converge). What tells
them apart is where they lay at rest: a face that the point has gone through is left out
if, in the reference positions, the point was already behind it, within twice the size of
the faces (or twice the depth looked for); two surfaces that do come to touch were in
front of each other. *Facing.* With that, the cosine of the normals need not be below
-0.25: the walls of a notch that closes touch at its bottom while their normals are far
from opposite (the two walls of the corner of a hexagonal cell are 60° apart at rest), and
a contact that only starts when they turn past 104° starts with the penetration that they
already have, a jump of the forces that no step can cross (a honeycomb compressed by 54 %
stopped there). A surface faces itself below a cosine of 0.6.

*Hovering over an edge.* The forces are continuous where a point goes from a face to the
next, but their tangent is not: a point that equilibrium holds on an edge went from one
face to the other at each iteration (by 1e-6 of the face), and Newton's method stalled at
1e-5 of the forces (two points of 108 on a patch test of 10-node elements). A point
therefore stays on the face of the last evaluation while the foot of its perpendicular is
on it or within 5 % of it across a shared edge (on the face continued); the same test
then converges in three iterations a step.

*Points at the nodes* (`points="nodes"` of a `Pair`, an `Obstacle`, a `ContactCell`,
`compression`; `contact: {points: nodes}`). The points inside the faces leave the corners
and the edges of a body without a point: a corner that lands on a face enters it until
the points next to it press. The slave points may be put at the nodes of the faces
instead: the three vertices of a face of three nodes, a third of its area each (exact to
degree 1); the vertices, the middles of the edges and the centroid of a face of six, with
1/20, 2/15 and 9/20 of its area (exact to degree 3). A node is then a point of each of the
faces around it, and two rules keep what it carries right. *The share of a face.* The
weight of a point is multiplied by the cosine of the angle of the inward normal of its
face, there, and the normal of the other surface (nothing where they are not opposite):
the area that the face shows to the other surface. The nodes of the edges of the base of
a block that stands on a plane are those of its sides as well, which the plane sees
edge-on: with their whole weights, the penalty of these nodes was that of the base and
of the sides together, and a block of 2 x 2 x 2 between two platens was 4 % stiffer than
in uniaxial stress (a modulus of 936 for 898, the penalties in series); with the shares
the sides carry nothing, and the stress and the areas are those of the points inside the
faces to 1e-8. The tangent, by differences, has the derivatives of the shares; the areas
in contact of the results are those of the shares. *The rim.* A node of the rim of the
slave that lies on the rim of the master (two bodies of the same section) is on it or
beyond it with the rounding of each iteration, and Newton's method did not converge on
two blocks pressed together: such a point still faces the master within 5 % of a face
beyond its rim, on the face continued. The rule is of lower order than that of the points
inside the faces: between meshes that do not match (2 x 2 squares against 3 x 3) the
force of the uniaxial stress is found to 0.3 % with 4-node elements and 0.2 % with
10-node ones (0.4 % with two passes), for 0.006 % and 0.015 %, and the pressures of the
points are within 23 % and 32 % of it (4.5 % and 8 %).

*Friction* (Coulomb, with the frame-indifferent slip of Laursen & Simo 1993). The slip of
a point over a step is the move of `x_m` from the place, now, of the point of the master
that faced it at the end of the last step — the same material point, on its face then:
nothing under a rigid motion of the two bodies — in the tangent plane. The traction of the
last step, turned into that plane with its norm, plus `ε_t` times the slip (`ε_t` the
stiffness of the stick, by default `ε`), is returned radially to the cone `|t| <= μ p`;
what is cut off is the slip, whose work is the energy dissipated. A point that no point
of the master faced (it comes into contact) rubs by the move of the two points that touch
now, the one relative to the other, since the end of the last step: without it, where the
master moves under fixed slave points (a slider over a track whose points are the
slaves), the points that it reaches at each step did not rub until the next, and the
tangential force was 10 to 25 % short of `μ N`.

*Solution* (`ContactProblem`). The quasi-static solver of §46, with these forces: bodies
meshed apart are brought into one mesh (`assemble`), the bulk is linear elastic, neo-
Hookean or made of morphoGen's points, cohesive interfaces may be there as well. The first
tangent of a step is that of a predictor in which the points that touched at its start
stay closed and stick (§81). The two passes of a symmetric pair (the points of each
surface against the other), or the points of the two sides of a surface that touches
itself, each take half of the penalty and of the stick and carry half of the pressure.
With `augmentations`, the multipliers are updated after convergence (Uzawa: `λ <- <λ - ε
g>`) and the step solved again until no point penetrates deeper than a tolerance. The
sparse LU of the tangent takes most of the time, and depends on its pattern: the sum of
two sparse matrices of SciPy drops the stored zeros, and with them the full blocks of the
three dofs of each pair of nodes, on which SuperLU is several times faster (a block of
4,913 nodes indented by a sphere: 280 s, then 37 s with the blocks kept); the ordering of
matrices of symmetric pattern (`MMD_AT_PLUS_A`) is 3 to 5 times faster than the default on
10-node elements, and slower on 4-node ones, which keep the default.

*Periodic cells* (`ContactCell`, `contact.periodic`). The periodic element of §31 with
the contact of the walls of the pores of the cell (its free faces that are not on its
boundary), between themselves and with their images: the faces within reach of the
boundary are given images translated by the periods; the image of a node of displacement
`u`, moved by a period `L`, is displaced by `u + H L`, `H` the macroscopic displacement
gradient, and the forces that it receives go to the node. The positions follow the
macroscopic gradient, `x = X + H X + w`: the forces `f` of the contacts work in a change of
`H` by `Σ f ⊗ X` over the nodes, the images at their own places `X + L` — nothing for two
walls that touch inside the cell (opposite forces at one place), the force that crosses a
face of the cell times the period for a wall and an image. This term is added to the
integral of the stress of the points: in the equilibrium of the stress-controlled
components, in the macroscopic stress of the results, and its derivatives (with `K_c` the
tangent of the forces and `U` the displacements of the unit macroscopic strains: `K_c U`,
`Uᵀ K_c`, `Uᵀ K_c U`) in the condensation of the macroscopic unknowns. A cell that nothing
loads until its parts touch has no forces to compare its residuals with: the scales of
the forces and of the stress get a floor (those of a strain of 1e-6). A node of a face
of the cell and the image of the node of the opposite face are one node (the classes of
translates of the mesh and the periods of the images): the edges that a wall cut by a
face of the cell shares with its own image are not on the rim of the surface — a point
over such an edge, where the wall bends, would be beyond the surface for both, and press
on nothing — and the faces on either side of the cut share their nodes. Checked: a
periodic stack of layers of 0.9 parted by gaps of 0.1, compressed across them, carries
nothing until each layer meets the image of the next through the faces of the cell, then
the stress of the solid with the penalty in series to 1e-6, in uniaxial strain (the
lateral stress is that of the layers, 0.9 of the cell) and, the layers free to widen, in
uniaxial stress (the lateral strains `ν σ / E` to 1e-5), with 4- and 10-node elements; a
cell with a slot and the same medium cut through the slot have the same response to
1e-11, in small strains and in finite strains with friction.

*In configurations.* `homogenization: {nonlinear: {contact: {friction: 0.3}}}` (or
`contact: true`; also `stiffness`, `tangential`, `depth`, `augmentations`, `tolerance`,
`points`)
follows the loading paths of a porous sample with `ContactCell` on the mesh of its solid
(`homogenize(..., nonlinear={"contact": ...})`; `morphogen homogenize --contact [MU]`), in
finite strains unless `kinematics: small`; the curves of the paths
(`PathResult.series`, columns of their files and quantities of the statistics of volume
elements) get `contact_area` (reference area, one of the two sides), `contact_pressure`
(the largest), `contact_penetration` (the deepest) and `contact_dissipation` (the energy
that friction dissipated). The template `homogenization_contact`: plates of 0.3 parted
by gaps of 0.05 to 0.11 and held by pillars (a laminate whose void layers have holes),
a slice of 2.4 x 0.08 x 1.2 with three gaps, 4-node elements, compressed by 15 % across
the plates with the sides free, friction 0.3: a modulus of 93 while the plates bend
between the pillars (1000 for the solid), the first contact between 6 and 7 %, then the
gaps close one after another and the tangent modulus rises to 500; unloaded, the cell
comes back along the same curve within 2e-4 of the stress (the walls press more than
they rub). Newton's method takes some 10 to 20 iterations in the steps where the area in
contact changes (the points at its edge release one ring at a time) and 2 to 3 otherwise.

*Ready-made tests* (`contact.experiments`; `morphogen compress`, `morphogen indent`; the
tab Contact of the interface). *Compression between two platens* (`compression`): two
rigid planes on the faces of the box of the sample across an axis, the lower one fixed,
the upper one brought down by `-ε H`; the whole free surface of the sample is slave to
both (a side that folds onto a platen presses on it) and, with `self_contact`, to itself
(`points="nodes"`, `--points nodes`: at the nodes of its faces, for a sample that meets
the platens or itself by corners and edges, a lattice cut through its struts);
two nodes of the base take the three rigid motions that the platens leave. The nominal
strain is the approach of the platens over the height `H`, the nominal stress the force
of the moving platen over the section of the box. *Indentation* (`indentation`): a sphere
of radius `R` or a cone of half-angle `α` pressed into the upper face to a depth `δ`,
then withdrawn; the base glued or sliding. The force reads a reduced modulus `E* = E /
(1 - ν²)` by the law of the half-space, `F = 4/3 E* sqrt(R) δ^(3/2)` (Hertz) or `F = 2/π
E* tan(α) δ²` (Sneddon), and by the slope `S` of the unloading, `E* = S sqrt(π) / (2
sqrt(A))` (Oliver & Pharr 1992; the area `A` is that of the points that press, known to a
ring of them). A sample is a layer on its base: with `χ = sqrt(R δ) / h` the radius of the
contact over its thickness `h`, the base multiplies Hertz's force by (Dimitriadis et al.
2002; the sign of the fourth order after Garcia & Garcia 2018)

$$
1 - \frac{2\alpha_0}{\pi}\chi + \frac{4\alpha_0^2}{\pi^2}\chi^2
- \frac{8}{\pi^3}\Big(\alpha_0^3 + \frac{4\pi^2}{15}\beta_0\Big)\chi^3
+ \frac{16\alpha_0}{\pi^4}\Big(\alpha_0^3 + \frac{3\pi^2}{5}\beta_0\Big)\chi^4 ,
$$

with, for a layer bonded to its base, `α0 = -(1.2876 - 1.4678 ν + 1.3442 ν²) / (1 - ν)`
and `β0 = (0.6387 - 1.0277 ν + 1.5164 ν²) / (1 - ν)`, and for one that slides on it, `α0 =
-0.347 (3 - 2ν) / (1 - ν)` and `β0 = 0.056 (5 - 2ν) / (1 - ν)` (`hertz.layer_correction`,
`IndentationResult.layer_modulus`); the series reproduces the published coefficients (1 +
1.133 χ + 1.283 χ² + 0.769 χ³ - 0.0975 χ⁴ bonded and 1 + 0.884 χ + 0.781 χ² + 0.386 χ³ +
0.0048 χ⁴ sliding for ν = 0.5; 1 + 1.112 χ + 1.237 χ² + 0.712 χ³ - 0.133 χ⁴ bonded for
0.49). Checked: a block of 3 x 3 x 4 between lubricated platens, in small strains: the
modulus `1 / (1/E + 2/(κ H))` of the uniaxial stress with the penalties `κ` of the two
platens in series to 2e-4 (946.2 for 1000), with 4- and 10-node elements, the sides
moving apart by `ν σ / E`; with a friction of 0.5, 1009, below the 1346 of the block
held on its sides; a block of 4 x 2 x 2 with a slot of 0.125 through it: a modulus of 673
until the slot closes on itself between 6 and 7 %, then a tangent modulus of 1194. A sphere of
radius 20 pressed by 0.08 into a block of 8 x 8 x 4 of 10-node elements of 1 (a contact
of radius 1.3): the half-space reads 1426 for `E*` = 1099, the layer 1048 (-5 %); a
sphere of 30 pressed by 0.06 into 12 x 12 x 6: 1295, and with the layer 1046 glued and
within 7 % sliding; the unloading comes back along the loading.

*Rigid obstacles* (`Obstacle`): a plane, a sphere, a cylinder (the body outside, or held
inside: a die) or a cone, whose signed distance and its gradient stand for the gap and the
normal; they move with the load factor, rub (the slip is the move of the point relative to
the obstacle), and the force and the work that they exert are results of each step.

*Checks.* Two blocks whose meshes do not match (2 x 2 squares against 3 x 3), pressed
without friction: the force of the uniaxial stress `δ / (H/E + 1/ε)` to 6e-5 with 4-node
elements and 1.4e-4 with 10-node ones (0.998 with two passes), the mean pressure of the
points to 6e-5, each within 5 % of it (the points of a face do not see a uniform pressure
exactly: no patch test in the strict sense); the blocks widen freely on each other; the
works of the bulk and of the contact add up to that of the grips. A block slid by more
than its length along a track: `T / N` between 0.297 and 0.300 for 0.3, with the points on
the slider, on the track or on both, 4- and 10-node elements, small and finite strains;
the work of friction is that of the contact within 0.6 % with 96 steps. Hertz's line
contact, a rigid cylinder of radius 20 on a slab of 8 x 8 in plane strain, 10-node elements
of 0.5: the largest pressure 2.2 % below Hertz's for the force taken, the half-width 1.6 %
below, the pressures of the points within 3.8 % (rms) of `p0 sqrt(1 - x²/b²)`; with
elements of 0.25, 1.4 % and 3.6 %; 4-node elements of 0.125 give 6.7 % too much pressure.
A rigid sphere of radius 10 on a block of 4 x 4 x 4 (a quarter): Hertz's force within 5 %
at a contact radius of a ninth of the block, 17 % above it at a quarter (the base and the
sides of the block), the radius within 5 % and the pressure within 7 %. A block with a
slot, compressed: no force of contact until the slot closes, then a stiffness that rises
to 0.93 of that of the solid block with three quarters of the slot closed. Two arms that
a slot parts, in finite strains: the upper one, pushed down, comes to rest on the lower
one and the stiffness is multiplied by 2.0 on average (2 for two beams in parallel), the
force jumping by a tenth as the corner of the upper arm, which carries no point, passes
from a point of the lower one to the next. *With the points at the nodes*: a cube of side
1 (elements of 0.5) that stands on a corner, a rigid plane raised against it by 0.05 —
the points inside its faces are 0.14 above the corner or more (0.08 with 10-node
elements), nothing presses and the corner ends 0.05 beyond the plane; at the nodes the
plane carries 11.6 (4.2 with 10-node elements), the corner 0.004 (0.010) beyond it, and
5e-7 (1e-6) with four updates of the multipliers, for 12.7 (5.2). The same corner pressed
by 0.03 into the upper face of a block of 2 x 2 x 1: no force with the points inside
the faces, 5.7 (2.0) with those at the nodes, which the base of the block takes, in 3
iterations a step. A block whose whole skin is slave to the plane on which it stands:
the uniaxial stress, the penetration and the area of its base to 1e-6 with either rule.
The block with a slot above, between platens that rub: the stress within 1 % of that of
the points inside the faces all along; the area of the slot in contact is that of the
nodes that touch, two thirds of it where the points inside the faces count a half (the
edge of the contact lies between two rows of nodes). Hertz's line contact above: the
largest pressure 3.7 % below Hertz's, the half-width 6 % above it, the pressures within
5.1 % (rms), for 2.2 %, 1.6 % and 3.8 % with the points inside the faces.

*Limits.* With the points inside the faces, the corners and the edges of a body carry no
point: a corner that lands on a face enters it until the points next to it press (a few
percent of a face); the points at the nodes stop it, with a rule of lower order, and the
force that a corner carries depends on the mesh as that of a point load does (11.6 and
4.2 above). A first
contact by an edge, in small strains (where the bodies do not turn), may fail to converge:
the points press and release from an iteration to the next; finite strains, in which the
default kinematics of `ContactProblem` is, converge there. The penalty leaves a
penetration `p / ε` (1e-3 of a face in the checks above), which the augmented Lagrangian
takes off at the price of more solutions. The solver is direct: tens of thousands of
nodes. A surface that folds on itself at the scale of a face — the crease at the corner of
a cell of a honeycomb crushed beyond half its height — is not followed: the faces that
share a node do not press on each other, and those next to them then meet from the side.
A candidate face is searched among the nearest by their centroids (12): a step that
brings two walls from more than a face apart to deeper than the depth looked for goes
through.
