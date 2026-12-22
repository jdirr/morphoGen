# 51. Cracks in inelastic solids, in small and finite strains (`fracture.bulk`)

*The bulk.* The crack solvers (cohesive zones, cracks opened on conforming meshes, kinked
cracks: sections 46 to 48) take the behaviours of morphoGen's points as their bulk
(`bulk="points"`; automatically for inelastic phases, and for anisotropic ones in finite
strains): von Mises elasto-viscoplasticity (Lemaitre & Chaboche; in finite strains in the
space of the logarithmic strain, Miehe, Apel & Lambrecht 2002), crystal plasticity
(Méric & Cailletaud; multiplicative in finite strains, the slip systems and the elasticity
of each grain turned by its orientation, which `insert_interfaces` now keeps), porous
plasticity (section 49: the ductile damage of metals by the growth of their voids, GTN or
Rousselier; its plastic strain enters the free energy as that of von Mises points, the
hardening of its matrix counted as dissipated), MFront laws through MGIS, and Hencky's
elasticity for the elastic phases in finite strains. An edge crack in a GTN plate (`f0 =
0.01`, a matrix yielding at 1/1000 of the modulus): the voids grow at the tip, `J_work >
J_free > J_tip`, the same in small and finite strains within 1 %. One point
per linear tetrahedron, integrated implicitly from the internal variables of the last
converged step, with its consistent tangent (the kernels of the nonlinear homogenization,
`homogenization.nonlinear` and `homogenization.finite`), assembled with the interface
elements into the Newton iterations of section 46; the internal variables are committed
when a step converges (a divided step starts again from them), and the load factor is the
time of the viscous laws (or the loading lasts `duration`). The solver reports the works of
each step, of the loads (reactions and dead loads), of the bulk and of the interfaces
(trapezoidal rule), which add up within the residual of Newton's method. Checks: points
that never yield give the elastic solution (to 10⁻¹⁶ in small strains; within 0.04 % of the
neo-Hookean solid in finite strains at a strain of 0.3 %, Hencky's elasticity differing at
second order).

*Driving forces.* For a virtual advance `θ` of the front (section 48), three energy-momentum
tensors:

* with the work density `w = ∫ P : dF`, accumulated at the converged steps: `J_w = ∫ (Hᵀ P -
  w I) : ∇θ dV / ∫ w ds`, Rice's J of the deformation theory of plasticity: independent of the
  domain for proportional loading of a deformation-theory material, the release of the work
  of the loads at fixed displacements `-dW/dA` (Begley & Landes 1972: the areas under the
  load-displacement curves of two crack lengths), the parameter of elastic-plastic fracture
  mechanics under monotonic loading;
* with the free energy `ψ` (elastic, and stored by hardening: `fracture.bulk`): `Div (Hᵀ P -
  ψ I) = -∂ψ/∂α · ∇α` does not vanish where the internal variables `α` vary, so that `J_ψ =
  ∫ (Hᵀ P - ψ I) : ∇θ dV / ∫ w ds` changes with the domain inside the plastic zone;
* the driving force at the tip, `J_tip = J_ψ - ∫ (∂ψ/∂α · ∇α) · θ dV / ∫ w ds` (the
  configurational force of Simha, Fischer, Shan, Chen & Kolednik 2008; Maugin's material
  forces), with `∂ψ/∂εᵖ = -σ` (`-T` conjugate to the logarithmic strain), `∂ψ/∂p = R(p)`,
  `∂ψ/∂X = 3 X / 2C` for von Mises points, `∂ψ/∂Fₚ⁻¹ = Fᵀ Fₑ Sₑ` and `∂ψ/∂α = C α` for
  crystals, the gradients of the internal variables from their projection on the nodes
  (volume-weighted means of the elements around each node, the lips apart): independent of
  the domain, and smaller than `J_w` by the shielding of the plastic zone, the energy
  dissipated and stored there.

For elastic bodies the three are the G-θ of section 48. Checks on the edge crack of 4.5 in
the plate of 16 × 32 (elements of 1; von Mises, a yield strain of 10⁻³ and a linear
hardening of E/20, pulled by its grips to 3 × 10⁻³: most of the plate yields): `J_w` 0.076,
0.080, 0.081 for domains of 3, 4 and 5 elements, within 3 % of the release of the work of
the loads between crack lengths of 4 and 5 (0.079); `J_ψ` 0.072, 0.070, 0.069, decreasing
with the domain; `J_tip` 0.0711, 0.0705, 0.0704 (within 1 %), 13 % below `J_w`; a free energy
of 0.71 for a work of 2.41. In finite strains the same within 1 % (small strains on the
whole).

*Crack growth.* Cohesive zones (section 46) in an elasto-viscoplastic bulk in finite
strains: a plate of 8 × 8 with a cohesive ligament ahead of an edge crack of 2 (strength
E/100, `G_c` = 0.2; yield E/250, hardening E/20, Norton's viscosity): the peak load 16 %
below that of the elastic plate; the bulk dissipates 1.89 and the interfaces 1.43, so that
the dissipation per unit of cracked area rises from 0.40 (the elastic plate: `G_c` and the
energy released by its unstable failure, damped by the viscous regularization) to 0.55,
the R-curve of bulk plasticity; loading 100 times faster raises the peak load (viscous
overstress). Intergranular cracking: four grains of a cubic crystal with octahedral slip
(an orientation each), their boundaries cohesive, pulled across one of them: only that
boundary breaks; the grains slip before (a cumulated slip of 0.3 %) and dissipate 0.6 of
the work of the interfaces, which lowers the peak load by 16 % against crystal elasticity.

*Remeshed propagation* (`fracture.ductile`). Each point of the mesh of the next crack (the
centroid of an element; a node for the displacement) is located in an element of the old
mesh (barycentric coordinates among the elements of the nearest centroids), the lips of
the old crack apart: behind its front, a point takes only the values of the elements of
its own side (that of its element in the new mesh, of the elements around a node). The
internal variables, the committed stress and the dissipated part of the work density
(`w - ψ`) move by the element found (`"nearest"`: the identity onto the same mesh) or by
the means of the elements around each old node interpolated at the point
(`"projection"`), both conservative where the new elements nest in the old ones; the
`Fp⁻¹` of crystals is made isochoric again (the means of isochoric tensors are not). The
displacement is interpolated (exact for the old field), the committed strain measure is
that of the moved displacement, and the work density is the moved dissipation plus the
free energy of the new state (moving the work itself left it inconsistent with the new
elastic fields: the `J_w` of a moved state 35 % low). The moved state, not in equilibrium
on the new mesh, is brought to it at the load of the transfer by Newton's method over a
vanishing time (no viscous flow; the plastic correction of the points in one step from the
moved state), which dissipates nothing: the moved dissipation is kept, and the free energy
is that of the equilibrium. Adding instead the work of the correction from the moved
stresses (the trapezoidal rule of the steps) made the dissipation of finite strains, whose
free energy follows the interpolated displacement and its errors at the tip, 33 % (onto
the same mesh) to 57 % (onto a refined one) too large and their `J_w` vanish; committing
first the stresses of the points at the moved displacement (two steps) made the two
kinematics agree but locked in the plastic flow of those errors (`J_tip` 21 % instead of
13 % below the source onto the same mesh, 64 to 70 % instead of 37 to 42 % onto a refined
one). The loading then resumes (`CohesiveProblem.run(initial=..., start=...)`,
`solve_crack(initial=...)`). Checks on the hardening plate (elements of 1, pulled to three
times the yield strain): onto the same mesh, `"nearest"` is the identity (displacements
within 2·10⁻⁸ of their largest value, the tolerance of Newton's method; internal
variables within 5·10⁻¹⁰, the dissipation within 10⁻¹⁵ and `J_tip` within 2·10⁻⁸) and
the loading continued to 1.5 times gives the `J_w` and the dissipation of the loading in
one go within 10⁻⁸; `"projection"` smooths the plastic strains of the tip (`J_tip`
13 % lower, `J_w` 8 %) and keeps the dissipation exactly, in small and finite strains
alike (their driving forces within 0.5 %); for a cubic crystal with octahedral slip
(slips of 2·10⁻³), `|det Fₚ⁻¹ - 1|` reaches 4·10⁻⁷ by the means and 10⁻¹⁵ once made
isochoric (10⁻¹⁰ in the integration of the points), the dissipation kept. Onto elements
of 0.5 (Kuhn's triangulation nests them in the old ones): the dissipation exactly by both
methods, the mean plastic strain within 4 and 6 % (the fine mesh corrects the equilibrium
of the coarse one), the equilibrium in 10 and 15 iterations (13 and 17 in finite strains,
the same figures within 1 %); right after the transfer `J_w` is 34 to 35 % and `J_tip` 38
to 43 % below those of the fine mesh loaded from rest (it carries the coarse plastic field
until new flow overwrites it), at 1.5 times the load 15 to 16 % and 20 to 21 % below, the
dissipation within 0.1 %.

*Ductile growth* (`propagate_ductile`). The body is loaded by steps of the load factor; once
`J_tip` reaches the toughness, or the porosity of the GTN points within 1.5 element of the
front a critical value (the local approach of ductile fracture, Rousselier 1987, Pineau
2006), the front advances by an increment in the direction of kinking (the interaction
integrals, elastic estimates), the body is meshed again, its state moved and brought to
equilibrium, and the criterion is checked again before the load grows (under dead loads,
the crack may advance again at once). The new front is rounded to 10⁻¹⁰ (`KinkedCrack.
grown`): MMG meshes cracks that differ by 6·10⁻¹⁴ differently (8687 and 8885 elements),
whose angles of kinking then differ by 0.4°, so that a growth was not reproducible across
loads. Checks: elastic, the angles of `propagate_kinked` exactly (-41.372°, 10.314°,
2.272° for the edge crack in tension and shear), the first advance at the first load step
beyond `sqrt(G_c / G(1))` (`J_tip / G_c = 1.042` at 1.25 for 1.225).

The far driving force of the resistance curve is `J_ψ` on the domain (the `J_far` of Simha
et al. 2008: `J_tip` plus the shielding of the internal variables inside the domain), not
`J_w`, which counts the dissipation of the wake. On the viscoplastic plate below, at
initiation, the three hardly depend on the domain (`J_w` 0.047 to 0.050, `J_ψ` 0.038,
`J_tip` 0.042 to 0.044 over rings of 1-3 to 3-7); after an advance of 4.5, `J_w` goes from
0.030 to 0.068 over the same rings and `J_ψ` from 0.046 to 0.069 (more of the wake
enclosed), while `J_tip` stays within 0.033 to 0.035. Resistance curves of the plate of
16 × 32 (elements of 1) of a viscoplastic metal (yield strain 10⁻³, linear hardening
E/20, Norton's K = E/1000 and n = 5, the load factor as the time) pulled by its grips (a
mean strain of 1.9·10⁻³ per unit of load), its crack of 4.5 growing straight by 1.5 once
`J_tip` reaches 0.03, by load steps of 0.25: advances at the load factors 1, 1.25, 1.5 and
1.75 (`J_tip` 0.031 to 0.042, the overshoot of a load step), `J_far` (rings of 1 to 4
elements) 0.038, 0.0445, 0.0475, 0.0476 by `"nearest"`, a rise of 25 % to a steady state
after two advances as the wake builds up, and 0.038, 0.046, 0.050, 0.0505 by
`"projection"` (its smoothing of the wake at each remeshing: `J_tip` 0.037 to 0.038 at the
advances, `J_far` 4 to 6 % higher); finite strains give the same within 0.6 % (both
transfers). Without viscosity the plate needs more load (advances at 1, 1.5, 2 and 2.5,
`J_ψ` 0.033 to 0.064). By the porosity at the tip (GTN points, `f0 = 0.01`, a critical
porosity of 0.0105): advances at 0.5, 0.75 and 1.25 (porosities of 0.0108 to 0.0112 at
the advances), as the voids of each new tip must grow again.

*Remeshed polycrystals.* The crack meshes of a polycrystal (`crack_mesh(..., grains=)`, a
tessellation: `with_grains`) carry its grains: each element in the cell of its centroid
(`mesh.cell`), the orientations of the cells (`mesh.orientations`), kept by the opened
mesh; MMG cuts one level set, that of the crack, so that the grain boundaries are
staircases of element faces, whose steps shrink with the elements (a mesh conforming to
the boundaries as well would need the multi-material remeshing of the polycrystal mesh by
the crack's level set). The transfer then works grain by grain: a point is located among
the elements of its own grain, and projected on the nodes from them alone (the nodes of a
boundary have a value per grain), so that the slips, the hardening and the `Fp⁻¹` of the
slip systems of a grain, in the axes of its lattice, never mix with those of a neighbour
(a state set to the grain of each point comes back as the grain of each new point, to
10⁻¹⁵, by both methods). The elastic estimates of the interaction integrals, which steer
the kinking, take the isotropic moduli of the Voigt-Reuss-Hill means of a crystal (the
anisotropy of the grain at the tip is not in the auxiliary fields). The crystals were
turned by their grains in the points only, not in the elastic bulk of small strains: the
material table of `CohesiveProblem` and of the stresses of `CrackSolution` now takes the
grains and their orientations too (a polycrystal of crystal elasticity had a `G` of 0.314 by the elastic
bulk, its crystal unturned, against 0.588 by the points; now 0.58831 by both, the
displacements within 5·10⁻¹⁵). Checks on twelve columnar grains of a cubic crystal (`C11,
C12, C44 = 168, 121, 75` GPa, octahedral slip from 60 MPa, random orientations: section 6
of `examples/fracture.py`) in a plate of 8 × 8 × 0.5 in plane strain, its crack of 2.5
from the middle of its left edge growing by 1 once `J_tip` reaches 0.6 N/mm (elements of
0.4, 7228 tetrahedra; load steps of 10⁻³ of the grip displacement; the nearest transfer):
in small strains the crack advances at the load factors 0.005, 0.005 and 0.006, and its
fourth configuration reaches the toughness at 0.006 too (`J_tip` of 0.84, 0.66, 0.78 and
0.62: a nearly unstable growth under fixed grips), its tip going from grain 1 into grain 5
and then into grain 11, kinking by -0.5°, +4.2°, -10.8° and +8.0° (the larger deflections
on either side of the boundary between grains 5 and 11, where the heterogeneity of
elasticity and slip gives the fields a mode II); `J_far` (0.69 to 0.83) is 2 % below
`J_tip` at the first advance and 6 to 16 % above it once the crack has grown. Finite
strains follow the same path (the same loads and grains, kinks of -0.5°, +4.0°, -9.9° and
+7.4°, `J_tip` within 6 % of that of small strains), the strains remaining small at these
loads (a nominal strain of 1.5·10⁻³).

*Remeshed morphologies.* The crack meshes of a morphology (`crack_mesh(..., morphology=)`)
carry its phases, those of the materials (`mesh.phase`), and the sides of the crack apart
(`mesh.side`, kept by the opened mesh): the solvers take their materials by phase (elastic,
or the points of this section, in small and finite strains), the lips are opened between
the sides, never along the interfaces of the phases, and the sides of the elements for the
auxiliary fields and the transfers are those of `mesh.side`. Two meshes of the phases:

* staircases (`with_phases`): the crack mesh of the box, each element in the phase of the
  morphology at its centroid (`Microstructure.phases_at`: exact, but for the few structures
  read in a voxel image), as the grains above;
* conforming (`conforming=True`): the background mesh of the box (six tetrahedra per cube of
  `h/2`) is cut by MMG along the level set of the morphology without remeshing
  (`phase_mesh`, once for all the cracks of a growth), then each crack cuts it along its
  plane and MMG remeshes it in its multi-material mode (`cut_mesh`: each phase split into
  its two sides, `LSReferences` of `mmg3d`), so that the elements conform to the
  interfaces of the phases and to the crack. Cutting the plane on this background mesh,
  rather than on a remeshed mesh of the phases, keeps it as on the crack meshes of a
  homogeneous body: on a plate of 16 × 16 × 1 with an edge crack of 4.5 and a cylinder of
  radius 2 (elements of 0.5), the nodes of the crack surface lie within 0.042 of the plane
  (0.083 cut on a remeshed mesh of the phases, whose values of `φ` near zero are moved away
  from it by a fifth of edges twice as long), the opened area is 4.5 to 10⁻⁶, and with the
  same material in both phases `K_I` is within 0.17 % of that of the homogeneous crack mesh
  (1.6 % on the remeshed one); the phases of the centroids agree with the morphology but
  for 0.08 % of the elements, the cylinder is 1.5 to 2 % small (polygons inscribed in the
  level set of the grid, remeshed within `h/20`).

The elements of void phases are removed (`voids`: pores; `without_voids`, which drops the
parts of less than 1 % of the largest that they leave apart and refuses a body that falls
apart), so that the walls of the pores are free faces; the front is snapped as above, the
nodes of the interfaces of the phases and of the walls of the pores staying in place. The
curved interfaces cost elements: a cube of 10 of about 48 hard-core spheres of radius 1
(elements of 0.68) gives 295 000 tetrahedra in 50 s with the sizes of the conforming meshes
(`hausdorff = h/20`, `min_size = h/10`), 62 000 in 21 s with `h/5` and `h/3`, against 40 000 in
4 s for the crack mesh of the box. Equal materials give the homogeneous body: exactly on
the staircases (`K_I`, `K_II`, `G`, and the three J of a hardening plate to 10⁻⁹), within 1 %
(`K_I`) and 2 % (`G`) on the conforming meshes.

*The material at the front.* It is that of the elements in which most points of the front
lie (the element whose centroid is nearest the front may be a small one of an inclusion on a
refined interface: 0.3 behind a front in the matrix, a stiff sphere then gave `K_I` four
times too large). The interaction integrals and their `G`, and `J_tip`, take `θ` zero
beyond `r_in` at the nodes outside its material (the nodes of its interfaces with the
others, in the others, and on the walls of the pores): in the continuum, `∫ Σ : ∇θ dV` over
the material of the front is then `J_tip` with no term of its boundary, the configurational
forces of the inclusions and of the pores (the inhomogeneity term `C_inh = J_tip - J_far`
of Simha, Fischer, Kolednik & Chen 2003) left out, and the auxiliary fields, those of the
material at the front, are in equilibrium in the whole domain; `J_w` and `J_ψ` keep their
whole domain, the far J with these forces. The
internal variables are projected on the nodes material by material, which keeps the
interfaces out of their gradients. Checks on the plate of 16 × 16 × 1 in tension
(unit tractions, `E = 1000`, `ν = 0.3`), a cylinder of radius 1.5 beside the path, its centre
1 ahead of the tip and 2.5 above the crack (within the domain of the integrals), elements
of 0.4, 0.5 and 0.65: a pore turns the crack towards itself by +14.2°, +13.9°, +14.0° (the
crack-face tractions of Kirsch's hole weighted by `1/sqrt(a - x)` give +15.7°; the whole
domain gives +14.8°, +15.2°, +15.4°), a soft cylinder (`E/10`) by +10.9°, +10.7°, +10.8°, the
same material leaves it within 0.5° of straight, and a stiff one (`10 E`) turns it away by
-8.6°, -8.5°, -8.2° (the whole domain: -8.5°, -8.0°, -7.1°), as cracks are attracted by
compliant inclusions and holes and repelled by stiff ones (Erdogan, Gupta & Ratwani 1974;
Bush 1997); at the tip `G` exceeds that of the domain by the pore (0.0639 against 0.0619:
anti-shielding) and falls below it by the stiff cylinder (0.0334 against 0.0341: shielding).
Pulled by grips in finite strains (elements of 0.75), equal materials give the plate
exactly, the stiff and soft cylinders turn the crack by -8.9° and +13.9° (shielding and
anti-shielding alike), and with a hardening matrix (yield strain 10⁻³, hardening `E/20`)
and the stiff cylinder, `J_w`, `J_ψ`, `J_tip` (0.059, 0.043, 0.054) and the kink (-6.0°)
are within 1 % of those of small strains. A hole further ahead first repels the crack: the cylinder of radius 2 centred 4 ahead and
2.5 above gives -4.5° (Kirsch: -3.9°), the tractions of the hole on the faces behind the
tip having the other sign until the tip comes beside it.

*Growth.* A front grown into a pore goes through it (`through_voids`): its last segment is
lengthened by halves of the increment until most points of the front, and of the lips a
quarter of the increment behind it, lie in elements again, the crack then emanating from
the far wall (a pore of radius 1 on the path, entered at 1.5 beyond a tip 1 before it: the
front comes out at 0.75 beyond its far wall). The state moves material by material between
the meshes of two cracks (the phases of one material alike; with the grains, grain and
material both): a state set to the phase of each point comes back as the phase of each new
point to 10⁻¹², by both methods, and the nearest transfer onto the same mesh is the
identity. Ductile growth through a morphology: a viscoplastic matrix (yield strain 10⁻³,
hardening `E/20`, Norton's K = 1 and n = 5) and a stiff elastic cylinder (`10 E`, radius 1.5,
centred 2 ahead of the tip and 2.5 above it), pulled by its grips, its crack advancing by 1
once `J_tip` reaches 0.03 (elements of 0.75): advances at the load factors 1, 1.5 and 2,
kinking by -0.4°, -9.7° (beside the cylinder) and +10.5°, the tip 0.18 below the plane of
the crack (the same material in both phases: within 0.4° of straight).

In the interface (tab Fracture), the propagation takes a morphology of the workspace with
the materials of its phases (E and ν, or void: the pores), on a slab about the middle of z
in plane strain (a sixteenth of the width at most, the path that of its section), meshed by
elements of `a/9` conforming to the phases (the interfaces followed with `h/5` and `h/3`):
on a periodic cube of 10 of hard-core spheres (radius 1, 20 %, stiff), a slab of 0.625
meshed in 32 000 tetrahedra, the mesh of its phases takes 2.6 s and each crack 9 s (its cut
7.8 s, its solution 1.2 s, its integrals 0.3 s): the six advances of the defaults in 72 s
(68 s with the spheres as pores, the crack turned towards one; 74 s for a gyroid of two
materials). A gyroid whose phase 0 is void falls apart in that slab (a network cut by a
thin slab), and is refused; in a slab of 2.5, its crack runs through a pore at the fifth
advance (107 s). The phase at each tip, the path over the
phases, their interfaces and the walls of the pores outlined in the video, `J_tip` and the
far J of each advance and the resistance curve show the crack going through the
microstructure. The cohesive interfaces of a morphology leave its pores out the same way.

*Toughness of the phases and of their interfaces* (`fracture.toughness`). The cracks through
a morphology feel the toughness `Γ` of each phase (its material) and of the interfaces between
two phases (one value for all of them, or a value per pair), as the brick-and-mortar of nacre
and the plies of Bouligand structures turn cracks along their weak interfaces and tough
phases hold them back. Each advance is the candidate of the largest `G(θ) / Γ(θ)`, in the
plane of growth through the middle of the front:

* the bulk: the kink of the largest hoop stress by one increment, its toughness that of the
  toughest solid phase along it (sampled every eighth of an element from the front): the
  phase at the front, or a tougher one that the advance enters;
* the interfaces with a toughness, where one lies within an increment ahead: where the front
  lies on an interface (two of its phases within a quarter of an element of the front, ahead
  of it) or meets one straight ahead (the first change of phase along the direction of the
  crack within the increment, refined by bisection; on an interface, along two rays a quarter
  of an element on either side of it, so that a junction ahead is found), the chords of one
  increment from that point to the transitions of the phases on the circle of one increment
  around it, kept where the phases 0.15 increment apart on their two sides (half an element
  on staircase meshes) are those of the interface along them, in the senses within 90° of
  the direction of the crack (and 5°): the crack goes on to the interface and turns along it,
  and follows a curved interface by its chords. A chord along which that pair of phases
  changes, at a junction (a head joint meeting the interface between two layers of a
  brick-and-mortar), stops there, or, within half an increment, the branches of the junction
  are probed in turn; a path that would turn back on itself (a point of it ahead of the plane
  of its new front, whose faces would not be opened) is left out.

The phases at points are those of a morphology given (`Microstructure.phases_at`, or a
function of points) or of the elements of the crack mesh containing
them (the interfaces of the conforming meshes, the staircases of the others). `G(θ)` is that
of the first-order factors of a kink of infinitesimal length (Cotterell & Rice 1980), `k_I(θ)
= cos³(θ/2) K_I - 3 sin(θ/2) cos²(θ/2) K_II` and `k_II(θ) = sin(θ/2) cos²(θ/2) K_I + cos(θ/2)
(1 - 3 sin²(θ/2)) K_II` (the hoop and shear stresses of the asymptotic field on the ray `θ`:
`k_II` vanishes in the direction of Erdogan & Sih, where `k_I` is largest), `G(θ) = (<k_I>² +
k_II²) / E' + K_III² / 2μ` (a closed kink releases nothing of mode I), from the factors of the
interaction integrals: the bulk keeps the driving force of the crack, `G` of the G-θ method
(`J_tip` of an inelastic bulk), and each interface takes it in the proportion of its
first-order `G(θ)` to that of the kink of the bulk, so that the choice between them is that of
the first-order factors and the bulk alone is the growth of section 48 (one toughness for all
the phases without interfaces runs the code of before, the same results to the last digit).
At a fixed load (`propagate_kinked(toughness=)`) the critical load factor of each crack is
`sqrt(Γ / G)` of its advance (small strains); by load steps (`propagate_ductile`) the advance
happens once the largest ratio reaches 1: inside a phase, `J_tip` against the toughness of
the phase at the front. In pure mode I a kink at ±90° releases `G / 4`: a crack normal to the
interface of two alike phases deflects into it when `Γ_i / Γ_b < 1/4` (He & Hutchinson 1989:
0.26 for their kinks, α = β = 0); along an interface parallel to the tension, in pure mode
II, it keeps to it rather than kink back by -70.5° (which releases 4/3 of `G`) while `Γ_i /
Γ_b < 3/4`.

The deflections by 90° showed that the signed distance to a kinked crack gave the points
nearest a kink the side of one of its segments, which holds below 90° only: beyond the end of
a segment slightly tilted before a kink of 90°, the side flipped along the extension of the
segment, a level set that opened a second crack through the body (a crack area of 26.2 for
6.75, the body in two parts, a `G` of -240). The points nearest a kink now take the side of
the sum of the normals of its two segments (the pseudo-normal of Bærentzen & Aanæs 2005), the
same as before below 90°.

Checks on the plate of 16 × 16 × 1 in tension (unit tractions, `E = 1000`, `ν = 0.3`, the edge
crack of 4.5 at mid-height), the same elasticity in all the phases, staircase meshes and the
interfaces of the morphology given:

* He & Hutchinson: the plate in two alike halves, their interface normal to the crack 0.75
  ahead of its tip (increments of 1, elements of 0.5): the directions along the interface at
  ±90°, their `G` 0.245 and 0.255 of that of the bulk (`1/4 ∓ K_II/K_I`, `K_II/K_I = 0.005`;
  0.27 and 0.24 from the staircase of the mesh alone, its chords turned by 2.8° and 2.1°, and
  ±90° on a crack mesh conforming to it); with `Γ_i / Γ_b = 0.15` the crack goes on to the
  interface and turns along it at the critical load 3.80 (4.95 through it), then follows it,
  and with 0.4 it goes through, straight. Trial cracks, the kinks solved on their own meshes
  (elements of 0.25 in a slab of 0.25, the crack ending at the interface): a kink of 0.25 at
  90° has `k_I` and `k_II` of 0.365 and 0.364 times the `K_I` of the crack (0.354 to first
  order), and the energy release rates of the kinks along the interface and through it are in
  the ratios 0.244, 0.228 and 0.200 for kinks of 0.25, 0.5 and 1 (the means of the two senses;
  the first order: 0.247 and 0.253), tending to 1/4 as the kink shortens: a kink of a fifth of
  the crack is less favourable than the first-order factors tell (0.20 instead of 1/4).
* a tough inclusion: a disc of radius 1 centred 2.3 ahead of the tip, four times tougher than
  the matrix (increments of 0.75, elements of 0.5): the critical loads of the three cracks
  4.95, 9.08 and 6.92 against 4.95, 4.54 and 3.46 without it, the advance into the disc
  needing twice the load (`sqrt(4)`): the crack held back where the plate alone grows
  unstably. By load steps of 0.25 (`Γ` = 0.05 and 0.2, elements of 0.75): the advances at 1.25,
  2.0 and 2.0 against 1.25 three times, the crack running through the disc once in it. A
  viscoplastic plate (yield strain 10⁻³, hardening `E/20`, Norton's K = 1 and n = 5) pulled
  by its grips, its crack growing straight by 0.75 once `J_tip` reaches 0.03 in the matrix
  and 0.12 in a disc of the same metal (load steps of 0.5): the advance into the disc at the
  load factor 2.5 (`J_tip` = 0.167) against 1.5 through the plain plate, the first advances
  at 1.0 alike.
* layers of 2 normal to the crack, their interfaces weak (`Γ_i / Γ_b = 0.1`; elements of 0.5,
  increments of 0.75): the crack landing on the first interface turns along it at the
  critical load 2.17 (3.46 through it) and follows it (2.57, 2.24): a path of 3 for an extent
  of 1.5 along x, deflected by 1.5; strong interfaces (1.0) leave it straight (within 0.02).
  On elements of 0.75 the interface lies within the increment one advance earlier: the crack
  goes on to it and turns along it at once.
* a brick-and-mortar of alike bricks (layers of 2 along x, bricks of 3 along y shifted by half
  a brick, in three phases so that all their boundaries are interfaces, of 0.1; elements of
  0.5, increments of 0.6): the crack turns along the first interface between layers, stops at
  a junction (y = 9), goes on to the head joint of the next layer (y = 10.5) and turns into it
  along x (its mode II making that more favourable than straight on), and at the next
  interface between layers (x = 8) turns along it again: a staircase of 6.6 for an extent of
  3.5 along x, deflected by 3.1, the path of nacre's toughening; strong interfaces leave it
  straight (within 0.05). The deflected crack has a third of the `G` of the straight one,
  shielded by its deflection, but its weak interfaces need still less: its critical loads go
  from 2.44 at the deflection to 0.84 to 1.06 along the head joint and beyond, against 3.90
  to 1.61 through the bricks.

In the interface (tab Fracture), the propagation through a morphology takes the toughness of
its phases (in their order; blank: the toughness for all) and of their interfaces (blank: none,
the growth of before); its table gives for each advance the bulk or an interface, what it
meets, its toughness, its ratio `G / Γ` and the critical load (at a fixed load), the values the
advances along interfaces, the deflections and the length of the path against its extent, and
the path figure draws the advances along interfaces and marks the deflections. A laminate of
layers of 1 normal to the crack (a slab of 0.75, elements of 0.6), its interfaces ten times
weaker than its alike phases: the crack turns at once along the first interface, 0.29 ahead
(16 s for two cracks); layers of 1 and 1.5 of toughness 3 and 1 (elements of 0.5), their
interfaces of 0.15: the crack in a tough layer goes on to the interface 0.51 ahead and splits
the laminate along it, 3.75 in five advances, its critical load falling from 1.97 to 0.76. On
the periodic cube of 10 of hard-core spheres above, the defaults run in 82 s with the
toughness of the phases (1 and 4, tough stiff spheres) and of their interfaces (0.2), against
87 s without them on the same machine (its crack meets no sphere in that slab within its six
advances, its critical loads falling from 2.31 to 0.79): the candidates of a crack take a
fraction of a second, its meshing and solution several seconds. The element containing a
point is sought among the elements of the 24 nearest centroids, then of 128 and 512: a crack
along a conforming interface, whose extension MMG cuts along the interface too, leaves flat
elements there whose centroids are far, and the first search alone missed the interface
ahead of the front.

Limits: the integrals are those of the material at the front only beyond `r_in` from the
other materials (a front within an element of an interface takes them in, uncorrected); the
auxiliary fields are those of a crack in a homogeneous body: a crack along an interface
between two materials takes those of the material where most of its front lies (the
oscillating field of an interface crack, Dundurs' α and β, and the factors of He & Hutchinson
for dissimilar materials are not represented: the competition of deflection and penetration
is that of alike materials with the factors of the material at the front); the first-order
kinked factors leave out the finite length of the kink (0.20 instead of 1/4 for a kink of a
fifth of the crack, above) and the T-stress; the interfaces are found in the plane of growth
through the middle of the
front (straight fronts, the path extruded along them); the deflected crack gains no
toughness behind its tip (no bridging, friction or pull-out of the bricks); staircase meshes
coarser than the inclusions may put the front in the wrong phase; conforming meshes need the
level set of a two-phase morphology (others have staircases); the grain boundaries of
polycrystals are still in the domains of their integrals.

Not done: quadratic elements (linear tetrahedra lock under isochoric plastic flow, so that
the plastic fields are too stiff; the interface elements of six nodes match linear faces);
driving forces of MFront laws other than `J_w` (no free energy: no growth by `J_tip`
either, and their work moves as it is); crack meshes conforming to the grain boundaries,
cohesive grain boundaries ahead of a remeshed crack; nonlocal (gradient, micromorphic)
damage and plasticity in these solvers.
