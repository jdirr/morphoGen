# 305. Beams: the stiffness of a cross-section, or of a cell periodic along an axis (`homogenization.beam_sections`)

A beam whose structure repeats along its axis (a strut with notches, a twisted or braided
rod, a sandwich beam, a lattice beam), or is the same in every section (a prismatic beam: its
cross-section), is solved on the cell of one period, its faces along the axis periodic and
its other faces free, as a plate is solved on its cell through its thickness (§122). Along
the axis `a`, its section in the two other axes `y`, `z` (cyclic order), measured from the
reference axis of the beam, the generalized strains of Euler and Bernoulli with Saint-Venant's
torsion, the extension `e`, the twist `k1` and the curvatures `k2`, `k3`, displace the cell by

    u_a = (e + z k2 − y k3) x + w_a,   u_y = −k1 z x + ½ k3 x² + w_y,   u_z = k1 y x − ½ k2 x² + w_z,

`x` along the axis, `w` periodic along it. The strain of the first part is the axial strain
`e + z k2 − y k3` of the theory of beams and the shears `−k1 z / 2`, `k1 y / 2` of a twist; the
fluctuation adds the warping of the sections and their changes in their plane. The resultants
per unit length, `N = <s_aa>`, `M1 = <y s_az − z s_ay>`, `M2 = <z s_aa>`, `M3 = −<y s_aa>`,
are `S (e, k1, k2, k3)`, `S` the 4 x 4 stiffness of the beam (the order of the beam models of
the mechanics of structure genome, Yu et al. 2012), the energy of the unit strains per unit
length. Their strains of the theory of beams, linear in `y` and `z`, are taken at the points
of integration (`∫ ε_i : C : ε_j`, and the loads `∫ Bᵀ C ε_j` of the fluctuations), not
interpolated from the displacements above: those are quadratic in `x` and bilinear in `x` and
`y` or `z`, which 4-node tetrahedra do not hold (on a coarse section interpolating them
doubled `EI`, and the result depended on the thickness of the layer below). A fluctuation
periodic along one axis has four motions of no energy, the three translations and the
rotation about the axis (those about `y` and `z` are not periodic): where the material is
one piece they are held at three degrees of freedom of one node and one of the node farthest
from it in the section, else by a shift of the diagonal. A cross-section (a mesh of the plane)
is the cell of one layer of tetrahedra across it, the nodes of each line along the axis tied
(`prismatic`): the fluctuations of a prismatic beam do not vary along it, and the tied
fluctuations of a layer of 10-node tetrahedra (whose mid-height nodes lie on the lines of
the nodes of the triangles) are those of the 6-node triangles, of 4-node those of the 3-node
ones, exactly; the thickness of the layer does not matter.

**Centres.** The tension centre is where an axial force stretches without bending (the
curvatures of `S⁻¹ (N, 0, z N, −y N)` vanish); about it and its principal axes the bending
stiffness is diagonal. The shear centre is where a shear force bends without twisting: from
the compliance `c` of Timoshenko's beam (below), a force `(Q2, Q3)` at `(ys, zs)`, whose torque
about the reference axis is `ys Q3 − zs Q2`, twists the beam by none when `ys = −c[k1, Q3] /
c[k1, M1]` and `zs = c[k1, Q2] / c[k1, M1]`.

**Transverse shear: Timoshenko's beam.** A moment that varies along the axis, `M(x) = M + R x`,
carries the shear forces `Q3 = M2'`, `Q2 = −M3'`. Let `σ^i` be the stress of the unit resultant
`i` of Euler and Bernoulli (`N`, `M1`, `M2`, `M3`: the strains `S⁻¹ e_i`), and `W^k` the
fluctuation of the unit moment `k`. Scaled by the moment along the beam, the state of `M + R
x` is out of equilibrium: its stress `σ^k` varies along the axis, a body force `R σ^k·e_a`,
and the fluctuation, scaled by a varying quantity, adds the strain `R sym(W^k ⊗ e_a)` (the
strains of the theory of beams do not: they are those of the curvature at `x`, exactly). The
cell solves, for each unit gradient, the periodic fluctuation `V` with

    ∫ ε(v) : C : (ε(V) + sym(W ⊗ e_a)) = ∫ v · σ^k e_a,

its motions of no energy held. The second term, the prestrain of the fluctuation, carries
Poisson's effect: it vanishes for Poisson's ratio zero, and without it the shear stiffness of
every rectangle would be that of Zhuravskii's parabola; with it the cell gives the energy of
Saint-Venant's flexure, whose anticlastic bending stiffens less a wide section. The stress of
a gradient, `σ^R = C : (ε(V) + sym(W ⊗ e_a))`, carries its shear force and a torque about the
reference axis, and, in an anisotropic section, an axial force and moments of its own
(`r`, 2 x 4). Under the resultants `F = (N, Q2, Q3, M1, M2, M3)` the stress of the cell is
`Σ R_k σ^R_k + Σ X_i σ^i`, the gradients `R = (Q3, −Q2)` and the states of Euler and
Bernoulli carrying the rest, `X = (N, M1, M2, M3) − rᵀ R`; its energy per unit length,

    ½ Xᵀ S⁻¹ X + Xᵀ B R + ½ Rᵀ G R,

`G` the energy of the gradients (2 x 2) and `B_ik = ∫ σ^i : sym(W^k ⊗ e_a) / L` the energy that
the two kinds of states share (4 x 2: zero for a section symmetric about its two axes, the
couplings of the shear forces with the extension, the twist and the bending of an
anisotropic one), is the compliance of Timoshenko's beam, whose inverse is its stiffness,
6 x 6 in `(e, g12, g13, k1, k2, k3)`. A motion of no energy of the fluctuation `W` adds to
`σ^R` the stress of a state of Euler and Bernoulli (a translation along the axis, an
extension; a rotation about it, a twist; one across it, none), which `X` takes back: the
compliance does not depend on how they are held, nor does the shear centre taken from it
(the torque of `σ^R` alone does). The energy of the prestrain of a quadratic `W` (10-node
tetrahedra) is of degree 4: a rule of 14 points exact to degree 5 integrates it. On the
sections of OpenSG's test suite and on sections that morphoGen writes, the 6 x 6 is OpenSG's
(§307): the generalized Timoshenko model of the mechanics of structure genome, whose shear
coefficients are those of the energy (Renton's).

**Heat and mass.** A change of temperature adds the resultants of the beam held straight,
`−(w_i.f + ∫ ε_i : C : α) / L` (Levin's formula, `f` the forces of the thermal stress, `w_i`
and `ε_i` the fluctuation and the strains of the theory of beams of the unit strain `i`); the
free beam stretches, twists and bends by `−S⁻¹` of them. The
mass per unit length, its centre and its inertia about the reference axis come from the
densities of the materials (6 x 6).

**Checked** (`tests/test_beam_sections.py`, 10-node tetrahedra):

* A homogeneous rectangle 1 x 2 (Poisson's ratio 0): `EA`, `EI2`, `EI3` exact to 10⁻¹², `GJ`
  within 0.03 % of Saint-Venant's series (45.748 against 45.736), no coupling (10⁻¹³ of the
  diagonal), both centres at its middle, the shear coefficients 0.8334 and 0.8333 (5/6, the
  parabola), the stiffness from the energies that from the resultants to 10⁻⁹, the mass and
  inertia exact.
* The same with Poisson's ratio 0.3: `EI` still exact; the shear coefficients 0.7845 across
  the wide side and 0.8329 across the narrow one (Saint-Venant's anticlastic flexure); the cell
  in space and its cross-section within 0.2 %.
* A disc of 12 rings: `EA` and `EI` those of its polygon to 10⁻⁹; the shear coefficient against
  the energy of Saint-Venant's flexure of the circle (Timoshenko & Goodier 1970, §122:
  `τ_xz ∝ R² − z² − (1 − 2ν)/(3 + 2ν) y²`, `τ_xy ∝ −(1 + 2ν)/(3 + 2ν) 2 y z`), integrated in closed
  form, `k = 6 (1 + ν)² / (7 + 14ν + 8ν²)` (Renton's definition, by the energy): 0.85714,
  0.85067, 0.84551 for ν = 0, 0.3, 0.45 over the polygon's area, to 10⁻⁵. The cross energy of
  the moments and their gradients vanishes there. Other definitions of the shear coefficient
  differ once ν is not zero: Cowper's (0.886 at ν = 0.3), and Hutchinson's, `6 (1 + ν)² / (7 +
  12ν + 4ν²)` (0.925), which takes the rotation of the section from the elasticity solution.
* A thin circular tube (`t = R / 20`): the shear coefficient 0.5005 (thin tubes: 1/2), `GJ` the
  polar moment of the annulus to 10⁻¹⁴. A channel of thin walls (`h = 2`, `b = 1`, `t = 0.04`):
  its tension centre at its centroid, its shear centre 0.3744 from the middle of its web,
  outside it, against `3 b² / (6 b + h) = 0.375` of thin walls.
* A bimetallic strip (two layers, moduli 100 and 300, expansions 2 and 1 x 10⁻⁵, Poisson's
  ratio 0): `EA`, the tension centre and `EI` about it exact, the curvature of the free strip
  heated that of Timoshenko (1925) to 10⁻⁸.
* Linear elements: a rectangle of 12 3-node triangles (Poisson's ratio 0) has `EA` and `EI`
  exact to 10⁻¹²; with Poisson's ratio 0.3, its 6 x 6, and that of 6-node triangles, the same
  for layers of thickness 0.05 and 0.8 to 10⁻⁹, the tied fluctuations constant along the axis.
* Against OpenSG 2.4.0 on the same triangles (§307): a fibre of an orthotropic ply whose
  crystal is turned out of the plane, in a matrix (72 3- or 6-node triangles), its 6 x 6 to
  1.1 x 10⁻⁸ and 1.4 x 10⁻⁸ of OpenSG's measure, with the couplings of the shear forces with the
  extension and with each other (whose energy `B` carries) and the axial thermal force to
  10⁻⁷; under a shear force alone its fields carry no axial force. The disc of 12 rings and the
  rectangle 1 x 2 of 6-node triangles give OpenSG's shear coefficients (0.85714 and 0.85067
  for the disc at ν = 0 and 0.3, 0.78445 and 0.83294 for the rectangle at ν = 0.3) to 10⁻⁷.

References: Yu et al. 2012; Cowper 1966; Timoshenko & Goodier 1970; Timoshenko 1925; Lebée &
Sab 2011.
