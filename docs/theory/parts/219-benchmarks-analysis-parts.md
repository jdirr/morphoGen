# 219. Benchmarks of the analysis of parts: NAFEMS LE1 and LE10, Cook's membrane (`structures.verification`)

§200 and §201 check the analysis of parts against exact solutions and beam theories. Three
benchmarks of the literature add a stress concentration on a curved edge, a thick plate in
bending and a tapered panel in shear, their reference values computed by others on fine
meshes. Each part is built by the OpenCascade kernel of gmsh, written as a STEP file
(metres for the NAFEMS parts, millimetres for Cook's), meshed by `mesh_cad` with 10-node
tetrahedra whose middle nodes lie on the curved faces, and solved by `analyze`; the
stresses are those at the nodes, as CalculiX gives them (§208).

**LE1, the elliptic membrane** (NAFEMS 1990). The quarter `x, y ≥ 0` of the ring between
the ellipses `(x/2)² + y² = 1` and `(x/3.25)² + (y/2.75)² = 1` (metres), 0.1 thick, of
steel (`E` = 210 GPa, `ν` = 0.3), a normal traction of 10 MPa pulling its outer edge, its
straight edges held across them (planes of symmetry): `σyy` at D (2, 0) is 92.7 MPa in
plane stress. The whole ring is doubly connected, its tractions are given on all its
boundary, and their resultant vanishes on each of its contours (the inner one free, the
outer one under a uniform normal traction): its stresses then depend on no elastic
constant (Michell 1899). Plane strain is plane stress with the constants `E/(1 − ν²)` and
`ν/(1 − ν)`, so that the stresses of the two coincide here. The plate is computed with `uz
= 0` on both faces, an exact plane strain on any mesh, and `σyy` is the mean of the
stresses at the nodes of the edge `x = 2, y = 0`, which differ by less than 0.2 % across
the thickness. The plate free across its thickness, its half held on its mid-plane, checks
the argument: 92.70 MPa at its mid-plane, 92.26 MPa at its faces, 92.62 MPa through its
thickness, against 92.60 MPa in plane strain with the same elements. The mesh refines
along the curved edges (200 elements per turn: 1.6 cm at D, where the radius of curvature
of the inner ellipse is 0.5 m).

**LE10, the thick plate under pressure** (NAFEMS 1990). The same quarter of ring, 0.6 m
thick (`−0.3 ≤ z ≤ 0.3`), a pressure of 1 MPa on its upper face, its faces `x = 0` and `y
= 0` held across them, its outer face held in x and y, and in z along its middle line
only, where the plane `z = 0` meets it: `σyy` at D (2, 0, 0.3) is −5.38 MPa. The `line` of
a selection holds that line: the nodes of the faces selected that lie on a plane (and in a
box). The part is made of two solids split along `z = 0`, which share their face and are
meshed together, so that its outer face has an edge there, with its nodes: 97 on the
default mesh, their middle nodes on the ellipse of the CAD geometry. Held in z on the whole
outer face instead, the plate is stiffer and gives −5.22 MPa at D (−2.9 %): the line is
part of the benchmark.

**Cook's membrane** (Cook 1974). The tapered panel of corners (0, 0), (48, 44), (48, 60)
and (0, 44), clamped on its left edge, a total vertical force 1 spread uniformly over its
right edge, `E` = 1, `ν` = 1/3, in plane stress: the vertical displacement of the middle
of the loaded edge, (48, 52), is 23.96. The panel, 1 thick, is computed as its half: held
along z on its mid-plane (a plane of symmetry) and in its plane on its left face, its
faces free. This generalized plane stress tends to plane stress as the panel thins, its
thickness here a sixteenth of the loaded edge. The loaded edge is split at its middle, so
that a line of nodes crosses the thickness there, and the value is their mean vertical
displacement. The upper corner (48, 60) rises more: 25.09 on the default mesh, 25.15 at
twice its fineness; the two points are easily confused, and 23.96 is the middle's.

**Solution verification** (Roache 1994; Celik et al. 2008). On three meshes of
representative sizes `h₁ < h₂ < h₃` (the cube root of the volume per element), the values
`φ₁, φ₂, φ₃` give the observed order of convergence `p`, the fixed point of

$$p = \frac{\left|\ln\left|\varepsilon_{32}/\varepsilon_{21}\right| + \ln\dfrac{r_{21}^p -
s}{r_{32}^p - s}\right|}{\ln r_{21}},$$

with `r₂₁ = h₂/h₁`, `r₃₂ = h₃/h₂`, `ε₂₁ = φ₂ − φ₁`, `ε₃₂ = φ₃ − φ₂` and `s` the sign of
`ε₃₂/ε₂₁` (negative when the values oscillate); the extrapolated value `(r₂₁ᵖ φ₁ −
φ₂)/(r₂₁ᵖ − 1)`, and the grid convergence index of the finest mesh

$$\mathrm{GCI} = F_s\,\frac{\left|\varepsilon_{21}/\varphi_1\right|}{r_{21}^p - 1},\qquad
F_s = 1.25,$$

the band of relative error that holds the exact value. `convergence` refines a mesh by the
factors 1, 1.5 and 2.25: its largest element divided by them, its elements per turn of a
curved face multiplied.

**Observed** (`morphogen verify --convergence`; 4 vCPUs):

| Case | Default mesh | Value | Error | Meshes ×1.5, ×2.25 | Order | Extrapolated | GCI |
|---|---|---|---|---|---|---|---|
| LE1 | 18 000 nodes, 2.5 s | 92.600 MPa | −0.11 % | 92.634, 92.648 | 3.0 | 92.656 MPa (−0.05 %) | 0.01 % |
| LE10 | 31 000 nodes, 4.6 s | −5.3776 MPa | −0.04 % | −5.361, −5.355 (×2) | — | — | — |
| Cook | 6 500 nodes, 0.8 s | 23.960 | 0.00 % | 23.963, 23.966 | 1.2 | 23.973 (+0.05 %) | 0.04 % |
| LE1, gmsh 5 | 16 300 nodes, 1.6 s | 92.617 MPa | −0.09 % | 92.644, 92.651 | 4.6 | 92.652 MPa (−0.05 %) | 0.002 % |
| LE10, gmsh 5 | 25 900 nodes, 3.4 s | −5.3680 MPa | −0.22 % | −5.375, −5.361 (×2) | — | — | — |
| Cook, gmsh 5 | 5 600 nodes, 0.5 s | 23.959 | −0.004 % | 23.962, 23.964 | 1.7 | 23.968 (+0.03 %) | 0.02 % |

The first three rows are those of gmsh 4.15, the last three of gmsh 5.0, whose meshes of
the same sizes have fewer nodes (§200); both converge to the same values.
LE1 converges from below at the order 3, to 0.05 % of a reference given to three digits.
Cook's membrane converges at the order 1.2 only: the upper corner of its clamped edge,
where the free upper edge meets it at 108°, is singular, which limits the order; the
extrapolated value lies 0.05 % above the reference. The stress of LE10 at D, a corner of
the part where the pressure meets a free face, is recovered at a node shared by few
elements: it moves by a few tenths of a percent from one mesh to the next (−5.348 MPa at
51 000 nodes, −5.361 MPa at 82 000, −5.355 MPa at 177 000) and settles 0.4 % below the
magnitude of the reference, within its tolerance of 1 % on every mesh. 4-node tetrahedra,
too stiff in bending, give 23.71 for Cook's membrane at the default size (−1.0 %).

**Checked** (`tests/test_structures_verification.py`): the three cases within their
tolerances (1 %, 1 % and 0.5 %) on their default meshes, the stress of LE1 the same across
the thickness within 0.5 % and `σxx` at its free edge nil within 0.2 % of `σyy`; LE1 and
Cook's membrane converging monotonically from below, their extrapolated values within
0.1 % of the references and their indices below 0.2 % (slow); LE10 within 1 % on two finer
meshes, their values within 0.5 % of each other (slow); Richardson's extrapolation of the
values `φ₀ + c hᵖ` on meshes of different ratios exact (its order, value and index), in
any order, from above and from below, oscillating values flagged, equal ones giving no
order; the nodes of an edge of a box selected by a plane and by a flat box alike, a line
selecting no face, a line of no node or an empty one refused, no line for a load, the
middle line of LE10 on its ellipse from one axis to the other; `morphogen verify` and its
exit status (1 for 4-node tetrahedra on Cook's membrane).
