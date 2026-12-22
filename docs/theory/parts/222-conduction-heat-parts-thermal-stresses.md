# 222. The conduction of heat in parts and their thermal stresses (`structures.thermal`, `structures.material`, `structures.problem`)

§201 computes a part with the effective stiffness of its cell. The same cell gives the
properties of the heat: its conductivity, its expansion and its heat capacity, so that the
part conducts heat with the homogenized behaviour too, and its temperature strains it.

**The thermal properties of a cell.** The effective conductivity `K*` is that of the
periodic problem of transport on the cell (§59): the mean flux under a unit mean
gradient, for each of three directions. The expansion `A*` is the macroscopic strain of
the cell heated by one degree under no macroscopic stress (§26): the problem of the
eigenstrain `α ΔT` of each phase, solved once, gives `A*` and the stresses `σ_T(x)` that
the heating causes in the cell; `A*` obeys Levin's relation (Levin 1967). A cell of one
solid and void expands as its solid, `A* = α`, without stress: the uniform strain `α ΔT`
is compatible and loads no wall. The heat capacity per unit volume is exact, the heat
stored being additive: `(ρc)* = Σ_p φ_p ρ_p c_p` over the phases of fractions `φ_p`. In
the part, the axes of the cell turned by `g` (from the axes of the part to those of the
cell), the tensors of the second order turn as `K = gᵀ K* g` and `A = gᵀ A* g`. Under a
macroscopic strain `E` and a change of temperature `ΔT`, the cell is the superposition of
its heated state, of strain `A ΔT`, and of the mechanical strain `E − A ΔT` that remains:

$$\sigma(x) = \sum_J \left(E - A\,\Delta T\right)_J \sigma_J(x) + \Delta T\,\sigma_T(x),$$

with `σ_J` the stresses of its six unit strains; the local stresses of the most loaded
points (§201) take the change of temperature of their element.

**Conduction.** The temperature `T` of the part obeys `ρc Ṫ = ∇·(K ∇T) + s`, with
`T = T_D` held on some faces, lines or points, a flux `q` entering through others, and on
others an exchange with a fluid at `T∞`, of coefficient `h`: the heat `h (T∞ − T)`
entering per unit area. With the shape functions `N` of the tetrahedra (4 or 10 nodes),

$$\mathbf{C}\,\dot{\mathbf{T}} + (\mathbf{K} + \mathbf{H})\,\mathbf{T} = \mathbf{f}(t),
\quad \mathbf{K} = \int \nabla N^\mathsf{T} K\,\nabla N\,dV,\ \mathbf{H} = \int h\,N^\mathsf{T}
N\,dA,\ \mathbf{C} = \int \rho c\,N^\mathsf{T} N\,dV,$$

`f = ∫ q N dA + ∫ h T∞ N dA + ∫ s N dV`; a total power `P` spread over faces of area `S`
enters as the flux `P/S`. The capacity matrix is consistent, integrated by the rule of 27
points of degree 5 (exact for the products of quadratic functions on straight elements),
with the Jacobian of curved elements at each point. The steady state solves `(K + H) T =
f`, the held temperatures eliminated; the transient, from an initial temperature, the
θ-method (Crank and Nicolson 1947 for `θ = 1/2`, of the second order; `θ = 1`, the
implicit Euler, of the first order and damping),

$$\left(\frac{\mathbf{C}}{\Delta t} + \theta(\mathbf{K} + \mathbf{H})\right)\mathbf{T}^{1} =
\left(\frac{\mathbf{C}}{\Delta t} - (1 - \theta)(\mathbf{K} + \mathbf{H})\right)\mathbf{T}^{0} +
\theta\,\mathbf{f}^{1} + (1 - \theta)\,\mathbf{f}^{0},$$

`θ` between 1/2 and 1 (unconditionally stable); its matrix factorized once, again at each
step when a coefficient of exchange varies in time. The values of the conditions are
numbers, functions of the time or tables interpolated linearly, held beyond their ends.
The consistent capacity and the quadratic elements do not keep the discrete maximum
principle: ahead of a front the temperature dips slightly below its initial value (by
10⁻³ °C at C after 1 s in T3 below), and Crank–Nicolson, which does not damp the
highest modes, keeps such ripples longer than the implicit Euler.

**The balance of the heat.** The constant temperatures conduct no heat, `1ᵀK = 0`: the sum
of the rows of the equation of a step is its balance. The heat entering over the step
through each condition is its `θ`-weighted integral (of the flux, the power, the source,
or the exchange `∫ h (T∞ − T) dA`), and through the held temperatures the sum of the
residuals of their rows; their sum is the heat stored, `1ᵀC (T¹ − T⁰)/Δt`, and
vanishes in a steady state. The two sides agree to the round-off at every step, which
checks the assembly of the loads and of the exchanges, not the discretization.

**Thermal strains.** The temperature of a conduction (or a number, a value per node, a
function of the positions) strains the part from the reference temperature `T_ref` at
which it is free of stress: `σ = C (ε − A ΔT)`, `ΔT = T − T_ref` interpolated by the shape
functions at the points of integration. The stationary point of `½ ∫ (ε − A ΔT) : C : (ε −
A ΔT) dV − W` gives the loads `∫ Bᵀ C A ΔT dV` beside the mechanical ones, the stresses,
reactions and strain energy being those of the strain that remains; the compliance is the
work of the mechanical loads. The stresses at the nodes are those of the elements, less
`C A ΔT` at their points, extrapolated and averaged. A temperature linear in the positions
gives a compatible thermal strain (`ε = A ΔT` with `ΔT` linear: `∇∇ΔT = 0`), which
quadratic displacements represent exactly: a free part stays free of stress on any mesh
of 10-node tetrahedra. The deck of Abaqus and CalculiX (§208) writes `*EXPANSION,
ZERO=T_ref` (`TYPE=ANISO` and `α₁₁, α₂₂, α₃₃, α₁₂, α₁₃, α₂₃` in the axes of the part
when it is not isotropic), the initial temperature `T_ref` of all the nodes and the
temperature of each node in the step: the thermal strain `α (T − T_ref)` of morphoGen.
Code_Aster's file holds no temperature, and a part under one is refused there.

**T3, transient conduction in a bar** (NAFEMS 1990). A bar 0.1 m long (`k` = 35 W/(m K),
`ρ` = 7200 kg/m³, `c` = 440.5 J/(kg K)) at 0 °C, its end `x = 0` held at 0 °C and its end
`x = 0.1` at `100 sin(πt/40)` °C, its sides insulated: the temperature at C (0.08 m) at
32 s is 36.60 °C. The bar is computed in three dimensions, 1 cm square, by Crank–Nicolson
in 128 steps on elements of 5 mm, the steps refined with the elements. A fine computation
along the bar (800 linear elements, 12 800 steps of Crank–Nicolson) gives 36.6032 °C.

**T4, a plate held and cooled** (NAFEMS 1990). The plate 0.6 m × 1.0 m (`k` = 52 W/(m K))
at 100 °C on its edge `y = 0`, insulated on `x = 0`, exchanging heat with air at 0 °C
(`h` = 750 W/(m² K)) on `x = 0.6` and `y = 1.0`: the temperature at E (0.6, 0.2) is
18.25 °C. The plate is a slab 5 cm thick, its faces insulated, so that its temperature
is that of the plane; the value is the mean of three points across it at E. The corner
(0.6, 0), where the held edge meets a cooled one, is singular.

**The thick hollow sphere under a radial flow of heat** (Timoshenko and Goodier 1970,
§152). Its radii `a` = 1 m and `b` = 2 m, its inner face held at 100 °C and its outer one
at 0 °C (`k` = 50 W/(m K)): the steady temperature `T = 100 (2/r − 1)` and the heat
`4π k a b (T_a − T_b)/(b − a)`. With `E` = 200 GPa, `ν` = 0.3, `α` = 10⁻⁵ /K and the
sphere free of stress at 0 °C, the hoop stress is

$$\sigma_t = \frac{\alpha E}{1 - \nu}\left(\frac{2r^3 + a^3}{(b^3 - a^3)\,r^3}\int_a^b T r^2\,dr
+ \frac{1}{r^3}\int_a^r T r^2\,dr - T\right),$$

−204.08 MPa at `r = a` (`(2/0.7)(200/7 − 100)`) and 81.63 MPa at `r = b`. The octant is
computed, its three planes of symmetry held across; the conduction gives its temperature,
which strains it; the hoop stress is the mean, over the nodes of the inner face, of half
the trace of their stresses less the radial one (`σ_t = (tr σ − σ_r)/2`).

**LE11, a solid of revolution under a temperature** (NAFEMS 1990). The solid of revolution
about the z axis whose profile in the half-plane `(r, z)` runs from A (1, 0) along its base
to B (1.4, 0), along the sphere of radius 1.4 about the origin to D (1.2124, 0.7), along a
taper to G (1, 1.39), up the cylinder `r = 1` to I (1, 1.79), along its top to H (0.7071,
1.79), down the cylinder `r = 1/√2` to E (0.7071, 0.7071) and along the sphere of radius 1
back to A (metres), of steel (`E` = 210 GPa, `ν` = 0.3, `α` = 2.3·10⁻⁴ /°C), heated from
0 °C to `T = r + z` and held along z on its base and its top: `σzz` at A is −105 MPa. Its
quarter is computed, its planes of symmetry held across, its STEP file the profile turned
about the axis by OpenCascade; `σzz` is the mean over the nodes of the circle
`r = 1, z = 0`, which bears the same stress all along. A lies on the free inner sphere,
whose normal is radial there, so that `σrr = 0` at A checks the stresses recovered at the
nodes. The value of NAFEMS is itself computed. An axisymmetric computation of 6-node
triangles graded towards A (a program apart, which gives the plane-strain stresses of a
hollow cylinder under `T = r` to 10⁻⁵) converges to −105.67 MPa: −105.638, −105.664 and
−105.668 MPa as the triangles at A shrink from 10⁻³ to 2·10⁻⁴ and 5·10⁻⁵ m, 0.64 % beyond
the reference.

**T1, a membrane with a hot spot** (NAFEMS 1990). A square plate 20 mm wide (`E` =
100 GPa, `ν` = 0.3) in plane stress, its hot spot the disk of radius `a` = 1 mm at its
centre, whose free thermal strain is `αT = 10⁻³`, the rest of the plate none: `σyy` at D
(1, 0) just outside the hot spot is 50 MPa. In a disk of radius `R`, free at its rim, the
hot spot bears the uniform `σrr = σθθ = −(EαT/2)(1 − a²/R²)` and, outside,

$$\sigma_{rr} = \frac{E\alpha T}{2}\,a^2\left(\frac{1}{R^2} - \frac{1}{r^2}\right),\quad
\sigma_{\theta\theta} = \frac{E\alpha T}{2}\,a^2\left(\frac{1}{R^2} + \frac{1}{r^2}\right),
\quad u_r(R) = \alpha T\,\frac{a^2}{R};$$

`σθθ(a⁺) = (EαT/2)(1 + a²/R²)`, 50 MPa in an infinite plate. Whatever the plate, `σrr` is
continuous across the edge of the hot spot and `σθθ` jumps by `EαT`, its tangential strain
being continuous. A solid computes plane stress as plane strain: plane strain is plane
stress with the constants `E/(1 − ν²)`, `ν/(1 − ν)` and `(1 + ν) α`, so that

$$\nu^* = \frac{\nu}{1 + \nu},\qquad E^* = E\,(1 - \nu^{*2}),\qquad
\alpha^* = \frac{\alpha}{1 + \nu^*}$$

(`plane_strain_constants`) give in plane strain the displacements and the stresses in the
plane of the plane stress of `E`, `ν` and `α`, and across it
`σzz = ν*(σxx + σyy) − E*α*ΔT`. The quarter of the plate, 1 mm thick, is held along z on
both its faces (an exact plane strain) and across its edges on the axes. The hot spot and
the rest of the plate are two solids that share their face, the hot spot alone expanding
under a uniform change of temperature of 1, so that the thermal strain jumps across its
edge (a temperature at the nodes, interpolated in the elements, would spread the jump over
one element). The stresses at the nodes of D, averaged over all their elements, mix the
two sides of the jump of `σyy`; averaged over the elements of the plate alone, as Abaqus
and CalculiX average within a section (`StructuralResult.nodal_stresses(solids=...)`),
they give the stress outside, and over those of the hot spot the stress inside.

**Observed** (`morphogen verify le11 t1 t3 t4 sphere --convergence`; 4 vCPUs):

| Case | Default mesh | Value | Error | Meshes ×1.5, ×2.25 | Order | Extrapolated | GCI |
|---|---|---|---|---|---|---|---|
| LE11 | 39 000 nodes, 7.5 s | −104.38 MPa | +0.59 % | −104.74, −105.13 | — | — (−105.67 MPa axisymmetric) | — |
| T1 | 13 000 nodes, 1.6 s | 50.329 MPa | +0.66 % | 50.395, 50.431 | 1.8 | 50.475 MPa (+0.95 %) | 0.11 % |
| T3 | 1 500 nodes, 128 steps, 0.6 s | 36.640 °C | +0.11 % | 36.608, 36.603 | 5.9 | 36.6026 °C (+0.007 %) | 0.002 % |
| T4 | 4 600 nodes, 0.3 s | 18.258 °C | +0.04 % | 18.2544, 18.2543 | — | — | — |
| Sphere | 9 500 nodes, 1.4 s | −203.96 MPa | −0.06 % | −204.01, −204.06 | 0.55 | −204.24 MPa | 0.11 % |
| LE11, gmsh 5 | 33 700 nodes, 4.1 s | −104.86 MPa | +0.13 % | −105.19, −105.36 | 2.0 | −105.51 MPa (−0.48 %) | 0.18 % |
| T1, gmsh 5 | 11 200 nodes, 1.2 s | 50.534 MPa | +1.07 % | 50.489, 50.467 | 2.3 | 50.449 MPa (+0.90 %) | 0.04 % |
| T3, gmsh 5 | 1 000 nodes, 128 steps, 0.2 s | 36.589 °C | −0.03 % | 36.602, 36.603 | 7.2 | 36.6029 °C (+0.008 %) | 0.0002 % |
| T4, gmsh 5 | 4 000 nodes, 0.3 s | 18.260 °C | +0.06 % | 18.2542, 18.2547 | — | — | — |
| Sphere, gmsh 5 | 8 200 nodes, 1.0 s | −203.88 MPa | −0.10 % | −204.02, −204.06 | 3.4 | −204.072 MPa (−0.005 %) | 0.01 % |

The first five rows are those of gmsh 4.15, the last five of gmsh 5.0, whose meshes of the
same sizes have fewer nodes (§200). On the meshes of gmsh 5 the cases converge to the
values found with gmsh 4, at clearer orders: LE11 at the order 2.0 to −105.51 MPa, 0.16 %
short of the axisymmetric value (on the default mesh `σzz` spreads over 1.9 % along the
circle of A, and the radial stress at A is 0.2 % of the reference, against 0.01 % with
gmsh 4); T1 from above at the order 2.3 to 50.449 MPa, 0.05 % below the extrapolation of
gmsh 4; T3 from below; T4 within 4·10⁻⁴ °C of the value of gmsh 4; the sphere at the order
3.4 to within 0.005 % of its closed form. The rest of this paragraph is about the meshes of
gmsh 4.15.
LE11 and T1 were timed with other jobs sharing the machine. LE11 converges slowly. Its
values fall by 0.36 and then 0.38 MPa from one mesh to the next (39 000, 112 000 and
347 000 nodes), so that the three meshes give no order of convergence (the observed
order is near 0 and the extrapolation meaningless); they lie 1.29, 0.93 and 0.54 MPa
short of the axisymmetric −105.67 MPa, an order near 1, with a noise of a few tenths of
MPa from one mesh to another (on the default mesh, `σzz` spreads over 1.3 % along the
circle of A). Its tolerance is 2 %: the default mesh lies 0.59 % short of the reference
and the converged value 0.64 % beyond it, and published results of 20-node bricks reach
−103.3 MPa (+1.6 %) on a fine mesh. T1 converges from below at the order 1.8 to
50.475 MPa, 0.95 % above the hoop stress of the infinite plate, between those of the
disks inscribed in the plate and around it (radii 10 and 14.1 mm: 50.50 and 50.25 MPa);
its tolerance, 1.5 %, keeps a margin above the value of the finite plate. Averaged over
all the elements of its nodes, the stress at D would be 0.93 MPa.
T3 converges fast, its steps and elements refined together, to within 0.002 % of the fine
computation along the bar: the observed order mixes the two. The two finer meshes of T4
agree within 2·10⁻⁵ °C, 0.02 % above the value of the benchmark, given to four digits:
the order of three values whose last two are equal means nothing. The hoop stress of the
sphere approaches its closed form from above, its error falling by 1.7 then 2.6 from one
mesh to the next (the orders 1.3 and 2.4): not yet in the asymptotic range, where the
extrapolation from the values alone (order 0.55) overshoots by 0.08 %; the error of the
finest mesh (0.013 %) lies within its index. The heat through the sphere is within
0.003 % of its closed form, the hoop stress of its outer face within 0.13 %.

**Checked** (`tests/test_structures_thermal.py`, `tests/test_structures_verification.py`):
a gyroid sheet of one solid expanding as its solid, its stresses of heating below 10⁻⁴
of `Eα`, its local stresses under a free expansion nil, its conductivity isotropic
between `0.3 φ k` and the bound of Voigt `φ k`, its heat capacity `φ ρc` of the library;
a capacity given, by phase or for the solid; expansions and conductivities given by a
number, three principal values or a tensor, turned with the cell (their engineering
shears), refused when not symmetric or not positive; those of a material of morphoGen. A
bar held at two temperatures linear to 10⁻⁹, its gradient, flux and flows exact; in series
with an exchange with a fluid, its flow `ΔT/(L/k + 1/h)` and the temperature of its cooled
end exact; a flux, a total power, a source and an exchange whose flows balance to 10⁻⁹. A
transient with a held temperature ramped by a table, an exchange with a fluid warming in
time and a source, for `θ` = 1/2 and 1: the times kept, the balance of every step to
10⁻⁹ of the heat stored, the temperatures between the times kept interpolated; a long
transient reaching the steady state to 10⁻⁶; the capacity matrix symmetric, its sum the
heat capacity of the part. A block free under a temperature linear in the positions free
of stress and reaction to 10⁻⁸ of `EαΔT`; under a quadratic one strained; held along x at
both ends and heated by 50 degrees, `σxx = −EαΔT` to 10⁻⁷, the reactions and the strain
energy exact; the temperature of a conduction carried to the analysis. The files for
ParaView of a transient (one per time kept and their collection), the expansions, initial
and nodal temperatures of the deck of Abaqus and CalculiX (anisotropic ones too), Code_Aster
refusing a temperature. A configuration that conducts heat in a transient and strains the
part, its flows summing to the heat stored; one that only conducts; the reference
temperature asked when a steady temperature strains the part. T3, T4 and the sphere within
their tolerances (1 %), their balances to the round-off, the temperature at C rising from
rest, the heat of T4 entering through the held edge and leaving through the cooled ones,
its temperature at E the same across the slab within 0.05 °C, the heat through the sphere
within 10⁻⁴ and the hoop stress of its outer face within 0.5 % of their closed forms. LE11
and T1 within their tolerances (2 % and 1.5 %): the radial stress at A nil within 0.5 % of
the reference, `σzz` the same along the circle of A within 3 %; across the edge of the hot
spot of T1, `σyy` jumping by `EαT` within 0.5 % and `σxx` continuous within 0.5 %, the
stress inside `−EαT/2` within 1.5 %, the mean over all the elements between the two sides,
`σyy` the same across the thickness within 2 % and at D′ (0, 1) within 0.5 %, and above the
infinite plate, within 0.5 % of the value its meshes converge to (50.46 MPa). These bounds
hold on the meshes of gmsh 4 and of gmsh 5. The volume of LE11 that of its profile turned
about the axis to 10⁻⁹, its faces two spheres, a cone, two cylinders and four planes; the
two solids of T1 of the volumes of the hot spot and of the rest, a product of the STEP file
for each, named after it. Two blocks of different moduli pulled
along the face they share: the stresses at the nodes averaged within each one its own to
10⁻⁹, NaN elsewhere, the default mixing them on the face, a choice by name, each choice
computed once, unknown solids refused. A block in plane strain with `E*`, `ν*` and `α*`,
stretched and heated: the stresses and displacements of the plane stress of `E`, `ν` and
`α` to 10⁻⁹; a disk of radius 2 with a hot spot of radius 1, computed so: its stresses at
the edge of the hot spot and at the rim within 0.5 %, and the radial displacement of the
rim within 0.1 %, of the closed form.
