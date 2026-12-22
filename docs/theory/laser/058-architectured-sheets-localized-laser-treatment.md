# 58. Architectured sheets by localized laser treatment (`laser`)

The simulation and the optimization of steel sheets
architectured by a laser path (Wang 2022; ANR SCOLASTIC). Its choices, its checks, its
use and its references are in [laser.md](../../laser.md). Units: mm, s, °C, W, MPa; the
thermal properties in SI.

**Moving beams** (`heat`). A source of energy `dE` on the face `z = 0` of a plate
`0 ≤ z ≤ h` gives after a delay `τ` the rise `dE/ρc G(x, y; τ) Z(z; τ) e^{−βτ}`: a
Gaussian beam of 1/e² radius `w` (`s0 = w/2`) `G = exp(−r²/2s²)/(2πs²)`, `s² = s0² +
2aτ`; a top hat of half sizes `bx`, `by` the product of `(erf((x + b)/√(4aτ)) −
erf((x − b)/√(4aτ)))/(4b)`; adiabatic faces by images, `Z = Σ_m 2 g(z − 2mh)`, `g` the
1D heat kernel (the cosine series `(1/h)(1 + 2 Σ e^{−n²π²aτ/h²} cos(nπz/h))` for
`aτ/h² ≥ 0.2`); a beam on the lower face `Z(h − z)`; the losses of both faces `h_f(T −
T0)` (convection and linearized radiation) as `β = 2h_f/(ρch)`. The quasi-steady field
of a beam moving at `v` along x is `T − T0 = P/ρc ∫ G(ξ + vτ, y; τ) Z(z; τ) e^{−βτ}
dτ`, integrated on a logarithmic grid of `τ` (trapezoids in `ln τ`); on a grid of
points the plane kernel is separable (`G = g_x(ξ + vτ) g_y(y)`) and the integral is a
product of matrices per depth. Checked: Rosenthal's point source `P/(2πkR)
e^{−v(R + ξ)/2a}` on a thick plate and Rykalin's line source `P/(2πkh) e^{−vξ/2a}
K0(r√(v²/4a² + β/a))` on a thin plate with losses, within 2e-4 (a beam of 0.01 mm);
far behind the beam, the energy of a cross-section `ρch ∫(T − T0) dy = P/v` within
2e-3; the grid evaluation equals the pointwise one to 1e-10. A straight track tabulates
the cycles `T(t; d, z)` of the points at the distance `d` of its axis (`TrackKernel`:
peaks, widths of the bands above a temperature, `∫e^{−Q/RT} dt`, `t8/5`). The transient
solver (`TransientHeat`) integrates the blank in finite volumes, locally one-dimensional
implicit steps along x, y and z (tridiagonal, Numba), the beams deposited as their
profiles averaged over sub-positions of each step and normalized on their window, cut
by the edges; checked against the quasi-steady cycles within 4 %.

**Metallurgy** (`metallurgy`). C–Mn steels (`TransformationHardening`): `Ac1 = 723 −
10.7 Mn − 16.9 Ni + 29.1 Si + 16.9 Cr`, `Ac3 = 910 − 203 √C − 15.2 Ni + 44.7 Si +
104 V + 31.5 Mo` (Andrews 1965), raised by a superheat of the laser heating rates
(50 K); at the peak `T_p` of an excursion the austenite `f_γ = (C − 0.02)/(C_γ −
0.02)`, `C_γ` linear from 0.77 at `A1` to `C` at `A3` (the pearlite at once, then the
ferrite), 1 above `A3` or after melting; on cooling, martensite `f_γ (1 −
e^{−0.011(Ms − T_a)})` with `Ms = 539 − 423(C_γ + N_γ) − 30.4 Mn − 17.7 Ni − 12.1 Cr −
7.5 Mo` when `t8/5` is below a critical time (bainite or ferrite–pearlite beyond, the
share log-linear in `t8/5`), the rest retained; the hardnesses of martensite, bainite
and ferrite–pearlite of Maynier et al. (1978) at the rate `300/t8/5`; tempering of the
martensite below `Ac1` by `P = T(C + log10 t)` (K, h) accumulated by additivity (the
time giving `P` at the current temperature, extended by the step), the hardness linear
in `P` between `P0` and `P1`; the new austenite consumes martensite first. AISI 430
(`PeakHardening`): the hardness gained as a function of the peak (Wang et al. 2022:
nothing below `Ac1` = 875 °C, 310 HV near `Tm`; the gain at 1300 °C and the tempering
fitted to the mean hardness of the sheets fully treated at 15, 20 and 25 kJ/m, within
1.5 HV), a cycle re-transforming the share
`(T_p − T_onset)/(T_full − T_onset)` of a point (the larger of the fresh gain and the
mixture with the tempered old one), the same tempering. Melt pools (`Alloying`): the
coating melted by a track (its areal mass on the faces melted times an efficiency)
mixes with the melted metal by mass balance; nitrogen up to `η [%N]`, `log[%N] =
−188/T − 1.25 + 0.047 [%Cr]` (Sieverts, 1 atm). Checked: Andrews's and Maynier's values
(the annealed MS1500: 714.7 and 823.9 °C, 173 HV for 167 ± 6 measured), the lever
rule at `A1` and `A3`, Koistinen–Marburger after a quench, the additivity of `P` (50
steps of an isothermal hold to 1e-6), Sieverts (0.0445 wt% in iron at 1600 °C), the
mass balance of a carburized melt.

**Flow laws** (`materials`). From `R_p` (at a plastic strain of 0.2 %), `R_m` and
`A_g`: at the true plastic strain `p_u = ln(1 + A_g) − σ_u/E`, `σ(p_u) = σ_u = R_m(1 +
A_g)` and `dσ/dp = σ_u` (Considère). Ludwik's `σ0 + K((p + δ)^n − δ^n)` (`δ = 10⁻⁴`)
gives `K = σ_u (p_u + δ)^{1−n}/n`, `n` and `σ0` by nested bisections; where no
exponent fits, Voce's `σ0 + Q(1 − e^{−bp})` with `x/(e^x − 1) = σ_u p_u/(σ_u − σ0)`,
`x = b p_u`. Each hardness gets its properties from the table of the material (linear
interpolation; beyond it the slopes of Pavlina & Van Tyne 2008, `R_p = −90.7 + 2.876
HV`, `R_m = −99.8 + 3.734 HV`), its law from a grid of 0.5 HV. Checked: the laws give
`R_p`, `R_m` and Considère's strain to 1e-6.

**Treatment of a path** (`process`). The tracks in order; a point at the distance `d`
of a track gets the cycle of the long straight track at `d` in each layer (the
radius of curvature of the track should exceed the heated width); untouched points take
the response of the track tabulated on 512 distances, the others integrate their cycle
(checked: the two agree but at the jump of the lever rule at `A1`). The cycles start
from ambient (the pauses between tracks cool the sheet).

**Membrane** (`mechanics`). Bilinear quadrilaterals, 2 x 2 Gauss points, layers through
the thickness in plane stress. `ΔF = F F_n⁻¹ = ΔR ΔU`, `Δε = ln ΔU`; the radial return
in 3D (von Mises, isotropic hardening) of `σ_n + C:Δε` with `Δε33` by Newton's method so
that `σ33 = 0`, the consistent tangent `C_ep` of Simo & Hughes condensed, `C_ps = C_ab −
C_a3 C_3b/C_33`; the stress and tangent turned by `ΔR`; the layer thickness `h_0
exp(Σ Δε33)`. Internal forces `∫ Bᵀ τ h0 dA0`, `τ = Jσ`, `J = det F λ3`; tangent `∫ Bᵀ
D B + Gᵀ τ G`, `D = J(C_ps + σ ⊗ m) − S(τ)`, `m = ∂ ln J/∂ε`, `S` the stress terms that
turn the Jaumann tangent into the Truesdell one (`S_11,11 = 2τ11`, `S_11,12 = τ12`,
`S_12,12 = (τ11 + τ22)/2`...). Checked: the tangent against central finite differences
(2e-5), a rigid rotation of a stretched element (the stresses turned, the plastic strain
kept to 1e-12), the tension of a homogeneous strip against the exact `S = σ e^{−2νσ/E −
p}`, `e = e^{σ/E + p} − 1` (2e-4; `R_m` 1e-4, `A_g` 2e-3), two bands along the load at
equal strain (5e-3); Newton's method converges in two or three iterations a step. The
tensile test drives the grips (tangent predictor, steps adapted to the iterations,
refined near the maximum), reads a virtual extensometer, takes `R_p` by the 0.2 %
offset, `R_m` and `A_g` at the maximum force (a parabola through three points), the
energy up to it.

**Three-point bending** (`bending`). A strip of span `S` loaded at mid-span: `M(x) =
F/2 (S/2 − |x − x_c|)`; each section a grid of fibres across the width and through the
layers, in monotonic uniaxial stress (`|σ| = E|ε|` to yield, then `σ = σ_y(p)`, `|ε| =
p + σ/E`, by bisection on a common strain grid for each distinct flow law); plane
sections `ε = −κ(z − z_n)`, the neutral axis by bisection of `Σ σ dA = 0`, `M = −Σ σ(z
− z_n) dA` tabulated against `κ` (monotone); the curvature of each section from `M(x)`,
the deflection `δ = ∫ κ m dx`, `m = (S/2 − |x − x_c|)/2` (virtual work, exact for the
statically determinate beam; Simpson on each half of the span). Checked: the elastic
stiffness `48 E I/S³` of the layers' second moment within 2e-3, the limit load `4 M_p/S
= σ0 W h²/S` of a perfectly plastic strip within 1e-3, the neutral axis moving towards
a harder face. **Directions**: the pattern turned by `−θ` about the centre of the
specimen, its families of tracks repeated at their spacing over a square that covers
it, clipped (`clip_path`); the measures averaged, each direction's kept, the anisotropy
`(max − min)/mean`.

**Optimization** (`design`). The measures of a case (mechanical, treated fractions and
hardness of the parallel part, length, time and energy of the path, smallest gap and
radius of curvature); the cost `−objective/|objective_0| + penalty Σ violations` (relative
violations of the bounds); grid, Nelder–Mead (SciPy), differential evolution (SciPy),
the genetic algorithm of `design.search`, or Bayesian optimization: a Gaussian process
on the unit cube (constant mean, Matérn 5/2 kernel with a length per dimension, nugget,
hyperparameters by the marginal likelihood from four starts), a Latin hypercube of
`2d + 2` designs, then the maximum of the expected improvement `(c* − μ)Φ(z) + σφ(z)`
over a Sobol set and perturbations of the best. Checked: the process interpolates its
data and predicts a smooth function within 0.05; the grid optimum is the best feasible
evaluation.

**Fracture of brittle points** (`mechanics.Fracture`). A point of critical plastic
strain `p_c` (finite: a brittle phase) breaks the specimen when its plastic strain
reaches it: locally, `max p/p_c ≥ 1`; or nonlocally over a radius `R`, the mean plastic
strain of the brittle points of each element `p_e` averaged over the elements of the
same critical strain (the same phase; all of them when the critical strains vary
continuously, as with densities) within `R`, `p̄_e = Σ w_ee' b_e' p_e' / Σ w_ee' b_e'`
(`w = R − d` between centres, `b` the brittle volume; Pijaudier-Cabot & Bažant 1987),
against the least critical strain of the element. The strain of failure is interpolated between the steps where the largest
ratio crosses 1. With the phases of Wang et al. (2023, Hollomon laws: ferrite 280 MPa,
`K` 986 MPa, `n` 0.24; martensite 1300, 1966, 0.06), `R` = 1.5 mm and `p_c` = 0.072
fitted to their straight track (failure at 0.083), the five corrugated tracks follow
their tests within 0.006 (root mean square of the failure strain; `p_c` 0.075 on
elements of 0.25 mm). A Swift law `K (ε0 + p)^n`, `ε0 = (σ0/K)^{1/n}`, is Hollomon's
from the yield stress; a point may mix two laws, `(1 − w) σ1(p) + w σ2(p)` (equal
strains).

**Replays** (`mechanics.replay`). A test records the deformation gradients of the
Gauss points at every converged step; the material update of each point is run again
along the same sequence with other laws: its stress work `Σ ½(J_k + J_{k+1}) ½(σ_k +
σ_{k+1}) : ln ΔU` (both stresses in the frame of the old step, where the logarithmic
stretch is), per element, and its plastic strains. With the laws of the test it gives
back the work of the external force within 3·10⁻⁵ and the plastic strains exactly; with
another law, the first-order effect of the change at fixed kinematics (exact for the
work under displacement control and deformation-theory plasticity, the stationarity of
the energy; Patel 2007 and the HCA use the same energy density).

**Cellular designs** (`cells`). The parallel part is a grid of cells (`nx x ny`, about
`size` mm); an element takes the phase of the cell of its centroid (the end columns
continue along x into the fillets and grips). The estimate of a move (a set of cells
with new phases): the force changes by `dF_k = d(ΔW)/du` (the derivative of the
replayed work of their elements with respect to the grip displacement, midpoints
averaged), the specimen breaks at the first of the fractures of the other cells (as in
the design) and of the moved cells (their replayed plastic strains, averaged with their
unchanged neighbours), or necks where the force of the cross-section of cells of least
strength `Σ_i R_m,i A_i` is reached (the phases' tensile strengths, `R_m =
max σ(p) e^{−ε}` up to their critical strain: a gap in a track necks there). Measures
of a curve with a failure strain `e_f`: the maximum (parabola through the three points
around it), `e_f = min(e_u, e_fracture)`, the strength before it, the work `∫_0^{e_f}
σ de`. Constraints multiply the objective by `exp(−10 Σ violations)` (relative).

**Automata.** `beso`: the benefit of each phase over the untreated one per orbit (the
symmetry and the period: a periodic pattern fails at its weakest period), filtered
(`R − d`) and averaged with the previous iteration (Huang & Xie 2007, 2010); each orbit
takes `argmax_j (benefit_j − λ cost_j)` within one level, `λ` by bisection on the budget
(which moves by `er` per iteration), at most `max_change` of the cells changing (a
hysteresis bonus to the current phases, by bisection); a design at the budget is kept
only if its test does not lower the value, else the changes are halved (three times),
then their orbits are frozen three iterations. `exchange`: the pairs of orbits of equal
size, one treated and one not, with cells within `reach` cells, ranked by the estimate
of exchanging their phases; the best `candidates` tested, the best kept if it raises the
value (a Kawasaki dynamics: the budget is conserved). `hca` (Tovar et al. 2006): the
densities `x` mix the phases by `w = x^q`, the critical strain of the brittle one
`p_c/x²`; the stimulus `S = H ∂v/∂x` (replays at `x ± 0.05`), `x ← clip(x + kp (S −
S*)/max|S|, ±move)`, `S*` by bisection on the budget. `topology`: the densities filtered
`x̃ = H x` (Bruns & Tortorelli 2001), projected `x̄ = (tanh βη + tanh β(x̃ − η))/(tanh βη +
tanh β(1 − η))` (`η` = 0.5, `β` doubled every ten iterations to 16), MMA (Svanberg
1987) on `−v/|v_0|` with the budget as two inequalities. Both rounded at the end to the
budget (the largest densities treated).

**Structures** (`structures`). Coordinates graded from `fine` at the singular points by
the ratio `growth` to `element` (no sliver at the ends); the compact tension specimen
two structured blocks joined along the ligament (the crack faces unconnected), the
elements whose centres fall in the pin holes removed, each pin a node joined to the
half of the hole it bears on by bars of stiffness `10³ E t` along their initial
directions (`Membrane(springs=...)`: `f = k e eᵀ (u_i − u_j)`), so that the specimen
turns about it; the L-shaped plate a graded grid without its quadrant. The test moves a
set of dofs by `δ e` (others held), the force `f · e` of their reactions, the nominal
curve `(δ/L, F/S)`; the same steps and Newton iterations as the tensile test. A crack
initiates where the plastic strain of a phase, averaged over the elements of the same
critical strain within `R`, reaches it.

**Lankford and Hill.** The width strain of the gauge `ln(w/w0)` (the mean distance of
its edges between the ends of the extensometer) over its thickness strain (the mean of
`ln λ3` of its points), at 10 % or 0.8 of the uniform elongation; with the three
directions, `F = r0/(r90 (1 + r0))`, `G = 1/(1 + r0)`, `H = r0/(1 + r0)`, `N = (r0 +
r90)(1 + 2 r45)/(2 r90 (1 + r0))` (Hill 1948), `r̄` and `Δr`.

**Rolling texture** (Hill 1948, plane stress). A point of a textured sheet has
`σ_eq² = σᵀ P σ`, `σ = (σ11, σ22, σ12)`, `P = Tᵀ P_m T` with `P_m = [[G + H, −H, 0],
[−H, F + H, 0], [0, 0, 2N]]` in the axes of its rolling direction and `T` the change of
axes to them (the rolling direction at the angle of the sheet plus the rotation of the
polar decomposition of `F_n`: the axes turn with the material). The coefficients from
the Lankford coefficients of the sheet, `G = 1/(1 + r0)`, `H = r0/(1 + r0)`, `F =
r0/(r90 (1 + r0))`, `N = (r0 + r90)(1 + 2 r45)/(2 r90 (1 + r0))` (`hill_from_r`). The
return in plane stress (de Souza Neto, Perić & Owen 2008): the trial `σ* = σ_n + C Δε`
(`C` the plane-stress elasticity, engineering shear), the associated flow `Δε_p = Δγ P
σ`, so that `σ = (I + Δγ C P)⁻¹ σ*` and `Δp = Δγ σ_eq` (the plastic work); `Δγ` by
Newton's method, bracketed, on `σ_eq(Δγ) = σ_y(p_n + Δγ σ_eq)`; the consistent tangent
`D = E_ξ − (E_ξ n)(E_ξ n)ᵀ (1 − hΔγ)/(h σ_eq² + nᵀE_ξ n (1 − hΔγ))`, `E_ξ = (C⁻¹ +
Δγ P)⁻¹`, `n = P σ`, `h = σ_y'`; the thickness strain `−ν/E Δ(σ11 + σ22) − Δγ (n1 + n2)`
(elastic, then incompressible). The points the laser transformed are isotropic (the new
phases of a weak texture), or keep a share `m` of the texture's departure from
isotropy (`memory`: the texture of a fast-heated steel survives its double
transformation in part; Ray & Jonas 1990, Petrov, Sidor & Kestens 2012),
mixed in proportion of their treated share. Checked: a
tensile specimen of a textured sheet cut at 0°, 45° and 90° gives `r` within 1.3 % and
the yield stresses within 1 % of Hill's `r(α) = (H + (2N − F − G − 4H) s² c²)/(F s² +
G c²)` and `σ(α)/σ0 = (F s² + G c² + H + (2N − F − G − 4H) s² c²)^(−1/2)`, in three
Newton iterations a step.

**Yld2000-2d** (Barlat et al. 2003). A rolled sheet whose yield stresses and Lankford
coefficients both vary with the direction needs more parameters than Hill's four. With
`σ = (σ11, σ22, σ12)` in the axes of the rolling direction, `X' = L' σ` and `X'' = L'' σ`,
`L' = [[2α1/3, −α1/3, 0], [−α2/3, 2α2/3, 0], [0, 0, α7]]`, `L'' = (1/9)[[−2α3 + 2α4 +
8α5 − 2α6, α3 − 4α4 − 4α5 + 4α6, 0], [4α3 − 4α4 − 4α5 + α6, −2α3 + 8α4 + 2α5 − 2α6,
0], [0, 0, 9α8]]`, their principal values `X_1,2 = (X11 + X22 ± Δ)/2`, `Δ = ((X11 −
X22)² + 4X12²)^½`: `φ = |X'1 − X'2|^a + |2X''2 + X''1|^a + |2X''1 + X''2|^a = 2σ_eq^a`
(`a` = 6 for cubic-centred metals; all `α` = 1 and `a` = 2: von Mises). Its gradient in
closed form, `|X'1 − X'2| = Δ'` and `2X''2 + X''1 = (3S − Δ'')/2`, `2X''1 + X''2 = (3S +
Δ'')/2` (`S = X''11 + X''22`; at `Δ'' → 0` the limit `a(a − 1)|3S/2|^(a−2)/2` of the
quotient of its differences); the Hessian of `σ_eq` by central differences of the
gradient. The eight `α` fitted exactly (Levenberg–Marquardt) to `σ45/σ0`, `σ90/σ0`,
`σb/σ0`, `r0`, `r45`, `r90`, `rb` and `σ_eq` = 1 along the rolling direction
(`yld2000_from_data`), with `r_θ = −(g11 s² + g22 c² − g12 cs)/(g11 + g22)` and `rb =
g22/g11` from the gradient `g` at the unit stresses. The return mapping in plane stress:
the closest point, Newton's method on the four unknowns `σ`, `Δγ` of `C⁻¹(σ − σ*) + Δγ
n(σ) = 0` and `σ_eq(σ) = σ_y(p + Δγ)` (`n = ∂σ_eq/∂σ`; `Δp = Δγ`, the plastic work
`σ·Δε_p = Δγ σ_eq` by homogeneity), from the radial estimate `Δγ0 = (σ_eq* − σ_y)/(nᵀ C n +
h)`, with a backtracking line search on the residual (the large curvature of the
biaxial region; Zhang et al. 2018), the increment split in substeps when it fails; the
consistent tangent `Ξ − (Ξ n)(Ξ n)ᵀ/(nᵀ Ξ n + h)`, `Ξ = (C⁻¹ + Δγ ∂n/∂σ)⁻¹`; the thickness
strain `−ν/E Δ(σ11 + σ22) − Δγ (n1 + n2)`, the axes turning with the material as for
Hill. A treated point: `α = 1` (isotropic, the same exponent), or `1 + m(α − 1)` with the
`memory` `m`. Checked: the von Mises limit and the gradient to rounding; DC04 (σ 151,
166, 163, 192 MPa, `r` 1.83, 1.39, 2.11; Banabic & Sester 2012; `rb` = 0.87, Hill's
`r0/r90`) fitted to 1e-8; the cell of the textured sheet gives `σ(θ)/σ0` within 0.7 %
and `r(θ)` within 2 % of the criterion's, in two Newton iterations a step.

**Crack growth** (`load_test(erosion=True)`). An element whose ratio to fracture (its
critical plastic strain, the plastic strain of its phase averaged over the radius among
the living elements) reaches one breaks: it keeps `10⁻⁶` of its elastic stiffness in its
initial shape (`Membrane.alive`, `elastic_stiffness`), its stress zero, its state
frozen, and leaves the averages. After each converged step of displacement, the most
critical elements (four at a time) break and the specimen is brought back to
equilibrium at the same displacement, again until none reaches one: a crack runs
unstably at a fixed displacement, the force falling. The work of the test up to the
separation (the force down to 5 % of its maximum) is the energy the crack took; its
length the area of the broken band over its width (two elements). The band is a few
elements wide whatever the mesh (the averaging radius), on a uniform mesh where the
crack may go (`ct_mesh(refine=...)`: elements of `fine` over a box, graded outside).
Checked: a strip with a weak band breaks across it and separates.

**Periodic cell** (`periodic`). A pattern repeated over the sheet has a lattice: a
family of tracks along `u` at spacing `s`, `(s u, s u⊥)`; crossed families at `±θ`,
spacings `s1` and `s2`, `(s2/sin 2θ) u1` and `(s1/sin 2θ) u2` (along each family, from
a track of the other to the next); corrugations `(P, 0)` and `(−φP/360, s)` (`φ` the
phase between neighbours); a honeycomb of side `a`, `(3a/2, √3a/2)` and `(0, √3a)`;
turned by the pattern's rotation and reduced (Lagrange–Gauss: the shortest pair). The
parallelogram is meshed `n1 x n2`; a node of the last column or row (`i = n1`, `j =
n2`) moves as its image plus `H d`, `d = k1 a1 + k2 a2`: `u = T q`, `q` the
displacements of the `n1 n2` independent nodes and the components `(a, b, c)` of `H = a
n⊗n + b t⊗t + c (n⊗t + t⊗n)` (`n` the tensile direction, `t` across; `H` symmetric: no
rotation); forces `Tᵀ f`, tangent `Tᵀ K T`, one node held. The reaction of a component
of `H` is the volume times the mean nominal stress it works with (virtual work: a
variation `δH` at fixed independent nodes is `δH X` plus a periodic field, which does
no work at equilibrium); `a` is prescribed, the reactions of `b` and `c` vanish: a
uniaxial stress along `n`. The curve: the engineering strain `|(I + H) n| − 1`, the
nominal stress the reaction of `a` over the volume; the width strain that of a strip
along `n` (the distance between its edges, `ln (det(I + H)/|(I + H) n|)`: the shear of
an off-axis test does not widen it), the thickness strain the mean of `ln λ3` over the
cell; the proof stress on the slope
`E` (the phases of a treated steel share their elasticity); the steps and Newton
iterations of the load test. As the periodic element of §25 and §31, the macroscopic
gradient among the unknowns (Michel, Moulinec & Suquet 1999; the cell stands for the
sheet as a representative volume, Hill 1963). Checked: the mean gradient of `T q` is
`H` for any fluctuation; an untreated sheet, `r = 1` in every direction and the
nominal curve of its law within 1 %; the textured sheet, Hill's `r(α)` and `σ(α)`
within 2 %; a laminate of equal hard and soft layers, the rule of mixtures along the
layers within 1 % and `r < 0.15` across them (the hard layers hold the width of the
soft ones). The gradients of the shape functions are `∂N/∂x_i = Σ_k (J⁻¹)_ik
∂N/∂ξ_k` (`J_ki = ∂x_i/∂ξ_k`): the turned elements of a cell need the order of the
indices, which the rectangles of the specimens did not.

**Softening** (`PeakSoftening`). The hardness loss of a cycle a table of its peak
temperature, the state the larger loss of all the cycles (the precipitates dissolved
do not form again), the strength of each hardness from the table of the material.

**Treatability and tracks.** A design is drawn by a square spot of `w` cells if it
equals its opening by a `w x w` square (every treated cell in a treated square; the
spot may overhang the edges: the design is padded by its edge values) and its erosion
has as many components (8-connected) as the design (4-connected): no neck thinner than
the spot. `stamp`: the spot along polylines (steps of a quarter cell). `design_tracks`:
the runs of treated cells of each column, linked to the runs of the next column they
share a row with, walked into polylines (the straightest continuation first), each run
crossed at its middle (or, as an option, from end to end when longer than the spot);
the end columns continue to the grips.
