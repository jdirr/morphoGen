# 236. Curved shells and the cases of Oliveri and Weaver (`shells.surfaces`, `shells.cases`)

**The surfaces** give their points and first and second derivatives at the parameters:
a plane; a circular cylindrical panel, `(L ξ₁/2, R sin φ, R cos φ)`, `φ = α ξ₂/2`; a flat
ring or its sector, `(ρ cos φ, ρ sin φ, 0)` with `ρ` and `φ` linear in the parameters (a
whole turn makes a ring cut along a radius); a rational B-spline patch (`A = Σ w P N`,
`W = Σ w N`, `r = A/W`, its derivatives by the quotient rule, Piegl & Tiller 1997 §4.5),
its inner knots breaks of the quadrature, a rational Bézier patch the one without inner
knots (a circular arc exact through the weight `cos(α/2)` of its middle point); and any
function of the parameters, its derivatives by central differences.

**Scordelis and Lo's roof.** The cylinder of radius 25, length 50 and opening 80
degrees, 0.25 thick (`E = 4.32·10⁸`, `ν = 0`), held at its curved ends by rigid
diaphragms (`u_y = u_z = 0` on their faces, a point held along the axis) and loaded by its
weight (90 per unit area of its middle surface, a load per unit volume): the deflection
at the middle of its free edge is 0.3013 with the first order and 12 polynomials, 0.3024
in MacNeal and Harder (1985); the same roof as a rational Bézier patch of 2 × 3 points
gives it within 1 %.

**The panels of tow-sheared plies** (the paper's Table 3; Groh & Weaver 2014). Squares
of 1 m of the carbon-epoxy of its Table 2, `[0 ± ⟨45|0⟩]s` (A) and `[90 ± ⟨0|45⟩]s` (B),
`L/t = 100` and 50 nominally, each ply `t₀/cos θ` thick where sheared, flat on their bottom
face, clamped, shortened. Two choices the paper leaves to Groh and Weaver: each loaded
edge is displaced by the shortening given (with the other reading the critical values
double), and the unloaded edges are held across, free along (free across, the critical
values double again: the large Poisson ratio of the ±45 plies compresses a plate held
across). The plate of the first order about its flat face then buckles at 0.238, 0.912,
0.746 and 2.872 mm (16 polynomials), the paper's differential quadrature at 0.239, 0.893,
0.735 and 2.804, its Ritz element of the first order at 0.239, 0.910, 0.717 and 2.703 and
its 3D elements at 0.238, 0.914, 0.726 and 2.784; the shells in three dimensions of the
first, third and three-dimensional orders (14 polynomials) at 0.241–0.242, 0.921–0.926,
0.742–0.744 and 2.839–2.848, their higher orders slightly above the first. Past
buckling, panel B (`L/t = 50`) shortened by 11.13 mm (four times its buckling) deflects at
its centre by 1.58 times its nominal thickness (the plate of von Kármán) and 1.79 (the
shell of the first order with the strains of Green and Lagrange, 10 polynomials), where
the paper finds 2.37 (its first order) and 2.40 (3D elements, its Table 4): the conditions
of the unloaded edges, which hardly change the buckling of these clamped panels, govern
the membrane stretching past it.

**The slit ring** (Sze, Liu & Lo 2004): radii 6 and 10 m, 0.03 m thick, `E = 210` GPa,
`ν = 0`, clamped at one side of its cut and pulled out of its plane by a line force of 0.1
kN/m times `λ` on the other, its displacement of the first order through the thickness in
all three components and of the orders 5 and 20 along its radius and around it: the arc
length reaches `λ = 60` in 33 steps, the outer corner of the pulled side lifted by 15.66
m and the inner one by 12.14 m, where the curves of the paper's figure 4 end near 15.8 and
13 m.

**The hinged roof** (Sze, Liu & Lo 2004): the cylindrical panel of radius 2540 mm, its
straight edges of 508 mm hinged on their middle lines, its curved ones free, opening 0.2
rad, 6.35 mm thick, a cross-ply `[90/0/90]` of the material of Table 1, pushed down at the
centre of its middle surface. With the third order and 10 polynomials along each
parameter, its steps no longer than 1.5 and growing by at most half from one to the next,
the arc length follows its limit point (0.470 kN under 15.7 mm), its snap-back (the
centre rising back to 13.7 mm as the load falls to zero), its least load (−0.246 kN) and
its stiffening, 3.5 kN under 40.1 mm in 43 steps, where the paper's figure 5 ends near
3.4 kN and 43 mm. Longer steps jump from the snap-back onto the branch of the loading,
close to it in the space of the coefficients, and follow it backwards: the steps that
double back on the path are cut, not those that land on another branch.

**The fan blade.** Its reference surface is the rational Bézier patch of 5 × 3 points of
the paper's Table 5, 1.5 m long, its chord growing from 0.3 to nearly 1 m; eight plies
`[0/⟨45|0⟩/⟨90|0⟩/⟨−45|0⟩]s`, each `1.25((1 − ξ₂²)(6 − 2(ξ₁ + 1)) + 0.3)` mm thick (63 mm at
the middle of its root, 23 mm at its tip, 3 mm at its edges), the steered angles linear in
the parameter along the span (the paper builds their paths from the intersection of the
surface with a plane); clamped at its root and pressed by 0.1 MPa times `λ` along the
normal of its undeformed face. The paper names the material of its Table 1, with which
the linear deflection of its tip would be twenty times its value; with the carbon-epoxy
of Table 2, the deflections over 23 mm of the edges of its tip at `λ = 1` are −20.0 and
−11.6 (first order), −21.6 and −12.2 (third order), −23.9 and −13.8 (three dimensions,
cubic through the thickness, 10 polynomials along each parameter), where the paper finds
−13.39 and −9.24, −13.72 and −9.58, −14.34 and −10.05, and −14.45 and −10.08 with 3D
elements: the same ordering of the kinematics — the first order stiffest, the coupling of
bending and torsion calling for the three dimensions — on a blade about 1.6 times as
flexible, which the construction of the fibre paths and the material alone may not
explain.

**Checked** (`tests/test_shells_solid.py`, `examples/shells_paper.py`): the derivatives
of the surfaces against central differences of their points; Scordelis and Lo's roof
with the analytic cylinder and the Bézier patch within 1 % of 0.3024; panel A (`L/t =
100`) within 1 % of the differential quadrature and panel B within 2.5 %, the shell in
three dimensions within 3 % of the plate; the cases built and solved, the ring lifting
its outer corner most and the blade its edge A.
