# 308. A tailored composite wing box: its section ply by ply, the cantilever and the report's closed form (`validation.wing_box`)

The case study [a tailored composite wing box](../../case_wing_box.md) sets morphoGen's beams
(§305) against a box of IM7/VR56-19 tested by NASA Langley (Wijayratne 2004,
NASA/CR-2004-212650, public use): covers of unbalanced angle plies, `[35/90/35/(45/90)2]s`
above and the same with the angle plies negative below, webs `[±45]s`, a cantilever of
32 in pushed up at either corner of its tip. `validation.wing_box` holds the values of the
report with their tables and pages; `fetch_wing_box_report` downloads the report and checks
its SHA-256 sum.

**The section, ply by ply.** `box_section` meshes the walls of the section with 6-node
triangles, one or more through each ply, and turns each ply's material to its fibres in the
axes of its wall: `x` along the beam, `n` the wall's outward normal, `y = n × x`, the fibre
of a ply at θ along `cos θ x + sin θ y`. The upper cover's `+θ`, whose normal points up, and
the lower cover's `−θ`, whose normal points down, put the fibres of both covers parallel seen
from above: the circumferentially asymmetric layup, whose covers shear oppositely under a
twist and alike under a bending, couples the two. A wall alone checks the turns: a strip of
width `b` stretches as `b / a11` (`a = A⁻¹`), bends in its plane as `b³ / (12 a11)`, bends
across as `b D*11`, twists as `4 b D*66` and couples its bending and its twist as `∓2 b D*16`,
`D*` the bending stiffness of its laminate with the curvature across the strip left free,
to `O(h / b)`.

**The cantilever.** A force `F` at the point `(y, z)` of the section at the station `s`, the
beam clamped at `x = 0`: for `x < s` the resultants are `R(x) = R₀ + R₁ (s − x)`, with `R₀ =
(F_x, F_y, F_z, y F_z − z F_y, z F_x, −y F_x)` and `R₁ = (0, 0, 0, 0, −F_z, F_y)` in the order
`(N, Q2, Q3, M1, M2, M3)`, and none beyond. The generalized strains are `C⁻¹ R(x)`, `C` the
6 × 6 of Timoshenko's beam (`(e, g12, g13, k1, k2, k3)`); the rotation is the integral of the
curvatures, and the displacement that of `(e, g12 + θ3, g13 − θ2)` (`cantilever`). A force
at a corner of the tip is the same force at the middle of the chord with its torque, ±6 in
times it: the mean of the two corners' responses is the response to the force at the middle,
half their difference that to the torque.

**The report's closed form**, Rehfield and Cheung's box as its Appendix codes it
(`closed_form`): each wall's `K11 = A11 − A12² / A22`, `K12 = A16 − A12 A26 / A22`, `K22 = A66 −
A26² / A22`; the box's `C44 = (c h)² / (c + h)² ((K22u + K22l) c + 2 K22w h)`, `C45 = (c h)² /
(2 (c + h)) (K12l − K12u)`, `C55 = c h² (K11u + K11l) / 4`, `β² = C45² / (C44 C55)`; under a
force `F` at the offset `e` from the middle of the chord at `x = L`, `φ(L) = F (C55 e L + C45
L² / 2) / (C44 C55 (1 − β²))` and `w(L) = F (C45 e L² / 2 + C44 L³ / 3) / (C44 C55 (1 − β²))`.
Its `C44` is Bredt's `2 (c h)² K22 / (c + h)` only when all the walls have the same `K22`.
Run again, it gives the code columns of the report's tables to their digits with `G12 =
0.64 Msi`: the report's code took the modulus of its text, not the 1.53 Msi of its Table
3-1.

**The neutral axis of the root.** The mean axial strains of the upper and the lower cover,
`ε_u` and `ε_l`, put the neutral axis of a section bent about its chord at `z = (H / 2) (1 −
r) / (1 + r)` above its middle, `r = |ε_u / ε_l|`: the gauges of the root place it 0.136 to
0.174 in above the middle, which the bare section does not; brackets at the corners do.

**The plies' strength.** The stresses of the beam's local fields (§306), read in the axes
of each ply, against its criteria (maximum stress, Tsai–Wu, Hashin; §229); and the cover
held at the axial strain of the root, its laminate under `N = A (ε, 0, 0)` with its other
strains held, against the report's off-axis uniaxial reading.

**The limit of a beam.** Saint-Venant's beam keeps the shape of its sections; the open tip
of the box, pushed at one corner, does not: the transverse strains of the tip (±230
microstrain in Table 5-9, 15 or less in the beam) and a twist under the torque ten times any
beam's mark an error of the model's form, outside the validation uncertainty of V&V 20.

References: D. D. Wijayratne (2004), NASA/CR-2004-212650; the closed form as the report
cites it: L. W. Rehfield (2001), A refined simple model for tailoring box beams with
composites, 42nd AIAA/ASME/ASCE/AHS/ASC Structures, Structural Dynamics, and Materials
Conference, AIAA 2000-1333 (the report's reference 6), and R. H. Cheung (2002), Some basic
strategies for aeroelastic tailoring of wings with bend-twist coupling, MS thesis,
University of California, Davis (its reference 7).
