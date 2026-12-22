# 216. The exact membrane of a cut sheet held flat, and the cut sheet as a prism (`kirigami.plate`, `models.kirigami`, `kirigami.files`)

**The membrane.** Held flat, the sheet cannot buckle: its rotating units open in its plane.
`F = I + ∇u`, `C = FᵀF`, `J = det F`; the St Venant-Kirchhoff law `ψ = λ′/2 (tr E)² +
μ E:E` (`E = (C − I)/2`) or the compressible neo-Hookean law

$$\psi = h\left[\frac{\mu}{2}\,(\operatorname{tr}C - 2 - 2\ln J) + \frac{\lambda'}{2}\,(\ln J)^2\right],\qquad
S = h\left[\mu\,(I - C^{-1}) + \lambda'\ln J\,C^{-1}\right],$$

`μ = E/2(1 + ν)`, `λ′ = Eν/(1 − ν²)`, which are the plane-stress law at small strains;
its tangent `𝕊 = h[λ′ C⁻¹ ⊗ C⁻¹ + (μ − λ′ ln J)(C⁻¹ ⊙ C⁻¹ + C⁻¹ ⊠ C⁻¹)]`, the forces
`∫ FS : ∇δu` and the stiffness `∫ ∇δu : (δ_ik S_jl + F_im F_kn 𝕊_mjnl) : ∇Δu` exact, on
the quadratic elements. A triangle whose `J ≤ 0` at a point of the quadrature has no
neo-Hookean state: its energy is infinite and Newton's line search steps back from it.
The path is Newton's method under equal steps of `Δ`, the secant predictor, a step that
does not converge halved.

**The prism.** The model `kirigami` draws its cuts of zero width as slots of `cut_width`
(the kerf of the tool), so that they part the voxels and the implicit function. The
material, the sheet less its holes and slots with its solids added back within it, is a
table of convex polygons: the sheet and, as holes of the sheet, the holes split into
convex parts (whole if convex, fans of at most eight vertices if convex and larger, the
triangles of their ears otherwise) and the convex pieces of the slots; the solids are
islands of convex parts (a strip the hulls of the quadrilaterals between the samples of
its two sides) clipped to the rectangle of the sheet. The implicit function is

$$f(p) = \min\left(f_{\text{main}}(p),\ \max\left(f_{\text{islands}}(p),\ f_{\text{sheet}}(p)\right)\right),$$

`f_main` that of the table of the sheet less its holes and slots, `f_islands` that of the
solids, `f_sheet` the signed distance to the rectangle of the sheet, so that a solid adds
material only within it. The cell of the table is the sheet padded by a quarter of its
larger side (at least the reach of its pieces beyond it, plus 1 mm), so that no periodic
image reaches it. The exact share of the material, when the sheet lies in the domain, is
`A / (L_u L_v)` (§214, its cuts of zero width as slots of `cut_width`), `L_u L_v` the
section of the domain across the axis.

**Cut files.** A pattern is written piece by piece: a cut as its polyline (a hairline of
0.01 mm), a slot as its centre line stroked with its kerf (square caps and mitred joins,
the slot exactly), a hole and a solid as their polygons, marked by the class of the SVG
element or the layer of the DXF entity. Read back, the curves are flattened within
0.01 mm (arcs, bulges, ellipses, Bézier curves, splines) and the open curves of zero width
that meet end to end are joined (two ends within `10⁻⁴` mm and nothing else there); the
open curves are cuts, the closed curves holes or solids as marked (otherwise holes, and
solids if wholly inside a hole), the strokes wider than 0.0254 mm slots of that kerf; the
string is written in the free form to 1 µm, its pieces within 1 µm of the curves of the
file (`deviation`).

**Checked** (`tests/test_kirigami_plate.py`, `tests/test_kirigami_model.py`,
`tests/test_kirigami_mesh.py`): the uniform stretch of a strip by 30 % between rollers
gives the force of each law exactly (`10⁻⁸`): `W E h λ(λ² − 1)/2` for St Venant-Kirchhoff,
and `W h λ [μ(1 − 1/λ²) + λ′ ln J/λ²]` for the neo-Hookean law, `J = λ s` with the
transverse stretch `s` the root of `μ(s² − 1) + λ′ ln(λ s) = 0`; the forces and tangents
of both laws against central differences (`10⁻⁶`), inverted triangles refused; the
rotating squares of the template in rubber (2 MPa, 0.49, 2 mm) stretched equally along
both axes, held flat: an initial stiffness of 0.34 N/mm (1.5 %; the paper's, Sec. VII);
the share of the material of a sheet with a slot, a hole and a solid against its closed
form and against the voxels sub-sampled four times (`10⁻⁶`), the implicit function at
points of each piece, the sheet across each axis, smaller and larger than the domain; the
convex parts of polygons (their areas, at most eight vertices, convex), self-crossing
polygons refused; seven designs of the corpus written as SVG and DXF and read back with
the same key (within `10⁻³` mm), the solids of the yaw cell kept, SVG and DXF files drawn
elsewhere (units, transformations, arcs, bulges, strokes), the volume of the STL solid of
a sheet with a slot (`10⁻⁶`).
