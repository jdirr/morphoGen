An inelastic cross-check of morphoGen against Code_Aster and MFront,
`morphogen.validation.notched_bar`: a notched round bar (10 mm in diameter, a groove of
radius 4 mm leaving 6 mm) on a structured mesh of linear tetrahedra, under two cycles of
tension (von Mises elasto-viscoplasticity) and under tension and torsion a quarter of a
cycle out of phase (porous plasticity of Gurson, Tvergaard and Needleman). Code_Aster
solves the same mesh, instants and laws, its points integrated by MFront's brick compiled
from morphoGen's export. Over the whole histories the two codes differ by about 10⁻¹¹
on the force, the torque and the mean cumulated plastic strain of the notch (relative),
and by about 10⁻¹² on the cumulated plastic strain and the porosity of every point
(absolute).
The example `examples/notched_bar_code_aster.py` runs both cases ([theory
notes](../docs/theory.md) §304).
