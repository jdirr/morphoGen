Limit analysis of periodic cells: the domain of strength of cells of rigid and
perfectly plastic phases (von Mises's or Drucker and Prager's criterion, pores) between
a static and a kinematic bound, by second-order cone programs on the same mesh of
simplices (`morphogen.homogenization.LimitAnalysis`, `LimitCell`, and
`morphogen.homogenization.limit_analysis`; [theory notes](../docs/theory.md) §338). The
static bound is a stress field linear in each element, in equilibrium, its tractions
continuous and periodic, and the criterion holding at its vertices. The kinematic bound is
a periodic velocity quadratic in each element and the power it dissipates. They give
the limit along a direction of macroscopic stress (`strength`, some components free if
asked), the macroscopic dissipation of a strain rate (`support`) and the domain in a
plane of two components (`domain`). Cells are images (pixels cut into four or two
triangles, voxels into six tetrahedra, `refine`) or meshes of triangles or tetrahedra
with matching faces, in plane strain, plane stress or 3D. The solver is Clarabel, the
new optional dependency `conic` (in `all`; `morphogen doctor` reports it).
