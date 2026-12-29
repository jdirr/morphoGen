Parts designed for the conduction of heat (`morphogen.optimization.HeatOptimization`, a section
`heat_design` of `morphogen optimize`, the template `optimize_heat_sink`; [design
guide](../docs/design.md), [theory notes](../docs/theory.md) §416): a box or a CAD file, solid or filled
with graded cells, cells turned along the flux, or walls of independent thicknesses. Each design
can be set against a certified lower bound that no structure of its volume passes
(`conduction_bound`), and its cells drawn at their size and solved. On the plate of Hu, Tang & Liu
(2027), walls of 5 % of the cell at least come within 18 % of the bound, homogenized or drawn, and
within 9 % in theory if they may be as thin as one likes.
