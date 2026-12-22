# 211. The radii optimized (`lattices.optimization`)

The radii of the families in the cells are `r = Px + r₀`: one factor for all (`global`),
a radius per family, per cell and family, or per family a tensor product of Bernstein
polynomials `Π_a C(n, i_a) t_a^{i_a}(1 − t_a)^{n − i_a}` of the centres of the cells along
the axes of the grading (`graded`, `t_a` their reduced coordinates). Every radius is a
convex combination of the variables, so that the bounds of the variables are those of the
radii. The gradient of an objective is `Pᵀ Wᵀ dJ/dr`. The objectives are the compliance,
the mean `d = wᵀu` of a component of the displacements of some nodes (its magnitude
reduced or increased) and the product `d_out d_in` of two such means, minimized: an
inverter, its output moving against its input (the displacement ratio of the code of
Cadart et al. 2026); the last two by their adjoint states, `K λ = w` (and `K λ =
d_out w_in + d_in w_out`). The relative density to first order, `Σ π r² L / V` (`V` the
volume of the cells present; the overlaps at the nodes counted again), linear in `r²`, is
at most its initial value or a given one. The problem is solved by the method of moving
asymptotes (Svanberg 1987; §18), its moves bounded,
or by SLSQP; the decomposition with a surrogate solves the compliance cell by cell.

**Checked** (`tests/test_lattice_optimization.py`): the parameterizations reproduce their
radii (the cells removed left as they are), the Bernstein polynomials a partition of unity
and the graded radii within their control radii; the gradients of the compliance (by cell
and graded), of a displacement and of a mechanism agree with central differences at
designs without ties (1e-5), those of the density too (1e-6), and those of the
decomposition with those of the frame (1e-6); a beam in three-point bending, optimized by
family with MMA and SLSQP, reaches the same compliance (1e-3) within its density, and by
cell a compliance at least 20 % lower, its improvement above 30 %.
