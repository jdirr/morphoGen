Shape sensitivities on conforming meshes (`morphogen.optimization.shape`;
[theory notes](../docs/theory.md) §345): the velocity of the nodes of the interfaces under a
parameter of the geometry (`shape_velocity`: a uniform offset of the phase, the leaves of
a part or of a combination by name, any parameter by the finite differences of its
structure, `parameter_speed`), which follows both faces of a sharp edge; the derivatives
of the homogenized stiffness and conductivity tensors of a finite element problem under
it (`tensor_sensitivity`: the energy of the elements of the moved mesh, the fields held,
exact for the discrete tensor, without an adjoint solve) and of the volumes
(`volume_sensitivity`). A laminate: its exact derivatives to 10⁻⁸; a gyroid sheet with
curved elements: within 0.3 % of the differences of meshes made afresh.
