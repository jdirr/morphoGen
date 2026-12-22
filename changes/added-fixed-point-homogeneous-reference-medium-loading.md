The fixed point of a homogeneous reference medium along loading paths:
`NonlinearFEProblem(..., scheme="fixed_point")` and `NonlinearFFTProblem(...,
scheme="fixed_point")`, `nonlinear: {scheme: fixed_point}` in the configurations. The
stiffness of the reference replaces the tangent, factorized (or its multigrid built) once
for the path on meshes, inverted in Fourier space on voxels (the basic scheme in the form
of the displacement), accelerated by Anderson (`acceleration`, 5). On 10-node meshes
solved by LU it reaches the stresses of Newton's method 3.7 times faster at 5,186
unknowns and 6.2 times at 12,290; with multigrid Newton is 2.7 times faster, and on
voxels the two are within 10 to 20 %. Newton's method stays the default
([theory notes](../docs/theory.md) §303).
