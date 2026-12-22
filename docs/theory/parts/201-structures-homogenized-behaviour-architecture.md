# 201. Structures with the homogenized behaviour of an architecture (`structures`)

**The homogenized behaviour.** A part made of an architecture whose cells are small before
the part and before the variations of its strain is computed as a homogeneous medium of the
effective stiffness of its cell (Bensoussan, Lions & Papanicolaou 1978; Sanchez-Palencia
1980; Suquet 1987): the cell of the model at its relative density solved under the six unit
strains with periodic fluctuations (FFT on its voxels or finite elements on its conforming
mesh, §10, §11), $C_{IJ} = \langle\sigma_I\rangle$ under $E = e_J$ (Voigt order with
engineering shear strains). With the rotation $g$ of the axes of the cell in the part
($x' = g\,x$), the stiffness of the part is $C_{ijkl} = g_{pi}g_{qj}g_{rk}g_{sl}C'_{pqrs}$.

**The analysis.** The displacement minimizes $\tfrac12 u^{\mathsf T}Ku - f^{\mathsf T}u$
over the fields that take their prescribed values; $K$ is assembled on the 4-node or 10-node
tetrahedra (§11, the curved 10-node elements isoparametric). The loads are consistent: on
the 3-node or 6-node faces, $f_a = \int N_a\,t\,dA$ for a traction and $f_a = -p\int N_a\,n\,dA$
for a pressure, the vector area $n\,dA = \partial_1 x\times\partial_2 x\,d\xi$ of the curved
faces integrated by the rule of Radon (seven points, exact to the degree 5; Radon 1948);
gravity $f_a = \rho g\int N_a\,dV$ by the conical product rule of Stroud (27 points, degree 5)
with the Jacobian of the curved elements, so that its resultant weighs the exact volume of
the elements. A total force on faces is the uniform traction $F/A$ of their area; a
pressure on a closed curved face has a zero resultant. The prescribed degrees of freedom
are eliminated, and the six rigid motions of the part must be held (the rank of their values
at the degrees of freedom held). The compliance is the work of the loads $f^{\mathsf T}u$,
twice the strain energy when no displacement is prescribed away from zero; the reaction of a
condition is $Ku - f$ summed over its degrees of freedom.

**Local stresses.** Homogenization localizes as it averages: the strain of the cell is
$\varepsilon(y) = A(y):E$, with $A$ the strain concentration of its six unit solutions, so
that the stress of its solid under the macroscopic strain $E$ found at a point of the part
is $\sigma(y) = \sum_J E_J\,\sigma_J(y)$: the cell solved under that strain, at no further
cost. The most loaded points are sought among the elements of the largest macroscopic von
Mises stress (the macroscopic strain of each turned into the axes of the cell), and their
largest local von Mises stress, its 99th percentile by volume (the stresses at the corners of
voxels are singular) and its mean are reported, with the ratio to the macroscopic stress and
the safety factor of the strength of the solid. They hold where the field is uniform over a
few cells; near the boundary of the part, where its cells are cut, and where the strain varies
over a cell, they are estimates.

**Checked** (`tests/test_cad_structures.py`): a bar held on three planes of symmetry and
pulled, exact to round-off with 4-node and 10-node elements (its displacement field, its
reaction $-\sigma A$, its compliance $\sigma^2V/E$); an orthotropic bar whose axes are turned by
30 degrees, held on a plane and two points, at the uniform stress of the exact solution and
at the modulus of its turned axes, $1/E_x = c^4/E_1 + s^4/E_2 + (1/G_{12} -
2\nu_{12}/E_1)s^2c^2$ (Lekhnitskii 1963), to 1e-9; a cantilever of square section clamped at
one end and loaded at the other, $L/h = 10$: Euler-Bernoulli's $FL^3/3EI = 4.000$ and
Timoshenko's $4.031$ (Cowper's $\kappa = 10(1+\nu)/(12+11\nu)$; Cowper 1966), the 10-node
elements $3.993$, $3.999$, $4.002$ for elements of $h/2$, $h/4$, $h/8$ (towards about $4.005$),
between the two theories, since the clamped section is held from warping and from its Poisson
contraction; the 4-node elements locking, $2.12$, $3.38$, $3.80$; at $L/h = 5$, $0.5076$
between $0.500$ and $0.515$, the shear deflection showing; a pressure on the curved wall of a
hole of zero resultant, its half pushed by $pA$ to 1e-3; gravity weighing the volume of the
curved elements to 1e-12; the local stresses of a gyroid cell superposed from its unit
solutions, against the cell solved under the turned strain, to 1e-5; a cube of 40 mm filled
with a gyroid sheet of cells of 10 mm at 30 %, at its fraction within 0.015, and with a wall
of 2 mm at $1 - 0.7\,(36/40)^3$.
