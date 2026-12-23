A sample without material, a realization of a dilute structure without inclusions in a void matrix for
instance, no longer stops the study that draws it. Its stiffness and its moduli are zero, by voxels, by
meshes in space or in the plane and by cut grids (XFEM), and so are its conductivities; it has no
compliance and no Poisson's ratio (NaN), it follows a path of strains without any stress, and its
permeability is infinite. A property that it does not have is NaN, with a warning. It stopped at its
first property by an error of NumPy (`Singular matrix`, `need at least one array to concatenate`).

The layers or the fibres of a solid that void separates have a modulus of zero for the stresses that
they do not bear, and a ratio of NaN with these directions, where the constants were read in the
inverse of the round-off of the solver.
