# 306. The local fields of plates and beams under given loads (`PlateProblem.fields`, `BeamProblem.fields`)

The cells of plates (§122–§123) and of beams (§305) give their stiffness from the fluctuations
of the unit generalized strains and gradients with the strains of the theory of plates or of
beams at the points of integration; the same, combined, give the fields inside the cell at a
point of the plate or of the beam (its dehomogenization): for
given generalized strains, or for given resultants (solved with the stiffness, a change of
temperature taking its thermal resultants out), with the shear forces (the gradients of the
moments: for plates the part of Reissner and Mindlin, `R = 2/3 i.Q`; for beams Saint-Venant's
flexure, its prestrain included). The element means of the strain (tensor components), of
the stress and of the energy density `½ σ : (ε − ε_th)` are returned with the displacement,
and `write_cell_fields` writes them with the von Mises stress in a `.vtu` file.

**Checked:** in the rectangular beam, the axial stress `N / A` everywhere and `M2 z / I2` at the
centroids of the elements (the stress linear in each element), the shear stress of a shear
force whose mean is `Q / A` to 10⁻⁶ and `3/2 Q / A` at the middle (Poisson's ratio 0) within
3 %; in a homogeneous plate under a bending moment, `12 M z / h³` at the centroids and no
stress across it, on 10-node tetrahedra, and those of the theory to round-off on a coarse
cell of 4-node tetrahedra of a plate without fluctuation (§122); the file read back.
