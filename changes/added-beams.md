Beams: `beam_stiffness(cell, materials, axis=0, shear=True)` from the cell of a beam
periodic along its axis, and `section_stiffness(section, materials)` from a cross-section
(a mesh of the plane, solved as one layer). They give the stiffness of Euler and
Bernoulli with Saint-Venant's torsion (4 x 4: extension, twist, two curvatures), the
tension and shear centres, Timoshenko's 6 x 6 stiffness with its transverse shear, the
thermal resultants and the mass per unit length. The shear comes from the gradient of the
moments with the prestrain of their fluctuations: the energy of Saint-Venant's flexure,
6 (1 + ν)² / (7 + 14ν + 8ν²) for a disc, 5/6 for a rectangle of Poisson's ratio zero,
1/2 for a thin tube; the shear centre of a channel within 0.2 % of the thin-walled
formula. The strains of the theory of beams are taken at the points of integration (exact
on 3-node triangles and 4-node tetrahedra), a section's layer is tied along the axis (its
fluctuations those of its triangles), and Timoshenko's compliance holds the energy that
the shear states share with those of Euler and Bernoulli: the 6 x 6 of an anisotropic
section, its couplings included, is OpenSG's on the same triangles to the digits it prints
([theory notes](../docs/theory.md) §305).
