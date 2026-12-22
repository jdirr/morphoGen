# 71. Diamond and pyrochlore lattices of struts (`homogenization.frames`, `models.lattice`)

The plane lattices of §45 have their counterparts in space among the cubic ones: the
square lattice and the cubic one, the triangular lattice and the octet truss, and, added
here, the honeycomb and the diamond lattice, the kagome and the pyrochlore lattice.

*Diamond.* Two face-centred cubic lattices a quarter of the diagonal of the cell apart;
each node is joined to its four neighbours of the other lattice, at the corners of a
tetrahedron (struts `√3/4` of the edge, 8 nodes and 16 struts per cubic cell). As the
honeycomb with its three walls per node, it is the lattice of lowest coordination: a
hydrostatic strain stretches all its struts alike, `K = ρ̄ E_s / 9` whatever their
bending, and every other strain bends them (five floppy strains of its pin-jointed
framework), `E ∝ ρ̄²`. Its space group `Fd3̄m` has the point group `O_h` only with
translations: about a node, the tetrahedral group (the rotation-reflection `−C_4z` and
the threefold axis `[111]`), and the inversion about the middle of a strut, `x → −x +
(1/4, 1/4, 1/4)`.

*Pyrochlore.* Tetrahedra joined by their corners, which are the middles of the struts of
the diamond lattice (struts `√2/4`, 16 nodes and 48 struts per cubic cell). As the kagome
lattice of triangles joined by their corners, each node has `2d` struts (six), in pairs
along straight lines (three): Maxwell's count is balanced, the framework keeps mechanisms
(9 in a cell) and states of self-stress (12, those of its lines), and it carries every
macroscopic strain. The nodes follow the strain, so that the stretching of the struts
gives the stiffness in closed form; the struts lie along the six diagonals of the faces
of the cell, as those of the octet truss with half as many:

    C_11 = ρ̄ E_s / 6,   C_12 = C_44 = ρ̄ E_s / 12,   E = ρ̄ E_s / 9,   ν = 1/3,

to which rigid joints add the bending of the struts, of relative order `(r / l)²`. About
a node, its group has the inversion and the threefold axis; the rotation-reflection of
the diamond lattice comes with the translation `(0, −1/4, −1/4)`.

Both are cells of `SpaceFrame.lattice_of` (stiffness, buckling, Bloch waves,
post-bifurcated patterns), of `Framework.lattice` (rigidity) and of the model
`strut_lattice` (morphologies, with solid or hollow struts). Checked: the generators map
the nodes onto the nodes and the stiffness commutes with the 192 operations of each
cell; the frameworks: 8 nodes of 4 struts and 16 nodes of 6, on straight lines; `K = ρ̄
E_s / 9` of the diamond lattice to round-off, its Young's modulus as `r⁴`; the stretching
part of the stiffness of the pyrochlore lattice equal to the closed form and to that of
the octet truss per unit density (1e-12), `E / ρ̄ E_s = 1/9` and `ν = 1/3` within 1 % at
`r = 0.005`; the sparse and dense periodic problems (1e-12); the fractions of the models.
The framework of the Kelvin cell, whose nodes lie at quarters of the cell, was built
with nodes merged at halves (9 nodes instead of 12, bars of zero length: the rigidity of
the Kelvin lattice in the interface was wrong): its nodes are now kept at eighths.
