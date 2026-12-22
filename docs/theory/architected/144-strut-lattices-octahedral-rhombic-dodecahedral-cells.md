# 144. Strut lattices: octahedral and rhombic dodecahedral cells, reinforcements, curved struts, custom cells (`models.lattice`)

**Two more cells** (fractional coordinates of the cubic cell):

* `octahedral`: the regular octahedron of the face centres (the inner octahedron of the
  octet truss, §7), 12 struts of length $\sqrt2/2$; the octahedra of neighbouring cells
  share their vertices, each node joins 8 struts, and Maxwell's count of the periodic
  framework (§17) finds no floppy macroscopic strain: stretching-dominated.
* `rhombic_dodecahedron`: the edges of the Voronoi cells of the fcc lattice — each
  tetrahedral site ($x_i \in \{1/4, 3/4\}$) joined to its four octahedral sites (the body
  centre and the middles of the edges) at $\sqrt3/4$ — 32 struts per cell, nodes of 4 and 8
  struts (mean $16/3$), bending-dominated (five floppy strains); the cell of many bone
  scaffolds.

**Reinforcements.** `reinforcement: edges` adds the four edges of the cube along
`reinforcement_axis` (each shared by four cells: one strut of length $a$ per cell; the bcc-z
and fcc-z cells of the literature on additive manufacturing), `axis` the strut through the
centre of the cell from face to face (on a bcc lattice the
two are the same lattice, moved by $(a/2, a/2, a/2)$). They add a length $a$ per cell
and stiffen the lattice along the axis.

**Curved struts.** `curvature` $\kappa$ bends each strut whose middle lies inside the cell
(not on its faces, where neighbouring cells would bend it both ways, and not through its
centre, where no direction is singled out) into the circular arc through its ends of
sagitta $h = |\kappa| L$, bulging away from the centre of the cell (toward it if
$\kappa < 0$): with $u$ the direction of the strut, $n$ the unit vector of the part of
$m - c$ normal to it ($m$ the middle, $c$ the centre of the cell), the radius is
$R = (L^2/4 + h^2)/2h$, the centre of the circle $m - n\,(R - h)\,\mathrm{sign}\,\kappa$
and the half-angle $\arcsin(L/2R)$; the arc is cut into `arc_segments` straight pieces,
whose round caps join smoothly. Bent struts spread the stress of the nodes.

**Custom cells.** `cell: custom` takes `struts`, each the fractional coordinates of its two
ends; the struts shared with neighbouring cells may be given once or in each cell (the
duplicates of the lattice are removed).

The volume fraction of every cell is solved as before (§7): voxel estimates of the union
of the struts, the closed form of the cubic cell; a reinforced, curved or custom cell is
cached under its specification (`CellSpec`), a named cell under its name. The rigidity of
the frames (§17) takes the two new cells; the buckling of hierarchical lattices (§137)
takes named cells only.

Validated in `tests/test_lattice_families.py`: the struts of the two cells, their lengths
per cell ($12\sqrt2/2$, $32\sqrt3/4$), their coordinations and rigidity, the fraction of thin
struts $\pi r^2 L_V$ within 10 %, the fraction of a realization within 0.01; the length
added by the reinforcements, the axis strut through the centre, the radius of a reinforced
fcc lattice smaller than the plain one, its edges along $z$ solid; the arcs through the
ends, of the sagitta asked for, outward and inward, the struts on the faces left straight,
a curved octahedron at its fraction; a custom octet equal to the octet, a custom cube to
the cubic lattice voxel for voxel, a reinforced curved lattice read back; the errors.
