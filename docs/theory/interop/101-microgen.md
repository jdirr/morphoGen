# 101. Microgen (`models.microgen`, `interop.microgen`)

[Microgen](https://github.com/3MAH/microgen) (3MAH, version 2; called by morphoGen, installed apart) describes its shapes by implicit fields $f(x, y, z)$ negative inside,
as morphoGen its phases. The model `microgen` calls a class of Microgen (`shape`) with its
keyword `arguments` (a `surface_function` by its name in `microgen.surface_functions`; `center`
and `orientation`, Bunge angles ZXZ in degrees, put into the field by its `translate` and
`rotate`: its constructors leave them to its meshes), takes the `part` of a TPMS (`as_sheet`,
`as_lower_skeletal`...), gives a spinodoid without a seed one from that of the realization,
and its realization is phase 1 where $f < 0$, the field of a periodic domain evaluated at the
points brought back into its box (slabs of $2^{20}$ points). Its implicit function is the
field itself: a distance for spheres, boxes and cylinders, a function with the right zero set
for TPMS and spinodoids; the bound of its slope (for the adaptive meshes, §94) 1.5 times the
largest difference quotient of the field on a grid of 24 cells, 1 at least. The description
(class, arguments, part) and the seed of the shape are saved, from which the realization is
read back; a shape given as it is (`from_microgen`) cannot be saved.

The other way, a phase of a realization is a shape of Microgen (`to_microgen`,
`microgen.from_field`): its field the point-wise implicit function of the phase, exact within
a reach (a tenth of the edge of the domain), periodic; the structures without point-wise
functions give that of a grid of voxels, interpolated trilinearly (wrapped across periodic
faces). Microgen meshes it (`generate_surface_mesh`, `generate_volume_mesh`), and its volume
meshes come back through PyVista (`from_pyvista`): their hexahedra, wedges and pyramids split
into tetrahedra, the phase of each element from a cell array; `to_pyvista` gives the
tetrahedral meshes of morphoGen (4 or 10 nodes, VTK's order) to Microgen's tools.

**Verification** (`tests/test_microgen.py`). The field of the model that of the same shape built
by Microgen, its voxels its sign, periodic; spinodoids reproducible by their seeds and read
back; a sphere moved to the centre of the box, its field the distance and its fraction within
1 % of $\frac43\pi r^3$; a box turned a quarter turn; the field of the shape of a phase its
implicit function (and the opposite for the other phase), the function of a grid at the
centres of its voxels; Microgen's surface and volume meshes of a sphere of morphoGen of its
volume within 2 %; meshes of 4 and 10 nodes through PyVista and back.
