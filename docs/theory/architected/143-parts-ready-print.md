# 143. Parts ready to print: infills in shapes, with shells, skins and supports (`models.part`)

The other models fill boxes; a part fills a shape, with the solid walls that make it a
specimen or a component (sandwich panels, beams, cylinders): with $s$ the signed
distance to the shape (negative inside) and $\varphi$ the function of the infill (any
model with a level set of its phase 1, generated in the domain), the function of the part
is

$$
\psi = \max\big(s,\ \min(\varphi,\ -s - e,\ \pi_\text{skins},\ \pi_\text{supports})\big),
$$

the infill, the shell of thickness $e$ along the boundary of the shape ($-e \le s \le 0$,
`shell`), the skins of a sandwich (plates of thicknesses $(t_-, t_+)$ at the faces of the
domain along `skin_axis`, $\pi = \min(x_a - (a_- + t_-),\ (a_+ - t_+) - x_a)$) and the
supports of a beam (the same along `support_axis`), all cut by the shape. Maxima and
minima of signed distances are signed distances where the closest points do not change
sides, and bounds of the distance elsewhere: the slope of $\psi$ is at most
$\max(1, L_\varphi)$.

**The shapes.** `box` (the domain), `cylinder` and `tube` about `axis` between the faces
of the domain along it ($s$ the distance to a capped cylinder: with $\rho = r - R$, or
$\max(r - R, R_i - r)$ for the tube, and $\zeta = |x_a - c_a| - H/2$,
$s = |(\rho, \zeta)^+| + \min(\max(\rho, \zeta), 0)$, exact), `sphere`
($|x - c| - R$), all of radius $R$ inscribed in the domain by default (the inner radius of
a tube half of it), and `mesh`, a closed triangle surface from a file (STL, binary or
ASCII; OBJ, PLY, OFF... through meshio), its coincident vertices merged, scaled and
centred into the domain with `fit` (its largest extent 96 % of the domain's).

**The distance to a surface** (`mesh.distance`) is tabulated on a grid of `resolution`
nodes along the longest edge of the domain (with a margin of two nodes): the inside is the
parity of the crossings of the columns of nodes with the triangles (§100, the columns off
the nodes by $10^{-6}$ of a cell, so that none meets an edge), the distance exact within a
band of three nodes of each triangle (or the thickness of the shell, and two more) — the
closest point of a triangle by its Voronoi regions (Ericson 2005) — and the Euclidean
distance transform of the inside beyond. Between the nodes it is interpolated
trilinearly: within $10^{-2}$ of the exact distance to a torus near its surface for nodes
an eighth of its tube radius apart, the error of the surface itself included. A surface
whose edges are not each shared by two triangles draws a warning (its inside may be
wrong).

**Conformal TPMS.** A tube or a column is better filled by cells that wrap around its
axis than by cells cut by its wall. With `cells_around` $n$, the TPMS of §140 is evaluated
in the cylindrical coordinates $(r, \theta, s)$ about `cylinder_axis` through
`cylinder_center`: $X = 2\pi r/a_1$, $Y = n\theta$, $Z = 2\pi s/a_3$. The function is
invariant by the rotation of $2\pi/n$ about the axis; its gradient, for the first-order
distance, is $\varphi_X\,(2\pi/a_1)\,e_r + \varphi_Y\,(n/r)\,e_\theta +
\varphi_Z\,(2\pi/a_3)\,e_s$, the cells growing with the radius along $e_\theta$ (their
fraction is that of the straight cell where the cell is thin before the radius).

Validated in `tests/test_part.py`: a sandwich of plates of 0.25 and 0.125 with the
supports of a beam of 0.5, full where they lie, the infill between; a cylinder, a tube
and a sphere with shells of 0.1, nothing beyond the shape, the shell full, their exact
volumes (and on the grid within 3 %), the level set and the points; the distance to a torus
read from a binary STL, within $10^{-2}$ near its surface, of the right sign, interpolated;
an ASCII STL, a fitted surface, the warning of an open one; a torus filled with a gyroid
and a shell, its volume within 2 %; a gyroid of 16 cells around $z$ invariant by the
rotation of one cell, the slope of its level set of median 1 within 5 %, a Schwarz P
around $x$, a tube filled with them; the errors; a column with end plates from a
configuration to its STL surface.
