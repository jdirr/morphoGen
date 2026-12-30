The plane mesh of a section of discs (`plane_mesh`, `mesh.triangles.disc_mesh`: straight fibres
and spheres, coated or not) where one of them touches a side of the box, as in the hexagonal
arrays of `long_fibers` with centres at one radius of a side: `mmg2d` failed; with a gap or an
overlap of rounding, the mesh could also lose the circle (a jagged disc, its area 2 % off),
give triangles the wrong phase or leave the sides of a periodic box unmatched. The point of
contact is now a node of the side, of both opposite sides of a periodic box, and of the circle,
which stays exact: for the discs within 2 × 10⁻⁶ of the length of the box of a side or of a
corner, and for the corners of a union of discs there. A triangle of no area that `mmg2d` may
leave beside it on a fine mesh, its height below 10⁻⁹ of its longest edge
(`mesh.triangles.FLAT`), is flipped with its neighbour. The triangles take the phase of their
region between the circles, not that of their centroids, which joined some fibres in contact
across their gaps: the conductivity of three beds of fibres in contact falls by 0.5 to 4.4 %
where they conduct a thousand times as well as the matrix, by 10⁻⁵ at ten times; the meshes of
fibres apart have the same triangles and phases. Where `mmg2d` fails on discs, they are given
to it once more in another order, then left to their contours or their level sets with a
warning.
