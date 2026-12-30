The plane mesh of a section of discs (`plane_mesh`, `mesh.triangles.disc_mesh`: straight
fibres and spheres, coated or not, apart or crossing each other) keeps the area of a disc that
crosses a side of the box by less than 3.4 % of its radius (at less than 15°). With `order=2`
such a disc lost about 0.1 % of its area, up to 0.2 %: in the thin wedges between the circle
and the side, the middle nodes of the triangles were held back toward the chords. The gap to
the side now grades the sizes there, as it does for the contours (`mesh.contours.GRAZING`;
[theory notes](../docs/theory.md) §119), and the area is within about 10⁻⁵. These meshes are
finer, those of straight triangles too: 34 % more triangles on average for the random beds of
21 fibres that have such a disc, 6 % over sixty beds. The other sections keep their meshes.
