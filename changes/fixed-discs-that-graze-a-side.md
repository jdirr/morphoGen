The plane mesh of a section of discs (`plane_mesh`, `mesh.triangles.disc_mesh`: straight
fibres and spheres, coated or not, apart or crossing each other) keeps the area of a disc that
crosses a side of the box by less than 13 % of its radius (at less than 30°). With `order=2`
such a disc could lose 0.1 % of its area, up to 0.2 %: in the thin wedges between the circle
and the side, the middle nodes of the triangles were held back toward the chords. The gap to
the side now grades the sizes there below 15°, as it does for the contours
(`mesh.contours.GRAZING`), and from 15° to 30° the sizes at the two crossings are an eighth of
what they were (`mesh.triangles.SHARP_CROSSING`; [theory notes](../docs/theory.md) §119): the
area is within about 10⁻⁵. These meshes are finer, those of straight triangles too: 9 % more
triangles over sixty random beds of 21 fibres, 13 % on average for the 39 that have such a
disc. The other sections keep their meshes.
