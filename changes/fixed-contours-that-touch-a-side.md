The plane meshes by contours (`plane_mesh`, `mesh.contours.contour_mesh`: oblique and wavy
fibres, coatings that meet, unions and their differences) of sections whose contours touch a
side of the box or run along it: two coated fibres whose cores or coatings touch it, an
oblique fibre tangent to it, a flat cap or its corner on it, the flank of a fibre parallel to
it. `mmg2d` failed on them, the section was left to the level sets, often without a warning,
or the sides of a periodic box did not match, which the finite elements refuse: 963 of 2484
such sections at the size 0.05, at gaps of 0 to 10⁻⁴ of the box on either side of the contact.
All are now meshed by their contours, their areas exact. A contour within 2 × 10⁻⁶ of the
length of the box of a side is on it: the point of contact is a node of the side, of both
opposite sides of a periodic box, and a flank or a flat cap lies on the side, without small
elements along it (1854 triangles for 115 762). The conductivity of a hexagonal array of
coated fibres whose cores touch a side changes by 1 %, that of a square one by 0.14 %. Fibres
that touch each other at a point of a side, as a fibre and its image, are meshed by their
contours too; those that touch inside the box are left to the level sets, as before.
