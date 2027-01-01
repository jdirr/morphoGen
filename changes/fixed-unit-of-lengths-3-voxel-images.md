`printability`, `make_printable` and `write_part` of `morphogen.printing` (so `mg.export` and
`morphogen printability`) read the image of a realization in the unit of its domain, as the
realization. They took millimetres: struts 120 µm across, all thinner than the 0.4 mm of laser
powder bed fusion, failed the check of the walls and their image passed it, and its 3MF file said
`millimeter` for `micron`. Check and write again the images of boxes in µm, cm or m to which no
`unit` was given; limits given as numbers are in the unit of the image too. An image without a unit
(an array, a file other than `.npz`) stays in millimetres. As a realization, one in nm is checked in
nm and refused as 3MF, which does not have this unit; one in px, no length, is refused by both.
