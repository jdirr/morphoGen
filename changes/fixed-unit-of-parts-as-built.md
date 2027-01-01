The image that `as_built_part` of `morphogen.printing` returns keeps the unit of the part. It had
none, and the checks and files made from it took millimetres: a wall 0.3 mm thick written in µm
passed the check of laser powder bed fusion, whose walls are of 0.4 mm at least, and its 3MF file
said `millimeter` for `micron`. Its mass per area (`areal_density` of `morphogen.dynamics.armour`)
was 1,329,000 kg/m² for 1.329, and a thousand times too large in mm. Make again the checks and the
files of parts in another unit than mm, and these masses in any unit. The voxels do not change.
