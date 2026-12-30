`granulometry` and `local_thickness` of periodic images take their distances around the box
without padding it: the same values, 5 times faster on a volume of 64³ voxels, and 100 times on a
section of 128² pixels, which was padded across its thickness too.
