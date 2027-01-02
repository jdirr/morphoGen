A CAD file read in another unit than the millimetre (`read_cad(path, unit="m")`, and all that reads
one) no longer leaves the CAD kernel in that unit: a STEP or IGES file that a program wrote or read
next with gmsh itself, in the same process, came out a thousand times too large, or too small.
