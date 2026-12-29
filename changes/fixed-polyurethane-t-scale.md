The T-shaped specimen of a polyurethane adhesive (`validation.polyurethane_field_test`) is read at
32.5 µm per pixel, the scale that its images give, and no longer at the 21 µm of the table of its
paper: the stresses found are 1.55 times lower. Yeoh's law keeps the shape of the curves of the
dumb-bells within 3 % and comes out 1.3 times softer, a gap that the record does not explain; the
agreement within 5 to 7 % announced in 1.6.0 came from the scale. Mooney and Rivlin's law is not
found on this specimen because the adhesive does not follow it, which a finite element twin of the
test shows (`examples/polyurethane_twin.py`). `T_SPECIMEN["pixel_drawing"]` is now `"pixel"`, and
the value of the table `"pixel_table"` ([theory notes](../docs/theory.md) §406; [case
study](../docs/case_polyurethane.md)).
