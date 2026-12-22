The checks of a printing process (`printability`, `make_printable`, `morphogen printability`) and
the files of a part (`write_part`, `export`) take a voxel image in the unit of the domain that it
was made from, as its realization and as the page on [printing](../docs/printing.md) said: an image
in `um` was a part in millimetres, 1000 times larger, whose walls passed and whose 3MF file opened
at that size (`unit="mm"` gives that result). An image in a unit that the process or the format
does not have (`nm` in 3MF, a text such as `px`) is refused with the units to choose from, as its
realization was. Without a unit, the lengths are millimetres as before. A part smaller than the
limits of the process is checked at once: a cube of 8 µm took two minutes and 7 GB.
