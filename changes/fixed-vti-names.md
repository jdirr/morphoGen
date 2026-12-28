`io.vtk.vti_names`, and with it the surfaces of the fields of a `.vti` file, took a time
that grew much faster than the size of a file whose values are written inside its tags
(VTK's binary mode; 11 s for 40 MB): every piece read was joined to those before it and the
whole searched again. The file is read in one pass and its values are not kept (0.2 s for
180 MB). The files that morphoGen writes, whose values follow the tags, were not concerned.
A file that is not a VTK XML image is a `ValueError`.
