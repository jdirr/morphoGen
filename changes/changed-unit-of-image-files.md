`morphogen printability` says on the error stream that it takes the lengths of a part in
millimetres, when neither its file nor `--unit` gives a unit; its `--json` output stays as it is.
Of the files of images, only `.npz` keeps the unit of the domain: a gyroid of 4 mm drawn in
micrometres passes the check of its walls from a `.vti` file, and fails it from the `.npz` file or
with `--unit um` ([page](../docs/printing.md)). TIFF files of labels (`morphogen.io`) say that the
unit of their resolution is none: they said the inch. Their voxels and spacings stay the same.
