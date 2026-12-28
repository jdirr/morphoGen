`morphogen.io.calculix.read_frd` reads the binary results files of CalculiX. Files with
their coordinates in double precision, as CalculiX 2.22 writes them, were read as empty
without an error; a truncated file or an unknown format is now refused.
