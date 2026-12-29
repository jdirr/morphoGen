The extra `test` installs h5py, so that the continuous integration runs the tests of the
HDF5 files, which it skipped: the MED meshes of Code_Aster, the volumes of DREAM.3D, the
laser commands and the published records. h5py stays optional for the users
(`morphogen doctor h5py`).
