A case study, [a closed-cell aluminium foam, its stiffness from its
tomography](../docs/case_alsi_foam.md): three plates of an AlSi10Mg foam made from powder
(Schlüter et al. 2026, Production Engineering 20, 24; Zenodo record 16980358, CC BY 4.0),
their porosity, cells and walls; their thickness read through their raw scans, 4.7 to
5.1 mm as the paper cut them, of which the segmented volumes are cores 3.0 to 3.6 mm thick;
the walls' modulus from 306 indents against the paper's 64.74 GPa; the moduli of the
compression tests as the paper measures them (its Table 9 again within 2.8 % for ten ramps
of eleven); each core compressed between platens by the FFT solver, and the effect of the
voxels (a third less from 182 to 60.6 µm, not yet settled); against the tests, the paper's
homogenization and simulated tests (its Tables 5 and 8; the record's own numerical archive
holds another run, 11 to 34 % stiffer), and Gibson and Ashby's scaling. morphoGen's cores
lie 13 % below to 23 % above the paper's simulated tests; the tests are 0.95 to 1.91 times
morphoGen's, and their anisotropy is not predicted. `morphogen.validation.alsi_foam`
holds the record and the paper's values with their tables (`PAPER`): `fetch` reads the
tables of contents of the archives by HTTP range requests (`RemoteFile`) and takes out
only the members read (5.5 MB of the 2.2 GB of three archives, and a workbook of 4 MB),
each file checked against its SHA-256 sum (the whole archive, checked against Zenodo's
MD5, where ranges are refused), with a User-Agent of its own; `read_xlsx` reads the
workbooks without a spreadsheet library; `scan_slice` reads a raw slice of the scans out
of their archives and `scan_thickness` the thickness of a plate from the profile of its
scan (`SCANS`); `volume`, `quarters`, `homogenization`, `simulated_compression`,
`nanoindentation` and `compression_tests` (`CompressionTest.modulus`, by default between
the paper's stresses) read the volumes, the record's results, the indents and the tests.
