**Virtual X-ray tomography** (`imaging.tomography`): any structure scanned in parallel
beam, laminography or cone beam by TomoJAX, its phases given linear attenuation
coefficients, the projections recorded as Poisson counts and reconstructed (filtered
backprojection, FDK, CGLS, FISTA and the other solvers of TomoJAX), against the exact
attenuation averaged over the same voxels. `synthetic_series` takes a `tomograph`, whose
reconstructions become the images of the series. TomoJAX is the optional extra `tomo`
(Linux and macOS; on Windows, in WSL) ([theory notes](../docs/theory.md) §301).
`examples/virtual_tomography.py` compares the three geometries on a packing of spheres,
and filtered backprojection with FISTA-TV from fewer and fewer views. New public
names: `imaging.tomography.Tomograph`, `VirtualScan`, `scan` and `GEOMETRIES`; new
keyword `tomograph` of `imaging.series.synthetic_series` and field of `Series`.
