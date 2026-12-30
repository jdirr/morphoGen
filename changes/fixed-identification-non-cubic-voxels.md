`describe`, `identify` and `envelope_test` (`morphogen.morphology.identification`) and the command
`morphogen identify` read images whose voxels are not cubic: scans with thick slices, elongated
pixels. They stopped on most of them ("setting an array element with a sequence"), from slices about
1.25 times as thick as the pixels are wide. The capacities of segments are now averaged over the
axes at the same lengths, interpolated between whole voxels along the axes of longer voxels
([theory notes](../docs/theory.md) §106). The radii, the lengths and the Euler curve now reach the
quarter or the half of the shortest side of the image that they are documented to; they stopped
short of it when the thick axis had the fewest voxels. Values change on the images of such voxels
that did run, and stay the same on cubic voxels. A number of `lags` larger than an axis has voxels
is cut to what the image holds.
