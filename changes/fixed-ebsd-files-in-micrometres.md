Orientation maps (EBSD) of a domain in another unit than the micrometre: `write_ang` and
`write_ctf` convert their steps and the positions of their points to micrometres, the unit of
both formats, with the decimals that they need. They wrote the numbers as they were: a map of
step 0.001 mm was read back with a step of 0.001 µm, and one in metres with a row and a column
more. The model `ebsd` takes the window of a domain that names its unit in that unit, where a
domain in `mm` took one point of the map; without a unit its lengths stay those of the map.
