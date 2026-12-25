`Microstructure.phases_at(points)`: the phase of any point of any structure, that of its voxels. The
points of a periodic box are taken in all its periods. It is exact where the structure answers at
points, as nearly all do; the rest (a `function_tessellation`, the particles given by meshes, the
layer of a coating of anything but spheres and fibres) is read in an image of its voxels (`spacing`:
their size, taken by every structure), made once, or in the part of it around the points: a section
of 512 pixels through a mosaic of 16 coated gyroids takes 4 s and 0.9 GB. The lookups of the
measures, of the fracture, of the ball-shaped windows, of the graded structures and of the
hierarchies are now this one, and the layer of a sandwich can be filled with a coated structure of
any kind (a coated gyroid was refused).
