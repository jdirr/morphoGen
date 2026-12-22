`homogenize()` refuses a property of a periodic cell asked under other conditions alone: on
a mesh, the harmonic properties (`dynamic_stiffness`, `refractive_index`...), the
magnetization curves, `hysteresis` and `acoustic` gave an empty result without a word under
`kubc`. A configuration refuses what its samples or its conditions do not give when it is
read, before the first sample is made (`swelling` and `poroelastic` on the meshes of the
plane, the harmonic properties with `method: xfem`), and `method: auto` takes the voxels for
the first two when the meshes are those of the plane.
