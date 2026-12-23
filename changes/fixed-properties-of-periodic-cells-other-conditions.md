`homogenize()` refuses a property that none of the conditions asked gives: on a mesh, the harmonic
properties (`dynamic_stiffness`, `refractive_index`...), the magnetization curves, `hysteresis`
and `acoustic`, which are those of a periodic cell, gave an empty result without a word under
`kubc`, and so did the tensors (`stiffness`, `conductivity_tensor`, `poroelastic`...) under
`mixed` conditions alone, with a line in the log. A configuration refuses what its samples or its
conditions do not give when it is read, before the first sample is made (`swelling` and
`poroelastic` on the meshes of the plane, the harmonic properties with `method: xfem`), and
`method: auto` takes the voxels for the first two when the meshes are those of the plane. The
`antipodal` conditions, which stopped the run at its first sample of these meshes, are refused
as the `mixed` ones were.
