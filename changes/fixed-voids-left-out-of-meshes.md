A conforming mesh leaves out the voids of a structure, whatever their phases, by one rule for
the [configurations](../docs/configuration.md) (`mesh.phases: auto`), the commands
(`--mesh-phases auto`), the tools of the interface, the explicit simulations and the surfaces
for Blender. The rule was written eight times, not always the same:

* `morphogen homogenize`, `periodic`, `code-aster` and `opensg` meshed phase 1 as soon as a
  phase was a void: for pores of phase 1, the pores alone. `morphogen homogenize` then
  answered 0, where `morphogen run` gave the modulus of the porous matrix;
* a run of a polycrystal of three phases with a void phase 0 or 2 meshed phase 1 alone, without
  a message, and those of a polycrystal with a void phase 1 or of coated inclusions with a void
  stopped; so did a tessellation with a phase to keep whose cells are all empty;
* `morphogen homogenize --property hydraulic_permeability` refused a geometry in space whose
  fluid is a void: its pores are meshed with its solid, as in the plane;
* the results lacked the fractions (`fraction_0`, `fraction_2`...) of several voids left out of
  a mesh: it keeps those of the phases that it lacks;
* the fractions of a plane mesh without its voids were those of the area meshed: the solid
  fraction of a honeycomb was 1, its `density` that of its walls, and its normalized properties
  its apparent ones. They are now those of its rectangle, as in space;
* the tool of the band structures computed a morphology of more than two phases on a conforming
  mesh of two of them: it refuses it, as the tools of the bifurcations do (its voxels have them
  all).

The results that were right keep their digits. The meshes that the tools of the interface write
and those of the explicit simulations may move slightly: a matrix with pores of phase 1 is
meshed alone, and no longer taken out of the mesh of both, and the nodes of the 10-node elements
of several phases are on the exact surfaces of the voids.
