The map of the program follows the imports: `optimization` moved from the layer
Generation to Applications, and the layer Materials and behaviours now sits above
Computation, whose material points its behaviours build on (`morphogen map` and the page
of the architecture list them so). The rotations and Miller vectors of the lattices of
crystals moved from `homogenization.crystal` to `orientations`, which `texture` and
`variants` import instead; the models `part` and `mesh_particles` import the surfaces of
`mesh` where they use them. `texture` is in the Foundations, `interop` in the
Studies, `validation` in the Applications and `learning` in the Computation, where their
imports are; `architecture.DEFERRED` lists the imports that still go up the layers, inside
functions, and what each is for. Nothing public changed name.
