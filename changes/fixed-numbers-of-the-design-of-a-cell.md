The numbers of the design of a cell, of units or of an intensity are checked when it is set, where
its method uses them. Voxels of a negative size gave a wrong design without a word. A `tolerance` of
the `move` or more ends the design at its first iteration: it is refused, and with a small move the
default is half of it (a move of 0.01 gave the start back as a converged design); so are they in the
designs of morphing cells, of lattices, of isogeometric shapes and of treated cells. `iterations: 0`
gives the start with its objective (it was NaN). A design that misses its `min_stiffness` or its
`max_conductivity` says by how much, and one whose solid has no path left along an axis that has a
target of conductivity says so: 17 of 18 plane cells tried with `method: tobs` from its default
start ended so, `converged`.
