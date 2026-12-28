Sharp edges and named faces of the combinations of implicit functions: the function of a
part (its shape, infill, shell, skins and supports) or of a union, intersection,
difference or complement of models is a tree of smooth leaves
(`morphogen.models.trees.Tree`, `Leaf`, `tree_of`; `Microstructure.implicit_tree`), whose
winning margins (after Aebersold, Bräunlich and Fuge 2026), signs and dominations tell
which leaf bounds the phase where ([theory notes](../docs/theory.md) §344). The conforming
meshes of parts and combinations, on the grid and on the exact route, cut the box by each
leaf in turn where it may decide the phase and keep the lines where two leaves meet as
sharp edges, which the curved 10-node elements follow; the faces of their interfaces are
named after their leaves (`TetMesh.faces`, `face_leaves`, `leaf_names`,
`TetMesh.named_faces()`: the shape, infill, shell and skins of a part, the components of
a combination). The Steinmetz solid of two cylinders: its volume within 1.8·10⁻⁶ with
curved elements, against 4.2·10⁻⁵ with the edges rounded and three times more elements.
