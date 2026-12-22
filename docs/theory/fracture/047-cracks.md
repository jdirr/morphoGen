# 47. Cracks: conforming meshes and XFEM (`fracture.lefm`)

*Cracks.* A planar crack is the zero of `φ`, the signed distance to its plane, where `ψ`,
the signed distance to its front within the plane, is negative: a straight front (an edge
or through crack) or a circular one (a penny). It grows by moving its front, `ψ - δa`.

*Conforming meshes.* The body is meshed conforming to the plane of the crack
(MMG through its level set, whose interface it may snap by a fraction of the background
spacing, or any mesh with faces on the plane), and the faces between its two sides behind
the front are opened by duplicating their nodes (section 46): free crack faces. The
nodes of the crack surface of a mesh by MMG within half an edge of the front are moved
onto it (section 48), so that the opened faces end on the front. Each step of a
propagation meshes the body again for the new crack (Chiaruttini, Feyel
& Rannou); without singular elements, the energy release rate of linear tetrahedra
approaches the exact one as they shrink at the front (0.76, 0.89, 0.90 of the handbook
value for an edge crack of 4.5 with elements of 1, 0.5 and 0.25).

*Quadratic elements and quarter points* (`conforming_work(..., order=2)`). The opened
mesh is made of 10-node tetrahedra, whose loads are the consistent ones of faces of six
nodes, and the mid-edge nodes of the edges that leave the front (one end on it: the
nodes that the two lips share) are moved to a quarter of the edge from the front
(`quarter_points`; Henshell & Shaw 1975, Barsoum 1976). Along such an edge of length
$L$, with $s$ the coordinate of the element from the front, the position is $r = L s^2$
when the mid-edge node stands at $L/4$: the quadratic displacement $u_0 + c_1 s + c_2
s^2$ is $u_0 + c_1 \sqrt{r/L} + c_2\, r/L$, the leading terms of the fields of a crack,
and its strain grows as $1/\sqrt{r}$. These are isoparametric elements with curved (here
unevenly divided) edges, computed by the kernels of section 76; their volume element
vanishes at the front, where no integration point lies. The same edge crack with
elements of 1: 0.76 of the handbook value with 4-node elements, 0.93 with 10-node ones
and their mid-edge nodes at the middles, 0.99 with the quarter points
(`tests/test_lefm.py`). The XFEM, whose branch functions carry the same term, and the
mixed-mode analyses of section 48 keep 4-node elements.

*XFEM* (Moës, Dolbow & Belytschko 1999; Sukumar, Moës, Moran & Belytschko 2000). The
displacement of linear tetrahedra is `u = Σ N_i u_i + Σ_J N_i (H(φ) - H(φ_i)) a_i + Σ_T N_i
Σ_k (F_k - F_k(x_i)) b_ik` (shifted enrichments, zero at the nodes): the jump at the nodes
of the elements that the crack cuts through behind its front (set J), the branch functions
`F = √r (sin θ/2, cos θ/2, sin θ/2 sin θ, cos θ/2 sin θ)`, `r = sqrt(φ² + ψ²)`, `θ = atan2(φ,
ψ)`, at the nodes of the elements containing the front and within `tip_radius` of it (set
T), with the gradients of the level sets interpolated in each element. The enriched
elements are integrated on the sub-tetrahedra of their two sides (a plane cuts a
tetrahedron into a tetrahedron and a prism, or two prisms, each prism into three
tetrahedra), four points each, optionally refined by midpoints near the front; the
standard block stays that of the exact one-point stiffness of linear tetrahedra. The
enriched dofs of a support take the constraint of its standard dof of the same component
only (constraining all of them glues the crack on a face where only one component is
held).

*Energy release rate.* Under prescribed forces the potential energy is `-W/2`, `W = fᵀ u`,
so that `G = (W(a + δ) - W(a - δ)) / (2 (A(a + δ) - A(a - δ)))`, the areas those of the
crack inside the body: the opened faces, or the sections of the cut elements clipped by
`ψ = 0`. With XFEM both sizes of a difference must keep the front in the same layer of
elements, or the change of the enriched nodes biases the difference (5 % when the front
crosses a line of nodes). Checked on an edge crack of 4.5 in a plate of 16 × 32 in
tension (`ν = 0`, elements of 1): XFEM gives 1.02 (0.99 with refined sub-tetrahedra) of the
handbook factor `F(a/W) = 1.12 - 0.231 α + 10.55 α² - 21.72 α³ + 30.39 α⁴` of Tada, Paris and
Irwin, and the stress intensity factors along a growth of 3 within 4 %.

*Propagation.* The front advances by steps, `K = sqrt(E' G)` in mode I, the cycles of each
step given by Paris' law, `ΔN = δa / (C K^m)`, or the load factor of Griffith's criterion,
`sqrt(G_c / G)`, `G` growing as the square of the load. Mixed modes, kinked paths and
finite strains: section 48.
