# 76. Quadratic tetrahedra: isoparametric elements and curved interfaces (`mesh.curved`, `homogenization.fe`)

**Why.** MMG follows an interface with flat triangles whose corners lie on the level set
as the background mesh interpolates it: the phases of the mesh are polyhedra. A sphere
of radius $R$ meshed with elements of size $h$ loses the volume between its chords and
its surface, of the order of $(h/R)^2$: 10.7 % for $h = R$, 1.5 % for $h = R/3$. Ten-node
tetrahedra made of that mesh by adding the middles of its edges keep the polyhedra: the
quadratic displacements are then more accurate than the domain they are computed on,
and the apparent moduli converge at the rate of the geometry, from below for stiff
inclusions (a simple cubic array of spheres 23 times as stiff as their matrix, 11 % of
the volume: the bulk modulus 1.6 % low for $h = R$ and still 0.17 % low for $h = R/4$),
where the 4-node elements, too stiff, compensate a part of the missing volume by
accident.

**Isoparametric elements.** The ten shape functions of the tetrahedron, $N_i = L_i(2L_i -
1)$ at the corners and $N_k = 4 L_i L_j$ at the mid-edge node of the edge $(i, j)$,
interpolate the coordinates as they do the unknowns: $x(L) = \sum_a N_a(L)\, x_a$. With
$d_k$ the departure of a mid-edge node from the middle of its straight edge, the element
is its straight tetrahedron moved by $\sum_k N_k d_k$: at a point, with the gradients
$\nabla$ taken in the straight tetrahedron,

$$F = I + \sum_{k=1}^{6} d_k \otimes \nabla N_k, \qquad \nabla_x N_a = F^{-T}\,\nabla N_a,
\qquad dV = \det F\; dV_{\text{straight}}.$$

An edge is the parabola through its three nodes, a face the quadratic patch through its
six; a straight element ($d_k = 0$) has $F = I$ and is computed as before, to the bit.
The kernels of the linear problems (`fe`), of the loading paths in small strains
(`nonlinear`) and in finite strains (`finite`, whose gradients are those of the
reference configuration) take $F$ at each integration point; a mid-edge node within
$10^{-10}$ of the middle of its edge (coordinates read from a file) counts as straight.
$\det F$ is a polynomial of degree 3 in the barycentric coordinates: the volumes of the
elements, and so the fractions of the phases, are integrated by a rule exact to that
degree (`TetMesh.volumes`), and the volumes of the elements of a mesh sum to that of the
box to round-off. The loads of a uniform traction or flux on a face with curved edges
(static conditions) are $\int N_a\, n\, dA$ on its curved triangle (six points).

Linear fields are in the space of the elements whatever the $d_k$ ($\sum_a N_a x_a =
x$): a homogeneous solid has its own moduli. The four-point rule, exact for straight
elements, is not for the integrals of a curved one ($\nabla N_a \operatorname{cof} F$ is
cubic): under prescribed strains the patch test holds to that error, which is far below
the discretization error — below $10^{-8}$ on the moduli for mid-edge nodes moved by 2 %
of the size of the elements, $2\cdot10^{-6}$ for 8 % (the middle of a chord of half the
radius is 6 % of its length off the arc); under prescribed stresses it holds to round-off.

**Nodes on the interfaces** (`curved_mesh`; `conforming_mesh(order=2)` by default, `mesh:
{curved: false}` for straight edges). The faces between two phases, and the free faces
inside the box (the walls of pores left out of the mesh), are the interfaces; each of
their nodes that belongs to one pair of phases $(a, b)$ is moved to the zero of
$\varphi_a - \varphi_b$ (the surface that the mesher cut; $\varphi_a$ for a wall), by
Newton's method along the gradient, $x \leftarrow x - g\,\nabla g / |\nabla g|^2$. The
structures that give the functions of their phases at any point
(`Microstructure.phase_level_sets_at`, §75: all but transparent leaves, the coatings of
structures that are not unions of spheres and segments, and objects with level sets on
grids only) have their nodes reach the surface to round-off; the functions of the others
are sampled at the nodes of a grid eight times finer than the elements and interpolated
by cubic splines (periodic along the axes where the faces match), which round the folds
of these functions over a cell or two. It is the one curvature of the 10-node elements:
the exact meshes of §94 take it too (`adaptive_mesh(order=2)`, and `conforming_mesh`
curves their 4-node mesh as it does those of the grid), in place of their own, which
moved the middles of the edges only and checked the Jacobians at the nodes; here the
corners move as well, the Jacobians are checked at the integration points too, the
sharp edges of §80 are followed, and the images of a node across a periodic box move
alike. The corner
nodes move first (they were on the interpolated level set, within the snapping), then
the mid-edge nodes from the middles of the new chords. Constraints: a node on a face of
the box moves within it (the faces stay plane, and the nodes of opposite faces take the
same places: the faces still match); a node where more than two phases meet stays; a
move is bounded by 0.3 of the shortest edge around the node (of its edge, for a mid-edge
node); no straight tetrahedron may lose half of its volume or of its quality by the
moves of the corners, and $\det F$ may not fall below 0.3 at a node or an integration
point of an element by those of the mid-edge nodes. Where an element does not bear the
moves, its node that moves most gives half of its move away, and again until the element
holds (then all its nodes, then they stay: the bound holds in the mesh that comes out);
the corner nodes held back start again from where they are, three times at most.
`mesh.metadata["curved"]` counts the nodes of the interfaces and those that lie on their
surfaces in the end. The grain boundaries of
tessellations are plane and their meshes are not touched; mirrored meshes keep straight
edges, as their symmetries are those of their corners; the Bloch waves, the analyses of
bifurcation and the micromorphic elements straighten the meshes they are given. The
cohesive zones open these meshes with interface elements of six nodes a side on their
curved faces (section 46), and the cracks of conforming meshes take 10-node elements
with quarter points at their fronts (section 47).

**Validation** (`tests/test_curved.py`). One element: a mid-edge node moved by $d$ adds
$d\cdot(A_1 n_1 + A_2 n_2)/3$ to its volume, the area vectors of the two faces of its
edge ($10^{-13}$); its stiffness and conductivity matrices against the formulas of the
reference element, with the Jacobian of the map at each point ($10^{-11}$, departures up
to 15 % of the edges). A cube of two layers whose mid-edge nodes are moved at random:
volumes that sum to 1 to $10^{-13}$; the moduli and the conductivity of a homogeneous
solid under the four boundary conditions ($10^{-12}$ under static ones, $2\cdot10^{-6}$
under the others for nodes moved by 3 %); the conductivity of the laminate along and
across its plane interface; an elastoplastic solid along a path against its material
point in small and finite strains ($10^{-5}$). A sphere of radius 1.2 in a cube of
edge 4, elements of 1.2 and 0.4: the volume of the polyhedron $-10.7$ and $-1.5$ %, of
the curved mesh $-5\cdot10^{-4}$ and $-4\cdot10^{-5}$, more than 99 % of its nodes on
the sphere to $10^{-9}$ (the others as near as their elements allow), the faces
matching. **A simple cubic array of spheres** against the series of Sangani & Acrivos
(1983), spheres filling 27 % of the volume, elements of three quarters of the radius:

| conductivity of the spheres | series | 4-node | 10-node, straight | 10-node, curved |
|---|---:|---:|---:|---:|
| 10 times that of the matrix | 1.7645 | −1.1 % | −3.2 % | +0.006 % |
| 100 times | 2.0783 | −0.1 % | −3.7 % | +0.03 % |
| 0 (pores, left out of the mesh) | 0.6435 | +4.8 % | +3.7 % | +0.06 % |

and, with elements of 0.4 of the radius, $+0.009$, $+0.018$ and $+0.006$ % for the curved
elements, where the straight ones are still 1.3, 1.7 and 1.0 % off. In elasticity (the
array of the first paragraph), the bulk modulus of the curved elements is 3.8716 for $h
= R$ and 3.8713 for $h = R/4$: converged to four digits with 4,800 nodes, where the
4-node elements give 3.870 with 10,800 nodes and the straight 10-node ones 3.865 with
76,000. A sphere with a coating of 0.3 of its radius, alone in its cell (three phases,
two interfaces), elements of half the radius: the flat faces lose 2.6 % of the sphere
and 2.8 % of the coating, the curved elements $+0.02$ and $-0.06$ % with the functions
of the structure at the nodes, $-0.004$ and $-0.02$ % with their splines.

**What the curved elements do not resolve** is what the mesher did not, with flat or
curved elements alike; the nodes there are held back by their elements, off their
surfaces. *Gaps and layers thinner than the spacing of the background grid*
(`background`, half the size of the elements by default) are bridged or pinched: hard
spheres 0.05 radius apart are joined, which stiffens a cell of 20 % of spheres 23 times
as stiff as their matrix by a percent or two with elements of the radius (the missing
volume of the flat faces hides it). Refine `background` there. *Sharp edges of a phase*:
two overlapping spheres meet along a circle, the bottom of a groove, which the level set
interpolated on the background grid rounds; no node lies on it, and the faces across it
fill the groove over about a third of an element on each side — a volume that falls as
the square of the size of the elements, as the chords of the flat faces do, but is not
recovered by moving the nodes along the normals of the surfaces. Random coated spheres
(20 % of spheres of radius 1, coatings of 0.3, nine pairs of coatings overlapping, in a
cube of 5; `tests/test_curved.py`, the tutorial on exact geometry), elements of 0.5: the
spheres at $-1.6$ % (flat) and $+0.15$ % (curved) of their volume, the coatings at
$-1.0$ % and $+0.9$ % of theirs (the shells less the lenses that two coated spheres
share): the flat faces had lost 2 % and hidden what the grooves add. Following the sharp
edges takes a mesh with nodes on them: §80 makes one for the structures of spheres and
segments, and these coatings then keep their volume within 0.1 %.
