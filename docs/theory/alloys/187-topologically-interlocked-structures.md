# 187. Topologically interlocked structures (`models.interlocking`)

Blocks laid side by side in a layer can hold one another against every move out of their
places by their shapes alone, the layer held by a frame about it: each block is locked by its
neighbours, so that a crack that breaks one stops at its faces and a block can be taken out
only from the edge (Dyskin et al. 2001, 2003; Estrin, Dyskin & Pasternak 2011). The model
`interlocking` builds such layers.

**Blocks of tilted faces.** On a tiling of the plane by squares or regular hexagons whose
neighbouring centres are $s$ apart, the face of a block over the edge $k$ of its tile, of
outward horizontal normal $h_k$, is the plane of outward normal $n_k = \cos\theta\,h_k +
\sigma_k\sin\theta\,e_z$ through the edge in the midplane of the layer ($n_k\cdot x =
(s/2)\cos\theta$), tilted by $\theta$ from the normal of the layer, $\sigma_k = \pm1$ in turn
around the tile: the block narrows upwards across the faces of $\sigma_k = +1$, which hold it
against upward moves (a move $d$ of the block into its neighbour, $n_k\cdot d > 0$, is
stopped), and widens across the others, which hold it against downward ones. The face of the
neighbour over the same edge is the same plane, of normal $-n_k$: on hexagons the faces of
opposite edges alternate in type, so that all the blocks are alike; on squares the two faces
of opposite edges are of one type, and the blocks alternate as a checkerboard, each a quarter
turn of its neighbours. The blocks are the intersections of these half spaces (cut by the two
faces of the layer, or closed by their tilted faces alone into an edge or a vertex), their
joints moving every face inwards by half their width.

A block is held when no translation $d$ moves it away from all its neighbours: when $n_k\cdot d
\le 0$ for all its faces against them has no solution but $d = 0$, which six linear programs
decide (the largest $\pm d_i$ over $|d_i| \le 1$). Faces tilted in turn hold a block whatever
the tilt ($n_k + n_{k+1}$ has no horizontal part on hexagons, and the sums of opposite faces
are $\pm 2\sin\theta\,e_z$ on squares); vertical faces leave it free to slide out of the
layer, and faces all tilted the same way leave it a slanted slide.

**Platonic solids.** The tetrahedron, the cube and the octahedron interlock this way
(Dyskin et al. 2003; Kanel-Belov et al. 2010). The regular tetrahedron of edge $2s$ has a
square middle section of side $s$ between two opposite edges, its faces tilted by
$\arctan(1/\sqrt2) \approx 35.26°$ from that section's normal: the whole blocks of the square
tiling at that tilt. The cube of edge $s\sqrt{2/3}$ standing on a body diagonal has a regular
hexagon of width $s$ across flats as middle section, its faces tilted by the same angle (their
normals at $\arccos(1/\sqrt3)$ from the diagonal): the whole blocks of the hexagonal tiling. The
octahedron of edge $2s/\sqrt3$ with a threefold axis across the layer has the same middle
hexagon, its six slanted faces tilted by $\arctan(1/(2\sqrt2)) \approx 19.47°$ (normals at
$\arccos(1/3)$ from the axis) and its two others the faces of the layer, $2\sqrt2 s/3$ apart.
Each slanted face meets the face of the neighbour across it on their common part, the
intersection of two convex polygons of a plane (clipped by the algorithm of Sutherland &
Hodgman): half of the face for the tetrahedra (two inverted triangles sharing their middle
line meet in a rhombus) and the octahedra, a quarter for the cubes (a square and its
reflection through the middle of a line between the midpoints of two adjacent edges); the
blocks fill $2/3$, $4/9$ and $8/9$ of the slab of their height.

**Dodecahedra and icosahedra.** The two other Platonic solids interlock with translates of
themselves too, on the hexagonal tiling with a threefold axis across the layer
(Kanel-Belov et al. 2010), but their faces against their neighbours do not close them: a
block is the intersection of the half spaces of all its faces, each at $(s/2)\cos\theta$
from its centre ($\theta$ the tilt of the faces against its neighbours), turned about the
axis so that these faces are those of the tilted block of the tiling. Of the twelve faces of
the regular dodecahedron on a threefold axis (through two opposite vertices), three about
each end of the axis have normals at $\arccos\sqrt{(5 + 2\sqrt5)/15} \approx 37.38°$ from it
and the six others, tilted by $\theta = \arcsin\sqrt{(5 - 2\sqrt5)/15} \approx 10.81°$ from
the axis's normal plane, alternately up and down every $60°$ about it, cut the midplane in a
regular hexagon: with the width $s$ across its flats, the edge is $2s/(\sqrt3\varphi^2)$ ($\varphi$ the golden
ratio) and the height between the two vertices $2s/\varphi$; each of the six faces meets
the face of the neighbour across it on $(15 - \sqrt5)/20 \approx 64 \%$ of its area, and the
blocks fill $(10 - 2\sqrt5)/9 \approx 0.614$ of the slab of their height. The regular
icosahedron on a threefold axis (through the centres of two opposite faces) has twelve faces
across the midplane, all tilted by $\arcsin(1/3) \approx 19.47°$, their traces an
equilateral dodecagon about a circle (the azimuths of their normals $60°$ apart in two
interleaved families, $\approx 15.52°$ apart): with that circle of diameter $s$ and the blocks on
the hexagonal lattice of spacing $s$, the six faces of one family, alternately up and down,
rest on the faces of the six neighbours across them, on $3/(8\varphi^2) \approx 14 \%$ of
their area, and the six of the other family touch no neighbour. The edge is
$4s/(\sqrt6\varphi^2)$, the height $2\sqrt2 s/3$ and the blocks fill $40/(9\varphi^4)
\approx 0.648$ of their slab. Kanel-Belov et al. (2010) also lay dodecahedra and icosahedra
on their decagonal sections across a fivefold axis; the layer of icosahedra built here stands
on a threefold axis instead, and is checked like the others: no two blocks overlap, each
touches its six neighbours at the width of the joints, and the linear programs leave it no
translation. The faces of the layers of the five solids that touch their neighbours are thus
those of tilted blocks, the contacts of the realizations measured like theirs.

**Osteomorphic blocks.** Blocks of curved contacts are held by fewer neighbours (Dyskin et al.
2003): in rows along $x$ of a width $w$, in the bond of bricks, the ends of the blocks of a
row are the surfaces $x = kL + g(y, z)$, $g = A\sin(\pi z/h)\sin(2\pi y/w)$, $y$ across the row
from its side and $z$ from the midplane of the layer of thickness $h$. Over $0 < y < w/2$ the
end slants one way across the layer ($\partial g/\partial z > 0$), over $w/2 < y < w$ the
other, so that each block is held against upward and downward moves by either neighbour along
its row, and against moves along $y$ by the changing sign of $\partial g/\partial y$; the
outward normals of its ends, $\pm(1, -g_y, -g_z)$ normalized, leave it no translation (the same
linear programs on a grid of them). As the two ends of a block are translates of one another,
its volume is that of a brick, $Lwh$; with joints of width $t$ along the rows, between them and
between layers, the blocks fill $(1 - t/L)(1 - t/w)(1 - t/h)$ of the layers. A point belongs to
the block of the layer, row and place along the row that its coordinates give at once.

Validated in `tests/test_interlocking.py`: the five Platonic solids of the construction
regular (their edges, their volumes), their contacts of a half, a quarter, a half,
$(15 - \sqrt5)/20$ and $3/(8\varphi^2)$ of their faces against their neighbours, their shares
of the slab $2/3$, $4/9$, $8/9$, $(10 - 2\sqrt5)/9$ and $40/(9\varphi^4)$, held, the faces of
the dodecahedra and icosahedra against their neighbours those of the tilted blocks of the
hexagonal tiling; periodic layers of dodecahedra and of icosahedra, translates of one another,
of the count of the tiling, no two nearer than the joint and each at the joint from a
neighbour, the share of the blocks that of the theory at random points within 0.005; blocks of faces
tilted in turn held, of vertical faces or faces tilted one way free, their contacts shrinking
with the tilt; two layers of square blocks in a periodic box of the count of the tiling, no two
blocks nearer than the joint, quarter turns between neighbours, the share of the blocks that of
the theory at random points within 0.005; osteomorphic blocks on either side of their curved
ends, of equal volumes within 5 % at random points, held, the share of their stacked layers
with joints that of the theory.
