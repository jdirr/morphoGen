# 208. The open-source chain of a structural analysis: Gmsh, CalculiX and ParaView (`io.calculix`, `structures.exports`)

**The chain.** A part is drawn and meshed by Gmsh (§200; Geuzaine & Remacle 2009), its
analysis (§201) written as the input deck of CalculiX and solved by `ccx` (Dhondt 2004) on
the same nodes and elements as morphoGen's, the results file of CalculiX read and turned
into the files of ParaView (Ahrens, Geveci & Law 2005), with a script of ParaView's Python
that draws the deformed part coloured by its von Mises stress and animates it. Each program
is free and runs on Linux, macOS and Windows. The two solvers check each other: the
displacements of the same mesh agree to the six digits of the results file.

**The deck.** Abaqus and CalculiX read a number of a data line in 20 characters at most.
Written with 15 significant digits a number can take 21 (`-7.91033905045424e-16`), which
CalculiX reads as `-0.791`: a component of a load at the round-off of the others, read so,
added 2.5 % to the reaction of a cantilever. The numbers are written with 13 significant
digits, at most 20 characters (`-1.234567890123e-100`), and the components of the nodal
loads below $10^{-13}$ of the largest are left out. An isotropic stiffness (within $10^{-6}$
of the isotropic one of its two Lamé coefficients) is written as Young's modulus and
Poisson's ratio, another as its 21 constants. The reactions of each held set of nodes are
summed in the `.dat` file (`*NODE PRINT, TOTALS=ONLY`); the reaction of a condition takes
the component $i$ of the sum over the nodes whose degree of freedom $i$ it holds.

**The stresses at the nodes.** CalculiX, as Abaqus, gives the stresses at the nodes: in each
element the stresses of its integration points extrapolated to its nodes, at each node the
mean over the elements that hold it, unweighted. The four points of the rule of the 10-node
tetrahedron (barycentric coordinates $a = (5 + 3\sqrt5)/20$ and $b = (5 - \sqrt5)/20$, exact
to the degree 2) carry a linear field exactly, and its values at the corners are
$\sigma_c = \sum_g (B^{-1})_{cg}\,\sigma_g$, $B_{gc}$ the coordinate $c$ of the point $g$:
since $a - b = 1/\sqrt5$ and $a + 3b = 1$, $B^{-1} = \sqrt5\,(I - bJ)$, with $1.927051$ on
its diagonal and $-0.309017$ elsewhere; the middle node of an edge takes the mean of its
corners. The 4-node tetrahedron gives its constant stress to its nodes. morphoGen computes
them alike (`StructuralResult.nodal_stresses`), so that the stresses of the two programs
agree as their displacements do. Where the stress is smooth they converge to it, and at a
free surface they give the peak that the means of the elements miss: the edge of a hole.

**The results file** is in the ASCII format of CGX, the post-processor of CalculiX: its
nodes, its elements with their CGX type, and blocks of nodal results, one field of one
output each (its step and increment, its time or the frequency of its mode), every value in
12 characters with six significant digits. The stresses and strains are symmetric tensors in
the order $xx, yy, zz, xy, yz, zx$ (ParaView's), morphoGen's Voigt order
$11, 22, 33, 23, 31, 12$ taking the components $0, 1, 2, 4, 5, 3$. The quadratic bricks and
wedges list the middle nodes of their vertical edges before those of their upper face, VTK
after them. Each output becomes a VTK unstructured grid with the von Mises stress
$\sqrt{\tfrac32\,s:s}$ and the principal stresses of each stress field, the outputs a
collection at their times (their numbers for the modes).

**ParaView.** The part deformed by its displacements magnified $m\,D/\max|u|$ times ($D$ the
diagonal of the part, $m = 0.05$), coloured by the field in $N$ bands of equal width between
its extreme values over the outputs, with the isolines at the bounds of the bands and the
edges of the undeformed part; one output is animated by the magnification from 0 to its
value, several by their times. Without a display, ParaView draws through a virtual one
(`xvfb-run`), unless it was built to draw off screen.

**Checked** (`tests/test_calculix.py`, `tests/test_calculix_structures.py`,
`examples/gmsh_calculix_paraview.py`): the results of CalculiX 2.24 for a 20-node brick, a
15-node wedge (four increments, then two modes) and a 10-node tetrahedron read, every middle
node halfway between the corners of its edge in VTK's order, the reactions summed from the
nodal forces equal to the totals of the `.dat` file, the times and frequencies of the
outputs; the stresses at the nodes of a pure bending of 10-node tetrahedra (a quadratic
displacement) equal to the linear stress of the beam within $10^{-9}$ of its scale; the
numbers of a deck within 20 characters. A square plate of steel, $100 \times 100 \times 1$,
with a central hole of $d = 10$ pulled by 10 MPa at both ends and held by three points:
$K_t = \sigma_{\max}/\sigma_\infty = 3.097$ (10-node tetrahedra of 3, 96 along a turn of the
hole; 3.095 with elements of 2), above the 3.03 of a long strip (Howland 1930; Heywood's
$K_t = [2 + (1 - d/W)^3]/(1 - d/W) = 3.032$, Heywood 1952) because its ends are near the
hole; a strip of 300: 3.044, and 3.153 with $d/W = 0.2$ against Howland's 3.14, within
0.5 %; Kirsch's infinite plate gives 3 (Kirsch 1898). CalculiX on the same mesh gives the
same $K_t$, the displacements within $1.1\cdot10^{-6}$ of the largest and the stresses at the
nodes within $1.1\cdot10^{-5}$ of the largest von Mises stress. A cantilever of steel
$100 \times 10 \times 10$ clamped at one end and loaded by 100 N at the other: the
deflection of its free end 0.19054 mm, between Euler-Bernoulli's $PL^3/3EI = 0.19048$ and
Timoshenko's 0.19193 (§201), the bending stress of its upper face between $L/5$ and $4L/5$
within 0.13 % of $Mc/I$; CalculiX: the same deflection, the displacements within
$2.6\cdot10^{-6}$, the stresses within $1.0\cdot10^{-5}$, the reaction of the clamp the
load.
