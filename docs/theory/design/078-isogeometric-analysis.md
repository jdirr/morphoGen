# 78. Isogeometric analysis (`iga`)

**The idea** (Hughes, Cottrell & Bazilevs 2005). A computer-aided design describes a
shape by splines; a finite element mesh approximates it by polynomial pieces, and the
analysis then knows a polyhedron (§76 puts the nodes of the 10-node tetrahedra back on
the surfaces). Isogeometric analysis takes the functions of the design as those of the
analysis: the geometry is exact at every refinement, and the unknowns are as smooth as
the splines — which gives more accuracy per unknown than finite elements of the same
degree, whose functions are only continuous.

**B-splines** (`iga.basis`; Piegl & Tiller 1997). A knot vector $U = (u_0 \le \dots \le
u_m)$ and a degree $p$ define $n = m - p$ functions by the recurrence of Cox and de Boor,

$$N_{i,0}(u) = 1_{[u_i, u_{i+1})}(u),\qquad N_{i,p}(u) = \frac{u - u_i}{u_{i+p} - u_i}
N_{i,p-1}(u) + \frac{u_{i+p+1} - u}{u_{i+p+1} - u_{i+1}} N_{i+1,p-1}(u),$$

non-negative, summing to one, each on $p + 1$ spans, $p - k$ times differentiable at a
knot repeated $k$ times; $N'_{i,p} = p\,[N_{i,p-1}/(u_{i+p} - u_i) -
N_{i+1,p-1}/(u_{i+p+1} - u_{i+1})]$. Open knot vectors (end knots repeated $p + 1$
times) make them interpolate at the ends. In a span only $p + 1$ functions are
non-zero: they are computed together, for all the points at once.

**NURBS** (`iga.geometry`). With control points $P_a$ and weights $w_a > 0$, and $N_a$
the products of the functions of each direction,

$$x(\xi) = \sum_a R_a(\xi) P_a,\qquad R_a = \frac{N_a w_a}{\sum_b N_b w_b}:$$

a rational patch — a surface of the plane, or a solid. An arc of half-angle $\alpha$ is
exactly the curve of degree 2 of its ends and of the point where their tangents meet,
with the weights $(1, \cos\alpha, 1)$; an ellipse is the image of a circle by a linear
map of its control points. A `Multipatch` assembles patches that share whole sides:
their control points there are those of the assembly.

**Refinement.** The space of a knot vector contains that of a coarser one (*h*:
knots inserted) and that of a lower degree with the same continuity (*p*: every knot
repeated once more); raising the degree before cutting the elements (*k*) keeps the
continuity $C^{p-1}$ across the new knots. A function keeps its shape and gets new
coefficients, linear in the old ones, $c' = T c$; `basis.embedding` finds $T$ by matching
the two expansions at the Gauss points of the new elements, where they agree exactly
since the spaces are nested (whatever the continuity). A rational patch is refined
through its homogeneous control points $(w P, w)$, and for given weights the new
control points are linear in the old ones: $Q = \mathrm{diag}(T w)^{-1}\, T\,
\mathrm{diag}(w)\, P$ (`Multipatch.refinement`), the map from a design to its analysis
(§79).

**Analysis** (`iga.analysis`). The unknowns are attached to the control points, $u =
\sum_a R_a u_a$; the elements are the knot spans, integrated by $p + 1$ Gauss points per
direction. At a point the Jacobian is $J = \sum_a P_a \otimes \partial R_a/\partial\xi$
and $\partial R_a/\partial x = \partial R_a/\partial\xi\, J^{-1}$; the stiffness is
$\sum\!\int B^T D B \det J\, d\xi$ as for finite elements (elasticity in plane strain,
plane stress — the condensation of the three-dimensional law at zero out-of-plane
stresses — or in space; conduction). The functions of an open knot vector interpolate at
the ends of a patch, so that the trace of a field on a side depends on the control points
of that side only: a uniform value there, or the equality of two matching sides, is
prescribed on them exactly. Tractions are integrated on the sides, with the outward
normal taken from the direction of the patch that leaves it.

**Periodic cells** (`iga.homogenization`). A cell is an assembly whose box has matching
control points on opposite sides (`shapes.cell_with_hole`: four patches from the sides to
the arcs of a hole). With $L_I = \int B^T D E_I$ the forces of the unit strains and the
periodic fluctuations $K\chi_I = -L_I$, fixed at one control point,

$$C_{IJ} = \frac{1}{|Y|}\Big(\int D_{IJ}\, dY + L_I\cdot\chi_J\Big),$$

$|Y|$ the area of the box, holes included; in plane strain it is the plane block of the
stiffness of the extruded cell.

**Cells of any lattice.** The cell need not be a box. Given the periods of the medium
(`lattice`: one vector per row), a cell is any set of patches that tiles the plane (the
space) by these translations: the control points of its boundary that are a period
apart — a combination of the periods with the coefficients $-1$, $0$, $1$ — are one, and
$|Y| = |\det(\text{lattice})|$. Nothing else changes: the uniform strains load the
patches, the fluctuations are periodic. A parallelogram is the cell of an oblique
lattice (`cell_with_hole` with two vectors: the rhombus of a hexagonal array of holes);
and a pattern whose natural pieces no straight line separates keeps them whole. In the
sheet of `alternating_holes` — elliptic holes at the nodes of a square lattice of spacing
$d$, elongated in turn along its two axes — the sheet left between four holes is a square
*grain*, held to its neighbours by the ligaments between the tip of a hole and the flank
of the next, of width $d - a - b$ for the half-axes $a$ and $b$. The cell is two grains
side by side, of periods $(d, d)$ and $(d, -d)$; each grain is eight patches around its
centre, two along each of its four quarters of holes, from the arc of the hole to a
curve that joins the centre of the grain to the middle of a ligament and crosses it
squarely, so that the patches stay well shaped down to the thinnest ligaments.

**Images.** An assembly of surfaces gives its image on a grid (`Multipatch.voxelize`):
each pixel takes the phase of the patch that holds its centre — the patches drawn as
polygons, with their copies by the periods of the lattice —, the holes a phase of their
own. Over a box that is a period of the medium the image is periodic: the shape goes to
the voxel solvers, to the nonlinear behaviours and to the exports like any other
microstructure.

**Validation** (`tests/test_iga.py`). The functions against the recurrence written in
full, their derivatives against central differences, the embeddings (rows that sum to
one, functions kept to $10^{-12}$). A ring has its radii to $10^{-14}$ at any refinement,
and the quarter of a ring its area to $10^{-7}$ (the Gauss rule on rational functions).
Patch test on curved rational patches: $10^{-7}$ with $p + 1$ points, $10^{-11}$ with
three more (plane strain, plane stress; a solid). *Lamé's thick-walled cylinder* with its
exact geometry: orders 3 and 2 for the displacement and the stresses with quadratic
functions, 4 and 3 with cubic ones; the same cylinder as a solid within 0.1 %. *Kirsch's
plate with a hole* under the exact tractions of the infinite plate: the energy error falls
at the order 3 with cubic functions ($9\cdot10^{-4}$ with 1,400 unknowns), and the stress
at the top of the hole is 3.006 times the tension. A homogeneous cell and a laminate have
their exact tensors ($10^{-12}$), in elasticity and conduction. *A square cell with a
circular hole* of a fifth of its area, in plane strain, against the curved 10-node
tetrahedra of the same cell as a solid:

| | unknowns | $C_{11}$ | $C_{12}$ | $C_{66}$ |
|---|---:|---:|---:|---:|
| isogeometric, cubic | 880 | 769.89 | 266.23 | 194.68 |
| isogeometric, quadratic | 720 | 769.92 | 266.21 | 194.73 |
| finite elements (§76) | 68,000 | 770.10 | 266.21 | 194.92 |
| finite elements (§76) | 158,000 | 769.96 | 266.20 | 194.76 |

($E = 1000$, $\nu = 0.3$): the two discretizations agree within 0.05 %, the finite
elements coming down to the isogeometric values as their mesh is refined.

*Cells of any lattice.* The square cell with an inclined elliptic hole, with one of its
four patches moved by a period (no longer a box), or two of them and another basis of
the same lattice: the same tensor to $10^{-13}$; the cell and its neighbour as one cell
of twice the period: the same. *Arrays of circular holes.* The conductivity of a sheet
with non-conducting discs of area fraction $f$ on a square and on a hexagonal lattice is
known as a series (Perrins, McKenzie & McPhedran 1979):

$$\frac{k^*}{k} = 1 - \frac{2f}{1 + f - \dfrac{0.305827 f^4}{1 - 1.402958 f^8} -
0.013362 f^8}\ \text{(square)},\qquad 1 - \frac{2f}{1 + f - \dfrac{0.075422 f^6}{1 -
1.060283 f^{12}} - 0.000076 f^{12}}\ \text{(hexagonal)}.$$

With cubic functions and 880 unknowns, the box and the rhombus of 60 degrees give

| array | radius / spacing | isogeometric | series | Maxwell, $1 - 2f/(1+f)$ |
|---|---:|---:|---:|---:|
| square | 0.30 | 0.5584855 | 0.5584854 | 0.55916 |
| hexagonal | 0.30 | 0.5077120 | 0.5077115 | 0.50775 |
| hexagonal | 0.40 | 0.264148, 0.264150 | 0.264145 | 0.26549 |

(the two values of the last row are those along the two axes: the array is isotropic).
The elastic stiffness of the hexagonal array is isotropic as well: $C_{66}$ differs from
$(C_{11} - C_{12})/2$ by 3.7 %, 0.36 % and 0.007 % as the elements are cut in 2, 4 and 8
(a radius of 0.35). *The sheet with alternating holes* has its fraction of material,
$1 - \pi a b/d^2$, to $10^{-8}$, and a stiffness with the symmetries of the square
($C_{11} = C_{22}$, $C_{16} = C_{26} = 0$ to round-off). With circular holes it is the
square array, and its two grains on their oblique lattice give the stiffness of the box
with one hole to $6\cdot10^{-7}$ — two assemblies and two ways to the periodicity that
share nothing. Thin ligaments make it auxetic (the rotating squares of Grima & Evans
2000; Bertoldi et al. 2010; Taylor et al. 2014); in plane stress, for $E = 1000$ and
$\nu = 0.3$:

| half-axes $a$, $b$ | ligament | $E_1$ | $\nu_{12}$ |
|---|---:|---:|---:|
| 0.25, 0.25 | 0.50 | 616.8 | 0.266 |
| 0.45, 0.10 | 0.45 | 416.0 | -0.074 |
| 0.60, 0.10 | 0.30 | 157.2 | -0.530 |
| 0.70, 0.08 | 0.22 | 63.3 | -0.765 |
| 0.85, 0.05 | 0.10 | 8.1 | -0.950 |
| 0.90, 0.03 | 0.07 | 3.4 | -0.975 |

(2,274 unknowns; with 10,874 the ratio of the ligament 0.10 is -0.9505 and its modulus
8.07). By another method altogether — the square of four holes as an image of $256^2$
voxels with voids (`voxelize`), solved by the FFT solver in plane strain — the holes 0.6
by 0.1 give $C_{11} = 231.9$, $C_{12} = -119.2$, $C_{66} = 99.9$ for 233.5, $-119.1$ and
100.5 here.
