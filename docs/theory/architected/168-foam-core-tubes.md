# 168. Foam-core tubes: porcupine quills, the rachis of feathers and the toucan beak (`models.foam_core`)

**The structure.** Porcupine quills are tubes of α-keratin, a stiff cortex around a core of
closed-cell foam, an assembly that keeps the flexural strength of the quill for little weight
(Wang et al. 2016, Fig. 26). The quills of the African porcupine are 35 to 50 cm long and hold
stiffeners, radial walls attached to the cortex that extend towards the centre, the foam
filling the rest; those of the American porcupine are 8 to 10 cm long, without stiffeners,
the cells of their foam larger at the centre than near the cortex. The cortex is layered: in
the American quill, an outer layer of smooth fracture, a middle layer of fibres along the
quill and a thin inner layer (Wang et al. 2016, Fig. 27). In compression the whole quills
reach 185.2 MPa (African) and 62.9 MPa (American) against 132.3 and 20.5 MPa for their
cortex alone (Wang et al. 2016, Fig. 28, after Yang & McKittrick 2013; 135.2 MPa in the text
for the African cortex); the foam of the African quill has a modulus of 27.4 MPa and a plateau
of 1.5 MPa. The article predicts the local buckling of the cortex by Eq. 9, an isotropic thin
tube: 83.9 MPa for $E$ = 2.6 GPa (African) and 26.0 MPa for $E$ = 1 GPa (American); the
African cortex, whose fibres run along the quill, is far stronger than this. The shaft of a
flight feather is a hollow circular calamus that turns into a rachis filled with foam, its
section rectangular from about 20 % of its length (Sullivan et al. 2017; Wang et al. 2016, Fig.
49), its dorsal and ventral walls thicker than its lateral ones. Its cortex is a thin outer
layer of circumferential fibres over a thick inner layer of fibres along the rachis, about 6
µm across; its medulla a foam of closed cells 20 to 30 µm across whose walls are porous and
fibrous (Wang et al. 2016, Fig. 50); the lateral walls hold crossed fibres at ±45 degrees
(Sullivan et al. 2017). The foam weighs 0.037 to 0.08 g/cm³ against 0.66 to 0.81 g/cm³ for
the cortex, its modulus is 0.01 to 0.03 GPa against 2.5 to 6.5 GPa, and it provides 96 % of
the transverse compressive rigidity of the rachis (Sullivan et al. 2017). The beak of the
toucan is a shell of keratin scales 0.5 to 0.75 mm thick, of modulus 1.4 GPa (Wang et al.
2016, Figs. 56 and 57), over a foam of bone: rods about 200 µm thick between closed cells
about 1 mm across sealed by membranes, at a relative density of 0.06 to 0.07 (Chen et al.
2012, section 5.2).

**The model.** The tube runs along the axis $\mathbf z$ (`axis`), centred in the section of the
box ($u$ and $v$ its two other axes). Its outer section is a circle of radius $r$ (`radius`),
or with `half_widths` $(b_u, b_v)$ a rectangle whose corners are rounded with $r$; its signed
distance is exact,

$$d(\mathbf p) = \left|\max(\mathbf q, 0)\right| + \min\left(\max(q_u, q_v), 0\right) - r,\qquad q_i = |p_i| - (b_i - r).$$

The cortex (phase 1) is the band of thickness $t$ (`cortex_thickness`) inside it: the inner
parallel set at the depth $t$ is the rounded rectangle of half-widths $b_i - t$ and corner
radius $\max(r - t, 0)$, so that $\max(d_{out}, -d_{in})$ is the exact signed distance to the
cortex. The cortex is made of layers, from the outside inward, of shares `layer_fractions` of
$t$ (equal by default), whose fibres wind at the angles $\mu_k$ of `layer_angles` from the axis
(90: around the tube, 0: along it, positive angles right-handed helices); each layer is cut into
`sectors` $S$ by the direction of the outward normal $\mathbf n$ of the outer boundary at the
nearest point of a point, the sector $k$ around the angle $2\pi k/S$ from $u$ (the four flat
walls of a rectangle each in one sector when $S$ is a multiple of 4). Each sector is a label
whose frame has its axis 1 along $\mathbf n$ and its axis 3 along the fibres $\mathbf f =
\cos\mu\,\mathbf z + \sin\mu\,\mathbf z\times\mathbf n$, as the lamellae of the tubules (§167).
`stiffeners` radial walls of thickness `stiffener_thickness` (phase 2) start on the cortex at
the angles $\theta_0 + 2\pi k/n$ ($\theta_0$ at random) and reach `stiffener_depth` of the way
to the centre, each the half-strip $\{s \ge s_k, |w| \le h/2\}$ of the core in its axes.

The core is a foam of cells closed in the section and prismatic along the axis: the Laguerre
cells of germs placed by random sequential addition, each germ the centre of a disc of
diameter $\kappa\,d_J(\mathbf x)$ that overlaps no other, $d_J = 0.777\,s$ the jamming distance of
discs as many as the hexagons of the local width $s$ (`regularity` $\kappa$; Poisson germs and
Voronoi cells for $\kappa = 0$), its weight the square of its radius. The local width of the cells is
$s(\delta) = s_0(1 + g\,\delta/D)$, $s_0$ the `cell_size` next to the cortex, $\delta$ the depth
in the core and $D$ that of its centre (`size_gradient` $g$: the cells of the American quill,
larger at the centre); the germs are as many as the hexagons of the local width that tile the
core, $N = \int_0^D P(\delta)\,d\delta / (\tfrac{\sqrt3}{2} s(\delta)^2)$ ($P$ the perimeter of the
inner parallel set at the depth $\delta$, a Gauss quadrature), and their candidates are drawn
with the density $1/s^2$. A point of the core within $w/2$ of an edge shared by two cells
(`wall_thickness` $w$) is a wall (phase 2), the rest a lumen (phase 0, with the outside of the
tube): the cortex closes the cells beside it. The distance of a point of the cell $i$ to its
edges is the smallest distance to the radical lines of its neighbours, $(p_j(\mathbf x) -
p_i(\mathbf x))/(2|\mathbf g_j - \mathbf g_i|)$ with $p_i = |\mathbf x - \mathbf g_i|^2 - w_i$ as in
§4: the neighbours of each cell are its nearest germs in power distance,
completed until no germ is nearer than its own to a vertex of the cell (the difference of two
power distances is affine, so that a germ that cuts a convex cell is nearer at one of its
vertices). The implicit functions: $\max(d_{out}, -d_{in})$ for the cortex, $\max(d_{in},
\min(e - w/2, d_s))$ for the walls and stiffeners ($e$ the distance to the edges of the cells,
$d_s$ the signed distance to the stiffeners) and $\min(-d_{out}, \max(d_{in}, -\min(e - w/2,
d_s)))$ for the void: each negative in its phase, all of slope 1 at most. Labels: the outside
(0), the sectors of the layers of the cortex, then the cells of the core (a hollow core,
`cell_size` 0, is one).

**Closed forms.** The fractions are exact. A rounded rectangle has the area $4b_ub_v - (4 -
\pi)r^2$, so that the cortex and each of its layers are differences of two areas. Each cell,
the polygon of its radical lines shifted inward by $w/2$, is cut by the core: by the rectangle
of its half-widths, then, in the square of each rounded corner, less what lies outside its
disc; a convex polygon within a disc is the sum over its edges of the signed areas of the
triangles they make with the centre, straight where they lie inside the disc and sectors of it
where they lie outside. The stiffeners are polygons cut by the core in the same way, and the
lumens lose what of them the stiffeners cross. Along the tube, isotropic phases of one
Poisson's ratio carry uniform strains (the interfaces are parallel to the axis): the axial
Young's modulus is the rule of mixtures $E_\parallel = \sum_k\phi_kE_k$ (`axial_modulus`), and
the foam alone the faces of Gibson and Ashby's closed cells,

$$\frac{E^*}{E_s} = \phi^2\left(\frac{\rho^*}{\rho_s}\right)^2 + (1 - \phi)\frac{\rho^*}{\rho_s} + \frac{P_0(1 - 2\nu^*)}{E_s(1 - \rho^*/\rho_s)}$$

(Chen et al. 2012, Eq. 1.2, `closed_cell_modulus`; $\phi$ the share of the solid in the edges
of the cells, $P_0$ the pressure of their gas) at $\phi = 0$, without gas: $\rho^*/\rho_s$,
exactly. A cortex of layers turned by their fibres, stretched along the tube and free across
its wall (a periodic tube does not twist), is a laminate in its plane: $A = \sum_k\phi_kQ_k(\mu_k)$
over the plane-stress stiffnesses of the layers in the axes (axis, tangent) of the wall and
$E_c = A_{11} - A_{12}^2/A_{22}$ (`cortex_axial_modulus`, the formula of the walls of wood cells,
§160): exact for isotropic layers, a thin-wall estimate for the others. The section of the
cortex has the area $A$, the second moments $I_u = \int v^2\,dA$, $I_v = \int u^2\,dA$ and the
polar moment $J = I_u + I_v$ (`section_moments`): for the circle of outer radius $R$ and inner
radius $R_i = R - t$,

$$I = \frac{\pi(R^4 - R_i^4)}{4},\qquad J = \frac{\pi(R^4 - R_i^4)}{2}$$

(Sullivan et al. 2017, Eqs. 6 and 7); a rounded rectangle is its rectangle, $\tfrac43 b_ub_v^3$,
less the four spandrels of its corners, each $\tfrac r3(b_v^3 - c^3) - [c^2\tfrac{\pi r^2}{4} +
\tfrac23 cr^3 + \tfrac{\pi r^4}{16}]$ with $c = b_v - r$ (the square of the corner less the
quarter disc). $J$ is the torsion constant of the circular tube and bounds that of the others
from above. Under axial compression, a thin cylindrical tube buckles locally at

$$\sigma_{cr} = \frac{E}{(a/t)\sqrt{3(1 - \nu^2)}}$$

(Wang et al. 2016, Eq. 9; Timoshenko & Gere 1961), $a$ the radius of the middle of the wall
(`local_buckling_stress`). An elastic core raises it: with $A = a/t$ and $L = \lambda_{cr}/t$
($\lambda_{cr}$ the half wavelength over $\pi$),

$$\sigma_{cr} = \frac{Et}{a}\left(\frac{1}{12(1 - \nu^2)}\frac{A}{L^2} + \frac{L^2}{A} + \frac{2}{(3 - \nu_c)(1 + \nu_c)}\frac{E_c}{E}AL\right)$$

minimal over $L$ (Karam & Gibson 1995; Chen et al. 2012, Eq. 1.6; `foam_filled_buckling`) at
the one positive root of $2L^4/A + kE_cAL^3/E - A/(6(1 - \nu^2)) = 0$, $k = 2/((3 - \nu_c)(1 +
\nu_c))$, bracketed and found by Brent's method. Without a core it is Eq. 9, at $L^2 =
A/\sqrt{12(1 - \nu^2)}$; for thin tubes the core is an elastic foundation of a flat wall, $L =
[6(1 - \nu^2)k]^{-1/3}(E/E_c)^{1/3} = 0.685\,(E/E_c)^{1/3}$ for $\nu = \nu_c = 0.3$ (the 0.69 of
Eq. 1.7), at the stress $\tfrac32kE_cL$ of a wrinkling face.

**Checked** (`tests/test_foam_core.py`, 20 tests, 6 s; one more, of 25 s, marked slow). The
article gives $E$ and $\nu$ for Eq. 9, not the radii and thicknesses of its "geometrical
measurements": its two predictions give $a/t$ = 18.76 (African) and 23.28 (American), and
these give back 83.9 and 26.0 MPa; the cortices measured are 1.58 times (1.61 with the 135.2
MPa of the text) and 0.79 times as strong. Karam and Gibson: Eq. 9 and its wavelength without
a core to $10^{-12}$; at $a/t = 10^6$ the wavelength of the foundation to $4\cdot10^{-10}$ and
the stress of the wrinkling face. The foam of the African quill (27.4 MPa) under its cortex
gives 119.2 MPa, 1.421 times Eq. 9, against 1.400 for the measured whole quill over its cortex
(185.2/132.3), its wave 2.16 $t$ long against the 3.12 $t$ of the foundation of Eq. 1.7; the
same foam under the American cortex gives 61.5 MPa, against 62.9 MPa measured on the whole
quill (its own foam is not measured). Gibson and Ashby: $\rho$ for faces alone, $\rho^2$ for
edges alone, and the term of the gas. The section moments: those of the circle exactly
(Sullivan et al. 2017, Eqs. 6 and 7), of a rectangle of sharp corners to $10^{-9}$, of a
stadium those of its circle, and those of the cortex of a rounded rectangle against $10^6$
random points within 4.5 standard errors (outside the tests, four sections against a
stratified quadrature of $1.6\cdot10^7$ points within $5\cdot10^{-5}$). The fractions of four
tubes (a circle with a gradient and four stiffeners, a rectangle whose inner corners are sharp
with six stiffeners, a rounded rectangle of Poisson germs, a hollow tube with three
stiffeners), periodic or not: the cells partition
the core but the stiffeners to $10^{-12}$, and the exact fractions agree with $5\cdot10^5$
random points within 4.5 standard errors. The voxels, the labels and the implicit functions
agree with the point queries; the function of the cortex along a line has a slope of 1 and
reaches $-t/2$ at the middle of the wall; the points beyond the faces of a periodic box are
their images. The fibres of the outer layer run around the tube (counterclockwise seen from
$+\mathbf z$), those of an inner layer along it, those of a helix at 35 degrees right-handed;
points of the four flat walls of a rounded rectangle lie in the sectors of their normals. The
cells of a circle of radius 10 (cells of 0.8 next to the cortex, 4 realizations): 512, 314 and
231 cells for $g$ = 0, 1 and 2 (511.5, 313.9 and 230.6 hexagons); the cells of the inner
third of the depth 1.02, 1.58 and 1.97 times as wide as those of the outer third, against
1.00, 1.55 and 2.02 for the law weighted by the density of the germs; their walls 2.6, 1.5 and
0.8 % above those of regular hexagons of the local width (0.148 against 0.144 for $g = 0$).
Five stiffeners in a hollow circle: their area in closed form to $10^{-12}$, the points of a
stiffener beyond its end in phase 2 and before it void.

The FFT solver (`homogenize`; the cortex of 2.6 GPa, the walls of 1.3 GPa, $\nu = 0.3$, the
lumens and the outside void, a slab of one voxel along the tube):

* along the tube, the rule of mixtures of the fractions of the voxels to $10^{-11}$ (0.43559
  GPa; the exact fractions give 0.42851 GPa, the walls of 0.12 being sampled by voxels of
  0.167); the foam alone (the cortex void), the faces of Eq. 1.2 at the relative density of the
  voxels to $10^{-6}$;
* a cortex of fibres along the tube (a transversely isotropic layer of 3.3 GPa along its
  fibres and 1 GPa across, the Poisson's ratio of a stretch along them 0.3, turned by the
  labels): the laminate of the cortex, 3.3 GPa, and the rule of mixtures of the voxels to
  $10^{-10}$; the laminate of fibres around the tube is the 1 GPa across them;
* the quill of the slow test (below): 0.16722 GPa along it, the rule of mixtures of the voxels
  of 5 µm to $3\cdot10^{-9}$ and of the exact fractions (0.16711 GPa) to 0.07 %.

The tube is free across in the void of the box: its moduli across vanish, and the solver
converges slowly to them: with a tolerance of $10^{-4}$, the modulus along the tube stays within
$3\cdot10^{-7}$ of the rule of mixtures of the voxels in the cases tried, 2.5 times faster than
with the default $10^{-8}$ (a quill of $205^2$ voxels: 22 s against 57 s).

**Beyond the tests.** An oriented cortex (the transversely isotropic layer above, walls of 1
GPa; a tube of radius 3.5 and cortex 0.5 in a box of 8, voxels of 1/16): fibres around the
tube in the outer fifth and along it in the rest give 0.5433 GPa by FFT against 0.5430 GPa for
the laminate of the cortex and the rule of mixtures of the voxels (0.05 %); helices at ±30
degrees 0.4060 against 0.4049 GPa (0.3 %); fibres around the tube only 0.2555 against 0.2517
GPa (1.5 %): stretched along the tube, the cortex then contracts around it by 0.09 of the
strain, the walls of the foam by 0.3, and the laminate of the cortex alone leaves out how the
two hold each other. The template `foam_core_tube` (the quill of the American porcupine: 1.6
mm across, a reading of Fig. 26e; $a/t$ = 23.3, for which Eq. 9
gives the 26.0 MPa of the article; cells 45 µm wide next to the cortex and 81 µm at the centre,
walls of 4 µm, an assumption; isotropic keratin of 1 GPa; voxels of 8 µm; 5 s): 698 cells, 54
µm wide on average, those of the inner third of the core 1.47 times as wide as those of the
outer third; the cortex takes 0.0646 of the box and the walls 0.1026 (0.0647 and 0.1026 on the
voxels), a relative density of 0.142 for the foam; the FFT gives 0.1673 GPa along the quill,
the rule of mixtures of the voxels to $3\cdot10^{-9}$ (0.1672 GPa with the exact fractions). A
foam of 27.4 MPa under this cortex (that of the African quill) raises its local buckling from
26.0 to 61.5 MPa by Karam and Gibson, against 62.9 MPa measured on the whole quill. With faces
alone, Eq. 1.2 would need a relative density of 0.011 for 27.4 MPa with walls of 2.6 GPa, far
below the 0.14 of the walls assumed here: the walls of these foams are thinner, or carry their
solid in their edges, which the articles do not measure.
