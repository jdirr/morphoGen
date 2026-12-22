# 198. The parenchyma of fruits: cells, air spaces and stone cells (`models.fruit`)

**The tissue.** The cortex of apple holds 23.0 % of air and that of pear 5.1 % ('Jonagold' and
'Conference', synchrotron tomography of Verboven et al. 2008). The voids of apple are large and
irregular, often larger than the cells, of lysigenous origin, and form an incompletely connected
network whose long voids run radially; those of pear are small channels of triangular to
polygonal concave sections, of schizogenous origin, a continuous network around every cell, but
between the groups of brachysclereids (stone cells, strongly lignified, that stop growing),
around which the cells grow radially (Verboven et al. 2008). The cells of the apple cortex grow
from about 50 µm at the periphery to 300 µm inside, radially elongated in radial columns (Khan
& Vincent 1990). Herremans et al. (2015) measured the cells and voids of four cultivars in 3D,
and Mebatsion et al. (2006) modelled fruit tissues by tessellations.

**The cells.** Germs placed by random sequential addition (spheres of the equivalent diameters
$d_i$ of the cells, scaled to fill 0.3 of the box) in the preimage of the box by the stretch
$A = \mathrm{diag}(t)$, $t = e^{2/3}$ along the radial axis and $e^{-1/3}$ across ($e$ the
elongation, a map that keeps volumes); the cells are the images of their Laguerre cells (weights
the squared radii). A point $x$ lies in the cell $i$ of least power distance $p_i(y) = |y -
g_i|^2 - w_i$ of $y = A^{-1}x$, at the distance $(p_j(y) - p_i(y))/(2|A^{-1}(g_j - g_i)|)$ of
the face shared with the cell $j$, in the space of the tissue.

**The air spaces.** Each cell is opened by a ball of radius $\rho$: near an edge, with $d_1 \le
d_2$ the distances to the two nearest faces, $c = m_1\cdot m_2$ the cosine of the angle of their
inward normals and $\delta_k = \rho - d_k$, the distance to the cell eroded by $\rho$ is
$\sqrt{(\delta_1^2 - 2c\,\delta_1\delta_2 + \delta_2^2)/(1-c^2)}$ when both multipliers
$G^{-1}\delta$ ($G$ the Gram matrix of the normals) are positive, $\max(\delta_1, \delta_2,
0)$ otherwise; the function of the opened cell is that distance less $\rho$, and $-d_1$ in the
eroded cell. Three cells meeting along an edge at 120° leave a channel whose section is the
concave triangle of three arcs of radius $\rho$, of area $(\sqrt3 - \pi/2)\rho^2$, a Plateau
border. A share of the porosity is taken by cavities, whole cells emptied at random; $\rho$ is
solved by bisection so that the air takes the porosity (on $1.2\cdot10^5$ random points). The
walls are the layers of half the wall thickness inside the opened cells, each cell holding its
half of the wall it shares; the stone cells are not rounded (no air between them) and their
walls are thick.

**Closed forms.** Hexagonal prisms (germs on a triangular lattice of spacing $s$) rounded by
$\rho$ leave two channels per hexagon of area $\sqrt3 s^2/2$: the porosity
$4(\sqrt3 - \pi/2)\rho^2/(\sqrt3 s^2)$; along the prisms the channels and the cells are in
parallel, $D_{zz} = \phi D_{air} + (1 - \phi) D_{cells}$. A network of straight channels in all
directions conducts a third of its porosity, $D \approx \phi D_{air}/3$. The stiffness of a
turgid tissue: the incompressible contents of the cells stretch their walls rather than bend
them (Nilsson et al. 1958; Warner, Thiel & Donald 2000). Under an affine isochoric strain
$\varepsilon$, a wall of normal $n$ stretches by $\varepsilon_m = Q\varepsilon Q$, $Q = I - n
\otimes n$; its energy $E_w t\,[\nu(\mathrm{tr}\,\varepsilon_m)^2 + (1-\nu)\,\varepsilon_m :
\varepsilon_m]/2(1-\nu^2)$ per unit area, averaged over isotropic normals ($\langle n_1^2
n_2^2\rangle = 1/15$) with $t S_V$ the volume fraction of the walls, gives

$$G_w = \frac{7 - 5\nu}{30(1-\nu^2)}\,E_w\,t S_V,$$

an upper bound of the stretching of the walls (the junctions of real cells relax). The turgor
$P$ puts the walls in tension $N$, with a mean stress of zero, $\tfrac23 N S_V = \phi_l P$
($\phi_l$ the liquid); membranes of constant tension turned and stretched by a shear carry
$\sigma_{12} = \tfrac{8}{15} N S_V \varepsilon_{12}$, so that

$$G_P = \tfrac{4}{15} N S_V = \tfrac25 \phi_l P,\qquad E = 3(G_w + G_P)$$

for the incompressible tissue (`turgid_tissue_moduli`).

**Checked** (`tests/test_food_tissues.py`). The opened right corner: a quarter disc of radius
$\rho$ cut out of it. Hexagonal prisms of spacing 10 rounded by $\rho = 2$: the porosity of the
closed form within 0.003 ($4\cdot10^5$ random points); the FFT diffusivity along the prisms
(voxels of 0.25, the air 1, the cells $10^{-4}$) the rule of mixtures within $10^{-3}$, and
across them less than a fifth of it. Apple (cells of 60 elongated by 1.8 along $x$, 23 % of air,
half in cavities): the porosity within 0.01 on fresh points; the mean chords of the cells along
$x$ over those across, the elongation $1.8$ within 25 %. Pear (cells of 40, 5.1 % of air, a
tenth of stone cells of 15 with walls of 5 in groups of 100): the porosity within 0.006, the
groups within 0.04 of their fraction, no air between the stone cells, their walls a larger share
of them than those of the parenchyma. The affine moduli against the mean over $2\cdot10^4$
normals of a Fibonacci sphere of the energy of the walls, to $10^{-3}$, and of the stress of
tensed membranes turned by a shear (a central difference), to $10^{-4}$. The templates:
`food_apple` (cells of 150 ± 40 µm elongated radially by 1.6, walls of 2 µm, 23 % of air, half
in cavities) and `food_pear` (cells of 70 ± 15 µm, 5.1 % of air, groups of stone cells of 150 µm
at 8 %); the cell sizes, elongations, walls, shares of cavities and the stone cells are
assumptions.

**The air and its oxygen** (`examples/food_tissues.py`; oxygen diffusing at $2.0\cdot10^{-5}$
m²/s in air and $2.0\cdot10^{-9}$ m²/s in water, the walls and the cells taken as water). The
apple of the template (a cube of 800 µm, voxels of 10 µm): 0.231 of air, 0.99 of it in one
cluster, $D/D_{air}$ = 0.097 along the radial axis and 0.062 and 0.066 across, against $\phi/3 =
0.076$: the elongated cells open the radial direction. The pear (a cube of 300 µm, voxels of 2
µm, which the thin channels need): 0.051 of air, 0.966 of it in one network crossing the cube
along its three axes, as the continuous network of pear (Verboven et al. 2008), and $D/D_{air}$
= 0.0162, 0.0158 and 0.0160, 0.93 to 0.95 of the network of straight channels, $\phi/3 =
0.0171$. The apple of the model is connected where Verboven et al. (2008) saw an incompletely
connected network: its cavities, whole cells taken at random, and its wide channels meet.
