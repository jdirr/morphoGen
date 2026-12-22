# 166. Crossed-lamellar structures: the alternating laths of mollusc shells (`models.crossed_lamellar`)

**The structure.** The crossed-lamellar structure makes most of the shells of gastropods and
bivalves, in more than 90 % of the species of molluscs; it is aragonite with very little organic
matter (about 1 wt% in the conch *Strombus gigas*, about 5 wt% in nacre), and its work of
fracture in flexure is about ten times that of nacre (Li et al. 2017, after Kuhn-Spearing et al.
1996). In the conch, three macrolayers stack through the thickness of the shell in a 0/90/0
arrangement: the first-order lamellae of the middle layer are turned by 90 degrees from those
of the inner and outer layers (Li et al. 2017, Fig. 1b; Meyers et al. 2008, section 6.2.2). The
first-order lamellae are slabs normal to the surface of the shell, 5 to 60 µm thick in the
conch (Li et al. 2017, Table 1), of uneven thickness, with curved boundaries; each holds
second-order lamellae, long laths stacked in parallel (5 to 30 µm thick in the conch), made of
third-order lamellae, single crystals of aragonite 60 to 130 nm thick, each wrapped in its
organic envelope (0.1 wt%, Meyers et al. 2008). The laths of neighbouring first-order lamellae
dip in opposite directions: the second-order lamellar interfaces at 45 degrees that deflect the
channel cracks in the conch (Meyers et al. 2008), laths almost perpendicular from one lamella
to the next (Li et al. 2017). In the platelet-like structure of the clam *Saxidomus
purpuratus*, domains 10 to 70 µm wide of lamellae 200 to 600 nm thick alternate in at least two
orientations (Chen et al. 2012, section 3.1.2.1), crossing at 120 degrees (Li et al. 2017, after
Yang et al. 2011). The articles give the geometry of the structure and its strengths, not a
model of its stiffness: the model checks its geometry exactly, and its stiffness against the
theory of laminates.

**The model.** The axis $\mathbf z$ (`axis`) is the normal of the shell. The macrolayers fill the
box along it, in the proportions `layer_fractions`; the first-order lamellae of the macrolayer
$k$ run along $\mathbf e_k$, one of the two axes of the box in the plane of the shell (`layers`:
0 or 90 degrees), and stack along $\mathbf n_k = \mathbf z \times \mathbf e_k$. Their thicknesses
$t_j$ are drawn from `lamella_thickness`: a stationary renewal sequence along $\mathbf n_k$ in a
box that is not periodic (the lamella over the lower face drawn from the length-biased law, as
in `random_laminate`), an even number of lamellae filling the length $L_n$ of a periodic box
(the excess of each thickness over the smallest allowed $t_{min}$ scaled by the common factor
$(L_n - Nt_{min})/(\sum_j t_j - Nt_{min})$), so that the signs alternate around the box. With
`irregularity` $\epsilon$, the boundary $i$ of a macrolayer moves along $\mathbf n_k$ by

$$\delta_i(z) = A_i \sum_{h=1}^{3} c_{ih} \sin(h\omega z + \theta_{ih}),\qquad \sum_h c_{ih} = 1,\qquad A_i = \frac{\epsilon}{2}\,\min(t_{i-1}, t_i),$$

random weights $c_{ih} \propto U/h$ and phases $\theta_{ih}$, $\omega = 2\pi m/H_k$ for the whole
number $m$ of periods `wavelength` closest to the height $H_k$ of the macrolayer (one by
default): the lamella $j$ is $t_j + \delta_{j+1} - \delta_j \ge (1 - \epsilon)t_j$ thick at
every height, and $t_j$ on average over the height. In the lamella $j$ the laths run along
$\mathbf a_j = \cos\varphi\,\mathbf e + s_j\sin\varphi\,\mathbf z$, the sign $s_j = \pm 1$
alternating from one lamella to the next (the first at random): the laths of neighbouring
lamellae cross at $2\varphi$ (`dip` $\varphi$). With `lath_thickness`, the laths are slabs normal
to $\mathbf b_j = -s_j\sin\varphi\,\mathbf e + \cos\varphi\,\mathbf z$, their thicknesses drawn
along $\mathbf b_j$ for each lamella; $(\mathbf n, \mathbf b_j, \mathbf a_j)$ is right-handed,
the frame of the label of the lath (the axis 3 of a crystal along the laths, the axis 1 across
the first-order lamella). In a periodic box, a translation $L_e\mathbf e$ moves the
coordinate $q = \mathbf b_j\cdot\mathbf x$ by $\mp L_e\sin\varphi$: the laths of each lamella
form a sequence of period $P_2 = L_e\sin\varphi$. A single macrolayer is periodic along the
axis too, which asks $P_2$ to divide $H\cos\varphi$: the realization takes the dip closest to
$\varphi$ among $\tan\varphi' = pH/(qL_e)$ (integers $p$, $q$) whose period $P_2 = L_e
\sin\varphi'/p$ holds four mean laths at least ($p = q = 1$ in a smaller box), and a box of
height $L_e\tan\varphi$ keeps it. The organic matter (phase 0) lies within
`interface_thickness`$/2 = h_1/2$ of the boundaries of the lamellae along $\mathbf n$ and
within `lath_interface`$/2 = h_2/2$ of those of the laths along $\mathbf b_j$; the thicknesses
are drawn above $t_{min} = h_1/(1-\epsilon)$ and $h_2$ (by rejection), so that every lamella and
lath keeps its mineral. Phase 1 is the mineral of the lamellae of $s_j = +1$, phase 2 that of
the others. The implicit function of the organic matter is $\min(d_1 - h_1/2, d_2 - h_2/2)$,
$d_1$ and $d_2$ the distances along $\mathbf n$ and $\mathbf b_j$ to the nearer boundaries of
the lamella and of the lath; that of the phase of the lamella $\max(h_1/2 - d_1, h_2/2 - d_2)$,
and of the other phase $d_1 + h_1/2$ (a lower bound of the distance to it), the terms of
absent organic matter left out (but $-d_1$).

**Exact fractions.** In a periodic box each lamella $j$ of the macrolayer $k$ holds $h_1 L_e
H_k$ of organic matter along its boundaries and a core of $(t_j - h_1)L_eH_k$ (the
undulation, whole periods of sines, does not change it); at every height the core spans a whole
period of its laths along $\mathbf e$, of which the organic matter takes $N_j h_2/P_2$ ($N_j$
laths in the period). In a box that is not periodic the lamellae and the laths are cut by its
faces; with $\alpha = -s_j\sin\varphi$, $\beta = \cos\varphi$, $g$ the indicator of the
organic matter along $q$, $G$ its length below $q$ and $G_2$ the primitive of $G$ (piecewise
quadratic),

$$\int_0^{H_k}\!\!\int_0^{L_e} g(\alpha t + \beta z)\,dt\,dz = \frac{G_2(\alpha L_e + \beta H_k) - G_2(\alpha L_e) - G_2(\beta H_k) + G_2(0)}{\alpha\beta},$$

times the width of the core in the box; irregular lamellae there take a Gauss quadrature along
the axis (512 panels of 8 points) of their widths and of $G$.

**Laminates of laminates.** Homogeneous layers whose interfaces are planes normal to $\mathbf m$
carry uniform fields, the strains in the planes and the stresses on them being continuous:
in axes whose third is $\mathbf m$, with $N$ the components 33, 23, 31, $T$ the components 11,
22, 12 and $\langle\cdot\rangle$ the means over the layers (Backus 1962),

$$C_{NN} = \langle C_{NN}^{-1}\rangle^{-1},\quad C_{NT} = C_{NN}\langle C_{NN}^{-1}C_{NT}\rangle,\quad C_{TT} = \langle C_{TT} - C_{TN}C_{NN}^{-1}C_{NT}\rangle + \langle C_{TN}C_{NN}^{-1}\rangle C_{NN}\langle C_{NN}^{-1}C_{NT}\rangle$$

(`laminate_stiffness`), exact for planar interfaces whatever the thicknesses and the order of
the layers. The crossed-lamellar structure is a laminate of laminates:
`CrossedLamellarStructure.laminate_stiffness` turns the material of the laths by the frame of
each family, laminates it with the organic matter between the laths (normal $\mathbf b_j$),
then the two families of lamellae with the organic matter between them (normal $\mathbf n_k$),
then the macrolayers (normal $\mathbf z$), with the fractions of the realization; the model
gives the same with the expected fractions, $h_1/\bar t$ of organic matter between the
lamellae and $h_2/\bar t_2$ between the laths, the two families equally. The laminate of the
lamellae of a macrolayer is exact when they are homogeneous (no organic matter between the
laths); the other two hold when the laths are much thinner than the lamellae and the lamellae
than the macrolayers. The laths themselves may be the composite cylinders of their third-order
crystals in their organic envelopes (Hashin & Rosen 1964, §110).

**Checked** (`tests/test_crossed_lamellar.py`, 15 tests, 13 s). The hierarchy of the conch:
three macrolayers 0/90/0 of equal thickness, an even number of lamellae in each, the signs of
the laths alternating, $\mathbf a\cdot\mathbf z = \pm\sin 45°$ and the two families of each
macrolayer at right angles. The fractions in boxes of 8 × 6 × 5, macrolayers 0/90/90 of
thicknesses 1, 2 and 1.5, lamellae of mean 1 (lognormal, coefficient of variation 0.4), laths
uniform in [0.3, 0.9], $h_1 = 0.1$, $h_2 = 0.05$: periodic or not, with and without an
undulation of 0.4, the exact fractions against $6\cdot10^5$ random points within 4.5 standard
errors, the organic matter within 0.03 of its expected fraction. The voxels, the labels and the
implicit functions agree with the point queries; the mineral of each label has one sign. No
seam: the points at $10^{-9}$ on either side of the faces of periodic boxes lie in the same
lath, for 0/90/0 and single macrolayers, with and without undulation (but across the faces
normal to the axis of several macrolayers, the lower and upper layers). The dip of a single
macrolayer: 45 degrees kept in a box of 8 × 6 × 8 ($H = L_e$); in 8 × 6 × 5, $(p, q) = (8, 5)$
gives 45 degrees over a single lath of 0.5, and of the periods of four laths $(2, 1)$ is the
closest, $\varphi' = 51.34$ degrees, the laths periodic along both axes. The undulation of 0.6
keeps every lamella at least 0.4 of its thickness, and its mean over the height to
$10^{-9}$. The statistics of 400 lamellae (lognormal, mean 1, coefficient of variation 0.4)
and of their 9000 laths (mean 0.4, coefficient of variation 0.5) in a box that is not periodic:
their means within 6 and 3 %, their coefficients of variation within 15 and 10 %, the lamellae
of each sign half of the volume within 0.05.

The FFT solver (`homogenize`, the labels and their orientations; laths of aragonite, Liu et al.
2005: $C_{11} = 171.1$, $C_{22} = 110.1$, $C_{33} = 98.4$, $C_{44} = 39.3$, $C_{55} = 24.2$,
$C_{66} = 40.2$, $C_{12} = 60.3$, $C_{13} = 27.8$, $C_{23} = 41.9$ GPa, the axis c along the
laths and a across the first-order lamella; organic matter of 4 GPa and $\nu = 0.4$):

* one macrolayer, organic matter between the lamellae, no laths: the voxels are layers along
  $\mathbf n$, and the FFT gives the laminate of their fractions to $4\cdot10^{-14}$ (the
  test: $10^{-8}$), the laminate of the exact fractions to $6.6\cdot10^{-4}$ (lamellae of 16
  voxels, organic matter of 2);
* three macrolayers 0/90/0, no organic matter: the stack departs from the laminate of the
  macrolayers (each the laminate of its voxels) by 0.97, 0.65 and 0.20 % of the largest
  stiffness for lamellae as thick as the macrolayers, half and a quarter as thick ($E_1$ =
  111.87, 112.15 and 112.27 GPa against 112.48 GPa; $E_3$ = 96.07 GPa in all): the fields of
  the lamellae of neighbouring macrolayers do not match at their interface, which spreads
  over a lamella on either side;
* isotropic layers: the harmonic means of $C_{33}$ and of the shears across the layers, the
  mean of the shear along them, the same laminate turned with its normal, and a stack of one
  material that material;
* lamellae of one thickness filling the box (40 × 40 × 6): the realization has the expected
  fractions (but the laths, 0.4962 thick to fill their period instead of 0.5) and its laminate
  that of the model within 0.5 %. With lognormal thicknesses, realizations of that size depart
  from the expected laminate by up to 4.7 % (8 realizations, organic matter of 19 %): the
  number of lamellae and the share of each family vary.

**Organic matter between the laths.** Soft interphases inclined at 45 degrees to the voxels are
staircases, whose voxels touch the mineral of the next lath through their edges: one
macrolayer ($h_1 = h_2 = 0.0625$, lamellae of mean 1, laths of mean 0.5, 19 % of organic
matter) gives $E_1$ = 53.4 GPa with interphases one voxel thick, 35.0 GPa with two and
31.0 GPa with four, against 26.6 GPa for the laminate of laminates; three macrolayers 0/90/0,
64.7 and 50.0 GPa against 40.3 GPa. Such interphases need several voxels across; the laths,
half as thick as the lamellae, are not much finer than them either, so that the laminate of
laminates is an estimate there.

**Beyond the tests.** The template `crossed_lamellar` (the conch: lamellae of 20 µm, laths of
10 µm, both lognormal, dip of 45 degrees, undulation of 0.3, macrolayers of 40 µm in a box of
160 × 160 × 120 µm, voxels of 2 µm, laths of aragonite as above, no organic matter; 10 s): the
FFT gives $E_1$ = 112.1, $E_2$ = 127.6 and $E_3$ = 96.1 GPa, the shear moduli 30.0 to 30.7
GPa; the laminate of laminates of the realization 112.5, 128.7 and 96.1 GPa (0.3, 0.8 and
0.01 %). The couplings of the shears and the normal strains stay below 0.4 GPa: the lamellae of
each sign take 0.489, 0.527 and 0.536 of the three macrolayers. Voxels of 1 µm change the
moduli by 0.01 GPa.
