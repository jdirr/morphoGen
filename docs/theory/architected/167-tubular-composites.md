# 167. Tubular composites: the tubules of hoof, horn and dentin (`models.tubules`)

**The structure.** The hoof and the horn of ungulates and the dentin of teeth are fibre
composites whose fibres are tubules. The hoof wall of the horse holds tubules about 220 × 140
µm along the leg, each around a medullary cavity of about 50 µm and made of concentric
lamellae 5 to 15 µm thick (Chen et al. 2012, section 2.4); the hollow tubules take half of the
wall (Meyers et al. 2008). The intermediate filaments of keratin run along the tubules in their
walls and more across them in the intertubular matrix (Chen et al. 2012); in the inner wall,
the inner lamellae of the tubules are cross-helical at 40 to 60 degrees and the lamellae around
them right-handed helices at 0 to 12 degrees (Wang et al. 2016, Fig. 34). Horse hooves are 2 to
3 GPa stiff and 10 to 40 % less stiff across than along (Wang et al. 2016). Horn holds
elliptical tubules 40 to 100 µm across in a dense laminate of lamellae 2 to 5 µm thick, its
porosity graded across the wall (Wang et al. 2016); the tubules of the rhinoceros horn are 300
to 500 µm across (Chen et al. 2012). In dentin, tubules about 1 µm across are lined by
peritubular dentin, crystals of hydroxyapatite in no preferred orientation, in intertubular
dentin, collagen fibres mineralized in layers mostly orthogonal to the tubules (Meyers et al.
2008; Zlotnikov et al. 2017, after Balooch et al.), whose storage moduli are 40 to 50 and 17
to 23 GPa (Zlotnikov et al. 2017). At the scale of the keratin, Kitchener and Vincent model the
filaments as short fibres in their matrix (Wang et al. 2016, Eqs. 10 to 13).

**The model.** The tubules are prisms along the axis over ellipses of diameters $D$ (`tubule_size`)
along the first axis $u$ of the section and $D/a$ along the second $v$ (`aspect_ratio` $a$).
Scaling $v$ by $a$ turns them into discs of radii $D/2$, which an affine map keeps in their
fractions: they are placed there in decreasing size by random sequential addition on the torus
of the box, each drawn at random until it overlaps none, until they take `tubule_fraction` $f$
of the section (the count whose areas come closest). The addition of identical discs jams at a
coverage of about 0.547 (Hinrichsen, Feder & Jøssang 1986), and so does that of identical
aligned ellipses: $f$ stays below it. With `gradient` $g$, the fraction varies across the
section as $f\,[1 + g(2t - 1)]$, $t$ from 0 to 1 along $v$ (constant beyond the faces): bands
about two tubules high each receive tubules, drawn at random in proportion to what they lack,
until they reach their share, and each tubule is placed with its centre in its band. In a box
that is not periodic, the torus is the box enlarged by the largest semi-axis: no edge of the
addition reaches the box. A tubule is its lumen (phase 2), the ellipse `lumen_ratio` $\lambda$
times smaller, in a wall (phase 1) of `lamellae` $L$ lamellae, the homothetic ellipses of
ratios $\lambda + k(1-\lambda)/L$; the matrix is phase 0. In the scaled section, a point at the
radius $\rho$ (in units of its tubule) and the polar angle $\psi$ lies in the lamella
$\lfloor L(\rho - \lambda)/(1-\lambda)\rfloor$ and the sector $\lfloor S\psi/2\pi\rfloor$
(`sectors` $S$), each a label. The frame of a sector: its axis 1 along the outward normal
$\mathbf n$ of the ellipse at the middle of the sector, its axis 3 along the filaments
$\mathbf f = \cos\mu\,\mathbf z + \sin\mu\,\mathbf t$, $\mathbf t = \mathbf z \times \mathbf n$
($\mu$ of `lamella_angles`, repeated: positive angles wind right-handed helices); the matrix
one label, its filaments $\cos\alpha\,\mathbf z + \sin\alpha\,\mathbf u$ (`matrix_angle`
$\alpha$). The implicit functions of the phases are the exact signed distances to the ellipses
(Eberly's bisection) of the eight tubules nearest each point: the minima of the distances to
the lumens, of $\max(d_{out}, -d_{lumen})$ for the walls, and minus that of the outer
distances for the matrix.

**Closed forms.** The fractions are exact: $\pi ab$ per tubule (semi-axes $a$, $b$), $\lambda^2$
of it in its lumen; in a box that is not periodic, the ellipses cut by its faces as polygons of
4096 sides of their areas. Along the tubules, isotropic phases of one Poisson's ratio carry
uniform strains (the lateral contraction is the same in every phase): the Young's modulus is
the rule of mixtures $E_\parallel = \sum_k \phi_k E_k$ whatever the section
(`axial_modulus`). Across them, the composite cylinder assemblage (Hashin & Rosen 1964, §110),
nested twice: the lumen in its wall at $\lambda^2$, then the tubule, transversely isotropic, in
its matrix at the fraction of the tubules (`tubule_cylinders`, `cylinder_stiffness`; elliptical
tubules as the circles of their areas). At the scale of the keratin (Wang et al. 2016, Eqs. 10
to 13),

$$E_c = E_f V_f\left[1 - \frac{\tanh\beta L}{\beta L}\right] + E_m V_m,\quad E_m = 2(1+\nu)G_m,\quad \beta = \left[\frac{2G_m}{E_f r^2\ln(R/r)}\right]^{1/2},\quad \ln\frac Rr = \frac12\ln\frac{2\pi}{\sqrt3 V_f}$$

(`short_fibre_modulus`), $r$ the radius of the filaments and $L$ their half length.

**Checked** (`tests/test_tubules.py`, 13 tests, 5 s). Kitchener and Vincent: the wet oryx horn
($E_f = 6.1$ GPa, $G_m = 0.3$ GPa, $\nu = 0.5$, $V_f = 0.53$, $r = 3.65$ nm, $L = 20$ nm)
gives 1.919 GPa (1.9 GPa in the article, 1.8 GPa measured); long filaments the rule of
mixtures, 3.656 GPa. The hoof wall (tubules 220 × 140 µm, $\lambda = 0.25$, five lamellae,
$f = 0.5$, a box of 1000 × 1000 µm): 21 tubules, 0.5080 of the section (the closest count),
$1/16$ of them in their lumens, 862 labels; the filaments of the matrix along $x$, those of
each lamella at its angle from the axis, right-handed for positive angles. The fractions of
lognormal tubules (coefficient of variation 0.3, $a = 1.6$, $f = 0.35$, $\lambda = 0.3$),
periodic or not, with and without a gradient of 0.5: the exact ones against $5\cdot10^5$
random points within 4.5 standard errors; no two tubules overlap. The voxels, the labels and
the implicit functions agree with the point queries; the implicit function of the matrix along
a line has a slope of 1 at most. No seam: the points at $10^{-9}$ on either side of the faces
of a periodic box lie in the same sector of the same tubule. The gradient $g = 0.8$ at $f =
0.25$ in a box that is not periodic: the halves of the box hold 0.148 and 0.343 of tubules, a
ratio of 2.32 against 2.33 for the profile (20 realizations; 2.08 in a periodic box, where the
dense and sparse ends touch across the face).

The FFT solver (`homogenize`; tubules of diameter 1, $\lambda = 0.4$, walls of 45 GPa in a
matrix of 20 GPa, $\nu = 0.3$, the lumens void, voxels of 1/32 and 1/64 of a diameter):

* along the tubules, the rule of mixtures of the fractions of the voxels to $10^{-6}$ (25.243
  GPa at $f = 0.3$, 28.088 GPa at 0.45), and of the exact fractions as the voxels refine;
* across circular tubules, against the nested cylinders: $E_\perp$ = 22.18 against 22.28 GPa
  at $f = 0.3$ (0.5 %) and 23.39 to 23.42 against 23.60 GPa at 0.45 (0.8 %); the axial shear
  8.86 and 9.57 GPa as the cylinders; the transverse shear 0.8 to 1.2 % below that of the
  generalized self-consistent scheme; voxels twice smaller change them by 0.1 %;
* elliptical tubules ($a = 1.6$, $f = 0.3$): 22.88 GPa across along their major axes and 21.18
  GPa along their minor axes, about the 22.31 GPa of the circles of their areas;
* the hoof wall of isotropic keratin (modulus $E$): $0.968E$ along the tubules (the rule of
  mixtures, exact), $0.934E$ and $0.891E$ across along the major and the minor axes, against
  $0.919E$ for the cylinders: the medullae alone make it 3 to 8 % less stiff across.

The dentin of the example (tubules 2.5 µm across, $\lambda = 0.4$, $f = 0.2$; peritubular
dentin 45 GPa, intertubular 20 GPa): 23.47 GPa along the tubules (the rule of mixtures of the
exact fractions 23.50 GPa) and 21.39 GPa across (the cylinders 21.50 GPa). Dentin measured
along and across its tubules (13 to 17 and 5 to 6 GPa, Meyers et al. 2008, Table 12) is far
more anisotropic: the tubules alone give 9 %, and the rest belongs to the orientation of the
collagen of the intertubular dentin, which the frame of the matrix can carry.

**Beyond the tests.** The template `tubules` (the hoof wall above, lamellae at +50, -50, 6, 6
and 6 degrees, the filaments of the matrix across the tubules; the keratin, the filaments of
6.1 GPa and the matrix of 0.9 GPa of wet horn at 0.53 as composite cylinders, Poisson's ratios
0.3 and 0.49: 3.67 GPa along its filaments, 2.67 GPa across; voxels of 5 µm, 5 s): the FFT
gives 2.87 GPa along the tubules, 2.87 GPa across them along their major axes and 2.39 GPa
along their minor axes: 17 % less stiff across the minor axes, within the 2 to 3 GPa and the
10 to 40 % of horse hooves (Wang et al. 2016), and as stiff across the major axes. With the
walls along the tubules (all lamellae at 0 degrees), 3.07, 2.92 and 2.46 GPa.
