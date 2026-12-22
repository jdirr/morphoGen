# 156. Wires of accumulative drawing and bundling: filaments in a hierarchy of channels, homogenized scale by scale (`models.coextrusion`, `homogenization.coextrusion`, `homogenization.polycrystal`)

**The process.** The coils of pulsed magnets need conductors both strong and conducting:
Cu-Nb nanocomposite wires, drawn and bundled again and again (accumulative drawing and
bundling; Thilly 2000; Thilly et al. 2002; Dubois 2010; Medy 2016). A rod of niobium in a
tube of copper is drawn, cut into $N_e$ hexagonal elements (85: the hexagonal patch of five
rings, 91 hexagons, less its six corners), stacked into a new tube of copper and drawn
again; $n$ stages give $N_e^n$ filaments in a hierarchy of channels: Cu-0 between the
filaments (the first tubes), Cu-$k$ between the bundles of the stage $k$, the last tube,
Cu-$n$, the jacket of the wire. A co-cylindrical wire starts from a rod of copper in a tube
of niobium in a tube of copper: each filament is a tube of niobium about a core of copper
(Cu-f). The drawing scales the section down and keeps its shape: the model `coextrusion` is
the stacking, at the size of the wire.

**The geometry.** The volume fractions fix the sizes. With $F_k$ the fraction of the
filaments and of the channels Cu-0 … Cu-$(k-1)$ ($F_0$ that of the filaments,
$F_{n+1} = 1$) and $\phi_k = F_k / F_{k+1}$ the share of its inner patch (of its filament,
$k = 0$) in a hexagon of the stage $k$, the widths $w_k$ of the hexagons across their flats
and the diameters of the filaments and of their cores are

$$
N_e\, \frac{\sqrt 3}{2}\, w_{n-1}^2 = F_n\, \frac{\pi D^2}{4}, \qquad
w_{k-1} = w_k \sqrt{\phi_k / N_e}, \qquad
d_0 = w_0 \sqrt{2\sqrt 3\, \phi_0 / \pi}, \qquad d_c = d_0 \sqrt c ,
$$

$D$ the diameter of the wire and $c$ the share of the core in a filament. A point of the
section finds its hexagon of each stage from the last one down: the nearest node of a
triangular lattice (rounded in cube coordinates); a node outside the patch puts the point in
the channel of that stage. The patch is turned in its hexagon by 0 or 30°, whichever lets it
cover the more: 85 elements cover at most 0.882 of their hexagon at 30° (0.850 at 0°), 55
elements 0.859 at 0°. A patch of too large a share is refused (its channels too thin), as is
a patch of the wire too large for its disc (85 elements cover at most 0.890 of it: a jacket
of 11 % at least). Between two patches the channel has the mean width
$\delta_k = (1 - \phi_k)\, w_k / 2$ (its area in a hexagon over half the perimeter, each
wall shared by two hexagons), the jacket the thickness
$\tfrac{D}{2}\big(1 - \sqrt{1 - f_{\mathrm{Cu}\text{-}n}}\big)$: the widths of the size
effects below.

Against the wire of 85² filaments of 0.29 mm of Gu et al. (2019, Table 2: niobium 44.7 %,
Cu-0 15.2 %, Cu-1 17.5 %, Cu-2 22.6 %): the channels Cu-0, Cu-1 and the jacket are 0.319,
2.98 and 17.43 µm wide, against their 0.310, 3.09 and 17.65 µm (within 4 %); the filaments
are 2.28 µm across, where they give the niobium a width of 1.94 µm. The co-cylindrical wire
of 85³ filaments of 0.506 mm (Gu et al. 2017a: the filaments 25.3 % of the wire, their cores
4.5 %, Cu-0 to Cu-3 17.7, 9.6, 19.9 and 27.5 %): the walls of the tubes 94 nm (88 for Gu et
al.), the cores 137 nm (130), Cu-0 83 nm (93) and Cu-1 375 nm (360); their outer channels,
3.9 and 21.1 µm against our 6.1 and 37.6 µm, are not those of the fractions at this
diameter (a jacket of 21.1 µm is 16 % of a wire of 0.506 mm, not 27.5 %). The voxels of a
co-cylindrical wire of 19² filaments (1000 × 1200 pixels) have the fractions of the theory
within $2 \times 10^{-3}$, its 361 tubes and 361 cores counted.

**H0, the polycrystals.** Drawn copper keeps $\langle 111\rangle$ and $\langle 100\rangle$
fibres along the wire, drawn niobium a $\langle 110\rangle$ fibre, and their grains are
elongated along it. A phase given as a cubic crystal is the self-consistent polycrystal
(Hershey 1954; Kröner 1958; Hill 1965) of spheroidal grains of aspect $a$ along the wire,
each grain $i$ (its stiffness $C_i$ turned in the sample, its share $w_i$) a spheroid in
the effective medium,

$$
A_i = \big[I + P(C) : (C_i - C)\big]^{-1}, \qquad
C = \langle C_i : A_i \rangle : \langle A_i \rangle^{-1},
$$

in Mandel's notation (products of 6 × 6 matrices), iterated from Voigt's mean. Hill's
polarization tensor of the spheroid of semi-axes $(1, 1, a)$ in the anisotropic medium
(Willis 1977; Mura 1987),

$$
P_{ijkl} = \frac{1}{4\pi} \int_{|\xi| = 1}
\frac{a\, \big(\xi_j N_{ik}(\xi)\, \xi_l\big)_{(ij)(kl)}}{\big(1 + (a^2 - 1)\,\xi_3^2\big)^{3/2}}\,
dS, \qquad N(\xi) = (C_{ijkl}\, \xi_j \xi_l)^{-1},
$$

loses its weight by the change of variable $s = a t / \sqrt{1 + (a^2 - 1) t^2}$ of the
cosine $t = \xi_3$: Gauss–Legendre in $s$, the trapezoidal rule in the azimuth (spectral for
a periodic integrand). The integrand turns over a layer of $s$ of width $1/a^2$ near 1 for a
long grain (of width $a$ near 0 for a flat one): the intervals of the rule grow from it in a
geometric progression of ratio 10, of 16 nodes each, with 64 azimuths; $a = \infty$ is the
cylinder ($t = 0$). A fibre component spreads the crystal direction about the axis by a von
Mises–Fisher law, $\kappa = \ln 2 / (1 - \cos(\Delta / 2))$ for a full width at half
maximum $\Delta$, each crystal spun about the axis (five spins or more make the aggregate
transversely isotropic: a tensor of order four invariant by a turn of $2\pi/5$ about an axis
is invariant by any); the stiffness is projected on the transversely isotropic ones about
the wire.

Checks: Eshelby's tensors of the sphere and of the circular cylinder in an isotropic medium
within $10^{-12}$ of their closed forms; for spheroids of aspects 0.01 to 100 in niobium,
the default rule within $10^{-10}$ of a finer one; the untextured polycrystals of copper and
niobium, the root of Hershey's cubic within $10^{-10}$. A perfect fibre of
$\langle 100\rangle$ or $\langle 111\rangle$ has the Young's modulus of the crystal along it
exactly, whatever the shape of the grains: about an axis of order 4 or 3 the strain of the
crystal under a tension along it is transversely isotropic, the same in every grain of the
fibre, and the uniform stress is compatible (not about the axis of order 2 of
$\langle 110\rangle$). The textured polycrystals of Gu et al. (2017a, Table 4: copper of
37 % $\langle 100\rangle$ spread by 10.8°, 58 % $\langle 111\rangle$ by 9.25° and 5 %
random; niobium of 99 % $\langle 110\rangle$ by 6.5° and 1 % random), equiaxed or of aspect
100: their five constants within 0.16 %.

**H1 … Hn and S, the composite cylinders.** Each scale, transversely isotropic about the
wire, is the zone of the scale below in the channel of its stage: a composite cylinder
assemblage (§110) of transversely isotropic phases (Hashin 1979), $k$, $l$, $n$, $p$ and the
conductivities exact for the assemblage, the transverse shear $m$ that of the generalized
self-consistent scheme (Christensen & Lo 1979): the mean-field chain of Gu et al. (2017a).
Across the filaments the transverse conductivities of the phases enter Hashin's formula
(§110); along them the axial ones add. The filaments of a co-cylindrical wire are coated
fibres, the core in its tube in Cu-0: the "(n + 1)-phase model" of Hervé & Zaoui (1995).
$k$, $l$, $n$, $p$ and the conductivities fold from the core outwards (in those modes a
composite cylinder replaced by its effective medium leaves the field outside it unchanged);
the transverse shear takes the layers at once. In each layer, Michell's stress function
$(A r^2 + B r^4 + C r^{-2} + D) \cos 2\theta$; the core regular ($C = D = 0$), the
displacements and the tractions continuous across the interfaces, the coated fibre in the
effective medium of modulus $m$ under a shear at infinity, and the energy condition of the
scheme (the term of the effective medium that decays slowest, $D$, vanishes): a determinant
of order four, quadratic in $1/m$, whose root between the moduli of the layers is $m$.
Coatings of the moduli of the core or of the matrix give Christensen & Lo's within
$10^{-10}$. The wire S is one composite cylinder, the zone Hn in its jacket: its axial
modulus and conductivity are those of the wire, its transverse moduli those of a bundle of
such wires.

Checks: the co-cylindrical wire of 85³ filaments of Gu et al. (2017a, Table 5: its scales
H1, H2, H3 by the generalized self-consistent scheme, from their polycrystals of Table 4):
the five constants of each scale within 0.06 %, and the axial Young's modulus of the wire,
132.1 GPa, against the 131.2 GPa (± 5 %) measured under X-rays in tension (130.6 GPa for Gu
et al.). The scale H1 of the wire of 85² filaments (the niobium, 0.746 of it, in Cu-0)
against the finite elements of its periodic hexagonal array (curved quadratic triangles,
§119): the five elastic constants within 0.003 % (the elastic contrast of the copper and of
the niobium is low, and every estimate nearly agrees), the axial conductivity exact, the
transverse one 1.5 % below Hashin's (an upper bound here, the matrix conducting ten times
better; 3.3 % below at 0.818, the share of the scale H2 of the co-cylindrical wire).

**Size effects on conduction.** The electrons of a channel narrower than their mean free
path scatter on its walls: Dingle's law of thin wires (Dingle 1950), as Thilly (2000)
extends it to the channels of the wires and Gu et al. (2017b) use it, $\kappa = \delta / \ell$,

$$
\frac{\sigma}{\sigma_{\mathrm{bulk}}} =
\begin{cases}
\kappa - \tfrac{3}{8}\, \kappa^2 \big(\ln(1/\kappa) + 1.059\big), & \kappa < 0.467, \\
(1 + 1/\kappa)^{-1}, & 0.467 \le \kappa \le 3, \\
1 - 3/(4\kappa), & \kappa > 3,
\end{cases}
$$

continuous at $\kappa = 3$, within 0.07 % at 0.467. The mean free path of the bulk metal is
proportional to its conductivity, $\ell = (\rho\ell)\, \sigma_{\mathrm{bulk}}$, $\rho\ell$ a
constant of the metal: $6.6 \times 10^{-16}$ Ω m² for copper and $8.7 \times 10^{-16}$ Ω m²
for niobium (Thilly 2000), $\ell$ = 37.5 nm in drawn copper of 56.8 MS/m, 5.2 nm in niobium
of 6.0 MS/m. The width $\delta$ is that of the stacking: $\delta_k$ for the channel Cu-$k$,
the thickness of the jacket, the diameter of a filament, the wall $(d_0 - d_c)/2$ of a tube,
the diameter of a core. The conductivities of the channels of Gu et al. (2017b, Table 2:
nine widths from 51 nm to 33 µm) agree within $10^{-3}$ µΩ⁻¹ cm⁻¹, the rounding of their
widths; their niobium filaments keep the conductivity of the bulk, 1.2 % above the law.

**Size effects on strength.** A dislocation crosses a channel by bowing between its walls
(Orowan's stress; Thilly et al. 2009),

$$
\sigma_y = \sigma_0 + \alpha \mu\, \frac{b}{\delta}\, \ln \frac{\delta}{b},
$$

$\mu$ = 42.5 GPa, $b$ = 0.256 nm, $\alpha$ = 0.6 for copper and $\sigma_0$ = 350 MPa, that
of the wide channels of drawn copper: 499.5 MPa for the channels Cu-0 of 310 nm, the 500 MPa
of Gu et al. (2019). Along its axis the wire strains as one: each phase elastic (its axial
Young's modulus $E_i$) up to its yield stress, then perfectly plastic, the stress of the
wire their mean,

$$
\Sigma(\varepsilon) = \sum_i f_i\, \operatorname{sign}(\varepsilon)\,
\min\big(E_i |\varepsilon|, \sigma_{y,i}\big),
$$

and its proof stress where $\Sigma(\varepsilon) = \bar E\, (\varepsilon - 0.002)$,
$\bar E = \sum_i f_i E_i$, solved in closed form on the pieces of the curve (concave,
piecewise linear). The niobium stays elastic (its yield stress is above 2 GPa). This flow
ignores the residual stresses of the drawing, the hardening of the phases and their
transverse stresses.

**What runs here.** The section `coextrusion` of a run ([configuration](../../configuration.md))
homogenizes the wire of the model `coextrusion` scale by scale: the materials of its phases
(names of the library, stiffnesses, crystals), their fibre textures and the shape of their
grains, their bulk conductivities and the mean free paths of their electrons (or the
products $\rho\ell$), their strengths (Orowan's or given) and the widths of their channels
(those of the stacking, or given). Its report gives the phases (H0, with their widths,
conductivities and strengths), the scales and the flow; the record, the constants of the
wire. The template `coextruded_wire`, the wire of 85² filaments of 0.29 mm of Gu et al.
(2019; the textures of their Table 2, spread by 10°, grains of aspect 10), runs in 1.5 s.
Its polycrystals H0 have the axial Young's moduli 95.4 GPa (niobium), 151.3 GPa (Cu-0, 70 %
of $\langle 111\rangle$), 174.9 GPa (Cu-1, 90 %) and 164.2 GPa (the jacket, 81 %); the
scales H1 and H2, 109.8 and 124.8 GPa; the wire, $E_1$ = 133.8 GPa, $\nu_{12}$ = 0.349,
$K_{23}$ = 168.4 GPa, $\mu_{12}$ = 40.1 GPa and $\mu_{23}$ = 43.2 GPa, where Gu et al.
(2019) measured 140 GPa. The size effects leave the niobium at 5.99 MS/m, the channels Cu-0
(319 nm) at 51.8 MS/m, Cu-1 at 56.3 MS/m and the jacket at 56.7 MS/m; the wire conducts
33.2 MS/m along its axis (57 % IACS) and 25.9 MS/m across it. The channels yield at 496,
371 and 354 MPa, and the proof stress of the wire is 449 MPa, against the 650 MPa measured
(Gu et al. 2019, by the criterion of Thilly et al. 2009): phases strained as one without
their residual stresses fall short. The models of Gu et al. (2019) without residual stresses
have the modulus of the wire but not its yield: they identify the residual stresses of the
drawing, the niobium stretched along the wire by 125 MPa and the copper compressed.
