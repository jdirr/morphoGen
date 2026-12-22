# 126. The library of materials: its units and the checks of its values (`library`)

**The values and their units.** The library keeps each value in SI units (the permittivity
and the permeability relative to the vacuum, $\varepsilon_r$ and $\mu_r$), read from its
files in decimal arithmetic (220 ppm/K is the float `2.2e-4`, not `2.1999999999999998e-4`).
The units of a study give each kind of quantity $k$ the SI value $u_k$ of its unit; a value
$v$ is given as $v/u_k$. The kinds that are products of others follow them unless they are
chosen themselves: the toughness $u_{K} = u_\sigma u_L^{1/2}$, the fracture energy
$u_{G} = u_\sigma u_L$, the viscosity $u_\eta = u_\sigma u_t$, the speed $u_L/u_t$, the
diffusivity $u_L^2/u_t$ and the volumetric heat capacity $u_\rho u_{c}$ — with the stresses in
MPa and the lengths in mm, a fracture energy in N/mm, as the phase field of fracture takes it
on a morphology in mm. The permittivity is given relative ($\varepsilon_r$) unless the units
choose an absolute one, $\varepsilon_0\varepsilon_r/u_\varepsilon$ ($\varepsilon_0 =
8.8541878128\times10^{-12}$ F/m, CODATA 2018), as the coupled piezoelectric problems in SI
units take it; the permeability likewise with $\mu_0$.

**Fibres about their axis.** A fibre transversely isotropic about its axis 3 is given by its
engineering constants — $E_L$, $E_T$, $\nu_{LT}$ (the transverse contraction of an axial
tension), $G_{LT}$ (the planes that hold the axis) and $G_{TT}$ or $\nu_{TT}$, with $G_{TT} =
E_T/(2(1 + \nu_{TT}))$ — whose compliance in the Voigt order 11, 22, 33, 23, 31, 12 is

$$S_{11} = S_{22} = \frac{1}{E_T},\quad S_{33} = \frac{1}{E_L},\quad S_{12} =
-\frac{\nu_{TT}}{E_T},\quad S_{13} = S_{23} = -\frac{\nu_{LT}}{E_L},\quad S_{44} = S_{55} =
\frac{1}{G_{LT}},\quad S_{66} = \frac{2(1 + \nu_{TT})}{E_T};$$

$C = S^{-1}$ has the form of a hexagonal crystal about its axis c ($C_{66} = (C_{11} -
C_{12})/2$), which the material keeps (`hexagonal`), and must be positive definite. Its
Young's modulus and Poisson's ratio are those along the axis, $E_L$ and $\nu_{LT}$; its
conductivity and expansion, two values, those of the transverse plane and of the axis.

**Crystals of lower symmetry.** A trigonal crystal of the classes 32, 3m and $\bar 3$m, its
axis c along the axis 3 and a diad along the axis 1, has six constants: $C_{22} = C_{11}$,
$C_{23} = C_{13}$, $C_{55} = C_{44}$, $C_{66} = (C_{11} - C_{12})/2$ and $C_{14}$, with
$C_{24} = -C_{14}$ and $C_{56} = C_{14}$ (the sign of $C_{14}$ follows the sense of the
diad chosen). A third of a turn about c keeps it, and a half turn about the diad; a sixth
of a turn about c, a half turn composed with a third, changes the signs of $C_{14}$,
$C_{24}$ and $C_{56}$ — unlike a hexagonal crystal, which it keeps. An
orthorhombic crystal has nine in its axes: $C_{11}, C_{22}, C_{33}, C_{12}, C_{13}, C_{23},
C_{44}, C_{55}, C_{66}$. Both must be positive definite.

**Orthotropic materials.** A bone or a wood, orthotropic in its axes 1, 2, 3, is given by
its engineering constants: its Young's moduli $E_i$, its shear moduli $G_{23}, G_{13},
G_{12}$, and one Poisson's ratio of each pair, $\nu_{ij}$ the contraction along $j$ of a
tension along $i$; the other of the pair follows from the symmetry of the compliance,
$\nu_{ij}/E_i = \nu_{ji}/E_j$:

$$S_{ii} = \frac{1}{E_i},\quad S_{ij} = -\frac{\nu_{ij}}{E_i}\ (i \ne j \le 3),\quad
S_{44} = \frac{1}{G_{23}},\quad S_{55} = \frac{1}{G_{13}},\quad S_{66} = \frac{1}{G_{12}},$$

$C = S^{-1}$ positive definite. Of a wood (1 radial, 2 tangential, 3 longitudinal), the
library keeps the Poisson's ratios of the larger strains, $\nu_{LR}$, $\nu_{LT}$ and
$\nu_{RT}$, the others small and measured less precisely.

**Derived values.** The isotropic moduli of a crystal or of an orthotropic material are those
of its Hill average over uniform orientations (§20: $K_H = (K_V + K_R)/2$, $G_H = (G_V +
G_R)/2$, then $E = 9KG/(3K + G)$, $\nu = (3K - 2G)/(2(3K + G))$): for a crystal, the moduli
of its polycrystal without texture. The
fracture energy of a toughness is Irwin's, in plane strain, $G_c = K_{IC}^2(1 - \nu^2)/E$
(27.9 J/m² for the alumina of Munro, 7.7 J/m² for a soda-lime glass, 43.6 kJ/m² for
Ti-6Al-4V); the volumetric heat capacity $\rho c_p$ and the thermal diffusivity $k/(\rho
c_p)$ ($1.16\times10^{-4}$ m²/s for copper).

**Checked** (`tests/test_library.py`). Every material gives its `Material` in SI units and in
GPa, the stresses divided by $10^9$ and the rest the same, to round-off, its stiffness
positive definite, its sources known references. The Hill average of each single crystal
gives the polycrystal of the same metal, measured on its own, within 2 % in Young's modulus
and 0.01 in Poisson's ratio, between the bounds of Voigt and Reuss:

| Metal | $E_R$ (GPa) | $E_H$ | $E_V$ | $\nu_H$ | $E$ of the polycrystal | $\nu$ | $E/E_H - 1$ |
|---|---|---|---|---|---|---|---|
| aluminium | 70.1 | 70.4 | 70.7 | 0.346 | 70.6 | 0.345 | +0.3 % |
| copper | 109.4 | 127.4 | 144.7 | 0.345 | 129.8 | 0.343 | +1.9 % |
| iron | 194.5 | 211.0 | 227.1 | 0.289 | 211.4 | 0.293 | +0.2 % |
| tungsten | 409.5 | 409.5 | 409.5 | 0.280 | 411.0 | 0.280 | +0.4 % |
| silver | 70.8 | 81.2 | 91.4 | 0.369 | 82.7 | 0.367 | +1.8 % |
| magnesium | 44.6 | 44.7 | 44.8 | 0.289 | 44.7 | 0.291 | 0.0 % |
| nickel | 203.7 | 223.0 | 241.7 | 0.294 | 199.5 | 0.312 | −10.5 % |
| niobium | 100.0 | 105.2 | 110.4 | 0.398 | 104.9 | 0.397 | −0.3 % |

(gold's polycrystal is the Hill average of its crystal); nickel's demagnetized polycrystal is
softer than its crystal, whose constants were measured magnetized to saturation — the
$\Delta E$ effect of the ferromagnets, some 10 % in nickel. The stiffness of the carbon fibres
gives back their five engineering constants to round-off.

The trigonal stiffness of quartz is kept by a third of a turn about its axis c and a half
turn about its diad, to round-off, and changed by a sixth of a turn by $2|C_{14}|$ =
35.8 GPa; the orthorhombic one of aragonite is kept by the half turns about its three axes
and changed by a quarter of a turn about c. The minerals have their Hill averages between
the bounds (the bulk modulus of a cubic crystal is the same in the three, $(C_{11} +
2C_{12})/3$), their aggregates without texture the moduli and the speeds of waves of

| Mineral | Symmetry | $K_H$ (GPa) | $G_H$ | $E_R$ | $E_H$ | $E_V$ | $\nu_H$ | $v_P$ (km/s) | $v_S$ | $A_U$ |
|---|---|---|---|---|---|---|---|---|---|---|
| quartz | trigonal | 37.8 | 44.4 | 90.3 | 95.8 | 101.1 | 0.077 | 6.05 | 4.10 | 0.83 |
| calcite | trigonal | 76.1 | 32.8 | 74.9 | 86.0 | 97.0 | 0.312 | 6.65 | 3.48 | 1.73 |
| aragonite | orthorhombic | 68.9 | 35.8 | 87.6 | 91.5 | 95.4 | 0.279 | 6.31 | 3.50 | 0.53 |
| olivine | orthorhombic | 129.4 | 78.0 | 191.2 | 194.9 | 198.6 | 0.249 | 8.34 | 4.82 | 0.23 |
| corundum | trigonal | 251.1 | 163.4 | 397.2 | 402.7 | 408.2 | 0.233 | 10.85 | 6.40 | 0.17 |
| periclase | cubic | 162.8 | 131.1 | 304.5 | 310.1 | 315.6 | 0.183 | 9.71 | 6.05 | 0.23 |
| halite | cubic | 24.5 | 14.6 | 36.0 | 36.5 | 37.0 | 0.252 | 4.51 | 2.60 | 0.16 |

($A_U$ the universal anisotropy index of §27): the very low Poisson's ratio of quartz, the
strong anisotropy of calcite. The sintered alumina of Munro (416 GPa) lies above even the
Voigt bound of corundum, 408 GPa: its value, the higher of the measures of dense alumina,
is kept as it is. The stiffness of cortical bone from its technical constants is the one
Ashman et al. measured within 0.54 % (their constants are rounded); its Hill average, $E$ =
14.6 GPa, $\nu$ = 0.325, is that of an osteonal bone of random orientation. The stiffness
of the woods gives back their nine engineering constants to round-off; their minor Poisson's
ratios follow from the symmetry, $\nu_{RL} = \nu_{LR}E_R/E_L$ = 0.029 for Sitka spruce
(0.020 for Douglas fir) where the handbook measured 0.040 (0.036): the measures of wood keep
the symmetry of its compliance only roughly. Air gives the acoustics its
`Fluid`, morphoGen's `AIR`: its speed of sound $\sqrt{\gamma P_0/\rho_0} = 343.25$ m/s against
343.2 m/s, its Prandtl number $\eta c_p/k = 0.711$ against 0.71; water's $\rho c^2 = 2.19$ GPa
is its adiabatic bulk modulus, its $\eta c_p/k = 7.00$ its Prandtl number. Spheres of E-glass
in epoxy (30 %, voxels, FFT) have their bulk and shear moduli and their conductivity between
the bounds of Hashin and Shtrikman. The tow of AS4 fibres in the epoxy 3501-6 at 60 % (the
composite cylinders, §110) has the axial modulus of the rule of mixtures, 136.7 GPa, within
$2\times10^{-3}$ (Hill's universal relations; the lamina of Soden et al. measured 126 GPa)
and the transverse one, 8.9 GPa, between the series of its phases, 7.4 GPa, and the lamina's
11 GPa. The configurations that mix values of the library with values written by hand are
refused without their units.
