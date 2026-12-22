# 20. Anisotropic crystals (`homogenization.materials`)

Stiffness matrices use the Voigt order (11, 22, 33, 23, 31, 12) with engineering shear
strains. A crystal is given by its matrix in its own axes: cubic ($C_{11}, C_{12},
C_{44}$), hexagonal ($C_{11}, C_{12}, C_{13}, C_{33}, C_{44}$, $C_{66} = (C_{11} -
C_{12})/2$) or any symmetric positive definite $6\times6$ matrix, and a conductivity
(scalar, basal and axial values, or a tensor). With the Bunge angles of a grain,
$g = R_z(\varphi_2) R_x(\Phi) R_z(\varphi_1)$ maps the sample axes to the crystal axes,
and $C_{ijkl} = g_{pi} g_{qj} g_{rk} g_{sl} C'_{pqrs}$, $K_{ij} = g_{pi} g_{qj} K'_{pq}$ in
the sample axes. The finite element solver forms one element matrix per grain; the FFT
solver uses a reference medium built from the eigenvalues of the Mandel form of the
matrices (the mean of the extreme ones).

**Polycrystals.** Under a hydrostatic strain a cubic crystal responds isotropically, so
the bulk modulus of any cubic polycrystal is exactly $(C_{11} + 2C_{12})/3$, for every
boundary condition (tested on meshes and voxels). The shear modulus lies between the
Voigt ($\mu_V = (C_{11} - C_{12} + 3C_{44})/5$) and Reuss averages, and within the
Hashin–Shtrikman bounds of statistically isotropic polycrystals (Hashin & Shtrikman
1962), with $\mu_1 = (C_{11} - C_{12})/2$, $\mu_2 = C_{44}$, $k = (C_{11} + 2C_{12})/3$,
$\beta_i = -3(k + 2\mu_i) / (5\mu_i(3k + 4\mu_i))$:

$$\mu^{(1)} = \mu_1 + \frac{3}{5/(\mu_2 - \mu_1) - 4\beta_1},\qquad
\mu^{(2)} = \mu_2 + \frac{2}{5/(\mu_1 - \mu_2) - 6\beta_2}.$$

For copper (168.4, 121.4, 75.4 GPa) they are 45.96 and 49.45 GPa (Voigt 54.6, Reuss
40.0); for two realizations of 50 grains morphoGen finds 47.0–47.4 under SUBC, 49.3–49.5
under PBC and 51.5 under KUBC (isotropic projection of the apparent stiffness tensors,
which are not yet isotropic at this size). The conductivity of a
polycrystal lies within the Hashin–Shtrikman bounds of the principal conductivities
taken with equal fractions.
