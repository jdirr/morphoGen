# 335. Mean-field estimates against TFEL/Material (`validation.tfel_mean_field`)

TFEL/Material, the library of material laws under MFront, holds mean-field homogenization:
Hill's tensors of ellipsoids in isotropic and anisotropic media, the dilute, Mori–Tanaka
and self-consistent schemes of particulate microstructures, Hashin and Shtrikman's bounds;
TFEL 5.2 added the `Polycrystal` of grains without a matrix phase and its self-consistent
scheme, and rotated the stiffness of oriented anisotropic phases, given in the local basis
of their inclusions, to the global basis (it was taken as global). Its Python bindings
(`tfel.material.homogenization`, installed with conda-forge's `mfront`) compute the same
quantities as morphoGen's own estimates by their own implementation, which makes a check
of code against code: `cross_check` runs, where TFEL 5.2 or later is installed,

* Hill's polarization tensor of spheroids of aspects 0.2, 1 and 5 along the axis 3 in a
  crystal of copper ($C_{11}$, $C_{12}$, $C_{44}$ = 168.4, 121.4, 75.4 GPa) turned by the
  Euler angles (30°, 40°, 50°): morphoGen's quadrature of §156 against TFEL's
  `computeAnisotropicHillTensor` (its adaptive integration, 20 iterations);
* the self-consistent estimate of six crystals of copper of random orientations and equal
  shares, spheres and spheroids of aspect 3 along the axis 3 (§156) against TFEL's
  `computeSelfConsistentScheme` of a `Polycrystal`, anisotropic, from Voigt's mean;
* Hashin and Shtrikman's bounds of the bulk and shear moduli (Walpole 1966) of three sets of
  isotropic phases: well ordered, and two whose stiffest phase in bulk is not the stiffest
  in shear, against TFEL's `computeIsotropicHashinShtrikmanBounds3D`.

**Conventions.** TFEL's fourth-order tensors (`ST2toST23D`) are Mandel's matrices in the
order (11, 22, 33, 12, 13, 23), morphoGen's Voigt's in the order (11, 22, 33, 23, 31, 12):
the components are permuted and the shear terms scaled by $\sqrt2$ (checked on an
orthotropic stiffness of distinct shear moduli, each in its slot). Hill's tensor is compared
in the convention of compliances in Mandel's notation. A grain of TFEL (`Grain`, an
`OrientedDistribution`) takes its stiffness in its local basis $(n_a, n_b, n_a \times n_b)$,
$n_a$ the axis of its spheroid: morphoGen's stiffnesses, in the axes of the sample, are
turned to that basis, $C'_{abcd} = Q_{ai} Q_{bj} Q_{ck} Q_{dl} C_{ijkl}$ with the rows of
$Q$ the vectors of the basis (given in the axes of the sample, they gave a difference of
13.5 %).

**Results** (TFEL 5.2.0 built from its sources, its bindings for Python 3.13), the largest
difference relative to the largest component of TFEL's value:

| Case | Difference | TFEL's time |
|---|---|---|
| Hill's tensor, spheroid of aspect 0.2 / 1 / 5 | 4.9·10⁻⁹ / 2.7·10⁻⁹ / 2.5·10⁻⁹ | 65 / 13 / 23 s |
| self-consistent copper, spheres / aspect 3 | 1.07·10⁻⁸ / 1.05·10⁻⁸ | 52 / 92 s |
| Hashin–Shtrikman, well ordered / not / three crossed | 7·10⁻¹⁷ / 2·10⁻¹⁶ / 4·10⁻¹⁶ | — |

The tolerances are $10^{-7}$ for the tensors and the estimates (TFEL's adaptive integration
stops near $10^{-9}$; morphoGen's quadrature is within $10^{-10}$ of a finer one, §156) and
$10^{-12}$ for the bounds. With TFEL 5.1.0 the bounds of the shear modulus of the two sets
of phases that are not well ordered are narrower than Walpole's (29.49 and 40.09 against
27.92 and 42.84 for the first; TFEL's fix of 5.1.1 and 5.2), and its `Polycrystal`
does not exist: the check asks for 5.2, refuses an older TFEL, and its script compares
nothing without it. A scheduled job of the CI runs it with the other programs; as long as
conda-forge's `mfront` is 5.1.0 (which Code_Aster 18.1.17 pins), it says so and skips.
