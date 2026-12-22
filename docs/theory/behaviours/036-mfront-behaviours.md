# 36. MFront behaviours (`homogenization.mfront`)

**MFront and MGIS.** MFront, the code generator of TFEL (Helfer et al. 2015), translates
behaviours written in its domain-specific languages (implicit schemes, the bricks of
standard elasto-viscoplasticity, crystal plasticity, finite strain formulations) into C++.
Compiled with its `generic` interface, they are loaded and integrated point by point by
MGIS (MFrontGenericInterfaceSupport; Helfer et al. 2020), the library that TFEL provides
for solvers. A material whose `mfront` key names a behaviour (a `.mfront` source,
compiled on first use with `mfront --obuild --interface=generic` and cached by the
SHA-256 of its text and of the MFront that compiles it, its path and its version (the
library links the libraries of that TFEL, which an update removes), or a compiled
library and the name of its behaviour) has its points
integrated by MGIS along the loading paths of §31 to §34: by finite elements, on voxels
and at a material point, in small and finite strains. The rest of the solvers is
unchanged: the periodic element and its macroscopic unknowns, Newton's method with its
line search and divided steps, the outputs. The behaviour brings its own elasticity; the
elastic constants of the material (`young` and `poisson`, or the stiffness of a crystal)
remain those of the linear problems and of the reference medium of the FFT
preconditioner. In small strains the behaviour is a standard strain-based behaviour. In
finite strains it is a standard finite strain behaviour, loaded for the first
Piola–Kirchhoff stress and its derivative with respect to the deformation gradient, the
measures of the total Lagrangian formulation of §33, whatever its own strain measure
(Hencky, Green–Lagrange...).

**Conventions.** MGIS stores symmetric tensors in the order of TFEL, (11, 22, 33, 12, 13,
23), which is that of Cast3M, Code_Aster and Abaqus but not the usual order of Voigt,
(11, 22, 33, 23, 13, 12), with a factor $\sqrt2$ on their shear components (the
normalization of Mandel, so that the scalar product of two of them is that of the
tensors). morphoGen keeps the usual order, (11, 22, 33, 23, 31, 12), with engineering
shear strains ($\gamma_{ij} = 2\varepsilon_{ij}$), and converts the components at the
calls of MGIS only. The strain of a point goes to MGIS as $(\varepsilon_{11},
\varepsilon_{22}, \varepsilon_{33}, \sqrt2\,\varepsilon_{12}, \sqrt2\,\varepsilon_{13},
\sqrt2\,\varepsilon_{23})$, its stress comes back with its shear components divided by
$\sqrt2$ and put in morphoGen's order, and the tangent $K$ of MGIS becomes the
fourth-order tensor $\mathbb{C}_{ijkl} = K_{IJ} / (w_{ij}\,w_{kl})$ ($I$ and $J$ the
indices of MGIS of $(ij)$ and $(kl)$; $w = 1$ on the diagonal and $\sqrt2$ off it), then
morphoGen's Voigt matrix. Tensors of nine components (the deformation gradient $F$, the
stress $P$) are ordered (11, 22, 33, 12, 21, 13, 31, 23, 32) by MGIS and row by row by
morphoGen; $\partial P/\partial F$ follows the order of MGIS in its rows and its columns.
These conventions were checked on compiled behaviours: an orthotropic law whose three
shear moduli differ answers each slot of MGIS with its own modulus ($G_{12}$, $G_{13}$,
$G_{23}$) and equals morphoGen's elasticity of the same stiffness to $10^{-15}$, in the
axes of the crystal and turned; the strain at the onset of yield in shear, which the
factors $\sqrt2$ set; the tangent of an isotropic law against its Voigt matrix; the
derivative of the stress of a Saint Venant–Kirchhoff law against finite differences.

**Crystals.** The behaviour of a crystal is written in the axes of its lattice (its
orthotropic stiffness and its slip systems in the axes of the cube, say). With the
rotation $g$ of its grain, which maps the sample axes to the crystal axes (§20), the
strain of a point goes to the lattice as $g\,\varepsilon\,g^T$ ($g\,F\,g^T$ in finite
strains, both configurations being turned), the stress comes back as $g^T\sigma\,g$
($g^T P\,g$), and the tangent as a fourth-order tensor, $\mathbb{C}_{ijkl} =
g_{pi}\,g_{qj}\,g_{rk}\,g_{sl}\,\mathbb{C}^{\mathrm{lattice}}_{pqrs}$. As morphoGen's own,
the tangents are symmetrized for the conjugate gradients where the laws of a volume
element are all symmetric (§31), and passed whole to GMRES otherwise, and to Newton's
method at a material point. A behaviour has a symmetric tangent when it declares one
(`@ProvidesSymmetricTangentOperator`): the `generic` interface does not export it, but
MFront writes it in the traits of the behaviour (`isConsistentTangentOperatorSymmetric`
of its tridimensional hypothesis) in the header it generates beside the library, which
`declared_symmetric` reads (the elastic laws of the tests declare one, the implicit
twins of von Mises and crystal plasticity do not, as their native twins are not
symmetric either); a library without its header is taken as not symmetric. The grains
of a material with an MFront behaviour keep their rotations whatever its elastic
parameters (which serve the linear problems and the reference media only): orthotropic
behaviours (MGIS's symmetry) are turned by them, isotropic ones are not.

**State.** The two sets of internal variables of each point (at the start and at the end
of the step) hold, for an MFront material: the plastic strain tensor and the cumulated
plastic strain of the outputs, the change of temperature, then the gradients and the
thermodynamic forces of MGIS, and its internal state variables. Tensors of nine
components (the plastic deformation gradient of a multiplicative law, say) are stored
minus the identity, so that zero is the natural state of every array. Before each
integration the state at the start of the step is copied into the state $s_0$ of MGIS,
and the end of the step is read from $s_1$: MGIS never updates its own states, so that
the iterations of Newton's method, the divided steps and the restarts of a path behave as
with morphoGen's behaviours. The cumulated plastic strain of the outputs is the internal
variable named by `plastic_strain` (by default the glossary names `EquivalentPlasticStrain`
or `EquivalentViscoplasticStrain`, when the behaviour has one; zero otherwise), and the
plastic strain tensor, in small strains, the strain minus the elastic strain
(`ElasticStrain`).

**Temperature, properties, parameters.** The external state variable `Temperature` is the
reference temperature of the material (`temperature`, 293.15 K by default) plus the change
of temperature of the path. The other external state variables are constants of the
material (`external_state_variables`), and so are the material properties of the
behaviour (`material_properties`, all required). The parameters (`parameters`) are set on
the behaviour, globally for its library in the process: materials that share a behaviour
must agree on them.

**Versions of TFEL.** The cache of the compiled sources is keyed by the SHA-256 of the
source, of the path and the `--version` of `mfront`, of its options and of the flags of
the compiler: a library links the shared libraries of the TFEL that built it
(`libTFELMaterial.so.5.1.0` and the others of that version, through its run path), which
an update of TFEL removes. TFEL 5.2 brings compatibility modes: a version number that
governs the defaults of MFront and the algorithms of the code that it generates, so that
a behaviour compiled in a mode gives the same results whatever later TFEL compiles it
(the first versioned entities are the physical constants and the trust regions of
Powell's dog leg; a new default of a later version is the default of its own mode only).
From TFEL 5.2 on, `compile_mfront` compiles in the mode 5.2.0
(`--default-compatibility-mode=5.2.0`; a source that declares its own mode in the options
of its DSL keeps it), which the library records (the symbol
`<behaviour>_compatibility_mode`, read by `declared_compatibility_mode`) and the law
loaded by MGIS carries with the version of TFEL that generated it; TFEL 5.1 has no modes
and refuses the option, which is then not given. An MFront configuration file (TFEL 5.2:
`--configuration-file`, the compiler of each language and its flags, the options of the
interfaces), named by `MORPHOGEN_MFRONT_CONFIGURATION`, is passed to every compilation.
conda-forge's TFEL 5.1.0 prints the flags of `tfel-config --compiler-flags` followed by NUL
bytes (the prefix of its build, replaced at installation by a shorter one, is padded
with them): `make` cuts the flags of the makefiles that MFront writes at the first, their
`-std=c++20` is lost and their `-ansi` wins, so that no behaviour compiles. morphoGen
reads that output before compiling and then compiles with `CXXFLAGS="-O2 -std=c++20"`,
which MFront puts in place of its optimization flags, unless the user gives `CXXFLAGS` or
a configuration file. On Linux, the libraries that TFEL 5.2 builds carry the folder of
TFEL's libraries in their run path, so that the codes that load them need no
`LD_LIBRARY_PATH` for TFEL (the inputs that morphoGen writes for Abaqus still put the
folder of the behaviours there, for Abaqus to find `libABAQUSBEHAVIOUR.so`). The
behaviours of morphoGen's tests and its exported sources were compiled by TFEL 5.1.0 and
5.2.0 and integrated by MGIS 3.1 along the paths of the tests: their stresses agree within
$10^{-10}$ of the largest (von Mises and Hill's criterion in small strains and in the
logarithmic space, a Méric–Cailletaud crystal, the porous plasticity of the brick,
Rousselier's kernel).

**Thermal expansion of a behaviour.** An MFront behaviour computes its own thermal strain
from the temperature that MGIS gives it; the expansion of its material (`expansion`)
serves the linear problems and the reference media only. TFEL 5.2's `mfront-query
--compute-stress-free-expansion` tells whether a source computes a stress-free expansion
(`stress_free_expansion`; unknown before 5.2): a material that expands but whose MFront
behaviour computes none warns, when its paths are prepared, that its expansion is not
applied to them.

**Integration.** The points of each MFront material are integrated together by MGIS, with
the consistent tangent, in its pool of threads (as many as Numba's). If an integration
fails, the points of the material count as failures of the step, which is divided as for
morphoGen's behaviours. The Numba and CUDA kernels of morphoGen's behaviours skip the
points of the kind `MFRONT`, so that MFront and native materials mix in one problem. On
the GPU (§35) the arrays of the MFront points are gathered to the host, integrated by
MGIS and scattered back, the rest of the iterations staying on the GPU.

**Twins.** Five behaviours written in MFront (`tests/mfront`) reproduce morphoGen's:

* `VonMisesTwin`, with the brick of standard elasto-viscoplasticity: Hooke's law, the
  Norton flow ($K = 50$, $n = 5$) of a von Mises criterion, linear and Voce isotropic
  hardening ($R_0 = 100$ MPa, $H = 500$ MPa; $Q = 50$ MPa, $b = 20$), Armstrong–Frederick
  and Prager kinematic hardening ($C = 20\,000$ MPa, $D = 200$; $C = 5\,000$ MPa);
* `VonMisesHenckyTwin`, the same in the logarithmic strain space (`@StrainMeasure
  Hencky`), the formulation of morphoGen's finite strains (§33);
* `MericCailletaudTwin`, an implicit scheme of the crystal plasticity of §32 written
  out: the cubic elasticity as an orthotropic stiffness, the 12 octahedral systems,
  Norton flow, isotropic hardening with a uniform interaction matrix,
  Armstrong–Frederick kinematic hardening on each system, its Jacobian by finite
  differences;
* `Elasticity`, isotropic elasticity whose $E$ and $\nu$ are material properties;
* `OrthotropicElasticity`, orthotropic elasticity whose three shear moduli differ
  ($G_{12} = 10\,000$, $G_{23} = 20\,000$, $G_{13} = 30\,000$ MPa), against morphoGen's
  elasticity of the same stiffness: the order of the shear components.

Against morphoGen's kernels along the same paths, the largest differences of the stresses,
relative to the largest stress of each curve, are:

| Case | Difference |
|---|---|
| material point, von Mises, cyclic tension to ±1 % | 2.1·10⁻¹¹ |
| material point, von Mises, tension then reversed shear | 2.6·10⁻¹² |
| material point, von Mises in the logarithmic space, tension to 30 % then shear | 5.4·10⁻¹³ |
| material point, Méric–Cailletaud crystal, tension and compression, two orientations | 2.1·10⁻¹⁰, 2.2·10⁻¹⁰ |
| material point, orthotropic elasticity, the six strain components, unrotated / turned | 1.4·10⁻¹⁶ / 4.9·10⁻¹⁶ |
| FFT, composite of 8 × 7 × 9 voxels (B-bar), tension to 1 % and unloading | 9·10⁻¹⁴ (fields 1.7·10⁻¹³) |
| FFT, the same to 15 % (F-bar, logarithmic space) | 1.1·10⁻¹⁴ |
| FE, composite on tetrahedra, tension and unloading, periodic / kinematic conditions | 3.8·10⁻¹³ / 1.0·10⁻¹³ |
| FE, the same to 5 % (logarithmic space), periodic / kinematic conditions | 8.6·10⁻¹⁵ / 1.7·10⁻¹⁵ |
| FFT, polycrystal of 8 grains on 8³ voxels, tension to 1 % | 5.9·10⁻¹² |
| FFT on the GPU, MFront points against the CPU, small / finite strains | 2.6·10⁻¹⁶ / 4.4·10⁻¹⁶ |

The Newton iterations of the paths are the same in every case; what remains is the
difference of the stopping criteria of the two local integrations.

**Cost.** On the laptop of §35 (in WSL, 20 threads, on the CPU), ten steps of a path on
24³ voxels (884,736 points), with the same Newton iterations:

| Problem | morphoGen | MFront | Ratio |
|---|---|---|---|
| composite (30 % of hard voxels), von Mises, small strains, tension to 1 % | 11.1 s | 22.1 s | 2.0 |
| the same in the logarithmic strain space, tension to 10 % | 19.6 s | 38.2 s | 1.9 |
| polycrystal of 12 grains, Méric–Cailletaud, small strains, tension to 1 % | 23.7 s | 125 s | 5.3 |

The rest of the iterations being the same, the difference is that of the integration of
the points (measured before morphoGen's crystal kernel computed the exponentials of its
hardening once per family, which made it 1.4 to 1.7 times faster, and before the savings
of §32, *The cost of a point*, which made it two to three times faster again). On 16³ voxels of the polycrystal, the integration by MGIS takes three
quarters of the time of the MFront points: its scheme is general, and the Jacobian of
this twin is computed by finite differences, where morphoGen's kernel is written for its
law; the copies between morphoGen's arrays and the states of MGIS, the conversions of the
components and the rotations of the tangents take the remaining quarter. The von Mises
twin, whose brick gives an analytical Jacobian, costs twice morphoGen's kernel.
