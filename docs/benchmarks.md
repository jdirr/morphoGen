# Benchmarks shared with other codes

Three benchmarks compare the codes that compute the apparent properties of periodic
cells: the stiffness and the conduction of a composite, the stiffness and the stresses
of two architected cells, the permeability of arrays and packings of spheres. They are
open to every code, free or not, by finite elements, FFT, boundary elements, lattice
Boltzmann or any other method: each case is given by its **exact geometry** (centres and
radii, struts, an implicit function), which every code discretizes its own way; the
quantities to report have their definitions, units and tolerances; the references
have their uncertainties; a results file holds the values, a command checks it, and the
files received are kept in the repository and summed up on this page.

A fourth benchmark compares the **descriptors** of images, any list of numbers measured
on a microstructure: how much they say of its structure and of its conductivity. It has
its own section [below](#descriptors-of-random-structures).

:::{container} strip
![a simple cubic array of spheres](_static/benchmarks/spheres_simple_cubic.png)
![a random packing of 50 spheres](_static/benchmarks/spheres_random.png)
![the octet truss](_static/benchmarks/lattices_octet.png)
![the sheet gyroid](_static/benchmarks/lattices_gyroid.png)
![a face-centred cubic array of spheres](_static/benchmarks/flow_face_centred.png)
:::

*The cells of the benchmarks: a simple cubic array and a random packing of spheres
(benchmark `spheres`), the octet truss and the sheet gyroid (`lattices`), the
face-centred cubic array of the flow (`flow`).*

## Taking part

```bash
pip install morphogen
morphogen benchmark list                         # the benchmarks, their cases, their quantities
morphogen benchmark show spheres                 # the protocol of one of them
morphogen benchmark inputs spheres -o spheres/ --voxels 64 128 --mesh-size 0.05
# ... solve the cases with your code, fill in spheres/results_template.yaml ...
morphogen benchmark check spheres/results_template.yaml    # your values against the references
```

`inputs` writes in a directory the definitions of the benchmark (`spheres.json`: the
geometry, the materials and the quantities), its protocol (`README.md`), the results
file to fill in (`results_template.yaml`, each quantity commented with its unit and its
definition), the shapes of its cases (`*_spheres.csv`, `octet_struts.csv`) and, on
demand, images of voxels (`--voxels`: `.vti`, `.npy`, `.raw`) and periodic conforming
meshes of 10-node tetrahedra (`--mesh-size`: Gmsh's `.msh`, Abaqus' and CalculiX's
`.inp`, `.vtu`, with the pairs of the facing nodes of opposite faces), the studies of
Code_Aster of these meshes (`--code-aster`) and the cases of OpenFOAM of the flows
(`--openfoam`). They are a convenience: a code may as well build its own discretization
from the exact geometry, which is the definition.

`check` prints, for each quantity, the value, the reference, its uncertainty, the
deviation and the verdict: **pass** within the tolerance, **fail** beyond it (the exit
status is then 1), **missing** for a quantity left `null`. A partial results file is
welcome: a code that computes only the stiffness, or only one case, reports that.

To send results: a pull request that adds the file to `benchmarks/results/<benchmark>/`
of the [repository](https://github.com/jdirr/morphoGen), named after the code (and the
method, when a code sends several), or an issue that holds it. Say in `method` how the
cases were discretized and solved, in `discretization` the size of the meshes or images,
and in `notes` anything a reader needs to reproduce the values (an extrapolation, a
solver tolerance). The files received are checked by the tests of morphoGen and listed
[below](#results-received).

## The benchmarks

### Spheres in a matrix

Glass spheres in an epoxy (Young's moduli 70 and 3 GPa, Poisson's ratios 0.2 and 0.35,
conductivities 1 and 0.2 W/(m K)), 30 % of the volume: the apparent stiffness and
conductivity of the periodic cell, under periodic conditions.

* `simple_cubic`: one sphere at the centre of the unit cube, of radius
  $(0.9/4\pi)^{1/3} \approx 0.4153$: `C11`, `C12`, `C44` (the means of the three
  equivalent components of the cubic tensor) and `conductivity`;
* `random`: 50 spheres of radius $(0.9/200\pi)^{1/3} \approx 0.1127$, at least a quarter
  of their radius apart, their centres in the file `random_spheres.csv` of the package
  (written by `benchmarks/generate_packing.py`): the nine components `C11` ... `C23`,
  `bulk_modulus` and `shear_modulus` (Voigt's projections of the tensor on the isotropic
  ones), `K11`, `K22`, `K33` and `conductivity` (their mean).

The simple cubic array checks the treatment of a curved interface of a high contrast
(23 in stiffness); its conductivity obeys Rayleigh's formula, an independent check of
its reference. The random packing adds the anisotropy of a small volume of a random
medium, and gaps between spheres as narrow as a quarter of their radius.

### Architected cells

A solid of Young's modulus $E_s = 1$ and Poisson's ratio 0.3, the void without
stiffness: the apparent stiffness of the periodic cell (in units of $E_s$, the stresses
averaged over the whole cell, voids included), its anisotropy, and the statistics of
the stresses in the solid.

* `octet`: the octet truss, the union of the capsules of radius 0.05 around its 36
  struts (cylinders closed by balls at the 14 nodes: the corners and the centres of the
  faces of the cube), of relative density about 0.114;
* `gyroid`: the sheet gyroid $|\sin X \cos Y + \sin Y \cos Z + \sin Z \cos X| \le 0.3$,
  $X = 2\pi x$ (and $Y$, $Z$), of relative density about 0.2.

Quantities: `relative_density`, `C11`, `C12`, `C44`, `E100` and `E111` (the Young's
moduli along an edge and along a diagonal of the cell), `zener_ratio`
$2C_{44}/(C_{11}-C_{12})$, and, under the uniaxial macroscopic stress $\Sigma_{11}$
(the other mean stresses zero), the mean of the von Mises stress over the volume of the
solid, `mean_von_mises`, and the value it exceeds in 1 % of that volume, `von_mises_99`,
both over $\Sigma_{11}$. Thin struts and sheets test the resolution of a code; the
largest stress is not asked: the edges where the struts of the octet meet make it
infinite, and it converges slowly where it is finite.

### Flow through spheres

The creeping flow of a Newtonian fluid around fixed spheres, without slip on their
surface, driven through the periodic cell by a uniform body force (the mean pressure
gradient): the permeability $k$ of Darcy's law $\langle v \rangle = -(k/\mu) \nabla p$,
$\langle v \rangle$ the mean velocity over the whole cell.

* `simple_cubic`: a simple cubic array, 20 % of spheres (radius $(0.6/4\pi)^{1/3}$);
* `face_centred`: a face-centred cubic array, 50 % of spheres (four per cell, radius
  $(1.5/16\pi)^{1/3}$);
* `random`: the random packing of the benchmark `spheres`.

Quantities: `permeability` $k/a^2$ ($a$ the radius of the spheres; for the random
packing, the mean of `K11`, `K22`, `K33`) and `drag` $K = 2/(9 c\, k/a^2)$, the drag of
a sphere over that of an isolated sphere at the same mean velocity, Stokes' $6\pi\mu a
\langle v \rangle$, $c$ the fraction of spheres. The arrays are the classic cases of
Zick and Homsy (1982) and of Sangani and Acrivos (1982).

## Conventions

| | |
|---|---|
| stiffness | Voigt's notation, the components 11, 22, 33, 23, 31, 12 and the shear strains doubled ($\gamma = 2\varepsilon$): `C44` is the shear modulus of the plane 23 |
| cubic cells | `C11` is the mean of $C_{11}$, $C_{22}$, $C_{33}$, `C12` that of $C_{12}$, $C_{13}$, $C_{23}$, `C44` that of $C_{44}$, $C_{55}$, $C_{66}$ (the random packing reports each component) |
| `bulk_modulus`, `shear_modulus` | $(C_{11}+C_{22}+C_{33}+2(C_{12}+C_{13}+C_{23}))/9$ and $(C_{11}+C_{22}+C_{33}-C_{12}-C_{13}-C_{23}+3(C_{44}+C_{55}+C_{66}))/15$ |
| `E100`, `E111` | $1/S_{nnnn}$ for the edges and the diagonals of the cube, averaged over the three edges and the four diagonals, $S = C^{-1}$ |
| stresses of the solid | volume-weighted: the mean, and the 99th percentile of the distribution by volume, of the von Mises stress over the solid; computed from the values at the points, elements or voxels of the code, as it can |
| units | GPa, W/(m K); the lattices in units of $E_s$; the flow without dimension |

## The references

The references are morphoGen's finite elements: periodic conforming meshes of 10-node
tetrahedra, curved along the interfaces (Taylor and Hood's elements for the flow),
solved on three meshes of decreasing size $h$ and extrapolated to $h = 0$, the order of
convergence estimated from the three; the uncertainty of a reference is the size of the
extrapolation, the distance from the finest mesh. They are checked against morphoGen's
FFT solver and lattice Boltzmann method on voxels (extrapolated to the first order from
their two finest images where the three finest values are monotone, otherwise those of
the finest image: the fraction of thin struts and sheets on voxels oscillates with the
resolution), against Code_Aster run on the same meshes (another implementation of the
same elements and periodic conditions), against OpenFOAM on voxels (finite volumes,
another discretization of the flow), against Rayleigh's formula for the conductivity
of the simple cubic array, and against the drag of cubic arrays and random packings in
the literature (Zick and Homsy, Sangani and Acrivos, van der Hoef et al.). The series,
the extrapolations and these checks are in `benchmarks/convergence.md` of the
repository, written by `benchmarks/compute_references.py` from the solutions of
`benchmarks/convergence.jsonl`.

The uncertainties are at most two fifths of the tolerances of the checks, 33 of the 46
less than a tenth. The largest is that of `C12` of the octet, 0.37 of its tolerance: the
meshes round the sharp edges where the struts meet over an element, and the stiffness
converges at the first order in the size of the elements. Two cases of the flow need
more meshes. The face-centred array is solved on five: its spheres are 0.087 apart, and
the two coarsest span the gaps with an element or so. The random packing is solved on
four: its three coarsest gave orders of convergence above 4, out of the asymptotic
range, and with the fourth (0.07) the three finest give orders of 2.6 to 3.1. The
references of both are extrapolated from their three finest meshes. The `drag` of the
flows and Zener's ratio of the lattices are computed from the references of the
quantities they are functions of, and their uncertainties include the distance to
their own extrapolation.

**OpenFOAM.** Its flows are those of v1912 of Ubuntu 24.04, on cases written as
`--openfoam` writes them ($48^3$, $64^3$ and $96^3$ voxels, a cell per voxel of the pores). The build
of v2412 of conda-forge first tried gave, for the simple cubic array on $32^3$ voxels,
pressure gradients along x, y and z 19 % apart, where the cubic symmetry makes them
equal: isolated on plates, the fault lies in its flows along x between walls normal to z
(the [installation guide](installation.md); the theory, §111). The cases of `--openfoam`
flow along x: check the build of OpenFOAM that runs them on such a slit first, as
`test_with_openfoam` does. Comparing codes on shared cases is also what finds such faults.

**What the checks found.**

* Code_Aster, on the same meshes, agrees with morphoGen's elements within $4\cdot10^{-7}$
  (the simple cubic array), $3\cdot10^{-6}$ (the octet), $9\cdot10^{-7}$ (the gyroid, on
  the second of its meshes: the finest, of 1.6 million equations, asks Code_Aster's
  direct solver for 12 GB out of core) and $6\cdot10^{-5}$ (the random packing): the two
  implementations of the same elements and periodic conditions.
* Rayleigh's formula, with its term of the octupoles, gives the conductivity of the
  simple cubic array within 0.014 %.
* The drag of the cubic arrays in the literature, at fractions on either side of those
  of the benchmark, is found by morphoGen's elements, on meshes as those of the
  references and extrapolated alike, within the digits of the sources. The simple cubic
  arrays, on either side of 20 %: Zick and Homsy's (1982,
  [doi:10.1017/S0022112082000627](https://doi.org/10.1017/S0022112082000627)) 4.292 and
  7.442 at 12.5 and 21.6 % of spheres within 0.008 %, and Sangani and Acrivos's (1982)
  at 11, 18, 27 and 38 % within 0.044 %, as Table 1 of Bogner, Mohanty and Rüde
  ([arXiv:1401.2025](https://arxiv.org/abs/1401.2025)) gives it (their lattice Boltzmann
  drags and their deviations from it, to three digits). The face-centred cubic arrays,
  on either side of 50 %: Zick and Homsy's 7.758, 16.6, 33.5 and 57.4 at 21.6, 34.3, 45
  and 52.36 % (their Table 2), within 0.015, 0.24, 0.04 and 0.07 %: within the
  uncertainties of both at 21.6 % (7.758 ± 0.001 by their Table 1, 7.757 ± 0.002 here),
  within the rounding of their third digit beyond. The values of this check are in
  `benchmarks/convergence.md` (`compute_references.py literature`).
* The random packing against the lattice Boltzmann simulations of van der Hoef, Beetstra
  and Kuipers (2005,
  [doi:10.1017/S0022112004003295](https://doi.org/10.1017/S0022112004003295)): at 30 %,
  their Table 1 gives $F = (1 - c)K$ = 7.22 ± 0.06 (their drag leaves out the share of
  the mean pressure gradient), the mean of 10 to 30 flows through packings of 54 spheres
  of the hard-sphere fluid. The benchmark's packing is not one of those: its spheres are
  kept a quarter of their radius apart, and its drag, $K$ = 10.994 ($F$ = 7.696), is
  6.6 % above theirs. Eight packings of the hard-sphere fluid in the same box, with the
  same 50 spheres (grown by the Lubachevsky–Stillinger algorithm), solved by morphoGen's
  lattice Boltzmann method on $64^3$ voxels as the benchmark's packing, have a drag
  0.928 times its own (0.917 for two of them on $64^3$ voxels as on $96^3$): scaled to
  the reference, $F$ = 7.144 ± 0.03, 1.05 % below van der Hoef et al.'s 7.22 ± 0.06, and
  1.8 % above their fit (7.015). Grown with the benchmark's gap, the same packings have
  a drag 13 % higher: the near contacts of the hard-sphere fluid (52 pairs of spheres
  less than a quarter of a radius apart in each packing), which the benchmark's gap
  removes for its meshes, lower the drag of a random packing by 7 to 12 %. The values of
  this check are in `benchmarks/convergence.md` too.
* OpenFOAM and the lattice Boltzmann method agree on the same images within half a per
  cent on the arrays and about one per cent on the random packing: two discretizations
  of the flow on the same voxels.
* The voxel methods meet the tolerances on the spheres and miss them where thin sheets,
  thin struts or narrow gaps span a few voxels: the FFT solver of morphoGen on the
  stiffness of the gyroid (−2.1 % at $128^3$, for 2 %) and on the relative density of the
  octet (−1.0 %, for 0.5 %); on the face-centred array, whose spheres are 0.087 apart,
  the lattice Boltzmann method of morphoGen and OpenFOAM alike (−1.9 % at $96^3$, for
  1 %). Their values there go down from $48^3$ to $64^3$, then up: not monotone, the
  finest image stands, but extrapolated from $64^3$ and $96^3$ they would come within
  0.5 % (OpenFOAM) and 0.6 % (lattice Boltzmann) of the reference.
* The random packing needs finer images: its spheres span 11 voxels in radius at
  $96^3$ (those of the simple cubic array 35), and its narrowest gaps, a quarter of
  their radius, 2.7 voxels. From $64^3$ to $128^3$ both voxel methods are 1.4 to 2.5 %
  low, and their series have not turned: OpenFOAM's goes down from $48^3$ to $96^3$,
  and its extrapolation from $64^3$ and $96^3$ (−2.6 %) misses the tolerance of 2 %. On
  $192^3$ the lattice Boltzmann method is 1.5 % low; its values rise from $96^3$ on, and
  extrapolated from $128^3$ and $192^3$ they come within 0.34 % of the references, an
  independent confirmation of them.

These results are kept, as those of any code would be: the tolerances say what a
converged solution reaches, not what a given resolution does.

The references are those of the version 1 of the definitions. They are provisional in
one sense: results of other codes that agree with them tighten them, and a disagreement
is examined and published here, with the references revised if they are at fault.

% references: begin
**spheres**

| case | quantity | unit | reference | uncertainty | tolerance |
|---|---|---|---|---|---|
| `simple_cubic` | `C11` | GPa | 8.44427 | 0.0005 | 1 % |
| `simple_cubic` | `C12` | GPa | 3.4066 | 0.0002 | 1 % |
| `simple_cubic` | `C44` | GPa | 1.88972 | 8e-05 | 1 % |
| `simple_cubic` | `conductivity` | W/(m K) | 0.325474 | 9e-07 | 0.5 % |
| `random` | `C11` | GPa | 8.00111 | 0.008 | 1 % |
| `random` | `C22` | GPa | 7.96815 | 0.004 | 1 % |
| `random` | `C33` | GPa | 7.91348 | 0.003 | 1 % |
| `random` | `C44` | GPa | 2.15116 | 0.0007 | 1 % |
| `random` | `C55` | GPa | 2.14313 | 0.002 | 1 % |
| `random` | `C66` | GPa | 2.11786 | 0.002 | 1 % |
| `random` | `C12` | GPa | 3.66277 | 0.004 | 1 % |
| `random` | `C13` | GPa | 3.68723 | 0.004 | 1 % |
| `random` | `C23` | GPa | 3.70153 | 0.004 | 1 % |
| `random` | `bulk_modulus` | GPa | 5.1085 | 0.004 | 0.5 % |
| `random` | `shear_modulus` | GPa | 2.13839 | 0.002 | 1 % |
| `random` | `K11` | W/(m K) | 0.326889 | 0.0002 | 0.5 % |
| `random` | `K22` | W/(m K) | 0.326595 | 0.0003 | 0.5 % |
| `random` | `K33` | W/(m K) | 0.325855 | 0.0002 | 0.5 % |
| `random` | `conductivity` | W/(m K) | 0.326439 | 0.0002 | 0.5 % |

**lattices**

| case | quantity | unit | reference | uncertainty | tolerance |
|---|---|---|---|---|---|
| `octet` | `relative_density` | 1 | 0.113984 | 6e-06 | 0.5 % |
| `octet` | `C11` | E_s | 0.0267502 | 8e-05 | 2 % |
| `octet` | `C12` | E_s | 0.0131771 | 0.0001 | 2 % |
| `octet` | `C44` | E_s | 0.012439 | 5e-05 | 2 % |
| `octet` | `E100` | E_s | 0.0180204 | 2e-05 | 2 % |
| `octet` | `E111` | E_s | 0.030237 | 0.0001 | 2 % |
| `octet` | `zener_ratio` | 1 | 1.83289 | 0.008 | 2 % |
| `octet` | `mean_von_mises` | 1 | 21.1926 | 0.01 | 2 % |
| `octet` | `von_mises_99` | 1 | 38.588 | 0.05 | 5 % |
| `gyroid` | `relative_density` | 1 | 0.193448 | 2e-07 | 0.5 % |
| `gyroid` | `C11` | E_s | 0.0977837 | 6e-07 | 2 % |
| `gyroid` | `C12` | E_s | 0.0459579 | 1e-07 | 2 % |
| `gyroid` | `C44` | E_s | 0.0286928 | 6e-07 | 2 % |
| `gyroid` | `E100` | E_s | 0.0683958 | 9e-07 | 2 % |
| `gyroid` | `E111` | E_s | 0.0747692 | 1e-06 | 2 % |
| `gyroid` | `zener_ratio` | 1 | 1.10728 | 8e-06 | 2 % |
| `gyroid` | `mean_von_mises` | 1 | 8.13786 | 0.009 | 2 % |
| `gyroid` | `von_mises_99` | 1 | 14.7209 | 0.06 | 5 % |

**flow**

| case | quantity | unit | reference | uncertainty | tolerance |
|---|---|---|---|---|---|
| `simple_cubic` | `permeability` | 1 | 0.163976 | 6e-06 | 1 % |
| `simple_cubic` | `drag` | 1 | 6.77606 | 0.0003 | 1 % |
| `face_centred` | `permeability` | 1 | 0.00926613 | 2e-06 | 1 % |
| `face_centred` | `drag` | 1 | 47.9644 | 0.01 | 1 % |
| `random` | `K11` | 1 | 0.0685348 | 0.0001 | 2 % |
| `random` | `K22` | 1 | 0.0667426 | 0.0001 | 2 % |
| `random` | `K33` | 1 | 0.0668557 | 8e-05 | 2 % |
| `random` | `permeability` | 1 | 0.0673785 | 0.0001 | 2 % |
| `random` | `drag` | 1 | 10.9937 | 0.02 | 2 % |
% references: end

## Results received

% results: begin
| benchmark | file | code | method | pass | fail | missing |
|---|---|---|---|---|---|---|
| flow | `flow/morphogen_fe.yaml` | morphoGen | morphoGen, finite elements | 9 | 0 | 0 |
| flow | `flow/morphogen_lbm.yaml` | morphoGen | morphoGen, lattice Boltzmann method | 7 | 2 | 0 |
| flow | `flow/openfoam.yaml` | OpenFOAM | finite volumes (simpleFoam), a hexahedral cell per voxel of the pores, periodic, driven by meanVelocityForce; cases written and run by morphoGen | 2 | 7 | 0 |
| lattices | `lattices/code_aster.yaml` | Code_Aster | finite elements, 10-node tetrahedra (MECA_STATIQUE, THER_LINEAIRE), periodic conditions LIAISON_GROUP, studies written and run by morphoGen | 14 | 0 | 4 |
| lattices | `lattices/morphogen_fe.yaml` | morphoGen | morphoGen, finite elements | 18 | 0 | 0 |
| lattices | `lattices/morphogen_fft.yaml` | morphoGen | morphoGen, FFT solver | 12 | 6 | 0 |
| spheres | `spheres/code_aster.yaml` | Code_Aster | finite elements, 10-node tetrahedra (MECA_STATIQUE, THER_LINEAIRE), periodic conditions LIAISON_GROUP, studies written and run by morphoGen | 19 | 0 | 0 |
| spheres | `spheres/morphogen_fe.yaml` | morphoGen | morphoGen, finite elements | 19 | 0 | 0 |
| spheres | `spheres/morphogen_fft.yaml` | morphoGen | morphoGen, FFT solver | 19 | 0 | 0 |
% results: end

## Descriptors of random structures

A *descriptor* is any list of numbers computed from an image: a few densities, a
correlation function, a curve, the features of a neural network. The benchmark
`descriptors` measures how much such numbers say of a structure **beyond its volume
fraction and its specific surface**, which are the same in all its images.

![a section of each of the twelve structures, the solid in black](_static/benchmarks/descriptors_structures.png)

*The twelve structures (sections of 128² pixels, the solid in black).*

### The images

Twelve random structures, isotropic and periodic, give 50 images each. Every image is half
solid (within 0.01 %) and has the specific surface of its case (within 2 %):

| Case | Images | Specific surface |
|---|---|---|
| `volumes` | 600 volumes of 64³ voxels | 0.1 per voxel |
| `noisy` | the same volumes, 1 % of the voxels of each phase turned into the other at random | the same before the noise |
| `sections` | 600 plane sections of 128² pixels, of other volumes | 0.125 per voxel in these volumes |

Each image also draws a parameter that varies its structure within its kind, so that the
kinds come close to one another: the shortest rods are nearly spheres.

| Structure | What it is | What varies |
|---|---|---|
| `spheres`, `spheres_negative` | spheres of random centres, which overlap (the Boolean model), and the pores between them | the spread of the radii, up to 80 % of their mean |
| `packing`, `packing_negative` | hard spheres, as in a fluid, and the pores between them | the spread of the radii, up to 50 % of their mean |
| `rods`, `rods_negative` | rods with round ends, which overlap, and the pores between them | the length, 1.5 to 5.5 diameters |
| `sheets`, `sheets_negative` | sheets around the zeros of a Gaussian field, and the pores between them | the spectrum of the field |
| `gaussian` | a Gaussian field cut at its median | the spectrum of the field |
| `waves` | the same with waves of nearly one length, as in spinodal decomposition (Cahn 1965) | the spread of the wave numbers, 2 to 27 % |
| `cells` | the cells of a Voronoi mosaic, solid or not at random | the regularity of the points |
| `leaves` | balls fallen one over the other (dead leaves), solid or not at random | the spread of the radii, up to 80 % of their mean |

A structure and its negative have the same covariance, since both phases fill half of the
image. A descriptor drawn from the covariance alone, or from the scattered intensity, its
Fourier transform, therefore recognizes at most two thirds of the images: the four structures
without a negative, and half of the eight others.

The images are not stored: `morphogen` draws each one from its seed and checks its sum, so that
everyone has the same.

### The two scores

* `recognition`: the share of the images whose structure is found from the numbers. Chance
  gives 8.3 %.
* `conductivity_error` (volumes only): the solid conducts a hundred times more than the
  pores, and the effective conductivity $k$, computed on the voxels, is predicted from the
  numbers. The score is the root mean square of $\ln(k_{\text{predicted}}/k)$, in %. It is 46 %
  without any number, and 7 % from the name of the structure alone. For a noisy volume, $k$ is
  that of the volume without noise.

Both are fitted on four fifths of the images and applied to the last fifth, five times over.
All descriptors are read by the same statistics, without a setting to choose, so that the
scores compare the descriptors and not the learning machines. Each number is replaced by its
rank among the training images, as a quantile of the normal law: units and logarithms do not
matter. A linear discriminant then finds the structure, and a kernel regression the
conductivity ([theory notes](theory.md) §443).

### Scoring a descriptor

```bash
morphogen benchmark inputs descriptors -o descriptors/   # the images, the protocol
# ... write your numbers in a file per case, one line per image, in their order ...
morphogen benchmark score volumes=my_volumes.csv sections=my_sections.csv -o mine.yaml
morphogen benchmark compare benchmarks/results/descriptors/*.yaml mine.yaml
```

`inputs` writes the images of a case in one file (`volumes.npy`: 600 × 64 × 64 × 64 of 0 and
1; `--image-format raw` for the bytes alone, `--case sections` for one case) and their list,
`images.csv`. `score` reads a text file or an `.npy` table, for one case or several;
`--structures` shows what each structure is mistaken for. The same from Python, without files:

```python
import numpy as np

from morphogen.analysis import parallel_sets
from morphogen.benchmarks import descriptors, structures

# the Euler characteristic of the solid eroded and dilated by 0 to 3 voxels
numbers = [
    parallel_sets(im, 1, [-3, -2, -1, 0, 1, 2, 3])["euler_density"]
    for im in structures.images("sections")
]
print(descriptors.score("sections", numbers))
```

Settings (sizes, filters) may be chosen on these images, as long as they are the same for
all of them and said in the file. A descriptor learnt on images must have been learnt on
others. To send a result, complete the first lines of `mine.yaml` and send it as
[above](#taking-part), with the tables of the numbers.

### The scores received

![the two scores of each descriptor](_static/benchmarks/descriptors_scores.png)

The recognition in the three cases, then the error on the conductivity $k$, in %. The best
recognition comes first, in the mean over the cases. `numbers` says how many the descriptor has, in
a volume and in a section where they differ. The time, in ms, is that of one volume on one core;
the curves are measured together, in the time of them all, and so are the two descriptors of
persistent homology.

% descriptors: begin
| descriptor | numbers | volumes | noisy | sections | $k$, volumes | $k$, noisy | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `persistence_images` | 150/100 | 99.2 | 94.8 | 94.7 | 5.7 | 7.5 | 510 |
| `minkowski_curves` | 164/123 | 98.8 | 87.3 | 96.7 | 6.3 | 11.3 | 42 |
| `lineal_path` | 48 | 93.8 | 94.8 | 91.7 | 8.9 | 9.3 | 26 |
| `granulometry` | 46 | 97.5 | 81.3 | 97.7 | 6.9 | 15.6 | 620 |
| `betti_curves` | 123/82 | 98.5 | 81.7 | 94.3 | 7.4 | 12.7 | 510 |
| `surface_curve` | 41 | 96.8 | 82.5 | 94.5 | 7.4 | 12.1 | 42 |
| `curvature_curve` | 41 | 97.7 | 83.5 |  | 6.3 | 12.7 | 42 |
| `volume_curve` | 41 | 95.3 | 73.0 | 96.0 | 7.1 | 11.2 | 42 |
| `euler_curve` | 41 | 95.2 | 72.2 | 93.8 | 9.4 | 15.3 | 42 |
| `cluster_function` | 48 | 79.0 | 80.3 | 89.2 | 20.3 | 21.0 | 110 |
| `covariance` | 24 | 61.5 | 62.0 | 58.5 | 43.8 | 43.7 | 6.3 |
| `minkowski` | 4/3 | 65.2 | 49.5 | 46.0 | 10.1 | 14.0 | 37 |
| `betti_numbers` | 3 | 59.5 | 36.0 | 56.2 | 16.1 | 35.2 | 9.2 |
| `fraction_surface` | 2 | 8.2 | 7.5 | 9.5 | 46.4 | 46.5 | 37 |

| descriptor | code | what it is |
|---|---|---|
| `persistence_images` | morphoGen | the persistence images of the solid eroded and dilated by up to 10 voxels |
| `minkowski_curves` | morphoGen | the volume, the surface, the mean curvature and the Euler characteristic of the solid eroded and dilated by up to 10 voxels (three in a section) |
| `lineal_path` | morphoGen | the lineal-path functions of the two phases, lags of 1 to 24 voxels |
| `granulometry` | morphoGen | the openings of the two phases by balls of 1 to 12 voxels |
| `betti_curves` | morphoGen | the Betti numbers of the solid eroded and dilated by up to 10 voxels, by persistent homology |
| `surface_curve` | morphoGen | the surface of the solid eroded and dilated by up to 10 voxels |
| `curvature_curve` | morphoGen | the mean curvature of the solid eroded and dilated by up to 10 voxels |
| `volume_curve` | morphoGen | the volume of the solid eroded and dilated by up to 10 voxels (the distribution of the distances to the interface) |
| `euler_curve` | morphoGen | the Euler characteristic of the solid eroded and dilated by up to 10 voxels |
| `cluster_function` | morphoGen | the two-point cluster functions of the two phases, lags of 1 to 24 voxels |
| `covariance` | morphoGen | the covariance (two-point probability function), lags of 1 to 24 voxels |
| `minkowski` | morphoGen | the four Minkowski densities: volume, surface, mean curvature, Euler characteristic (three in a section) |
| `betti_numbers` | morphoGen | the three Betti numbers: pieces, tunnels, cavities |
| `fraction_surface` | morphoGen | the volume fraction and the specific surface |
% descriptors: end

A recognition has a standard error of 0.4 to 2 %, so that the best ones are equal on the volumes.
What these scores say:

* **The fraction and the surface** recognize nothing, as they must. They do not give the
  conductivity either, which goes from 0.056 to 0.39 in these volumes.
* **The covariance** stays below two thirds, and predicts the conductivity hardly better than
  no number at all. A structure and its negative share it, and one of the two can conduct five
  times more than the other. The cluster functions add to it only where a phase is in several
  pieces, such as the hard spheres.
* **A curve says more than a number.** The four Minkowski densities recognize 65 % of the
  volumes, the three Betti numbers 60 %. Followed while the solid is eroded and dilated, the
  same measures recognize 95 to 99 %. The curve of the Euler characteristic is a known descriptor
  of images and fields (Smith & Zavala 2021), and one pass over them is enough to count it (Laky &
  Zavala 2024, after others: [theory notes](theory.md) §441).
* **Noise separates the best ones.** With one voxel in a hundred wrong, the lineal path and
  the persistence images still recognize 95 %. The granulometry and the curves of the eroded and
  dilated solid fall to 72 to 87 %, since an erosion opens a hole around each wrong voxel.
  Clean the image first: once each voxel has taken the majority of the 27 around it, the four
  Minkowski curves recognize 99 % of the noisy volumes.
* **The conductivity** follows from the persistence images within 6 %, better than from the
  name of the structure (7 %), and from the lineal path within 9 %, with noise or without.

All these images are isotropic, half solid and of one scale: elsewhere the order may change.

## Public datasets to check morphoGen against

Other groups publish datasets of microstructures and of their responses, and other codes
their test suites. Twenty-two are wired into morphoGen (`morphogen.validation`). Their data are
fetched at run time and checked against their MD5 or SHA-256 sums, never shipped: their
licences do not allow it, the data are large, or they stay where their authors keep them.

| Dataset | What morphoGen computes | Agreement |
|---|---|---|
| Digital rock physics benchmark (Andrä et al. 2013; public, no licence): a Fontainebleau sandstone (288 × 288 × 300 voxels of 7.5 µm) and a pack of 621 spheres; the moduli, permeabilities and formation factors of eight codes (`validation.digital_rocks`, `examples/images_to_models.py`) | the porosities; the identification of their models and the envelope test; the formation factor of the pack by FFT; the formation factor and the dry moduli of the Fontainebleau sandstone, whole and by octants, its faces treated as each code treated them (`examples/digital_rocks.py`) | porosities 0.1467 and 0.3433 (the paper's 0.147 and 0.343); the models of the pack rejected by their Euler curves; the formation factor of the pack 4.58 against the codes' 4.3 to 4.8 (mid-range 4.55), on images five times coarser ([tutorial](tutorial_images.md), §6); the Fontainebleau sandstone's formation factor 29.4 with a layer of brine (FEM-C 29.4), 28.5 mirrored (FEM-F 29.6), 32.5 joined across the box, and fluxes across the faces alone 1.20 times more (the explicit jumps 41.6); its dry moduli 24.15 and 26.41 GPa (the finite elements 24.1 to 24.3 and 26.6) ([theory notes](theory.md) §232) |
| Diggle's heather (Diggle 1981; spatstat.data, GPL ≥ 2): the mosaic of a plant in a plot of 10 × 20 m, in three digitizations (`validation.heather`, read without R; `examples/heather.py`) | the identification of its model and the envelope tests | on Diggle's digitization (cells of 10 cm), Boolean discs of 2.07 per m² and mean radius 31.5 cm, or 2.17 per m² and 29.7 cm with a law of radii, as Diggle's fit (2.1 to 2.2 per m², 31 cm), not rejected with 39 realizations (p = 0.075), rejected with 499 (0.006, and 0.008 with a law of radii) by their Euler curve; on the finer one of 256 × 512, rejected with 39 (0.025 and 0.050) and with 499 (0.006 and 0.008), the Voronoi mosaic with 499 (0.026), the Gaussian excursion not (0.26) |
| Mechanical MNIST (Lejeune 2020; CC BY-SA 4.0): blocks of 28 × 28 pixels of moduli `1 + 99 b/255` (handwritten digits) pulled by finite elements of order 2 (`validation.mechanical_mnist`, `examples/mechanical_mnist.py`) | the reaction force at a displacement of 0.01 (linear) with the sections of pixels, each pixel divided into 4 × 4 elements | 100 test samples: a mean error of +0.07 %, mean absolute 0.09 %, largest 0.40 % (1.6 % with one element a pixel, 0.5 % with 2 × 2) |
| Patchy tiles of Lin et al. (2026; Figshare 10.6084/m9.figshare.33456571 and the repository of their code, no licence stated): the 10,430 final snapshots of 400 tiles, every design of 12 patch sites at 10 protrusion ratios, and the descriptors and split their code computed (`validation.patchy_assembly`, read without their code) | the descriptors of every snapshot (`analysis.order`), the surrogate and inverse design of the paper (`design.adjoint`), the assemblies of `patchy_tiles` | RDF identical in 10,428 runs, BO in 9,139 (the others one or two tiles apart: ties); VC by its published definition in 63 runs only; a retrained surrogate at a test error of 2.60 x 10⁻³ (paper 2.33 x 10⁻³); the best run of the record found for 10 of the 14 targets; `patchy_tiles` nears the paper's assemblies as its anneal lengthens, and at the paper's whole schedule (5.2 x 10⁷ steps) the paper's own run of the design is the nearest of the 10,430 to morphoGen's assembly, or the second, for six of seven designs (the 11th for 3².4.3.4); kagome over four seeds: 42 % of the patches in trimers at the default schedule, 80 to 84 % at a quarter of the paper's (the paper's run 3rd to 613th nearest), 86 to 91 % at the whole schedule (the paper's run the nearest at every seed), 92 % in the paper's run |
| OpenSG's test suite (github.com/wenbinyugroup/OpenSG at 61a9dac, Apache-2.0): 36 structure genomes of solid elements (laminates, plates and solids of 1-D, 2-D and 3-D SGs, 8 beams) with the reference values of its tests (`validation.opensg_cases`, `examples/opensg_cases.py`) | the laws of 34 cases by morphoGen's laminates, plate cells, beams (sections and periodic cells) and periodic finite elements (of tetrahedra, of the plane, of voxels) on the same discrete equations | 26 of 34 to the eight digits of the references (scaled differences `1.3e-11` to `3.6e-8`; the Timoshenko beam of a honeycomb sandwich `1.4e-8`, the plates of 2-D SGs of the same sandwich `2.3e-8`); a plate of 42 quadrilaterals `6.9e-2`, an O-grid of quadrilaterals `1.0e-2` and six coarse beams of quadrilaterals and hexahedra `9.2e-3` to `0.17` (cut into triangles and tetrahedra, as far from the converged values as the references); OpenSG itself on the cells and sections morphoGen writes, beams of Timoshenko included: the same to the digits it prints ([theory notes](theory.md) §307) |
| A tailored composite wing box of NASA Langley (Wijayratne 2004, NASA/CR-2004-212650, public use): its geometry, layups and material, and its bending, twist and strains measured under a force at the corners of its tip (`validation.wing_box`, the [case study](case_wing_box.md)) | the 6 × 6 of Timoshenko's beam of its section meshed ply by ply, the cantilever, the strains of the gauges and the plies' failure | the stiffnesses of the report's closed-form box within 2.6 %; with brackets inferred from the root's strains, the bending within 4 %, the coupled twist within 12 % and the root strains within 8 %; the twist under the torque ten times any beam's, the open tip distorting ([theory notes](theory.md) §308) |
| A closed-cell AlSi10Mg foam (Schlüter et al. 2026; Zenodo 10.5281/zenodo.16980358, CC BY 4.0): three segmented scans, the nanoindentation of the walls, compression tests with image correlation, and the paper's homogenization and simulated tests (`validation.alsi_foam`, the [case study](case_alsi_foam.md)) | the moduli of the cores of the plates between platens by the FFT solver; the plates' thickness read through their raw scans; the plates whole from their scans, their ends and the walls the platens touch, the strain of the tests' face by virtual extensometers | the paper's measured moduli again within 2.8 % for ten ramps of eleven; 13 % below to 23 % above the paper's simulated tests; the tests 0.95 to 1.91 times morphoGen's; the plates isotropic in their plane within 10 %, their contacts making them as anisotropic as the tests, two of three bracketed ([theory notes](theory.md) §309, §311) |
| Thirteen thin walls of 316L built by laser directed energy deposition (Gonzalez-Val, Lodeiro & Diez 2021; Zenodo 10.5281/zenodo.5031586, CC BY 4.0): their toolpaths, tomographies (0.10 mm voxels) and, for four, process logs with thermocouples (`validation.ded_coupons`, the [case study](case_ded_walls.md)) | the cracks of the walls, their depths and their cost in stiffness; the thickness and relief of the walls; the places of the thermocouples and the temperature of the plate during the build | six walls cracked (three to four cracks per cm², most of them inside), three of them twins of sound ones, which the record does not mention; the plate of two builds predicted within 7 °C (rms) from a third, a fourth 22 °C too cold; no mechanical test to compare the stiffness with ([theory notes](theory.md) §360 to §363) |
| Fourteen lithium-ion electrodes of the NLR battery microstructure library (formerly NREL; use and copying free of charge with credit to DOE/NLR/Alliance): NMC532 and graphite volumes with their carbon-binder, and the tortuosity factors measured and computed by Usseglio-Viretta et al. (2018) (`validation.battery_electrodes`, the [case study](case_electrodes.md)) | the through-plane tortuosity factors of the pores, with and without the carbon-binder, by the scheme of TauFactor | TauFactor's values within 0.25 % on all fourteen (the rounding of the table); against the impedance, three electrodes within the uncertainty of V&V 20, the others missed both ways ([theory notes](theory.md) §310) |
| Bars of ULTEM 9085 printed by material extrusion, solid and with air gaps of 0.25 to 0.75 mm (Forés-Garriga et al. 2020; data doi:10.17632/xw37dn4549.1, CC BY 4.0, downloaded by hand) (`validation.printed_bars`) | their weights and their moduli in tension and bending from the beads of their toolpaths, by the FFT solver; the rounding and the modulus of the beads from the solid bars | the weights of the sparse bars over the solid ones within 0.015 (0.02 and 0.06 for two upright bars); their fifteen moduli within 19 % on average, −38 % (flat, 0.75 mm, tension) to +6 %, all but one too soft |
| Lattices of laser-sintered polyamide 12 (Cobian et al. 2024; Zenodo 10.5281/zenodo.13747315, CC BY 4.0): 230 tensions of struts of 0.5 to 1.5 mm, compressions of 17 cells of one shape at five sizes and of nine lattices of a thousand cells (`validation.polyamide_lattices`, the [case study](case_pa12_lattices.md)) | the moduli and strengths of the curves; the cell as designed by the FFT solver, the lattice by a frame of beams | the designs within 1 % and 5 % of the paper's computations, the largest cell at 101 % of its design; the smallest at 25 %, which the struts explain |
| The random loading paths of an elasto-plastic fibre composite (Wu et al. 2020; Zenodo 10.5281/zenodo.3902663, CC BY 4.0, 298 MB): 9,957 walks, 46 test paths and the recurrent network of the paper (`validation.composite_paths`, the [case study](case_learned_paths.md)) | the network again, by the paper's measure; the learned laws trained on 300 to 3000 walks | the network at 5.2 × 10⁻⁶ and 1.4 × 10⁻⁵ for 4.3 × 10⁻⁶ and 1.5 × 10⁻⁵; the laws at 1 % on the walks, 0.7 % the network, and 5 to 8 % on the cycles, 1.5 % the network |
| Scans of carbon fibre composites: the pultruded and pre-preg scans of Jeppesen et al. (2021; Zenodo 4446499, CC BY 4.0, TXM files of 2 GB, with their notebooks) and the scan, hand-marked test slice and centre lines of Emerson et al. (2017; DTU, 1.2 GB) (`validation.fibre_scans`, `examples/fibre_scans.py`) | the orientation of the fibres by the structure tensor on Jeppesen et al.'s crops, scales and masks; the centres of Emerson et al.'s test slice by sections and by templates; their Table 2 from their centre lines and from morphoGen's tracks of their region, processed and turned as theirs | Jeppesen et al.: median angles 1.315° and 1.975° (theirs 1.3° and 1.9°, read from bins of 0.1° as theirs: the same), the spreads of the projected angles within 0.1 % (pultruded) and 0.6 % (pre-preg), the orientation efficiency 0.9973 (0.9973); a mean projected angle of the opposite sign ([theory notes](theory.md) §337). Emerson et al.: 99.7 % of the 1068 marks found by the templates, 97.3 % by the sections, 74 % by the likelihood score of Creveling et al. (their classifier 100 %); Table 2 from their lines to the digit, and from morphoGen's tracks 1.593°, 1.232°, 0.774° and a mean direction 2.128° off the axis (theirs 1.61°, 1.23°, 0.79°, 2.14°) |
| The strains of 605 grains of Ti-7Al under load (Turner et al. 2016; NIST's Materials Data Repository, as the next four, hdl:11256/599, CC0; `validation.grain_strains`, `examples/ti7al_grains.py`) | the elastic strain of each grain on the specimen's own grains by the FFT solver, then with slip | rank correlation 0.71 at 181 MPa where the shapes are known, against 0.42 without neighbours; at 496 MPa 0.42 with slip, 0.33 without, within the scatter ([theory notes](theory.md) §382) |
| Twelve synthetic scans of plies at 0°, ±45° and +45/−60° (Creveling et al. 2019; hdl:11256/988, no licence stated; `validation.fibre_scans`, `examples/fibre_scans.py`) | the fibres tracked by templates, against their known centres | every section found and every fibre followed whole from 8.8 pixels across; at 4.1 pixels 98 to 99 % of the sections, 84 to 96 % of the fibres whole. By the measures of the paper, 97 to 100 % of the fibres of the plies at an angle found (theirs 94 to 97 %) and tracks nearer to their length (1 to 5 % off, theirs 6 to 8 %), but centres less exact on the finest scans: 0.8 to 3.0 % of a diameter off at 17 pixels (theirs 0.4 to 1.8 %) ([theory notes](theory.md) §383) |
| A unidirectional ply of A42 carbon fibres in epoxy (hdl:11256/438, 962, 963 and 664, no licence stated; constants of Gao et al. 2020; `validation.carbon_ply`, `examples/carbon_ply.py`) | its bean-shaped sections, and its constants from those of the fibre and the resin | `E1` 124.4 GPa (125.2 measured), `E2` 8.64 (8.89), `ν12` 0.331 (0.327), `G12` 4.38 (4.82 ± 0.24); with the resin's shear modulus measured in torsion, `E2` 9.01 and `G12` 4.61, all within the spread of the tests ([theory notes](theory.md) §384) |
| The pole figures of a 1008 steel sheet stretched along five paths to three strains (Creuziger et al. 2014; hdl:11115/231, CC0; `validation.steel_texture`, `examples/steel_texture.py`) | the texture by crystal plasticity in the full field, with the inputs of the authors' self-consistent model | the pattern of the change as well as VPSC or better on the 15 sheets (correlations of 0.58 to 0.96), more of it explained on 13; both predict textures too sharp ([theory notes](theory.md) §385) |
| An open-cell cast aluminium foam and two printed copies, scanned and crushed (Matheson et al. 2017; hdl:11256/949, CC0; `validation.foam_crush`, `examples/foam_crush.py`) | the scale of the surfaces, the likeness of the copies, the loads of the first collapse | the copies on the original with a correlation of 0.98; 364 N for the cast foam (335 measured) with the strength of 6061-T6; the copies' loads are those of a metal of about half that strength ([theory notes](theory.md) §386) |
| 120,000 plane periodic cells grown by reaction and diffusion (Deng et al. 2026; Zenodo 10.5281/zenodo.20658912, CC BY 4.0, 309 MB), with their parameters and their elasticity (`validation.reaction_cells`, `examples/reaction_cells.py`) | the elasticity of 60 cells by the FFT solver, extrapolated from two meshes, then with the elements of the authors; cells grown from 100 sets of parameters | the published Young's and shear moduli within 10⁻⁶ with the authors' elements and definitions, once the two scales mixed in the record are told apart; extrapolated, the Young's moduli 0.9 % lower at the median and the shear moduli 2.4 %, mostly the error of the published mesh; the published Poisson's ratios not found; the densities within 0.003 and the wavelengths within 0.3 % at the median ([theory notes](theory.md) §407) |
| The permeability of the Fontainebleau sandstone above, and that of a Castlegate sandstone measured on the plug that was scanned (Esteves Ferreira et al. 2023; Figshare+ 21375565, CDLA-Sharing 1.0, 291 MB) (`validation.digital_rocks`, `examples/rock_permeability.py`) | the permeability by the lattice Boltzmann solver, its faces joined, mirrored or open to layers of fluid, its voxels divided | Fontainebleau: 1742 mD, between the two codes of the paper (1503 and 1914), whose conditions at the ends do not explain the lower; its voxels account for about a quarter, which leaves 1300 to 1400 mD where 1317 were measured. Castlegate: 1195 mD, about 900 without the error of the voxels, for 639 measured; its image lacks a third of its pores ([theory notes](theory.md) §408) |
| A polyurethane foam scanned at six compressions, with its load (Ruf & Steeb 2023; DaRUS 10.18419/darus-3010, CC BY 4.0) (`validation.foam_scans`, `analysis.strut_network`, `examples/foam_scans.py`) | the struts from the gray levels of the scan at rest, compressed as a frame in large rotations; its modulus against the foams and the ligaments of Gong et al. (2005) | 2.07 % of solid (2.1 % by the data sheet, 4.7 % in the segmented image); the shape of the load curve not found: an elastic polymer would need a modulus four times lower at 10 % of strain than at 0.2 %, and the frame shortens evenly where the foam is crushed at one end. With the three-pointed, flared sections that Gong et al. measured, the frame would be 3.4 times stiffer at small strains: 0.12 % of the modulus of the polymer, for 0.116 % by their model ([theory notes](theory.md) §409) |
| A porous polycrystal of ice in creep (Védrine et al. 2025; Zenodo 10.5281/zenodo.15131640, CC BY 4.0, 28 MB): the image of its 1686 crystals and the results of 64 cells (`validation.porous_ice`, `examples/porous_ice.py`) | one crystal against the exact sum of its slips; the cell on grids of 30 to 100 voxels a side; a bound on the stress of the dense polycrystal | one crystal within 0.05 %; the published dense polycrystal bears 5.21 MPa where the law printed in the paper and the record allows 4.93 at most, and gives 3.02 here; two other laws of the paper give 5.74 and 4.79 here for the same 5.21; the rate exponent of the porous cell is 2.40 for 3.14 here, but it depends on the integration of the voxels: on a small cell of 10 voxels a crystal, as in the paper, 2.42 with one point a voxel, as in the paper, and 2.87 with eight, as here ([theory notes](theory.md) §410) |

Three records of the same group check the law of thermoplastic polymers ([theory
notes](theory.md) §376 to §378) in the tests, which hold the few numbers they need: the
identification of sintered polyamide 12 (Zenodo 10.5281/zenodo.6903647), its Bayesian inference
(10.5281/zenodo.7792804) and the runs and tests of polypropylene and polyurethane
(10.5281/zenodo.15370425), all CC BY 4.0. The seven runs of the first are found again within
$5\cdot10^{-6}$, the likelihoods of the second within $5\cdot10^{-5}$ of their logarithm, the runs
of the third within 0.5 % once their relaxation times are multiplied by 4/3 (§377).

Datasets surveyed for later. The agreements in the last column are estimates from the
definitions of the problems, not results:

| Dataset | Licence | What it would check | Comparison |
|---|---|---|---|
| Strut lattices of Grega et al. (Cambridge, doi:10.17863/CAM.106854): some 9000 nets of the RCSR and EPINET, their compliances at relative densities 0.001, 0.003 and 0.01 from Timoshenko beams | CC BY 4.0 | `lattices` (frames of beams) | the 21 compliances per density, below 0.5 % for cells dominated by stretching |
| Porous media of Prifling et al. (2021, Zenodo 4047774): 90 000 periodic 192³ structures of nine stochastic models, their M-factors (finite volumes), permeabilities (lattice Boltzmann) and 236 descriptors | CC BY 4.0 | the measures (porosity, specific surface, chords, two-point functions), conductivity, flow, guaranteed bounds | the descriptors exactly up to conventions; M within the guaranteed bounds |
| Mechanical MNIST, crack paths (OpenBU 2144/42757) | CC BY-SA 4.0 | the sections of pixels broken by the phase-field cohesive zone model | peak forces, the paths of the cracks |
| PFM-Fracture (Harvard Dataverse; Comput. Methods Appl. Mech. Eng. 2025) | CC0 | the phase field of brittle fracture | force–displacement curves, damage maps |
| Truss stiffness of Bastek et al. (2022, ETH Zürich) | MIT | `lattices` | the stiffness of three million trusses, their geometry rebuilt by the authors' code |
| The other loadings of Mechanical MNIST (equibiaxial, shear, confined compression) at finite strains | CC BY-SA 4.0 | a heterogeneous solver of finite strains of the plane | reaction forces and energies |

Datasets left aside:
- EUCLID's hyperelastic and plastic data (CC BY-NC-ND 4.0) allow no derivative.
- Combinatorial metamaterials and the measured tissues and specimens lie outside the physics
  of morphoGen, or check no code.

## Checks against the literature

The papers and books below were read to check morphoGen's models and methods against the
literature (December 2026 and January 2027). What each checks, and what came of it:

| Reference | What it checks | Result |
|---|---|---|
| Avanzini & Mizzi (2026) and its Supporting Information | the kirigami of the Archimedean tilings: the cuts (Eqs. S1–S27), the Poisson's ratios simulated for eleven prototypes (Fig. 4) and for six more designs (Fig. S10) | the construction of the paper adopted for the neck (`neck_rule`); the eleven within 0.013, the six within 0.02 ([theory notes](theory.md) §228) |
| Andrä et al. (2013), parts I and II | the digital rock benchmark: Table 2, the laboratory values, the sphere pack | the values of `validation.digital_rocks` as in Table 2 (the label of the propagation of pulses corrected, `FDM-dyn`); the laboratory values added (`LABORATORY`) |
| Arns et al. (2001), Euler–Poincaré characteristics | the Euler characteristic as a measure of connectivity, which the two-point functions leave free; Gaussian excursions on voxels | the Euler characteristic joins the envelope test (combined in two steps), for the phase eroded and dilated: the models of the sphere pack, whose covariances pass, are rejected; the Gaussian kinematic formulae of morphoGen match the paper's lattice measures within 1 to 4 % |
| Schneider (2020); Ernesti & Schneider (2021, 2022) | the least energy of a crack through a microstructure by maximum flow: the discretization on the faces, the iterations, the energies of balls, fibres, pores and polycrystals with a weak plane | `fracture.crack_energy` (theory notes §397), with another choice of the penalty and a certified lower bound. The ball to 0.0003 on 32³ voxels, the fibres, the polycrystals and the pores from 5 to 50 % within the scatter of the draws, once the pores are packed as in the paper, by mechanical contraction with the gap measured on its Fig. 11 |
| Bonamy (2017); Barés, Barbier & Bonamy (2013) | the front of a crack in a plane of uneven toughness, its depinning, its growth by jumps in time (eqs. 15 and 16) | `fracture.front` (theory notes §436), the toughness by the path of the least need instead of the integration in time. The text of the review (p. 307) says that a smaller fall `G'` of the energy release rate makes the growth jerky; its equations give a larger one, and a mean speed `Ġ/G'` |
| Legrand et al. (2011) | the front of a crack at mid-thickness of a plate, by finite elements (fig. 9), from thin plates to thick bodies | `plate_kernel` of `fracture.front` (§436), exact to the first order: within 1 % of the finite elements, 2 % for the shortest wave; the formula fitted to them (eq. 54) within 4 % |
| Patinet et al. (2013), *J. Mech. Phys. Solids* 61, 311–324 | fronts pinned by a strip where glass plates adhere less or more; the energy of the strips by finite elements, by the thick body and by the thin plate | the front between arms of any height (`plate_kernel`): 8 % from the finite elements on average, for 37 % by the thick body (§436) |
| Rice (1985); Gao & Rice (1989) | the energy release rate along a curved front to the first order; rows of obstacles in closed form (eqs. 6 to 9 and 15) and arrays of round ones, computed | the equations of `fracture.front`, written for K instead of G: the rectangles within 0.05 % (deep) and 1 % (shallow), one row of discs within 0.1 %, their four arrays of discs at −6, +3, +1 and −0.5 %; the form in G is the exact one where the front breaks a whole row at once (§436). P. 831 prints "regular if d < d^L" where their definition is d > d^L; eq. 16 prints a growth where K is below K_c |
| Bower & Ortiz (1991); Fares (1989), as quoted by Gao & Rice | fronts of any shape: discs that the front breaks, goes round, or leaves behind as bridges | the range of `fracture.front` (§436): a reference written for the tests by finite perturbations, within 1 % of the K of the paper where the front breaks the discs, 2 to 4 % above it (4 to 8 % in energy) where it goes round them; a warning from eight times the toughness of the rest on. The bridges are followed by `fracture.front_bridges` (§444): the loads of seven rows of them 2 to 3 % above the paper, and those of rows that break within 2.5 % of its figure 10 with its rule, the mean `K` along the edge of a bridge; up to 12 % below, in K, where the front recedes into the bridge from the point that receives the most. The text prints 2.84 for 2.79 (p. 844) |
| Mower & Argon (1995); Mower (1993) | beams of an epoxy split across a row of rods or spheres of nylon or polycarbonate: the largest load (fig. 5.19 of the thesis), the load by the advance of the front (figs. 5.14 to 5.17) | `fracture.front_bridges` (§444): the obstacles left whole, as measured; the largest `K` at +4, −2, −7, −14 and −8 %. The excess of the polycarbonate, for which the authors suspect the size of the specimens, comes from the height of their arms: finite elements of the beam give the loads measured within 6 % until the front has advanced by a diameter. The mean advances of the fig. 5.17 of the thesis do not agree with its pixel counts (fig. 4.27), and were left aside |
| Démery, Lecomte & Rosso (2014); Rosso & Krauth (2002); Patinet, Vandembroucq & Roux (2013) | the toughness of a wide front in a random plane, the roughness of the front, the size effect | the closed form confirmed for weak contrasts, up to a third too high for discs three times as tough; one law `W^−0.61` for specimens of every stiffness (§437) |
| Leguillon (2002) | the coupled criterion at V-notches: the critical intensities of PMMA (Table 1), the factors of the energy and the lengths (Table 2) | the factors in closed form, some 4 % below the finite elements of the paper; the intensities within 2 %, the lengths within 6 %; the strength of the PMMA is 124 MPa (§439), where the text prints 12 |
| Dunn, Suwito & Cunningham (1997) | 44 notched beams of PMMA in bending: four depths, three openings, the critical intensities at the notch | the intensities by the finite elements of `body_path` within 0.7 % (the polynomials printed for them are 2 % below to 5 % above the tables of the paper); the loads 14 % too low on average with a sharp root, 4 % with a root of 25 µm (§439) |
| Li & Zhang (2006) | plates of PMMA with a hole of 0.6 to 3 mm, against criteria of one, two and three parameters (Table 1) | the loads by the stress and by K of `hole_path` within 0.015 of the strength; the coupled criterion 21 to 37 % too low with the toughness that they measure on a crack in growth, 1 to 12 % with that of the PMMA of Sapora et al. (§439). Eq. 35 prints (σ_rr + σ_θθ)/2 for (σ_rr − σ_θθ)/2 |
| Tanné et al. (2018) | the strengths of V-notched specimens of seven materials, gathered from the literature | `notch_onset` at −2 % on average, 7 % in absolute value (§439) |
| Sapora et al. (2018) | plates of PMMA and polystyrene broken with a central hole of 0.5 to 4 mm | the coupled criterion on the finite elements of the plate: PMMA 6 to 11 % too low, polystyrene within 6 %; the mean of the stress is the closer to these tests (§439) |
| Guerra et al. (2012) | the marks of the microcracks ahead of fast cracks in PMMA, and what they tell of the speed of the crack | `trigger` in `geodesic_voronoi` (§438): the speed ratios within 5 % for one distance at each density |
| Mrkvička, Myllymäki & Hahn (2017); Myllymäki & Mrkvička (2024) | the combination of several test functions; the GET package of global envelopes in R | the two-step combination of the envelope test, that of the second paper and the default of the package; equal values share their mean rank, as in the package |
| Diggle (1981) | a Boolean model of discs fitted to the mosaic of the heather | `validation.heather` (the data of spatstat.data, read without R) and `examples/heather.py`: the Boolean discs of the identification, 2.07 per m² of mean radius 31.5 cm on Diggle's digitization, 2.17 per m² of 29.7 cm with a law of radii, against his 2.1 to 2.2 per m² and 31 cm; not rejected there with 39 realizations, rejected with 499 and on a finer digitization (Ripley 1988 argued against them too) |
| Yeong & Torquato (1998), parts I and II | stochastic reconstruction, a volume from a section | the reconstruction from a section corrected: its third axis took the targets of an uncorrelated medium |
| Chiu et al. (2013) | the closed forms of Poisson hyperplanes and mosaics, Boolean models, Voronoi tessellations, fibres, stereology | all agree; the book's mean length of the typical Poisson–Delaunay edge in space is that of the edges of the typical tetrahedron |
| Jeulin (2021) | the mosaic model and the Poisson mosaic, Boolean models, their tests and their identification, Poisson fibres, Gaussian excursions, dead leaves | the closed forms agree once the conventions are mapped; the lognormal law of radii fitted to a section corrected (its variance came out zero: one radius was assumed), and since then fitted to the covariance ([theory notes](theory.md) §106); the transparent dead leaves credited to Galerne & Gousseau (2012), as the book does. The book's tests of a Boolean model (§6.8: Steiner polynomials, infinite divisibility, no negative correlation, Miles' formulas) are implemented without p-values (`morphology.boolean_checks`, [theory notes](theory.md) §238): 40 Boolean realizations pass; hard spheres, the sphere pack and the pores of the Fontainebleau sandstone fail |
| Jeulin (2021), *Morphological Models of Random Structures*, ch. 7 and 8 | STIT and Cauwe tessellations, zones of influence of L^p and geodesic distances, Johnson–Mehl germs, superpositions of tessellations, their mosaics | `stit_tessellation`, `cauwe_tessellation`, `geodesic_voronoi`, `superposed_tessellation` (`examples/random_tessellations.py`): Theorem 7.5 of Cauwe within 0.01 over 80 realizations (0.557 against 0.552, where Poisson planes give 0.472), its chord law within 0.02; Theorem 7.1 within 0.002 for Poisson–Voronoi cells and 0.006 for the maximum norm; Theorem 7.2 on the lattice within its standard error; STITs superposed as Poisson planes of the summed densities within 0.01. (7.40) names its result T(K) where it is Q(K), the opening law of Cauwe on p. 252 is 1 − G(r), "Eq. (11.2)" stands for (7.5) (§257, §258) |
| Nagel & Weiss (2008), *Image Anal. Stereol.* 27, 29–37, and its corrigendum (2015) | the mean values of spatial STIT tessellations: nodes, edges, faces and cells per unit volume, the arrangement on the boundary of the typical cell | the cells of `stit_tessellation` measured on the exact polyhedra (555 cells): 5.88 nodes (6), 13.80 neighbours (14) and 23.53 nodes on the boundary (24) per cell, 4.000 cells per node (4), the mean face area within 5 %; the nodes counted include the crossings of the traces of the two sides of a face, which the paper's definition (vertices of the polytopes) leaves out; the planar typical edge as the corrigendum has it |
| Jeulin (2021), *Morphological Models of Random Structures*, ch. 9, 10, 11 (§11.5), 13 and 15 | the Boolean, dead leaves, sequential alternate and dilution random functions, and the random tessellations of random functions | their laws, bivariate laws, laws over balls, summits, moments and the levels of the number of grains, against realizations within 0.006 to 0.01; the probability of two points in one cell against a direct quadrature (2e-3) and simulations, the unreached fraction within 0.005 on 32 realizations; exercises 9.15.1 and §13.8 corrected, Theorem 15.4 a lower bound only (0.114 simulated, 0.081 printed), the specific surface of §15.9.5 half the printed value, Theorem 15.5 missing its exponential (`examples/random_functions.py`) |
| Jeulin (2021), *Morphological Models of Random Structures*, ch. 9, 10, 13 and 15 (applications) | P(K) of the tessellations of random functions by the flower of any set, their eroded classes and two scales, the three-phase media of current collectors, the images of thick slices, shot peening and electro-discharge textures | a single point in one class 1.000 for every growth, two points within 0.004 to 0.007 of the lens formula, rough boundaries within 0.002 of realizations; the eroded Poisson-Voronoi cells in closed form against a Monte Carlo (0.3841 against 0.3831 ± 0.0024); the three phases' bivariate law within 0.003 of realizations, the book's C23 missing 4π/3; the thick slices' mean and covariance within a few per cent; the shot peening pressures on their law (9.6); the electro-discharge variogram over its sill on Poisson points too (`tests/test_function_tessellation_compact.py`, `tests/test_jeulin_applications.py`, `examples/rough_surfaces.py`) |
| Jeulin (2021), §9.14, §11.6, §15.2–15.5, exercise 15.12.3 | the multivariate Boolean, dead leaves and dilution random functions, and the hybrid tokens of spheres and cylinders | the fractions of the phases of two components within 0.006 of 12 realizations, their bivariate laws within 0.005 and their cross covariance within 0.002 (`tests/test_multivariate_functions.py`); the covariance of the spheres of the hybrid tokens corrected (0.0577 simulated, 0.0549 corrected, 0.0109 in the book) |
| Jeulin (2021), §9.12, §11.5.6, §11.10, §14.2.7, §15.9.3, §15.10, exercises 9.15.2 and 15.12.2 | Cox, hierarchical, Markov jump and restricted random functions; the intact functions of the dead leaves function, the cumulants and the trivariate law of the dilution function | the intact functions per unit volume within 1 % (0.0307 ± 0.0006 against 0.0310); the variance of a Cox dilution function to 4 digits; the bivariate law of the Markov jump function within 0.0015 at three distances; the trivariate law within 0.0025; the bivariate law of the restricted dead leaves within 0.002 (`tests/test_random_function_extensions.py`) |
| Jeulin (2021), *Morphological Models of Random Structures*, §5.7–5.9 and §16.4–16.5 | Gibbs, determinantal, varying and Cox germs, lattice gases, Walgraef's model, flooding trees | the Strauss process against the Poisson–saddlepoint approximation (3 % at γ = 0.5, 10 % at the hard core), the Gaussian determinantal process against its pair correlation (shell averages within 0.03 over 200 boxes), the aggregates of a lattice gas of mass `∝ r^1.74` (the book: 1.736), the maxima of a Boolean random function at `θ E[F(H)]` (0.195 ± 0.007 against 0.201); the Schlögl gas's 0.2 particle "per node" read per velocity, Walgraef's coefficients chosen (`tests/test_point_processes.py`, `tests/test_lattice_gas.py`) |
| Jeulin (2021), ch. 7–8, and León et al. (2020) | STITs started from a tessellation, modified STITs, the trees of the divisions, hierarchical mosaics, concrete of Poisson polyhedra, Laguerre cells of the L^p metrics, the opening size distributions | the one-cell probabilities of the started STITs within 0.02 of `exp(−(γ_0 + γ)h/2)`; the lives by volume give `E N_0 + N_V V` cells exactly; the openings of exact typical Poisson polyhedra follow Eq. 7.35 with `π⁴/2` (0.71–0.73 at `λr = 0.4` against 0.713), not the book's `π⁴/6` (0.606); Matheron's opening of Cauwe sections lies 0.03–0.06 above the measured openings (`tests/test_tessellation_variants.py`) |
| Jeulin (2021), §6.14.5, exercise 6.15.2, §14.2.5, (14.25) | Boolean models in the cells of a tessellation, of aggregates, of randomized Poisson polyhedra, of several components on varieties | their fractions and covariances against realizations within their standard errors (`tests/test_random_sets_extra.py`) |
| Jeulin (2021), §11.2.10, §11.7, §12.2.6 | the dead leaves of rank m in a finite fall, the Cox dead leaves, the components of the multi-component sequential Cox model | the background of rank m within the standard error of `Σ_{k<m} e^{-c} c^k/k!`; the marks' fractions of the Cox dead leaves kept; the components exact without conditions and the book's first order 0.01–0.06 off with them |
| Jeulin (2021), §4.4 and §9.11.3 | three phases of truncated Gaussian fields | the fractions and covariances of realizations within 0.003 of the boxes of the bivariate normal law (one field) and of the products (4.29)–(4.34) (two fields) |
| Lavancier, Møller & Rubak (2015), *J. R. Stat. Soc. B* 77, Table 1 | the Whittle–Matérn and Cauchy determinantal germs | the spectral densities integrate to ρ and transform back to the covariances (to 1e-6 and 1e-5), the largest ranges exact; the simulated intensities within 4 %, the pairs within 2α and 3α within 10 and 6 % of `∫ g` (`tests/test_point_processes.py`) |
| Geyer (1999); Ogata & Tanemura (1984); Baddeley & Nair (2012) | the saturation, soft-core and multiscale Strauss germs | Poisson for γ = 1, Strauss of γ² for a large saturation and saturated Poisson `βγ^s` at a high activity; the saddlepoint intensity within 3.5 % (soft core) and 6 % (hard core and a step) of the chains |
| Jeulin (2021), §16.5.5–16.5.6 | the variants of the aggregation lattice gas and the coating | the disintegration makes the aggregate more compact (mass exponent 2.12 against 1.72); the germination at its expected rate; deposition on a cold plate twice as large under a vertical force; exclusive colours grow on their own; the immiscible collisions keep a dense droplet together (0.94 against 0.35) |
| Jeulin (2021), §8.2–8.5, §11.6, §12.3, §13.2.2, §13.5 | mosaic random functions and sums of Poisson mosaics, multivariate functions of own supports and alternate, sequential Cox random functions, coupled alternate functions | `mosaic_function`, `multivariate_function` (`supports: own`, `combination: alternate`), `sequential_cox_function`, `cox_mosaic_function`, `coupled_alternate`: their bivariate, cross and third-order laws against simulations; (8.29) has the left side of the complementary event; Proposition 13.2 is false (a counterexample of three germs, 0.39 simulated where it claims 0.22); the first order of §12.3 is off for strong aggregation, the closure on pairs within 0.012 for moderate aggregation (§281 to §284) |
| Jeulin (2021), *Morphological Models of Random Structures*, exercises 15.12.1 and 15.12.4, §9.10.2, §10.4.2, §15.6.3 | The covariances of the indentation model, the roughness transfer of rolling, mixtures in thick slices, the probability of two points in one class of a two-scale tessellation, the covariance of the Poisson cluster random set | the indentation covariograms equal to the integral over the plane to 1e-6, their integral zero; the rolled sheet's volume kept to 1e-18; the mixture's mean and covariance within 1 % and 3 % of realizations; the two-scale probability within 0.008 of realizations; the cluster set's covariance within 0.0004 of realizations at four lags (`tests/test_jeulin_residuals.py`) |
| Jeulin (2021), Remark 7.2, §7.4, §7.7; León et al. (2020) | STITs started from Voronoi cells or dead leaves, León's boundary rule and edge correction, geodesic Laguerre cells, concrete by sequential absorption | the one-cell probabilities of the started STITs against simulations within 0.03; the faces and vertices of the STIT cell, 6 and 8, within 0.2 % and 0.3 % with the Miles–Lantuéjoul weights (plain means 4.6 % and 6.9 % low); geodesic Laguerre cells exact on the lattice; concrete at 45 % of aggregates by sequential absorption, against the book's 64.3 % (not reached) (§289 to §291) |
| Jeulin (2021), §11.2.8–11.2.9, §14.2.4 | the iterated dead leaves tessellations and their grains, leaves of cubes | `iterated_dead_leaves`: the probability of one class of generations 1 to 3 against (11.22) within 0.003 on the lattice's own covariogram (0.013 against the continuous one), the Boolean model of the grains of generation 1 against q^(2 − r_1), cubes turned about z along x and z |
| Jeulin (2021), exercises 11.13.4–11.13.5 | the boundaries of a dead leaves tessellation dilated by a ball | `composite_dead_leaves`: covariances of the cells, the boundaries and the cross-covariance against (11.175) within 0.004, the lineal path within 0.002, the fraction of the cells 0.298 against 0.296 |
| Jeulin (2021), §11.4.1–11.4.3 | colour dead leaves with intensities varying in time | `colour_dead_leaves`: the fractions of the germination and the coverage within their standard errors of (11.36)–(11.37), the covariances within 0.004, (11.42) to 2e-6 at constant rates |
| Jeulin (2021), exercise 14.3.1 | Boolean aggregates of rectangles and of boxes | `box_aggregates`: the closed form against the quadrature of (14.33) to 2e-4 and (14.74) to 1e-9, the capacities of segments and rectangles on realizations within 0.0035, the covariances within 0.003 |
| Jeulin (2021), exercise 6.15.2, iv–v | the trivariate law and W3 of the hierarchical Boolean model | `hierarchical_boolean`: the union of three spheres against Monte Carlo within 0.002, Q(h1, h2) on realizations within 0.008 and W3 within 0.001 |
| Jeulin (2021), *Morphological Models of Random Structures*, ch. 11 and 12 | the dead leaves of rank m, the intact grains of the dead leaves, the sequential Cox Boolean models and the conditional dead leaves | the packings of intact grains against their exact theory (volume fraction, numbers, sizes within a few per cent); their pair correlation is Matérn's, not the book's Corollary 11.1 (1.155 ± 0.017 near contact, 1.166 here, 1.359 there); the probability of one leaf of rank m is the book's for m = 2 to 6, its covariances of rank m are not; the first-order theory of ch. 12 is 10 to 70 % off the simulations as soon as the intensities depend on the state, a closure on pairs within a few per cent (`examples/dead_leaves_sequences.py`) |
| Jeulin (2021), §5.4–5.9, §6.13–6.14, §14.2.2–14.2.3, §16.4 | Boolean models on Poisson varieties and their generating functions (5.40–5.47, 6.48–6.54), the multi-component Boolean model (6.59–6.62), random trees (5.49–5.55, ex. 5.10.2), Poisson polyhedra and parallelepipeds as grains (7.29–7.31, 14.20–14.24), the reaction–diffusion systems (16.20–16.26), Matérn's processes | `boolean_varieties`, `multi_boolean`, `random_tree`, `boolean_polyhedra`, `kinetics` of `reaction_diffusion`, `matern_i/ii` of `hardcore_spheres`; their closed forms checked against realizations ([theory notes](theory.md) §250–§255). The book's constants for the lines of space disagree among themselves (π/4 or π/2), its membrane model (16.26) blows up as printed (signs corrected), and its Brusselator threshold 3.7 is not reached in 2D (3.0 used) |
| Stoyan & Stoyan (1985) | the pair correlation function of Matérn's second hard-core process | `HardcoreSpheres.pair_correlation`; realizations within 0.02 of it (II; 0.035 for Matérn I) in shells beyond the hard core |
| Miles (1972); Schneider & Weil (2008) | the moments of the typical Poisson polyhedron (volume, surface, mean breadth, faces, vertices) | the exact sampling of the typical cell above its lowest vertex reproduces them within their standard errors |
| Arns et al. (2001, 2002, 2004, 2005), Adler et al. (1990), Thovert et al. (2001) | the formation factor, permeability and moduli of Fontainebleau sandstones against their porosity; Gaussian and grain models of them | their values extrapolated to the continuum in `validation.digital_rocks.arns` (33.9, 23.9 and 25.8 GPa at a porosity of 0.147), against 29.4 to 32.5, 24.15 and 26.41 GPa for the benchmark's image on voxels of 7.5 µm ([theory notes](theory.md) §232) |
| Arns, Knackstedt & Mecke (2004) | a model matched to an image by the Minkowski functionals of the phase eroded and dilated | the same curves in `parallel_sets`, in one pass, and that of the Euler characteristic in the identification of models; as in the paper, those of the surface and of the curvature tell the structures of the [benchmark of descriptors](#descriptors-of-random-structures) apart as well as it does ([theory notes](theory.md) §441, §443) |
| Vogel, Weller & Schlüter (2010) | the Minkowski functionals of the pores of soils opened by balls of growing diameter | the same functions from `minkowski_curves` of the local thickness ([measures](measures.md#the-curves-of-a-phase-eroded-and-dilated)); their warning on objects smaller than 5 voxels quoted ([theory notes](theory.md) §441) |
| Smith & Zavala (2021) | the Euler characteristic of an image or a field over its levels as a descriptor: which of two gases a liquid crystal met, found for 95 ± 6 % of simulated micrographs, against 68 ± 7 % from their Fourier spectra | the same order in the [benchmark of descriptors](#descriptors-of-random-structures): the Euler curve recognizes 95.2 % of the volumes, the covariance 61.5 % ([theory notes](theory.md) §443) |
| Heiss & Wagner (2017), Laky & Zavala (2024) | the Euler characteristic of an image at all its levels in one pass; the second with the perimeter, the area and the volume, from the 22 arrangements of the voxels around a corner of the grid | one pass in `parallel_sets` and `minkowski_curves` too, over the cells of the sets; the contributions in the table of the 22 arrangements add up to the Euler characteristics and the volumes that morphoGen counts, on 264 sets cut from periodic volumes ([theory notes](theory.md) §441) |
| Coker, Torquato & Dunsmuir (1996) | the Exxon tomogram of a Fontainebleau sandstone (7.5 µm) and the measurements of its specimen | `validation.digital_rocks.SPECIMEN`: a porosity of 0.1484, a formation factor of 37.7 and a permeability of 1.3 µm² (Schwartz et al. 1994); the image of the benchmark is probably a square cut from that tomogram |
| Lindquist, Venkatarangan, Dunsmuir & Wong (2000) | the pore and throat sizes of Fontainebleau sandstones along the medial axis of their pores (images of 5.7 µm of four blocks, those of Arns et al.) | reference values in `validation.digital_rocks.LINDQUIST`, not compared: morphoGen extracts no pore network, and the images are not the benchmark's tomogram (near a porosity of 0.147: a coordination number of about 3.55, channels of 157 µm, throats of 22 µm); its Table 7, labelled ln, holds the log10 of volumes in mm³ |
| Soden, Hinton & Kaddour (1998), *Compos. Sci. Technol.* 58, 1011–1022 and 1225–1254 | the laminae, lay-ups and loads of the World-Wide Failure Exercise | its four laminae in the catalog of plies (Table 1), its six laminates and fourteen cases in `laminates.wwfe`; cases 7 and 10 loaded at σy : σx = 1 : 0, as the text and the later paper have them, where Table 11 prints 0/1 |
| Hinton, Kaddour & Soden (2002), *Compos. Sci. Technol.* 62, 1725–1797 | the predictions of the exercise against the tests of tubes | the strengths of its ranking cases scored as the exercise scored its theories (`laminates.wwfe.scores`, `examples/wwfe.py`): Tsai-Wu predicts 21 of the 46 final failures within 10 % and 38 within 50 % (the theories of the exercise: 14 to 24 and 29 to 42), the laminae best, the ±55° tubes worst (a linear theory without their softening matrix); initial failures at half the measured stresses ([§6 of the page on laminates](laminates.md#6-the-world-wide-failure-exercise)) |
| Soden, Hinton & Kaddour (2002), *Compos. Sci. Technol.* 62, 1489–1514 | the tests of the exercise, every failure of its envelopes tabulated | the 294 tests of cases 1 to 6 and 9 (`laminates.wwfe.EXPERIMENTS`) scored like the ranking cases: Tsai-Wu places 28 % of the 265 final failures within 10 % and 85 % within 50 %, and 78 % of the tests repeated at the same ratio lie within 10 % of the mean of their repeats; nine of the 46 final ranking cases are the strengths given for the laminae, the hoop compression of case 6 the mean of its axial compressions, the final failure of case 8 the last reading of its gauges ([§6 of the page on laminates](laminates.md#6-the-world-wide-failure-exercise)) |
| Bezrukov, Bargieł & Stoyan (2002) | the force-biased algorithm of Mościński and Bargieł: its equations, the densities of its packings against the contraction (Fig. 3), their contacts | implemented (`method: force_biased`, `force_biased_packing`); from a nominal fraction of 1, the four curves of Fig. 3 within 0.006 for geometric standard deviations of the diameters up to 1.4, denser beyond (+0.007 at 1.6, +0.015 at 1.8, +0.03 at 2.0); 0.707 for their lognormal case of porosity 0.30; 6.6 contacts at 0.649 (their 6.70 at 0.651) ([theory notes](theory.md) §239) |
| Redenbach (2009) | the Laguerre tessellations of force-biased packings of spheres of lognormal or gamma volumes as models of foams: the statistics of their cells (Tables 1, 2, 6, 7), the fits of two open foams | reproduced (`laguerre` with `packing_method: force_biased`, `Tessellation.cell_statistics`, `validation.redenbach`, `examples/laguerre_foams.py`): 10 000 cells at 60 % within 0.1 face of Table 1 and 0.015 edge per face of Table 2, the surface and mean width within 1 % of the polynomials, the coefficient of variation of the volumes within 6 %; at 30 % and a coefficient of 0.2, 0.18 to 0.20 face more than his; the eight fits of the foams reproduced from the polynomials (§240) |
| Lin et al. (2026), *npj Comput. Mater.*, doi:10.1038/s41524-026-02424-z, with its record and code | the descriptors BO, VC and RDF of superlattices, the neural adjoint over binary and continuous designs, the coarse-grained model of patchy tiles, Burnside's count of their designs | the 1043 designs are 1044 less the bare tile; the gyrated hexagonal target is the snub hexagonal tiling 3⁴.6, and the paper's file of it has no VC; the targets were finite patches in a box that does not fit them, now exact; the processed VC is not the published one (63 runs of 10,430 agree), while the targets' is; the snapshots were written 1.4 x 10⁶ steps before the end of the stated schedule; on one retrained surrogate, the paper's selection of candidates holds the record's best run for 4 of 14 targets (square lattice 224th and kagome 118th, which the paper's own networks found), keeping the best discrete design of each start for 10 |
| Gaiselmann, Thiedmann, Manke, Lehnert & Schmidt (2012) | the layered model of a non-woven gas-diffusion layer: its fitted autoregressive courses, its intensity and fibre fraction (eqs. 9–12), the kinds and curvature of its parts (figs. 13–15), the spherical contact distribution of its pores (fig. 19) and its geometric tortuosity (table 1) | `layered_fibers` and `examples/gas_diffusion_layer.py`: the stationary means of the paper given back by its printed intercepts; its intensity 8.067e-7 per µm² is a fibre fraction of 0.25 by the paper's approximation, 0.257 averaged across the layers, not the 0.235 stated; the curvature of the parts and of tracks of 0.5 mm as in figs. 13–14; the kinds of the parts 0.21/0.60/0.19 by the printed parameters against 0.29/0.44/0.27 in fig. 15; H(t) of the pores within 0.017 of the paper's model (fig. 19); the geometric tortuosity along the skeleton 1.76 ± 0.11 against 1.52 ± 0.08 for the paper's model and 1.60 ± 0.08 for its data (table 1; the thinning differs, see the next row) ([theory notes](theory.md) §241) |
| Thiedmann, Hartnig, Manke, Schmidt & Lehnert (2009) | the geometric tortuosity as a law, along the skeleton of the pores, on their multilayer model of Poisson lines with four models of binder (table II) | `skeleton_tortuosity` and `examples/gas_diffusion_layer.py`: the binder filling whole cells the most tortuous in every realization, as in the paper; the partial fillings, 0.02 apart in the paper, not told apart; every mean 22 to 32 % above the paper's (one realization: 2.11, 2.06, 2.06 and 2.08 against 1.73, 1.66, 1.64 and 1.62): the skeleton of the thinning used (Lee et al. 1994) is not that of the paper (Fouard et al. 2006) |
| Tong et al. (2026), DVC Challenge 2.0, and its Supplementary Material | the synthetic volumes for digital volume correlation: the beads and their deformations (Section 3.2.1, Eqs. 12–13), the noise of Eq. 3, the autocorrelation and its lengths (S1, Table 1), the representative volume of the texture (S2), the noise floor (Eqs. 1–2, S10), the fit of the subsets (Fig. 24a) | `morphogen.imaging` and `examples/dvc_synthetic.py`: beads one per hundred voxels imaged through a Gaussian of 1.6 voxels have lengths of 2.43 and 3.83 voxels against the paper's 2.4 and 3.9 (Table 9), a texture settled at 12 voxels (Table S1: 12 to 18), a noise floor of 0.0025 voxel at k = 5 % and subsets of 31 (0.0024 in closed form; the paper 0.002, its density and brightness not given); the shells of the radial autocorrelation are labelled by their lower edge, about half a voxel short of their mean radius; a hard-sphere model of the syntactic foam of the DVC Challenge 1.0 has shorter lengths than its scans (1.7–1.9 and 2.7–2.8 voxels against 2.2 and 4.2): no glass walls, clustering or artefacts ([theory notes](theory.md) §244). On the paper's own volumes, fetched from the NIST repository (`validation.dvc_challenge`, `examples/dvc_challenge.py`): the lengths of its wood and beads within 0.8 voxel at 1/e and 2.3 at 0.10; its noise floors 1 to 2.4 times those measured again and in closed form (the noise clipped at 0 and 255) for its birches, spruce and beads, its balsa 3 to 6 times (unexplained), its fibre network 0.4 times (its conversion to 8 bits not recorded); its x and y are morphoGen's y and x; `wood_cells` from the cells and the lumen fraction alone within 8 % of the lengths of its spruce and birch; the field of its beads measured, no ground truth in the bundle (§246) |
| Ueda et al. (2021), *Compos. Part C* 6, 100180 | the strengths of T700S/epoxy by the kinking of its fibres from three shear laws (Table 1) | found again within 0.7 % by `laminates.kinking`; two slips of the paper found: the `K` of its Fig. 5 is 0.00006, not 0.0006, and its matrix row uses the two-dimensional fibre fraction 0.64, not the 0.58 of its eq. 7 ([theory notes](theory.md) §326) |
| Ueda, Suzuki & Pinho (2023), *Compos. Part A* 175, 107821 | the curves of groups of fibres of a normal law of misalignment summed at equal strain, read at the failure strain | its five strengths within 0.2 % with its tangent shear modulus (`modulus="tangent"`); the secant one, morphoGen's default after Ichihara et al., gives up to 30 % less (§326) |
| Ichihara et al. (2026), *Compos. Part A* 210, 110136 | Budiansky & Fleck's strengths of CF/PEKK (Table 2), the secant modulus of the turned ply (eq. 4), the strain of a gauge (eq. 5), groups of 0.01° | 1605.4 and 1064.5 MPa to the digit; the secant modulus, the gauge's strain and the bins of 0.01° adopted (§326) |
| Budiansky & Fleck (1993); Budiansky (1983) | the closed form of the kinking stress (eqs. 46, 48), the band inclined to the fibres (eqs. 54–59) | confirmed; the inclined band added to `peak` (§326) |
| Chiachío et al. (2014), *Int. J. Fatigue* 70, 361–373 | the energy released by new cracks of a cross-ply laminate (eq. 5), its law of Paris (eq. 6), the cracks and the modulus of NASA's coupon L1S19 (Table A.1) | the energy that of `CrackedLaminate.release_rate` under `Nx`; the law integrated by quadrature; the modulus 5.3 points above that measured with the cracks alone, where the paper's models take a fitted bias of 2.9 to 4.9 points ([theory notes](theory.md) §368, §369) |
| Li, Benedictus & Zarouchas (2022), *Int. J. Fatigue* 159, 106811 | the cracks, the delaminations of the edges and the modulus of 26 cross-ply coupons in tension fatigue | `validation.ply_cracking`: the modulus of the laminates that hardly delaminate within 0.5 to 1.5 points while their cracks multiply; in the record, the sheet of the modulus of `[0/90₂]s` at 70 % (Figure 3.xlsx) repeats that at 77 % (§368, §369) |
| Keryvin et al. (2020); Murphey, Peterson & Grigoriev (2015) | the softening of carbon fibres in compression | the law `E1 e (1 − a e)` confirmed; IM7/8552's `a` = 11.5 from Murphey et al.'s `γ1C` = 23.0 (§326) |
| Advani & Tucker (1987); Krause et al. (2010); Jeppesen et al. (2021) | the invariants of a transversely isotropic tensor averaged over orientations; the structure tensor, its scales and its bias near interfaces | confirmed; a stiffness not transversely isotropic refused; what Krause et al. studied corrected in the theory notes; Jeppesen et al.'s scans measured again (above, §337) |
| Czabaj, Riccio & Whitacre (2014); Whitacre, Wood & Czabaj (2016); Creveling, Whitacre & Czabaj (2019); Sencu et al. (2016) | fibres found by templates, tracked by a Kalman filter, linked by a global assignment, the broken tracks stitched; centres from eroded sections | the assignment of least cost, solved cluster by cluster, and the stitching adopted; templates of a section (a disc, or the ellipse of an oblique fibre) against its surround added, with Creveling et al.'s likelihood score as an option, which merges touching fibres (0.74 of the marks of Emerson et al.'s test slice, §327, §337) |
| Emerson et al. (2017, 2018); Creveling et al. (2021) | the mean fibre direction of a scan, the processing of tracks, fibres measured too thin, cells cut from scans | `identify` measures about the mean direction; Emerson et al.'s processing and frame reproduced on their scan (§337); `radius=` documented for thin fibres (§327, §328) |
| Cai et al. (2022), *Mech. Syst. Signal Process.* 174, 109119 | the band gap of a beam whose resonators soften under a precompression of 8 mm: the stiffness of the curved beams, the gaps, the tests on ten cells | `validation.precompressed_beam`: 150.5 and 53.0 Hz by the elastica, 153.6 and 53.8 Hz by the Bloch waves of the loaded resonator, for 152.2 and 51.6 Hz in the article; the gaps of the article found within 0.7 Hz with its stiffnesses (plates 0.07 m wide, not the 0.7 m of its table), and the attenuation of ten loaded cells in the gap of the same mesh; the measured dips under precompression within 3 %, those at rest 17 to 28 % below every model; two defects of the Bloch solvers beside very light phases corrected ([theory notes](theory.md) §414) |
| Hu, Tang & Liu (2027), *Comput. Struct.* 335, 108598 | a plate heated all over and cooled by a part of one side, 27.5 % of a conductor: the compliance of solid material, of one uniform cell and of one or two graded families, homogenized and at full scale | the same plate, grid and filter: a certified lower bound of 276.7; walls of independent thicknesses at 327.4 (323.5 with the cells drawn) when they fill 5 % of the cell at least, at 302.1 with no least thickness, which no drawing of whole voxels reaches; one graded family at 330.8 (333.7 drawn), solid at 414.6, for 331.0 (300.1 at full scale) with the paper's two families and 438.6 (404.0) solid; its temperatures, which its compliances contradict, are not compared ([theory notes](theory.md) §416) |
| Florijn, Coulais & van Hecke (2014), *Phys. Rev. Lett.* 113, 175503; (2016), *Soft Matter* 12, 8736 | a rubber slab with 5 × 5 holes of two sizes, squeezed then pressed: the squeezes where its stress starts to fall (0.143) and to snap back (0.163), the trends with the holes, four tests in four regimes | `validation.confined_biholar`: 0.129 and 0.146 in generalized plane strain, 0.120 and 0.139 in plane stress; the trends within 0.002 to 0.014 below; the four regimes found once the squeeze is moved by the shift of the first limit. The shift is that of the plane models: the slab in three dimensions, computed with CalculiX, has the regime of the tests at 0.14, 0.155 and 0.17 ([theory notes](theory.md) §425) |
| Dal & Göktepe (2027), *Mech. Mater.* 225, 105926 | the energy of a thin sheet with holes of two sizes squeezed by rods | 0.596 mJ/mm for 0.614 in the article (§425) |

The voxels bias the Euler density of Boolean models at any resolution: the thin lenses of
spheres that barely overlap break into pieces ([theory notes](theory.md) §21). The
identification compares an image with realizations measured on the same voxels, not with
the closed form, for that reason.

## From Python

```python
from morphogen import benchmarks as bm

print(bm.protocol("flow"))  # the protocol, as `morphogen benchmark show flow`
doc = bm.document("flow", cases=["simple_cubic"], method="lbm", quick=True)  # a few seconds
print(bm.format_rows(bm.check(doc)))  # coarse voxels: some per cent from the references
bm.write_results("flow_lbm.yaml", doc)  # a results file, commented with the units
```

`bm.solve(name, case, method=..., resolution=...)` solves one case with morphoGen
(`"fe"`, `"fft"` or `"lbm"`), `bm.write_inputs` writes the inputs of other codes,
`bm.read_results`, `bm.check` and `bm.compare` read, check and compare results files
(API reference: {mod}`morphogen.benchmarks`).
