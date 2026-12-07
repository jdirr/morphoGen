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
another discretization of the flow), and against Rayleigh's formula for the
conductivity of the simple cubic array. The series, the extrapolations and these
checks are in `benchmarks/convergence.md` of the repository, written by
`benchmarks/compute_references.py` from the solutions of `benchmarks/convergence.jsonl`.

The uncertainties are at most half the tolerances of the checks, most of them less than
a tenth. The largest is that of `C12` of the octet, a third of its tolerance: the meshes
round the sharp edges where the struts meet over an element, and the stiffness converges
at the first order in the size of the elements.

**OpenFOAM.** Its flows are those of v1912 of Ubuntu 24.04, on cases written as
`--openfoam` writes them ($48^3$ and $64^3$ voxels, a cell per voxel of the pores). The build
of v2412 of conda-forge first tried gave, for the simple cubic array on $32^3$ voxels,
pressure gradients along x, y and z 19 % apart, where the cubic symmetry makes them
equal: isolated on plates, the fault lies in its flows along x between walls normal to z
(the [installation guide](installation.md); the theory, §111). The cases of `--openfoam`
flow along x: check the build of OpenFOAM that runs them on such a slit first, as
`test_with_openfoam` does. Comparing codes on shared cases is also what finds such faults.

The references are those of the version 1 of the definitions. They are provisional in
one sense: results of other codes that agree with them tighten them, and a disagreement
is examined and published here, with the references revised if they are at fault.

% references: begin
% references: end

## Results received

% results: begin
% results: end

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
