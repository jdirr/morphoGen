# Generalized continua

`morphogen.continua` solves the generalized continua of Forest (2006): Cosserat,
microstretch, microstrain, micromorphic and second gradient media, in plane strain and in
space; their crystal plasticity, with the laminate of single slip as its benchmark; and
their homogenization, towards them from heterogeneous Cauchy cells and from them towards
Cauchy or generalized media. The micromorphic models of fracture and of foams of
[behaviours](behaviours.md#micromorphic-continua) (`morphogen.micromorphic`) are
separate; the multiphysical couplings of generalized continua are not treated yet.

| Theory | Degrees of freedom (space; plane strain) | Measures | Law |
|---|---|---|---|
| `cauchy` | `u` | `ε` | `CauchyElasticity` (any symmetry) |
| `cosserat` | `u`, microrotation `Φ` (3; `Φ₃`) | `e = ∇u + ε·Φ`, `κ = ∇Φ` | `CosseratElasticity` (`λ, μ, μ_c, α, β, γ`) |
| `microstretch` | `u`, `Φ`, microdilatation `ξ` (4; 2) | `e`, `κ`, `ξ`, `∇ξ` | `MicrostretchElasticity` (Eringen) |
| `microstrain` | `u`, symmetric `χ` (6; 3) | `ε`, `ε - χ`, `∇χ` | `MicrostrainElasticity` |
| `micromorphic` | `u`, `χ` (9; 4) | `ε`, `∇u - χ`, `∇χ` | `MicromorphicElasticity` (Mindlin's 18 constants) |
| `second_gradient` | `u` (and a relaxed strain, 6; 3) | `ε`, `∇ε` | `SecondGradientElasticity` (Mindlin's form II) |
| `scalar` | `u`, a micromorphic variable (1; 1) | `ε`, `χ`, `∇χ` | the micromorphic slip of crystals |

The laws are written as their energies, term by term as in the tables of Forest (2006),
whose index misprints are corrected ([theory](theory.md) §171); any other law is the
symmetric matrix of the measures of its theory (`GeneralElasticity`).

## Boundary value problems

The elements interpolate the displacement on quadratic triangles or tetrahedra and the
generalized degrees of freedom on their corners. A problem takes a mesh (`TriMesh` for
plane strain, `TetMesh` in space) and a law per phase; the degrees of freedom are numbered
node by node, components `0...d-1` for `u` and `d...` for the generalized ones:

```python
import numpy as np

from morphogen.continua import (
    CosseratElasticity,
    GeneralizedProblem,
    cosserat_shear_layer,
)
from morphogen.mesh.triangles import rectangle_mesh

law = CosseratElasticity(lam=1.0, mu=1.0, mu_c=0.5, alpha=0.0, beta=0.02, gamma=0.02)
mesh = rectangle_mesh((0, 0), (0.25, 1.0), (2, 16), order=2, periodic=True)
problem = GeneralizedProblem(mesh, law)
y = problem.mesh.nodes[:, 1]
walls = [np.flatnonzero(np.isclose(y, 0.0)), np.flatnonzero(np.isclose(y, 1.0))]
corner = problem.space.corner
held = [
    (walls[0], [0, 1], 0.0),
    (walls[1], [0], 0.01),  # u1 = 0.01 on the top wall
    (walls[1], [1], 0.0),
    (walls[0][corner[walls[0]]], [2], 0.0),  # the microrotation held at the walls
    (walls[1][corner[walls[1]]], [2], 0.0),
]
solution = problem.solve(held, periodic=(0,))
modulus = solution.reactions[1][0] / 0.25 / 0.01  # mu (thick layers) to mu + mu_c (thin)
exact = cosserat_shear_layer(law, 1.0, 0.01)
```

`solve` takes prescribed degrees of freedom (total values), nodal loads (`edge_load` of
the space, `body_load`, `point_load`), the periodic axes of the fluctuation and the vector of
a macroscopic part (`problem.space.vector(displacement=..., generalized=...)`). The
solution gives the measures and stresses at the integration points, their means and the
energy; `fields_at` evaluates them at any point of an element (the stress concentration of
a hole).

The second gradient relaxes the strain gradient: a strain `ψ` on the corners stands for
`ε`, tied to it by Lagrange multipliers (`SecondGradientElasticity(..., penalty=0)`, the
default, second-order convergence) or by a penalty (Forest's micromorphic approach,
`penalty` a factor of the Cauchy stiffness).

The closed forms of `morphogen.continua.analytical` are the references: the sheared layers
of the Cosserat and second gradient media, the hole of Kaloni & Ariman
(`cosserat_hole_concentration`), the torsion of Gauthier & Jahsman
(`cosserat_torsion_rigidity`), and `layer_solution`, the exact fields of a layer of any
theory and any law, by a spectral collocation.

## Homogenization

The schemes of Forest (2006, figure 5.1), on periodic cells (`TriMesh` or `TetMesh` with
matching sides):

| Local | Global | Function | Method |
|---|---|---|---|
| Cauchy, Cosserat, micromorphic, gradient | Cauchy | `effective_stiffness` | the cell problem of the first order, the generalized degrees of freedom periodic (lengths of the order of the cell) |
| Cauchy | second gradient | `strain_gradient` | the correctors of the first and second orders of the asymptotic expansion; the energy of the cell under a strain gradient, less that of the homogenized medium (zero for a homogeneous cell) |
| Cosserat, microstretch, microstrain, micromorphic | the same theory | `generalized_cell(method="periodic")` | linear macroscopic fields of all the degrees of freedom, periodic fluctuations of zero mean (Forest, Dendievel & Canova 1999) |
| | | `generalized_cell(method="asymptotic")` | the decoupled cell problems of lengths of the order of the structure (Forest 2002, scheme HS2) |
| any of the above | | `voigt_reuss`, `hashin_shtrikman`, `self_consistent`, `mori_tanaka`, `dykhne` | bounds and estimates of the decoupled scheme |

```python
from morphogen.continua import CauchyElasticity, generalized_cell, strain_gradient

# cell: a periodic TriMesh of two phases
tensors = strain_gradient(cell, {0: CauchyElasticity.isotropic(1.0, 0.5),
                                 1: CauchyElasticity.isotropic(10.0, 5.0)})  # fmt: skip
tensors.stiffness  # C (Voigt, engineering shears)
tensors.table()  # the plane matrix [A] of table 2.3, S = [A] K
a, distance = tensors.isotropic_fit()  # a1 ... a5 and the anisotropy left
law = generalized_cell(cell, {0: matrix, 1: inclusion}, method="asymptotic")
law.cosserat_moduli()  # D1111, D1212, D1221, C3131... of a plane Cosserat cell
```

The strain gradient tensor depends on the cell among those that tile the same medium (a
laminate centred on its soft layer or on its hard one gives opposite signs), and the
periodic scheme of generalized cells overestimates the curvature moduli of small cells (an
energy that grows as the square of the size of the cell, as quadratic conditions do for
the strain gradient): [theory](theory.md) §173.

## Crystal plasticity and the laminate

`PlasticProblem` solves the crystal plasticity of the plane in three theories: classical,
Cosserat (the slips in the deformation `e`, the lattice curvature elastic, Forest,
Cailletaud & Sievert 1997) and micromorphic slip (a scalar micromorphic counterpart of the
cumulated slip, Forest 2009; the gradient plasticity of Aifantis as its limit). The flow is
viscoplastic (Norton), integrated implicitly with its consistent tangent:

```python
from morphogen.continua import CosseratElasticity, PlasticProblem, SlipCrystal

law = CosseratElasticity(70000.0, 35000.0, 1e6, 0.0, 1e-5, 1e-5)  # MPa, mm
channel = SlipCrystal(law, angles=(0.0,), tau_c=40.0, viscosity=0.04, exponent=20.0)
wall = SlipCrystal(law)  # elastic: no critical shear stress
problem = PlasticProblem(strip, {0: channel, 1: wall}, orientations=None)
path = problem.run(loads, macro=shear, periodic=(0, 1))  # means, reactions, fields
```

`morphogen.continua.laminate` gives the closed forms of the periodic laminate in single
slip (Forest 2006, table 2.4; Cordero et al. 2010, their signs corrected): the slip,
microrotation and micromorphic profiles, the linear kinematic hardening `Σ = τ_c + H <γ>`
and its size effect (`size_effect`: the transition length and the scaling exponent).

## Checks

* The laws against the formulas of the tables (`10⁻¹⁵`), stable and symmetric; the patch
  test of curved elements; the sheared layers and the spectral layers of every theory in
  plane strain and in space, at second order; the hole and the torsion against their exact
  fields (`10⁻¹⁰`) and against the elements (`10⁻³`).
* The cells: homogeneous cells exact; the laminate against its closed form; the cell of
  morphoGen's classical solver of the plane to `10⁻⁹`; the curvature modulus of the cell of
  Forest, Dendievel & Canova (88 810 MPa mm²); the checkerboard against Dykhne.
* The plasticity: the consistent tangents (`10⁻¹⁰`); the laminate of Cordero et al. (their
  figure 3, their table 3 and their transition length) and its elements.

Details and numbers: [theory](theory.md) §171 to §175. The script
`examples/generalized_continua.py` runs three of these studies.

## Not yet

Finite strains, crystal plasticity in space, the elements of the second gradient
plasticity of Fleck & Hutchinson (its laminate is given in closed form only for the
other models), the Cauchy to Cosserat polynomial scheme of Forest & Sab (1998) as such
(its curvature part lies in the strain gradient tensor), the schemes HS3 and HS4 of
Forest (2002), the nonlocal estimates of Drugan & Willis (1996), and the couplings.
