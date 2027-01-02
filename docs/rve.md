# Size of the representative volume

How large must a volume be to represent a random medium? morphoGen answers with the
statistical method of Kanit et al. (2003) and Dirrenberger et al. (2014): the variance of
a property over realizations of several sizes follows the generalized scaling law
D²(V) = K V^-γ, from which come the RVE sizes with confidence intervals, for a precision
and a number of realizations, the discrepancy between boundary conditions and the
isotropy. Realizations run in parallel on a workstation and as job arrays on clusters
([parallel and cluster runs](running.md#parallel-and-cluster-runs)). The
[tutorial](tutorial_rve.md) compares spheres, whose correlations are short, with fibres
on Poisson lines, whose correlations never stop.

## The method

* **Two methods**: the ensemble method (realizations at several sizes) and the window
  method (sub-volumes of one large sample, or of any scalar field; the stiffness and
  conductivity tensors of the windows of one periodic realization, their mean mutual
  energies by FFT; tilings shifted around a periodic sample, their variances pooled
  within the tilings).
* **Statistics**, per property and boundary condition: means and intervals, relative
  errors, fit of K and γ (free or imposed), RVE sizes and the number of objects (fibres,
  grains) they contain, bootstrap confidence intervals, discrepancy between conditions.
* **Every physical quantity**: the scalar properties and tensors of each physics, the
  named results of the couplings and of the harmonic properties (`piezoelectric.e33`,
  `dynamic_stiffness.shear_loss_1`, `poroelastic.biot_coefficient`), and the quantities
  of nonlinear loading paths (a stress at a time, the strength, the work of fracture).
* **Reports** in Markdown, LaTeX and JSON, with figures.
* **Results of other codes**: the fit of external tables, e.g. apparent moduli computed
  with another FE/FFT code.

## A study

The template `rve_poisson_fibers_fe` is the study of Dirrenberger et al. (2014) on fibres
on Poisson lines, by finite elements:

```bash
morphogen template rve_poisson_fibers_fe -o study.yaml   # or rve_poisson_fibers (morphology)
morphogen run study.yaml
```

The run writes:

* `results.csv`: one row per realization (measures and apparent properties);
* `homogenization.csv`: one row per realization, property and boundary condition;
* `rve_report.md`, `rve_report.tex` and `rve_report.json`: for each property and
  condition, the statistics per size, K, γ (free and imposed), R², the RVE sizes for
  each (ε_rel, n) with confidence intervals, the discrepancy between conditions, the
  isotropy criteria and the bounds;
* when the homogenization computes the `stiffness`, for each condition and size the mean
  stiffness C̄_ij and its compliance S_ij = C̄⁻¹ (the inverse of the mean C, not the mean
  of the inverses), each component ± 2 standard deviations, and the RVE size of each
  component (Voigt order 11 22 33 23 31 12, engineering shears): in the report, in
  `rve_stiffness.csv` (one row per condition and size: `C11` ... `C66`, `S11` ... `S66`,
  `C11_std` ...) and in `rve_stiffness_<bc>.png`;
* figures per property.

To analyse apparent properties computed elsewhere (CSV with a `volume` column, one
row per realization; `--group-by` splits the rows by boundary condition):

```bash
morphogen fit fe_results.csv --property k_app mu_app --group-by bc --gamma 0.6667 \
    --eps 0.01 0.05 --n 1 10 -o report/
```

Nonlinear responses are analysed in the same way: `rve.properties` may name quantities
of the curves of the loading paths, `<path>.<quantity>` at the end of the path or
`<path>.<quantity>@<time>` at the end of one of its steps (`tension.S11@3`: the stress
of the path `tension` at the time 3; also `TS11` in finite strains, `p`, or the mean of
a phase, `S11_1`), followed by a boundary condition to keep only that one
(`tension.S11@3.periodic`). The template `rve_crystal_plasticity_fft`, after Yang et al.
(2019), compares the RVE sizes of the elastic moduli of a polycrystal with those of its
stress at 0.1, 0.3 and 1 % of a tension (crystal plasticity, nonlinear FFT solver):

```bash
morphogen template rve_crystal_plasticity_fft -o study.yaml && morphogen run study.yaml
morphogen fit out/rve_crystal_plasticity_fft --property tension.S11@3   # again, from the files
```

The template `rve_multiphysics` gives the RVE sizes of several physics at once.

The volumes of a study are the cubes of its sizes, also where its samples are of the plane:
the sections of the voxels (`voxels.section`) and the finite element meshes of the plane.
The RVE sizes are right with γ fitted, the default. To impose it there, write 2/3 of the
exponent of the areas: 0.6667 for correlations of short range, whose variance falls as
1/area (the run warns of a larger one). The samples of plates (`mesh.plate`) are counted by
their areas, and take that exponent itself; the objects of their RVE are those of the cube of
its edge, whatever the thickness. `morphogen fit` reads a table by areas when its volumes are
the squares of its column `size`, and by volumes otherwise. It takes one row per realization:
it refuses the results of a study by windows, whose report has their law.

## Parameters chosen for a probability of failure

Two parts of a random model with the same parameters differ, and parameters chosen on the
mean miss their requirement about once in two. `morphogen.rve.reliability` fits the mean and
the scatter of each property over the parameters from **one realization per point**, carries the
scatter to parts of another size by the scaling law above, and finds the cheapest parameters for
which a part misses its requirements with a given probability at most
([theory notes](theory.md) §455):

```python
from morphogen.rve import ModelProperties, Requirement, fit_laws, realize, sample_points
from morphogen.rve.reliability import check, design

box = {"volume_fraction": (0.3, 0.6), "cone_angles[0]": (10.0, 90.0)}
part = ModelProperties(
    "spinodoid",
    {"wavelength": 1.0, "cone_angles": [30.0, 30.0, 30.0]},
    size=4.0,  # the edge of a part, in wavelengths
    voxels=20,
    bc="kubc",
)
points = sample_points(box, 60)
found = realize(part, box, points)  # one realization per point, 1 to 2 s each
laws = fit_laws(box, points, {k: found[k] for k in ("E1", "E2")}, volumes=4.0**3)

need = [Requirement("E1", at_least=0.08), Requirement("E2", at_least=0.5, over="E1")]
best = design(laws, need, cost="volume_fraction", target=0.01, confidence=0.95)
print(best.point, best.probability, best.bound)
print(laws.reliable_volume(best.point, need, target=0.001) / 4.0**3)
print(check(part, best, need, n=100))  # fresh realizations
```

* **The margin.** The laws come from a few realizations, and a design takes advantage of their
  errors: with `confidence=0.95` the probability is held for the errors of the laws too. In 150
  trials over one parameter from 40 realizations each, aiming at 1 %, 86 % of the designs kept
  it, against 31 % without the margin. More parameters leave more places where the errors
  flatter a design: over three, 74 % of the designs kept it, and over six, 61 %. Take twenty
  realizations per parameter (88 and 89 %), but forty at least, or three rounds about the design
  (95 and 92 %).
* **The check.** `check` counts the failures of fresh realizations, with their interval;
  `design_by_rounds` adds realizations about the design, and repeats. Do not go without
  them: the laws are smooth and normal, and a model may be neither everywhere.
* **The cost.** A parameter, a property to lower, or to raise with a minus sign (`"-E1"`), or a
  function of the points.
* **Any function.** `realize` takes any function of a point and a seed that returns properties:
  another solver, another physics; `fit_laws` takes a table of measurements as well. `jobs`
  shares the realizations between processes (in a script, under `if __name__ == "__main__":`).

## Spherical volume elements

A microstructure that is not periodic has no periodic conditions: kinematic conditions
stiffen a small cube, static ones soften it, and periodic conditions forced on a window
whose opposite faces differ give the cube's shape to its stiffness, a cubic anisotropy
that an isotropic material does not have. Glüge, Weber and Bertram (2012) cut balls
instead, and couple each point of their sphere to its antipode, whose normal is opposite:
the **antipodal conditions** (`antipodal`, aliases `antipodic`, `abc`), the same
fluctuation at `x` and `2c - x`, opposite tractions there. The mean strain is the
macroscopic one and Hill's lemma holds for any microstructure; the stiffness lies between
those of the static and the kinematic conditions; the ball has no edges, no corners and
19 % less surface than a cube of its volume ([theory §154](theory.md)).

```python
import morphogen as mg
from morphogen.homogenization import homogenize
from morphogen.homogenization.materials import Material
from morphogen.rve.spherical import shape_study, spherical_window

spheres = mg.get_model("hardcore_spheres")(radius=0.5, volume_fraction=0.3)
micro = spheres.generate(mg.Domain.cube(12.0, periodic=False), seed=7)
materials = {0: Material(young=5000.0, poisson=0.4), 1: Material(young=50000.0, poisson=0.3)}

ball = spherical_window(micro, 3.0, divisions=18)  # a TetMesh of a ball
res = homogenize(ball, materials, bcs=("antipodal", "kubc", "subc"), properties=["stiffness"])

# balls and cubes at the same centres; per shape, condition and size:
study = shape_study(micro, materials, [1.0, 2.0, 3.0], realizations=10, element_size=1 / 6)
for g in study.groups():
    print(g["shape"], g["bc"], g["size"], g["young_modulus_mean"], g["mean_zener_ratio"])
    print(g["mean_log_anisotropy"], g["mean_cubic_log_anisotropy"])
```

* `morphogen.mesh.ball_mesh(radius, divisions, centre=..., order=1|2)`: a mesh of the
  ball symmetric with respect to its centre (every node of the sphere has its antipode;
  10-node elements put the sphere's mid-edge nodes on it). The averages are taken over
  the volume of the mesh, recorded with it.
* The antipodal conditions apply to any mesh of a region symmetric with respect to its
  centre: a ball, a box (the Kuhn triangulation of `cubic_window` matches its antipodes
  exactly), with linear, thermal (any transport) and nonlinear problems (loading paths,
  small or finite strains). Where the nodes of the surface do not match their antipodes,
  they are interpolated in the faces, an approximation reported in the log.
* `spherical_window` and `cubic_window` cut a ball or a cube out of a microstructure,
  each element in the phase at its centroid; `shape_study` solves the balls (antipodal,
  kubc, subc) and the cubes (periodic, antipodal, kubc, subc) at the same random centres
  and the same element size, optionally keeping only the windows whose fraction is
  within a tolerance of a target (Glüge et al.: 0.3 within 0.005).
* `log_anisotropy` and `cubic_log_anisotropy` (`morphogen.homogenization.postprocess`)
  measure the anisotropy of a stiffness: 0 for isotropy, at most 1, unchanged by a
  scaling, an inversion and a rotation; `a_c`, what is left once the cubic anisotropy of
  given axes is removed. A cube under periodic conditions has `a` several times `a_c`
  (its anisotropy is cubic) and a Zener ratio below 1; a ball does not.
* `study.series_rows()` feeds the statistical analysis of the sizes
  (`morphogen.rve.study.series_from_rows`, one series per shape and condition).
