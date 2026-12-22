# 112. The credibility of the simulations with VIMSEO (`interop.vimseo`)

VIMSEO (IRT Saint Exupéry; LGPL-3.0; the package `vimseo`, 0.1.7 or later, on Python 3.10
to 3.12) demonstrates the credibility of simulations — the qualification or certification
by analysis that tests support — with the tools of GEMSEO. A model of VIMSEO is a GEMSEO
discipline of named inputs and outputs (one-dimensional arrays of numbers) run for a load
case, its runs archived (the inputs, outputs and metadata of each, `results.json`) and
cached (HDF5). Its tools take such models: the verification of a code against reference
values at the same inputs, by error metrics (squared, relative, absolute errors); the
verification of a solution against its discretization, on four sizes of the elements
(Richardson's extrapolation of the output to the size zero, the observed order `β`, the
grid convergence index of Roache with the safety factor 1.25); the validation against
measurements with uncertain inputs (the area metric, the Wasserstein distance between the
distributions of the simulations and of the measurements); plans of experiments,
sensitivities, calibration.

morphoGen gives VIMSEO its computations as functions of named numbers (`Simulation`: the
defaults of the inputs, the inputs taken as whole numbers, their bounds; a variable is an
input or an output, not both, as in GEMSEO): a configuration of `morphogen run` whose
entries chosen by their dotted paths (`voxels.voxel_size`, `mesh.size`, `model.
volume_fraction`, `homogenization.materials.1.young`, `seed`; the integer keys of the
phases found as such) are the inputs and whose results of one realization (the columns
of `results.csv`; the measures asked for added to its analysis) are the outputs; and the
four Minkowski densities of the realizations of a model of spheres, exactly (§105), on the
torus of a periodic cube, the parameters of the model as inputs (prefixed `model_`, the
outputs having the names of the densities), with the closed forms of the model at the
same inputs as their references (`theory_of`): a verification of the code in which only
the fluctuation of the realizations remains. Their GEMSEO disciplines (the grammars of
one number per variable, the defaults), their VIMSEO models (`BaseDisciplineModel` of the
load case `Dummy`), the reference datasets (`IODataset`), and the two tools of
verification run on them. GEMSEO and VIMSEO are imported by these functions only.

Checked (`tests/test_vimseo.py`; with VIMSEO 0.1.7, GEMSEO 6.3.3 on Python 3.12): the
entries of nested configurations; a configuration of FFT conductivity run with its voxel
size and seed as inputs (the same seed the same outputs, another voxel size another
conductivity); the exact densities of three realizations of Boolean spheres against
their closed forms within the fluctuation of a cube of 12 (the fraction within 0.03, the
specific surface within 8 %); with VIMSEO, their code verification (relative errors
1.8 % on the fraction and 1.0 % on the specific surface over the three points) and the
solution verification of the FFT conductivity of a Boolean model (radius 1, fraction 0.3,
cube of 6) on voxels of 0.4, 0.2, 0.1 and 0.05: Richardson's extrapolation 2.278, the
observed order 0.90 (the first order of the interfaces cut by the voxels), the grid
convergence indices 7.7 % and 1.9 %.
