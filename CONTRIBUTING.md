# Contributing to morphoGen

Questions, bug reports and proposals are welcome as issues of the repository. For a bug,
give the version (`morphogen info`), the system, the smallest script or configuration
that shows it, and what it gives against what you expected.

## Changes

Changes go through pull requests to `main`. The *Development* page of the documentation
([docs/development.md](docs/development.md)) describes the environment
(`python -m pip install -e ".[dev]"`) and the checks. Before a pull request:

* `ruff check src tests tools examples docs benchmarks` and `ruff format --check src tests
  tools examples docs benchmarks` pass.
* `python -m pytest -n auto` passes. With `-m "not slow"`, the fast tier runs in about a
  third of the time.
* New code comes with its tests. Mark the tests that take more than about 15 s with
  `@pytest.mark.slow`.
* Tests compare with exact solutions, closed forms or independent codes (theory of the
  models, laminates, Hashin-Shtrikman bounds, scikit-fem, MFront), with tolerances that
  follow from them, rather than with the code's own earlier outputs.
* The tests of the graphical interface check its plumbing on small problems; the tests
  of the library check the physics.
* `tools/ci_local.sh` runs the continuous integration jobs of your system in their own
  environments, when GitHub Actions does not.
* The documentation follows the code: the docstrings (Sphinx roles, ``double
  backquotes`` for code), the formulas and their references in `docs/theory.md`. Each
  change has its entry of the change log in a file of its own in `changes/`
  ([changes/README.md](changes/README.md)). `python -m sphinx -b html -W docs site` builds
  the site without warnings.
* The pages stay runnable. The Python snippets of the tutorials (`docs/tutorial*.md`),
  the recipes (`docs/howto.md`), the landing page and the guide to the physics run one
  after another in one session. The tests run them (`tests/test_tutorial.py`,
  `test_howto.py`, `test_physics_guide.py`), at smaller sizes where they would take long.
* Figures are written by scripts, never by hand (`docs/tutorials/make_figures.py` and
  `make_screenshots.py`, `docs/gallery/make_gallery.py`). A new template gets its card in
  the gallery (`FAMILIES` in that last script).
* A change of the public interface ([docs/stability.md](docs/stability.md)) also changes
  `tests/public_api.txt` (`python tests/test_public_api.py` writes it again), and the
  change log says so.
* Some modules compile a Numba kernel of another module into their own: `cp_small` and
  `cp_finite` of `homogenization/crystal.py` go into `update_points` of `behaviours.py`
  and `update_points_finite` of `finite.py`. A change of such a kernel also changes the
  revision `_KERNELS` of the module that compiles it. Numba dates the cache of a compiled
  function by the file that defines it alone, so a stale cache would silently run the
  old kernel.

Code, comments and documentation are in English. Where morphoGen meets another code
(Z-set, MFront, Abaqus, AMITEX_FFTP), the order of the tensor components on each side is
stated and tested with distinct shear moduli.

## Benchmark results

The [benchmarks](docs/benchmarks.md) are open to every code, free or not.
`morphogen benchmark inputs <benchmark> -o <directory>` writes their definitions, their
protocol and the results file to fill in; `morphogen benchmark check <file>` checks it
against the references. Send the file by a pull request that adds it to
`benchmarks/results/<benchmark>/`, named after the code (and the method, when a code
sends several), or by an issue of the template *Benchmark results*. A result that
disagrees with the references is examined and published on the page, and the references
are revised if they are at fault. The benchmark `descriptors` scores the numbers you measure
on its images: `morphogen benchmark score` writes the results file, to be sent with the tables
of these numbers.

## Support

The authors maintain morphoGen on a best-effort basis: they read and answer issues as
time allows, with no guaranteed delay. The interface follows semantic versioning from
version 1.0 ([docs/stability.md](docs/stability.md)).
