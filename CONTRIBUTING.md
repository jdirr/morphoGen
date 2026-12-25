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
  backquotes`` for code), the formulas and their references in a theory note
  (`docs/theory/<theme>/`), the entry of the change log in a file of
  [`changes/`](changes/README.md). `python -m sphinx -b html -W docs site` builds the site
  without warnings.
* The pages stay runnable. The Python snippets of the tutorials (`docs/tutorial*.md`),
  the recipes (`docs/howto.md`), the landing page and the guide to the physics run one
  after another in one session. The tests run them (`tests/test_tutorial.py`,
  `test_howto.py`, `test_physics_guide.py`), at smaller sizes where they would take long.
* Figures are written by scripts, never by hand (`docs/tutorials/make_figures.py` and
  `make_screenshots.py`, `docs/gallery/make_gallery.py`). A new template gets its card in
  the gallery (`FAMILIES` in that last script).
* `python tools/refresh.py` writes again the files that follow the code: the list of the
  public interface, the map of the packages, the page of the gallery, the imports of the
  recipe of conda-forge. A change of the public interface
  ([docs/stability.md](docs/stability.md)) changes `tests/public_api.txt`, and the change log
  says so.
* A compiled kernel takes `njit` and `prange` from `morphogen._jit`, not from `numba`: its
  cache on disk then follows the kernels and the constants of the other modules that it
  compiles in. With the cache of Numba alone, which follows the file of the kernel only, a
  correction in another module would silently leave the old code running.

### Branches side by side

Several branches are often written at once and merged one after the other. They meet with few
conflicts as long as a change adds files, and takes neither the next number of a series nor a
line at the end of a list that all share:

* An entry of the change log is a file, `changes/<kind>-<a few words>.md`
  ([how](changes/README.md)).
* A theory note is a file, `docs/theory/<theme>/<a few words>.md`, with its title, the
  modules it is about, its checks and its references. It takes no number: the pages and the
  docstrings cite it by its path. The numbers of the first notes stay (§46), and the site
  makes links of them.
* A requirement of the [specification](docs/specification.md) is named after its section
  and its subject, `FR-H ply kinking`; the specification follows the program and has no
  version of its own.
* The number of models is given rounded ("more than 130 models"), and a model names its
  `family` in its class.
* A few lists are still shared: `CONFIGS` in `tests/test_models_base.py`, `FAMILIES` in
  `docs/gallery/make_gallery.py` and the tables of [docs/models.md](docs/models.md) for a
  model; `COMMANDS` in `morphogen.cli`, `STAGES` in `morphogen.architecture` and the table of
  [docs/configuration.md](docs/configuration.md#command-line) for a command; `TABLE` in
  `morphogen.homogenization._properties` and `PROPERTIES` in `morphogen.cli.homogenize` for a
  property of `homogenize()`, whose own options are parameters of this function, fields of `Run`
  and of `HomogenizationSpec`; `tests/configurations.yaml` for a key of a configuration that no
  template gives. Put the line of a new one beside its nearest relative, not at the end. Two
  branches that still meet there each add their lines: keep both.
* What a command writes, `tests/public_api.txt` or the drawing of the map, is written again
  after a merge (`python tools/refresh.py`) rather than merged by hand: the conflicts in it
  go with it. The command reads the code: settle the conflicts of the lists above first.

The tests check these rules (`tests/test_theory_notes.py`, `test_changelog.py`,
`test_doc_pages.py`; `test_every_key_is_tried` in `test_config_cli.py` for the keys).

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
are revised if they are at fault.

## Support

The authors maintain morphoGen on a best-effort basis: they read and answer issues as
time allows, with no guaranteed delay. The interface follows semantic versioning from
version 1.0 ([docs/stability.md](docs/stability.md)).
