# Development

The environment of development, from a clone of the repository, and the checks of a
change:

```bash
python -m pip install -e ".[dev,cad]"   # cad: Gmsh (on Linux, the library libGLU)
python -m pip install vtk        # optional: an independent reader of the exported files
python -m pytest -n auto         # the tests in parallel (pytest-xdist): 1 h 30 on 4 cores
python -m pytest -n auto -m "not slow"   # the fast tier: 40 minutes on 4 cores
python tools/refresh.py          # the files written from the code, written again: the list of
                                 # the public interface, the map of the packages, the page of
                                 # the gallery (after a change of them, and after a merge)
ruff check src tests tools examples docs benchmarks && ruff format --check src tests tools examples docs benchmarks
python -m sphinx -b html -W docs site   # the documentation site, without warnings
tools/ci_local.sh                # the CI jobs of this machine's system, locally
CI_LOCAL_PACKAGES="vtk" tools/ci_local.sh   # the same with the checks by VTK
```

The statistical tests compare every model with its theory, using fixed seeds and
tolerances derived from that theory. The homogenization tests check exact solutions
(homogeneous media, laminates, the bulk modulus of cubic polycrystals), the ordering of
the boundary conditions and the agreement with scikit-fem. Others check automata against
known patterns (gliders, blinkers), growth against the Avrami law and exact distances, exact
counts against brute force, rigidity against Maxwell–Calladine, sensitivities against finite
differences and optimized cells against the Hashin–Shtrikman bounds. Optional checks
with VTK and Gmsh (their Python packages: VTK reads the `.vti` files, Gmsh the `.msh`
meshes and meshes the `.geo` scripts) run when those packages are installed. The GitHub
workflow installs Gmsh, with the extra `cad` (and, on Ubuntu, the system libraries it
needs: `libglu1-mesa`, `libxcursor1`, `libxft2`, `libxinerama1`), so that the tests of
the CAD files and of the structural chain run there too. The GPU tests compare the solutions of both devices
where CuPy finds a GPU, and the MFront tests morphoGen's behaviours with their MFront
twins where MGIS and MFront are installed. A weekly workflow
(`.github/workflows/programs.yml`) installs what the others lack: MFront, Code_Aster,
CalculiX and OpenSG; VTK, GUDHI, JAX, TomoJAX, Microgen, lib3mf and OpenCascade; FEniCSx.
It also runs every template of the gallery to its end, at a small size
(`MORPHOGEN_TEMPLATES=1 python -m pytest -n auto --dist worksteal tests/test_templates.py`),
and the quick tests with each index of the compiled kernels checked: a kernel that reads or
writes beyond an array does so in silence, and stops with `NUMBA_BOUNDSCHECK=1` in the
environment, for the tests of a new one too.
No workflow has a GPU, Blender, ParaView or OpenFOAM: these tests run by hand.
Continuous integration runs the tests on Linux, Windows and macOS
(`.github/workflows/ci.yml`), in parts side by side (`--shard`, `tests/conftest.py`), and
first, in a few minutes, those of the structure (layers, public interface, pages);
`tools/ci_local.sh` runs the jobs of the development
machine's system (an environment per Python version, the tests against the built wheel,
the command-line smoke test, the documentation site), for when GitHub Actions is not
available. The Python versions run at once, each on its share of the cores
(`CI_LOCAL_WORKERS` test processes per version); the slowest tests (marker `slow`, more
than half of the time) run under the last version only (`CI_LOCAL_SLOW`), which gets
three times the cores of each other version, and the GitHub workflow runs them in its
jobs of Ubuntu with Python 3.14. An environment is kept from one run to the next while
`pyproject.toml` does not change (`CI_LOCAL_FRESH=1` makes new ones). It runs in Git
Bash on Windows. With uv it finds or installs
Python 3.12 and 3.14; without uv it uses venv and pip, and takes the versions
(`pythonX.Y` on the PATH or `py -X.Y`) or the paths of the interpreters:
`tools/ci_local.sh /path/to/python3.12 /path/to/python3.14`. Changes go through pull
requests to `main`.

## The documentation site

The site (https://jdirr.github.io/morphoGen/) is built at each push to `main` from the
pages of `docs/` and the API reference written from the docstrings; locally:
`python -m pip install ".[docs]"`, then `python -m sphinx -b html docs site` (open
`site/index.html`). Its pages copy their code blocks at a click, and its gallery filters
its cards by words. The continuous integration builds it too and keeps it as the
artifact `site` of each run. The figures of the tutorials are written by
`docs/tutorials/make_figures.py` (which runs the snippets) and
`docs/tutorials/make_screenshots.py` (which drives the interface), the cards of the
gallery by `docs/gallery/make_gallery.py`.

How to report a problem or propose a change, what a pull request checks, and how branches
written side by side stay apart (a file per change, per theory note):
[CONTRIBUTING.md](https://github.com/jdirr/morphoGen/blob/main/CONTRIBUTING.md). What
changed from one version to the next: the [change log](changelog.md).
