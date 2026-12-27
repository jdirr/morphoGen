# Installation

morphoGen needs Python 3.12 or newer, on Windows, macOS (Apple Silicon) or Linux. All its
dependencies are installed from binary wheels: no compiler is needed.

## From PyPI

```bash
python -m pip install morphogen            # the core: NumPy, SciPy, Numba and PyYAML
python -m pip install "morphogen[all]"     # with figures, conforming meshes, TIFF and STL
```

preferably in an environment of its own.

**With uv** (it can also install Python itself):

```bash
uv venv --python 3.13
uv pip install "morphogen[all]"
```

Activate the environment with `.venv\Scripts\activate` (Windows) or
`source .venv/bin/activate` (macOS, Linux).

**With pip and venv:**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS, Linux
python -m pip install "morphogen[all]"
```

**With conda** (Miniforge or Anaconda):

```bash
conda create -n morphogen python=3.13
conda activate morphogen
python -m pip install "morphogen[all]"
```

## Without Python: the JupyterLab installers

For those who have no Python, or do not want to manage one, the installers
*morphoGen JupyterLab* of the [releases](https://github.com/jdirr/morphoGen/releases) install
a ready-to-use environment of notebooks: a Python of its own, morphoGen with its extras,
JupyterLab and the usual packages of notebooks (NumPy, SciPy, matplotlib, pandas, ipywidgets),
about 800 MB once installed, without administrator rights:

* Windows (x64): `morphoGen-JupyterLab-<version>-windows-x64-setup.exe` installs it for the
  current user, with a shortcut *morphoGen JupyterLab* in the Start menu and an uninstaller.
  It is not signed, so that Windows SmartScreen may first tell that its publisher is unknown
  (*More info*, then *Run anyway*);
* macOS: `morphoGen-JupyterLab-<version>-macos-arm64.pkg` (Apple Silicon) or
  `-macos-x86_64.pkg` (Intel) installs the application *morphoGen JupyterLab* in the
  Applications folder of the user (*Install for me only*) or of all the users. It is not signed
  by an Apple developer: macOS first refuses to open it, and *System Settings*, *Privacy &
  Security*, then *Open Anyway* opens it (on macOS 14 and earlier, a right click on the
  package, then *Open*).

The shortcut opens JupyterLab in the web browser on the folder `Documents/morphoGen`, made at
the first start with a first notebook; a window (a console, a window of Terminal) shows its
messages, and closing it stops JupyterLab. In this environment, `%pip install <package>` in a
notebook adds a package, and the terminals of JupyterLab run `morphogen` and `pip`.
Uninstalling removes the environment, not the notebooks. The recipe of these installers is in
`packaging/jupyterlab` of the repository.

**Tablets and phones.** morphoGen compiles its kernels as it runs (Numba), which iOS does not
allow, and its compiled dependencies are not built for Android: on a tablet or a phone, run the
notebooks where Python runs, in the browser of the device, on a JupyterHub or on a cloud
service of notebooks (with Google Colab, a first cell `%pip install "morphogen[all]"`).

## From the sources

To change the code, or to run the examples and the tests of the repository:

```bash
git clone https://github.com/jdirr/morphoGen.git
cd morphoGen
python -m pip install -e ".[dev]"      # editable, with the tests and the tools of development
```

The page [Development](development.md) gives the checks of a change.

## Optional components

The core needs only NumPy, SciPy, Numba and PyYAML; the graphical interface needs
nothing else. The optional extras are `surface` (STL surfaces), `io` (TIFF and other
mesh formats), `plot` (figures and animations, with matplotlib), `mesh` (the MMG
mesher, from the `pymmg` wheels: conforming meshes for the finite element solver),
`conic` (the conic solver Clarabel: the limit analysis of cells, plates and frames) and
`video` (3D views and mp4 videos: VTK and ffmpeg); `all` gathers the first five. The runs under
MPI (`--mpi`, [clusters](running.md#parallel-and-cluster-runs)) need mpi4py, installed against
the MPI of the machine: `python -m pip install mpi4py`. Where
pymmg has no wheel (e.g. Linux on ARM), build `mmg3d` from
<https://github.com/MmgTools/mmg> and set `MORPHOGEN_MMG3D` to its path;
`morphogen info` shows the mesher found.

**GPU.** On a machine with an NVIDIA GPU, `python -m pip install "morphogen[gpu]"`
adds CuPy and the CUDA libraries it loads (the runtime, NVRTC and cuFFT, about 270 MB;
neither the CUDA toolkit nor a compiler is needed, only a driver of CUDA 13). With a
driver of CUDA 12, install
`python -m pip install cupy-cuda12x "cuda-toolkit[cudart,nvrtc,cufft]==12.*"` instead.
The FFT solvers then run on the GPU with `device: gpu` (or `auto`: the GPU when there is
one); `morphogen info` shows the GPU found, or why none is usable. These libraries are
proprietary (NVIDIA's licence, free of charge), and morphoGen never requires them.

**Stand-alone application.** `python -m pip install "morphogen[desktop]"` adds
pywebview, which shows the interface in a window of the web engine of the system
(WebView2 on Windows, WebKit on macOS; on Linux, Qt WebEngine from its wheels, with the
system's EGL and X libraries, e.g. `apt install libegl1 libxkbcommon-x11-0
libxcb-cursor0`); `morphogen desktop` (or the program `morphogen-desktop`) opens it.
On Windows, the installer `morphoGen-<version>-setup.exe` of the
[releases](https://github.com/jdirr/morphoGen/releases) installs the application without
Python and without administrator rights, with a shortcut in the Start menu and an
uninstaller; it is not signed, so that Windows may first tell that its publisher is
unknown (*More info*, then *Run anyway*). A folder that runs without Python
(`morphoGen.exe` on Windows, `morphoGen.app` on macOS) is built with PyInstaller by the
recipe of `packaging/desktop` in the repository, which also makes the installer.

**Rhino, Grasshopper and Autodesk Fusion.** `python -m pip install "morphogen[rhino]"`
adds McNeel's `rhino3dm` (the files of Rhino) and `ghhops-server` (the components of
Grasshopper through Hops, `morphogen hops`); in a conda environment, install them with pip
(they are not on conda-forge). `morphogen cad install fusion` and `morphogen cad install
rhino` copy the add-in of Fusion and the script of Rhino, which run morphoGen in the
Python that installed them ([Rhino, Grasshopper and Autodesk
Fusion](interop.md#rhino-grasshopper-and-autodesk-fusion)).

**Virtual tomography.** `python -m pip install "morphogen[tomo]"` adds TomoJAX, which
projects and reconstructs the virtual scans of `morphogen.imaging.tomography`
([Synthetic images](imaging.md#virtual-tomography)); add `tomojax[cuda12]` for an NVIDIA
GPU. TomoJAX runs on Linux and macOS (on Windows, in WSL) and is not on conda-forge.

**CAD files.** `python -m pip install "morphogen[cad]"` adds gmsh (4.13 or later, gmsh 5
included), whose OpenCascade kernel reads STEP, IGES and BREP files and meshes their
solids ([Parts from CAD files](structures.md)); the files of CATIA V5 and SolidWorks are
exported as STEP by the programs themselves, on Windows with the package pywin32
(`python -m pip install pywin32`).

**OpenRadioss.** The explicit dynamic simulations run OpenRadioss, a
separate program: `morphogen radioss install` downloads its latest release from GitHub
(Linux x86-64 and ARM, Windows) into `~/morphogen/openradioss`, where morphoGen finds it
(or set `OPENRADIOSS_PATH` to the folder of an installation, e.g. one built from its
sources on macOS); `morphogen radioss info` shows the installation found. Without it,
morphoGen writes the inputs and the scripts that run them elsewhere.

**Other libraries.** JAX, PyTorch and Exponax take the voxel images and the
phase fields of `morphogen.interop.arrays` (`python -m pip install jax exponax`);
[Microgen](https://github.com/3MAH/microgen) 2 (3MAH, GPL-3.0) gives its shapes to the model `microgen` and takes the phases
of morphoGen (`python -m pip install --pre microgen`; its mesher gmsh needs the system's
GLU library, e.g. `apt install libglu1-mesa`). Blender, a separate
program, runs the scenes of `morphogen.interop.blender` (`blender` on the path, or
`MORPHOGEN_BLENDER`; or a Python with the module `bpy`). Code_Aster (`run_aster`),
OpenFOAM and CalculiX (`ccx`), separate programs, run the studies, cases and input decks
that `morphogen.io.code_aster`, `morphogen.io.openfoam` and `morphogen.structures`
write, and ParaView draws the results of CalculiX: morphoGen writes their files and reads
their results without them; the MED meshes of Code_Aster and the volumes of DREAM.3D need
h5py (`python -m pip install h5py`), the format of Code_Aster itself does not. morphoGen never requires them. All are on
conda-forge, each in an environment of its own (CalculiX and ParaView for Linux, macOS and
Windows):

```bash
conda create -n aster -c conda-forge "code-aster=*=*nompi*"   # run_aster
conda create -n openfoam -c conda-forge openfoam               # OpenCFD's OpenFOAM
conda create -n calculix -c conda-forge calculix               # ccx
conda create -n paraview -c conda-forge paraview               # pvbatch, pvpython
```

`morphogen calculix` and `structures.solve_with_calculix` find `ccx` on the path, or the
program that `MORPHOGEN_CCX` names (e.g. `.../envs/calculix/bin/ccx`), and draw with
`pvbatch` or `pvpython` on the path, or the program that `MORPHOGEN_PARAVIEW` names; on a
server without a display, through `xvfb-run` when it is installed
([CalculiX and ParaView](interop.md#calculix-and-paraview)).

OpenSG (the Mechanics of Structure Genome, Purdue University), a Python program, runs the
structure genomes that `morphogen.io.opensg` writes (`morphogen opensg`). It needs Python
3.11 or newer and brings JAX, basix and mpi4py: install it with pip in a virtual
environment of its own, apart from morphoGen's, and name its program:

```bash
python3 -m venv ~/opensg && ~/opensg/bin/python -m pip install opensg   # opensg (2.4.0)
export MORPHOGEN_OPENSG=~/opensg/bin/opensg
```

`morphogen opensg run` finds `opensg` on the path, or the program that `MORPHOGEN_OPENSG`
names (or the words of a command, e.g. `conda run -n opensg opensg`).

`morphogen code-aster run` finds `run_aster` on the path, or the program that
`MORPHOGEN_RUN_ASTER` names (e.g. `.../envs/aster/bin/run_aster`); `morphogen openfoam
run` runs where OpenFOAM's environment is set (its solvers on the path), or sources first
the file that `MORPHOGEN_OPENFOAM` names: OpenFOAM's `etc/bashrc` of an installation of
OpenCFD or of the Foundation, or a file that activates the environment of conda-forge
(`eval "$(conda shell.bash hook)"` then `conda activate openfoam`). The package of
Debian and Ubuntu puts its solvers on the path, but they need the environment of its
`/usr/share/openfoam/etc/bashrc`, which morphoGen then sources by itself. With them, the
tests run the studies and cases with the programs themselves.

:::{warning}
The builds of OpenFOAM v2412 of conda-forge that were tried (`openfoam 2412 h946d6a9_1`
and `h9f65adc_0`) solve wrongly the creeping flows along x between walls normal to z:
through a slit of 8 voxels, 0.66 of the exact permeability, the velocity oscillating
from cell to cell. The flows along y and z, and along x between walls normal to y, are
right. The benchmark `flow` found it ([Benchmarks](benchmarks.md#the-references); the
details in the theory, §111), and `test_with_openfoam` checks it;
`benchmarks/openfoam_x_flow` of the repository is a case of OpenFOAM alone that shows
it. OpenFOAM v1912 of Ubuntu 24.04 solves these flows right:

```bash
sudo apt install openfoam     # morphoGen sources its /usr/share/openfoam/etc/bashrc
```

Its function objects cannot be read (OpenFOAM's issue 2481): `Allrun` then runs the
flow again without them, and the flow rate is read from the log of the source of a
periodic flow (`write_openfoam(..., velocity=U)`, the cases of the benchmark), from the
flux through the outlet written with the last time of a flow driven by a pressure drop;
the diffusion needs a version whose function objects work.
:::

**MFront behaviours.** MGIS and MFront are not on PyPI: install them from
conda-forge in morphoGen's environment, with a C++ compiler for the behaviours:

```bash
conda install -c conda-forge mgis mfront cxx-compiler
```

On Windows, MFront needs the C++ compiler of Visual Studio (its Build Tools); WSL with
Ubuntu and Miniforge is simpler, and is where morphoGen's MFront tests run.
`morphogen info` shows MGIS and the version of MFront found.

morphoGen works with TFEL 5.1 and 5.2 (MGIS 3.1 loads the behaviours that both compile).
It compiles the `.mfront` sources of the materials on first use and caches the libraries
in `~/.cache/morphogen/mfront` (or the folder that `MORPHOGEN_MFRONT_CACHE` names), by
source and by version of MFront: an update of TFEL compiles them again. With TFEL 5.2 or
later it compiles them in MFront's compatibility mode 5.2.0, so that their results do not
change with later versions of TFEL. conda-forge's TFEL 5.1.0 prints its compiler flags
with NUL bytes, which break MFront's makefiles: morphoGen then compiles with
`CXXFLAGS="-O2 -std=c++20"` unless `CXXFLAGS` is set; to compile the sources that
morphoGen exports for other codes by hand with that version, set it yourself. With TFEL
5.2 or later, `MORPHOGEN_MFRONT_CONFIGURATION` can name an MFront configuration file
(`mfront --configuration-file`: the compiler, its flags, the options of the interfaces),
which morphoGen passes to every compilation.

## Check the installation

```bash
morphogen info
```

shows the version of morphoGen, of Python and of its dependencies, the optional
components it finds (the mesher, OpenRadioss, the GPU, MGIS and MFront) and the models.
The first call of each kernel compiles it (a few seconds);
compiled code is cached. In a clone of the repository, `python -m pytest` runs the tests.

```bash
morphogen doctor                    # every program and package of this page
morphogen doctor calculix gmsh      # only these: exit status 1 when one is missing
```

lists every program and Python package of this page that morphoGen uses when it is
installed, found as the module that runs it finds it (the environment variable first,
then the path): for each one, what it serves, where it is and its version, or how to
install it. It also tells an environment variable that names nothing (a
`MORPHOGEN_CCX` left pointing to a removed environment) and a package that is installed
but does not load (gmsh without the GLU library of Linux). `--quick` only looks for them,
without running the programs or importing the packages, and `--json` writes the same for
other programs; `morphogen.doctor.check()` gives it to a script. None of them is
required: each one missing turns off only what it serves.
