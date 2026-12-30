# The benchmarks of morphoGen

Three benchmarks compare the codes that compute the apparent properties of periodic
cells (`spheres`, `lattices`, `flow`). A fourth, `descriptors`, compares what the numbers
measured on an image say of its structure. Their definitions, protocols and references and
the results received are described on the page
[Benchmarks shared with other codes](https://jdirr.github.io/morphoGen/benchmarks.html)
(`docs/benchmarks.md`). The definitions themselves are in the package,
`src/morphogen/benchmarks/`, so that `pip install morphogen` brings them with the
command that checks results files:

```bash
morphogen benchmark list                      # the benchmarks, their cases and quantities
morphogen benchmark inputs flow -o flow/      # the inputs of a benchmark for any code
morphogen benchmark check flow/results_template.yaml   # a results file against the references
morphogen benchmark score volumes=numbers.csv -o mine.yaml   # the scores of a descriptor
```

This folder holds:

| | |
|---|---|
| `results/<benchmark>/<code>.yaml` | the results files received, one per code (and method); the tests of morphoGen read and check each |
| `compute_references.py` | the series of morphoGen's solutions, Code_Aster's and OpenFOAM's, their extrapolations, the references (`src/morphogen/benchmarks/references.yaml`), morphoGen's results files and the tables of the page |
| `convergence.jsonl` | the solutions of the series, a line of JSON each |
| `convergence.md` | the series, their extrapolations and the checks of the references against the other methods, codes, Rayleigh's formula and the drag of cubic arrays in the literature (`compute_references.py literature`) |
| `generate_packing.py` | the random packing of 50 spheres, as it was made (`--check` compares it with the frozen file) |
| `generate_descriptors.py` | the images of the benchmark `descriptors`: the draws, the sums and the conductivities of its table (`src/morphogen/benchmarks/descriptors.csv`), written or checked (`--check`) |
| `make_figures.py` | the pictures of the page: the geometries, the structures and the scores of the benchmark `descriptors` |
| `openfoam_x_flow/` | a case of OpenFOAM alone, a flow along x between walls normal to z, that the v2412 builds of conda-forge solve wrongly (its README) |

The results files of morphoGen's own descriptors are written by
`morphogen benchmark solve descriptors --processes 4 -o results/descriptors`. After any change
of the results files, `python benchmarks/compute_references.py page` writes the tables of the
page again, and `python benchmarks/make_figures.py scores` its figure of the scores.

To send results, add your file to `results/<benchmark>/` in a pull request, or open an
issue with the template *Benchmark results* and the file attached. A results file is
first checked with `morphogen benchmark check <file>`; values out of their tolerance are
welcome too, with what the code did: they are what a benchmark is for. For a descriptor, join
the tables of its numbers: they give the scores again.
