"""``morphogen benchmark``: the benchmarks open to other codes."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def benchmark_options(p) -> None:
    actions = p.add_subparsers(dest="action", required=True)
    action = actions.add_parser("list", help="the benchmarks, their cases and quantities")
    action.add_argument("--json", action="store_true", help="JSON output")
    action.set_defaults(func=cmd_benchmark)
    names = ("spheres", "lattices", "flow")
    for name, text in (("show", "the protocol of a benchmark (Markdown), or its definitions "
                                "(--json)"),
                       ("template", "the results file of a benchmark, to fill in"),
                       ("inputs", "the inputs of a benchmark for any code: definitions, "
                                  "protocol, template, shapes, images, meshes"),
                       ("solve", "morphoGen's results of a benchmark, as a results "
                                 "file")):  # fmt: skip
        action = actions.add_parser(name, help=text)
        action.add_argument("name", choices=names, help="the benchmark")
        if name in ("inputs", "solve"):
            action.add_argument("--case", nargs="+", help="some of its cases (default: all)")
        if name == "inputs":
            action.add_argument("-o", "--output", required=True, help="the directory")
            action.add_argument("--voxels", type=int, nargs="+",
                                help="images of these numbers of voxels along an "
                                     "edge")  # fmt: skip
            action.add_argument("--image-format", nargs="+", default=["vti", "npy"],
                                choices=("vti", "npy", "raw"),
                                help="formats of the images")  # fmt: skip
            action.add_argument("--mesh-size", type=float,
                                help="periodic conforming meshes of this element size")  # fmt: skip
            action.add_argument("--mesh-format", nargs="+", default=["msh", "inp"],
                                choices=("msh", "inp", "vtu"),
                                help="formats of the meshes")  # fmt: skip
            action.add_argument("--code-aster", action="store_true",
                                help="the studies of Code_Aster of the meshes (spheres, "
                                     "lattices)")  # fmt: skip
            action.add_argument(
                "--openfoam",
                action="store_true",
                help="the cases of OpenFOAM of the largest images (flow)",
            )
        if name == "solve":
            action.add_argument("--method", choices=("fe", "fft", "lbm"),
                                help="finite elements (default), FFT (spheres, lattices) or "
                                     "lattice Boltzmann (flow)")  # fmt: skip
            action.add_argument(
                "--resolution", type=float, help="the element size (fe) or the voxels along an edge"
            )
            action.add_argument(
                "--quick",
                action="store_true",
                help="coarse resolutions: a check in seconds or minutes",
            )
            action.add_argument("-o", "--output", help="the results file (YAML)")
        if name == "template":
            action.add_argument("-o", "--output", help="the file (default: printed)")
        if name in ("show", "inputs", "solve"):
            action.add_argument("--json", action="store_true", help="JSON output")
        action.set_defaults(func=cmd_benchmark)
    for name, text in (("check", "a results file against the references (exit status 1 if "
                                 "a value is out of its tolerance)"),
                       ("compare", "several results files of a benchmark side by "
                                   "side")):  # fmt: skip
        action = actions.add_parser(name, help=text)
        if name == "check":
            action.add_argument("results", help="the results file (YAML)")
        else:
            action.add_argument("results", nargs="+", help="the results files (YAML)")
        action.add_argument("--markdown", action="store_true", help="a Markdown table")
        action.add_argument("--json", action="store_true", help="JSON output")
        action.set_defaults(func=cmd_benchmark)


def cmd_benchmark(args) -> int:
    """The benchmarks open to other codes: their list, protocols and templates, their
    inputs, morphoGen's solutions, and the check and comparison of results files."""
    from morphogen import benchmarks as bm

    action = args.action
    if action == "list":
        rows = []
        for bench in bm.benchmarks().values():
            for case in bench.cases:
                rows.append({"benchmark": bench.name, "case": case.name, "title": case.title,
                             "quantities": " ".join(q.name for q in case.quantities)})  # fmt: skip
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(bm.format_rows(rows))
        return 0
    if action == "show":
        bench = bm.benchmark(args.name)
        print(json.dumps(bench.describe(), indent=2) if args.json else bm.protocol(bench.name))
        return 0
    if action == "template":
        text = bm.template_text(args.name)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
            print(f"the results file of {args.name} to fill in: {args.output}")
        else:
            print(text, end="")
        return 0
    if action == "inputs":
        written = bm.write_inputs(
            args.name,
            args.output,
            cases=args.case,
            voxels=args.voxels or (),
            mesh_size=args.mesh_size,
            image_formats=args.image_format,
            mesh_formats=args.mesh_format,
            code_aster=args.code_aster,
            openfoam=args.openfoam,
        )
        if args.json:
            print(json.dumps([str(w) for w in written], indent=2))
        else:
            print(f"{len(written)} files of the benchmark {args.name} in {args.output}: "
                  "README.md (the protocol), results_template.yaml (to fill in)")  # fmt: skip
        return 0
    if action == "solve":

        def progress(case, res) -> None:
            if not args.json:
                print(f"{case}: {res['discretization']}, {res['time_s']} s", file=sys.stderr)

        doc = bm.document(args.name, cases=args.case, method=args.method,
                          resolution=args.resolution, quick=args.quick,
                          progress=progress)  # fmt: skip
        if args.output:
            bm.write_results(args.output, doc)
        if args.json:
            print(json.dumps(doc, indent=2))
        else:
            rows = bm.check(doc)
            print(bm.format_rows(rows))
            if args.output:
                print(f"the results in {args.output}")
        return 0
    if action == "check":
        rows = bm.check(args.results)
        counts = bm.summary(rows)
        if args.json:
            print(json.dumps({"rows": rows, "summary": counts}, indent=2))
        else:
            print(bm.format_rows(rows, markdown=args.markdown))
            print(", ".join(f"{n} {status}" for status, n in sorted(counts.items())))
        return 1 if counts.get("fail") else 0
    rows = bm.compare(args.results)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(bm.format_rows(rows, markdown=args.markdown))
    return 0
