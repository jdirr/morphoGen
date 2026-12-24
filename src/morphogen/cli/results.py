"""Results gathered: ``fit`` (the volume elements), ``db`` and ``ashby``."""

from __future__ import annotations

import json
from pathlib import Path


def db_options(p) -> None:
    p.add_argument(
        "action",
        choices=("add", "list", "keys", "export", "remove"),
        help="add run directories, list the runs, list the keys of the records, export "
        "the records (CSV), remove runs",
    )
    p.add_argument("items", nargs="*", help="run directories (add) or run ids (remove)")
    p.add_argument("--db", default="morphogen.db", help="database file (default morphogen.db)")
    p.add_argument("--name", help="name of the runs added (default: outputs.name)")
    p.add_argument(
        "--where",
        nargs="+",
        help="conditions on the records, e.g. 'model.type == gyroid' 'solid_fraction < 0.3'",
    )
    p.add_argument("-o", "--output", help="output file of export (.csv)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_db)


def cmd_db(args) -> int:
    from morphogen.results import ResultsDatabase, write_records

    with ResultsDatabase(args.db) as db:
        if args.action == "add":
            for directory in args.items:
                n = db.add_run(directory, name=args.name)
                print(f"{directory}: {n} records added to {args.db}")
            return 0
        if args.action == "remove":
            for run in args.items:
                if not db.remove(run):
                    raise ValueError(f"no run {run!r} in {args.db}")
            return 0
        records = db.records(args.where or [])
        if args.action == "export":
            if not args.output:
                raise ValueError("export: give the output file (-o results.csv)")
            write_records(records, args.output)
            print(f"{len(records)} records written to {args.output}")
            return 0
        if args.action == "keys":
            keys = db.keys(args.where or [])
            if args.json:
                print(json.dumps(keys, indent=2))
            else:
                for k, v in keys.items():
                    kind = "number" if v["numeric"] else "text"
                    print(f"{k:60s} {v['count']:7d}  {kind}")
            return 0
        held = {r["run"] for r in records}
        runs = [r for r in db.runs() if not args.where or r["id"] in held]
        if args.json:
            print(json.dumps({"runs": runs, "records": len(records)}, indent=2))
            return 0
        for r in runs:
            line = f"{r['id']:4d}  {r['name']:24s} {r['records']:6d} records  {r['added']}"
            print(f"{line}  {r['path']}")
        print(f"{len(records)} records" + (" match the conditions" if args.where else ""))
    return 0


def ashby_options(p) -> None:
    p.add_argument("-o", "--output", default="ashby.png", help="chart file (.png, .svg, .pdf)")
    p.add_argument("--db", default="morphogen.db", help="database file (default morphogen.db)")
    p.add_argument("--x", help="key of the x axis (default solid_fraction)")
    p.add_argument("--y", help="key of the y axis (default: a relative modulus)")
    p.add_argument("--by", default="model.type", help="key of the families ('none': one)")
    p.add_argument("--groups", nargs="+", help="families shown first (three in colour)")
    p.add_argument("--where", nargs="+", help="conditions on the records (see 'db')")
    p.add_argument("--linear", action="store_true", help="linear axes (default logarithmic)")
    p.add_argument(
        "--guides", nargs="*", type=float, help="exponents n of the lines y = x^n (default 1 2)"
    )
    p.add_argument("--theme", choices=("light", "dark"), default="light", help="colours")
    p.add_argument("--title", help="title of the chart")
    p.add_argument("--table", help="also write the points as a table (.csv)")
    p.set_defaults(func=cmd_ashby)


def cmd_ashby(args) -> int:
    from morphogen.results import ResultsDatabase, ashby_chart, ashby_points, write_records

    with ResultsDatabase(args.db) as db:
        records = db.records(args.where or [])
    if not records:
        raise ValueError("no record (add runs with 'morphogen db add', or relax --where)")
    by = None if args.by in ("", "none") else args.by
    path = ashby_chart(
        records,
        args.output,
        args.x,
        args.y,
        by,
        log=not args.linear,
        guides=args.guides,
        groups=args.groups,
        theme=args.theme,
        title=args.title,
    )
    data = ashby_points(records, args.x, args.y, by, log=not args.linear, groups=args.groups)
    if args.table:
        keys = ["run_name", "realization", *([by] if by else []), data["x"], data["y"]]
        write_records(records, args.table, keys)
    shown = sum(len(g["points"]) for g in data["groups"])
    print(f"{path}: {shown} of {len(records)} records, {data['y']} against {data['x']}")
    return 0


def fit_options(p) -> None:
    p.add_argument("results", nargs="+", help="results CSV files or directories (results*.csv)")
    p.add_argument("--property", nargs="+", help="columns, or measures, to analyse (default: all)")
    p.add_argument("--volume-column", default="volume", help="column holding the sample volume")
    p.add_argument("--eps", nargs="+", type=float, default=[0.01, 0.05], help="relative errors")
    p.add_argument("--n", nargs="+", type=int, default=[1, 10], help="numbers of realizations")
    p.add_argument("--gamma", type=float, help="impose the scaling exponent")
    p.add_argument("--min-volume", type=float, help="smallest volume used in the fit")
    p.add_argument("--max-volume", type=float, help="largest volume used in the fit")
    p.add_argument(
        "--group-by", help="column splitting the rows into series (e.g. a boundary condition)"
    )
    p.add_argument(
        "--bootstrap", type=int, default=1000, help="bootstrap replicates (0: no intervals)"
    )
    p.add_argument(
        "--weights",
        choices=("none", "n"),
        default="none",
        help="weights of the sizes in the fit ('n': (n - 1) / 2)",
    )
    p.add_argument("-o", "--output", help="directory for rve_report.json/.md/.tex and figures")
    p.set_defaults(func=cmd_fit)


def cmd_fit(args) -> int:
    from morphogen import pipeline
    from morphogen.config import RVESpec
    from morphogen.rve import report as rve_report

    rows = pipeline.collect_results(args.results)
    fe_rows = pipeline.collect_homogenization(args.results)
    # (the column of the volumes is named "volume" below, wherever it is asked for)
    group_by, *properties = (
        "volume" if name == args.volume_column else name
        for name in (args.group_by, *(args.property or ()))
    )
    if args.volume_column != "volume":
        for row in rows + fe_rows:
            if args.volume_column not in row:
                raise ValueError(f"no column {args.volume_column!r} in the results")
            row["volume"] = row.pop(args.volume_column)
    if args.bootstrap < 0:
        raise ValueError("--bootstrap: a non-negative number of replicates")
    spec = RVESpec(
        relative_errors=args.eps,
        n_realizations=args.n,
        gamma=args.gamma,
        min_volume=args.min_volume,
        max_volume=args.max_volume,
        bootstrap=args.bootstrap,
        weights=args.weights,
    )
    report = pipeline.build_report(
        rows, spec, properties or None, fe_rows=fe_rows or None, group_by=group_by
    )
    if args.output:
        files = rve_report.write(report, Path(args.output))
        print(f"report written to {args.output} ({', '.join(f.name for f in files)})")
    print(rve_report.markdown(report))
    return 0
