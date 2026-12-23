"""Behaviours of materials: ``behaviour``, ``zmat``, ``mfront`` and ``learn``."""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable, write_yaml
from morphogen.cli.samples import material_arguments, material_spec

log = logging.getLogger("morphogen")


def mfront_options(p) -> None:
    material_arguments(p)
    p.add_argument("--kinematics", choices=("small", "finite"), default="small",
                   help="finite: Hencky elasticity and von Mises plasticity in the "
                   "logarithmic strain space, crystals by morphoGen's kernel")  # fmt: skip
    p.add_argument("--name", help="stem of the behaviours (default: that of --materials)")
    p.add_argument("-o", "--output", help="directory of the sources (default: here)")
    p.set_defaults(func=cmd_mfront)


def cmd_mfront(args) -> int:
    from morphogen.homogenization import materials_from_config
    from morphogen.io.mfront import identifier, write_mfront

    materials = materials_from_config(material_spec(args))
    stem = identifier(args.name or (Path(args.materials).stem if args.materials else "material"))
    directory = Path(args.output or ".")
    written = []
    for p, m in sorted(materials.items()):
        # the nonlinear materials; in finite strains, the elastic ones too (Hencky)
        if m.void or m.mfront is not None or not (m.nonlinear or args.kinematics == "finite"):
            continue
        target = directory / f"{stem}Phase{p}.mfront"
        written.append(write_mfront(m, target, kinematics=args.kinematics))
        print(f"phase {p}: {target}")
    if not written:
        raise ValueError("no material to write (plasticity, porous_plasticity, "
                         "crystal_plasticity, learned; in finite strains, elasticity)")  # fmt: skip
    names = " ".join(p.name for p in written)
    print(f"compile: cd {directory} && mfront --obuild --interface=INTERFACE {names}")
    print("  (INTERFACE: generic for MGIS and morphoGen, umat for AMITEX_FFTP and Cast3M, "
          "abaqus, aster...)")  # fmt: skip
    return 0


def learn_options(p) -> None:
    p.add_argument("config", help="configuration file (a 'learning' section, or its keys)")
    p.add_argument("-o", "--output", help="file of the model (.npz; overrides output)")
    p.add_argument("--data", help="also save the data (.npz; overrides save_data)")
    p.add_argument("--model", choices=["feedforward", "potential", "recurrent", "standard"],
                   help="kind of model (overrides model.kind)")  # fmt: skip
    p.add_argument("--epochs", type=int, help="epochs of the training")
    p.add_argument("--paths", type=int, help="random paths of the data")
    p.add_argument("--seed", type=int, help="seed of the paths, of the model and of the training")
    p.add_argument("--threads", type=int, help="number of threads")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_learn)


def cmd_learn(args) -> int:
    """A behaviour learned from data (:mod:`morphogen.learning`) of a configuration file:
    the data, the training, the errors, the file of the model."""
    from morphogen import settings
    from morphogen.config import read_config_file
    from morphogen.config._checks import _check_keys, _mapping, _threads
    from morphogen.config._files import _check_kind
    from morphogen.learning import learn

    path = Path(args.config)
    loaded = read_config_file(path)
    cfg = _mapping("learning", loaded.get("learning", loaded))
    model = cfg.get("model")
    if not isinstance(model, dict) or "type" in model:  # the model learned has a kind, no type
        _check_kind(loaded, "learning")
    beside = {"threads", "version"}  # the keys of the file, beside its section or among its keys
    if "learning" in loaded:
        _check_keys("configuration", loaded, {"learning", *beside})
    else:
        cfg = {key: value for key, value in cfg.items() if key not in beside}
    threads = _threads(loaded) if args.threads is None else args.threads
    if threads is not None:
        settings.set_num_threads(threads)
    # the files of the command line from the current directory, those of the file from it
    for key, value in (("output", args.output), ("save_data", args.data)):
        if value is not None:
            cfg[key] = str(Path(value).resolve())
    if cfg.get("output") is None:
        cfg["output"] = f"{path.stem}.npz"
    overrides = (("model", "kind", args.model), ("training", "epochs", args.epochs),
                 ("data", "paths", args.paths), ("data", "seed", args.seed),
                 ("model", "seed", args.seed), ("training", "seed", args.seed))  # fmt: skip
    for section, key, value in overrides:
        if value is not None:
            cfg[section] = {**_mapping(f"learning.{section}", cfg.get(section) or {}), key: value}

    def progress(epoch, train_loss, validation_loss):
        if epoch % 10 == 0:
            log.info("epoch %d: loss %.4g, validation %.4g", epoch, train_loss, validation_loss)

    _, out = learn(cfg, base=path.parent, callback=progress)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    t, v = out["training"], out["validation"]
    print(
        f"{out['model']} model, {out['paths']} paths of {out['points']} points: {t['epochs']} "
        f"epochs ({t['time_s']:.1f} s), the best {t['best_epoch']}; validation paths: relative "
        f"error {v['relative']:.4f} (mean {v['mean']:.4f}, max {v['max']:.4f})"
    )
    if "test" in out:  # held out of the training and of its early stopping
        e = out["test"]
        print(
            f"test paths: relative error {e['relative']:.4f} (mean {e['mean']:.4f}, max "
            f"{e['max']:.4f})"
        )
    if "band" in out:
        b = out["band"]
        widths = ", ".join(f"{w:.4g}" for w in b["halfwidths"])
        covered = (
            f"; it holds over {b['coverage']:.3f} of the test paths" if "coverage" in b else ""
        )
        print(
            f"conformal band at the level {b['level']} ({b['n']} calibration paths): ± "
            f"[{widths}]{covered}"
        )
    c = out["cost"]
    pays = (
        f"pays off beyond {c['break_even']:.1f} new paths"
        if np.isfinite(c["break_even"])
        else "never pays off"
    )
    print(
        f"cost: {c['solve']:.3g} s per path solved, {c['train']:.3g} s of training, "
        f"{c['infer']:.3g} s per path predicted: the model {pays}"
    )
    for name, row in out.get("tests", {}).items():
        failed = f" (failed: {row['failed']})" if "failed" in row else ""
        print(
            f"path {name}: stress gap {row['stress']:.4f}, strain gap {row['strain']:.4f}{failed}"
        )
    print(f"model: {out['output']}")
    if "save_data" in out:
        print(f"data: {out['save_data']}")
    return 0


def _behaviour_law(text: str):
    """A behaviour of bricks from the command line: a configuration file (the bricks, or a
    material with ``bricks``) or a rheological formula."""
    from morphogen.behaviours import Behaviour
    from morphogen.config import SUFFIXES, read_config_file

    path = Path(text)
    if path.is_file():
        if path.suffix.lower() not in SUFFIXES:
            raise ValueError(f"{path.name}: a configuration file (.yaml, .json, .toml) of bricks")
        spec = read_config_file(path)
        for key in ("bricks", "behaviour", "law"):
            if isinstance(spec, dict) and key in spec:
                spec = spec[key]
        return Behaviour.from_config(spec)
    return Behaviour.from_formula(text)


def _behaviour_tests(items, args) -> list:
    """The tests of ``morphogen behaviour fit|discover``: data files (the options of the
    command read them) or configuration files listing tests."""
    from morphogen.behaviours import Experiment
    from morphogen.config import SUFFIXES
    from morphogen.config._files import _file_content

    out = []
    for item in items:
        path = Path(item)
        if path.suffix.lower() in SUFFIXES:
            spec = _file_content(path)  # a mapping, or the list of the tests
            specs = spec.get("experiments", spec.get("tests")) if isinstance(spec, dict) else spec
            for one in specs if isinstance(specs, list) else [specs]:
                if isinstance(one, dict) and "file" in one:
                    one = {**one, "file": str(path.parent / one["file"])}
                out.append(Experiment.from_config(one))
            continue
        out.append(Experiment.from_csv(
            path, control=args.control, kind=args.kind, rate=args.rate,
            component=args.component, scale_strain=args.scale_strain,
            scale_stress=args.scale_stress))  # fmt: skip
    if not out:
        raise ValueError("behaviour: give the data of the tests (CSV files, or a YAML list)")
    return out


def _standard_test(text: str):
    """``tension:strain=0.05,rate=1e-3`` (the functions of morphogen.behaviours.experiments)."""
    from morphogen.behaviours import Experiment

    kind, _, rest = text.partition(":")
    options = {}
    for item in filter(None, (t.strip() for t in rest.split(","))):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--test {text!r}: options as key=value")
        try:
            options[key.strip()] = (
                int(value) if value.strip().lstrip("+-").isdigit() else float(value)
            )
        except ValueError:
            options[key.strip()] = value.strip()
    return Experiment.from_config({kind.strip(): options})


def behaviour_options(p) -> None:
    p.description = (
        "Behaviours of bricks (morphogen.behaviours). A behaviour is a "
        "configuration file (its bricks) or a rheological formula "
        'such as "spring(200e3) - (slider(250) | spring(2e3))". Examples: '
        "'morphogen behaviour show law.yaml'; 'morphogen behaviour run law.yaml --test "
        "tension:strain=0.05,rate=1e-3 --test creep:stress=300,duration=1e4 -o out'; "
        "'morphogen behaviour fit law.yaml test1.csv test2.csv --free R0,Q1,b1 -o fit' "
        "(--method evolution: a global search); "
        "'morphogen behaviour discover test1.csv test2.csv -o found'; 'morphogen behaviour "
        "export law.yaml -o law.svg' (.yaml, .json, .svg)."
    )
    p.add_argument("action", choices=("show", "run", "fit", "discover", "export"),
                   help="show the bricks, run tests, fit the parameters, discover the bricks, "
                   "export")  # fmt: skip
    p.add_argument("items", nargs="*",
                   help="the behaviour (show, run, fit, export), then the data of the tests "
                   "(CSV files, or a YAML list of tests)")  # fmt: skip
    p.add_argument("--test", action="append",
                   help="run: a standard test, e.g. tension:strain=0.05,rate=1e-3, cyclic:"
                   "amplitude=0.01,cycles=3, creep:stress=100,duration=1e4, relaxation:"
                   "strain=0.01,duration=1e3 (repeatable)")  # fmt: skip
    p.add_argument("--free", help="fit: the parameters identified, e.g. R0,Q1,b1 (default all "
                   "but Poisson's ratios)")  # fmt: skip
    p.add_argument("--moves", help="discover: the bricks that may be added, among plasticity, "
                   "linear, voce, armstrong_frederick, prager, norton, creep, dashpot, "
                   "kelvin")  # fmt: skip
    p.add_argument("--criterion", default="bic", choices=("bic", "aic", "aicc"),
                   help="discover: the information criterion (default bic)")  # fmt: skip
    p.add_argument("--method", default="trust_region",
                   choices=("trust_region", "nelder_mead", "evolution"),
                   help="fit: the optimizer, the trust region (default: Levenberg-Marquardt "
                   "within bounds), the simplex of Nelder and Mead, or the differential "
                   "evolution (a global search) polished by the trust region")  # fmt: skip
    p.add_argument("--max-evaluations", type=int,
                   help="fit: the evaluations of the gap (default 100; 200 per parameter for "
                   "the simplex, 500 for the evolution)")  # fmt: skip
    p.add_argument("--control", choices=("strain", "stress"),
                   help="data files: the variable that drives the tests (default: the strain "
                   "when both are given)")  # fmt: skip
    p.add_argument("--kind", choices=("tension", "cyclic", "creep", "relaxation", "history"),
                   help="data files: the kind of tests")  # fmt: skip
    p.add_argument("--rate", type=float,
                   help="data files without times: the strain rate of the tests")  # fmt: skip
    p.add_argument("--component", default="11", help="data files: the component (default 11)")
    p.add_argument("--scale-strain", type=float, default=1.0,
                   help="data files: factor of the strains (0.01 for percents)")  # fmt: skip
    p.add_argument("--scale-stress", type=float, default=1.0,
                   help="data files: factor of the stresses")  # fmt: skip
    p.add_argument("-o", "--output", help="output folder (export: the file written)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_behaviour)


def cmd_behaviour(args) -> int:
    """Behaviours of bricks: describe, simulate, identify on data, search the bricks, export
    (``morphogen behaviour show|run|fit|discover|export``)."""
    from morphogen.behaviours import calibration as cb
    from morphogen.behaviours import experiments as ex
    from morphogen.behaviours import rheology as rh

    out_dir = Path(args.output) if args.output else None
    if args.action in ("show", "run", "fit", "export") and not args.items:
        raise ValueError(f"behaviour {args.action}: give the behaviour (a file or a formula)")
    if args.action == "show":
        law = _behaviour_law(args.items[0])
        exact = rh.exact_formula(law)
        summary = {
            "description": law.describe(),
            "parameters": law.parameters(),
            "formula": exact or rh.formula(rh.network(law)),
            "formula_exact": exact is not None,  # else a skeleton of the behaviour
            "configuration": law.to_config(),
        }
        if args.json:
            print(json.dumps(to_jsonable(summary), indent=2))
        else:
            print("\n".join(summary["description"]))
            what = "rheological formula:" if exact else "rheological skeleton:"
            print(what, summary["formula"])
            print("parameters:", ", ".join(f"{k} = {v:g}" for k, v in law.parameters().items()))
        return 0
    if args.action == "export":
        law = _behaviour_law(args.items[0])
        if not args.output:
            raise ValueError("behaviour export: -o file (.yaml, .json, .svg)")
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()
        if suffix in (".yaml", ".yml"):
            target.write_text(write_yaml(to_jsonable({"bricks": law.to_config()})),
                              encoding="utf-8")  # fmt: skip
        elif suffix == ".json":
            target.write_text(json.dumps(to_jsonable({"bricks": law.to_config()}), indent=2),
                              encoding="utf-8")  # fmt: skip
        elif suffix == ".svg":
            target.write_text(rh.svg(law, title=law.name), encoding="utf-8")
        else:
            raise ValueError(f"behaviour export: {target.name}: .yaml, .json or .svg")
        print(f"written {target}")
        return 0
    if args.action == "run":
        law = _behaviour_law(args.items[0])
        tests = [_standard_test(t) for t in (args.test or ["tension"])]
        tests += _behaviour_tests(args.items[1:], args) if args.items[1:] else []
        responses = [t.run(law) for t in tests]
        rows = []
        for r in responses:
            last = r.rows()[-1]
            rows.append({"test": r.experiment.label(), "failed": r.failed, **last})
            if r.failed:  # the step that failed, in the points of the test
                rows[-1]["failed_at"] = float(
                    r.experiment.times[(r.status - 1) // r.experiment.steps]
                )
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                _write_rows(out_dir / f"{_slug(r.experiment.label())}.csv", r.rows())
        if out_dir is not None:
            ex.plot_responses(responses, out_dir / "responses.png", title=law.name)
        if args.json:
            print(json.dumps(to_jsonable(rows), indent=2))
        else:
            for row in rows:
                flag = (f" (failed after t = {row['failed_at']:.6g}: a stress beyond the "
                        "strength of the behaviour?)" if row["failed"] else "")  # fmt: skip
                print(f"{row['test']}{flag}: at t = {row['time']:.6g}, strain {row['strain']:.6g}"
                      f", stress {row['stress']:.6g}, p {row['p']:.6g}")  # fmt: skip
        return 0
    if args.action == "fit":
        law = _behaviour_law(args.items[0])
        tests = _behaviour_tests(args.items[1:], args)
        free = [f.strip() for f in args.free.split(",")] if args.free else None
        result = cb.calibrate(law, tests, free, method=args.method,
                              max_evaluations=args.max_evaluations)  # fmt: skip
        summary, best, title = result.summary(), result, "calibration"
        text = result.table()
    elif args.action == "discover":
        tests = _behaviour_tests(args.items, args)
        moves = [m.strip() for m in args.moves.split(",")] if args.moves else None
        progress = print if args.verbose else None
        found = cb.discover(tests, moves=moves, criterion=args.criterion, callback=progress)
        summary, best, title = found.summary(), found.best, "discovery"
        text = found.table() + "\n\n" + cb.structure(found.law) + "\n" + found.best.table()
    else:  # pragma: no cover (argparse checks the choices)
        raise ValueError(f"behaviour: unknown action {args.action!r}")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "law.yaml").write_text(
            write_yaml(to_jsonable({"bricks": best.law.to_config()})), encoding="utf-8"
        )
        (out_dir / f"{title}.json").write_text(json.dumps(to_jsonable(summary), indent=2),
                                               encoding="utf-8")  # fmt: skip
        cb.plot(best, out_dir / f"{title}.png", title=cb.structure(best.law))
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
    else:
        print(text)
        print("\n".join(best.law.describe()))
        if out_dir is not None:
            print(f"written {out_dir / 'law.yaml'}, {title}.json and {title}.png")
    return 0


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text).strip("_") or "test"


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def zmat_options(p) -> None:
    p.add_argument("file", nargs="?", help="material file of Z-mat (***behavior gen_evp ...)")
    p.add_argument("--behaviour", type=int, default=0, help="index of the behaviour in the file")
    p.add_argument("-o", "--output", help="folder for the MFront source (when one is needed)")
    p.add_argument("--coverage", action="store_true", help="the coverage of Z-mat (Markdown)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_zmat)


def cmd_zmat(args) -> int:
    """How morphoGen reads a material file of Z-mat, or what of Z-mat it covers."""
    from morphogen.homogenization import zmat

    if args.coverage:
        sys.stdout.write(zmat.coverage_markdown())
        return 0
    if not args.file:
        raise ValueError("zmat: give a material file of Z-mat (or --coverage)")
    out = zmat.describe(Path(args.file), args.behaviour)
    if args.output and out["translation"] == "mfront":
        stem = zmat.mfront_name(Path(args.file).stem)
        b = zmat.read_zmat(Path(args.file))[args.behaviour]
        target = Path(args.output) / f"{stem}.mfront"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(zmat.zmat_mfront_source(b, stem), encoding="utf-8")
        out["written"] = str(target)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
    elif out["translation"] == "native":
        print("morphoGen's kernels (finite elements, FFT, GPU); the material of a configuration:")
        for note in out.get("notes", []):
            print(f"  note: {note}")
        print(write_yaml(to_jsonable(out["material"])).rstrip())
    elif out["translation"] == "bricks":
        print(f"the bricks of morphogen.behaviours ({out['reason']}), integrated by their "
              "compiled kernels; the material of a configuration:")  # fmt: skip
        print(write_yaml(to_jsonable(out["material"])).rstrip())
    else:
        print(f"an MFront behaviour ({out['reason']}): MFront compiles it, MGIS integrates it;")
        print(out.get("written") or out["source"])
    return 0
