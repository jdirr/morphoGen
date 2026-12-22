"""Runs of a configuration file: ``run``, split in tasks (``submit``, ``status``, ``merge``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

#: Environment variables holding the index of a task of a job array, and their origin.
ARRAY_INDEX = (
    ("SLURM_ARRAY_TASK_ID", 0),
    ("PBS_ARRAY_INDEX", 0),
    ("PBS_ARRAYID", 0),
    ("SGE_TASK_ID", 1),
    ("OAR_ARRAY_INDEX", 1),
    ("LSB_JOBINDEX", 1),
)


def _task_id(value: str) -> int:
    """``--task-id``: an index, or ``auto`` (from the job array of the scheduler)."""
    if value != "auto":
        return int(value)
    for name, origin in ARRAY_INDEX:
        if os.environ.get(name, "").strip().isdigit():
            return int(os.environ[name]) - origin
    raise ValueError("--task-id auto: no job array index in the environment")


def run_options(p) -> None:
    p.add_argument("config", help="configuration file (.yaml, .json or .toml)")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="base seed (overrides the configuration)")
    p.add_argument(
        "--task-id",
        default="0",
        help="index of this task when the run is split (e.g. $SLURM_ARRAY_TASK_ID), or "
        "'auto': the index of the job array of the scheduler",
    )
    p.add_argument("--n-tasks", type=int, default=1, help="number of tasks of a split run")
    p.add_argument("-j", "--jobs", type=int, default=1, help="processes running the realizations")
    p.add_argument(
        "--threads", type=int, help="number of threads (shared by the processes; default all)"
    )
    p.add_argument(
        "--resume", action="store_true", help="skip the realizations already done (records)"
    )
    p.add_argument(
        "--mpi", action="store_true", help="one task per MPI rank (mpirun ...; needs mpi4py)"
    )
    p.add_argument("-q", "--quiet", action="store_true", help="do not print the RVE report")
    p.add_argument("--db", help="add the run to this database of results (outputs.database)")
    p.set_defaults(func=cmd_run)


def cmd_run(args) -> int:
    from morphogen import pipeline
    from morphogen.config import load_config

    cfg = load_config(args.config)
    if args.output is not None:
        cfg.outputs.directory = Path(args.output)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.threads is not None:
        cfg.threads = args.threads
    if args.db is not None:
        cfg.outputs.database = Path(args.db)
    if args.mpi:
        from morphogen import parallel

        outdir = parallel.run_mpi(cfg, jobs=args.jobs, resume=args.resume)
    else:
        outdir = pipeline.run(
            cfg,
            task_id=_task_id(args.task_id),
            n_tasks=args.n_tasks,
            jobs=args.jobs,
            resume=args.resume,
        )
    print(f"results written to {outdir}")
    report = outdir / "rve_report.md"
    if report.exists() and not args.quiet:
        print(report.read_text(encoding="utf-8"))
    return 0


def merge_options(p) -> None:
    p.add_argument("directory", help="output directory of the run")
    p.add_argument("--no-report", action="store_true", help="do not write the RVE report")
    p.add_argument("-q", "--quiet", action="store_true", help="do not print the RVE report")
    p.set_defaults(func=cmd_merge)


def cmd_merge(args) -> int:
    from morphogen import parallel

    outdir = parallel.merge(args.directory, report=not args.no_report)
    print(f"results merged in {outdir}")
    report = Path(outdir) / "rve_report.md"
    if report.exists() and not args.quiet and not args.no_report:
        print(report.read_text(encoding="utf-8"))
    return 0


def status_options(p) -> None:
    p.add_argument("directory", help="output directory of the run")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_status)


def cmd_status(args) -> int:
    from morphogen import parallel

    info = parallel.status(args.directory)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    print(f"{info['directory']}: {info['done']} of {info['expected']} realizations done")
    if info["done"]:
        print(f"mean time per realization: {info['mean_time_s']:.2f} s")
    if info["missing"]:
        shown = ", ".join(info["missing"][:5]) + (" ..." if len(info["missing"]) > 5 else "")
        print(f"missing: {shown}")
    print("merged" if info["merged"] else "not merged yet (morphogen merge <directory>)")
    return 0 if not info["missing"] else 1


def submit_options(p) -> None:
    p.add_argument("config", help="configuration file (.yaml, .json or .toml)")
    p.add_argument(
        "--scheduler",
        required=True,
        choices=("slurm", "pbs", "torque", "sge", "oar", "lsf"),
        help="batch scheduler",
    )
    p.add_argument("--tasks", type=int, required=True, help="number of tasks of the array")
    p.add_argument("-j", "--jobs", type=int, default=1, help="processes per task")
    p.add_argument("--threads", type=int, default=1, help="threads per process")
    p.add_argument("--time", default="01:00:00", help="time limit of a task (HH:MM:SS)")
    p.add_argument("--memory", help="memory of a task (e.g. 8G, scheduler syntax)")
    p.add_argument("--queue", help="partition or queue")
    p.add_argument("--account", help="account or project")
    p.add_argument("--name", help="job name")
    p.add_argument(
        "--setup",
        nargs="+",
        help="shell lines run before morphoGen (e.g. 'module load python')",
    )
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="seed of the run (default: the configuration's)")
    p.add_argument(
        "--submit", action="store_true", help="submit the jobs (default: write the scripts)"
    )
    p.set_defaults(func=cmd_submit)


def cmd_submit(args) -> int:
    from morphogen import parallel
    from morphogen.config import load_config

    cfg = load_config(args.config)
    outdir = Path(args.output) if args.output else cfg.outputs.directory
    seed = args.seed if args.seed is not None else cfg.seed
    if seed is None:  # one seed for all the tasks
        seed = int(np.random.SeedSequence().entropy)
    opts = parallel.JobOptions(
        tasks=args.tasks,
        jobs=args.jobs,
        threads=args.threads,
        time=args.time,
        memory=args.memory,
        queue=args.queue,
        account=args.account,
        name=args.name or f"morphogen-{cfg.outputs.name}",
        setup=list(args.setup or []),
    )
    array, merging = parallel.job_script(args.scheduler, args.config, outdir, opts, seed=seed)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = [outdir / f"{args.scheduler}_array.sh", outdir / f"{args.scheduler}_merge.sh"]
    for path, text in zip(paths, (array, merging), strict=True):
        path.write_text(text, encoding="utf-8", newline="\n")
        path.chmod(0o755)
    print(f"job array script: {paths[0]}\nmerging script: {paths[1]}")
    if args.submit:
        ids = parallel.submit(args.scheduler, *paths)
        print(f"submitted: job array {ids[0]}, merging job {ids[1]}")
    else:
        print(f"submit the array, then '{paths[1].name}' after it (or use --submit)")
    return 0
