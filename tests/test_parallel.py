"""Parallel runs: processes, split tasks, records, merging, resuming and job scripts."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from morphogen import cli, parallel, pipeline
from morphogen.config import load_config
from morphogen.results import ResultsDatabase


def study(tmp_path, name, **extra):
    data = {
        "model": {"type": "boolean_spheres", "radius": 0.6, "volume_fraction": 0.3},
        "domain": {"periodic": True},
        "seed": 11,
        "voxels": {"voxel_size": 0.25},
        "homogenization": {
            "method": "fft",
            "materials": {0: {"young": 1.0, "poisson": 0.3}, 1: {"young": 10.0, "poisson": 0.3}},
            "properties": ["bulk_modulus"],
        },
        "rve": {"sizes": [2.0, 3.0], "realizations": [4, 3], "bootstrap": 20},
        "outputs": {"directory": str(tmp_path / name), "name": "s"},
        **extra,
    }
    return data


def same_rows(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert {k: v for k, v in x.items() if k not in ("time_s", "solve_s")} == {
            k: v for k, v in y.items() if k not in ("time_s", "solve_s")
        }


def statistics(outdir):
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    return report["properties"]["bulk_modulus.periodic"]["statistics"]


@pytest.mark.slow
def test_processes_and_split_tasks_give_the_same_results(tmp_path):
    serial = pipeline.run(load_config(study(tmp_path, "serial")))
    rows = pipeline.read_rows(serial / "results.csv")
    assert len(rows) == 7 and len(list((serial / "records").glob("*.json"))) == 7
    # two processes
    jobs = pipeline.run(load_config(study(tmp_path, "jobs")), jobs=2)
    same_rows(rows, pipeline.read_rows(jobs / "results.csv"))
    assert statistics(jobs) == statistics(serial)
    # three tasks, merged
    data = study(tmp_path, "split")
    for task in (0, 2):
        pipeline.run(load_config(data), task_id=task, n_tasks=3)
    split = tmp_path / "split"
    info = parallel.status(split)
    assert info["expected"] == 7 and info["done"] == 5 and len(info["missing"]) == 2
    with pytest.raises(ValueError, match="no record yet"):
        parallel.merge(split)
    pipeline.run(load_config(data), task_id=1, n_tasks=3)
    parallel.merge(split)
    same_rows(rows, pipeline.read_rows(split / "results.csv"))
    assert statistics(split) == statistics(serial)
    assert pipeline.collect_results(split) == pipeline.read_rows(split / "results.csv")
    # a lost realization is computed again by its task, the others are read back
    lost = sorted((split / "records").glob("*.json"))[3]
    lost.unlink()
    assert parallel.status(split)["done"] == 6
    pipeline.run(load_config(data), task_id=0, n_tasks=3, resume=True)
    pipeline.run(load_config(data), task_id=1, n_tasks=3, resume=True)
    assert lost.exists() and parallel.status(split)["done"] == 7
    # split runs need a seed shared by the tasks
    data["seed"] = None
    with pytest.raises(ValueError, match="seed"):
        pipeline.run(load_config(data), task_id=0, n_tasks=2)


@pytest.mark.slow
def test_cli_of_parallel_runs(tmp_path, capsys, monkeypatch):
    config = tmp_path / "study.yaml"
    config.write_text(json.dumps(study(tmp_path, "out")))
    out = tmp_path / "out"
    monkeypatch.setenv("SGE_TASK_ID", "1")  # 1-based: task 0
    assert cli.main(["run", str(config), "--task-id", "auto", "--n-tasks", "2", "-q"]) == 0
    assert cli.main(["status", str(out)]) == 1
    assert "4 of 7" in capsys.readouterr().out
    monkeypatch.delenv("SGE_TASK_ID")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert (
        cli.main(["run", str(config), "--task-id", "auto", "--n-tasks", "2", "-q", "-j", "2"]) == 0
    )
    assert cli.main(["merge", str(out), "-q"]) == 0
    capsys.readouterr()
    assert cli.main(["status", str(out), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["done"] == 7 and info["merged"]
    assert (out / "rve_report.json").exists()
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID")
    assert cli.main(["run", str(config), "--task-id", "auto", "--n-tasks", "2"]) == 2


# -- the folder of a run --------------------------------------------------------------------

STUDIES = {
    "batch": {"domain": {"size": 2.0, "periodic": True}, "realizations": 3, "rve": None,
              "analysis": ["volume_fraction"]},
    "ensemble": {"rve": {"sizes": [1.5, 2.0], "realizations": [2, 1], "bootstrap": 5}},
}  # fmt: skip


def beside_its_library(folder, kind="batch"):
    """The file of a study whose materials are those of another file of its folder, with
    tables in two formats and a database."""
    folder.mkdir()
    steel = {"title": "a steel of ours", "category": "metal", "young": "200 GPa",
             "poisson": 0.3, "sources": ["ours"]}  # fmt: skip
    library = {"materials": {"my_steel": steel}, "sources": {"ours": "our tests"}}
    (folder / "ours.yaml").write_text(json.dumps(library), encoding="utf-8")
    materials = {"units": "GPa", "libraries": ["ours.yaml"], 0: "epoxy", 1: "my_steel"}
    data = study(folder, "", **STUDIES[kind])
    data["homogenization"]["materials"] = materials
    data["outputs"] = {"directory": "out", "name": "s", "tables": ["txt"], "database": "all.db"}
    config = folder / "study.yaml"
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


def run_in(config, outdir, n_tasks=1, tasks=None, **options):
    """The run of a configuration in a folder, whole or some of its tasks."""
    for task in range(n_tasks) if tasks is None else tasks:
        cfg = load_config(config)
        cfg.outputs.directory = outdir
        pipeline.run(cfg, task_id=task, n_tasks=n_tasks, **options)
    return outdir


@pytest.mark.parametrize("kind", STUDIES)
def test_a_merged_run_leaves_what_the_run_at_once_does(kind, tmp_path):
    """`status` and `merge` looked for the library of the study in the folder of the run, and
    `merge` wrote the tables in one format and no manifest."""
    config = beside_its_library(tmp_path / "study", kind)
    once = run_in(config, tmp_path / "once")
    split = run_in(config, tmp_path / "split", 2, tasks=[1])
    info = parallel.status(split)
    assert info["expected"] == 3 and info["missing"] == [parallel.items(load_config(config))[k].stem
                                                         for k in (0, 2)]  # fmt: skip
    run_in(config, split, 2, tasks=[0])
    assert parallel.status(split)["done"] == 3
    parallel.merge(split)
    left = {path.name for path in split.iterdir()}
    assert {name for name in left if "_task" not in name} == {path.name for path in once.iterdir()}
    assert {"results.txt", "homogenization.txt", "run.json"} < left
    for name in ("results.csv", "homogenization.csv"):
        same_rows(*(pipeline.read_rows(out / name) for out in (once, split)))
    manifests = [
        json.loads((out / "run.json").read_text(encoding="utf-8")) for out in (once, split)
    ]
    for manifest in manifests:
        assert manifest.pop("task")["n"] == 1 and manifest.pop("elapsed_s") > 0.0
    assert manifests[0] == manifests[1]
    if kind == "ensemble":
        assert statistics(split) == statistics(once)
    with ResultsDatabase(tmp_path / "study" / "all.db") as database:
        found = {run["path"] for run in database.runs()}
    assert found == {str(once.resolve()), str(split.resolve())}


def test_a_study_whose_names_look_like_numbers(tmp_path):
    """``1e5`` for a material, ``2e-2`` for a run and ``1e3`` for its database, without quotes:
    the texts that the author wrote, for the run, its manifest, its database and its merging."""
    folder = tmp_path / "study"
    data = json.loads(beside_its_library(folder).read_text(encoding="utf-8"))
    library = folder / "ours.yaml"
    library.write_text(library.read_text(encoding="utf-8").replace('"my_steel"', "1e5"))
    data["homogenization"]["materials"]["1"] = "a steel"
    data["outputs"] = {"directory": "out", "name": "a run", "database": "a database"}
    text = json.dumps(data)
    for name, number in (("a steel", "1e5"), ("a run", "2e-2"), ("a database", "1e3")):
        text = text.replace(f'"{name}"', number)
    config = folder / "names.yaml"
    config.write_text(text, encoding="utf-8")
    once, split = run_in(config, tmp_path / "once"), run_in(config, tmp_path / "split", 2)
    rows = [pipeline.read_rows(parallel.merge(split) / "results.csv"),
            pipeline.read_rows(once / "results.csv")]  # fmt: skip
    same_rows(*rows)
    assert len(rows[0]) == 3 and rows[0][0]["bulk_modulus.periodic"] > 1.0
    for out in (once, split):
        manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))["config"]
        assert manifest["homogenization"]["materials"]["1"] == "1e5"
        assert (manifest["outputs"]["name"], manifest["outputs"]["database"]) == ("2e-2", "1e3")
        assert parallel.status(out)["done"] == 3 and (out / "records" / "2e-2_0000.json").is_file()
    with ResultsDatabase(folder / "1e3") as database:
        assert len(database.runs()) == 2


def test_the_threads_that_the_processes_share(monkeypatch):
    """Those given, else those set for the program (:func:`morphogen.set_num_threads`, which was
    passed over), else the cores."""
    monkeypatch.setattr("morphogen.settings._threads", 6)
    assert [parallel.threads_per_job(jobs) for jobs in (1, 2, 4, 8)] == [6, 3, 1, 1]
    assert parallel.threads_per_job(2, 4) == 2
    monkeypatch.setattr("morphogen.settings._threads", None)
    monkeypatch.setattr("os.cpu_count", lambda: 12)
    assert parallel.threads_per_job(4) == 3


def test_the_state_of_a_run_that_is_stopped(tmp_path, monkeypatch):
    """By the time limit of a cluster: the run has its manifest from the start, which gives
    what is missing, without the configuration to load."""
    realize = parallel.realize

    def limited(cfg, item, outdir):
        if item.index == 1:
            raise KeyboardInterrupt
        return realize(cfg, item, outdir)

    monkeypatch.setattr(parallel, "realize", limited)
    config = beside_its_library(tmp_path / "study")
    with pytest.raises(KeyboardInterrupt):
        run_in(config, tmp_path / "out")
    monkeypatch.setattr("morphogen.config.load_config", None)
    info = parallel.status(tmp_path / "out")
    assert (info["expected"], info["done"], info["merged"]) == (3, 1, False)
    assert info["missing"] == ["s_0001", "s_0002"]
    with pytest.raises(ValueError, match="2 of 3 realizations have no record yet"):
        parallel.merge(tmp_path / "out")


def test_a_run_that_has_not_ended_is_not_added_to_a_database(tmp_path, monkeypatch):
    """The results of its folder are those of an earlier run, of another configuration. Of a
    split run, the tasks that ended are added."""
    realize = parallel.realize

    def stopped(cfg, item, outdir):
        if item.index == 0:
            raise KeyboardInterrupt
        return realize(cfg, item, outdir)

    out, split = tmp_path / "out", tmp_path / "split"
    run_in(beside_its_library(tmp_path / "first"), out)
    config = beside_its_library(tmp_path / "second")
    monkeypatch.setattr(parallel, "realize", stopped)
    with ResultsDatabase(tmp_path / "runs.db") as database:
        for folder, n_tasks in ((out, 1), (split, 2)):
            with pytest.raises(KeyboardInterrupt):
                run_in(config, folder, n_tasks, tasks=[0])
            with pytest.raises(ValueError, match="the run has not ended"):
                database.add_run(folder)
        run_in(config, split, 2, tasks=[1])
        assert database.add_run(split) == len(database.records()) == 1
        # stopped at once, then finished in tasks: the manifest of the first says nothing more
        with pytest.raises(KeyboardInterrupt):
            run_in(config, tmp_path / "third", tasks=[0])
        monkeypatch.setattr(parallel, "realize", realize)
        run_in(config, tmp_path / "third", 2, resume=True)
        assert parallel.status(tmp_path / "third")["done"] == 3
        assert database.add_run(tmp_path / "third") == 3


def test_a_folder_moved_or_written_by_an_earlier_version(tmp_path):
    """Without the folder of the configuration, its files are those beside the results."""
    config = beside_its_library(tmp_path / "study")
    data = json.loads(config.read_text(encoding="utf-8"))
    del data["outputs"]["database"]
    config.write_text(json.dumps(data), encoding="utf-8")
    run_in(config, tmp_path / "study" / "out", 2)
    out = Path(shutil.move(tmp_path / "study", tmp_path / "moved")) / "out"
    assert parallel.status(out)["done"] == 3
    with pytest.raises(ValueError, match=r"no file .*out.ours\.yaml"):
        parallel.merge(out)
    shutil.copy(tmp_path / "moved" / "ours.yaml", out)
    rows = pipeline.read_rows(parallel.merge(out) / "results.csv")
    assert [row["realization"] for row in rows] == [0, 1, 2]
    for path in out.glob("run*.json"):  # as written before
        manifest = json.loads(path.read_text(encoding="utf-8"))
        del manifest["base"], manifest["realizations"]
        path.write_text(json.dumps(manifest), encoding="utf-8")
    for path in (out / "records").iterdir():
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["run"]
        path.write_text(json.dumps(record), encoding="utf-8")
    assert parallel.status(out)["done"] == 3
    same_rows(rows, pipeline.read_rows(parallel.merge(out) / "results.csv"))


def test_the_last_run_of_a_folder(tmp_path, caplog):
    """Two realizations in tasks after three at once in the same folder: `merge` mixed the
    rows of both, beside the manifest of the first."""
    out = tmp_path / "out"
    first, second = beside_its_library(tmp_path / "a"), beside_its_library(tmp_path / "b")
    second.write_text(second.read_text(encoding="utf-8")
                      .replace('"realizations": 3', '"realizations": 2')
                      .replace('"volume_fraction": 0.3', '"volume_fraction": 0.5'))  # fmt: skip
    run_in(first, out)
    os.utime(out / "run.json", (0, 0))  # (written long before)
    run_in(second, out, 2)
    info = parallel.status(out)
    assert info["expected"] == info["done"] == 2
    caplog.clear()
    parallel.merge(out)
    assert "1 records of another run left out (e.g. s_0002)" in caplog.text
    same_rows(pipeline.read_rows(out / "results.csv"),
              pipeline.read_rows(run_in(second, tmp_path / "once") / "results.csv"))  # fmt: skip
    manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert manifest["config"]["model"]["volume_fraction"] == 0.5
    with pytest.raises(ValueError, match=r"no run\.json"):
        parallel.status(tmp_path)


def test_a_run_again_in_the_same_folder(tmp_path, caplog):
    """Under the same names with another fraction, and one of its two tasks alone: `status`
    counted the realizations of the first run, and `merge` mixed the two. `--resume` takes them,
    as it is asked to, and says so; more realizations or other outputs make no other run."""
    config, out = beside_its_library(tmp_path / "a"), tmp_path / "out"
    run_in(config, out, 2)
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace('"volume_fraction": 0.3', '"volume_fraction": 0.5'),
                      encoding="utf-8")  # fmt: skip
    run_in(config, out, 2, tasks=[0])
    info = parallel.status(out)
    assert info["done"] == 2 and info["missing"] == ["s_0001"]
    with pytest.raises(ValueError, match="1 of 3 realizations have no record yet"):
        parallel.merge(out)
    assert "1 records of another run left out (e.g. s_0001)" in caplog.text
    run_in(config, out, 2, tasks=[1], resume=True)
    assert "1 realizations computed with another configuration" in caplog.text
    assert parallel.status(out)["done"] == 3
    caplog.clear()
    more = config.read_text(encoding="utf-8").replace('"realizations": 3', '"realizations": 4')
    config.write_text(more.replace('"txt"', '"xlsx"'), encoding="utf-8")
    run_in(config, out, 2, resume=True)
    assert parallel.status(out)["done"] == 4 and "another" not in caplog.text


def test_a_file_written_at_once(tmp_path, monkeypatch):
    """`status` may read the manifest of a task at the moment when the task writes it."""
    path, replace, seen = tmp_path / "run.json", os.replace, []
    parallel.write_whole(path, "before")

    def watched(source, target):
        seen.append(path.read_text(encoding="utf-8"))
        replace(source, target)

    monkeypatch.setattr(os, "replace", watched)
    assert parallel.write_whole(path, "after").read_text(encoding="utf-8") == "after"
    assert seen == ["before"]

    def refused(source, target):
        raise PermissionError("the file is read by another program")

    monkeypatch.setattr(os, "replace", refused)  # as on Windows
    assert parallel.write_whole(path, "again").read_text(encoding="utf-8") == "again"
    assert list(tmp_path.iterdir()) == [path]


def test_a_configuration_in_a_folder_that_cannot_be_entered(tmp_path):
    """Of another user, who shares the folder of the results only."""
    home, out = tmp_path / "home", tmp_path / "out"
    home.mkdir()
    config = beside_its_library(home / "study")
    data = json.loads(config.read_text(encoding="utf-8"))
    del data["homogenization"], data["outputs"]["database"]
    config.write_text(json.dumps(data), encoding="utf-8")
    run_in(config, out, 2)
    home.chmod(0o000)
    try:
        if (home / "study").exists():
            pytest.skip("this user enters every folder")
    except PermissionError:
        pass
    try:
        assert len(pipeline.read_rows(parallel.merge(out) / "results.csv")) == 3
    finally:
        home.chmod(0o700)


# -- the jobs of a cluster ------------------------------------------------------------------


@pytest.mark.parametrize("scheduler", sorted(parallel.SCHEDULERS))
def test_job_scripts(tmp_path, scheduler):
    config = tmp_path / "study.yaml"
    config.write_text(json.dumps(study(tmp_path, "out")))
    opts = parallel.JobOptions(
        tasks=8, jobs=2, threads=4, time="02:30:00", memory="8G", setup=["module load x"]
    )
    array, merging = parallel.job_script(scheduler, config, tmp_path / "out", opts, seed=5)
    index = parallel.SCHEDULERS[scheduler]["index"]
    assert f'--task-id "{index}"' in array and "--n-tasks 8 --jobs 2 --threads 8" in array
    assert "--resume" in array and "--seed 5" in array and "module load x" in array
    assert " merge " in merging and "--task-id" not in merging
    assert {"slurm": "--array=0-7", "pbs": "-J 0-7", "torque": "-t 0-7", "sge": "-t 1-8",
            "oar": "--array 8", "lsf": "[1-8]"}[scheduler] in array  # fmt: skip
    if scheduler == "lsf":
        assert "#BSUB -W 2:30" in array
    if sys.platform != "win32" and shutil.which("bash"):  # on Windows, bash may be WSL's
        for text in (array, merging):
            path = tmp_path / "script.sh"
            path.write_text(text)
            assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    single, _ = parallel.job_script(scheduler, config, tmp_path, parallel.JobOptions(tasks=1))
    assert '--task-id "0"' in single
    with pytest.raises(ValueError):
        parallel.job_script(scheduler, config, tmp_path, parallel.JobOptions(tasks=0))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_submission_chains_the_merging_job(tmp_path, capsys, monkeypatch):
    """A fake sbatch records its arguments: the merging job waits for the array."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.txt"
    fake = bin_dir / "sbatch"
    fake.write_text(f'#!/bin/sh\necho "$@" >> {log}\necho "4242;cluster"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    config = tmp_path / "study.yaml"
    data = study(tmp_path, "out")
    data["seed"] = None
    config.write_text(json.dumps(data))
    args = ["submit", str(config), "--scheduler", "slurm", "--tasks", "4", "--submit"]
    assert cli.main(args) == 0
    assert "job array 4242" in capsys.readouterr().out
    calls = log.read_text(encoding="utf-8").splitlines()
    assert calls[0].endswith("slurm_array.sh") and "--dependency=afterok:4242" in calls[1]
    script = (tmp_path / "out" / "slurm_array.sh").read_text(encoding="utf-8")
    assert "--seed " in script  # a seed drawn once for all the tasks
    assert parallel._job_id("sge", "8812.1-4:1") == "8812"
    assert parallel._job_id("lsf", "Job <77> is submitted to queue <normal>.") == "77"
    assert parallel._job_id("oar", "[ADMISSION RULE] ...\nOAR_ARRAY_ID=31\n") == "31"
