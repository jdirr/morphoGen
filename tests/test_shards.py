"""The parts of the tests that the jobs of the continuous integration share (--shard,
conftest.py): together they run every file, once."""

from pathlib import Path

import pytest
import yaml

from conftest import DURATIONS, deal, part

HERE = Path(__file__).parent


def test_every_file_is_in_one_part():
    times = {f"test_{i}.py": float(t) for i, t in enumerate([90, 60, 50, 40, 30, 20, 10, 3, 3])}
    for n in (1, 2, 4, 20):
        parts = deal(times, n)
        assert len(parts) == n
        assert sorted(name for files in parts for name in files) == sorted(times)
    totals = [sum(times[name] for name in files) for files in deal(times, 2)]
    assert max(totals) - min(totals) <= 10


def test_part():
    assert part("2/4") == (2, 4)
    for wrong in ("0/4", "5/4", "2"):
        with pytest.raises(ValueError):
            part(wrong)


def test_durations_are_those_of_the_files():
    gone = [name for name in DURATIONS if not (HERE / name).is_file()]
    assert not gone, f"tests/durations.json: {gone} (a file renamed keeps its times by its name)"


def test_the_jobs_run_every_part():
    path = HERE.parent / ".github" / "workflows" / "ci.yml"
    if not path.exists():
        pytest.skip("the workflow is in the repository, not in the source archive")
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["test"]["strategy"]["matrix"]
    parts = {}
    for job in jobs["include"]:
        k, n = part(job["part"])
        parts.setdefault((job["os"], job["python"], job.get("tests", ""), n), []).append(k)
    for (*job, n), found in parts.items():
        assert sorted(found) == list(range(1, n + 1)), job
    assert any(tests == "" for _, _, tests, _ in parts)  # the slow tests, somewhere
