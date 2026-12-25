"""How the tests themselves run: the parts that the jobs of the continuous integration share
(``--shard``, conftest.py), the files that its workflows name, the command that the pages give
to check the code."""

import json
import os
import re
from pathlib import Path

import pytest
import yaml

from conftest import DURATIONS, deal, threads
from morphogen import settings

TESTS = Path(__file__).parent
ROOT = TESTS.parent
WORKFLOWS = ROOT / ".github" / "workflows"
in_repository = pytest.mark.skipif(
    not WORKFLOWS.is_dir(), reason="the workflows are in the repository, not in the source archive"
)


def test_the_parts_hold_every_file_once_and_take_the_same_time():
    times = {f"test_{i}.py": float(t) for i, t in enumerate([400, 90, 80, 75, 60, *[3] * 200])}
    for n in (1, 2, 3, 5):
        parts = deal(times, n)
        assert sorted(name for files in parts for name in files) == sorted(times)
        assert parts == deal(dict(reversed(times.items())), n)  # whatever the order they come in
        took = [sum(times[name] for name in files) for files in parts]
        longest = max(max(times.values()), sum(times.values()) / n)
        assert max(took) <= longest + 3 and min(took) > 0
    measured = {name: sum(t.values()) for name, t in DURATIONS.items()}
    assert set(measured) <= {p.name for p in TESTS.glob("test_*.py")}
    assert set(json.loads((TESTS / "durations.json").read_text(encoding="utf-8"))) == set(measured)


@pytest.mark.skipif("PYTEST_XDIST_WORKER_COUNT" not in os.environ, reason="in parallel only: -n")
def test_the_processes_of_the_tests_share_the_cores():
    """Each process takes its share of the cores for BLAS too."""
    share = threads(int(os.environ["PYTEST_XDIST_WORKER_COUNT"]))
    assert all(get() <= share for get, _ in settings._openblas())


@in_repository
def test_the_jobs_run_every_part_of_the_tests():
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    parts: dict[tuple, list[str]] = {}
    for job in jobs["test"]["strategy"]["matrix"]["include"]:
        parts.setdefault((job["os"], job["python"], job.get("tests", "")), []).append(job["part"])
    for system, found in parts.items():
        n = len(found)
        assert sorted(found) == [f"{k}/{n}" for k in range(1, n + 1)], system
    assert sum(tests == "" for _, _, tests in parts) == 1  # the slow tests under one Python


@in_repository
def test_the_workflows_name_files_of_tests_that_exist():
    for path in WORKFLOWS.glob("*.yml"):
        for name in re.findall(r"\btest_\w+\.py\b", path.read_text(encoding="utf-8")):
            assert (TESTS / name).exists(), f"{path.name}: {name}"


#: The packages that no workflow installs, and what the tests that skip without them need
BY_HAND = {
    "webview": "a display for the window of the application (MORPHOGEN_DESKTOP_TEST=1)",
    "vimseo": "a Python of its own: VIMSEO runs on Python 3.10 to 3.12",
}


@in_repository
def test_a_workflow_installs_every_package_that_a_test_skips_without():
    """A test that skips where its package is missing runs somewhere: a workflow installs the
    package and imports it before the tests, so that they do not skip in silence."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in WORKFLOWS.glob("*.yml"))
    found = {name for line in re.findall(r'python -c "import ([\w., ]+)"', text)
             for name in line.split(", ")}  # fmt: skip
    asked = {name for path in TESTS.glob("*.py") for name in re.findall(
        r'importorskip\("(\w+)"', path.read_text(encoding="utf-8"))}  # fmt: skip
    assert asked - found == set(BY_HAND), (
        "a job of a workflow installs these packages, and its step that lists the packages found "
        f"imports them: {sorted(asked - found - set(BY_HAND))}"
    )


@in_repository
def test_the_pages_give_the_checks_of_the_continuous_integration():
    jobs = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    folders = re.search(r"ruff check (.+)", jobs).group(1)
    assert f"ruff format --check {folders}\n" in jobs
    for page in ("CONTRIBUTING.md", "docs/development.md", "docs/architecture.md"):
        text = re.sub(r"\s+", " ", (ROOT / page).read_text(encoding="utf-8"))
        given = re.findall(r"ruff (?:check|format --check) (.{60})", text)
        assert given and all(command.startswith(folders) for command in given), (page, given)
