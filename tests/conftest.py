"""Shared fixtures.

Statistical tests compare measurements on realizations with closed-form results.
Seeds are fixed so that the tests are deterministic; tolerances are a few standard
deviations of the estimator (computed from the theory where possible).
"""

from __future__ import annotations

import collections
import heapq
import json
import os
from pathlib import Path

import numba
import numpy as np
import pytest

from morphogen import settings
from morphogen._platform import full_speed
from morphogen.parallel import THREAD_VARIABLES


def threads(workers: int) -> int:
    """The threads of each of the ``workers`` of a run in parallel (pytest-xdist, `-n`), for the
    compiled kernels, SciPy and BLAS: its share of the cores rather than all of them, or
    MORPHOGEN_TEST_THREADS threads (the local CI runs two Pythons at once)."""
    asked = os.environ.get("MORPHOGEN_TEST_THREADS")
    return int(asked or max(1, (os.cpu_count() or 1) // workers))


_workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
if _workers > 1 or "MORPHOGEN_TEST_THREADS" in os.environ:
    settings.set_num_threads(threads(_workers))

#: What the files of tests take, in seconds: ``fast`` for the tests that are not marked slow,
#: ``slow`` for the others, as measured by a run with ``--write-durations`` (docs/release.md).
#: A file that is not there takes a few seconds, or is new: it needs no entry
DURATIONS = json.loads(Path(__file__).with_name("durations.json").read_text(encoding="utf-8"))
UNKNOWN = 3.0

#: What the files of this run took so far, by ``fast`` and ``slow``
took: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)


def part(text: str) -> tuple[int, int]:
    """The numbers K and N of the option ``--shard K/N``."""
    k, n = (int(x) for x in text.split("/"))
    if not 1 <= k <= n:
        raise ValueError(text)
    return k, n


def pytest_addoption(parser):
    text = "run the part K of N of the tests: whole files, dealt by what they take (durations.json)"
    parser.addoption("--shard", type=part, metavar="K/N", help=text)
    text = "write there what each file of tests took"
    parser.addoption("--write-durations", metavar="FILE", help=text)


def pytest_configure(config):
    # Windows moves the test processes started by an agent or a terminal out of focus to
    # its efficiency cores at a low clock (EcoQoS), and the setting that keeps them on
    # the performance cores is not inherited: this process and each pytest-xdist worker
    # make it (nothing elsewhere)
    full_speed()
    # in parallel (`-n`), one file at a time for each worker, which compiles its kernels once,
    # and in the order of the collection, below: pytest-xdist sorts them by their numbers of
    # tests otherwise
    if getattr(config.option, "dist", "no") == "load":
        config.option.dist = "loadfile"
    config.option.loadscopereorder = False
    # BLAS reads its number of threads when it is loaded: the workers find it in their
    # environment (four processes of four threads each on four cores, which wait for one
    # another, take twenty times as long)
    workers = getattr(config.option, "numprocesses", None) or 1
    if workers > 1:
        for name in THREAD_VARIABLES:
            os.environ.setdefault(name, str(threads(workers)))


def deal(times: dict[str, float], n: int) -> list[set[str]]:
    """The files of ``times`` (what each takes) in ``n`` parts of about the same time: the
    longest first, each to the part that has the least."""
    parts = [(0.0, i, set()) for i in range(n)]
    for name in sorted(times, key=lambda name: (-times[name], name)):
        total, i, files = heapq.heappop(parts)
        heapq.heappush(parts, (total + times[name], i, files | {name}))
    return [files for _, _, files in sorted(parts, key=lambda p: p[1])]


def tier(keywords) -> str:
    return "slow" if "slow" in keywords else "fast"


@pytest.hookimpl(trylast=True)  # after -m and -k
def pytest_collection_modifyitems(config, items):
    """The longest files first, so that the workers of a parallel run finish together; those
    of the part asked for alone."""
    tiers = {(item.path.name, tier(item.keywords)) for item in items}
    times = dict.fromkeys((name for name, _ in tiers), 0.0)
    for name, key in tiers:
        times[name] += DURATIONS.get(name, {}).get(key, UNKNOWN)
    items.sort(key=lambda item: (-times[item.path.name], item.path.name))
    if config.option.shard:
        k, n = config.option.shard
        mine = deal(times, n)[k - 1]
        config.hook.pytest_deselected(items=[i for i in items if i.path.name not in mine])
        items[:] = [item for item in items if item.path.name in mine]


def pytest_runtest_logreport(report):
    name = report.nodeid.split("::")[0].rsplit("/", 1)[-1]
    took[name][tier(report.keywords)] += report.duration


def pytest_sessionfinish(session):
    path = session.config.option.write_durations
    if path and not hasattr(session.config, "workerinput"):  # (not in a worker of `-n`)
        kept = {name: {key: round(t) for key, t in sorted(took[name].items()) if t >= 5}
                for name in sorted(took)}  # fmt: skip
        lines = [
            f"  {json.dumps(name)}: {json.dumps(times)}" for name, times in kept.items() if times
        ]
        Path(path).write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def several_threads():
    """Two threads at least for the compiled kernels during the test, where numba has
    them (the workers of a parallel run take one each), so that their parallel loops run
    on threads; their number is restored after it."""
    before = numba.get_num_threads()
    numba.set_num_threads(max(before, min(2, numba.config.NUMBA_NUM_THREADS)))
    yield numba.get_num_threads()
    numba.set_num_threads(before)
