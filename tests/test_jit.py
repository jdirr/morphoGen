"""The caches of the compiled kernels (morphogen._jit): a kernel is compiled again when what
it compiles in from another module changes, though its own file does not."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import morphogen
from morphogen._jit import compiled_in, njit

CALLED = """\
from morphogen._jit import njit

LEAST = {least}
TABLE = ({entry}, 2.0)


@njit(cache=True)
def deeper(x):
    \"\"\"{doc}\"\"\"
    return {deeper}


@njit(cache=True)
def twice(x):
    return 2.0 * deeper(x)
"""
CALLER = """\
import {package}.called as called
from morphogen._jit import njit
from {package}.called import LEAST, twice


@njit(cache=True)
def kernel(x):
    return max(twice(x), LEAST) + called.TABLE[0]


print(kernel(1.0), sum(kernel.stats.cache_misses.values()))
"""
BEYOND = """\
import numpy as np
from morphogen._jit import njit


@njit(cache=True)
def entry(a, i):
    return a[i]


entry(np.zeros(8)[:4], 5)
print(sum(entry.stats.cache_misses.values()))
"""


def test_a_kernel_is_compiled_again_when_those_that_it_calls_change(tmp_path):
    """The value of a kernel and whether it was compiled, in processes of their own: the first
    time, from the cache, with another comment of the module that it calls, and after each
    change that its machine code holds."""
    package = tmp_path / "morphogen_kernels"  # (of the package, by its name)
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "caller.py").write_text(CALLER.format(package=package.name))
    paths = [str(tmp_path), str(Path(morphogen.__file__).parents[1]), *sys.path]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)}
    env.pop("NUMBA_CACHE_DIR", None)
    # two versions of a module of one size within a second are one to the bytecode of Python
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    def run(least="0.0", entry="0.0", doc="A kernel.", deeper="x + 1.0") -> tuple[float, bool]:
        text = CALLED.format(least=least, entry=entry, doc=doc, deeper=deeper)
        (package / "called.py").write_text(text)
        done = subprocess.run([sys.executable, "-m", f"{package.name}.caller"], env=env,
                              capture_output=True, text=True, check=True)  # fmt: skip
        value, misses = done.stdout.split()
        return float(value), bool(int(misses))

    assert run() == (4.0, True)
    assert run() == (4.0, False)
    assert run(doc="The same kernel, told otherwise.") == (4.0, False)
    assert run(deeper="x + 2.0") == (6.0, True)  # the kernel of a kernel
    assert run(least="9.0") == (9.0, True)
    assert run(entry="1.5") == (5.5, True)
    assert run() == (4.0, False)  # as it was: compiled already


def test_the_bounds_of_the_arrays_are_checked_where_asked(tmp_path):
    """``NUMBA_BOUNDSCHECK=1``: an index out of an array stops a kernel that reads beyond it in
    silence otherwise, though it was compiled without looking before."""
    (tmp_path / "morphogen_beyond.py").write_text(BEYOND)
    paths = [str(tmp_path), str(Path(morphogen.__file__).parents[1]), *sys.path]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)}
    for name in ("NUMBA_CACHE_DIR", "NUMBA_BOUNDSCHECK"):
        env.pop(name, None)

    def run(**variables):
        return subprocess.run([sys.executable, "-m", "morphogen_beyond"], env=env | variables,
                              capture_output=True, text=True)  # fmt: skip

    assert run().stdout.split() == ["1"] and run().stdout.split() == ["0"]
    checked = run(NUMBA_BOUNDSCHECK="1")
    assert checked.returncode == 1 and "IndexError: index is out of bounds" in checked.stderr
    assert run().stdout.split() == ["0"]


def test_the_digest_of_a_kernel_holds_the_constants_and_the_options():
    """Arrays, numbers and the options of the kernels called; not what a kernel does not read."""
    code = (
        "@njit(fastmath={fast})\ndef inner(x):\n    return x * TABLE[1]\n\n"
        "@njit\ndef outer(x):\n    return inner(x) + SHIFT\n"
    )

    def digest(fast=False, table=(1.0, 2.0), shift=1, **others) -> str:
        space = {"__name__": "morphogen.made", "njit": njit, "TABLE": np.array(table),
                 "SHIFT": shift, **others}  # fmt: skip
        exec(code.format(fast=fast), space)
        return compiled_in(space["outer"].py_func)

    assert digest() == digest(UNUSED=3)
    changed = [digest(fast=True), digest(table=(1.0, 3.0)), digest(shift=2), digest(shift=1.0)]
    assert len({digest(), *changed}) == 5


def test_every_kernel_of_the_package_has_such_a_cache():
    """No module takes ``njit`` from Numba itself."""
    root = Path(morphogen.__file__).parent
    direct = re.compile(r"^\s*from numba import .*\bn?jit\b|@numba\.n?jit\b", re.MULTILINE)
    taken = [
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*.py"))
        if path.name != "_jit.py" and direct.search(path.read_text(encoding="utf-8"))
    ]
    assert not taken, f"from morphogen._jit import njit, in the place of Numba's: {taken}"
