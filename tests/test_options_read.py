"""An option that a function accepts and never reads misleads: `envelope_test` took the phase of
the model to compare, handed it to a helper that did nothing of it, and rejected true models."""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "morphogen"

#: The measures of an image all take the labels of its cells, as their table calls them
COMMON = {("analysis/measures.py", "labels")}


def _options(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """The parameters of a function that have a default value."""
    a = function.args
    given = (a.posonlyargs + a.args)[::-1][: len(a.defaults)]
    given += [p for p, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d is not None]
    return [p.arg for p in given]


def test_every_option_is_read_or_said_to_change_nothing():
    """The options of the functions, and of the methods that one class alone defines (the others
    share the signature of a common interface), are read, or named in the docstring that says
    why they change nothing."""
    unread, defined = [], Counter()
    for path in sorted(ROOT.rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            owner = node.name if isinstance(node, ast.ClassDef) else None
            for f in node.body if owner else [node]:
                if not isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                defined[f.name] += owner is not None
                if not (options := _options(f)):
                    continue
                read = {n.id for n in ast.walk(f)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}  # fmt: skip
                doc = ast.get_docstring(f) or ""
                unread += [(f"{name}:{f.lineno}", owner, f.name, o) for o in options
                           if o not in read and "locals" not in read and f"``{o}``" not in doc
                           and (name, o) not in COMMON]  # fmt: skip
    found = [f"{place} {function}: {option}" for place, owner, function, option in unread
             if owner is None or defined[function] == 1]  # fmt: skip
    assert not found, "options that nothing reads:\n" + "\n".join(found)


def test_every_private_name_is_used():
    """A private function, class or constant of a module that no other line of the library or
    of its tests names is dead code."""
    words, private = Counter(), []
    for path in sorted([*ROOT.rglob("*.py"), *Path(__file__).parent.glob("*.py")]):
        text = path.read_text(encoding="utf-8")
        words.update(re.findall(r"\w+", text))
        if path.is_relative_to(ROOT):
            defined = re.findall(r"^(?:def |class )?(_[a-zA-Z]\w*)(?:\(| = |: |:$)", text, re.M)
            private += [f"{path.relative_to(ROOT).as_posix()}: {name}" for name in defined]
    unused = [found for found in private if words[found.split(": ")[1]] == 1]
    assert len(private) > 1000 and not unused, "names that nothing uses:\n" + "\n".join(unused)
