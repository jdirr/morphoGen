"""What loads the library: a Python program loads all its packages when it imports it (2 s), a
command those that it uses, when it first uses them (PEP 562), so that ``morphogen --help``
answers at once.

Most functions of the library import what they need when they are called. While a package is not
loaded, two threads can stop each other there: the import of a module holds the lock of the
module as it waits for its package, which another thread is loading with that module
(``_find_and_load_unlocked`` of importlib, read in Python 3.13.18), and Python raises a
``_DeadlockError`` in one of the two. A program may have threads; a command has none, but those
of the interface, which loads every package before its first answer (:func:`load_packages`)."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

#: The programs that the library installs, and the module of ``python -m morphogen``
PROGRAMS = ("morphogen", "morphogen-desktop")


def in_a_command() -> bool:
    """Whether this process is a command of the library (``morphogen run``, ``python -m
    morphogen run``) or one of those that compute its realizations, by the name of its
    program."""
    program = Path((getattr(sys, "argv", None) or [""])[0])
    if program.name == "-m":  # (python -m, which has not found its module yet)
        return "morphogen" in sys.orig_argv
    return (program.parent if program.stem == "__main__" else program).stem.lower() in PROGRAMS


def load_packages() -> None:
    """Load every package of the library."""
    from pkgutil import iter_modules

    import morphogen

    for info in iter_modules(morphogen.__path__, "morphogen."):
        if info.ispkg:
            import_module(info.name)


def attributes(package: str, names: dict[str, str] | None = None) -> tuple:
    """The ``__getattr__`` and the ``__dir__`` of a package: its public modules that it does
    not import itself (``mg.homogenization.fenicsx``), and the ``names`` that it takes from
    other modules (name -> module), loaded when they are first used."""
    names = names or {}

    def __getattr__(name: str):
        from importlib.util import find_spec

        if name in names:
            found = getattr(import_module(names[name]), name)
            setattr(sys.modules[package], name, found)
            return found
        if not name.startswith("_") and find_spec(f"{package}.{name}") is not None:
            return import_module(f"{package}.{name}")
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        from pkgutil import iter_modules

        module = sys.modules[package]
        modules = {m.name for m in iter_modules(module.__path__) if not m.name.startswith("_")}
        return sorted(set(vars(module)) | set(names) | modules)

    return __getattr__, __dir__
