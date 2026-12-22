"""What a package gives without importing it: its modules, and names of other modules, are
loaded when they are first used (PEP 562). ``import morphogen as mg`` loads no package,
``mg.homogenization`` one, ``mg.homogenization.fenicsx`` a module that it does not import."""

from __future__ import annotations

import sys
import threading
from importlib import import_module

#: One thread at a time loads what a first use needs. Two threads that load modules of the same
#: packages in different orders can wait for each other: the import of a module holds the lock
#: of the module while it waits for its package, if another thread is loading it
#: (``_find_and_load_unlocked`` of importlib, read in Python 3.13.18), and Python raises a
#: ``_DeadlockError`` in one of the two.
LOCK = threading.RLock()


def load(module: str):
    """The module named ``module``, loaded at its first use. Where several threads run, every
    package is loaded with it: none is then half loaded in one thread when a function called
    in another imports from it. (For ``from morphogen import units`` at the top of a module of
    the library, Python alone: a thread that is loading a module never waits for the lock.)"""
    if _importing():
        return import_module(module)
    with LOCK:
        if threading.active_count() > 1:
            load_packages()
        return import_module(module)


def _importing() -> bool:
    """Whether this thread is loading a module of the library."""
    frame = sys._getframe(1)
    while frame is not None:
        name = str(frame.f_globals.get("__name__"))
        if frame.f_code.co_name == "<module>" and f"{name}.".startswith("morphogen."):
            return True
        frame = frame.f_back
    return False


def load_packages() -> None:
    """Load every package of the library (2 s)."""
    from pkgutil import iter_modules

    import morphogen

    with LOCK:
        for info in iter_modules(morphogen.__path__, "morphogen."):
            if info.ispkg:
                import_module(info.name)


def attributes(package: str, names: dict[str, str] | None = None) -> tuple:
    """The ``__getattr__`` and the ``__dir__`` of a package: its public modules that it does
    not import itself, and the ``names`` that it takes from other modules (name -> module)."""
    names = names or {}

    def __getattr__(name: str):
        from importlib.util import find_spec

        if name in names:
            found = getattr(load(names[name]), name)
            setattr(sys.modules[package], name, found)
            return found
        if not name.startswith("_") and find_spec(f"{package}.{name}") is not None:
            return load(f"{package}.{name}")
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        from pkgutil import iter_modules

        module = sys.modules[package]
        modules = {m.name for m in iter_modules(module.__path__) if not m.name.startswith("_")}
        return sorted(set(vars(module)) | set(names) | modules)

    return __getattr__, __dir__
