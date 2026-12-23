"""``njit`` and ``prange`` of Numba for the kernels of the package, with caches on disk that
follow all that a kernel compiles in.

Numba compiles the kernels that a kernel calls, and the constants that it reads, into its
machine code, but takes its cache as fresh as long as the file that defines it does not
change. A kernel corrected in another module, by an upgrade of the package or in a working
copy, would leave the caches of its callers as they are, and them the old code running,
without a message. The keys of the caches of :func:`njit` hold in addition the code of the
kernels that are compiled in, through all the modules, and the values of the constants: where
one of them changes, the kernel is compiled again.

A kernel does not look whether an index is in its array: it reads and writes beyond it in
silence. With the variable ``NUMBA_BOUNDSCHECK=1`` of the environment, all of them look (an
IndexError; from a parallel loop, a SystemError), slower, and from caches of their own.
"""

from __future__ import annotations

import hashlib
from types import CodeType, FunctionType, ModuleType

import numba
import numpy as np
from numba import prange
from numba.core.caching import FunctionCache

__all__ = ["njit", "prange"]

_PACKAGE = __name__.partition(".")[0]
_CONSTANTS = (bool, int, float, complex, str, bytes, type(None), np.generic)


def njit(*args, **options):
    """``numba.njit``, whose cache (``cache=True``) follows what the kernel compiles in."""
    if args and isinstance(args[0], FunctionType):  # @njit without parentheses
        return numba.njit(*args, **options)
    compiled = numba.njit(*args, **options)

    def decorate(function):
        kernel = compiled(function)
        cache = getattr(kernel, "_cache", None)  # (none where the compilation is disabled)
        if type(cache) is FunctionCache:
            cache.__class__ = _KernelCache
        return kernel

    return decorate


class _KernelCache(FunctionCache):
    """The cache of a kernel, whose keys hold a digest of what is compiled into it."""

    def _index_key(self, sig, codegen):
        checked = bool(numba.config.BOUNDSCHECK)  # (a variable of the environment)
        return (*super()._index_key(sig, codegen), compiled_in(self._py_func), checked)


def compiled_in(function) -> str:
    """A digest of what Numba compiles into a kernel besides its own code: the code of the
    kernels that it calls, of those that they call..., and the values of the constants that
    they all read. All of them are bound once the kernel can be compiled."""
    digest, seen, left = hashlib.sha256(), {function}, [function]

    def add(name, value) -> None:
        if isinstance(value, np.ndarray):
            digest.update(f"{name}={value.dtype.str}{value.shape}".encode() + value.tobytes())
        elif isinstance(value, _CONSTANTS):
            digest.update(f"{name}={value!r};".encode())
        elif isinstance(value, (tuple, list)):
            for k, item in enumerate(value):
                add(f"{name}.{k}", item)
        else:  # a kernel, an intrinsic (the function that defines it) or another function
            source = getattr(value, "py_func", None) or getattr(value, "_defn", value)
            if isinstance(source, FunctionType) and source.__module__.startswith(_PACKAGE):
                digest.update(f"{name}: {getattr(value, 'targetoptions', None)};".encode())
                if source not in seen:
                    seen.add(source)
                    left.append(source)

    while left:
        source = left.pop()
        code = _codes(source.__code__)
        if source is not function:
            digest.update(repr([_text(c, source.__doc__) for c in code]).encode())
        names = sorted({name for c in code for name in c.co_names})
        for name in names:
            value = source.__globals__.get(name)
            if isinstance(value, ModuleType):  # module.kernel, module.CONSTANT
                if value.__name__.startswith(_PACKAGE):
                    for attribute in names:
                        if hasattr(value, attribute):
                            add(f"{name}.{attribute}", getattr(value, attribute))
            elif value is not None:
                add(name, value)
    return digest.hexdigest()


def _codes(code: CodeType) -> list[CodeType]:
    """The code of a function and of those that it defines."""
    inner = (c for c in code.co_consts if isinstance(c, CodeType))
    return [code, *(each for c in inner for each in _codes(c))]


def _text(code: CodeType, doc: str | None) -> tuple:
    """What a code object computes, wherever it stands in its file."""
    constants = [
        sorted(map(repr, c)) if isinstance(c, frozenset) else repr(c)
        for c in code.co_consts
        if not isinstance(c, CodeType) and (c is None or c != doc)
    ]
    return code.co_code, constants, code.co_names, code.co_varnames, code.co_freevars
