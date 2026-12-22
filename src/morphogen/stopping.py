"""Cooperative stops of long computations, and the progress of their steps.

A thread that runs a computation it may have to stop (a job of the interface) runs it
under :func:`stoppable` with an event; the long loops of morphoGen (the iterations of the
conjugate gradients, the realizations of a run, the steps the tools of the interface
report) call :func:`checkpoint`, which raises :class:`Stopped` once the event is set. A
stop thus takes effect at the next checkpoint, never in the middle of a step; elsewhere
(no event, another thread) :func:`checkpoint` does nothing.

The solvers that go by steps, along a loading path or in time, call :func:`step` at each
step that they attempt: a checkpoint, which also tells the job how far they are (they need
no callback for that).

:class:`Stopped` derives from :class:`BaseException`, as :class:`KeyboardInterrupt` does,
so that the handlers of :class:`Exception` that fall back on another method (a GPU on the
CPU, a solver on another) let it through."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_local = threading.local()


class Stopped(BaseException):
    """A computation asked to stop (raised by :func:`checkpoint`)."""


@contextmanager
def stoppable(
    event: threading.Event, report: Callable[[float, str], object] | None = None
) -> Iterator[threading.Event]:
    """Run the block with ``event`` as the stop of the computations of this thread and
    ``report(fraction, message)`` as what their steps tell (:func:`step`); the innermost
    when nested."""
    previous = getattr(_local, "event", None), getattr(_local, "report", None)
    _local.event, _local.report = event, report
    try:
        yield event
    finally:
        _local.event, _local.report = previous


def requested() -> bool:
    """Whether the computation of this thread was asked to stop."""
    event = getattr(_local, "event", None)
    return event is not None and event.is_set()


def checkpoint() -> None:
    """Raise :class:`Stopped` if the computation of this thread was asked to stop."""
    if requested():
        raise Stopped("stopped on request")


def step(fraction: float, message: str = "") -> None:
    """A step that a solver is about to attempt: a :func:`checkpoint`, which tells the job of
    this thread how far the solver is, the ``fraction`` of its path behind it (0 to 1) and a
    short ``message`` ("step 3 of 10"). Nothing outside a job."""
    checkpoint()
    report = getattr(_local, "report", None)
    if report is not None:
        report(min(max(fraction, 0.0), 1.0), message)
