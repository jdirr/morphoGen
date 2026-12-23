"""The options of a call that a mapping gives, read by the signature of the function
(``_utils.read_numbers``, ``read_options``): most sections of the configurations are read so."""

from __future__ import annotations

import datetime
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from morphogen._utils import read_numbers, read_options, to_jsonable


def run(size: float, count: int = 3, tolerance=1e-3, *, shift: float | None = 0.25,
        kind: str = "grid", shape=(1, 2), closed=False, free: bool | list = False,
        steps: int = 5, least: float | None = None):  # fmt: skip
    """A function with an option of every sort."""


def test_an_option_left_empty_has_its_default():
    """Of every sort: a number, a name, a list, a switch. None stays where the annotation allows
    it: it means something there (no shift). A name or a list left empty was given as None."""
    empty = dict.fromkeys(inspect.signature(run).parameters)
    del empty["size"]
    assert read_options("run", {"size": 1.0, **empty}, run) == {
        "size": 1.0, "shift": None, "least": None}  # fmt: skip
    with pytest.raises(ValueError, match="run: size missing"):
        read_options("run", {"count": 2}, run)
    with pytest.raises(ValueError, match=r"run\.size: expected a number, got None"):
        read_options("run", {"size": None, "count": 2}, run)


def test_the_numbers_and_the_switches_of_a_call():
    """Numbers written as texts, whole numbers written ``2.0``, switches written 0 or 1; an
    argument that takes a list too (``free``) is given as it is."""
    given = {"size": "2e-2", "count": 2.0, "tolerance": 1, "closed": 1, "free": [22], "kind": "a"}
    read = read_options("run", given, run)
    assert read == {**given, "size": 0.02, "count": 2, "closed": True}
    assert type(read["count"]) is int and read["closed"] is True
    assert read_numbers("run", {"steps": np.inf}, run, limits=("steps",)) == {"steps": np.inf}
    for wrong, message in (
        ({"size": True}, r"run\.size: expected a number, got True"),
        ({"size": 1.0, "count": 2.7}, r"run\.count: expected an integer, got 2\.7"),
        ({"size": 1.0, "closed": "no"}, r"run\.closed: true or false, got 'no'"),
        ({"size": 1.0, "steps": np.inf}, r"run\.steps: expected an integer"),
        ({"size": 1.0, "shfit": 1.0}, r"run: unknown keys \['shfit'\].*'shift'"),
        ([1.0], "run: a mapping of its options"),
    ):
        with pytest.raises(ValueError, match=message):
            read_options("run", wrong, run)


def test_what_a_record_holds():
    """Paths, dates and arrays given from Python are written in the record of a run. A folder
    given as a ``Path`` stopped the run by a ``TypeError`` once its results were computed."""
    given = {"directory": Path("out") / "a", "day": datetime.date(2026, 12, 23), 1: np.arange(2),
             "sizes": (np.float32(0.5), np.inf), "none": None}  # fmt: skip
    assert json.loads(json.dumps(to_jsonable(given))) == {
        "directory": str(Path("out") / "a"), "day": "2026-12-23", "1": [0, 1],
        "sizes": [0.5, "inf"], "none": None}  # fmt: skip
