"""The options of a call that a mapping gives, read by the signature of the function
(``_utils.read_numbers``, ``read_options``): most sections of the configurations are read so."""

from __future__ import annotations

import datetime
import inspect
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from morphogen._utils import json_text, read_numbers, read_options, to_jsonable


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


def test_the_numbers_and_the_dates_of_a_record():
    """Those that JSON has no type for. A long double stopped the record, a date in nanoseconds
    (the unit of pandas) was an integer, a whole decimal was rounded as soon as no float holds it.
    What an array holds is as in an array of floats: its numbers that are not finite stay so."""
    day = np.datetime64("2026-12-23")
    assert to_jsonable([day, *(day.astype(f"M8[{unit}]") for unit in ("s", "us", "ns"))]) == [
        "2026-12-23", *["2026-12-23 00:00:00"] * 3]  # fmt: skip
    assert to_jsonable(np.array([day, None], dtype="M8[ns]")) == ["2026-12-23 00:00:00", None]
    long = np.longdouble
    assert json_text([long(0.5), np.array([1, 2.5], dtype=long), long("inf")]) == (
        "[0.5, [1.0, 2.5], Infinity]")  # fmt: skip
    with pytest.raises(TypeError, match="not JSON serializable"):  # (no recursion without end)
        json_text(np.clongdouble(1j))
    for whole in (2**53 + 1, -(2**53) - 1, 10**400, -(10**400)):  # (no float holds them)
        assert to_jsonable([Decimal(whole), Fraction(whole)]) == [whole, whole]
    others = [*map(Decimal, ("0.1", "1e-400", "nan")), Fraction(3), -Fraction(10**400, 3)]
    assert json_text(others) == "[0.1, 0.0, NaN, 3.0, -Infinity]"
    objects = np.array([1, None, np.nan, Decimal("0.5"), long(2)], dtype=object)
    rows = np.array([(1, np.nan)], dtype=[("n", int), ("x", float)])
    assert repr(to_jsonable([objects, rows])) == "[[1, None, nan, 0.5, 2.0], [[1, nan]]]"
    # the columns of a table, one by one: dates, long doubles, arrays and tables in it
    columns = [("n", ">i4"), ("at", "M8[ns]"), ("x", long, (2,)), ("in", [("to", "M8[ps]")])]
    table = np.array([(1, "2026-12-23", (0.5, np.inf), ("1970-01-02",))], dtype=columns)
    row = [1, "2026-12-23 00:00:00", [0.5, np.inf], ["1970-01-02 00:00:00"]]
    assert to_jsonable(table) == [row] and to_jsonable(table[0]) == row
