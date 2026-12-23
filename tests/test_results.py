"""Database of the configurations tested and their results, filters and Ashby charts."""

import datetime
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from morphogen import cli, pipeline
from morphogen.config import load_config
from morphogen.homogenization.materials import Material
from morphogen.results import (
    OTHER,
    ResultsDatabase,
    ashby_chart,
    ashby_points,
    axis_label,
    default_axes,
    flatten,
    matches,
    parse_condition,
    write_records,
)


def test_flatten_and_conditions():
    flat = flatten({"model": {"type": "tpms", "cell_size": [1, 2]}, "seed": 3})
    assert flat == {"model.type": "tpms", "model.cell_size": "[1, 2]", "seed": 3}
    assert parse_condition("solid_fraction <= 0.3") == ("solid_fraction", "<=", 0.3)
    assert parse_condition("model.type in gyroid, octet") == (
        "model.type",
        "in",
        ["gyroid", "octet"],
    )
    assert parse_condition("domain.periodic == true")[2] is True
    record = {"model.type": "tpms", "solid_fraction": 0.2, "domain.periodic": True, "n": 3.0}
    assert matches(record, ["model.type == tpms", "solid_fraction < 0.25", "n == 3"])
    assert matches(record, ["domain.periodic == true", "model.type ~ tp*", "missing != 1"])
    assert not matches(record, ["model.type in voronoi,laguerre"])
    assert not matches(record, ["missing == 1"]) and not matches(record, ["model.type > 1"])
    assert matches(record, ["model.type not in voronoi", "missing not in 1"])
    with pytest.raises(ValueError, match="key OP value"):
        parse_condition("solid_fraction")
    # a run is named by a text, whatever it looks like
    named = {"run_name": "1.10", "n": 2026}
    for condition in ("run_name == 1.10", "run_name == '1.10'", "run_name in 7, 1.10",
                      "run_name ~ 1.1*", "run_name != 1.1", "n == 2026.0", "n ~ 2026"):  # fmt: skip
        assert matches(named, [condition]), condition
    assert not matches(named, ["run_name == 1.1"])


def lattice_run(tmp_path, name, cell, fraction, database):
    cfg = {
        "model": {"type": "strut_lattice", "cell": cell, "volume_fraction": fraction},
        "domain": {"size": 1.0, "periodic": True},
        "seed": 1,
        "voxels": {"shape": 12},
        "homogenization": {
            "method": "fft",
            "materials": {0: "void", 1: {"young": 200.0, "poisson": 0.3, "density": 7.8}},
            "properties": ["stiffness"],
            "tolerance": 1e-6,
        },
        "outputs": {"directory": str(tmp_path / name), "name": cell, "database": str(database)},
    }
    return pipeline.run(load_config(cfg))


def test_database_of_runs(tmp_path):
    db_path = tmp_path / "results.db"
    for cell, phi in (("octet", 0.2), ("octet", 0.35), ("kelvin", 0.3)):
        lattice_run(tmp_path, f"{cell}_{phi}", cell, phi, db_path)
    with ResultsDatabase(db_path) as db:
        runs = db.runs()
        assert [r["name"] for r in runs] == ["octet", "octet", "kelvin"]
        records = db.records()
        assert len(records) == 3 and all(r["model.type"] == "strut_lattice" for r in records)
        octet = db.records(["model.cell == octet", "solid_fraction > 0.25"])
        assert len(octet) == 1 and octet[0]["model.volume_fraction"] == 0.35
        e = octet[0]["stiffness.periodic.E1.relative"]
        assert 0 < e < octet[0]["solid_fraction"]  # below the rule of mixtures
        assert octet[0]["density"] == pytest.approx(7.8 * octet[0]["solid_fraction"])
        keys = db.keys()
        assert keys["solid_fraction"]["numeric"] and not keys["model.cell"]["numeric"]
        # adding a run again replaces it; runs are removed by id, path or name
        db.add_run(tmp_path / "octet_0.2", name="again")
        assert len(db.runs()) == 3 and db.runs()[-1]["name"] == "again"
        assert db.remove("kelvin") == 1 and db.remove(runs[1]["id"]) == 1
        assert len(db.records()) == 1
        n = db.add_records([{"realization": 0, "x": 1.0}], name="external")
        assert n == 1 and db.records(["run_name == external"])[0]["x"] == 1.0
        with pytest.raises(ValueError, match=r"run\.json"):
            db.add_run(tmp_path)
    out = write_records(records, tmp_path / "table.csv", ["run_name", "solid_fraction"])
    assert out.read_text(encoding="utf-8").splitlines()[0] == "run_name,solid_fraction"


def test_database_of_a_study_of_several_sizes(tmp_path):
    """Each size of an RVE study numbers its realizations from 0: a record for each of them."""
    db_path = tmp_path / "results.db"
    pipeline.run(
        load_config(
            {
                "model": {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.3},
                "seed": 1,
                "voxels": {"voxel_size": 0.25},
                "rve": {"sizes": [2.0, 3.0], "realizations": [3, 2], "bootstrap": 0},
                "outputs": {"directory": str(tmp_path / "study"), "database": str(db_path)},
            }
        )
    )
    with ResultsDatabase(db_path) as db:
        records = db.records()
        assert [(r["size"], r["realization"]) for r in records] == [
            (2.0, 0), (2.0, 1), (2.0, 2), (3.0, 0), (3.0, 1)
        ]  # fmt: skip
        assert db.runs()[0]["records"] == 5
        # the rows of a split run come task by task; one that was computed twice counts once
        rows = [{"realization": k, "x": float(k)} for k in (0, 2, 1, 2)]
        assert db.add_records(rows, name="split") == 3
        assert [r["x"] for r in db.records(["run_name == split"])] == [0.0, 1.0, 2.0]


def test_values_given_from_python():
    """A configuration and rows made in Python hold values that JSON has not: a path, an array, a
    set, a number of NumPy, a fraction, a date, a material. Those of a mapping or a set stopped the
    writing of the run."""
    day, steel = datetime.date(2026, 12, 23), {"young": 200.0, "poisson": 0.3}
    config = {
        "model": {"file": Path("grains.npy"), "phases": {2, 1}, "share": Fraction(1, 4)},
        "domain": {"size": np.array([4, 4, 2])},
        "homogenization": {"materials": {np.int64(0): "void", 1: Material(**steel)}},
    }
    row = {"realization": np.int64(0), "x": np.float32(0.5), "y": np.nan, "z": np.inf, "day": day,
           "days": np.array([day, None], dtype="datetime64[D]"), "since": np.datetime64(day),
           "files": np.array([Path("a"), Fraction(1, 2)])}  # fmt: skip
    with ResultsDatabase(":memory:") as db:
        assert db.add_records([row], name=day, path=Path("runs/a"), config=config) == 1
        assert [(r["name"], r["path"]) for r in db.runs()] == [("2026-12-23", str(Path("runs/a")))]
        record = db.records(["x == 0.5", "model.phases == [1, 2]", "domain.size == [4, 4, 2]"])[0]
        assert record["model.file"] == "grains.npy" and record["model.share"] == 0.25
        assert record["homogenization.materials.0"] == "void"
        assert record["homogenization.materials.1.young"] == 200.0
        assert record["day"] == "2026-12-23" and np.isnan(record["y"]) and record["z"] == np.inf
        assert record["days"] == ["2026-12-23", None] and record["since"] == "2026-12-23"
        assert record["files"] == ["a", 0.5]
        # the same path, as a text: the run is replaced
        db.add_records([row], name="again", path=str(Path("runs/a")))
        assert [r["name"] for r in db.runs()] == ["again"] and db.remove(Path("runs/a")) == 1


def test_runs_named_like_numbers():
    """``remove`` takes the path, the name or the id of a run; it took a name that is a number for
    the id of another run. A text that means several runs is refused, a whole number is an id."""
    with ResultsDatabase(":memory:") as db:
        for name in ("steel", "1", "2026", "007", "steel"):
            db.add_records([{"realization": 0}], name=name, path=f"{name}/{len(db.runs())}")
        with pytest.raises(ValueError, match="1 is the id of run 1 and the name of run 2: give "
                                             "the whole path"):  # fmt: skip
            db.remove("1")
        assert [db.remove(run) for run in ("2026", "007", 7, "7", "1/1")] == [1, 1, 0, 0, 1]
        assert [r["name"] for r in db.runs()] == ["steel", "steel"]
        assert db.remove("1") == 1 and db.remove("steel") == 1 and not db.runs()


def test_a_text_that_is_the_folder_of_a_run_and_the_name_of_another(tmp_path, monkeypatch):
    """It removed both."""
    monkeypatch.chdir(tmp_path)
    with ResultsDatabase(":memory:") as db:
        for folder, name in (("a", "first"), ("b", "a"), ("c", "c"), ("d", "same"), ("e", "same")):
            db.add_records([{"realization": 0}], name=name, path=str(tmp_path / folder))
        with pytest.raises(ValueError, match="a is the path of run 1 and the name of run 2: give"):
            db.remove("a")
        assert len(db.runs()) == 5
        removed = [db.remove(run) for run in (str(tmp_path / "a"), "a", "c", "same", "gone")]
        assert removed == [1, 1, 1, 2, 0] and not db.runs()


def synthetic(n_families=4, per=5, seed=0):
    rng = np.random.default_rng(seed)
    records = []
    for f in range(n_families):
        for k in range(per + f):  # families of different sizes
            phi = float(rng.uniform(0.05, 0.5))
            records.append(
                {
                    "run_name": f"run{f}",
                    "realization": k,
                    "model.type": f"family{f}",
                    "solid_fraction": phi,
                    "stiffness.periodic.E1.relative": phi ** (1 + f / 3),
                }
            )
    records.append({"model.type": "broken", "solid_fraction": 0.1})  # no property: left out
    return records


def test_ashby_points():
    records = synthetic()
    assert default_axes(records) == ("solid_fraction", "stiffness.periodic.E1.relative")
    data = ashby_points(records)
    names = [g["name"] for g in data["groups"]]
    # the three largest families in colour, the others folded
    assert names == ["family3", "family2", "family1", OTHER]
    assert data["groups"][-1]["members"] == ["family0"]
    assert sum(len(g["points"]) for g in data["groups"]) == len(records) - 1
    data = ashby_points(records, groups=["family0"], by="model.type")
    assert data["groups"][0]["name"] == "family0"
    one = ashby_points(records, by=None)
    assert len(one["groups"]) == 1 and one["groups"][0]["slot"] == 0
    linear = ashby_points([{"a": -1.0, "b": 2.0}], "a", "b", None, log=False)
    assert len(linear["groups"][0]["points"]) == 1
    assert ashby_points([{"a": -1.0, "b": 2.0}], "a", "b", None)["groups"] == []
    with pytest.raises(ValueError, match="relative property"):
        default_axes([{"x": 1.0}])
    assert axis_label("stiffness.periodic.E1.relative") == (
        "Relative Young's modulus E1 (E / Es, periodic)"
    )
    assert axis_label("bulk_modulus.kubc.normalized").startswith("Normalized bulk modulus")
    assert axis_label("solid_fraction").startswith("Relative density")


def test_ashby_charts(tmp_path):
    pytest.importorskip("matplotlib")
    records = synthetic()
    for name, theme in (("chart.png", "light"), ("chart.svg", "dark")):
        path = ashby_chart(records, tmp_path / name, theme=theme, title="Lattices")
        assert path.stat().st_size > 1000
    svg = (tmp_path / "chart.svg").read_text(encoding="utf-8")
    assert "Lattices" in svg and "n = 1" in svg and "family3" in svg
    ashby_chart(records, tmp_path / "one.png", by=None, log=False)
    with pytest.raises(ValueError, match="no record"):
        ashby_chart(records, tmp_path / "x.png", "missing", "solid_fraction")
    with pytest.raises(ValueError, match="theme"):
        ashby_chart(records, tmp_path / "x.png", theme="blue")


def test_cli_database_and_chart(tmp_path, capsys):
    db = tmp_path / "r.db"
    run = lattice_run(tmp_path, "octet", "octet", 0.25, tmp_path / "unused.db")
    assert cli.main(["db", "add", str(run), "--db", str(db)]) == 0
    assert cli.main(["db", "list", "--db", str(db), "--json"]) == 0
    capsys.readouterr()
    assert cli.main(["db", "list", "--db", str(db), "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["records"] == 1 and listing["runs"][0]["name"] == "octet"
    for cell, count in (("octet", 1), ("kelvin", 0)):  # (the runs that hold such a record)
        args = ["db", "list", "--db", str(db), "--json", "--where", f"model.cell == {cell}"]
        assert cli.main(args) == 0
        listing = json.loads(capsys.readouterr().out)
        assert listing["records"] == len(listing["runs"]) == count
    assert cli.main(["db", "keys", "--db", str(db), "--where", "model.cell == octet"]) == 0
    assert "solid_fraction" in capsys.readouterr().out
    out = tmp_path / "all.csv"
    assert cli.main(["db", "export", "--db", str(db), "-o", str(out)]) == 0
    assert "model.cell" in out.read_text(encoding="utf-8").splitlines()[0]
    if pytest.importorskip("matplotlib"):
        chart, table = tmp_path / "a.svg", tmp_path / "points.csv"
        args = ["ashby", "--db", str(db), "-o", str(chart), "--table", str(table)]
        assert cli.main(args) == 0
        assert chart.exists() and table.read_text(encoding="utf-8").count("\n") == 2
    assert cli.main(["db", "remove", "1", "--db", str(db)]) == 0
    assert cli.main(["db", "remove", "1", "--db", str(db)]) == 2
    assert cli.main(["ashby", "--db", str(db), "-o", str(tmp_path / "b.png")]) == 2
    assert "no record" in capsys.readouterr().err
    # a run recorded through the command line
    cfg = tmp_path / "c.yaml"
    run_cfg = json.loads((run / "run.json").read_text(encoding="utf-8"))["config"]
    run_cfg["outputs"] = {"directory": str(tmp_path / "again"), "name": "again"}
    cfg.write_text(json.dumps(run_cfg))
    assert cli.main(["run", str(cfg), "--db", str(db), "-q"]) == 0
    with ResultsDatabase(db) as d:
        assert [r["name"] for r in d.runs()] == ["again"]
