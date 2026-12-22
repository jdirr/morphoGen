"""Configuration files, pipeline runs and the command-line interface."""

import copy
import errno
import itertools
import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import morphogen as mg
from morphogen import cli, pipeline
from morphogen.cli.catalog import read_templates
from morphogen.config import FILE_KINDS, ConfigError, file_kind, load_config, read_config_file
from morphogen.laser import load_laser_config
from morphogen.lattices.run import load_lattice_config
from morphogen.optimization import OBJECTIVES, load_optimization_config
from morphogen.optimization.fracture import load_fracture_config
from morphogen.structures.run import load_structure_config

#: The loader of each kind of configuration file of the templates, and what it must give
LOADERS = {
    "model": (load_config, lambda cfg: cfg.model.name in mg.list_models()),
    "laser_sheet": (load_laser_config, lambda cfg: cfg.case.material.name),
    "lattice": (load_lattice_config, lambda cfg: cfg.conditions and cfg.structure.n_struts),
    "fracture_design": (
        load_fracture_config,
        lambda cfg: cfg.settings["objective"] in ("work", "peak", "modulus"),
    ),
    "optimization": (
        load_optimization_config,
        lambda cfg: cfg.optimization.objective in OBJECTIVES,
    ),
    "structure": (load_structure_config, lambda cfg: cfg.conditions),
}


def _small(name: str, tmp_path) -> dict:
    """Template configuration scaled down for tests."""
    text = read_templates()[name]
    cfg = yaml.safe_load(text)
    cfg["outputs"]["directory"] = str(tmp_path / name)
    return cfg


def test_all_templates_are_valid(tmp_path):
    templates = read_templates()
    assert {
        "boolean_spheres",
        "poisson_fibers",
        "voronoi",
        "tpms",
        "rve_poisson_fibers",
        "rve_voronoi_windows",
    } <= set(templates)
    for name, text in templates.items():
        data = yaml.safe_load(text)
        load, right = LOADERS[file_kind(data)]
        assert right(load(data, base_dir=tmp_path)), name


#: A file of a kind that has no template
FILES = {"learning": "learning: {material: {young: 1.0, poisson: 0.3}}\n"}


@pytest.mark.parametrize("kind", FILE_KINDS)
def test_a_file_of_another_command_names_its_own(kind, tmp_path, capsys):
    """Every command that runs a configuration, given a file of another one, names the
    command of the file: ``morphogen run`` sent the laser sheets to ``morphogen optimize``,
    which answered with a list of keys."""
    files = [t for t in read_templates().values() if file_kind(yaml.safe_load(t)) == kind]
    command = FILE_KINDS[kind][1]
    others = {name for _, name in FILE_KINDS.values()} - {command}
    for text in files[:9] or [FILES[kind]]:
        (tmp_path / "file.yaml").write_text(text, encoding="utf-8")
        for other in sorted(others):
            assert cli.main([other, str(tmp_path / "file.yaml")]) == 2, other
            assert f"run it with 'morphogen {command}'" in capsys.readouterr().err, other
    assert [p.name for p in tmp_path.iterdir()] == ["file.yaml"]


def test_what_a_run_leaves_is_no_configuration(tmp_path, capsys):
    """The geometry that a run saved and its manifest have a model too: they are not the file
    of ``morphogen run``."""
    model = {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.2}
    outputs = {"directory": str(tmp_path), "name": "s", "geometry": ["json"]}
    config = {"model": model, "domain": {"size": 4.0}, "seed": 1, "outputs": outputs}
    pipeline.run(load_config(config))
    for name, what in (("s_0000", "the geometry of a realization"), ("run", "under 'config'")):
        for command in sorted({name for _, name in FILE_KINDS.values()}):
            assert cli.main([command, str(tmp_path / f"{name}.json")]) == 2, command
            error = capsys.readouterr().err
            assert what in error and "run it with" not in error, command


#: Wrong values of a key of a configuration (each is right for some of the keys)
WRONG = ("text", -1, 0.5, True, None, [], [1, 2], ["a", "b"], {}, {"a": 1}, [[1], {"b": 2}],
         float("nan"))  # fmt: skip


def _places(data, at=()):
    """The keys of a configuration and the items of its lists: their paths."""
    items = ()
    if isinstance(data, (dict, list)):
        items = data.items() if isinstance(data, dict) else enumerate(data)
    for key, value in items:
        yield (*at, key)
        yield from _places(value, (*at, key))


@pytest.mark.parametrize("kind", LOADERS)
def test_a_wrong_value_is_refused_by_name(kind, tmp_path):
    """Every key of every template, given in turn one of the values of WRONG: a
    configuration, or a :class:`ConfigError` that names the key or its section.
    ``domain: 5`` or ``analysis: true`` ended in a TypeError of ``dict``."""
    load, turn, seen, refused = LOADERS[kind][0], itertools.cycle(WRONG), set(), 0
    for name, text in read_templates().items():
        data = yaml.safe_load(text)
        if file_kind(data) != kind:
            continue
        model = data["model"]["type"] if kind == "model" else None
        for place in _places(data):
            shape = tuple("*" if isinstance(key, int) else key for key in place)
            if (shape, model if place[0] == "model" else None) in seen:
                continue  # the same key of another template
            seen.add((shape, model if place[0] == "model" else None))
            wrong, value = copy.deepcopy(data), next(turn)
            parent = wrong
            for key in place[:-1]:
                parent = parent[key]
            parent[place[-1]] = copy.deepcopy(value)
            where = f"{name}: {'.'.join(map(str, place))} = {value!r}"
            try:
                load(wrong, base_dir=tmp_path)
            except ConfigError as exc:
                refused += 1
                names = [str(key) for key in place if not isinstance(key, int)]
                # a section without a value is one that is not given
                assert value is None or any(n in str(exc) for n in names), f"{where}: {exc}"
            except Exception as exc:
                pytest.fail(f"{where}: {type(exc).__name__}: {exc}")
    assert refused > len(seen) / 3


#: The names of a configuration that are those of its author, or of a library that is not here
FREE_NAMES = {
    ("homogenization", "paths"),
    ("homogenization", "loadings"),
    ("homogenization", "ntfa", "training"),
    ("laser_sheet", "compare"),
    ("model", "arguments"),  # (of the generators of microgen)
}


@pytest.mark.parametrize("kind", LOADERS)
def test_a_misspelled_key_is_refused(kind, tmp_path):
    """Every key of every template, misspelled in turn: the file is refused by a message that
    names it. The keys that the program passed over changed a study without a word (the span
    of the bending of a sheet, the axis of a hole), or stopped it once the first computations
    were done (a constraint of an optimization)."""
    load, seen = LOADERS[kind][0], set()
    for name, text in read_templates().items():
        data = yaml.safe_load(text)
        if file_kind(data) != kind:
            continue
        model = data["model"]["type"] if kind == "model" else None
        for place in _places(data):
            shape = tuple("*" if isinstance(key, int) else key for key in place)
            shape = (shape, model if place[0] == "model" else None)
            if isinstance(place[-1], int) or place[:-1] in FREE_NAMES or shape in seen:
                continue
            if place == (kind,):  # (the section that says what the file is)
                continue
            seen.add(shape)
            wrong, key = copy.deepcopy(data), place[-1]
            parent = wrong
            for above in place[:-1]:
                parent = parent[above]
            renamed = [(f"{k}_x" if k == key else k, value) for k, value in parent.items()]
            parent.clear()
            parent.update(renamed)
            with pytest.raises(ConfigError, match=key):
                load(wrong, base_dir=tmp_path)
                pytest.fail(f"{name}: {'.'.join(map(str, place))} misspelled is accepted")
    assert seen


@pytest.mark.parametrize("kind", LOADERS)
def test_a_number_is_one_when_the_file_is_read(kind, tmp_path):
    """Every number of every template replaced by a text, then by a list of them: refused when
    the file is read. Some stopped the run once its longest computation was done: the steps
    of the certification of a design against fracture, the resolution of a filling."""
    load, seen = LOADERS[kind][0], set()
    for name, text in read_templates().items():
        data = yaml.safe_load(text)
        if file_kind(data) != kind:
            continue
        model = data["model"]["type"] if kind == "model" else None
        for place in _places(data):
            shape = tuple("*" if isinstance(key, int) else key for key in place)
            shape = (shape, model if place[0] == "model" else None)
            if shape in seen or place[:-1] == ("model", "arguments"):  # (those of microgen)
                continue
            for value in ("many", [["many"]]):
                wrong = copy.deepcopy(data)
                parent = wrong
                for above in place[:-1]:
                    parent = parent[above]
                number = parent[place[-1]]
                if isinstance(number, bool) or not isinstance(number, (int, float)):
                    break
                seen.add(shape)
                parent[place[-1]] = value
                with pytest.raises(ConfigError):
                    load(wrong, base_dir=tmp_path)
                    pytest.fail(f"{name}: {'.'.join(map(str, place))} = {value} is accepted")
    assert seen


@pytest.mark.parametrize(
    ("place", "value", "message"),
    [
        ("part", {"box": {"size": 4.0, "orgin": [1, 0, 0]}}, "part.box: unknown keys ['orgin']"),
        ("part", {"tube": {"radius": 2.0, "length": 9.0}}, "missing keys ['inner_radius']"),
        ("part", {"box": 4.0, "sphere": {"radius": 1.0}}, "one shape of box"),
        ("part", {"box": 4.0, "holes": [{"center": [2, 2], "radius": 1.0, "axis": "w"}]},
         "part.holes[0].axis: x, y or z, got 'w'"),
        ("material.architecture.model", {"type": "tpms", "surface": "gyroide"}, "gyroide"),
        ("material.architecture.solid", "steeel", "steeel"),
        ("material.architecture.volume_fraction", 1.3, "volume_fraction: between 0 and 1"),
        ("material", {"young": 1.0, "poison": 0.3}, "poison"),
        ("material.rotation", {"axis": [0, 0, 0], "angle": 10}, "rotation.axis"),
        ("part", {"box": [4.0, 0.0, 1.0]}, "part.box.size: values must be positive"),
        ("part", {"sphere": {"radius": 2.0, "center": [0, 1]}}, "center: three coordinates"),
        ("part", {"tube": {"radius": 2.0, "length": 9.0, "inner_radius": 2.0}}, "than the radius"),
        ("mesh", {"size": -1.0}, "structure.mesh.size: expected a positive number"),
        ("fill", {"model": {"type": "tpms"}, "resolution": "fine"}, "structure.fill.resolution"),
        ("local", {"points": "all"}, "structure.local.points: expected an integer"),
    ],
)  # fmt: skip
def test_wrong_parts_and_materials_of_a_structure(place, value, message):
    """The simple part and the materials of a structure are checked when its file is read: the
    keys of the shape and of its holes, the model of an architecture with its relative density,
    its solid, the rotation; and a good one is accepted (a box given by its size alone)."""
    data = yaml.safe_load(read_templates()["structure_gyroid_beam"])
    data["structure"]["part"] = {"box": 40.0, "holes": [{"center": [20, 20], "radius": 5}]}
    assert load_structure_config(copy.deepcopy(data)).part == data["structure"]["part"]
    *above, key = place.split(".")
    parent = data["structure"]
    for name in above:
        parent = parent[name]
    parent[key] = value
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_structure_config(data)


def test_files_that_a_command_cannot_read(tmp_path, monkeypatch, capsys):
    """A folder, a binary file, a missing one, a YAML or JSON file with a missing brace:
    a message that names the file and the exit code 2, for the configurations and for the
    files given to the options; the materials may be in TOML, like a configuration."""
    monkeypatch.chdir(tmp_path)
    image = np.zeros((4, 4, 4), dtype=np.uint8)
    image[:2] = 1
    np.save("cube.npy", image)
    (tmp_path / "folder").mkdir()
    (tmp_path / "broken.yaml").write_text("model: {type: tpms\ndomain: {size: 1.0}\n")
    (tmp_path / "broken.json").write_text('{"model": {"type": "tpms"}')
    (tmp_path / "list.yaml").write_text("[1, 2]\n")
    (tmp_path / "materials.toml").write_text(
        "[materials.0]\nyoung = 1.0\npoisson = 0.3\n[materials.1]\nyoung = 2.0\npoisson = 0.3\n"
    )
    cube = ["homogenize", "cube.npy", "--property", "bulk_modulus"]
    phases = ["--material", "0=young:1,poisson:0.3", "--material", "1=young:2,poisson:0.3"]
    for file in ("folder", "cube.npy", "missing.yaml", "broken.yaml", "broken.json", "list.yaml"):
        for command in (["run"], ["optimize"], ["laser"], ["lattice"], ["structure"], ["learn"],
                        ["benchmark", "check"], [*cube, "--materials"],
                        [*cube, *phases, "--paths"]):  # fmt: skip
            code = cli.main([*command, file])
            printed = capsys.readouterr()
            assert code == 2 and file in printed.err, (command, file, printed.err)
    assert cli.main([*cube, "--materials", "materials.toml"]) == 0
    assert "bulk_modulus" in capsys.readouterr().out
    # a configuration is told by its suffix, before anything of the file is read
    (tmp_path / "part.stl").write_text("solid part\nendsolid part\n")
    assert cli.main(["run", "part.stl"]) == 2
    assert "part.stl: configuration files must be .yaml" in capsys.readouterr().err


@pytest.mark.parametrize("written", [
    '\ufeff{"0": {"young": 1.0}, "1": {"young": 2.0}}',  # the mark of the editors of Windows
    "{0: {young: 1.0}, 1: {young: 2.0}}",
    '{"0": {"young": 1.0}, "1": {"young": 2.0},}',
    '{"0": {"young": 1.0},  # the matrix\n "1": {"young": 2.0}}',
    '{\n\t"0": {"young": 1.0},\n\t"1": {"young": 2.0}\n}',  # (tabs: not YAML)
])  # fmt: skip
def test_json_written_by_hand(written, tmp_path):
    """The JSON files that only one of the two readers, that of JSON and that of YAML, takes."""
    (tmp_path / "materials.json").write_text(written, encoding="utf-8")
    data = read_config_file(tmp_path / "materials.json")
    assert {int(k): v["young"] for k, v in data.items()} == {0: 1.0, 1: 2.0}


def test_config_formats_and_errors(tmp_path):
    base = {
        "model": {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.2},
        "domain": {"size": 5.0},
    }
    (tmp_path / "c.json").write_text(json.dumps(base))
    (tmp_path / "c.toml").write_text(
        '[model]\ntype = "boolean_spheres"\nradius = 1.0\nvolume_fraction = 0.2\n'
        "[domain]\nsize = 5.0\n"
    )
    for ext in ("json", "toml"):
        cfg = load_config(tmp_path / f"c.{ext}")
        assert cfg.model == mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.2)
        assert cfg.outputs.directory == tmp_path / "morphogen_output"
    bad_cases = [
        ({**base, "colour": 1}, "unknown keys"),
        ({"domain": {"size": 1}}, "missing keys"),
        ({**base, "model": {"type": "nope"}}, "unknown model"),
        ({**base, "analysis": ["volume_fraction"]}, "voxels"),
        ({**base, "voxels": {"shape": 8, "voxel_size": 0.1}}, "exactly one"),
        ({**base, "outputs": {"image": ["png"]}}, "unknown value"),
        ({**base, "seed": -3}, "seed"),
        ({**base, "rve": {"sizes": [1, 2], "realizations": 2}}, "domain.size"),
        (
            {
                "model": base["model"],
                "rve": {"sizes": [1, 2], "realizations": [2]},
                "voxels": {"voxel_size": 0.1},
            },
            "one per size",
        ),
        (
            {
                "model": base["model"],
                "rve": {"sizes": [1, 2], "realizations": 2},
                "voxels": {"shape": 8},
            },
            "voxel_size",
        ),
        (
            {
                "model": {"type": "voronoi", "n_cells": 50},
                "rve": {"sizes": [1, 2], "realizations": 2},
                "voxels": {"voxel_size": 0.1},
            },
            "density",
        ),
    ]
    for data, message in bad_cases:
        with pytest.raises(ConfigError, match=message):
            load_config(data, base_dir=tmp_path)


def test_batch_run_outputs(tmp_path):
    cfg = _small("boolean_spheres", tmp_path)
    cfg["domain"]["size"] = 6.0
    cfg["voxels"] = {"shape": 24}
    cfg["outputs"]["mesh"] = {"formats": ["inp", "msh"], "phases": [1]}
    cfg["outputs"]["periodic_pairs"] = True
    outdir = pipeline.run(load_config(cfg))
    names = {p.name for p in outdir.iterdir()}
    for r in (0, 1):
        assert {
            f"spheres_000{r}.json",
            f"spheres_000{r}_spheres.csv",
            f"spheres_000{r}.vti",
            f"spheres_000{r}.inp",
            f"spheres_000{r}.msh",
            f"spheres_000{r}_periodic.csv",
        } <= names
    rows = pipeline.read_rows(outdir / "results.csv")
    assert [r["realization"] for r in rows] == [0, 1]
    assert 0.15 < rows[0]["volume_fraction"] < 0.45 and "specific_surface" in rows[0]
    manifest = json.loads((outdir / "run.json").read_text(encoding="utf-8"))
    assert manifest["theory"]["volume_fraction"] == pytest.approx(0.3)
    assert manifest["versions"]["morphogen"] == mg.__version__
    # the realization written to JSON regenerates the image exactly
    micro = mg.io.load_microstructure(outdir / "spheres_0001.json")
    img = mg.io.load_image(outdir / "spheres_0001.vti")
    assert np.array_equal(micro.voxelize(shape=24).data, img.data)


def test_split_runs_equal_single_run(tmp_path):
    cfg = _small("rve_poisson_fibers", tmp_path)
    cfg["rve"]["sizes"] = [6, 8]
    cfg["rve"]["realizations"] = [5, 4]
    whole = pipeline.collect_results(pipeline.run(load_config(cfg)))
    cfg["outputs"]["directory"] = str(tmp_path / "split")
    for task in range(3):
        pipeline.run(load_config(cfg), task_id=task, n_tasks=3)
    parts = pipeline.collect_results(tmp_path / "split")
    assert len(parts) == len(whole) == 9

    def key(r):
        return (r["size"], r["realization"])

    for a, b in zip(sorted(whole, key=key), sorted(parts, key=key), strict=True):
        assert a["volume_fraction"] == b["volume_fraction"]
    report = json.loads(
        (tmp_path / "rve_poisson_fibers" / "rve_report.json").read_text(encoding="utf-8")
    )
    vf = report["properties"]["volume_fraction"]
    # two sizes and a few realizations: the fit exists but is not meaningful; no RVE
    # size is given when the variance does not decrease with the volume (gamma <= 0)
    gamma = vf["fit"]["gamma"]
    assert np.isfinite(gamma) and len(vf["statistics"]) == 2
    assert bool(vf["rve"]) == (gamma > 0)
    with pytest.raises(ValueError):
        pipeline.run(load_config(cfg), task_id=3, n_tasks=3)


def test_window_study(tmp_path):
    cfg = _small("rve_voronoi_windows", tmp_path)
    cfg["rve"]["size"] = 12.0
    cfg["rve"]["window_sizes"] = [1, 2, 3]
    cfg["rve"]["min_volume"] = None
    outdir = pipeline.run(load_config(cfg))
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    rep = report["properties"]["volume_fraction"]
    assert report["method"] == "windows" and rep["fit"]["gamma_fixed"]
    assert 0.2 < rep["integral_range"] < 1.5  # 1.179 asymptotically (finite windows: less)
    assert (
        (outdir / "rve_report.md")
        .read_text(encoding="utf-8")
        .startswith("# RVE report (windows method)")
    )


def test_lattice_models_in_the_pipeline(tmp_path):
    cfg = _small("nucleation_growth", tmp_path)
    cfg["domain"]["size"] = 24.0
    cfg["model"]["nucleation_rate"] = 1e-3
    cfg["voxels"] = {"shape": 24}
    outdir = pipeline.run(load_config(cfg))
    row = pipeline.read_rows(outdir / "results.csv")[0]
    assert row["n_cells_present"] == row["n_grains"] > 5
    labels = mg.io.load_image(outdir / "grains_0000_labels.vti")
    micro = mg.io.load_microstructure(outdir / "grains_0000.json")
    assert np.array_equal(labels.data, micro.cell_labels)
    assert micro.orientations.shape == (row["n_grains"], 3)
    manifest = json.loads((outdir / "run.json").read_text(encoding="utf-8"))
    assert manifest["theory"]["avrami_exponent"] == 4.0
    cfg = _small("cellular_automaton", tmp_path)
    cfg["domain"]["size"] = 4.0
    cfg["voxels"] = {"shape": 16}
    row = pipeline.read_rows(pipeline.run(load_config(cfg)) / "results.csv")[0]
    assert row["steps"] <= 40 and 0.3 < row["volume_fraction"] < 0.7
    cfg["outputs"]["labels"] = ["vti"]
    with pytest.raises(ValueError, match="cell labels"):
        pipeline.run(load_config(cfg))


def test_cli_commands(tmp_path, capsys):
    cfg = _small("voronoi", tmp_path)
    cfg["model"]["n_cells"] = 20
    cfg["voxels"] = {"shape": 16}
    path = tmp_path / "v.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert cli.main(["run", str(path), "--seed", "4", "-q"]) == 0
    outdir = tmp_path / "voronoi"
    assert (outdir / "grains_0000_labels.vti").exists()
    assert (
        cli.main(
            ["analyze", str(outdir / "grains_0000_labels.vti"), "--measure", "cells", "--json"]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out.split("results written to")[-1].split("\n", 1)[1])
    assert out["n_cells_present"] <= 20
    assert cli.main(["models"]) == 0 and "boolean_spheres" in capsys.readouterr().out
    assert cli.main(["models", "tpms", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "tpms"
    assert cli.main(["template", "tpms", "-o", str(tmp_path / "t.yaml")]) == 0
    assert load_config(tmp_path / "t.yaml").model.name == "tpms"
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "numba" in out and "     rhino: " in out
    assert cli.main(["run", str(tmp_path / "missing.yaml")]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_fit_rule(tmp_path, capsys):
    """Image -> automaton rule -> configuration generating look-alike structures."""
    micro = mg.models.CellularAutomatonModel(steps=15).generate(mg.Domain.cube(24.0), seed=3)
    mg.io.save_image(micro.voxelize(), tmp_path / "target.vti")
    args = [
        "fit-rule",
        str(tmp_path / "target.vti"),
        "--lattice",
        "12",
        "--population",
        "8",
        "--generations",
        "3",
        "-o",
        str(tmp_path / "fitted.yaml"),
        "--json",
    ]
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rule"].startswith("B") and out["cost"] >= 0
    assert set(out["target"]) == set(out["fitted"]) >= {"volume_fraction", "correlation_1"}
    cfg = load_config(tmp_path / "fitted.yaml")
    assert cfg.model.rule == out["rule"] and cfg.voxels.shape == (24, 24, 24)
    cfg.outputs.directory = tmp_path / "fitted"
    rows = pipeline.read_rows(pipeline.run(cfg) / "results.csv")
    assert 0.0 <= rows[0]["volume_fraction"] <= 1.0
    assert cli.main(["fit-rule", str(tmp_path / "missing.vti")]) == 2


def test_cli_fit_rule_on_tilings(tmp_path, capsys):
    """Rules of automata on other tilings (--tiling): the counts of their neighbourhoods,
    configurations on non-periodic domains for quasi-periodic tilings."""
    model = mg.models.CellularAutomatonModel(
        lattice="hexagonal", dimension=2, rule="majority", steps=6
    )
    micro = model.generate(mg.Domain(size=(20, 20, 1)), seed=1)
    mg.io.save_image(micro.voxelize(shape=(20, 20, 1)), tmp_path / "target.vti")
    for tiling, most in (("hexagonal", 6), ("ammann_beenker", 12)):
        out_file = tmp_path / f"{tiling}.yaml"
        args = ["fit-rule", str(tmp_path / "target.vti"), "--tiling", tiling, "--lattice", "16",
                "--population", "6", "--generations", "1", "--steps", "4", "-o", str(out_file),
                "--json"]  # fmt: skip
        assert cli.main(args) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["tiling"] == tiling and out["cost"] >= 0
        rule = mg.automata.LifeRule.parse(out["rule"])  # counts of the vertex neighbours
        assert max(rule.birth | rule.survival, default=0) <= most
        cfg = load_config(out_file)
        assert cfg.model.lattice == tiling and cfg.model.rule == out["rule"]
        assert cfg.domain.periodic == (tiling == "hexagonal")
        grown = cfg.model.generate(cfg.domain, seed=1)
        assert isinstance(grown, mg.models.TilingField)
    assert cli.main(["fit-rule", str(tmp_path / "target.vti"), "--tiling", "fcc"]) == 2
    assert "three-dimensional" in capsys.readouterr().err


def test_cli_fit_of_external_results(tmp_path, capsys):
    rng = np.random.default_rng(0)
    rows = []
    for volume in (1e3, 8e3, 27e3, 64e3):
        sd = np.sqrt(0.5 * volume**-0.8)
        rows += [{"volume": volume, "k_app": 10 + sd * rng.standard_normal()} for _ in range(40)]
    pipeline.write_rows(tmp_path / "fe.csv", rows)
    assert (
        cli.main(
            [
                "fit",
                str(tmp_path / "fe.csv"),
                "--eps",
                "0.05",
                "--n",
                "1",
                "-o",
                str(tmp_path / "rep"),
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "rep" / "rve_report.json").read_text(encoding="utf-8"))
    fit = report["properties"]["k_app"]["fit"]
    assert fit["gamma"] == pytest.approx(0.8, abs=0.2)
    assert "| eps_rel |" in capsys.readouterr().out


def test_python_dash_m_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "morphogen", "--version"], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == f"morphogen {mg.__version__}"


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])  # (the second on Windows)
def test_an_output_without_all_the_signs(errors):
    """``morphogen models > models.txt`` on Windows, whose code page lacks signs of the
    summaries (∨...)."""
    env = {**os.environ, "PYTHONIOENCODING": f"cp1252:{errors}"}
    result = subprocess.run([sys.executable, "-m", "morphogen", "models"], env=env,
                            capture_output=True, text=True, encoding="cp1252")  # fmt: skip
    assert (result.returncode, result.stderr) == (0, "")
    assert all(name in result.stdout for name in mg.models.list_models())


def test_a_reader_that_leaves_is_no_error():
    """``morphogen models | head -1``: neither a message nor a traceback."""
    read, write = os.pipe()
    os.close(read)
    try:
        result = subprocess.run([sys.executable, "-m", "morphogen", "models"], stdout=write,
                                stderr=subprocess.PIPE, text=True)  # fmt: skip
    finally:
        os.close(write)
    assert result.stderr == ""
    assert result.returncode == 141


@pytest.mark.parametrize("output", [None, SimpleNamespace(write=lambda text: None)])
def test_a_program_without_a_console(output, monkeypatch):
    """``sys.stdout`` is None in a windowed program: the command has its exit code."""
    monkeypatch.setattr(sys, "stdout", output)
    assert cli.main(["models"]) == 0


def test_the_broken_pipe_of_a_process_is_told(monkeypatch, capsys):
    """That of the processes of a run, whose reader is not the one of the output."""

    def broken(args):
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    monkeypatch.setattr("morphogen.cli.catalog.cmd_models", broken)
    with pytest.raises(BrokenPipeError):
        cli.main(["models"])
