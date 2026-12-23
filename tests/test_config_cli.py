"""Configuration files, pipeline runs and the command-line interface."""

import contextlib
import copy
import dataclasses
import errno
import itertools
import json
import math
import os
import pickle
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import morphogen as mg
from morphogen import cli, pipeline
from morphogen._utils import read_yaml, write_yaml
from morphogen.cli.catalog import read_templates
from morphogen.config import FILE_KINDS, ConfigError, file_kind, load_config, read_config_file
from morphogen.laser import load_laser_config
from morphogen.laser.design import Parameter, SheetCase
from morphogen.laser.structures import case_from_config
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


def _configurations(kind):
    """The configurations of a kind of file, with their names: the templates, and those of
    ``configurations.yaml``, with the keys that no template has."""
    with open(Path(__file__).with_name("configurations.yaml"), encoding="utf-8") as file:
        others = list(yaml.safe_load_all(file))
    templates = ((name, yaml.safe_load(text)) for name, text in read_templates().items())
    for name, data in (*templates, *((f"configuration {k}", c) for k, c in enumerate(others))):
        if file_kind(data) == kind:
            yield name, data


def _with(data, place, value):
    """A copy of a configuration with another value at a place."""
    out = parent = copy.deepcopy(data)
    for key in place[:-1]:
        parent = parent[key]
    parent[place[-1]] = copy.deepcopy(value)
    return out


def _places(data, at=()):
    """The keys of a configuration and the items of its lists: their paths."""
    items = ()
    if isinstance(data, (dict, list)):
        items = data.items() if isinstance(data, dict) else enumerate(data)
    for key, value in items:
        yield (*at, key)
        yield from _places(value, (*at, key))


def _each(kind, places=_places):
    """The configurations of a kind with each of their ``places``, once per key: not that of
    another file nor that of another item of a list (the keys of a model are its own)."""
    seen = set()
    for name, data in _configurations(kind):
        model = data["model"]["type"] if kind == "model" else None
        for place in places(data):
            shape = tuple("*" if isinstance(key, int) else key for key in place)
            shape = (shape, model if place[0] == "model" else None)
            if shape not in seen:
                seen.add(shape)
                yield name, data, place
    assert seen


def _at(data, place):
    """The value of a configuration at a place."""
    for key in place:
        data = data[key]
    return data


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # (of the infinite values that are read)
@pytest.mark.parametrize("kind", LOADERS)
def test_a_wrong_value_is_refused_by_name(kind, tmp_path):
    """Every key of every template, without a value, infinite, and given in turn one of the
    values of WRONG: a configuration, or a :class:`ConfigError` that names the key or its
    section. ``domain: 5`` or ``analysis: true`` ended in a TypeError of ``dict``."""
    load, turn, count, refused = LOADERS[kind][0], itertools.cycle(WRONG), 0, 0
    for name, data, place in _each(kind):
        count += 1
        for value in (next(turn), None, math.inf):
            where = f"{name}: {'.'.join(map(str, place))} = {value!r}"
            try:
                load(_with(data, place, value), base_dir=tmp_path)
            except ConfigError as exc:
                refused += 1
                names = [str(key) for key in place if not isinstance(key, int)]
                # a section without a value is one that is not given
                assert value is None or any(n in str(exc) for n in names), f"{where}: {exc}"
            except Exception as exc:
                pytest.fail(f"{where}: {type(exc).__name__}: {exc}")
    assert refused > count


#: The names of a configuration that are those of its author, or of a library that is not here
FREE_NAMES = {
    ("homogenization", "paths"),
    ("homogenization", "loadings"),
    ("homogenization", "ntfa", "training"),
    ("laser_sheet", "compare"),
    ("model", "arguments"),  # (of the generators of microgen)
    ("outputs", "toolpath", "profiles"),  # (for the paths of another program: a warning)
}


@pytest.mark.parametrize("kind", LOADERS)
def test_a_misspelled_key_is_refused(kind, tmp_path):
    """Every key of every template, misspelled in turn: the file is refused by a message that
    names it. The keys that the program passed over changed a study without a word (the span
    of the bending of a sheet, the axis of a hole), or stopped it once the first computations
    were done (a constraint of an optimization)."""
    load = LOADERS[kind][0]
    for name, data, place in _each(kind):
        if isinstance(place[-1], int) or place[:-1] in FREE_NAMES:
            continue
        if place == (kind,):  # (the section that says what the file is)
            continue
        wrong, key = copy.deepcopy(data), place[-1]
        parent = _at(wrong, place[:-1])
        renamed = [(f"{k}_x" if k == key else k, value) for k, value in parent.items()]
        parent.clear()
        parent.update(renamed)
        with pytest.raises(ConfigError, match=key):
            load(wrong, base_dir=tmp_path)
            pytest.fail(f"{name}: {'.'.join(map(str, place))} misspelled is accepted")


@pytest.mark.parametrize("kind", LOADERS)
def test_a_number_is_one_when_the_file_is_read(kind, tmp_path):
    """Every number of every template replaced by a text, by a list of them, then by true:
    refused when the file is read. Some stopped the run once its longest computation was done:
    the steps of the certification of a design against fracture, the resolution of a filling;
    true was read as 1. In a list, a number may be left empty only where it is a bound or a
    component that is free."""
    load = LOADERS[kind][0]
    for name, data, place in _each(kind, _numbers):
        if place[:-1] == ("model", "arguments"):  # (those of microgen)
            continue
        free = not isinstance(place[-1], int) or {"constraints", "target"} & set(place)
        for value in ("many", [["many"]], True, *(() if free else (None,))):
            with pytest.raises(ConfigError):
                load(_with(data, place, value), base_dir=tmp_path)
                pytest.fail(f"{name}: {'.'.join(map(str, place))} = {value} is accepted")


def _numbers(data):
    """The paths of the numbers of a configuration."""
    for place in _places(data):
        if isinstance(_at(data, place), (int, float)) and not isinstance(_at(data, place), bool):
            yield place


def _with_exponent(value):
    """The text of a number, whole and with an exponent: ``2e-2`` for 0.02."""
    _, digits, exponent = Decimal(repr(value)).as_tuple()
    return f"{'-' if value < 0 else ''}{''.join(map(str, digits))}e{exponent}"


def test_numbers_with_an_exponent(tmp_path):
    """``2e-2`` and ``70e9`` are numbers in the files of YAML, as in those of JSON and TOML
    (texts for PyYAML, which took a point and a sign: ``70.0e+9``): the templates, with all
    their numbers written so, read the same. What only looks like one stays a text."""
    path, count = tmp_path / "file.yaml", 0
    for name, text in read_templates().items():
        path.write_text(text, encoding="utf-8")
        other = data = read_config_file(path)
        for place in _numbers(data):
            other, count = _with(other, place, _with_exponent(_at(data, place))), count + 1
        path.write_text(yaml.safe_dump(other), encoding="utf-8")  # (without quotes)
        assert read_config_file(path) == data, name
    assert count > 1000
    path.write_text("numbers: [1.5e6, 3.e2, .5E+1, -1_0e1]\ntexts: ['2e-2', e5, 1e, 1e5mm, 1e5.2]")
    read = read_config_file(path)
    assert read["numbers"] == [1.5e6, 300.0, 5.0, -100.0]
    assert read["texts"] == ["2e-2", "e5", "1e", "1e5mm", "1e5.2"]
    # what morphoGen writes, a name that looks like a number too, is read as it was
    names = ["1e5", "2e-2", "12", "true", "null", "e5", "1e5mm", "2026-12-22"]
    data = {"names": names, "numbers": [1e5, 1e17, 2.5e-7, 12], **dict.fromkeys(names, 1.0)}
    text = write_yaml(data)
    assert read_yaml(text) == yaml.safe_load(text) == data


def test_names_that_look_like_numbers(tmp_path):
    """A name written ``1e-2`` or ``7162e57`` (a rate, the number of a commit) stays that text
    where it names something: the paths of a loading, the files and the folder of a run. What a
    file holds is written and read again, by every writer of PyYAML, JSON and pickle too."""
    config = """
    model: {type: boolean_spheres, radius: 1.0, volume_fraction: 0.2}
    domain: {size: 4e0}
    voxels: {shape: 8}
    homogenization:
      materials: {0: {young: 70e9, poisson: 0.3}, 1: {young: 1e9, poisson: 0.3}}
      paths:
        1e-2: {times: [0, 1], strain: {"33": 1e-2}, increments: 2e0}
        1e-3: {times: [0, 10], strain: {"33": 1e-2}, increments: 2}
    outputs: {name: 7162e57, directory: %s}
    """
    for folder in ("1e-3", "2026"):
        (tmp_path / "run.yaml").write_text(config % folder)
        read = load_config(tmp_path / "run.yaml")
        assert (read.outputs.name, read.outputs.directory) == ("7162e57", tmp_path / folder)
        assert list(read.homogenization.paths) == ["1e-2", "1e-3"]
        assert read.homogenization.materials[0].young == 70e9 and read.domain.lengths[0] == 4.0
        data = read_config_file(tmp_path / "run.yaml")
        names = ("Dumper", "CDumper", "SafeDumper", "CSafeDumper")
        writers = [getattr(yaml, name) for name in names if hasattr(yaml, name)]
        for again in (read_yaml(write_yaml(data)), json.loads(json.dumps(data)),
                      *(yaml.safe_load(yaml.dump(data, Dumper=writer)) for writer in writers),
                      pickle.loads(pickle.dumps(data))):  # fmt: skip
            assert again["homogenization"]["paths"] == data["homogenization"]["paths"]
            assert again["domain"] == {"size": 4.0}
        assert str(read_yaml(write_yaml(data))["outputs"]["name"]) == "7162e57"


@pytest.mark.parametrize("kind", LOADERS)
def test_a_number_written_otherwise(kind, tmp_path):
    """Numbers written with an exponent (``2e-2``, given as a text in the files of the studies) or
    with a point (``2.0`` for an integer): the configuration read is the same. It was read as
    given, and the run stopped where the number is used, or went on with a text. ``2.7`` is
    refused for an integer, never cut to 2."""
    load, count, right = LOADERS[kind][0], 0, (None, None)
    for name, data, place in _each(kind, _numbers):
        value = _at(data, place)
        if place[:2] == ("optimization", "parameters") or place[:-1] == ("model", "arguments"):
            continue  # (a range between two integers holds integers; the arguments of microgen)
        if right[0] != name:
            right = name, _read(load(data, base_dir=tmp_path))
        other = float(value)
        if not isinstance(value, int):
            text = _with_exponent(value)
            other = read_yaml(text) if kind in ("model", "optimization") else text
        where = f"{name}: {'.'.join(map(str, place))} = {other!r}"
        try:
            read = _read(load(_with(data, place, other), base_dir=tmp_path))
        except ConfigError as exc:
            pytest.fail(f"{where}: {exc}")
        if any(place[: len(p)] == p for p in MADE_AGAIN):
            continue
        assert read == right[1], where
        count += 1
        if isinstance(value, int) and place[:2] not in (("lattice", "remove"), ("lattice", "trim")):
            with contextlib.suppress(ConfigError):
                read = _read(load(_with(data, place, value + 0.7), base_dir=tmp_path))
                assert read != right[1], f"{where}: {value + 0.7} is cut"
    assert count > 15


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("kind", LOADERS)
def test_false_leaves_out_an_optional_section(kind, tmp_path):
    """``false`` in place of a section that a configuration may lack: what is read is that of the
    file without it. Where it is refused, the message names the key: an entry that the author
    named (a loading path), a part of a law that holds nothing else."""
    load, same = LOADERS[kind][0], []
    meant = (
        ("structure", "local"),  # (no fields of the cells; they are computed by default)
        ("fracture_design", "disorder"),
    )  # (no disorder; that of the solid by default)
    for name, data, place in _each(kind):
        section = isinstance(_at(data, place), dict)
        if place in meant or isinstance(place[-1], int) or not section:
            continue
        absent = copy.deepcopy(data)
        del _at(absent, place[:-1])[place[-1]]
        try:
            absent = _read(load(absent, base_dir=tmp_path))
        except ConfigError:  # (a section that is needed)
            continue
        try:
            read = _read(load(_with(data, place, False), base_dir=tmp_path))
        except ConfigError as exc:
            assert str(place[-1]) in str(exc), f"{name}: {place}"
            continue
        assert _without_false(read) == _without_false(absent), f"{name}: {place}"
        same.append(".".join(map(str, place)))
    # (fewer where an optional package is missing, that a template without the section needs)
    assert len(same) > {"model": 30, "optimization": 0}.get(kind, 2), same


#: A value that a file cannot have at a place of a template, and what its message holds
MESSAGES = (
    ("laser_bending", "laser_sheet.material", 5,
     "laser_sheet.material: the name of a preset or a mapping, got 5"),
    ("laser_bending", "laser_sheet.treatment", "polishing",
     "laser_sheet: treatment: one of ('hardening', 'carburizing', 'nitriding', 'alloying'), "
     "got 'polishing'"),
    ("laser_bending", "laser_sheet.material", {"preset": "dp1180", "anisotropy": {"r0": 1.0}},
     "anisotropy (hill48): missing ['r45', 'r90']"),
    ("laser_cells", "cellular.phases", [{"name": "a", "law": {"n": 0.1}, "critical": 1.0}],
     "cellular: phase law: unknown keys ['n']"),
    ("laser_cells", "cellular.phases", [1, 2],
     "cellular: a phase is a mapping (name, law, critical, cost), got 1"),
    ("laser_corrugated", "laser_sheet.configuration", [1, 2],
     "laser_sheet: configuration: one of ('single', 'symmetric'), got [1, 2]"),
    ("lattice_beam", "analysis.conditions", 5,
     "analysis.conditions: expected a list of conditions, got 5"),
    ("lattice_beam", "lattice.gradients", 5, "gradients: a gradient, or a list of them, got 5"),
    ("lattice_beam", "lattice.gradients", {"property": "radius", "values": ["big", 1]},
     "gradient.values: expected numbers, got ['big', 1]"),
    ("lattice_beam", "lattice.gradients", {"property": "radius", "valeus": [1, 2]},
     "gradient: unknown keys ['valeus']"),
    ("homogenization_viscoelastic", "homogenization.materials.0.viscoelasticity.shear", [[1, 2], 5],
     "viscoelasticity.shear: each term is a pair"),
    ("thinned", "model.field_size", [1, 2], "field_size: positive edges (three numbers)"),
    ("composite_laminate", "model.plies.0.count", 2.5,
     "plies[0].count: expected an integer, got 2.5"),
    ("composite_laminate", "model.plies.0.angle", "steep",
     "plies[0].angle: expected a number, got 'steep'"),
    ("homogenization_mixed_loading", "homogenization.loadings.free_heating.stress", {"11": True},
     "homogenization.loadings.free_heating: loading.stress.11: expected a number, got True"),
    ("diffusion", "model.orientation", {"type": "von_mises_fisher", "kappa": "x"},
     "von_mises_fisher.kappa: expected a number, got 'x'"),
    ("boolean_spheres", "model.radius", {"type": "normal", "mean": "x", "std": 1.0},
     "normal.mean: expected a number, got 'x'"),
    ("boolean_spheres", "model.radius", {"type": "power_law", "exponent": "x", "low": 1, "high": 2},
     "power_law.exponent: expected a number, got 'x'"),
    ("superalloy", "model.exponent", -1.5, "exponent: 2 or more (inf: sharp cubes), got -1.5"),
    ("lath_martensite", "model.fractions", "all",
     "fractions: a mapping of constituents, got 'all'"),
    ("homogenization_polycrystal", "homogenization.materials.1.conductivity", "high",
     "homogenization.materials[1]: conductivity: expected a number, got 'high'"),
    ("structure_gyroid_beam", "structure.material.architecture.model", 5,
     "model: a model or its configuration ({type: ..}), got 5"),
    ("homogenization_magnet", "homogenization.materials.1.ferromagnet.exchange", True,
     "ferromagnet.exchange: expected a number, got True"),
    ("homogenization_fatigue", "homogenization.fatigue.bending", True,
     "fatigue.bending: expected a number, got True"),
    # lists of another length than theirs
    ("laser_bending", "laser_sheet.material",
     {"preset": "dp1180", "metallurgy": {"kind": "peak", "table": [[900, 0, 1], [1100, 40, 2]]}},
     "metallurgy.table: at least two rows (temperature, hardness), got [[900, 0, 1]"),
    ("laser_bending", "laser_sheet.material", {"preset": "dp1180", "strength": [[200, 500, 600]]},
     "strength: rows (HV, R_p, R_m, A_g), got [[200, 500, 600]]"),
    ("laser_bending", "optimization.parameters", {"beam.power": [100, 300, 600]},
     "parameter beam.power: [low, high, true] for a whole number, got [100, 300, 600]"),
    ("laser_bending", "optimization.parameters", {"beam.power": [100, 300, True, 5]},
     "parameter beam.power: expected [low, high], got [100, 300, True, 5]"),
    ("lattice_beam", "lattice.radius", [[0.4, 0.3]], "radius: 2 radii per cell (one per family)"),
    ("lattice_beam", "lattice.gradients", {"along": "radial", "values": [1, 2], "center": 3},
     "gradient.center: three coordinates"),
    ("diffusion", "model.orientation", {"type": "aligned", "direction": 3},
     "aligned.direction: expected 3 components, got 3"),
    ("diffusion", "model.orientation", {"type": "mixture", "laws": ["isotropic"], "weights": 3},
     "mixture.weights: one non-negative weight per law"),
    ("defective_polycrystal", "model.defects.0",
     {"kind": "cracks", "fraction": 0.2, "thickness": 0.1, "normal": [0, 1]},
     "defects[0].normal: expected 3 components, got [0, 1]"),
    ("wire_rope", "outputs.surface.phases", [], "outputs.surface.phases: one phase or more"),
)  # fmt: skip


@pytest.mark.parametrize(("name", "place", "value", "message"), MESSAGES)
def test_a_message_names_the_key_and_what_it_takes(name, place, value, message, tmp_path):
    """Values that stopped a run by an error of Python, or that were passed over: the texture of
    a sheet without two of its numbers, half a ply, the misspelled values of a gradient, a table
    of three columns taken as pairs."""
    data = yaml.safe_load(read_templates()[name])
    place = tuple(int(key) if key.isdigit() else key for key in place.split("."))
    with pytest.raises(ConfigError, match=re.escape(message)):
        LOADERS[file_kind(data)][0](_with(data, place, value), base_dir=tmp_path)


def test_arrays_in_a_configuration_from_python(tmp_path):
    """Arrays of numpy are read as the lists of a file: the box of the struts to remove, the
    numbers of nodes of a design, the sizes of the voxels."""
    data = yaml.safe_load(read_templates()["lattice_beam"])
    box, struts = [[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]], []
    for given in (box, np.array(box)):
        other = _with(data, ("lattice", "remove"), {"box": given})
        struts.append(load_lattice_config(other, base_dir=tmp_path).structure.n_struts)
    whole = load_lattice_config(data, base_dir=tmp_path).structure.n_struts
    assert struts[0] == struts[1] < whole
    data = yaml.safe_load(read_templates()["optimize_intensity"])
    for given in (3, [3, 3, 3], np.array([3, 3, 3])):
        read = load_optimization_config(_with(data, ("optimization", "controls"), given))
        assert read.optimization.controls == (3, 3, 3)
    data = yaml.safe_load(read_templates()["boolean_spheres"])
    data["voxels"] = {"voxel_size": np.array([0.5, 0.5, 0.25])}
    assert load_config(data).voxels.voxel_size == [0.5, 0.5, 0.25]
    data["voxels"] = {"voxel_size": "25e-2"}
    assert load_config(data).voxels.voxel_size == 0.25
    for solid in (1, np.array(1), [1], np.array([1])):
        data["printability"] = {"solid": solid}
        assert load_config(data).printability["solid"] == [1]
    for seed in (2**53 + 1, str(2**53 + 1), np.int64(2**53 + 1)):  # (no float holds it)
        assert load_config({**data, "seed": seed}).seed == 2**53 + 1


def _without_false(value):
    """What is read, without the keys that hold false (kept as they were given)."""
    if isinstance(value, dict):
        return {k: _without_false(v) for k, v in value.items() if v is not False}
    return [_without_false(v) for v in value] if isinstance(value, list) else value


def test_sections_left_out_and_limits_without_end(tmp_path):
    """``false`` and an empty value leave out a section that does something when it is there;
    ``.inf`` is no limit, and 0 no least volume."""
    left_out = {
        ("lattice", "lattice_beam"): {"optimization": False},
        ("fracture_design", "optimize_fracture"): {"fracture_design.certify": False},
        ("structure", "structure_gyroid_beam"): {"structure.fill": False},
        ("laser_sheet", "laser_bending"): {"optimization": False},
        ("model", "rve_multiphysics"): {"rve.min_volume": 0, "rve.max_volume": math.inf},
    }
    for (kind, name), options in left_out.items():
        data, load = dict(_configurations(kind))[name], LOADERS[kind][0]
        for option, value in options.items():
            *section, key = option.split(".")
            without = _with(data, (*section, key), None)
            del (without[section[0]] if section else without)[key]
            given = (without, *(_with(data, (*section, key), v) for v in (value, None)))
            first, *others = (_read(load(d, base_dir=tmp_path)) for d in given)
            assert others == [first, first], option
    unlimited = {  # (of the methods of the laser, that of Nelder and Mead alone may have no end)
        ("lattice", "lattice_beam"): ["optimization.density"],
        ("laser_sheet", "configuration 0"): ["laser_sheet.loading.max_steps"],
        ("laser_sheet", "configuration 4"): ["optimization.evaluations",
                                             "optimization.options.maxfev"],
        ("fracture_design", "optimize_fracture"): ["fracture_design.beta_patience"],
        ("model", "configuration 10"): ["printability.max_voxels"],
    }  # fmt: skip
    for (kind, name), options in unlimited.items():
        data, load = dict(_configurations(kind))[name], LOADERS[kind][0]
        for option in options:
            given = (data, _with(data, option.split("."), math.inf))
            some, more = (repr(_read(load(d, base_dir=tmp_path))).count("inf") for d in given)
            assert more == some + 1, option
    genetic = dict(_configurations("laser_sheet"))["configuration 0"]
    with pytest.raises(ConfigError, match=r"optimization\.evaluations: expected an integer"):
        load_laser_config(_with(genetic, ("optimization", "evaluations"), math.inf))
    part = dict(_configurations("structure"))["structure_gyroid_beam"]
    for value in (False, None):  # (the fields of the cells are computed without the key)
        off = load_structure_config(_with(part, ("structure", "local"), value), base_dir=tmp_path)
        assert off.local is None
    cells = dict(_configurations("laser_sheet"))["laser_cells"]
    for value in (None, 0):  # (any width; by default, that of a spot of two cells)
        any_width = load_laser_config(_with(cells, ("cellular", "min_width"), value))
        assert not any_width.cellular.get("min_width", 2)
    # fine elements at the corner of an L, unless their size is left empty
    plates = [case_from_config({"kind": "l_plate", **d}) for d in ({}, {"fine": None}, {"fine": 1})]
    refined, *uniform = (len(plate.mesh.quads) for plate in plates)
    assert refined > uniform[0] == uniform[1]
    # straight tracks at their spacing over the band; one track of another shape, the default
    for kind, tracks in (("straight", 2), ("corrugated", 1)):
        pattern = {"kind": kind, "count": None, "spacing": 2.0}
        assert len(SheetCase(specimen={"width": 5.0}, pattern=pattern).path().tracks) == tracks


def test_parameters_of_a_sheet_that_hold_together(tmp_path):
    """The ranges of the width of a specimen and of that of its grips, each beyond the other
    width of the case, make specimens together; one alone is refused by its name."""
    data = dict(_configurations("laser_sheet"))["configuration 0"]
    ranges = {"specimen.width": [14, 20], "specimen.grip_width": [24, 30]}
    both = _with(data, ("optimization", "parameters"), ranges)
    both["optimization"].pop("options")
    read = load_laser_config({**both, "optimization": {**both["optimization"], "method": "grid"}})
    sheet = read.case.with_values({"specimen.width": 16.0, "specimen.grip_width": 26.0})
    assert (sheet.specimen.width, sheet.specimen.grip_width) == (16.0, 26.0)
    alone = _with(both, ("optimization", "parameters"), {"specimen.width": [14, 20]})
    with pytest.raises(ConfigError, match=r"parameters\.specimen\.width: .*grip_width > width"):
        load_laser_config(alone)


@pytest.mark.parametrize("bounds", [[1, 8], [1.0, 8.0], {"low": 1, "high": 8}, [1.0, 8.0, True]])
def test_a_whole_number_of_tracks(bounds):
    """The number of tracks of an optimization is whole however its range is written."""
    bending = dict(_configurations("laser_sheet"))["laser_bending"]
    place = ("optimization", "parameters", "pattern.count")
    sheet = load_laser_config(_with(bending, place, bounds))
    count = Parameter.from_config("pattern.count", sheet.optimization["parameters"][place[-1]])
    values = {count.value(u) for u in np.linspace(0.0, 1.0, 50)}
    assert values == set(range(1, 9)) and all(isinstance(v, int) for v in values)
    assert Parameter.from_config("beam.power", [1.0, 8.0]).value(0.5) == 4.5


#: The parts of a configuration that are kept as they are given: the run makes the objects that
#: they describe by the functions that made them when the file was read
MADE_AGAIN = {
    ("analysis", "conditions"),
    ("cellular", "case"),
    ("cellular", "phases"),
    ("optimization", "constraints"),
    ("optimization", "target"),
    ("material",),
    ("structure", "part"),
    ("structure", "material", "architecture", "model"),
    ("structure", "material", "architecture", "solid"),
    ("structure", "material", "rotation"),
    ("structure", "materials"),
    ("structure", "conditions"),
    ("structure", "thermal", "conditions"),
}


def _read(value):
    """What a configuration reads, but for the file as it is given: comparable."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _read(getattr(value, f.name)) for f in dataclasses.fields(value)
                if f.name != "source"}  # fmt: skip
    if isinstance(value, dict):
        return {key: _read(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_read(item) for item in value]
    if isinstance(value, np.ndarray):
        return _read(value.tolist())
    if isinstance(value, float):  # (one written with an exponent too)
        return "nan" if math.isnan(value) else float(value)
    if type(value).__module__.startswith("morphogen.") and hasattr(value, "__dict__"):
        return {"class": type(value).__name__, **_read(vars(value))}
    if value is None or isinstance(value, (bool, int, str, Path)) or callable(value):
        return value
    return repr(value)  # (a seed, a sparse matrix: no equality of their own)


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
