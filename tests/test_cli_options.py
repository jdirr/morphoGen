"""The options of the commands, over all of them: a command declares every option that it
reads, and an option of several values keeps those of each of its uses."""

import argparse
import ast
import inspect
import json
import re
import textwrap

import numpy as np
import pytest

from helpers import box_mesh
from morphogen import cli, io
from morphogen.image import VoxelImage


def _parsers(parser):
    """A parser and those of its actions."""
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                yield from _parsers(sub)


ROOT = cli.build_parser()
COMMANDS = next(a.choices for a in ROOT._actions if isinstance(a, argparse._SubParsersAction))


def _called(node: ast.Call, names: dict):
    """The function that a call names, among ``names``; None for another object."""
    if isinstance(node.func, ast.Name):
        return names.get(node.func.id)
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return getattr(names.get(node.func.value.id), node.func.attr, None)
    return None


def _reads(function, options: str = "args", seen: set | None = None) -> dict:
    """The attributes of its argument ``options`` that a function reads, itself or in the
    functions to which it hands them: {attribute: the function that reads it}."""
    seen = set() if seen is None else seen
    if (function, options) in seen:
        return {}
    seen.add((function, options))
    out = {}
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(function)))):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == options:
                out.setdefault(node.attr, function.__name__)
        elif isinstance(node, ast.Call):
            for place, value in [*enumerate(node.args), *((k.arg, k.value) for k in node.keywords)]:
                if isinstance(value, ast.Name) and value.id == options:
                    helper = _called(node, function.__globals__)
                    if inspect.isfunction(helper):
                        names = list(inspect.signature(helper).parameters)
                        name = names[place] if isinstance(place, int) else place
                        out = {**_reads(helper, name, seen), **out}
    return out


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_a_command_declares_every_option_that_it_reads(command):
    """An attribute that no option gives stops the command with an ``AttributeError`` (those
    of an action of a command may come from the options of another of its actions)."""
    parsers = [ROOT, *_parsers(COMMANDS[command])]
    declared = {a.dest for p in parsers for a in p._actions}.union(*(p._defaults for p in parsers))
    for run in {p._defaults["func"] for p in parsers if "func" in p._defaults}:
        missing = {name: by for name, by in _reads(run).items() if name not in declared}
        assert not missing, f"{command} does not declare {missing} (option: what reads it)"


def test_the_reading_of_the_options_follows_the_helpers():
    """What the test above reads: the options of the sample of ``morphogen homogenize`` are
    read by the function that meshes it, not by the one of the command."""
    read = _reads(COMMANDS["homogenize"]._defaults["func"])
    assert {"mesh_method", "min_feature", "materials", "loading"} <= set(read)
    assert read["mesh_method"] != "cmd_homogenize"


#: The options whose values make one thing: the last use replaces those before it
ONE_THING = {
    ("morphogen export", "--size"): "the width and the height of an image",
    ("morphogen identify", "--voxel-size"): "the size of a voxel along each axis",
}


def test_an_option_of_several_values_keeps_those_of_each_use():
    """``--loading A --loading B`` is ``--loading A B``: argparse alone keeps the last use
    and says nothing, a load case would be lost without a word."""
    lost = set()
    for parser in _parsers(ROOT):
        for action in parser._actions:
            if action.option_strings and action.nargs in ("+", "*"):
                given = argparse.Namespace(**{action.dest: action.default})
                for values in (["a"], ["b", "c"]):
                    action(parser, given, values)
                if getattr(given, action.dest) != ["a", "b", "c"]:
                    lost.add((parser.prog, max(action.option_strings, key=len)))
    assert lost == set(ONE_THING)


PHASES = ["--material", "0=young:1,poisson:0.3", "--material", "1=young:10,poisson:0.3"]


def test_the_help_announces_the_default_of_an_option():
    """indent does ten steps: its help said twenty, the default of compress."""
    seen = 0
    for parser in _parsers(ROOT):
        for action in parser._actions:
            said = re.search(r"\(default ([\d.e+-]+)[\s:);,]", action.help or "")
            if said and isinstance(action.default, (int, float)):
                assert float(said[1]) == float(action.default), (parser.prog, action.option_strings)
                seen += 1
    assert seen > 20


def test_the_options_of_a_figure_reach_every_bitmap():
    """The field, the size and the colours of a mesh were dropped for .tiff and .jpeg, which
    the library writes like .tif and .jpg."""
    from morphogen.cli.views import _export_options
    from morphogen.viz.export import BITMAP

    options = ["--field", "phase", "--size", "300", "200", "--cmap", "magma"]
    for suffix in BITMAP:
        args = ROOT.parse_args(["export", "mesh.vtu", f"view{suffix}", *options])
        given = _export_options(box_mesh((1, 1, 1)), {}, args, False)
        assert given["field"] == "phase" and given["size"] == (300, 200), suffix
        assert given["cmap"] == "magma", suffix


def test_the_beams_of_the_interface_have_the_same_names():
    for name in ("euler-bernoulli", "euler_bernoulli"):  # the second in the interface
        args = ROOT.parse_args(["frame-stiffness", "network.yaml", "--beams", name])
        assert args.beams == "euler-bernoulli"


def test_two_loadings_are_two_runs(tmp_path, capsys):
    """The materials, the loadings and the paths given one by one, as ``morphogen
    homogenize`` takes them: none is lost, and two of the same name are refused."""
    layers = (np.indices((4, 4, 4))[0] > 1).astype(np.uint8)
    io.save_image(VoxelImage(layers, periodic=True), tmp_path / "two.npz")
    several = [*PHASES, "--loading", "pull: S11=1", "--loading", "S12=1",
               "--path", "up: t=0,1 n=1 E11=0,0.01", "--path", "t=0,1 n=1 E22=0,0.01"]  # fmt: skip
    runs = tmp_path / "runs"
    assert cli.main(["amitex", "export", str(tmp_path / "two.npz"), *several, "-o", str(runs)]) == 0
    written = {p.name for p in runs.iterdir()}
    assert {f"two_{name}.xml" for name in ("pull", "loading2", "up", "path2")} <= written
    mesh = box_mesh((2, 2, 2), upper=(1.0, 1.0, 1.0), phase=lambda x: x[:, 0] > 0.5)
    io.save_mesh(mesh, tmp_path / "two.vtu")
    capsys.readouterr()
    command = ["periodic", str(tmp_path / "two.vtu"), "--periodic", "--json"]
    assert cli.main([*command, *several, "--curves", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out["loadings"]) == {"pull", "loading2"} and set(out["paths"]) == {"up", "path2"}
    twice = ["--loading", "pull: S11=1", "--loading", "pull: S22=1"]
    assert cli.main([*command, *PHASES, *twice]) == 2
    assert "two are named 'pull'" in capsys.readouterr().err
