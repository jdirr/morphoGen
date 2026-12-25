"""The choices of the front ends against the constants of the library. The options of the
command line, the forms of the interface and the configuration files repeat some of its
lists, to start fast or to give each name a label. A list that resembles a constant without
being equal to one is a copy that has drifted, unless DIFFERENCES says why they differ."""

import argparse
import ast
import functools
import importlib
from pathlib import Path

import numpy as np
import pytest

import morphogen
from morphogen import config, io
from morphogen._public import public_modules
from morphogen.cli import build_parser
from morphogen.homogenization import apparent
from morphogen.image import VoxelImage

EXACT = {"exact_chords", "exact_fraction", "exact_grains", "exact_minkowski", "exact_surface"}

#: The lists that differ on purpose from the constant that they resemble: that constant, the
#: names that they lack, those that they add, and why
DIFFERENCES = {
    "command line": {
        "homogenize --property": (
            "homogenization.apparent.PHYSICS",
            {*apparent.MAGNETIC, *apparent.MICROMAGNETIC, *apparent.PLATES}, set(),
            "the curves of magnets and the plates have a section of the configuration each "
            "(fields, faces, loads), and no options",
        ),
        "analyze --measure": (
            "analysis.MEASURES", set(), EXACT, "read in a geometry, not in an image",
        ),
    },
    "interface": {
        "measures.measures": (
            "analysis.MEASURES", set(), EXACT, "read in a geometry, not in an image",
        ),
        "brick_law.tests": (
            "behaviours.experiments.KINDS", {"history"}, {"shear"},
            "tests drawn from their parameters; a history comes from a file",
        ),
        "path.beremin_stress": (
            "homogenization.crystal.CLEAVAGE", set(), {"principal"},
            "or the largest principal stress, whatever the planes",
        ),
        "periodic_element.space": (
            "homogenization.periodic_element.PLANES", set(), {"volume"},
            "or the tetrahedra of the volume",
        ),
        "fracture_rose.cell": (
            "analysis.MOTIFS", set(), {"morphology"}, "or a morphology of the workspace",
        ),
        "fracture_design.start": (
            "analysis.MOTIFS", set(), {"uniform"}, "or the uniform density with noise",
        ),
        "printable_part.formats": (
            "config.SURFACE_FORMATS", {"3dm"}, set(),
            "the files of Rhino need the package rhino3dm; Rhino reads the STEP",
        ),
        "compare_curves.x": (
            "io.code_aster.STRAIN_CASES", set(), {"time"}, "the axis of a plot: or the time",
        ),
    },
    "configuration": {},
}  # fmt: skip


def _names(values) -> frozenset:
    """The names of a list, of (name, label) pairs or of a mapping; none if they are not all
    texts. "none" and "auto" are no choice, a single letter is an axis or a component."""
    items = [v[0] if isinstance(v, (tuple, list)) and v else v for v in values]
    if not all(isinstance(v, str) for v in items):
        return frozenset()
    return frozenset(v for v in items if len(v) > 1 and v not in ("none", "auto"))


@functools.cache
def _constants() -> dict:
    """The lists of names of the public modules -> the constants that hold each."""
    out = {}
    for name, _ in public_modules():
        for key, value in vars(importlib.import_module(name)).items():
            if key.isupper() and key[0] != "_" and isinstance(value, (tuple, list, set, dict)):
                where = f"{name}.{key}".removeprefix("morphogen.")
                out.setdefault(_names(value), []).append(where)
    return out


def _command_line(parser=None, name=""):
    for action in (parser or build_parser())._actions:
        if isinstance(action, argparse._SubParsersAction):
            for command, sub in action.choices.items():
                yield from _command_line(sub, f"{name} {command}".strip())
        else:
            option = action.option_strings[-1] if action.option_strings else action.dest
            yield f"{name} {option}", action.choices or ()


def _interface():
    from morphogen.gui import tools

    for tool in tools.catalog()["tools"]:
        for field in tool["fields"]:
            yield f"{tool['name']}.{field['name']}", field.get("choices") or ()


def _configuration():
    """The lists written in the functions of the configuration, compared (``in (...)``) or
    given to one of its checks."""
    folder = Path(morphogen.__file__).parent
    for path in [*folder.glob("config.py"), *folder.glob("config/*.py")]:
        for part in ast.parse(path.read_text(encoding="utf-8")).body:
            for node in ast.walk(part) if isinstance(part, ast.FunctionDef) else ():
                lists = node.args if isinstance(node, ast.Call) else ()
                if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
                    lists = node.comparators
                for value in lists:
                    if isinstance(value, (ast.Tuple, ast.List, ast.Set)) and all(
                        isinstance(v, ast.Constant) for v in value.elts
                    ):
                        yield part.name, [v.value for v in value.elts]


@pytest.mark.parametrize(
    ("place", "lists"),
    [("command line", _command_line), ("interface", _interface), ("configuration", _configuration)],
)
def test_the_choices_follow_the_constants_of_the_library(place, lists):
    """More than three names in five, and three of them: the hyperelastic energies, the
    neighbourhoods of the automata and the units of the moduli of the forms lacked some."""
    constants, expected, drifted, seen = _constants(), DIFFERENCES[place], [], 0
    found = set()
    for label, values in lists():
        names = _names(values)
        if len(names) < 3:
            continue
        seen += 1
        close = max(constants, key=lambda c: len(names & c) / len(names | c))
        common = len(names & close)
        if names == close or common < 3 or common <= 0.6 * len(names | close):
            continue
        found.add(label)
        constant, lacks, adds, _ = expected.get(label, (None, set(), set(), ""))
        if constant not in constants[close] or (close - names, names - close) != (lacks, adds):
            drifted.append(
                f"{label}: {constants[close][-1]}, without {sorted(close - names)}, "
                f"and {sorted(names - close)}"
            )
    assert seen > 10
    assert not drifted, "take the names of the constant, or say why in DIFFERENCES:\n" + "\n".join(
        drifted
    )
    assert found == set(expected), "differences of DIFFERENCES that are no more"


def test_the_values_of_the_units_of_the_forms():
    from morphogen.gui.tools import plates

    assert plates.PASCALS == config.STRESS_UNITS


@pytest.mark.parametrize("fmt", (*io.IMAGE_FORMATS, "tiff"))
def test_every_format_of_an_image_is_written(tmp_path, fmt):
    """The formats that the configurations accept are written by :func:`morphogen.io.save_image`:
    the optimizations accepted ``raw``, which it refuses, and not ``xdmf``."""
    from morphogen.optimization import fracture, run

    for formats in (config._exports.IMAGE_FORMATS, run.IMAGE_FORMATS, fracture.IMAGE_FORMATS):
        assert set(formats) - {"tiff"} == set(io.IMAGE_FORMATS)
    if fmt in ("tif", "tiff"):
        pytest.importorskip("tifffile")
    image = VoxelImage(np.zeros((2, 3, 4), dtype=np.uint8), spacing=(1.0, 1.0, 1.0))
    io.save_image(image, tmp_path / f"image.{fmt}")
    assert (tmp_path / f"image.{fmt}").is_file()
