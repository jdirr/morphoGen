"""The units of length (morphogen.units): the same names for every format, program and
option."""

import ast
import re
from pathlib import Path

import numpy as np
import pytest

import morphogen as mg
from morphogen import units
from morphogen.io import cad, printing, rhino
from morphogen.mesh.surface import SurfaceMesh

SOURCES = Path(mg.__file__).parent
#: The units of 3MF, of Rhino and of the CAD programs, and those of the Starter of Radioss
PARTS = ("m", "cm", "mm", "um", "in", "ft")
RADIOSS = ("m", "dm", "cm", "mm", "um", "nm")


def tetrahedron(size=1.0) -> SurfaceMesh:
    """The closed surface of a corner of a cube."""
    vertices = size * np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    return SurfaceMesh(vertices, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))


def in_3mf(name, folder):
    path = printing.write_3mf(folder / "part.3mf", [("part", tetrahedron())], unit=name)
    return units.length_unit(printing.read_3mf(path)["unit"])


def in_step(name, folder):
    path = printing.write_step(folder / "part.step", [("part", tetrahedron())], unit=name)
    return units.length_unit(cad.step_length_unit(path))


def in_rhino(name, folder):
    return rhino.UNITS_3DM[rhino._known(name)][1] * 1e-3


def in_cad(name, folder):
    return cad.UNITS[cad.unit_name(name)] * 1e-3


def in_a_process(name, folder):
    from morphogen.printing import processes

    return processes.length_unit(name)


def in_the_library(name, folder):
    from morphogen.library import Units
    from morphogen.library.units import quantity, unit_value

    metres = unit_value(name, "length")
    assert quantity(f"2 {name}", "length") == 2.0 * metres
    assert Units.parse({"length": name}).factor("length") == metres
    return metres


def in_the_dynamics(name, folder):
    from morphogen.dynamics.model import LENGTH_UNITS, UnitSystem

    return LENGTH_UNITS[UnitSystem("Mg", name, "s").length]


PLACES = [(in_3mf, PARTS), (in_step, ("m", "cm", "mm", "um")), (in_rhino, PARTS), (in_cad, PARTS),
          (in_a_process, units.SYMBOLS), (in_the_library, units.SYMBOLS),
          (in_the_dynamics, RADIOSS)]  # fmt: skip


@pytest.mark.parametrize(("place", "symbols"), PLACES, ids=[f.__name__ for f, _ in PLACES])
def test_the_same_names_everywhere(place, symbols, tmp_path):
    """A format or a program reads each of its units by all of its names, and refuses the
    units that it does not have."""
    for name, metres in units.UNITS.items():
        if units.known_unit(name) in symbols:
            assert place(name, tmp_path) == pytest.approx(metres, rel=1e-12), name
        else:
            with pytest.raises(ValueError, match="unit"):
                place(name, tmp_path)
    with pytest.raises(ValueError, match="furlong"):
        place("furlong", tmp_path)


def test_names():
    from morphogen.gui.tools import LENGTH_UNITS
    from morphogen.printing import processes

    assert units.length_unit(" Millimeter ") == 1e-3 and units.length_unit("µm") == 1e-6
    assert units.length_unit("px", 1e-3) == 1e-3 and units.length_unit("nm", 1e-3) == 1e-9
    assert units.known_unit("micron") == "um" and units.known_unit("px") is None
    assert units.known_unit("um", printing.UNITS_3MF) == "micron"
    assert units.known_unit("nm", printing.UNITS_3MF) is None
    # the names of before the table had its module, and the choices of the interface
    assert processes.length_unit is units.length_unit and processes.UNITS is units.UNITS
    assert sorted(symbol for symbol, _ in LENGTH_UNITS) == sorted(units.SYMBOLS)


def test_the_unit_of_a_realization():
    """A realization and its images know the unit of their domain."""
    for unit in ("um", ""):
        micro = mg.models.Voronoi(n_cells=2).generate(mg.Domain.cube(4.0, unit=unit), seed=1)
        assert units.unit_of(micro) == units.unit_of(micro.voxelize(shape=4)) == unit
    assert units.unit_of(tetrahedron()) == units.unit_of(None) == ""


def by_hand(tree):
    """The dictionaries of ``tree`` that give the sizes of two units of length or more."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            names = [key.value for key, value in zip(node.keys, node.values, strict=True)
                     if getattr(key, "value", None) in units.UNITS
                     and isinstance(getattr(value, "value", None), (int, float))]  # fmt: skip
            if len(names) > 1:
                yield node.lineno, names


def test_one_table_of_the_units():
    """No module but morphogen.units writes the metres (or the millimetres) of the units of
    length."""
    assert list(by_hand(ast.parse("{'mm': 1.0, 'um': 1e-3, 'px': 0}"))) == [(1, ["mm", "um"])]
    found = []
    for path in SOURCES.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"""["'](mm|um|micron|millimeter)["']""", text):
            found += [f"{path.relative_to(SOURCES)}:{line} {names}"
                      for line, names in by_hand(ast.parse(text))]  # fmt: skip
    assert found == []
