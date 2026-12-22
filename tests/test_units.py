"""The units of length (morphogen.units): the same names for every format, program and
option, and the unit of the domain where an option gives none."""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest

import morphogen as mg
from morphogen import units
from morphogen.config import ConfigError, load_config
from morphogen.io import cad, printing, rhino
from morphogen.mesh.surface import SurfaceMesh
from morphogen.pipeline import run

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


# -- the unit of the domain, the default of the options that name one ------------------------


def configuration(unit="", **sections) -> dict:
    """The configuration of a run on a box of ``unit``."""
    domain = {"size": 4.0, "periodic": True, **({"unit": unit} if unit else {})}
    return {"model": {"type": "voronoi", "n_cells": 2}, "domain": domain, **sections}


def surfaces(unit, /, **given):
    return configuration(unit, voxels={"shape": 8},
                         outputs={"surface": {"formats": ["3mf"], **given}})  # fmt: skip


def sound(unit, /, **given):
    solid = {"young": 1.0, "poisson": 0.3, "density": 1.0}
    return configuration(unit, mesh={"size": 2.0}, homogenization={
        "method": "fe", "properties": ["plate_sound"], "materials": {1: solid},
        "sound": given})  # fmt: skip


def magnet(unit, /, **given):
    solid = {"ferromagnet": {"saturation": 1.28e6, "exchange": 7.7e-12, "anisotropy": 4.3e6}}
    return configuration(unit, voxels={"shape": 8}, homogenization={
        "method": "fft", "properties": ["hysteresis"], "materials": {1: solid},
        "micromagnetics": {"amplitude": 6e6, "steps": 4, **given}})  # fmt: skip


def laminate(unit, /, **given):
    plies = {"type": "composite_laminate", "plies": ["t700s_epoxy"], **given}
    return {**configuration(unit), "model": {"type": "coating", "model": plies, "thickness": 0.1}}


def of_the_magnet(cfg):
    from morphogen.homogenization.micromagnetics import micromagnetic_options

    return micromagnetic_options(cfg.homogenization.micromagnetics)["length_unit"]


#: The options that name the unit of the lengths: the configuration of a run on a box of a
#: unit, with the option or without it; its metres in the options of the run, and those on a
#: box without a unit; the units that it has; centimetres given in it
OPTIONS = {
    "outputs.surface.unit": (
        surfaces, lambda cfg: units.UNITS[cfg.outputs.surface_unit], 1e-3, PARTS, "cm"),
    "homogenization.sound.length_unit": (
        sound, lambda cfg: cfg.homogenization.sound["unit"], 1e-3, units.SYMBOLS, "cm"),
    "homogenization.micromagnetics.length_unit": (
        magnet, of_the_magnet, 1.0, units.SYMBOLS, "cm"),
    "model.length_unit": (
        laminate, lambda cfg: cfg.model.model.length_unit, 1e-3, units.SYMBOLS, 1e-2),
}  # fmt: skip


@pytest.mark.parametrize("option", OPTIONS)
def test_an_option_takes_the_unit_of_the_domain(option, caplog):
    """The option left out is the unit of the domain when it names a known one, as a line of
    the log says, and its own default otherwise; a unit given in the option is taken."""
    write, metres, default, known, centimetres = OPTIONS[option]
    caplog.set_level("INFO", logger="morphogen")
    for unit in (*units.SYMBOLS, "micron", "", "px"):
        symbol = units.known_unit(unit)
        caplog.clear()
        expected = units.UNITS[symbol] if symbol in known else default
        assert metres(load_config(write(unit))) == expected, unit
        said = [r.levelname for r in caplog.records if r.getMessage().startswith(option + ":")]
        assert said == (["INFO"] if symbol in known else ["WARNING"] if symbol else []), unit
    caplog.clear()
    for unit in ("um", ""):
        given = {option.rpartition(".")[2]: centimetres}
        assert metres(load_config(write(unit, **given))) == 1e-2
    assert not caplog.records


def fixed_defaults(tree):
    """The lines of ``tree`` that give a ``length_unit`` a fixed default: in the parameters of
    a function, in the fields of a class or for a key left out of a mapping."""
    for node in ast.walk(tree):
        if isinstance(node, ast.arguments):
            names = [*node.posonlyargs, *node.args][-len(node.defaults) or None :]
            pairs = [*zip(names, node.defaults, strict=False),
                     *zip(node.kwonlyargs, node.kw_defaults, strict=True)]  # fmt: skip
            defaults = [value for name, value in pairs if name.arg == "length_unit"]
        elif isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "length_unit":
            defaults = node.value.args[:1] if isinstance(node.value, ast.Call) else [node.value]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get":
            defaults = node.args[1:] if getattr(node.args[0], "value", "") == "length_unit" else []
        else:
            continue
        yield from (value.lineno for value in defaults if getattr(value, "value", None) is not None)


def test_no_option_has_a_unit_of_its_own():
    """No ``length_unit`` of the library has a fixed default: it is left out as None, and the
    unit is then that of the domain."""
    example = ("def f(a, length_unit=1.0): pass\n" "def g(*, a, length_unit=1.0): pass\n"
               "class C:\n    length_unit: float = param(1e-3, doc='')\n"
               "x = options.get('length_unit', 'mm')\n"
               "def f(length_unit, a=1.0): options.get('length_unit')\n"
               "def g(length_unit=None): pass\n")  # fmt: skip
    assert sorted(fixed_defaults(ast.parse(example))) == [1, 2, 4, 5]
    found = []
    for path in SOURCES.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "length_unit" in text:
            found += [f"{path.relative_to(SOURCES)}:{line}"
                      for line in fixed_defaults(ast.parse(text))]  # fmt: skip
    assert found == []


@pytest.mark.parametrize("unit", ["um", "cm", ""])
def test_the_files_of_a_run_in_one_unit(unit, tmp_path, monkeypatch):
    """The surfaces (3MF, STEP and 3DM), the struts, the toolpath and the part made printable
    of a run are in the unit of its domain, millimetres when it names none."""
    in_3dm = []
    monkeypatch.setattr(rhino, "write_3dm", lambda *args, unit, **options: in_3dm.append(unit))
    size = 2e-3 / units.length_unit(unit, 1e-3)  # a part of 2 mm
    lattice = {"type": "strut_lattice", "cell": "cubic", "cell_size": size / 2,
               "strut_radius": size / 10}  # fmt: skip
    outputs = {"directory": str(tmp_path), "name": "part", "surface": ["3mf", "step", "3dm"],
               "beams": True, "toolpath": {"layer": size / 10}}  # fmt: skip
    checks = {"process": "pbf_lb_m", "fixes": ["islands"], "voxel_size": size / 16}
    run(load_config({"model": lattice, "domain": {"size": size, "periodic": False, "unit": unit},
                     "seed": 1, "voxels": {"shape": 16}, "printability": checks,
                     "outputs": outputs}))  # fmt: skip
    name = units.known_unit(unit or "mm", printing.UNITS_3MF)
    found = {path.name.removeprefix("part_0000"): printing.read_3mf(path)["unit"]
             for path in tmp_path.glob("*.3mf")}  # fmt: skip
    assert found == dict.fromkeys([".3mf", "_beams.3mf", "_printable.3mf", "_toolpath.3mf"], name)
    assert cad.step_length_unit(tmp_path / "part_0000.step") == name and in_3dm == [name]


def test_files_in_several_units(caplog):
    """A run whose options put its files in several units says so."""
    outputs = {"surface": {"formats": ["3mf"], "unit": "micron"}, "beams": True}
    for unit in ("um", "mm", ""):
        caplog.clear()
        load_config(configuration(unit, voxels={"shape": 8}, outputs=outputs))
        said = [r.getMessage() for r in caplog.records]
        assert len(said) == (unit != "um") and all("outputs.beams in mm" in text for text in said)


def test_the_limits_of_a_process_need_a_known_unit():
    """An unknown unit of a part is refused when the file is read, where the limits of a process
    need its metres: it stopped the run after the generation. The measures alone take any."""
    for unit, given in (("px", {}), ("mm", {"unit": "px"}), ("mm", {"unit": 5})):
        with pytest.raises(ConfigError, match=r"printability\.unit: one of m, dm, .* got ('px'|5)"):
            load_config(configuration(unit, printability={"process": "mex", **given}))
        load_config(configuration(unit, voxels={"shape": 8}, printability=given))
    empty = {**configuration(), "domain": {"size": 4.0, "unit": None}}  # (a key without a value)
    assert load_config(empty).domain.unit == ""


# -- the same results in every unit ----------------------------------------------------------


def test_a_magnet_in_any_unit():
    """The loop of two grains that exchange is that of their image in metres, whatever the
    unit of their domain."""
    from morphogen.homogenization.materials import Material
    from morphogen.homogenization.micromagnetics import run_hysteresis

    solid = Material(ferromagnet={"saturation": 1.28e6, "exchange": 7.7e-12, "anisotropy": 4.3e6})
    data = np.zeros((4, 1, 1), dtype=np.uint8)
    grains = np.arange(4).reshape(4, 1, 1) // 2
    axes = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # the second grain turned about x
    loops = []
    for unit, size in (("nm", 8.0), ("um", 8e-3), ("", 8e-9), ("", 8.0)):
        image = mg.VoxelImage(data + 1, (size / 4,) * 3, periodic=True,
                              metadata={"domain": {"unit": unit}})  # fmt: skip
        loops.append(run_hysteresis(image, {1: solid}, {"amplitude": 8e6, "steps": 4},
                                    grains=grains, orientations=axes).magnetizations)  # fmt: skip
    for loop in loops[:2]:
        assert np.allclose(loop, loops[2], rtol=1e-9, atol=0.1)
    assert np.abs(loops[3] - loops[2]).max() > 1e4  # (two grains of 4 m do not exchange)


def test_a_laminate_in_any_unit():
    """The plies of a laminate, in metres, have their place in the box in any unit, and its
    realization keeps the model that made it."""
    model = mg.models.CompositeLaminate(plies=("t700s_epoxy", {"ply": "epoxy_foam"}))  # 10.1 mm
    shares = []
    for unit, mm in (("", 1.0), ("mm", 1.0), ("um", 1e3), ("m", 1e-3)):
        domain = mg.Domain((mm, mm, 12.0 * mm), periodic=False, unit=unit)
        micro = model.generate(domain, seed=1)
        assert micro.model == model
        image = micro.voxelize(shape=(2, 2, 240))
        shares.append(np.bincount(image.data.ravel(), minlength=3) / image.data.size)
        assert model.theory(domain)["thickness"] == pytest.approx(model.thickness * mm)
    assert (shares[0] > 0.0).all() and np.allclose(shares, shares[0])


def test_the_flow_through_a_bed_in_any_unit():
    """The permeability of a bed in m^2 is that of its image in micrometres when the domain
    names no unit, and in the unit of the domain otherwise."""
    from morphogen.homogenization.packed_beds import bed_flow

    model = mg.models.StrutLattice(cell="cubic", cell_size=4.0, strut_radius=1.0)
    image = model.generate(mg.Domain.cube(4.0), seed=1).voxelize(shape=8)
    metres = {}
    for unit in ("", "um", "mm"):
        image.metadata["domain"]["unit"] = unit
        flow = bed_flow(image, tol=1e-2)
        metres[unit] = flow["permeability_m2"] / flow["permeability"]
    assert metres == pytest.approx({"": 1e-12, "um": 1e-12, "mm": 1e-6})


def test_the_struts_of_a_lattice_in_its_units(tmp_path):
    """structure.3mf was in millimetres whatever the ``units`` of the lattice."""
    from morphogen.lattices.run import load_lattice_config, run_lattice

    said = []
    cases = (("MPa mm", "millimeter"), ("Pa m", "meter"), ("um", "micron"),
             (None, "millimeter"), ("nm", "millimeter"), ("SI", "meter"),
             ("MPa", "millimeter"), ({"stress": "MPa"}, "millimeter"),
             ({"stress": "MPa", "length": "cm"}, "centimeter"))  # fmt: skip
    for number, (given, name) in enumerate(cases):
        lattice = {"cells": [1, 1, 1], "cell_size": 2.0, "families": "bcc", "radius": 0.1}
        folder = tmp_path / str(number)
        outputs = {"directory": str(folder), "beams_3mf": True, "figures": False}
        config = {"lattice": lattice, "units": given, "outputs": outputs}
        run_lattice(load_lattice_config(config), log=lambda text, *a: said.append(text % a))
        assert printing.read_3mf(folder / "structure.3mf")["unit"] == name, given
    assert [text for text in said if "has no nm" in text]


def test_a_deck_of_explicit_dynamics_in_any_unit(tmp_path):
    """The lengths of the deck are those of the morphology in the units of the deck."""
    from morphogen import dynamics

    metal = {"young": 70e3, "poisson": 0.3, "density": 2.7e-9}
    model = mg.models.model_from_config({"type": "boolean_spheres", "volume_fraction": 0.3,
                                         "radius": 0.2})  # fmt: skip
    for unit, system, edge in (("", "Mg mm s", 8.0), ("mm", "Mg mm s", 8.0), ("um", None, 8e-3),
                               ("m", "Mg mm s", 8e3), ("um", "kg m s", 8e-6)):  # fmt: skip
        micro = model.generate(mg.Domain.cube(8.0, unit=unit), seed=1)
        test = dynamics.explicit_test(micro, {0: metal, 1: metal}, "compression", tmp_path,
                                      resolution=2, units=system, run=False)  # fmt: skip
        assert test.inputs.manifest["lengths"] == pytest.approx([edge] * 3)
    assert dynamics.UnitSystem().length_scale("pixel") == 1.0


def test_the_command_of_a_deck_takes_the_unit_of_the_domain(tmp_path):
    """``morphogen radioss export`` of a geometry, by its voxels or by a conforming mesh, and of
    an image, as in Python; a ``--length-scale`` given is taken."""
    from morphogen.cli import main
    from morphogen.io import save_image, save_microstructure
    from morphogen.io.radioss import MANIFEST

    box = mg.Domain.cube(8.0, unit="um", periodic=False)
    micro = mg.models.Voronoi(n_cells=2).generate(box, seed=1)
    save_microstructure(micro, tmp_path / "cell.json")
    save_image(micro.voxelize(shape=2), tmp_path / "cell.npz")
    (tmp_path / "metal.yaml").write_text("1: {young: 70e3, poisson: 0.3, density: 2.7e-9}\n")
    metal = ["--materials", str(tmp_path / "metal.yaml"), "-o", str(tmp_path / "deck")]
    for source, options, edge in (
        ("cell.json", ["--voxels", "2"], 8e-3),
        ("cell.json", ["--mesh", "conforming", "--element-size", "4"], 8e-3),
        ("cell.npz", ["--units", "kg m s"], 8e-6),
        ("cell.npz", ["--length-scale", "1"], 8.0),
    ):
        assert main(["radioss", "export", str(tmp_path / source), *metal, *options]) == 0
        manifest = json.loads((tmp_path / "deck" / MANIFEST).read_text(encoding="utf-8"))
        assert manifest["lengths"] == pytest.approx([edge] * 3)


def test_an_image_has_the_unit_of_its_domain(tmp_path):
    """The checks of a process and the files of a part take an image in the unit of the domain
    that it was made from, as the realization: it was in millimetres whatever the unit."""
    from morphogen.analysis.printability import make_printable, printability

    x = np.arange(8) - 3.5
    ball = (x**2 + x[:, None] ** 2 + x[:, None, None] ** 2 < 9.0).astype(np.uint8)
    for unit, metres in (("um", 1e-6), ("cm", 1e-2), ("", 1e-3)):
        domain = mg.Domain.cube(4.0, unit=unit, periodic=False)
        image = mg.VoxelImage(ball, (0.5,) * 3, metadata={"domain": domain.to_dict()})
        path = printing.write_part(image, tmp_path / "ball.3mf")
        assert units.length_unit(printing.read_3mf(path)["unit"]) == metres
        # a wall of a third of the ball, for a process whose limits are in millimetres
        limit = {"min_wall": f"{1e3 * metres} mm", "min_hole": None, "gap": None}
        report = printability(image, "pbf_lb_m", checks=("walls",), **limit)
        assert report.unit == (unit or "mm") and report.printable
        assert make_printable(image, "pbf_lb_m", fixes=(), **limit).data.shape == (8, 8, 8)
    image.metadata["domain"]["unit"] = "px"
    with pytest.raises(ValueError, match="px"):
        printing.write_part(image, tmp_path / "ball.3mf")
    assert printing.write_part(image, tmp_path / "ball.3mf", unit="mm")
