"""The printing of parts from the rest of morphoGen: the export of surfaces and beams as
STL and 3MF with their checks and fixes, the runs (the section printability with a
process: reports, values, the part made printable; the outputs beams and toolpath) and
the command `morphogen printability`."""

import json
import logging

import numpy as np
import pytest
import yaml

import morphogen as mg
from morphogen import cli
from morphogen.io.printing import UNITS, check_3mf, read_3mf
from morphogen.printing import build_directions, write_part

pytest.importorskip("skimage")


def lattice(cell="bcc", radius=0.3, size=6.0, unit="mm"):
    model = mg.models.StrutLattice(cell=cell, cell_size=2.0, strut_radius=radius)
    return model.generate(mg.Domain(size=size, periodic=False, unit=unit), seed=1)


def test_export_surfaces(tmp_path):
    part = lattice()
    stl = mg.export(part, tmp_path / "part.stl", voxel_size=0.1)
    assert stl.stat().st_size > 84
    out = mg.export(part, tmp_path / "part.3mf", voxel_size=0.1)
    assert check_3mf(out) == []
    data = read_3mf(out)
    assert data["unit"] == "millimeter" and len(data["meshes"]) == 1
    image = part.voxelize(voxel_size=0.1)
    assert check_3mf(mg.export(image, tmp_path / "image.3mf")) == []


def test_unit_of_an_image(tmp_path):
    """The file of an image is in the unit of its domain, as that of its realization; a unit
    that is given wins, and an image without one is in millimetres."""
    part = lattice(size=2.0, unit="um")
    voxels = part.voxelize(voxel_size=0.1)
    bare = mg.VoxelImage(voxels.data, spacing=voxels.spacing)
    for obj, given, unit in ((part, None, "micron"), (voxels, None, "micron"),
                             (voxels, "cm", "centimeter"), (bare, None, "millimeter")):  # fmt: skip
        assert read_3mf(write_part(obj, tmp_path / "part.3mf", unit=given))["unit"] == unit


def test_export_beams(tmp_path):
    part = lattice(cell="cubic", radius=0.2)
    out = mg.export(part, tmp_path / "beams.3mf", beams=True)
    assert check_3mf(out) == []
    beams = read_3mf(out)["lattices"][0]
    radii = np.asarray(beams["radii"], dtype=float)
    assert np.allclose(radii, 0.2) and len(beams["beams"]) >= 54
    with pytest.raises(ValueError, match="beams"):
        mg.export(part, tmp_path / "beams.stl", beams=True)


def test_export_with_printability(tmp_path):
    part = lattice(cell="cubic", radius=0.1)  # struts thinner than the walls of the process
    with pytest.warns(UserWarning, match="not printable"):
        written = mg.export(part, tmp_path / "thin.stl", voxel_size=0.05,
                            printability="pbf_lb_m")  # fmt: skip
    assert [p.name for p in written] == ["thin.stl", "thin_printability.json"]
    report = json.loads((tmp_path / "thin_printability.json").read_text())
    assert not report["printable"]
    with pytest.raises(ValueError, match="not printable"):
        mg.export(part, tmp_path / "strict.stl", voxel_size=0.05,
                  printability={"process": "pbf_lb_m", "strict": True})  # fmt: skip
    fixed = write_part(part, tmp_path / "fixed.3mf", voxel_size=0.05,
                       printability={"process": "pbf_lb_m", "fixes": ["walls"],
                                     "checks": ["walls"]})  # fmt: skip
    assert [p.name for p in fixed] == [
        "fixed.3mf",
        "fixed_printability.json",
        "fixed_printability_fixed.json",
    ]
    after = json.loads((tmp_path / "fixed_printability_fixed.json").read_text())
    walls = next(f for f in after["findings"] if f["check"] == "walls")
    assert walls["passed"]


def test_build_directions():
    part = lattice(cell="cubic", radius=0.25)
    reports = build_directions(part, "pbf_lb_m", voxel_size=0.1)
    assert len(reports) == 6
    flat = [r.finding("struts").details["flat"] for r in reports]
    assert flat == sorted(flat) or len(set(flat)) == 1


def test_outputs_of_a_run(tmp_path):
    config = {
        "model": {"type": "strut_lattice", "cell": "cubic", "cell_size": 2.0,
                  "strut_radius": 0.3},
        "domain": {"size": 6.0, "periodic": False, "unit": "mm"},
        "seed": 1,
        "voxels": {"voxel_size": 0.1},
        "printability": {"process": "pbf_lb_m", "fixes": ["islands"], "min_wall": "0.3 mm",
                         "voxel_size": 0.1},
        "outputs": {
            "directory": "out",
            "name": "part",
            "surface": ["stl", "3mf"],
            "beams": True,
            "toolpath": {"layer": 0.2, "order": "ranks"},
        },
    }  # fmt: skip
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert cli.main(["run", str(path)]) == 0
    out = tmp_path / "out"
    names = {p.name for p in out.iterdir()}
    for name in ("part_0000.stl", "part_0000.3mf", "part_0000_beams.3mf",
                 "part_0000_printability.json", "part_0000_printability_fixed.json",
                 "part_0000_printable.3mf", "part_0000_toolpath.3mf"):  # fmt: skip
        assert name in names, name
    for name in ("part_0000.3mf", "part_0000_beams.3mf", "part_0000_printable.3mf",
                 "part_0000_toolpath.3mf"):  # fmt: skip
        assert check_3mf(out / name) == [], name
    report = json.loads((out / "part_0000_printability.json").read_text())
    assert report["process"]["min_wall"] == pytest.approx(0.3)
    rows = mg.pipeline.read_rows(out / "results.csv")
    for key in ("printability.printable", "printability.process.walls_passed",
                "printability.fixed_printable", "printability.toolpath_layers"):  # fmt: skip
        assert key in rows[0], key


def test_the_unit_of_the_files_of_a_run(tmp_path, caplog):
    """The surfaces of a run are in the unit of its domain, as its struts: a box of 6 um is
    6e-6 m long in both. A unit given wins; millimetres for a domain without a unit, and for
    one in a unit that a format asked for lacks, which is told once."""
    from morphogen.config import load_config

    data = {"model": {"type": "strut_lattice", "cell": "cubic", "cell_size": 2.0,
                      "strut_radius": 0.3},
            "domain": {"size": 6.0, "periodic": False, "unit": "um"},
            "voxels": {"shape": 24}, "seed": 1,
            "outputs": {"directory": str(tmp_path), "name": "part", "beams": True,
                        "surface": ["3mf", "step"]}}  # fmt: skip
    mg.pipeline.run(load_config(data))
    surface, struts = (read_3mf(tmp_path / f"part_0000{k}.3mf") for k in ("", "_beams"))
    assert surface["unit"] == struts["unit"] == "micron"
    edges = np.ptp(surface["meshes"][0]["vertices"], axis=0) * UNITS[surface["unit"]]
    assert edges == pytest.approx(6e-6, rel=1e-9)
    assert "SI_UNIT(.MICRO.,.METRE.)" in (tmp_path / "part_0000.step").read_text()

    both, given = ["3mf", "step"], {"formats": ["3mf"], "unit": "millimeter"}
    for unit, formats, name, told in (
        ("mm", both, "millimeter", 0),
        ("", both, "millimeter", 0),
        (None, both, "millimeter", 0),  # (left blank)
        ("um", {"formats": both, "phases": "all"}, "micron", 0),
        ("um", given, "millimeter", 0),
        ("in", "3mf", "inch", 0),
        ("in", both, "millimeter", 1),  # (none in STEP)
        ("nm", ["3dm"], "millimeter", 1),
        ("nm", ["stl"], "millimeter", 0),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="morphogen"):
            cfg = load_config({**data, "domain": {"size": 6.0, "unit": unit},
                               "outputs": {"surface": formats}})  # fmt: skip
        assert (cfg.outputs.surface_unit, len(caplog.records)) == (name, told), (unit, formats)


def part_in(unit, folder, printability=None, **outputs):
    """The configuration of a run on two lattices in a box of 6 ``unit``."""
    return {"model": {"type": "strut_lattice", "cell": "cubic", "cell_size": 2.0,
                      "strut_radius": 0.3},
            "domain": {"size": 6.0, "periodic": False, "unit": unit},
            "voxels": {"shape": 24}, "seed": 1, "realizations": 2, "printability": printability,
            "outputs": {"directory": str(folder), "name": "part", **outputs}}  # fmt: skip


def test_struts_and_repaired_parts_in_nanometres(tmp_path, caplog):
    """3MF has no nanometre: the struts and the part made printable are written as the surfaces,
    the numbers of the domain in millimetres, the files of the same box in mm. It is told once
    for each output, when the configuration is read, not at each realization."""
    from morphogen.config import load_config

    section = {"process": "pbf_lb_m", "checks": ["islands"], "fixes": ["islands"],
               "voxel_size": 0.25}  # fmt: skip
    for unit, told in (("mm", 0), ("nm", 3)):
        cfg = load_config(part_in(unit, tmp_path / unit, section, surface=["3mf"], beams=True))
        assert len(caplog.records) == told
        mg.pipeline.run(cfg)
        assert len(caplog.records) == told
    for key in ("outputs.surface", "outputs.beams", "printability.fixes"):
        assert sum(r.getMessage().startswith(f"{key}: files in millimeter")
                   and "'nm'" in r.getMessage() for r in caplog.records) == 1, key  # fmt: skip
    for name in ("part_0001.3mf", "part_0001_beams.3mf", "part_0001_printable.3mf"):
        here, reference = (read_3mf(tmp_path / unit / name) for unit in ("nm", "mm"))
        assert here["unit"] == reference["unit"] == "millimeter", name
        kind = "lattices" if "beams" in name else "meshes"
        assert np.array_equal(here[kind][0]["vertices"], reference[kind][0]["vertices"]), name


def test_units_without_toolpath_or_process(tmp_path, caplog):
    """A toolpath in a unit that 3MF lacks, and the limits of a process in one that is no
    length, are refused when the configuration is read; a unit given to the checks is theirs,
    and what needs no unit is never refused."""
    from morphogen.config import ConfigError, load_config

    process = {"process": "pbf_lb_m"}
    in_mm = {**process, "unit": "mm"}
    for unit, section, outputs, message in (
        ("nm", None, {"toolpath": True}, "outputs.toolpath: .*'nm'"),
        ("px", in_mm, {"toolpath": {"layer": 0.1}}, "outputs.toolpath: .*'px'"),
        ("px", process, {}, "printability.process: .*'px'"),
        ("mm", {**process, "unit": "px"}, {}, "printability.process: .*'px'"),
    ):
        with pytest.raises(ConfigError, match=message):
            load_config(part_in(unit, tmp_path, section, **outputs))
    for unit, section, outputs, told in (
        ("px", None, {"image": ["npz"], "beams": False, "toolpath": False}, 0),
        ("px", {"min_wall": 0.3}, {"surface": ["stl"]}, 0),
        ("px", {**in_mm, "fixes": ["islands"]}, {"beams": True}, 1),  # (the struts)
        ("nm", process, {}, 0),
        ("um", {**process, "fixes": ["islands"]}, {"beams": True, "toolpath": True}, 0),
        ("", {**process, "fixes": ["islands"]}, {"beams": True, "toolpath": True}, 0),
    ):
        caplog.clear()
        load_config(part_in(unit, tmp_path, section, **outputs))
        assert len(caplog.records) == told, (unit, section, outputs)


def test_section_printability():
    """The section printability: the measures need the voxels of the run, a process does
    not; its limits, fixes and checks are checked."""
    from morphogen.config import ConfigError, load_config

    base = {"model": {"type": "strut_lattice", "cell": "cubic", "cell_size": 2.0,
                      "strut_radius": 0.3},
            "domain": {"size": 6.0, "periodic": False, "unit": "mm"}}  # fmt: skip
    with pytest.raises(ConfigError, match="voxel grid"):
        load_config({**base, "printability": True})
    cfg = load_config({**base, "printability": "lpbf"})
    assert cfg.printability["process"] == "lpbf" and cfg.printability["build"] == "+z"
    cfg = load_config({**base, "printability": {"process": "fff", "build": "x",
                                                "bridge": "5 mm"}})  # fmt: skip
    assert cfg.printability["build"] == "+x" and cfg.printability["limits"] == {"bridge": "5 mm"}
    for bad, message in (({"process": "welding"}, "process"),
                         ({"process": "lpbf", "colour": 1}, "limit"),
                         ({"process": "lpbf", "fixes": ["paint"]}, "fixes"),
                         ({"process": "lpbf", "build": "up"}, "build"),
                         ({"fixes": ["walls"]}, "fixes")):  # fmt: skip
        with pytest.raises(ConfigError, match=message):
            load_config({**base, "voxels": {"voxel_size": 0.2}, "printability": bad})


def test_command(tmp_path, capsys):
    assert cli.main(["printability", "--list"]) == 0
    listed = capsys.readouterr().out
    assert "pbf_lb_m" in listed and "PBF-LB/M" in listed
    geometry = tmp_path / "part.json"
    mg.io.save_microstructure(lattice(cell="cubic", radius=0.1), geometry)
    code = cli.main(["printability", str(geometry), "--process", "lpbf", "--voxel-size",
                     "0.05", "--report", str(tmp_path / "r.json"), "--map",
                     str(tmp_path / "m.vti"), "--strict", "--json"])  # fmt: skip
    assert code == 1
    data = json.loads(capsys.readouterr().out)
    assert not data["printable"] and len(data["written"]) == 2
    # thinner limits of one's own: the struts pass, and the part is written
    args = ["printability", str(geometry), "--limit", "min_wall=0.15", "min_strut=0.15",
            "--voxel-size", "0.05", "--output", str(tmp_path / "p.3mf"), "--json"]  # fmt: skip
    code = cli.main(args)
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["process"]["min_wall"] == pytest.approx(0.15)
    struts = next(f for f in data["findings"] if f["check"] == "struts")
    assert struts["details"]["thin"] == 0
    assert check_3mf(tmp_path / "p.3mf") == []


def test_command_on_an_image_without_a_unit(tmp_path, capsys):
    """An image whose file keeps no unit is taken in millimetres: the command says so on the error
    stream, out of its JSON; it says nothing when the file or ``--unit`` gives the unit."""
    voxels = lattice(size=2.0, unit="um").voxelize(voxel_size=0.1)
    for name, options, unit in (("a.vti", [], "mm"), ("a.tif", [], "mm"), ("a.npz", [], "um"),
                                ("a.vti", ["--unit", "um"], "um")):  # fmt: skip
        if name == "a.tif":
            pytest.importorskip("tifffile")
        file = mg.io.save_image(voxels, tmp_path / name)
        assert cli.main(["printability", str(file), "--json", *options]) == 0
        out, err = capsys.readouterr()
        assert json.loads(out)["unit"] == unit
        assert err.count(f"{name} gives no unit") == (unit == "mm")
