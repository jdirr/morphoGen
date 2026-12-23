"""The printing of parts from the rest of morphoGen: the export of surfaces and beams as
STL and 3MF with their checks and fixes, the solids of one phase or several, the runs (the
section printability with a process: reports, values, the part made printable; the outputs
beams and toolpath) and the command `morphogen printability`."""

import json

import numpy as np
import pytest
import yaml

import morphogen as mg
from morphogen import cli
from morphogen.analysis.printability import printability
from morphogen.io.printing import check_3mf, part_surface, read_3mf
from morphogen.mesh.distance import is_closed
from morphogen.printing import build_directions, write_part

pytest.importorskip("skimage")


def lattice(cell="bcc", radius=0.3, size=6.0, unit="mm"):
    model = mg.models.StrutLattice(cell=cell, cell_size=2.0, strut_radius=radius)
    return model.generate(mg.Domain(size=size, periodic=False, unit=unit), seed=1)


#: Two layers normal to x that touch, the phases 1 (1 to 2.25 mm) and 2 (to 4.25 mm): their
#: interface is at the centres of voxels of 0.5 mm
LAYERS = {"type": "sandwich", "axis": 0, "offset": 1.0,
          "layers": [{"thickness": 1.25}, {"thickness": 2.0}]}  # fmt: skip


def layers():
    domain = mg.Domain(size=8.0, periodic=False, unit="mm")
    return mg.models.model_from_config(LAYERS).generate(domain, seed=1)


def sides(surface) -> np.ndarray:
    """The planes normal to x of a surface: where its vertices are within the section of the
    box (to 0.01 mm)."""
    v = surface.vertices
    return np.unique(v[np.all((v[:, 1:] > 1e-6) & (v[:, 1:] < 8 - 1e-6), axis=1), 0].round(2))


def loops(path) -> tuple[float, float]:
    """The span along x of the contours of a toolpath."""
    segments = [s for lay in read_3mf(path)["toolpath"]["layers"] for s in lay["segments"]]
    x = np.concatenate([np.asarray(s["points"])[:, 0] for s in segments if s["type"] == "loop"])
    return float(x.min()), float(x.max())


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


def test_a_solid_of_several_phases_is_one_body(tmp_path):
    """``solid``: a phase or several, inside one closed surface: none between two phases
    that touch, even where their interface is at the points of the grid. All the phases:
    the box."""
    part, both, box = layers(), [1.0, 4.25], [0.0, 8.0]
    for solid, planes in ((None, [1.0, 2.25]), (1, [1.0, 2.25]), (2, [2.25, 4.25]),
                          ((1, 2), both), ([2, 1], both), ((0, 1, 2), box)):  # fmt: skip
        surface = part_surface(part, voxel_size=0.5, solid=solid)
        assert is_closed(surface)
        np.testing.assert_allclose(sides(surface), planes, atol=0.011)
        voxels = part_surface(part.voxelize(voxel_size=0.5), solid=solid)
        assert is_closed(voxels) and len(sides(voxels)) == len(planes)
    file = mg.export(part, tmp_path / "both.stl", voxel_size=0.5, solid=(1, 2))
    np.testing.assert_allclose(sides(mg.io.read_stl(file)), both, atol=0.011)
    for wrong, message in ((9, "phase 9"), ((), "solid"), ((8, 9), "no surface")):
        with pytest.raises(ValueError, match=message):
            part_surface(part, voxel_size=0.5, solid=wrong)


@pytest.mark.parametrize("model", [
    mg.models.Voronoi(n_cells=20, phase_fractions=(0.4, 0.35, 0.25)),
    mg.models.DeadLeavesModel(radius=1.5, phase_fractions=(0.4, 0.35, 0.25)),
])  # fmt: skip
def test_the_part_of_the_other_structures_is_their_phase_1(model):
    part = model.generate(mg.Domain(size=8.0, periodic=False), seed=1)
    assert part.implicit_phases() == [0, 1, 2] and part.solid_phases == (1,)
    surface, first = (part_surface(part, shape=24, solid=k) for k in (None, 1))
    assert np.array_equal(surface.vertices, first.vertices)
    fraction = float(np.mean(part.voxelize(24).data == 1))
    assert surface.volume() / 8.0**3 == pytest.approx(fraction, rel=0.1)
    assert printability(part, shape=24).solid_fraction == pytest.approx(fraction)


def test_export_beams(tmp_path):
    part = lattice(cell="cubic", radius=0.2)
    out = mg.export(part, tmp_path / "beams.3mf", beams=True)
    assert check_3mf(out) == []
    beams = read_3mf(out)["lattices"][0]
    radii = np.asarray(beams["radii"], dtype=float)
    assert np.allclose(radii, 0.2) and len(beams["beams"]) >= 54
    with pytest.raises(ValueError, match="beams"):
        mg.export(part, tmp_path / "beams.stl", beams=True)


def test_export_the_wires_of_a_strand_as_beams(tmp_path):
    """All the wires, of whatever phase, and the beams of a network: the spherocylinders of
    the file hold the points of the solid, and no others."""
    strand = {"type": "strand", "layers": [
        {"wires": 1, "radius": 1.0}, {"wires": 6, "radius": 0.95, "lay_length": 20.0}]}  # fmt: skip
    beams = {"type": "scale_rich_network", "n_ligaments": 30, "dimension": 3,
             "element": "beams", "initial_thickness": 1.0}  # fmt: skip
    points = np.random.default_rng(0).random((3000, 3)) * 8.0
    for config, solid in ((strand, (1, 2)), (beams, (1,))):
        domain = mg.Domain(size=8.0, periodic=False, unit="mm")
        part = mg.models.model_from_config(config).generate(domain, seed=1)
        assert part.solid_phases == solid
        out = mg.export(part, tmp_path / "beams.3mf", beams=True)
        assert check_3mf(out) == []
        (lat,) = read_3mf(out)["lattices"]
        a, b = (lat["vertices"][lat["beams"][:, k]] for k in (0, 1))
        inside = np.zeros(len(points), dtype=bool)
        for start, end, radius in zip(a, b, lat["radii"][:, 0], strict=True):
            axis = end - start
            t = np.clip((points - start) @ axis / (axis @ axis), 0.0, 1.0)
            inside |= np.linalg.norm(points - start - t[:, None] * axis, axis=1) <= radius
        assert np.mean(inside != np.isin(part.phases_at(points), solid)) < 1e-3
        assert 0.02 < inside.mean() < 0.98
        with pytest.raises(ValueError, match="all the solid"):
            mg.export(part, tmp_path / "beams.3mf", beams=True, solid=0)
    framed = mg.models.model_from_config({**beams, "frame": 0.5}).generate(domain, seed=1)
    with pytest.raises(ValueError, match="the frame of the network"):  # (it is not made of beams)
        mg.export(framed, tmp_path / "beams.3mf", beams=True)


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
            "toolpath": {"layer": 0.2},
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
    # a key left empty has its default: an empty limit is that of the process, and was none
    empty = dict.fromkeys(("overhang", "supports", "gap", "min_wall", "checks", "max_voxels"))
    given = {"process": "fff", "build": "x", "bridge": "5 mm", **empty}
    assert load_config({**base, "printability": given}).printability == cfg.printability
    given = {"model": base["model"], "domain": base["domain"], "printability": {"solid": 1},
             "voxels": {"voxel_size": 0.2}, "outputs": {"toolpath": {"solid": None}}}  # fmt: skip
    assert "solid" not in load_config(given).outputs.toolpath  # (that of the printability)
    for bad, message in (({"process": "welding"}, "process"),
                         ({"process": "lpbf", "colour": 1}, "colour.*min_strut"),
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


def test_the_solid_checked_is_the_one_written(tmp_path, capsys):
    """The phase named by ``solid``, or several, is that of the report, of the part and of
    its toolpath: on the command line, in the options of an export, in a run."""
    from morphogen.config import load_config

    part, stl, path = layers(), tmp_path / "part.stl", tmp_path / "part.3mf"
    geometry = mg.io.save_microstructure(part, tmp_path / "layers.json")
    for solid, lower, upper in (("", 1.0, 2.25), ("2", 2.25, 4.25), ("12", 1.0, 4.25)):
        args = ["printability", str(geometry), "--process", "mex", "--voxel-size", "0.5",
                "--output", str(stl), "--toolpath", str(path), "--json"]  # fmt: skip
        assert cli.main([*args, *(a for k in solid for a in ("--solid", k))]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["solid_fraction"] == pytest.approx((upper - lower) / 8.0, abs=0.5 / 8.0)
        np.testing.assert_allclose(sides(mg.io.read_stl(stl)), [lower, upper], atol=0.011)
        first, last = loops(path)
        assert lower < first < lower + 0.5 and upper - 0.5 < last < upper
    checks = {"process": "mex", "voxel_size": 0.5, "solid": 2, "checks": ["size"]}
    write_part(part, stl, voxel_size=0.5, printability=checks)
    np.testing.assert_allclose(sides(mg.io.read_stl(stl)), [2.25, 4.25], atol=0.011)
    config = {"model": LAYERS, "domain": {"size": 8.0, "periodic": False, "unit": "mm"},
              "seed": 1, "printability": checks,
              "outputs": {"directory": str(tmp_path / "out"), "name": "part",
                          "toolpath": {"layer": 2.0}}}  # fmt: skip
    mg.pipeline.run(load_config(config))
    first, last = loops(tmp_path / "out" / "part_0000_toolpath.3mf")
    assert 2.25 < first < 2.75 and 3.75 < last < 4.25
