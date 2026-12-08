"""The model ``kirigami`` (a sheet cut by a string of the line notation, as a prism) and the
command ``morphogen kirigami``: the exact fraction of the material, the voxels and the
implicit function of the cut sheet, its pieces split into convex polygons, the sheet
across each axis, the round trip, the errors; the actions of the command."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen import cli
from morphogen.kirigami import corpus
from morphogen.kirigami.notation import NotationError, geometry_key, parse
from morphogen.models.kirigami import Kirigami, KirigamiSheet, convex_parts, solid_parts

# a slit of 20 mm, a square hole of 10 x 20 mm and a solid of 6 x 10 mm in it
STRING = "V20@0,0;X(-30,-10;-20,-10;-20,10;-30,10);+(-28,-5;-22,-5;-22,5;-28,5)"


def _area(p):
    x, y = np.asarray(p, dtype=float).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def test_fraction_voxels_and_function():
    """On a sheet of 80 x 40 mm filling the domain: the material is the sheet less the
    hole and the slot of the slit (0.5 x 20.5 mm, square caps), the solid added back; the
    voxels, sub-sampled, find it; the implicit function is the distance near the pieces."""
    model = Kirigami(string=STRING, cut_width=0.5)
    domain = mg.Domain((80.0, 40.0, 0.1), periodic=False)
    theory = model.theory(domain)
    assert theory["volume_fraction"] == pytest.approx((3200.0 - 0.5 * 20.5 - 200.0 + 60.0) / 3200.0)
    assert theory["cut_density"] == pytest.approx(20.0 / 3200.0)
    assert (theory["n_cuts"], theory["n_holes"], theory["n_solids"]) == (1.0, 1.0, 1.0)
    s = model.generate(domain, seed=0)
    assert isinstance(s, KirigamiSheet) and model.expected_count(domain) == 1.0
    assert s.key == parse(STRING).pattern(80.0, 40.0).key() == geometry_key(STRING, 80.0, 40.0)
    assert s.string == parse(STRING).canonical
    assert s.summary()["cut_length"] == 20.0 and s.summary()["n_pieces"] == 4
    fraction = s.voxelize(voxel_size=0.1, supersampling=4).data.mean()
    assert fraction == pytest.approx(theory["volume_fraction"], abs=1e-6)
    pts = np.array([[40.0, 20.0], [15.0, 20.0], [11.0, 20.0], [5.0, 5.0], [40.0, 35.0], [-1, 5]])
    pts = np.column_stack([pts, np.full(len(pts), 0.05)])
    # the slot (half its width), the solid, the hole, the sheet, beyond the cap, outside
    assert s.level_set_at(pts) == pytest.approx([0.25, -3.0, 1.0, -5.0, -4.75, 1.0])
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert back.key == s.key and back.string == s.string
    assert np.array_equal(back.voxelize(voxel_size=0.5).data, s.voxelize(voxel_size=0.5).data)


def test_the_sheet_across_any_axis():
    """The sheet in the plane (y, z) of a domain thin along x: the same fraction, with
    the slit as a slot of the default width of the cut, 0.2 mm."""
    domain = mg.Domain((0.1, 80.0, 40.0), periodic=False)
    model = Kirigami(string=STRING, axis=0)
    assert model.sheet_size(domain) == (80.0, 40.0)
    expected = (3200.0 - 0.2 * 20.2 - 200.0 + 60.0) / 3200.0
    assert model.theory(domain)["volume_fraction"] == pytest.approx(expected)
    s = model.generate(domain)
    pts = np.array([[0.05, 40.0, 20.0], [0.05, 15.0, 20.0], [0.05, 5.0, 5.0]])
    assert s.level_set_at(pts) == pytest.approx([0.1, -3.0, -5.0])


def test_a_sheet_smaller_or_larger_than_the_domain():
    domain = mg.Domain((100.0, 50.0, 1.0), periodic=False)
    small = Kirigami(string=STRING, length=80.0, width=40.0, cut_width=0.5)
    theory = small.theory(domain)
    assert theory["volume_fraction"] == pytest.approx(3049.75 / 5000.0)
    s = small.generate(domain)
    assert s.level_set_at(np.array([[5.0, 25.0, 0.5]]))[0] > 0.0  # around the sheet: void
    assert s.level_set_at(np.array([[50.0, 25.0, 0.5]]))[0] == pytest.approx(0.25)  # centred
    large = Kirigami(string=STRING, length=120.0)
    assert "volume_fraction" not in large.theory(domain)
    assert large.theory() == {}  # the width is that of a domain
    with pytest.raises(ValueError, match="needs a domain"):
        large.pattern()


def test_the_rotating_squares_of_the_template():
    """The default design: rotating squares of Cho et al. (2014) on a sheet of 72 x 64 mm,
    the fraction of the material that of its mesh."""
    from morphogen.kirigami.mesh import material_area, mesh_sheet
    from morphogen.models.kirigami import drawn

    model = Kirigami()
    domain = mg.Domain((72.0, 64.0, 2.0), periodic=False)
    pattern = model.pattern(domain)
    theory = model.theory(domain)
    assert theory["n_cuts"] == 65.0
    area = mesh_sheet(drawn(pattern, 0.2)).area()
    assert theory["volume_fraction"] == pytest.approx(area / (72.0 * 64.0), rel=1e-9)
    assert material_area(drawn(pattern, 0.2)) == pytest.approx(area, rel=1e-9)


def test_convex_parts():
    """Polygons split into convex parts of at most eight vertices, of the same area."""
    ell = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    teeth = [(k, y) for k in range(8, 0, -1) for y in ((3, 1) if k % 2 == 0 else (1, 3))]
    comb = [(0, 0), (9, 0), (9, 3), *teeth, (0, 3)]  # nine teeth
    disc = [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 31)[:-1]]
    for polygon, n_min in ((ell, 2), (comb, 5), (disc, 4)):
        parts = convex_parts(polygon)
        assert len(parts) >= n_min
        assert sum(abs(_area(p)) for p in parts) == pytest.approx(abs(_area(polygon)))
        for p in parts:
            assert 3 <= len(p) <= 8
            d = np.diff(np.vstack([p, p[:2]]), axis=0)
            turns = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
            assert np.all(turns >= -1e-12) or np.all(turns <= 1e-12)  # convex
    star = [(math.cos(t), math.sin(t)) for t in np.radians(90 + 144 * np.arange(5))]
    for bad in ([(0, 0), (2, 2), (2, 0), (0, 2)], star):  # a bow tie, a pentagram
        with pytest.raises(ValueError, match="not simple"):
            convex_parts(bad)


def test_solid_parts():
    pattern = parse("+E(10,4,30)@0,0;+B(-20,0;-15,10;-5,10;0,0)w2").pattern(60.0, 40.0)
    ellipse, strip = pattern.solids
    area = sum(abs(_area(p)) for p in solid_parts(ellipse))
    assert math.pi * 40.0 - 0.26 < area < math.pi * 40.0  # the outline within 0.01 mm
    parts = solid_parts(strip)
    assert len(parts) > 1 and all(len(p) <= 8 for p in parts)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"string": "V5@"}, "expected a number"), ({"axis": 3}, "axis"),
     ({"length": -1.0}, "positive length"), ({"cut_width": 0.0}, "cut_width"),
     ({"overcut": -1.0}, "overcut")],
)  # fmt: skip
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Kirigami(**kwargs)


def test_no_periodic_sheet():
    with pytest.raises(ValueError, match="periodic"):
        Kirigami().generate(mg.Domain((72.0, 64.0, 2.0), periodic=True))
    assert issubclass(NotationError, ValueError)


# -- the command -------------------------------------------------------------------------------


def test_command_strings(capsys):
    assert cli.main(["kirigami", "canonical", "H5@0,0;V5@1,0"]) == 0
    assert capsys.readouterr().out.strip() == "H5@0,0;V5@1,0"
    assert cli.main(["kirigami", "key", "V80@0,0", "-L", "182", "-W", "100"]) == 0
    assert capsys.readouterr().out.strip() == geometry_key("V80@0,0", 182.0, 100.0)
    assert cli.main(["kirigami", "check", "V80@0,0", "-L", "182", "-W", "100", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    split = ["kirigami", "check", "V120@0,0;H5@50,0", "-L", "182", "-W", "100", "--strict"]
    assert cli.main(split) == 1
    assert "cut in two" in capsys.readouterr().out
    assert cli.main(["kirigami", "key", "V80@0,0"]) == 2  # no sheet
    assert "--length and --width" in capsys.readouterr().err
    assert cli.main(["kirigami", "key", "V80@0,0", "--corpus", "single slit"]) == 2
    assert cli.main(["kirigami", "canonical", "V5@"]) == 2


def test_command_corpus(capsys):
    assert cli.main(["kirigami", "corpus", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in rows] == [e.name for e in corpus.CORPUS]
    entry = corpus.get("single slit")
    assert cli.main(["kirigami", "corpus", entry.name]) == 0
    assert entry.key() in capsys.readouterr().out
    assert cli.main(["kirigami", "key", "--corpus", entry.name]) == 0
    assert capsys.readouterr().out.strip() == entry.key()


def test_command_files(tmp_path, capsys):
    svg, msh, stl = tmp_path / "cut.svg", tmp_path / "sheet.msh", tmp_path / "sheet.stl"
    args = ["V40@0,0;X(-30,-5;-20,-5;-20,5;-30,5)", "-L", "100", "-W", "60"]
    assert cli.main(["kirigami", "export", *args, "-o", str(svg)]) == 0
    assert cli.main(["kirigami", "import", str(svg), "--json"]) == 0
    found = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert found["key"] == geometry_key(args[0], 100.0, 60.0)
    assert found["counts"] == {"cuts": 1, "slots": 0, "holes": 1, "solids": 0}
    assert cli.main(["kirigami", "mesh", *args, "-o", str(msh), "--h-far", "5"]) == 0
    assert "triangles" in capsys.readouterr().out and msh.stat().st_size > 0
    assert cli.main(["kirigami", "export", *args, "-o", str(stl)]) == 2  # no thickness
    assert cli.main(["kirigami", "export", *args, "-o", str(stl), "--thickness", "0.5"]) == 0
    assert stl.stat().st_size > 84


def test_command_simulate(tmp_path, capsys):
    table = tmp_path / "path.csv"
    sheet = [
        "kirigami",
        "simulate",
        "V6@0,0",
        "-L",
        "20",
        "-W",
        "10",
        "--h-cut",
        "1",
        "--h-far",
        "3",
    ]
    args = [*sheet, "--delta", "0.2", "--steps", "3", "--table", str(table), "--json"]
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["linear"]["threshold"] == pytest.approx(0.045, rel=0.05)
    assert 0.0 < out["linear"]["stiffness_ratio"] < 1.0 and len(out["path"]) == 5
    assert table.read_text().splitlines()[0] == "delta_mm,force_N,deflection_mm"
    assert len(table.read_text().splitlines()) == 6
    args = [*sheet, "--delta", "2", "--steps", "2", "--in-plane", "--law", "neo-hookean"]
    assert cli.main(args) == 0
    assert "deflection" in capsys.readouterr().out
