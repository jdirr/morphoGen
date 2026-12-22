"""Printability by a process (morphogen.analysis.printability with a process of
morphogen.printing.processes): the limits of the processes and their units; the
checks on voxels of simple parts whose faults are known (thin walls and narrow pores at
the size of the ball, closed cavities, voids out of reach of a drain, loose pieces, the
self-supporting angle of a staircase and of an overhang), the struts of lattices checked
exactly; the fixes, after which the checks pass; the reports."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.analysis import printability as module
from morphogen.analysis.printability import _ball_opening, thickened
from morphogen.image import VoxelImage
from morphogen.printing import (
    Process,
    get_process,
    length_unit,
    list_processes,
    load_processes,
    make_printable,
    printability,
    self_supported,
    sources,
)

#: A process of round limits (lengths in metres): walls 0.4 mm, holes 0.5 mm, drains 2 mm
LPBF = Process(
    name="test", title="a test process", category="PBF-LB/M", layer=30e-6, min_wall=0.4e-3,
    min_strut=0.3e-3, min_hole=0.5e-3, drain=2e-3, overhang=45.0, spot=80e-6,
    supports=True, trapped="powder",
)  # fmt: skip


def image(mask: np.ndarray, h: float = 0.1) -> VoxelImage:
    """A voxel image of a solid (1) in voids (0), voxels ``h`` mm wide."""
    return VoxelImage(mask.astype(np.uint8), spacing=(h, h, h), periodic=False)


def check(mask, checks, process=LPBF, **kw):
    return printability(image(mask), process, unit="mm", checks=checks, **kw)


# -- processes -----------------------------------------------------------------------------


def test_units_and_limits():
    assert length_unit("mm") == 1e-3 and length_unit("µm") == 1e-6
    assert length_unit("micron") == 1e-6 and length_unit("Millimeter") == 1e-3
    with pytest.raises(ValueError, match="unit"):
        length_unit("furlong")
    lim = LPBF.lengths("mm")
    assert lim["min_wall"] == pytest.approx(0.4) and lim["layer"] == pytest.approx(0.03)
    p = LPBF.replace("mm", min_wall=0.3, drain="1.5 mm", overhang=40)
    assert p.min_wall == pytest.approx(0.3e-3) and p.drain == pytest.approx(1.5e-3)
    assert p.overhang == 40.0 and p.min_hole == LPBF.min_hole
    with pytest.raises(ValueError, match="unknown limit"):
        LPBF.replace(colour="red")
    with pytest.raises(ValueError, match="overhang"):
        LPBF.replace(overhang=95)
    assert LPBF.to_dict("um")["min_wall"] == pytest.approx(400.0)


def test_processes_of_morphogen():
    names = list_processes()
    assert len(names) >= 8
    refs = sources()
    for name in names:
        p = get_process(name)
        assert p.title and p.category and p.sources
        assert set(p.sources) <= set(refs), f"{name}: sources {p.sources}"
        for key, value in p.lengths("mm").items():
            assert value is None or 0 < value < 1000, (name, key, value)
        assert p.overhang is None or 0 < p.overhang < 90
        assert p.supports or p.carrier, f"{name}: what carries its overhangs"
    assert get_process("lpbf").name == get_process("PBF-LB/M").name
    with pytest.raises(ValueError, match="process"):
        get_process("weaving")


def test_processes_of_a_file(tmp_path):
    path = tmp_path / "mine.yaml"
    path.write_text(
        "processes:\n  mine:\n    title: my machine\n    category: MEX\n    min_wall: 0.8 mm\n"
        "    overhang: 50\n    supports: true\nsources:\n  me: My own tests.\n",
        encoding="utf-8",
    )
    processes, refs = load_processes(path)
    assert processes["mine"].min_wall == pytest.approx(8e-4) and refs == {"me": "My own tests."}
    path.write_text("processes:\n  bad:\n    title: x\n    category: x\n    colour: red\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_processes(path)


# -- the checks on voxels ------------------------------------------------------------------


@pytest.mark.parametrize(("thickness", "thin"), [(3, True), (7, False)])
def test_walls_at_the_size_of_the_ball(thickness, thin):
    """A wall of 3 voxels (0.3 mm) is thinner than 0.4 mm; one of 7 voxels is not."""
    mask = np.zeros((30, 30, 30), bool)
    mask[5:25, 5:25, 10 : 10 + thickness] = True
    f = check(mask, ["walls"]).finding("walls")
    assert f.passed is not thin
    if thin:
        assert f.value == pytest.approx(1.0) and f.severity == "error"


def test_narrow_pores():
    mask = np.ones((30, 30, 30), bool)
    mask[:, 10:13, :] = False  # a slot 0.3 mm wide, through the part
    mask[:, 20:27, :] = False  # a slot 0.7 mm wide
    report = check(mask, ["pores"])
    f = report.finding("pores")
    assert not f.passed and f.severity == "warning"
    # the narrow slot (but its ends, within the tolerance of the open faces), not the wide one
    assert 0.6 * 3 / 10 < f.value <= 3 / 10
    flagged = report.map.data == 5
    assert flagged[5:25, 10:13, 5:25].all() and not flagged[:, 20:27, :].any()


def test_closed_cavities_and_drainage():
    """A hollow cube keeps its powder (escape holes advised); drilled through a hole
    narrower than the narrowest hole that stays open, its cavity is cut off by a channel
    that closes; through a hole of 1 mm, it drains."""
    mask = np.zeros((50, 50, 50), bool)
    mask[5:45, 5:45, 5:45] = True
    mask[10:40, 10:40, 10:40] = False  # a cavity 3 mm wide
    report = check(mask, ["trapped", "drainage"])
    trapped = report.finding("trapped")
    assert not trapped.passed and trapped.details["cavities"] == 1 and not report.printable
    assert "escape holes of at least 2 mm" in trapped.message
    narrow = mask.copy()
    narrow[24:27, 24:27, 40:45] = False  # a hole 0.3 mm wide through the top
    report = check(narrow, ["trapped", "drainage"])
    assert report.finding("trapped").passed
    drainage = report.finding("drainage")
    assert not drainage.passed and not report.printable
    assert drainage.value == pytest.approx(27 / 88, rel=0.02)  # the cavity, of all the voids
    assert np.all(report.map.data[12:38, 12:38, 12:38] == 7)  # its inside, cut off
    wide = mask.copy()
    wide[20:30, 20:30, 40:45] = False  # 1 mm
    assert check(wide, ["drainage"]).finding("drainage").passed
    # a process whose gaps of 0.2 mm stay open: the hole of 0.3 mm does not fuse, but it is
    # narrower than the narrowest hole (0.5 mm): the cavity is slow to clear, a warning
    gapped = LPBF.replace("mm", gap=0.2)
    drainage = check(narrow, ["drainage"], process=gapped).finding("drainage")
    assert not drainage.passed and drainage.severity == "warning" and "slow" in drainage.message
    assert check(wide, ["drainage"], process=gapped).finding("drainage").passed


def test_islands():
    mask = np.zeros((30, 30, 30), bool)
    mask[5:25, 5:25, 0:4] = True  # on the plate
    mask[10:15, 10:15, 15:20] = True  # floating
    f = check(mask, ["islands"]).finding("islands")
    assert not f.passed and f.details["pieces"] == 1
    assert f.value == pytest.approx(125 / (400 * 4 + 125))
    up = check(mask, ["islands"], build="-z").finding("islands")
    assert not up.passed and up.details["parts"] == 0  # nothing on the plate at the top


def test_self_supporting_angle():
    """A staircase rising one voxel per voxel stands at 45°: supported at 45°, not at 50°;
    a horizontal arm needs supports, except its first voxel."""
    n = 20
    mask = np.zeros((n + 4, 6, n), bool)
    for k in range(n):
        mask[k : k + 3, :, k] = True
    spacing = (1.0, 1.0, 1.0)
    assert self_supported(mask, spacing, angle=45.0).sum() == mask.sum()
    assert self_supported(mask, spacing, angle=50.0).sum() < mask.sum()
    arm = np.zeros((20, 5, 10), bool)
    arm[0:3, :, :] = True  # a column
    arm[3:15, :, 8] = True  # an arm along x at the top
    built = self_supported(arm, spacing, angle=45.0)
    assert built[:4, :, 8].all() and not built[4:15, :, 8].any()
    down = self_supported(arm[:, :, ::-1], spacing, axis=2, sign=1)
    assert np.array_equal(self_supported(arm, spacing, axis=2, sign=-1), down[:, :, ::-1])


def test_overhangs_and_bridges():
    arm = np.zeros((40, 10, 20), bool)
    arm[0:5, :, :] = True
    arm[35:40, :, :] = True
    arm[5:35, :, 15:17] = True  # a bridge 3 mm long between two columns
    assert not check(arm, ["overhangs"]).finding("overhangs").passed
    fff = LPBF.replace("mm", bridge=5.0)
    assert check(arm, ["overhangs"], process=fff).finding("overhangs").passed
    short = fff.replace("mm", bridge=2.0)
    assert not check(arm, ["overhangs"], process=short).finding("overhangs").passed
    bed = LPBF.replace(supports=False, carrier="powder bed")
    f = check(arm, ["overhangs"], process=bed).finding("overhangs")
    assert f.passed and f.severity == "info"
    jetted = LPBF.replace(overhang=None, carrier="gel support")  # supports every overhang
    f = check(arm, ["overhangs"], process=jetted).finding("overhangs")
    assert f.passed and "gel support" in f.message


def test_bridges_rest_on_two_supports():
    """A bridge rests on supported solid at both ends, or all around (a lid on a tube); a
    cantilever from one column, or a ledge around a column, does not, however short."""
    fff = LPBF.replace("mm", bridge=5.0)
    cantilever = np.zeros((40, 10, 20), bool)
    cantilever[0:5, :, :] = True
    cantilever[5:25, :, 15:17] = True  # 2 mm out of one column
    assert not check(cantilever, ["overhangs"], process=fff).finding("overhangs").passed
    tube = np.zeros((40, 40, 20), bool)
    x, y = np.meshgrid(np.arange(40) - 19.5, np.arange(40) - 19.5, indexing="ij")
    r = np.hypot(x, y)
    tube[(r > 12) & (r < 16), :15] = True  # a tube 3.2 mm wide inside
    tube[r < 16, 15:17] = True  # its lid
    assert check(tube, ["overhangs"], process=fff).finding("overhangs").passed
    ledge = np.zeros((40, 40, 20), bool)
    ledge[r < 8, :15] = True  # a column
    ledge[r < 12, 15:17] = True  # a ledge 0.4 mm wide around it
    assert not check(ledge, ["overhangs"], process=fff).finding("overhangs").passed


def test_struts_exactly():
    """The body diagonals of the bcc cell rise at 35.3° (below 45°); the struts of the
    cubic cell are vertical or horizontal; thin struts."""
    domain = mg.Domain(size=6.0, periodic=False, unit="mm")
    bcc = mg.models.StrutLattice(cell="bcc", cell_size=2.0, strut_radius=0.25).generate(domain)
    f = printability(bcc, LPBF, checks=["struts"]).finding("struts")
    assert not f.passed and f.details["flat"] == f.details["struts"]
    assert f.details["min_inclination"] == pytest.approx(math.degrees(math.atan(1 / math.sqrt(2))))
    lenient = printability(bcc, LPBF, checks=["struts"], overhang=30).finding("struts")
    assert lenient.passed
    struts = printability(bcc, LPBF, checks=["struts"], strut_overhang=30).finding("struts")
    assert struts.passed  # thin struts stand at lower angles than surfaces
    assert get_process("lpbf").strut_angle == 30 and get_process("fff").strut_angle == 45
    assert printability(bcc, "pbf_lb_m", checks=["struts"]).finding("struts").passed
    f = printability(bcc, "mex", checks=["struts"], min_strut=0.4).finding("struts")
    assert f.details["flat"] == f.details["struts"]  # inclined: no bridges, however short
    cubic = mg.models.StrutLattice(cell="cubic", cell_size=2.0, strut_radius=0.1).generate(domain)
    f = printability(cubic, LPBF, checks=["struts"]).finding("struts")
    assert f.details["thin"] == f.details["struts"]
    assert 0 < f.details["flat"] < f.details["struts"]


def test_unit_of_the_part():
    """The same lattice in micrometres is a thousand times finer than in millimetres."""
    model = mg.models.StrutLattice(cell="cubic", cell_size=2.0, strut_radius=0.3)
    mm = model.generate(mg.Domain(size=4.0, periodic=False, unit="mm"))
    um = model.generate(mg.Domain(size=4.0, periodic=False, unit="um"))
    assert printability(mm, LPBF, checks=["struts"]).finding("struts").details["thin"] == 0
    f = printability(um, LPBF, checks=["struts"]).finding("struts")
    assert f.details["thin"] == f.details["struts"]


# -- fixes ---------------------------------------------------------------------------------


def test_fixes_remove_the_faults():
    mask = np.zeros((40, 40, 40), bool)
    mask[5:35, 5:35, 0:30] = True
    mask[10:30, 10:30, 10:25] = False  # a closed cavity
    mask[15:20, 15:20, 34:38] = True  # a loose piece above
    fixed = make_printable(image(mask), LPBF, unit="mm", fixes=["trapped", "islands"])
    report = check(fixed.data == 1, ["trapped", "islands"])
    assert report.finding("trapped").passed and report.finding("islands").passed
    changes = fixed.metadata["printable"]["volume_changes"]
    assert changes["trapped"] == pytest.approx(20 * 20 * 15 * 1e-3)
    assert changes["islands"] == pytest.approx(-5 * 5 * 4 * 1e-3)


def test_thin_walls_thickened():
    mask = np.zeros((30, 30, 30), bool)
    mask[5:25, 5:25, 13:16] = True  # 0.3 mm thick
    out = thickened(mask, 0.5, (0.1, 0.1, 0.1))
    assert out[10, 10].sum() >= 5 and out[10, 10, 12:17].all()
    assert check(out, ["walls"]).finding("walls").passed
    opened = _ball_opening(out, 0.2, np.array([0.1, 0.1, 0.1]))
    assert opened[10:20, 10:20].sum() == out[10:20, 10:20].sum()


def test_struts_cut_by_the_box_thickened_inward():
    """A strut on a face of the box, cut in half by it (0.2 mm thick), is thickened into
    the box: half of a ball centred on the face would leave it too thin."""
    x, y = np.meshgrid(np.arange(40) + 0.5, np.arange(40) + 0.5, indexing="ij")
    mask = np.zeros((40, 40, 40), bool)
    mask[np.hypot(x - 20, y) < 2] = True  # along z, on the face y = 0
    assert not check(mask, ["walls"]).finding("walls").passed
    out = thickened(mask, 0.4, (0.1, 0.1, 0.1))
    assert check(out, ["walls"]).finding("walls").passed and out[20, :4, 20].all()


@pytest.mark.parametrize("ratio", [2.5, 4.5, 5.5])
def test_corners_of_a_block_are_not_thin(ratio):
    """No ball reaches the corners of a solid block: on voxels, they lie up to 1.4 voxels
    beyond the (√3 - 1) radius of the continuum, and are not thin parts."""
    n = int(2 * ratio + 12)
    block = np.ones((n, n, n), bool)
    assert _ball_opening(block, ratio, np.ones(3)).all()


def test_a_limit_larger_than_the_part(monkeypatch):
    """The balls of a limit larger than the part lie outside it: its voids are found without a
    margin of their radius, the same as with it, and a part of 13 um is checked at once for a
    process of walls of 0.4 mm (the margin of 4000 voxels on each side was too large for the
    memory)."""
    rng = np.random.default_rng(5)
    parts = [rng.random(rng.integers(1, 12, 3)) < 0.7 for _ in range(60)]
    radii = [rng.uniform(0.3, 1.4) * min(part.shape) for part in parts]
    spacings = [rng.choice([1.0, 1.0, 1.7], 3) for _ in parts]

    def voids():
        found = []
        for part, radius, h in zip(parts, radii, spacings, strict=True):
            found.append(_ball_opening(part, radius, h, outside=True))
            found.append(module._undrained(part, np.zeros_like(part), 2 * radius, h))
        return found

    without = voids()
    with monkeypatch.context() as patch:
        patch.setattr(module, "_near_the_outside", lambda *a: False)
        assert all(np.array_equal(a, b) for a, b in zip(without, voids(), strict=True))
    ball = np.linalg.norm(np.indices((128,) * 3) - 63.5, axis=0) < 40
    report = printability(image(ball), LPBF, unit="um", measures=False)
    assert report.finding("pores").passed and report.finding("drainage").passed
    assert not report.finding("walls").passed


def test_narrow_pores_closed():
    mask = np.ones((30, 30, 30), bool)
    mask[:, 10:13, :] = False
    mask[:, 20:27, :] = False
    fixed = make_printable(image(mask), LPBF, unit="mm", fixes=["pores"])
    data = fixed.data == 1
    assert data[5:25, 10:13, 5:25].all() and not data[:, 20:27, :].any()


# -- reports -------------------------------------------------------------------------------


def test_report(tmp_path):
    mask = np.zeros((30, 30, 30), bool)
    mask[5:25, 5:25, 0:10] = True
    report = check(mask, ["size", "resolution", "walls", "islands"])
    assert report.printable and str(report).startswith("Printability by a test process")
    s = report.record()
    assert s["walls_passed"] and s["process"] == "test" and s["unit"] == "mm"
    data = json.loads(report.write(tmp_path / "r.json").read_text())
    assert data["printable"] and data["process"]["min_wall"] == pytest.approx(0.4)
    assert report.write(tmp_path / "r.txt").read_text().startswith("Printability")
    assert report.map.shape == mask.shape and set(np.unique(report.map.data)) <= {0, 1}
    with pytest.raises(ValueError, match="checks"):
        check(mask, ["colour"])
    with pytest.raises(ValueError, match="build"):
        check(mask, ["walls"], build="up")
