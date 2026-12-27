"""The limits of the processes against the peer-reviewed literature
(morphogen.printing.literature): the results of the file and their references, their
verdicts, the comparison of each process; the roughness of the steps of the layers against
a staircase drawn point by point and on closed surfaces; the walls of directed energy
deposition; the citations in the reports of printability; the command line."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen import cli
from morphogen.image import VoxelImage
from morphogen.mesh.surface import SurfaceMesh
from morphogen.printing import (
    Evidence,
    Process,
    compare_literature,
    deposited_wall,
    evidence,
    get_process,
    list_processes,
    printability,
    stair_step_roughness,
    surface_roughness,
)
from morphogen.printing import literature as lit

#: A process of one's own, which no result of the literature bears on.
OWN = Process(
    name="test", title="a test process", category="PBF-LB/M", layer=30e-6, min_wall=0.4e-3,
    min_strut=0.3e-3, min_hole=0.5e-3, drain=2e-3, overhang=45.0, spot=80e-6,
    supports=True, trapped="powder",
)  # fmt: skip


def result(kind, low, high=None, criterion="min_wall", unit="m"):
    """A result of the literature on ``criterion`` from ``low`` to ``high``."""
    value = None if low is None else (low, low if high is None else high)
    return Evidence("pbf_lb_m", criterion, kind, value, unit, "a metal", "a test", "Key", "high")


# -- the file of the literature -------------------------------------------------------------


def test_every_result_is_whole_and_sourced():
    found = evidence()
    assert len(found) >= 60
    names = set(list_processes())
    refs = lit.literature_sources()
    for e in found:
        assert e.process in names and e.kind in lit.KINDS and e.confidence in lit.CONFIDENCE
        assert e.criterion in lit.LIMITS + lit.TOPICS and e.source in refs
        assert e.material and e.conditions
        if e.value is not None:
            low, high = e.value
            assert 0 < low <= high
            assert e.unit == ("deg" if e.criterion in lit.ANGLES else e.unit)
            if e.unit == "m":
                assert high <= 0.1  # lengths in metres: up to 100 mm (an arc's overhang)
    # every reference of the file of the literature is cited by a result
    own = lit.load_literature()[1]
    assert own and set(own) <= {e.source for e in found}
    # the four kinds, read with a high confidence for the most
    kinds = {e.kind for e in found}
    assert kinds == set(lit.KINDS)
    assert sum(e.confidence == "high" for e in found) > len(found) / 3


def test_results_of_a_file(tmp_path):
    path = tmp_path / "lit.yaml"
    path.write_text(
        "evidence:\n"
        "  - {process: pbf_lb_m, criterion: min_wall, kind: built, value: 150 um,\n"
        "     material: steel, conditions: a wall, source: Mine, confidence: high}\n"
        "  - {process: mex, criterion: overhang, kind: recommended, value: [40, 50],\n"
        "     material: PLA, conditions: a wall, source: Mine, confidence: medium}\n"
        "sources:\n"
        "  Mine: A. Author, A title, A journal 1 (2026) 1-2.\n",
        encoding="utf-8",
    )
    found, refs = lit.load_literature(path)
    assert refs == {"Mine": "A. Author, A title, A journal 1 (2026) 1-2."}
    wall, angle = found
    assert wall.value == pytest.approx((150e-6, 150e-6)) and wall.unit == "m"
    assert wall.describe("um") == "built 150 um (steel; a wall) [Mine]"
    assert angle.value == (40.0, 50.0) and angle.unit == "deg"
    assert angle.describe() == "recommended 40 to 50° (PLA; a wall) [Mine]"
    base = {"process": "mex", "criterion": "min_wall", "kind": "built", "value": "1 mm",
            "material": "PLA", "conditions": "a wall", "source": "Mine",
            "confidence": "high"}  # fmt: skip
    wrong = [
        ({"kind": "seen"}, "kind"),
        ({"criterion": "colour"}, "criterion"),
        ({"confidence": "low"}, "confidence"),
        ({"value": None}, "gives its value"),
        ({"value": 1.0}, "is a length"),
        ({"value": ["1 mm", 2.0]}, "both ends"),
        ({"value": "-1 mm"}, "positive"),
        ({"criterion": "overhang", "value": 90}, "below 90"),
        ({"material": " "}, "material"),
        ({"colour": "red"}, "unknown keys"),
    ]
    for change, message in wrong:
        with pytest.raises(ValueError, match=message):
            lit._evidence({**base, **change})
    law = lit._evidence({**base, "kind": "law", "value": None, "criterion": "roughness"})
    assert law.value is None and law.describe() == "law (PLA; a wall) [Mine]"


def test_the_results_of_a_process():
    walls = evidence("pbf_lb_m", "min_wall")
    assert walls and all(e.process == "pbf_lb_m" and e.criterion == "min_wall" for e in walls)
    assert evidence("lpbf", "min_wall") == walls == evidence(get_process("lpbf"), "min_wall")
    assert {e.source for e in walls} >= {"Kranz2015", "Herzog2022", "Wu2020"}
    failed = evidence("pbf_lb_m", ["min_wall", "min_strut"], kind="failed")
    assert failed and all(e.kind == "failed" for e in failed)
    high = evidence("pbf_lb_m", confidence="high")
    assert high and all(e.confidence == "high" for e in high)
    assert evidence(OWN) == []  # a process of one's own
    with pytest.raises(ValueError, match="criterion"):
        evidence("pbf_lb_m", "colour")


# -- the verdicts ---------------------------------------------------------------------------


def test_verdicts_of_a_smallest_size():
    """A smallest size: laxer when it lets through what failed or less than all that was
    built or recommended, stricter beyond all of it."""
    results = [result("failed", 0.2e-3, 0.3e-3), result("built", 0.4e-3),
               result("recommended", 0.6e-3), result("law", None)]  # fmt: skip
    expected = {0.25e-3: "laxer", 0.3e-3: "laxer", 0.35e-3: "laxer", 0.4e-3: "within",
                0.5e-3: "within", 0.6e-3: "within", 0.7e-3: "stricter"}  # fmt: skip
    for value, word in expected.items():
        assert lit.verdict("min_wall", value, results) == word, value
    assert lit.verdict("min_wall", 0.5e-3, [result("law", None)]) == "none"
    assert lit.verdict("min_wall", 0.5e-3, []) == "none"


def test_verdicts_of_a_largest_size_and_of_layers():
    """A longest bridge is read the other way round; a layer is within the layers of the
    literature or differs from them."""
    results = [result("built", 10e-3, criterion="bridge"),
               result("recommended", 5e-3, criterion="bridge")]  # fmt: skip
    assert lit.verdict("bridge", 12e-3, results) == "laxer"
    assert lit.verdict("bridge", 7e-3, results) == "within"
    assert lit.verdict("bridge", 3e-3, results) == "stricter"
    assert lit.verdict("bridge", 12e-3, [result("failed", 11e-3, criterion="bridge")]) == "laxer"
    layers = [result("recommended", 20e-6, 40e-6, criterion="layer"),
              result("built", 60e-6, criterion="layer")]  # fmt: skip
    assert lit.verdict("layer", 30e-6, layers) == "within"
    assert lit.verdict("layer", 60e-6, layers) == "within"
    assert lit.verdict("layer", 100e-6, layers) == "differs"
    angles = [result("built", 20.0, criterion="strut_overhang", unit="deg")]
    assert lit.verdict("strut_overhang", 30.0, angles) == "stricter"
    assert lit.verdict("strut_overhang", 15.0, angles) == "laxer"


def test_the_processes_against_the_literature():
    verdicts = {(p, c.criterion): c.verdict for p in list_processes()
                for c in compare_literature(p)}  # fmt: skip
    assert verdicts["pbf_lb_m", "min_wall"] == "within"  # walls of 0.4 mm were built
    assert verdicts["pbf_lb_m", "overhang"] == "within"  # 45° is a rule of the literature
    assert verdicts["pbf_lb_m", "strut_overhang"] == "stricter"  # struts at 20° were built
    assert verdicts["pbf_lb_m", "layer"] == "differs"
    assert verdicts["pbf_eb_m", "layer"] == "within"
    assert verdicts["bjt", "min_wall"] == "stricter"
    assert verdicts["pbf_lb_p", "min_strut"] == "laxer"
    assert verdicts["mex", "bridge"] == "within"
    assert verdicts["ded_arc_m_wire", "min_wall"] == "within"  # walls of 5.6 mm were built
    assert verdicts["ded_arc_m_wire", "layer"] == "within"  # layers of 1 to 2 mm are normal
    # 45° is the limit of a torch kept vertical; walls at 15° were built by a torch turned
    assert verdicts["ded_arc_m_wire", "overhang"] == "within"
    assert set(verdicts.values()) <= set(lit.VERDICTS)
    # the limits of every process, compared in micrometres
    walls = {c.criterion: c for c in compare_literature("lpbf", unit="um")}
    assert walls["min_wall"].value == pytest.approx(400.0) and walls["min_wall"].unit == "um"
    text = walls["min_wall"].describe()
    assert text.startswith("min_wall 400 um: within") and "[Kranz2015]" in text
    assert walls["strut_overhang"].describe().startswith("strut_overhang 30°: stricter")
    # a process of one's own is compared with nothing
    own = compare_literature(OWN)
    assert own and all(c.verdict == "none" and not c.evidence for c in own)


# -- the roughness of the steps of the layers -----------------------------------------------


def staircase_ra(angle: float, layer: float, steps: int = 40, points: int = 200_001) -> float:
    """The roughness Ra of a staircase of ``steps`` layers that follows a surface at
    ``angle`` from the plate, drawn point by point: each step a tread and a riser, the
    deviation measured across its mean line and averaged along it."""
    a = math.radians(angle)
    tread = layer / math.tan(a)
    corners = [(0.0, 0.0)]
    for i in range(steps):
        corners += [((i + 1) * tread, i * layer), ((i + 1) * tread, (i + 1) * layer)]
    xy = np.array(corners)
    along = xy @ np.array([math.cos(a), math.sin(a)])  # along the surface
    across = xy @ np.array([-math.sin(a), math.cos(a)])  # across it
    s = np.linspace(along[0], along[-1], points)
    h = np.interp(s, along, across)
    return float(np.mean(np.abs(h - h.mean())))


def test_stair_step_roughness_of_a_staircase():
    for angle in (15.0, 30.0, 45.0, 60.0, 80.0):
        assert stair_step_roughness(angle, 0.1) == pytest.approx(
            staircase_ra(angle, 0.1), rel=2e-3)  # fmt: skip
    assert stair_step_roughness(60.0, 0.1) == pytest.approx(0.1 * 0.5 / 4)
    out = stair_step_roughness([0.0, 45.0, 90.0], 0.03)
    assert out[0] == 0.0 and out[2] == 0.0 and out[1] == pytest.approx(0.03 * math.sqrt(0.5) / 4)
    with pytest.raises(ValueError, match="0 to 90"):
        stair_step_roughness(95.0, 0.1)
    with pytest.raises(ValueError, match="layer"):
        stair_step_roughness(45.0, 0.0)


def closed(vertices, faces) -> SurfaceMesh:
    """A closed surface whose faces turn outward (the solid is convex)."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int)
    centre = v.mean(axis=0)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    inward = np.einsum("ij,ij->i", n, v[f].mean(axis=1) - centre) < 0
    f[inward] = f[inward][:, ::-1]
    return SurfaceMesh(v, f)


def test_surface_roughness_of_closed_surfaces():
    """The faces of an octahedron stand at 54.7° from the plate whatever the axis it is
    built along; those of a cube are vertical or flat."""
    octahedron = closed(
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
        [(a, b, c) for a in (0, 1) for b in (2, 3) for c in (4, 5)],
    )
    expected = 0.1 / (4 * math.sqrt(3))
    for build in ("+z", "-x", "y"):
        assert surface_roughness(octahedron, 0.1, build) == pytest.approx(expected)
    assert surface_roughness(octahedron, 0.1, faces="downward") == pytest.approx(expected)
    corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    sides = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7),
             (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]  # fmt: skip
    cube = closed(corners, sides)
    assert cube.volume() == pytest.approx(1.0)
    assert surface_roughness(cube, 0.1) == 0.0
    assert surface_roughness(cube, 0.1, faces="downward") == 0.0
    with pytest.raises(ValueError, match="faces"):
        surface_roughness(cube, 0.1, faces="sideways")
    # a ramp at 30°: its slope is its only upward face, its base its only downward one
    h = math.tan(math.radians(30.0))
    ramp = closed([(0, 0, 0), (1, 0, 0), (0, 0, h), (0, 1, 0), (1, 1, 0), (0, 1, h)],
                  [(0, 1, 2), (3, 4, 5), (0, 1, 4), (0, 4, 3), (0, 2, 5), (0, 5, 3),
                   (1, 2, 5), (1, 5, 4)])  # fmt: skip
    slope = 0.1 * math.cos(math.radians(30.0)) / 4
    assert surface_roughness(ramp, 0.1, faces="upward") == pytest.approx(slope)
    assert surface_roughness(ramp, 0.1, faces="downward") == 0.0
    areas = 1.0 + 2 * h + 1 / math.cos(math.radians(30.0))  # base, back, ends, slope
    assert surface_roughness(ramp, 0.1) == pytest.approx(0.1 / 4 / areas)


# -- the walls of directed energy deposition ------------------------------------------------


def test_deposited_wall():
    """n tracks of width d overlapped by r build a wall n d - (n - 1) r d thick."""
    assert deposited_wall(1.0, 0.8, 0.3, 0.2) == (2, pytest.approx(1.36))
    assert deposited_wall(0.5, 0.8) == (1, pytest.approx(0.8))
    n, wall = deposited_wall(1.92, 0.8, 0.3)  # three tracks exactly
    assert n == 3 and wall == pytest.approx(1.92)
    for thickness in (0.5, 1.0, 2.5, 4.0):
        n, wall = deposited_wall(thickness, 1.2, 0.25, 0.1)
        assert wall >= thickness + 0.05 - 1e-12
        assert n == 1 or n * 1.2 - (n - 1) * 0.3 - 0.9 < thickness + 0.05  # the fewest
    for args, message in (((1.0, 0.0), "track"), ((1.0, 0.8, 1.0), "overlap"),
                          ((0.0, 0.8), "thickness")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            deposited_wall(*args)


# -- the reports and the command line -------------------------------------------------------


def test_a_failed_check_cites_the_literature():
    domain = mg.Domain(size=6.0, periodic=False, unit="mm")
    thin = mg.models.StrutLattice(cell="cubic", cell_size=2.0, strut_radius=0.1).generate(domain)
    report = printability(thin, "pbf_lb_m", checks=["struts"])
    f = report.finding("struts")
    assert not f.passed and f.details["thin"] > 0
    assert 0 < len(f.literature) <= 3
    keys = {e.source for e in evidence("pbf_lb_m", ["min_strut", "strut_overhang"])}
    assert all(line.split("[")[-1].rstrip("]") in keys for line in f.literature)
    assert f.to_dict()["literature"] == f.literature
    assert "literature: " in report.report()
    # a check that passes cites nothing, nor a process of one's own
    block = np.zeros((30, 30, 30), np.uint8)
    block[5:25, 5:25, 5:25] = 1  # a block 2 mm wide in voxels of 0.1 mm
    image = VoxelImage(block, spacing=(0.1, 0.1, 0.1), periodic=False)
    ok = printability(image, "pbf_lb_m", unit="mm", checks=["walls"]).finding("walls")
    assert ok.passed and ok.literature == [] and "literature" not in ok.to_dict()
    own = printability(thin, OWN, checks=["struts"]).finding("struts")
    assert not own.passed and own.literature == []


def test_command_line(capsys):
    assert cli.main(["printability", "--literature", "--process", "bjt"]) == 0
    out = capsys.readouterr().out
    assert "min_wall 1 mm: stricter" in out and "References:" in out
    assert "[BlunkSeibel2024]" in out
    assert cli.main(["printability", "--literature", "--process", "lpbf", "--unit", "um",
                     "--json"]) == 0  # fmt: skip
    rows = {r["criterion"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows["min_wall"]["value"] == pytest.approx(400.0)
    assert rows["min_wall"]["verdict"] == "within" and rows["min_wall"]["evidence"]
