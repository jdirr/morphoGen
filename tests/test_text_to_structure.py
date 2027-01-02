"""The brackets of NASA's Text-to-Structure challenge: problems read, and designs of known
volumes checked against the requirements."""

import json

import numpy as np
import pytest

from morphogen.cli import main
from morphogen.interop import text_to_structure as t2s
from morphogen.optimization.solid_parts.bolts import BOLTS, Fastener, bolt_forces, find_bore
from morphogen.optimization.solid_parts.run import build_solid_part_design, load_solid_part_config
from morphogen.structures.buckling import buckling_factors
from morphogen.structures.conditions import gravity
from morphogen.structures.material import von_mises
from morphogen.structures.problem import StructuralProblem

gmsh = pytest.importorskip("gmsh")

#: A plate of 50 x 30 x 8 mm on a slab, held by two M4 bolts, which carries a component on two
#: M4 bolts threaded in it
PLATE = (0, 0, 0, 50, 30, 8)
HELD, CARRYING = [(8, 8), (8, 22)], [(42, 8), (42, 22)]
HEAD, HOLE = 3.5, 2.25  # radii


def turned(angle):
    """A rotation about an axis that is none of the axes."""
    k = np.array([1.0, 2.0, 2.0]) / 3.0
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def write(path, boxes, cuts, angle, unify=True):
    """The boxes (corner and size) of a STEP file; ``cuts``: cylinders (x, y, z, radius, height),
    boxes and cones (x, y, z, height, the radii of its ends, None) taken out of the first ones, all
    made one (``unify``: their faces of one plane too)."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.OCCUnionUnify", int(unify))
    try:
        occ = gmsh.model.occ
        solids = [(3, occ.addBox(*b)) for b in boxes]
        if cuts:
            tools = [(3, occ.addCylinder(*c[:3], 0, 0, c[4], c[3]) if len(c) == 5 else
                      occ.addBox(*c) if len(c) == 6 else
                      occ.addCone(*c[:3], 0, 0, *c[3:6])) for c in cuts]  # fmt: skip
            if len(solids) > 1:
                solids, _ = occ.fuse(solids[:1], solids[1:])
            solids, _ = occ.cut(solids, tools)
        occ.rotate(solids, 0, 0, 0, 1 / 3, 2 / 3, 2 / 3, angle)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def problem_of(folder, angle=0.0, **changes):
    """The problem of the plate, turned: the folder of its files."""
    r = turned(angle)

    def xyz(v):
        return dict(zip("xyz", (r @ np.asarray(v, float)).tolist(), strict=True))

    def bolt(name, x, y, z, kind):
        return {"name": name, "location (mm)": xyz((x, y, z)), "mount_type": kind,
                "install_vector": xyz((0, 0, -2.0)),
                "bolt_spec": {"size": "M4", "thread_pitch": 0.7}}  # fmt: skip

    data = {
        "schema_version": "0.56",
        "bracket_id": "P1",
        "geometry": {
            "fixed_fasteners": [bolt(f"F{i}", *p, 0, "clearance") for i, p in enumerate(HELD)],
            "loading_interfaces": [{
                "load_name": "box", "load_location (mm)": xyz((42, 15, 14)),
                "load_mass (kg)": 0.5,
                "load_fasteners": [bolt(f"L{i}", *p, 8, "threaded")
                                   for i, p in enumerate(CARRYING)]}],
            "obstacles": [{"type": "step", "file": "obstacles.step"}],
        },
        "material": {"name": "aluminium", "modulus_of_elasticity (MPa)": 68900,
                     "poisson_ratio": 0.33, "density (kg/m^3)": 2700,
                     "yield_strength (MPa)": 276},
        "load_factors (g)": {"x": 30.0, "y": 0, "z": -30.0},
        "design_constraints": {"safety_factor": 1.5, "min_natural_frequency (Hz)": 100},
        "optimization_criteria": "minimize_mass",
    }  # fmt: skip
    data["design_constraints"].update(changes)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "problem.json").write_text(json.dumps(data), encoding="utf-8")
    write(folder / "obstacles.step", [(-5, -5, -10, 55, 40, 10), (34, 0, 8, 16, 30, 12)], [], angle)
    return folder


def bores(thread=8.0):
    return ([(x, y, -20, HOLE, 60) for x, y in HELD]
            + [(x, y, 8 - thread, 2.0, thread) for x, y in CARRYING])  # fmt: skip


def segment(depth, radius=HEAD):
    """The area that a line cuts from a circle at a depth."""
    return radius**2 * np.arccos(1 - depth / radius) - (radius - depth) * np.sqrt(
        2 * radius * depth - depth**2
    )


@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_the_geometry_of_a_good_design(tmp_path, angle):
    folder = problem_of(tmp_path / "case", angle)
    design = write(tmp_path / "plate.step", [PLATE], bores(), angle)
    check = t2s.check_design(folder, design, analysis=False)
    volume = 50 * 30 * 8 - 2 * np.pi * 8 * (HOLE**2 + 2.0**2)
    np.testing.assert_allclose(check.mass, volume * 2.7e-6, rtol=1e-9)
    diameters = [check.bores[k].diameter for k in ("F0", "F1", "L0", "L1")]
    np.testing.assert_allclose(diameters, [4.5, 4.5, 4.0, 4.0], rtol=1e-9)
    np.testing.assert_allclose([b.depth for b in check.bores.values()], 8.0, atol=1e-6)
    np.testing.assert_allclose(check.contacts["obstacles"] + check.contacts["behind"], 0, atol=1e-6)
    assert len(check.contacts["obstacles"]) == 2 and len(check.contacts["behind"]) == 1
    np.testing.assert_allclose(list(check.contacts["seat"].values()), 1.0, atol=1e-6)
    assert check.passed and check.requirements["M1"]["passed"] is None
    assert check.score == check.mass


FAULTS = {
    # name: (the boxes, the cuts, the requirement not met, the volumes or shares expected)
    "sunk": ([(0, 0, -0.1, 50, 30, 8.1)], bores(), "M4",
             {"obstacles": 0.1 * (50 * 30 - 2 * np.pi * HOLE**2)}),
    "behind": ([PLATE, (50, 0, -15, 3, 30, 23), (40, 0, -15, 10, 30, 3)], bores(), "M4",
               {"behind": 900.0}),
    "short": ([PLATE], bores(5.0), "M8", {}),
    "wall": ([PLATE, (0, 0, 8, 5, 30, 4)], bores(), "M8", {"path": 2 * 4 * segment(0.5)}),
    "seat": ([PLATE], [*bores(), (0, 0, 6, 5, 30, 2)], "M8",
             {"seat": 2 * (1 - segment(0.5) / (np.pi * (HEAD**2 - HOLE**2)))}),
    "two": ([PLATE, (0, 40, 0, 5, 5, 5)], bores(), "M5", {}),
    "undrilled": ([PLATE], bores()[:3], "M5", {}),
}  # fmt: skip


@pytest.mark.parametrize("fault", FAULTS)
def test_the_faults_of_designs(tmp_path, fault):
    boxes, cuts, requirement, expected = FAULTS[fault]
    check = t2s.check_design(problem_of(tmp_path, 0.7),
                             write(tmp_path / "design.step", boxes, cuts, 0.7),
                             analysis=False)  # fmt: skip
    assert not check.passed
    failed = {k for k, r in check.requirements.items() if r["passed"] is False}
    also = {"M5"} if fault == "sunk" else set()  # 0.1 mm off the locations of its bolts
    assert {requirement, *also} <= failed <= {requirement, "M8", *also}
    for key, value in expected.items():
        found = check.contacts[key]
        total = sum(found.values() if isinstance(found, dict) else found)
        np.testing.assert_allclose(total, value, rtol=1e-6)
    if fault == "short":
        assert check.bores["L0"].depth == pytest.approx(5.0)
        assert "5.00 mm of thread, 6.00 needed" in check.requirements["M8"]["text"]
    if fault == "undrilled":
        assert check.bores["L1"] is None and "L1" in check.requirements["M5"]["text"]


def broken(size, top=8.0):
    """The cones that break by 45 degrees the edges of the bores on the side of their locations."""
    return ([(x, y, 0, size, HOLE + size, HOLE, None) for x, y in HELD]
            + [(x, y, top, -size, 2.0 + size, 2.0, None) for x, y in CARRYING])  # fmt: skip


THROUGH = [(x, y, -20, r, 60) for r, places in ((HOLE, HELD), (2.0, CARRYING)) for x, y in places]
PLACES = {
    # name: (the boxes, the cuts, how far from the locations the bracket begins: F0, F1, L0, L1)
    "right": ([PLATE], THROUGH, (0, 0, 0, 0)),
    "between its planes": ([(0, 0, 1, 50, 30, 6)], THROUGH, (1, 1, 1, 1)),
    "on the other side": ([(0, 0, -8, 50, 30, 8)], THROUGH, (8, 8, 8, 8)),
    "15 mm above": ([(0, 0, 15, 50, 30, 8)], THROUGH, (15, 15, 15, 15)),
    "edges broken": ([PLATE], THROUGH + broken(0.5), (0, 0, 0, 0)),
    "edges broken, thinner": ([(0, 0, 0, 50, 30, 7)], THROUGH + broken(0.5, 7.0), (0, 0, 1, 1)),
    "a relief": ([PLATE], [*THROUGH, (8, 8, 0, 3.0, 1)], (0, 0, 0, 0)),
    "a pocket": ([PLATE], [*THROUGH, (8, 8, 0, 4.5, 1)], (1, 0, 0, 0)),
    "feet": ([(0, 0, 1, 50, 30, 7), *((x + 3, y - 0.5, 0, 1, 1, 1.5) for x, y in HELD)], THROUGH,
             (1, 1, 0, 0)),
    "a washer": ([(0, 0, 1, 50, 30, 7), (4, 4, 0, 8, 8, 1.5)], THROUGH, (0, 1, 0, 0)),
}  # fmt: skip


@pytest.mark.parametrize("case", PLACES)
def test_the_places_where_a_bracket_meets_its_bolts(tmp_path, case):
    """M5: the bracket begins on each bolt at its location, on its own side of it, whatever the
    edge of the bore."""
    boxes, cuts, expected = PLACES[case]
    design = write(tmp_path / "design.step", boxes, cuts, 0.7)
    check = t2s.check_design(problem_of(tmp_path, 0.7), design, analysis=False)
    off = [check.bores[k].off for k in ("F0", "F1", "L0", "L1")]
    np.testing.assert_allclose(off, expected, atol=1e-6)
    place = check.requirements["M5"]
    assert place["passed"] == (not any(expected))
    for name, distance in zip(("F0", "F1", "L0", "L1"), expected, strict=True):
        assert (f"{name} ({distance:.2f} mm)" in place["text"]) == (distance > 0)
    assert check.requirements["M1"]["text"] == "not computed"
    if case == "between its planes":  # the stresses of a bracket that is not in place mean nothing
        whole = t2s.check_design(problem_of(tmp_path, 0.7), design)
        assert whole.requirements["M1"]["text"] == "not computed: M5 is not met"
        assert not whole.passed and whole.stresses == {}


@pytest.mark.parametrize("angle, off", [(0.7, 4.5e-4), (1.1, 6.6e-4)])
@pytest.mark.parametrize("size", [0.0, 0.3])
def test_directions_given_with_three_decimals(tmp_path, size, angle, off):
    """The faces and the bores of a right design are then a little off square to its bolts."""
    cones = [(x, y, 8, -size, HOLE + size, HOLE, None) for x, y in HELD] + broken(size)
    design = write(tmp_path / "d.step", [PLATE], bores() + (cones if size else []), angle)
    problem = problem_of(tmp_path, angle) / "problem.json"
    data = json.loads(problem.read_text(encoding="utf-8"))
    bolts = data["geometry"]["loading_interfaces"][0]["load_fasteners"]
    for bolt in [*data["geometry"]["fixed_fasteners"], *bolts]:
        whole = np.array(list(bolt["install_vector"].values())) / 2.0
        bolt["install_vector"] = dict(zip("xyz", np.round(whole, 3).tolist(), strict=True))
    assert np.linalg.norm(np.cross(whole, np.round(whole, 3))) == pytest.approx(off, rel=0.02)
    problem.write_text(json.dumps(data), encoding="utf-8")
    check = t2s.check_design(tmp_path, design, analysis=False)
    assert check.passed
    left = (HEAD**2 - (HOLE + size) ** 2) / (HEAD**2 - HOLE**2)
    assert check.contacts["seat"]["F0"] == pytest.approx(left, abs=0.03)


@pytest.mark.parametrize("angle", [0.0, 0.2, 0.7])
def test_a_seat_made_of_two_faces_of_one_plane(tmp_path, angle):
    """A plate made of two boxes whose faces meet on a seam, 3 mm from the axes of the screws."""
    cones = [(x, y, 8, -0.3, HOLE + 0.3, HOLE, None) for x, y in HELD]
    boxes = [(0, 0, 0, 11, 30, 8), (11, 0, 0, 39, 30, 8)]
    design = write(tmp_path / "design.step", boxes, bores() + cones, angle, unify=False)
    check = t2s.check_design(problem_of(tmp_path, angle), design, analysis=False)
    assert check.passed
    left = (HEAD**2 - (HOLE + 0.3) ** 2) / (HEAD**2 - HOLE**2)
    assert check.contacts["seat"]["F0"] == pytest.approx(left, abs=1e-6)


@pytest.mark.parametrize("size", [0.1, 0.5, 1.0, 1.3])
@pytest.mark.parametrize("wall", [False, True])
def test_the_seat_of_a_head_past_a_broken_edge(tmp_path, size, wall):
    """The edge of a bore broken by 45 degrees: the head stands on the flat face around it, where
    what is left of its seat is known, as what a wall beside it takes of its way."""
    cones = [(x, y, 8, -size, HOLE + size, HOLE, None) for x, y in HELD]
    boxes = [PLATE, (0, 0, 8, 5, 30, 4)] if wall else [PLATE]
    design = write(tmp_path / "design.step", boxes, bores() + cones, 0.7)
    check = t2s.check_design(problem_of(tmp_path, 0.7), design, analysis=False)
    left = max(HEAD**2 - (HOLE + size) ** 2, 0.0) / (HEAD**2 - HOLE**2)
    for name in ("F0", "F1"):
        assert check.bores[name].depth == pytest.approx(8.0 - size)
        assert check.contacts["seat"][name] == pytest.approx(left, abs=1e-6)
        if left:
            path = 4 * segment(0.5) if wall else 0.0
            assert check.contacts["path"][name] == pytest.approx(path, abs=1e-6)
    text = check.requirements["M8"]["text"]
    assert check.passed == (left > 0.5 and not wall)
    assert (f"F0: a flat seat under {left:.0%} of the head" in text) == (left < 0.5)
    assert ("in the way of the head" in text) == (wall and left > 0)


@pytest.mark.parametrize("relief, depth", [(2.25, 1.0), (2.15, 1.5), (2.25, 8.0)])
def test_the_thread_and_what_is_wider_than_it(tmp_path, relief, depth):
    """A relief where the bolt enters leaves the thread under it, whose length is that of its own
    cylinder; a hole wider all along is none."""
    cuts = bores() + [(x, y, 8 - depth, relief, depth) for x, y in CARRYING]
    design = write(tmp_path / "design.step", [PLATE], cuts, 0.7)
    check = t2s.check_design(problem_of(tmp_path, 0.7), design, analysis=False)
    bore, threads = check.bores["L0"], check.requirements["M8"]
    if depth < 8.0:
        assert bore.diameter == pytest.approx(4.0) and bore.depth == pytest.approx(8.0 - depth)
        assert check.passed
    else:
        assert bore.diameter == pytest.approx(2 * relief) and not threads["passed"]
        assert "L1: a clearance hole of 4.50 mm where a thread is asked" in threads["text"]


def test_a_bore_that_begins_askew(tmp_path):
    """The thread counts from where the bolt has entered the bracket on its whole turn."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    block = occ.addBox(0, 0, 0, 20, 20, 20)
    wedge = occ.addBox(-20, -20, 12, 60, 60, 20)  # turned about y: a slope of 1/4 at the top
    occ.rotate([(3, wedge)], 10, 0, 10, 0, 1, 0, np.arctan(0.25))
    occ.cut([(3, block)], [(3, wedge), (3, occ.addCylinder(10, 10, 0, 0, 0, 30, 2.0))])
    occ.synchronize()
    gmsh.write(str(tmp_path / "askew.step"))
    gmsh.finalize()
    from morphogen.io.cad import read_cad

    bolt = Fastener("a", np.array([10.0, 10, 14]), np.array([0, 0, -1.0]), True, "M4")
    bore = find_bore(read_cad(tmp_path / "askew.step"), bolt)
    top = 10 + 2.0 / np.cos(np.arctan(0.25))  # on the axis
    np.testing.assert_allclose([bore.start.min(), bore.start.max()],
                               [14 - top - 0.5, 14 - top + 0.5], atol=5e-3)  # fmt: skip
    np.testing.assert_allclose(bore.depth, top - 0.5, atol=5e-3)
    np.testing.assert_allclose(bore.stop, 14.0, atol=1e-6)
    # a bolt beside the bore has none
    beside = Fastener("b", np.array([10.5, 10, 14]), np.array([0, 0, -1.0]), True, "M4")
    assert find_bore(read_cad(tmp_path / "askew.step"), beside) is None


def test_the_analysis_of_a_design(tmp_path, capsys):
    folder = problem_of(tmp_path / "case")
    design = write(tmp_path / "plate.step", [PLATE], bores(), 0.0)
    check = t2s.check_design(folder, design, size=5.0, loading_size=0.4)
    assert list(check.stresses) == ["x", "z"]  # no factor along y
    model = check.modes.problem
    nodes = model.mesh.nodes
    # no element at the fixed bores above 0.15 diameters
    supports = next(c for c in model.conditions if c.kind == "fixed").where.triangles(model.cad)
    corners = nodes[model.cad.faces[supports][:, :3]]
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    assert np.median(edges) < 0.15 * 4.5 and edges.max() < 0.2 * 4.5
    # a case of its own gives the same stresses, whose largest lies at the fixed bores
    load = gravity([0, 0, -30 * t2s.GRAVITY])
    alone = StructuralProblem(model.cad, model.materials, [*model.conditions, load]).solve()
    nodal = von_mises(alone.nodal_stresses())
    np.testing.assert_allclose(check.fields["von_mises_z"], nodal, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        check.fields["displacement_z"], alone.displacement, atol=1e-7 * alone.max_displacement
    )
    weight = 30 * t2s.GRAVITY * (check.mass + 0.5) * 1e-3
    np.testing.assert_allclose(alone.reactions["fixed bolts"], [0, 0, weight], atol=1e-5 * weight)
    away = np.min([np.hypot(*(nodes[:, :2] - p).T) for p in HELD], axis=0) - HOLE
    counted = away > 0.15 * 4.5 * (1 + 1e-9)
    assert check.stresses["z"] == pytest.approx(nodal[counted].max(), rel=1e-5)
    assert nodal.max() > 1.05 * check.stresses["z"]
    assert check.requirements["M1"]["passed"] and check.requirements["M2"]["passed"]
    assert check.modes.carried_mass == pytest.approx(5e-4)
    # the frequency of the mass on the plate, near that of a cantilever of the clear span
    span = 42.0 - 8.0 - HOLE
    stiffness = 3 * 68900 * (30 * 8**3 / 12) / span**3
    cantilever = np.sqrt(stiffness / 5e-4) / (2 * np.pi)
    assert 0.4 * cantilever < check.frequencies[0] < cantilever
    # the files, and the same from the command line
    names = [p.name for p in check.write(tmp_path / "out", team="A team", method="milling")]
    assert names == ["check.json", "results.json", "fields.vtu"]
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert results["case"] == "P1" and results["dataset_version"] == "v0.56"
    assert results["team"] == "A team" and results["verified"] is False
    assert set(results["max_von_mises (MPa)"]) == {"x", "z"}
    code = main(["text-to-structure", str(folder), str(design), "--size", "5", "--loading-size",
                 "0.4", "--buckling", "-o", str(tmp_path / "cli")])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "M2 met" in out and "M7" in out and "gives credit" in out
    assert (tmp_path / "cli" / "results.json").is_file()
    # a plate this thick is far from buckling; the analysis itself gives the same factors
    data = json.loads((tmp_path / "cli" / "check.json").read_text())["buckling"]
    assert data["factor"] > 100 and data["extra_credit"] and set(data["cases"]) == {"x", "z"}
    own = buckling_factors(alone.problem, 2)
    np.testing.assert_allclose(data["cases"]["z"]["factors"], own.factors, rtol=1e-4)
    assert check.buckling_factor is None and "buckling" not in check.summary()


def test_limits_and_the_command_line(tmp_path, capsys):
    folder = problem_of(tmp_path / "case", **{"max_mass (kg)": 0.01})
    design = write(tmp_path / "plate.step", [PLATE], bores(), 0.0)
    assert main(["text-to-structure", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "P1: minimize_mass" in out and "0.01 kg at most" in out and "hole 4.5 mm" in out
    assert main(["text-to-structure", str(folder / "problem.json"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["allowed_stress"] == 184.0
    told = ["text-to-structure", str(folder), str(design), "--geometry", "--json"]
    assert main(told) == 1  # too heavy
    data = json.loads(capsys.readouterr().out)
    assert data["requirements"]["M3"]["passed"] is False and data["passed"] is False
    assert data["requirements"]["M4"]["passed"] is True


def test_problems_that_are_none(tmp_path):
    folder = problem_of(tmp_path)
    path = folder / "problem.json"
    good = path.read_text()
    data = json.loads(good)
    bolt = data["geometry"]["fixed_fasteners"][0]
    for key, value, text in (
        ("bolt_spec", {"size": "M7"}, "a bolt of size"),
        ("bolt_spec", {"size": "#12"}, "no clearance hole"),
        ("mount_type", "glued", "threaded or clearance"),
        ("install_vector", {"x": 0, "y": 0, "z": 0}, "a nonzero vector"),
        ("location (mm)", {"x": 0, "y": 0}, "its x, y and z"),
    ):
        kept, bolt[key] = bolt[key], value
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=text):
            t2s.read_problem(folder)
        bolt[key] = kept
    del data["material"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not a problem of the challenge"):
        t2s.read_problem(path)


@pytest.mark.parametrize("factor", [2, None, "left out", 0, -1, float("nan"), "two", True, [2]])
def test_the_safety_factor_of_a_problem(tmp_path, caplog, factor):
    """A factor that is not given is 1, and told; one that is none is refused."""
    path = problem_of(tmp_path, safety_factor=factor) / "problem.json"
    if factor == "left out":
        data = json.loads(path.read_text())
        del data["design_constraints"]["safety_factor"]
        path.write_text(json.dumps(data))
    if factor in (2, None, "left out"):
        assert t2s.read_problem(path).allowed_stress == (138.0 if factor == 2 else 276.0)
        assert ("no safety_factor" in caplog.text) == (factor != 2)
    else:
        with pytest.raises(ValueError, match="safety_factor: a number"):
            t2s.read_problem(path)


def test_the_table_of_bolts():
    """The numbered sizes follow 0.060 + 0.013 n inches; holes and heads grow with the bolts."""
    for size, (nominal, normal, loose, head) in BOLTS.items():
        if size.startswith("#"):
            assert nominal == pytest.approx(25.4 * (0.060 + 0.013 * int(size[1:])))
        if normal is not None:
            assert nominal < normal < loose < 1.6 * nominal and normal < head


def test_the_forces_on_the_bores_and_the_part_between_two_bolts(tmp_path):
    problem = t2s.read_problem(problem_of(tmp_path / "case"))
    forces = bolt_forces(problem.components, problem.cases, 6.0)
    (component,) = problem.components
    assert set(forces) == {"x", "z"}
    names = {f.name: f for f in component.fasteners}
    for case, factor in (("x", 30.0), ("z", -30.0)):
        assert set(forces[case]) == set(names)
        total = component.mass * abs(factor) * t2s.GRAVITY * 1e-3
        axis = np.eye(3)["xyz".index(case)] * np.sign(factor)
        assert sum(forces[case].values()) == pytest.approx(total * axis, abs=1e-9)
    # those that the connection of the rules puts on the nodes of the bores
    part = t2s.design_part(problem, 0.5, depth=6.0, margin=4.0)
    x, held = part.nodes, dict.fromkeys(names, 0.0)
    for name, f in names.items():
        near = np.linalg.norm((x - f.location)[:, :2], axis=1) < 4.0
        held[name] = part.forces[near, :, 0].sum(axis=0)
        assert held[name] == pytest.approx(forces["x"][name], abs=0.06 * total)
    first, bolt = component.fasteners[0], problem.fixed[0]
    tab = t2s.design_part(problem, 1.0, depth=6.0, only=(first.name, bolt.name), margin=5.0,
                          thread_wall=1.0)  # fmt: skip
    assert tab.forces.sum(axis=0).T == pytest.approx(
        np.array([forces[c][first.name] for c in ("x", "z")]), abs=1e-9)  # fmt: skip
    assert tab.carried == [] and tab.case_names == ("x", "z")
    radial = np.linalg.norm((tab.centres() - first.location)[..., :2], axis=-1)
    assert tab.solid[(radial > 0.5 * first.hole + 1.6)
                     & (radial < 5.0)].sum() < 0.1 * tab.solid.sum()  # fmt: skip
    part = t2s.design_part(problem, 1.0, depth=6.0, fillet=1.0, runout=2.0)
    (path,) = [z for z in part.zones if z.name == f"path {bolt.name}"]
    ends = {z.name: z.shape["cylinder"]["to"] for z in part.zones if z.name in (first.name, "F0")}
    assert ends == {first.name: 8.0, "F0": 6.0}
    seat = bolt.location + 6.0 * bolt.side
    edge = np.eye(3)[0] * (0.5 * bolt.head + 0.4)
    away = np.array([0.9, 0.0, 0.0])
    assert path.distance(seat + np.stack([0.9 * edge, edge, edge + away])) == pytest.approx(
        [0.0, 0.0, np.hypot(0.9, 1.0) - 1.0], abs=1e-9)  # fmt: skip
    for only, message in ((("X",), "no bolt named X"), ((first.name,), "a bolt that fixes")):
        with pytest.raises(ValueError, match=message):
            t2s.design_part(problem, 1.0, only=only)
    with pytest.raises(ValueError, match="with the load cases"):
        t2s.design_part(problem, 1.0, only=(first.name, bolt.name), loads=False)


def test_the_part_to_design_for_a_problem(tmp_path):
    problem = t2s.read_problem(problem_of(tmp_path / "case"))
    part = t2s.design_part(problem, 1.0, margin=8.0, upper=(None, None, 12.0),
                           depth={"F0": 8.0, "F1": 8.0})  # fmt: skip
    # from the plane of the bolts that hold it, 8 mm around them, up to 12 mm
    assert part.origin == pytest.approx((0, 0, 0)) and part.size == pytest.approx((50, 30, 12))
    assert part.shape == (50, 30, 12)
    assert part.density == pytest.approx(2.7e-9) and part.case_names == ("x", "z")
    x = part.centres()

    def ring(x0, y0):
        return np.hypot(x[..., 0] - x0, x[..., 1] - y0)

    for x0, y0 in HELD:  # a boss of 8 mm around a hole, and nothing above it
        r, z = ring(x0, y0), x[..., 2]
        assert part.solid[(r > HOLE) & (r < 3.9) & (z < 8)].all()
        assert not part.inside[(r < HOLE) | ((r < 3.9) & (z > 8))].any()
    # the component stands on the plate, at 8 mm: nothing of the bracket in it
    assert not part.inside[(x[..., 0] > 34) & (x[..., 2] > 8)].any()
    for x0, y0 in CARRYING:  # threads of three diameters are deeper than the plate
        assert not part.inside[ring(x0, y0) < 2.0].any()
        assert part.solid[(ring(x0, y0) > 2.0) & (ring(x0, y0) < 3.9) & (x[..., 2] < 8)].all()
    ((mass, link),) = part.carried
    assert mass == pytest.approx(5e-4) and link.point == pytest.approx([42, 15, 14])
    # its weights: 30 g on the component, and on the part
    assert part.accelerations[:, 0] == pytest.approx([30 * t2s.GRAVITY, 0, 0])
    assert part.forces.sum(axis=0)[2, 1] == pytest.approx(-30 * t2s.GRAVITY * 5e-4)
    # held to the yield of its aluminium as the rules have it, by a configuration
    config = load_solid_part_config({"solid_part_design": {
        "bracket": {"problem": str(tmp_path / "case" / "problem.json"), "voxel": 2.0},
        "objective": "mass", "limits": {"stress": "allowed"}}})  # fmt: skip
    strength = build_solid_part_design(config).strength
    assert strength.allowed == dict.fromkeys("xz", problem.allowed_stress)
    assert strength.apart == pytest.approx(t2s.HOLE_SHARE * 2 * HOLE)
    light = t2s.design_part(problem, 2.0, loads=False)
    assert light.case_names == () and light.size[2] == pytest.approx(8.0)
    with pytest.raises(ValueError, match="no bolt named X"):
        t2s.design_part(problem, 1.0, depth={"X": 1})
    with pytest.raises(ValueError, match="leave no box"):
        t2s.design_part(problem, 1.0, lower=(0, 0, 9))
