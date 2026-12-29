"""The benchmarks open to other codes (morphogen.benchmarks): their definitions, the
geometries of morphoGen against them, the results files, their checks against the
references, the inputs for other codes, morphoGen's own solutions and the command line."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from morphogen import benchmarks as bm
from morphogen.benchmarks import definitions
from morphogen.benchmarks.solve import (
    stiffness_quantities,
    von_mises,
    weighted_percentile,
)
from morphogen.cli import main

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


def _grid(n):
    x = (np.arange(n) + 0.5) / n
    return np.meshgrid(x, x, x, indexing="ij")


def test_the_definitions_are_whole():
    assert tuple(bm.benchmarks()) == bm.NAMES
    for bench in bm.benchmarks().values():
        data = json.loads(json.dumps(bench.describe()))
        assert data["version"] == bm.VERSION
        assert set(data["cases"]) == {c.name for c in bench.cases}
        for case in bench.cases:
            names = [q.name for q in case.quantities]
            assert names and len(set(names)) == len(names)
            assert all(0 < q.tolerance <= 0.05 and q.unit for q in case.quantities)
            assert case.geometry["periodic"] and case.geometry["box"] == [1.0, 1.0, 1.0]
    with pytest.raises(KeyError, match="one of"):
        bm.benchmark("nothing")
    with pytest.raises(KeyError, match="no case"):
        bm.benchmark("flow").case("nothing")


def test_the_spheres_fill_their_fractions():
    for name, case, fraction in (("spheres", "simple_cubic", 0.3), ("spheres", "random", 0.3),
                                 ("flow", "simple_cubic", 0.2), ("flow", "face_centred", 0.5),
                                 ("flow", "random", 0.3)):  # fmt: skip
        g = bm.benchmark(name).case(case).geometry
        volume = len(g["centres"]) * 4.0 / 3.0 * math.pi * g["radius"] ** 3
        assert volume == pytest.approx(fraction, rel=1e-12)
        c = np.asarray(g["centres"])
        d = c[:, None] - c[None]
        d -= np.round(d)
        r = np.sqrt((d**2).sum(-1)) + np.eye(len(c)) * 9.0
        assert r.min() > 2.0 * g["radius"]  # no two spheres touch


def test_the_random_packing_is_frozen():
    c = definitions.random_centres()
    assert c.shape == (50, 3) and not c.flags.writeable
    assert c.min() >= 0.0 and c.max() < 1.0
    d = c[:, None] - c[None]
    d -= np.round(d)
    r = np.sqrt((d**2).sum(-1)) + np.eye(50) * 9.0
    radius = definitions.sphere_radius(0.3, 50)
    assert r.min() >= 2.25 * radius  # a quarter of the radius apart
    # the script that made it writes it again, to the rounding of the processor
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "packing", ROOT / "benchmarks" / "generate_packing.py"
    )
    packing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packing)
    text = (ROOT / "src" / "morphogen" / "benchmarks" / "random_spheres.csv").read_text()
    again = packing.packing()
    assert packing.matches(again, text) and packing.matches(c, packing.text(again))
    moved = again.copy()
    moved[7, 1] += 1e-6  # a change of the packing is seen
    assert not packing.matches(moved, text)


def test_the_octet_has_its_struts():
    nodes, struts = definitions.octet_struts()
    assert len(nodes) == 14 and len(struts) == 36
    lengths = {round(float(np.linalg.norm(np.subtract(nodes[i], nodes[j]))), 9) for i, j in struts}
    assert lengths == {round(math.sqrt(0.5), 9)}


def test_morphogen_builds_the_geometries_of_the_definitions():
    """The voxels of morphoGen's microstructures are those of the shapes of the
    definitions, evaluated directly at the centres of the voxels."""
    n = 24
    X, Y, Z = _grid(n)
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    # the sheet gyroid
    t = 2 * math.pi
    phi = (
        np.sin(t * X) * np.cos(t * Y)
        + np.sin(t * Y) * np.cos(t * Z)
        + np.sin(t * Z) * np.cos(t * X)
    )
    gyroid = bm.microstructure("lattices", "gyroid").voxelize(shape=n).data
    assert np.array_equal(gyroid, (np.abs(phi) <= definitions.GYROID_LEVEL).astype(np.uint8))
    # the octet truss: within the radius of a strut or of one of its periodic images
    g = bm.benchmark("lattices").case("octet").geometry
    nodes = np.asarray(g["nodes"])
    best = np.full(len(points), np.inf)
    shifts = [np.array(s) for s in np.ndindex(3, 3, 3)]
    for i, j in g["struts"]:
        for s in shifts:
            a, b = nodes[i] + s - 1, nodes[j] + s - 1
            ab = b - a
            u = np.clip((points - a) @ ab / (ab @ ab), 0.0, 1.0)
            best = np.minimum(best, np.linalg.norm(points - (a + u[:, None] * ab), axis=1))
    octet = bm.microstructure("lattices", "octet").voxelize(shape=n).data
    assert np.array_equal(octet.ravel(), (best <= g["radius"]).astype(np.uint8))
    # the random packing
    g = bm.benchmark("spheres").case("random").geometry
    best = np.full(len(points), np.inf)
    for c in np.asarray(g["centres"]):
        d = points - c
        d -= np.round(d)
        best = np.minimum(best, np.linalg.norm(d, axis=1))
    spheres = bm.microstructure("spheres", "random").voxelize(shape=n).data
    assert np.array_equal(spheres.ravel(), (best <= g["radius"]).astype(np.uint8))


def test_the_quantities_of_an_isotropic_stiffness():
    young, poisson = 2.0, 0.25
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[np.arange(3), np.arange(3)] = lam + 2 * mu
    c[np.arange(3, 6), np.arange(3, 6)] = mu
    names = ["C11", "C12", "C44", "E100", "E111", "zener_ratio", "bulk_modulus", "shear_modulus"]
    q = stiffness_quantities(c, names)
    assert q["C11"] == pytest.approx(lam + 2 * mu) and q["C44"] == pytest.approx(mu)
    assert q["E100"] == pytest.approx(young) and q["E111"] == pytest.approx(young)
    assert q["zener_ratio"] == pytest.approx(1.0)
    assert q["bulk_modulus"] == pytest.approx(young / (3 * (1 - 2 * poisson)))
    assert q["shear_modulus"] == pytest.approx(mu)
    # the components themselves when C22 is asked: those of an orthotropic tensor
    c2 = c.copy()
    c2[1, 1] *= 1.5
    full = stiffness_quantities(c2, ["C11", "C22", "C12"])
    assert full["C22"] == pytest.approx(1.5 * (lam + 2 * mu)) and full["C11"] == pytest.approx(
        lam + 2 * mu
    )


def test_von_mises_and_its_percentile():
    assert von_mises([2.0, 0, 0, 0, 0, 0]) == pytest.approx(2.0)
    assert von_mises([0, 0, 0, 0, 0, 1.0]) == pytest.approx(math.sqrt(3.0))
    assert von_mises([1.0, 1.0, 1.0, 0, 0, 0]) == pytest.approx(0.0)
    values = np.arange(1.0, 101.0)
    assert weighted_percentile(values, np.ones(100), 0.99) == pytest.approx(99.5)
    # each value at the middle of its share of the weight, linear between them
    assert weighted_percentile([2.0, 1.0], [1.0, 3.0], 0.375) == pytest.approx(1.0)
    assert weighted_percentile([1.0, 2.0], [3.0, 1.0], 0.625) == pytest.approx(1.5)
    assert weighted_percentile([1.0, 2.0], [30.0, 10.0], 0.625) == pytest.approx(1.5)


def test_a_template_reads_back_empty():
    for name in bm.NAMES:
        doc = yaml.safe_load(bm.template_text(name))
        clean = bm.read_results(doc)
        assert clean["benchmark"] == name and clean["version"] == bm.VERSION
        rows = bm.check(doc)
        assert {r["status"] for r in rows} <= {"missing", "skipped"}
        assert len(rows) == sum(len(c.quantities) for c in bm.benchmark(name).cases)


def test_results_are_checked_against_references(tmp_path):
    refs = {"simple_cubic": {"C11": {"value": 10.0, "uncertainty": 0.001},
                             "C12": {"value": 4.0, "uncertainty": 0.001}}}  # fmt: skip
    doc = bm.template("spheres", code="mine")
    values = doc["cases"]["simple_cubic"]["values"]
    values.update(C11=10.05, C12=4.2, C44=2.0)
    del doc["cases"]["random"]
    rows = {r["quantity"]: r for r in bm.check(doc, refs)}
    assert rows["C11"]["status"] == "pass" and rows["C11"]["deviation"] == pytest.approx(0.005)
    assert rows["C12"]["status"] == "fail"
    assert rows["C44"]["status"] == "no reference"
    assert rows["conductivity"]["status"] == "missing"
    assert bm.summary(bm.check(doc, refs)) == {"pass": 1, "fail": 1, "no reference": 1,
                                                "missing": 1}  # fmt: skip
    path = bm.write_results(tmp_path / "results" / "mine.yaml", doc)
    again = bm.read_results(path)
    assert again["cases"]["simple_cubic"]["values"]["C11"] == 10.05
    assert "# GPa: stiffness" in path.read_text()  # commented with the units
    assert "C11" in bm.format_rows(bm.check(path, refs)) and "|" in bm.format_rows(
        bm.check(path, refs), markdown=True)  # fmt: skip


def test_wrong_results_are_refused():
    with pytest.raises(ValueError, match="benchmark: one of"):
        bm.read_results({"benchmark": "nothing", "cases": {}})
    doc = bm.template("flow")
    doc["version"] = 99
    doc["extra"] = 1
    doc["cases"]["simple_cubic"]["values"]["permeability"] = "high"
    doc["cases"]["simple_cubic"]["values"]["speed"] = 1.0
    doc["cases"]["nothing"] = {"values": {}}
    with pytest.raises(ValueError) as err:
        bm.read_results(doc)
    text = str(err.value)
    for words in ("version", "unknown keys", "'high'", "'speed'", "'nothing'"):
        assert words in text
    doc = bm.template("flow")
    doc["cases"]["random"]["values"]["drag"] = float("nan")
    with pytest.raises(ValueError, match="finite number"):
        bm.read_results(doc)


def test_codes_are_compared_side_by_side():
    first, second = bm.template("flow", code="one"), bm.template("flow", code="two")
    first["cases"]["simple_cubic"]["values"]["permeability"] = 0.164
    second["cases"]["simple_cubic"]["values"]["permeability"] = 0.170
    refs = {"simple_cubic": {"permeability": {"value": 0.164, "uncertainty": 1e-5}}}
    rows = bm.compare([first, second], refs)
    assert len(rows) == 1
    row = rows[0]
    assert row["one"] == 0.164 and row["two"] == 0.17
    assert row["one deviation"] == pytest.approx(0.0)
    assert row["two deviation"] == pytest.approx(0.006 / 0.164)
    with pytest.raises(ValueError, match="one benchmark"):
        bm.compare([first, bm.template("spheres")], refs)


def test_the_inputs_of_a_benchmark(tmp_path):
    written = bm.write_inputs("spheres", tmp_path, voxels=(12,),
                              image_formats=("vti", "npy", "raw"))  # fmt: skip
    names = {p.name for p in written}
    expected = {"spheres.json", "README.md", "results_template.yaml", "simple_cubic_spheres.csv",
                "random_spheres.csv", "simple_cubic_12.vti", "simple_cubic_12.npy",
                "simple_cubic_12.raw", "random_12.npy"}  # fmt: skip
    assert expected <= names
    data = json.loads((tmp_path / "spheres.json").read_text())
    assert data["cases"]["random"]["geometry"]["centres"][0] == list(
        definitions.random_centres()[0]
    )
    rows = (tmp_path / "random_spheres.csv").read_text().splitlines()
    assert rows[0] == "x,y,z,radius" and len(rows) == 51
    image = np.load(tmp_path / "simple_cubic_12.npy")
    raw = np.frombuffer((tmp_path / "simple_cubic_12.raw").read_bytes(), dtype=np.uint8)
    assert np.array_equal(image.ravel(), raw) and image.shape == (12, 12, 12)
    assert image[6, 6, 6] == 1 and image[0, 0, 0] == 0
    readme = (tmp_path / "README.md").read_text()
    assert "## Cases" in readme and "morphogen benchmark check" in readme
    assert (
        yaml.safe_load((tmp_path / "results_template.yaml").read_text())["benchmark"] == "spheres"
    )
    struts = bm.write_inputs("lattices", tmp_path / "lattices", cases=["octet"])
    lines = (tmp_path / "lattices" / "octet_struts.csv").read_text().splitlines()
    assert len(lines) == 37 and {p.name for p in struts} >= {"octet_struts.csv", "lattices.json"}
    with pytest.raises(ValueError, match="image formats"):
        bm.write_inputs("flow", tmp_path, image_formats=("png",))
    with pytest.raises(ValueError, match="openfoam"):
        bm.write_inputs("spheres", tmp_path, openfoam=True)


@pytest.mark.slow
def test_the_inputs_with_meshes_and_the_studies_of_other_codes(tmp_path):
    written = bm.write_inputs("spheres", tmp_path, cases=["simple_cubic"], mesh_size=0.3,
                              mesh_formats=("msh", "inp", "vtu"), code_aster=True)  # fmt: skip
    names = {p.name for p in written}
    assert {"simple_cubic_mesh.msh", "simple_cubic_mesh.inp", "simple_cubic_mesh.vtu",
            "simple_cubic_mesh_pairs.csv"} <= names  # fmt: skip
    assert any(p.suffix == ".comm" for p in written)
    assert "C3D10" in (tmp_path / "simple_cubic_mesh.inp").read_text()
    flow = bm.write_inputs("flow", tmp_path / "flow", cases=["simple_cubic"], voxels=(12,),
                           openfoam=True)  # fmt: skip
    assert any(p.name == "controlDict" for p in flow)


def test_the_references_are_whole_and_consistent():
    refs = bm.references()
    assert refs["version"] == bm.VERSION
    for bench in bm.benchmarks().values():
        mine = refs[bench.name]
        assert bench.name in refs["sources"]
        for case in bench.cases:
            for q in case.quantities:
                ref = mine[case.name][q.name]
                assert math.isfinite(ref["value"]) and ref["value"] != 0
                # the uncertainty of a reference is at most half the tolerance of the check
                assert 0 < ref["uncertainty"] <= q.tolerance * abs(ref["value"]) / 2
    flow = refs["flow"]
    for case, fraction in (("simple_cubic", 0.2), ("face_centred", 0.5), ("random", 0.3)):
        k = flow[case]["permeability"]["value"]
        assert flow[case]["drag"]["value"] == pytest.approx(2 / (9 * fraction * k), rel=1e-5)
    lattices = refs["lattices"]
    for case in ("octet", "gyroid"):
        c = {n: lattices[case][n]["value"] for n in ("C11", "C12", "C44")}
        assert lattices[case]["zener_ratio"]["value"] == pytest.approx(
            2 * c["C44"] / (c["C11"] - c["C12"]), rel=1e-5)  # fmt: skip


def test_the_reference_of_the_cubic_array_obeys_rayleigh():
    """Rayleigh's (1892) formula for the conductivity of a simple cubic array of spheres,
    exact to the order f^(10/3) of the octupoles."""
    f, s, m = 0.3, definitions.INCLUSION["conductivity"], definitions.MATRIX["conductivity"]
    b = (s - m) / (s + 2 * m)
    b3 = (s - m) / (s + 4 * m / 3)
    rayleigh = m * (1 + 3 * f / (1 / b - f - 1.305 * b3 * f ** (10 / 3)))
    ref = bm.references("spheres")["simple_cubic"]["conductivity"]["value"]
    assert ref == pytest.approx(rayleigh, rel=1e-3)


def test_the_results_files_of_the_repository_hold():
    """Each results file of benchmarks/results reads, and those of morphoGen's finite
    elements and of Code_Aster on the same meshes pass every check (the scores of the
    descriptors: test_benchmark_descriptors.py)."""
    files = [p for p in sorted(RESULTS.glob("*/*.yaml")) if p.parent.name != "descriptors"]
    assert files
    for path in files:
        doc = bm.read_results(path)
        assert path.parent.name == doc["benchmark"]
        counts = bm.summary(bm.check(path))
        if path.stem in ("morphogen_fe", "code_aster"):
            assert set(counts) <= {"pass", "missing", "skipped"}, (path, counts)
            assert counts.get("pass")


def test_the_page_shows_the_references_and_the_results():
    """The tables of docs/benchmarks.md are those that benchmarks/compute_references.py
    writes from the references and the results files of the repository."""
    import importlib.util

    script = ROOT / "benchmarks" / "compute_references.py"
    spec = importlib.util.spec_from_file_location("compute_references", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    page = module.PAGE.read_text(encoding="utf-8")
    assert module.update_page(page, module.page_tables()) == page


def test_quick_voxel_solutions_are_near_the_references():
    for name, case, method, tolerance in (("spheres", "simple_cubic", "fft", 0.12),
                                          ("flow", "simple_cubic", "lbm", 0.12)):  # fmt: skip
        res = bm.solve(name, case, method=method, quick=True)
        assert res["unknowns"] == bm.QUICK[(name, case)][method] ** 3
        refs = bm.references(name)[case]
        for q, value in res["values"].items():
            assert value == pytest.approx(refs[q]["value"], rel=tolerance), q


@pytest.mark.slow
def test_morphogen_finite_elements_pass_their_benchmarks():
    """The finite elements of morphoGen at their default resolutions, within the
    tolerances of the checks, for a case of each physics."""
    for name, case in (("spheres", "simple_cubic"), ("flow", "simple_cubic")):
        doc = bm.document(name, cases=[case])
        rows = bm.check(doc)
        assert {r["status"] for r in rows} == {"pass"}, rows


@pytest.mark.slow
def test_the_stresses_of_a_lattice():
    res = bm.solve("lattices", "gyroid", method="fft", quick=True)
    v = res["values"]
    assert 0.15 < v["relative_density"] < 0.25
    # the mean stress of the solid is the macroscopic stress over the relative density:
    # its von Mises mean is at least that
    assert v["mean_von_mises"] >= 1 / v["relative_density"] - 1e-9
    assert v["von_mises_99"] > v["mean_von_mises"]


def test_the_command_line(tmp_path, capsys):
    assert main(["benchmark", "list"]) == 0
    assert "face_centred" in capsys.readouterr().out
    assert main(["benchmark", "show", "lattices", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["benchmark"] == "lattices"
    assert main(["benchmark", "show", "flow"]) == 0
    assert "## Cases" in capsys.readouterr().out
    template = tmp_path / "mine.yaml"
    assert main(["benchmark", "template", "flow", "-o", str(template)]) == 0
    capsys.readouterr()
    assert main(["benchmark", "check", str(template)]) == 0  # missing values do not fail
    assert "missing" in capsys.readouterr().out
    doc = yaml.safe_load(template.read_text())
    doc["cases"]["simple_cubic"]["values"]["permeability"] = 1.0  # far from the reference
    template.write_text(yaml.safe_dump(doc))
    assert main(["benchmark", "check", str(template), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["fail"] == 1
    assert main(["benchmark", "compare", str(template), str(template), "--markdown"]) == 0
    assert capsys.readouterr().out.startswith("| case")
    folder = tmp_path / "inputs"
    assert main(["benchmark", "inputs", "flow", "-o", str(folder), "--case", "simple_cubic",
                 "--voxels", "8", "--json"]) == 0  # fmt: skip
    assert any(p.endswith("simple_cubic_8.vti") for p in json.loads(capsys.readouterr().out))
    results = tmp_path / "lbm.yaml"
    assert main(["benchmark", "solve", "flow", "--case", "simple_cubic", "--method", "lbm",
                 "--resolution", "16", "-o", str(results)]) == 0  # fmt: skip
    assert "permeability" in capsys.readouterr().out
    assert bm.read_results(results)["cases"]["simple_cubic"]["values"]["drag"] > 0
