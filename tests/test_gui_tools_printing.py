"""The tools of the tab Additive manufacturing: a part designed in one form, the
printability of a morphology of the workspace, and its printability by a process run on
small lattices (the findings, the sections of the map of the faults, the part made
printable and its files: the report, the map, the surface as 3MF, the struts as beams)."""

import json
import zipfile

import pytest

from morphogen.domain import Domain
from morphogen.gui import api
from morphogen.gui.tools import TABS, TOOLS, ToolJob, catalog
from morphogen.io.printing import read_3mf_bodies
from morphogen.models.base import model_from_config


def _run(session, name, params):
    job = ToolJob({"tool": name, "params": params}, session)
    job._run()
    status = job.status()
    assert status["state"] == "done", status.get("error")
    return status["result"]


def test_the_tab():
    catalog()  # the tools are loaded with the catalog
    assert TABS["printing"]["section"] == "create"
    assert {"printable_part", "printability_check", "printability_process"} <= set(TOOLS)
    tool = next(t for t in catalog()["tools"] if t["name"] == "printability_process")
    names = {f["name"] for f in tool["fields"]}
    assert {"source", "process", "build", "fixes", "part", "toolpath"} <= names


def test_a_sandwich_panel(tmp_path):
    """A gyroid sandwich panel: its morphology in the workspace (a part of the model), its
    verdict, its overhangs by direction, its solid and void as STL, 3MF and STEP."""
    session = api.Session(tmp_path)
    out = _run(session, "printable_part", {
        "family": "tpms", "surface": "gyroid", "variant": "sheet", "cell_size": 5.0,
        "fraction": 0.25, "shape": "box", "size": [10.0, 10.0, 6.0], "skins": [1.0, 1.0],
        "voxels": 64, "min_wall": 0.2, "formats": ["stl", "3mf", "step"],
        "void_body": True})  # fmt: skip
    values = out["values"]
    assert values["islands"] == 0 and values["trapped voids"] == 0
    assert values["verdict"] == "printable"
    names = {f["name"] for f in out["files"]}
    assert {"part_solid.stl", "part_void.stl", "part.3mf", "part.step"} <= names
    (item,) = out["items"]
    stored = session.item(item["key"])
    assert stored["model"]["type"] == "part" and stored["model"]["skins"] == [1.0, 1.0]
    bodies = read_3mf_bodies(tmp_path / next(f["url"] for f in out["files"]
                                      if f["name"] == "part.3mf").split("/files/")[-1])  # fmt: skip
    assert [b[0] for b in bodies] == ["solid", "void"]
    assert sum(b[1].volume() for b in bodies) == pytest.approx(600.0, rel=1e-9)
    (table,) = out["tables"]
    assert len(table["rows"]) == 6


def test_graded_spinodoid_and_lattice(tmp_path):
    """A graded spinodoid alone (no part around it) and an octet lattice in a cylinder."""
    session = api.Session(tmp_path)
    out = _run(session, "printable_part", {
        "family": "spinodoid", "variant": "network", "cell_size": 3.0, "fraction": 0.3,
        "graded": True, "fraction_top": 0.5, "gradient_axis": "2", "cones": [90, 90, 90],
        "shape": "box", "size": [10.0, 10.0, 10.0], "voxels": 48, "formats": ["stl"]})  # fmt: skip
    model = session.item(out["items"][0]["key"])["model"]
    assert model["type"] == "spinodoid" and model["fraction_gradient"] == [0.3, 0.5]
    out = _run(session, "printable_part", {
        "family": "strut_lattice", "cell": "octet", "cell_size": 5.0, "fraction": 0.15,
        "shape": "cylinder", "size": [12.0, 12.0, 10.0], "shell": 0.6, "voxels": 48,
        "formats": []})  # fmt: skip
    model = session.item(out["items"][0]["key"])["model"]
    assert model["type"] == "part" and model["infill"]["cell"] == "octet"
    assert out["files"] == []


def test_printability_of_a_morphology(tmp_path):
    """The checks of a morphology of the workspace, built along another direction."""
    session = api.Session(tmp_path)
    model = model_from_config({"type": "tpms", "surface": "schwarz_p", "cell_size": 5.0,
                               "volume_fraction": 0.3})  # fmt: skip
    micro = model.generate(Domain(size=10.0, periodic=False))
    key, _ = session.folder()
    session.add(key, "morphology", "P", micro=micro, model=model.to_config())
    out = _run(session, "printability_check", {"source": key, "voxels": 48, "build": "-x"})
    assert out["values"]["verdict"] in ("printable", "not printable as it is")
    assert out["values"]["best direction"] in ("+x", "-x", "+y", "-y", "+z", "-z")


THIN = {"type": "strut_lattice", "cell": "cubic", "cell_size": 2.0, "strut_radius": 0.1}


def _lattice_session(tmp_path, spec, size=4.0):
    session = api.Session(tmp_path)
    model = model_from_config(spec)
    micro = model.generate(Domain(size=size, periodic=False, unit="mm"), 3)
    key, _ = session.folder()
    session.add(key, "morphology", model.name, micro=micro, seed=3, model=model.to_config(),
                domain={"size": size, "periodic": False},
                phases={str(k): v for k, v in model.active_phases().items()})  # fmt: skip
    return session, key


def test_process_findings_and_files(tmp_path):
    pytest.importorskip("skimage")
    session, key = _lattice_session(tmp_path, THIN)
    result = _run(session, "printability_process", {
        "source": key, "process": "pbf_lb_m", "voxel_size": 0.05, "part": "3mf",
        "fixes": ["walls"]})  # fmt: skip
    assert result["values"]["printable"] is False  # struts of 0.2 mm, walls of the process
    table = next(t for t in result["tables"] if t["title"].startswith("the findings"))
    checks = [row[table["columns"].index("check")] for row in table["rows"]]
    assert "walls" in checks and "struts" in checks
    assert result["figures"] and result["archive"].endswith(".zip")
    folder = next(p for p in tmp_path.rglob("*_printing.zip")).parent
    names = {p.name for p in folder.iterdir()}
    assert {"strut_lattice_printability.json", "strut_lattice_faults.vti",
            "strut_lattice.3mf"} <= names  # fmt: skip
    report = json.loads((folder / "strut_lattice_printability.json").read_text())
    assert not report["printable"]
    with zipfile.ZipFile(next(folder.glob("*_printing.zip"))) as zf:
        assert "strut_lattice.3mf" in zf.namelist()


def test_process_limits_of_ones_own(tmp_path):
    pytest.importorskip("skimage")
    session, key = _lattice_session(tmp_path, THIN | {"strut_radius": 0.25})
    result = _run(session, "printability_process", {
        "source": key, "process": "pbf_lb_m", "voxel_size": 0.05, "min_wall": 0.15,
        "min_strut": 0.6, "part": "beams"})  # fmt: skip
    values = result["values"]
    assert values["walls"] == "passed"  # the struts on the faces, halved: 0.25 mm thick
    assert values["struts"] == "error"  # struts of 0.5 mm, thinner than 0.6 mm
    folder = next(p for p in tmp_path.rglob("*_printing.zip")).parent
    assert (folder / "strut_lattice_beams.3mf").exists()
