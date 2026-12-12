"""The tab Lattices of the interface: the tools *Lattice structure* (its load cases, its
solvers, the optimization of its radii), *Rough struts*, *Struts as built* and *Beams
against solid*."""

import pytest

from morphogen.gui import api
from morphogen.gui.tools import TABS, TOOLS, ToolJob, catalog
from morphogen.lattices.run import load_lattice_config, run_lattice

BEAM = {"cells": [6, 1, 2], "cell_size": [5.0], "families": ["bcc", "cubic"],
        "radius": [0.4, 0.3], "case": "bending", "force": 100.0,
        "homogenization": False}  # fmt: skip


def _run(session, name, params):
    job = ToolJob({"tool": name, "params": params}, session)
    job._run()
    status = job.status()
    assert status["state"] == "done", status.get("error")
    return status["result"]


def test_the_tab():
    catalog()
    assert TABS["lattices"]["section"] == "simulate"
    for name in ("lattice_structure", "rough_struts", "struts_as_built", "beams_against_solid"):
        assert TOOLS[name].tab == "lattices"


def test_a_beam_in_three_point_bending(tmp_path):
    """The structure, its supports, the figure of its stresses, its struts for ParaView
    (not a mesh of the 3D view) and its configuration, which runs again the same."""
    session = api.Session(tmp_path)
    out = _run(session, "lattice_structure", BEAM)
    values = out["values"]
    assert values["cells"] == 12 and values["struts"] > 0
    assert values["compliance"] > 0 and values["largest von Mises stress"] > 0
    supports = next(t for t in out["tables"] if t["title"].startswith("the reactions"))
    assert supports["count"] == 2  # the pin and the roller
    assert [f["title"].split(",")[0] for f in out["figures"]] == ["the deformed struts"]
    names = {f["name"] for f in out["files"]}
    assert {"results_struts.vtu", "structure.json", "lattice.json", "lattice.yaml"} <= names
    assert out["view3d"] is False
    folder = tmp_path / out["key"]
    cfg = load_lattice_config(folder / "lattice.yaml", base_dir=tmp_path / "again")
    summary, _ = run_lattice(cfg)
    assert summary["analysis"]["compliance"] == pytest.approx(values["compliance"], rel=1e-10)


def test_the_radii_optimized_and_the_periodic_cell(tmp_path):
    session = api.Session(tmp_path)
    params = {**BEAM, "optimize": True, "parameterization": "family", "maxiter": 6,
              "homogenization": True}  # fmt: skip
    out = _run(session, "lattice_structure", params)
    values = out["values"]
    assert values["optimized compliance"] < values["compliance"]
    assert values["optimized relative density"] <= values["relative density (first order)"] * (
        1 + 1e-3
    )
    assert values["variables"] == 2
    assert values["E1 of the periodic cell"] > 0
    titles = [t["title"] for t in out["tables"]]
    assert any(t.startswith("the optimization") for t in titles)
    assert any(t.startswith("stiffness C_ij of the periodic cell") for t in titles)
    assert len(out["figures"]) == 3


def test_the_decomposition_by_a_surrogate_and_the_load_cases(tmp_path):
    """The decomposition, its cells by a surrogate, against the direct solution; a
    cantilever and compression; conditions of one's own are needed when chosen."""
    session = api.Session(tmp_path)
    params = {**BEAM, "cells": [3, 2, 2], "case": "cantilever"}
    direct = _run(session, "lattice_structure", params)["values"]["compliance"]
    cells = _run(session, "lattice_structure", {**params, "solver": "decomposition",
                                                 "surrogate": True})  # fmt: skip
    assert cells["values"]["compliance"] == pytest.approx(direct, rel=2e-2)
    compression = _run(session, "lattice_structure", {**params, "case": "compression"})
    assert compression["values"]["compliance"] > 0
    job = ToolJob({"tool": "lattice_structure", "params": {**params, "case": "custom"}}, session)
    job._run()
    assert job.status()["state"] == "error" and "conditions" in job.status()["error"]


def test_rough_struts_and_beams_against_solid(tmp_path):
    session = api.Session(tmp_path)
    out = _run(session, "rough_struts", {"families": ["bcc"], "radius": 0.12, "sq": 0.02,
                                          "seeds": 2, "shape": 24})  # fmt: skip
    values = out["values"]
    assert values["E1 rough / smooth"] < 1.0
    assert values["relative density (rough, mean)"] == pytest.approx(
        values["relative density (smooth)"], rel=0.15
    )
    assert out["tables"][0]["count"] == 3 and len(out["figures"]) == 1
    out = _run(session, "beams_against_solid", {"families": ["cubic"], "radii": [0.1],
                                                 "shape": 24})  # fmt: skip
    assert out["tables"][0]["count"] == 1
    assert out["values"]["closest on average"] in ("none", "penalized", "rigid")
    job = ToolJob({"tool": "beams_against_solid", "params": {"radii": [0.6]}}, session)
    job._run()
    assert job.status()["state"] == "error" and "radii" in job.status()["error"]


def test_struts_as_built(tmp_path):
    session = api.Session(tmp_path)
    params = {"diameter": 0.3, "angles": [0.0, 90.0], "seeds": 1, "voxel": 0.015, "length": 2.0}
    out = _run(session, "struts_as_built", params)
    rows = out["tables"][0]
    assert rows["count"] == 2 and len(out["figures"]) == 1
    values = out["values"]
    for angle in ("0", "90"):
        assert values[f"mechanical / caliper at {angle}°"] < 1.0
    assert values["mechanical diameter at 0°"] > values["mechanical diameter at 90°"]
    # lying, the dross deepens the struts in their vertical plane
    assert values["bending, vertical / horizontal at 0°"] > 1.02
    job = ToolJob({"tool": "struts_as_built", "params": {"voxel": 0.1}}, session)
    job._run()
    assert job.status()["state"] == "error" and "voxel" in job.status()["error"]
