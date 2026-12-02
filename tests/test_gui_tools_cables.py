"""The tab Cables of the interface and the mechanics of strands in the runs: the tool
*Strand mechanics* on given layers and on a strand of the workspace, the section
``strand_mechanics`` of a configuration and its errors."""

import json

import pytest

import morphogen as mg
from morphogen import pipeline
from morphogen.config import ConfigError, load_config
from morphogen.gui import api
from morphogen.gui.tools import TABS, TOOLS, ToolJob, catalog

UTTING_JONES = [{"wires": 1, "radius": 2.675},
                {"wires": 6, "radius": 2.59, "lay_length": 228.44}]  # fmt: skip


def _run(session, name, params):
    job = ToolJob({"tool": name, "params": params}, session)
    job._run()
    status = job.status()
    assert status["state"] == "done", status.get("error")
    return status["result"]


def test_the_tab():
    catalog()  # the tools are loaded with the catalog
    assert TABS["cables"]["section"] == "simulate"
    assert "strand_mechanics" in TOOLS


def test_strand_mechanics_of_given_layers(tmp_path):
    """The strand of Utting & Jones without friction: its stiffness against the thin rods
    and Papailiou's least bending stiffness, the tables and the figure."""
    session = api.Session(tmp_path)
    out = _run(session, "strand_mechanics", {"layers": UTTING_JONES, "young": 210000.0,
                                              "poisson": 0.3, "friction": 0.0,
                                              "tension": 1e-4})  # fmt: skip
    values = out["values"]
    assert values["wires"] == 7
    assert values["tension stiffness / thin rods"] == pytest.approx(1.0, abs=0.01)
    assert values["torsion stiffness / thin rods"] == pytest.approx(1.0, abs=0.02)
    assert values["bending stiffness / E I min"] == pytest.approx(1.0, abs=0.01)
    assert [t["title"].split(":")[0] for t in out["tables"]][:1] == ["tangent stiffness"]
    assert len(out["figures"]) == 1


def test_strand_mechanics_of_a_morphology(tmp_path):
    """A strand of the workspace bent under tension with friction: the curve of its
    bending; a rope is refused."""
    session = api.Session(tmp_path)
    model = mg.models.Strand(layers=UTTING_JONES)
    domain = mg.Domain(size=(17.0, 17.0, model.cell_length()), periodic=True)
    key, _ = session.folder()
    session.add(key, "morphology", "U&J", micro=model.generate(domain),
                model=model.to_config())  # fmt: skip
    out = _run(session, "strand_mechanics", {"source": key, "young": 210000.0, "poisson": 0.3,
                                              "friction": 0.2, "tension": 1e-3, "bending": True,
                                              "curvature": 1e-4, "steps": 2,
                                              "cycle": False})  # fmt: skip
    bending = next(t for t in out["tables"] if t["title"].startswith("the bending"))
    assert bending["count"] == 3
    assert out["values"]["contact elements sliding at the end"] > 0
    rope = mg.models.WireRope()
    key, _ = session.folder()
    session.add(
        key,
        "morphology",
        "rope",
        micro=rope.generate(mg.Domain(size=(10.0, 10.0, rope.cell_length()), periodic=True)),
        model=rope.to_config(),
    )
    job = ToolJob({"tool": "strand_mechanics", "params": {"source": key}}, session)
    job._run()
    assert job.status()["state"] == "error" and "rope" in job.status()["error"]


def _config(tmp_path, **mechanics):
    return {
        "model": {"type": "strand", "layers": UTTING_JONES},
        "domain": {"size": [17.0, 17.0, 38.0733], "periodic": True},
        "outputs": {"directory": str(tmp_path / "out"), "name": "uj"},
        "strand_mechanics": {"materials": {"young": 210000.0, "poisson": 0.3}, **mechanics},
    }


def test_strand_mechanics_in_a_run(tmp_path):
    """The section ``strand_mechanics`` of a run: the columns ``strand.*`` of its results
    and its report, the materials by phase; its errors."""
    cfg = load_config(
        _config(
            tmp_path, materials={1: {"young": 210000.0}, 2: {"young": 210000.0, "poisson": 0.3}}
        )
    )
    assert cfg.strand_mechanics["materials"][1] == {"young": 210000.0, "poisson": 0.3}
    outdir = pipeline.run(cfg)
    report = json.loads((outdir / "uj_0000_strand.json").read_text(encoding="utf-8"))
    entries = report["entries"]
    assert entries["axial_stiffness"] == pytest.approx(entries["thin_rod_axial_stiffness"],
                                                       rel=0.01)  # fmt: skip
    assert len(report["tangent"]["values"]) == 4
    header = (outdir / "results.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "strand.axial_stiffness" in header and "strand.bending_least" in header
    with pytest.raises(ConfigError, match="phase"):
        load_config(_config(tmp_path, materials={1: {"young": 210000.0}}))
    with pytest.raises(ConfigError, match="model 'strand'"):
        load_config({**_config(tmp_path), "model": {"type": "wire_rope"}})
    with pytest.raises(ConfigError, match="tension"):
        load_config(_config(tmp_path, tension=0.5))
    with pytest.raises(ConfigError, match="curvature"):
        load_config(_config(tmp_path, bending={"steps": 3}))
