"""The tools of the tab Behaviours of the interface: the catalogue of the bricks, a
behaviour of bricks from each of its sources with its responses to tests, its
identification on curves (data files, columns pasted, demonstrations), and the
behaviours it keeps in the workspace, taken by the material points, the loading paths of
morphologies and the comparisons of curves."""

import json

import pytest

from morphogen.behaviours import Behaviour, bricks
from morphogen.domain import Domain
from morphogen.gui import api, tools
from morphogen.gui.tools import ToolJob
from morphogen.gui.tools import behaviours as tab
from morphogen.models.base import model_from_config
from morphogen.seeding import derive_seed


def _run(session, name, params):
    job = ToolJob({"tool": name, "params": params}, session)
    job._run()  # synchronously
    status = job.status()
    assert status["state"] == "done", status.get("error")
    return status["result"]


def _error(session, name, params) -> str:
    try:
        job = ToolJob({"tool": name, "params": params}, session)
    except ValueError as exc:  # the errors of the form
        return str(exc)
    job._run()
    assert job.status()["state"] == "error"
    return job.status()["error"]


def test_the_tab_and_its_menus():
    catalog = tools.catalog()
    found = next(t for t in catalog["tabs"] if t["name"] == "behaviours")
    assert found["section"] == "behaviours" and found["title"] == "Behaviours"
    menus = {h: [t.name for t in group] for h, group in tools.menus("behaviours")}
    assert menus == {"Assemble": ["brick_catalogue", "brick_law"], "Identify": ["brick_identify"]}
    # the moves of the search offered are those of the search
    from morphogen.behaviours.calibration import MOVES

    assert [m for m, _ in tab.MOVES] == list(MOVES)


def test_the_catalogue_lists_every_brick(tmp_path):
    session = api.Session(tmp_path)
    result = _run(session, "brick_catalogue", {"kind": "all"})
    rows = result["tables"][0]["rows"]
    names = {(r[0], r[1]) for r in rows}
    tables = {"criterion": bricks.CRITERIA, "flow": bricks.FLOWS,
              "isotropic": bricks.ISOTROPIC, "kinematic": bricks.KINEMATIC}  # fmt: skip
    for kind, table in tables.items():
        assert {(kind, k) for k in table} <= names
    assert ("other", "slider(sy)") in names and ("other", "kelvin") in names
    assert all(r[4] for r in rows)  # each says what it does
    zmat = {(r[0], r[1]): r[5] for r in rows}  # and its keyword in Z-mat
    assert zmat[("flow", "garofalo")] == "*flow hyperbolic"
    assert zmat[("elasticity", "shearbulk")] == "**elasticity isotropic (G, K)"
    assert zmat[("kinematic", "ohno_wang")] == "-"
    flows = _run(session, "brick_catalogue", {"kind": "flow"})
    assert flows["values"]["bricks"] == len(bricks.FLOWS)


def test_a_behaviour_from_each_source(tmp_path):
    """A preset, its bricks written out, its material file of Z-mat and the behaviour it
    left in the workspace are the same behaviour; each run keeps its behaviour (B) with
    the curves of its tests, its bricks, its drawing and its files."""
    session = api.Session(tmp_path)
    tests = {"tests": ["tension", "cyclic", "creep", "relaxation"], "duration": 100.0}
    first = _run(session, "brick_law", {"source": "preset", "preset": "chaboche", **tests})
    values = first["values"]
    assert values["assembly"] == "elastic + mechanism(R0, voce, armstrong_frederick, norton)"
    assert values["parameters"] == 9 and values["rate-dependent"] == "yes"
    assert values["E (instantaneous)"] == pytest.approx(200e3)
    assert [f["title"] for f in first["figures"]] == [
        "the bricks as a rheological network",
        "responses to the tests",
    ]
    (item,) = first["items"]
    kept = session.item(item["key"], ("behaviour",))
    assert kept["title"] == "#1 bricks: chaboche" and kept["tool"] == "brick_law"
    assert kept["info"]["behaviour"] == "behaviour of bricks" and kept["info"]["R0"] == 200
    assert "curves" in session.public(kept)["traits"]
    folder = tmp_path / item["key"]
    names = {p.name for p in folder.iterdir()}
    assert {"law.yaml", "law.mat", "network.svg", "parameters.csv", "README.md"} <= names
    assert len([n for n in names if n.startswith("curves_")]) == 4
    law = tab.preset("chaboche")
    reference = law.parameters()
    for params in (
        {"source": "bricks", "config": tab.BRICKS_EXAMPLE},
        {"source": "zmat", "zmat": tab.ZMAT_BRICKS_EXAMPLE},
        {"source": "zmat", "zmat": (folder / "law.mat").read_text(encoding="utf-8")},
        {"source": "workspace", "kept": item["key"]},
    ):
        again = _run(session, "brick_law", {**params, **tests})
        material = session.item(again["items"][0]["key"], ("behaviour",))["material"]
        got = Behaviour.from_config(material["bricks"])
        assert got.parameters() == pytest.approx(reference), params["source"]
        for key, value in values.items():
            if key.endswith("stress 11") or key.endswith("strain 11"):
                assert again["values"][key] == pytest.approx(value, rel=1e-9), key
    # a formula, named; its Poisson's ratio
    maxwell = _run(session, "brick_law", {"source": "formula", "formula": "spring(3e3) - "
                                          "dashpot(3e5)", "poisson": 0.4, "name": "resin",
                                          "tests": ["relaxation"], "duration": 1e3})  # fmt: skip
    kept = session.item(maxwell["items"][0]["key"], ("behaviour",))
    assert kept["title"].endswith("bricks: resin")
    assert maxwell["values"]["ν (instantaneous)"] == pytest.approx(0.4)
    assert maxwell["values"]["assembly"] == "elastic + dashpot"
    # a relaxation of Maxwell: the stress falls as exp(-t / tau), tau = 100 s, from 30 to
    # 30 exp(-10) after 1000 s (within 1e-4 of the start: the steps of an implicit scheme)
    relaxed = maxwell["values"]["relaxation at 0.01: final stress 11"]
    assert relaxed == pytest.approx(3e3 * 0.01 * 2.718281828 ** (-10), abs=3e-3)


def test_errors_of_the_behaviours(tmp_path):
    session = api.Session(tmp_path)
    assert "formula" in _error(session, "brick_law", {"source": "formula", "formula": "spring("})
    assert "bricks" in _error(session, "brick_law", {"source": "bricks", "config": "["})
    assert "required" in _error(session, "brick_law", {"source": "workspace"})
    point = _run(session, "brick_catalogue", {})  # a result, not a behaviour
    assert "behaviour" in _error(session, "brick_law", {"source": "workspace",
                                                        "kept": point["key"]})  # fmt: skip
    message = _error(session, "brick_identify", {"data": "files", "files": "nowhere.csv"})
    assert "not found" in message
    assert "one per line" in _error(session, "brick_identify", {"data": "files"})
    with pytest.raises(ValueError, match="preset"):
        tab.preset("nothing")


def test_the_parameters_of_a_behaviour_identified(tmp_path):
    """The parameters of an assembly fitted on the synthetic tests of a preset: those of
    the preset come back, whether the tests come from the demonstration, from data files
    or from columns pasted."""
    session = api.Session(tmp_path)
    fit = {"mode": "fit", "source": "preset", "preset": "voce", "free": "R0, Q1, b1"}
    demo = _run(session, "brick_identify", {"data": "demo", "demo": "voce", "noise": 0.0, **fit})
    table = {r[0]: r[2] for r in demo["tables"][0]["rows"]}
    assert table == pytest.approx({"R0": 250.0, "Q1": 150.0, "b1": 15.0}, rel=1e-4)
    assert demo["values"]["relative error"] < 1e-6
    kept = session.item(demo["items"][0]["key"], ("behaviour",))
    assert kept["info"]["bricks"] == "elastic + mechanism(R0, voce)"
    folder = tmp_path / demo["items"][0]["key"]
    summary = json.loads((folder / "identification.json").read_text(encoding="utf-8"))
    assert summary["values"]["R0"] == pytest.approx(250.0, rel=1e-4)
    data = sorted(folder.glob("data_*.csv"))
    assert len(data) == 2
    # the same tests read back from the files written, and from the columns of one
    files = _run(session, "brick_identify", {"data": "files", "files": "\n".join(
        str(p) for p in data), "kind": "auto", **fit})  # fmt: skip
    found = {r[0]: r[2] for r in files["tables"][0]["rows"]}
    assert found == pytest.approx({"R0": 250.0, "Q1": 150.0, "b1": 15.0}, rel=1e-3)
    pasted = _run(session, "brick_identify", {"data": "pasted", "pasted": data[0].read_text(
        encoding="utf-8"), **fit})  # fmt: skip
    assert pasted["values"]["tests"] == 1 and pasted["values"]["relative error"] < 1e-3


@pytest.mark.slow
def test_the_bricks_discovered(tmp_path):
    """The search of the bricks finds the assembly of the preset whose tests it is given,
    and keeps it in the workspace."""
    session = api.Session(tmp_path)
    result = _run(session, "brick_identify", {"data": "demo", "demo": "voce", "mode": "discover"})
    assert result["values"]["assembly"] == "elastic + mechanism(R0, voce)"
    assert result["values"]["relative error"] < 0.02
    assert result["values"]["relative error of the elastic start"] > 0.2
    search = next(t for t in result["tables"] if t["title"] == "the assemblies tried")
    assert search["count"] == result["values"]["assemblies tried"] >= 3
    kept = session.item(result["items"][0]["key"], ("behaviour",))
    assert kept["title"].endswith("elastic + mechanism(R0, voce) (identified)")


def test_a_behaviour_of_bricks_in_the_other_tools(tmp_path):
    """A behaviour of bricks of the workspace runs a material point (the response of its
    tension), the loading path of a morphology (as the behaviour of a phase) and its
    curves are compared with those of other runs."""
    session = api.Session(tmp_path)
    law = _run(session, "brick_law", {"source": "preset", "preset": "voce", "tests": ["tension"],
                                      "strain": 0.01})  # fmt: skip
    key = law["items"][0]["key"]
    point = _run(session, "point", {"loading": "tension", "amplitude": 0.01, "increments": 10,
                                    "behaviour": "workspace", "kept": key})  # fmt: skip
    final = law["values"]["tension 0.01 at 0.001/s: final stress 11"]
    assert point["values"]["S11"] == pytest.approx(final, rel=1e-8)
    model = model_from_config({"type": "boolean_spheres", "radius": 0.6, "volume_fraction": 0.2})
    micro = model.generate(Domain(size=4.0, periodic=True), derive_seed(7, 0))
    morph, _ = session.folder()
    session.add(morph, "morphology", "spheres", micro=micro, seed=7, model=model.to_config(),
                domain={"size": 4.0, "periodic": True},
                phases={"0": "matrix", "1": "spheres"})  # fmt: skip
    path = _run(session, "path", {"source": morph, "method": "fft", "voxels": 8,
                                  "integration": "full", "increments": 3, "amplitude": 0.01,
                                  "video": False, "phase": 0, "behaviour": "workspace",
                                  "kept": key, "materials": {
                                      "0": {"young": 200e3, "poisson": 0.3},
                                      "1": {"young": 400e3, "poisson": 0.3}}})  # fmt: skip
    assert path["values"]["p"] > 0 and path["values"]["S11"] > final
    curves = _run(session, "compare_curves", {"runs": [key, point["key"]]})
    assert curves["tables"][0]["count"] == 2
