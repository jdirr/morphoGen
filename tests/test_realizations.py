"""The realization ``k`` of a configuration is the same one for the run, for the commands that
draw it (``view``, ``printability``, ``frame-stiffness``) and for the page of the interface; the
configurations that the interface writes keep the seed of the morphology, 0 included, and the
parameters of its model that are None."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import morphogen
from morphogen import cli, parallel, pipeline
from morphogen.config import load_config
from morphogen.gui import api
from morphogen.gui.tools import ToolJob
from morphogen.models.automata import CellularAutomatonModel
from morphogen.models.base import model_from_config
from morphogen.seeding import derive_seed, describe_seed, make_rng

MODEL = {"type": "cellular_automaton", "rule": "conserved", "volume_fraction": 0.4, "steps": 2}
BATCH = {"domain": {"size": 6.0, "periodic": True}, "realizations": 2}
STUDY = {"domain": {"periodic": True}, "voxels": {"voxel_size": 1.0}}
KINDS = {
    "batch": BATCH,
    "ensemble": {**STUDY, "rve": {"sizes": [4.0, 6.0], "realizations": [2, 2], "bootstrap": 2}},
    "windows": {**STUDY, "rve": {"method": "windows", "size": 6.0, "window_sizes": [2.0, 3.0]}},
}


def _configuration(kind: str, folder: Path, seed: int = 0) -> Path:
    data = {"model": MODEL, "seed": seed, "outputs": {"directory": "out"}, **KINDS[kind]}
    path = folder / "configuration.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class Drawn(Exception):
    """Raised by the model in place of a structure: the domain and the seed that it was given."""


def drawn(front_end, *args, method: str = "generate") -> tuple:
    """The lengths of the domain and the seed that a front end gives to the model."""

    def draw(self, domain, seed=None, *args, **options):
        raise Drawn(tuple(domain.lengths.tolist()), make_rng(seed)[1])

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(CellularAutomatonModel, method, draw)
        with pytest.raises(Drawn) as found:
            front_end(*args)
    return found.value.args


def _command(*words):
    return lambda path: cli.main([words[0], str(path), *words[1:]])


def _page(action, **extra):
    """An action of the page, on the form of the batch."""
    form = {"model": MODEL["type"], "params": {k: v for k, v in MODEL.items() if k != "type"},
            "domain": BATCH["domain"], "seed": "0", **extra}  # fmt: skip
    return lambda path: action(form)


#: the front ends, and the method of the model that draws what they show
FRONT_ENDS = {
    "run": (_command("run"), "generate"),
    "view": (_command("view"), "generate"),
    "view --animate": (_command("view", "--animate", "formation.gif"), "evolution"),
    "printability": (_command("printability"), "generate"),
    "frame-stiffness": (_command("frame-stiffness"), "generate"),
    "page": (_page(api.generate, resolution=8), "generate"),
    "page, formation": (_page(api.formation, frames=2), "evolution"),
}


@pytest.mark.parametrize(("kind", "size", "key"), [("batch", 6.0, [0]), ("ensemble", 4.0, [0, 0]),
                                                   ("windows", 6.0, [0])])  # fmt: skip
def test_every_front_end_draws_the_first_realization_of_the_run(
    kind, size, key, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = _configuration(kind, tmp_path)
    for name, (front_end, method) in FRONT_ENDS.items():
        if kind == "batch" or not name.startswith("page"):
            found = drawn(front_end, path, method=method)
            assert found == ((size,) * 3, {"entropy": 0, "spawn_key": key}), name


@pytest.mark.parametrize("kind", ["batch", "ensemble"])
def test_the_realizations_of_a_run_by_their_number(kind, tmp_path, capsys):
    path = _configuration(kind, tmp_path, seed=3)
    cfg = load_config(path)
    items = parallel.items(cfg)
    assert len(items) == (2 if kind == "batch" else 4)
    for item in items:
        run = drawn(parallel.realize, cfg, item, tmp_path)
        assert run[1] == describe_seed(derive_seed(3, *item.key))
        for which in (item, item.index):
            assert drawn(lambda k: cfg.model.generate(*parallel.realization(cfg, k)), which) == run
        for command in ("printability", "frame-stiffness"):
            assert drawn(_command(command, "--realization", str(item.index)), path) == run
    beyond = _command("printability", "--realization", "4")
    if kind == "batch":  # a longer batch
        assert drawn(beyond, path)[1] == describe_seed(derive_seed(3, 4))
    else:
        assert beyond(path) == 2
        assert "the study has 4, numbered from 0" in capsys.readouterr().err


def test_the_only_realization_of_a_study_by_windows(tmp_path):
    cfg = load_config(_configuration("windows", tmp_path))
    with pytest.raises(ValueError, match="realization 1: the study has 1"):
        parallel.realization(cfg, 1)


# -- the seed 0 -----------------------------------------------------------------------------

ELASTIC = {str(k): {"young": 1.0 + k, "poisson": 0.3} for k in range(2)}


def _drawn_by_the_page(session, seed):
    params = {k: v for k, v in MODEL.items() if k != "type"}
    out = api.generate({"model": MODEL["type"], "params": params, "domain": BATCH["domain"],
                        "seed": seed, "resolution": 8}, session)  # fmt: skip
    return session.item(out["item"]["key"], ("morphology",))


@pytest.mark.parametrize("seed", [0, 7])
def test_the_configuration_of_a_simulation_gives_its_morphology_again(seed, tmp_path):
    session = api.Session(tmp_path)
    item = _drawn_by_the_page(session, str(seed))
    request = {"source": item["key"], "method": "fft", "shape": 8, "materials": ELASTIC}
    job = api.SimulationJob(request, session)
    job._run()  # synchronously
    assert job.state == "done", job.error
    cfg = load_config(job.folder / "configuration.yaml")
    assert cfg.seed == seed
    again = cfg.model.generate(*parallel.realization(cfg))
    assert np.array_equal(again.voxelize(shape=6).data, item["micro"].voxelize(shape=6).data)
    assert pipeline.read_rows(job.folder / "results.csv")[0]["seed"] == seed


@pytest.mark.parametrize("tool", ["path", "macroscopic_law", "rve"])
def test_the_tools_that_write_a_configuration_keep_the_seed(tool, tmp_path, monkeypatch):
    """1 for a morphology without a seed (an image, a design)."""
    session = api.Session(tmp_path)
    item = _drawn_by_the_page(session, 7)
    seeds = []

    def load(data, **options):
        seeds.append(data["seed"])
        raise ValueError("read")

    monkeypatch.setattr("morphogen.config.load_config", load)
    for item["seed"] in (0, 7, None):
        job = ToolJob({"tool": tool, "params": {"source": item["key"]}}, session)
        job._run()
        assert job.status()["error"] == "ValueError: read"
    assert seeds == [0, 7, 1]


# -- the parameters that are None -----------------------------------------------------------


def test_the_page_keeps_the_none_of_a_morphology(tmp_path):
    """A structure drawn with a parameter set to None, where the default is something else, is
    simulated as it is; the blank fields of the form have their defaults."""
    session = api.Session(tmp_path)
    params = {"intensity": 0.2, "volume_fraction": None, "edges": "", "grain_intensity": None}
    out = api.generate({"model": "box_aggregates", "params": params, "domain": {"size": 6.0},
                        "seed": 1, "resolution": 8}, session)  # fmt: skip
    item = session.item(out["item"]["key"], ("morphology",))
    assert item["model"]["volume_fraction"] is None and item["model"]["grain_intensity"] == 10.0
    job = api.SimulationJob({"source": item["key"], "method": "fft", "shape": 8,
                             "materials": ELASTIC}, session)  # fmt: skip
    text = yaml.safe_dump(api.simulation_config(job.request, tmp_path))
    assert model_from_config(yaml.safe_load(text)["model"]) == item["micro"].model
    assert api._model_config(
        {"model": "wire_rope", "params": {"core": "", "lay_length": None}}
    ) == {"type": "wire_rope"}


# -- the seed 0, in the sources -------------------------------------------------------------


def test_no_seed_is_tested_for_its_truth():
    """``seed or 1`` takes the seed 0 for none: ``is None`` tells them apart."""
    asked = re.compile(
        r"""seed(["'][])])?\s+or\s+(\d|None|["'(])|\bif (not )?[\w.]*seed( else |:)"""
    )
    found = [
        f"{path.name}:{k}: {line.strip()}"
        for path in Path(morphogen.__file__).parent.rglob("*.py")
        for k, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "seed" in line and asked.search(line)
    ]
    assert asked.search('int(source.get("seed") or 1)') and not found


def test_the_model_of_these_tests_depends_on_its_seed():
    model = model_from_config(MODEL)
    domain = api.Domain(size=6.0)
    images = [
        model.generate(domain, derive_seed(seed, 0)).voxelize(shape=6).data for seed in (0, 1)
    ]
    assert not np.array_equal(*images)
