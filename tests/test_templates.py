"""Every template runs to its end by its command, at a small size.

The tests of the configurations load all the templates; these run them, as a reader of the
gallery does first. They take most of an hour of one core: the workflow Programs runs them
every week (``.github/workflows/programs.yml``), and ``MORPHOGEN_TEMPLATES=1 python -m pytest
-n auto --dist worksteal tests/test_templates.py`` does by hand.
"""

import os

import numpy as np
import pytest
import yaml

from morphogen import cli
from morphogen.cli.catalog import read_templates
from morphogen.config import FILE_KINDS, file_kind
from morphogen.homogenization.paths import LoadingPath

pytestmark = pytest.mark.skipif(
    not os.environ.get("MORPHOGEN_TEMPLATES"), reason="every week (MORPHOGEN_TEMPLATES=1)"
)

TEMPLATES = read_templates()

#: Voxels along the domain, and the most of the other numbers that make a run long, where a
#: template has them: (section, key, value)
SIDE = 16
STEPS = 3
LEAST = [
    (None, "realizations", 1),
    (None, "jobs", 1),
    ("mesh", "order", 1),
    ("homogenization", "steps", STEPS),
    ("homogenization", "cycles", STEPS),
    ("optimization", "iterations", 2),
    ("optimization", "maxiter", 2),
    ("optimization", "evaluations", 2),
    ("fracture_design", "iterations", 2),
    ("fracture_design", "batch", 1),
    ("cellular", "iterations", 1),
    ("cellular", "candidates", 2),
]


def start(path: dict) -> dict:
    """The first steps of a loading path of more than ten: as small as the template has them,
    since the solvers may not converge along the whole path in fewer."""
    whole = LoadingPath.from_spec(path)
    ends = whole.schedule()
    if len(ends) <= 10:
        return path
    n = min(whole.increments[0], STEPS)
    values, temperature = whole.at(ends[n - 1])
    return LoadingPath(
        (whole.times[0], ends[n - 1]),
        (whole.values[0], values),
        whole.controls,
        (0.0, temperature),
        (n,),
    ).to_dict()


def nearly_incompressible(materials) -> bool:
    phases = materials.values() if isinstance(materials, dict) else ()
    return any(isinstance(m, dict) and m.get("poisson", 0.0) > 0.45 for m in phases)


def small(data: dict) -> dict:
    """The configuration of a template with few voxels, one realization and few steps."""
    study = data.get("rve")
    voxels = data.get("voxels") or {}
    if "shape" in voxels:
        shape = voxels["shape"]
        sides = [shape] if isinstance(shape, int) else shape
        ratio = min(1.0, SIDE / max(sides))
        sides = [n if n == 1 else max(4, round(n * ratio)) for n in sides]
        voxels["shape"] = sides[0] if isinstance(shape, int) else sides
    elif "voxel_size" in voxels:
        if study is None:
            edge = np.prod(np.broadcast_to(data["domain"]["size"], 3)) ** (1 / 3)
        elif "window_sizes" in study:  # (four voxels in the least of the windows)
            edge = min(study["window_sizes"]) * SIDE / 4
        else:
            edge = max(study["sizes"])
        # (the wires and the struts of a structure that is only drawn need more voxels; of an odd
        # number, some lie on the planes of symmetry of a cell)
        side = SIDE if study or "homogenization" in data else 3 * SIDE
        voxels["voxel_size"] = max(voxels["voxel_size"], float(edge) / (side - 1))
    if study and "realizations" in study:
        study["realizations"] = 3
    section = data.get("homogenization")
    section = section if isinstance(section, dict) else {}
    for name, key, value in LEAST:
        where = data if name is None else data.get(name)
        if not isinstance(where, dict) or not isinstance(where.get(key), int):
            continue
        if key == "order" and nearly_incompressible(section.get("materials")):
            continue  # (tetrahedra of 4 nodes lock)
        where[key] = min(where[key], value)
    if "applied_fields" in section:
        section["applied_fields"] = section["applied_fields"][:1]
    paths = section.get("paths")
    if isinstance(paths, dict) and study is None:  # (a study names times of its paths)
        paths.update({name: start(path) for name, path in paths.items()})
    if "fracture_design" in data:
        design = data["fracture_design"]
        design["path"]["steps"] = 5
        design["certify"] = {"realizations": 1, "steps": 5, "sweeps": 1}
    return data


@pytest.mark.parametrize("name", TEMPLATES)
def test_template(name, tmp_path, monkeypatch, capsys):
    data = yaml.safe_load(TEMPLATES[name])
    monkeypatch.chdir(tmp_path)  # (relative paths of outputs that a template gives)
    (tmp_path / "small.yaml").write_text(yaml.safe_dump(small(data)), encoding="utf-8")
    command = FILE_KINDS[file_kind(data)][1]
    assert cli.main([command, "small.yaml", "-o", "out"]) == 0, capsys.readouterr().err
    assert any(path.is_file() for path in (tmp_path / "out").rglob("*"))
