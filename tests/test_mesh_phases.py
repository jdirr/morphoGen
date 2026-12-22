"""The phases that are meshed when some are voids: the runs, the commands, the tools of the
interface, the explicit simulations, the surfaces and the cells of the structures ask the
meshers for the same ones; the results for pores of phase 1, for several phases and for
realizations that lack one of theirs; and the fractions of the phases left out of a mesh."""

import argparse
import json
import sys

import numpy as np
import pytest

from morphogen import cli, io, pipeline
from morphogen.config import ConfigError, load_config
from morphogen.domain import Domain
from morphogen.dynamics.model import explicit_mesh
from morphogen.gui import api
from morphogen.gui.tools import ToolJob
from morphogen.interop.blender import phase_surfaces
from morphogen.mesh import conforming_mesh, mirrored_mesh
from morphogen.mesh.conforming import has_mmg
from morphogen.mesh.triangles import plane_mesh
from morphogen.models.base import model_from_config
from morphogen.models.implicit import implicit_phases_of
from morphogen.models.lattice_field import LatticeField
from morphogen.models.tessellation import Tessellation
from morphogen.seeding import derive_seed
from morphogen.structures import effective_material

needs_mmg = pytest.mark.skipif(not has_mmg(), reason="conforming meshes need MMG (pymmg)")

SOLID = {"young": 1.0, "poisson": 0.3}
#: a structure of two phases, symmetric about its mid-planes, and one of three
SURFACE = {"type": "tpms", "surface": "schwarz_p", "cell_size": 1.0, "volume_fraction": 0.3}
GRAINS = {"type": "voronoi", "n_cells": 12, "phase_fractions": [0.3, 0.3, 0.4]}
#: the voids -> the phases asked of the meshers
TWO = {(): "all", (0,): "solid", (1,): "matrix"}
THREE = {(): "all", (0,): [1, 2], (1,): [0, 2], (2,): [0, 1], (0, 1): [2], (0, 2): [1]}


def _realization(model):
    """The first realization of the model in a unit cube, as a run draws it."""
    return model_from_config(model).generate(Domain(size=1.0, periodic=True), derive_seed(1, 0))


def _materials(phases, voids, moduli=None):
    young = moduli or {}
    return {k: "void" if k in voids else {**SOLID, "young": young.get(k, 1.0)} for k in phases}


def _config(model, materials, folder, **mesh):
    return load_config(
        {
            "model": model,
            "domain": {"size": 1.0, "periodic": True},
            "seed": 1,
            "analysis": ["volume_fraction"],
            "mesh": {"size": 0.5, "order": 1, **mesh},
            "homogenization": {
                "method": "fe",
                "materials": materials,
                "boundary_conditions": ["periodic"],
                "properties": ["bulk_modulus"],
            },
            "outputs": {"directory": str(folder), "name": "s"},
        }
    )


def _row(cfg) -> dict:
    return pipeline.read_rows(pipeline.run(cfg) / "results.csv")[0]


# -- one rule ---------------------------------------------------------------------------------


def test_the_phases_to_mesh():
    from morphogen.mesh._phases import phases_to_mesh

    for present, expected in (((0, 1), TWO), ((0, 1, 2), THREE)):
        for voids, phases in expected.items():
            assert phases_to_mesh(present, voids) == phases
            assert phases_to_mesh(np.array(present), {*voids, 7}) == phases  # not of these phases
    assert phases_to_mesh([0, 2], [0]) == [2] and phases_to_mesh([3, 0, 1, 1], [3]) == [0, 1]
    assert phases_to_mesh([1], [0]) == "all"  # the realization lacks its void
    for present in ([0, 1], [1]):
        with pytest.raises(ValueError, match="every phase is a void"):
            phases_to_mesh(present, [0, 1])


class Meshed(Exception):
    """Raised by the meshers of the fixture ``asked``, which mesh nothing."""


@pytest.fixture
def asked(monkeypatch):
    """The phases asked of the meshers of a cell in space."""
    phases_asked = []

    def mesher(micro, *args, phases="all", **options):
        phases_asked.append(phases if isinstance(phases, str) else list(phases))
        raise Meshed

    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] == "morphogen":
            for real in (conforming_mesh, mirrored_mesh):
                if vars(module).get(real.__name__) is real:
                    monkeypatch.setattr(module, real.__name__, mesher)
    return phases_asked


def _run(model, micro, materials, folder):
    pipeline.run(_config(model, materials, folder))


def _command(*words):
    def place(model, micro, materials, folder):
        sample = io.write_json(folder / "sample.json", micro)
        given = [f"{k}=void" if m == "void" else f"{k}=young:1,poisson:0.3"
                 for k, m in materials.items()]  # fmt: skip
        cli.main([*words, str(sample), "--size", "0.5", "--material", *given])

    return place


def _tool(name, **params):
    def place(model, micro, materials, folder):
        session = api.Session(folder)
        key, _ = session.folder()
        session.add(key, "morphology", "sample", micro=micro, model=model,
                    phases={str(k): f"phase {k}" for k in materials})  # fmt: skip
        given = {str(k): m for k, m in materials.items()}
        params_ = {"source": key, "materials": given, **params}
        job = ToolJob({"tool": name, "params": params_}, session)
        job._run()  # synchronously
        error = job.status()["error"]
        raise Meshed if error.startswith("Meshed") else ValueError(error)

    return place


def _explicit(model, micro, materials, folder):
    given = {k: None if m == "void" else m for k, m in materials.items()}
    explicit_mesh(micro, given, mesh="conforming", element_size=0.5)


def _surfaces(model, micro, materials, folder):
    phase_surfaces(micro, [k for k, m in materials.items() if m != "void"])


def _structure(model, micro, materials, folder):
    effective_material(model, materials=materials, cell_size=1.0, method="fe", voxels=2,
                       seed=derive_seed(1, 0))  # fmt: skip


PLACES = {
    "run": _run,
    "homogenize": _command("homogenize"),
    "periodic": _command("periodic"),
    "code-aster": _command("code-aster", "export"),
    "opensg": _command("opensg", "export"),
    "tool abaqus_input": _tool("abaqus_input", mesh="conforming"),
    "tool code_aster_study": _tool("code_aster_study"),
    "tool tensors": _tool("tensors"),
    "tool plate": _tool("plate", cell="space"),
    "tool path": _tool("path"),
    "tool macroscopic_law": _tool("macroscopic_law"),
    "tool platen_compression": _tool("platen_compression"),
    "tool indentation_test": _tool("indentation_test"),
    "tool periodic_element": _tool("periodic_element"),
    "tool radioss_test": _tool("radioss_test", mesh="conforming", run=False),
    "tool band_structure": _tool("band_structure", mesh="conforming"),
    "tool morphology_bifurcation": _tool("morphology_bifurcation", mesh="mirrored"),
    "explicit_mesh": _explicit,
    "phase_surfaces": _surfaces,
    "effective_material": _structure,
}
#: those of the mesh of a level set, that of two phases
LEVEL_SET = ("tool band_structure", "tool morphology_bifurcation")


@pytest.mark.parametrize("name", PLACES)
def test_every_place_asks_for_the_same_phases(name, asked, tmp_path):
    for model, expected in ((SURFACE, TWO), (GRAINS, THREE)):
        micro = _realization(model)
        phases = implicit_phases_of(micro)
        for voids, wanted in expected.items():
            asked.clear()
            args = (model, micro, _materials(phases, voids), tmp_path)
            if model is GRAINS and name in LEVEL_SET:  # refused: the others would be lost
                with pytest.raises(ValueError, match="two phases; this morphology has more"):
                    PLACES[name](*args)
                continue
            with pytest.raises(Meshed):
                PLACES[name](*args)
            assert asked == [wanted], (model["type"], voids)


def _options_of_the_commands(dest: str) -> dict:
    """The option ``dest`` of each command that has it."""
    parser = cli.build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return {name: action for name, command in commands.choices.items()
            for action in command._actions if action.dest == dest}  # fmt: skip


def test_the_commands_offer_the_phases_of_the_configurations():
    options = _options_of_the_commands("mesh_phases")
    assert {"homogenize", "periodic", "code-aster", "opensg", "compress", "indent"} <= set(options)
    for name, option in options.items():
        assert option.default == "auto", name
        assert set(option.choices) == {"auto", "all", "solid", "matrix"}, name
        for phases in option.choices:
            cfg = _config(SURFACE, {0: SOLID, 1: SOLID}, "out", phases=phases)
            assert cfg.mesh.phases == phases
    with pytest.raises(ConfigError, match=r"mesh.phases: .*'solid' \(phase 1 alone\)"):
        _config(SURFACE, {0: SOLID, 1: SOLID}, "out", phases="pores")


# -- what is solved -----------------------------------------------------------------------------


def _homogenize(capsys, sample, materials, *options) -> dict:
    given = [f"{k}=void" if m == "void" else f"{k}=young:{m['young']},poisson:{m['poisson']}"
             for k, m in materials.items()]  # fmt: skip
    code = cli.main(["homogenize", str(sample), "--size", "0.5", "--order", "1", "--bc",
                     "periodic", *options, "--json", "--material", *given])  # fmt: skip
    assert code == 0
    return json.loads(capsys.readouterr().out)


@needs_mmg
def test_the_command_gives_the_result_of_the_run_for_pores_of_phase_1(tmp_path, capsys):
    """The matrix around a spherical pore: the command meshed the pore alone, and answered 0
    without a word."""
    model = {"type": "hardcore_spheres", "number": 1, "radius": 0.24}
    materials = _materials((0, 1), (1,))
    cfg = _config(model, materials, tmp_path)
    row = _row(cfg)
    sample = io.write_json(tmp_path / "sample.json", _realization(model))
    found = _homogenize(capsys, sample, materials, "--property", "bulk_modulus")
    assert found["elements"] == row["mesh_elements"]
    assert found["results"][0]["value"] == row["bulk_modulus.periodic"] > 0.7 / 3 / 0.4


@needs_mmg
@pytest.mark.parametrize(
    ("n_cells", "mesh"), [(12, {"method": "grid"}), (60, {"plane": True})], ids=["space", "plane"]
)
@pytest.mark.parametrize("voids", [(0,), (1,), (0, 1)], ids=str)
def test_a_run_of_three_phases_meshes_those_that_are_not_voids(voids, n_cells, mesh, tmp_path):
    """The result of the mesh of all the phases, whose voids the solver drops: the run meshed
    phase 1 alone, without a word (void 0), or failed (void 1); and the fractions of the
    phases, those left out of the mesh too (in the plane, those of the area meshed: the solid
    fraction of a porous section was 1)."""
    materials = _materials((0, 1, 2), voids, {1: 2.0, 2: 3.0})
    grains = {**GRAINS, "n_cells": n_cells}
    row = _row(_config(grains, materials, tmp_path / "auto", **mesh))
    whole = _row(_config(grains, materials, tmp_path / "all", **mesh, phases="all"))
    assert 0 < row["mesh_elements"] < whole["mesh_elements"]
    assert row["bulk_modulus.periodic"] == pytest.approx(whole["bulk_modulus.periodic"], rel=1e-9)
    assert row["bulk_modulus.periodic"] > 0.05
    fractions = ["volume_fraction", "solid_fraction", *(f"fraction_{k}" for k in range(3))]
    for name in fractions:
        assert row[name] == pytest.approx(whole[name], rel=1e-9), name
    assert row["volume_fraction"] == row["fraction_1"] > 0.1


@needs_mmg
@pytest.mark.parametrize("void", [0, 1])
def test_realizations_that_lack_a_phase(void, tmp_path):
    """The realizations of a polycrystal of three grains, each of one of two phases: those
    without the void are meshed whole, those of the void alone have zero properties."""
    model = {"type": "voronoi", "n_cells": 2, "phase_fractions": [0.5, 0.5]}
    materials = _materials((0, 1), (void,))
    found = {}
    for seed in range(20):
        cfg = _config(model, materials, tmp_path / str(seed))
        cfg.seed = seed
        micro = cfg.model.generate(cfg.domain, derive_seed(seed, 0))
        phases = tuple(implicit_phases_of(micro))
        if phases not in found:
            found[phases] = _row(cfg)["bulk_modulus.periodic"]
        if len(found) == 3:
            break
    solid = 1.0 / (3 * (1 - 2 * 0.3))
    assert found[(1 - void,)] == pytest.approx(solid, rel=1e-9)
    assert found[(void,)] == 0.0
    assert 0.0 < found[(0, 1)] < solid


@needs_mmg
def test_a_phase_whose_cells_are_all_empty():
    """A Laguerre tessellation whose only cell of phase 2 is empty, hidden by the weight of a
    neighbour: its mesh is refused no phase that the structure has."""
    germs = np.random.default_rng(1).random((6, 3))
    germs = np.vstack([germs, [[0.5, 0.5, 0.5], [0.52, 0.5, 0.5]]])
    weights = np.array([0.0] * 6 + [0.12, 0.0])
    micro = Tessellation(Domain(size=1.0, periodic=True), germs, weights,
                         cell_phases=[0, 1, 0, 1, 0, 1, 1, 2])  # fmt: skip
    assert implicit_phases_of(micro) == [0, 1, 2]
    for phases in ([0, 2], "matrix"):
        mesh = conforming_mesh(micro, size=0.5, phases=phases)
        assert set(np.unique(mesh.phase)) == {0} and 0.1 < mesh.phase_fractions()[0] < 0.5
    with pytest.raises(ValueError, match=r"\[3\] are not phases of this structure"):
        conforming_mesh(micro, size=0.5, phases=[0, 3])


@needs_mmg
def test_the_surface_of_the_grains_of_phase_0():
    """Of a polycrystal of two phases: their mesh was refused."""
    model = model_from_config({"type": "voronoi", "n_cells": 6, "phase_fractions": [0.5, 0.5]})
    micro = model.generate(Domain(size=1.0, periodic=False), 1)
    assert implicit_phases_of(micro) == [0, 1]
    found, _ = phase_surfaces(micro, [0], size=0.5)
    fraction = float(np.mean(micro.voxelize(shape=32).data == 0))
    assert list(found) == [0] and found[0].volume() == pytest.approx(fraction, abs=0.02)


@needs_mmg
def test_the_flow_through_the_pores_from_the_command(tmp_path, capsys):
    """In space as in the plane, the pores are meshed for their flow, and are the fluid."""
    sample = io.write_json(tmp_path / "sample.json", _realization(SURFACE))
    materials = _materials((0, 1), (0,))
    found = [_homogenize(capsys, sample, materials, "--property", "hydraulic_permeability",
                         "--mesh-phases", phases)["hydraulic_permeability.periodic"]
             for phases in ("auto", "all")]  # fmt: skip
    assert found[0]["tensor"] == found[1]["tensor"]
    assert found[0]["mean"] > 0.0 and found[0]["porosity"] == pytest.approx(0.7, abs=0.02)


# -- what is left out ---------------------------------------------------------------------------


def _columns():
    germs = np.column_stack([np.random.default_rng(1).random((9, 2)), np.full(9, 0.5)])
    return Tessellation(Domain(size=1.0, periodic=True), germs, None, cell_phases=[0, 1, 2] * 3)


def _map():
    grains = np.arange(36).reshape(6, 6, 1)
    box = Domain(size=(1.0, 1.0, 1.0 / 6.0), periodic=True)
    return LatticeField(box, (grains % 3).astype(np.uint8), labels=grains)


def _shell():
    sphere = {"type": "hardcore_spheres", "number": 1, "radius": 0.24}
    return _realization({"type": "coating", "model": sphere, "thickness": 0.12, "side": "inside",
                         "phase": 2, "core_phase": 2})  # fmt: skip


@needs_mmg
@pytest.mark.parametrize(
    ("structure", "mesher", "options"),
    [
        (_columns, plane_mesh, {}),
        (_columns, conforming_mesh, {}),
        (_map, plane_mesh, {}),
        (_map, conforming_mesh, {}),
        (lambda: _realization(GRAINS), conforming_mesh, {"cells": "box"}),
        (lambda: _realization(GRAINS), conforming_mesh, {"method": "grid"}),
        (_shell, conforming_mesh, {"method": "grid", "background": 0.1}),
    ],
    ids=["plane of columns", "columns", "plane of a map", "map", "cut grains", "grains", "shell"],
)
def test_a_mesh_keeps_the_fractions_of_the_phases_that_it_lacks(structure, mesher, options):
    mesh = mesher(structure(), size=0.5, phases=[0], **options)
    assert np.unique(mesh.phase).tolist() == [0]
    left_out = mesh.metadata["left_out"]
    assert sorted(left_out) == [1, 2] and min(left_out.values()) > 0.004
    own = float(np.abs(mesh.volumes() if hasattr(mesh, "volumes") else mesh.areas()).sum())
    own /= np.prod(mesh.upper - mesh.lower)
    assert mesh.phase_fractions() == pytest.approx({0: own}, rel=1e-12)
    assert own + sum(left_out.values()) == pytest.approx(1.0, abs=1e-6)
