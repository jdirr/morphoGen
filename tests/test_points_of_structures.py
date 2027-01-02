"""Loads and masses away from the faces that bear them (morphogen.structures.connections), on meshes
made without gmsh: each acts at its own point, a part gives way under them as with a stiff arm in
their place, and the files of the other codes name each one."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
from scipy.spatial.transform import Rotation

from helpers import brick_part
from morphogen.structures import (
    EffectiveMaterial,
    StructuralProblem,
    buckling_factors,
    displacement,
    fixed,
    force,
    gravity,
    mass,
    natural_modes,
    pressure,
)
from morphogen.structures.buckling import _turnings, geometric_stiffness
from morphogen.structures.connections import connect
from morphogen.structures.exports import write_calculix, write_code_aster
from morphogen.structures.problem import mass_matrix

YOUNG, DENSITY = 70e3, 2.7e-9
ALUMINIUM = EffectiveMaterial.isotropic(YOUNG, 0.3, density=DENSITY)
FOOT, END = {"plane": {"z": "min"}}, {"plane": {"z": "max"}}


def test_loads_that_share_a_name_act_each_at_its_point():
    """Loads without a name, given one after the other to one problem or both at once: what each
    gives in a problem of its own."""
    column = brick_part((1.0, 1.5, 12.0), (1, 2, 6))
    near, far = (force(END, [0, 0, -10.0], at=[0.5, 0.75, 12.0 + rise]) for rise in (-3.0, 6.0))
    side = force({"plane": {"y": "max"}}, [1.0, 0, 0], at=[0.5, 4.0, 6.0])

    def alone(*loads):
        return StructuralProblem(column, ALUMINIUM, [fixed(FOOT), *loads])

    one = alone()
    for load in (near, far, side):
        np.testing.assert_allclose(one.condition_loads(load), alone(load).condition_loads(load),
                                   atol=1e-12)  # fmt: skip
    told = []
    for loads in ([near], [far], [near, far]):
        told.append(buckling_factors(one, 1, loads=loads).critical)
        exact = buckling_factors(alone(*loads), 1).critical
        assert told[-1] == pytest.approx(exact, rel=1e-7)
    assert told[1] < 0.7 * told[0]  # (the points differ enough to tell them apart)


def test_the_turning_of_a_point_joined_to_any_faces():
    """Faces turned as a rigid body by small rotations: the work of a force at the point, its
    linear connection and the term of the buckling together, is that of the exact rotation to the
    second order."""
    rng = np.random.default_rng(1)
    at = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
    shapes = np.column_stack([1.0 - at.sum(axis=1), at])
    for case in range(20):
        nodes = rng.normal(size=(30, 3)) * rng.uniform(0.1, 3.0, 3) + 5.0 * rng.normal(size=3)
        if case % 2:  # all the faces in one plane
            nodes[:, 2] = 1.0
            nodes = nodes @ Rotation.random(random_state=case).as_matrix()
        faces = np.array([rng.choice(30, 3, replace=False) for _ in range(12)])
        a, b, c = (nodes[faces[:, k]] for k in range(3))
        areas = np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1)[:, None] / 6, 3, axis=1)
        point, load = 10.0 * rng.normal(size=3), rng.normal(size=3)
        link = connect(nodes, faces, shapes, areas, point)
        problem = SimpleNamespace(connection=lambda c, link=link: link, carried=lambda: [])
        ((_, s),) = _turnings(problem, [SimpleNamespace(kind="force", at=1, value=load)])
        turn, arm = 1e-3 * rng.normal(size=3), point - link.centre
        missed = 0.0
        for v in (turn, -turn):  # (the odd orders go)
            by = Rotation.from_rotvec(v).as_matrix() - np.eye(3)
            missed += 0.5 * load @ (link.motion((nodes - link.centre) @ by.T) - by @ arm)
        scale = np.linalg.norm(load) * np.linalg.norm(arm) * (turn @ turn)
        assert 0.5 * turn @ s @ turn == pytest.approx(missed, abs=1e-4 * scale)


@pytest.mark.parametrize("arm", [10.0, 40.0])
def test_a_plate_gives_way_sideways_under_a_load_beyond_its_end(arm):
    """A strip clamped at its foot, a force in its plane and across its axis, beyond its end:
    lateral buckling, as with the same elements and a stiff block in the place of the arm. A mass
    there under gravity does the same."""
    deep, thick, long = 6.0, 1.0, 40.0
    soft = EffectiveMaterial.isotropic(1000.0, 0.0, density=1e-9)
    stiff = EffectiveMaterial.isotropic(1e6, 0.0, density=1e-9)
    strip = brick_part((deep, thick, long), (3, 1, 10))
    at = [deep / 2, thick / 2, long + arm]
    longer = brick_part((deep, thick, long + arm), (3, 1, 10 + int(arm / 4)),
                        phase=lambda c: c[:, 2] > long)  # fmt: skip
    block = StructuralProblem(longer, [soft, stiff], [fixed(FOOT), force(END, [1.0, 0, 0])])
    exact = np.abs(buckling_factors(block, 2).factors).min()
    for loads in ([force(END, [1.0, 0, 0], at=at)], [mass(END, 1e-3, at), gravity([1e3, 0, 0])]):
        problem = StructuralProblem(strip, soft, [fixed(FOOT), *loads])
        found = np.abs(buckling_factors(problem, 2).factors).min()
        assert found == pytest.approx(exact, rel=2e-2)


@pytest.mark.parametrize("size, cells, weight", [((5, 5, 150), (1, 1, 7), 1e-5),
                                                 ((3, 3, 300), (1, 1, 40), 1e-6),
                                                 ((60, 1, 30), (6, 1, 4), 1e-5)])  # fmt: skip
def test_the_modes_of_slender_parts_that_carry_a_mass(size, cells, weight):
    """Against the dense eigenvalue problem of the same matrices, turned round: the lowest modes
    are its largest eigenvalues, found a hundred times closer (the highest mode of the longest
    bar is 2e5 times the first one, whose square would keep six digits)."""
    part = brick_part(size, cells)
    at = [size[0] / 2, size[1] / 2 + 20, size[2]]
    problem = StructuralProblem(part, ALUMINIUM, [fixed(FOOT), mass(END, weight, at)])
    free = np.flatnonzero(np.isnan(problem.prescribed()[0]))
    k = problem.stiffness()[free][:, free].toarray()
    m = np.kron(mass_matrix(part.mesh, DENSITY).toarray(), np.eye(3))
    (_, link), = problem.carried()  # fmt: skip
    joined = np.zeros((3, problem.n_dofs))
    joined[:, (3 * link.nodes[:, None] + np.arange(3)).ravel()] = np.hstack(list(link.matrix))
    m = (m + weight * joined.T @ joined)[np.ix_(free, free)]
    last = [len(k) - 4, len(k) - 1]
    exact = scipy.linalg.eigh(m, k, eigvals_only=True, subset_by_index=last)[::-1] ** -0.5
    found = natural_modes(problem, 4)
    np.testing.assert_allclose(2 * np.pi * found.frequencies, exact, rtol=1e-6)
    assert found.info["iterations"] < 15


@pytest.mark.parametrize(
    "size, cells, pull",
    [((200, 5, 0.3), (40, 1, 1), [-1, 0.1, 0.05]), ((150, 13, 0.5), (30, 2, 1), [-1, 0, 0])],
)
def test_the_first_buckling_factors_of_a_strip(size, cells, pull):
    """Against the dense eigenvalue problem of the same matrices."""
    problem = StructuralProblem(brick_part(size, cells), ALUMINIUM, [
        fixed({"plane": {"x": "min"}}), force({"plane": {"x": "max"}}, pull)])  # fmt: skip
    moved = problem.solve(local=False).displacement
    free = np.flatnonzero(np.isnan(problem.prescribed()[0]))
    k = problem.stiffness()[free][:, free].toarray()
    g = np.kron(geometric_stiffness(problem, moved).toarray(), np.eye(3))[np.ix_(free, free)]
    ratios = scipy.linalg.eigh(-g, k, eigvals_only=True)
    exact = 1.0 / ratios[np.argsort(-np.abs(ratios))][:4]
    found = buckling_factors(problem, 4)
    np.testing.assert_allclose(np.sort(found.factors), np.sort(exact), rtol=1e-4)
    assert found.info["iterations"] < 15


def test_the_error_told_by_the_solver_cg():
    """``cg`` has no preconditioner good enough for the error of a mode: another one serves, also
    where the solver of the static analysis is handed over."""
    part = brick_part((1.0, 1.5, 24.0), (1, 1, 12))
    problem = StructuralProblem(part, ALUMINIUM, [fixed(FOOT), force(END, [0, 0, -1.0])])
    free = np.flatnonzero(np.isnan(problem.prescribed()[0]))
    handed = problem._solver(problem.stiffness()[free][:, free], free, "cg", 1e-9)
    modes = natural_modes(problem, 2, solver="direct").frequencies
    factors = buckling_factors(problem, 1, solver="direct").factors
    for given in ({"solver": "cg"}, {"factor": handed}, {"solver": "cg", "factor": handed}):
        found = natural_modes(problem, 2, **given).frequencies
        np.testing.assert_allclose(found, modes, rtol=1e-6)
        found = buckling_factors(problem, 1, **given).factors
        np.testing.assert_allclose(found, factors, rtol=1e-6)


def test_the_sets_of_long_names_in_the_files(tmp_path):
    """Names that agree in their first letters, longer than those of the other codes: a set each."""
    part = brick_part((6.0, 2.0, 2.0), (3, 1, 1), order=1)
    first, second = "the reaction wheel of the axis 1", "the reaction wheel of the axis 2"
    left, right = {"plane": {"x": "min"}}, {"plane": {"x": "max"}}
    problem = StructuralProblem(part, ALUMINIUM, [
        displacement(left, [0, 0, 0], name="the displacement of clamp 1"),
        displacement(right, {"z": 0.5}, name="the displacement of clamp 2"),
        mass({"plane": {"y": "max"}}, 5e-5, [3, 4, 1], name=first),
        mass({"plane": {"y": "min"}}, 5e-6, [3, -2, 1], name=second)])  # fmt: skip
    text = write_calculix(tmp_path / "part.inp", problem, modes=2).read_text().splitlines()
    weights = {line.split("=")[1]: float(text[k + 1]) for k, line in enumerate(text)
               if line.startswith("*MASS, ELSET")}  # fmt: skip
    assert sorted(weights.values()) == [5e-6, 5e-5]
    assert sum(line.startswith("*ELEMENT, TYPE=MASS") for line in text) == 2
    static = StructuralProblem(part, ALUMINIUM, problem.conditions[:2])
    text = write_calculix(tmp_path / "static.inp", static).read_text().splitlines()
    sets = [line.split("=")[1] for line in text if line.startswith("*NSET")]
    assert len(set(sets)) == len(sets) == 4
    held = text[text.index("*BOUNDARY") + 1 :][:4]
    assert [float(line.split(",")[-1]) for line in held] == [0.0, 0.0, 0.0, 0.5]
    assert [line.split(",")[0] for line in held] == sets
    files = write_code_aster(tmp_path / "aster", static)
    comm = next(p for p in (tmp_path / "aster").glob("*.comm")).read_text()
    assert files and comm.count("DZ=0.5") == 1 and comm.count("GROUP_NO=") == 2 * 4


def test_the_sets_of_the_files_bear_each_their_own_name(tmp_path):
    """Where the number of a condition makes the name of another one of it, where a name is that of
    the set of a solid, or that of a component held; names that no other bears stay as they are."""
    part = brick_part((6.0, 2.0, 2.0), (3, 1, 1), order=1)
    left, right, top = {"plane": {"x": "min"}}, {"plane": {"x": "max"}}, {"plane": {"z": "max"}}
    problem = StructuralProblem(part, ALUMINIUM, [
        displacement(left, [0, 0, 0], name="clamp 2"),
        displacement(right, {"z": 0.1}, name="Clamp"),
        displacement({"point": [6, 0, 0]}, {"y": 0.2}, name="clamp"),
        displacement(top, {"y": 0}, name="guide")])  # fmt: skip
    text = write_calculix(tmp_path / "held.inp", problem).read_text().splitlines()
    sets = [line.split("=")[1] for line in text if line.startswith("*NSET")]
    assert len(set(sets)) == len(sets) == 6 and "GUIDE_Y" in sets
    held = [line.split(", ") for line in text[text.index("*BOUNDARY") + 1 :][:6]]
    assert [name for name, *_ in held] == sets
    assert [float(value) for *_, value in held] == [0, 0, 0, 0.1, 0.2, 0]
    carried = StructuralProblem(part, ALUMINIUM, [
        fixed(left, name="clamp"), mass(right, 1e-6, [8, 1, 1], name="solid 1")])  # fmt: skip
    text = write_calculix(tmp_path / "mass.inp", carried, modes=2).read_text().splitlines()
    assert text.count("*ELSET, ELSET=SOLID_1") == 1
    assert [line for line in text if line.startswith("*MASS")] == ["*MASS, ELSET=SOLID_1_2"]

    def groups(folder, conditions):
        problem = StructuralProblem(part, ALUMINIUM, conditions)
        out, name = {}, None
        for path in write_code_aster(folder, problem):
            for line in path.read_text().splitlines() if path.suffix == ".mail" else []:
                if line.startswith("GROUP_"):
                    kind, name = line.split()[0], line.split("NOM=")[1].split()[0]
                    assert (kind, name) not in out
                    out[kind, name] = 0
                elif line.startswith("FINSF"):
                    name = None
                elif name is not None:
                    out[kind, name] += len(line.split())
        return out

    found = groups(tmp_path / "a", [fixed(left, name="clamp"), pressure(top, 1, name="solid 1")])
    assert found["GROUP_MA", "SOLID_1"] == part.mesh.n_elements == 18
    assert found["GROUP_MA", "SOLID_1_2"] == 6
    found = groups(tmp_path / "b", [
        fixed(left, name="clamp"), force({"point": [6, 2, 2]}, [0, 0, 1], name="clamp x"),
        pressure(top, 1.0, name="pression intérieure")])  # fmt: skip
    nodes = {name: n for (kind, name), n in found.items() if kind == "GROUP_NO"}
    assert sorted(nodes.values()) == [1, 4, 4, 4]


def test_a_run_gives_the_modes_of_a_part_that_nothing_holds(tmp_path, monkeypatch):
    """Heated or not, since a temperature strains nothing without conditions; the file for CalculiX,
    where the rigid motions come first, asks for them too. The same with a mass on the part, and no
    buckling without a load, told when the configuration is read."""
    from morphogen.config import ConfigError
    from morphogen.io import cad
    from morphogen.structures.run import load_structure_config, run_structure

    part = brick_part((60.0, 10.0, 4.0), (4, 1, 1))
    monkeypatch.setattr(cad, "read_cad", lambda *a, **k: part.body)
    monkeypatch.setattr(cad, "mesh_cad", lambda *a, **k: part)
    monkeypatch.setattr(cad, "shape_step", lambda path, *a, **k: path)
    section = {"part": {"box": {"size": [60, 10, 4]}}, "unit": "millimeter", "modes": 2,
               "material": {"young": YOUNG, "poisson": 0.3, "density": DENSITY, "expansion": 2e-5,
                            "conductivity": 150.0, "capacity": 2.4}}  # fmt: skip
    ends = [{"type": "temperature", "plane": {"x": side}, "value": value}
            for side, value in (("min", 20.0), ("max", 220.0))]  # fmt: skip
    steady = {"conditions": ends}
    transient = {**steady, "transient": {"duration": 10, "steps": 2, "initial": 20}}
    outputs = {"directory": str(tmp_path), "fields": [], "solvers": ["calculix"]}
    told = []
    for more in ({}, {"thermal": steady}, {"thermal": transient}):
        cfg = load_structure_config({"structure": {**section, **more}, "outputs": outputs})
        out, _ = run_structure(cfg)
        assert out["modes"]["rigid_motions"] == 6 and len(out["modes"]["frequencies"]) == 2
        told.append(out["modes"]["frequencies"])
        lines = Path(out["files"]["calculix_modes"]).read_text().splitlines()
        assert int(lines[lines.index("*FREQUENCY") + 1]) == 6 + 2
    np.testing.assert_allclose(told[1:], [told[0]] * 2, rtol=1e-9)
    told, carried = [], [{"type": "mass", "value": 1e-5, "at": [60, 5, 20], "plane": {"x": "max"}}]
    for more in ({}, {"thermal": steady}, {"thermal": {**steady, "reference": 20.0}}):
        cfg = load_structure_config({"structure": {**section, **more, "conditions": carried},
                                     "outputs": outputs})  # fmt: skip
        told.append(run_structure(cfg)[0]["modes"]["frequencies"])
    np.testing.assert_allclose(told[1:], [told[0]] * 2, rtol=1e-9)
    with pytest.raises(ConfigError, match="with the supports and the loads of the part"):
        load_structure_config({"structure": {**section, "thermal": steady, "buckling": 2}})
