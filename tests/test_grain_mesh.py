"""Parts meshed with their grains (morphogen.mesh.grains), analysed grain by grain
(morphogen.structures.resolved), and the centrifugal load."""

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.homogenization.localization import Polycrystal
from morphogen.io.cad import mesh_cad, shape_step
from morphogen.mesh.grains import grain_mesh, grains_at
from morphogen.structures import (
    Condition,
    EffectiveMaterial,
    analyze,
    centrifugal,
    displacement,
    fixed,
    traction,
)
from morphogen.structures.grains import PartGrains, part_grains
from morphogen.structures.resolved import GrainProblem, analyze_grains, resolved_stresses

pytest.importorskip("gmsh")


@pytest.fixture(scope="module")
def alloy():
    return Polycrystal(Material.cubic(259.6e3, 179.0e3, 109.6e3), density=8.2e-9)


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    """A plate with a hole: its mesh, its grains and the mesh of the grains."""
    shape = {
        "box": {"size": [8, 6, 2]},
        "holes": [{"center": [4, 3], "radius": 1, "axis": "z"}],
    }
    part = mesh_cad(shape_step(tmp_path_factory.mktemp("cad") / "plate.step", shape), size=0.8)
    grains = part_grains(part, 2.0, seed=4)
    return part, grains, grain_mesh(part, grains, order=2, per_diameter=2.0)


def same_faces(part, made):
    """Each CAD face has kept its number: the area and the centre of the triangles of each."""
    assert np.array_equal(np.unique(made.face_ids), np.unique(part.face_ids))
    for n in np.unique(part.face_ids):
        area, centre = [], []
        for cad in (part, made):
            x = cad.mesh.nodes[cad.faces[cad.face_ids == n][:, :3]]
            a = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
            area.append(a.sum())
            centre.append(a @ x.mean(axis=1) / a.sum())
        assert area[0] == pytest.approx(area[1], rel=0.03)
        assert np.allclose(centre[0], centre[1], atol=0.03)


def test_grains_at_is_the_least_power_distance():
    rng = np.random.default_rng(1)
    seeds, points = rng.random((40, 3)), rng.random((500, 3))
    weights = 0.01 * rng.random(40)
    power = ((points[:, None] - seeds[None]) ** 2).sum(axis=2)
    assert np.array_equal(grains_at(points, seeds), power.argmin(axis=1))
    assert np.array_equal(grains_at(points, seeds, weights), (power - weights).argmin(axis=1))
    with pytest.raises(ValueError, match="one for each"):
        grains_at(points, seeds, weights[:3])


def test_the_mesh_follows_the_grains_and_the_part(plate):
    part, grains, made = plate
    mesh = made.mesh
    # every element in the cell of its grain, every grain meshed
    centres = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)
    assert np.array_equal(grains_at(centres, grains.seeds), mesh.cell)
    assert np.array_equal(np.unique(mesh.cell), np.arange(len(grains)))
    # the vertices on two grains on their plane
    pairs = np.unique(np.column_stack([mesh.elements[:, :4].ravel(), np.repeat(mesh.cell, 4)]),
                      axis=0)  # fmt: skip
    shared = np.flatnonzero(pairs[1:, 0] == pairs[:-1, 0])
    x = mesh.nodes[pairs[shared, 0]]
    d1 = np.linalg.norm(x - grains.seeds[pairs[shared, 1]], axis=1)
    d2 = np.linalg.norm(x - grains.seeds[pairs[shared + 1, 1]], axis=1)
    assert np.abs(d1 - d2).max() < 1e-6
    # the volume of the part, its faces and their numbers
    volume = 8 * 6 * 2 - 2 * np.pi
    assert mesh.volumes().sum() == pytest.approx(volume, rel=1e-4)
    same_faces(part, made)
    hole = {n for n in np.unique(made.face_ids)
            if np.allclose(np.hypot(*(mesh.nodes[made.faces[made.face_ids == n]][..., :2]
                                      - [4, 3]).T), 1.0, atol=1e-6)}  # fmt: skip
    assert len(hole) == 1 and hole <= set(np.unique(part.face_ids))
    # the volumes of the cells against those sampled when they were drawn
    exact = PartGrains.of_mesh(made)
    assert np.allclose(exact.volumes, grains.volumes, rtol=0.4)
    assert exact.volumes.sum() == pytest.approx(grains.volumes.sum(), rel=1e-3)
    assert np.array_equal(exact.orientations, grains.orientations)


def test_laguerre_cells(tmp_path):
    part = mesh_cad(shape_step(tmp_path / "box.step", {"box": {"size": [2, 1, 1]}}), size=0.5)
    seeds = np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]])
    made = grain_mesh(part, seeds, weights=[0.4, 0.0], size=0.5)
    # the plane between the two at 1 + (w1 - w2) / (2 d)
    assert made.mesh.volumes()[made.mesh.cell == 0].sum() == pytest.approx(1.2, rel=1e-9)
    assert made.mesh.orientations is None
    same_faces(part, made)


def test_two_solids_that_share_a_face(tmp_path):
    """The face between two solids belongs to both, the grains cut across it."""
    pytest.importorskip("gmsh")
    import gmsh

    gmsh.initialize()
    try:
        occ = gmsh.model.occ
        occ.fragment([(3, occ.addBox(0, 0, 0, 1, 1, 1))], [(3, occ.addBox(1, 0, 0, 1, 1, 1))])
        occ.synchronize()
        gmsh.write(str(tmp_path / "two.step"))
    finally:
        gmsh.finalize()
    part = mesh_cad(tmp_path / "two.step", size=0.4)
    seeds = np.random.default_rng(3).random((12, 3)) * [2, 1, 1]
    made = grain_mesh(part, seeds, per_diameter=2.0)
    same_faces(part, made)
    volumes = made.mesh.volumes()
    x = made.mesh.nodes[made.mesh.elements[:, :4]].mean(axis=1)[:, 0]
    phase = np.asarray(made.mesh.phase)
    assert np.array_equal(phase == phase[x.argmin()], x < 1.0)
    assert volumes[phase == 0].sum() == pytest.approx(1.0, rel=1e-9)


def test_the_errors_of_the_mesh(plate, tmp_path):
    part, grains, _ = plate
    with pytest.raises(ValueError, match="order"):
        grain_mesh(part, grains, order=3)
    with pytest.raises(ValueError, match="orientations"):
        grain_mesh(part, grains.seeds, orientations=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="size"):
        grain_mesh(part, grains, size=0.0)


def test_grains_of_one_orientation_are_one_crystal(plate, alloy):
    """All the grains turned alike: the homogeneous part of the crystal turned."""
    _, grains, made = plate
    angles = np.tile([30.0, 50.0, 10.0], (len(grains), 1))
    from dataclasses import replace

    same = replace(made, mesh=replace(made.mesh, orientations=angles))
    conditions = [fixed({"plane": {"x": "min"}}), traction({"plane": {"x": "max"}}, [50, 0, 10])]
    result = analyze_grains(same, alloy, conditions)
    crystal = EffectiveMaterial(alloy.crystal, rotation={"euler": angles[0]})
    reference = analyze(same, crystal, conditions)
    assert np.allclose(result.displacement, reference.displacement, rtol=0,
                       atol=1e-7 * reference.max_displacement)  # fmt: skip
    assert result.compliance == pytest.approx(reference.compliance, rel=1e-8)


def test_bounds_and_balance_of_the_resolved_part(plate, alloy):
    """The energy of the grains lies between two bounds computed for the grains drawn (they
    follow the mesh of the part, which differs between the platforms and versions of gmsh)."""
    _, _, made = plate
    stiffness = alloy.stiffnesses(made.mesh.orientations)
    volumes = made.mesh.volumes()
    v = np.bincount(made.mesh.cell, volumes)
    v /= v.sum()
    voigt = np.einsum("g,gij->ij", v, stiffness)
    held = [displacement({"plane": {"x": "min"}}, {"x": 0.0}),
            displacement({"plane": {"x": "max"}}, {"x": 0.008}),
            fixed({"point": [0, 0, 0]}, "yz"), fixed({"point": [0, 6, 0]}, "z")]  # fmt: skip
    result = analyze_grains(made, alloy, held)
    upper = analyze(made, EffectiveMaterial(voigt), held)
    # displacements prescribed: the energy of the grains is below that of the mean stiffness,
    # and above the work of any stress in equilibrium less its complementary energy: here the
    # stress of the mean compliance
    compliance = np.linalg.inv(stiffness)
    reuss = np.linalg.inv(np.einsum("g,gij->ij", v, compliance))
    even = analyze(made, EffectiveMaterial(reuss), held)
    s = even.stress
    complementary = 0.5 * np.einsum("e,ei,eij,ej", volumes, s, compliance[made.mesh.cell], s)
    lower = 2.0 * even.strain_energy - complementary
    assert 0.7 * upper.strain_energy < lower  # (bounds that say something)
    assert lower < result.strain_energy < upper.strain_energy
    total = sum(np.asarray(r) for r in result.reactions.values())
    assert np.allclose(total, 0.0, atol=1e-6 * abs(result.reactions["displacement_1"][0]))
    grains = resolved_stresses(result, upper)
    # the mean of the grains is the mean of the elements
    weights = grains.grains.volumes / grains.grains.volumes.sum()
    mean = np.average(result.stress, axis=0, weights=made.mesh.volumes())
    assert np.allclose(weights @ grains.stress, mean, atol=1e-3 * np.abs(mean).max())
    assert "macro_von_mises" in grains.summary()
    assert "macro_von_mises" not in resolved_stresses(result).summary()
    with pytest.raises(ValueError, match="GrainProblem"):
        resolved_stresses(upper)


def test_grains_expand_freely_as_one(plate):
    """An isotropic expansion of cubic crystals leaves the grains free of stress."""
    crystal = Material.cubic(259.6e3, 179.0e3, 109.6e3, expansion=1.2e-5)
    _, _, made = plate
    held = [fixed({"point": [0, 0, 0]}), fixed({"point": [8, 0, 0]}, "yz"),
            fixed({"point": [0, 6, 0]}, "z")]  # fmt: skip
    result = analyze_grains(made, Polycrystal(crystal), held, temperature=100.0)
    assert result.max_von_mises < 1e-4
    assert np.allclose(result.displacement, 1.2e-3 * made.mesh.nodes, atol=1e-8)


def test_the_inputs_of_the_solvers_hold_the_grains(plate, alloy, tmp_path):
    from morphogen.structures.exports import write_abaqus, write_code_aster

    _, grains, made = plate
    problem = GrainProblem(made, alloy, [fixed({"plane": {"x": "min"}}), centrifugal(100.0)])
    text = write_abaqus(tmp_path / "part.inp", problem).read_text()
    assert text.count("*SOLID SECTION") == len(grains) == text.count("*MATERIAL")
    assert "ELSET=GRAIN_1_1," in text
    files = write_code_aster(tmp_path / "aster", problem)
    comm = next(p for p in files if p.suffix == ".comm").read_text()
    assert comm.count("ANGL_EULER") == len(grains) and "ROTATION=_F(VITESSE" in comm


def test_a_turning_bar(tmp_path):
    """The stress of a slender bar turning about its end, ``ρ ω² (L² - x²) / 2``."""
    part = mesh_cad(shape_step(tmp_path / "bar.step", {"box": {"size": [20, 1, 1]}}),
                    size=0.6, order=2)  # fmt: skip
    steel = EffectiveMaterial.from_material(Material(young=210e3, poisson=0.0, density=7.8e-9))
    speed = 1000.0
    load = centrifugal(speed, "z", (0.0, 0.5, 0.0))
    result = analyze(part, steel, [fixed({"plane": {"x": "min"}}, "x"),
                                   fixed({"point": [0, 0, 0]}, "yz"),
                                   fixed({"point": [0, 0, 1]}, "y"), load])  # fmt: skip
    x = part.mesh.nodes[part.mesh.elements].mean(axis=1)[:, 0]
    exact = 0.5 * 7.8e-9 * speed**2 * (20.0**2 - x**2)
    middle = (x > 2) & (x < 18)
    assert np.allclose(result.stress[middle, 0], exact[middle], atol=0.02 * exact.max())
    # the resultant: ρ ω² ∫ x dV
    label = next(iter(result.loads))
    assert result.loads[label][0] == pytest.approx(7.8e-9 * speed**2 * 200.0, rel=1e-9)


def test_the_centrifugal_condition():
    c = Condition.from_config({"type": "centrifugal", "value": {"rpm": 3000, "axis": [0, 0, 2]}})
    assert c.value["speed"] == pytest.approx(100 * np.pi)
    assert c.value["axis"] == (0.0, 0.0, 1.0) and c.value["center"] == (0.0, 0.0, 0.0)
    again = Condition.from_config(c.to_dict())
    assert again.value == c.value
    wrong = [
        {"axis": "z"},
        {"speed": 1.0},
        {"speed": 1.0, "rpm": 2, "axis": "z"},
        {"speed": 1.0, "axis": [0, 0, 0]},
        {"speed": 1.0, "axis": "z", "at": 1},
        3.0,
    ]
    for bad in wrong:
        with pytest.raises(ValueError, match="centrifugal"):
            Condition("centrifugal", bad)


def test_the_stresses_at_the_nodes_stay_within_a_grain(plate, alloy):
    """At a node of several grains, the highest of the means of each."""
    _, _, made = plate
    held = [fixed({"plane": {"x": "min"}}), traction({"plane": {"x": "max"}}, [50, 0, 0])]
    result = analyze_grains(made, alloy, held)
    nodal, mesh = result.nodal_von_mises(), made.mesh
    grains_of = np.zeros(mesh.n_nodes, dtype=int)
    pairs = np.unique(np.column_stack([mesh.elements.ravel(), np.repeat(mesh.cell, 10)]), axis=0)
    np.add.at(grains_of, pairs[:, 0], 1)
    # one grain: the values of the analysis of that grain's elements alone
    problem = result.problem
    problem.jumps = False
    result.__dict__.pop("_nodal_stresses")
    mixed = result.nodal_von_mises()
    problem.jumps = True
    inside = grains_of == 1
    assert np.allclose(nodal[inside], mixed[inside], rtol=1e-12)
    assert np.mean(nodal[~inside] >= mixed[~inside]) > 0.99


@pytest.mark.parametrize("resolved", [False, True])
def test_a_configuration(tmp_path, resolved):
    from morphogen.structures.run import load_structure_config, run_structure

    (tmp_path / "texture.txt").write_text("0 0 0\n10 40 5\n70 20 30\n")
    config = {
        "structure": {
            "part": {"box": {"size": [4, 2, 2]}},
            "unit": "millimeter",
            "mesh": {"size": 1.0, "order": 1},
            "material": {
                "polycrystal": {
                    "crystal": {"stiffness": Material.cubic(250e3, 150e3, 120e3).stiffness},
                    "orientations": "texture.txt",
                },
                "density": 8e-9,
            },
            "grains": {"size": 1.5, "seed": 2, "resolved": resolved, "measure": "octahedral"},
            "conditions": [
                {"type": "fixed", "plane": {"x": "min"}},
                {"type": "centrifugal", "value": {"rpm": 20000, "axis": "z"}},
            ],
        },
        "outputs": {"directory": "out", "fields": ["vtu"]},
    }
    cfg = load_structure_config(config, base_dir=tmp_path)
    summary, folder = run_structure(cfg)
    grains = summary["grains"]
    assert grains["measure"] == "octahedral" and "octahedral" in grains["highest"][0]
    assert ("largest" in grains) is not resolved
    if not resolved:  # the law of the largest has the scatter of the neighbours, as the grains
        law = grains["largest"]
        assert 0.05 < law["scatter"] < 0.15 and law["q5"] < law["q50"] < law["q95"]
    table = (folder / "structure_grains.csv").read_text().splitlines()
    assert len(table) == grains["grains"] + 1
    assert (folder / "structure.vtu").exists()


def test_the_errors_of_a_configuration():
    from morphogen.config import ConfigError
    from morphogen.structures.run import load_structure_config

    def load(**changes):
        section = {
            "part": {"box": {"size": [4, 2, 2]}},
            "material": {"polycrystal": {"crystal": {"young": 1.0, "poisson": 0.3}}},
            "grains": {"size": 1.0},
            "conditions": [{"type": "fixed", "plane": {"x": "min"}}],
        }
        return load_structure_config({"structure": {**section, **changes}})

    assert load().grains["resolved"] is None
    assert load(grains={"size": 1.0, "resolved": {"per_diameter": 3}}).grains["resolved"]
    for changes in (
        {"grains": {"size": -1.0}},
        {"grains": {"size": {"surface": 1.0}}},
        {"grains": {"seed": 1}},
        {"material": {"young": 1.0, "poisson": 0.3}},
        {"material": {"polycrystal": {"orientations": []}}},
    ):
        with pytest.raises(ConfigError):
            load(**changes)
