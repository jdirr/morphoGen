"""Structures from CAD files (morphogen.structures): the static analysis of parts made by
gmsh's OpenCascade kernel against exact solutions (a bar in tension, an orthotropic bar
turned in the part), beam theories (a cantilever between Euler-Bernoulli and Timoshenko,
4-node and 10-node elements converging), the resultants of the loads; the effective
material of an architecture and its local stresses against a direct solution of its cell;
the exports; the configuration files and the parts filled with an architecture."""

import json
import math
import re

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from morphogen import cli  # noqa: E402
from morphogen.cli.catalog import read_templates  # noqa: E402
from morphogen.io.cad import mesh_cad, shape_step  # noqa: E402
from morphogen.structures import (  # noqa: E402
    EffectiveMaterial,
    analyze,
    effective_material,
    fixed,
    force,
    gravity,
    pressure,
    traction,
    von_mises,
)
from morphogen.structures.material import cell_strains  # noqa: E402

E, NU = 1000.0, 0.3


@pytest.fixture(scope="module")
def steps(tmp_path_factory):
    folder = tmp_path_factory.mktemp("parts")
    return {
        "bar": shape_step(folder / "bar.step", {"box": {"size": [10.0, 2.0, 1.0]}}),
        "beam10": shape_step(folder / "beam10.step", {"box": {"size": [10.0, 1.0, 1.0]}}),
        "beam5": shape_step(folder / "beam5.step", {"box": {"size": [5.0, 1.0, 1.0]}}),
        "plate": shape_step(
            folder / "plate.step",
            {
                "box": {"size": [60.0, 20.0, 4.0]},
                "holes": [{"center": [30.0, 10.0], "radius": 5.0}],
            },
        ),
        "folder": folder,
    }


def _orthotropic(e1, e2, e3, nu12, nu13, nu23, g12, g13, g23) -> np.ndarray:
    """The stiffness (Voigt 11, 22, 33, 23, 31, 12, engineering shears) of engineering
    constants."""
    s = np.zeros((6, 6))
    s[0, 0], s[1, 1], s[2, 2] = 1 / e1, 1 / e2, 1 / e3
    s[0, 1] = s[1, 0] = -nu12 / e1
    s[0, 2] = s[2, 0] = -nu13 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    s[3, 3], s[4, 4], s[5, 5] = 1 / g23, 1 / g13, 1 / g12
    return np.linalg.inv(s)


@pytest.mark.parametrize("order", [1, 2])
def test_bar_in_tension_is_exact(steps, order):
    """A bar held on three planes of symmetry and pulled by a uniform traction: the linear
    displacement field of the exact solution to round-off, with 4-node and 10-node
    elements; the reaction is -σA, the compliance σ²V/E, twice the strain energy."""
    s = 2.0
    mesh = mesh_cad(steps["bar"], size=0.8, order=order)
    conditions = [fixed({"plane": {"x": "min"}}, "x"), fixed({"plane": {"y": "min"}}, "y"),
                  fixed({"plane": {"z": "min"}}, "z"),
                  traction({"plane": {"x": "max"}}, [s, 0, 0])]  # fmt: skip
    result = analyze(mesh, EffectiveMaterial.isotropic(E, NU), conditions, local=False)
    x = mesh.mesh.nodes
    exact = np.stack([s * x[:, 0], -NU * s * x[:, 1], -NU * s * x[:, 2]], axis=1) / E
    assert np.abs(result.displacement - exact).max() < 1e-12 * 10
    assert np.allclose(result.stress, [s, 0, 0, 0, 0, 0], atol=1e-10)
    assert np.allclose(result.reactions["fixed_1"], [-s * 2.0, 0, 0], atol=1e-10)
    assert np.allclose(result.loads["traction_4"], [s * 2.0, 0, 0], rtol=1e-13)
    assert result.compliance == pytest.approx(s**2 * 20.0 / E, rel=1e-10)
    assert result.compliance == pytest.approx(2 * result.strain_energy, rel=1e-10)
    assert result.max_von_mises == pytest.approx(s, rel=1e-10)


def test_orthotropic_material_turned_in_the_part(steps):
    """An orthotropic material whose axes are turned by 30 degrees about z in a bar pulled
    along x, held without constraint on its contraction and shear (a plane, two points):
    the uniform stress of the exact solution, and the elongation of the modulus along x of
    the turned axes, 1/E = c⁴/E1 + s⁴/E2 + (1/G12 - 2ν12/E1) s²c²."""
    constants = dict(e1=1000.0, e2=300.0, e3=200.0, nu12=0.25, nu13=0.3, nu23=0.35,
                     g12=150.0, g13=120.0, g23=90.0)  # fmt: skip
    theta = math.radians(30.0)
    c, s = math.cos(theta), math.sin(theta)
    inverse = c**4 / 1000.0 + s**4 / 300.0 + (1 / 150.0 - 2 * 0.25 / 1000.0) * s**2 * c**2
    material = EffectiveMaterial(_orthotropic(**constants), rotation={"axis": [0, 0, 1],
                                                                      "angle": 30.0})  # fmt: skip
    sigma = 3.0
    mesh = mesh_cad(steps["bar"], size=0.8, order=2)
    conditions = [fixed({"plane": {"x": "min"}}, "x"), fixed({"point": [0, 0, 0]}, "yz"),
                  fixed({"point": [0, 2, 0]}, "z"),
                  traction({"plane": {"x": "max"}}, [sigma, 0, 0])]  # fmt: skip
    result = analyze(mesh, material, conditions, local=False)
    assert np.allclose(result.stress, [sigma, 0, 0, 0, 0, 0], atol=1e-9 * sigma)
    tip = np.abs(mesh.mesh.nodes[:, 0] - 10.0) < 1e-9
    elongation = result.displacement[tip, 0].mean()
    assert elongation == pytest.approx(sigma * 10.0 * inverse, rel=1e-9)
    # the strain of the turned axes: S' = (turned C)^-1, its shear coupling along x
    strain = result.strains(engineering=True)
    compliance = np.linalg.inv(material.part_stiffness)
    assert np.allclose(strain, sigma * compliance[:, 0], atol=1e-9 * sigma * abs(inverse))
    assert abs(compliance[5, 0]) > 0.1 * abs(compliance[0, 0])  # a real coupling
    # the same axes by Bunge angles (cell = g part) or by the rows of the axes
    by_euler = material.turned({"euler": [30.0, 0.0, 0.0]})
    assert np.allclose(by_euler.part_stiffness, material.part_stiffness, rtol=1e-12)
    rows = [[c, s, 0.0], [-s, c, 0.0]]
    assert np.allclose(material.turned({"axes": rows}).part_stiffness, material.part_stiffness)


def test_cantilever_between_the_beam_theories(steps):
    """A cantilever of square section, clamped at one end and loaded at the other: the
    10-node elements converge (0.3 % from a size to its half) to a deflection between
    Euler-Bernoulli's F L³/3EI and Timoshenko's, which adds F L / κGA (κ of Cowper): the
    clamped section is held from warping and from its Poisson contraction, stiffer than
    the section of the beam theory; the shear deflection shows in the short beam (1.5 %
    above Euler-Bernoulli at L/h = 5). The 4-node elements, stiffer in bending (locking),
    converge from below. (Elements of 0.4 and 0.2: gmsh 5 meshes a size with fewer nodes
    than gmsh 4, and from 0.5 to 0.25 the deflection of the short beam moved by 0.41 % with
    it, 0.23 % with gmsh 4.)"""
    g = E / (2 * (1 + NU))
    kappa = 10 * (1 + NU) / (12 + 11 * NU)
    material = EffectiveMaterial.isotropic(E, NU)
    deflections = {}
    for name, length in (("beam10", 10.0), ("beam5", 5.0)):
        bernoulli = length**3 / (3 * E / 12.0)
        timoshenko = bernoulli + length / (kappa * g)
        for order, size in ((2, 0.4), (2, 0.2), (1, 0.4), (1, 0.2)):
            if name == "beam5" and order == 1:
                continue
            mesh = mesh_cad(steps[name], size=size, order=order)
            result = analyze(mesh, material, [fixed({"plane": {"x": "min"}}),
                                              force({"plane": {"x": "max"}}, [0, 0, -1.0])],
                             local=False)  # fmt: skip
            tip = np.abs(mesh.mesh.nodes[:, 0] - length) < 1e-9
            deflections[name, order, size] = -result.displacement[tip, 2].mean()
        fine, coarse = deflections[name, 2, 0.2], deflections[name, 2, 0.4]
        assert abs(fine / coarse - 1.0) < 0.003
        assert bernoulli * 0.999 < fine < timoshenko
        assert fine == pytest.approx(timoshenko, rel=0.02)
    assert deflections["beam5", 2, 0.2] > 1.01 * 5.0**3 / (3 * E / 12.0)
    linear = [deflections["beam10", 1, h] for h in (0.4, 0.2)]
    assert linear[0] < linear[1] < deflections["beam10", 2, 0.2]


def test_resultants_of_the_loads_on_curved_faces(steps):
    """A pressure on the curved face of a hole (10-node faces): its resultant is zero and
    its nodal loads push the wall outwards, ``p A`` on each half; gravity weighs the exact
    volume of the curved elements; a total force is spread exactly; the reactions balance
    the loads."""
    mesh = mesh_cad(steps["plate"], size=4.0, order=2)
    material = EffectiveMaterial.isotropic(200e3, 0.3, density=8e-9)
    p = 2.0
    conditions = [fixed({"plane": {"x": "min"}}),
                  pressure({"normal": [0, 0, 1]}, 0.5, name="top"),
                  pressure({"sphere": {"center": [30, 10, 2], "radius": 5.5}}, p, name="hole"),
                  force({"plane": {"x": "max"}}, [0, 100.0, 0], name="pull"),
                  gravity([0, 0, -9810.0], name="weight")]  # fmt: skip
    result = analyze(mesh, material, conditions, local=False)
    hole = result.problem.condition_loads(result.problem.conditions[2]).reshape(-1, 3)
    assert np.allclose(hole.sum(axis=0), 0.0, atol=1e-9)
    right = mesh.mesh.nodes[:, 0] > 30.0  # half the wall, pushed towards +x
    assert hole[right, 0].sum() == pytest.approx(p * 2 * 5.0 * 4.0, rel=1e-3)
    top = (60 * 20 - math.pi * 25) * 0.5
    assert np.allclose(result.loads["top"], [0, 0, -top], rtol=1e-4)
    assert np.allclose(result.loads["pull"], [0, 100.0, 0], rtol=1e-13, atol=1e-10)
    volume = np.abs(mesh.mesh.volumes()).sum()
    assert result.loads["weight"][2] == pytest.approx(-8e-9 * 9810.0 * volume, rel=1e-12)
    total = sum(result.loads.values()) + sum(result.reactions.values())
    assert np.abs(total).max() < 1e-8 * 100.0


def test_conditions_refused(steps):
    mesh = mesh_cad(steps["bar"], size=1.0)
    material = EffectiveMaterial.isotropic(E, NU)
    with pytest.raises(ValueError, match="rigid motions"):
        analyze(mesh, material, [fixed({"point": [0, 0, 0]}), traction({"plane": {"x": "max"}},
                                                                        [1, 0, 0])])  # fmt: skip
    with pytest.raises(ValueError, match="holds no face"):
        analyze(mesh, material, [fixed({"plane": {"x": 5.0}})])
    with pytest.raises(ValueError, match="density"):
        analyze(mesh, material, [fixed({"plane": {"x": "min"}}), gravity([0, 0, -1])])
    with pytest.raises(ValueError, match="not faces of the boundary"):
        analyze(mesh, material, [fixed({"faces": [99]})])
    with pytest.raises(ValueError, match="unknown keys"):
        analyze(mesh, material, [{"type": "fixed", "plane": {"x": "min"}, "colour": 1}])


def test_a_displacement_of_some_components_named_and_copied(steps):
    """A displacement prescribed on one component and left unnamed: named by its kind and
    rank, copied with the values of its components; the bar pulled by it stretches uniformly
    away from its clamped end."""
    import dataclasses

    from morphogen.structures import displacement

    pull = displacement({"plane": {"x": "max"}}, {"x": 0.01})
    assert pull.components == (0,) and pull.value == (0.01,)
    assert dataclasses.replace(pull, name="pull").value == (0.01,)
    mesh = mesh_cad(steps["bar"], size=1.0)
    result = analyze(mesh, EffectiveMaterial.isotropic(E, NU),
                     [fixed({"plane": {"x": "min"}}), pull])  # fmt: skip
    nodes, u = mesh.mesh.nodes, result.displacement
    end = np.isclose(nodes[:, 0], nodes[:, 0].max())
    assert np.allclose(u[end, 0], 0.01)
    middle = np.isclose(nodes[:, 0], 5.0)
    assert u[middle, 0].mean() == pytest.approx(0.005, rel=0.02)
    assert [c.name for c in result.problem.conditions] == ["fixed_1", "displacement_2"]


@pytest.fixture(scope="module")
def gyroid():
    """The gyroid sheet at 30 % of a solid of E = 1000, on a cell of 16 voxels."""
    from morphogen.homogenization import Material

    return effective_material({"type": "tpms", "surface": "gyroid", "variant": "sheet",
                               "cell_size": 2.0}, Material(young=E, poisson=NU, density=2.0),
                              volume_fraction=0.3, voxels=16, tolerance=1e-8)  # fmt: skip


def test_local_stresses_superpose_the_solutions_of_the_cell(gyroid):
    """The stresses of the cell under a macroscopic strain, superposed from the six unit
    solutions, equal those of the cell solved under that strain; turning the cell in the
    part turns the strain it sees. The stiffness of the gyroid has cubic symmetry, its
    density the relative density times that of the solid."""
    from morphogen.domain import Domain
    from morphogen.homogenization import VOID, Loading, Material, make_problem
    from morphogen.models.base import model_from_config

    c = gyroid.stiffness
    assert np.allclose(np.diag(c)[:3], c[0, 0], rtol=1e-6)
    assert np.allclose(np.diag(c)[3:], c[3, 3], rtol=1e-6)
    assert np.abs(c[:3, 3:]).max() < 1e-6 * c[0, 0]
    assert 0.29 < gyroid.relative_density < 0.31
    assert gyroid.density == pytest.approx(2.0 * gyroid.relative_density)
    strain = np.array([1e-3, -2e-4, 0.0, 0.0, 5e-4, 3e-4])
    turned = gyroid.turned({"axis": [1, 1, 0], "angle": 25.0})
    seen = cell_strains(strain, turned.rotation)[0]
    model = model_from_config(gyroid.model)
    micro = model.generate(Domain(size=2.0, periodic=True), 0)
    image = micro.voxelize(voxel_size=2.0 / 16)
    problem = make_problem(image, {0: VOID, 1: Material(young=E, poisson=NU)}, "elastic",
                           "periodic", tol=1e-10)  # fmt: skip
    solution = problem.solve(Loading.strain(seen), fields=True)
    direct = von_mises(solution.fields["stress"][image.data == 1])
    local = turned.local(strain[None, :])
    assert local["peak"][0] == pytest.approx(direct.max(), rel=1e-5)
    assert local["mean"][0] == pytest.approx(direct.mean(), rel=1e-5)
    assert local["p99"][0] <= local["peak"][0]
    # the macroscopic stress of the turned cell under the strain of the part
    assert np.allclose(turned.part_stiffness @ strain, _turned_back(
        c @ seen, turned.rotation), rtol=1e-9, atol=1e-12)  # fmt: skip


def _turned_back(stress_cell, g) -> np.ndarray:
    """A stress of the axes of the cell (Voigt) in the axes of the part."""
    from morphogen.homogenization.elements import tensor_to_voigt, voigt_to_tensor

    t = voigt_to_tensor(stress_cell, strain=False)
    return tensor_to_voigt(g.T @ t @ g, strain=False)


def test_local_stresses_at_the_most_loaded_points(steps, gyroid):
    """A bar of the gyroid pulled along x: the local stresses reported at three points,
    their peak above their 99th percentile and their mean, the concentration the ratio
    to the macroscopic stress, the safety factor that of the strength given."""
    mesh = mesh_cad(steps["bar"], size=1.0, order=1)
    conditions = [
        fixed({"plane": {"x": "min"}}, "x"),
        fixed({"plane": {"y": "min"}}, "y"),
        fixed({"plane": {"z": "min"}}, "z"),
        traction({"plane": {"x": "max"}}, [1, 0, 0]),
    ]
    result = analyze(mesh, gyroid, conditions, points=3, strength=50.0)
    assert len(result.local) == 3
    for point in result.local:
        assert point["local_peak"] >= point["local_p99"] >= point["local_mean"] > 0
        assert point["concentration"] == pytest.approx(
            point["local_peak"] / point["macro_von_mises"])  # fmt: skip
        assert point["safety_factor"] == pytest.approx(50.0 / point["local_peak"])
    # a uniform macroscopic stress: every point sees the same cell
    peaks = [p["local_peak"] for p in result.local]
    assert np.ptp(peaks) < 1e-6 * peaks[0]
    expected = gyroid.local(result.strains()[[result.local[0]["element"]]])
    assert peaks[0] == pytest.approx(expected["peak"][0])


def test_exports(steps, tmp_path):
    """The fields for ParaView (VTU, XDMF), the inputs of Abaqus and CalculiX (read back
    by meshio: nodes, 10-node elements, sets; the 21 anisotropic constants; the nodal
    loads summing to the resultants) and the study of Code_Aster (its mesh read back,
    ELAS_ORTH turned by the Bunge angles of the cell; a cell coupling normal and shear
    components refused)."""
    meshio = pytest.importorskip("meshio")
    from morphogen.io.code_aster import _tuple, read_aster_mesh
    from morphogen.io.meshes import abaqus_anisotropic
    from morphogen.io.vtk import read_vtu
    from morphogen.orientations import matrix_to_euler
    from morphogen.structures.exports import (
        write_abaqus,
        write_calculix,
        write_code_aster,
        write_fields,
    )

    cubic = np.zeros((6, 6))
    cubic[:3, :3] = 40.0
    cubic[[0, 1, 2], [0, 1, 2]] = 100.0
    cubic[[3, 4, 5], [3, 4, 5]] = 25.0
    material = EffectiveMaterial(cubic, rotation={"euler": [20.0, 30.0, 10.0]}, density=1e-9)
    mesh = mesh_cad(steps["plate"], size=6.0, order=2)
    conditions = [fixed({"plane": {"x": "min"}}, name="clamp"),
                  pressure({"normal": [0, 0, 1]}, 0.1, name="top"),
                  force({"plane": {"x": "max"}}, [5.0, 0, 0], name="pull"),
                  gravity([0, 0, -9810.0], name="weight")]  # fmt: skip
    result = analyze(mesh, material, conditions, local=False)
    vtu = read_vtu(write_fields(tmp_path / "plate.vtu", result))
    assert np.allclose(vtu["point_data"]["displacement"], result.displacement)
    assert np.allclose(vtu["cell_data"]["von_mises"], result.von_mises)
    xdmf = write_fields(tmp_path / "plate.xdmf", result)
    assert "Tetrahedron_10" in xdmf.read_text()
    assert (tmp_path / "plate_stress_11.raw").stat().st_size == 8 * mesh.mesh.n_elements
    inp = write_abaqus(tmp_path / "plate.inp", result)
    read = meshio.read(inp, file_format="abaqus")
    assert read.points.shape == mesh.mesh.nodes.shape
    assert len(read.cells_dict["tetra10"]) == mesh.mesh.n_elements
    assert {"CLAMP_X", "CLAMP_Y", "CLAMP_Z"} <= set(read.point_sets)
    text = inp.read_text()
    constants = abaqus_anisotropic(material.part_stiffness)
    block = text.split("*ELASTIC, TYPE=ANISOTROPIC\n")[1].split("*")[0]
    assert np.allclose([float(v) for v in block.replace("\n", ",").split(",") if v.strip()],
                       constants, rtol=1e-11)  # fmt: skip
    loads = {}
    for section in text.split("*CLOAD\n")[1:]:
        for line in section.split("*")[0].strip().splitlines():
            _, dof, value = line.split(",")
            loads[int(dof)] = loads.get(int(dof), 0.0) + float(value)
    total = sum(v for k, v in result.loads.items())
    assert np.allclose([loads.get(d, 0.0) for d in (1, 2, 3)], total, rtol=1e-10, atol=1e-12)
    assert "TOP_SURF" in text and "*SURFACE" in text
    assert "*NODE FILE" in write_calculix(tmp_path / "plate_ccx.inp", result).read_text()
    files = write_code_aster(tmp_path / "aster", result, name="plate")
    aster = read_aster_mesh(files[0])
    assert {"SOLID_1", "TOP", "PULL"} <= set(aster["groups_ma"])
    assert {"CLAMP_X", "CLAMP_Y", "CLAMP_Z"} <= set(aster["groups_no"])
    comm = files[1].read_text()
    assert "ELAS_ORTH=_F(E_L=" in comm and "PESANTEUR" in comm and "PRES_REP" in comm
    euler = matrix_to_euler(material.rotation)[0]
    assert np.allclose(euler, [20.0, 30.0, 10.0])
    assert f"ANGL_EULER={_tuple(euler)}" in comm
    coupled = cubic.copy()
    coupled[0, 5] = coupled[5, 0] = 10.0
    other = analyze(mesh, EffectiveMaterial(coupled), conditions[:3], local=False)
    with pytest.raises(ValueError, match="orthotropic"):
        write_code_aster(tmp_path / "aster2", other)


def _small_template(tmp_path) -> dict:
    """The template of a structure at small sizes (a coarse mesh, a cell of 16 voxels)."""
    import yaml

    text = read_templates()["structure_gyroid_beam"]
    data = yaml.safe_load(text)
    data["structure"]["mesh"] = {"size": 10.0, "order": 2}
    data["structure"]["material"]["architecture"]["voxels"] = 16
    data["structure"]["fill"]["resolution"] = 48
    data["outputs"]["directory"] = str(tmp_path / "out")
    data["outputs"]["fields"] = ["vtu", "xdmf"]
    data["outputs"]["solvers"] = ["abaqus", "calculix", "code_aster"]
    return data


def test_template_run_from_the_command_line(tmp_path, capsys):
    """``morphogen structure`` of the template (smaller): the part written and read, the
    gyroid homogenized, the reactions balancing the loads, the local stresses against the
    yield strength of 316L of the library, the files written, the beam filled."""
    import yaml

    data = _small_template(tmp_path)
    path = tmp_path / "beam.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert cli.main(["structure", str(path), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    results = summary["results"]
    clamp = np.asarray(results["reactions"]["clamp"])
    loads = sum(np.asarray(v) for v in results["loads"].values())
    assert np.allclose(clamp + loads, 0.0, atol=1e-8 * np.abs(loads).max())
    assert summary["part"]["volume"] == pytest.approx(120 * 30 * 20 - math.pi * 36 * 30)
    assert all(p["strength"] == pytest.approx(170.0) for p in results["local"])
    for key in ("vtu", "xdmf", "abaqus", "calculix", "code_aster"):
        assert key in summary["files"]
    fill = summary["fill"]
    assert fill["relative_density"] < fill["fraction"] < 0.6  # the infill and its shell
    assert (tmp_path / "out" / "filled.stl").is_file()
    assert cli.main(["structure", str(path)]) == 0
    assert "safety factor" in capsys.readouterr().out


def _two_solids(path, names) -> None:
    """The STEP file of two boxes side by side, of 2 and 1 mm, with the names of their products."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("two")
        gmsh.model.occ.addBox(0, 0, 0, 2, 1, 1)
        gmsh.model.occ.addBox(2, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    text = path.read_text(encoding="latin-1")
    product = r"PRODUCT\('Open CASCADE STEP translator [\d.]+ \d+\.\d+',\s*'[^']*'"  # (2.1, 2.2)
    for name in names:
        text = re.sub(product, f"PRODUCT('{name}','{name}'", text, count=1)
    path.write_text(text, encoding="latin-1")


@pytest.mark.parametrize(
    "names", [("left", "right"), ("1", "0"), ("2026", "2027"), ("1.10", "007")]
)
def test_each_solid_has_the_material_of_its_name(names, tmp_path):
    """A name written like a number is that name: the solids named 1 and 0 took the materials of
    each other, by their numbers in the file, and those named by a year found none."""
    from morphogen.structures.run import load_structure_config, run_structure

    _two_solids(tmp_path / "part.step", names)
    young = dict(zip(names, (1000.0, 9000.0), strict=True))
    (tmp_path / "part.yaml").write_text(
        "structure:\n  part: part.step\n  mesh: {size: 0.7}\n  materials:\n"
        + "".join(f"    {n}: {{young: {e}, poisson: 0.3}}\n" for n, e in young.items())
        + "  conditions:\n"
        "    - {type: fixed, where: {plane: {x: min}}}\n"
        "    - {type: force, where: {plane: {x: max}}, value: [1, 0, 0]}\n"
        "outputs: {directory: out, fields: false}\n",
        encoding="utf-8",
    )
    run_structure(load_structure_config(tmp_path / "part.yaml"))
    data = json.loads((tmp_path / "out" / "structure.json").read_text(encoding="utf-8"))
    given = [m["engineering"]["E1"] for m in data["materials"]]
    assert given == pytest.approx([1000.0, 9000.0])  # (that of 2 mm first)


def test_fill_fraction_against_its_target(steps):
    """A cube of 40 mm filled with a gyroid sheet of cells of 10 mm at 30 %: its fraction
    near 0.3; with a wall of 2 mm, near 1 - 0.7 (36/40)³."""
    from morphogen.io.cad import read_cad
    from morphogen.structures.run import fill_part

    cube = read_cad(shape_step(steps["folder"] / "cube.step", {"box": {"size": 40.0}}))
    gyroid = {"type": "tpms", "surface": "gyroid", "variant": "sheet", "cell_size": 10.0,
              "volume_fraction": 0.3}  # fmt: skip
    folder = steps["folder"] / "filled"
    plain = fill_part(cube, gyroid, resolution=64, directory=folder, formats=["stl", "3mf"])
    assert plain["fraction"] == pytest.approx(0.3, abs=0.015)
    walled = fill_part(cube, gyroid, shell=2.0, resolution=64, directory=folder)
    assert walled["fraction"] == pytest.approx(1 - 0.7 * (36 / 40) ** 3, abs=0.015)
    assert (folder / "filled.3mf").is_file()


def test_configuration_errors(tmp_path):
    from morphogen.config import ConfigError, load_config
    from morphogen.structures.run import load_structure_config

    data = _small_template(tmp_path)
    cfg = load_structure_config(data)
    assert cfg.mesh["order"] == 2 and cfg.solvers == ["abaqus", "calculix", "code_aster"]
    with pytest.raises(ConfigError, match="morphogen structure"):
        load_config(data)
    bad = json.loads(json.dumps(data))
    bad["structure"]["colour"] = 1
    with pytest.raises(ConfigError, match="unknown keys"):
        load_structure_config(bad)
    bad = json.loads(json.dumps(data))
    bad["structure"]["conditions"][0]["type"] = "glue"
    with pytest.raises(ConfigError, match="glue"):
        load_structure_config(bad)
    bad = json.loads(json.dumps(data))
    bad["outputs"]["solvers"] = ["nastran"]
    with pytest.raises(ConfigError, match="solvers"):
        load_structure_config(bad)
    bad = json.loads(json.dumps(data))
    del bad["structure"]["material"]
    with pytest.raises(ConfigError, match="material"):
        load_structure_config(bad)
