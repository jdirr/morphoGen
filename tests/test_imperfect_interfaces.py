"""Phases tied by springs, sliding, or kept apart by a contact resistance (theory.md §473)."""

import json

import numpy as np
import pytest

import morphogen as mg
from morphogen.config import ConfigError, load_config
from morphogen.homogenization import Interface, Loading, Material, homogenize, phase_interaction
from morphogen.homogenization.apparent import make_problem
from morphogen.homogenization.bloch import voxel_tet_mesh
from morphogen.homogenization.interfaces import InterfaceElasticProblem, interface_laws
from morphogen.image import VoxelImage
from morphogen.mesh.conforming import conforming_mesh
from morphogen.models.tpms import TPMS
from morphogen.models.union import PrimitiveUnion
from morphogen.pipeline import read_rows, run
from morphogen.primitives import Spheres

MATRIX = Material(1.0, 0.3, conductivity=1.0)
STIFF = Material(10.0, 0.2, conductivity=10.0)
CUBE = mg.Domain((1.0, 1.0, 1.0), True)


def _layers(phases=(0, 1, 1, 0), width=0.25):
    """A periodic column of layers normal to z, of equal thicknesses, of a height of 1."""
    data = np.zeros((2, 2, len(phases)), dtype=np.uint8) + np.array(phases, dtype=np.uint8)
    image = VoxelImage(data, spacing=(width, width, 1 / len(phases)), periodic=(True,) * 3)
    return voxel_tet_mesh(image).quadratic()


def _spheres(fraction, size, **options):
    radius = (3 * fraction / (4 * np.pi)) ** (1 / 3)
    micro = PrimitiveUnion(CUBE, Spheres(np.array([[0.5] * 3]), np.array([radius])))
    return conforming_mesh(micro, size=size, order=2, periodic=True, **options), radius


@pytest.mark.parametrize("bc, phases", [("periodic", (0, 1, 1, 0)), ("mixed", (0, 1, 1, 0)),
                                        ("periodic", (1, 1, 0, 0))])  # fmt: skip
def test_springs_in_series(bc, phases):
    """Layers and the springs between them are in series, across them and in shear; a tangential
    stiffness of zero carries no shear, an infinite one lets nothing slip. The interfaces are
    inside the cell, or one of them on its faces."""
    mesh = _layers(phases)
    materials = {0: MATRIX, 1: STIFF}
    moduli = [(lam + 2 * mu, mu) for lam, mu in (MATRIX.lame, STIFF.lame)]
    for law in (Interface(3.0, 0.5), Interface(3.0), Interface(tangential=0.0)):
        problem = make_problem(mesh, materials, "elastic", bc, interfaces=law)
        assert problem.interface_area() == pytest.approx(2.0)
        for component, k in ((2, law.normal), (3, law.tangential)):
            strain = np.eye(6)[component]
            found = problem.solve(Loading.strain(strain))
            each = sum(0.5 / m[0 if component == 2 else 1] for m in moduli)
            expected = 0.0 if k == 0.0 else 1.0 / (each + 2.0 / k)
            stress = found.stress[2, 2] if component == 2 else found.stress[1, 2]
            assert stress == pytest.approx(expected, rel=1e-6, abs=1e-6)
            # Hill's lemma: the energy of the phases and of the springs
            assert found.energy == pytest.approx(expected, rel=1e-6, abs=1e-6)
    resistive = make_problem(mesh, materials, "thermal", bc, interfaces={"resistance": 0.3})
    found = resistive.solve(Loading.gradient([0, 0, 1]))
    assert -found.stress[2] == pytest.approx(1 / (0.5 / 1 + 0.5 / 10 + 2 * 0.3), rel=1e-8)


def test_imposed_stresses():
    """Under an imposed stress or flux, the strain counts the openings of the interfaces."""
    mesh, materials = _layers(), {0: MATRIX, 1: STIFF}
    stress = Loading.stress([0, 0, 1, 0, 0, 0])
    strains = {}
    for law in (Interface(), Interface(4.0, 1.0)):
        problem = make_problem(mesh, materials, "elastic", "subc", interfaces=law)
        found = problem.solve(stress)
        strains[law] = found.strain[2, 2]
        assert found.energy == pytest.approx(found.strain[2, 2], rel=1e-8)
    assert strains[Interface(4.0, 1.0)] - strains[Interface()] >= 2 / 4.0 - 1e-9
    problem = make_problem(mesh, materials, "thermal", "subc", interfaces={"resistance": 0.3})
    found = problem.solve(Loading.flux([0, 0, 1]))
    assert -found.strain[2] == pytest.approx(0.55 + 0.6, rel=1e-8)


def test_soft_layer():
    """A thin soft layer between the phases, meshed, and the interface that stands for it."""
    soft, e = Material(0.05, 0.4, conductivity=0.02), 1 / 40
    thick = _layers([0] * 10 + [2] + [1] * 18 + [2] + [0] * 10, width=0.05)
    meshed = homogenize(thick, {0: MATRIX, 1: STIFF, 2: soft},
                        properties=["stiffness", "conductivity_tensor"])  # fmt: skip
    law = Interface.layer(e, soft)
    thin = homogenize(_layers(), {0: MATRIX, 1: STIFF}, interfaces=law,
                      properties=["stiffness", "conductivity_tensor"])  # fmt: skip
    c, c0 = (r["stiffness.periodic"]["tensor"] for r in (thin, meshed))
    # (the layers take the place of the phase 1)
    assert c[2, 2] == pytest.approx(c0[2, 2], rel=0.02)
    assert c[3, 3] == pytest.approx(c0[3, 3], rel=0.02)
    k, k0 = (r["conductivity_tensor.periodic"]["tensor"] for r in (thin, meshed))
    assert k[2, 2] == pytest.approx(k0[2, 2], rel=0.01)


def test_spheres_with_a_contact_resistance():
    """Conductivity of spheres with a contact resistance: Hasselman and Johnson (1987). Above
    the critical radius of resistance ``a = R k k_m / (k - k_m)``, spheres conducting ten times
    better than the matrix make the composite conduct less than it."""
    mesh, a = _spheres(0.1, 0.25)
    f = mesh.phase_fractions()[1]
    found = {}
    for resistance in (0.0, 0.05, 0.9 * a, np.inf):
        problem = make_problem(mesh, {0: MATRIX, 1: STIFF}, "thermal",
                               interfaces=Interface(resistance=resistance))  # fmt: skip
        found[resistance] = -problem.solve(Loading.gradient([1, 0, 0])).stress[0]
        seen = 10.0 / (1 + 10.0 * resistance / a)  # the sphere and its resistance
        maxwell = 1 + f * (seen - 1) / (1 + (1 - f) * (seen - 1) / 3)
        assert found[resistance] == pytest.approx(maxwell, rel=5e-4)
    assert found[0.9 * a] == pytest.approx(1.0, abs=1e-3)  # (the critical radius)


def test_spheres_tied_by_springs():
    """Bulk modulus of spheres tied by springs (the sphere and its springs are in series); it
    does not see a slip, and without stiffness the spheres are pores."""
    mesh, a = _spheres(0.1, 0.25)
    f = mesh.phase_fractions()[1]
    (k, g), (k1, _) = MATRIX.moduli(), STIFF.moduli()
    for law in (Interface(5.0, 1.0), Interface(tangential=0.0), Interface(0.0, 0.0)):
        problem = make_problem(mesh, {0: MATRIX, 1: STIFF}, "elastic", interfaces=law)
        found = np.trace(problem.solve(Loading.strain([1, 1, 1, 0, 0, 0])).stress) / 9
        seen = 1 / (1 / k1 + 3 / (law.normal * a)) if law.normal else 0.0
        expected = k + f * (seen - k) / (1 + (1 - f) * (seen - k) / (k + 4 * g / 3))
        assert found == pytest.approx(expected, rel=5e-4)


@pytest.mark.parametrize("slip, intrinsic", [(1.0, 1.25), (np.inf, 1.0)])
def test_rigid_spheres_that_slip(slip, intrinsic):
    """The shear modulus of an incompressible matrix with few rigid spheres goes as the
    viscosity of a suspension: 2.5 (1 + 2 b/a) / (1 + 5 b/a) per volume of spheres for a slip
    length b (Einstein's 2.5 without slip, 1 for spheres that slide freely)."""
    mesh, a = _spheres(0.02, 0.3)
    f = mesh.phase_fractions()[1]
    soft, rigid = Material(2.9990, 0.4995), Material(1e4, 0.3)
    g = soft.shear
    problem = InterfaceElasticProblem(mesh, {0: soft, 1: rigid}, interfaces=Interface(
        tangential=g / (slip * a)), integration="bbar", tol=1e-6)  # fmt: skip
    shear = problem.solve(Loading.strain([0, 0, 0, 1, 0, 0])).stress[1, 2]
    other = problem.solve(Loading.strain([1, -1, 0, 0, 0, 0])).stress
    mean = (3 * shear + 2 * (other[0, 0] - other[1, 1]) / 4) / 5 / g - 1
    assert mean / f / (1 + 0.4 * mean) == pytest.approx(intrinsic, rel=0.02)


def test_between_the_sum_and_the_bond():
    """Interfaces of growing stiffness lead from the sum of the phases alone to the bonded
    composite; the sliding phases, which share the normal stresses, are in between."""
    micro = TPMS(surface="gyroid", volume_fraction=0.5).generate(CUBE)
    mesh = conforming_mesh(micro, size=0.3, periodic=True)
    materials = {0: Material(0.05, 0.45), 1: Material(1.0, 0.36)}
    apart = phase_interaction(mesh, materials, interfaces=Interface(0.0, 0.0), tol=1e-6)
    young = [apart.moduli("x")["bonded"]]
    for law in (Interface(0.1, 0.01), Interface(tangential=0.0), Interface()):
        found = homogenize(mesh, materials, interfaces=law, properties=["stiffness"], tol=1e-6)
        young.append(1 / found["stiffness.periodic"]["compliance"][0, 0])
    assert young[0] == pytest.approx(apart.moduli("x")["sum"], rel=1e-3)
    assert young[0] < young[1] < young[2] < young[3]


def test_pairs_of_phases():
    """An interface between two of three phases; the others stay bonded."""
    mesh = _layers((0, 1, 2, 0))
    materials = {0: MATRIX, 1: STIFF, 2: MATRIX}
    bonded = 1 / (0.75 / 1 + 0.25 / 10)
    found = homogenize(mesh, materials, properties=["conductivity_tensor"],
                       interfaces={"1-2": {"resistance": 0.5}})  # fmt: skip
    k = found["conductivity_tensor.periodic"]["tensor"]
    assert k[2, 2] == pytest.approx(1 / (1 / bonded + 0.5), rel=1e-8)
    assert interface_laws({(2, 1): {"normal": 3}}) == {(1, 2): Interface(normal=3.0)}


def test_refusals():
    mesh, materials = _layers(), {0: MATRIX, 1: STIFF}
    with pytest.raises(ValueError, match="normal is zero or more"):
        Interface(normal=-1.0)
    with pytest.raises(ValueError, match="unknown"):
        interface_laws({"stiffness": 1.0})
    with pytest.raises(ValueError, match="pair of two phases"):
        interface_laws({"1-1": {"normal": 1.0}})
    with pytest.raises(ValueError, match="tetrahedral mesh"):
        homogenize(VoxelImage(np.zeros((4, 4, 4), np.uint8)), materials, interfaces={"normal": 1.0})
    paths = {"pull": {"times": [0, 1], "strain": {"11": [0, 0.01]}}}
    with pytest.raises(ValueError, match="nonlinear"):
        homogenize(mesh, materials, interfaces={"normal": 1.0}, paths=paths, properties=[])


def _study(folder, **changes) -> dict:
    return {
        "model": {"type": "hardcore_spheres", "radius": 0.24, "volume_fraction": 0.057},
        "domain": {"size": 1.0, "periodic": True},
        "mesh": {"size": 0.3, "order": 1},
        "homogenization": {
            "materials": {0: {"young": 1, "poisson": 0.3}, 1: {"young": 10, "poisson": 0.2}},
            "properties": ["stiffness"],
            "interfaces": {"0-1": {"normal": 0.3, "tangential": 0.05}},
            **changes,
        },
        "outputs": {"directory": str(folder), "name": "cell"},
    }


def test_configuration(tmp_path):
    """The interfaces of a configuration: stiff spheres tied by soft springs leave the composite
    softer than its matrix. What the solvers do not follow is refused."""
    found = {}
    for name, change in (("springs", {}), ("bonded", {"interfaces": None})):
        out = run(load_config(_study(tmp_path / name, **change)))
        found[name] = float(read_rows(out / "results.csv")[0]["stiffness.periodic.C11"])
    lam, mu = MATRIX.lame
    assert found["springs"] < 0.97 * (lam + 2 * mu) < 1.03 * (lam + 2 * mu) < found["bonded"]
    swelling = {0: {"young": 1, "poisson": 0.3, "swelling": 1e-3}, 1: "void"}
    for change, message in (
        ({"interfaces": {"normal": -1}}, "zero or more"),
        ({"properties": ["swelling"], "materials": swelling}, "linear properties"),
        ({"method": "fft"}, "conforming mesh"),
    ):
        with pytest.raises(ConfigError, match=message):
            load_config(_study(tmp_path, **change) | {"voxels": {"voxel_size": 0.1}})


def test_command_line(tmp_path):
    from morphogen import cli, io

    io.save_mesh(_layers(), tmp_path / "layers.vtu")
    phases = "0: {young: 1, poisson: 0.3}\n1: {young: 10, poisson: 0.2}\n"
    (tmp_path / "phases.yaml").write_text(phases, encoding="utf-8")
    report = tmp_path / "report.json"
    arguments = ["--materials", str(tmp_path / "phases.yaml"), "--property", "stiffness",
                 "--periodic", "--imperfect", "0-1=normal:3,tangential:0.5"]  # fmt: skip
    assert cli.main(["homogenize", str(tmp_path / "layers.vtu"), *arguments,
                     "-o", str(report)]) == 0  # fmt: skip
    text = json.loads(report.read_text(encoding="utf-8"))
    tensor = np.array(_find(text, "tensor"))
    lame = [m.lame for m in (MATRIX, STIFF)]
    expected = 1 / (sum(0.5 / (a + 2 * b) for a, b in lame) + 2 / 3)
    assert tensor[2, 2] == pytest.approx(expected, rel=1e-6)
    options = cli._imperfect_interfaces
    assert options(["normal:3,resistance:0.1"]) == {"normal": 3.0, "resistance": 0.1}
    assert options(["0-1=normal:3", "0-2=tangential:0"]) == {
        "0-1": {"normal": 3.0}, "0-2": {"tangential": 0.0}}  # fmt: skip
    with pytest.raises(ValueError, match="KEY:NUMBER"):
        options(["normal"])
    with pytest.raises(ValueError, match="once for each pair"):
        options(["normal:3", "tangential:1"])


def _find(data, key):
    """The first value of a key in nested mappings."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        found = [_find(v, key) for v in data.values()]
        return next((v for v in found if v is not None), None)
    return None
