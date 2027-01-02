"""The buckling of parts (morphogen.structures.buckling): columns whose factors are known (Euler;
under their own weight; under a weight above or below their end; shortened or heated between two
walls), the geometric stiffness of a uniform stress, and CalculiX on the same mesh where ccx is
found."""

import json

import numpy as np
import pytest
from scipy.optimize import brentq

gmsh = pytest.importorskip("gmsh")

from morphogen import cli  # noqa: E402
from morphogen.config import ConfigError  # noqa: E402
from morphogen.homogenization.eigen import largest_ratios  # noqa: E402
from morphogen.io.cad import mesh_cad, shape_step  # noqa: E402
from morphogen.io.calculix import ccx_executable, read_buckling_factors  # noqa: E402
from morphogen.structures import (  # noqa: E402
    EffectiveMaterial,
    StructuralProblem,
    buckling_factors,
    buckling_with_calculix,
    displacement,
    fixed,
    force,
    gravity,
    mass,
)
from morphogen.structures.buckling import geometric_stiffness  # noqa: E402
from morphogen.structures.exports import write_abaqus, write_calculix  # noqa: E402
from morphogen.structures.run import load_structure_config  # noqa: E402

needs_ccx = pytest.mark.skipif(ccx_executable() is None, reason="CalculiX (ccx) is not found")
YOUNG, DENSITY = 70e3, 2.7e-9
ALUMINIUM = EffectiveMaterial.isotropic(YOUNG, 0.3, density=DENSITY)
#: A column of section 1 x 1.5 mm, 24 mm long: it bends about y first
WIDTH, THICK, LONG = 1.0, 1.5, 24.0
AREA = WIDTH * THICK
INERTIA = THICK * WIDTH**3 / 12
FOOT, END = {"plane": {"z": "min"}}, {"plane": {"z": "max"}}
MIDDLE = [0.5 * WIDTH, 0.5 * THICK]


@pytest.fixture(scope="module")
def column(tmp_path_factory):
    path = tmp_path_factory.mktemp("column") / "column.step"
    shape_step(path, {"box": {"size": [WIDTH, THICK, LONG]}})
    return mesh_cad(path, size=1.0, order=2)


def test_the_geometric_stiffness_of_a_uniform_stress(tmp_path):
    """Stretched, a block with a curved hole has the energy of its stress times the squares of the
    gradients: for a displacement linear in the positions, their integrals over the volume."""
    path = tmp_path / "block.step"
    shape_step(path, {"box": {"size": [4, 3, 2]},
                      "holes": [{"center": [2, 1.5], "radius": 0.8, "axis": "z"}]})  # fmt: skip
    problem = StructuralProblem(mesh_cad(path, size=1.0, order=2, curvature=8), ALUMINIUM)
    x = problem.mesh.nodes
    strain = np.array([[2e-3, 4e-4, 0], [4e-4, -1e-3, 3e-4], [0, 3e-4, 5e-4]])
    shear = YOUNG / 2.6
    stress = 2 * shear * strain + YOUNG * 0.3 / (1.3 * 0.4) * np.trace(strain) * np.eye(3)
    k = geometric_stiffness(problem, x @ strain)
    volume = problem.mesh.volumes()
    assert k.shape == (len(x), len(x)) and abs(k - k.T).max() < 1e-9 * abs(k).max()
    found = x.T @ (k @ x)
    exact = stress * (24 - np.pi * 0.64 * 2)
    np.testing.assert_allclose(found, exact, atol=2e-3 * np.abs(exact).max())
    assert np.abs(volume).sum() < 24  # (the hole is there)
    np.testing.assert_allclose(k @ np.ones(len(x)), 0.0, atol=1e-9 * abs(k).max())


def test_a_column_under_its_own_weight(column):
    """Greenhill (1881): q L³ = 7.8373 E I for a column held at its foot."""
    pull = 1e6
    problem = StructuralProblem(column, ALUMINIUM, [fixed(FOOT), gravity([0, 0, -pull])])
    found = buckling_factors(problem, 3)
    exact = 7.8373 * YOUNG * INERTIA / (DENSITY * AREA * pull * LONG**3)
    assert found.critical == pytest.approx(exact, rel=6e-3) and found.critical > exact
    assert found.factors[1] == pytest.approx(exact * (THICK / WIDTH) ** 2, rel=1.5e-2)
    # it gives way at its end, along its thin side
    shape = found.shapes[0]
    assert np.linalg.norm(shape, axis=1).max() == pytest.approx(1.0)
    assert found.places[0, 2] == pytest.approx(LONG)
    assert np.abs(shape[:, 0]).max() > 0.99 and np.abs(shape[:, 1]).max() < 0.02
    assert found.reversed is None or found.reversed > 2 * found.critical
    data = json.loads(json.dumps(found.summary()))
    assert data["critical"] == found.critical and data["solver"]["error"] < 1e-7


def critical_load(rise):
    """Euler's load of a column whose weight is ``rise`` above its end, joined to it."""

    def zero(k):
        return np.cos(k * LONG) - k * rise * np.sin(k * LONG)

    half = 0.5 * np.pi / LONG
    k = half if rise == 0 else brentq(zero, *((1e-6, half) if rise > 0 else
                                              (half, 2 * half - 1e-9)))  # fmt: skip
    return YOUNG * INERTIA * k**2


@pytest.mark.parametrize("rise", [0.0, 6.0, -6.0])
def test_a_weight_above_or_below_the_end_of_a_column(column, rise):
    """The moment of a weight that turns with the end: it is pushed over by one above it, and held
    back by one that hangs below. A carried mass under gravity, or a force at the same point."""
    at, pull = [*MIDDLE, LONG + rise], 1e4
    exact = critical_load(rise)
    weight = 1e-3 * pull
    light = EffectiveMaterial.isotropic(YOUNG, 0.3, density=1e-15)
    held = [fixed(FOOT), mass(END, 1e-3, at), gravity([0, 0, -pull])]
    borne = StructuralProblem(column, light, held)
    found = buckling_factors(borne, 2)
    assert found.critical == pytest.approx(exact / weight, rel=6e-3)
    pushed = StructuralProblem(column, ALUMINIUM, [fixed(FOOT), force(END, [0, 0, -weight], at=at)])
    assert buckling_factors(pushed, 1).critical == pytest.approx(found.critical, rel=1e-5)
    still = buckling_factors(pushed, 1, turning=False).critical
    assert still == pytest.approx(critical_load(0.0) / weight, rel=6e-3)


def test_a_tie_is_a_strut_once_its_load_is_reversed(column):
    """The loads in the place of those of a problem, on the same factorization."""
    problem = StructuralProblem(column, ALUMINIUM, [fixed(FOOT), force(END, [0, 0, 20.0])])
    tie = buckling_factors(problem, 2)
    assert np.all(tie.factors < 0) and tie.critical is None
    assert tie.reversed == pytest.approx(critical_load(0.0) / 20.0, rel=6e-3)
    values, _ = problem.prescribed()
    free = np.flatnonzero(np.isnan(values))
    factor = problem._solver(problem.stiffness()[free][:, free].tocsr(), free, "direct", 1e-10)
    strut = buckling_factors(problem, 2, loads=[force(END, [0, 0, -40.0])], factor=factor)
    np.testing.assert_allclose(strut.factors, -0.5 * tie.factors, rtol=1e-5)
    with pytest.raises(ValueError, match="a positive factor to compare"):
        buckling_with_calculix(tie, "nowhere")


def test_a_column_shortened_or_heated_between_two_walls(column):
    """Held at both ends, it buckles at 4 π² E I / L²: shortened by 4 π² I / (A L), or heated by
    as much of its length: the force is the same, whatever brings it."""
    share = 4 * np.pi**2 * INERTIA / (AREA * LONG**2)  # of its length
    down = -1e-3 * LONG
    guided = [fixed(FOOT), displacement(END, {"x": 0.0, "y": 0.0, "z": down})]
    short = StructuralProblem(column, ALUMINIUM, guided)
    # the ends, which cannot swell, count a little in a column this short
    assert buckling_factors(short, 1).critical == pytest.approx(1e3 * share, rel=2.5e-2)
    heated = EffectiveMaterial.isotropic(YOUNG, 0.3, density=DENSITY, expansion=2e-5)
    hot = StructuralProblem(column, heated, [fixed(FOOT), fixed(END)],
                            temperature=np.full(column.mesh.n_nodes, 50.0))  # fmt: skip
    assert buckling_factors(hot, 1).critical == pytest.approx(1e3 * share, rel=3e-2)
    forces = []
    for problem in (short, hot):
        borne = problem.solve(local=False).reactions[problem.conditions[0].label][2]
        forces.append(borne * buckling_factors(problem, 1).critical)
    assert forces[0] == pytest.approx(forces[1], rel=2e-3)
    euler = share * YOUNG * AREA  # and the shear of a column this short (Engesser 1891)
    assert forces[0] == pytest.approx(euler / (1 + 1.2 * euler / (YOUNG / 2.6 * AREA)), rel=1e-2)
    with pytest.raises(ValueError, match="a load, a prescribed"):
        buckling_factors(hot, 1, loads=[])


def test_a_column_that_is_nearly_incompressible(column):
    """Its factor follows the stiffness in bending of its mesh (the mean volume changes of the
    elements soften a coarse one)."""
    rubber = EffectiveMaterial.isotropic(3.0, 0.4999)
    for how in ("bbar", "full"):
        side = StructuralProblem(column, rubber, [fixed(FOOT), force(END, [1e-4, 0, 0])],
                                 integration=how).solve(solver="direct", local=False)  # fmt: skip
        tip = side.displacement[np.isclose(column.mesh.nodes[:, 2], LONG), 0].mean()
        euler = (0.5 * np.pi / LONG) ** 2 * (1e-4 * LONG**3 / 3 / tip)
        pushed = [fixed(FOOT), force(END, [0, 0, -euler])]
        problem = StructuralProblem(column, rubber, pushed, integration=how)
        assert buckling_factors(problem, 1, solver="direct").critical == pytest.approx(
            1, rel=1.5e-2
        )


def test_the_largest_ratios_of_both_signs():
    """Against the dense solution, with double eigenvalues and both signs."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((60, 60))
    k = a @ a.T + 5 * np.eye(60)
    turn = np.linalg.cholesky(k)
    q = np.linalg.qr(rng.standard_normal((60, 60)))[0]
    exact = np.r_[3.0, -2.9, 2.0, 2.0, -1.5, 0.3 * rng.uniform(-1, 1, 55)]
    g = turn @ (q * exact) @ q.T @ turn.T
    jacobi = 1.0 / np.diag(k)
    values, x, info = largest_ratios(lambda v: g @ v, k, 4, lambda r: jacobi * r, tolerance=1e-12)
    np.testing.assert_allclose(values, exact[:4], rtol=1e-9)
    np.testing.assert_allclose(x.T @ k @ x, np.eye(4), atol=1e-8)
    np.testing.assert_allclose(g @ x, k @ x * values, atol=1e-4)
    assert info["iterations"] < 300
    with pytest.raises(ValueError, match="61 eigenvalues"):
        largest_ratios(lambda v: g @ v, k, 61, lambda r: r)


@pytest.mark.parametrize("others", [0.0, 1e-9])
def test_fewer_ratios_than_asked_are_told(others, caplog):
    """A numerator of two directions, the others zero or far smaller, with a rough preconditioner
    and with the inverse."""
    rng = np.random.default_rng(2)
    a = rng.standard_normal((60, 60))
    k = a @ a.T + 5 * np.eye(60)
    turn = np.linalg.cholesky(k) @ np.linalg.qr(rng.standard_normal((60, 60)))[0]
    g = (turn * np.r_[3.0, -2.0, others * rng.uniform(0.5, 1, 58)]) @ turn.T
    diagonal, inverse = np.diag(k), np.linalg.inv(k)
    for approximate in (lambda r: r / diagonal, lambda r: inverse @ r):
        values, x, _ = largest_ratios(lambda v: g @ v, k, 4, approximate)
        np.testing.assert_allclose(values[:2], [3.0, -2.0], rtol=1e-7)
        assert np.all(np.abs(values[2:]) <= 1.01 * others + 1e-12) and len(values) == x.shape[1]
        assert (len(values) == 4 and others) or "the buckling: " in caplog.text
        caplog.clear()
    with pytest.raises(ValueError, match="G is zero"):
        largest_ratios(lambda v: 0.0 * v, k, 1, lambda r: r)


def test_what_cannot_buckle(column, tmp_path, caplog):
    with pytest.raises(ValueError, match="a load, a prescribed"):
        buckling_factors(StructuralProblem(column, ALUMINIUM, [fixed(FOOT)]))
    with pytest.raises(ValueError, match="rigid"):
        buckling_factors(StructuralProblem(column, ALUMINIUM, [force(END, [0, 0, -1])]))
    pushed = StructuralProblem(column, ALUMINIUM, [fixed(FOOT), force(END, [0, 0, -1])])
    with pytest.raises(ValueError, match="one buckling factor"):
        buckling_factors(pushed, 0)
    with pytest.raises(ValueError, match="loads: forces"):
        buckling_factors(pushed, loads=[fixed(FOOT)])
    # 4-node tetrahedra hardly bend: a warning, and far too high a factor
    path = tmp_path / "column.step"
    shape_step(path, {"box": {"size": [WIDTH, THICK, LONG]}})
    coarse = mesh_cad(path, size=1.0, order=1)
    found = buckling_factors(StructuralProblem(coarse, ALUMINIUM, pushed.conditions), 1)
    assert found.critical > 1.5 * critical_load(0.0) and "too stiff in bending" in caplog.text


def test_files_of_the_buckling(column, tmp_path):
    pushed = StructuralProblem(column, ALUMINIUM, [fixed(FOOT), force(END, [0, 0, -1])])
    text = write_abaqus(tmp_path / "a.inp", pushed, buckling=3).read_text()
    assert "*STEP\n*BUCKLE\n3\n" in text and "*CLOAD" in text and "*STATIC" not in text
    text = write_calculix(tmp_path / "c.inp", pushed, buckling=2).read_text()
    assert "*STEP\n*BUCKLE\n2, 1e-5\n" in text and text.endswith("*NODE FILE\nU\n*END STEP\n")
    with pytest.raises(ValueError, match="not both"):
        write_abaqus(tmp_path / "a.inp", pushed, buckling=3, modes=3)
    moved = StructuralProblem(column, ALUMINIUM, [fixed(FOOT), displacement(END, {"z": -0.1})])
    with pytest.raises(ValueError, match="without a temperature"):
        write_abaqus(tmp_path / "a.inp", moved, buckling=3)
    (tmp_path / "x.dat").write_text(
        "\n     B U C K L I N G   F A C T O R   O U T P U T\n\n MODE NO       BUCKLING\n"
        "                FACTOR\n\n      1   0.2609197E+03\n"
        "      2  -0.2609233E+03\n\n 3 1.0\n")  # fmt: skip
    assert read_buckling_factors(tmp_path / "x.dat").tolist() == [260.9197, -260.9233]
    (tmp_path / "x.dat").write_text("")
    with pytest.raises(ValueError, match="no table of buckling"):
        read_buckling_factors(tmp_path / "x.dat")


@needs_ccx
def test_the_buckling_of_calculix(column, tmp_path):
    """The factors of CalculiX on the same mesh, to the seven digits that it writes; the force at
    a point away from the end does not turn in its nodal forces, nor then in the comparison."""
    at = [*MIDDLE, LONG + 6.0]
    pushed = StructuralProblem(column, ALUMINIUM, [
        fixed(FOOT), gravity([0, 0, -1e5]), force(END, [0, 0, -10.0], at=at)])  # fmt: skip
    found = buckling_factors(pushed, 2)
    check = buckling_with_calculix(found, tmp_path)
    assert check.difference < 2e-6 and check.summary()["difference"] == check.difference
    assert check.factors[0] > 1.3 * found.critical


# -- configurations --------------------------------------------------------------------------------


def test_configuration_with_buckling(tmp_path, capsys):
    """The factors beside the static analysis, said aloud when the part buckles."""
    load = 1.25 * critical_load(0.0)
    config = {
        "structure": {
            "part": {"box": {"size": [WIDTH, THICK, LONG]}},
            "unit": "millimeter",
            "mesh": {"size": 2.0, "order": 2},
            "material": {"young": YOUNG, "poisson": 0.3},
            "buckling": 2,
            "conditions": [{"type": "fixed", **FOOT},
                           {"type": "force", **END, "value": [0, 0, -load]}],
        },
        "outputs": {"directory": "out", "solvers": ["calculix"]},
    }  # fmt: skip
    path = tmp_path / "part.json"
    path.write_text(json.dumps(config))
    assert cli.main(["structure", str(path)]) == 0
    said = capsys.readouterr().out
    assert "buckling factors of the loads: 0.8" in said and "THE PART BUCKLES" in said
    data = json.loads((tmp_path / "out" / "structure.json").read_text())
    assert data["buckling"]["critical"] == pytest.approx(0.8, rel=1e-2) and "results" in data
    for name in ("structure_buckling.vtu", "structure_calculix_buckling.inp"):
        assert (tmp_path / "out" / name).stat().st_size > 0
    for wrong in (0, True, 1.5):
        config["structure"]["buckling"] = wrong
        with pytest.raises(ConfigError, match="the number of buckling factors"):
            load_structure_config(config)
    config["structure"].update(buckling=2, modes=1, conditions=[{"type": "fixed", **FOOT}])
    config["structure"]["material"]["density"] = DENSITY
    path.write_text(json.dumps(config))
    assert cli.main(["structure", str(path), "-o", str(tmp_path / "none")]) != 0
    assert "structure.buckling: a part that is loaded" in capsys.readouterr().err
