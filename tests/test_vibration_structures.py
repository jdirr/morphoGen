"""The natural frequencies of parts and the masses that they carry (morphogen.structures.
vibration, connections; morphogen.homogenization.eigen): the closed forms of a discrete
Laplacian, of a box between frictionless walls, of Lamb's free sphere and of a bar with a
mass at its end; the exact stress of a bar under a force away from its axis; NAFEMS FV32;
and CalculiX on the same mesh where ccx is found."""

import json

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import splu
from scipy.special import spherical_jn

gmsh = pytest.importorskip("gmsh")

from morphogen import cli  # noqa: E402
from morphogen.config import ConfigError  # noqa: E402
from morphogen.homogenization.eigen import lowest_modes  # noqa: E402
from morphogen.io.cad import mesh_cad, shape_step  # noqa: E402
from morphogen.io.calculix import ccx_executable  # noqa: E402
from morphogen.structures import (  # noqa: E402
    Condition,
    EffectiveMaterial,
    StructuralProblem,
    analyze,
    centrifugal,
    fixed,
    force,
    gravity,
    mass,
    modes_with_calculix,
    natural_modes,
    solve_with_calculix,
)
from morphogen.structures.exports import write_abaqus, write_code_aster  # noqa: E402
from morphogen.structures.run import load_structure_config, run_structure  # noqa: E402
from morphogen.structures.verification import FV32, verify  # noqa: E402

needs_ccx = pytest.mark.skipif(ccx_executable() is None, reason="CalculiX (ccx) is not found")
ALUMINIUM = EffectiveMaterial.isotropic(68900.0, 0.33, density=2.7e-9, name="aluminium")


@pytest.fixture(scope="module")
def bracket(tmp_path_factory):
    """A plate 60 x 20 x 4 mm with a hole of 6 mm at an end and two of 4 mm at the other."""
    holes = [{"center": [8, 10], "radius": 3, "axis": "z"},
             {"center": [50, 5], "radius": 2, "axis": "z"},
             {"center": [50, 15], "radius": 2, "axis": "z"}]  # fmt: skip
    path = tmp_path_factory.mktemp("bracket") / "bracket.step"
    shape_step(path, {"box": {"size": [60, 20, 4]}, "holes": holes})
    return mesh_cad(path, size=8.0, order=2, curvature=8)


def bore(x, y, radius):
    return {"cylinder": {"center": [x, y, 0], "axis": "z", "radius": radius}}


# -- the eigenvalues -------------------------------------------------------------------------------


def _laplacian(n: int, free: bool) -> tuple[sp.csr_matrix, np.ndarray]:
    """The Laplacian of a cube of n³ masses and springs, held at its walls or free, and its
    eigenvalues, many of them double or triple."""
    line = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tolil()
    k = np.arange(n) if free else np.arange(1, n + 1)
    values = 4 * np.sin(0.5 * np.pi * k / (n if free else n + 1)) ** 2
    if free:
        line[0, 0] = line[-1, -1] = 1.0
    cube = sp.kronsum(sp.kronsum(line, line), line).tocsr()
    return cube, np.sort(np.add.outer(np.add.outer(values, values), values).ravel())


def test_lowest_modes_of_a_discrete_laplacian():
    """The eigenvalues, triple ones among them, with a factorization and with a poor
    preconditioner; the constants of a free cube left out; the vectors of unit mass."""
    k, exact = _laplacian(12, free=False)
    values, x, info = lowest_modes(k, sp.identity(12**3, format="csr"), 7, splu(k.tocsc()).solve)
    np.testing.assert_allclose(values, exact[:7], rtol=1e-9)
    np.testing.assert_allclose(x.T @ x, np.eye(7), atol=1e-10)
    assert info["iterations"] < 20
    again = lowest_modes(k, sp.identity(12**3), 7, splu(k.tocsc()).solve, start=x)[2]
    assert again["iterations"] < info["iterations"] / 2  # from the solution
    k, exact = _laplacian(12, free=True)
    m = 2.0 * sp.identity(12**3, format="csr")
    diagonal = k.diagonal()
    values, x, _ = lowest_modes(k, m, 5, lambda r: r / diagonal, null=np.ones((12**3, 1)))
    np.testing.assert_allclose(values, exact[1:6] / 2.0, rtol=1e-8)
    np.testing.assert_allclose(x.sum(axis=0), 0.0, atol=1e-8)
    with pytest.raises(ValueError, match="modes of a model"):
        lowest_modes(sp.identity(3), sp.identity(3), 4, lambda r: r)


def test_lowest_modes_from_repeated_vectors_and_a_heavy_node():
    """A start whose vectors repeat one another, and a mass that outweighs all the others: the
    block is filled again, and no mode is missed."""
    k = _laplacian(9, free=False)[0]
    n = k.shape[0]
    weight = np.ones(n)
    weight[n // 2] = 1e9
    m = sp.diags(weight).tocsr()
    exact = 1.0 / scipy.linalg.eigh(m.toarray(), k.toarray(), eigvals_only=True)[::-1][:4]
    one = np.ones((n, 1))
    values, x, _ = lowest_modes(k, m, 4, splu(k.tocsc()).solve, start=np.repeat(one, 4, axis=1))
    np.testing.assert_allclose(values, exact, rtol=1e-6)
    np.testing.assert_allclose(x.T @ (m @ x), np.eye(4), atol=1e-6)


def test_modes_without_a_density_are_refused(bracket):
    """A mass of a few unknowns only gives as many modes at most."""
    k = _laplacian(5, free=False)[0]
    few = sp.diags(np.r_[np.ones(3), np.zeros(122)]).tocsr()
    inverse = splu(k.tocsc()).solve
    for count in (3, 4):
        with pytest.raises(ValueError, match=r"lowest_modes: .* mass"):
            lowest_modes(k, few, count, inverse)
    weightless = EffectiveMaterial.isotropic(68900.0, 0.33, density=0.0, name="weightless")
    held = [fixed(bore(8, 10, 3)), mass(bore(50, 5, 2), 1e-3, at=[50, 5, 4])]
    for count in (1, 4):
        with pytest.raises(ValueError, match="natural_modes: the density of the part"):
            natural_modes(StructuralProblem(bracket, weightless, held), count)


@pytest.mark.parametrize("more", [0, 2])
def test_lowest_modes_started_from_those_of_another_model(more):
    """Random pencils of known eigenvalues, started from vectors that solve them exactly: those of
    a model where a fifth of the eigenvalues were 1.6 times higher, as many as the modes asked for
    or ``more``. None is missed."""
    rng, n = np.random.default_rng(1), 60
    came = 0
    for _ in range(80):
        exact = np.sort(np.exp(rng.uniform(0.0, 6.0, n)))
        stretch = np.linalg.qr(rng.standard_normal((n, n)))[0] * np.exp(rng.uniform(-1, 1, n))
        x = np.linalg.qr(rng.standard_normal((n, n)))[0].T @ np.linalg.inv(stretch)
        k, m = (stretch.T @ stretch for stretch in (np.sqrt(exact)[:, None] * x, x))
        vectors, count = np.linalg.inv(x), int(rng.integers(1, 5))
        other = exact * np.where(rng.random(n) < 0.2, 1.6, 1.0)
        first = np.argsort(other)[: count + more]
        came += first.max() >= count + more
        rough = (vectors * np.exp(rng.uniform(-0.7, 0.7, n)) / exact) @ vectors.T
        start = vectors[:, first]
        found = lowest_modes(k, m, count, lambda r, t=rough: t @ r, start=start, guard=2)[0]
        np.testing.assert_allclose(found, exact[:count], rtol=1e-7)
    assert came > 20


# -- closed forms ----------------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["direct", "amg"])
def test_box_between_frictionless_walls(tmp_path, solver):
    """A box whose faces slide on rigid walls: its waves are plane, pressure and shear waves
    of the wave vectors π (l/a, m/b, n/c), one displacement being zero where its index is
    (a wave along an axis is a pressure wave, a wave in a plane keeps one shear wave)."""
    size = np.array([1.0, 0.8, 0.6])
    young, poisson, density = 3.0, 0.3, 2.0
    path = shape_step(tmp_path / "box.step", {"box": {"size": size.tolist()}})
    walls = [fixed({"plane": {a: end}}, a, name=f"{a}_{end}") for a in "xyz"
             for end in ("min", "max")]  # fmt: skip
    material = EffectiveMaterial.isotropic(young, poisson, density=density)
    problem = StructuralProblem(mesh_cad(path, size=0.2, order=2), material, walls)
    modes = natural_modes(problem, 8, solver=solver)
    shear = young / (2 * (1 + poisson)) / density
    pressure = shear * (2 - 2 * poisson) / (1 - 2 * poisson)
    exact = []
    for index in np.ndindex(4, 4, 4):
        k2 = float(((np.pi * np.array(index) / size) ** 2).sum())
        waves = int(np.count_nonzero(index))
        exact += [pressure * k2] * min(waves, 1) + [shear * k2] * max(waves - 1, 0)
    exact = np.sqrt(np.sort(exact)[:8]) / (2 * np.pi)
    np.testing.assert_allclose(modes.frequencies, exact, rtol=1.5e-3)
    assert np.all(modes.frequencies > exact * (1 - 1e-9))  # from above, as Rayleigh has it
    assert modes.rigid == 0 and modes.mass == pytest.approx(density * size.prod())


def test_free_sphere_of_lamb(tmp_path):
    """The lowest vibrations of a free sphere (Lamb 1882): five torsional modes, ``j2(x) = x
    j3(x)``, and five spheroidal ones of degree 2, ``x`` the frequency over that of the shear
    waves across its radius; its six rigid motions are counted apart."""
    poisson = 0.3
    ratio = np.sqrt((1 - 2 * poisson) / (2 - 2 * poisson))  # shear speed / pressure speed

    def spheroidal(x, n=2):  # the tractions of the two potentials on the surface
        y = ratio * x
        jp, jp1 = spherical_jn(n, y), spherical_jn(n + 1, y)
        js, js1 = spherical_jn(n, x), spherical_jn(n + 1, x)
        a = (n * n - n - 0.5 * x * x) * jp + 2 * y * jp1
        b = n * (n + 1) * ((n - 1) * js - x * js1)
        c = (n - 1) * jp - y * jp1
        d = (n * n - 1 - 0.5 * x * x) * js + x * js1
        return a * d - b * c

    torsional = brentq(lambda x: spherical_jn(2, x) - x * spherical_jn(3, x), 2.0, 3.0)
    assert torsional == pytest.approx(2.5011, abs=1e-4)
    exact = [torsional] * 5 + [brentq(spheroidal, 2.55, 2.75)] * 5
    path = shape_step(tmp_path / "sphere.step", {"sphere": {"radius": 1.0}})
    material = EffectiveMaterial.isotropic(1.0, poisson, density=1.0)
    problem = StructuralProblem(mesh_cad(path, size=0.35, order=2, curvature=16), material)
    modes = natural_modes(problem, 10)
    assert modes.rigid == 6
    x = 2 * np.pi * modes.frequencies * np.sqrt(2 * (1 + poisson))
    np.testing.assert_allclose(x, exact, rtol=1e-3)


@pytest.mark.parametrize("carried", [0.0, 0.5, 4.0])
def test_bar_with_a_mass_at_its_end(tmp_path, carried):
    """The vibrations along a bar of mass ``M`` (ν = 0) held at an end, a mass ``m`` at the
    other, ``x tan x = M / m``, ``x = 2π f L / c``: its sides held across, which nothing asks
    of them. The effective mass of the first mode of the bar alone is 8 / π² of its own."""
    length, young, density = 5.0, 100.0, 3.0
    path = shape_step(tmp_path / "bar.step", {"box": {"size": [length, 1.0, 1.0]}})
    mesh = mesh_cad(path, size=1.0, order=2)
    sides = [fixed({"plane": {a: end}}, a, name=f"{a}_{end}") for a in "yz"
             for end in ("min", "max")]  # fmt: skip
    conditions = [fixed({"plane": {"x": "min"}}), *sides]
    end = {"plane": {"x": "max"}}
    if carried:
        conditions.append(mass(end, carried * density * length, [length + 2.0, 0.5, 0.5]))
        roots = [
            brentq(lambda x: x * np.tan(x) - 1 / carried, start + 1e-9, start + np.pi / 2 - 1e-9)
            for start in (0.0, np.pi)
        ]
    else:
        roots = [np.pi / 2, 1.5 * np.pi]
    material = EffectiveMaterial.isotropic(young, 0.0, density=density)
    modes = natural_modes(StructuralProblem(mesh, material, conditions), 12)
    along = np.flatnonzero(modes.effective_masses[:, 0] > 1e-3 * modes.mass)[:2]
    x = 2 * np.pi * modes.frequencies[along] * length / np.sqrt(young / density)
    np.testing.assert_allclose(x, roots, rtol=2e-3)
    assert modes.carried_mass == pytest.approx(carried * density * length)
    if not carried:
        share = modes.effective_masses[along[0], 0] / modes.mass
        assert share == pytest.approx(8 / np.pi**2, rel=1e-3)
    assert np.all(modes.effective_masses.sum(axis=0) <= modes.mass + modes.carried_mass)


def test_force_away_from_the_axis_of_a_bar(tmp_path):
    """A force along a bar (ν = 0), away from its axis, bends and pulls it: the connection
    loads its end by the linear traction of the beam, so that the exact quadratic
    displacements come out to the round-off, whatever the mesh."""
    length, b, h, young = 6.0, 1.0, 2.0, 50.0
    path = shape_step(tmp_path / "bar.step", {"box": {"size": [length, b, h]}})
    pull, ey, ez = 3.0, 0.7, -1.3
    at = [length + 1.5, 0.5 * b + ey, 0.5 * h + ez]
    result = analyze(mesh_cad(path, size=1.2, order=2), EffectiveMaterial.isotropic(young, 0.0),
                     [fixed({"plane": {"x": "min"}}),
                      force({"plane": {"x": "max"}}, [pull, 0, 0], at=at)],
                     local=False)  # fmt: skip
    x, y, z = result.problem.mesh.nodes.T
    y, z = y - 0.5 * b, z - 0.5 * h
    ky, kz = 12 * ey / (h * b**3), 12 * ez / (b * h**3)
    unit = pull / young
    exact = unit * np.column_stack([(1 / (b * h) + ky * y + kz * z) * x, -0.5 * ky * x**2,
                                    -0.5 * kz * x**2])  # fmt: skip
    np.testing.assert_allclose(result.displacement, exact, atol=1e-8 * np.abs(exact).max())
    stress = pull * (1 / (b * h) + ky * y + kz * z)
    np.testing.assert_allclose(result.nodal_stresses()[:, 0], stress, atol=1e-7 * pull)


# -- the connections -------------------------------------------------------------------------------


def test_connection_follows_rigid_motions_and_balances_forces(bracket):
    """The point follows any rigid motion of the faces; the forces on the faces have the
    resultant and the moment of the force at the point, whatever the mesh."""
    where, at = bore(50, 5, 2.0), np.array([55.0, 10.0, 25.0])
    link = StructuralProblem(bracket, ALUMINIUM, [mass(where, 1.0, at, name="m")]).carried()[0][1]
    nodes = bracket.mesh.nodes
    shift, turn = np.array([0.3, -0.2, 0.5]), np.array([0.01, 0.02, -0.03])
    np.testing.assert_allclose(link.motion(shift + np.cross(turn, nodes)),
                               shift + np.cross(turn, at), atol=1e-12)  # fmt: skip
    push = np.array([1.0, -2.0, 0.5])
    loads = link.loads(push, len(nodes))
    np.testing.assert_allclose(loads.sum(axis=0), push, atol=1e-12)
    np.testing.assert_allclose(np.cross(nodes, loads).sum(axis=0), np.cross(at, push), atol=1e-10)
    assert link.area == pytest.approx(2 * np.pi * 2.0 * 4.0, rel=1e-2)
    np.testing.assert_allclose(link.centre, [50, 5, 2], atol=1e-3)


def test_carried_masses_weigh_and_turn(bracket):
    """Gravity and rotations load the carried masses: the reaction bears the whole weight, a
    turning mass pulls by ``m ω² r``, and the moment at the clamp is that of the mass."""
    box = mass({"plane": {"z": "max"}}, 2e-4, [40.0, 12.0, 30.0], name="box")
    g = np.array([0.0, 3000.0, -9810.0])
    clamp = fixed(bore(8, 10, 3.0), name="clamp")
    result = analyze(bracket, ALUMINIUM, [clamp, box, gravity(g, name="g")], local=False)
    own = 2.7e-9 * np.abs(bracket.mesh.volumes()).sum()
    np.testing.assert_allclose(result.loads["g"], (own + 2e-4) * g, rtol=2e-3, atol=1e-12)
    np.testing.assert_allclose(result.reactions["clamp"], -result.loads["g"], atol=1e-7)
    assert "box" not in result.loads
    problem = StructuralProblem(bracket, ALUMINIUM, [clamp, box, centrifugal(10.0, "z")])
    alone = StructuralProblem(bracket, ALUMINIUM, [clamp, centrifugal(10.0, "z")])
    pull = (problem.load_vector()[0] - alone.load_vector()[0]).reshape(-1, 3).sum(axis=0)
    np.testing.assert_allclose(pull, 2e-4 * 100.0 * np.array([40.0, 12.0, 0.0]), atol=1e-9)


def test_conditions_of_masses_and_bores(bracket):
    faces = bracket.body.faces
    selected = np.unique(bracket.face_ids[Condition.from_config(
        {"type": "fixed", **bore(50, 5, 2.0)}).where.triangles(bracket)])  # fmt: skip
    assert [faces[k].kind for k in selected] == ["Cylinder"]
    np.testing.assert_allclose(faces[selected[0]].centroid[:2], [50, 5], atol=1e-3)
    given = {"type": "mass", "value": 1e-4, "at": [0, 0, 5], "plane": {"z": "max"}, "name": "m"}
    c = Condition.from_config(given)
    assert Condition.from_config(c.to_dict()) == c and c.to_dict()["at"] == [0.0, 0.0, 5.0]
    top = {"plane": {"z": "max"}}
    for spec, text in [
        ({"type": "mass", "value": 1.0, **top}, "at, the point"),
        ({"type": "mass", "value": -1.0, "at": [0, 0, 0], **top}, "a positive mass"),
        ({"type": "mass", "value": 1.0, "at": [0, 0], **top}, "three coordinates"),
        ({"type": "mass", "value": 1.0, "at": [0, 0, 0], "point": [0, 0, 0]}, "on faces"),
        ({"type": "traction", "value": [1, 0, 0], "at": [0, 0, 0], **top}, "no point at"),
        ({"type": "fixed", "cylinder": {"center": [0, 0, 0], "radius": 1}}, "axis: z"),
        ({"type": "fixed", "cylinder": {"center": [0, 0, 0], "axis": "z", "radius": 0}},
         "a positive radius"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match=text):
            Condition.from_config(spec)
    with pytest.raises(ValueError, match="holds no face"):
        analyze(bracket, ALUMINIUM, [fixed(bore(50, 5, 2.5))])
    light = EffectiveMaterial.isotropic(1.0, 0.3)
    with pytest.raises(ValueError, match="density"):
        natural_modes(StructuralProblem(bracket, light, [fixed(top)]))


# -- a benchmark, and another code -----------------------------------------------------------------


def test_nafems_fv32():
    """The six frequencies within 0.1 %, on the mesh of the case: a coarser one (0.6) gives the
    fifth 0.03 % off with gmsh 5, 0.19 % with gmsh 4, whose tetrahedra are others."""
    case = verify("fv32")
    assert case.passed
    np.testing.assert_allclose(case.details["frequencies"], FV32, rtol=1e-3)


@pytest.fixture(scope="module")
def loaded(bracket):
    """The bracket held by a bore, with two masses away from it, on faces that differ."""
    return StructuralProblem(bracket, ALUMINIUM, [
        fixed(bore(8, 10, 3.0), name="clamp"),
        mass(bore(50, 5, 2.0), 2e-5, [55, 10, 25], name="box a"),
        mass(bore(50, 5, 2.0), 1e-5, [50, 5, 2], name="box b"),
        mass(bore(50, 15, 2.0), 1e-5, [40, 3, -9], name="c"),
        force(bore(50, 15, 2.0), [0.0, 1.0, 2.0], at=[70, 0, 0], name="push"),
        gravity([0.0, 3000.0, -9810.0], name="g"),
    ])  # fmt: skip


def test_files_of_the_modes(loaded, tmp_path):
    """The masses, the mean motions of their faces (one pair of nodes for the two on the same
    bore) and as many equations as they need; Code_Aster is refused."""
    text = write_abaqus(tmp_path / "modes.inp", loaded, modes=4).read_text()
    assert text.count("TYPE=MASS") == 3 and "*FREQUENCY\n4\n" in text and "*CLOAD" not in text
    assert text.count("*EQUATION") == 3 * 3 + 2 * 6
    with pytest.raises(ValueError, match="code_aster: box a, box b, c, push"):
        write_code_aster(tmp_path, loaded)


@needs_ccx
def test_modes_of_calculix(loaded, tmp_path):
    """The frequencies of CalculiX on the same mesh, to the seven digits that it writes, the
    part held and free; its displacements under the weight of the masses and the force."""
    modes = natural_modes(loaded, 5)
    check = modes_with_calculix(modes, tmp_path / "held")
    assert check.difference < 5e-6
    np.testing.assert_allclose(check.summary()["frequencies"], modes.frequencies, rtol=5e-6)
    free = StructuralProblem(loaded.cad, ALUMINIUM, loaded.conditions[1:4])
    modes = natural_modes(free, 3)
    assert modes.rigid == 6
    assert modes_with_calculix(modes, tmp_path / "free").difference < 1e-4
    static = solve_with_calculix(loaded.solve(local=False), tmp_path / "static")
    assert static.displacement_difference < 1e-5 and static.stress_difference < 1e-4


# -- configurations --------------------------------------------------------------------------------


def test_configuration_with_modes(tmp_path, capsys):
    """The modes beside the static analysis, or alone when nothing loads the part."""
    config = {
        "structure": {
            "part": {"box": {"size": [40, 10, 4]}},
            "unit": "millimeter",
            "mesh": {"size": 8.0, "order": 2},
            "material": {"young": 68900, "poisson": 0.33, "density": 2.7e-9},
            "modes": 3,
            "conditions": [
                {"type": "fixed", "plane": {"x": "min"}},
                {"type": "mass", "value": 1e-4, "at": [40, 5, 10], "plane": {"x": "max"}},
            ],
        },
        "outputs": {"directory": "alone", "solvers": ["calculix"]},
    }
    path = tmp_path / "part.json"
    path.write_text(json.dumps(config))
    assert cli.main(["structure", str(path)]) == 0
    assert "natural frequencies: " in capsys.readouterr().out
    summary = json.loads((tmp_path / "alone" / "structure.json").read_text())
    assert "results" not in summary and (tmp_path / "alone" / "structure_modes.vtu").exists()
    assert (tmp_path / "alone" / "structure_calculix_modes.inp").exists()
    # Rayleigh: the first frequency is near sqrt(k / m) of the cantilever and its end mass
    bending = 3 * 68900 * (10 * 4**3 / 12) / 40**3
    estimate = np.sqrt(bending / (1e-4 + 0.24 * 2.7e-9 * 1600)) / (2 * np.pi)
    assert summary["modes"]["frequencies"][0] == pytest.approx(estimate, rel=0.15)
    config["structure"]["conditions"].append({"type": "gravity", "value": [0, 0, -9810]})
    config["outputs"]["directory"] = "both"
    out, _ = run_structure(load_structure_config(config, base_dir=tmp_path))
    assert out["results"]["max_displacement"] > 0
    assert out["modes"]["frequencies"] == pytest.approx(summary["modes"]["frequencies"], rel=1e-8)
    config["structure"]["modes"] = 0
    with pytest.raises(ConfigError, match="number of natural frequencies"):
        load_structure_config(config)
    config["structure"].update(modes=2, conditions=[])
    free, _ = run_structure(load_structure_config(config, base_dir=tmp_path))
    assert free["modes"]["rigid_motions"] == 6
