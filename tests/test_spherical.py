"""Spherical volume elements: meshes of a ball symmetric with respect to their centre,
antipodal boundary conditions, the logarithmic measures of anisotropy and the comparison
of balls and cubes cut from a microstructure (Glüge, Weber and Bertram 2012)."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from morphogen.domain import Domain
from morphogen.homogenization.apparent import homogenize, stiffness_tensor
from morphogen.homogenization.core import Loading, boundary_condition
from morphogen.homogenization.elements import tensor_to_voigt
from morphogen.homogenization.fe import (
    FEElasticProblem,
    FEThermalProblem,
    _face_loads,
    antipodal_map,
)
from morphogen.homogenization.materials import Material, isotropic_matrix, rotate_stiffness
from morphogen.homogenization.nonlinear import NonlinearFEProblem
from morphogen.homogenization.postprocess import cubic_log_anisotropy, log_anisotropy
from morphogen.mesh.ball import ball_mesh, is_ball
from morphogen.models import get_model
from morphogen.rve.spherical import (
    SHAPE_CONDITIONS,
    cubic_window,
    shape_study,
    spherical_window,
    stiffness_measures,
)
from morphogen.rve.study import series_from_rows

E, NU = 3.0, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))


def iso(lam=LAM, mu=MU):
    return isotropic_matrix(lam, mu)


def centroids(mesh):
    return mesh.nodes[mesh.elements[:, :4]].mean(axis=1)


@pytest.mark.parametrize("order", [1, 2])
def test_ball_mesh_is_centrally_symmetric(order):
    """Every node of the sphere has a node at its antipode, the elements are positive and
    fat, and the volume recorded is that of the mesh (close to the ball's)."""
    centre = np.array([1.0, -2.0, 0.5])
    m = ball_mesh(0.7, 10, centre=centre, order=order)
    assert is_ball(m) and m.whole and m.order == order
    vol = m.volumes()
    assert vol.min() > 0
    assert m.box_volume == pytest.approx(vol.sum(), rel=1e-12)
    exact = 4.0 / 3.0 * np.pi * 0.7**3
    assert m.box_volume == pytest.approx(exact, rel=2e-2 if order == 1 else 1e-4)
    assert m.quality().min() > 0.2
    surface = np.unique(m.outer_faces())
    radii = np.linalg.norm(m.nodes[surface] - centre, axis=1)
    assert np.allclose(radii, 0.7, rtol=1e-12)
    gap, _ = cKDTree(m.nodes[surface]).query(2 * centre - m.nodes[surface])
    assert gap.max() < 1e-12
    t, _, counts = antipodal_map(m)
    assert counts == {"matched": surface.size // 2, "interpolated": 0, "free": 0}
    assert t.shape == (m.n_nodes, m.n_nodes - surface.size // 2)
    assert np.allclose(t.sum(axis=1), 1.0)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("bc", ["antipodal", "kubc", "subc"])
def test_homogeneous_ball_is_exact(order, bc):
    """A homogeneous ball has the stiffness and the conductivity of its material under
    the three conditions (the patch test)."""
    m = ball_mesh(0.5, 6, order=order)
    c, _ = stiffness_tensor(FEElasticProblem(m, {0: Material(young=E, poisson=NU)}, bc))
    assert np.allclose(c, iso(), atol=1e-7)
    sol = FEThermalProblem(m, {0: Material(young=1.0, poisson=0.2, conductivity=4.0)}, bc).solve(
        Loading.gradient([1.0, 0.0, 0.0]) if bc != "subc" else Loading.flux([1.0, 0.0, 0.0])
    )
    assert np.allclose(-np.asarray(sol.stress), 4.0 * np.asarray(sol.strain), atol=1e-8)


def test_antipodal_mean_strain_is_the_macroscopic_one():
    """The fluctuation is the same at antipodes, where the loads of the faces are opposite:
    the mean strain over the mesh is exactly the one prescribed, in a heterogeneous ball."""
    m = ball_mesh(0.5, 8, order=2)
    rng = np.random.default_rng(0)
    m.phase[:] = (rng.random(m.n_elements) < 0.3).astype(int)
    mats = {0: Material(young=1.0, poisson=0.3), 1: Material(young=20.0, poisson=0.2)}
    problem = FEElasticProblem(m, mats, "antipodal")
    strain = np.array([0.01, -0.004, 0.002, 0.003, -0.002, 0.005])
    sol = problem.solve(Loading.strain(strain), fields=True)
    u = sol.fields["displacement"]
    faces, loads = _face_loads(m)
    grad = np.einsum("fai,faj->ij", u[faces], loads) / m.box_volume
    mean = tensor_to_voigt(0.5 * (grad + grad.T), strain=True)
    assert np.allclose(mean, strain, rtol=0, atol=1e-13)
    w = u - m.nodes @ np.array(sol.strain).T
    surface = np.unique(m.outer_faces())
    _, partner = cKDTree(m.nodes).query(-m.nodes[surface])
    assert np.abs(w[surface] - w[partner]).max() < 1e-12


def test_centrosymmetric_ball_antipodal_equals_kinematic():
    """A microstructure symmetric with respect to the centre of the ball (a centred
    inclusion): the solution of the kinematic conditions satisfies the antipodal ones,
    which then coincide with them; an off-centre inclusion relaxes them, between the
    static and the kinematic conditions."""
    mats = {0: Material(young=1.0, poisson=0.3), 1: Material(young=10.0, poisson=0.3)}
    m = ball_mesh(0.5, 10, order=2)
    c = centroids(m)
    m.phase[:] = (np.linalg.norm(c, axis=1) < 0.25).astype(int)
    stiff = {bc: stiffness_tensor(FEElasticProblem(m, mats, bc))[0]
             for bc in ("antipodal", "kubc", "subc")}  # fmt: skip
    assert np.allclose(stiff["antipodal"], stiff["kubc"], rtol=1e-6, atol=1e-9)
    m.phase[:] = (np.linalg.norm(c - [0.15, 0.1, 0.0], axis=1) < 0.25).astype(int)
    stiff = {bc: stiffness_tensor(FEElasticProblem(m, mats, bc))[0]
             for bc in ("antipodal", "kubc", "subc")}  # fmt: skip
    for strain in np.eye(6):
        lo, mid, hi = (strain @ stiff[bc] @ strain for bc in ("subc", "antipodal", "kubc"))
        assert lo < mid < hi


def test_antipodal_cube_and_interpolated_surface():
    """The Kuhn triangulation of a cube is symmetric with respect to its centre (all its
    antipodes matched); on a sphere whose nodes are moved off their antipodes, they are
    interpolated in the faces: an approximation (the mean of the fluctuation over the
    surface no longer vanishes exactly, a homogeneous ball is close to its material)."""
    micro = lambda p: np.zeros(len(p), dtype=int)  # noqa: E731
    cube = cubic_window(micro, 2.0, centre=(1.0, 1.0, 1.0), divisions=4)
    _, _, counts = antipodal_map(cube)
    assert counts["interpolated"] == 0 and counts["free"] == 0 and counts["matched"] > 0
    c, _ = stiffness_tensor(FEElasticProblem(cube, {0: Material(young=E, poisson=NU)},
                                             "antipodal"))  # fmt: skip
    assert np.allclose(c, iso(), atol=1e-9)
    m = ball_mesh(0.5, 8)
    nodes = m.nodes.copy()
    surface = np.unique(m.outer_faces())
    up = surface[nodes[surface, 2] > 0.1]
    turn = 0.02  # a rotation of the upper cap about the z axis
    rot = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    nodes[up] = nodes[up] @ rot.T
    moved = m._derived(nodes, m.elements)
    _, _, counts = antipodal_map(moved)
    assert counts["interpolated"] > 0 and counts["free"] == 0
    c, _ = stiffness_tensor(FEElasticProblem(moved, {0: Material(young=E, poisson=NU)},
                                             "antipodal"))  # fmt: skip
    assert np.allclose(c, iso(), rtol=0, atol=0.03 * iso().max())
    kubc, _ = stiffness_tensor(FEElasticProblem(moved, {0: Material(young=E, poisson=NU)},
                                                "kubc"))  # fmt: skip
    assert np.allclose(kubc, iso(), atol=1e-9)


def test_conditions_of_a_ball():
    """The names of the conditions, and those a ball refuses."""
    assert boundary_condition("antipodic") == "antipodal"
    assert boundary_condition("ABC") == "antipodal"
    m = ball_mesh(0.5, 4)
    for bc in ("periodic", "mixed"):
        with pytest.raises(ValueError, match="ball"):
            FEElasticProblem(m, {0: Material(young=E, poisson=NU)}, bc)


def test_nonlinear_paths_take_antipodal_conditions():
    """With linear behaviours, a loading path on a ball under antipodal conditions reaches
    the solution of the linear problem."""
    m = ball_mesh(0.5, 6)
    m.phase[:] = (centroids(m)[:, 0] > 0.1).astype(int)
    mats = {0: Material(young=2.8, poisson=0.39), 1: Material(young=89.0, poisson=0.3)}
    sol = FEElasticProblem(m, mats, "antipodal").solve(Loading.strain([0.01, 0, 0, 0, 0, 0.002]))
    res = NonlinearFEProblem(m, mats, "antipodal").run(
        {"times": [0, 1], "increments": 1, "strain": {"11": 0.01, "22": 0.0, "33": 0.0,
                                                       "23": 0.0, "31": 0.0, "12": 0.002}}
    )  # fmt: skip
    assert np.allclose(res.stress[-1], tensor_to_voigt(sol.stress, strain=False), atol=1e-12)
    paths = {"tension": {"times": [0, 1], "increments": 1, "strain": {"11": 0.01}}}
    out = homogenize(m, mats, bcs=["antipodal", "subc"], properties=[], paths=paths)
    assert sorted(out) == ["tension.antipodal"]  # static conditions prescribe no strain


def mandel_inverse(c):
    """The Voigt stiffness of the inverse of a stiffness in Mandel notation (that of its
    compliance read as a stiffness)."""
    w = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    inv = np.linalg.inv(w[:, None] * c * w[None, :])
    return inv / w[:, None] / w[None, :]


def test_logarithmic_anisotropy():
    """``a`` vanishes for isotropy, is invariant by scaling, inversion and rotation; the
    cubic part of a cubic crystal is filtered out by ``a_c`` in its own axes; copper."""
    assert log_anisotropy(iso()) < 1e-12 and cubic_log_anisotropy(iso()) < 1e-12
    assert log_anisotropy(np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])) == 0.0  # 2 x identity
    copper = np.zeros((6, 6))
    copper[:3, :3] = 121.4
    copper[[0, 1, 2], [0, 1, 2]] = 168.4
    copper[[3, 4, 5], [3, 4, 5]] = 75.4
    a = log_anisotropy(copper)
    assert a == pytest.approx(0.68952, abs=1e-4)  # by hand: eigenvalues 411.2, 47 (x2), 150.8 (x3)
    assert log_anisotropy(7.0 * copper) == pytest.approx(a, rel=1e-12)
    assert log_anisotropy(mandel_inverse(copper)) == pytest.approx(a, rel=1e-12)
    assert cubic_log_anisotropy(copper) < 1e-12
    euler = np.array([30.0, 40.0, 50.0])
    turned = rotate_stiffness(copper, euler)
    assert log_anisotropy(turned) == pytest.approx(a, rel=1e-10)
    assert cubic_log_anisotropy(turned) > 0.5
    from morphogen.orientations import euler_to_matrix

    g = euler_to_matrix(euler)[0]
    assert cubic_log_anisotropy(turned, axes=g) < 1e-10  # the crystal axes: rows of g
    transverse = iso()
    transverse[2, 2] *= 3.0
    assert 0 < cubic_log_anisotropy(transverse) <= log_anisotropy(transverse)
    measures = stiffness_measures(copper)
    assert measures["zener_ratio"] == pytest.approx(2 * 75.4 / 47.0)


def test_shape_study_balls_and_cubes():
    """Balls and cubes cut at the same centres of a matrix with spheres: the rows of each
    shape and condition, the fractions, the bounds of the conditions in each window, the
    groups and the series of the statistical analysis."""
    model = get_model("hardcore_spheres")(radius=0.3, volume_fraction=0.25)
    micro = model.generate(Domain.cube(4.0, periodic=False), seed=1)
    mats = {0: Material(young=1.0, poisson=0.4), 1: Material(young=10.0, poisson=0.3)}
    study = shape_study(micro, mats, [1.2], realizations=2, element_size=0.2, seed=2)
    per_window = sum(len(SHAPE_CONDITIONS[s]) for s in ("ball", "cube"))
    assert len(study.rows) == 2 * per_window
    for r in range(2):
        rows = {(x["shape"], x["bc"]): x for x in study.rows if x["realization"] == r}
        for shape in ("ball", "cube"):
            k = [rows[(shape, bc)]["bulk_modulus"] for bc in ("subc", "antipodal", "kubc")]
            assert k[0] <= k[1] * (1 + 1e-9) and k[1] <= k[2] * (1 + 1e-9)
        assert rows[("ball", "kubc")]["volume"] < rows[("cube", "kubc")]["volume"]
        assert rows[("ball", "kubc")]["centre"] == rows[("cube", "kubc")]["centre"]
    groups = study.groups()
    assert len(groups) == per_window
    assert all(g["count"] == 2 and 0 <= g["mean_cubic_log_anisotropy"] <= g["mean_log_anisotropy"]
               for g in groups)  # fmt: skip
    series = series_from_rows(study.series_rows())
    assert {s.bc for s in series} == {f"{s}.{bc}" for s in ("ball", "cube")
                                      for bc in SHAPE_CONDITIONS[s]}  # fmt: skip
    ball = spherical_window(micro, 2.0, divisions=8)
    assert set(np.unique(ball.phase)) <= {0, 1} and is_ball(ball)
