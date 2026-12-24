"""The decomposition of lattice structures into their cells and the surrogates of their
Schur complements (morphogen.lattices.decomposition, reduced): the exact decomposition
against the whole frame, its sensitivities, the reduced basis, the interpolations and
their derivatives, and the surrogate cells in a structure."""

import numpy as np
import pytest

from morphogen.lattices import (
    BeamModel,
    displacement,
    fixed,
    force,
    gravity,
    lattice_structure,
)
from morphogen.lattices.decomposition import decompose
from morphogen.lattices.reduced import (
    Interpolation,
    SchurSurrogate,
    UnitCell,
    greedy_basis,
    symmetric_matrix,
    symmetric_vector,
    train_surrogate,
    training_radii,
)

STEEL = {"young": 200.0, "poisson": 0.3, "density": 8.0e-6}


def _bending(structure):
    return [
        fixed({"plane": {"x": "min"}}),
        force({"plane": {"x": "max"}}, [0.0, 0.2, -1.0]),
        gravity([0.0, 0.0, -9.81e3]),
    ]


@pytest.mark.parametrize("solver", ["cg", "direct"])
def test_the_exact_decomposition_is_the_whole_frame(solver):
    s = lattice_structure((4, 2, 2), 1.0, ("bcc", "cubic"), (0.08, 0.06))
    s = s.random_radii(cv=0.1, seed=2)
    conditions = _bending(s)
    whole = BeamModel.from_structure(s, STEEL).solve(conditions)
    d = decompose(s, STEEL, conditions=conditions)
    result = d.solve(conditions, solver=solver, tol=1e-12)
    assert np.allclose(result.u, whole.u, rtol=0, atol=1e-9 * np.abs(whole.u).max())
    assert result.compliance == pytest.approx(whole.compliance, rel=1e-9)
    summary = d.summary()
    assert summary["cells"] == 16 and summary["layouts"] == 1
    assert summary["interior_nodes"] == 16  # the centres of the cells
    if solver == "cg":
        assert 0 < result.info["iterations"] < len(result.u_b)


def test_the_sensitivities_of_the_decomposition():
    s = lattice_structure((3, 2, 2), 1.0, ("bcc", "cubic"), (0.08, 0.06))
    s = s.random_radii(cv=0.15, seed=4)
    conditions = [
        fixed({"plane": {"z": "min"}}),
        displacement({"plane": {"z": "max"}}, {"x": 0.002, "z": -0.01}),
        gravity([0.0, 0.0, -9.81e3]),
    ]
    d = decompose(s, STEEL, conditions=conditions)
    g = d.solve(conditions, solver="direct").cell_gradient()
    whole = BeamModel.from_structure(s, STEEL).solve(conditions)
    chain = (s.radius_weights().T @ whole.gradient()).reshape(g.shape)
    assert np.allclose(g, chain, rtol=1e-9, atol=1e-12 * np.abs(chain).max())


def test_conditions_on_the_interior_nodes():
    s = lattice_structure((2, 2, 2), 1.0, ("bcc", "cubic"), 0.06)
    centre = int(np.argmin(np.linalg.norm(s.nodes - [0.5, 0.5, 0.5], axis=1)))
    held = [fixed({"plane": {"z": "min"}}), force({"nodes": [centre]}, [0.0, 0.0, -1.0])]
    d = decompose(s, STEEL, conditions=held)
    # the node of a condition joins the interface: its cell has its own layout
    assert d.interface[centre] and d.summary()["layouts"] == 2
    whole = BeamModel.from_structure(s, STEEL).solve(held)
    assert d.solve(held).compliance == pytest.approx(whole.compliance, rel=1e-8)
    # conditions set apart from the decomposition cannot hold its interior nodes
    d0 = decompose(s, STEEL)
    with pytest.raises(ValueError, match="interior node"):
        d0.solve([fixed({"plane": {"z": "min"}}), fixed({"nodes": [centre]})])


def test_symmetric_vectors_and_the_greedy_basis():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 4, 4))
    a = a + np.transpose(a, (0, 2, 1))
    v = symmetric_vector(a)
    assert v.shape == (5, 10)
    assert np.allclose(np.linalg.norm(v, axis=1), np.linalg.norm(a, axis=(1, 2)))
    assert np.allclose(symmetric_matrix(v, 4), a)
    # snapshots of a space of dimension 3
    snapshots = rng.normal(size=(12, 3)) @ rng.normal(size=(3, 10))
    basis, chosen, history = greedy_basis(snapshots, 1e-12)
    assert basis.shape == (10, 3) and len(chosen) == 3
    assert np.allclose(basis.T @ basis, np.eye(3))
    assert np.allclose(snapshots @ basis @ basis.T, snapshots)
    assert history[0] == 1.0 and history[-1] < 1e-12


@pytest.mark.parametrize("kind", ["rbf", "linear"])
@pytest.mark.parametrize("d", [1, 2])
def test_the_interpolations_and_their_derivatives(kind, d):
    rng = np.random.default_rng(1)
    x = training_radii(np.full(d, 0.1), np.full(d, 1.0), 6, scale="linear")
    x = (x - 0.1) / 0.9
    y = np.stack([np.sin(3 * x).sum(axis=1), np.exp(x).prod(axis=1)], axis=1)
    f = Interpolation(kind, x, y)
    assert np.allclose(f(x), y, atol=1e-10)
    p = rng.uniform(0.05, 0.95, (5, d))
    _, grad = f(p, derivatives=True)
    h = 1e-7
    for k in range(d):
        step = np.zeros(d)
        step[k] = h
        fd = (f(p + step) - f(p - step)) / (2 * h)
        assert np.allclose(grad[:, k], fd, rtol=1e-5, atol=1e-6)
    near = Interpolation("nearest", x, y)
    assert np.allclose(near(x + 1e-3), y)


@pytest.fixture(scope="module")
def surrogate():
    return train_surrogate(
        ("bcc", "cubic"), 0.02, 0.12, samples=9, material=STEEL, joints="penalized"
    )


def test_the_surrogate_of_a_cell(surrogate, tmp_path):
    assert surrogate.rank < len(surrogate.samples)
    assert surrogate.n_interface == 8 and surrogate.n_interior == 1
    # the snapshots again at the training radii
    cell = UnitCell(("bcc", "cubic"), poisson=0.3)
    mu = surrogate.samples[[0, 17, 40]]
    exact = cell.schur(mu)
    assert np.allclose(surrogate.evaluate(mu), exact, rtol=0, atol=1e-9 * np.abs(exact).max())
    # small errors in between, the rigid motions of the cell annihilated
    rng = np.random.default_rng(3)
    between = rng.uniform(0.02, 0.12, (12, 2))
    assert surrogate.errors(between).max() < 5e-3
    s = surrogate.evaluate(between[:1])[0]
    rigid = np.zeros((s.shape[0], 6))
    for i, x in enumerate(surrogate.interface_positions):
        rigid[6 * i : 6 * i + 3, :3] = np.eye(3)
        rigid[6 * i : 6 * i + 3, 3:] = [[0, x[2], -x[1]], [-x[2], 0, x[0]], [x[1], -x[0], 0]]
        rigid[6 * i + 3 : 6 * i + 6, 3:] = np.eye(3)
    assert np.abs(s @ rigid).max() < 1e-12 * np.abs(s).max()
    # the derivatives with respect to the radii of the families
    for kind in ("rbf", "linear"):
        sur = surrogate.with_interpolation(kind)
        _, derivative = sur.evaluate(between[:3], derivatives=True)
        h = 1e-7
        for f in range(2):
            up, down = between[:3].copy(), between[:3].copy()
            up[:, f] += h
            down[:, f] -= h
            fd = (sur.evaluate(up) - sur.evaluate(down)) / (2 * h)
            assert np.abs(fd - derivative[:, f]).max() < 1e-6 * np.abs(derivative[:, f]).max()
    # the box, the settings, the file
    assert surrogate.contains([0.05, 0.1]) and not surrogate.contains([0.01, 0.05])
    with pytest.raises(ValueError, match="radii in"):
        surrogate.evaluate([0.2, 0.05])
    path = surrogate.save(tmp_path / "bcc_cubic.npz")
    again = SchurSurrogate.load(path)
    assert np.allclose(again.evaluate(between), surrogate.evaluate(between))
    assert again.summary() == surrogate.summary()


def test_the_surrogate_cells_of_a_structure(surrogate):
    s = lattice_structure((4, 2, 2), 2.0, ("bcc", "cubic"), (0.1, 0.08))
    rng = np.random.default_rng(5)
    s = s.with_cell_radii(rng.uniform(0.06, 0.2, s.cell_radii.shape))
    conditions = [fixed({"plane": {"x": "min"}}), force({"plane": {"x": "max"}}, [0, 0, -1.0])]
    d = decompose(s, STEEL, conditions=conditions)
    exact = d.solve(conditions, solver="direct")
    approx = d.solve(conditions, solver="direct", surrogate=surrogate)
    assert approx.info["surrogate_cells"] == 16 and approx.info["exact_cells"] == 0
    # the joints of a surrogate cell are those of its own radii, not those its neighbours
    # set: close, not equal
    assert approx.compliance == pytest.approx(exact.compliance, rel=1e-2)
    # the sensitivities of the surrogate model are those of its compliance
    g = approx.cell_gradient()
    assert np.allclose(g, exact.cell_gradient(), rtol=0, atol=0.05 * np.abs(g).max())
    for c, f in ((0, 0), (5, 1), (14, 0)):
        h = 1e-6
        up, down = s.cell_radii.copy(), s.cell_radii.copy()
        up[c, f] += h
        down[c, f] -= h

        def compliance(radii):
            t = s.with_cell_radii(radii)
            return (
                decompose(t, STEEL, conditions=conditions)
                .solve(conditions, solver="direct", surrogate=surrogate)
                .compliance
            )

        fd = (compliance(up) - compliance(down)) / (2 * h)
        assert g[c, f] == pytest.approx(fd, rel=1e-5)
    # the cells the surrogate does not cover: outside its box, other families, other
    # joints, perturbed nodes
    big = s.with_cell_radii(np.where(np.arange(16)[:, None] == 3, 0.3, s.cell_radii))
    d_big = decompose(big, STEEL, conditions=conditions)
    assert d_big.solve(conditions, surrogate=surrogate).info["exact_cells"] == 1
    other = lattice_structure((2, 2, 2), 2.0, "bcc", 0.1)
    d_other = decompose(other, STEEL, conditions=conditions)
    assert d_other.solve(conditions, surrogate=surrogate).info["surrogate_cells"] == 0
    d_rigid = decompose(s, STEEL, joints="rigid", conditions=conditions)
    assert d_rigid.solve(conditions, surrogate=surrogate).info["surrogate_cells"] == 0
    moved = s.perturbed(0.01, seed=1)
    d_moved = decompose(moved, STEEL, conditions=conditions)
    assert d_moved.solve(conditions, surrogate=surrogate).info["surrogate_cells"] < 16


@pytest.mark.parametrize("width", [2.0, 2e-8])
def test_a_strut_of_another_radius_leaves_its_cell_to_the_exact_analysis(surrogate, width):
    s = lattice_structure((3, 1, 1), width, ("bcc", "cubic"), 0.05 * width)
    conditions = [fixed({"plane": {"x": "min"}}), force({"plane": {"x": "max"}}, [0, 0, -1.0])]
    d = decompose(s, STEEL, conditions=conditions)
    radii = s.radii.copy()
    assert d.solve(conditions, radii=radii, surrogate=surrogate).info["surrogate_cells"] == 3
    radii[d.cells[1].struts[0]] *= 1.5
    assert d.solve(conditions, radii=radii, surrogate=surrogate).info["exact_cells"] == 1
