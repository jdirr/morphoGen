"""The virtual fields method: the gradients of measured displacements, the regions of the
phases, the virtual fields and the identification of hyperelastic sheets, against closed
forms and against a finite element solution of a sheet that is held on three sides."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from morphogen.behaviours import (
    FieldTest,
    HyperelasticSheet,
    displacement_gradient,
    identify_fields,
    phase_regions,
)
from morphogen.behaviours.virtual_fields import VIRTUAL_FIELDS, _VirtualMesh


def grid(nx, ny, h=1.0):
    x, y = np.meshgrid(h * (np.arange(nx) + 0.5), h * (np.arange(ny) + 0.5), indexing="ij")
    return np.column_stack([x.ravel(), y.ravel()])


# -- gradients ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_gradients_are_exact_for_the_fields_of_their_polynomial(order):
    """Up to the edges, on scattered points: a plane, and with ``order=2`` a quadric."""
    rng = np.random.default_rng(1)
    x = grid(20, 12, 0.5) + rng.uniform(-0.15, 0.15, (240, 2))
    a = rng.uniform(-0.1, 0.1, (2, 6))
    if order == 1:
        a[:, 3:] = 0.0
    X, Y = x.T
    basis = np.stack([np.ones(240), X, Y, X * X, X * Y, Y * Y])
    dx = np.stack([0 * X, 0 * X + 1, 0 * X, 2 * X, Y, 0 * X])
    dy = np.stack([0 * X, 0 * X, 0 * X + 1, 0 * X, X, 2 * Y])
    F = displacement_gradient(x, (a @ basis).T[None], 2.5, order=order)
    exact = np.stack([a @ dx, a @ dy], axis=1).transpose(2, 0, 1) + np.eye(2)
    np.testing.assert_allclose(F[0], exact, atol=1e-11)


def test_windows_that_keep_to_a_region_do_not_blur_the_strain_of_another():
    """A strain that jumps at x = 5: exact in regions, wrong near the border without."""
    x = grid(20, 8, 0.5)
    label = (x[:, 0] > 5.0).astype(int)
    u = np.zeros((1, len(x), 2))
    u[0, :, 0] = np.where(label, 0.05 + 0.03 * (x[:, 0] - 5.0), 0.01 * x[:, 0])
    exact = np.where(label, 1.03, 1.01)
    inside = displacement_gradient(x, u, 3.0, regions=phase_regions(x, label, 0.75))
    np.testing.assert_allclose(inside[0, :, 0, 0], exact, atol=1e-12)
    across = displacement_gradient(x, u, 3.0)
    assert np.abs(across[0, :, 0, 0] - exact).max() > 5e-3


def test_the_two_sides_of_a_track_are_two_regions():
    x = grid(9, 6)
    label = (np.abs(x[:, 0] - 4.5) < 1.0).astype(int)
    regions = phase_regions(x, label, 1.5)
    assert len(np.unique(regions)) == 3
    assert len(np.unique(regions[label == 1])) == 1
    assert not set(regions[x[:, 0] < 3]) & set(regions[x[:, 0] > 6])


def test_a_window_without_enough_points_is_refused():
    x = grid(5, 5)
    u = np.zeros((1, 25, 2))
    with pytest.raises(ValueError, match="too few neighbours"):
        displacement_gradient(x, u, 1.0)
    with pytest.raises(ValueError, match="order"):
        displacement_gradient(x, u, 4.0, order=3)
    with pytest.raises(ValueError, match="displacements"):
        displacement_gradient(x, u[0], 4.0)


# -- the virtual mesh --------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1])
def test_the_virtual_work_of_a_uniform_stress_is_its_force(axis):
    """Σ P : grad u* V of the uniform field: force times length; and every virtual field
    balances a uniform uniaxial stress."""
    x = grid(12, 8, 0.5)
    F = np.tile(np.eye(2), (1, len(x), 1, 1))
    width = (4.0, 6.0)[axis]
    test = FieldTest(x, F, [1.0], 0.25, 2.0, axis=axis)
    mesh = _VirtualMesh(test)
    P = np.zeros((len(x), 4))
    P[:, 3 * axis] = 7.0
    f = mesh.M @ P.ravel()
    assert mesh.uniform @ f == pytest.approx(7.0 * width * 2.0 * test.length)
    np.testing.assert_allclose(f, mesh.load * 7.0 * width * 2.0, atol=1e-10)


# -- hyperelastic sheets -----------------------------------------------------------------


def test_hyperelastic_stresses_in_closed_form():
    """Uniaxial, equibiaxial and simple shear stresses of a Mooney-Rivlin solid."""
    c1, c2 = 0.4, 0.15
    law = HyperelasticSheet({"c10": c1, "c01": c2})
    s = np.array([1.05, 1.3, 1.8])
    nominal = 2 * (s - s**-2) * (c1 + c2 / s)
    np.testing.assert_allclose(law.tension(s), nominal, rtol=1e-12)
    F = np.zeros((1, 3, 2, 2))
    F[0, :, 0, 0] = F[0, :, 1, 1] = s
    P = law.piola(F, derivatives=False)[0][0]
    np.testing.assert_allclose(P[:, 0, 0], 2 * (s - s**-5) * (c1 + c2 * s**2), rtol=1e-12)
    g = 0.7
    P = law.piola(np.array([[[[1.0, g], [0.0, 1.0]]]]), derivatives=False)[0][0, 0]
    assert P[0, 1] == pytest.approx(2 * (c1 + c2) * g)


def test_hyperelastic_derivatives_match_finite_differences():
    law = HyperelasticSheet({"c10": 0.4, "c01": 0.1, "c20": -0.02, "c11": 0.03})
    rng = np.random.default_rng(0)
    F = np.eye(2) + rng.uniform(-0.2, 0.2, (2, 5, 2, 2))
    P, dP = law.piola(F)
    for k, value in enumerate(law.values):
        up, down = law.values.copy(), law.values.copy()
        up[k], down[k] = value + 1e-4, value - 1e-4
        a, b = (law.with_values(v).piola(F, derivatives=False)[0] for v in (up, down))
        np.testing.assert_allclose(dP[k], (a - b) / 2e-4, atol=1e-9)
    # the stress is the slope of the energy
    c = law.coefficients

    def energy(F):
        J, t = np.linalg.det(F), (F**2).sum((-2, -1))
        i1, i2 = t + J**-2 - 3, J**2 + t * J**-2 - 3
        return sum(v * i1 ** int(k[1]) * i2 ** int(k[2]) for k, v in c.items())

    for i in range(2):
        for j in range(2):
            d = np.zeros((2, 2))
            d[i, j] = 1e-5
            slope = (energy(F + d) - energy(F - d)) / 2e-5
            np.testing.assert_allclose(P[..., i, j], slope, atol=1e-8)


def held_sheet(law, n=16, pull=0.35, steps=4, taper=(0.0, 0.0)):
    """A square sheet of 10 mm held by its lower side and the lower half of its left side,
    pulled by its upper side: bilinear elements, Newton's method with the stiffness of finite
    differences of the stresses; its thickness 2 mm on average, ``taper`` its changes from the
    middle to the outer points. Its points of integration, gradients and forces."""
    h = 10.0 / n
    node = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    quads = np.stack([node[:-1, :-1], node[1:, :-1], node[1:, 1:], node[:-1, 1:]], -1).reshape(
        -1, 4
    )
    X = np.stack(np.meshgrid(*[h * np.arange(n + 1)] * 2, indexing="ij"), -1).reshape(-1, 2)
    g = 0.5 / np.sqrt(3.0)
    points, rows, cols, vals = [], [], [], []
    for q, (r, s) in enumerate([(-g, -g), (g, -g), (g, g), (-g, g)]):
        N = np.array([(0.5 - r) * (0.5 - s), (0.5 + r) * (0.5 - s), (0.5 + r) * (0.5 + s),
                      (0.5 - r) * (0.5 + s)])  # fmt: skip
        dN = np.array([[-(0.5 - s), 0.5 - s, 0.5 + s, -(0.5 + s)],
                       [-(0.5 - r), -(0.5 + r), 0.5 + r, 0.5 - r]]) / h  # fmt: skip
        points.append(N @ X[quads])
        at = q * len(quads) + np.arange(len(quads))
        for a in range(4):
            for i in range(2):
                for j in range(2):
                    rows.append(4 * at + 2 * i + j)
                    cols.append(2 * quads[:, a] + i)
                    vals.append(np.full(len(quads), dN[j, a]))
    B = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(16 * len(quads), 2 * len(X)),
    )
    points = np.concatenate(points)
    bottom, top = X[:, 1] < 1e-9, X[:, 1] > 10 - 1e-9
    left = (X[:, 0] < 1e-9) & (X[:, 1] < 5 + 1e-9)
    fixed = np.repeat(bottom | top | left, 2)
    half = 0.5 * np.ptp(points, axis=0)
    volume = 0.25 * h * h * 2.0
    weight = np.repeat(1.0 + (points - 5.0) / half @ np.array(taper), 4) * volume
    u = np.zeros(2 * len(X))
    gradients, forces = [], []
    stress = lambda F: law.piola(F[None], derivatives=False)[0][0]  # noqa: E731
    for k in range(1, steps + 1):
        u[2 * np.flatnonzero(top) + 1] = 10.0 * pull * k / steps
        for _ in range(30):
            F = np.eye(2) + (B @ u).reshape(-1, 2, 2)
            P = stress(F)
            f = B.T @ (P.ravel() * weight)
            if np.linalg.norm(f[~fixed]) < 1e-11 * max(np.linalg.norm(f[fixed]), 1e-9):
                break
            D = np.zeros((len(F), 4, 4))
            for m in range(4):
                d = np.zeros((2, 2))
                d.flat[m] = 1e-6
                D[:, :, m] = (stress(F + d) - stress(F - d)).reshape(-1, 4) / 2e-6
            at = np.arange(4 * len(F)).reshape(-1, 4)
            r, c = np.repeat(at, 4, axis=1).ravel(), np.tile(at, (1, 4)).ravel()
            K = B.T @ sparse.csr_matrix((D.ravel() * np.repeat(weight, 4), (r, c))) @ B
            u[~fixed] -= spsolve(K[~fixed][:, ~fixed].tocsc(), f[~fixed])
        else:
            raise AssertionError("no equilibrium")
        gradients.append(F)
        forces.append(f[2 * np.flatnonzero(top) + 1].sum())
    return points, np.stack(gradients), np.array(forces), volume / 2.0


@pytest.fixture(scope="module")
def mooney():
    law = HyperelasticSheet({"c10": 0.4, "c01": 0.15})
    points, F, force, area = held_sheet(law)
    options = {
        "axis": 1,
        "ends": (0.0, 10.0),
        "sides": (0.0, 10.0),
        "mesh": (8, 8),
        "held": (True, False),
    }
    return law, FieldTest(points, F, force, area, 2.0, **options)


@pytest.mark.parametrize("fields", VIRTUAL_FIELDS)
def test_every_virtual_field_finds_the_law_of_a_finite_element_sheet(mooney, fields):
    """The virtual mesh being coarser than that of the solution and nested in it, its
    equilibrium is exact: so is the law, whatever the virtual fields and the start."""
    law, test = mooney
    fit = identify_fields(HyperelasticSheet({"c10": 1.0, "c01": 1.0}), test, fields=fields)
    assert fit.converged
    np.testing.assert_allclose(fit.values, law.values, rtol=1e-6)
    assert fit.force_error() < 1e-7
    assert "c10" in fit.table()
    assert fit.condition < 1e4


def test_a_side_that_holds_the_sheet_must_be_told(mooney):
    """Without it, the force that the held side takes is laid on the law."""
    law, test = mooney
    free = replace(test, held=(False, False))
    fit = identify_fields(HyperelasticSheet({"c10": 1.0, "c01": 1.0}), free)
    assert np.abs(fit.values / law.values - 1.0).max() > 0.02


@pytest.mark.parametrize("fields", ("sensitivity", "mesh"))
def test_a_taper_of_the_thickness_is_found_with_the_law(mooney, fields):
    """A sheet thicker at one side, taken as even, gives Mooney and Rivlin's parameters that it
    does not have, though the force is followed; its taper found with them, both are exact."""
    law, even = mooney
    taper = (-0.08, -0.25)
    points, F, force, area = held_sheet(law, taper=taper)
    test = replace(even, points=points, gradients=F, force=force, areas=area)
    start = HyperelasticSheet({"c10": 1.0, "c01": 1.0})
    blind = identify_fields(start, test, fields=fields)
    assert np.abs(blind.values / law.values - 1.0).max() > 0.1
    assert blind.balance_error() > 0.05
    fit = identify_fields(start, test, fields=fields, taper=True)
    assert fit.names == ("c10", "c01", "taper_x", "taper_y")
    assert fit.converged
    np.testing.assert_allclose(fit.values, [*law.values, *taper], atol=1e-5)
    np.testing.assert_allclose(fit.tests[0].taper, taper, atol=1e-5)
    assert fit.balance_error() < 1e-5
    np.testing.assert_allclose(fit.law.values, law.values, atol=1e-5)
    # the sheet that carries its taper needs no more looking for it
    again = identify_fields(start, fit.tests[0], fields=fields)
    np.testing.assert_allclose(again.values, law.values, atol=1e-5)
    assert fit.check_steps()["stress"] < 1e-4


def test_a_taper_for_each_of_two_tests(mooney):
    law, even = mooney
    points, F, force, area = held_sheet(law, taper=(0.1, 0.0))
    test = replace(even, points=points, gradients=F, force=force, areas=area)
    fit = identify_fields(law, [even, test], taper=True)
    assert fit.names[2:] == ("taper_x(0)", "taper_y(0)", "taper_x(1)", "taper_y(1)")
    np.testing.assert_allclose(fit.values, [*law.values, 0.0, 0.0, 0.1, 0.0], atol=1e-5)


def test_the_balance_tells_a_law_of_the_wrong_kind(mooney):
    """The uniform field asks for the force alone: a law of another kind gives it, and leaves
    the sheet out of balance; ``check`` reads the same errors without a fit."""
    law, test = mooney
    right = identify_fields(HyperelasticSheet({"c10": 1.0, "c01": 1.0}), test, fields="uniform")
    wrong = identify_fields(
        HyperelasticSheet({"c01": 0.5, "c20": 0.01, "c02": 0.01}), test, fields="uniform"
    )
    assert right.balance_error() < 1e-6
    assert wrong.force_error() < 0.005
    assert wrong.balance_error() > 5 * wrong.force_error()
    assert test.check(law) == pytest.approx({"force": 0.0, "balance": 0.0}, abs=1e-6)
    seen = test.check(wrong.law)
    assert seen["force"] == pytest.approx(wrong.force_error(), rel=1e-9)
    assert seen["balance"] == pytest.approx(wrong.balance_error(), rel=1e-9)
    # twice as stiff: the force and the balance are off by what the sheet carries
    assert test.check(HyperelasticSheet({"c10": 0.8, "c01": 0.3}))["balance"] == pytest.approx(
        1.0, abs=0.5
    )


def test_the_strain_that_each_phase_reached():
    x = grid(8, 4)
    label = (x[:, 0] > 4.0).astype(int)
    F = np.tile(np.eye(2), (2, len(x), 1, 1))
    F[1, label == 0] = np.diag([np.exp(0.2), 1.0])
    F[1, label == 1] = [[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]]  # a rotation
    test = FieldTest(x, F, [0.0, 1.0], 1.0, 1.0, labels=label)
    np.testing.assert_allclose(test.strains(), [[0.2, 0.2], [0.0, 0.0]], atol=1e-12)
    assert test.strains((0.5,)).shape == (2, 1)


def test_two_tests_together_and_one_parameter_kept(mooney):
    _, test = mooney
    start = HyperelasticSheet({"c10": 1.0, "c01": 0.15}, free=("c10",))
    fit = identify_fields(start, [test.select(slice(0, 2)), test.select(slice(2, 4))])
    assert fit.names == ("c10",)
    assert fit.by_name["c10"] == pytest.approx(0.4, rel=1e-6)
    assert len(fit.forces) == 2
    assert fit.law.coefficients["c01"] == 0.15
    assert fit.check_steps()["stress"] < 1e-8


def test_two_phases_and_a_phase_that_the_test_does_not_strain():
    """Two strips side by side take the same stretch: two laws of one parameter are told apart
    by their stresses; a phase that nothing strains has an unknown law, and says so."""
    x = grid(16, 8, 0.5)
    label = (x[:, 1] > 2.0).astype(int)
    s = np.linspace(1.05, 1.5, 6)
    F = np.zeros((6, len(x), 2, 2))
    F[..., 0, 0], F[..., 1, 1] = s[:, None], (s**-0.5)[:, None]
    laws = [HyperelasticSheet({"c10": 0.3}), HyperelasticSheet({"c20": 0.2})]
    force = 4.0 * (laws[0].tension(s) + laws[1].tension(s)) / 2.0
    test = FieldTest(x, F, force, 0.25, 1.0, labels=label)
    start = [HyperelasticSheet({"c10": 1.0}), HyperelasticSheet({"c20": 1.0})]
    fit = identify_fields(start, test, fields="uniform")
    np.testing.assert_allclose(fit.values, [0.3, 0.2], rtol=1e-8)
    with pytest.raises(ValueError, match="several phases"):
        _ = fit.law
    still = F.copy()
    still[:, label == 1] = np.eye(2)
    fit = identify_fields(start, FieldTest(x, still, force, 0.25, 1.0, labels=label))
    assert np.isinf(fit.errors[1]) and np.isfinite(fit.errors[0])
    assert np.isinf(fit.condition)
    assert "do not depend on them: c20[1]" in fit.table()


def test_tests_and_calls_that_make_no_sense_are_refused():
    x = grid(4, 4)
    F = np.tile(np.eye(2) * 1.1, (2, 16, 1, 1))
    law = HyperelasticSheet({"c10": 1.0})
    with pytest.raises(ValueError, match="gradients"):
        FieldTest(x, F, [1.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="inverted"):
        FieldTest(x, -F * [[1.0, 0.0], [0.0, -1.0]], [1.0, 2.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="missing"):
        FieldTest(x, F * np.nan, [1.0, 2.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="beyond the ends"):
        FieldTest(x, F, [1.0, 2.0], 1.0, 1.0, ends=(1.0, 3.0))
    with pytest.raises(ValueError, match="taper"):
        FieldTest(x, F, [1.0, 2.0], 1.0, 1.0, taper=(0.7, 0.7))
    test = FieldTest(x, F, [1.0, 2.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="fields"):
        identify_fields(law, test, fields="random")
    with pytest.raises(ValueError, match="label"):
        identify_fields([law, law], test)
    with pytest.raises(ValueError, match="without force"):
        identify_fields(law, FieldTest(x, F, [0.0, 0.0], 1.0, 1.0))
    with pytest.raises(ValueError, match="c10"):
        HyperelasticSheet({"mu": 1.0})
    with pytest.raises(ValueError, match="free"):
        HyperelasticSheet({"c10": 1.0}, free=("c01",))
