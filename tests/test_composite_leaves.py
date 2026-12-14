"""Composite dead leaves: the boundaries of a dead leaves tessellation dilated by a ball
(Jeulin 2021, exercises 11.13.4 and 11.13.5)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Constant, Uniform
from morphogen.models.composite_leaves import CompositeDeadLeaves, dilated_boundaries
from morphogen.models.deadleaves import DeadLeavesModel

DOMAIN = mg.Domain.cube(6.0, periodic=True)


def test_closed_forms_are_consistent():
    m = CompositeDeadLeaves(radius=Uniform(0.6, 1.2), boundary=0.2)
    h = np.linspace(0.0, 4.0, 41)
    q = float(m.capacity(0.0))
    c00, c01, c11 = m.covariance(h, 0), m.covariance(h, 0, 1), m.covariance(h, 1)
    np.testing.assert_allclose(c01, m.covariance(h, 1, 0))
    np.testing.assert_allclose(c00 + c01, q)  # sum over the phases of the second point
    np.testing.assert_allclose(c01 + c11, 1.0 - q)
    np.testing.assert_allclose([c00[0], c11[0]], [q, 1.0 - q])
    np.testing.assert_allclose(c00[-1], q * q)  # beyond the leaves
    e = 1e-6  # the slope at 0: the specific surface of the cells
    slope = -4.0 * (m.covariance(e, 0) - q) / e
    assert slope == pytest.approx(m.specific_surface(), rel=1e-5)
    # a ball of radius r in the cells: the cells of the boundaries dilated by δ + r
    wider = CompositeDeadLeaves(radius=Uniform(0.6, 1.2), boundary=0.5)
    assert m.capacity(0.3) == pytest.approx(wider.capacity(0.0))
    assert m.lineal_path(0.0) == pytest.approx(q)
    assert CompositeDeadLeaves(radius=Constant(0.5), boundary=0.5).theory()["cell_fraction"] == 0


def test_the_cells_are_the_points_whose_ball_lies_in_one_class():
    """Exercise 11.13.4: a point is in the dilated boundaries when the ball ``B(x, δ)`` meets
    two classes of the dead leaves tessellation."""
    base = DeadLeavesModel(radius=Constant(1.0), phase_fractions=(1.0,)).generate(DOMAIN, 3)
    delta = 0.25
    comp = dilated_boundaries(DOMAIN, base.centers, base.radii, delta)
    rng = np.random.default_rng(0)
    x = DOMAIN.lower + rng.random((800, 3)) * DOMAIN.lengths
    phase = comp.cell_phases[comp.leaf_of(x)]
    u = rng.normal(size=(400, 3))
    ball = u / np.linalg.norm(u, axis=1)[:, None] * delta * rng.random((400, 1)) ** (1 / 3)
    ball[:200] = u[:200] / np.linalg.norm(u[:200], axis=1)[:, None] * delta  # and its sphere
    labels = base.leaf_of((x[:, None, :] + ball[None]).reshape(-1, 3)).reshape(len(x), -1)
    several = (labels != labels[:, :1]).any(axis=1)
    assert np.all(phase[several] == 1)  # two classes in the ball: a boundary point
    assert np.mean(phase[~several] == 0) > 0.98  # the ball in one class (up to the sampling)


def test_covariances_and_lineal_path_of_realizations():
    m = CompositeDeadLeaves(radius=Constant(1.0), boundary=0.2)
    n = 96
    d = np.arange(0, 25, 4)
    h = d * DOMAIN.lengths[0] / n
    est = {k: np.zeros(len(d)) for k in ("00", "01", "11", "lp")}
    for seed in (1, 2):
        ph = m.generate(DOMAIN, seed=seed).voxelize(n).data
        a, b = ph == 0, ph == 1
        for ax in range(3):
            shift = [np.roll(a, -j, axis=ax) for j in d]
            est["00"] += [np.mean(a & s) for s in shift]
            est["01"] += [np.mean(np.roll(b, -j, axis=ax) & a) for j in d]
            est["11"] += [np.mean(b & np.roll(b, -j, axis=ax)) for j in d]
            run, out = a.copy(), []
            for j in range(d[-1] + 1):
                run &= np.roll(a, -j, axis=ax)
                out.append(run.mean())
            est["lp"] += np.array(out)[d]
    for k, (i, j) in {"00": (0, 0), "01": (0, 1), "11": (1, 1)}.items():
        np.testing.assert_allclose(est[k] / 6, m.covariance(h, i, j), atol=0.012)
    np.testing.assert_allclose(est["lp"] / 6, m.lineal_path(h), atol=0.012)


def test_parameters():
    with pytest.raises(ValueError, match="boundary"):
        CompositeDeadLeaves(boundary=0.0)
    m = CompositeDeadLeaves(radius=Constant(1.0), boundary=0.2)
    t = m.theory()
    assert t["cell_fraction"] == pytest.approx(0.8**3 / 1.2**3)
    assert t["volume_fraction"] == pytest.approx(1.0 - 0.8**3 / 1.2**3)
    assert m.leaf_model().radius.mean() == pytest.approx(1.2)
