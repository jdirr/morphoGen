"""Iterated dead leaves (Jeulin 2021, §11.2.9, §14.2.4, §11.2.8): the reduced covariogram
of the grains of generation k, r_k = r / (2^k - r (2^k - 1)), against the probability that
two points lie in one class of realizations, the Boolean model of the grains of
generation k against q^(2 - r_k), and leaves of cubes turned about z."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Constant, Uniform
from morphogen.kernels import voxel_leaves as vl
from morphogen.models.iterated_leaves import IteratedDeadLeaves, iterated_covariogram

DOMAIN = mg.Domain.cube(9.6, periodic=True)
D = np.array([1, 3, 5])  # cells of 0.2


def _same_class(model, seeds=2, axes=(0, 1, 2)):
    est = np.zeros(len(D))
    for seed in range(seeds):
        lab = model.generate(DOMAIN, seed=seed).cell_labels
        for ax in axes:
            est += np.array([np.mean(lab == np.roll(lab, d, axis=ax)) for d in D])
    return est / (seeds * len(axes))


def test_iterated_covariogram_is_the_recursion_of_the_dead_leaves():
    """r_k is r_(k-1) / (2 - r_(k-1)), the probability of one class of a dead leaves
    tessellation of the grains of generation k - 1 (11.9, 11.22)."""
    r = np.linspace(0.0, 1.0, 11)
    rk = r.copy()
    for k in range(1, 5):
        rk = rk / (2.0 - rk)
        assert iterated_covariogram(r, k) == pytest.approx(rk, abs=1e-12)
    assert iterated_covariogram(1.0, 3) == pytest.approx(1.0)


@pytest.mark.parametrize("k", [1, 2])
def test_classes_of_the_generations_follow_the_closed_form(k):
    model = IteratedDeadLeaves(size=Constant(1.0), generations=k, cell_size=0.2, library_size=48)
    theory = model.same_class_probability(D * 0.2)
    assert _same_class(model) == pytest.approx(theory, abs=0.02)
    field = model.generate(DOMAIN, seed=5)
    assert field.phases.mean() == pytest.approx(0.5, abs=0.12)
    assert model.covariance(0.0, phase=1) == pytest.approx(0.5)


def test_boolean_model_of_the_grains_of_the_dead_leaves():
    model = IteratedDeadLeaves(size=Constant(1.0), generations=1, output="boolean",
                               volume_fraction=0.4, cell_size=0.2, library_size=48)  # fmt: skip
    q, qq = [], np.zeros(len(D))
    for seed in range(3):
        ph = model.generate(DOMAIN, seed=seed).phases == 0
        q.append(ph.mean())
        for ax in range(3):
            qq += np.array([np.mean(ph & np.roll(ph, d, axis=ax)) for d in D]) / 9
    assert np.mean(q) == pytest.approx(0.6, abs=0.03)
    assert qq == pytest.approx(model.covariance(D * 0.2, phase=0), abs=0.02)


def test_leaves_of_cubes_turned_about_z():
    """The polycrystalline salt (§11.2.8): cubes of random sides, axes along z."""
    model = IteratedDeadLeaves(size=Uniform(0.6, 1.2), grain="cube", generations=1,
                               cell_size=0.2, library_size=48)  # fmt: skip
    assert _same_class(model, axes=(0,)) == pytest.approx(model.same_class_probability(D * 0.2),
                                                          abs=0.02)  # fmt: skip
    assert _same_class(model, axes=(2,)) == pytest.approx(
        model.same_class_probability(D * 0.2, "z"), abs=0.02
    )


def test_voxel_grains_and_errors():
    ball = vl.ball_offsets(5.0)
    assert len(ball) == pytest.approx(4.0 / 3.0 * np.pi * 125, rel=0.02)
    cube = vl.cube_offsets(6.0, 0.3, (0.2, -0.1, 0.4))
    assert len(cube) == pytest.approx(216, rel=0.1)
    with pytest.raises(ValueError, match="grain"):
        IteratedDeadLeaves(grain="cone")
    with pytest.raises(ValueError, match="output"):
        IteratedDeadLeaves(output="tree")
    with pytest.raises(ValueError, match="generations"):
        IteratedDeadLeaves(generations=0)
    with pytest.raises(ValueError, match="library_size"):
        IteratedDeadLeaves(size=Constant(2.0), cell_size=0.1, library_size=20)
