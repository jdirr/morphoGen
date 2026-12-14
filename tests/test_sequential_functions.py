"""Sequential Cox Boolean random functions (Jeulin 2021, §12.3): the law of the supremum of
primary functions on the grains of a sequential Cox Boolean model, by the book's first
order (12.32) and by the closure on pairs; the multi-component sequential Cox mosaic
random function (§12.3.4) against its first-order evolution (12.40)–(12.41) and the closed
form of the germs falling outside the grains (p. 450)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import model_from_config
from morphogen.models.random_functions import RandomFunction
from morphogen.models.sequential import SequentialCoxBoolean
from morphogen.models.sequential_functions import CoxMosaicFunction, SequentialCoxFunction

U = {"type": "uniform", "low": 0.5, "high": 1.5}


def fractions(model, n=3, size=12.0, res=40):
    images = [model.generate(mg.Domain.cube(size, periodic=True), seed=seed)
              .voxelize((res, res, res)).data for seed in range(n)]  # fmt: skip
    v = np.stack(images)
    return np.array([np.mean(v == k) for k in range(int(model.theory().get("n", 0)) + 3)])


def test_sequential_cox_function_first_order_and_pairs():
    """Aggregated cones (the first kind inside the union of the grains): the closure on
    pairs within 0.012 of the realizations, the first order (12.32) about 10 % above."""
    grains = SequentialCoxBoolean(radius_1=0.6, radius_2=1.0, coverage_1=0.6, coverage_2=0.3)
    model = SequentialCoxFunction(grains=grains, heights=(1.0, U), volume_fraction=0.2)
    th = model.theory()
    assert abs(th["volume_fraction"] - 0.2) < 1e-6
    sim = fractions(model)[1]
    assert abs(sim - th["volume_fraction_pair"]) < 0.012, (sim, th)
    assert th["volume_fraction_first"] - sim > 0.01
    # the matrix out of every grain: the fraction of the random set's closure
    j1, j2 = grains.exposures("pair")
    assert np.isclose(th["matrix_fraction_pair"], np.exp(-0.6 * j1 - 0.3 * j2))
    s = model.generate(mg.Domain.cube(6.0, periodic=True), seed=1)
    assert isinstance(s, RandomFunction) and s.combination == "sup"


def test_cox_mosaic_function_evolution_and_realizations():
    """The germs outside the grains only: ``q = 1 / (1 + a τ)`` from the first-order
    evolution; a mosaic of two values whose phases steer the germs, against realizations
    (the first order within 0.02 here; up to 20 % off when the germs follow the values)."""
    alone = CoxMosaicFunction(values=(1.0, 2.0), radii=(0.8,), coverages=(0.6, 0.4, 0, 0, 0, 0))
    taus = np.array([0.2, 1.0, 0.5])
    assert np.allclose(alone.evolution(taus)[:, 0], alone.uncovered_closed_form(taus))
    model = CoxMosaicFunction(values=(1.0, 2.0), radii=(0.8,),
                              coverages=(0.6, 0.3, 0.0, 0.8, 0.0, 0.8))  # fmt: skip
    th = model.theory()
    sim = fractions(model)
    for j in range(3):
        assert abs(sim[j] - th[f"phase_{j}_fraction"]) < 0.025, (j, sim, th)
    s = model.generate(mg.Domain.cube(6.0, periodic=True), seed=2)
    assert set(np.unique(s.heights)) <= {1.0, 2.0}
    back = type(s)._from_geometry(s.domain, s._geometry())
    pts = np.random.default_rng(0).uniform(0, 6, (500, 3))
    assert np.array_equal(back.phases_at(pts), s.phases_at(pts))
    assert set(np.unique(s.phases_at(pts))) <= {0, 1, 2}


def test_config_and_errors():
    m = model_from_config({"type": "sequential_cox_function",
                           "grains": {"type": "sequential_cox_boolean", "radius_1": 0.5,
                                      "radius_2": 0.8, "coverage_1": 0.5, "coverage_2": 0.3},
                           "thresholds": [0.5]})  # fmt: skip
    assert np.isclose(m.field_thresholds()[0], 0.5)
    with pytest.raises(ValueError):
        CoxMosaicFunction(values=(2.0, 1.0))
    with pytest.raises(ValueError):
        CoxMosaicFunction(coverages=(0.5, 0.5))
    with pytest.raises(ValueError):
        CoxMosaicFunction(coverages=(0.5, 0.0, 0.1, 0.0, 0.0, 0.0)).uncovered_closed_form()
