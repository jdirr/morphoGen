"""The checks of surrogates: whole designs held out, the error of each descriptor, and what needs
no network."""

import numpy as np
import pytest

from morphogen import design
from morphogen.design import CyclicBlocks, DesignSpace

OPTIONS = {"hidden": (48, 48), "epochs": 150, "batch": 32, "learning_rate": 3e-3, "patience": 40,
           "dtype": "float64"}  # fmt: skip


def test_split_keeps_designs_whole():
    """Equal designs and given groups on one side; single designs drawn one by one; the share
    asked, to a group."""
    rng = np.random.default_rng(0)
    tile = CyclicBlocks(4, 2)
    base = rng.integers(2, size=(60, 8)).astype(float)
    x = np.vstack([tile.shifted(base, k) for k in (0, 1, 3)])
    for groups in (None, tile.canonical, tile.canonical(x), [str(k % 9) for k in range(180)]):
        train, held = design.split_designs(x, 0.25, groups=groups, seed=3)
        assert sorted([*train, *held]) == list(range(180))
        group = design.design_groups(x, groups)
        assert not set(group[train]) & set(group[held])
        assert abs(len(held) - 45) <= np.bincount(group).max()
        assert group[0] == 0 and np.all(np.diff(np.unique(group, return_index=True)[1]) > 0)
    alone = np.arange(50.0)[:, None]
    train, held = design.split_designs(alone, 0.3, seed=1)
    order = np.random.default_rng(1).permutation(50)
    assert len(held) == 15 and sorted(held) == sorted(np.flatnonzero(np.argsort(order) < 15))
    assert len(design.split_designs(alone, 0.0)[1]) == 0
    with pytest.raises(ValueError, match="two at least"):
        design.split_designs(np.ones((5, 2)))
    with pytest.raises(ValueError, match="a label of each"):
        design.split_designs(alone, groups=[1, 2])
    with pytest.raises(ValueError, match="fraction"):
        design.split_designs(alone, 1.0)


def test_runs_of_one_design_tell_nothing():
    """Descriptors drawn at random for each design and run five times: a validation by rows finds
    a surrogate that explains nearly all of them, one by designs that it explains nothing."""
    rng = np.random.default_rng(2)
    space = DesignSpace.binary(10)
    x = np.unique(rng.integers(2, size=(120, 10)), axis=0).astype(float)
    y = rng.normal(size=(len(x), 2))
    x, y = np.repeat(x, 5, axis=0), np.repeat(y, 5, axis=0)
    y = y + 0.05 * rng.normal(size=y.shape)
    by_rows = design.train_surrogate(space, x, y, groups=np.arange(len(x)), **OPTIONS)
    whole = design.train_surrogate(space, x, y, **OPTIONS)
    assert min(by_rows.history["validation_r2"]) > 0.9
    assert max(whole.history["validation_r2"]) < 0.2
    check = design.cross_check(space, x, y, folds=3, **OPTIONS)
    assert np.all(check.r2 < 0.1) and np.all(check.skill < 0.1)
    assert check.scatter == pytest.approx([0.05, 0.05], rel=0.1)
    assert check.rows == len(x) and check.designs == len(x) // 5 and check.seen == 0


def test_check_of_each_descriptor():
    """Of two descriptors, the affine one is no merit of the network and the curved one is; exact
    values of the errors, of the baselines and of the designs seen."""
    rng = np.random.default_rng(4)
    space = DesignSpace.binary(1, [(0.0, 1.0)] * 4)
    x = np.column_stack([rng.integers(2, size=1200), rng.uniform(size=(1200, 4))])
    angle = 3.0 * (x[:, 1] + x[:, 2] - x[:, 3]) + x[:, 0]
    y = np.column_stack([2.0 * x[:, 3] + x[:, 0], np.sin(angle)])
    train, held = design.split_designs(x, 0.25, seed=0)
    sur = design.train_surrogate(space, x[train], y[train], **OPTIONS)
    check = design.check_surrogate(sur, (x[train], y[train]), (x[held], y[held]),
                                   names=("affine", "curved"))  # fmt: skip
    assert check.seen == 0 and check.designs == check.rows == len(held)
    assert check.baselines["affine"][0] < 1e-12 and check.skill[0] < 0
    assert check.r2.min() > 0.97 and check.skill[1] > 0.85
    gap = sur.predict(x[held]) - y[held]
    assert check.rmse == pytest.approx(np.sqrt(np.mean(gap**2, axis=0)))
    assert np.array_equal(check.worst, np.abs(gap).max(axis=0)) and np.isnan(check.scatter).all()
    near = [np.argmin(np.sum((x[train] - one) ** 2, axis=1)) for one in x[held]]
    assert check.baselines["nearest"] == pytest.approx(
        np.sqrt(np.mean((y[train][near] - y[held]) ** 2, axis=0)), rel=1e-2
    )
    rows = check.table()
    assert [r["descriptor"] for r in rows] == ["affine", "curved"]
    assert rows[1]["skill"] == check.skill[1] and rows[1]["rmse_mean"] > rows[1]["rmse"]
    # designs of the training, by a symmetry too
    again = design.check_surrogate(sur, (x[train], y[train]), (x[train][:7], y[train][:7]))
    assert again.seen == 7
    turned = design.check_surrogate(sur, (x[train], y[train]), (x[held], y[held]),
                                    groups=lambda d: d[:, 0])  # fmt: skip
    assert turned.seen == turned.designs == 2


def test_refusals():
    space = DesignSpace.binary(2)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    sur = design.train_surrogate(space, x, x.sum(axis=1), epochs=2, hidden=(4,), validation=0.0)
    with pytest.raises(ValueError, match="names"):
        design.check_surrogate(sur, (x, x[:, 0]), (x, x[:, 0]), names=("a", "b"))
    with pytest.raises(ValueError, match="one finite row"):
        design.check_surrogate(sur, (x, x[:, 0]), (x[:0], x[:0, 0]))
    with pytest.raises(ValueError, match="a function"):
        design.check_surrogate(sur, (x, x[:, 0]), (x, x[:, 0]), groups=[0, 1, 2, 3])
    with pytest.raises(ValueError, match="folds"):
        design.cross_check(space, x, x[:, 0], folds=5)
