"""Inverse design by a neural adjoint (morphogen.design.adjoint; theory notes §298)."""

import numpy as np
import pytest

from morphogen import design
from morphogen.design.adjoint import FORMAT, CyclicBlocks, DesignSpace, Network, Surrogate


def _loss(net, x, t):
    return 0.5 * float(np.sum((net(x) - t) ** 2))


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_gradients_match_finite_differences(activation):
    rng = np.random.default_rng(1)
    net = Network((5, 7, 6, 3), activation, rng)
    x, t = rng.standard_normal((4, 5)), rng.standard_normal((4, 3))
    out, cache = net.forward(x, keep=True)
    gw, gb, gx = net.backward(cache, out - t, inputs=True)
    eps = 1e-6
    for i, (w, b) in enumerate(zip(net.weights, net.biases, strict=True)):
        for arr, grad in ((w, gw[i]), (b, gb[i])):
            for idx in [
                tuple(np.unravel_index(k, arr.shape)) for k in (0, arr.size // 2, arr.size - 1)
            ]:
                v = arr[idx]
                arr[idx] = v + eps
                up = _loss(net, x, t)
                arr[idx] = v - eps
                down = _loss(net, x, t)
                arr[idx] = v
                assert (up - down) / (2 * eps) == pytest.approx(grad[idx], abs=1e-7)
    for k in range(5):
        xp, xm = x.copy(), x.copy()
        xp[2, k] += eps
        xm[2, k] -= eps
        fd = (_loss(net, xp, t) - _loss(net, xm, t)) / (2 * eps)
        assert fd == pytest.approx(gx[2, k], abs=1e-7)
    np.testing.assert_allclose(net.input_gradient(x, out - t), gx)
    assert net.n_weights == 5 * 7 + 7 + 7 * 6 + 6 + 6 * 3 + 3


def test_gumbel_softmax_tends_to_one_hot():
    rng = np.random.default_rng(0)
    logits = np.log(np.array([0.2, 0.5, 0.3]))
    noise = rng.gumbel(size=(20000, 3))
    hot = design.gumbel_softmax(logits, 0.01, noise=noise)
    # nearly one-hot at a low temperature, but for near ties of the noisy logits
    tops = [np.mean(design.gumbel_softmax(logits, tau, noise=noise).max(axis=1))
            for tau in (3.0, 1.0, 0.3, 0.1, 0.01)]  # fmt: skip
    assert np.all(np.diff(tops) > 0) and tops[-1] > 0.99
    assert np.mean(hot.max(axis=1) > 0.99) > 0.95
    flat = design.gumbel_softmax(logits, 1e3, noise=noise)
    assert np.allclose(flat, 1.0 / 3.0, atol=0.01)  # nearly uniform at a high one
    # the argmax samples the categories with the probabilities softmax(l) (Gumbel-max)
    freq = np.bincount(np.argmax(hot, axis=1), minlength=3) / len(hot)
    np.testing.assert_allclose(freq, [0.2, 0.5, 0.3], atol=0.015)
    with pytest.raises(ValueError):
        design.gumbel_softmax(logits, 0.0)


def test_design_space_encodes_and_checks():
    space = DesignSpace((2, 3, 2), [(0.1, 1.0)])
    assert (space.n_variables, space.n_logits, space.n_inputs) == (4, 7, 6)
    enc = space.encode([[1, 2, 0, 0.5], [0, 0, 1, 1.0]])
    np.testing.assert_array_equal(enc, [[1, 0, 0, 1, 0, 0.5], [0, 1, 0, 0, 1, 1.0]])
    for bad in ([[2, 0, 0, 0.5]], [[0, 0.5, 0, 0.5]], [[0, 0, 0, 1.5]], [[0, 0, 0]]):
        with pytest.raises(ValueError):
            space.encode(bad)
    with pytest.raises(ValueError):
        DesignSpace((1,))
    with pytest.raises(ValueError):
        DesignSpace((), [(1.0, 0.0)])
    x = space.random(50, np.random.default_rng(0))
    assert space.check(x).shape == (50, 4)


def test_cyclic_blocks_turn_tiles():
    sym = CyclicBlocks(4, 3)
    tile = np.array([[1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0.4]])
    turns = np.vstack([sym.shifted(tile, k) for k in range(4)])
    np.testing.assert_array_equal(turns[1, :3], tile[0, 9:12])  # the last edge comes first
    assert np.all(turns[:, -1] == 0.4)  # the continuous value is left alone
    canon = sym.canonical(turns)
    assert np.all(canon == canon[0])
    x, y = sym.augment(tile, [[1.0, 2.0]])
    assert x.shape == (4, 13) and np.all(y == [1.0, 2.0])


def _toy():
    """Four bits, a variable of three categories and a value p on a grid of 0.1."""
    space = DesignSpace((2, 2, 2, 2, 3), [(0.0, 1.0)])
    rows = [[*b, c, p] for b in np.ndindex(2, 2, 2, 2) for c in range(3)
            for p in np.round(np.arange(0.0, 1.0001, 0.1), 10)]  # fmt: skip
    x = np.array(rows, dtype=float)

    def f(x):
        b, c, p = x[:, :4], np.eye(3)[x[:, 4].astype(int)], x[:, 5:6]
        return np.hstack([b * (1.0 + p), c * (0.5 + p), p, p**2])

    return space, x, f


@pytest.fixture(scope="module")
def toy():
    space, x, f = _toy()
    sur = _trained(space, x, f)
    return space, x, f, sur


def _trained(space, x, f):
    return design.train_surrogate(space, x, f(x), hidden=(64, 64), epochs=400, batch=64,
                                  learning_rate=3e-3, validation=0.1, patience=60,
                                  seed=0)  # fmt: skip


def test_toy_optimum_recovered(toy):
    _, _, f, sur = toy
    assert sur.history["best_loss"] < 2e-3
    star = np.array([[1, 0, 1, 1, 2, 0.7]])
    inv = design.invert(sur, f(star)[0], starts=200, steps=300, grid=0.1, seed=0)
    np.testing.assert_allclose(inv.designs[0], star[0])
    assert inv.losses[0] < 1e-3 and inv.losses[0] == inv.losses.min()
    assert np.all(np.diff(inv.losses) >= 0)
    np.testing.assert_allclose(inv.predicted[0], f(star)[0], atol=0.08)
    # the relaxed loss falls as the temperature does
    assert inv.history["temperature"][0] == pytest.approx(10.0)
    assert inv.history["temperature"][-1] == pytest.approx(1.0)
    assert np.mean(inv.history["mean_loss"][-20:]) < 0.2 * np.mean(inv.history["mean_loss"][:20])


def test_reproducible_and_saved(toy, tmp_path):
    space, x, f, sur = toy
    again = _trained(space, x, f)
    for a, b in zip(sur.network.weights, again.network.weights, strict=True):
        np.testing.assert_array_equal(a, b)
    goal = f(np.array([[0, 1, 1, 0, 1, 0.3]]))[0]
    one = design.invert(sur, goal, starts=50, steps=60, seed=3)
    two = design.invert(sur, goal, starts=50, steps=60, seed=3)
    np.testing.assert_array_equal(one.designs, two.designs)
    path = sur.save(tmp_path / "toy.npz")
    back = Surrogate.load(path)
    assert back.space == space and back.history["best_epoch"] == sur.history["best_epoch"]
    np.testing.assert_array_equal(back.predict(x[:20]), sur.predict(x[:20]))
    np.savez(tmp_path / "other.npz", format=np.array("other"))
    with pytest.raises(ValueError, match=FORMAT.split("-")[0]):
        Surrogate.load(tmp_path / "other.npz")


def test_warm_start_begins_at_the_best_given_designs(toy):
    _, x, f, sur = toy
    goal = f(np.array([[1, 1, 0, 0, 2, 0.4]]))[0]
    given = x[np.abs(x[:, 5] - 0.4) > 0.05]  # not the target's density
    nearest = np.argsort(sur.errors(given, np.repeat(goal[None], len(given), axis=0)))
    # one step: the candidates are the warm starts' own designs, best first
    inv = design.invert(sur, goal, starts=5, steps=1, initial=given, warm=5, top=5, grid=0.1)
    np.testing.assert_allclose(inv.designs, given[nearest[:5]])
    # the search goes on from there, and finds the target among designs never given
    inv = design.invert(sur, goal, starts=50, steps=300, initial=given, warm=25, grid=0.1)
    np.testing.assert_allclose(inv.designs[0], [1, 1, 0, 0, 2, 0.4])
    cold = design.invert(sur, goal, starts=50, steps=60, initial=given, seed=2)
    same = design.invert(sur, goal, starts=50, steps=60, initial=given, seed=2, warm=0)
    np.testing.assert_array_equal(cold.designs, same.designs)
    with pytest.raises(ValueError, match="warm"):
        design.invert(sur, goal, warm=3)
    with pytest.raises(ValueError, match="warm"):
        design.invert(sur, goal, initial=given, warm=-1)


def test_bound_penalty_and_clamp():
    space = DesignSpace.binary(1, [(0.0, 1.0)])
    p = np.linspace(0.3, 0.7, 41)
    x = np.column_stack([np.zeros(41), p])
    x = np.vstack([x, np.column_stack([np.ones(41), p])])
    sur = design.train_surrogate(space, x, np.column_stack([x[:, 1], 2 * x[:, 1]]),
                                 hidden=(32,), epochs=300, batch=16, learning_rate=1e-2,
                                 validation=0.0, seed=0)  # fmt: skip
    assert sur.x_mean[0] == pytest.approx(0.5) and sur.x_range[0] == pytest.approx(0.4)
    goal = np.array([0.9, 1.8])  # beyond the training values
    free = design.invert(sur, goal, starts=40, steps=300, penalty=0.0, seed=0)
    held = design.invert(sur, goal, starts=40, steps=300, penalty=10.0, seed=0)
    assert free.designs[0, 1] > 0.8
    assert held.designs[0, 1] < 0.72
    far = design.invert(sur, [5.0, 10.0], starts=40, steps=300, penalty=0.0, seed=0)
    assert np.all(far.designs[:, 1] <= 1.0) and far.designs[0, 1] == pytest.approx(1.0)


def test_errors_are_explained():
    space = DesignSpace.binary(2)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 4, dtype=float)
    sur = design.train_surrogate(space, x, x.sum(axis=1), hidden=(8,), epochs=5, validation=0.0)
    with pytest.raises(ValueError, match="target"):
        design.invert(sur, [1.0, 2.0])
    with pytest.raises(ValueError, match="descriptors"):
        design.train_surrogate(space, x, x[:3])
    with pytest.raises(ValueError, match="validation"):
        design.train_surrogate(space, x, x, validation=1.5)
    with pytest.raises(ValueError, match="activation"):
        Network((2, 3), "sigmoid")


@pytest.mark.slow
def test_rules_of_automata_inverted():
    """A small version of examples/neural_adjoint_rules.py: the surrogate of 3000 rules of
    the plane, inverted for the descriptors of the annealing rule and its top 20 candidates
    run, against fit_rule's genetic algorithm from the same noise."""
    from morphogen.automata.engine import CellularAutomaton
    from morphogen.automata.rules import LifeRule

    shape, steps, k = (32, 32, 1), 10, 8
    noise = np.random.default_rng(5).random(shape)

    def describe(row):
        bits = np.asarray(row[:-1]) > 0.5
        rule = LifeRule(np.flatnonzero(bits[: k + 1]), np.flatnonzero(bits[k + 1 :]))
        ca = CellularAutomaton(rule, neighbourhood="moore", radius=1, dims=2)
        evo = ca.run((noise < row[-1]).astype(np.uint8), steps, None, record=False)
        return design.structure_descriptors(evo.state, 4)

    space = DesignSpace.binary(2 * (k + 1), [(0.02, 0.98)])
    rng = np.random.default_rng(1)
    x = space.random(3000, rng)
    for row in x[:1500]:  # threshold rules, a few bits flipped
        b, s = rng.integers(2, 7, size=2)
        bits = np.zeros(2 * (k + 1))
        bits[b + 1 : k + 1] = 1
        bits[k + 1 + s :] = 1
        row[:-1] = np.where(rng.random(bits.size) < 0.08, 1 - bits, bits)
    y = np.array([describe(r) for r in x])
    # float64: the same surrogate on every processor. In float32 the BLAS kernels of each
    # processor round the products differently, and the surrogate trained, hence its
    # candidates, changes from one machine to the next (a best cost of 2.13 on some
    # runners of the CI, below 0.15 on others).
    sur = design.train_surrogate(space, x, y, hidden=(96, 96), epochs=300, batch=128,
                                 learning_rate=2e-3, patience=40, seed=0,
                                 dtype="float64")  # fmt: skip
    target = np.zeros(2 * (k + 1) + 1)
    target[[5, 6, 7, 8]] = 1  # B5678
    target[k + 1 + np.arange(4, 9)] = 1  # S45678
    target[-1] = 0.5
    goal = describe(target)
    inv = design.invert(sur, goal, starts=400, steps=300, top=20, initial=x, seed=0)
    costs = [design.descriptor_cost(describe(c), goal) for c in inv.designs]
    ga = design.fit_rule(goal, neighbourhood="moore", radius=1, dims=2, shape=shape,
                         steps=steps, population=12, generations=6,
                         rng=np.random.default_rng(5))  # fmt: skip
    # the top 20 candidates of this surrogate include a structure near the target (0.133),
    # as do the genetic algorithm's (from the same noise: its first draw). At this scale
    # that holds for 9 training seeds of 20: the others stop between 0.15 and 2.7, their
    # candidates often at a bound of the density, where the surrogate extrapolates
    # (theory notes §298).
    assert min(costs) < 0.15
    assert ga.cost < 0.3
    assert inv.distinct > 10
    # half the starts warm, at the 200 rules of least surrogate loss: the search ends at
    # or below the least surrogate loss of the rules given, and its top 10 holds a
    # structure near the target (0.041). That holds for 17 training seeds of 20, against 5
    # of 20 from random starts (theory notes §298).
    warm = design.invert(sur, goal, starts=400, steps=300, top=10, initial=x, seed=0, warm=200)
    least = sur.errors(x, np.repeat(goal[None], len(x), axis=0)).min()
    assert warm.losses[0] <= least * (1.0 + 1e-9)
    assert min(design.descriptor_cost(describe(c), goal) for c in warm.designs) < 0.15
