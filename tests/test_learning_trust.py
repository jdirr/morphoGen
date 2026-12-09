"""Trust in learned laws (morphogen.learning.trust): the paths held out of the training, the
domain of the training strains and the guard of the learned points, conformal bands of the
stresses over whole paths and their coverage, the break-even count, and their place in
``learn`` and its command."""

import json
import math
import warnings

import numpy as np
import pytest

from morphogen import cli
from morphogen.homogenization.behaviours import MFRONT
from morphogen.homogenization.materials import Material
from morphogen.homogenization.nonlinear import simulate_point
from morphogen.homogenization.paths import LoadingPath
from morphogen.learning import (
    Band,
    Dataset,
    Domain,
    DomainWarning,
    FeedForward,
    LearnedBehaviour,
    LearnedPoints,
    Recurrent,
    break_even,
    conformal_band,
    errors,
    generate,
    learn,
    learned_law,
    learned_material,
    load_model,
    path_scores,
    random_paths,
    stress_scales,
    train,
)
from morphogen.learning.run import TRAINING
from morphogen.learning.training import cubic_rotations, rotations, voigt_rotations
from morphogen.learning.trust import TOLERANCE

ELASTIC = {"young": 200000.0, "poisson": 0.3}


def _dataset(n, points=3, seed=0) -> Dataset:
    """``n`` paths of random strains and stresses, each known by its first time (its
    index)."""
    rng = np.random.default_rng(seed)
    times = np.arange(n)[:, None] * 10.0 + np.arange(points)
    return Dataset(times, rng.normal(size=(n, points, 6)), rng.normal(size=(n, points, 6)))


def _ids(data) -> list[int]:
    return [int(t) // 10 for t in data.times[:, 0]]


class _Linear:
    """A model that is not a network: the stresses ``k`` times the strains."""

    recurrent = False

    def __init__(self, k=1000.0):
        self.k = k

    def predict(self, strain):
        return self.k * np.asarray(strain)


def test_partition():
    data = _dataset(20)
    parts = data.partition(0.2, 0.15, 0.25, seed=3)
    assert list(parts) == ["training", "validation", "test", "calibration"]
    sizes = {k: v.n_paths for k, v in parts.items()}
    assert sizes == {"training": 8, "validation": 4, "test": 3, "calibration": 5}
    ids = [i for part in parts.values() for i in _ids(part)]
    assert sorted(ids) == list(range(20))  # disjoint, all the paths
    for part in parts.values():  # each path whole, its strains and stresses with it
        for i, k in zip(_ids(part), range(part.n_paths), strict=True):
            assert np.array_equal(part.strain[k], data.strain[i])
            assert np.array_equal(part.stress[k], data.stress[i])
    # reproducible, another seed another partition
    again = data.partition(0.2, 0.15, 0.25, seed=3)
    assert all(_ids(again[k]) == _ids(parts[k]) for k in parts)
    assert _ids(data.partition(0.2, 0.15, 0.25, seed=4)["test"]) != _ids(parts["test"])
    # without test nor calibration paths: the sets of split, whatever the fraction and seed
    for validation, seed in ((0.2, 0), (0.25, 3), (0.5, 7), (0.95, 1)):
        plain = data.partition(validation, seed=seed)
        assert list(plain) == ["training", "validation"]
        train_set, valid = data.split(validation, seed=seed)
        assert _ids(plain["training"]) == _ids(train_set)
        assert _ids(plain["validation"]) == _ids(valid)
    # the validation paths do not move when test and calibration paths are held out too
    assert _ids(parts["validation"]) == _ids(data.partition(0.2, seed=3)["validation"])
    # one path at least in each set
    small = data.partition(0.01, 0.01, 0.01)
    assert [v.n_paths for v in small.values()] == [17, 1, 1, 1]
    with pytest.raises(ValueError, match="no training path"):
        data.partition(0.5, 0.3, 0.2)
    with pytest.raises(ValueError, match="no training path"):
        _dataset(3).partition(0.25, 0.25, 0.25)
    for bad in ((0.0, 0.1, 0.1), (0.2, 1.0, 0.0), (0.2, 0.1, -0.1), (0.2, math.nan, 0.0)):
        with pytest.raises(ValueError, match="partition"):
            data.partition(*bad)
    with pytest.raises(ValueError, match="split"):
        data.split(0.0)


def test_domain():
    """The box and the ellipsoid: the training strains inside, a strain outside the box,
    one inside the box but across the correlation of two components, the file of the
    domain, a component never driven and isochoric strains."""
    rng = np.random.default_rng(0)
    u = rng.uniform(-0.01, 0.01, 400)
    e = np.column_stack([u, u + 5e-4 * rng.normal(size=400),
                         rng.uniform(-0.01, 0.01, (400, 4))])  # fmt: skip
    domain = Domain.from_data(e)
    assert domain.points == 400 and domain.symmetry == "none"
    assert np.allclose(domain.low, e.min(axis=0)) and np.allclose(domain.high, e.max(axis=0))
    assert domain.excess(e).max() < 1e-12  # the farthest point on the ellipsoid
    halfway = domain.mean + 0.5 * (e - domain.mean)
    assert np.all(domain.excess(halfway) == 0.0) and domain.contains(e, 1e-12).all()
    # outside the box: excess relative to the width of the component
    out = np.array([0.03, 0.03, 0.0, 0.0, 0.0, 0.0])
    box = (0.03 - domain.high[:2]) / (domain.high - domain.low)[:2]
    assert domain.excess(out) == pytest.approx(box.max(), rel=1e-12)
    # inside the box, against the correlation of 11 and 22: far outside the ellipsoid
    across = np.array([0.009, -0.009, 0.0, 0.0, 0.0, 0.0])
    assert np.all((across >= domain.low) & (across <= domain.high))
    assert domain.excess(across) > 5.0 and not domain.contains(across, margin=1.0)
    # strains (..., 6), NaN where they are not finite
    shaped = domain.excess(np.stack([e[:6], np.full((6, 6), np.nan)]).reshape(2, 3, 2, 6))
    assert shaped.shape == (2, 3, 2) and np.all(np.isnan(shaped[1]))
    # the file: JSON, the same domain
    again = Domain.from_dict(json.loads(json.dumps(domain.to_dict())))
    probe = rng.uniform(-0.03, 0.03, (50, 6))
    assert np.array_equal(again.excess(probe), domain.excess(probe))
    assert again.to_dict() == domain.to_dict()
    # the points outside, in one pass: their number and the largest excess (not NaN)
    probe[0] = np.nan
    excess = domain.excess(probe)
    assert domain.outside(probe, 0.1) == (np.sum(excess > 0.1), np.nanmax(excess))
    assert domain.outside(e) == (0, 0.0)
    # 33 and 23 never driven: their covariance zero, the domain thin along them
    flat = e.copy()
    flat[:, [2, 3]] = 0.0
    thin = Domain.from_data(flat)
    assert np.all(np.isfinite(thin.covariance)) and thin.excess(flat).max() < 1e-12
    side = np.zeros((3, 6))
    side[:, 2] = [1e-4, 1e-10, 1e-16]  # a strain of 33, a small one, the round-off
    assert thin.excess(side)[0] > 1.0 and thin.excess(side)[1] < 1e-2
    assert thin.excess(side)[2] < TOLERANCE * 1e-6
    # isochoric strains: a volumetric strain inside the box is far outside the domain
    paths = random_paths(20, segments=3, increments=4, volumetric=0.0, seed=1)
    strains = np.array([p.values for p in paths]).reshape(-1, 6)
    isochoric = Domain.from_data(strains)
    swell = np.array([0.002, 0.002, 0.002, 0.0, 0.0, 0.0])
    assert np.all((swell >= isochoric.low) & (swell <= isochoric.high))
    assert isochoric.excess(swell) > 10.0
    with pytest.raises(ValueError, match="vary"):
        Domain.from_data(np.zeros((5, 6)))
    with pytest.raises(ValueError, match="strains"):
        Domain.from_data(np.zeros((5, 3)))
    with pytest.raises(ValueError, match="strains"):
        domain.excess(np.zeros(5))


def test_domain_of_turned_paths():
    """The domain of a training turned by rotations holds the turned training strains: those
    of the 24 rotations of the cube, of any rotation (exactly: the box of the principal
    strains, the isotropic covariance), which the domain of the strains themselves does
    not."""
    paths = random_paths(10, segments=2, increments=3, components=["11", "12"], seed=2)
    e = np.array([p.values for p in paths]).reshape(-1, 6)
    plain = Domain.from_data(e)
    cubic = Domain.from_data(e, rotate="cubic")
    assert cubic.symmetry == "cubic" and cubic.points == e.shape[0]
    turned = np.einsum("rij,nj->rni", voigt_rotations(cubic_rotations())[0], e)
    assert cubic.excess(turned).max() < 1e-12
    isotropic = Domain.from_data(e, rotate=True)
    assert isotropic.symmetry == "isotropic"
    rng = np.random.default_rng(3)
    turned = np.einsum("nij,nj->ni", voigt_rotations(rotations(e.shape[0], rng))[0], e)
    assert isotropic.excess(turned).max() < 1e-9
    assert plain.excess(turned).max() > 1.0  # 22, 33, 23 and 31 never driven
    # the distance of a strain to the mean of the isotropic domain: of its invariants only
    one = np.repeat(e[-1:], 50, axis=0)
    again = np.einsum("nij,nj->ni", voigt_rotations(rotations(50, rng))[0], one)
    gaps = (again - isotropic.mean) @ np.linalg.inv(isotropic.covariance)
    distances = np.einsum("ni,ni->n", gaps, again - isotropic.mean)
    assert np.ptp(distances) < 1e-9 * distances.max()


def test_conformal_quantile():
    """The quantile of a band is the ``⌈(n + 1) level⌉``-th smallest score (infinite for too
    few paths), the score of a path the largest of its normalized gaps; the coverage of a
    band, its file, the scales of the components and a recurrent model."""
    model = _Linear(0.0)  # stresses zero: the gaps are the stresses of the data
    stress = np.zeros((4, 2, 6))
    for k, score in enumerate([0.4, 0.1, 0.3, 0.2]):
        stress[k, 1, k] = score * (-1) ** k  # the largest gap of the path, of either sign
        stress[k, 0, 5] = 0.5 * score
    data = Dataset(np.tile([0.0, 1.0], (4, 1)), np.zeros((4, 2, 6)), stress)
    ones = np.ones(6)
    assert np.allclose(path_scores(model, data, ones), [0.4, 0.1, 0.3, 0.2])
    for level, quantile in ((0.5, 0.3), (0.6, 0.3), (0.75, 0.4), (0.8, 0.4)):
        band = conformal_band(model, data, level, scales=ones)
        assert band.quantile == quantile and band.n == 4
    band = conformal_band(model, data, 0.5, scales=2.0 * ones)
    assert band.quantile == 0.15 and np.allclose(band.halfwidths, 0.3)
    assert band.covers(model, data) == 0.75  # three paths of four within ±0.3
    with pytest.warns(UserWarning, match="at least 9"):
        assert conformal_band(model, data, 0.9, scales=ones).quantile == math.inf
    # the file of a band, an infinite one too
    for b in (band, Band(0.9, math.inf, ones, 4, [0.4, 0.1, 0.3, 0.2])):
        again = Band.from_dict(json.loads(json.dumps(b.to_dict())))
        assert again.to_dict() == b.to_dict()
    # the scales of the components: their root mean squares, the largest for one unloaded
    assert np.allclose(stress_scales(data)[:4], np.sqrt([0.16, 0.01, 0.09, 0.04] / np.array(8)))
    assert stress_scales(data)[4] == stress_scales(data).max()  # 31 never loaded
    # a stress that is not finite: an infinite score
    data.stress[2, 1, 0] = np.nan
    assert path_scores(model, data, ones)[2] == math.inf
    with pytest.raises(ValueError, match="level"):
        conformal_band(model, data, 1.0)
    with pytest.raises(ValueError, match="scales"):
        path_scores(model, data, [1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    # a recurrent model runs each path from its natural state, at its times
    walks = generate(ELASTIC, random_paths(4, segments=2, increments=2, seed=0))
    recurrent = Recurrent(hidden=3)
    recurrent.setup(walks)
    scales = stress_scales(walks)
    gap = np.abs(recurrent.predict(walks.strain, walks.times) - walks.stress) / scales
    assert np.allclose(path_scores(recurrent, walks, scales), gap.max(axis=(1, 2)), rtol=1e-14)


@pytest.mark.parametrize("n", [9, 19])
def test_conformal_coverage(n):
    """Paths whose gaps to a model are drawn independently, of scales that vary from path
    to path (a heavy tail): the bands at 0.9 of ``n`` calibration paths hold over at least
    0.9 of the new paths on average over the draws, and over less than ``0.9 + 1/(n +
    1)``; with the scales of the calibration paths themselves too."""
    rng = np.random.default_rng(n)
    model = _Linear()

    def paths(count):
        strain = rng.uniform(-0.01, 0.01, (count, 4, 6))
        noise = rng.lognormal(0.0, 0.5, (count, 1, 1)) * rng.normal(size=(count, 4, 6))
        return Dataset(np.tile(np.arange(4.0), (count, 1)), strain, 1000.0 * strain + noise)

    fixed, given = [], []
    for _ in range(1000):
        calibration, fresh = paths(n), paths(100)
        band = conformal_band(model, calibration, 0.9, scales=np.ones(6))
        fixed.append(band.covers(model, fresh))
        given.append(conformal_band(model, calibration, 0.9).covers(model, fresh))
    for coverage in (np.mean(fixed), np.mean(given)):
        assert 0.9 - 0.015 < coverage < 0.9 + 1.0 / (n + 1) + 0.015
    # scores without ties: a coverage of k/(n + 1) on average, k = ⌈0.9 (n + 1)⌉
    assert abs(np.mean(fixed) - math.ceil(0.9 * (n + 1)) / (n + 1)) < 0.015


def test_break_even():
    # 100 paths of 2 s, a training of 50 s, 0.5 s per evaluation: 250 s saved at 1.5 s each
    assert break_even(samples=100, solve=2.0, train=50.0, infer=0.5) == pytest.approx(500 / 3)
    assert break_even(samples=0, solve=2.0, train=0.0, infer=1.0) == 0.0
    assert break_even(samples=10, solve=1.0, train=5.0, infer=1.0) == math.inf
    assert break_even(samples=10, solve=1.0, train=5.0, infer=3.0) == math.inf
    with pytest.raises(ValueError, match="nonnegative"):
        break_even(samples=10, solve=1.0, train=-5.0, infer=0.1)


def test_learn_with_test_and_calibration_paths(tmp_path, capsys):
    """``learn`` with test and calibration paths: the errors of the test paths (those of its
    partition), the domain and the band in its summary and in the file of the model, the
    cost; without them, the sets of the split as before; its command."""
    cfg = {"material": ELASTIC,
           "data": {"paths": 30, "segments": 1, "increments": 2, "validation": 0.2,
                    "test": 0.2, "calibration": 0.3},
           "model": {"kind": "feedforward", "hidden": [4]}, "training": {"epochs": 20},
           "trust": {"level": 0.8}, "output": str(tmp_path / "law.npz"),
           "save_data": str(tmp_path / "data.npz")}  # fmt: skip
    model, out = learn(cfg)
    assert {"validation", "test", "domain", "band", "cost"} <= set(out)
    parts = Dataset.load(tmp_path / "data.npz").partition(0.2, 0.2, 0.3)
    assert {k: v.n_paths for k, v in parts.items()} == {"training": 9, "validation": 6,
                                                         "test": 6, "calibration": 9}  # fmt: skip
    expected = errors(model, parts["test"])
    assert out["test"] == {k: v for k, v in expected.items() if k != "paths"}
    # the band at 0.8 of 9 paths: the 8th score of 9, in the scales of the training paths
    band = out["band"]
    assert band["n"] == 9 and band["quantile"] == sorted(band["scores"])[7]
    assert np.allclose(band["scales"], stress_scales(parts["training"]))
    assert 0.0 <= band["coverage"] <= 1.0
    assert band["coverage"] == Band.from_dict(band).covers(model, parts["test"])
    # the domain of the training strains: in the summary and in the file of the model
    domain = Domain.from_data(parts["training"])
    assert out["domain"]["radius"] == domain.radius and out["domain"]["symmetry"] == "none"
    assert set(out["domain"]["outside"]) == {"validation", "test", "calibration"}
    loaded = load_model(out["output"])
    assert loaded.metadata["domain"] == domain.to_dict() == model.metadata["domain"]
    assert loaded.metadata["band"] == model.metadata["band"]
    assert Band.from_dict(loaded.metadata["band"]).quantile == band["quantile"]
    assert loaded.metadata["test"] == out["test"]
    # the cost: the break-even count of its times
    cost = out["cost"]
    assert cost["solve"] > 0.0 and cost["train"] > 0.0 and cost["infer"] > 0.0
    assert cost["break_even"] == break_even(samples=30, solve=cost["solve"],
                                            train=cost["train"], infer=cost["infer"])  # fmt: skip
    # without test nor calibration paths: the split of before, its model unchanged
    plain = {**cfg, "data": {"paths": 12, "segments": 1, "increments": 2}, "output": None,
             "save_data": None}  # fmt: skip
    model, out = learn(plain)
    assert "test" not in out and "band" not in out and {"domain", "cost"} <= set(out)
    data = generate(ELASTIC, random_paths(12, segments=1, increments=2))
    train_set, valid = data.split(0.25)
    before = FeedForward(hidden=[4])
    train(before, train_set, valid, **{**TRAINING, "epochs": 20})
    assert all(np.array_equal(before.params[k], model.params[k]) for k in model.params)
    # refused before the data are made
    with pytest.raises(ValueError, match="no training path"):
        learn({**cfg, "data": {"paths": 30, "validation": 0.5, "test": 0.5}})
    with pytest.raises(ValueError, match="level"):
        learn({**cfg, "trust": {"level": 1.5}})
    with pytest.raises(ValueError, match="unknown keys"):
        learn({**cfg, "trust": {"confidence": 0.9}})
    # the command: the errors of the test paths, the band and the cost
    path = tmp_path / "law.json"
    path.write_text(json.dumps({"learning": {**cfg, "save_data": None}}), encoding="utf-8")
    assert cli.main(["learn", str(path)]) == 0
    text = capsys.readouterr().out
    assert "test paths: relative error" in text and "conformal band at the level 0.8" in text
    assert "cost:" in text and "the model pays off beyond" in text


def _guarded(data):
    """A perceptron trained on ``data``, the domain of its strains in its metadata."""
    model = FeedForward(hidden=(4,))
    train(model, data, epochs=20, batch=16)
    model.metadata["domain"] = Domain.from_data(data).to_dict()
    return model


def _integrated(law, e, dtemp=0.0, times=1):
    """The points of a learned law at strains ``e`` (n, 6), integrated ``times`` times."""
    n = e.shape[0]
    points = LearnedPoints([law], np.full(n, MFRONT), np.zeros(n, dtype=int), np.arange(n),
                           None, False)  # fmt: skip
    old, new = np.zeros((n, law.width)), np.zeros((n, law.width))
    for _ in range(times):
        points.integrate(e, dtemp, 1.0, old, new, np.zeros((n, 6)), np.zeros((n, 6, 6)))
    return points


def test_guard_of_learned_laws(tmp_path):
    """A learned law far outside the domain of its strains: one warning for a path at a
    material point, a ValueError with ``guard: raise``, nothing with ``off`` nor inside it;
    the points counted at each integration and the largest excess; the mechanical strain
    checked (a free thermal expansion far beyond the domain passes); the configurations of
    the guard."""
    data = generate(ELASTIC, random_paths(8, segments=2, increments=3, seed=0))
    model = _guarded(data)
    far = LoadingPath.parse("t=0,1 n=4 E11=0.1")  # ten times the amplitude of the data
    with pytest.warns(DomainWarning, match=r"points outside the domain") as record:
        simulate_point(learned_material(model, **ELASTIC), far)
    assert sum(issubclass(w.category, DomainWarning) for w in record) == 1
    with pytest.raises(ValueError, match="outside the domain of its training strains"):
        simulate_point(learned_material(LearnedBehaviour(model, guard="raise"), **ELASTIC), far)
    inside = LoadingPath.parse("t=0,1 n=4 E11=0.002")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = learned_material(LearnedBehaviour(model, guard="off"), **ELASTIC)
        assert np.all(np.isfinite(simulate_point(quiet, far).stress))
        simulate_point(learned_material(model, **ELASTIC), inside)
        # a free expansion of 5 % in small steps (the first trial of Newton's method, at the
        # strain of the step before, sees the thermal strain of a step)
        hot = learned_material(model, **ELASTIC, expansion=1e-4)
        free = simulate_point(hot, LoadingPath.parse("t=0,1 n=100 dT=0,500"))
        assert np.abs(free.strain[-1, :3] - 0.05).max() < 1e-4 * 0.05  # its stress at zero
        assert np.abs(free.stress).max() < 1e-6
        # a model without a domain: no guard
        bare = FeedForward(hidden=(4,))
        train(bare, data, epochs=2)
        simulate_point(learned_material(bare, **ELASTIC), far)
    # the points: those outside counted at each integration, the largest excess kept
    law = learned_law(LearnedBehaviour(model), finite=False)
    assert law.domain.to_dict() == model.metadata["domain"]
    e = np.zeros((3, 6))
    e[0, 0], e[2, 5] = 0.1, 0.05
    with pytest.warns(DomainWarning, match="2 of 3 points") as record:
        points = _integrated(law, e, times=2)
    assert len(record) == 1 and points.outside == 4
    assert points.excess == pytest.approx(law.domain.excess(e).max(), rel=1e-12)
    # the strain the model sees is mechanical: 5 % heated by 500 K at 1e-4 is zero
    hot = learned_law(LearnedBehaviour(model), finite=False, expansion=1e-4 * np.eye(3))
    swell = np.tile([0.05, 0.05, 0.05, 0.0, 0.0, 0.0], (2, 1))
    assert _integrated(hot, swell, dtemp=500.0).outside == 0
    with pytest.warns(DomainWarning, match="2 of 2 points"):  # and 0 heated: -5 %
        assert _integrated(hot, np.zeros((2, 6)), dtemp=500.0).outside == 2
    # the guard in the configurations; false (YAML's off) for off
    saved = str(model.save(tmp_path / "law"))
    spec = LearnedBehaviour.from_config({"model": saved, "guard": "raise"})
    assert spec.guard == "raise" and spec.to_config() == {"model": saved, "guard": "raise"}
    assert LearnedBehaviour.from_config({"model": saved, "guard": False}).guard == "off"
    assert LearnedBehaviour.from_config(saved).to_config() == {"model": saved}
    material = Material.from_config({**ELASTIC, "learned": {"model": saved, "guard": "off"}})
    assert Material.from_config(material.to_config()).learned.guard == "off"
    with pytest.raises(ValueError, match="guard"):
        LearnedBehaviour(model, guard="loud")
    with pytest.raises(ValueError, match="guard"):
        LearnedBehaviour.from_config({"model": saved, "gaurd": "off"})
