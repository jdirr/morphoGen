"""Designs of the intensity of random models: the retention field of an independent thinning
of the units of a model (``thinned``), designed for the properties of its realizations."""

import json

import numpy as np
import pytest

import morphogen as mg
from morphogen.config import ConfigError
from morphogen.models.tessellation import Tessellation
from morphogen.models.thinned import ThinnedModel, retention_matrix
from morphogen.optimization import (
    IntensityDesign,
    IntensityOptimization,
    UnitSet,
    load_optimization_config,
    run_optimization,
)
from morphogen.optimization.cell import PeriodicCell

BOX = mg.Domain(size=1.0, periodic=True)
BASE = {"type": "boolean_spheres", "radius": 0.12, "volume_fraction": 0.6}


def test_retention_matrix():
    """Trilinear weights of a periodic field: a node, the middle of a cell of nodes, the
    field repeating beyond its box."""
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.25, 0.25], [1.0 - 1e-12, 0, 0],
                       [-0.5, 0.0, 0.0], [2.25, 0.25, 0.25]])  # fmt: skip
    w = retention_matrix(points, (2, 2, 2), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).toarray()
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert w[0, 0] == 1.0 and w[1, 4] == 1.0 and w[3, 0] == pytest.approx(1.0)
    np.testing.assert_allclose(w[2], 0.125)
    np.testing.assert_allclose(w[4], w[1])  # a period away
    np.testing.assert_allclose(w[5], w[2])
    one = retention_matrix(points, (1, 1, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).toarray()
    np.testing.assert_allclose(one, 1.0)


def test_thinned_model():
    """The units of a model kept with the probability of the field at their centres: all
    of them for 1, none where it is 0, half on average for 1/2; the same seed gives the
    same realization, which a generator also draws; grains are kept in phase 1."""
    base = mg.model_from_config(BASE)
    full = base.generate(BOX, 7)
    everything = ThinnedModel(model=base, retention=1.0).generate(BOX, 7)
    np.testing.assert_allclose(everything.spheres.centers, full.spheres.centers)
    assert len(ThinnedModel(model=base, retention=0.0).generate(BOX, 7).spheres) == 0
    half = ThinnedModel(model=base, retention=0.5)
    counts = [len(half.generate(BOX, s).spheres) / len(base.generate(BOX, s).spheres)
              for s in range(20)]  # fmt: skip
    assert np.mean(counts) == pytest.approx(0.5, abs=0.04)
    # the left half of the box: the field 0 at x = 0, 1 at x = 1/2 (two nodes along x)
    left = ThinnedModel(model=base, retention=[[[0.0]], [[1.0]]])
    micro = left.generate(BOX, 3)
    again = left.generate(BOX, 3)
    np.testing.assert_allclose(micro.spheres.centers, again.spheres.centers)
    x = np.mod(micro.spheres.centers[:, 0], 1.0)
    assert np.all(np.minimum(x, 1.0 - x) > 0.0) and np.mean(np.abs(x - 0.5) < 0.25) > 0.6
    drawn = left.generate(BOX, np.random.default_rng(1))
    assert drawn.seed is None and micro.seed == {"entropy": 3, "spawn_key": []}
    assert micro.model == left and left.expected_count(BOX) is None
    assert half.expected_count(BOX) == pytest.approx(0.5 * base.expected_count(BOX))
    grains = ThinnedModel(model=mg.model_from_config({"type": "voronoi", "n_cells": 60}),
                          retention=0.4).generate(BOX, 2)  # fmt: skip
    assert isinstance(grains, Tessellation)
    assert 0.2 < np.mean(np.asarray(grains.cell_phases) == 1) < 0.6
    for bad, match in (
        ({"retention": 1.2}, "probabilities in"),
        ({"retention": [[0.5, 0.5]]}, "a grid of nodes"),
        ({"field_size": 0.0}, "field_size"),
        ({"model": None}, "the model whose units"),
    ):
        with pytest.raises(ValueError, match=match):
            ThinnedModel(**{"model": base, **bad})
    with pytest.raises(ValueError, match="a periodic domain"):
        half.generate(mg.Domain(size=1.0, periodic=False), 1)


def test_unit_anchors():
    """The centre of a unit: that of a sphere, the middle of a straight fibre, the mean of
    the germs of a grain (one germ each for Voronoi grains)."""
    micro = mg.model_from_config(BASE).generate(BOX, 1)
    units = UnitSet(micro)
    np.testing.assert_allclose(units.anchors(), micro.spheres.centers)
    grains = mg.model_from_config({"type": "voronoi", "n_cells": 20}).generate(BOX, 1)
    np.testing.assert_allclose(UnitSet(grains).anchors(), grains.germs)


def test_intensity_derivatives():
    """The derivatives of the objective, the mean volume and the maxima of every
    realization with respect to the values at the nodes, against finite differences, for a
    soft and a sharp projection of the thresholds."""
    opt = IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=2, seed=4, controls=3,
                                objective="target_conductivity", target=[0.2, None, None],
                                max_conductivity=[None, 0.05, 0.05], solver_tol=1e-10)  # fmt: skip
    theta = np.random.default_rng(1).uniform(0.2, 0.9, 27)
    for beta in (1.0, 6.0):
        _, g_value, _, g_volume, extra, _, _, _ = opt.evaluate(theta, beta)
        assert len(extra) == 4  # two maxima for each realization
        h = 1e-6
        for k in (0, 26):
            up, down = theta.copy(), theta.copy()
            up[k] += h
            down[k] -= h
            a, b = opt.evaluate(up, beta), opt.evaluate(down, beta)
            assert g_value[k] == pytest.approx((a[0] - b[0]) / (2 * h), rel=1e-5, abs=1e-9)
            assert g_volume[k] == pytest.approx((a[2] - b[2]) / (2 * h), rel=1e-5, abs=1e-9)
            for (_, g), (ca, _), (cb, _) in zip(extra, a[4], b[4], strict=True):
                assert g[k] == pytest.approx((ca - cb) / (2 * h), rel=1e-5, abs=1e-9)


def test_risk_averse_design():
    """The conditional value at risk of the objectives of the realizations: the mean of
    the worst half of them (alpha 1/2; the worst alone for alpha 1/N), its derivatives the
    mean of theirs, against finite differences; a design made for it, its measure above
    the mean of the objectives and below the worst."""
    opt = IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=4, seed=4, controls=3,
                                objective="target_conductivity", target=[1.0, None, None],
                                risk="cvar", solver_tol=1e-10)  # fmt: skip
    np.testing.assert_allclose(opt.risk_weights([0.2, 0.5, 0.1, 0.4]), [0, 0.5, 0, 0.5])
    np.testing.assert_allclose(opt.risk_weights([0.3, 0.3, 0.3, 0.1]), [0.5, 0.5, 0, 0])  # ties
    theta = np.random.default_rng(1).uniform(0.2, 0.9, 27)
    value, g_value, *_, losses = opt.evaluate(theta, 6.0)
    assert value == pytest.approx(np.sort(losses)[-2:].mean())
    h = 1e-6
    for k in (0, 26):
        up, down = theta.copy(), theta.copy()
        up[k] += h
        down[k] -= h
        fd = (opt.evaluate(up, 6.0)[0] - opt.evaluate(down, 6.0)[0]) / (2 * h)
        assert g_value[k] == pytest.approx(fd, rel=1e-5, abs=1e-9)
    worst = IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=4, seed=4, controls=3,
                                  risk="cvar", alpha=0.1)  # fmt: skip
    np.testing.assert_allclose(worst.risk_weights([0.2, 0.5, 0.1, 0.4]), [0, 1, 0, 0])
    opt.iterations = 6
    design = opt.run(np.random.default_rng(0))
    history = design.history
    rows = zip(history["mean"], history["objective"], history["worst"], strict=True)
    assert all(m - 1e-12 <= v <= w + 1e-12 for m, v, w in rows)
    assert design.settings["risk"] == "cvar" and design.settings["alpha"] == 0.5


def test_fresh_realizations():
    """A new batch of realizations every iteration (``refresh``): the batch ``b`` of the
    seeds of the spawn keys ``(0, b N + r)``, the first one that of the same realizations
    throughout; the same seed, the same design; the realizations that trained it, those of
    its last batch."""
    from morphogen.optimization.intensity import TRAINING
    from morphogen.seeding import derive_seed

    settings = {"realizations": 2, "seed": 4, "controls": 2, "objective": "conductivity",
                "iterations": 4, "refresh": 1}  # fmt: skip
    opt = IntensityOptimization(BASE, (16, 16, 16), 0.3, **settings)
    assert all(a is b for a, b in zip(opt.draw(0), opt.samples, strict=True))
    keys = [s.seed.spawn_key for s in opt.draw(3)]
    assert keys == [derive_seed(4, TRAINING, 6 + r).spawn_key for r in range(2)]
    design = opt.run(np.random.default_rng(0))
    again = IntensityOptimization(BASE, (16, 16, 16), 0.3, **settings).run(np.random.default_rng(0))
    np.testing.assert_array_equal(design.retention, again.retention)
    assert design.history["batch"] == [0, 1, 2, 3] and design.settings["refresh"] == 1
    last = [derive_seed(4, TRAINING, 6 + r) for r in range(2)]  # the batch of iteration 4
    kept = design.measure(seeds=last)["kept"]
    assert design.training["kept"] == kept
    for refresh in (-1, 1.5, True):
        with pytest.raises(ValueError, match="refresh"):
            IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1, refresh=refresh)
    assert "refresh" not in IntensityOptimization(BASE, (16, 16, 16), 0.3,
                                                  realizations=1).settings()  # fmt: skip


def test_intensity_design():
    """A conductor along x designed as a random model: the realizations that it never saw
    conduct far better than the uniform thinning of the same volume; the model designed
    draws the realizations that trained it, thinned."""
    opt = IntensityOptimization(BASE, (20, 20, 20), 0.3, realizations=4, seed=4, controls=4,
                                objective="target_conductivity", target=[1.0, None, None],
                                iterations=60)  # fmt: skip
    design = opt.run(np.random.default_rng(0))
    assert isinstance(design, IntensityDesign) and design.retention.shape == (4, 4, 4)
    assert design.retention.min() >= 0.0 and design.retention.max() <= 1.0
    assert design.training["volumes"] and abs(design.volume_fraction - 0.3) < 0.05
    model = design.model
    assert isinstance(model, ThinnedModel) and model.model == mg.model_from_config(BASE)
    first = design.to_microstructure()  # the first realization that trained it
    assert len(first.spheres) == design.training["kept"][0]
    fresh = design.validate(6)
    level = opt.initial_values(None)[0]  # the uniform retention of the volume
    uniform = IntensityDesign(**{**design.__dict__, "retention": np.full((1, 1, 1), level)})
    flat = uniform.validate(6)
    assert fresh["mean_tensor"][0, 0] > 1.3 * flat["mean_tensor"][0, 0]  # 1.7 times
    assert abs(fresh["volume"] - flat["volume"]) < 0.05
    assert fresh["realizations"] == 6 and fresh["tensors"].shape == (6, 3, 3)
    summary = design.summary()
    assert summary["training"]["realizations"] == 4
    settings = design.settings
    assert settings["design"] == "intensity" and settings["controls"] == [4, 4, 4]
    assert settings["realizations"] == 4 and settings["model"]["type"] == "boolean_spheres"
    field = design.retention_field()
    assert field.shape == (20, 20, 20) and 0.0 <= field.min() <= field.max() <= 1.0


def test_intensity_settings():
    with pytest.raises(ValueError, match="realizations"):
        IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=0)
    with pytest.raises(ValueError, match="controls"):
        IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1, controls=0)
    with pytest.raises(ValueError, match="a periodic box"):
        IntensityOptimization(BASE, (16, 16, 16), 0.3, domain=mg.Domain(size=1.0, periodic=False))
    with pytest.raises(ValueError, match="cubic voxels"):
        IntensityOptimization(BASE, (16, 16, 8), 0.3, realizations=1)
    with pytest.raises(ValueError, match="symmetry"):
        IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1, symmetry="cubic")
    with pytest.raises(ValueError, match="initial"):
        IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1, initial=np.ones(5))
    with pytest.warns(UserWarning, match="keeps them all"):
        IntensityOptimization(BASE, (16, 16, 16), 0.9, realizations=1, controls=2)
    with pytest.raises(ValueError, match="risk"):
        IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1, risk="worst")
    for alpha in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1, risk="cvar",
                                  alpha=alpha)  # fmt: skip
    default = IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1)
    assert default.controls == (4, 4, 4)  # a node every median diameter, 0.24
    assert default.risk == "mean" and "alpha" not in default.settings()


def test_intensity_configuration(tmp_path):
    """A design of intensity from a configuration file: the model designed written for
    ``morphogen generate``, the realizations it never saw checked at the end."""
    cfg = load_optimization_config(
        {"optimization": {"design": "intensity", "model": BASE, "grid": 16,
                          "volume_fraction": 0.3, "objective": "conductivity",
                          "realizations": 2, "controls": 3, "iterations": 4, "validation": 2},
         "seed": 3, "outputs": {"directory": str(tmp_path / "out"), "density": ["npy"],
                                "check_refinement": 0}},
    )  # fmt: skip
    opt = cfg.optimization
    assert isinstance(opt, IntensityOptimization) and cfg.validation == 2
    assert opt.seed == 3 and opt.controls == (3, 3, 3) and len(opt.samples) == 2
    design, outdir = run_optimization(cfg)
    assert design.validation["realizations"] == 2
    written = json.loads((outdir / "cell_model.json").read_text())
    model = mg.model_from_config(written["model"])
    assert isinstance(model, ThinnedModel) and model == design.model
    micro = model.generate(mg.Domain.from_dict(written["domain"]), 1)
    assert micro.model == model
    results = json.loads((outdir / "optimization.json").read_text())
    assert results["model"]["type"] == "thinned"
    assert results["training"]["realizations"] == 2 and results["validation"]["realizations"] == 2
    assert (outdir / "cell_retention.npy").is_file()
    for extra, match in (
        ({"model": None}, "optimization.model"),
        ({"start": "nothing.json"}, "optimization.start"),
        ({"motion": True}, "for a design of units"),
        ({"validation": -1}, "optimization.validation"),
    ):
        source = {"design": "intensity", "model": BASE, "grid": 16, "volume_fraction": 0.3}
        source.update(extra)
        with pytest.raises(ConfigError, match=match):
            load_optimization_config({"optimization": source}, base_dir=tmp_path)
    with pytest.raises(ConfigError, match=r"^seed"):  # before the realizations are drawn
        load_optimization_config(
            {"optimization": {**source, "validation": 0}, "seed": float("inf")}
        )
    with pytest.raises(ConfigError, match="for a design of intensity"):
        load_optimization_config({"optimization": {"grid": 8, "volume_fraction": 0.3,
                                                   "realizations": 4}})  # fmt: skip
    with pytest.raises(ConfigError, match="for a design of intensity"):
        load_optimization_config({"optimization": {"grid": 8, "volume_fraction": 0.3,
                                                   "risk": "cvar"}})  # fmt: skip
    risky = load_optimization_config(
        {"optimization": {"design": "intensity", "model": BASE, "grid": 16,
                          "volume_fraction": 0.3, "realizations": 2, "risk": "cvar",
                          "alpha": 0.25}},
    )  # fmt: skip
    assert risky.optimization.risk == "cvar" and risky.optimization.alpha == 0.25
    fresh = load_optimization_config(
        {"optimization": {"design": "intensity", "model": BASE, "grid": 16,
                          "volume_fraction": 0.3, "realizations": 2, "refresh": 3}},
    )  # fmt: skip
    assert fresh.optimization.refresh == 3
    with pytest.raises(ConfigError, match="for a design of intensity"):
        load_optimization_config({"optimization": {"grid": 8, "volume_fraction": 0.3,
                                                   "refresh": 1}})  # fmt: skip


def test_thinned_realizations_are_those_measured():
    """The tensor of a realization of the model designed, from its geometry, is the one
    the design measures for the same seed (the units kept, with the rule of the
    optimization)."""
    opt = IntensityOptimization(BASE, (16, 16, 16), 0.3, realizations=1, controls=2,
                                objective="conductivity", iterations=3)  # fmt: skip
    design = opt.run(np.random.default_rng(0))
    seed = np.random.SeedSequence(11)
    found = design.measure(seeds=[seed])
    micro = design.model.generate(BOX, seed)
    units = UnitSet(micro) if len(micro.spheres) > 1 else None
    if units is not None:
        density = units.coverage((16, 16, 16)).union(np.ones(units.n))[0].reshape(16, 16, 16)
        np.testing.assert_allclose(density, found["densities"][0], atol=1e-12)
        cell = PeriodicCell((16, 16, 16), (1 / 16,) * 3, physics="thermal", tol=1e-6)
        tensor, _ = cell.solve(1e-3 + (1 - 1e-3) * density**3)
        np.testing.assert_allclose(tensor, found["tensors"][0], rtol=1e-4)
