"""Hybrid architectures: two models blended across a transition (theory.md §142)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.base import Microstructure
from morphogen.models.hybrid import Hybrid, HybridStructure

GYROID = {"type": "tpms", "surface": "gyroid", "variant": "sheet", "volume_fraction": 0.25}
PRIMITIVE = {"type": "tpms", "surface": "schwarz_p", "variant": "sheet", "volume_fraction": 0.25}
OCTET = {"type": "strut_lattice", "cell": "octet", "cell_size": 1.0, "volume_fraction": 0.2}


def test_linear_transition():
    """Far from the plane the hybrid is each model, voxel for voxel; the weight is the
    sigmoid of the distance to the plane; the level set is negative exactly on the solid
    voxels, and the points agree."""
    domain = mg.Domain(size=(2.0, 2.0, 6.0), periodic=False)
    model = Hybrid(models=(GYROID, PRIMITIVE), transition="linear", axis=2, width=0.2)
    micro = model.generate(domain, seed=1)
    shape = (32, 32, 96)
    img = micro.voxelize(shape=shape)
    first = model.models[0].generate(domain).voxelize(shape=shape)
    second = model.models[1].generate(domain).voxelize(shape=shape)
    assert np.array_equal(img.data[:, :, :24], first.data[:, :, :24])
    assert np.array_equal(img.data[:, :, -24:], second.data[:, :, -24:])
    z = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.2], [0.0, 0.0, 2.0]])
    assert micro.weight(z) == pytest.approx([0.5, 1.0 / (1.0 + np.e), 1.0 / (1.0 + np.exp(-5.0))])
    assert np.array_equal(micro.level_set(shape=shape).data <= 0, img.data == 1)
    pts = img.grid().center_points()
    assert np.array_equal(micro.contains(pts).reshape(shape), img.data == 1)


@pytest.mark.parametrize("transition", ["cylindrical", "spherical"])
def test_core_and_shell(transition):
    """A strut lattice inside a cylinder or a sphere, a gyroid outside: each model where
    the weight is nearly 0 or 1; the bound of the slope; a realization read back."""
    domain = mg.Domain(size=(3.0, 3.0, 3.0), periodic=False)
    model = Hybrid(models=(OCTET, GYROID), transition=transition, radius=0.8, width=0.05)
    micro = model.generate(domain, seed=2)
    shape = (48, 48, 48)
    img = micro.voxelize(shape=shape)
    pts = img.grid().center_points()
    a = micro.weight(pts).reshape(shape)
    inner = model.models[0].generate(domain, 0).voxelize(shape=shape).data
    assert micro.signed_distance([[1.5, 1.5, 1.5]])[0] == pytest.approx(-0.8)
    core = (a > 1 - 1e-6) & (inner == img.data)
    assert core.sum() >= 0.99 * (a > 1 - 1e-6).sum()
    steepest = np.abs(np.diff(micro.levels[0])).max() * (micro.levels.shape[1] - 1)
    assert micro.lipschitz == pytest.approx(
        max(p.lipschitz for p in micro.parts) + micro.scale / (2 * 0.05) + steepest / (4 * 0.05)
    )
    back = Microstructure.from_dict(micro.to_dict())
    assert isinstance(back, HybridStructure)
    assert np.array_equal(back.voxelize(shape=24).data, micro.voxelize(shape=24).data)


def test_bounded_functions():
    """The functions are bounded by the scale before the blend: their zero sets are kept,
    their slopes at the surfaces too, and the blend stays within the scale."""
    domain = mg.Domain(size=(2.0, 2.0, 4.0), periodic=False)
    model = Hybrid(models=(GYROID, OCTET), width=0.1, scale=0.15, junction="blend")
    micro = model.generate(domain, seed=3)
    pts = np.random.default_rng(1).uniform(domain.lower, domain.upper, (5000, 3))
    raw = micro.parts[0].level_set_at(pts)
    bounded = micro._functions_at(pts)[0]
    assert np.array_equal(raw <= 0, bounded <= 0)
    near = np.abs(raw) < 0.005
    assert np.allclose(bounded[near], raw[near], rtol=1e-3)
    assert np.all(np.abs(micro.level_set_at(pts)) <= 0.15 + 1e-12)
    assert micro.scale == 0.15


@pytest.mark.parametrize(
    ("first", "second"),
    [(GYROID, PRIMITIVE), (GYROID, OCTET), ({**PRIMITIVE, "volume_fraction": 0.15}, GYROID)],
)
def test_the_junction_keeps_the_density(first, second):
    """The solid fraction of half-cell slices stays that of the two models mixed by their
    weights, within 0.03, where the bare blend loses more than a third of it; beyond the
    transition both are the models, voxel for voxel."""
    domain = mg.Domain(size=(6.0, 1.0, 1.0), periodic=False)
    lost = {}
    for junction in ("density", "blend"):
        micro = Hybrid(
            models=(first, second), axis=0, width=0.25, junction=junction
        ).generate(domain, seed=1)  # fmt: skip
        image = micro.voxelize(shape=(192, 32, 32)).data
        parts = [p.voxelize(shape=(192, 32, 32)).data for p in micro.parts]
        weight = micro.weight(np.c_[(np.arange(192) + 0.5) / 32, np.full((192, 2), 0.5)])
        half = np.ones(16) / 16
        mixed = weight * parts[0].mean() + (1.0 - weight) * parts[1].mean()
        slices = np.convolve(image.mean(axis=(1, 2)), half, "valid")
        mixed = np.convolve(mixed, half, "valid")
        lost[junction] = float(np.max((mixed - slices) / mixed))
        assert np.array_equal(image[:12], parts[0][:12])
        assert np.array_equal(image[-12:], parts[1][-12:])
        if junction == "density":
            assert np.max(np.abs(slices - mixed)) < 0.03
    assert lost["density"] < 0.13 and lost["blend"] > 0.35


def test_the_levels_of_the_junction():
    """The levels are zero for each model alone; the bare blend has none and is the plain sum
    of the bounded functions; a realization written before the levels (without them) is read
    back as the bare blend."""
    domain = mg.Domain(size=(4.0, 1.0, 1.0), periodic=False)
    kept, bare = (
        Hybrid(models=(GYROID, PRIMITIVE), axis=0, width=0.3, junction=j).generate(domain, 1)
        for j in ("density", "blend")
    )
    assert kept.levels.shape == (1, 33) and kept.levels[0, 0] == kept.levels[0, -1] == 0.0
    assert kept.levels[0, 1:-1].min() > 0.0  # two sheets: the bare blend is too thin
    assert bare.levels is None and "levels" not in bare.to_dict()["geometry"]
    pts = np.random.default_rng(2).uniform(domain.lower, domain.upper, (2000, 3))
    a, (f1, f2) = bare.weight(pts), bare._functions_at(pts)
    assert np.array_equal(bare.level_set_at(pts), a * f1 + (1.0 - a) * f2)
    shift = bare.level_set_at(pts) - kept.level_set_at(pts)
    assert np.allclose(shift, np.interp(a, np.linspace(0, 1, 33), kept.levels[0]))
    data = kept.to_dict()
    del data["geometry"]["levels"]
    old = Microstructure.from_dict(data)
    assert np.array_equal(old.voxelize(shape=32).data, bare.voxelize(shape=32).data)
    with pytest.raises(ValueError, match="junction"):
        Hybrid(models=(GYROID, PRIMITIVE), junction="thick")


def test_defaults_and_errors():
    """The default position, radius, centre and scale; errors."""
    domain = mg.Domain(size=(2.0, 4.0, 6.0), periodic=False)
    model = Hybrid(models=(GYROID, PRIMITIVE), transition="cylindrical", axis=2)
    micro = model.generate(domain, seed=4)
    assert micro.radius == pytest.approx(0.5)  # a quarter of the smaller edge across z
    assert np.allclose(micro.center, [1.0, 2.0, 3.0])
    assert micro.scale > 0
    sphere = Hybrid(models=(GYROID, PRIMITIVE), transition="spherical").generate(domain, 0)
    assert sphere.radius == pytest.approx(0.5)
    plane = Hybrid(models=(GYROID, PRIMITIVE), axis=1).generate(domain, 0)
    assert plane.position == pytest.approx(2.0)
    with pytest.raises(ValueError, match="exactly two"):
        Hybrid(models=(GYROID,))
    with pytest.raises(ValueError, match="transition"):
        Hybrid(models=(GYROID, PRIMITIVE), transition="radial")
    with pytest.raises(ValueError, match="width"):
        Hybrid(models=(GYROID, PRIMITIVE), width=0.0)
    with pytest.raises(ValueError, match="level set"):
        Hybrid(models=(GYROID, {"type": "voronoi", "n_cells": 10}))
    with pytest.raises(ValueError, match="periodic"):
        Hybrid(models=(GYROID, PRIMITIVE)).generate(mg.Domain.cube(2.0))


def test_default_scale_of_functions_known_on_grids():
    """Hollow TPMS, whose functions are known on grids only, blended without a scale: far from
    the plane the hybrid is each model, voxel for voxel, and its scale is the larger median of
    their functions on a finer grid than its own, within 5 %. A hollow structure with nothing
    in the box leaves the scale of the other."""
    domain = mg.Domain.cube(10.0, periodic=False)
    gyroid, primitive = ({**tpms, "variant": "network", "cell_size": 5.0, "volume_fraction": 0.5}
                         for tpms in (GYROID, PRIMITIVE))  # fmt: skip
    hollow = {"type": "coating", "model": gyroid, "thickness": 0.6, "side": "inside"}
    sheet = {**primitive, "variant": "sheet"}
    for other in (sheet, {**hollow, "model": primitive}):
        micro = Hybrid(models=(hollow, other), axis=0, width=0.2).generate(domain, seed=1)
        image, first, second = (m.voxelize(40).data for m in (micro, *micro.parts))
        assert np.array_equal(image[:8], first[:8]) and np.array_equal(image[-8:], second[-8:])
        medians = [np.median(np.abs(part.level_set(96).data)) for part in micro.parts]
        assert micro.scale == pytest.approx(max(medians), rel=0.05)
    nothing = {"type": "gaussian_excursion", "correlation_length": 1.0, "volume_fraction": 1e-9}
    empty, full = (Hybrid(models=(first, sheet)).generate(domain, seed=1)
                   for first in ({**hollow, "model": nothing}, sheet))  # fmt: skip
    assert empty.scale == full.scale


def test_in_a_configuration(tmp_path):
    """A hybrid from a configuration: a gyroid graded into a Schwarz P, its STL surface."""
    from morphogen import pipeline
    from morphogen.config import load_config

    config = {
        "model": {"type": "hybrid", "transition": "linear", "axis": 0, "width": 0.25,
                  "models": [GYROID, PRIMITIVE]},
        "domain": {"size": [4.0, 1.0, 1.0], "periodic": False},
        "voxels": {"shape": [64, 16, 16]},
        "seed": 1,
        "outputs": {"directory": str(tmp_path), "name": "hybrid", "surface": ["stl"]},
    }  # fmt: skip
    outdir = pipeline.run(load_config(config))
    assert list(outdir.rglob("hybrid*.stl"))
