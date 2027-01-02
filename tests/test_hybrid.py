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
    assert micro.lipschitz == pytest.approx(
        max(p.lipschitz for p in micro.parts) + micro.scale / (2 * 0.05)
    )
    back = Microstructure.from_dict(micro.to_dict())
    assert isinstance(back, HybridStructure)
    assert np.array_equal(back.voxelize(shape=24).data, micro.voxelize(shape=24).data)


def test_bounded_functions():
    """The functions are bounded by the scale before the blend: their zero sets are kept,
    their slopes at the surfaces too, and the blend stays within the scale."""
    domain = mg.Domain(size=(2.0, 2.0, 4.0), periodic=False)
    model = Hybrid(models=(GYROID, OCTET), width=0.1, scale=0.15)
    micro = model.generate(domain, seed=3)
    pts = np.random.default_rng(1).uniform(domain.lower, domain.upper, (5000, 3))
    raw = micro.parts[0].level_set_at(pts)
    bounded = micro._functions_at(pts)[0]
    assert np.array_equal(raw <= 0, bounded <= 0)
    near = np.abs(raw) < 0.005
    assert np.allclose(bounded[near], raw[near], rtol=1e-3)
    assert np.all(np.abs(micro.level_set_at(pts)) <= 0.15 + 1e-12)
    assert micro.scale == 0.15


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
