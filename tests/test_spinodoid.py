"""Spinodoids: levels of sums of waves of one wavelength (theory.md §141)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen import analysis
from morphogen.analysis import morphology
from morphogen.models.base import Microstructure
from morphogen.models.spinodoid import (
    Spinodoid,
    SpinodoidStructure,
    cone_moments,
    in_cones,
    level_of_fraction,
    rice_surface,
)

CUBE = mg.Domain(size=(6.0, 6.0, 6.0), periodic=False)


@pytest.mark.parametrize("variant", ["network", "sheet", "upper_network"])
def test_fraction_and_rice_surface(variant):
    """Isotropic waves: the fraction of the normal law, the specific surface of Rice's
    formula (twice for a sheet), the level set negative exactly on the solid voxels and the
    points of the solid."""
    model = Spinodoid(wavelength=1.0, volume_fraction=0.3, variant=variant)
    micro = model.generate(CUBE, seed=1)
    img = micro.voxelize(shape=96)
    theory = model.theory()
    assert img.data.mean() == pytest.approx(0.3, abs=0.015)
    assert analysis.specific_surface(img) == pytest.approx(theory["specific_surface"], rel=0.04)
    coarse = micro.voxelize(shape=40)
    assert np.array_equal(micro.level_set(shape=40).data <= 0, coarse.data == 1)
    pts = coarse.grid().center_points()
    assert np.array_equal(micro.contains(pts).reshape(coarse.shape), coarse.data == 1)
    values = micro.level_set_at(pts).reshape(coarse.shape)
    assert np.abs(values - micro.level_set(shape=40).data).max() < 1e-4


def test_field_statistics_and_distance():
    """The field has the mean 0, the variance 1 and the gradient of second moments
    beta^2 / 3; its level set is a distance across the surface (slope about 1)."""
    micro = Spinodoid(wavelength=1.0, volume_fraction=0.5).generate(CUBE, seed=2)
    rng = np.random.default_rng(0)
    pts = rng.uniform(CUBE.lower, CUBE.upper, (20000, 3))
    phi, grad = micro.values_at(pts, gradient=True)
    assert phi.mean() == pytest.approx(0.0, abs=0.03)
    assert phi.var() == pytest.approx(1.0, abs=0.05)
    beta = 2.0 * math.pi
    assert np.mean(grad**2, axis=0) == pytest.approx([beta**2 / 3] * 3, rel=0.1)
    assert np.allclose(micro.second_moments(), beta**2 / 3 * np.eye(3), atol=0.08 * beta**2)
    near = pts[np.abs(micro.level_set_at(pts)) < 0.005][:200]
    slopes = []
    for p in near:
        g = [(micro.level_set_at(p + e)[0] - micro.level_set_at(p - e)[0]) / 2e-5
             for e in 1e-5 * np.eye(3)]  # fmt: skip
        slopes.append(np.linalg.norm(g))
    assert np.median(slopes) == pytest.approx(1.0, abs=0.05)


def test_periodic_modes():
    """In a periodic box the waves are modes of the box in the shell: the field is
    periodic, a realization tiles, and the fraction and surface are those of the theory."""
    model = Spinodoid(wavelength=1.0, volume_fraction=0.4)
    micro = model.generate(mg.Domain.cube(4.0), seed=2)
    k = micro.waves()[0]
    m = k * 4.0 / (2.0 * math.pi)
    assert np.allclose(m, np.rint(m))
    size = np.linalg.norm(k, axis=1) / (2.0 * math.pi)
    assert np.all((size >= 0.9 - 1e-12) & (size <= 1.1 + 1e-12))
    assert 50 < len(k) <= 1000
    pts = np.random.default_rng(1).uniform(0.0, 4.0, (50, 3))
    shift = np.array([4.0, -4.0, 8.0])
    assert np.allclose(micro.values_at(pts), micro.values_at(pts + shift))
    img = micro.voxelize(shape=64)
    assert img.data.mean() == pytest.approx(0.4, abs=0.02)
    surface = analysis.specific_surface(img)
    assert surface == pytest.approx(model.theory()["specific_surface"], rel=0.05)
    with pytest.raises(ValueError, match="no mode"):
        Spinodoid(wavelength=10.0, volume_fraction=0.4).generate(mg.Domain.cube(1.0)).waves()


def test_cones():
    """Waves within cones: lamellar structures (a cone about x: thin along x), columnar
    ones (cones about y and z: long along x), and Rice's surface of their directions."""
    lamellar = Spinodoid(wavelength=1.0, volume_fraction=0.5, cone_angles=(15.0, 0.0, 0.0))
    micro = lamellar.generate(CUBE, seed=3)
    k = micro.waves()[0]
    assert in_cones(k / np.linalg.norm(k, axis=1)[:, None], (15.0, 0.0, 0.0)).all()
    img = micro.voxelize(shape=96)
    chords = [np.mean(morphology.chord_lengths(img, axis=a)) for a in range(3)]
    assert chords[0] < 0.3 * min(chords[1], chords[2])
    expected = lamellar.theory()["specific_surface"]
    assert analysis.specific_surface(img) == pytest.approx(expected, rel=0.05)
    columnar = Spinodoid(wavelength=1.0, volume_fraction=0.5, cone_angles=(0.0, 15.0, 15.0))
    img = columnar.generate(CUBE, seed=3).voxelize(shape=96)
    chords = [np.mean(morphology.chord_lengths(img, axis=a)) for a in range(3)]
    assert chords[0] > 3.0 * max(chords[1], chords[2])
    # the moments of the directions: isotropic, and all along x for a narrow cone
    assert np.allclose(cone_moments((90.0, 90.0, 90.0)), np.eye(3) / 3, atol=1e-3)
    narrow = cone_moments((5.0, 0.0, 0.0))
    assert narrow[0, 0] > 0.99
    # Rice: S_V of an isotropic Gaussian field at level t, 2 beta exp(-t^2/2) / (pi sqrt 3)
    beta = 2.0 * math.pi
    exact = 2.0 * beta * math.exp(-0.5 * 0.7**2) / (math.pi * math.sqrt(3.0))
    assert rice_surface(beta**2 / 3 * np.eye(3), 0.7) == pytest.approx(exact, rel=1e-3)


def test_graded():
    """A graded sheet: the fraction of each slab follows the profile; the realization is
    written and read back."""
    domain = mg.Domain(size=(8.0, 3.0, 3.0), periodic=False)
    model = Spinodoid(wavelength=0.5, fraction_gradient=(0.2, 0.6), variant="sheet")
    micro = model.generate(domain, seed=4)
    img = micro.voxelize(shape=(256, 96, 96))
    slabs = img.data.reshape(8, 32, 96, 96).mean(axis=(1, 2, 3))
    target = 0.2 + 0.4 * (np.arange(8) + 0.5) / 8
    assert np.max(np.abs(slabs - target)) < 0.025
    assert model.theory() == {"volume_fraction": pytest.approx(0.4)}
    small = (64, 24, 24)
    assert np.array_equal(micro.level_set(shape=small).data <= 0,
                          micro.voxelize(shape=small).data == 1)  # fmt: skip
    back = Microstructure.from_dict(micro.to_dict())
    assert isinstance(back, SpinodoidStructure)
    assert np.array_equal(back.voxelize(shape=small).data, micro.voxelize(shape=small).data)


def test_levels_and_errors():
    """The levels of the normal law, the theory at a level, and errors."""
    assert level_of_fraction("network", 0.5) == pytest.approx(0.0, abs=1e-12)
    assert level_of_fraction("sheet", 0.6827) == pytest.approx(1.0, abs=1e-3)
    assert level_of_fraction("upper_network", 0.3) == pytest.approx(-level_of_fraction(
        "network", 0.3))  # fmt: skip
    assert Spinodoid(level=0.0).theory()["volume_fraction"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="exactly one"):
        Spinodoid()
    with pytest.raises(ValueError, match="cone_angles"):
        Spinodoid(volume_fraction=0.3, cone_angles=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="cone_angles"):
        Spinodoid(volume_fraction=0.3, cone_angles=(100.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="n_waves"):
        Spinodoid(volume_fraction=0.3, n_waves=3)
    with pytest.raises(ValueError, match="non-periodic"):
        Spinodoid(fraction_gradient=(0.2, 0.4)).generate(mg.Domain.cube(2.0))
    with pytest.raises(ValueError, match="variant"):
        Spinodoid(volume_fraction=0.3, variant="skeletal")


def test_in_a_configuration(tmp_path):
    """A spinodoid from a configuration: the run and its STL surface."""
    from morphogen import pipeline
    from morphogen.config import load_config

    config = {
        "model": {"type": "spinodoid", "wavelength": 0.5, "volume_fraction": 0.35,
                  "cone_angles": [30, 30, 30], "n_waves": 300},
        "domain": {"size": 2.0, "periodic": False},
        "voxels": {"shape": 32},
        "seed": 5,
        "outputs": {"directory": str(tmp_path), "name": "spin", "surface": ["stl"]},
        "analysis": ["volume_fraction"],
    }  # fmt: skip
    outdir = pipeline.run(load_config(config))
    assert list(outdir.rglob("spin*.stl"))
