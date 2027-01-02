"""Discrete assemblies: the volumes of jacks (in closed form) and of tetrapods (by Monte Carlo)
against random points, random and dense packings without overlap at their fractions, the
contacts and fabric of a face-centred cubic packing, aligned grains, mixtures of the Platonic
solids, windows of periodic packings, the round trip and the errors."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.granular import (
    DENSEST,
    MRJ,
    jack_volume,
    tetrapod_volume,
)
from morphogen.models.particles import overlapping


@pytest.mark.parametrize("shape", ["jack", "tetrapod"])
def test_volumes_of_grains_of_arms(shape):
    """The volume of a grain of arms of span 1 (three capsules less their bicylinders plus
    their tricylinder; four capsules by Monte Carlo) against random points of its structure;
    a single grain of equivalent diameter 1 has the volume of the unit sphere's sixth."""
    model = mg.models.Granular(shape=shape, arm_ratio=0.3, packing="random", number=1)
    s = model.generate(mg.Domain.cube(4.0, periodic=True), seed=1)
    assert s.grain_volumes[0] == pytest.approx(math.pi / 6)
    rng = np.random.default_rng(0)
    pts = rng.random((800_000, 3)) * 4.0
    share = np.mean(s.label_of(pts) == 0)
    assert share * 64.0 == pytest.approx(math.pi / 6, rel=0.015)
    ref = jack_volume(0.3) if shape == "jack" else tetrapod_volume(0.3)
    span = (math.pi / 6 / ref) ** (1 / 3)
    np.testing.assert_allclose(s.bodies.params[:, 0], 0.15 * span)  # the radius of the arms


def test_random_and_dense_packings():
    """Random sequential addition and Monte Carlo packing reach their fractions (within the
    last grain) without overlap; the contacts of the dense packing are pairs closer than the
    gap; its fabric is a tensor of trace 1 near I/3; the theory gives the references."""
    domain = mg.Domain.cube(5.0, periodic=True)
    loose = mg.models.Granular(packing="random", volume_fraction=0.3).generate(domain, seed=1)
    out = loose.summary()
    assert out["volume_fraction"] == pytest.approx(0.3, abs=math.pi / 6 / 125)
    assert not overlapping(loose.bodies, domain.lengths, True)
    model = mg.models.Granular(packing="dense", volume_fraction=0.5)
    dense = model.generate(domain, seed=2)
    out = dense.summary()
    assert out["smallest_scale"] == 1.0
    assert not overlapping(dense.bodies, domain.lengths, True)
    rows, z = dense.coordination(0.02)
    assert len(rows) and np.all(rows[:, 2] < 0.02) and z.sum() == 2 * len(rows)
    assert out["mean_coordination"] == pytest.approx(2 * len(rows) / dense.n_bodies)
    f = dense.fabric(0.02)
    assert np.trace(f) == pytest.approx(1.0)
    assert np.abs(f - np.eye(3) / 3).max() < 0.08
    th = model.theory()
    assert th["mrj_fraction"] == MRJ["sphere"] and th["isostatic_coordination"] == 6.0
    assert th["densest_fraction"] == pytest.approx(math.pi / math.sqrt(18))
    back = mg.models.Microstructure.from_dict(dense.to_dict())
    assert type(back).__name__ == "GranularAssembly"
    np.testing.assert_allclose(back.grain_volumes, dense.grain_volumes)
    assert np.array_equal(back.labels(shape=24).data, dense.labels(shape=24).data)


def test_lattices_and_aligned_grains():
    """Spheres on a face-centred cubic lattice at 0.7 each touch their twelve neighbours
    (their gaps of 1.9 % within the contact gap), their fabric exactly isotropic; aligned
    cubes on a cubic lattice; aligned oblate spheroids packed densely keep their axes."""
    domain = mg.Domain.cube(6.0, periodic=True)
    fcc = mg.models.Granular(packing="lattice", lattice="fcc", volume_fraction=0.7)
    s = fcc.generate(domain, seed=1)
    _, z = s.coordination(0.02)
    assert np.all(z == 12)
    np.testing.assert_allclose(s.fabric(0.02), np.eye(3) / 3, atol=1e-12)
    cubes = mg.models.Granular(
        shape="cube", packing="lattice", lattice="cubic", orientation="aligned",
        volume_fraction=0.9,
    )  # fmt: skip
    c = cubes.generate(domain, seed=1)
    assert c.summary()["order"] == pytest.approx(1.0)
    assert not overlapping(c.bodies, domain.lengths, True)
    flat = mg.models.Granular(
        shape="spheroid", aspect_ratio=0.4, orientation="aligned", volume_fraction=0.45
    )
    f = flat.generate(domain, seed=2)
    np.testing.assert_allclose(f.bodies.rotations, np.broadcast_to(np.eye(3), (f.n_bodies, 3, 3)))
    assert not overlapping(f.bodies, domain.lengths, True)
    with pytest.raises(ValueError, match="do not fit"):
        mg.models.Granular(
            shape="cube", packing="lattice", lattice="fcc", volume_fraction=0.6
        ).generate(domain, seed=1)


def test_mixtures_windows_and_errors():
    """The five Platonic solids in equal shares, at their fraction, none overlapping, their
    shapes recorded; a window of a periodic packing holds its grains cut by its faces (the
    share of the voxels near the fraction); the errors."""
    mix = mg.models.Granular(
        mixture=[{"shape": k} for k in DENSEST if k != "sphere"],
        packing="random",
        volume_fraction=0.25,
    )
    domain = mg.Domain.cube(6.0, periodic=True)
    s = mix.generate(domain, seed=3)
    counts = np.bincount(s.grain_shapes, minlength=5)
    assert counts.min() > 0.5 * counts.mean()
    assert s.shape_names == ["tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron"]
    assert s.volume_fraction() == pytest.approx(0.25, abs=math.pi / 6 / 216)
    assert not overlapping(s.bodies, domain.lengths, True)
    window = mix.generate(mg.Domain.cube(6.0, periodic=False), seed=3)
    assert window.n_bodies > s.n_bodies  # the images of the grains across the faces
    share = np.mean(window.voxelize(shape=64).data == 1)
    assert share == pytest.approx(0.25, abs=0.02)
    with pytest.raises(ValueError, match="packing"):
        mg.models.Granular(packing="poured")
    with pytest.raises(ValueError, match="shape"):
        mg.models.Granular(shape="torus")
    with pytest.raises(ValueError, match="arm_ratio"):
        mg.models.Granular(shape="jack", arm_ratio=0.8)
    with pytest.raises(ValueError, match="unknown keys"):
        mg.models.Granular(mixture=[{"shape": "cube", "colour": "red"}])


def test_mixtures_by_volume_with_sizes_of_their_own():
    """Shares in volume and a law of diameters per shape: each shape takes its share of the
    fraction in every realization, at its own sizes; the moments of the whole against the
    sum over the shapes; the configuration comes back."""
    plates = {"shape": "plate", "aspect_ratio": 0.1, "diameter": 0.6, "volume_share": 0.75}
    law = {"type": "lognormal", "mean": 0.15, "std": 0.03}
    balls = {"shape": "sphere", "diameter": law, "volume_share": 0.25}
    model = mg.models.Granular(packing="random", volume_fraction=0.12, mixture=[plates, balls])
    domain = mg.Domain.cube(4.0, periodic=True)
    volume = {0: 0.09, 1: 0.03}
    for seed in range(3):
        s = model.generate(domain, seed=seed)
        d = s.equivalent_diameters()
        for k, part in volume.items():
            largest = math.pi / 6 * d[s.grain_shapes == k].max() ** 3 / 64.0
            held = s.grain_volumes[s.grain_shapes == k].sum() / 64.0
            assert held == pytest.approx(part, abs=0.5 * largest + 1e-12)
        np.testing.assert_allclose(d[s.grain_shapes == 0], 0.6)
        assert d[s.grain_shapes == 1].mean() == pytest.approx(0.15, rel=0.05)
        assert not overlapping(s.bodies, domain.lengths, True)
    moment = 0.15**3 * (1 + 0.2**2) ** 3  # E[d^3] of the log-normal law
    counts = np.array([0.09 / 0.6**3, 0.03 / moment]) * 6.0 / math.pi
    th = model.theory()
    assert model.expected_count(domain) == pytest.approx(64.0 * counts.sum())
    assert th["number_density"] == pytest.approx(counts.sum())
    assert th["mean_diameter"] == pytest.approx(counts @ [0.6, 0.15] / counts.sum())
    assert th["volume_fraction"] == pytest.approx(th["number_density"] * th["mean_volume"])
    again = mg.models.model_from_config(model.to_config())
    assert np.array_equal(again.generate(domain, 2).bodies.centers, s.bodies.centers)

    # shares in number, a given number of grains, a lattice, a shape left out
    by_number = mg.models.Granular(
        packing="random", number=300,
        mixture=[{"shape": "cube", "diameter": 0.3, "share": 1}, {"shape": "sphere",
                 "diameter": 0.2, "share": 3}],
    )  # fmt: skip
    s = by_number.generate(domain, seed=1)
    d = s.equivalent_diameters()
    assert len(d) == 300 and np.array_equal(np.round(d, 9), np.where(s.grain_shapes == 0, 0.3, 0.2))
    assert np.mean(s.grain_shapes) == pytest.approx(0.75, abs=0.08)
    sites = mg.models.Granular(packing="lattice", volume_fraction=0.1, mixture=by_number.mixture)
    s = sites.generate(domain, seed=1)
    d = s.equivalent_diameters()
    assert s.grain_volumes.sum() == pytest.approx(6.4)
    assert d[s.grain_shapes == 0].mean() == pytest.approx(1.5 * d[s.grain_shapes == 1].mean())
    alone = mg.models.Granular(packing="random", volume_fraction=0.1,
                               mixture=[plates, {**balls, "volume_share": 0}])  # fmt: skip
    assert set(alone.generate(domain, seed=1).grain_shapes) == {0}

    for mixture, message in (
        ([plates, {"shape": "sphere", "share": 1}], "of every shape"),
        ([{**plates, "share": 1}], "volume_share"),
        ([{**plates, "diameter": {"type": "lognormal", "mean": 1}}], "missing keys"),
        ([{**plates, "volume_share": 0}], "all zero"),
    ):
        with pytest.raises(ValueError, match=message):
            mg.models.Granular(mixture=mixture)
