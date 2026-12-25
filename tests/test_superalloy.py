"""The γ/γ' structure of nickel-based superalloys: the fraction, the channels and the specific
surface of a perfect array against their closed forms, the cuboids aligned with a turned
crystal in a window, rafts across and along the load, scattered cuboids that keep their
smallest channel, tertiary γ' in the channels, and the errors of the parameters."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.particles import superellipsoid_area
from morphogen.models.superalloy import cube_ratio
from morphogen.orientations import euler_to_matrix


def test_a_perfect_array_against_its_closed_forms():
    """Rounded cubes of one edge at 65 %: the channel width of the fraction, every gap between
    neighbours that width, the fraction of the realization and of its voxels that of the
    theory, its specific surface the area of its cuboids over the box."""
    p, e, f = 8.0, 0.45, 0.65
    model = mg.models.Superalloy(edge=e, volume_fraction=f, exponent=p)
    th = model.theory()
    ratio = math.gamma(1 + 1 / p) ** 3 / math.gamma(1 + 3 / p)
    assert cube_ratio(p) == pytest.approx(ratio)
    assert th["channel_width"] == pytest.approx(e * ((ratio / f) ** (1 / 3) - 1), rel=1e-9)
    assert th["period"] == pytest.approx(e + th["channel_width"])
    box = mg.Domain.cube(5 * th["period"], periodic=True)  # five whole cells along each side
    s = model.generate(box, seed=1)
    assert s.summary()["n_cuboids"] == 125
    assert s.summary()["volume_fraction"] == pytest.approx(f, rel=1e-9)
    # (the array aliases with grids of voxels: the fraction at random points)
    points = np.random.default_rng(0).random((200_000, 3)) * box.lengths
    assert s.contains(points).mean() == pytest.approx(f, abs=0.005)
    _, gaps = s.nearest(6)
    np.testing.assert_allclose(gaps, th["channel_width"], rtol=1e-6)
    area = 125 * superellipsoid_area(e / 2, e / 2, e / 2, p)
    assert th["specific_surface"] == pytest.approx(area / box.volume, rel=1e-9)
    assert th["mean_free_path"] == pytest.approx(4 * (1 - f) / th["specific_surface"])
    # sharp cubes: f = (e / P)^3
    sharp = mg.models.Superalloy(edge=e, channel_width=0.05, exponent=math.inf)
    assert sharp.theory()["volume_fraction"] == pytest.approx((e / (e + 0.05)) ** 3)
    assert sharp.theory()["specific_surface"] == pytest.approx(6 * e**2 / (e + 0.05) ** 3)


def test_the_crystal_in_a_window():
    """In a window, the array runs along the axes of a turned crystal: each cuboid along
    them, every label of its orientation; the fraction of the window that of the theory."""
    euler = (30.0, 20.0, 10.0)
    model = mg.models.Superalloy(edge=0.45, volume_fraction=0.6, crystal=euler)
    s = model.generate(mg.Domain.cube(2.0, periodic=False), seed=3)
    g = euler_to_matrix(euler)[0]
    np.testing.assert_allclose(s.bodies.rotations, np.broadcast_to(g.T, s.bodies.rotations.shape))
    np.testing.assert_allclose(s.orientations, np.tile(euler, (s.n_bodies + 1, 1)))
    assert (s.voxelize(shape=120).data == 1).mean() == pytest.approx(0.6, abs=0.02)


def test_rafts_across_and_along_the_load():
    """N-type rafts: plates across the load, as long as their cells but for the channels;
    P-type rafts: rods along it; the fraction of the theory in boxes of whole cells."""
    for kind, long in (("N", (0, 1)), ("P", (2,))):
        model = mg.models.Superalloy(edge=0.4, channel_width=0.05, exponent=10.0,
                                     rafting=kind, raft_length=3.0)  # fmt: skip
        th = model.theory()
        P = th["period"]
        cells = np.array([3 * P if k in long else P for k in range(3)])
        s = model.generate(mg.Domain(size=tuple(cells * [2, 2, 2])), seed=2)
        half = s.bodies.params[:, :3]
        np.testing.assert_allclose(half, np.broadcast_to(0.5 * (cells - 0.05), half.shape))
        assert s.summary()["volume_fraction"] == pytest.approx(th["volume_fraction"], rel=1e-9)


def test_scattered_cuboids_keep_their_channels():
    """Edges of a lognormal law and centres displaced by the disorder: no two cuboids closer
    than the smallest channel, each within the displacement of its site."""
    model = mg.models.Superalloy(edge={"type": "lognormal", "mean": 0.45, "std": 0.05},
                                 channel_width=0.06, disorder=0.5, min_channel=0.01)  # fmt: skip
    s = model.generate(mg.Domain.cube(2.04, periodic=True), seed=4)
    _, gaps = s.nearest(6)
    assert gaps.min() >= 0.01 - 1e-9
    cell = 2.04 / 4
    assert s.summary()["cell"] == pytest.approx([cell] * 3)
    offset = np.mod(s.bodies.centers - 0.5 * cell - s.summary()["offset"], cell)
    offset = np.minimum(offset, cell - offset)
    assert offset.max() <= 0.5 * 0.5 * 0.06 + 1e-9


def test_the_phases_announced_are_those_of_the_precipitates():
    """Two without tertiary precipitates, or with ones merged with the γ' (the materials to
    give, and one level set for the extended finite elements)."""
    alloy = {"edge": 0.45, "volume_fraction": 0.6}
    tertiary = {"tertiary_fraction": 0.01, "tertiary_diameter": 0.05}
    for settings, phases in ((alloy, {0, 1}), ({**alloy, **tertiary}, {0, 1, 2}),
                             ({**alloy, **tertiary, "tertiary_phase": 1}, {0, 1})):  # fmt: skip
        model = mg.models.Superalloy(**settings)
        assert set(model.active_phases()) == phases and model.has_level_set == (len(phases) == 2)
        micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
        assert set(np.unique(micro.voxelize(shape=40).data)) == phases


def test_tertiary_precipitates_in_the_channels():
    """Tertiary spheres of the phase 2 at 1 % of the box: every one at least its radius and
    the smallest channel from the cuboids, none two closer than it, the fraction within one
    sphere of the target."""
    model = mg.models.Superalloy(edge=0.45, volume_fraction=0.6, tertiary_fraction=0.01,
                                 tertiary_diameter=0.02, min_channel=0.005)  # fmt: skip
    box = mg.Domain.cube(1.5, periodic=True)
    s = model.generate(box, seed=5)
    tertiary = s.bodies.phases == 2
    assert tertiary.sum() > 100
    v = math.pi * 0.02**3 / 6
    assert s.summary()["tertiary_fraction"] == pytest.approx(0.01, abs=v / box.volume)
    cubes = mg.models.ParticleStructure(box, s.bodies.subset(~tertiary))
    clearance = cubes.phase_level_sets_at(s.bodies.centers[tertiary], 0.1)[1]
    assert clearance.min() >= 0.01 + 0.005 - 1e-12
    _, gaps = s.nearest(8)
    assert gaps.min() >= 0.005 - 1e-9
    image = s.voxelize(shape=150).data
    assert set(np.unique(image)) == {0, 1, 2}


def test_errors():
    with pytest.raises(ValueError, match="exactly one"):
        mg.models.Superalloy(edge=0.4, volume_fraction=0.6, channel_width=0.05)
    with pytest.raises(ValueError, match="touching"):
        mg.models.Superalloy(edge=0.4, volume_fraction=0.99, exponent=8)
    with pytest.raises(ValueError, match="rafting"):
        mg.models.Superalloy(edge=0.4, volume_fraction=0.6, rafting="Z")
    with pytest.raises(ValueError, match="no room"):
        mg.models.Superalloy(edge=0.45, channel_width=0.03, tertiary_fraction=0.02,
                             tertiary_diameter=0.04, min_channel=0.01).generate(
            mg.Domain.cube(1.5), seed=1)  # fmt: skip
