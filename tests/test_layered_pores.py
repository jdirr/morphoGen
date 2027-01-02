"""Flat pores that lie otherwise through the height of each layer (`models.layered_pores`): their
porosity, zones, directions and surface against the closed forms of the model."""

import math

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.models import get_model, model_from_config
from morphogen.models.base import Microstructure
from morphogen.models.layered_pores import LayeredPores, flat_axes
from morphogen.models.particles import overlapping
from morphogen.orientations import Aligned, Planar

ACROSS = {"type": "planar_von_mises", "direction": [0, 1, 0], "order": 0.5}
ALONG = {"type": "planar_von_mises", "direction": [1, 0, 0], "order": 0.5}
ZONES = [
    {"height": 35, "porosity": 0.04, "diameter": 1.2, "orientation": ACROSS},
    {"height": 50, "orientation": ALONG},
    {"height": 15, "porosity": 0.03, "orientation": ACROSS},
]


@pytest.fixture(scope="module")
def printed():
    model = LayeredPores(layer_height=8.0, porosity=0.02, diameter=0.8, zones=ZONES)
    return model, model.generate(Domain((16.0, 16.0, 24.0), periodic=True), 4)


def test_porosity_of_each_zone(printed):
    model, structure = printed
    zones = model.layer_zones()
    assert [z.height for z in zones] == pytest.approx([0.35, 0.5, 0.15])
    theory = model.theory()
    assert theory["porosity"] == pytest.approx(0.35 * 0.04 + 0.5 * 0.02 + 0.15 * 0.03)
    assert theory["volume_fraction"] == 1.0 - theory["porosity"]
    volumes = structure.bodies.volumes()
    home = model.zone_of(structure.bodies.centers[:, 2])
    box = structure.domain.volume
    for k, zone in enumerate(zones):
        # drawn until they fill the zone, within half a pore
        one = math.pi * zone.diameter.moment(3) / 6.0
        assert volumes[home == k].sum() == pytest.approx(
            zone.porosity * zone.height * box, abs=0.501 * one
        )
        assert structure.summary()[f"n_pores_zone_{k + 1}"] == np.count_nonzero(home == k)
    assert structure.summary()["porosity"] == pytest.approx(theory["porosity"], rel=0.01)
    assert len(volumes) == pytest.approx(model.expected_count(structure.domain), abs=1.6)
    image = structure.voxelize(voxel_size=0.1)
    assert np.mean(image.data == 0) == pytest.approx(theory["porosity"], rel=0.01)


def test_pores_do_not_overlap_and_are_flat(printed):
    _, structure = printed
    bodies, box = structure.bodies, structure.domain.lengths
    assert not overlapping(bodies, box, True)
    r = bodies.rotations
    np.testing.assert_allclose(np.einsum("nji,njk->nik", r, r), np.eye(3)[None].repeat(len(r), 0),
                               atol=1e-12)  # fmt: skip
    np.testing.assert_allclose(np.linalg.det(r), 1.0)
    np.testing.assert_allclose(np.abs(r[:, 2, 2]), 1.0)  # directions in the plane: flat in it
    p = bodies.params[:, :3]
    np.testing.assert_allclose(p[:, 1:] / p[:, :1], [[0.5, 0.3]] * len(p))
    spaced = LayeredPores(layer_height=6.0, porosity=0.05, gap=0.3)
    found = spaced.generate(Domain((12.0, 12.0, 6.0), periodic=True), 0)
    assert not overlapping(found.bodies, found.domain.lengths, True, gap=0.299)


def test_directions_of_each_zone():
    model = LayeredPores(layer_height=5.0, porosity=0.05, diameter=0.5, zones=ZONES[:2])
    structure = model.generate(Domain((14.0, 14.0, 10.0), periodic=True), 1)
    u = structure.bodies.rotations[:, :, 0]
    home = model.zone_of(structure.bodies.centers[:, 2])
    order = [np.mean(u[home == k, 0] ** 2 - u[home == k, 1] ** 2) for k in (0, 1)]
    counts = np.bincount(home)
    assert abs(order[0] + 0.5) < 4.0 * 0.65 / math.sqrt(counts[0])
    assert abs(order[1] - 0.5) < 4.0 * 0.65 / math.sqrt(counts[1])


def test_flat_axes_of_any_direction():
    rng = np.random.default_rng(0)
    u = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    r = flat_axes(u, [0.0, 0.0, 2.0], rng)
    np.testing.assert_allclose(r[:, :, 0], u / np.linalg.norm(u, axis=1, keepdims=True))
    np.testing.assert_allclose(np.einsum("nji,njk->nik", r, r), np.eye(3)[None].repeat(3, 0),
                               atol=1e-12)  # fmt: skip
    # no unit vector across the direction is closer to the normal
    np.testing.assert_allclose(r[0, :, 2], np.array([-1.0, 0.0, 1.0]) / math.sqrt(2.0))
    np.testing.assert_allclose(r[1, :, 2], [0.0, 0.0, 1.0])
    assert abs(r[2, 2, 2]) < 1e-12


def test_surface_and_numbers():
    spheres = LayeredPores(porosity=0.1, diameter=2.0, axes=(1.0, 1.0, 1.0))
    theory = spheres.theory()
    assert theory["specific_surface"] == pytest.approx(0.1 * 6.0 / 2.0)
    assert theory["number_density"] == pytest.approx(0.1 / (math.pi * 8.0 / 6.0))
    # a prolate spheroid of semi-axes 2 and 1: 2 pi b^2 (1 + (a / b) asin(e) / e)
    spheroid = LayeredPores(porosity=0.1, diameter=2.0 * 2.0 ** (1 / 3), axes=(2.0, 1.0, 1.0))
    e = math.sqrt(0.75)
    area = 2.0 * math.pi * (1.0 + 2.0 * math.asin(e) / e)
    volume = 4.0 / 3.0 * math.pi * 2.0
    assert spheroid.theory()["specific_surface"] == pytest.approx(0.1 * area / volume, rel=1e-6)


def test_a_box_that_is_not_periodic_cuts_the_same_medium():
    model = LayeredPores(layer_height=5.0, porosity=0.06, diameter={"type": "uniform", "low": 0.8,
                                                                  "high": 1.2},
                         zones=[{"porosity": 0.1}, {"porosity": 0.02}])  # fmt: skip
    # not a whole number of layers
    domain = Domain((10.0, 10.0, 7.0), origin=(1.0, -2.0, 3.0), periodic=False)
    found = []
    for seed in range(12):
        image = model.generate(domain, seed).voxelize(voxel_size=0.125)
        found.append((image.data == 0).mean(axis=(0, 1)))
    found = np.array(found)
    z = (np.arange(found.shape[1]) + 0.5) * 0.125
    middle = np.abs(z % 2.5 - 1.25) < 0.75  # away from the boundaries of the zones
    rich = model.zone_of(z) == 0
    for zone, expected in ((rich, 0.1), (~rich, 0.02)):
        each = found[:, zone & middle].mean(axis=1)
        assert abs(each.mean() - expected) < 4.0 * each.std(ddof=1) / math.sqrt(12)


def test_layers_along_another_axis():
    flat = LayeredPores(layer_height=4.0, porosity=0.04, axis=0)
    structure = flat.generate(Domain((8.0, 9.0, 10.0), periodic=True), 0)
    np.testing.assert_allclose(structure.bodies.rotations[:, 0, 0], 0.0, atol=1e-12)
    assert flat.layer_zones()[0].orientation == Planar((1.0, 0.0, 0.0))


def test_configuration_and_geometry():
    along = {"type": "aligned", "direction": [1, 0, 0]}
    model = LayeredPores(layer_height=8.0, zones=ZONES, orientation=along)
    assert model_from_config(model.to_config()).layer_zones() == model.layer_zones()
    assert get_model("layered_pores") is LayeredPores
    one = LayeredPores(orientation=model.orientation)
    assert one.layer_zones()[0].orientation == Aligned((1.0, 0.0, 0.0))
    structure = model.generate(Domain((8.0, 8.0, 8.0), periodic=True), 0)
    again = Microstructure.from_dict(structure.to_dict())
    np.testing.assert_array_equal(
        structure.voxelize((32, 32, 32)).data, again.voxelize((32, 32, 32)).data
    )
    for bad in (
        {"zones": [{"hight": 1.0}]},
        {"zones": [{"height": 0.0}]},
        {"zones": [1.0]},
        {"porosity": 1.0},
        {"porosity": 0.0},
        {"axes": (1.0, 2.0)},
        {"axes": (1.0, 2.0, 0.0)},
        {"axis": 3},
        {"layer_height": 0.0},
        {"gap": -1.0},
        {"max_attempts": 0},
        {"zones": [{"orientation": "sideways"}]},
    ):
        with pytest.raises(ValueError):
            LayeredPores(**bad)
    with pytest.raises(ValueError, match="whole number of layers"):
        model.generate(Domain((12.0, 12.0, 12.0), periodic=True), 0)
    with pytest.raises(ValueError, match="too large"):
        model.generate(Domain((2.0, 12.0, 8.0), periodic=True), 0)
    with pytest.raises(RuntimeError, match="jammed"):
        LayeredPores(layer_height=6.0, porosity=0.6, max_attempts=2000).generate(
            Domain((6.0, 6.0, 6.0), periodic=True), 0
        )
