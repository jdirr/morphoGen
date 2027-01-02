"""The particles of a scan by their height (`morphogen.morphology.profiles`) and the axial law of
von Mises (`morphogen.orientations.PlanarVonMises`): the walk of Kluyver, every permutation of a
few axes, ellipsoids of known directions, and the order given to the model of layered pores."""

import itertools
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import iv, j0, j1

from morphogen.domain import Domain
from morphogen.image import VoxelImage
from morphogen.models.layered_pores import LayeredPores
from morphogen.morphology.profiles import (
    change_with_height,
    orientation_profile,
    planar_order,
    shadow_angles,
)
from morphogen.morphology.segmentation import particle_shapes
from morphogen.orientations import (
    Aligned,
    Planar,
    PlanarVonMises,
    orientation_from_config,
    orientation_tensors,
)

# -- the law -------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", [0.0, 0.1, 0.5, 0.9, 0.97, 0.999])
def test_order_of_the_planar_von_mises_law(order):
    law = PlanarVonMises((1.0, 2.0, 0.0), order, (0.0, 0.0, 3.0))
    d, side = np.array(law.direction), np.cross(law.normal, law.direction)
    k = law.concentration
    if 0 < k < 300:
        assert iv(1, k) / iv(0, k) == pytest.approx(order, abs=1e-12)
    for axes, weights, error in (
        (*law.quadrature(), 1e-9),
        (law.sample(np.random.default_rng(3), 40_000), None, 0.012),
    ):
        a2 = orientation_tensors(axes, weights)[0]
        assert d @ a2 @ d - side @ a2 @ side == pytest.approx(order, abs=error)
        assert d @ a2 @ side == pytest.approx(0.0, abs=error)
        assert np.abs(a2 @ [0, 0, 1]).max() < 1e-12


def test_planar_von_mises_between_planar_and_aligned():
    rng = np.random.default_rng(0)
    uniform = orientation_tensors(*PlanarVonMises(order=0.0).quadrature())[1]
    np.testing.assert_allclose(uniform, orientation_tensors(*Planar().quadrature())[1], atol=1e-12)
    along = PlanarVonMises((0.0, 1.0, 0.0), 1.0)
    np.testing.assert_array_equal(along.sample(rng, 5), Aligned((0.0, 1.0, 0.0)).sample(rng, 5))
    # the part of the direction along the normal is left out
    law = PlanarVonMises((1.0, 0.0, 1.0), 0.4)
    assert law.direction == (1.0, 0.0, 0.0)
    assert orientation_from_config(law.to_config()) == law
    for bad in ({"order": 1.2}, {"order": -0.1}, {"direction": [0, 0, 2]}, {"kappa": 2}):
        with pytest.raises(ValueError):
            orientation_from_config({"type": "planar_von_mises", **bad})


# -- chance ----------------------------------------------------------------------------------------


def _kluyver(r, steps):
    """The probability that a walk of these steps in random directions of the plane ends within
    ``r`` (Kluyver 1905)."""
    steps = np.asarray(steps, dtype=float)
    value = quad(lambda t: r * j1(r * t) * np.prod(j0(steps * t)), 0.0, 400.0, limit=2000)[0]
    return value


@pytest.mark.parametrize(
    "weights", [(1.0,) * 8, (3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.5, 0.4, 0.3), (5.0, *[1.0] * 9)]
)
def test_planar_order_against_kluyver(weights):
    rng = np.random.default_rng(11)
    w = np.array(weights)
    for spread in (200.0, 60.0):
        angles = spread * rng.random(len(w))
        order, p = planar_order(angles, w, draws=40_000)
        assert order == pytest.approx(abs(np.sum(w * np.exp(2j * np.radians(angles)))) / w.sum())
        expected = 1.0 - _kluyver(order * w.sum(), w)
        assert p == pytest.approx(expected, abs=4.0 * math.sqrt(0.25 / 40_000) + 1e-4)


def test_planar_order_of_few_axes():
    assert all(math.isnan(x) for x in planar_order([]))
    assert planar_order([12.0]) == (pytest.approx(1.0), 1.0)
    assert planar_order([10.0, 190.0, -170.0])[0] == pytest.approx(1.0)  # axes, not arrows
    assert planar_order([0.0, 90.0])[0] == pytest.approx(0.0, abs=1e-12)
    # weights of zero and angles that are not numbers do not count
    assert planar_order([10.0, 50.0, math.nan], [1.0, 0.0, 1.0])[1] == 1.0
    with pytest.raises(ValueError):
        planar_order([1.0, 2.0], [1.0, -1.0])


def test_the_p_values_of_random_axes_are_uniform():
    rng = np.random.default_rng(5)
    p = []
    for k in range(400):
        w = rng.lognormal(0.0, 1.5, 15)
        p.append(planar_order(rng.uniform(0, 180, 15), w, draws=199, seed=k)[1])
    p = np.sort(p)
    gap = np.abs(p - (np.arange(400) + 0.5) / 400).max()
    assert gap < 1.63 / math.sqrt(400)  # Kolmogorov, 1 %


def test_change_with_height_against_every_permutation():
    angles = np.array([3.0, 20.0, 170.0, 80.0, 100.0, 65.0, 40.0])
    slabs = np.array([0, 0, 0, 1, 1, 1, 1])
    w = np.array([1.0, 2.0, 0.5, 1.0, 3.0, 1.0, 0.2])
    z = np.exp(2j * np.radians(angles))

    def spread(order):
        order = list(order)
        found = 0.0
        for s in (0, 1):
            mine = [order[i] for i in np.flatnonzero(slabs == s)]
            found += w[mine].sum() * abs(np.average(z[mine], weights=w[mine]) -
                                         np.average(z, weights=w)) ** 2  # fmt: skip
        return found / w.sum()

    reference = spread(range(7))
    every = np.array([spread(o) for o in itertools.permutations(range(7))])
    value, p = change_with_height(angles, slabs, w, draws=40_000)
    assert value == pytest.approx(reference, rel=1e-10)
    assert p == pytest.approx(np.mean(every >= reference - 1e-12), abs=0.011)
    assert change_with_height(angles, np.zeros(7), w) == (0.0, 1.0)
    with pytest.raises(ValueError):
        change_with_height(angles, slabs[:3])


# -- images ----------------------------------------------------------------------------------------


def _ellipsoids(shape, pores, periodic=False, spacing=1.0):
    """Ellipsoids (centre, semi-axes, angle in the plane x-y in degrees) as phase 1."""
    data = np.zeros(shape, dtype=np.uint8)
    at = np.stack(np.meshgrid(*[np.arange(n) + 0.5 for n in shape], indexing="ij"), axis=-1)
    for centre, semi, angle in pores:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        d = at - np.asarray(centre)
        local = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1],
                          d[..., 2]], axis=-1)  # fmt: skip
        data[np.sum((local / np.asarray(semi)) ** 2, axis=-1) <= 1.0] = 1
    return VoxelImage(data, spacing=(spacing,) * 3, periodic=periodic)


def test_profile_of_ellipsoids_of_known_directions():
    pores = [
        ((16, 16, 8), (9, 5, 3), 20.0),
        ((46, 18, 8), (8, 4, 3), 32.0),
        ((18, 46, 24), (9, 5, 3), 100.0),
        ((46, 46, 24), (9, 5, 3), 100.0),
    ]
    image = _ellipsoids((64, 64, 32), pores, periodic=True, spacing=0.5)
    found = orientation_profile(image, slabs=2, draws=99)
    np.testing.assert_allclose(found.edges, [0.0, 8.0, 16.0])
    np.testing.assert_allclose(
        found.fractions, [image.data[:, :, :16].mean(), image.data[:, :, 16:].mean()]
    )
    assert list(found.counts) == [2, 2]
    # the first slab: the mean of two axes weighted by their volumes, 135 and 96
    v = np.array([135.0, 96.0])
    z = np.sum(v * np.exp(2j * np.radians([20.0, 32.0]))) / v.sum()
    assert found.directions[0] == pytest.approx(0.5 * np.degrees(np.angle(z)), abs=0.5)
    assert found.orders[0] == pytest.approx(abs(z), abs=6e-3)  # half a degree on each axis
    assert found.effective[0] == pytest.approx(v.sum() ** 2 / np.sum(v**2), abs=0.01)
    assert found.directions[1] == pytest.approx(-80.0, abs=1.0)
    assert found.orders[1] == pytest.approx(1.0, abs=1e-3)
    np.testing.assert_allclose(found.mean_angles, [(v @ [20.0, 32.0]) / v.sum(), 80.0], atol=1.0)
    np.testing.assert_allclose(found.shares, [[v[0] / 231, v[1] / 231, 0], [0, 0, 1]], atol=0.01)
    u = np.array([np.cos(np.radians(100.0)), np.sin(np.radians(100.0)), 0.0])
    np.testing.assert_allclose(found.tensors[1], np.outer(u, u), atol=0.017)  # a degree

    # from the other axis of the plane; one particle, one vote
    turned = orientation_profile(image, slabs=2, reference=1, weights="number", draws=99)
    np.testing.assert_allclose(turned.mean_angles, [64.0, 10.0], atol=1.0)
    assert turned.directions[1] == pytest.approx(-10.0, abs=1.0)  # towards -x
    # the layers folded: one slab of half the height of each
    folded = orientation_profile(image, slabs=2, layer=8.0, origin=-4.0, draws=99)
    np.testing.assert_allclose(folded.edges, [0.0, 4.0, 8.0])
    np.testing.assert_allclose(folded.fractions.mean(), image.data.mean())
    assert folded.counts.sum() == 4


def test_profile_along_another_axis():
    image = _ellipsoids((48, 48, 40), [((14, 14, 20), (9, 5, 3), 25.0),
                                       ((34, 34, 20), (9, 5, 3), 25.0)], periodic=True)  # fmt: skip
    base = orientation_profile(image, slabs=1, draws=99)
    # the same volume with z along the first axis
    rolled = VoxelImage(np.moveaxis(image.data, 2, 0), periodic=True)
    other = orientation_profile(rolled, slabs=1, axis=0, draws=99)
    assert other.directions[0] == pytest.approx(base.directions[0], abs=1e-9)
    assert other.orders[0] == pytest.approx(base.orders[0], abs=1e-12)
    np.testing.assert_allclose(other.tensors[0][1:, 1:], base.tensors[0][:2, :2], atol=1e-12)


def test_round_shadows_have_no_direction():
    image = _ellipsoids((40, 40, 16), [((10, 10, 8), (6, 6, 3), 0.0),
                                       ((28, 28, 8), (8, 4, 3), 0.0)], periodic=True)  # fmt: skip
    shapes = particle_shapes(image)
    ratio = np.sort(shadow_angles(shapes)[1])
    assert ratio == pytest.approx([1.0, 2.0], abs=0.03)
    found = orientation_profile(image, slabs=1, shapes=shapes, min_elongation=1.2, draws=99)
    assert found.counts[0] == 2
    assert found.effective[0] == pytest.approx(1.0)
    assert found.orders[0] == pytest.approx(1.0)


def test_profile_refuses_what_it_cannot_measure():
    image = _ellipsoids((24, 24, 24), [((12, 12, 12), (6, 4, 3), 0.0)])
    for bad in (
        {"axis": 3},
        {"reference": 2},
        {"weights": "area"},
        {"slabs": 48},  # thinner than a voxel
        {"slabs": [0.0, 30.0]},
        {"slabs": [5.0, 2.0]},
        {"slabs": 0},
        {"layer": -1.0},
    ):
        with pytest.raises(ValueError):
            orientation_profile(image, draws=9, **bad)
    with pytest.raises(ValueError, match="section"):
        orientation_profile(VoxelImage(image.data[:, :, 12:13]), draws=9)
    # a slab without particles: no numbers, no error
    empty = orientation_profile(image, slabs=3, draws=9)
    assert empty.counts.tolist() == [0, 1, 0]
    assert np.isnan(empty.orders[[0, 2]]).all()
    assert empty.change == 1.0


def test_profile_finds_the_orders_of_the_model():
    zones = [
        {"height": 35, "orientation": {"type": "planar_von_mises", "direction": [0, 1, 0],
                                       "order": 0.6}, "porosity": 0.05},
        {"height": 65, "orientation": {"type": "planar_von_mises", "direction": [1, 0, 0],
                                       "order": 0.6}},
    ]  # fmt: skip
    model = LayeredPores(layer_height=8.0, porosity=0.03, diameter=1.0, zones=zones)
    structure = model.generate(Domain((20.0, 20.0, 16.0), periodic=True), 2)
    image = structure.voxelize(voxel_size=1.0 / 8.0)
    found = orientation_profile(image, 0, slabs=[0.0, 2.8, 8.0], layer=8.0, min_radius=0.25)
    np.testing.assert_allclose(found.fractions, [0.05, 0.03], rtol=0.05)
    # the scatter of the order of n axes of the law: sqrt((1 + <cos 4t>) / 2 - 0.6^2) / sqrt(n)
    assert np.all(np.abs(found.orders - 0.6) < 4.0 * 0.55 / np.sqrt(found.counts))
    assert abs(found.directions[0]) > 80 and abs(found.directions[1]) < 10
    assert found.p_values.max() == pytest.approx(1e-4)
    assert found.change == pytest.approx(1e-4)
    whole = orientation_profile(image, 0, slabs=1, min_radius=0.25)
    # seen at once, the two zones hide each other
    assert whole.orders[0] < 0.5 * found.orders.min()


def test_second_moments_prefer_no_direction_of_the_grid():
    """Flat pores 5 voxels wide turned at random: a third of them from 30 to 60 degrees."""
    rng = np.random.default_rng(1)
    angles = rng.uniform(0.0, 180.0, 1500)
    size = np.array([2.0, 1.0, 0.6]) / np.cbrt(1.2) * 2.5
    middle = measured = 0
    at = np.stack(np.meshgrid(*[np.arange(-6, 7)] * 3, indexing="ij"), axis=-1)
    for angle in angles:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        d = at - rng.random(3)
        x = (c * d[..., 0] + s * d[..., 1]) / size[0]
        y = (-s * d[..., 0] + c * d[..., 1]) / size[1]
        inside = (x**2 + y**2 + (d[..., 2] / size[2]) ** 2) <= 1.0
        p = at[inside].astype(float)
        m = np.cov(p.T, bias=True)
        found = 0.5 * np.degrees(np.arctan2(2 * m[0, 1], m[0, 0] - m[1, 1]))
        measured += 30.0 <= abs(found) <= 60.0
        middle += 30.0 <= min(angle, 180.0 - angle) <= 60.0
    assert measured / 1500 == pytest.approx(middle / 1500, abs=0.02)
