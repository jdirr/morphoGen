"""Fibres of kidney-shaped section (``models.kidney_fibers``): the closed forms of the section,
the exact distances, the packing and the model."""

import math

import numpy as np
import pytest

from morphogen import Domain
from morphogen.kernels import kidneys as K
from morphogen.kernels.shapes import arc_distance
from morphogen.models import KidneyFibers
from morphogen.models import shapes as S
from morphogen.models.base import Microstructure
from morphogen.models.kidney_fibers import kidney


def _points(cx, cy, rho, psi, half, n=4001):
    t = psi + np.linspace(-half, half, n)
    return np.column_stack([cx + rho * np.cos(t), cy + rho * np.sin(t)])


def test_the_distances_of_arcs():
    """Against the least distance of 4001 points of each."""
    rng = np.random.default_rng(0)
    crossed = 0
    for _ in range(300):
        a = (
            *rng.uniform(-1, 1, 2),
            rng.uniform(0.2, 2),
            rng.uniform(0, 7),
            rng.uniform(0.05, 1.57),
        )
        b = (
            *rng.uniform(-1, 1, 2),
            rng.uniform(0.2, 2),
            rng.uniform(0, 7),
            rng.uniform(0.05, 1.57),
        )
        p, q = _points(*a), _points(*b)
        x = rng.uniform(-2, 2, 2)
        near = np.hypot(*(p - x).T).min()
        assert arc_distance(*x, *a) == pytest.approx(near, abs=2e-3)
        d = min(arc_distance(*x, *b) for x in p[::8])
        exact = K.arcs_distance(*a, *b)
        assert exact == K.arcs_distance(*b, *a) or exact == pytest.approx(K.arcs_distance(*b, *a))
        assert exact <= d + 1e-12 and exact == pytest.approx(d, abs=2e-2)
        crossed += exact == 0.0
        assert np.hypot(*(q - p[0]).T).min() >= exact - 1e-12
    assert crossed > 15
    # concentric arcs that face each other, and that do not
    assert K.arcs_distance(0, 0, 1, 0, 0.5, 0, 0, 1.5, 0.3, 0.5) == pytest.approx(0.5)
    away = K.arcs_distance(0, 0, 1, 0, 0.5, 0, 0, 1.5, math.pi, 0.5)
    assert away == pytest.approx(math.hypot(1.5 * math.sin(0.5) - math.sin(0.5),
                                            2.5 * math.cos(0.5)), rel=1e-12)  # fmt: skip


@pytest.mark.parametrize(("aspect", "bend"), [(1.0, 0.0), (2.0, 0.0), (2.2, 80.0), (3.0, 180.0),
                                              (1.6, math.degrees(1.2))])  # fmt: skip
def test_the_section(aspect, bend):
    """Its area is that of the disc; its first moment, its extent and its perimeter against a
    fine grid."""
    s = kidney(0.5, aspect, bend)
    assert s["area"] == pytest.approx(math.pi * 0.25, rel=1e-12)
    h = 0.002
    g = h * (np.arange(1400) - 699.5)
    x, y = np.meshgrid(g, g, indexing="ij")
    shape = S.arc((1.4 - s["centre"], 1.4), s["curvature"], 0.0, s["half_angle"], s["thickness"])
    table = S.ShapeTable.of(2, (2.8, 2.8), [shape])
    pts = np.column_stack([x.ravel(), y.ravel()]) + 1.4
    d = table.evaluate(pts, 0.05).reshape(x.shape)
    inside = d < 0
    assert inside.sum() * h * h == pytest.approx(s["area"], rel=1e-3)
    assert x[inside].mean() == pytest.approx(0.0, abs=1e-4)
    assert np.hypot(x, y)[inside].max() == pytest.approx(s["reach"], abs=2 * h)
    assert np.ptp(y[inside]) == pytest.approx(s["chord"], abs=2 * h)
    assert np.ptp(x[inside]) == pytest.approx(s["height"], abs=2 * h)
    # the area between two level sets of a distance: the perimeter, a thickness of 0.04
    band = (np.abs(d) < 0.02).sum() * h * h / 0.04
    assert band == pytest.approx(s["perimeter"], rel=5e-3)
    lo, hi = table.bounds()
    np.testing.assert_allclose(hi[0] - lo[0], [np.ptp(x[inside]), np.ptp(y[inside])], atol=2 * h)


def test_the_distance_to_a_kidney_is_exact():
    s = kidney(0.5, 2.4, 120.0)
    row = (1.0, 1.0, s["curvature"], 0.7, s["half_angle"])
    edge = []
    for t in np.linspace(-s["half_angle"], s["half_angle"], 3000):  # its two long sides
        for r in (s["curvature"] - s["thickness"], s["curvature"] + s["thickness"]):
            edge.append((1 + r * math.cos(0.7 + t), 1 + r * math.sin(0.7 + t)))
    for sign in (-1, 1):  # its two ends
        e = 0.7 + sign * s["half_angle"]
        c = np.array([1 + s["curvature"] * math.cos(e), 1 + s["curvature"] * math.sin(e)])
        for t in np.linspace(0, math.pi, 1500):
            u = e + sign * t
            edge.append(c + s["thickness"] * np.array([math.cos(u), math.sin(u)]))
    edge = np.array(edge)
    for x in np.random.default_rng(1).uniform(0.2, 2.2, (300, 2)):
        d = arc_distance(*x, *row) - s["thickness"]
        assert abs(d) == pytest.approx(np.hypot(*(edge - x).T).min(), abs=2e-3)


@pytest.mark.parametrize(("aspect", "bend", "gap"), [(2.2, 80.0, 0.02), (1.0, 0.0, 0.0),
                                                     (3.0, 150.0, 0.0)])  # fmt: skip
def test_a_packing(aspect, bend, gap):
    model = KidneyFibers(radius=0.5, volume_fraction=0.55, aspect_ratio=aspect, bend=bend,
                         min_gap=gap)  # fmt: skip
    domain = Domain((14.0, 12.0, 1.0), periodic=True)
    micro = model.generate(domain, seed=3)
    got = micro.summary()
    n = got["fibres"]
    assert abs(n - 0.55 * 168 / (math.pi / 4)) <= 0.5 and got["n_shapes"] == n
    assert got["volume_fraction"] == pytest.approx(0.55, abs=0.5 * math.pi / 4 / 168)
    assert got["smallest_gap"] >= gap
    image = micro.voxelize((700, 600, 1))
    assert image.data.mean() == pytest.approx(got["volume_fraction"], rel=2e-3)
    # none overlap: as many parts as fibres where each is thinned a little
    from scipy import ndimage

    d = micro.level_set((700, 600, 1), band=0.2).data[:, :, 0]
    tiled = np.tile(d < -0.03, (2, 2))
    label, _ = ndimage.label(tiled)
    whole = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
    sizes = np.bincount(label.ravel())
    sizes[whole] = 0
    assert np.ptp(sizes[sizes > 100]) < 0.03 * sizes.max()  # the same fibre everywhere
    # the directions are uniform: no preferred one
    table = micro.table
    if aspect > 1:
        assert abs(np.exp(2j * table.params[:, 3]).mean()) < 0.3


def test_the_model():
    law = {"type": "uniform", "low": 0.4, "high": 0.6}
    model = KidneyFibers(radius=law, volume_fraction=0.5, axis=0)
    domain = Domain((1.0, 15.0, 15.0), periodic=True)
    micro = model.generate(domain, seed=1)
    theory = model.theory(domain)
    s = model.section()
    r1, area = model.radius.moment(1), math.pi * model.radius.moment(2)
    assert theory["specific_surface"] == pytest.approx(0.5 * s["perimeter"] * r1 / area)
    assert theory["roundness"] < 1 and theory["intensity"] == pytest.approx(0.5 / area)
    image = micro.voxelize((2, 300, 300))
    assert np.array_equal(image.data[0], image.data[1])  # prisms along x
    again = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(again.voxelize((2, 300, 300)).data, image.data)
    # a window of a larger packing
    window = model.generate(Domain((1.0, 15.0, 15.0)), seed=1)
    assert window.voxelize((1, 300, 300)).data.mean() == pytest.approx(0.5, abs=0.06)
    none = KidneyFibers(number=0, radius=0.5, axis=0).generate(domain)
    assert none.voxelize((1, 9, 9)).data.sum() == 0
    counted = KidneyFibers(number=40, radius=0.5, axis=0)
    assert counted.generate(domain, seed=2).summary()["fibres"] == 40
    assert counted.theory(domain)["volume_fraction"] == pytest.approx(40 * math.pi / 4 / 225)


def test_what_it_refuses():
    for wrong, match in [({"bend": 170.0, "aspect_ratio": 2.0}, "bend"), ({"bend": 181.0}, "bend"),
                         ({"aspect_ratio": 0.9}, "aspect_ratio"), ({"axis": 3}, "axis"),
                         ({"volume_fraction": 0.8}, "at most")]:  # fmt: skip
        with pytest.raises(ValueError, match=match):
            KidneyFibers(**{"radius": 0.5, "volume_fraction": 0.5, **wrong})
    with pytest.raises(ValueError, match="reach"):
        KidneyFibers(radius=0.5, volume_fraction=0.5, aspect_ratio=2.2).generate(
            Domain((2.5, 2.5, 1.0), periodic=True)
        )
    with pytest.raises(ValueError, match="radius of the arc"):
        S.arc((0, 0), 1.0, 0.0, 0.5, 1.2)
    with pytest.raises(ValueError, match="half angle"):
        S.arc((0, 0), 1.0, 0.0, 1.7, 0.2)
    with pytest.raises(RuntimeError, match="jammed"):
        KidneyFibers(radius=0.5, volume_fraction=0.7, max_sweeps=5).generate(
            Domain((10.0, 10.0, 1.0), periodic=True), seed=0)  # fmt: skip
