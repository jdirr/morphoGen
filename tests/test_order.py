"""The order of point patterns (morphogen.analysis.order): bond-orientational order of the
plane, Voronoi areas, peaks of g(r), Steinhardt's order of spheres, reference tilings and
the nearest tiling (theory notes §279)."""

import itertools
import math

import numpy as np
import pytest

from morphogen.analysis import order as o
from morphogen.analysis.correlation import radial_distribution


def _crystal(basis, cells, edges=(1.0, 1.0, 1.0)):
    edges = np.asarray(edges, dtype=float)
    grid = np.array(list(itertools.product(*[range(c) for c in cells])), dtype=float) * edges
    pts = (grid[:, None, :] + np.asarray(basis, dtype=float)[None] * edges).reshape(-1, 3)
    return pts, edges * np.asarray(cells)


def _hcp(n=(6, 4, 4)):
    c = math.sqrt(8.0 / 3.0)
    basis = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 1 / 6, 0.5), (0, 2 / 3, 0.5)]
    return _crystal(basis, n, (1.0, math.sqrt(3.0), c))


FCC = _crystal([(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)], (4, 4, 4))
BCC = _crystal([(0, 0, 0), (0.5, 0.5, 0.5)], (5, 5, 5))
SC = _crystal([(0, 0, 0)], (6, 6, 6))


def _icosahedron():
    phi = (1 + 5**0.5) / 2
    v = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            v += [(0, s1, s2 * phi), (s1, s2 * phi, 0), (s2 * phi, 0, s1)]
    return np.vstack([[0.0, 0.0, 0.0], v])


def test_radial_distribution_of_the_plane():
    rng = np.random.default_rng(0)
    r, g = radial_distribution(rng.random((4000, 2)) * 60.0, (60.0, 60.0), r_max=6.0, bins=12)
    assert np.allclose(g[2:], 1.0, atol=0.08)
    pts, box = o.reference_tiling("3.3.3.3.3.3")
    r, g = radial_distribution(pts, box, r_max=2.5, bins=125)
    assert r[np.argmax(g)] == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError, match="two or three edges"):
        radial_distribution(pts, (1.0, 2.0, 3.0, 4.0))


def test_bonds():
    pts, box = o.reference_tiling("4.4.4.4")
    b = o.bonds(pts, box, neighbours="voronoi")
    assert np.all(b.counts() == 4)
    assert np.allclose(b.weights, 1.0) and np.allclose(b.lengths, 1.0)
    b = o.bonds(pts, box, neighbours="cutoff", r_max=1.5)
    assert np.all(b.counts() == 8)
    b = o.bonds(pts, box, count=4)
    assert np.allclose(b.lengths, 1.0) and np.all(b.counts() == 4)
    tri, tbox = o.reference_tiling("3.3.3.3.3.3")
    assert np.all(o.bonds(tri, tbox, neighbours="voronoi").counts() == 6)
    free = o.bonds(np.random.default_rng(1).random((50, 2)), neighbours="voronoi")
    assert free.counts().min() >= 2
    with pytest.raises(ValueError, match="neighbours"):
        o.bonds(pts, box, neighbours="delaunay")
    with pytest.raises(ValueError, match="nearest"):
        o.bonds(pts[:3], box, count=5)


def test_bond_order_of_lattices():
    for name, k in (("4.4.4.4", 4), ("3.3.3.3.3.3", 6), ("6.6.6", 3)):
        pts, box = o.reference_tiling(name)
        assert np.allclose(np.abs(o.bond_order(pts, box, k)), 1.0)
        assert o.global_bond_order(pts, box, k)["mean_modulus"] == pytest.approx(1.0)
    tri, box = o.reference_tiling("3.3.3.3.3.3")
    psi = o.bond_order(tri, box, 6, neighbours="voronoi", weighted=True)
    assert np.allclose(np.abs(psi), 1.0)
    with pytest.raises(ValueError, match="Voronoi"):
        o.bond_order(tri, box, 6, weighted=True)


def test_bond_order_of_poisson_points():
    """The directions of the neighbours of Poisson points are independent and uniform:
    E|psi_k|^2 = 1/k over the k nearest."""
    rng = np.random.default_rng(2)
    pts = rng.random((20000, 2)) * 100.0
    for k in (2, 4, 6, 8):
        psi = o.bond_order(pts, (100.0, 100.0), k)
        assert np.mean(np.abs(psi) ** 2) * k == pytest.approx(1.0, rel=0.04)


def test_tied_neighbours_averaged():
    """Two of the four nearest neighbours of a square lattice: opposite (|psi_2| = 1) in 2
    choices of 6, at right angles (0) in 4."""
    pts, box = o.reference_tiling("4.4.4.4")
    h = o.bond_order_histograms(pts, box, (2,), ties="average")[0]
    assert h[0] == pytest.approx(2 / 3) and h[-1] == pytest.approx(1 / 3)
    assert h.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ties"):
        o.bond_order_histograms(pts, box, ties="random")


def test_descriptors_free_of_scale_orientation_and_hand():
    rng = np.random.default_rng(3)
    pts, box = rng.random((400, 2)) * 20.0, np.array([20.0, 20.0])
    d = o.order_descriptors(pts, box, which=("bo", "vc", "rdf"))
    assert [len(d[k]) for k in ("bo", "vc", "rdf")] == [140, 35, 18]
    assert np.allclose(
        d["vector"], o.order_descriptors(pts * 3.7, box * 3.7, which=("bo", "vc", "rdf"))["vector"]
    )
    swapped = o.order_descriptors(pts[:, ::-1], box[::-1], which=("bo", "vc"))["vector"]
    assert np.allclose(swapped, o.order_descriptors(pts, box)["vector"])
    # the gyrated hexagonal target, built turned, is the snub hexagonal tiling
    assert np.array_equal(o.reference_descriptors("gh"), o.reference_descriptors("3^4.6"))


def test_voronoi_areas():
    rng = np.random.default_rng(4)
    for box in ((7.0, 11.0), (5.0, 6.0, 7.0)):
        pts = rng.random((300, len(box))) * box
        assert o.voronoi_areas(pts, box).sum() == pytest.approx(np.prod(box))
    assert np.allclose(o.voronoi_areas(*FCC), 0.25)
    for name in o.REFERENCE_TILINGS:
        pts, box = o.reference_tiling(name)
        areas = o.voronoi_areas(pts, box)
        assert areas.sum() == pytest.approx(np.prod(box))
        assert np.allclose(areas, areas[0])  # every vertex alike
    # three triangles and two squares at every vertex: the same area, another order
    a, b = (o.reference_tiling(n) for n in ("3.3.4.3.4", "3.3.3.4.4"))
    assert o.voronoi_areas(*a)[0] == pytest.approx(math.sqrt(3) / 4 + 0.5)
    assert o.voronoi_areas(*b)[0] == pytest.approx(math.sqrt(3) / 4 + 0.5)
    va, vb = (o.reference_descriptors(n, which=("vc",)) for n in ("3.3.4.3.4", "3.3.3.4.4"))
    assert np.array_equal(va, vb)
    ba, bb = (o.reference_descriptors(n, which=("bo",)) for n in ("3.3.4.3.4", "3.3.3.4.4"))
    assert np.linalg.norm(ba - bb) > 1.0
    with pytest.raises(ValueError, match="periodic box"):
        o.voronoi_areas(a[0], None)


def test_voronoi_area_histogram():
    pts, box = o.reference_tiling("4.4.4.4")
    h = o.voronoi_area_histogram(pts, box)
    edges = np.linspace(1.0, 3.0, 36)
    assert h[np.searchsorted(edges, 4 / math.pi) - 1] == 1.0
    assert o.voronoi_area_histogram(pts, box, scale="mean", bins=3)[1] == 1.0
    with pytest.raises(ValueError, match="scale"):
        o.voronoi_area_histogram(pts, box, scale="median")


def test_rdf_peaks():
    pts, box = o.reference_tiling("3.3.3.3.3.3")
    f = o.rdf_peaks(pts, box, bin_width=0.02, peaks=5)
    # positions at the centres of the bins: the first peak (r = 1) at 1.01
    assert np.allclose(f[:4], [math.sqrt(3), 2.0, math.sqrt(7), 3.0], rtol=0.025)
    assert np.all(f[4:] > 0)
    assert not o.rdf_peaks(
        np.random.default_rng(5).random((40, 2)) * 50, (50.0, 50.0), height=50
    ).any()


def test_wigner_3j():
    assert o.wigner_3j(2, 2, 2, 0, 0, 0) == pytest.approx(-math.sqrt(2 / 35))
    assert o.wigner_3j(1, 1, 0, 1, -1, 0) == pytest.approx(1 / math.sqrt(3))
    assert o.wigner_3j(6, 6, 6, 1, 1, 1) == 0.0
    for l in (4, 6, 8):
        total = sum(
            o.wigner_3j(l, l, l, m1, m2, -m1 - m2) ** 2
            for m1 in range(-l, l + 1)
            for m2 in range(-l, l + 1)
        )
        assert total == pytest.approx(1.0)  # 1 / (2 l + 1) for each of the 2 l + 1 m3


@pytest.mark.parametrize(
    ("crystal", "count", "q4", "q6", "w4", "w6"),
    [
        (FCC, 12, 0.19094, 0.57452, -0.15932, -0.01316),
        (_hcp(), 12, 0.09722, 0.48476, 0.13410, -0.01244),
        (BCC, 8, 0.50918, 0.62854, -0.15932, 0.01316),
        (BCC, 14, 0.03637, 0.51069, 0.15932, 0.01316),
        (SC, 6, 0.76376, 0.35355, 0.15932, 0.01316),
    ],
)
def test_steinhardt_of_crystals(crystal, count, q4, q6, w4, w6):
    s = o.steinhardt(*crystal, (4, 6), count=count)
    for got, want in ((s.q[4], q4), (s.q[6], q6), (s.w[4], w4), (s.w[6], w6)):
        assert np.allclose(got, want, atol=2e-5)
    assert np.allclose(s.q_bar[6], q6, atol=2e-5)
    assert s.Q[6] == pytest.approx(q6, abs=2e-5)


def test_steinhardt_of_the_icosahedron_and_voronoi():
    s = o.steinhardt(_icosahedron(), None, (4, 6), count=12)
    assert s.q[4][0] == pytest.approx(0.0, abs=1e-12)
    assert s.q[6][0] == pytest.approx(0.66332, abs=1e-5)
    assert s.w[6][0] == pytest.approx(-0.16975, abs=1e-5)
    v = o.steinhardt(*FCC, (6,), neighbours="voronoi", weighted=True)
    assert np.allclose(v.q[6], 0.57452, atol=2e-5)


def test_solid_particles():
    rng = np.random.default_rng(6)
    pts, box = FCC
    assert o.solid_particles(pts + rng.normal(0, 0.02, pts.shape), box).all()
    assert not o.solid_particles(rng.random((500, 3)) * 8.0, (8.0, 8.0, 8.0)).any()
    # equal spheres grown fast to 0.58 stay amorphous (theory notes §279)
    from morphogen.models.hardcore import grown_packing

    side = (300 * math.pi / 6 / 0.58) ** (1 / 3)
    packed = grown_packing(np.full(300, 0.5), np.full(3, side), rng, growth_rate=0.1)
    assert o.solid_particles(packed, np.full(3, side), neighbours="cutoff", r_max=1.4).mean() < 0.05


def test_reference_tilings():
    assert len(o.REFERENCE_TILINGS) == 14 and len(o.DISTINCT_TILINGS) == 13
    for name in o.REFERENCE_TILINGS:
        pts, box = o.reference_tiling(name, edge=2.0)
        assert len(pts) >= 400
        assert np.allclose(o.nearest_distances(pts, box), 2.0)
    pts, box = o.reference_tiling("pythagorean", ratio=1.5, cells=(1, 1))
    assert len(pts) == 4 * 13 and np.allclose(box, 13 / 2)
    assert o.tiling_key("GTH") == "gyrated_truncated_hexagonal"
    assert o.tiling_key("kagome") == "3.6.3.6"
    with pytest.raises(ValueError, match="tiling"):
        o.reference_tiling("penrose")
    with pytest.raises(ValueError, match="rational"):
        o.reference_tiling("pythagorean", ratio=math.pi)


def test_nearest_tiling():
    """Each tiling is recovered from a copy rescaled, turned by a right angle and
    disordered by 2 % of the edge."""
    rng = np.random.default_rng(7)
    for name in o.DISTINCT_TILINGS:
        pts, box = o.reference_tiling(name)
        noisy = (pts + rng.normal(0.0, 0.02, pts.shape))[:, ::-1] * 1.7
        found = o.nearest_tiling(noisy, box[::-1] * 1.7)
        assert found["tiling"] == name
        assert next(iter(found["distances"])) == name


def test_descriptor_distance():
    a = np.zeros(175)  # BO (7 x 20) and VC (35)
    b = np.zeros(175)
    a[0], b[1] = 1.0, 1.0  # |psi_2| one bin apart
    assert o.descriptor_distance(a, b) == pytest.approx(0.05)
    assert o.descriptor_distance(a, b, metric="euclidean") == pytest.approx(math.sqrt(2))
    with pytest.raises(ValueError, match="hold"):
        o.descriptor_distance(a[:-1], b[:-1])
    with pytest.raises(ValueError, match="metric"):
        o.descriptor_distance(a, b, metric="cosine")


def test_correlation_ratio():
    y = np.array([[0.0], [0.2], [1.0], [1.2]])
    assert o.correlation_ratio(y, [0, 0, 1, 1]) == pytest.approx(1 - 0.04 / 1.04)
    assert o.correlation_ratio(y, [0, 1, 2, 3]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="one group"):
        o.correlation_ratio(y, [0, 1])
