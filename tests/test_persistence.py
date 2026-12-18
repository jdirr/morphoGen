"""Persistent homology of images (morphogen.analysis.persistence): diagrams computed by
hand; the Betti numbers of every sublevel set against those of morphogen.analysis.topology
and its Euler characteristic against that of morphogen.analysis.morphology, in planes and
volumes, periodic or not; the Betti numbers of a hollow sphere, tori and the periodic box;
the signed distance of two balls, born at minus their radii and merged at half their gap,
and of a pore, filled at its radius; the stability of the bottleneck distance; the
landscapes, images and entropy of a diagram; the measure of the registry; GUDHI on the same
fields where it is installed."""

import json

import numpy as np
import pytest

from morphogen.analysis import measure
from morphogen.analysis.morphology import euler_characteristic
from morphogen.analysis.persistence import bottleneck, persistence, signed_distance, wasserstein
from morphogen.analysis.topology import betti_numbers
from morphogen.image import VoxelImage


def _ball(shape, centre, radius):
    grid = np.indices(shape).astype(float)
    return sum((g - c) ** 2 for g, c in zip(grid, centre, strict=True)) <= radius**2


def test_the_diagrams_of_a_line_by_hand():
    """Minima at 0, 0.5 and 1 between maxima 3 and 2: the component of 1 merges at 2 into
    that of 0.5, which merges at 3 into that of 0, which lives on; around a circle (the
    line periodic), the component of 0.5 joins that of 0 at once, and the last edge closes
    a loop at 3 that never dies."""
    f = np.array([[0.0, 3.0, 1.0, 2.0, 0.5]])
    line = persistence(f)
    assert line.dimension == 2
    assert line[0].tolist() == [[0.0, np.inf], [0.5, 3.0], [1.0, 2.0]]
    assert len(line[1]) == 0 and 2 not in line.diagrams
    circle = persistence(f, periodic=(False, True))
    assert circle[0].tolist() == [[0.0, np.inf], [1.0, 2.0]]
    assert circle[1].tolist() == [[3.0, np.inf]]
    assert line.betti(1.5).tolist() == [3, 0, 0] and circle.betti(3.0).tolist() == [1, 1, 0]


def _euler_plane(x: np.ndarray, periodic: bool) -> int:
    """vertices - edges + squares of the pixels of x, 4-connected (around the torus)."""
    if not periodic:
        x = np.pad(x, 1)
    right, down = np.roll(x, -1, 0), np.roll(x, -1, 1)
    edges = int((x & right).sum() + (x & down).sum())
    squares = int((x & right & down & np.roll(right, -1, 1)).sum())
    return int(x.sum()) - edges + squares


@pytest.mark.parametrize("shape", [(9, 7), (8, 7, 6)])
@pytest.mark.parametrize("periodic", [False, True])
def test_euler_characteristic_of_every_sublevel_set(shape, periodic):
    """The alternating sum of the Betti numbers of {f <= t} is its Euler characteristic, at
    every value of f; in a box, its Betti numbers are those of betti_numbers."""
    rng = np.random.default_rng(len(shape) + 2 * periodic)
    f = rng.integers(0, 7, size=shape).astype(float)
    p = persistence(f, periodic=periodic)
    for t in np.unique(f):
        x = f <= t
        if len(shape) == 2:
            chi = _euler_plane(x, periodic)
        else:
            chi = euler_characteristic(x.astype(np.uint8), 1, periodic=periodic)
        assert p.euler_curve([t])[0] == chi
        if len(shape) == 3 and not periodic:
            b = betti_numbers(x.astype(np.uint8), 1)
            assert p.betti(t).tolist() == [b.b0, b.b1, b.b2, 0]


def test_the_betti_numbers_of_known_shapes():
    """A hollow sphere (one cavity), a solid torus (one tunnel), a hollow torus (two tunnels
    and a cavity), the periodic box (the 3-torus: 1, 3, 3, 1), a slab periodic in its plane (a
    torus thickened: 1, 2, 1) and the periodic plane (1, 2, 1)."""
    n = 32
    c = (n / 2 - 0.5,) * 3
    shell = _ball((n,) * 3, c, 12) & ~_ball((n,) * 3, c, 8)
    i, j, k = np.indices((n,) * 3) - np.asarray(c)[:, None, None, None]
    ring = np.hypot(np.hypot(i, j) - 9.0, k)
    solid_torus, hollow_torus = ring <= 4.0, (ring <= 5.0) & (ring >= 2.5)
    for shape, betti in ((shell, [1, 0, 1]), (solid_torus, [1, 1, 0]), (hollow_torus, [1, 2, 1])):
        assert persistence(np.where(shape, 0.0, 1.0)).betti(0.0)[:3].tolist() == betti
    assert persistence(np.zeros((4, 5, 6)), periodic=True).betti(0.0).tolist() == [1, 3, 3, 1]
    slab = persistence(np.zeros((4, 5, 6)), periodic=(True, True, False))
    assert slab.betti(0.0).tolist() == [1, 2, 1, 0]
    assert persistence(np.zeros((5, 6)), periodic=True).betti(0.0).tolist() == [1, 2, 1]


def test_the_signed_distance_of_balls_and_a_pore():
    """Two balls of radius 6, 4 voxels apart: their components are born at about -6 and
    merge at half their gap, 2; a pore of radius 5 in a solid is filled at its radius."""
    shape = (40, 24, 24)
    two = _ball(shape, (11.5, 11.5, 11.5), 6.0) | _ball(shape, (27.5, 11.5, 11.5), 6.0)
    d = signed_distance(two.astype(np.uint8), 1)
    assert d[two].max() < 0 < d[~two].min()
    p = persistence(two.astype(np.uint8), phase=1)
    lasting = p[0][p[0][:, 1] - p[0][:, 0] > 1.0]  # the digital balls' small bumps left out
    assert len(lasting) == 2 and np.isinf(lasting[:, 1]).sum() == 1
    born, died = lasting[np.isfinite(lasting[:, 1])][0]
    # born at the centre, 3 sqrt(3) from the nearest voxel outside; the gap's middle at 2
    assert born == d.min() == pytest.approx(-3.0 * np.sqrt(3.0)) and died == 2.0
    solid = ~_ball((30,) * 3, (14.5,) * 3, 5.0)
    pore = persistence(VoxelImage(solid.astype(np.uint8), spacing=(0.5,) * 3), phase=1)
    cavities = pore.finite(2)
    (cavity,) = cavities[cavities[:, 1] - cavities[:, 0] > pore.voxel]
    assert cavity[1] == pytest.approx(0.5 * 5.0, abs=0.5 * 0.75)  # the radius, in units
    assert pore.volume == pytest.approx(15.0**3)


def test_the_bottleneck_distance_is_stable():
    """d_B(f, g) <= max |f - g| for every dimension (Cohen-Steiner, Edelsbrunner & Harer
    2007); W_p >= d_B; a diagram is at no distance from itself; by hand, a point against a
    point and against the diagonal."""
    rng = np.random.default_rng(3)
    f = rng.standard_normal((10, 9, 8))
    noise = 0.05 * rng.uniform(-1.0, 1.0, size=f.shape)
    a, b = persistence(f), persistence(f + noise)
    for k in range(3):
        d = bottleneck(a[k], b[k])
        assert d <= np.abs(noise).max() + 1e-12
        assert wasserstein(a[k], b[k], p=2) >= d - 1e-12
        assert bottleneck(a[k], a[k]) == 0.0 and wasserstein(a[k], a[k]) == 0.0
    assert bottleneck([[0.0, 4.0]], [[1.0, 3.0]]) == 1.0
    assert bottleneck([[0.0, 4.0]], np.zeros((0, 2))) == 2.0
    assert wasserstein([[0.0, 4.0], [1.0, 2.0]], [[0.0, 4.0]], p=1) == pytest.approx(0.5)
    assert bottleneck([[0.0, np.inf]], [[0.5, np.inf]]) == 0.5
    assert bottleneck([[0.0, np.inf]], np.zeros((0, 2))) == np.inf


def test_the_vectors_of_a_diagram():
    """A pair (0, 4) and two of (1, 2): the landscape's first tent peaks at 2 at t = 2;
    the Betti curve; the image holds the weights of the pairs; the entropy of equal
    lifetimes is the log of their number."""
    p = persistence(np.zeros((3, 3)))
    p.diagrams[1] = np.array([[0.0, 4.0], [1.0, 2.0], [1.0, 2.0]])
    lam = p.landscape(1, [1.0, 1.5, 2.0, 3.0], depth=3)
    assert lam[0].tolist() == [1.0, 1.5, 2.0, 1.0]
    assert lam[1].tolist() == [0.0, 0.5, 0.0, 0.0] and lam[2].tolist() == [0.0, 0.5, 0.0, 0.0]
    assert p.betti_curve(1, [0.5, 1.5, 3.0]).tolist() == [1, 3, 1]
    # weights: the lifetimes over the top of the range, 5 (4/5 and twice 1/5)
    image = p.image(1, births=(-2.0, 3.0), lifetimes=(0.0, 5.0), resolution=50, sigma=0.05)
    assert image.shape == (50, 50) and image.sum() == pytest.approx(0.8 + 2 * 0.2, rel=1e-6)
    p.diagrams[1] = np.array([[0.0, 1.0], [2.0, 3.0], [5.0, 6.0]])
    assert p.entropy(1) == pytest.approx(np.log(3.0))
    assert p.total_persistence(1, p=2) == 3.0
    back = json.loads(json.dumps(p.to_dict()))
    assert back["diagrams"]["0"] == [[0.0, None]] and back["dimension"] == 2


def test_the_measure_of_the_registry():
    """Eight balls of radius 4 on the corners of a cube of side 16, in a box of 64 voxels of
    2: as they dilate, seven components die at half their gap, 8 (born at minus the
    distance from a centre to the outside, 2 sqrt(11)); the twelve edges of the cube then
    close 12 - 8 + 1 = 5 loops, and its faces one cavity. A ball alone: nothing dies, the
    lifetimes of no pair dropped."""
    x = np.zeros((64, 64, 64), dtype=np.uint8)
    for c in np.ndindex(2, 2, 2):
        x[_ball(x.shape, [16 * i + 23.5 for i in c], 4.0)] = 1
    out = measure(VoxelImage(x, spacing=(2.0,) * 3), ["persistence"])
    volume = (2.0 * 64) ** 3
    counts = [out[f"persistence_density_{k}"] * volume for k in range(3)]
    assert counts == pytest.approx([7.0, 5.0, 1.0])
    life = 8.0 + 2.0 * np.sqrt(11.0)
    assert out["persistence_mean_0"] == pytest.approx(life)
    assert out["persistence_max_0"] == pytest.approx(life)
    assert out["persistence_entropy_0"] == pytest.approx(np.log(7.0))
    alone = np.zeros((24, 24, 24), dtype=np.uint8)
    alone[_ball(alone.shape, (11.5,) * 3, 5.0)] = 1
    one = measure(VoxelImage(alone), ["persistence"])
    assert one["persistence_density_0"] == 0.0 and "persistence_mean_0" not in one
    assert measure(VoxelImage(np.zeros((8, 8, 8), np.uint8)), ["persistence"]) == {}


def test_errors():
    with pytest.raises(ValueError, match="not finite"):
        persistence(np.array([[0.0, np.nan]]))
    with pytest.raises(ValueError, match="absent"):
        persistence(np.zeros((4, 4, 4), np.uint8), phase=1)
    with pytest.raises(ValueError, match="two or three"):
        persistence(np.zeros(5))


@pytest.mark.parametrize("seed", range(6))
def test_against_gudhi(seed):
    """The diagrams of GUDHI's cubical complexes built on the vertices (periodic too)."""
    gudhi = pytest.importorskip("gudhi")
    rng = np.random.default_rng(seed)
    ndim = 2 + seed % 2
    shape = tuple(rng.integers(3, 8, size=ndim))
    f = rng.integers(0, 5, size=shape).astype(float) if seed % 3 else rng.standard_normal(shape)
    periodic = [bool(x) for x in rng.integers(0, 2, size=ndim)]
    if any(periodic):
        cc = gudhi.PeriodicCubicalComplex(vertices=f, periodic_dimensions=periodic)
    else:
        cc = gudhi.CubicalComplex(vertices=f)
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
    ours = persistence(f, periodic=periodic)
    for k in range(ndim + 1):
        theirs = np.asarray(cc.persistence_intervals_in_dimension(k)).reshape(-1, 2)
        theirs = theirs[theirs[:, 1] > theirs[:, 0]]
        theirs = theirs[np.lexsort((theirs[:, 1], theirs[:, 0]))]
        assert np.array_equal(ours[k], theirs), k
