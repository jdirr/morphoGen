"""Germs set off by a front that comes near them (`morphogen.models.triggered`, the option
`trigger` of `geodesic_voronoi`), against closed forms (conics, regular arrays, the longest
chains of Hammersley's process), brute force and published fractographs."""

import itertools
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.domain import Domain, Grid
from morphogen.models.base import model_from_config
from morphogen.models.triggered import PERCOLATION, FrontGerms, front_speed

INF = math.inf


def norm(v, p):
    v = np.abs(v)
    return v.max(-1) if math.isinf(p) else (v**p).sum(-1) ** (1.0 / p)


def poisson_like(n, lengths, seed):
    return np.random.default_rng(seed).random((n, len(lengths))) * np.asarray(lengths)


# -- births -------------------------------------------------------------------------------


@pytest.mark.parametrize(("dim", "p", "axis"), [(2, 2.0, 0), (3, 2.0, 2), (2, 1.0, 1),
                                                (3, INF, 0), (2, 3.0, 1)])  # fmt: skip
def test_births_from_a_plane_front(dim, p, axis):
    """The births are the largest solution of the equations of the rule, relaxed until nothing
    changes, and each parent gives its germ its birth."""
    rng = np.random.default_rng(1)
    x = rng.uniform(-3.0, 5.0, (80, dim))
    d = rng.uniform(0.0, 1.2, 80)
    out = FrontGerms.from_plane(x, d, start=-3.0, axis=axis, p=p)
    wait = np.maximum(norm(x[:, None] - x[None], p) - d[:, None], 0.0)  # (of j after k)
    first = np.maximum(x[:, axis] + 3.0 - d, 0.0)
    t = first.copy()
    for _ in range(200):
        t = np.minimum(first, np.min(t[None, :] + wait, axis=1))
    assert np.allclose(out.birth, t, atol=1e-12)
    alone = out.parent < 0
    assert 0 < np.count_nonzero(alone) < len(x)
    assert np.allclose(out.birth[alone], first[alone])
    other = np.flatnonzero(~alone)
    assert np.allclose(out.birth[other], (out.birth[None, :] + wait)[other, out.parent[other]])


def test_the_marks_are_conics():
    """Against the plane front, the parabola whose focus is the germ and whose apex lies at half
    its reach; against the front of the germ that set it off, a branch of hyperbola."""
    grid = Grid(Domain((8.0, 6.0, 1.0), periodic=False), (400, 300, 1))
    x, y = grid.center_points()[:, :2].T
    one = FrontGerms.from_plane([[3.0, 3.1]], 0.9)
    labels, times = one.zones(grid)
    dx, dy = x - 3.0, y - 3.1
    inside = (dy**2 < 0.9**2 + 2 * 0.9 * dx) & (dx > -0.45)
    assert np.array_equal(labels.reshape(-1) == 0, inside)
    assert np.allclose(times.reshape(-1), np.where(inside, np.hypot(dx, dy) + 2.1, x))
    # the second germ, a little aside, is reached by the front of the first one
    two = FrontGerms.from_plane([[2.0, 3.0], [4.0, 3.4]], [1.0, 0.6])
    assert two.parent.tolist() == [-1, 0]
    apart = math.hypot(2.0, 0.4)
    a = np.hypot(x - 2.0, y - 3.0) - np.hypot(x - 4.0, y - 3.4)
    labels = two.zones(grid)[0].reshape(-1)
    mine = labels == 1
    assert np.all(a[mine] > apart - 0.6 - 1e-12) and np.all(a[labels == 0] <= apart - 0.6 + 1e-12)
    # at half the reach from the germ towards its parent, the two fronts meet
    apex = np.array([4.0, 3.4]) - 0.3 / apart * np.array([2.0, 0.4])
    first = two.birth[0] + np.hypot(*(apex - [2.0, 3.0]))
    assert first == pytest.approx(two.birth[1] + 0.3, abs=1e-12)


# -- the steady regime --------------------------------------------------------------------


def test_the_speed_across_regular_arrays():
    """One germ a period gives its reach to the front; two staggered ones both, by a longer way,
    if this is the shorter one; nearer than their reach they give an infinite speed."""
    one = FrontGerms.steady([[0.3, 0.2]], 0.7, [2.0, 5.0])
    assert one.speed == pytest.approx(2.0 / 1.3, rel=1e-14)
    assert one.turns.tolist() == [1]
    for length, width, d in ((2.0, 1.0, 0.7), (2.0, 3.0, 0.7), (3.0, 1.5, 1.2)):
        two = FrontGerms.steady([[0.0, 0.0], [length / 2, width / 2]], d, [length, width])
        advance = min(length - d, math.hypot(length, width) - 2 * d)
        assert two.advance == pytest.approx(advance, rel=1e-14)
        assert len(two.chain) == (2 if advance < length - d else 1)
    assert FrontGerms.steady([[0.0, 0.0], [1.0, 0.0]], 1.01, [2.0, 9.0]).speed == INF
    with pytest.raises(ValueError, match="speed"):
        _ = FrontGerms.from_plane([[1.0, 1.0]], 0.5).speed


@pytest.mark.parametrize(("dim", "p", "axis", "n"), [(2, 2.0, 1, 14), (3, 2.0, 0, 14),
                                                     (2, 1.0, 0, 9), (2, INF, 0, 14),
                                                     (3, 3.0, 2, 6)])  # fmt: skip
def test_the_steady_regime_is_that_of_a_long_march(dim, p, axis, n):
    """A plane front followed germ by germ through 60 periods, the medium periodic across, against
    the eigenproblem of one period: the same time per period, the same births."""
    lengths = np.array([1.0, 1.3, 0.9])[:dim]
    germs = poisson_like(n, lengths, seed=5)
    reach = 0.45 * (np.prod(lengths) / n) ** (1 / dim) * np.linspace(0.3, 1.7, n)
    out = FrontGerms.steady(germs, reach, lengths, axis=axis, p=p)
    periods = 60
    x = np.concatenate([germs + k * lengths * (np.arange(dim) == axis) for k in range(periods)])
    d = np.tile(reach, periods)
    birth = np.maximum(x[:, axis] - d, 0.0)
    todo = np.ones(len(x), dtype=bool)
    for _ in range(len(x)):
        k = np.flatnonzero(todo)[np.argmin(birth[todo])]
        todo[k] = False
        v = x - x[k]
        for a in set(range(dim)) - {axis}:
            v[:, a] -= lengths[a] * np.round(v[:, a] / lengths[a])
        birth = np.minimum(birth, birth[k] + np.maximum(norm(v, p) - d, 0.0))
    birth = birth.reshape(periods, n)
    assert out.advance == pytest.approx((birth[50] - birth[38]).min() / 12, rel=1e-12)
    last = birth[50] - birth[50].min()
    assert np.allclose(out.birth, last, atol=1e-10)
    assert out.speed > 1.05


def test_the_eigenproblem_is_solved_among_all_the_germs():
    """The equation of the regime holds among all the germs and their images, although each keeps
    a few parents only; the chain that sets the pace closes on itself."""
    n, lengths = 400, np.array([30.0, 20.0])
    germs = poisson_like(n, lengths, seed=8)
    reach = np.random.default_rng(9).uniform(0.0, 0.8, n)
    out = FrontGerms.steady(germs, reach, lengths)
    best = np.full(n, INF)
    for m, q in itertools.product(range(-2, 3), (-1, 0, 1)):
        v = out.germs[:, None] - out.germs[None] + np.array([m, q]) * lengths
        t = out.birth[None, :] - m * out.advance + np.maximum(norm(v, 2.0) - reach[:, None], 0)
        best = np.minimum(best, t.min(axis=1))
    assert np.allclose(best, out.birth, atol=1e-9)
    assert set(out.parent[out.chain]) == set(out.chain)
    assert out.turns[out.chain].sum() == 1


@pytest.mark.parametrize("p", [2.0, 1.0, 3.0, INF])
def test_germs_set_off_from_very_near(p):
    """A front that sets the germs off from very near gains one reach a period (that of each germ
    in the cone of the one before for squares), and the parent of a germ aside is many periods
    behind it (the search among them once never ended): the births against those of all the images,
    their law ``~ √(2 d L)`` for circles, the cells."""
    lengths, scaled = np.array([1.0, 3.0]), []
    grid = Grid(Domain((*lengths, 1.0), periodic=True), (8, 24, 1))
    for germs in ([[0.5, 2.9], [0.1, 2.8], [0.3, 1.3]], [[0.1, 0.2], [0.5, 1.6], [0.7, 0.9]]):
        for reach in (1e-4, 1e-6, 1e-8, 1e-12):
            out = FrontGerms.steady(germs, reach, lengths, p=p)
            gain = (lengths[0] - out.advance) / reach
            assert gain == pytest.approx(1 if p < INF else len(out.chain), rel=1e-3)
            if reach < 1e-6:
                continue
            m = np.arange(-1, int(8 / math.sqrt(2 * reach)))[:, None, None]
            v = out.germs[:, None] - out.germs[None]
            v[..., 1] -= lengths[1] * np.round(v[..., 1] / lengths[1])
            v = v + np.stack([m, 0 * m], axis=-1)
            t = out.birth[None] - m * out.advance + np.maximum(norm(v, p) - reach, 0.0)
            assert np.allclose(t.min(axis=(0, 2)), out.birth, atol=1e-9)
        if p == 2.0:  # (without the places along the axis, which the front crosses in its time)
            late = [out.birth - out.germs[:, 0] for out in (
                FrontGerms.steady(germs, reach, lengths) for reach in (1e-7, 1e-9))]  # fmt: skip
            scaled = [np.ptp(v) for v in late]
            assert scaled[0] / scaled[1] == pytest.approx(10.0, rel=1e-3)
        labels, _ = FrontGerms.steady(germs, 1e-7, lengths, p=p).zones(grid)
        assert labels.min() >= 0
    with pytest.raises(ValueError, match="stays plane"):
        FrontGerms.steady(germs, 0.0, lengths, p=p)


def test_the_speed_of_square_fronts():
    """For the largest of the components a germ gives its whole reach to every germ met in the
    cone ``|dy| < dx`` of the last one: the front gains the longest chain of Hammersley's
    process, ``√(2θ)`` germs per unit length, and goes at ``1 / (1 - √(2θ) d)`` among few
    germs."""
    d = 0.003  # (one germ per unit area)
    excess = []
    for seed in range(6):
        lengths = np.array([80.0, 40.0])
        out = FrontGerms.steady(poisson_like(3200, lengths, seed), d, lengths, p=INF)
        excess.append(out.speed - 1.0)
    assert np.mean(excess) == pytest.approx(1.0 / (1.0 - math.sqrt(2.0) * d) - 1.0, rel=0.03)


@pytest.mark.parametrize("dim", [2, 3])
def test_the_dilute_law(dim):
    """Among few germs the best chains are the same in units of their steps: along the axis
    ``(2 d)^(-(D - 1) / (D + 1))``, across it ``(2 d)^(1 / (D + 1))``, so that the excess of speed
    goes as ``(θ d^D)^(2 / (D + 1))``, with a factor near 1.65 in the plane as in space."""
    unit = np.random.default_rng(2).random((900, dim))
    side = {2: 6.0, 3: 3.0}[dim]
    excess = []
    for d in (1e-3, 1e-4):
        along, across = (2 * d) ** (-(dim - 1) / (dim + 1)), (2 * d) ** (1 / (dim + 1))
        lengths = np.array([900 / side ** (dim - 1) * along] + [side * across] * (dim - 1))
        speed = FrontGerms.steady(unit * lengths, d, lengths).speed
        excess.append((speed - 1.0) / d ** (2 * dim / (dim + 1)))
    assert excess[0] == pytest.approx(excess[1], rel=0.01)
    assert excess[1] == pytest.approx(1.65, rel=0.1)


@pytest.mark.parametrize(("dim", "c"), [(2, 0.03), (2, 0.2), (2, 0.6), (3, 0.03), (3, 0.2)])
def test_the_law_of_the_speed(dim, c):
    lengths = np.array({2: [120.0, 30.0], 3: [40.0, 10.0, 10.0]}[dim])
    n, d = int(np.prod(lengths)), c ** (1.0 / dim)
    speeds = [FrontGerms.steady(poisson_like(n, lengths, seed), d, lengths).speed
              for seed in range(4)]  # fmt: skip
    assert np.mean(speeds) - 1 == pytest.approx(front_speed(1.0, d, dim) - 1, rel=0.08)
    assert front_speed(0.25, d * 4 ** (1 / dim), dim) == pytest.approx(front_speed(1.0, d, dim))


@pytest.mark.parametrize("dim", [2, 3])
def test_an_infinite_speed_at_the_percolation(dim):
    """Germs nearer to each other than their reach open together: their clusters cross the box
    above the density at which spheres of half this diameter percolate, and not below."""
    lengths = np.full(dim, {2: 50.0, 3: 14.0}[dim])
    germs = poisson_like(int(np.prod(lengths)), lengths, seed=3)
    for factor, crossed in ((0.75, False), (1.25, True)):
        d = (factor * PERCOLATION[dim]) ** (1.0 / dim)
        assert (FrontGerms.steady(germs, d, lengths).speed == INF) is crossed
        assert (front_speed(1.0, d, dim) == INF) is crossed
    assert front_speed(0.0, 1.0) == 1.0
    with pytest.raises(ValueError, match="dimension"):
        front_speed(1.0, 1.0, 1)
    with pytest.raises(ValueError, match="non-negative"):
        front_speed(1.0, -1.0)


def test_the_acceleration_of_fast_cracks():
    """Microcracks of PMMA (Guerra, Scheibert, Bonamy and Dalmas 2012): the speed of the crack
    over that of the microcracks, that the authors rebuilt from the marks of eight fractographs
    (read on their figure), from the density of the germs and their mean distance to the front
    at their birth, ``min(4.5 + θ, 50)`` µm for ``θ`` per mm²."""
    measured = {8.0: 1.02, 11.8: 1.03, 24.3: 1.15, 27.5: 1.17, 36.1: 1.40, 45.0: 1.67,
                52.5: 1.77, 64.6: 1.97}  # fmt: skip
    for density, speed in measured.items():
        reach = min(4.5 + density, 50.0) * 1e-3
        assert front_speed(density, reach) == pytest.approx(speed, rel=0.08)


# -- the cells ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "p", "axis", "periodic"),
    [
        (2, 2.0, 0, False),
        (2, 2.0, 1, True),
        (3, 2.0, 2, False),
        (3, 1.0, 0, True),
        (2, INF, 0, True),
        (3, 3.0, 1, True),
    ],
)
def test_the_cells_against_all_the_germs(dim, p, axis, periodic):  # fmt: skip
    size, corner = np.array([5.0, 4.0, 3.0]), np.array([-2.0, 7.0, 1.0])
    domain = Domain(tuple(size), origin=tuple(corner), periodic=periodic)
    grid = Grid(domain, (40, 37, 1 if dim == 2 else 21))
    rng = np.random.default_rng(3)
    x, d = rng.random((25, dim)) * size[:dim], rng.uniform(0.1, 0.6, 25)
    points = grid.center_points()[:, :dim] - corner[:dim]
    if periodic:
        out = FrontGerms.steady(x, d, size[:dim], axis=axis, p=p)
        t = np.full((len(points), 25), INF)
        ranges = [range(-3, 4) if a == axis else (-1, 0, 1) for a in range(dim)]
        for m in itertools.product(*ranges):
            image = x + np.array(m) * size[:dim]
            t = np.minimum(t, out.birth + m[axis] * out.advance + norm(points[:, None] - image, p))
        expected, first = np.argmin(t, axis=1), t.min(axis=1)
    else:
        out = FrontGerms.from_plane(x + corner[:dim], d, start=corner[axis], axis=axis, p=p)
        t = np.column_stack([out.birth + norm(points[:, None] - x, p), points[:, axis]])
        expected, first = np.argmin(t, axis=1), t.min(axis=1)
        expected[expected == 25] = -1
    labels, times = out.zones(grid)
    assert np.array_equal(labels.reshape(-1), expected)
    assert np.allclose(times.reshape(-1), first, atol=1e-12)


def test_the_cells_of_the_model():
    """The germs are those of the same model without the front; each one has a cell in a periodic
    box, of mean area ``1 / θ``, and the plane front one more in a box that is not periodic."""
    config = {"type": "geodesic_voronoi", "metric": "lp", "dimension": 2, "n_cells": 60,
              "trigger": {"type": "uniform", "low": 0.2, "high": 0.8}, "cell_size": 0.05,
              "phase_fractions": [0.3, 0.7]}  # fmt: skip
    model = model_from_config(config)
    domain = Domain((10.0, 6.0, 1.0))
    micro = model.generate(domain, seed=4)
    assert micro.shape == (200, 120, 1)
    births = np.array(micro.attributes["nucleation_times"])
    assert micro.cell_labels.max() + 1 == len(births) == micro.attributes["n_germs"] == 60
    assert births.min() == 0.0
    assert model.theory(domain)["mean_cell_area"] == pytest.approx(1.0)
    assert "front_speed" not in model.theory(domain)  # (a law of reach)
    germs = model._germs(np.random.default_rng(0), domain, domain)[:, :2]
    again = FrontGerms.steady(germs, 0.4, [10.0, 6.0])
    assert again.speed > 1.0
    assert 1.0 < micro.attributes["front_speed"] < 4.0
    assert micro.summary()["front_speed"] == micro.attributes["front_speed"]
    # the same medium cut elsewhere: a periodic one
    back = type(micro)._from_geometry(domain, micro._geometry())
    assert back.attributes == micro.attributes
    alone = model_from_config({**config, "trigger": 0.4})
    law = alone.theory(domain)["front_speed"]
    assert law == pytest.approx(front_speed(1.0, 0.4))
    window = alone.generate(Domain((40.0, 6.0, 1.0), periodic=False), seed=4)
    first = window.cell_labels[0].ravel()
    assert window.attributes["nucleation_times"][0] == 0.0
    assert np.mean(first == 0) > 0.8  # the plane front at the lower face
    assert window.attributes["n_germs"] > window.cell_labels.max()
    # it starts plane, and gathers speed
    assert 1.0 < window.attributes["front_speed"] < 1.1 * law


def test_an_axis_and_a_box_without_germs():
    config = {"type": "geodesic_voronoi", "metric": "lp", "intensity": 1.0, "trigger": 0.3,
              "cell_size": 0.25, "front": "z"}  # fmt: skip
    micro = model_from_config(config).generate(Domain((6.0, 5.0, 4.0), periodic=False), seed=1)
    lower, upper = micro.cell_labels[:, :, 0], micro.cell_labels[:, :, -1]
    assert np.mean(lower == 0) > 0.7 > np.mean(upper == 0)
    empty = {**config, "intensity": 1e-9}
    for periodic in (True, False):
        micro = model_from_config(empty).generate(mg.Domain.cube(2.0, periodic=periodic), seed=1)
        assert not np.any(micro.cell_labels)
        assert micro.attributes["front_speed"] == pytest.approx(1.0)


def test_the_window_of_the_germs():
    """A box that is not periodic: few voxels change germ when the window of the germs, wide as
    the quickest chains wander, is widened further."""
    model = model_from_config(
        {"type": "geodesic_voronoi", "metric": "lp", "intensity": 1.0, "trigger": 0.4,
         "dimension": 2, "cell_size": 0.1}
    )  # fmt: skip
    domain = Domain((20.0, 8.0, 1.0), periodic=False)
    window = model._front_window(domain, 0)
    assert window.lower[0] == 0.0 and window.upper[0] > 21.5
    grid = Grid(domain, (200, 80, 1))
    wide = 25.0
    changed = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        low, high = np.array([0.0, -wide]), np.array([28.0, 8.0 + wide])
        x = low + rng.random((rng.poisson(np.prod(high - low)), 2)) * (high - low)
        kept = np.flatnonzero(np.all((x > window.lower[:2]) & (x < window.upper[:2]), axis=1))
        whole = FrontGerms.from_plane(x, 0.4).zones(grid)[0]
        cut = FrontGerms.from_plane(x[kept], 0.4).zones(grid)[0]
        changed.append(np.mean(np.where(cut >= 0, kept[cut], -1) != whole))
    assert np.mean(changed) < 0.005


@pytest.mark.parametrize(("options", "message"), [
    ({"metric": "speed"}, "metric lp"),
    ({"delay": 1.0}, "delay"),
    ({"radius": 1.0}, "radius"),
    ({"front": "u"}, "front: one of x, y, z"),
    ({"front": "z", "dimension": 2}, "front: one of x, y"),
])  # fmt: skip
def test_options_of_the_model(options, message):
    config = {"type": "geodesic_voronoi", "metric": "lp", "intensity": 1.0, "trigger": 0.3}
    with pytest.raises(ValueError, match=message):
        model_from_config({**config, **options})


def test_errors_of_the_fronts():
    with pytest.raises(ValueError, match="two or three"):
        FrontGerms.from_plane([[1.0]], 0.1)
    with pytest.raises(ValueError, match="non-negative"):
        FrontGerms.from_plane([[1.0, 2.0]], -0.1)
    with pytest.raises(ValueError, match="axis"):
        FrontGerms.from_plane([[1.0, 2.0]], 0.1, axis=2)
    with pytest.raises(ValueError, match="p: 1 or more"):
        FrontGerms.steady([[1.0, 2.0]], 0.1, [3.0, 3.0], p=0.5)
    with pytest.raises(ValueError, match="at least one"):
        FrontGerms.steady(np.empty((0, 2)), 0.1, [3.0, 3.0])
    with pytest.raises(ValueError, match="2 positive periods"):
        FrontGerms.steady([[1.0, 2.0]], 0.1, [3.0, 0.0])
    with pytest.raises(ValueError, match="one voxel along z"):
        FrontGerms.from_plane([[1.0, 2.0]], 0.1).zones(Grid(Domain((3.0, 3.0, 3.0)), (4, 4, 4)))
