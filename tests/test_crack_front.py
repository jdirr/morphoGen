"""The front of a crack that crosses a plane of uneven toughness (morphogen.fracture.front) and
the size of the specimens that measure it (morphogen.fracture.front_size; theory.md §436, §437).

Exact references: homogeneous planes, layers across the path, bands along it (the mean toughness and
the shape of the front), the mean of the energy release rate along any front, a single wave to the
second order, the balance of the energy, the growth of a straight front in time, obstacles with
straight edges (Gao & Rice 1989). Independent algorithms: the relaxation of the front under a
constant load, and a bisection on this load; fronts of any shape (any_front.py); finite elements of
a beam split by a wavy front (split_beam.py). Published: the closed form of Demery, Lecomte & Rosso
(2014) for weak disorder, the roughness exponent of Rosso & Krauth (2002), the glass plates of
Patinet et al. (2013), the rows of discs of Fares (1989) and of Bower & Ortiz (1991).
"""

import csv
import math

import numpy as np
import pytest
from scipy import fft, integrate, optimize

from any_front import AnyFront, crossing
from morphogen.config import ConfigError, load_config
from morphogen.fracture import (
    CrackFrontProblem,
    effective_crack_energy,
    front_toughness,
    plate_kernel,
    specimen_stiffness,
    toughness_size,
    wide_front_toughness,
)
from morphogen.fracture.front import ROUND, STEP, crack_front_options, front_entry_names
from morphogen.fracture.front_size import EXPONENT, _law
from morphogen.homogenization import homogenize
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from split_beam import SplitBeam, grid


def discs(nx, n, diameter, contrast, seed=0, fraction=0.3):
    """Overlapping discs at random (a Boolean model) in a periodic map, ``contrast`` times as
    tough as the rest."""
    rng = np.random.default_rng(seed)
    count = rng.poisson(-math.log(1 - fraction) * nx * n / (math.pi * diameter**2 / 4))
    x, z = np.arange(nx)[:, None] + 0.5, np.arange(n)[None] + 0.5
    inside = np.zeros((nx, n), dtype=bool)
    for cx, cz in rng.random((count, 2)) * (nx, n):
        dx, dz = np.abs(x - cx), np.abs(z - cz)
        inside |= np.minimum(dx, nx - dx) ** 2 + np.minimum(dz, n - dz) ** 2 < diameter**2 / 4
    return np.where(inside, float(contrast), 1.0)


# --- exact solutions ----------------------------------------------------------------------


def test_homogeneous_planes_and_layers():
    front = CrackFrontProblem(np.full((16, 32), 3.0)).solve()
    assert front.toughness == pytest.approx(3.0, rel=1e-6)
    assert np.ptp(front.front()) <= 2 * front.step
    layers = np.ones((16, 32))
    layers[4:9] = 1.7
    problem = CrackFrontProblem(layers)
    assert problem.peak() == pytest.approx(1.7, rel=1e-5)  # they must all break
    assert CrackFrontProblem(layers, growth="y").peak() == pytest.approx(layers.mean(), rel=0.01)


@pytest.mark.parametrize("arm", [None, 6.0])
def test_a_wave_of_toughness_along_the_path(arm):
    """Bands along the path share the front: the mean toughness, and ``a_k = -gamma_k / (G |k|)``
    (over the stiffening of the front in a plate)."""
    n, wave = 64, 0.2
    k = 2 * math.pi / n
    gamma = np.tile(1 + wave * np.cos(k * (np.arange(n) + 0.5)), (8, 1))
    options = {} if arm is None else {"kernel": plate_kernel(arm)}
    front = CrackFrontProblem(gamma, **options).solve(step=1 / 128)
    assert front.toughness == pytest.approx(1.0, rel=2e-3)
    stiffer = 1.0 if arm is None else -float(plate_kernel(arm)(k)) / k
    shape = front.front() - front.front().mean()
    exact = -wave * np.cos(k * (np.arange(n) + 0.5)) / (k * stiffer)
    assert shape == pytest.approx(exact, abs=0.03 * wave / (k * stiffer) + 1 / 64)


def test_the_energy_release_rate_along_a_front():
    n = 128
    k = 2 * math.pi * 3 / n
    z = np.arange(n)
    problem = CrackFrontProblem(np.ones((4, n)))
    height = 0.4 / k
    wave = height * np.cos(k * z)
    first = 1 - 0.4 * np.cos(k * z)
    assert problem.release(wave) == pytest.approx(first, abs=1e-12)
    # the second order of a wave: K = 1 - e cos / 2 - e^2 sin^2 / 8 (Willis 2013), squared
    second = first + 0.25 * 0.4**2 * np.cos(2 * k * z)
    assert problem.release(wave, order=2) == pytest.approx(second, abs=1e-12)
    rough = np.random.default_rng(1).standard_normal(n).cumsum()
    rough -= np.linspace(0, rough[-1], n)
    smooth = fft.irfft(fft.rfft(rough) * (np.arange(n // 2 + 1) < 20), n)
    for order in (1, 2):  # the contour integral over a period
        assert problem.release(smooth, order=order).mean() == pytest.approx(1.0, abs=1e-12)


def test_directions_edges_and_units():
    gamma = discs(24, 32, 8, 2.0, seed=2)
    problem = CrackFrontProblem(gamma)
    assert CrackFrontProblem(gamma[::-1], growth="-x").peak() == problem.peak()
    assert CrackFrontProblem(gamma.T, growth="y").peak() == problem.peak()
    assert CrackFrontProblem(gamma.T[:, ::-1], growth="-y").peak() == problem.peak()
    assert CrackFrontProblem(5 * gamma, spacing=0.1).peak() == pytest.approx(5 * problem.peak())
    doubled = CrackFrontProblem(np.hstack([gamma, gamma[:, ::-1]]))
    alone = CrackFrontProblem(gamma, edges="mirror")
    assert alone.peak() == pytest.approx(doubled.peak(), rel=2e-3)


def test_rigid_fronts_and_independent_points():
    """A front too stiff to bow out needs the mean of the toughest row; one so soft that its points
    ignore each other, the mean over the points of the toughest pixel on the way of each, an upper
    bound for any front (``G (1 + J) <= gamma`` along a front held, and the mean of ``J`` is 0)."""
    for seed in (2, 4):
        gamma = discs(24, 32, 8, 2.0, seed=seed)
        rigid = CrackFrontProblem(gamma, spacing=(1.0, 0.05)).peak(step=1 / 512)
        assert rigid == pytest.approx(gamma.mean(axis=1).max(), rel=0.01)
        loose = CrackFrontProblem(gamma, spacing=(1.0, 1000.0)).peak(step=1 / 8)
        assert loose == pytest.approx(gamma.max(axis=0).mean(), rel=3e-3)
        assert gamma.mean() < CrackFrontProblem(gamma).peak() < gamma.max(axis=0).mean()


def test_the_growth_in_specimens():
    """The energy that a front needs is what the fracture spends, when the crack length is that
    of the compliance; a softer specimen releases more, and loses it in its jumps."""
    gamma = discs(48, 48, 8, 2.0, seed=5)
    problem = CrackFrontProblem(gamma)
    front = problem.solve(step=1 / 64)
    assert front.mean == pytest.approx(gamma.mean())
    stiff = front.growth(math.inf)
    assert stiff.toughness == pytest.approx(front.mean, rel=1e-6)
    assert stiff.loss < 1e-6
    # sum need d(a + <a J> / 2) = sum gamma da, exact as the steps vanish
    k = 2 * math.pi * fft.rfftfreq(48)
    steps = np.linspace(front.steady, len(front.needed), 400).astype(int)
    work = 0.0
    lengths = []
    for step in steps:
        a = front.front(step)
        lengths.append(a.mean() - 0.5 * (k * np.abs(fft.rfft(a - a.mean()) / 48) ** 2)[1:-1].sum()
                       * 2)  # fmt: skip
    sums = np.add.reduceat(front.needed.astype(float), steps[:-1])[: len(steps) - 1]
    work = (sums / np.diff(steps) * np.diff(lengths)).sum()
    assert work / 48 == pytest.approx(front.mean, rel=0.02)
    grown = [front.growth(s) for s in (0.0, 0.003, 0.03, 0.3, 3.0)]
    assert grown[0].toughness == pytest.approx(front.toughness, rel=2e-3)
    values = [g.toughness for g in grown]
    assert values == sorted(values, reverse=True) and values[-1] > 0.99 * front.mean
    losses, largest = [g.loss for g in grown], [g.largest() for g in grown]
    assert losses == sorted(losses, reverse=True) and losses[0] > 0.1 > 0.02 > losses[-1]
    assert losses == pytest.approx([1 - front.mean / v for v in values], abs=1e-6)
    assert largest == sorted(largest, reverse=True) and largest[0] > 40 > 1 > largest[-1]
    assert grown[1].driving.max() <= front.needed.max()
    assert np.all(grown[1].arrest <= grown[1].driving + 1e-6)
    measured = problem.measured([0.0, 0.003, 0.3, math.inf], step=1 / 64)
    assert measured == pytest.approx([values[0], values[1], values[3], stiff.toughness], rel=1e-9)
    middles, highest = front.resistance(50)
    assert len(middles) == len(highest) == 50 and highest.max() == front.needed.max()


def test_the_energies_of_a_strong_contrast():
    """What the front spends is the toughness of the plane, whatever its shape: with voids in the
    plane or places twenty times as tough, the loss once counted the needs at equal weights (46 %
    lost for 30 % with 30 % of voids, and a stiff machine measured 0.54 instead of the mean)."""
    rng = np.random.default_rng(0)
    share = (rng.random((8, 8)) < 0.3).repeat(4, 0).repeat(4, 1)
    for low, high in ((0.0, 1.0), (20.0, 1.0)):
        problem = CrackFrontProblem(np.where(share, low, high))
        front, mean = problem.solve(), problem.mean
        for stiffness in (0.0, 0.03, 1.0, 1e5, math.inf):
            grown = front.growth(stiffness)
            assert grown.toughness > (1 - 3e-3) * mean
            assert grown.loss == pytest.approx(max(1 - mean / grown.toughness, 0.0), abs=1e-6)
        assert problem.measured([1e5, math.inf]) == pytest.approx(mean, rel=5e-3)
        assert front.growth(math.inf).toughness == pytest.approx(mean, rel=1e-5)


def test_the_path_stops_once_it_repeats():
    """From the front that needs the most on, the path is periodic, in maps that are short along
    the growth too; the extrapolation of the steps."""
    for shape, contrast in (((16, 128), 3.0), ((64, 32), 2.0), ((8, 96), 2.0)):
        problem = CrackFrontProblem(discs(*shape, 8, contrast, seed=7))
        front = problem.solve(step=1 / 8)
        longer, _, periods = problem._path(8, 6)
        assert periods == 6 and 2 <= front.periods <= 6
        assert front.needed.max() == longer[0].max() == problem._largest(8)
        assert problem.peak(step=1 / 8) == front.toughness
    problem = CrackFrontProblem(discs(64, 64, 10, 2.0, seed=3))
    fine = problem.peak(step=1 / 256)
    assert problem.peak(step=1 / 32) == pytest.approx(fine, rel=0.006)
    raw = problem._largest(32) / fine - 1  # half a step in pixels, too low
    assert raw == pytest.approx(-0.5 / 32, abs=0.006)
    assert len(problem.solve().fronts(5)) == 5


def test_a_map_short_against_the_bend_of_the_front():
    """Bands along a growth of one pixel: the front bends for many periods of the map before its
    growth is steady, and needs the mean toughness, whatever the machine (the path once stopped
    after twelve periods, 26 % too low for these bands)."""
    bands = np.where(np.arange(256) < 77, 3.0, 1.0)[None]
    problem = CrackFrontProblem(bands)
    front = problem.solve()
    assert front.periods > 24 and front.toughness == problem.peak()
    assert front.toughness == pytest.approx(problem.mean, rel=3e-3)
    ends = front.front(front.steady), front.front(len(front.order))
    np.testing.assert_allclose(ends[1] - ends[0], 1.0, rtol=1e-12)
    tests = [0.0, 1e-9, 0.01, 1.0, math.inf]
    measured = problem.measured(tests)
    assert measured == pytest.approx(problem.mean, rel=3e-3)
    for stiffness, value in zip(tests, measured, strict=True):
        assert front.growth(stiffness).toughness == pytest.approx(value, rel=1e-6)
    # an image one voxel thick, across it: the option stiffness changed the toughness
    image = VoxelImage((np.arange(64) < 20).astype(int)[None, :, None], 1 / 64, periodic=True)
    for stiffness in ((), (0.0, 1.0)):
        front = front_toughness(image, {0: 1.0, 1: 3.0}, ["x"], stiffness=stiffness)["xz"]
        assert front.average == pytest.approx(1 + 2 * 20 / 64, rel=5e-3)
        assert front.measured == pytest.approx(front.average, rel=5e-3)


def test_a_map_crossed_once():
    gamma = discs(40, 32, 8, 2.0, seed=4)
    problem = CrackFrontProblem(gamma, periodic=False)
    front = problem.solve()
    assert front.periods == 1 and front.steady == 0
    assert front.front(len(front.order)).max() == pytest.approx(40.0)
    assert front.toughness <= CrackFrontProblem(gamma).peak() * 1.01  # (it meets every front)
    # what the specimens measure: a dead load the largest need, whatever the others asked for with
    # it, the stiffest the mean one, and any other its resistance curve, repeated
    tests = [0.0, 1e-9, 0.01, 0.1, 1.0, math.inf]
    measured = problem.measured(tests)
    assert measured[0] == problem.peak() == front.toughness
    assert measured[1] == pytest.approx(front.toughness, rel=1e-6)
    assert measured.tolist() == sorted(measured, reverse=True)
    for stiffness, value in zip(tests, measured, strict=True):
        grown = front.growth(stiffness)
        assert grown.toughness == pytest.approx(value, rel=1e-9)
        assert grown.position[0] == 0 and grown.driving[0] == front.needed[0]
        supplied = []
        for path, advance in ((np.array([front.needed, front.release]), front.step),
                              (front.coarse, 2 * front.step)):  # fmt: skip
            needed, release = path.astype(float)
            load = np.tile(needed, 3)
            if stiffness < math.inf:
                fall = stiffness * advance / front.points * np.arange(len(load))
                load = np.maximum.accumulate(load + fall) - fall
            # (each step for what it adds to the crack length of the compliance)
            weight = release / (release.sum() if stiffness < math.inf else len(release))
            supplied.append(load[-len(needed) :] @ weight)
        assert value == pytest.approx(2 * supplied[0] - supplied[1], rel=1e-9)


def test_a_plane_in_a_void():
    """A plane that lies in a void, or a strip of one: crossed for nothing, whatever the machine."""
    void = CrackFrontProblem(np.zeros((8, 48)))
    front = void.solve()
    assert void.peak() == front.toughness == void.mean == void.variation == 0.0
    assert front.growth(0.5).toughness == pytest.approx(0.0, abs=1e-12)
    assert front.growth(0.5).loss == 0.0
    assert void.measured([0.0, 1.0, math.inf]) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="void"):
        void.drive(1.0, duration=1.0)
    study = toughness_size([void] * 3, (1, 2, 3))
    assert study.limit == 0.0 and study.size(0.05) == 0.0
    image = balls(16)
    image.data[:, :, 6:10] = 2
    fronts = front_toughness(image, {0: 1.0, 1: 2.0, 2: 0.0}, ["z"], planes=4)
    assert (fronts["zx"].toughness > 0).tolist() == [True, False, True, True]
    options = {"toughness": 1.0, "normals": ["z", "x"], "planes": 1, "strips": [3, 4, 5]}
    materials = {0: Material(young=1.0, poisson=0.3), 1: Material(young=2.0, poisson=0.3),
                 2: Material(void=True)}  # fmt: skip
    res = homogenize(image, materials, properties=("crack_front",),
                     crack_front=options)["crack_front.periodic"]  # fmt: skip
    assert res["toughness_zx"] == res["limit_zx"] == res["width_zx"] == 0.0
    assert res["toughness_xy"] > 0 and res["anisotropy"] == math.inf
    # an infinite stiffness among those of the property (inf times no toughness failed)
    fronts = front_toughness(image, {0: 1.0, 1: 2.0, 2: 0.0}, ["z"], planes=4,
                             stiffness=(1.0, math.inf))["zx"]  # fmt: skip
    assert fronts.measured[1].tolist() == [0.0, 0.0] and fronts.mean[1] == 0.0
    assert fronts.measured[:, 1] == pytest.approx(fronts.mean, rel=1e-6)


def test_a_uniform_plane_of_any_toughness():
    """A toughness that is not exact in binary makes no contrast (it once asked for the finest
    steps, sixteen times too many)."""
    for toughness in (1.0, 0.1, 1 / 3, 1e-7):
        problem = CrackFrontProblem(np.full((32, 48), toughness))
        assert problem.variation == 0.0
        front = problem.solve()
        assert front.step == STEP and front.toughness == pytest.approx(toughness, rel=1e-6)


# --- an independent algorithm ----------------------------------------------------------------


def passes(gamma, load, order=1) -> bool:
    """Whether a front goes on under a constant load: its relaxation by explicit steps, over twice
    the period of the map or until it stops."""
    nx, n = gamma.shape
    problem, z = CrackFrontProblem(gamma), np.arange(n)
    front, dt = np.zeros(n), (0.25 if order == 1 else 0.15) / load
    while front.mean() < 2 * nx:
        for _ in range(50):
            excess = load * problem.release(front, order) - gamma[front.astype(int) % nx, z]
            front = np.minimum(front + dt * np.maximum(excess, 0), np.floor(front) + 1)
        if excess.max() < 1e-4:
            return False
    return True


@pytest.mark.parametrize(("seed", "contrast"), [(1, 1.5), (2, 2.0), (3, 3.0), (4, 2.0)])
def test_the_relaxation_of_a_front_under_a_constant_load(seed, contrast):
    gamma = discs(32, 32, 8, contrast, seed=seed)
    toughness = CrackFrontProblem(gamma).peak(step=1 / 64)
    assert passes(gamma, 1.006 * toughness) and not passes(gamma, 0.994 * toughness)


def test_the_second_order_barely_moves_the_toughness():
    """The mean of the energy release rate along the front is that of the straight one at every
    order: a front all of whose points are about to advance needs the mean toughness that it
    meets, and only its shape depends on the order. Here a row of discs, crossed at their widest
    section."""
    x = np.arange(32) - 15.5
    gamma = np.where(x[:, None] ** 2 + x[None] ** 2 < 10**2, 1.5, 1.0)
    toughness = CrackFrontProblem(gamma).peak(step=1 / 128)
    assert toughness == pytest.approx(1 + 0.5 * 20 / 32, rel=4e-3)
    assert passes(gamma, 1.01 * toughness, 2) and not passes(gamma, 0.99 * toughness, 2)


# --- wide fronts -------------------------------------------------------------------------------


# --- how tough the tough places can be ----------------------------------------------------


@pytest.mark.parametrize(("ratio", "gap"), [(2.0, 0.5), (3.0, 0.5), (2.0, 0.75)])
def test_the_obstacles_of_gao_and_rice(ratio, gap):
    """Rectangles tougher than the rest, in closed form (Gao & Rice 1989, eqs. 6 to 9 and 15), the
    first order written for K, whose changes are half those of G: here the map of K_c, and half the
    heights. Deep ones are crossed under the mean of K_c along the front, shallow ones break once
    the front has reached their rear."""
    n = 384
    half, limit = n // 2, 1 + (1 - gap) * (ratio - 1)
    between = np.abs(np.arange(n) + 0.5 - half) / half < gap

    def reach(load):
        """How far the front has gone along the sides of the rectangles, over half their period."""
        mu = math.pi * (ratio - load) / (2 * (ratio - 1))
        s = math.sin(math.pi * gap / 2) / math.sin(mu)

        def part(p):
            bend = math.cos(p) / math.sqrt(1 - (s * math.sin(p)) ** 2)
            return bend * math.log(math.sin(p + mu) / math.sin(p - mu))

        whole = integrate.quad(part, mu, math.pi / 2, limit=200)[0]
        return 4 / math.pi**2 * (ratio - 1) / load * s * whole

    def peak(depth):
        tough = np.where(between, 1.0, np.full((depth + half, n), ratio))
        tough[:2] = tough[2 + depth :] = 1.0
        return CrackFrontProblem(tough, spacing=(0.5, 1.0), periodic=False).peak()

    assert peak(n) == pytest.approx(limit, rel=1e-3)
    depth = round(0.6 * half * reach(limit - 1e-6))
    load = optimize.brentq(lambda v: reach(v) - depth / half, 1 + 1e-6, limit - 1e-6)
    assert load < 0.97 * limit
    assert peak(depth) == pytest.approx(load, rel=0.012)


def test_a_front_of_any_shape():
    """The reference itself: a wave, whose energy release rate leaves the second order as the cube
    of its slope, and the mean of this rate along the front, that of the straight one."""
    for slope in (0.2, 0.4, 1.2):
        front = AnyFront(64)
        for step in range(1, 17):
            goal = step / 16 * slope / (2 * math.pi) * np.cos(2 * math.pi * front.p.imag)
            front.advance((goal - front.p.real) * front.normals(front.p)[0].real)
        assert front.balance() == pytest.approx(1.0, abs=1e-3)
        if slope < 1:
            at = 2 * math.pi * front.p.imag
            second = 1 - slope * np.cos(at) + 0.25 * slope**2 * np.cos(2 * at)
            assert front.k**2 == pytest.approx(second, abs=0.3 * slope**3)


def on_a_map(inside, contrast, n=160):
    """The front of the first order on a period of the plane whose tough places are ``inside``."""
    x = (np.arange(n) + 0.5) / n
    return CrackFrontProblem(np.where(inside(x[:, None] + 1j * x), contrast, 1.0))


def row(width):
    """Discs in a row, ``width`` times their spacing in diameter (whole pixels of a map of 160)."""
    return lambda p: (p.real - 0.75 * width) ** 2 + (p.imag % 1.0 - 0.5) ** 2 < width**2 / 4


@pytest.mark.parametrize(("width", "ratio", "published"), [(0.3, 1.77, 1.281), (0.3, 2.4, 1.53)])
def test_discs_that_the_front_breaks(width, ratio, published):
    """Discs whose K_c is ``ratio`` times that of the rest: the load (K) that a front of any shape
    needs, against Bower & Ortiz (1991; the first, of a front that goes through all the discs at
    once, exact), and the first order, 2.5 % too high at most (G) for discs six times as tough."""
    needed = crossing(row(width), ratio**2, 1.5 * width)[0][:, 1].max()
    assert math.sqrt(needed) == pytest.approx(published, rel=0.01)
    line = 1 + width * (ratio**2 - 1)  # the mean of G along the widest line of the discs
    assert on_a_map(row(width), ratio**2).peak() == pytest.approx(line, rel=0.01)
    assert -0.01 < line / needed - 1 < 0.03


@pytest.mark.parametrize(("width", "published"), [(0.2, 1.43), (0.3, 1.68), (0.5, 2.35)])
def test_discs_that_the_front_goes_round(width, published):
    """Unbreakable discs do not stop a front of any shape: the load (K) of Bower & Ortiz (1991) and,
    for the last, of Fares (1989). The first order, which breaks them all, reaches it for discs 7 to
    11 times as tough as the rest and has no limit."""
    needed = crossing(row(width), 1e4, 1.5 * width)[0][:, 1].max()
    assert math.sqrt(needed) == pytest.approx(published, rel=0.05)
    contrast = 1 + (needed - 1) / width
    assert 0.8 * ROUND < contrast < 1.4 * ROUND
    assert on_a_map(row(width), contrast).peak() == pytest.approx(needed, rel=0.01)
    assert on_a_map(row(width), 4 * contrast).peak() > 2.5 * needed


def pattern(name, p):
    """30 % of tough places in a period of 1: discs in rows or staggered, isosceles triangles."""
    x, z = p.real % 1.0, p.imag % 1.0
    if name == "rows":
        return (x - 0.5) ** 2 + (z - 0.5) ** 2 < 0.3 / math.pi
    if name == "staggered":
        near = (x - 0.25) ** 2 + (z - 0.25) ** 2, (x - 0.75) ** 2 + (z - 0.75) ** 2
        return np.minimum(*near) < 0.15 / math.pi
    side = math.sqrt(0.6)
    ahead = 0.5 + (x - 0.5) / side * (1 if name == "point first" else -1)
    return (ahead > 0) & (ahead < 1) & (np.abs(z - 0.5) < 0.5 * side * ahead)


@pytest.mark.parametrize(("name", "error"), [
    ("rows", 0.01), ("staggered", 0.01), ("point first", 0.01), ("base first", 0.035),
])  # fmt: skip
def test_the_patterns_by_a_front_of_any_shape(name, error):
    """Three times as tough as the rest, they need the same of the front of the first order and of
    one of any shape, over the mean toughness of the plane."""

    def inside(p):
        return pattern(name, p)

    path, _ = crossing(inside, 3.0, 1.0, n=48, blur=0.3, start=0.02)
    first = on_a_map(inside, 3.0, n=128)
    assert path[:, 1].max() / 1.6 == pytest.approx(first.peak() / first.mean, rel=error)


@pytest.mark.slow
def test_weak_disorder():
    """The closed form of Demery et al. (2014) for independent rails, the toughness interpolated
    between normal values one unit apart along them: an excess of ``2 log 2 / pi sigma^2``. The
    front of finite width needs more, as ``W^-0.61``."""
    sigma, fine, excess = 0.3, 8, {}
    for n, draws in ((128, 24), (512, 10)):
        found = []
        for seed in range(draws):
            values = np.random.default_rng([n, seed]).standard_normal((32, n))
            u = (np.arange(32 * fine) + 0.5) / fine
            i, share = np.floor(u).astype(int), (u % 1)[:, None]
            gamma = 1 + sigma * ((1 - share) * values[i] + share * values[(i + 1) % 32])
            gamma = np.maximum(gamma, 0.02)
            peak = CrackFrontProblem(gamma, spacing=(1 / fine, 1.0)).peak(step=1 / 4)
            found.append((peak / gamma.mean() - 1) / sigma**2)
        excess[n] = np.mean(found)
    share = 4.0**-EXPONENT
    limit = (excess[512] - share * excess[128]) / (1 - share)
    assert limit == pytest.approx(2 * math.log(2) / math.pi, rel=0.2)
    assert wide_front_toughness(2.0, 0.1) == pytest.approx(2.02)


@pytest.mark.slow
def test_the_roughness_of_the_front():
    """The width of a front grows with its length to the power 0.39 (Rosso & Krauth 2002)."""
    n, spectra = 512, []
    for seed in range(4):
        gamma = 1 + 0.3 * np.random.default_rng(seed).standard_normal((128, n))
        front = CrackFrontProblem(np.maximum(gamma, 0.05)).solve(step=1 / 4)
        steps = np.linspace(front.steady, len(front.order) - 1, 40).astype(int)
        spectra += [np.abs(fft.rfft(front.front(s))) ** 2 for s in steps]
    power, q = np.mean(spectra, axis=0), np.arange(n // 2 + 1)
    low = (q >= 2) & (q <= 32)  # S(q) ~ q^-(1 + 2 zeta)
    slope = np.polyfit(np.log(q[low]), np.log(power[low]), 1)[0]
    assert (-slope - 1) / 2 == pytest.approx(0.39, abs=0.06)


def test_the_front_between_two_arms():
    """``plate_kernel`` against the factors of Wiener and Hopf by quadrature, for the stiffness of
    a layer solved here from its stress function; its limits; the finite elements of Legrand et al.
    (2011), within 1 % (2 % for the last), and the formula that they fit to them, within 4 %."""

    def layer(h):
        """The traction over the opening of the crack, over that of a thick body, for a wave of the
        number 1: the stress function ``cosh y + b (y cosh y - sinh y) + d y sinh y``, without
        traction on the free side ``y = h``, whose third derivative at 0 is ``2 b``."""
        if h < 0.01:  # an arm that bends
            return h**3 / 6
        c, s = math.cosh(h), math.sinh(h)
        return 1 / np.linalg.solve([[h * c - s, h * s], [h * s, s + h * c]], [-c, -s])[0]

    def waves(log_t, kh):
        t = math.exp(log_t)
        return t * math.log(layer(min(math.hypot(t, kh), 20.0)) / layer(min(t, 20.0)))

    kernel = plate_kernel(0.5)
    for kh in (0.1, 1.0, 5.0, 30.0):
        integral = sum(integrate.quad(waves, a, a + 2, (kh,), epsabs=1e-9)[0]
                       for a in range(-14, 4, 2))  # fmt: skip
        assert -kernel(kh / 0.5) == pytest.approx((kh + 2 / math.pi * integral) / 0.5, rel=1e-3)
    k = np.geomspace(1e-3, 1e3, 40)
    fit = k * (1 + 3 / (1 + (0.5 * k) ** (4 / 3) / 3))
    assert fit == pytest.approx(-kernel(k), rel=0.04)
    k = 4 * math.pi * np.array([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 16, 32])
    elements = [1.877, 1.774, 1.572, 1.116, 0.816, 0.657, 0.563, 0.532, 0.521, 0.519]  # (fig. 9)
    assert -kernel(k) / (2 * k) == pytest.approx(elements, rel=0.02)
    assert kernel(np.array([0.0, -2.0]))[0] == 0 and kernel(-2.0) == kernel(2.0)
    assert kernel(1e-4) == pytest.approx(-4e-4, rel=1e-3)
    assert kernel(1e4) + 1e4 == pytest.approx(-4.043 / 0.5, rel=1e-3)


@pytest.mark.parametrize("kh", [1.0, 5.0])
def test_finite_elements_of_a_front_between_two_arms(kh):
    """A wavy front, its wavelength 2 and its height 0.1, in a slice of a beam split in two arms
    (split_beam.py): what it takes off the deflection for the same area gives its response, that of
    ``plate_kernel`` within 4 %."""
    k, h, step = math.pi, kh / math.pi, 1 / 16
    near, most = np.arange(-4, 5) * step, 0.6 * h + 0.2
    x = np.r_[grid(near[0], -max(8 * h, 2), step, most=most)[::-1], near,
              grid(near[-1], max(6 * h, 2.4), step, most=most)]  # fmt: skip
    z = np.arange(17) * step
    beam = SplitBeam(x, np.r_[0, grid(0, h, min(step, h / 6), most=h / 4)], z, wall=True)
    passed = x[:, None] < 0.1 * np.cos(k * z)
    area, wavy = beam.open(passed)
    straight = [beam.open(np.repeat(x[:, None] < a * step, 17, axis=1)) for a in (-0.5, 0.5, 1.5)]
    areas, deflections = np.transpose(straight)
    second, slope, same = np.polyfit(areas - area, deflections, 2)
    across = beam.area[0] / beam.area[0].sum()
    front = (beam.area * passed).sum(axis=0) / across  # (the steps of the nodes)
    spread = across @ (front - across @ front) ** 2
    # G, the slope of the deflection, grows with the length of the crack under a given force
    response = (2 * (wavy - same) / spread - 2 * second) / slope
    assert response == pytest.approx(float(plate_kernel(h)(k)), rel=0.04)


def test_published_strips_on_glass_plates():
    """Patinet et al. (2013): strips on the path of a crack between two glass plates of 0.7 mm,
    thin against their width. The front that they measured, read with the kernel of the plates,
    gives the energies of the strips (J/m2) within some 8 % of their finite elements, against 37 %
    for a thick body (whose values and those of a thin plate, published, give the shape of the
    front)."""
    arm, length = 0.7, 25.0  # mm: the arms, the crack
    samples = (  # the widths of the plate and of the strip (mm), its energy by three models
        (38, 2.82, 0.35, 0.46, 0.32),
        (40, 3.2, 1.57, 1.13, 1.52),
        (49, 3.87, 1.86, 1.16, 1.75),
        (29.5, 3.2, 4.63, 2.23, 4.09),
    )

    def thin(k):  # a thin plate, for a crack of this length: -4 |k| when it is long
        x = 2 * k * length
        fade = 2 * x * np.exp(-x) / (1 + np.exp(-2 * x))
        return -2 / length * (x - np.tanh(x)) / (np.tanh(x) - fade)

    kernels = (thin, lambda k: -k - 4 / length, lambda k: thin(k) + 4 * k + plate_kernel(arm)(k))
    errors = []
    for width, strip, elements, body, plate in samples:
        n = 2048
        z = (np.arange(n) + 0.5) / n * width - width / 2
        k = 2 * math.pi * fft.rfftfreq(n, width / n)[1:]
        hat = fft.rfft(np.where(np.abs(z) < strip / 2, 1.0, -strip / (width - strip)))[1:]
        shapes = [fft.irfft(np.r_[0, hat / kernel(k)], n) for kernel in kernels]
        # the contrast that fits a front of the shape of the thin plate, over that of this plate
        share = [shape @ shapes[0] / (shape @ shape) for shape in shapes]
        mean = (body - share[1] * plate) / (1 - share[1])  # (that of the whole front)
        ours = mean + (plate - mean) * share[2]
        errors.append([abs(value / elements - 1) for value in (ours, body)])
    ours, body = np.mean(errors, axis=0)
    assert ours < 0.09 and body > 4 * ours


# --- in time -------------------------------------------------------------------------------------


def test_a_straight_front_in_time():
    """``da/dt = M (rate t - G' a)``: ``a = rate / G' (t - tau (1 - exp(-t / tau)))``."""
    problem = CrackFrontProblem(np.full((8, 16), 2.0))
    rate, stiffness, mobility = 0.05, 0.4, 2.5
    motion = problem.drive(rate, stiffness, duration=8.0, mobility=mobility, samples=50)
    tau = 1 / (mobility * stiffness)
    exact = rate / stiffness * (motion.time - tau * (1 - np.exp(-motion.time / tau)))
    assert motion.position == pytest.approx(exact, abs=2e-3)
    assert motion.driving == pytest.approx(2.0 + rate * motion.time - stiffness * exact, abs=1e-3)


def test_smooth_and_jerky_growth():
    """A slow load follows the path of the quasi-static growth; a fast one smooths it (Bares et
    al. 2013)."""
    problem = CrackFrontProblem(discs(64, 64, 10, 2.0, seed=3))
    front = problem.solve()
    slow, grown = problem.drive(1e-4, 0.05, advance=100), front.growth(0.05)
    assert slow.highest == pytest.approx(grown.driving.max(), rel=0.03)
    place = np.linspace(36, 100, 5000)[:-1]  # a period
    load = np.interp(place, slow.position, slow.driving).mean()
    assert load == pytest.approx(grown.toughness, rel=0.02)
    fast = problem.drive(0.1, 0.05, advance=60)
    assert fast.highest > 1.2 * slow.highest
    noise = 1 + 0.25 * np.random.default_rng(1).standard_normal((64, 64))
    noisy = CrackFrontProblem(np.maximum(noise, 0.05))
    pulses, smooth = (noisy.drive(rate, 2.6e-3, advance=50) for rate in (1e-5, 1e-3))
    assert pulses.quiet() > 0.5 and smooth.quiet() == 0.0
    held = noisy.drive(1e-3, 1.0, duration=1.0, start=0.2)
    assert held.rest > 0.9 and held.position[-1] < 0.1
    still = problem.drive(0.1, 0.0, duration=1.0, start=0.2)  # (the load rises until the end)
    assert still.position[-1] == 0 and still.highest == pytest.approx(0.3, rel=1e-9)


# --- the size of the specimens ------------------------------------------------------------------


def test_the_stiffness_of_specimens():
    assert specimen_stiffness(lambda a: 8 * a**3, 5.0) == pytest.approx(4 / 5, rel=1e-4)  # (DCB)
    assert specimen_stiffness(lambda a: 8 * a**3, 5.0, 1e9) == pytest.approx(-2 / 5, rel=1e-4)

    def compact(x):  # the compliance of a compact specimen, E' B C (Saxena & Hudak 1978)
        shape = np.polynomial.Polynomial([2.163, 12.219, -20.065, -0.9925, 20.609, -9.9314])
        return ((1 + x) / (1 - x)) ** 2 * float(shape(x))

    assert specimen_stiffness(compact, 0.5) == pytest.approx(3.89, abs=0.01)


def test_the_law_of_the_size_effect():
    """The fit finds the limit of exact data, whatever is added to the narrowest specimens."""
    width = 2.0 ** np.arange(3, 9)
    tests, count = np.array([0.0, 1.0]), np.full(6, 40)
    exact = 1.2 + np.array([2.0, -0.3]) * width[:, None] ** -EXPONENT
    scatter = np.stack([0.3 * width**-0.61, 0.1 * width**-0.415], axis=1)
    limit, error, amplitude, spread, used = _law(width, count, exact, scatter, tests, EXPONENT)
    assert limit == pytest.approx(1.2, rel=1e-9) and amplitude == pytest.approx([2.0, -0.3])
    assert used.all() and 0 < error < 0.02
    assert spread == pytest.approx(np.array([[0.09, 1.22], [0.01, 0.83]]))
    exact[:2] += 0.4
    limit, _, _, _, used = _law(width, count, exact, scatter, tests, EXPONENT)
    assert limit == pytest.approx(1.2, rel=1e-9) and used.tolist() == [False] * 2 + [True] * 4


def test_the_size_of_the_specimens():
    planes = [CrackFrontProblem(discs(128, 128, 8, 2.0, seed=s)) for s in range(6)]
    study = toughness_size(planes, stiffness=(0.0, 1.0, 3.0), step=1 / 16)
    assert study.width.tolist() == [16, 32, 64, 128] and study.count.tolist() == [48, 24, 12, 6]
    assert study.growth == 128.0
    # soft specimens from above, stiff ones from below, to one limit
    assert study.amplitude[0] > 0 > study.amplitude[2]
    assert study.limit == pytest.approx(1.10 * study.mean, abs=0.03 * study.mean)
    assert 0.3 < study.unbiased() < 1.5
    soft, middle = study.size(0.05), study.size(0.05, stiffness=1.0)
    assert soft > 4 * middle
    for width, stiffness in ((soft, 0.0), (middle, 1.0)):
        assert study.error(width, stiffness) == pytest.approx(0.05, rel=1e-6)
    assert study.size(0.05, specimens=5) < soft
    assert study.specimens(32, 0.05) == math.inf
    needed = study.specimens(32, 0.03, stiffness=1.0)
    assert study.error(32, 1.0, needed) <= 0.03 * (1 + 1e-9) < study.error(32, 1.0, needed - 1)
    assert len(study.rows()) == 12 and study.to_dict()["limit"] == study.limit
    with pytest.raises(ValueError, match="one of those of the study"):
        study.size(0.05, stiffness=0.5)
    plain = toughness_size(CrackFrontProblem(np.ones((8, 64))), (4, 8, 16))
    assert plain.limit == pytest.approx(1.0, rel=3e-5) and plain.unbiased() is None
    strips = planes[0].strips(5)
    assert [s.shape for s in strips] == [(128, 25)] * 5 and strips[0].edges == "mirror"
    assert np.array_equal(strips[3].toughness, planes[0].toughness[:, 75:100])


# --- images and the property of the homogenization ----------------------------------------------


def balls(n=24, count=6, radius=0.22, seed=0, periodic=True):
    rng = np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / n
    data = np.zeros((n, n, n), dtype=np.int32)
    for c in rng.random((count, 3)):
        d = [np.abs(x - v) for v in c]
        d = [np.minimum(v, 1 - v) ** 2 for v in d]
        data[d[0][:, None, None] + d[1][None, :, None] + d[2][None, None] < radius**2] = 1
    return VoxelImage(data, 1.0 / n, periodic=periodic)


def test_the_planes_of_an_image():
    image = balls()
    fronts = front_toughness(image, {0: 1.0, 1: 2.0}, planes=4, backwards=True, stiffness=[1.0])
    ways = ["xy", "xy_back", "xz", "xz_back", "yx", "yx_back", "yz", "yz_back", "zx", "zx_back",
            "zy", "zy_back"]  # fmt: skip
    assert list(fronts) == ways
    front = fronts["yz_back"]
    assert (front.normal, front.growth, front.planes.tolist()) == ("y", "-z", [3, 9, 15, 21])
    gamma = np.where(image.data[:, 9] == 1, 2.0, 1.0)  # x, z
    alone = CrackFrontProblem(gamma, spacing=1 / 24, growth="-y")
    assert front.toughness[1] == pytest.approx(alone.peak(), rel=1e-12)
    assert front.mean[1] == pytest.approx(gamma.mean())
    assert front.measured[1] == pytest.approx(alone.measured(gamma.mean()), rel=1e-12)
    assert front.least == front.toughness.min() <= front.average
    # the least energy is below, whatever the plane; the front held in a plane, above its mean
    least = effective_crack_energy(image, {0: 1.0, 1: 2.0}, ["y"], tol=0.01)["y"].energy
    assert np.all(least < front.toughness) and np.all(front.toughness > front.mean * 0.999)
    by_phase = {0: 1.0, 1: 2.0}
    problem = CrackFrontProblem.from_image(image, by_phase, normal="y", growth="-z", index=9)
    assert problem.peak() == front.toughness[1] and problem.growth == "-z"
    open_ended = CrackFrontProblem.from_image(balls(periodic=False), 1.0)
    assert not open_ended.periodic and open_ended.edges == "mirror"


def test_places_too_tough_for_a_front(caplog):
    """It goes round them: a warning; not where they are the rest itself, in a solid with voids or
    with weak interfaces."""
    image = balls()
    for tough, options, told in (({0: 1.0, 1: 7.0}, {}, 0), ({0: 1.0, 1: 20.0}, {}, 1),
                                 ({0: 1.0, 1: 0.0}, {}, 0),
                                 ({0: 1.0, 1: 1.0}, {"interfaces": 0.05}, 0),
                                 ({0: 1.0, 1: (1.0, 1.0, 20.0)}, {}, 1)):  # fmt: skip
        caplog.clear()
        front_toughness(image, tough, ("z",), planes=1, **options)
        assert sum("goes round" in r.getMessage() for r in caplog.records) == told
    caplog.clear()  # (tough for the cracks normal to z alone)
    front_toughness(image, {0: 1.0, 1: (1.0, 1.0, 20.0)}, ("x",), planes=1)
    assert not caplog.records


def test_cleavage_and_interfaces():
    """The toughness of a crystal for a crack normal to n is ``|G n|``; that of an interface is
    on the voxels at its sides."""
    data = np.zeros((8, 16, 16), dtype=np.int32)
    data[:, :, 8:] = 1
    image = VoxelImage(data, 1.0, periodic=True)
    by_phase = {0: [1.0, 2.0, 4.0], 1: 1.0}
    for normal, expected in (("x", 1.0), ("y", 1.5)):
        problem = CrackFrontProblem.from_image(image, by_phase, normal=normal, growth="z")
        assert problem.mean == pytest.approx(expected)
    weak = CrackFrontProblem.from_image(image, 1.0, normal="x", growth="y",
                                        interfaces={"phases": 0.5})  # fmt: skip
    assert np.count_nonzero(weak.toughness == 0.5) == 4 * 16  # two interfaces, two voxels each
    assert weak.peak(step=1 / 128) == pytest.approx(weak.mean, rel=5e-3)
    # the opposite faces of an image that does not repeat do not touch
    single = VoxelImage(data, 1.0, periodic=False)
    for body, places in ((image, [0, 7, 8, 15]), (single, [7, 8])):
        cracks = {"normal": "x", "growth": "y"}
        weak = CrackFrontProblem.from_image(body, 1.0, interfaces=0.5, **cracks)
        assert np.flatnonzero(weak.toughness[0] == 0.5).tolist() == places
        weak = CrackFrontProblem.from_image(body.with_data(0 * data), 1.0, grains=data,
                                            interfaces={"grains": 0.5}, **cracks)  # fmt: skip
        assert np.flatnonzero(weak.toughness[0] == 0.5).tolist() == places


def test_the_property_of_the_homogenization():
    image = balls(16)
    materials = {0: Material(young=1.0, poisson=0.3), 1: Material(void=True)}
    options = {"toughness": 2.0, "normals": ["z", "x"], "planes": 3, "stiffness": 1.0}
    out = homogenize(image, materials, properties=("crack_front",), crack_front=options)
    res = out["crack_front.periodic"]
    alone = front_toughness(image, {0: 2.0, 1: 0.0}, ["z", "x"], planes=3, stiffness=[1.0])
    assert list(res["planes"]) == list(alone) == ["zx", "zy", "xy", "xz"]
    assert res["toughness_zy"] == pytest.approx(alone["zy"].average, rel=1e-12)
    assert res["least_xz"] == pytest.approx(alone["xz"].least, rel=1e-12)
    assert res["measured_xz"] == pytest.approx(alone["xz"].measured.mean(), rel=1e-12)
    averages = [front.average for front in alone.values()]
    assert res["toughness"] == pytest.approx(np.mean(averages))
    assert res["anisotropy"] == pytest.approx(max(averages) / min(averages))
    names = [n for n, v in res.items() if isinstance(v, float)]
    assert sorted(names) == sorted(front_entry_names(options))
    strips = {**options, "normals": "z", "strips": [1, 2, 4], "error": 0.1}
    res = homogenize(image, materials, properties=("crack_front",),
                     crack_front=strips)["crack_front.periodic"]  # fmt: skip
    study = res["specimens"]["zx"]
    assert study.width == pytest.approx([0.25, 0.5, 1.0]) and res["limit_zx"] == study.limit
    assert res["width_zx"] == study.size(0.1, stiffness=1.0)
    names = [n for n, v in res.items() if isinstance(v, float)]
    assert sorted(names) == sorted(front_entry_names(strips))
    assert crack_front_options({"toughness": 1.0, "arm": 2.0})["front"]["kernel"](0.0) == 0.0
    # an image one voxel thick: the planes whose front has the pixels for the strips
    thin = image.with_data(image.data[:, :, :1])
    strips = {"toughness": 2.0, "strips": [1, 2, 4], "planes": 3}
    with pytest.raises(ValueError, match=r"fronts of xy, yx in this image: .*normals"):
        homogenize(thin, materials, properties=("crack_front",), crack_front=strips)
    strips |= {"normals": "z", "strips": [3, 4, 5]}
    res = homogenize(thin, materials, properties=("crack_front",), crack_front=strips)
    assert res["crack_front.periodic"]["width_zx"] >= 0


@pytest.mark.parametrize(("options", "message"), [
    (None, "toughness"), ({"toughness": 1.0, "axes": "x"}, "unknown"),
    ({"toughness": 1.0, "normals": ["w"]}, "normals"), ({"toughness": 1.0, "planes": 0}, "planes"),
    ({"toughness": 1.0, "stiffness": -1}, "stiffness"), ({"toughness": 1.0, "arm": 0}, "arm"),
    ({"toughness": 1.0, "step": 1}, "step"), ({"toughness": 1.0, "strips": [1, 2]}, "strips"),
    ({"toughness": 1.0, "error": 0.1}, "strips"), ({"toughness": {"a": 1.0}}, "integers"),
    ({"toughness": 1.0, "strips": [1, 2, 4], "error": 2}, "error"),
])  # fmt: skip
def test_the_options_are_checked(options, message):
    with pytest.raises(ValueError, match=message):
        crack_front_options(options)


def test_what_is_refused():
    plane = np.ones((4, 8))
    for bad, options, message in (
        (np.ones(4), {}, "two dimensions"), (-plane, {}, "positive values"),
        (plane, {"growth": "z"}, "growth"), (plane, {"edges": "free"}, "edges"),
        (plane, {"spacing": 0.0}, "spacing"), (plane, {"kernel": lambda k: 1 - k}, "k = 0"),
        (plane, {"kernel": np.abs}, "raise the energy"),
        (plane, {"kernel": lambda k: 0.0}, "array"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            CrackFrontProblem(bad, **options)
    problem, thin = CrackFrontProblem(plane), CrackFrontProblem(plane, kernel=plate_kernel(1.0))
    for call, message in (
        (lambda: problem.solve(step=0.7), "step"),
        (lambda: problem.release(np.ones(3)), "8 points"),
        (lambda: problem.release(np.ones(8), order=3), "order"),
        (lambda: thin.release(np.ones(8), 2), "thick"),
        (lambda: problem.solve().growth(-1.0), "stiffness"), (lambda: problem.strips(9), "strips"),
        (lambda: problem.measured([-1.0]), "stiffness"), (lambda: plate_kernel(0.0), "arms"),
        (lambda: problem.drive(1.0), "duration or an advance"),
        (lambda: problem.drive(1.0, advance=2.0), "stiffness"),
        (lambda: problem.drive(-1.0, duration=2.0), "non-negative"),
        (lambda: CrackFrontProblem(plane, periodic=False).drive(1.0, duration=1.0), "repeats"),
        (lambda: front_toughness(balls(8), 1.0, ["w"]), "normals"),
        (lambda: front_toughness(balls(8), 1.0, planes=0), "planes"),
        (lambda: CrackFrontProblem.from_image(balls(8), 1.0, growth="z"), "growth"),
        (lambda: CrackFrontProblem.from_image(balls(8), 1.0, index=8), "layer"),
        (lambda: toughness_size(problem), "three widths"),
        (lambda: toughness_size([problem, CrackFrontProblem(np.ones((4, 9)))]), "same size"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            call()


CONFIG = {
    "model": {"type": "hardcore_spheres", "radius": 0.25, "volume_fraction": 0.25},
    "domain": {"size": 2.0, "periodic": True},
    "seed": 3,
    "voxels": {"shape": 24},
    "outputs": {"name": "balls"},
    "homogenization": {
        "properties": ["crack_front"],
        "crack_front": {"toughness": {0: 1.0, 1: 2.0}, "normals": ["z"], "planes": 3,
                        "strips": [1, 2, 3]},
    },
}  # fmt: skip


def configured(tmp_path, **changes):
    homogenization = {**CONFIG["homogenization"], **changes}
    homogenization = {k: v for k, v in homogenization.items() if v is not None}
    outputs = {**CONFIG["outputs"], "directory": str(tmp_path / "out")}
    return load_config({**CONFIG, "outputs": outputs, "homogenization": homogenization})


def test_a_run_from_a_configuration(tmp_path):
    """Without materials (the toughness alone counts): the planes and the specimens in tables."""
    from morphogen.pipeline import run

    run(configured(tmp_path))
    folder = tmp_path / "out"
    with open(folder / "balls_0000_crack_front_periodic.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["name"] for r in rows] == ["zx"] * 3 + ["zy"] * 3
    assert [r["plane"] for r in rows[:3]] == ["4", "12", "20"]
    with open(folder / "balls_0000_crack_front_periodic_specimens.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2 * 3 * 2  # directions, widths, stiffnesses
    with open(folder / "results.csv", encoding="utf-8") as f:
        results = next(csv.DictReader(f))
    average = np.mean([float(r["toughness"]) for r in rows[:3]])
    assert float(results["crack_front.periodic.toughness_zx"]) == pytest.approx(average, rel=1e-9)
    assert float(results["crack_front.periodic.width_zx"]) > 0


def test_the_configuration_is_checked(tmp_path):
    options = CONFIG["homogenization"]["crack_front"]
    material = {1: {"young": 1.0, "poisson": 0.3}, 0: {"young": 1.0, "poisson": 0.3}}
    both = {"properties": ["crack_front", "crack_energy"], "crack_energy": {"toughness": 1.0}}
    assert configured(tmp_path, **both).homogenization.method == "fft"
    for changes, message in (
        ({"crack_front": None}, "toughness"),
        ({"crack_front": {**options, "toughness": {0: 1.0}}}, r"none for phase\(s\) \[1\]"),
        ({"crack_front": {**options, "normals": ["w"]}}, "normals"),
        ({"properties": ["stiffness"], "materials": material}, "options of the property"),
        ({"properties": ["crack_front", "stiffness"]}, "materials"),
        ({"method": "xfem"}, "xfem|voxel"),
    ):
        with pytest.raises(ConfigError, match=message):
            configured(tmp_path, **changes)
