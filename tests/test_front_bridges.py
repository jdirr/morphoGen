"""A crack front of any shape, that leaves bridges behind (morphogen.fracture.front_bridges;
theory.md §444).

Exact references: the energy of a straight crack, a round island and a straight ligament behind a
front, open strips ahead of it, layers across the path and bands along it, the balance of the energy
over a period.
Independent algorithms: the finite perturbations of a front (any_front.py), and the front of the
first order in a weak disorder; finite elements of a beam split by such a front (split_beam.py).
Published: the rows of discs of Bower & Ortiz (1991), their bridges and the force that one carries.
Measured: rods and spheres of polymers in an epoxy (Mower & Argon 1995; Mower 1993).
"""

import csv
import math
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy import integrate

from any_front import crossing
from morphogen.config import ConfigError, load_config
from morphogen.fracture import (
    BridgedFrontProblem,
    CrackFrontProblem,
    front_toughness,
    plate_kernel,
    toughness_size,
)
from morphogen.fracture import front_bridges as bridges
from morphogen.fracture.front import crack_front_options, front_entry_names
from morphogen.homogenization import homogenize
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.pipeline import run
from split_beam import SplitBeam, grid


def discs(contrast, width=0.2, n=64, rest=1.0):
    """A square array of discs, ``width`` times their spacing in diameter: a period of ``n``
    pixels."""
    x = (np.arange(n) + 0.5) / n - 0.5
    return np.where(x[:, None] ** 2 + x**2 < width**2 / 4, float(contrast), rest)


def scattered(contrast, n=64, share=0.1, radius=4.0, seed=0):
    """Discs at random in a periodic map, ``share`` of its area, that do not overlap."""
    rng = np.random.default_rng(seed)
    x, inside = np.arange(n) + 0.5, np.zeros((n, n), dtype=bool)
    while inside.mean() < share:
        dx, dz = (np.minimum(d, n - d) for d in (np.abs(x - c) for c in rng.random(2) * n))
        new = dx[:, None] ** 2 + dz**2 < radius**2
        if not (inside & new).any():
            inside |= new
    return np.where(inside, float(contrast), 1.0)


def noise(n=64, length=8.0, scatter=0.2, seed=0):
    """A lognormal noise of a given correlation length."""
    k = np.fft.fftfreq(n)
    shape = np.exp(-((2 * math.pi * length) ** 2) * (k[:, None] ** 2 + k**2) / 8)
    field = np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).standard_normal((n, n))) * shape)
    return np.exp(scatter * field.real / field.real.std())


# --- the lattice --------------------------------------------------------------------------------


def state(phi):
    """The tractions of a crack given by the distance to its front (at a unit energy release
    rate), the broken share of its pixels, the length of front in each, and its area as its
    compliance tells it."""
    lattice = bridges._Lattice(*phi.shape)
    share, length, holds = np.zeros(phi.shape), np.zeros(phi.shape), np.zeros(phi.shape, bool)
    bridges._cut(phi, share, length, np.zeros((*phi.shape, 2)), holds)
    tractions, stored = lattice.tractions(share, np.zeros(phi.shape, np.float32), 1e-3)
    return tractions, share, length, phi.size - stored


def mean_rate(tractions, length, where):
    """The mean energy release rate along a part of the front."""
    return 0.5 * (length * tractions**2)[where].sum() / length[where].sum()


def test_the_lattice():
    """The compliance and the stiffness of the window are the inverse of each other, and a straight
    front releases its own energy wherever it is, for the same energy release rate."""
    lattice = bridges._Lattice(24, 15)
    field = np.random.default_rng(0).standard_normal((24, 15)).astype(np.float32)
    assert lattice.compliance(lattice.stiffness(field)) == pytest.approx(field, abs=2e-5)
    assert lattice.stiffness(lattice.compliance(field)) == pytest.approx(field, abs=2e-5)
    x, areas = np.arange(48) + 0.5, []
    for front in (20.0, 20.25, 20.6, 21.0, 24.5):
        phi = np.clip(np.repeat((x - front)[:, None], 6, axis=1), -3, 3)
        tractions, _, length, area = state(phi)
        assert mean_rate(tractions, length, length > 0) == pytest.approx(1.0, rel=2e-3)
        areas.append(area / 6 - front)
    assert areas == pytest.approx([-bridges._AHEAD] * 5, abs=2e-3)


def test_a_front_that_is_not_straight():
    """The mean of the energy release rate along any front is that of the straight one (Rice)."""
    x, z = np.arange(64)[:, None] + 0.5, np.arange(32) + 0.5
    for height in (1.0, 4.0):
        front = 24 + height * np.cos(2 * math.pi * z / 32)
        slope = height * 2 * math.pi / 32 * np.sin(2 * math.pi * z / 32)
        phi = np.clip((x - front) / np.hypot(1, slope), -3, 3)
        tractions, _, length, _ = state(phi)
        # (along z: the mean of G for a translation of the front)
        across = 0.5 * (length * tractions**2 / np.hypot(1, slope)).sum() / 32
        assert across == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(("radius", "error"), [(5.0, 0.015), (8.0, 0.01)])
def test_a_round_island_behind_the_front(radius, error):
    """An island of radius a that carries a force P: ``G = P^2 (1 - nu^2) / (4 pi E a^3)``; alone in
    a uniform opening delta, ``P = E a delta / (1 - nu^2)`` (``E' = E / (1 - nu^2) = 4`` here)."""
    behind, x, z = 100.0, np.arange(144) + 0.5, np.arange(96) + 0.5 - 48
    front = 120.0
    island = radius - np.hypot(x[:, None] - (front - behind), z)
    phi = np.clip(np.maximum(x[:, None] - front, island), -3, 3)
    tractions, share, length, _ = state(phi)
    force = ((1 - share) * tractions)[island > -2].sum()
    rate = mean_rate(tractions, length, island > -2)
    assert rate == pytest.approx(force**2 / (16 * math.pi * radius**3), rel=error)
    opening = 2 * math.sqrt(2 * behind / math.pi)  # (that of the crack without the island)
    assert 0.6 < force / (4 * radius * opening) < 1.0  # (the islands next to it hold as well)


def test_a_straight_ligament_behind_the_front():
    """Closed from x1 to x2, open to x3 where the front is: the tractions of the plane problem are
    ``(x - e) / sqrt((x - x1) (x - x2) (x - x3))``, with ``e`` such that the crack closes at x2 and
    x3. The edge that carries the most is at the back."""
    x1, x2, x3 = 40.0, 48.0, 72.3
    x = np.arange(104)[:, None] + 0.5
    phi = np.maximum(x - x3, np.minimum(x - x1, x2 - x))
    tractions, _, length, _ = state(np.clip(np.repeat(phi, 4, axis=1), -3, 3))
    middle, half = 0.5 * (x2 + x3), 0.5 * (x3 - x2)

    def moment(power):  # (x = middle + half sin t)
        return integrate.quad(lambda t: (middle + half * math.sin(t)) ** power
                              / math.sqrt(middle + half * math.sin(t) - x1),
                              -math.pi / 2, math.pi / 2)[0]  # fmt: skip

    zero = moment(1) / moment(0)
    for edge, others, error in ((x1, (x2, x3), 0.01), (x2, (x1, x3), 0.04), (x3, (x1, x2), 0.02)):
        exact = (edge - zero) ** 2 / np.prod([abs(edge - v) for v in others])
        here = np.repeat(np.abs(x - edge) < 3, 4, axis=1)
        assert mean_rate(tractions, length, here) == pytest.approx(exact, rel=error)


# --- discs in rows -----------------------------------------------------------------------------


@pytest.mark.parametrize("width", [0.2, 0.3])
def test_unbreakable_discs(width):
    """The front bows out between them, closes behind them and leaves them: the load that takes it
    through the first row is that of the finite perturbations of a front, and more rows hold it
    more and more."""

    def inside(p):
        return (p.real - 0.75 * width) ** 2 + (p.imag % 1.0 - 0.5) ** 2 < width**2 / 4

    needed = crossing(inside, 1e4, 1.5 * width)[0][:, 1].max()
    front = BridgedFrontProblem(discs(1e6, width), periods=2).solve()
    first = front.peaks[front.position < 64].max()
    assert first == pytest.approx(needed, rel=0.015)
    assert front.toughness > 1.4 * first and not front.steady
    # (Bower & Ortiz, whose first row is 3 % too low)
    second = {0.2: 1.78, 0.3: 2.25}[width]
    assert math.sqrt(front.toughness) == pytest.approx(second, rel=0.04)
    # the two rows that it has passed are behind it, whole
    assert front.bridged[-1] == 2 * np.sum(discs(2, width) == 2) / 64
    assert front.zones[-1] == pytest.approx(front.position[-1] - 32 + 32 * width, abs=2)
    picture = front.state(len(front.states) - 1)
    assert np.array_equal(picture[:64] == 2, discs(2, width) == 2)
    assert not np.any(picture[:64] == 1)


def test_discs_that_the_front_breaks():
    """Discs that break before the front goes round them: the mean of the toughness along the
    widest line of the discs when the front crosses them at rest all along; less when they break
    at once, as the finite perturbations tell."""
    front = BridgedFrontProblem(discs(3.0)).solve()
    assert front.steady and front.zone < 1  # (what is left of a disc just before it breaks)
    assert front.toughness == pytest.approx(1 + 0.2 * 2, rel=0.02)

    def inside(p):
        return (p.real - 0.225) ** 2 + (p.imag % 1.0 - 0.5) ** 2 < 0.15**2

    needed = crossing(inside, 5.76, 0.45)[0][:, 1].max()
    front = BridgedFrontProblem(discs(5.76, 0.3)).solve()
    assert front.toughness == pytest.approx(needed, rel=0.02)
    assert front.toughness == pytest.approx(1.53**2, rel=0.05)  # (Bower & Ortiz)


@pytest.mark.parametrize(("contrast", "width", "rows", "published"), [
    (9.0, 0.2, 1, 1.44), (12.0, 0.2, 1, 1.44), (26.5, 0.2, 2, 1.78), (27.0, 0.3, 2, 2.25),
])  # fmt: skip
def test_bridges_that_break(contrast, width, rows, published):
    """The largest load (K) against the ratio of K_c of the discs over that of the rest has a
    plateau for each row of bridges that the front leaves behind before the last ones break
    (Bower & Ortiz 1991, figure 10; their discs break by the mean K along their edge, these where
    it is the largest: the plateaus end 5 to 10 % further)."""
    front = BridgedFrontProblem(discs(contrast, width)).solve()
    assert front.steady
    assert math.sqrt(front.toughness) == pytest.approx(published, rel=0.04)
    # at most so many rows behind the front, besides the one that it goes round
    assert front.bridged.max() < (rows + 1.05) * 64 * math.pi * width**2 / 4


def broken_by_the_mean(ratio, width, n=64):
    """The largest load (K) of a front that goes round discs which break at once when the mean K
    along the edge of their bridge, that of the force that it carries, is ``ratio`` times the K_c
    of the rest: the rule of Bower & Ortiz (1991)."""
    radius, z = width * n / 2, np.arange(n) + 0.5 - n / 2
    path = bridges._Path(BridgedFrontProblem(discs(1e6, width, n)), 0.1, False, 1)
    states, spent, load, broken = [], 0.0, 0.0, 0
    while broken < 3:
        area = path._length(0.5)
        if path._follow():
            area, states = path._length(0.5), []
        states.append((area, spent))
        for before, then in reversed(states):
            if area - before >= 64:
                load = max(load, (spent - then) / (area - before))
                break
        x = path.base + np.arange(len(path.phi)) + 0.5 - (broken + 0.5) * n  # (the last bridge)
        away = np.hypot(x[:, None], z)
        if np.all(path._picture(path.phi, path.base)[2][away < radius - 1] == 2):
            force = ((1 - path.share) * path.drive)[away < radius + 3].sum()
            if ratio**2 * 16 * math.pi * radius**3 <= load * force**2:
                path.phi[away < radius + 2] = -bridges._BAND
                path._size()
                states, broken = [], broken + 1
                continue
        spent += path._step(load)[1]
    return math.sqrt(load)


@pytest.mark.parametrize(("ratio", "width", "published"), [
    (3.53, 0.2, 1.44), (4.0, 0.2, 1.60), (5.15, 0.2, 1.78), (4.4, 0.3, 2.25), (5.8, 0.3, 2.73),
])  # fmt: skip
def test_the_rule_of_bower_and_ortiz(ratio, width, published):
    """With their rule for the bridges, their figure 10, on its plateaus and between them."""
    assert broken_by_the_mean(ratio, width) == pytest.approx(published, rel=0.025)


def test_the_force_on_a_bridge():
    """When the front, one spacing further, is held by the second row at the load that took it
    through the first, a bridge of the first has 3.54 times the K_c of the rest in the mean, 2.5
    times this load (Bower & Ortiz 1991, discs ten radii apart). The energy release rate is larger
    at its back, on the side of the open crack, where it starts to break."""
    path = bridges._Path(BridgedFrontProblem(discs(1e6)), 0.1, False, 1)
    path_length, found = path._length, []
    x, z, radius = np.arange(200) + 0.5 - 32, np.arange(64) + 0.5 - 32, 6.4

    def follow(scale):
        out = path_length(scale)
        rows = path.base + x[: len(path.phi)] + 32
        far = np.hypot(rows[:, None] - 32, z)
        disc, back = far < radius + 3, rows[:, None] < 32 - 0.7 * radius
        position = path.base + ((path.phi <= 0) | disc).sum() / 64
        force = ((1 - path.share) * path.drive)[disc].sum()
        if position > 90:  # (the bridge is there)
            rates = [mean_rate(path.drive, path.cut, disc & side) for side in (back, ~back)]
            found.append((position, force, *rates))
        if position > 98:
            raise StopIteration
        return out

    path._length = follow
    with pytest.raises(StopIteration):
        path.run()
    _, force, back, rest = found[np.argmin([abs(position - 96) for position, *_ in found])]
    assert math.sqrt(force**2 / (16 * math.pi * radius**3)) == pytest.approx(3.54 / 1.43, rel=0.02)
    assert back > 1.25 * rest


@pytest.mark.slow
def test_seven_rows_of_bridges():
    """Bower & Ortiz (1991), figure 12: the loads (K) that take the front through each."""
    published = [1.44, 1.78, 2.10, 2.41, 2.7, 2.95, 3.2]
    front = BridgedFrontProblem(discs(1e6), periods=7).solve()
    x, load = front.resistance(701)
    ends = [np.sqrt(load[x < 64 * (row + 1)][-1]) for row in range(7)]
    assert ends == pytest.approx(published, rel=0.03) and front.periods == 7


@pytest.mark.slow
def test_finer_pixels():
    """The bridges of 13 pixels are some 4 % too strong; twice finer, the first rows hold as well,
    and a refined map is the map of the finer discs, but for their edges."""
    coarse, fine = (BridgedFrontProblem(discs(16.0, n=n)).solve().toughness for n in (64, 128))
    assert 0.98 < coarse / fine < 1.06
    first = [BridgedFrontProblem(discs(1e6, n=n), periods=2).solve() for n in (64, 128)]
    ends = [f.peaks[f.position < f.points].max() for f in first]
    assert ends[0] == pytest.approx(ends[1], rel=0.015)
    refined = BridgedFrontProblem(discs(3.0, n=32), refine=2)
    assert refined.shape == (64, 64) and refined.spacing == (0.5, 0.5)
    assert refined.solve().toughness == pytest.approx(1.4, rel=0.03)


#: K over that of the epoxy by the mean advance of the front past the near side of the rods (0.25
#: times as wide as their spacing), in diameters: Mower (1993), read on the figure 5.16
NYLON = np.array([(0.52, 1.19), (0.75, 1.28), (0.96, 1.35), (1.27, 1.47), (1.65, 1.54)]).T
POLYCARBONATE = np.array([(0.30, 1.10), (0.47, 1.20), (0.66, 1.31), (0.80, 1.44), (0.96, 1.57),
                          (1.14, 1.69), (1.35, 1.81)]).T  # fmt: skip


@pytest.mark.parametrize(
    "contrast, width, measured",  # the largest K, over that of the epoxy
    [(42.4, 0.25, 1.54), (16.8, 0.25, 1.73), (16.8, 0.274, 1.95), (42.4, 0.374, 2.00),
     (16.8, 0.524, 2.70)],
)  # fmt: skip
def test_rods_and_spheres_in_an_epoxy(contrast, width, measured):
    """Mower & Argon (1995): rows of rods or spheres of nylon and of polycarbonate, 42 and 17 times
    as tough as the epoxy. The front goes round them, as it did, and leaves them whole, at a load
    within 15 % of the one measured; on its way, between that of the nylon, which came off the epoxy
    in part, and that of the polycarbonate, which did not."""
    n, start = 48, 4
    d = width * n
    x, z = np.arange(int(start + 1.9 * d + 36)) + 0.5 - start - d / 2, np.arange(n) + 0.5 - n / 2
    tough = np.hypot(x[:, None], z) < d / 2
    front = BridgedFrontProblem(np.where(tough, contrast, 1.0), periodic=False).solve(stiff=True)
    assert math.sqrt(front.toughness) == pytest.approx(measured, rel=0.15)
    assert front.bridged[-1] * n == tough.sum()
    if width == 0.25:
        advance = (front.position - front.released / 2 - start) / d
        for a in (0.5, 0.75, 1.0, 1.25):
            k = math.sqrt(np.interp(a, advance, front.needed))
            assert 0.98 * np.interp(a, *NYLON) < k < np.interp(a, *POLYCARBONATE)


@pytest.mark.slow
def test_the_arms_of_a_specimen():
    """The beam that Mower & Argon split, by finite elements with the fronts computed here: arms
    19 mm high for a spacing of 12.7 mm, grooves, rods of polycarbonate (0.86 times the modulus of
    the epoxy) 28 mm from the far end. The loads are those measured within 6 % until the front has
    advanced by a diameter; a front in a thick body needs up to 9 % less."""
    n, d, pixel = 36, 9, 12.7 / 36  # spacing and diameter in pixels, whose middles are nodes
    rod = np.hypot(np.arange(50)[:, None] - 8, np.arange(n) - n // 2) < d / 2
    front = BridgedFrontProblem(np.where(rod, 16.8, 1.0), periodic=False).solve(
        stiff=True, states=60
    )
    first, rows, wide = 61.0 - 8 * pixel, 28, np.arange(n + 1)  # mm from the load
    near = first + pixel * np.arange(-1, rows)
    x = np.r_[grid(near[0], 0, pixel, 1.3, 6)[::-1], near, grid(near[-1], 89, pixel, 1.3, 6)]
    y = np.r_[0, pixel, grid(pixel, 19, pixel, 1.3, 3)]
    z = np.r_[pixel * wide, grid(12.7, 19, pixel, 1.3, 2)]
    beam = SplitBeam(x, y, z, wide=12.7)
    middle, beside = ((v[1:] + v[:-1]) / 2 for v in (x, z))
    soft = np.hypot(middle[:, None] - 61, beside - 6.35) < pixel * d / 2
    beam.soften(np.repeat(soft[:, None], len(y) - 1, axis=1), 3.0 / 3.5)

    def passed(picture):
        behind = np.repeat(x[:, None] < first - pixel / 2, len(z), axis=1)
        start = behind[:, 0].sum()
        behind[start : start + rows, : n + 1] = picture[:rows, wide % n] == 0
        return behind

    advance = (front.states - 4) / d
    chosen = [np.argmin(np.abs(advance - a)) for a in (0.25, 0.5, 0.75, 1.0)]
    areas, deflections = np.transpose([beam.open(passed(front.state(i))) for i in chosen])
    straight = [np.repeat(np.arange(50)[:, None] >= row, n, axis=1) for row in (4, 10, 15)]
    bases, others = np.transpose([beam.open(passed(picture)) for picture in straight])
    middles = (areas[1:] + areas[:-1]) / 2
    rate = np.polyval(np.polyder(np.polyfit(bases - bases[1], others, 2)), middles - bases[1])
    k = np.sqrt(rate * np.diff(areas) / np.diff(deflections))
    a = (middles / 12.7 - 61) / 3.175 + 0.5
    measured = np.interp(a, *POLYCARBONATE)
    thick = np.interp(a, (front.position - front.released / 2 - 4) / d, front.needed) ** 0.5
    assert k == pytest.approx(measured, rel=0.06)
    assert np.all(thick < measured) and thick[-1] < 0.93 * k[-1]


# --- the path -----------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
def test_a_weak_disorder(seed):
    """The front of the first order, by another algorithm."""
    gamma = noise(scatter=0.15, seed=seed)
    front = BridgedFrontProblem(gamma).solve()
    first = CrackFrontProblem(gamma).solve()
    assert front.steady and front.bridged.max() < 0.01
    assert front.toughness == pytest.approx(first.toughness, rel=0.01)
    assert front.mean == first.mean and front.variation == first.variation


def test_layers_and_bands():
    """Layers across the path must all break; bands along it share the front."""
    layers = np.ones((32, 48))
    layers[8:12], layers[20:22] = 5.0, 9.0
    front = BridgedFrontProblem(layers).solve(stiff=True)
    assert front.toughness == pytest.approx(9.0, rel=0.01) and front.zone == 0
    assert front.growth(math.inf).toughness == pytest.approx(layers.mean(), rel=0.005)
    for contrast in (4.0, 16.0):  # (the tough bands drag far behind)
        bands = np.where(np.arange(48)[:, None] < 16, contrast, np.ones((48, 24)))
        along = BridgedFrontProblem(bands, growth="y").solve()
        assert along.toughness == pytest.approx(bands.mean(), rel=0.015) and along.zone == 0
    even = BridgedFrontProblem(np.full((7, 5), 3.0)).solve(stiff=True)
    assert even.toughness == even.mean == 3.0 and even.steady and even.zone == even.share == 0.0
    assert even.growth(math.inf).toughness == even.growth(0.1).toughness == 3.0
    assert BridgedFrontProblem(np.zeros((4, 4))).peak() == 0.0
    assert BridgedFrontProblem(np.ones((4, 4))).measured([]).shape == (0,)


def test_the_balance_of_the_energy():
    """Over a period of a steady growth, the needs of the front along the length that the
    compliance tells are the mean toughness of the plane, all that the fracture spends; a soft
    machine finds the same toughness without following the load down; a softer specimen releases
    more, and loses it in its jumps."""
    problem = BridgedFrontProblem(discs(23.0))
    front, soft = problem.solve(stiff=True), problem.solve()
    assert soft.toughness == pytest.approx(front.toughness, rel=0.02)
    assert front.steady and 64 <= front.released[front.start :].sum() < 66
    stiff = front.growth(math.inf)
    assert stiff.toughness == pytest.approx(front.mean, rel=0.005) and stiff.loss == 0
    values = problem.measured([0.0, 0.01, 0.1, math.inf])
    assert np.all(np.diff(values) < 0) and values[-1] == pytest.approx(stiff.toughness)
    assert values[0] == soft.toughness  # (whatever the other specimens asked for)
    grown = front.growth(0.01)
    assert 0.2 < grown.loss < 0.9 and grown.toughness == pytest.approx(values[1])
    assert grown.toughness * (1 - grown.loss) == pytest.approx(stiff.toughness, rel=1e-9)
    x, load = soft.resistance(50)
    assert len(x) == 50 and np.all(np.diff(load) >= 0) and load[-1] == soft.toughness
    assert load[0] == pytest.approx(1.0, rel=0.05)
    numbers = soft.to_dict()
    assert numbers["toughness"] == soft.toughness and numbers["steady"] and numbers["periods"] >= 2


def test_when_the_growth_is_steady():
    """Once the front spends the mean toughness over a period, not before: a map of one row, whose
    tough bands drag over a growth as long as the front is wide; pixels so tough and so many that
    their bridges let the front cross several periods while the crack hardly opens."""
    bands = np.where(np.arange(48) < 16, 9.0, 1.0)[None]
    front = BridgedFrontProblem(bands).solve()
    assert front.steady and front.periods >= 96
    assert front.toughness == pytest.approx(bands.mean(), rel=0.02)
    tough = np.where(np.random.default_rng(1).random((12, 16)) < 0.3, 100.0, 1.0)
    front = BridgedFrontProblem(tough, periods=15).solve(stiff=True)
    assert front.steady and front.periods >= 4 and front.toughness > 1.3 * front.mean
    assert front.growth(math.inf).toughness == pytest.approx(front.mean, rel=0.01)
    few = BridgedFrontProblem(tough, periods=2).solve(stiff=True)
    assert not few.steady and few.toughness < front.toughness


def test_random_discs():
    """Soft and stiff machines agree, nothing is left partly unbroken behind the front, and the
    bridges that it leaves need less than the front that breaks them all."""
    problem = BridgedFrontProblem(scattered(30.0, n=48, seed=3))
    path = bridges._Path(problem, 0.1, False, 4)
    front = path.run()
    assert front.steady and front.share > 0.03 and 10 < front.zone < 200
    picture = path._picture(path.phi, path.base)[2]
    crack = np.pad(picture == 0, 2, mode="wrap")
    deep = np.min([np.roll(crack, (i, j), (0, 1)) for i in range(-2, 3) for j in range(-2, 3)], 0)
    assert np.sum(1 - path.share[2:-2][deep[4:-4, 2:-2]]) < 1.0
    stiff = problem.solve(stiff=True)
    assert stiff.toughness == pytest.approx(front.toughness, rel=0.05)
    assert stiff.growth(math.inf).toughness == pytest.approx(stiff.mean, rel=0.01)
    assert front.toughness < 0.9 * CrackFrontProblem(problem.toughness).peak()
    assert front.state().shape[1] == 48 and set(np.unique(front.state())) == {0, 1, 2}
    assert len(front.states) >= 3 * front.periods


def test_directions_edges_and_units():
    gamma = scattered(20.0, n=32, seed=1)
    peak = BridgedFrontProblem(gamma).peak()
    assert BridgedFrontProblem(gamma[::-1], growth="-x").peak() == peak
    assert BridgedFrontProblem(gamma.T, growth="y").peak() == peak
    assert BridgedFrontProblem(gamma.T[:, ::-1], growth="-y").peak() == peak
    # units that differ by powers of two, which round nothing: the last digits of a map choose the
    # path of the crack, and 5 times this one on points of 0.1 moved its peak by 0.4 to 3 %
    assert BridgedFrontProblem(4 * gamma, spacing=0.125).peak() == 4 * peak
    assert BridgedFrontProblem(gamma / 1024, spacing=8.0).peak() == peak / 1024
    half = gamma[:, :16]
    doubled = BridgedFrontProblem(np.hstack([half, half[:, ::-1]])).solve()
    alone = BridgedFrontProblem(half, edges="mirror").solve()
    assert alone.toughness == pytest.approx(doubled.toughness, rel=1e-6)
    assert alone.state().shape[1] == alone.points == 16 and alone.width == 16
    # pixels that are not square are cut into square ones
    flat = BridgedFrontProblem(gamma[:, ::2], spacing=(1.0, 2.0))
    assert flat.shape == (32, 32) and flat.spacing == (1.0, 1.0) and flat.mean > 0


def test_a_map_that_does_not_repeat(caplog):
    """The front crosses it once and stops at its end: the resistance has stopped rising if the
    bridges hold no more than the last half of it."""
    gamma = scattered(20.0, n=32, seed=1)
    once = BridgedFrontProblem(gamma, periodic=False).solve()
    assert once.periods == 1 and once.start == 0 and 32 <= once.position[-1] < 32.5
    assert not once.steady and "a longer map" in caplog.records[-1].getMessage()
    long = BridgedFrontProblem(np.tile(gamma, (4, 1)), periodic=False).solve()
    assert long.steady and len(caplog.records) == 1
    assert long.toughness == pytest.approx(BridgedFrontProblem(gamma).peak(), rel=0.05)
    assert once.toughness < long.toughness


def test_tough_places_at_the_start():
    """Discs that do not break hold the front alike whatever their toughness, those across the
    start of the map as well."""
    once = [scattered(contrast, n=48, share=0.12, seed=4) for contrast in (100.0, 1e6)]
    assert once[0][0].max() == 100
    loads = [BridgedFrontProblem(gamma, periodic=False).peak() for gamma in once]
    assert loads[0] == pytest.approx(loads[1], rel=1e-6)


# --- voids --------------------------------------------------------------------------------------


def test_voids_along_the_path():
    """Cracks along the path, open far ahead of the front: the bands of the solid between them
    share the front."""
    gamma = np.ones((24, 48))
    gamma[:, :18] = 0.0
    front = BridgedFrontProblem(gamma).solve(stiff=True)
    assert front.toughness == pytest.approx(30 / 48, rel=0.02)
    assert front.growth(math.inf).toughness == pytest.approx(30 / 48, rel=0.01)


def strips_ahead(solid, opened, count=20):
    """The load of a straight front at the start of a band of the solid, with ``count`` open strips
    ahead, a band apart: the tractions are ``Q(x) / sqrt(x prod |(x - a) (x - b)|)``, with ``Q`` a
    polynomial of degree ``count`` that leaves no net opening to any strip."""
    a = solid + (solid + opened) * np.arange(count)
    b = a + opened
    middle, angle = (a + b) / 2, (np.arange(200) + 0.5) * math.pi / 200
    net = []
    for centre in middle:
        x = centre + opened / 2 * np.cos(angle)
        parts = (x[:, None] - middle) / np.sqrt(np.abs((x[:, None] - a) * (x[:, None] - b)))
        whole = np.prod(parts, axis=1) * np.sin(angle) / np.sqrt(x)
        net.append(np.r_[(whole[:, None] / (x[:, None] - middle)).sum(axis=0), whole.sum()])
    net = np.array(net)
    others = np.linalg.solve(net[:, :-1], -net[:, -1])
    return 1 / (np.prod(middle / np.sqrt(a * b)) * (1 - (others / middle).sum())) ** 2


@pytest.mark.parametrize(("solid", "opened", "start"), [
    (60, 4, 0), (36, 28, 0), (28, 20, 10), (16, 16, 30), (20, 44, 50),
])  # fmt: skip
def test_voids_across_the_path(solid, opened, start):
    """Bands of the solid and open strips across the whole path: what the first row of a band needs,
    wherever the map starts and the window of the front ends."""
    gamma = np.repeat([1.0, 0.0], (solid, opened))[:, None] * np.ones((1, 4))
    front = BridgedFrontProblem(np.roll(gamma, start, axis=0)).solve()
    assert front.steady
    assert front.toughness == pytest.approx(strips_ahead(solid, opened), rel=0.015)


@pytest.mark.parametrize(("gamma", "most"), [
    (discs(0.0, 0.5, 48), 1.0), (discs(1.0, 0.5, 48, rest=0.0), 0.5),
    (scattered(0.0, n=48, share=0.3, seed=2), 1.0),
], ids=["voids", "welds", "random"])  # fmt: skip
def test_a_plane_with_voids(gamma, most):
    """The voids of a solid, and a solid held by islands alone: the growth spends the mean
    toughness of the plane, and needs no more than the row that holds the most of the solid."""
    problem = BridgedFrontProblem(gamma)
    front = problem.solve(stiff=True)
    assert front.steady
    assert front.growth(math.inf).toughness == pytest.approx(gamma.mean(), rel=0.01)
    assert gamma.mean() < front.toughness < 1.01 * min(most, gamma.mean(axis=1).max())
    assert problem.solve().toughness == pytest.approx(front.toughness, rel=0.03)
    # a void across the whole path is crossed for nothing
    open_ended = np.vstack([gamma, np.zeros((20, 48))])
    front = BridgedFrontProblem(open_ended).solve()
    assert open_ended.mean() < front.toughness < 1.05 * most


def test_far_voids_drive_the_front():
    """The voids beyond the window take a share of the growth: small, and counted."""
    path = bridges._Path(BridgedFrontProblem(discs(0.0, 0.7, 48)), 0.1, True, 1)
    assert 0 < path.far <= bridges._FAR and path.margin >= 32
    assert bridges._Path(BridgedFrontProblem(discs(9.0)), 0.1, True, 1).far == 0.0


# --- images, specimens and the property of the homogenization ----------------------------------


def welded(n=24, contrast_id=1):
    """Two balls in a periodic cube."""
    x = (np.arange(n) + 0.5) / n
    data = np.zeros((n, n, n), dtype=np.int32)
    for c in ((0.3, 0.4, 0.5), (0.8, 0.9, 0.45)):
        d = [np.minimum(np.abs(x - v), 1 - np.abs(x - v)) ** 2 for v in c]
        near = d[0][:, None, None] + d[1][None, :, None] + d[2][None, None]
        data[near < 0.2**2] = contrast_id
    return VoxelImage(data, 1.0 / n, periodic=True)


def test_the_planes_of_an_image(caplog):
    image, tough = welded(), {0: 1.0, 1: 40.0}
    options = {"planes": 2, "bridges": True, "stiffness": [1.0], "periods": 2}
    front = front_toughness(image, tough, ["z"], **options)["zx"]
    assert not any("goes round" in r.getMessage() for r in caplog.records)
    assert sum("still more" in r.getMessage() for r in caplog.records) == (not front.steady.all())
    alone = BridgedFrontProblem.from_image(image, tough, normal="z", growth="x", periods=2,
                                           index=int(front.planes[0]))  # fmt: skip
    assert isinstance(alone, BridgedFrontProblem) and alone.growth == "x"
    assert front.toughness[0] == pytest.approx(alone.measured(0.0)[0], rel=0.08)
    broken = front_toughness(image, tough, ["z"], planes=2)["zx"]
    assert broken.steady is None and "steady" not in broken.to_dict()
    assert front.average < 0.7 * broken.average and front.mean == pytest.approx(broken.mean)
    assert front.measured[0, 0] < front.toughness[0]
    assert front.to_dict()["steady"] == front.steady.tolist()
    assert front.zone.max() > 0.2 and front.to_dict()["zone"] == front.zone.tolist()


def test_the_size_of_the_specimens():
    planes = [BridgedFrontProblem(scattered(9.0, n=24, seed=s), periods=2) for s in range(3)]
    strips = planes[0].strips(3)
    assert [s.shape for s in strips] == [(24, 8)] * 3 and strips[0].edges == "mirror"
    assert all(isinstance(s, BridgedFrontProblem) and s.periods == 2 for s in strips)
    study = toughness_size(planes, (1, 2, 4))
    assert study.width.tolist() == [6, 12, 24] and study.count.tolist() == [12, 6, 3]
    assert study.limit > planes[0].mean


def test_the_property_of_the_homogenization(caplog):
    image = welded(16)
    materials = {0: Material(young=1.0, poisson=0.3), 1: Material(young=1.0, poisson=0.3)}
    options = {"toughness": {0: 1.0, 1: 30.0}, "normals": ["z"], "planes": 1, "bridges": True,
               "refine": 2, "periods": 3}  # fmt: skip
    out = homogenize(image, materials, properties=("crack_front",), crack_front=options)
    res = out["crack_front.periodic"]
    alone = front_toughness(image, options["toughness"], ["z"], planes=1, bridges=True, refine=2,
                            periods=3)  # fmt: skip
    assert res["toughness_zx"] == pytest.approx(alone["zx"].average, rel=1e-6)
    names = [n for n, v in res.items() if isinstance(v, float)]
    assert sorted(names) == sorted(front_entry_names(options))


@pytest.mark.parametrize(("options", "message"), [
    ({"bridges": 1}, "true or false"), ({"bridges": True, "refine": 0}, "refine"),
    ({"bridges": True, "refine": 1.5}, "refine"), ({"refine": 2}, "bridges"),
    ({"bridges": True, "periods": 1}, "periods"), ({"bridges": False, "periods": 3}, "bridges"),
    ({"bridges": True, "arm": 2.0}, "arm"),
])  # fmt: skip
def test_the_options_are_checked(options, message):
    with pytest.raises(ValueError, match=message):
        crack_front_options({"toughness": 1.0, **options})


def test_the_configuration(tmp_path):
    config = {
        "model": {"type": "hardcore_spheres", "radius": 0.25, "volume_fraction": 0.2},
        "domain": {"size": 2.0, "periodic": True}, "seed": 3, "voxels": {"shape": 24},
        "outputs": {"name": "balls", "directory": str(tmp_path / "out")},
        "homogenization": {
            "properties": ["crack_front"],
            "crack_front": {"toughness": {0: 1.0, 1: 20.0}, "normals": ["z"], "planes": 2,
                            "bridges": True},
        },
    }  # fmt: skip
    assert load_config(config).homogenization.crack_front["bridges"] is True
    run(load_config(config))
    with open(tmp_path / "out" / "balls_0000_crack_front_periodic.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["name"] for r in rows] == ["zx"] * 2 + ["zy"] * 2
    assert {r["steady"] for r in rows} <= {"True", "False"}
    assert all(float(r["zone"]) >= 0 for r in rows)
    config["homogenization"]["crack_front"]["bridges"] = "sometimes"
    with pytest.raises(ConfigError, match=r"crack_front\.bridges: true or false"):
        load_config(config)


def test_what_is_refused():
    plane = discs(4.0, n=16)
    for options, message in (
        ({"kernel": plate_kernel(1.0)}, "kernel"), ({"refine": 0}, "refine"),
        ({"refine": 1.5}, "refine"), ({"periods": 1}, "periods"), ({"spacing": 0.0}, "spacing"),
        ({"growth": "z"}, "growth"), ({"edges": "free"}, "edges"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            BridgedFrontProblem(plane, **options)
    for bad, message in ((np.ones(4), "two dimensions"), (-plane, "positive values")):
        with pytest.raises(ValueError, match=message):
            BridgedFrontProblem(bad)
    problem = BridgedFrontProblem(plane)
    for call, message in (
        (lambda: problem.solve(step=0.7), "step"), (lambda: problem.solve(step=0.0), "step"),
        (lambda: problem.drive(1.0), "CrackFrontProblem"), (lambda: problem.strips(17), "strips"),
        (lambda: problem.measured([-1.0]), "stiffness"),
        (lambda: problem.solve().growth(0.1), "stiff=True"),
        (lambda: problem.solve().growth(-0.1), "stiffness"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            call()


HELD = """
import numpy as np
from morphogen.fracture.front_bridges import _Lattice
ragged = 3.0 * np.random.default_rng(1).random(40)
share = np.clip(30.0 - np.arange(64)[:, None] + ragged, 0.0, 1.0)
held, stored = _Lattice(64, 40).tractions(share, np.zeros((64, 40), dtype=np.float32), 0.1)
print(held.tobytes().hex(), stored.hex())
"""


@pytest.mark.slow
def test_the_run_that_compiles_gives_the_numbers_of_the_next_ones(tmp_path):
    """Two processes that share a cache of compiled kernels, empty for the first one: the same
    tractions and the same energy, to the last bit."""
    places = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path)}
    run = [sys.executable, "-c", HELD]
    first, second = (
        subprocess.run(run, env=places, capture_output=True, text=True, check=True, timeout=600)
        for _ in range(2)
    )
    assert any(tmp_path.rglob("*.nbc")) and first.stdout
    assert first.stdout == second.stdout
