"""Fatigue indicator parameters: the slips that the solvers give back, the volumes that the
indicators are averaged over against volumes listed one by one, and the laws of extreme values
against samples of known laws."""

import dataclasses
import itertools
import math

import numpy as np
import pytest

from helpers import box_mesh
from morphogen import VoxelImage
from morphogen.homogenization.crystal import CP_ALPHA, slip_systems
from morphogen.homogenization.fatigue_indicators import (
    ExtremeValueLaw,
    SlipBands,
    SlipHistory,
    SlipState,
    cycle_indicators,
    fatemi_socie_indicator,
    fit_extremes,
    highest,
)
from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
from morphogen.homogenization.materials import Material
from morphogen.homogenization.nonlinear import NonlinearFEProblem
from morphogen.orientations import euler_to_matrix

NORMALS, DIRECTIONS = slip_systems("octahedral")
#: A cyclic law of aluminium: threshold, viscosity and a backstress that saturates
LAW = {"tau0": 100.0, "K": 40.0, "n": 20.0, "C": 1.35e5, "D": 1421.0}
CUBIC = (107.3e3, 60.9e3, 28.3e3)


def crystal(**changes) -> Material:
    law = {"families": {"octahedral": LAW | changes}}
    return Material.from_config({"cubic": list(CUBIC), "crystal_plasticity": law})


def cycle(amplitude=0.01, steps=12):
    return {
        "times": [0.0, 1.0, 3.0, 5.0], "increments": steps,
        "strain": {"11": [0.0, -amplitude, amplitude, -amplitude], "23": 0.0, "31": 0.0,
                   "12": 0.0},
    }  # fmt: skip


# -- the slips of a cycle ----------------------------------------------------------------------


@pytest.mark.parametrize("changes", [{}, {"D": 0.0}, {"D": 0.0, "C": 0.0}])
def test_the_net_slips_make_the_plastic_strain(changes):
    """Of four grains: the plastic strain of the solver is the sum of the slips, whatever the
    backstress, and the stress on the planes is that of the stress tensor."""
    grains = np.zeros((4, 4, 2), dtype=int)
    grains[2:] += 1
    grains[:, 2:] += 2
    angles = np.array([[10.0, 40.0, 70.0], [200.0, 20.0, 5.0], [0.0, 0.0, 0.0], [77.0, 55.0, 33.0]])
    problem = NonlinearFFTProblem(
        VoxelImage(np.ones(grains.shape, dtype=np.uint8), (1.0,) * 3), {1: crystal(**changes)},
        grains=grains, orientations=angles,
    )  # fmt: skip
    kept = {}
    history = SlipHistory(problem, times=(3.0, 5.0))

    def monitor(step):
        history(step)
        kept[round(step.time, 6)] = step.state.copy(), step.sigma.copy()

    problem.run(cycle(), monitor=monitor)
    assert sorted(history) == [3.0, 5.0] and len(history) == 2
    turns = euler_to_matrix(angles).reshape(-1, 3, 3)[grains.ravel()]
    m, n = (np.einsum("sj,vjk->vsk", a, turns) for a in (DIRECTIONS, NORMALS))
    for time in (3.0, 5.0):
        state, sigma = kept[time]
        slips = history[time].slips
        plastic = np.einsum("vs,vsi,vsj->vij", slips, m, n)
        plastic = plastic + np.swapaxes(plastic, 1, 2)
        i, j = [0, 1, 2, 1, 2, 0], [0, 1, 2, 2, 0, 1]
        plastic = 0.5 * plastic[:, i, j]
        given = state[:, :6].reshape(-1, 8, 6).mean(axis=1)
        assert np.abs(given).max() > 1e-3
        assert np.allclose(plastic, given, rtol=0, atol=1e-9)
        s = sigma.reshape(-1, 8, 6).mean(axis=1)
        tensor = s[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(-1, 3, 3)
        normal = np.einsum("vsi,vij,vsj->vs", n, tensor, n)
        assert np.allclose(history[time].normal_stress, normal, rtol=1e-9, atol=1e-7)
    with pytest.raises(KeyError):
        history[4.0]


def test_slips_in_finite_strains_and_by_finite_elements():
    """A single crystal: the finite elements give the slips of the FFT solver; in finite
    strains, whose plastic part (0.1 %) is what the elastic strains leave of 0.8 %, they are
    within 10 % of those of small strains, and make the plastic deformation gradient."""
    angles = np.array([[15.0, 35.0, 60.0]])
    block = VoxelImage(np.ones((2, 2, 2), dtype=np.uint8), (1.0,) * 3)
    mesh = box_mesh((1, 1, 1), order=1)
    mesh = dataclasses.replace(mesh, cell=np.zeros(mesh.n_elements, int), orientations=angles)
    grains = np.zeros((2, 2, 2), dtype=int)
    options = {"grains": grains, "orientations": angles}
    states = []
    for problem in (
        NonlinearFFTProblem(block, {1: crystal()}, **options),
        NonlinearFFTProblem(block, {1: crystal()}, kinematics="finite", **options),
        NonlinearFEProblem(mesh, {0: crystal()}, "periodic"),
    ):
        history, last = SlipHistory(problem, times=3.0), []

        def monitor(step, history=history, last=last):
            history(step)
            last[:] = [step.state.copy()]
            return step.time >= 3.0

        problem.run(cycle(0.008), monitor=monitor)
        states.append(history[3.0])
        if problem.finite:  # the last state is that of the end of the path run
            inverse = last[0][0, CP_ALPHA + 24 : CP_ALPHA + 33].reshape(3, 3)
    small, finite, elements = states
    slip, stress = np.abs(small.slips).max(), np.abs(small.normal_stress).max()
    assert np.ptp(small.slips, axis=0).max() < 1e-9 and slip > 1e-3
    assert np.allclose(elements.slips, small.slips[0], rtol=0, atol=1e-5 * slip)
    assert np.allclose(elements.normal_stress, small.normal_stress[0], rtol=0, atol=1e-5 * stress)
    assert np.allclose(finite.slips, small.slips, rtol=0, atol=0.1 * slip)
    assert np.allclose(finite.normal_stress, small.normal_stress, rtol=0, atol=0.03 * stress)
    m, n = DIRECTIONS @ euler_to_matrix(angles)[0], NORMALS @ euler_to_matrix(angles)[0]
    assert np.allclose(np.einsum("s,si,sj->ij", finite.slips[0], m, n), -inverse, atol=1e-5)
    assert not np.allclose(finite.normal_stress, small.normal_stress, rtol=0, atol=1e-5 * stress)


def test_what_the_history_refuses():
    block = VoxelImage(np.ones((2, 2, 2), dtype=np.uint8), (1.0,) * 3)
    with pytest.raises(ValueError, match="no phase"):
        SlipHistory(NonlinearFFTProblem(block, {1: Material(young=1.0, poisson=0.3)}), 1.0)


def test_voxels_without_crystals():
    """The slips of a crystal beside a pore and an elastic phase: a row per voxel of the image,
    without numbers where there is no slip system."""
    labels = np.ones((4, 4, 4), dtype=np.uint8)
    labels[0, 0, 0], labels[2, 2, 2] = 0, 2
    problem = NonlinearFFTProblem(
        VoxelImage(labels, (1.0,) * 3),
        {0: Material(void=True), 1: crystal(), 2: Material(young=7e4, poisson=0.3)},
        grains=np.zeros((4, 4, 4), dtype=int), orientations=np.array([[15.0, 35.0, 60.0]]),
    )  # fmt: skip
    history = SlipHistory(problem, times=1.0)
    problem.run({"times": [0.0, 1.0], "increments": 6, "strain": {"11": 0.008}}, monitor=history)
    slips = history[1.0].slips
    assert slips.shape == (64, 12)
    assert np.array_equal(np.isfinite(slips).all(axis=1), labels.ravel() == 1)
    assert np.array_equal(np.isfinite(history[1.0].normal_stress[:, 0]), labels.ravel() == 1)
    assert np.nanmax(np.abs(slips)) > 1e-3
    # the same history, given to another run, starts again
    problem.run({"times": [0.0, 1.0], "increments": 6, "strain": {"11": 0.008}}, monitor=history)
    assert np.allclose(history[1.0].slips, slips, rtol=0, atol=1e-12, equal_nan=True)


def test_the_indicator():
    assert fatemi_socie_indicator(2e-3, 517.0, 517.0) == pytest.approx(1e-3 * 11)
    assert fatemi_socie_indicator(-2e-3, -300.0, 517.0) == pytest.approx(1e-3)  # closed plane
    assert fatemi_socie_indicator(2e-3, 100.0, k=0.0) == pytest.approx(1e-3)
    peak = SlipState(1.0, np.array([[1e-3, 0.0]]), np.array([[50.0, -10.0]]))
    valley = SlipState(2.0, np.array([[-1e-3, 4e-3]]), np.array([[-40.0, 100.0]]))
    assert np.allclose(cycle_indicators(peak, valley, 100.0), [[6e-3, 2e-3]])
    assert np.allclose(cycle_indicators(peak, valley, 100.0, stress="largest"), [[6e-3, 22e-3]])
    with pytest.raises(ValueError, match="yield"):
        fatemi_socie_indicator(1.0, 1.0)
    with pytest.raises(ValueError, match="k, a number"):
        fatemi_socie_indicator(1.0, 1.0, 1.0, k=-1.0)
    with pytest.raises(ValueError, match="stress, one of"):
        cycle_indicators(peak, valley, 100.0, stress="mean")


# -- the volumes of a grain ----------------------------------------------------------------------


def listed(bands, values, count):
    """The largest means over the sub-bands of each grain, every sub-band listed: around each
    voxel of a band, every choice of the last voxels among those as far."""
    best = np.zeros(bands.grains.size)
    for p, s in itertools.product(range(len(bands.planes)), range(values.shape[1])):
        if bands.system_planes[s] != p:
            continue
        for band in np.unique(bands.bands[bands.bands[:, p] >= 0, p]):
            members = np.flatnonzero(bands.bands[:, p] == band)
            grain = bands._member[members[0]]
            if members.size <= count:
                best[grain] = max(best[grain], values[members, s].mean())
                continue
            for centre in members:
                far = ((bands._position[members] - bands._position[centre]) ** 2).sum(axis=1)
                far = np.round(far, 6)
                order = members[np.argsort(far, kind="stable")]
                far = np.sort(far)
                sure = order[far < far[count - 1]]
                tied = order[far == far[count - 1]]
                for choice in itertools.combinations(tied, count - sure.size):
                    mean = values[np.r_[sure, choice].astype(int), s].mean()
                    best[grain] = max(best[grain], mean)
    return best


def test_sub_bands_against_the_list_of_all():
    rng = np.random.default_rng(3)
    seeds = rng.integers(0, 9, (5, 3))
    place = np.stack(np.meshgrid(*[np.arange(9)] * 3, indexing="ij"), axis=-1)
    apart = np.abs(place[..., None, :] - seeds)
    apart = np.minimum(apart, 9 - apart)  # a periodic Voronoi tessellation
    grains = np.argmin((apart**2).sum(axis=-1), axis=-1)
    angles = rng.uniform(0, 90, (5, 3))
    bands = SlipBands(grains, angles, NORMALS)
    values = rng.random((729, 12)) ** 3
    for count in (2, 8):
        found = bands.sub_band_maxima(values, count)
        assert np.allclose(found.values, listed(bands, values, count), rtol=1e-12)
        assert np.array_equal(found.grains, np.arange(5))
        assert np.array_equal(grains.ravel()[found.centres], found.grains)
    whole = bands.band_maxima(values)
    mean = bands.band_means(values)
    for g in range(5):
        own = [mean[s][np.unique(bands.bands[grains.ravel() == g, bands.system_planes[s]])].max()
               for s in range(12)]  # fmt: skip
        assert whole.values[g] == pytest.approx(max(own))
        assert whole.systems[g] == np.argmax(own)
    averages = bands.grain_means(values)
    assert averages.values[2] == pytest.approx(values.max(axis=1)[grains.ravel() == 2].mean())
    # a sub-band as large as the grain is its band
    assert np.allclose(bands.sub_band_maxima(values, 700).values, whole.values)


def test_the_bands_of_a_cube():
    """A cubic grain turned so that a {111} plane is normal to z: its bands are the layers of
    its voxels; a slab of slip in one of them has the mean of the band."""
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    grains = np.full((8, 8, 8), -1)
    grains[1:7, 1:7, 1:7] = 0
    bands = SlipBands(grains, np.zeros((1, 3)), normals, absorb=False)
    assert bands.planes.shape == (2, 3) and list(bands.system_planes) == [0, 0, 1]
    z = np.arange(512).reshape(8, 8, 8)[3, 3, 1:7]
    assert len(set(bands.bands[z, 0])) == 6
    values = np.zeros((512, 3))
    field = values.reshape(8, 8, 8, 3)
    field[1:7, 1:4, 4, 1] = 2.0
    found = bands.band_maxima(values)
    assert (found.values[0], found.systems[0], found.voxels[0]) == (1.0, 1, 36)
    found = bands.sub_band_maxima(values)
    assert (found.values[0], found.systems[0], found.voxels[0]) == (2.0, 1, 8)
    assert np.unravel_index(found.centres[0], grains.shape)[2] == 4
    assert bands.grain_means(values).values[0] == pytest.approx(2.0 * 18 / 216)


def test_outer_bands_join_their_neighbours():
    """The corner of a tilted grain: its first and last bands, when they have fewer voxels than
    the cube root of the voxels of a mean grain, are taken in by the next ones."""
    normals = np.array([[1.0, 1.0, 1.0]])
    grains = np.zeros((6, 6, 6), dtype=int)
    alone = SlipBands(grains, np.zeros((1, 3)), normals, periodic=False, absorb=False)
    joined = SlipBands(grains, np.zeros((1, 3)), normals, periodic=False)
    before, after = (np.bincount(b.bands[:, 0]) for b in (alone, joined))
    assert before.sum() == after.sum() == 216
    assert min(before[0], before[-1]) < 6 <= min(after[0], after[-1])
    assert np.array_equal(before[2:-2], after[1:-1])
    thick = SlipBands(grains, np.zeros((1, 3)), normals, periodic=False, thickness=4.0)
    assert np.unique(thick.bands).size < np.unique(joined.bands).size


def test_periodic_grains_are_one():
    """A grain cut by the faces of the image has the bands and the indicators of the same grain
    moved to its middle."""
    rng = np.random.default_rng(5)
    grains = np.zeros((9, 9, 9), dtype=int)
    grains[2:7, 3:7, 1:6] = 1
    values = rng.random((9, 9, 9, 12))
    angles = np.array([[0.0, 0.0, 0.0], [20.0, 50.0, 80.0]])
    middle = SlipBands(grains, angles, NORMALS).sub_band_maxima(values)
    moved = [np.roll(a, (5, 4, 6), axis=(0, 1, 2)) for a in (grains, values)]
    periodic = SlipBands(moved[0], angles, NORMALS).sub_band_maxima(moved[1])
    cut = SlipBands(moved[0], angles, NORMALS, periodic=False).sub_band_maxima(moved[1])
    assert periodic.values[1] == pytest.approx(middle.values[1], rel=1e-12)
    assert periodic.voxels[1] == 8
    assert cut.values[1] != pytest.approx(middle.values[1], rel=1e-3)


def test_what_the_bands_refuse():
    grains = np.zeros((3, 3, 3), dtype=int)
    turn = np.zeros((1, 3))
    with pytest.raises(ValueError, match="integer labels"):
        SlipBands(np.zeros((3, 3)), turn, NORMALS)
    with pytest.raises(ValueError, match="orientation"):
        SlipBands(grains + 1, turn, NORMALS)
    with pytest.raises(ValueError, match="thickness"):
        SlipBands(grains, turn, NORMALS, thickness=0.0)
    bands = SlipBands(grains, turn, NORMALS)
    with pytest.raises(ValueError, match="12 slip systems"):
        bands.band_maxima(np.zeros((27, 3)))
    with pytest.raises(ValueError, match="finite values"):
        bands.sub_band_maxima(np.full((27, 12), np.nan))
    with pytest.raises(ValueError, match="2 voxels"):
        bands.sub_band_maxima(np.zeros((27, 12)), 1)


# -- extreme values ------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["gumbel", "frechet"])
def test_laws_of_extremes(kind):
    law = ExtremeValueLaw(kind, 1.0, 0.25)
    x = law.quantile(np.array([0.1, 0.5, 0.99]))
    assert np.allclose(law.cdf(x), [0.1, 0.5, 0.99])
    # the largest of seven volumes
    assert np.allclose(law.over(7.0).cdf(x), law.cdf(x) ** 7)
    draws = law.sample(np.random.default_rng(1), 200_000)
    assert draws.mean() == pytest.approx(law.mean(), rel=5e-3)
    assert ExtremeValueLaw("frechet", 0.0, 1.5).mean() == math.inf
    if kind == "frechet":
        assert law.cdf(-1.0) == 0.0
    with pytest.raises(ValueError):
        ExtremeValueLaw(kind, 0.0, 0.0)


@pytest.mark.parametrize("kind", ["gumbel", "frechet"])
@pytest.mark.parametrize("method", ["likelihood", "largest"])
def test_fits_of_known_samples(kind, method):
    """300 fits of samples of a known law: their means are its parameters within their
    scatter, and their scatter is the one that the covariance announces."""
    law = ExtremeValueLaw(kind, 2.0, 0.3)
    rng = np.random.default_rng(7)
    fits = []
    for _ in range(300):
        if method == "likelihood":
            values = law.sample(rng, 60)
        else:  # the 60 highest of a very large sample, whose largest follows the law
            values = law._value(-np.log(np.cumsum(rng.exponential(size=60))))
        fits.append(fit_extremes(values, kind, method))
    found = np.array([[f.law.location, f.law.scale] for f in fits])
    announced = np.mean([f.covariance for f in fits], axis=0)
    error = np.sqrt(np.diag(announced) / 300)
    bias = np.array([0.0, 0.0]) if method == "largest" else np.array([0.003, -0.004])
    assert np.all(np.abs(found.mean(axis=0) - (2.0, 0.3) - bias) < 4 * error)
    assert np.allclose(np.cov(found.T), announced, rtol=0.35, atol=1e-4)
    assert np.mean([f.r2 for f in fits]) > 0.95
    assert fits[0].line[0] == pytest.approx(1.0 / fits[0].law.scale)
    # beyond the sample: the median of the largest value of ten times the volume
    ahead = np.array([f.largest(10.0) for f in fits])
    truth = law.over(10.0).quantile(0.5)
    assert ahead.mean() == pytest.approx(truth, rel=0.02 if kind == "gumbel" else 0.06)
    assert np.mean([f.deviation(10.0) for f in fits]) == pytest.approx(ahead.std(), rel=0.35)


def test_likelihood_is_the_largest():
    values = ExtremeValueLaw("gumbel", 5.0, 0.5).sample(np.random.default_rng(2), 40)
    fit = fit_extremes(values)

    def likelihood(location, scale):
        y = (values - location) / scale
        return (-math.log(scale) - y - np.exp(-y)).sum()

    assert fit.log_likelihood == pytest.approx(likelihood(fit.law.location, fit.law.scale))
    for shift in ((0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)):
        assert fit.log_likelihood > likelihood(
            fit.law.location + shift[0], fit.law.scale + shift[1]
        )
    # the units do not matter, down to indicators of 1e-3
    small = fit_extremes(1e-6 * values)
    assert small.law.scale == pytest.approx(1e-6 * fit.law.scale, rel=1e-9)
    assert small.law.location == pytest.approx(1e-6 * fit.law.location, rel=1e-9)


def test_the_plotted_line():
    """Values set on the line of the plot give it back."""
    n = 50
    p = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
    fit = fit_extremes(4e-3 + 3e-4 * -np.log(-np.log(p)), "gumbel", "plotting")
    assert (fit.law.location, fit.law.scale) == pytest.approx((4e-3, 3e-4))
    assert fit.r2 == pytest.approx(1.0) and np.all(np.isnan(fit.covariance))
    assert fit.line == pytest.approx((1 / 3e-4, -4e-3 / 3e-4))
    frechet = fit_extremes(np.exp(-6 - 0.1 * np.log(-np.log(p))), "frechet", "plotting")
    assert (frechet.law.location, frechet.law.scale) == pytest.approx((-6.0, 0.1))


def test_the_highest_of_an_ensemble():
    values = [np.array([1.0, 5.0, 2.0]), np.array([4.0, 3.0])]
    assert list(highest(values, 3)) == [5.0, 4.0, 3.0]
    bands = SlipBands(np.zeros((4, 4, 4), dtype=int), np.zeros((1, 3)), NORMALS)
    grains = bands.grain_means(np.full((64, 12), 2.0))
    assert list(highest(grains, 1)) == [2.0] == list(highest([grains, grains], 1))
    with pytest.raises(ValueError, match="from 1 to 5"):
        highest(values, 6)
    for bad in ([1.0, 2.0], [1.0, 1.0, 1.0], [1.0, np.nan, 2.0]):
        with pytest.raises(ValueError, match="three finite"):
            fit_extremes(bad)
    with pytest.raises(ValueError, match="positive values"):
        fit_extremes([-1.0, 1.0, 2.0], "frechet")
    with pytest.raises(ValueError, match="one of"):
        fit_extremes([1.0, 2.0, 3.0], "weibull")
    with pytest.raises(ValueError, match="method"):
        fit_extremes([1.0, 2.0, 3.0], method="moments")
