"""The model ``tissue_growth``: bone tissue grown into the pores of a scaffold at a rate set
by the curvature of its surface (Rumpler et al. 2008; Bidan et al. 2012, 2013), solved by a
level-set method, against the closed forms of the law."""

import itertools
import json
import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull

import morphogen as mg
from morphogen.models import Microstructure, model_from_config
from morphogen.models.tissue import (
    MEDIUM,
    SCAFFOLD,
    TISSUE,
    TissueGrowth,
    TissueStructure,
    medium_measure,
    pore_distance,
    pore_measures,
    signed_distance,
)

LAMBDA = 1.0  # the growth constant of the checks (area per unit time)


def closure_time(pore: str, size: float = 1.0) -> float:
    """The time a convex pore of the same area takes to close, ``A / (2 pi lambda)``."""
    return pore_measures(pore, size)["area"] / (2.0 * math.pi * LAMBDA)


def grown(pore: str, fraction: float, cells: int = 40, size: float = 1.0, **options):
    """A periodic box of one pore ``cells`` cells across, grown for a fraction of the closure
    time of a convex pore of its area."""
    time = fraction * closure_time(pore, size)
    model = TissueGrowth(pore=pore, pore_size=size, rate=LAMBDA, time=time,
                         cell_size=size / cells, **options)  # fmt: skip
    return model.generate(mg.Domain(size=(1.5 * size, 1.5 * size, 0.1 * size)), seed=0)


def kinetics(micro) -> tuple[np.ndarray, np.ndarray]:
    k = micro.attributes["kinetics"]
    return np.array(k["time"]), np.array(k["pore_tissue"])


def area_rate(micro, t0: float, t1: float) -> float:
    """The rate of the tissue area of a pore, fitted between two times."""
    t, area = kinetics(micro)
    keep = (t >= t0) & (t <= t1)
    assert keep.sum() >= 3
    return float(np.polyfit(t[keep], area[keep], 1)[0])


# -- the generic checks of the models (tests/test_models_base.py) -----------------------------

CONFIGS = {
    "crosses": {"pore": "cross", "pore_size": 3.0, "spacing": 4.0, "rate": 0.05, "time": 6.0,
                "lag": 2.0, "cell_size": 0.25},
    "spheres": {"pore": "sphere", "pore_size": 3.0, "spacing": 4.0, "rate": 0.05, "time": 6.0,
                "dimension": 3, "cell_size": 0.5},
    "honeycomb": {"scaffold": {"type": "honeycomb", "cell_size": 4.0, "wall_thickness": 0.6,
                               "axis": 1},
                  "rate": 0.05, "time": 8.0, "cell_size": 0.25, "axis": 1},
}  # fmt: skip


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_and_json_round_trips(name, periodic):
    model = model_from_config({"type": "tissue_growth", **CONFIGS[name]})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert isinstance(back, TissueStructure)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == "tissue_growth" and a.metadata["phases"]
    assert np.array_equal(back.age, micro.age, equal_nan=True)
    assert back.attributes == micro.attributes
    # same seed, same realization
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)
    # three phases, the tissue among them
    assert set(np.unique(micro.phases)) == {MEDIUM, SCAFFOLD, TISSUE}


def test_phases_and_implicit_functions_agree():
    """On the lattice the voxels are the cells; elsewhere, each point lies in the one phase
    whose implicit function is negative there, and the functions are continuous."""
    micro = grown("square", 0.4, cells=24)
    image = micro.voxelize()
    assert np.array_equal(image.data, micro.phases)
    grid = micro.grid(shape=(37, 41, 3))
    points = grid.center_points()
    functions = micro.phase_level_sets_at(points)
    phases = micro.voxelize(grid=grid).data.ravel()
    stacked = np.stack([functions[k] for k in (MEDIUM, SCAFFOLD, TISSUE)])
    assert np.array_equal(np.argmin(stacked, axis=0), phases)
    assert np.all((stacked < 0).sum(axis=0) <= 1)
    assert np.array_equal(micro.contains(points), phases == SCAFFOLD)
    level = micro.phase_level_set(TISSUE, grid=grid).data.ravel()
    np.testing.assert_allclose(level, functions[TISSUE], atol=1e-6)
    assert np.isclose(micro.voxelize(supersampling=2).data.mean(), 1 - 1 / 2.25, atol=0.01)


# -- 1. circular pores -----------------------------------------------------------------------


def test_circle_closes_by_the_square_root_law():
    """``R^2 = R0^2 - 2 lambda t`` (Bidan et al. 2012), from the tissue area of the pore;
    the pore closes at ``R0^2 / (2 lambda)``, and the arrival times of the surface at the
    cells are ``(R0^2 - r^2) / (2 lambda)``."""
    r0 = 0.5
    t_fill = r0 * r0 / (2.0 * LAMBDA)
    micro = grown("circle", 1.1)
    t, area = kinetics(micro)
    r2 = r0 * r0 - area / math.pi
    early = t <= 0.95 * t_fill
    assert np.abs(r2 - (r0 * r0 - 2.0 * LAMBDA * t))[early].max() < 0.005 * r0 * r0  # (0.07 %)
    theory = TissueGrowth(pore="circle", rate=LAMBDA, time=0.6 * t_fill).theory()
    assert np.isclose(theory["radius"] ** 2, r0 * r0 - 2.0 * LAMBDA * 0.6 * t_fill)
    assert np.isclose(theory["closure_time"], t_fill)
    # arrival times against the positions of the surface (at least 6 cells from the centre)
    centre = np.array(micro.metadata["centre"])
    v = micro.lattice.center_points()[:, :2] - centre
    v -= 1.5 * np.round(v / 1.5)
    r = np.hypot(v[:, 0], v[:, 1]).reshape(micro.shape)
    pore = r < r0
    assert np.all(np.isfinite(micro.arrival[pore]))  # closed
    outer = pore & (r > 0.15)
    expected = (r0 * r0 - r[outer] ** 2) / (2.0 * LAMBDA)
    assert np.abs(micro.arrival[outer] - expected).max() < 0.005 * t_fill  # (0.04 %)
    # closed at its time, but for its last cell, smaller than the lattice resolves (its
    # curvature capped at 1 / h): 2.4 % late with 40 cells across
    last = np.sort(micro.arrival[pore])[-2:]
    assert last[0] < 1.001 * t_fill and last[1] < 1.05 * t_fill
    assert MEDIUM in micro.phases_at_time(0.98 * t_fill)


# -- 2. convex pores --------------------------------------------------------------------------


@pytest.mark.parametrize("pore", ["square", "triangle", "hexagon"])
def test_convex_pores_lose_area_at_two_pi_lambda(pore):
    """Whatever the shape, the curvature of a closed convex curve integrates to ``2 pi``:
    the tissue area grows at ``2 pi lambda`` (Bidan et al. 2013, Eq. 2); within 2 %."""
    tc = closure_time(pore)
    micro = grown(pore, 0.85)
    assert area_rate(micro, 0.05 * tc, 0.8 * tc) == pytest.approx(2 * math.pi * LAMBDA, rel=0.02)
    _, area = kinetics(micro)
    assert area[-1] == pytest.approx(micro.model.theory()["tissue_area"], rel=0.01)
    # whatever the size: a smaller pore, as many cells across, the same rate
    small = grown(pore, 0.6, size=0.4)
    tc = closure_time(pore, 0.4)
    assert area_rate(small, 0.05 * tc, 0.55 * tc) == pytest.approx(2 * math.pi * LAMBDA, rel=0.02)


# -- 3. crosses --------------------------------------------------------------------------------


def test_cross_grows_twice_faster_then_as_a_convex_pore():
    """The eight convex corners of a cross grow, its four concave ones do not: ``kappa+* =
    2``, twice the rate of convex pores (Bidan et al. 2013), until its surface has become
    convex; then ``2 pi lambda``. It closes before a convex pore of its area would."""
    tc = closure_time("cross")
    micro = grown("cross", 0.85)
    early = area_rate(micro, 0.01 * tc, 0.07 * tc) / (2 * math.pi * LAMBDA)
    late = area_rate(micro, 0.48 * tc, 0.66 * tc) / (2 * math.pi * LAMBDA)
    assert early == pytest.approx(2.0, rel=0.04)
    assert late == pytest.approx(1.0, rel=0.03)
    assert micro.model.theory()["initial_area_rate"] == pytest.approx(4 * math.pi * LAMBDA)
    assert MEDIUM not in micro.phases  # closed before 0.85 tc

    def hull_ratio(t):
        """The area of the convex hull of the medium over its area (1: convex)."""
        cells = micro.phases_at_time(t)[:, :, 0] == MEDIUM
        centres = micro.lattice.center_points()[:, :2][cells.ravel()]
        return ConvexHull(centres).volume / (cells.sum() * np.prod(micro.cell_size[:2]))

    assert hull_ratio(0.0) > 1.25  # the cross: 7/5 of its area (the octagon of its tips)
    assert hull_ratio(0.5 * tc) < 1.0  # convex (the hull of the centres, half a cell inside)


# -- in space ------------------------------------------------------------------------------------


def test_sphere_and_channel_in_space():
    """In space the speed is ``lambda (kappa_1 + kappa_2)``: a spherical pore closes as
    ``R^2 = R0^2 - 4 lambda t``, a cylindrical channel as in the plane."""
    r0 = 0.5
    sphere = TissueGrowth(pore="sphere", rate=LAMBDA, time=0.9 * r0 * r0 / (4 * LAMBDA),
                          dimension=3, cell_size=1 / 24).generate(mg.Domain.cube(1.5))  # fmt: skip
    t, volume = kinetics(sphere)
    r2 = (r0**3 - 3.0 * volume / (4.0 * math.pi)) ** (2.0 / 3.0)
    assert np.abs(r2 - (r0 * r0 - 4.0 * LAMBDA * t)).max() < 0.01 * r0 * r0  # (0.4 %)
    assert sphere.shape == (36, 36, 36)
    assert sphere.model.theory()["radius"] ** 2 == pytest.approx(r0 * r0 - 4 * LAMBDA * t[-1])
    time = 0.8 * r0 * r0 / (2 * LAMBDA)
    channel = TissueGrowth(pore="circle", rate=LAMBDA, time=time, dimension=3, cell_size=1 / 24)
    channel = channel.generate(mg.Domain(size=(1.5, 1.5, 0.3)))
    t, area = kinetics(channel)
    assert np.abs(r0 * r0 - area / math.pi - (r0 * r0 - 2.0 * LAMBDA * t)).max() < 0.005 * r0**2
    plane = TissueGrowth(pore="circle", rate=LAMBDA, time=time, cell_size=1 / 24)
    plane = plane.generate(mg.Domain(size=(1.5, 1.5, 0.3)))
    assert channel.shape[:2] == plane.shape[:2] and plane.shape[2] == 1
    same = np.mean(channel.phases == plane.phases)  # broadcast along the channels
    assert same > 0.998  # (all the cells)


# -- 4. ages, kinetics and the experiments ------------------------------------------------------


def test_ages_and_monotone_kinetics():
    """The arrival times order the tissue: none before the lag, the oldest against the
    scaffold, the youngest at the surface; the fraction of tissue never decreases."""
    tc = closure_time("square")
    lag = 0.1 * tc
    micro = grown("square", 0.7, lag=lag)
    k = micro.attributes["kinetics"]
    t, fraction = np.array(k["time"]), np.array(k["tissue_fraction"])
    assert t[0] == 0 and t[-1] == pytest.approx(micro.model.time)
    assert np.all(np.diff(fraction) >= 0) and np.all(fraction[t <= lag] == 0)
    assert fraction[-1] == pytest.approx(micro.summary()["tissue_fraction"])
    filled = np.array(k["transformed"])  # the fraction of the pores filled
    summary = micro.summary()
    pores = summary["tissue_fraction"] + summary["medium_fraction"]
    assert np.all(np.diff(filled) >= 0) and filled[-1] == pytest.approx(fraction[-1] / pores)
    _, area = kinetics(micro)
    assert np.all(np.diff(area) >= -1e-9) and np.all(area[t <= lag] == 0)
    # ages: between 0 and the time of growth, NaN outside the tissue
    age = micro.age
    tissue = micro.phases == TISSUE
    assert np.all(np.isnan(age[~tissue])) and not np.isnan(age[tissue]).any()
    assert age[tissue].min() >= 0 and age[tissue].max() <= micro.model.time - lag
    image = micro.age_image()
    assert np.array_equal(image.data, age, equal_nan=True)
    # the corner of the pore is the oldest tissue, the surface the youngest
    centre = np.array(micro.metadata["centre"])
    corner = np.array([[*(centre - 0.48), 0.05]])
    middle = np.array([[centre[0], centre[1], 0.05]])
    assert micro.age_at(corner)[0] > 0.9 * (micro.model.time - lag)
    assert np.isnan(micro.age_at(middle)[0])  # the medium in the middle of the pore
    # the tissue at a time holds that of every earlier time
    frames = micro.model.evolution(micro.domain, seed=0, frames=6)
    assert len(frames) == 6 and np.array_equal(frames[-1], micro.phases)
    for before, after in itertools.pairwise(frames):
        assert np.all(after[before == TISSUE] == TISSUE)
    assert TISSUE not in frames[0] and TISSUE not in micro.phases_at_time(0.5 * lag)
    # the phase of any point; a time, as this method once took, is still understood
    image = micro.voxelize(shape=25)
    found = micro.phases_at(image.grid().center_points())
    assert np.array_equal(found.reshape(image.shape), image.data)
    for old in (lambda t: micro.phases_at(t), lambda t: micro.phases_at(t=t)):
        with pytest.warns(FutureWarning, match="phases_at_time"):
            assert np.array_equal(old(0.5 * lag), micro.phases_at_time(0.5 * lag))
    # the tissue at the surface has just been laid down
    surface = tissue & (micro.final < 0.5 * micro.cell_size[0])
    assert np.median(age[surface]) < 0.1 * (micro.model.time - lag)


def test_measured_rates_of_the_experiments():
    """MC3T3-E1 cells in hydroxyapatite channels (a documented example, not a fit): squares
    and crosses of 6.28 mm perimeter (Bidan et al. 2013) and circles of 1 mm (Bidan et al.
    2012), in millimetres and days. With ``lambda`` fitted to the squares (0.020 mm^2/day),
    crosses grow at 0.040 mm^2/day against 0.036 measured; circles fit with 0.0284."""
    square = 0.020 / (2 * math.pi)
    side = 6.28 / 4  # the side of the square, and the width of the cross, of that perimeter
    for pore, lam, measured, tolerance in (
        ("square", square, 0.020, 0.03),
        ("cross", square, 0.036, 0.15),
        ("circle", 0.0284 / (2 * math.pi), 0.0284, 0.03),
    ):
        size = 1.0 if pore == "circle" else side
        model = TissueGrowth(pore=pore, pore_size=size, rate=lam, time=14.0, lag=4.0,
                             cell_size=size / 30)  # fmt: skip
        micro = model.generate(mg.Domain(size=(1.5 * size, 1.5 * size, 0.1)))
        t, area = kinetics(micro)
        keep = (t >= 4.5) & (t <= 7.0)  # before the cross has become convex
        rate = np.polyfit(t[keep], area[keep], 1)[0]
        assert rate == pytest.approx(measured, rel=tolerance), pore
        assert area[t <= 4.0].max() == 0.0  # the lag
    # the closure time of the circular pore of radius 1/2.047 mm (Bidan et al. 2012: 25.4
    # days at alpha = 17 steps/day, l = 47 um, that is lambda = alpha l^2 / 8)
    lam = 17.0 * 0.047**2 / 8
    r0 = 1 / 2.047
    theory = TissueGrowth(pore="circle", pore_size=2 * r0, rate=lam).theory()
    assert theory["closure_time"] == pytest.approx(25.4, rel=0.01)


# -- scaffolds of other models -------------------------------------------------------------------


def test_scaffold_of_a_honeycomb():
    """The pores of a square honeycomb are squares: each one fills at ``2 pi lambda``, as
    the built-in ones; a window of a scaffold is cut from a computation on a larger box."""
    d, wall = 1.0, 0.2
    tc = (d - wall) ** 2 / (2 * math.pi * LAMBDA)
    scaffold = {"type": "honeycomb", "cell_size": d, "wall_thickness": wall,
                "arrangement": "square"}  # fmt: skip
    domain = mg.Domain(size=(3.0, 3.0, 0.2))
    micro = TissueGrowth(scaffold=scaffold, rate=LAMBDA, time=0.5 * tc,
                         cell_size=d / 40).generate(domain, seed=2)  # fmt: skip
    h = micro.cell_size[:2]
    pores = 9  # 3 x 3 cells of the honeycomb
    initial, final = micro.initial[:, :, 0], micro.final[:, :, 0]
    assert medium_measure(initial, h) / pores == pytest.approx((d - wall) ** 2, rel=0.005)
    tissue = (medium_measure(initial, h) - medium_measure(final, h)) / pores
    assert tissue == pytest.approx(2 * math.pi * LAMBDA * 0.5 * tc, rel=0.02)
    assert micro.model.theory() == {} and micro.model.expected_count(domain) is None
    # the scaffold is the walls of the honeycomb, as it voxelizes them
    walls = mg.models.Honeycomb(cell_size=d, wall_thickness=wall, arrangement="square")
    voxels = walls.generate(domain, seed=0).voxelize(grid=micro.lattice)
    assert abs(np.mean(voxels.data == 1) - np.mean(micro.phases == SCAFFOLD)) < 0.01
    # a window: the same fractions, about
    window = TissueGrowth(scaffold=scaffold, rate=LAMBDA, time=0.5 * tc, cell_size=d / 40)
    window = window.generate(mg.Domain(size=(3.0, 3.0, 0.2), periodic=False), seed=2)
    assert window.shape == micro.shape
    for key in ("scaffold_fraction", "tissue_fraction"):
        assert window.summary()[key] == pytest.approx(micro.summary()[key], abs=0.03)
    # the pores of another phase: the canals of osteons, refilled
    canals = TissueGrowth(
        scaffold={"type": "osteons", "radius": 1.0, "coverage": 0.6, "canal_ratio": 0.3},
        pore_phase=3, rate=0.01, time=1.0, cell_size=0.05,
    ).generate(mg.Domain(size=(6.0, 6.0, 0.5)), seed=1)  # fmt: skip
    summary = canals.summary()
    assert 0 < summary["tissue_fraction"] < summary["medium_fraction"] < 0.15


def test_spherical_pores_of_a_scaffold_and_convex_solids():
    """The pores of another model in space: spheres that do not overlap (``pore_phase: 1``)
    close as ``R^2 = R0^2 - 4 lambda t``. As the scaffold, the same spheres are convex and
    grow no tissue, apart enough to be resolved (two spheres in contact leave a crevice that
    fills, and so does a gap narrower than about two cells)."""
    r0, frac = 0.5, 0.6
    t_end = frac * r0 * r0 / (4 * LAMBDA)
    spheres = {"type": "hardcore_spheres", "radius": r0, "volume_fraction": 0.1}
    model = TissueGrowth(scaffold=spheres, pore_phase=1, rate=LAMBDA, time=t_end, dimension=3,
                         cell_size=1 / 12)  # fmt: skip
    micro = model.generate(mg.Domain.cube(3.0), seed=4)
    h = micro.cell_size
    pores = medium_measure(micro.initial, h) / (4 / 3 * math.pi * r0**3)
    assert pores == pytest.approx(round(pores), abs=0.1)  # whole spheres (5)
    tissue = (medium_measure(micro.initial, h) - medium_measure(micro.final, h)) / round(pores)
    expected = 4 / 3 * math.pi * (r0**3 - (r0 * r0 - 4 * LAMBDA * t_end) ** 1.5)
    assert tissue == pytest.approx(expected, rel=0.01)  # (0.1 %)
    apart = {**spheres, "volume_fraction": 0.15, "min_gap": 0.2}  # four cells at least
    for dimension in (2, 3):
        solids = TissueGrowth(scaffold=apart, rate=LAMBDA, time=0.2, cell_size=1 / 20,
                              dimension=dimension)  # fmt: skip
        assert TISSUE not in solids.generate(mg.Domain.cube(3.0), seed=1).phases


def test_signed_distance_keeps_the_zero_set():
    """From a function of the right sign only (scaled, clipped to a band as the implicit
    functions of the models), the signed distance to its zero set, periodic or not: within
    a hundredth of a cell over eight cells from it, a tenth farther."""
    n, h = 64, 1.0 / 64
    x = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    for periodic in (True, False):
        images = (-1, 0, 1) if periodic else (0,)
        exact = np.max(
            [0.3 - np.hypot(X - 0.5 - i, Y - 0.45 - j) for i in images for j in images], axis=0
        )  # positive in a disc (and its images)
        f = np.clip(1.5 * exact, -4 * h, 4 * h)
        d = signed_distance(f, (h, h), periodic)
        assert np.array_equal(d >= 0, exact >= 0)
        error = np.abs(d - exact) / h
        assert error[np.abs(exact) < 0.5 * h].max() < 0.002  # (0.0003)
        assert error[np.abs(exact) < 8 * h].max() < 0.02  # (0.007)
        assert error.max() < 0.15  # (0.1)
    assert np.all(signed_distance(np.ones((4, 4)), (h, h), True) > 0)


# -- arrays, windows and errors ---------------------------------------------------------------


def test_arrays_and_windows():
    """A periodic box holds whole pores (its spacing fitted to it); a window of whole periods
    is the periodic array; elsewhere the pores are cut at its faces."""
    model = TissueGrowth(pore="hexagon", pore_size=1.0, spacing=1.6, rate=LAMBDA, time=0.05,
                         cell_size=0.05)  # fmt: skip
    periodic = model.generate(mg.Domain(size=(3.0, 4.8, 0.2)))
    assert periodic.metadata["spacing"] == pytest.approx([1.5, 1.6])
    assert model.expected_count(mg.Domain(size=(3.0, 4.8, 0.2))) == pytest.approx(6.0)
    theory = model.theory(mg.Domain(size=(3.0, 4.8, 0.2)))
    assert theory["porosity"] == pytest.approx(math.sqrt(3) / 2 / (1.5 * 1.6))
    assert periodic.summary()["tissue_fraction"] == pytest.approx(theory["tissue_fraction"],
                                                                  rel=0.05)  # fmt: skip
    window = model.generate(mg.Domain(size=(3.2, 4.8, 0.2), periodic=False))
    assert window.metadata["spacing"] == pytest.approx([1.6, 1.6])
    whole = model.generate(mg.Domain(size=(3.2, 4.8, 0.2), periodic=True))
    assert np.array_equal(window.phases, whole.phases)
    cut = model.generate(mg.Domain(size=(2.4, 2.4, 0.2), periodic=False))
    assert cut.shape == (48, 48, 1) and np.any(cut.phases[-1] == MEDIUM)
    # any axis of the channels
    along_x = TissueGrowth(pore="triangle", rate=LAMBDA, time=0.02, axis=0, cell_size=0.05)
    micro = along_x.generate(mg.Domain(size=(0.3, 1.5, 1.5)))
    assert micro.shape == (1, 30, 30) and np.any(micro.phases == TISSUE)
    # the signed distance to the pores
    centre = pore_distance(np.array([[0.0, 0.0]]), "cross", 1.0)[0]
    assert centre == pytest.approx(-math.sqrt(2) / 6)  # its concave corners
    assert pore_distance(np.array([[0.5, 0.5, 0.5]]), "sphere", 1.0)[0] == pytest.approx(
        math.sqrt(0.75) - 0.5
    )
    m = pore_measures("hexagon", 1.0)
    assert m["area"] == pytest.approx(math.sqrt(3) / 2)
    assert m["perimeter"] == pytest.approx(2 * math.sqrt(3))
    assert pore_measures("cross", 1.0)["area"] == pytest.approx(5 / 9)


def test_configuration_errors():
    for bad, match in (
        ({"pore": "star"}, "pore"),
        ({"pore": "sphere"}, "dimension"),
        ({"spacing": 0.9}, "spacing"),
        ({"cell_size": 0.3}, "cell_size"),
        ({"pore": "cross", "cell_size": 0.1}, "cell_size"),
        ({"pore_phase": 0}, "pore_phase"),
        ({"dimension": 4}, "dimension"),
        ({"axis": 3}, "axis"),
        ({"rate": 0.0}, "rate"),
        ({"arm_width": 1.0}, "arm_width"),
    ):
        with pytest.raises(ValueError, match=match):
            model_from_config({"type": "tissue_growth", **bad})
    with pytest.raises(ValueError, match="spacing"):  # a box too small for a pore
        TissueGrowth(pore_size=1.0, spacing=1.2).generate(mg.Domain(size=(1.0, 1.0, 0.1)))
    # no growth before the end of the lag
    late = TissueGrowth(time=3.0, lag=4.0).generate(mg.Domain(size=(1.5, 1.5, 0.1)))
    assert TISSUE not in late.phases
    assert late.attributes["kinetics"]["time"] == [0.0, 3.0]
