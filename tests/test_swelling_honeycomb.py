"""Swelling honeycombs (morphogen.models.swelling): the hygroscopic keels of ice plant seed
capsules (Harrington et al. 2011) and the pressurized honeycombs of Guiducci et al. (2014,
2015). The closed forms against the numbers of the articles, the lattice and the exact
fractions of the realizations, their implicit functions, and the FFT solver against the
moduli of Gibson and Ashby and against Levin's relation."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.models import model_from_config
from morphogen.models.base import Microstructure
from morphogen.models.swelling import (
    KEEL_CELLS,
    KEEL_GRADIENT,
    LINING,
    VOID,
    WALL,
    SwellingHoneycomb,
    SwellingStructure,
    _cell_vertices,
    _chord_area,
    _offset_area,
    born_eigenstrains,
    cell_for_anisotropy,
    cell_from_extents,
    cyclic_polygon,
    gibson_ashby,
    inflation_limit,
    laplace_divergence,
    laplace_wall_strain,
    levin_expansion,
    stiffness_anisotropy,
)

#: The configuration of the generic tests of the models (a cube of edge 8)
CONFIG = {"wall_length": 1.0, "length_ratio": 1.5, "angle": 50.0, "wall_thickness": 0.15,
          "lining": 0.15, "gradient": 0.1}  # fmt: skip


def honeycomb(**kwargs) -> SwellingHoneycomb:
    return SwellingHoneycomb(**{"wall_length": 1.0, **kwargs})


# -- closed forms ---------------------------------------------------------------------------


def test_eq1_of_harrington_is_the_anisotropy_of_gibson_and_ashby():
    for r in (0.0, 0.5, 1.0, 3.76, 5.82):
        for angle in (10.0, 30.0, 42.4, 72.8, 85.0):
            m = gibson_ashby(r, angle, 0.1)
            assert stiffness_anisotropy(r, angle) == pytest.approx(m["E_u"] / m["E_v"], rel=1e-12)
            # the reciprocity of the Poisson's ratios
            assert m["nu_uv"] * m["E_v"] == pytest.approx(m["nu_vu"] * m["E_u"], rel=1e-12)
    # regular hexagons: isotropic, 2.31 (t/l)^3 E_s and 0.577 (t/l)^3 E_s (Gibson and Ashby)
    m = gibson_ashby(1.0, 30.0, 0.1)
    assert m["E_u"] == pytest.approx(m["E_v"])
    assert m["E_u"] == pytest.approx(4 / math.sqrt(3) * 1e-3)
    assert m["nu_uv"] == pytest.approx(1.0) and m["G_uv"] == pytest.approx(1e-3 / math.sqrt(3))
    assert stiffness_anisotropy(1.0, 30.0) == pytest.approx(1.0)
    # re-entrant cells: negative Poisson's ratios
    assert gibson_ashby(2.0, -30.0)["nu_uv"] < 0.0
    with pytest.raises(ValueError, match="angle"):
        gibson_ashby(1.0, 90.0)


def test_the_keel_cells_of_harrington_et_al():
    wet, dry = KEEL_CELLS["wet"], KEEL_CELLS["dry"]
    # Table 1: the ratios wet / dry and the aspects Y / X
    assert round(wet["X"] / dry["X"], 2) == 1.09
    assert round(wet["perimeter"] / dry["perimeter"], 2) == 1.19
    assert wet["area"] / dry["area"] == pytest.approx(3.75, abs=0.006)  # 3.745
    assert round(wet["Y"] / wet["X"], 3) == 0.289 and round(dry["Y"] / dry["X"], 3) == 0.076
    # 4.15 from the unrounded means: within the rounding of the printed ones
    assert (wet["Y"] - 0.05) / (dry["Y"] + 0.05) < 4.15 < (wet["Y"] + 0.05) / (dry["Y"] - 0.05)
    assert (1.0 - KEEL_GRADIENT) / (1.0 + KEEL_GRADIENT) == pytest.approx(0.8)
    # Eq. 1 needs h/l and alpha, which the article does not print: at the aspects of Table 1,
    # about 5,500 dry and 30 wet are the hexagons of h/l = 5.82 and 3.76
    r_dry, a_dry = cell_for_anisotropy(5500.0, dry["Y"] / dry["X"])
    r_wet, a_wet = cell_for_anisotropy(30.0, wet["Y"] / wet["X"])
    assert (r_dry, a_dry) == pytest.approx((5.821, 72.815), abs=1e-3)
    assert (r_wet, a_wet) == pytest.approx((3.764, 42.363), abs=1e-3)
    assert stiffness_anisotropy(r_dry, a_dry) == pytest.approx(5500.0)
    h_dry, l_dry, _ = cell_from_extents(dry["X"], dry["Y"], r_dry)
    h_wet, l_wet, _ = cell_from_extents(wet["X"], wet["Y"], r_wet)
    assert (h_dry, l_dry, h_wet, l_wet) == pytest.approx((58.12, 9.984, 62.15, 16.51), abs=0.01)
    # their long walls nearly keep their length (7 %), the inclined ones lengthen by 65 %
    assert h_wet / h_dry == pytest.approx(1.069, abs=1e-3)
    assert l_wet / l_dry == pytest.approx(1.654, abs=1e-3)
    # inflated with walls of fixed lengths, the dry cell would end as its cyclic hexagon: its
    # area at most 2.95 times larger (measured: 3.75), its width 12 % smaller (measured: 9 %
    # larger): the walls of the keel stretch (the perimeter grows 1.19 times)
    limit = inflation_limit(r_dry, a_dry)
    assert 1.0 + limit["area_strain"] == pytest.approx(2.949, abs=1e-3)
    assert limit["strain_u"] == pytest.approx(-0.117, abs=1e-3)
    # the inverse of cell_from_extents
    h, l, angle = cell_from_extents(84.4, 24.4, 2.0)
    s = math.sin(math.radians(angle))
    assert h + 2 * l * s == pytest.approx(84.4)
    assert 2 * l * math.cos(math.radians(angle)) == pytest.approx(24.4)
    assert h == pytest.approx(2.0 * l)


def test_the_pressurized_diamond_honeycombs_of_guiducci_et_al_2014():
    # Eq. 3.2 (corrected): walls 10 times longer than thick, E = 1 GPa (in MPa)
    assert laplace_divergence(1000.0, 10.0, 0.3) == pytest.approx(24.82, abs=0.005)
    assert laplace_wall_strain(30.0, 1000.0, 10.0, 0.0) == pytest.approx(0.737, abs=5e-4)
    assert laplace_divergence(1000.0, 10.0, 0.0) == math.inf
    a = math.sqrt(2.0) * 0.1 * 10.0 / 1000.0
    assert laplace_wall_strain(0.1, 1000.0, 10.0, 0.3) == pytest.approx(a, rel=0.01)  # linear
    near = laplace_wall_strain(24.8, 1000.0, 10.0, 0.3)
    assert 1.0 < near < 1.0817 and math.isnan(laplace_wall_strain(24.9, 1000.0, 10.0, 0.3))
    eps = laplace_wall_strain(20.0, 1000.0, 10.0, 0.3)  # the balance of Eq. 3.2
    p = 20.0
    assert 1000.0 * eps == pytest.approx(math.sqrt(2) * p * 10.0 * (1 + eps) / (1 - 0.3 * eps))
    # Eq. 3.6: the honeycomb angle opened from 28 to 90 degrees, the walls unstretched
    ex, ey = born_eigenstrains(28.0, 90.0)
    assert (ex, ey) == pytest.approx((-0.2712, 1.9229), abs=1e-4)
    assert (1 + ex) * (1 + ey) == pytest.approx(1.0 / math.sin(math.radians(28.0)))
    # ... the cyclic (square) cells of the diamond honeycomb: theta = 90 - 28 / 2 degrees
    limit = inflation_limit(0.0, 76.0)
    assert limit["angle"] == pytest.approx(45.0)
    assert (limit["strain_u"], limit["strain_v"]) == pytest.approx((ex, ey), rel=1e-12)
    assert born_eigenstrains(28.0, 28.0, 0.1) == pytest.approx((0.1, 0.1))
    # Eq. 3.8: the Poisson's ratio of Gibson and Ashby, tan^2(alpha / 2), to unity at 90
    assert gibson_ashby(0.0, 76.0)["nu_vu"] == pytest.approx(math.tan(math.radians(14.0)) ** 2)
    assert gibson_ashby(0.0, 76.0)["nu_vu"] == pytest.approx(0.0622, abs=1e-4)
    assert gibson_ashby(0.0, 45.0)["nu_vu"] == pytest.approx(1.0)


def test_the_cyclic_polygons_of_guiducci_et_al_2015():
    # the T tile of four squares of side l: a hexagon l, l, 3l, l, l, 3l (three-fold nodes)
    # or a rectangle 2l x 3l (four-fold nodes); inflated, the hexagon encloses more
    radius, area = cyclic_polygon([1, 1, 3, 1, 1, 3])
    assert radius == pytest.approx((3.0 + math.sqrt(17.0)) / 4.0, rel=1e-12)
    assert area == pytest.approx(6.2976, abs=1e-4)
    assert area / 4.0 - 1.0 == pytest.approx(0.5744, abs=1e-4)
    radius, area = cyclic_polygon([2, 3, 2, 3])
    assert radius == pytest.approx(math.sqrt(13.0) / 2.0) and area == pytest.approx(6.0)
    for n in (3, 4, 6, 9):  # regular polygons
        assert cyclic_polygon([1.0] * n)[1] == pytest.approx(n / (4 * math.tan(math.pi / n)))
    # its centre outside: an obtuse triangle is its own cyclic polygon (Heron)
    a, b, c = 1.0, 1.0, 1.9
    heron = math.sqrt((a + b + c) * (-a + b + c) * (a - b + c) * (a + b - c)) / 4.0
    assert cyclic_polygon([a, b, c])[1] == pytest.approx(heron, rel=1e-12)
    # the cell of a honeycomb at the inflation limit is the cyclic hexagon of its walls
    for r, angle in ((1.0, 30.0), (3.76, 42.4), (0.5, 60.0)):
        limit = inflation_limit(r, angle)
        th = math.radians(limit["angle"])
        cell = 2.0 * (r + math.sin(th)) * math.cos(th)
        assert cyclic_polygon([r, 1, 1, r, 1, 1])[1] == pytest.approx(cell, rel=1e-12)
    assert inflation_limit(1.0, 30.0)["area_strain"] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="longest side"):
        cyclic_polygon([1, 1, 3])


# -- realizations ---------------------------------------------------------------------------


def test_the_lattice_of_a_periodic_box():
    model = honeycomb(length_ratio=2.0, angle=40.0, wall_thickness=0.1, lining=0.1)
    pu, pv = model.period
    domain = mg.Domain(size=(3 * pu, 4 * pv, 1.0), periodic=True)
    micro = model.generate(domain, seed=2)
    assert isinstance(micro, SwellingStructure)
    stats = micro.statistics()
    assert stats["n_cells"] == 24 == round(model.expected_count(domain))
    assert stats["flat_length"] == pytest.approx(2.0) and stats["wall_length"] == pytest.approx(1.0)
    assert stats["angle"] == pytest.approx(40.0)
    theory = model.theory()
    fractions = micro.phase_fractions()
    assert fractions[WALL] == pytest.approx(theory["volume_fraction"], rel=1e-12)
    assert fractions[LINING] == pytest.approx(theory["lining_fraction"], rel=1e-12)
    assert fractions[VOID] == pytest.approx(theory["lumen_fraction"], rel=1e-12)
    assert stats["anisotropy"] == pytest.approx(theory["anisotropy"])
    assert micro.gibson_ashby(2.0)["E_u"] == pytest.approx(2.0 * theory["E1"])
    labels = micro.labels(shape=(240, 160, 1)).data
    assert sorted(np.unique(labels)) == list(range(24))
    # a box that is not a whole number of periods: the lattice stretches to fit it
    stretched = model.generate(mg.Domain(size=(2.7 * pu, 4.2 * pv, 1.0), periodic=True), seed=2)
    s = stretched.statistics()
    assert s["n_cells"] == 24 and s["cell_height"] == pytest.approx(4.2 * pv / 4)
    assert s["flat_length"] + s["wall_length"] * math.sin(math.radians(s["angle"])) == (
        pytest.approx(2.7 * pu / 6)
    )
    with pytest.raises(ValueError, match="half a period"):
        model.generate(mg.Domain(size=(0.4 * pu, 4 * pv, 1.0), periodic=True))


def test_round_trips_and_seeds():
    model = model_from_config({"type": "swelling_honeycomb", **CONFIG})
    assert model_from_config(model.to_config()) == model
    for periodic in (True, False):
        micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
        back = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
        a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
        assert back.model == model and np.array_equal(a.data, b.data)
        again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
        assert np.array_equal(again.data, a.data)
        other = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=4).voxelize(shape=24)
        assert not np.array_equal(other.data, a.data)  # the lattice translated at random
    assert model.active_phases() == {0: "lumens", 1: "cell walls", 2: "swelling layer"}
    assert honeycomb(fill=True).active_phases() == {1: "cell walls", 2: "swelling layer"}
    assert honeycomb().active_phases() == {0: "lumens", 1: "cell walls"}


CASES = [
    (dict(CONFIG), True),
    (dict(CONFIG), False),
    ({"length_ratio": 2.0, "angle": -25.0, "wall_thickness": 0.12, "lining": 0.1}, True),
    ({"length_ratio": 2.0, "angle": -25.0, "wall_thickness": 0.12, "lining": 0.1,
      "gradient": -0.3}, False),
    ({"wall_length": 1.2, "length_ratio": 0.0, "angle": 70.0, "wall_thickness": 0.1,
      "fill": True}, False),
    ({"length_ratio": 1.0, "angle": 0.0, "wall_thickness": 0.1, "axis": 0}, False),
]  # fmt: skip


@pytest.mark.parametrize("params, periodic", CASES, ids=[str(i) for i in range(len(CASES))])
def test_exact_fractions_against_random_points(params, periodic):
    model = honeycomb(**params)
    micro = model.generate(mg.Domain(size=(7.0, 6.0, 5.0), periodic=periodic), seed=5)
    fractions = micro.phase_fractions()
    assert sum(fractions.values()) == pytest.approx(1.0, abs=1e-12)
    assert list(fractions) == micro.implicit_phases()
    n = 300_000
    rng = np.random.default_rng(7)
    points = micro.domain.lower + rng.random((n, 3)) * micro.domain.lengths
    phases = micro.phases_at(points)
    for k, f in fractions.items():
        se = math.sqrt(f * (1.0 - f) / n)
        assert abs((phases == k).mean() - f) < 4.5 * se + 1e-12, (k, f)


def steiner(half, run, vb, vm, vt, r) -> float:
    """The area of the inner parallel set of a polygon while it keeps all its edges: ``A -
    r L + r^2 (sum_convex cot(phi / 2) - sum_reflex (phi - pi) / 2)``, ``phi`` the interior
    angles."""
    vx, vy = _cell_vertices(0.0, half, run, vb, vm, vt)
    p = np.column_stack([vx, vy])
    edges = np.roll(p, -1, axis=0) - p
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    total = area - r * np.linalg.norm(edges, axis=1).sum()
    for i in range(len(p)):
        a, b = -edges[i - 1], edges[i]
        phi = math.atan2(b[0] * a[1] - b[1] * a[0], b @ a) % (2 * math.pi)
        total += r * r * (1 / math.tan(phi / 2) if phi < math.pi else -(phi - math.pi) / 2)
    return float(total)


def test_areas_of_the_inner_parallel_sets():
    # convex cells: the hexagons of the walls moved inward, and the integral of the chords
    for cell in ((0.75, 0.766, -0.643, 0.0, 0.643), (0.0, 1.0, -0.3, 0.0, 0.3)):
        for r in (0.0, 0.05, 0.1):
            exact = _offset_area(0.0, *cell, r)
            assert _chord_area(0.0, *cell, r, None) == pytest.approx(exact, rel=1e-12)
    # re-entrant cells (their reflex vertices give arcs): against the formula of the inner
    # parallel sets, exact while they keep all their edges
    for cell in ((1.0, -0.4, -0.9, 0.0, 0.9), (1.0, -0.4, -0.6, 0.0, 1.1)):
        for r in (0.05, 0.1, 0.2):
            assert _offset_area(0.0, *cell, r) == pytest.approx(steiner(*cell, r), rel=1e-12)
    # cut by the faces of a box: the parts on both sides of a line add up to the whole
    for cell in ((1.0, -0.4, -0.9, 0.0, 0.9), (0.6, -0.25, -0.5, 0.0, 0.7)):
        for r in (0.1, 0.3):
            whole = _offset_area(0.0, *cell, r, (-5.0, 5.0, -0.4, 5.0))
            for x in (-0.45, -0.1, 0.2):
                left = _offset_area(0.0, *cell, r, (-5.0, x, -0.4, 5.0))
                right = _offset_area(0.0, *cell, r, (x, 5.0, -0.4, 5.0))
                assert left + right == pytest.approx(whole, rel=1e-12, abs=1e-14)


def test_gradient_of_the_heights_of_the_cells():
    # the wet keel: cells 20 % lower at the backing (the lower face) than at the ridge
    model = honeycomb(length_ratio=3.76, angle=42.4, wall_thickness=0.1,
                      gradient=KEEL_GRADIENT)  # fmt: skip
    c = math.cos(math.radians(42.4))
    micro = model.generate(mg.Domain(size=(30.0, 60.0, 1.0)), seed=1)
    rows = micro.row_geometry()
    centre = np.array([micro._row(int(k))[1] for k in micro._box_rows()])  # side vertices
    low = rows["height"][(centre > 2.0) & (centre < 6.0)].mean()
    high = rows["height"][(centre > 54.0) & (centre < 58.0)].mean()
    assert low / high == pytest.approx((1 - KEEL_GRADIENT * 0.87) / (1 + KEEL_GRADIENT * 0.87),
                                       abs=0.01)  # fmt: skip
    inside = (centre > 0.0) & (centre < 60.0)
    assert rows["height"][inside].mean() == pytest.approx(2.0 * c, rel=0.02)
    # periodic: a whole number of rows, the lower and upper ends meeting across the face
    periodic = model.generate(mg.Domain(size=(30.0, 60.0, 1.0), periodic=True), seed=1)
    heights = periodic.row_geometry()["height"]
    assert len(heights) % 2 == 0 and heights.sum() == pytest.approx(2 * 60.0)
    assert heights.max() / heights.min() == pytest.approx((1 + KEEL_GRADIENT) / (1 - KEEL_GRADIENT),
                                                          rel=0.05)  # fmt: skip


def test_no_seam_across_the_faces_of_a_periodic_box():
    for params in (CONFIG, {"length_ratio": 2.0, "angle": -25.0, "wall_thickness": 0.12}):
        micro = honeycomb(**params).generate(mg.Domain(size=(7.0, 6.0, 5.0), periodic=True), seed=4)
        rng = np.random.default_rng(1)
        for axis in (0, 1):
            p = micro.domain.lower + rng.random((4000, 3)) * micro.domain.lengths
            lo, hi = p.copy(), p.copy()
            lo[:, axis] = micro.domain.lower[axis] + 1e-9
            hi[:, axis] = micro.domain.upper[axis] - 1e-9
            assert np.array_equal(micro.labels_at(lo), micro.labels_at(hi))
            assert np.mean(micro.phases_at(lo) == micro.phases_at(hi)) > 0.999


@pytest.mark.parametrize(
    "params",
    [
        CONFIG,
        {"angle": -20.0, "length_ratio": 2.0, "lining": 0.05},
        {"fill": True, "angle": 60.0},
        {"angle": 30.0},
    ],
)
def test_voxels_labels_and_implicit_functions_agree_with_point_queries(params):
    micro = honeycomb(**params).generate(mg.Domain(size=(6.0, 5.0, 2.0)), seed=6)
    shape = (60, 50, 3)
    image = micro.voxelize(shape)
    points = image.grid().center_points()
    assert np.array_equal(image.data.ravel(), micro.phases_at(points))
    assert np.array_equal(micro.labels(shape).data.ravel(), micro.labels_at(points))
    values = micro.phase_level_sets_at(points)
    assert sorted(values) == micro.implicit_phases()
    for k, f in values.items():
        assert np.all((f < 0) == (image.data.ravel() == k) | (np.abs(f) < 1e-9))
    # the functions of distances: slopes of 1 at most along a line
    line = np.column_stack([np.linspace(0.1, 5.9, 4001), np.full(4001, 2.3), np.full(4001, 1.0)])
    step = 5.8 / 4000
    for f in micro.phase_level_sets_at(line).values():
        assert np.abs(np.diff(f)).max() <= step * (1 + 1e-9)
    fraction = micro.voxelize(shape, supersampling=2)
    assert abs(float(fraction.data.mean()) - micro.phase_fractions()[WALL]) < 0.02


def test_configuration_errors():
    with pytest.raises(ValueError, match="close"):
        honeycomb(length_ratio=0.5, angle=-30.0)
    with pytest.raises(ValueError, match="lumen remains"):
        honeycomb(angle=80.0, wall_thickness=0.4)
    with pytest.raises(ValueError, match="angle"):
        honeycomb(angle=90.0)
    with pytest.raises(ValueError, match="gradient"):
        honeycomb(gradient=1.0)
    with pytest.raises(ValueError, match="wall_length"):
        SwellingHoneycomb(wall_length=0.0)


# -- homogenization -------------------------------------------------------------------------


def slab(model: SwellingHoneycomb, per_wall: int, periods=(1, 1)):
    """A voxel image of whole periods of a honeycomb, ``per_wall`` voxels across its walls
    (one voxel along the axis)."""
    pu, pv = model.period
    voxel = model.wall_thickness / per_wall
    domain = mg.Domain(size=(periods[0] * pu, periods[1] * pv, voxel), periodic=True)
    return model.generate(domain, seed=0).voxelize(voxel_size=voxel)


def test_fft_thin_walls_against_gibson_and_ashby():
    """Regular hexagons, t/l = 0.2, walls of 4 voxels: 0.905 of the moduli of Gibson and
    Ashby in both directions (the trend as t/l decreases: the slow test)."""
    model = honeycomb(length_ratio=1.0, angle=30.0, wall_thickness=0.2)
    image = slab(model, 4)
    out = homogenize(image, {0: Material(void=True), 1: Material(young=1.0, poisson=0.0)},
                     properties=["stiffness"])["stiffness.periodic"]  # fmt: skip
    reference = gibson_ashby(1.0, 30.0, 0.2)["E_u"]
    assert out["E1"] / reference == pytest.approx(0.905, abs=0.01)
    assert out["E2"] == pytest.approx(out["E1"], rel=0.01)


def test_fft_swelling_meets_levins_relation():
    """A swelling layer filling the cells (two phases): the effective swelling of the FFT
    solver is Levin's relation of its compliance, and the cells guide it across their long
    axis (the wet keel: h/l = 3.76 at 42.4 degrees, t/l = 0.2)."""
    model = honeycomb(length_ratio=3.76, angle=42.4, wall_thickness=0.2, fill=True)
    image = slab(model, 4, (1, 2))
    materials = {1: Material(young=1.0, poisson=0.3),
                 2: Material(young=0.01, poisson=0.45, expansion=1.0)}  # fmt: skip
    out = homogenize(image, materials, properties=["stiffness", "thermal_expansion"], tol=1e-10)
    stiffness = np.asarray(out["stiffness.periodic"]["tensor"])
    alpha = np.diag(np.asarray(out["thermal_expansion.periodic"]["tensor"]))
    fractions = {k: float(np.mean(image.data == k)) for k in (1, 2)}
    levin = levin_expansion(np.linalg.inv(stiffness), materials, fractions)
    np.testing.assert_allclose(alpha, levin[:3], rtol=1e-7, atol=1e-9)
    # across the long axis of the cells, more than the free swelling of the layer; along it,
    # little; along the cells (the walls continuous), little
    assert alpha[1] > 1.5 and abs(alpha[0]) < 0.3 and abs(alpha[2]) < 0.3


@pytest.mark.slow
def test_fft_moduli_tend_to_gibson_and_ashby_as_the_walls_thin():
    """Walls of 4 voxels. Regular hexagons, t/l = 0.2, 0.1 and 0.05: the Poisson's ratio of
    the FFT solver rises to the 1 of Gibson and Ashby (0.86, 0.96, 0.99), its moduli stay
    within 0.86 and 0.91 of theirs (the walls drawn in voxels). The empty wet keel cells:
    their anisotropy rises to the 30 of Eq. 1 (26.1 and 29.1 at t/l = 0.1 and 0.05)."""
    empty = {0: Material(void=True), 1: Material(young=1.0, poisson=0.0)}
    poisson = []
    for k in (0.2, 0.1, 0.05):
        model = honeycomb(length_ratio=1.0, angle=30.0, wall_thickness=k)
        out = homogenize(slab(model, 4), empty, properties=["stiffness"])["stiffness.periodic"]
        assert 0.85 < out["E1"] / gibson_ashby(1.0, 30.0, k)["E_u"] < 0.91
        poisson.append(out["nu12"])
    assert poisson[0] < poisson[1] < poisson[2] < 1.0 and poisson[2] > 0.985
    keel = []
    for k in (0.1, 0.05):
        model = honeycomb(length_ratio=3.764, angle=42.36, wall_thickness=k)
        out = homogenize(slab(model, 4), empty, properties=["stiffness"])["stiffness.periodic"]
        keel.append(out["E1"] / out["E2"])
    assert keel[0] < keel[1] < 30.0 and keel[1] > 28.5
