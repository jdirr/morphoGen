"""Aperiodic tilings (models.aperiodic): the struts along the edges of Penrose rhombi,
Ammann-Beenker tiles and golden rhombohedra (patches and periodic approximants, their exact
counts per period), of pinwheel triangles, planar or stacked in layers; the edges of the
tilings of the automata; the polygons split at their T-junctions; the stationarity of the
realizations against the closed forms of the infinite tilings (tiles and struts per unit
area or volume); the radius solved for a volume fraction; the stiffness of a frame."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.automata.tilings import GOLDEN, make_tiling, tile_edge
from morphogen.models.aperiodic import (
    HAT,
    HAT_VERTICES,
    PINWHEEL,
    SPECTRE,
    AperiodicTiling,
    clipped_length,
    hat_patch,
    hat_supertile,
    mean_tile,
    pinwheel_children,
    pinwheel_patch,
    polygon_framework,
    spectre_patch,
    spectre_supertile,
)


def planar(size) -> mg.Domain:
    return mg.Domain(size=(size, size, 0.4), periodic=False)


# -- the edges of the tilings ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "periodic", "approximant", "coordination"),
    [
        ("hexagonal", True, None, 3.0),
        ("square", True, None, 4.0),
        ("triangular", True, None, 6.0),
        ("penrose", True, 3, 4.0),
        ("ammann_beenker", True, 2, 4.0),
    ],
)
def test_edges_of_periodic_planar_tilings(name, periodic, approximant, coordination):
    """Every edge once: on a torus, ``2 E / V`` is the coordination of the tiling, exactly."""
    if approximant is None:
        size = (6.0, 6.0, 1.0)
    else:
        from morphogen.automata.tilings import approximant_period

        period = approximant_period(name, approximant)
        size = (period[0], period[1], 1.0)
    tiling = make_tiling(name, size, 1.0, periodic=periodic, approximant=approximant,
                         rng=np.random.default_rng(1))  # fmt: skip
    ends, ids = tiling.edges()
    assert ends.shape == (len(ids), 2, 3)
    assert 2 * len(ids) / len(np.unique(ids)) == pytest.approx(coordination)
    assert np.allclose(ends[:, :, 2], 0.5)  # the middle plane of the box
    pairs = {tuple(sorted(p)) for p in ids.tolist()}
    assert len(pairs) == len(ids)


def test_edges_of_golden_rhombohedra():
    tiling = make_tiling("icosahedral", (5.0, 5.0, 5.0), 1.0, dims=3, periodic=False,
                         rng=np.random.default_rng(2))  # fmt: skip
    ends, _ = tiling.edges()
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    np.testing.assert_allclose(lengths, tile_edge("icosahedral", 1.0), rtol=1e-12)
    with pytest.raises(ValueError, match="edges"):
        make_tiling("bcc", (3.0, 3.0, 3.0), 1.0, dims=3).edges()


# -- periodic approximants ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "order", "periods", "kinds"),
    [
        ("penrose", 2, 1, (22, 14)),
        ("penrose", 3, 1, (58, 36)),
        ("ammann_beenker", 2, 1, (17, 24)),  # Pell numbers: 17/24 tends to 1/√2
        ("ammann_beenker", 3, 1, (99, 140)),
        ("icosahedral", 1, 2, (160, 96)),  # 20 prolate and 12 oblate rhombohedra per cube
    ],
)
def test_approximants(name, order, periods, kinds):
    """The tiles of a period of an approximant: its exact counts of each kind (ratios of
    Fibonacci or Pell numbers tending to τ and 1/√2), as many vertices as tiles, and 4
    struts (6 for rhombohedra) at every vertex, the period fitted without any stretch."""
    model = AperiodicTiling(tiling=name, edge=1.0, radius=0.05, approximant=order)
    period = model.period()
    size = period * periods if name == "icosahedral" else np.r_[period[:2] * periods, 0.4]
    micro = model.generate(mg.Domain(size=tuple(size), periodic=True), seed=3)
    s = micro.metadata["summary"]
    names = [k for k in s if k.startswith("tiles_")]
    assert tuple(s[k] for k in names) == kinds and s["tiles"] == sum(kinds)
    assert s["nodes"] == s["tiles"]
    assert s["coordination"] == (6.0 if name == "icosahedral" else 4.0)
    assert s["stretch"] < 1e-12 and s["periods"] == [periods] * len(s["periods"])
    np.testing.assert_allclose(s["mean_strut_length"], 1.0, rtol=1e-12)


def test_approximant_fitted_to_the_box():
    model = AperiodicTiling(tiling="penrose", edge=1.0, radius=0.05, approximant=3)
    period = model.period()
    box = (1.03 * period[0], 0.98 * period[1], 0.4)
    s = model.generate(mg.Domain(size=box, periodic=True), seed=1).metadata["summary"]
    assert s["stretch"] == pytest.approx(0.03)
    assert s["tiles"] == 94


def test_window_of_an_approximant():
    """A non-periodic domain cut from whole periods of an approximant: its tiles keep their
    edges, whatever the size of the domain."""
    model = AperiodicTiling(tiling="penrose", edge=1.0, radius=0.05, approximant=3)
    micro = model.generate(planar(12.0), seed=3)
    lengths = np.linalg.norm(micro.segments.end - micro.segments.start, axis=1)
    np.testing.assert_allclose(lengths, 1.0, rtol=1e-12)
    assert micro.metadata["summary"]["stretch"] == 0.0


def test_stacked_layers_of_an_approximant():
    """Prisms over the tiles: a copy of the planar framework per layer, joined at every
    vertex, 6 struts at a vertex on the 3-torus."""
    model = AperiodicTiling(tiling="ammann_beenker", edge=1.0, radius=0.05, approximant=2,
                            dimension=3, layer_height=0.8)  # fmt: skip
    period = model.period()
    micro = model.generate(mg.Domain(size=(period[0], period[1], 2.4), periodic=True), seed=2)
    s = micro.metadata["summary"]
    assert s["layers"] == 3 and s["layer_height"] == pytest.approx(0.8)
    assert s["nodes"] == 3 * 41 and s["struts"] == 3 * 82 + 3 * 41
    assert s["coordination"] == 6.0
    frame = mg.design.frames.Framework.from_dict(micro.metadata["framework"])
    lengths = np.sort(np.unique(np.round(np.linalg.norm(frame.vectors(), axis=1), 9)))
    np.testing.assert_allclose(lengths, [0.8, 1.0])


def test_frame_of_an_icosahedral_approximant():
    model = AperiodicTiling(tiling="icosahedral", edge=1.0, radius=0.06, approximant=1,
                            frame_stiffness=True)  # fmt: skip
    size = tuple(2 * model.period())
    s = model.generate(mg.Domain(size=size, periodic=True), seed=4).metadata["summary"]
    c11, c22, c33 = s["frame_C11"], s["frame_C22"], s["frame_C33"]
    assert c11 > 0 and c22 == pytest.approx(c11, rel=1e-6) and c33 == pytest.approx(c11, rel=1e-6)


def test_frames_without_a_period():
    """The stiffness read inside a window (module docstring of networks): Penrose rhombi
    against a periodic approximant of high order, the icosahedral tiling against one of its
    approximants, and the hats, spectres and pinwheel triangles, which have none."""
    radius = 0.05
    model = AperiodicTiling(tiling="penrose", radius=radius, approximant=6, frame_stiffness=True)
    period = model.period()
    cell = mg.Domain(size=(period[0], period[1], 0.4), periodic=True)
    exact = model.generate(cell, seed=1).metadata["summary"]
    assert "frame_gap" not in exact and exact["frame_anisotropy"] < 0.005
    window = AperiodicTiling(tiling="penrose", radius=radius, frame_stiffness=True)
    micro = window.generate(planar(45.0), seed=1)
    s = micro.metadata["summary"]
    assert s["frame_young"] == pytest.approx(exact["frame_young"], rel=0.01)
    assert s["frame_poisson"] == pytest.approx(exact["frame_poisson"], abs=0.004)
    for key in ("frame_stretching", "frame_nonaffinity", "frame_affinity"):
        assert s[key] == pytest.approx(exact[key], rel=0.03)
    assert s["frame_young_per_density"] == pytest.approx(exact["frame_young_per_density"], rel=0.01)
    assert 0 < s["frame_gap"] < 0.05 and s["frame_anisotropy"] < 0.02
    lower, upper = np.array(micro.metadata["window"])
    np.testing.assert_allclose(upper - lower, [45.0, 45.0, 0.4])
    solid = AperiodicTiling(tiling="icosahedral", radius=0.08, approximant=3, frame_stiffness=True)
    exact = solid.generate(mg.Domain(size=tuple(solid.period())), seed=1).metadata["summary"]
    solid = AperiodicTiling(tiling="icosahedral", radius=0.08, frame_stiffness=True)
    s = solid.generate(mg.Domain.cube(9.0, periodic=False), seed=1).metadata["summary"]
    assert s["frame_young"] == pytest.approx(exact["frame_young"], rel=0.12)
    assert s["frame_poisson"] == pytest.approx(exact["frame_poisson"], abs=0.005)
    found = {}
    for name, size in (("hat", 70.0), ("spectre", 45.0), ("pinwheel", 60.0)):
        model = AperiodicTiling(tiling=name, radius=radius, frame_stiffness=True)
        s = model.generate(planar(size), seed=2).metadata["summary"]
        found[name] = s["frame_poisson"]
        assert s["frame_anisotropy"] < 0.1, name
    assert found["hat"] == pytest.approx(-0.04, abs=0.03)
    assert found["spectre"] == pytest.approx(0.02, abs=0.04)
    assert found["pinwheel"] == pytest.approx(0.275, abs=0.07)


# -- stationary patches ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["penrose", "ammann_beenker", "pinwheel", "hat", "spectre"])
def test_patches_against_the_infinite_tiling(name):
    """The tiles and the length of the struts per unit area of patches, averaged over
    realizations, against those of the infinite tiling: the offsets of the grids drawn on
    their torus (the pinwheel: a supertile placed and turned at random) make the windows
    stationary."""
    model = AperiodicTiling(tiling=name, edge=1.0, radius=0.05)
    theory = model.theory()
    tiles, length = [], []
    for seed in range(6):
        s = model.generate(planar(16.0), seed=seed).metadata["summary"]
        tiles.append(s["tiles"] / 256.0)
        length.append(s["strut_length_per_area"])
    assert np.mean(length) == pytest.approx(theory["strut_length_per_area"], rel=0.012)
    assert np.mean(tiles) == pytest.approx(theory["tile_density"], rel=0.03)


def test_icosahedral_patches_against_the_infinite_tiling():
    model = AperiodicTiling(tiling="icosahedral", edge=1.0, radius=0.05)
    theory = model.theory()
    length = []
    for seed in range(5):
        domain = mg.Domain.cube(9.0, periodic=False)
        length.append(model.generate(domain, seed=seed).metadata["summary"]["strut_length_density"])
    assert np.mean(length) == pytest.approx(theory["strut_length_density"], rel=0.025)
    assert theory["coordination"] == 6.0 and theory["share_prolate"] == pytest.approx(
        GOLDEN / (1 + GOLDEN)
    )


def test_closed_forms():
    """``L_A = P / (2 a)`` and the vertices of rhombus tilings, as many as the tiles."""
    penrose = AperiodicTiling(tiling="penrose", edge=2.0, radius=0.1).theory()
    area = 4.0 * (GOLDEN * math.sin(0.4 * math.pi) + math.sin(0.2 * math.pi)) / (1 + GOLDEN)
    assert penrose["tile_density"] == pytest.approx(1.0 / area)
    assert penrose["vertex_density"] == penrose["tile_density"]
    assert penrose["strut_length_per_area"] == pytest.approx(4.0 * 2.0 / (2.0 * area))
    assert penrose["area_fraction_first_order"] == pytest.approx(0.2 * 8.0 / (2.0 * area))
    pinwheel = AperiodicTiling(tiling="pinwheel", edge=1.0, radius=0.1).theory()
    assert pinwheel["strut_length_per_area"] == pytest.approx((3 + math.sqrt(5)) / 2)
    stacked = AperiodicTiling(tiling="penrose", edge=1.0, radius=0.05, dimension=3,
                              layer_height=0.5).theory()  # fmt: skip
    a = mean_tile("penrose")
    assert stacked["strut_length_density"] == pytest.approx(2.0 / (a * 0.5) + 1.0 / a)
    assert stacked["volume_fraction_first_order"] == pytest.approx(
        math.pi * 0.05**2 * stacked["strut_length_density"]
    )


def test_volume_fraction_solved():
    model = AperiodicTiling(tiling="penrose", edge=1.0, volume_fraction=0.12, approximant=3,
                            dimension=3)  # fmt: skip
    period = model.period()
    micro = model.generate(mg.Domain(size=(period[0], period[1], 2.0), periodic=True), seed=5)
    fraction = micro.voxelize(voxel_size=0.04).data.mean()
    assert fraction == pytest.approx(0.12, abs=0.006)


def test_same_seed_same_realization():
    model = AperiodicTiling(tiling="penrose", edge=1.0, radius=0.08)
    a = model.generate(planar(6.0), seed=7).metadata["framework"]
    b = model.generate(planar(6.0), seed=7).metadata["framework"]
    c = model.generate(planar(6.0), seed=8).metadata["framework"]
    assert a == b and a != c
    given = AperiodicTiling(tiling="penrose", edge=1.0, radius=0.08,
                            offsets=(0.1, 0.2, -0.3, 0.25, -0.25))  # fmt: skip
    u = given.generate(planar(6.0), seed=1).metadata
    v = given.generate(planar(6.0), seed=2).metadata
    assert u["framework"] == v["framework"] and u["offsets"] == [0.1, 0.2, -0.3, 0.25, -0.25]


@pytest.mark.parametrize("name", ["sun", "star"])
def test_penrose_patterns_of_fivefold_symmetry(name):
    """The sun and the star: the domain holds their centre, wherever it lies, and the whole
    patch is its own image by the turns of 72° about it; five thick rhombi meet there."""
    from scipy.spatial import cKDTree

    model = AperiodicTiling(tiling="penrose", radius=0.05, pattern=name)
    domain = mg.Domain(size=(24.0, 24.0, 0.4), origin=(3.0, -7.0, 0.0), periodic=False)
    micro = model.generate(domain, seed=1)
    other = model.generate(domain, seed=2)
    assert micro.metadata["framework"] == other.metadata["framework"]
    x = np.array(micro.metadata["framework"]["nodes"])[:, :2]
    x = x - np.mean(micro.metadata["window"], axis=0)[:2]
    distance = np.linalg.norm(x, axis=1)
    near = np.sort(distance)
    assert near[0] < 1e-9 and near[1:6] == pytest.approx(1.0) and near[6] > 1.5
    c, s = math.cos(0.4 * math.pi), math.sin(0.4 * math.pi)
    turned = x[distance < 11.0] @ np.array([[c, s], [-s, c]])
    assert len(turned) > 400 and cKDTree(x).query(turned)[0].max() < 1e-9


def test_patterns_and_offsets_refused():
    for options, message in (
        ({"pattern": "moon"}, "one of"),
        ({"pattern": "sun", "tiling": "ammann_beenker"}, "of the Penrose tiling"),
        ({"pattern": "sun", "approximant": 3}, "no approximant"),
        ({"pattern": "sun", "offsets": (0.2,) * 5}, "in place of the offsets"),
        ({"offsets": (0.1,) * 5}, "sum to an integer, got 0.5"),
    ):
        with pytest.raises(ValueError, match=message):
            AperiodicTiling(**{"tiling": "penrose", "radius": 0.05, **options})


# -- substitution tilings ----------------------------------------------------------------------


def test_pinwheel_substitution():
    """Five triangles of the same shape, ``1/√5`` as large, filling their parent, two of
    them mirror images of the three others."""
    children = pinwheel_children(PINWHEEL[None])
    assert children.shape == (5, 3, 2)
    for t in children:
        legs = sorted(np.linalg.norm(t[1:] - t[0], axis=1))
        np.testing.assert_allclose(legs, [1 / math.sqrt(5), 2 / math.sqrt(5)], rtol=1e-12)
        assert np.dot(t[1] - t[0], t[2] - t[0]) == pytest.approx(0.0, abs=1e-12)
    u, v = children[:, 1] - children[:, 0], children[:, 2] - children[:, 0]
    signs = np.sign(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    assert sorted(signs.tolist()) == [-1, -1, 1, 1, 1] or sorted(signs.tolist()) == [
        -1,
        -1,
        -1,
        1,
        1,
    ]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    assert area == pytest.approx(1.0)


def test_pinwheel_patch_covers_the_disc_once():
    rng = np.random.default_rng(3)
    triangles, hands = pinwheel_patch(5.0, 1.0, rng)
    t = np.array(triangles)
    points = rng.uniform(-5, 5, (6000, 2))
    points = points[np.linalg.norm(points, axis=1) < 5.0]

    def side(a, b, p):
        return (b[:, 0] - a[:, 0]) * (p[:, None, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            p[:, None, 0] - a[:, 0]
        )

    s = [side(t[:, i], t[:, (i + 1) % 3], points) for i in range(3)]
    inside = (np.all([x >= 0 for x in s], axis=0)) | (np.all([x <= 0 for x in s], axis=0))
    assert np.all(inside.sum(axis=1) == 1)
    assert abs(int(hands.sum()) - len(hands) / 2) < 0.15 * len(hands)
    directions = np.round(np.degrees(np.arctan2(*(t[:, 2] - t[:, 0]).T[::-1])) % 360, 3)
    assert len(np.unique(directions)) > 8  # the orientations of the pinwheel are many


def _area(p) -> float:
    return 0.5 * float(p[:, 0] @ np.roll(p[:, 1], -1) - p[:, 1] @ np.roll(p[:, 0], -1))


def test_spectre():
    """Fourteen unit edges and the area 3 + 3√3; the supertiles of the substitution hold 9,
    71 and 559 spectres (x_{n+1} = 8 x_n - x_{n-1}, the inflation 4 + √15 in area), never
    mirrored, the second spectre of each Mystic turned by 30° (1, 8 and 63 of them, a share
    tending to (5 - √15) / 10)."""
    edges = np.linalg.norm(np.roll(SPECTRE, -1, axis=0) - SPECTRE, axis=1)
    np.testing.assert_allclose(edges, 1.0, rtol=1e-12)
    assert _area(SPECTRE) == pytest.approx(3 + 3 * math.sqrt(3))
    counts, odd = [], []
    for level in (1, 2, 3):
        transforms, kinds = spectre_supertile(level)
        np.testing.assert_allclose(np.linalg.det(transforms[:, :2, :2]), 1.0, rtol=1e-12)
        counts.append(len(kinds))
        odd.append(int(kinds.sum()))
    assert counts == [9, 71, 559] and odd == [1, 8, 63]
    angles = []
    for t, k in zip(*spectre_supertile(2), strict=True):
        turn = math.degrees(math.atan2(t[1, 0], t[0, 0])) % 60
        angles.append((round(turn, 6) % 60, k))
    assert all((a == 0.0) == (k == 0) or a in (0.0, 30.0) for a, k in angles)
    assert {a for a, k in angles if k == 1} == {30.0} and {a for a, k in angles if k == 0} == {0.0}


def test_hat():
    """Eight kites (area 8√3, sides 1 and √3); the H metatiles of the substitution hold 4,
    25, 169 and 1156 hats (the squares of Fibonacci numbers), 1, 3, 22 and 147 of them
    reflected, all of the same size."""
    assert _area(HAT) == pytest.approx(8 * math.sqrt(3))
    sides = np.linalg.norm(np.roll(HAT_VERTICES, -1, axis=0) - HAT_VERTICES, axis=1)
    assert sorted(np.round(sides, 9)) == [1.0] * 8 + [round(math.sqrt(3), 9)] * 6
    counts, mirrored = [], []
    for level in (1, 2, 3, 4):
        transforms, kinds = hat_supertile(level)
        np.testing.assert_allclose(np.abs(np.linalg.det(transforms[:, :2, :2])), 0.25)
        counts.append(len(kinds))
        mirrored.append(int(kinds.sum()))
    assert counts == [4, 25, 169, 1156] and mirrored == [1, 3, 22, 147]
    polygons, kinds = hat_patch(6.0, 1.0, np.random.default_rng(2))
    frame = polygon_framework(polygons, 1e-9)
    lengths = np.unique(np.round(np.linalg.norm(frame.vectors(), axis=1), 9))
    np.testing.assert_allclose(lengths, [1.0, math.sqrt(3)])  # edge to edge: kite edges


def test_spectre_patch_covers_the_disc_once():
    rng = np.random.default_rng(4)
    polygons, kinds = spectre_patch(6.0, 1.0, rng)
    assert len(polygons) == len(kinds) and all(len(p) == 14 for p in polygons)
    points = rng.uniform(-6, 6, (1500, 2))
    points = points[np.linalg.norm(points, axis=1) < 6.0]

    def inside(point, poly):
        x, y = point
        crossings = 0
        for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            if (y1 > y) != (y2 > y) and x1 + (y - y1) * (x2 - x1) / (y2 - y1) > x:
                crossings += 1
        return crossings % 2 == 1

    counts = [sum(inside(q, p) for p in polygons) for q in points]
    assert set(counts) == {1}
    frame = polygon_framework(polygons, 1e-9)
    np.testing.assert_allclose(np.linalg.norm(frame.vectors(), axis=1), 1.0, rtol=1e-9)


def test_polygons_split_at_their_t_junctions():
    """A square beside two half squares: the side of the square holds the vertex of the
    others, so that it is split in two struts."""
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    halves = [np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 0.5], [1.0, 0.5]]),
              np.array([[1.0, 0.5], [2.0, 0.5], [2.0, 1.0], [1.0, 1.0]])]  # fmt: skip
    frame = polygon_framework([square, *halves], 1e-9)
    assert frame.n_nodes == 8 and frame.n_bars == 10
    lengths = np.sort(np.linalg.norm(frame.vectors(), axis=1))
    np.testing.assert_allclose(lengths, [0.5] * 4 + [1.0] * 6)


def test_clipped_length():
    start = np.array([[-1.0, 0.5, 0.5], [0.2, 0.2, 0.2], [2.0, 2.0, 2.0]])
    end = np.array([[2.0, 0.5, 0.5], [0.4, 0.2, 0.2], [3.0, 2.0, 2.0]])
    assert clipped_length(start, end, np.zeros(3), np.ones(3)) == pytest.approx(1.2)


# -- validation --------------------------------------------------------------------------------


def test_validation():
    with pytest.raises(ValueError, match="tiling"):
        AperiodicTiling(tiling="hexagonal", radius=0.1)
    with pytest.raises(ValueError, match="radius"):
        AperiodicTiling(tiling="penrose", edge=1.0, radius=0.6)
    with pytest.raises(ValueError, match="dimension 3"):
        AperiodicTiling(tiling="icosahedral", radius=0.1, dimension=2)
    with pytest.raises(ValueError, match="layer_height"):
        AperiodicTiling(tiling="penrose", radius=0.1, layer_height=1.0)
    with pytest.raises(ValueError, match="approximant"):
        AperiodicTiling(tiling="pinwheel", radius=0.1, approximant=2)
    with pytest.raises(ValueError, match="approximant"):
        AperiodicTiling(tiling="spectre", radius=0.1, approximant=1)
    with pytest.raises(ValueError, match="non-periodic"):
        AperiodicTiling(tiling="hat", radius=0.1).generate(mg.Domain.cube(4.0), seed=1)
    with pytest.raises(ValueError, match="offsets"):
        AperiodicTiling(tiling="penrose", radius=0.1, offsets=(0.1, 0.2))
    with pytest.raises(ValueError, match="approximant"):
        AperiodicTiling(tiling="penrose", radius=0.1).generate(mg.Domain.cube(4.0), seed=1)
    with pytest.raises(ValueError, match="non-periodic"):
        AperiodicTiling(tiling="pinwheel", radius=0.1).generate(mg.Domain.cube(4.0), seed=1)
