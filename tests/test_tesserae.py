"""Tesserae: the tessellated cartilage of sharks and rays (Jayasankar et al. 2017): the
cells and their joints, exact; the area fractions of the regular tilings (Table A.1); the
modified rule of mixtures; the fibres of the joints; the layers of the mat; its stiffness
by the FFT solver between the bounds of Voigt and Reuss and near the rule of mixtures where
it holds."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.models import Microstructure, model_from_config
from morphogen.models.planar import PlanarCells
from morphogen.models.tesserae import (
    CORE,
    JOINTS,
    OUTSIDE,
    PERICHONDRIUM,
    REGULAR,
    TILES,
    TILINGS,
    Tesserae,
    TileCells,
    _lattice,
    rule_of_mixtures,
    tile_area,
    tile_fraction,
    tile_side,
)
from morphogen.orientations import euler_to_matrix

CONFIGS = {
    "hexagonal": {"tile_size": 2.0, "joint_width": 0.2},
    "square": {"tiling": "square", "tile_size": 2.0, "joint_width": 0.2, "disorder": 0.1},
    "triangular": {"tiling": "triangular", "tile_size": 2.0, "joint_width": 0.15,
                   "core_thickness": 3.0, "perichondrium_thickness": 0.5},
    "voronoi": {"tiling": "voronoi", "tile_size": 1.5, "joint_width": 0.1, "tile_thickness": 2.0},
    "laguerre": {"tiling": "laguerre", "tile_size": 1.5, "joint_width": 0.1,
                 "size_dispersion": 0.4, "core_thickness": 2.0},
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("periodic", [True, False])
def test_config_and_json_round_trips(name, periodic):
    """The checks of every model (tests/test_models_base.py)."""
    model = model_from_config({"type": "tesserae", **CONFIGS[name]})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == "tesserae" and a.metadata["phases"]
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)
    assert set(np.unique(a.data)) <= set(model.active_phases())


def _whole_cells(tiling: str, reps=(2, 2), size: float = 1.0):
    """A periodic box of whole regular cells (the tiles regular)."""
    cell, _ = _lattice(tiling, size)
    return mg.Domain(size=(cell[0] * reps[0], cell[1] * reps[1], 0.1))


@pytest.mark.parametrize("tiling", REGULAR)
def test_regular_tilings_table_a1(tiling):
    """The regular tilings of Jayasankar et al. (2017), Table A.1: cells of the area of a
    square of ``tile_size``, the tile of side ``L`` grown by ``t`` (the composite cell of
    the article), the fraction of the mat in the tiles; exact on the polygons of a
    realization, and against Monte Carlo."""
    g = 0.08
    model = Tesserae(tiling=tiling, tile_size=1.0, joint_width=g)
    domain = _whole_cells(tiling, (3, 3))
    micro = model.generate(domain, seed=1)
    cells, tiles = micro.areas()
    assert np.allclose(cells, 1.0, rtol=1e-12)
    side, t = tile_side(tiling, 1.0, g), 0.5 * g
    assert np.allclose(tiles, tile_area(tiling, side), rtol=1e-12)
    composite = {
        "triangular": math.sqrt(3) / 4 * (side + 2 * t / math.tan(math.pi / 6)) ** 2,
        "square": (side + 2 * t) ** 2,
        "hexagonal": 1.5 * math.sqrt(3) * (side + t / math.sin(math.pi / 3)) ** 2,
    }
    assert composite[tiling] == pytest.approx(1.0, rel=1e-12)  # fmt: skip
    theory = model.theory()
    assert theory["tile_fraction"] == pytest.approx(tile_fraction(tiling, side, t), rel=1e-14)
    assert micro.joint_fraction() == pytest.approx(theory["joint_fraction"], rel=1e-10)
    rng = np.random.default_rng(2)
    n = 300_000
    pts = domain.lower + rng.random((n, 3)) * domain.lengths
    frac = float(np.mean(micro.phases(pts) == JOINTS))
    se = math.sqrt(frac * (1 - frac) / n)
    assert frac == pytest.approx(theory["joint_fraction"], abs=4 * se)
    # the joint of a triangle: 3 (2 L + 2 h1) t / 2, h1 = t / tan 30 (the composite less
    # the tile; Table A.1 prints h1 for 2 h1)
    if tiling == "triangular":
        h1 = t / math.tan(math.pi / 6)
        joint = 1.0 - tile_area(tiling, side)
        assert joint == pytest.approx(3 * (2 * side + 2 * h1) * t / 2, rel=1e-12)


@pytest.mark.parametrize("tiling", ["voronoi", "laguerre"])
def test_random_tilings(tiling):
    """Cells of hard-core germs, and the power cells of discs of random radii (larger
    discs, larger tiles): their distances to the sides against brute force, their joint
    fraction exact on the polygons and against Monte Carlo."""
    model = Tesserae(tiling=tiling, tile_size=1.0, joint_width=0.06, size_dispersion=0.5)
    domain = mg.Domain(size=(10.0, 10.0, 0.2))
    micro = model.generate(domain, seed=5)
    cells = micro.cells
    rng = np.random.default_rng(3)
    q = rng.random((2000, 2)) * 10.0
    power = ((q[:, None] - cells.positions[None]) ** 2).sum(-1) - np.tile(
        cells.weights, len(cells.shifts))[None]  # fmt: skip
    own = power.argmin(axis=1)
    gap = np.linalg.norm(cells.positions[None] - cells.positions[own][:, None], axis=2)
    side = (power - power[np.arange(len(q)), own][:, None]) / (2 * np.where(gap > 0, gap, 1))
    side[np.arange(len(q)), own] = np.inf
    cell, _, _, dist = cells.locate(q)
    assert np.array_equal(cell, own % cells.n) and np.allclose(dist, side.min(axis=1))
    if tiling == "voronoi":  # the same as the cells of the planar models
        label, d2 = PlanarCells(micro.germs, [10.0, 10.0], True).locate(q)
        assert np.array_equal(label, cell) and np.allclose(d2, dist)
    areas, _ = micro.areas()
    assert areas.sum() == pytest.approx(100.0, rel=1e-10) and len(micro.germs) == 100
    if tiling == "laguerre":
        r = np.sqrt(micro.weights)
        assert np.corrcoef(r, areas)[0, 1] > 0.6
    n = 300_000
    pts = domain.lower + rng.random((n, 3)) * domain.lengths
    frac = float(np.mean(micro.phases(pts) == JOINTS))
    se = math.sqrt(frac * (1 - frac) / n)
    assert frac == pytest.approx(micro.joint_fraction(), abs=4 * se)


def test_poisson_cells_first_order():
    """Poisson germs: to first order in the joint width, the joints take ``g L_A`` of the
    mat, the sides of the cells ``L_A = 2 sqrt(lambda)`` long per unit area."""
    model = Tesserae(tiling="voronoi", regularity=0.0, tile_size=1.0, joint_width=0.01)
    fractions = [
        model.generate(mg.Domain(size=(20.0, 20.0, 0.1)), seed=s).joint_fraction() for s in range(4)
    ]
    assert np.mean(fractions) == pytest.approx(model.theory()["joint_fraction_first_order"],
                                               rel=0.03)  # fmt: skip


def test_rule_of_mixtures():
    """The modified rule of mixtures of Jayasankar et al. (2017), as printed in their
    Appendix A: at t / sqrt(A) = 0.002 and E1 / E2 = 23.3 (the joints 30 times softer across
    their fibres), the hexagons keep 92.22 % of the modulus of the tiles, as in the
    article; the triangles and the squares 90.69 and 91.51 % (the article prints 90.77 and
    91.45 %). At t / sqrt(A) = 0.01 and E1 / E2 = 25: 70.8 % for the hexagons (as in its
    conclusions) and 67.1 % for the squares (66.7 % printed)."""
    values = {}
    for tiling in ("triangular", "square", "hexagonal"):
        side = 1.0
        t = 0.002 * math.sqrt(tile_area(tiling, side))
        values[tiling] = 100 * rule_of_mixtures(tiling, side, t, 23.3, 1.0, 1 / 30) / 23.3
    assert values["hexagonal"] == pytest.approx(92.22, abs=0.005)
    assert values["triangular"] == pytest.approx(90.69, abs=0.005)
    assert values["square"] == pytest.approx(91.51, abs=0.005)
    assert abs(values["triangular"] - 90.77) < 0.1 and abs(values["square"] - 91.45) < 0.1
    worst = {}
    for tiling in ("square", "hexagonal"):
        t = 0.01 * math.sqrt(tile_area(tiling, 1.0))
        worst[tiling] = 100 * rule_of_mixtures(tiling, 1.0, t, 25.0, 1.0, 1 / 30) / 25.0
    assert round(worst["hexagonal"], 1) == 70.8 and round(worst["square"], 1) == 67.1
    for tiling in ("triangular", "square", "hexagonal"):
        assert rule_of_mixtures(tiling, 1.0, 0.0, 23.3, 1.0, 0.1) == pytest.approx(23.3)
        assert rule_of_mixtures(tiling, 1.0, 0.05, 2.0, 2.0, 2.0) == pytest.approx(2.0)


@pytest.mark.parametrize("tiling", TILINGS)
def test_joint_labels_and_fibres(tiling):
    """Each joint between two tiles is a label; its third crystal axis, along its fibres,
    is normal to the side of the cells it lies on, in the plane of the mat."""
    model = Tesserae(tiling=tiling, tile_size=1.0, joint_width=0.08, axis=1)
    micro = model.generate(mg.Domain(size=(5.0, 0.2, 5.0)), seed=2)
    cells = micro.cells
    fibres = euler_to_matrix(micro.orientations)[:, 2, :]
    n = micro.n_cells
    for i, (poly, tags) in enumerate(cells.polygons):
        for k, tag in enumerate(tags):
            side = poly[(k + 1) % len(poly)] - poly[k]
            if tag < 0 or np.linalg.norm(side) < 1e-9:
                continue
            key = cells.edge_key(np.array([cells.home * n + i]), np.array([tag]))
            e = int(cells.edge_index(key)[0])
            f = fibres[n + e]
            assert abs(f[1]) < 1e-12  # in the plane of the mat (normal: y)
            assert abs(f[0] * side[0] + f[2] * side[1]) < 1e-9 * np.linalg.norm(side)
    img, lab = micro.voxelize((200, 1, 200)), micro.labels((200, 1, 200))
    assert np.array_equal(micro.cell_phases[lab.data], img.data)
    joints = lab.data[img.data == JOINTS]
    assert joints.min() >= n and joints.max() < n + micro.n_edges
    if tiling in REGULAR:
        assert len(np.unique(joints)) == micro.n_edges  # every joint in the image


def test_layers_of_the_mat():
    """Along the axis, from the base: the cartilage core, the tiles, the perichondrium and
    the outside; the implicit functions negative in their phase only."""
    model = Tesserae(tiling="voronoi", tile_size=1.0, joint_width=0.08, core_thickness=0.6,
                     tile_thickness=0.3, perichondrium_thickness=0.1)  # fmt: skip
    assert set(model.active_phases()) == {JOINTS, TILES, CORE, PERICHONDRIUM, OUTSIDE}
    assert not model.has_level_set
    for periodic in (True, False):
        domain = mg.Domain(size=(3.0, 3.0, 1.2), periodic=periodic)
        micro = model.generate(domain, seed=1)
        img = micro.voxelize((60, 60, 120)).data
        z = img.mean(axis=(0, 1))
        layer = {CORE: (0, 60), TILES: (60, 90), PERICHONDRIUM: (90, 100), OUTSIDE: (100, 120)}
        for phase, (a, b) in layer.items():
            if phase == TILES:
                assert np.all(np.isin(img[:, :, a:b], [JOINTS, TILES]))
            else:
                assert np.all(img[:, :, a:b] == phase)
        rng = np.random.default_rng(1)
        pts = domain.lower + rng.random((20_000, 3)) * domain.lengths
        ph = micro.phases(pts)
        levels = micro.phase_level_sets_at(pts)
        phases = micro.implicit_phases()
        assert phases == [JOINTS, TILES, CORE, PERICHONDRIUM, OUTSIDE]
        which = np.array(phases)[np.argmin(np.column_stack([levels[k] for k in phases]), 1)]
        assert np.array_equal(which, ph)
        assert z.shape == (120,)
    # the tiles up to the top of the box by default: two phases, one level set
    plain = Tesserae(tile_size=1.0, joint_width=0.08)
    assert plain.has_level_set and set(plain.active_phases()) == {JOINTS, TILES}
    micro = plain.generate(_whole_cells("hexagonal", (2, 3)), seed=1)
    img = micro.voxelize((100, 100, 2))
    ls = micro.level_set(grid=img.grid()).data
    assert np.mean((ls < 0) == (img.data == TILES)) > 0.999
    with pytest.raises(ValueError, match="no room"):
        Tesserae(core_thickness=1.0).generate(mg.Domain(size=(4.0, 4.0, 1.0)))
    with pytest.raises(ValueError, match="joint_width"):
        Tesserae(tile_size=1.0, joint_width=1.5)
    with pytest.raises(ValueError, match="tiling"):
        Tesserae(tiling="pentagonal")


def test_cells_of_small_periodic_boxes():
    """The cells see the eight images of the germs, their own too (a tile and its image are
    two tiles of the periodic mat): in a box of two germs, each cell a rectangle bounded by
    two images of the other and two of its own, four joints; a box of one square tile."""
    cells = TileCells([[0.25, 0.5], [0.75, 0.5]], None, [1.0, 1.0], True)
    assert len(cells.edges) == 4
    _, across, key, dist = cells.locate(np.array([[0.05, 0.5], [0.45, 0.5], [0.25, 0.97]]))
    assert np.array_equal(across, [1, 1, 0]) and len(set(key)) == 3
    assert np.allclose(dist, [0.05, 0.05, 0.03])
    assert np.allclose(cells.areas(0.1)[0], 0.5)
    one = Tesserae(tiling="square", tile_size=1.0, joint_width=0.1).generate(
        mg.Domain(size=(1.0, 1.0, 0.1)), seed=0
    )
    assert one.n_cells == 1 and one.n_edges == 2
    assert one.joint_fraction() == pytest.approx(1.0 - 0.9**2)


# -- stiffness: the FFT solver against the bounds and the rule of mixtures ------------

E1, E0, E90 = 23.3, 1.0, 1.0 / 30.0  # the tiles; the joints along and across their fibres
TILE = Material(young=E1, poisson=0.0)


def _joint(shear: float) -> Material:
    """Joints whose fibres (third crystal axis) are E0 stiff, E90 across them, without
    Poisson's effect."""
    return Material.hexagonal(E90, 0.0, 0.0, E0, shear)


def _moduli(micro, shape, joint):
    """The in-plane Young's moduli of the mat by FFT (its joints turned by their labels) and
    the tensor bounds of Voigt and Reuss along the second axis of the plane."""
    img, lab = micro.voxelize(shape), micro.labels(shape)
    res = homogenize(img, {JOINTS: joint, TILES: TILE}, properties=["stiffness"], tol=1e-6,
                     grains=lab.data, orientations=micro.orientations)  # fmt: skip
    s = np.linalg.inv(res["stiffness.periodic"]["tensor"])
    ids, counts = np.unique(lab.data, return_counts=True)
    stiff = np.array(
        [
            joint.matrix("elastic", micro.orientations[i])
            if micro.cell_phases[i] == JOINTS
            else TILE.matrix("elastic")
            for i in ids
        ]
    )
    voigt = np.einsum("k,kij->ij", counts, stiff) / counts.sum()
    reuss = np.einsum("k,kij->ij", counts, np.linalg.inv(stiff)) / counts.sum()
    return 1 / s[0, 0], 1 / s[1, 1], 1 / np.linalg.inv(voigt)[1, 1], 1 / reuss[1, 1]  # fmt: skip


def test_square_tiles_follow_the_rule_of_mixtures():
    """Square tiles loaded normal to their edges: the joints across the load in series
    with the tiles, those along it in parallel, none sheared; without Poisson's effect the
    rule of mixtures is exact to first order in t / sqrt(A), its error that of the joints
    in series counted over the cell instead of the tile, ``delta = (E1 / E0)(g / L)(g / (L
    + g)) / (1 + (E1 / E0) g / (L + g))`` (2.8 % here, at t / sqrt(A) = 0.026; five voxels
    across the joints)."""
    g = 0.05
    model = Tesserae(tiling="square", tile_size=1.0, joint_width=g)
    micro = model.generate(_whole_cells("square"), seed=1)
    ex, ey, voigt, reuss = _moduli(micro, (200, 200, 1), _joint(0.5 * E0))
    side = tile_side("square", 1.0, g)
    rule = rule_of_mixtures("square", side, 0.5 * g, E1, E0, E90)
    delta = (E1 / E0) * (g / side) * (g / (side + g)) / (1 + (E1 / E0) * g / (side + g))
    assert reuss < ey < voigt
    assert ey == pytest.approx(rule, rel=delta + 0.005)
    assert ex == pytest.approx(ey, rel=1e-3)


def test_oblique_joints_shear():
    """Hexagonal tiles: the FFT modulus between the bounds, isotropic in the plane (to the
    staircase of the voxels on the oblique joints, 4 % with five voxels across them), and
    below the rule of mixtures, which ignores the shear of the oblique joints: the more so
    as they shear more easily."""
    model = Tesserae(tiling="hexagonal", tile_size=1.0, joint_width=0.1)
    micro = model.generate(_whole_cells("hexagonal", (1, 2)), seed=1)
    side = tile_side("hexagonal", 1.0, 0.1)
    rule = rule_of_mixtures("hexagonal", side, 0.05, E1, E0, E90)
    moduli = []
    for shear in (0.5 * E90, 0.5 * E0):
        ex, ey, voigt, reuss = _moduli(micro, (93, 107, 1), _joint(shear))
        assert reuss < ey < voigt and ey < rule
        assert ex == pytest.approx(ey, rel=0.06)
        moduli.append(ey)
    assert moduli[0] < 0.7 * rule < moduli[1]
