"""Multi-material sandwiches (morphogen.models.sandwich) and the closed forms of impacts on
layered armour (morphogen.dynamics.armour)."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.domain import Grid
from morphogen.dynamics import armour
from morphogen.mesh.exact import exact_route
from morphogen.models import Sandwich, SandwichStructure, model_from_config
from morphogen.models.base import Microstructure
from morphogen.models.implicit import band_of, point_functions
from morphogen.models.sandwich import fabric_config, tile_fraction

# -- the stack ---------------------------------------------------------------------------


def test_plates_stack_along_the_axis_above_the_offset():
    model = Sandwich(layers=[{"thickness": 1.0}, {"thickness": 2.0, "phase": 5}],
                     offset=0.5, outside=7)  # fmt: skip
    assert model.thickness == 3.0
    assert model.active_phases() == {1: "plate", 5: "plate", 7: "outside"}
    micro = model.generate(mg.Domain(size=(2.0, 2.0, 4.0)), seed=0)
    assert isinstance(micro, SandwichStructure) and micro.n_layers == 2
    assert micro.thickness == 3.0 and micro.layer_bounds() == [(0.5, 1.5), (1.5, 3.5)]
    img = micro.voxelize(voxel_size=0.25)  # the planes of centres 0.125 + 0.25 k
    column = [7] * 2 + [1] * 4 + [5] * 8 + [7] * 2
    assert np.array_equal(img.data, np.broadcast_to(np.array(column, np.uint8), img.shape))
    pts = [[1.0, 1.0, z] for z in (0.2, 1.0, 2.0, 3.9)]
    assert micro.layer_at(pts).tolist() == [-1, 0, 1, -1]
    assert micro.phases_at(pts).tolist() == [7, 1, 5, 7]
    assert micro.contains(pts).tolist() == [False, True, False, False]
    assert micro.summary() == {"n_layers": 2, "thickness": 3.0}


def test_stacking_along_another_axis():
    model = Sandwich(layers=[{"thickness": 1.0}, {"thickness": 1.0}], axis=0)
    img = model.generate(mg.Domain(size=(2.0, 1.0, 1.0))).voxelize(voxel_size=0.5)
    assert img.shape == (4, 2, 2)
    assert img.data[:, 0, 0].tolist() == [1, 1, 2, 2]
    assert np.all(img.data == img.data[:, :1, :1])


def test_square_tiles_and_their_joints():
    """Tiles 4 apart with joints 0.4 wide fill (3.6 / 4)^2 = 0.81 of the plane: exactly on
    voxels of 0.1, whose centres stay clear of the edges of the tiles."""
    assert tile_fraction(4.0, 0.4) == pytest.approx(0.81)
    assert tile_fraction(1.0, 0.0) == 1.0
    model = Sandwich(layers=[{"thickness": 1.0, "tiles": "square", "tile_size": 4.0,
                              "joint": 0.4, "matrix": 3, "name": "alumina"}])  # fmt: skip
    assert model.active_phases() == {0: "outside", 1: "alumina", 3: "joints (alumina)"}
    domain = mg.Domain(size=(8.0, 8.0, 1.0), periodic=True)
    img = model.generate(domain).voxelize(voxel_size=0.1)
    assert set(np.unique(img.data).tolist()) == {1, 3}
    assert np.mean(img.data == 1) == pytest.approx(0.81, abs=1e-12)
    theory = model.theory(domain)
    assert theory["fraction_1"] == pytest.approx(0.81)
    assert theory["fraction_3"] == pytest.approx(0.19)
    assert theory["volume_fraction"] == pytest.approx(0.81)
    # the joints at the faces of the box; the offset moves them inside
    micro = model.generate(domain)
    assert micro.phases_at([[0.0, 2.0, 0.5], [2.0, 2.0, 0.5]]).tolist() == [3, 1]
    shifted = Sandwich(layers=[{"thickness": 1.0, "tiles": "square", "tile_size": 4.0,
                                "joint": 0.4, "offset": [2.0, 2.0]}]).generate(domain)  # fmt: skip
    assert shifted.phases_at([[0.0, 0.0, 0.5], [2.0, 2.0, 0.5]]).tolist() == [1, 0]


def test_hexagonal_tiles_fill_the_share_of_similar_hexagons():
    s, g = 2.0, 0.2
    model = Sandwich(layers=[{"thickness": 0.5, "tiles": "hexagonal", "tile_size": s,
                              "joint": g}])  # fmt: skip
    h = math.sqrt(3.0) * s
    domain = mg.Domain(size=(2.0 * s, 2.0 * h, 0.5), periodic=True)
    micro = model.generate(domain)
    img = micro.voxelize(shape=(240, 416, 1))
    assert np.mean(img.data == 1) == pytest.approx(tile_fraction(s, g), abs=3e-3)
    # the centres of two neighbours (s apart) are in tiles, the middle of them in a joint,
    # and so are the points (s - g) / 2 from a centre across a flat, within and beyond it
    centres = np.array([[0.5 * s, 0.25 * h], [1.5 * s, 0.25 * h], [s, 0.75 * h]])
    middle = 0.5 * (centres[0] + centres[2])
    across = (s - g) / 2.0
    pts = [[*centres[0], 0.25], [*centres[1], 0.25], [*centres[2], 0.25], [*middle, 0.25],
           [centres[0][0] + 0.99 * across, centres[0][1], 0.25],
           [centres[0][0] + 1.01 * across, centres[0][1], 0.25]]  # fmt: skip
    assert micro.phases_at(pts).tolist() == [1, 1, 1, 0, 1, 0]


def test_a_periodic_box_holds_whole_tiles():
    cube = mg.Domain.cube(8.0, periodic=True)
    with pytest.raises(ValueError, match="whole tiles"):
        Sandwich(layers=[{"thickness": 1.0, "tiles": "square", "tile_size": 3.0}]).generate(cube)
    with pytest.raises(ValueError, match="whole tiles"):  # 8 is no whole number of 2 sqrt 3
        Sandwich(layers=[{"thickness": 1.0, "tiles": "hexagonal",
                          "tile_size": 2.0}]).generate(cube)  # fmt: skip
    # any box that is not periodic
    model = Sandwich(layers=[{"thickness": 1.0, "tiles": "square", "tile_size": 3.0}])
    assert model.generate(mg.Domain.cube(8.0, periodic=False)).n_layers == 1


# -- the layers of models and fabrics ----------------------------------------------------


def test_fibrous_layers_felt_mat_and_weaves():
    layers = [
        {"fabric": "felt", "thickness": 1.5, "radius": 0.15, "volume_fraction": 0.2},
        {"fabric": "mat", "thickness": 1.5, "radius": 0.15, "volume_fraction": 0.15},
        {"fabric": "woven", "thickness": 1.0, "yarn_thickness": 0.25},
        {"fabric": "woven_3d", "thickness": 2.0, "yarn_width": 1.2, "yarn_thickness": 0.3,
         "binder_width": 0.5, "binder_thickness": 0.2},
    ]  # fmt: skip
    model = Sandwich(layers=layers)
    domain = mg.Domain(size=(8.0, 8.0, 6.0), periodic=True)
    micro = model.generate(domain, seed=2)
    img = micro.voxelize(voxel_size=0.1)
    for i, (lower, upper) in enumerate(micro.layer_bounds()):
        planes = img.data[:, :, round(lower / 0.1) : round(upper / 0.1)]
        assert set(np.unique(planes).tolist()) == {0, i + 1}, i
    shares = [np.mean(img.data[:, :, a:b] > 0) for a, b in ((0, 15), (15, 30))]
    assert shares[0] == pytest.approx(0.2, abs=0.03)  # the felt, a Boolean model
    assert shares[1] == pytest.approx(0.15, abs=0.02)  # the mat, without overlaps
    theory = model.theory(domain)
    assert theory["fraction_1"] == pytest.approx(0.2 * 1.5 / 6.0)
    assert theory["fraction_2"] == pytest.approx(0.15 * 1.5 / 6.0)
    assert sum(v for k, v in theory.items() if k.startswith("fraction_")) == pytest.approx(1.0)
    assert micro.summary()["layer2_n_warp"] == 4
    # the defaults of the fibrous media
    felt = fabric_config("felt", 2, 9.0)
    assert felt["type"] == "curved_fibers" and felt["length"] == pytest.approx(3.0)
    assert felt["orientation"] == {"type": "girdle", "sigma": 0.25, "axis": [0.0, 0.0, 1.0]}
    mat = fabric_config("mat", 0, 6.0, length=1.0)
    assert mat["type"] == "hardcore_fibers" and mat["length"] == 1.0
    assert mat["orientation"] == {"type": "planar", "normal": [1.0, 0.0, 0.0]}
    assert fabric_config("woven", 1, 1.0)["weave"] == "plain"
    assert fabric_config("woven_3d", 1, 1.0, weave="layer_to_layer")["weave"] == "layer_to_layer"
    # a key left empty is that of the fabric, not that of the model of its fibres
    empty = ({"length": None, "orientation": None}, {"orientation": None}, {}, {"weave": None})
    again = Sandwich(layers=[a | b for a, b in zip(layers, empty, strict=True)])
    again = again.generate(domain, seed=2).voxelize(voxel_size=0.1)
    np.testing.assert_array_equal(again.data, img.data)


def test_the_phases_of_a_model_mapped_to_the_sandwich():
    """``phases`` keeps the warp and the weft of a weave apart, named after them."""
    model = Sandwich(layers=[{"fabric": "woven", "thickness": 1.0, "yarn_thickness": 0.25,
                              "phases": {1: 5, 2: 6}, "matrix": 9}])  # fmt: skip
    assert model.layers[0]["phases"] == {"1": 5, "2": 6}  # keys as in JSON
    assert model.active_phases() == {0: "outside", 5: "woven (warp)", 6: "woven (weft)",
                                     9: "matrix (woven)"}  # fmt: skip
    micro = model.generate(mg.Domain(size=(4.0, 4.0, 1.0), periodic=True), seed=1)
    img = micro.voxelize(voxel_size=0.1)
    assert set(np.unique(img.data).tolist()) == {5, 6, 9}
    warp, weft = np.mean(img.data == 5), np.mean(img.data == 6)
    assert warp == pytest.approx(weft, rel=0.05)  # a balanced weave


def test_a_layer_of_any_model_in_the_box_of_the_layer():
    """A square honeycomb of walls 0.3 between cells of 2 fills 1 - (1.7 / 2)^2 of its
    layer, the box of the layer centred on it; a model given as an object is kept by its
    configuration."""
    honeycomb = {"type": "honeycomb", "arrangement": "square", "cell_size": 2.0,
                 "wall_thickness": 0.3}  # fmt: skip
    model = Sandwich(layers=[{"thickness": 1.0, "phase": 2},
                             {"thickness": 2.0, "model": honeycomb, "matrix": 4}])  # fmt: skip
    assert model.active_phases() == {0: "outside", 2: "plate, honeycomb",
                                     4: "matrix (honeycomb)"}  # fmt: skip
    domain = mg.Domain(size=(8.0, 8.0, 4.0), periodic=True)
    img = model.generate(domain, seed=1).voxelize(voxel_size=0.1)
    core = img.data[:, :, 10:30]
    walls = 1.0 - (1.7 / 2.0) ** 2
    assert np.mean(core == 2) == pytest.approx(walls, abs=0.01)
    assert set(np.unique(core).tolist()) == {2, 4}
    assert np.all(img.data[:, :, 30:] == 0)
    theory = model.theory(domain)
    assert theory["fraction_2"] == pytest.approx((1.0 + 2.0 * walls) / 3.0, rel=1e-6)
    assert "volume_fraction" in theory and theory["fraction_4"] > 0
    as_object = Sandwich(layers=[{"thickness": 2.0, "model": model_from_config(honeycomb)}])
    assert as_object.layers[0]["model"]["type"] == "honeycomb"
    assert json.loads(json.dumps(as_object.to_config())) == as_object.to_config()


def _mixed_stack() -> Sandwich:
    """A felt, an octet-truss core, a plate and tiles whose joints are of its phase."""
    return Sandwich(
        layers=[
            {"fabric": "felt", "thickness": 1.0, "radius": 0.2, "volume_fraction": 0.2},
            {
                "thickness": 1.5,
                "model": {
                    "type": "strut_lattice",
                    "cell": "octet",
                    "cell_size": 1.5,
                    "volume_fraction": 0.2,
                },
            },
            {"thickness": 0.5, "phase": 7},
            {"thickness": 1.0, "tiles": "square", "tile_size": 3.0, "joint": 0.3, "matrix": 7},
        ],
        offset=0.45,
    )  # fmt: skip  (no face of a layer on the centres of the voxels of 0.2)


def test_point_queries_agree_with_voxels():
    micro = _mixed_stack().generate(mg.Domain(size=(6.0, 6.0, 5.0), periodic=True), seed=4)
    img = micro.voxelize(shape=(30, 30, 25))
    phases = micro.phases_at(img.grid().center_points()).reshape(img.shape)
    assert np.array_equal(phases, img.data)
    # points beyond the box wrap into it (periodic), along the axis too
    pts = img.grid().center_points()[:500]
    assert np.array_equal(micro.phases_at(pts + np.array([6.0, -12.0, 5.0])), micro.phases_at(pts))
    fraction = micro.voxelize(shape=(30, 30, 25), supersampling=2)
    assert fraction.data.dtype == np.float32 and 0.0 <= fraction.data.min()
    assert fraction.data.max() <= 1.0
    assert float(fraction.data.mean()) == pytest.approx(np.mean(img.data == 1), abs=0.02)


def test_serialization_keeps_the_realizations_of_the_layers():
    model = Sandwich(layers=[
        {"fabric": "mat", "thickness": 1.0, "radius": 0.2, "volume_fraction": 0.1},
        {"fabric": "woven", "thickness": 1.0, "yarn_thickness": 0.25, "phases": {"2": 3}},
        {"thickness": 1.0, "tiles": "square", "tile_size": 4.0, "joint": 0.2,
         "offset": [1.0, 0.5]},
    ])  # fmt: skip
    micro = model.generate(mg.Domain(size=(8.0, 8.0, 3.0), periodic=True), seed=5)
    back = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
    assert isinstance(back, SandwichStructure) and back.model == model
    pts = np.random.default_rng(0).uniform([0, 0, 0], [8, 8, 3], size=(4000, 3))
    assert np.array_equal(back.phases_at(pts), micro.phases_at(pts))
    assert back.phase_names == model.active_phases()
    again = model.generate(mg.Domain(size=(8.0, 8.0, 3.0), periodic=True), seed=5)
    assert np.array_equal(again.phases_at(pts), micro.phases_at(pts))


# -- the implicit functions of the phases --------------------------------------------------


def test_functions_of_the_phases_at_points_are_those_of_the_grids():
    """Each phase has its implicit function at any point (``phase_level_sets_at``): at the
    centres of the voxels, within their band, that of ``phase_level_set``, of the signs of
    the image; the phases partition the points, and the exact meshes follow them."""
    micro = _mixed_stack().generate(mg.Domain(size=(6.0, 6.0, 5.0), periodic=True), seed=4)
    grid = Grid(micro.domain, (30, 30, 25))
    points = grid.center_points()
    band = band_of(grid)
    values = micro.phase_level_sets_at(points, band)
    phases = micro.implicit_phases()
    assert sorted(values) == phases == [0, 1, 2, 4, 7]
    image = np.asarray(micro.voxelize(grid=grid).data).ravel()
    inside = np.zeros(len(points), dtype=int)
    for k in phases:
        sampled = np.asarray(micro.phase_level_set(k, grid=grid).data, dtype=float).ravel()
        at = np.clip(values[k], -band, band)
        near = np.abs(sampled) < 0.5 * band
        assert np.allclose(at[near], sampled[near], atol=1e-6 * band), k
        assert np.array_equal(sampled < 0, image == k), k
        assert np.array_equal(at < 0, image == k), k
        assert np.array_equal(micro.implicit_at(k, points, band), at)
        inside += at < 0
    assert np.all(inside == 1)
    assert np.array_equal(micro.level_set_at(points, band), values[1])
    assert np.array_equal(micro.level_set(grid=grid).data, micro.phase_level_set(1, grid=grid).data)
    assert point_functions(micro) and exact_route(micro) == "level_set"
    assert micro.lipschitz == 1.0
    with pytest.raises(ValueError, match="phase 3"):
        micro.phase_level_set(3, grid=grid)


def test_functions_of_plates_and_tiles_are_signed_distances():
    """In a plate, the distance to its faces; in a layer of tiles, the signed distance to
    the nearest tile (to its corner across the crossing of two joints, to a vertex of a
    hexagon), and its opposite in the joints."""
    model = Sandwich(layers=[
        {"thickness": 2.0, "phase": 3},
        {"thickness": 1.0, "tiles": "square", "tile_size": 4.0, "joint": 0.5, "phase": 1,
         "matrix": 2},
        {"thickness": 1.0, "tiles": "hexagonal", "tile_size": 2.0, "joint": 0.4, "phase": 4,
         "matrix": 2},
    ])  # fmt: skip
    micro = model.generate(mg.Domain(size=(8.0, 4.0 * math.sqrt(3), 4.0), periodic=False))
    r = 0.5 * math.sqrt(3)  # a centre of a hexagon: (1, r); its apothem 0.8
    pts = [[1.0, 1.0, 0.5], [1.0, 1.0, 1.5], [2.0, 2.0, 2.5], [0.0, 0.0, 2.5], [2.0, 0.0, 2.5],
           [1.9, r, 3.5], [1.0, r + 1.6 / math.sqrt(3) + 0.05, 3.5]]  # fmt: skip
    assert micro.phases_at(pts).tolist() == [3, 3, 1, 2, 2, 2, 2]
    f = micro.phase_level_sets_at(pts)
    assert f[3][:2] == pytest.approx([-0.5, -0.5])  # the faces of the plate
    corner = math.hypot(0.25, 0.25)  # the tiles 3.5 wide, 1 thick
    assert f[1][2:5] == pytest.approx([-0.5, corner, 0.25])
    assert f[2][3:5] == pytest.approx([-corner, -0.25])
    assert f[4][5:] == pytest.approx([0.1, 0.05])  # a flat, a vertex
    assert f[2][5:] == pytest.approx([-0.1, -0.05])
    assert f[0][[0, 6]] == pytest.approx([0.5, 0.5])  # the box beyond the stack


def test_a_phase_that_continues_across_a_face_has_no_interface_there():
    """Two layers that both have a phase at a point of their face are glued there (across
    the faces of a periodic box too): the function of the phase stays negative on the
    face; it vanishes where the phase stops at the face."""
    model = Sandwich(layers=[
        {"thickness": 1.0, "phase": 1},
        {"thickness": 1.0, "phase": 1},
        {"thickness": 1.0, "tiles": "square", "tile_size": 2.0, "joint": 0.4, "phase": 2,
         "matrix": 1},
    ])  # fmt: skip
    micro = model.generate(mg.Domain(size=(4.0, 4.0, 3.0), periodic=True))
    pts = [[1.0, 1.0, 1.0], [0.0, 1.0, 2.0], [0.0, 1.0, 0.0], [1.0, 1.0, 2.0], [1.0, 1.0, 0.0]]
    f = micro.phase_level_sets_at(pts)
    assert f[1] == pytest.approx([-0.5, -0.2, -0.2, 0.0, 0.0])  # joints: 0.2 from the tiles
    assert f[2][3:] == pytest.approx([0.0, 0.0])  # the tiles on the plates


def test_a_layer_whose_model_has_functions_on_grids_only():
    """A model whose functions are those of grids only (transparent dead leaves) leaves the
    sandwich without point-wise functions; on grids, its phases keep their signs."""
    leaves = {"type": "transparent_dead_leaves", "radius": 0.5, "volume_fraction": 0.3}
    model = Sandwich(layers=[{"thickness": 1.0}, {"thickness": 2.0, "model": leaves},
                             {"thickness": 1.0}])  # fmt: skip
    micro = model.generate(mg.Domain.cube(4.0), seed=2)
    assert not point_functions(micro) and exact_route(micro) == ""
    with pytest.raises(NotImplementedError, match="point-wise"):
        micro.phase_level_sets_at(np.zeros((1, 3)))
    assert micro.implicit_at(1, np.zeros((1, 3)), 0.1) is None
    image = np.asarray(micro.voxelize(shape=(32, 32, 32)).data)
    assert micro.implicit_phases() == [0, 1, 2, 3]
    for k in micro.implicit_phases():
        field = np.asarray(micro.phase_level_set(k, (32, 32, 32)).data)
        assert np.array_equal(field < 0, image == k), k


def test_the_theory_of_the_stack():
    model = Sandwich(layers=[{"thickness": 1.0}, {"thickness": 2.0, "tiles": "square",
                                                  "tile_size": 2.0, "joint": 0.5}])  # fmt: skip
    theory = model.theory()  # in the stack
    f = tile_fraction(2.0, 0.5)
    assert theory["thickness"] == 3.0
    assert theory["fraction_1"] == pytest.approx(1.0 / 3.0)
    assert theory["fraction_2"] == pytest.approx(2.0 * f / 3.0)
    assert theory["fraction_0"] == pytest.approx(2.0 * (1.0 - f) / 3.0)
    assert theory["volume_fraction"] == pytest.approx(1.0 / 3.0)
    # in a box twice as thick as the stack; none in a box thinner than it
    assert model.theory(mg.Domain(size=(4.0, 4.0, 6.0)))["volume_fraction"] == pytest.approx(1 / 6)
    assert "volume_fraction" not in model.theory(mg.Domain(size=(4.0, 4.0, 2.0)))
    # a layer whose share is unknown leaves the thickness alone
    mapped = Sandwich(layers=[{"thickness": 1.0, "fabric": "woven", "phases": {1: 2}}])
    assert mapped.theory() == {"thickness": 1.0}


@pytest.mark.parametrize(
    ("layers", "match"),
    [
        ([], "at least one layer"),
        ([{"tiles": "square", "tile_size": 1.0}], "its thickness"),
        (["plate"], "a mapping"),
        ([{"thickness": 1.0, "colour": "red"}], "unknown keys"),
        ([{"thickness": -1.0}], "positive"),
        ([{"thickness": 1.0, "tiles": "square", "model": {"type": "tpms"}}], "one of tiles"),
        ([{"thickness": 1.0, "tiles": "round", "tile_size": 1.0}], "tiles: one of"),
        ([{"thickness": 1.0, "tiles": "square"}], "tile_size"),
        ([{"thickness": 1.0, "tiles": "square", "tile_size": 1.0, "joint": 1.0}], "narrower"),
        ([{"thickness": 1.0, "tiles": "square", "tile_size": 1.0, "offset": [1.0]}], "offset"),
        ([{"thickness": 1.0, "tile_size": 1.0}], "only for tiles"),
        ([{"thickness": 1.0, "phases": {1: 2}}], "only for a model"),
        ([{"thickness": 1.0, "phase": 300}], "from 0 to 255"),
        ([{"thickness": 1.0, "fabric": "foam"}], "fabric: one of"),
        ([{"thickness": 1.0, "fabric": "woven", "box": 0.5}], "at least the thickness"),
        ([{"thickness": 1.0, "fabric": "woven", "phases": [1, 2]}], "a mapping"),
        ([{"thickness": 1.0, "model": "tpms"}], "a model"),
        ([{"thickness": 1.0, "model": {"type": "tpms"}}], r"layers\[0\]\.model"),
    ],
)
def test_layers_are_checked(layers, match):
    with pytest.raises(ValueError, match=match):
        Sandwich(layers=layers)


def test_other_errors():
    with pytest.raises(ValueError, match="axis"):
        Sandwich(layers=[{"thickness": 1.0}], axis=3)
    with pytest.raises(ValueError, match="offset"):
        Sandwich(layers=[{"thickness": 1.0}], offset=-1.0)
    with pytest.raises(ValueError, match="outside"):
        Sandwich(layers=[{"thickness": 1.0}], outside=256)
    felt = Sandwich(layers=[{"thickness": 1.0, "fabric": "felt", "radius": 0.1,
                             "volume_fraction": 0.1}])  # fmt: skip
    with pytest.raises(ValueError, match="give the domain"):
        felt.layer_model(0)
    assert felt.layer_model(0, mg.Domain.cube(3.0)).length == pytest.approx(1.0)
    assert felt.active_phases() == {0: "outside, matrix (felt)", 1: "felt"}
    # a model that its box cannot hold: the error names the layer
    long = Sandwich(layers=[{"thickness": 1.0, "fabric": "mat", "radius": 0.1,
                             "volume_fraction": 0.1, "length": 7.0}])  # fmt: skip
    with pytest.raises(ValueError, match=r"layers\[0\] \(mat\)"):
        long.generate(mg.Domain.cube(8.0, periodic=True), seed=0)


# -- areal density and the closed forms of impacts --------------------------------------


def test_areal_density_of_layers_and_of_a_realization():
    # 2.5 mm of alumina (3900 kg/m3) on 1 mm of aluminium (2700 kg/m3)
    assert armour.areal_density([(2.5e-3, 3900.0), (1e-3, 2700.0)]) == pytest.approx(12.45)
    model = Sandwich(layers=[{"thickness": 1.0, "phase": 2},
                             {"thickness": 2.5, "tiles": "square", "tile_size": 4.0,
                              "joint": 0.4, "phase": 1, "matrix": 3}])  # fmt: skip
    domain = mg.Domain(size=(8.0, 8.0, 4.0), periodic=True, unit="mm")
    img = model.generate(domain).voxelize(voxel_size=0.1)
    densities = {1: 3900.0, 2: 2700.0, 3: 1100.0}
    expected = 2.7 + 2.5 * (0.81 * 3.9 + 0.19 * 1.1)  # kg/m2: mm times t/m3
    assert armour.areal_density(img, densities) == pytest.approx(expected)
    # in the unit of the image when it is told so
    assert armour.areal_density(img, densities, unit="m") == pytest.approx(1e3 * expected)
    assert armour.areal_density(img, {1: 1.0}, axis=0) == pytest.approx(
        np.mean(img.data == 1) * 8.0e-3)  # fmt: skip
    with pytest.raises(ValueError, match="mapping"):
        armour.areal_density(img)
    with pytest.raises(ValueError, match="only with an image"):
        armour.areal_density([(1.0, 1.0)], {1: 1.0})
    with pytest.raises(ValueError, match="thicknesses > 0"):
        armour.areal_density([(0.0, 1.0)])


def test_waves_across_the_layers():
    e, rho = 200e9, 8000.0
    assert armour.wave_speed(e, rho, wave="bar") == pytest.approx(5000.0)
    assert armour.wave_speed(e, rho) == pytest.approx(5000.0)  # nu = 0: the same
    # nu = 1/4: M = E (3/4) / ((5/4) (1/2)) = 6/5 E
    assert armour.wave_speed(e, rho, 0.25) == pytest.approx(5000.0 * math.sqrt(1.2))
    assert armour.impedance(e, rho, 0.25) == pytest.approx(rho * 5000.0 * math.sqrt(1.2))
    speeds = armour.wave_speed([e, e], [rho, 2.0 * rho], wave="bar")
    np.testing.assert_allclose(speeds, [5000.0, 5000.0 / math.sqrt(2.0)])
    with pytest.raises(ValueError, match="poisson"):
        armour.wave_speed(e, rho, 0.5)
    with pytest.raises(ValueError, match="wave"):
        armour.wave_speed(e, rho, wave="shear")
    with pytest.raises(ValueError, match="density"):
        armour.wave_speed(e, -1.0)
    # the shares of an interface keep the flux of energy sigma^2 / Z
    for z1, z2 in ((1.0, 1.0), (3.0e7, 1.5e7), (1.2e6, 4.0e7), (40.0, 0.5)):
        t, r = armour.transmission(z1, z2)
        assert r**2 + t**2 * z1 / z2 == pytest.approx(1.0)
        assert t - r == pytest.approx(1.0)  # the stresses continuous at the interface
    assert armour.transmission(2.0, 2.0) == (1.0, 0.0)
    t, r = armour.transmission(1.0, 1e12)  # a rigid wall doubles the stress
    assert t == pytest.approx(2.0) and r == pytest.approx(1.0)
    stresses = armour.transmitted_stresses([4.0, 1.0, 4.0], stress=100.0)
    np.testing.assert_allclose(stresses, [100.0, 40.0, 64.0])
    np.testing.assert_allclose(armour.transmitted_stresses([5.0, 5.0, 5.0]), 1.0)
    # two bodies of one material meet at v: half the velocity on each side
    assert armour.impact_stress(800.0, 4e7, 4e7) == pytest.approx(800.0 * 2e7)
    assert armour.impact_stress(800.0, 4e7, 1e7) == pytest.approx(800.0 * 4e7 * 1e7 / 5e7)


def test_yarns_struck_across():
    c = 8000.0
    strains = np.array([1e-4, 1e-3, 0.01, 0.035, 0.1])
    u = armour.transverse_wave_speed(strains, c)
    v = armour.smith_velocity(strains, c)
    # the yarn drawn through the transverse front makes the inclined length
    np.testing.assert_allclose(np.hypot(u, v), u + c * strains, rtol=1e-12)
    np.testing.assert_allclose(armour.smith_strain(v, c), strains, rtol=1e-9)
    assert armour.smith_strain(0.0, c) == 0.0 and armour.smith_velocity(0.0, c) == 0.0
    # small strains: V = c sqrt(2) e^(3/4)
    assert armour.smith_velocity(1e-8, c) / (c * math.sqrt(2.0) * 1e-6) == pytest.approx(
        1.0, abs=1e-3)  # fmt: skip
    assert armour.critical_velocity(0.035, c) == armour.smith_velocity(0.035, c)
    assert np.all(np.diff(v) > 0)
    with pytest.raises(ValueError, match="strain"):
        armour.smith_velocity(-0.1, c)
    with pytest.raises(ValueError, match="velocity"):
        armour.smith_strain(-1.0, c)
    # Cunniff: U* = (sigma e / 2 rho) sqrt(E / rho), the velocity its cube root
    s, e, modulus, rho = 3.0e9, 0.035, 90e9, 1440.0
    value = armour.cunniff_velocity(s, e, modulus, rho)
    assert value**3 == pytest.approx(s * e / (2.0 * rho) * math.sqrt(modulus / rho))
    assert armour.cunniff_velocity(2.0 * s, e, modulus, rho) == pytest.approx(
        value * 2.0 ** (1.0 / 3.0))  # fmt: skip


def test_residual_velocity():
    assert armour.residual_velocity(300.0, 400.0) == 0.0
    assert armour.residual_velocity(500.0, 400.0) == pytest.approx(300.0)
    np.testing.assert_allclose(armour.residual_velocity([400.0, 500.0], 400.0), [0.0, 300.0])
    # Recht and Ipson: a plug of a quarter of the mass of the projectile
    assert armour.residual_velocity(500.0, 400.0, plug_ratio=0.25) == pytest.approx(240.0)
    # Lambert and Jonas: a and p fitted
    assert armour.residual_velocity(500.0, 400.0, a=0.9, p=3.0) == pytest.approx(
        0.9 * (500.0**3 - 400.0**3) ** (1.0 / 3.0))  # fmt: skip
    with pytest.raises(ValueError, match="plug_ratio"):
        armour.residual_velocity(500.0, 400.0, plug_ratio=-1.0)
    with pytest.raises(ValueError, match="velocities"):
        armour.residual_velocity(-5.0, 400.0)
    with pytest.raises(ValueError, match="a > 0"):
        armour.residual_velocity(500.0, 400.0, p=0.0)
