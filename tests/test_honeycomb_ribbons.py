"""Cores of ribbons: double walls, any angle, holes; their exact fractions."""

import math

import numpy as np
import pytest
from scipy.stats import qmc

import morphogen as mg
from morphogen.models import Honeycomb, Microstructure, RibbonCells


def _box(model, height=1.0, cells=(1, 1)):
    """A periodic box of whole cells."""
    sizes = model._ribbon_sizes()
    return mg.Domain(
        size=(cells[0] * sizes["width"], cells[1] * 2 * (sizes["ribbon"] + sizes["rise"]), height),
        periodic=True,
    )


def test_regular_ribbons_are_the_hexagons_of_germs():
    """With 30 degrees and equal walls, the cells are those of the hexagonal lattice: a wall of
    ribbon a hair thicker changes no voxel but moves the lattice."""
    d, t = 1.0, 0.1
    plain = Honeycomb(cell_size=d, wall_thickness=t)
    ribbon = Honeycomb(cell_size=d, wall_thickness=t, ribbon_walls=1.0 + 1e-9)
    assert not plain.ribbons and ribbon.ribbons
    box = mg.Domain(size=(2 * d, math.sqrt(3) * d, 0.1), periodic=True)
    a, b = plain.generate(box, seed=0), ribbon.generate(box, seed=0)
    assert isinstance(b, RibbonCells) and a.n_cells == b.n_cells == 4
    shift = np.append(b.origin - a.germs[0], 0.0)
    pts = np.random.default_rng(0).random((20000, 3)) * box.lengths
    np.testing.assert_allclose(a.level_set_at(pts), b.level_set_at(pts + shift), atol=1e-8)
    assert ribbon.theory()["volume_fraction"] == pytest.approx(1 - (1 - t / d) ** 2)
    assert ribbon.theory()["specific_surface"] == pytest.approx(4 * (d - t) / d**2)
    assert ribbon.cell_area == pytest.approx(plain.cell_area)


@pytest.mark.parametrize(
    "options",
    [
        {"ribbon_walls": 2.0},
        {"ribbon_walls": 2.0, "cell_angle": 0.0},
        {"ribbon_walls": 1.5, "cell_angle": 55.0, "length_ratio": 1.4},
        {"ribbon_walls": 2.0, "hole_diameter": 0.2, "hole_spacing": 0.5},
        {"ribbon_walls": 2.0, "cell_angle": 15.0, "hole_diameter": 0.25, "hole_walls": "all"},
    ],
)
def test_exact_fraction(options):
    """The share of the points of a fine sequence in the walls is the closed form."""
    model = Honeycomb(cell_size=1.0, wall_thickness=0.08, **options)
    box = _box(model)
    micro = model.generate(box, seed=0)
    pts = qmc.Sobol(3, seed=0).random_base2(19) * box.lengths
    exact = model.theory(box)
    assert float(micro.contains(pts).mean()) == pytest.approx(exact["volume_fraction"], rel=2e-3)
    # the faces: the points of a thin layer around them, over its thickness
    near = np.abs(micro.level_set_at(pts)) < 0.004
    assert float(near.mean()) / 0.008 == pytest.approx(exact["specific_surface"], rel=0.02)
    image = micro.voxelize((50, 86, 40), supersampling=2)
    assert float(image.data.mean()) == pytest.approx(exact["volume_fraction"], rel=0.03)


def test_thin_walls():
    """To first order, three walls per cell: (2 inclined + the ribbon) l t / area."""
    t = 1e-5
    model = Honeycomb(cell_size=math.sqrt(3.0), wall_thickness=t, ribbon_walls=2.0)
    area = 1.5 * math.sqrt(3.0)
    assert model.theory()["volume_fraction"] == pytest.approx(4 * t / area, rel=1e-4)
    bored = Honeycomb(cell_size=math.sqrt(3.0), wall_thickness=t, ribbon_walls=2.0,
                      hole_diameter=0.4, hole_spacing=2.0)  # fmt: skip
    left = bored.theory()["volume_fraction"] / model.theory()["volume_fraction"]
    assert left == pytest.approx(1 - math.pi * 0.04 * 2 / (4 * 2.0), rel=1e-3)


def test_holes_go_through_the_middle_of_their_walls():
    model = Honeycomb(cell_size=math.sqrt(3.0), wall_thickness=0.1, ribbon_walls=2.0,
                      hole_diameter=0.3, hole_spacing=1.0, axis=2)  # fmt: skip
    micro = model.generate(mg.Domain(size=(math.sqrt(3.0), 3.0, 2.0), periodic=True), seed=0)
    u, v = micro.origin
    inclined = np.array([u + math.sqrt(3) / 4, v + 0.75])
    ribbon = np.array([u + math.sqrt(3) / 2, v])
    wall = np.array([math.sqrt(3) / 2, -0.5])  # along the inclined wall
    for z in (0.5, 1.5):
        at = np.array([[*inclined, z], [*(inclined + 0.14 * wall), z], [*inclined, z + 0.14]])
        assert not micro.contains(at).any()
        around = np.array([[*(inclined + 0.16 * wall), z], [*inclined, z + 0.16], [*ribbon, z]])
        assert micro.contains(around).all()
    # the same microstructure after its file
    again = Microstructure.from_dict(micro.to_dict())
    pts = np.random.default_rng(1).random((5000, 3)) * micro.domain.lengths
    assert np.array_equal(again.contains(pts), micro.contains(pts))


def test_axis_and_cut_boxes():
    """Along another axis the same core; in a box that cuts cells, the same lattice."""
    options = dict(cell_size=0.9, wall_thickness=0.07, ribbon_walls=2.0, cell_angle=20.0,
                   hole_diameter=0.2, hole_spacing=0.6)  # fmt: skip
    pts = np.random.default_rng(2).random((4000, 3)) * [2.0, 1.7, 1.2]
    z = Honeycomb(**options).generate(mg.Domain(size=(2.0, 1.7, 1.2), periodic=False), seed=0)
    x = Honeycomb(**options, axis=0).generate(
        mg.Domain(size=(1.2, 2.0, 1.7), periodic=False), seed=0
    )
    assert np.array_equal(z.contains(pts), x.contains(pts[:, [2, 0, 1]]))


def test_mesh_of_the_plane():
    """The lumens are exact polygons: their area is that of the theory."""
    from morphogen.mesh.cells import cell_lumens
    from morphogen.mesh.triangles import _shoelace

    model = Honeycomb(cell_size=1.0, wall_thickness=0.06, ribbon_walls=2.0, cell_angle=40.0)
    box = _box(model, 0.1, (2, 1))
    lumens = cell_lumens(model.generate(box, seed=0))
    share = sum(abs(_shoelace(p)) for _, p in lumens) / float(np.prod(box.lengths[:2]))
    assert 1 - share == pytest.approx(model.theory()["volume_fraction"], rel=1e-12)
    bored = Honeycomb(cell_size=1.0, wall_thickness=0.06, hole_diameter=0.2)
    assert cell_lumens(bored.generate(_box(bored), seed=0)) is None


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"ribbon_walls": 2.0, "arrangement": "square"}, "hexagonal"),
        ({"ribbon_walls": 2.0, "disorder": 0.1}, "hexagonal"),
        ({"cell_angle": 89.0}, "cell_angle"),
        ({"ribbon_walls": 9.0, "wall_thickness": 0.12}, "lumen"),
        ({"hole_diameter": 0.2, "hole_walls": "none"}, "hole_walls"),
    ],
)
def test_refused(options, match):
    with pytest.raises(ValueError, match=match):
        Honeycomb(**{"cell_size": 1.0, "wall_thickness": 0.1, **options})


def test_refused_holes():
    box = mg.Domain(size=(1.0, math.sqrt(3.0), 1.0), periodic=True)
    with pytest.raises(ValueError, match="flat part"):
        Honeycomb(wall_thickness=0.05, hole_diameter=0.56).generate(box, seed=0)
    with pytest.raises(ValueError, match="further apart"):
        Honeycomb(wall_thickness=0.05, hole_diameter=0.3, hole_spacing=0.25).generate(box, seed=0)
