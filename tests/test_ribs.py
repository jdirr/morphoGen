"""Straight ribs of the plane (morphogen.models.ribs): the fillets of their corners against
the exact geometry of a disc tangent to two ribs, and the finite pieces of their lattices
against the closing of shapely's buffers."""

import math

import numpy as np
import pytest

from morphogen.mesh.triangles import section_mesh
from morphogen.models import model_from_config
from morphogen.models.auxetics import AuxeticLattice
from morphogen.models.ribs import corners, fillet_area, fillets, lattice_ribs, rib_piece


def bow_tie(width=20.0, angle=60.0, radius=1.0):
    """A bow-tie cell in mm, its walls 4 mm thick, 10 mm between the axes of its apexes."""
    a = math.radians(angle)
    rib = 0.5 * width / math.sin(a)
    return AuxeticLattice(cell="re_entrant", rib_length=rib, angle=angle - 90.0,
                          length_ratio=(10.0 + width / math.tan(a)) / rib, thickness=4.0,
                          corner_radius=radius)  # fmt: skip


def window(model, width=20.0, rows=1, columns=1, free=6.0):
    """The window of a specimen, about the centre of a cell."""
    centre = np.array([0.75, 0.25]) * model.period
    height = model.ratio * model.rib_length
    half = np.array([0.5 * columns * width,
                     0.25 * (rows - 1) * model.period[1] + 0.5 * height + free])  # fmt: skip
    return centre - half, centre + half


# -- fillets --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell, radius",
    [("re_entrant", 0.04), ("star_4", 0.04), ("double_arrowhead", 0.01), ("missing_rib", 0.04)],
)
def test_the_area_of_the_fillets(cell, radius):
    """The material added is that of the closed form, corner by corner, and nothing is lost."""
    sharp, round_ = AuxeticLattice(cell=cell), AuxeticLattice(cell=cell, corner_radius=radius)
    domain = sharp.cell_domain(1)
    points = np.random.default_rng(0).random((1_000_000, 3)) * domain.lengths
    before = sharp.generate(domain, seed=0).contains(points)
    after = round_.generate(domain, seed=0).contains(points)
    assert not np.any(before & ~after)
    added = float((after & ~before).mean())
    exact = sum(float(fillet_area(c.angle, radius)) for c in corners(sharp._cell().graph))
    exact /= float(np.prod(sharp.period))
    assert abs(added - exact) < 4.0 * math.sqrt(exact / len(points))
    assert round_.first_order_fraction() - sharp.first_order_fraction() == pytest.approx(exact)


def test_the_arc_of_a_corner():
    """Between ribs of one thickness, the surface crosses the bisector of the corner at
    ``(R + t / 2) / sin(phi / 2) - R`` from the node, a sharp one at ``t / 2 / sin(phi / 2)``."""
    model = bow_tie(radius=1.5)
    structure = model.generate(model.cell_domain(1), seed=0)
    found = corners(model._cell().graph)
    # each of the four nodes: a side wall between two ligaments at 60 degrees
    assert np.allclose(np.degrees([c.angle for c in found]), [60.0] * 8)
    for corner in found:
        half = 0.5 * corner.angle
        along = (corner.first + corner.second) / np.linalg.norm(corner.first + corner.second)
        surface = (1.5 + 2.0) / math.sin(half) - 1.5
        for shift, inside in ((-1e-6, True), (1e-6, False)):
            point = corner.node + (surface + shift) * along
            assert structure.contains([[*np.mod(point, model.period), 0.5]])[0] == inside
        centre, feet = corner.disc(1.5)
        assert np.allclose(centre, corner.node + (surface + 1.5) * along)
        assert feet[0] == pytest.approx(3.5 / math.tan(half)) == pytest.approx(feet[1])


def test_radii_that_do_not_fit():
    """A disc that would cut another rib, fillets that would meet, a cell without straight ribs."""
    assert fillets(bow_tie(radius=0.0)._cell().graph, 0.0) == []
    with pytest.raises(ValueError, match="corner radius"):
        bow_tie(radius=8.0)
    with pytest.raises(ValueError, match="at least 0"):
        fillets(bow_tie()._cell().graph, -1.0)
    for cell in ("hexachiral", "re_entrant_3d"):
        with pytest.raises(ValueError, match="corner_radius"):
            AuxeticLattice(cell=cell, corner_radius=0.02)


def test_a_configuration_with_fillets():
    """The radius goes through the parameters of the model and comes back."""
    model = model_from_config({"type": "auxetic_lattice", "corner_radius": 0.05})
    assert model.corner_radius == 0.05
    assert model.first_order_fraction() > AuxeticLattice().first_order_fraction()


# -- pieces ---------------------------------------------------------------------------------


def test_whole_ribs_between_the_sides():
    """One cell: two side walls, four ligaments, two stems. Five rows of 3 and 2 cells: 13 cells
    that share their ligaments."""
    model = bow_tie()
    lower, upper = window(model)
    ribs = lattice_ribs(model, lower, upper)
    assert len(ribs) == 8
    vertical = np.abs(ribs[:, 1, 0] - ribs[:, 0, 0]) < 1e-9
    lengths = np.linalg.norm(ribs[:, 1] - ribs[:, 0], axis=1)
    height = 10.0 + 20.0 / math.tan(math.radians(60.0))
    assert np.allclose(np.sort(lengths[vertical])[-2:], height)
    assert np.allclose(np.sort(lengths[vertical])[:2], 6.0 + 0.5 * height - 5.0)  # the stems
    assert np.allclose(lengths[~vertical], model.rib_length)
    lower, upper = window(model, rows=5, columns=3)
    ribs = lattice_ribs(model, lower, upper)
    vertical = np.abs(ribs[:, 1, 0] - ribs[:, 0, 0]) < 1e-9
    # rows of 3 cells: 4 walls, rows of 2: 3 walls, and 3 stems at each end
    assert vertical.sum() == 3 * 4 + 2 * 3 + 2 * 3
    assert (~vertical).sum() == 6 * 6  # six zigzags as wide as three cells
    with pytest.raises(ValueError, match="no whole rib"):
        lattice_ribs(model, [0.0, 0.0], [1.0, 1.0])


@pytest.mark.parametrize("rows, columns", [(1, 1), (5, 3)])
def test_pieces_against_shapely(rows, columns):
    """The mesh of a piece has the area of the ribs closed by a disc of the radius (buffers out
    and in), its grips at the ends of its box."""
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    model = bow_tie()
    lower, upper = window(model, rows=rows, columns=columns)
    ribs = lattice_ribs(model, lower, upper)
    piece = rib_piece(ribs, 4.0, lower=lower, upper=upper, corner_radius=1.0, depth=2.0)
    mesh = section_mesh(piece, size=1.2, phases="solid", order=2)
    longer = []  # the stems, on into the grips
    for a, b in ribs:
        a, b = (a, b) if a[1] < b[1] else (b, a)
        down = np.array([0.0, 10.0 * (a[1] < lower[1] + 1e-6)])
        up = np.array([0.0, 10.0 * (b[1] > upper[1] - 1e-6)])
        longer.append(LineString([a - down, b + up]).buffer(2.0, quad_segs=128))
    closed = unary_union(longer).buffer(1.0, quad_segs=128).buffer(-1.0, quad_segs=128)
    exact = closed.intersection(shapely.box(-1e3, lower[1], 1e3, upper[1])).area
    assert mesh.areas().sum() == pytest.approx(exact, rel=1e-4)
    assert mesh.lower[1] == pytest.approx(lower[1]) and mesh.upper[1] == pytest.approx(upper[1])
    assert mesh.lower[0] < lower[0] - 2.0 and mesh.upper[0] > upper[0] + 2.0
    for side in (0, 1):
        held = mesh.nodes[mesh.side_nodes(1, side)]
        assert np.ptp(held[:, 0]) == pytest.approx(4.0 + 20.0 * (columns - 1), abs=1e-6)


def test_pieces_refused():
    ribs = np.array([[[0.0, 0.0], [0.0, 10.0]]])
    with pytest.raises(ValueError, match="positive thickness"):
        rib_piece(ribs, 0.0, lower=[-5.0, 0.0], upper=[5.0, 10.0])
    with pytest.raises(ValueError, match="beyond the sides"):
        rib_piece(ribs, 1.0, lower=[5.0, 0.0], upper=[9.0, 10.0])
    with pytest.raises(ValueError, match="pull"):
        rib_piece(ribs, 1.0, lower=[-5.0, 0.0], upper=[5.0, 10.0], pull=2)
