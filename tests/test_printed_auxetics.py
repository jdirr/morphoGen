"""The printed bow-tie cells of Giorleo et al. (2026) (morphogen.validation.printed_auxetics):
their drawing, the marks read on their photographs, and the ratios between marks."""

import math

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.homogenization.plane_specimens import PlaneCell, PlaneSpecimen
from morphogen.printing.lined_walls import Lining
from morphogen.validation import printed_auxetics as pa

UNIT = Material(young=1.0, poisson=pa.POISSON)


def test_the_tests():
    """The tables: nine cells with each reinforcement, three cells in eight conditions."""
    assert len(pa.SINGLE_CELLS) == 18 and len(pa.COMPARED) == 24
    assert len({(t.cell, t.reinforcement) for t in pa.SINGLE_CELLS}) == 18
    found = {(t.cell, t.reinforcement): t for t in pa.SINGLE_CELLS}
    assert found[(30.0, 70.0), "continuous"].stiffness == (39, 1.8)
    assert found[(40.0, 80.0), "short"].ratio == (-0.03, 0.0)
    rows = {(t.cell, t.rows, t.reinforcement): t for t in pa.COMPARED}
    assert rows[(30.0, 70.0), 5, "continuous"].ratio == (-0.22, 0.010)
    assert rows[(20.0, 60.0), 5, "plain, crossed"].gain is None


@pytest.mark.parametrize("cell", pa.THREE)
def test_the_drawing(cell):
    """The dimensions of the drawing: the width, the apexes 10 mm apart, the height of the side
    walls, within the ribs of the lattice."""
    width, angle = cell
    lattice = pa.bow_tie(width, angle)
    height = 10.0 + width / math.tan(math.radians(angle))
    assert lattice.period[0] == pytest.approx(width)
    assert lattice.ratio * lattice.rib_length == pytest.approx(height)
    # two rows: twice the side walls, less the two depths of the re-entrant corners
    assert lattice.period[1] == pytest.approx(height + 10.0)
    body = pa.specimen(*cell, size=1.5)
    assert body.mesh.size[1] == pytest.approx(height + 2.0 * pa.FREE_STEM)
    solid = np.ptp(body.mesh.nodes[:, 0])
    assert solid == pytest.approx(width + pa.WALL, abs=1e-3)
    assert body.period == pytest.approx(lattice.period[1])
    m = body.marks
    assert m.upper[1, 0] - m.upper[0, 0] == pytest.approx(width)
    assert m.above[0, 1] - m.below[0, 1] == pytest.approx(10.0)
    assert m.upper[0, 1] - m.lower[0, 1] == pytest.approx(height)


def test_marks():
    """Uniform strains between any marks; insets; what is refused."""
    marks = pa.PHOTOGRAPHS[-1].marks
    stretch = np.array([0.02, 0.05])
    across, along = marks.strains(lambda p: p * stretch)
    # (the marks are not quite level: their length turns a little)
    assert across == pytest.approx(0.02, abs=1e-4) and along == pytest.approx(0.05, abs=1e-4)
    assert marks.shifted([1.0, 2.0]).strains(lambda p: p * stretch)[1] == pytest.approx(along)
    with pytest.raises(ValueError, match="single cell"):
        marks.inset(1.0, 1.0, 1.0)
    single = pa.Marks([(-10, 9), (10, 9)], [(-10, -9), (10, -9)], [(0, 5)], [(0, -5)])
    moved = single.inset(1.0, 2.0, 0.5)
    assert np.allclose(moved.upper, [(-9, 7), (9, 7)])
    assert np.allclose(moved.lower, [(-9, -7), (9, -7)])
    assert np.allclose([moved.above[0], moved.below[0]], [(0, 5.5), (0, -5.5)])
    with pytest.raises(ValueError, match="one corner more"):
        pa.Marks([(0, 1)], [], [(0, 0)], [(0, 0)])


def test_the_photographs():
    """The marks lie inside the corners and outside the apexes, by a millimetre or so."""
    mean, spread = pa.mark_insets()
    assert np.allclose(mean, [0.89, 1.31, 1.32], atol=0.01)
    assert np.allclose(spread, [0.52, 0.51, 0.45], atol=0.01)
    assert all(np.all(p.insets > 0.0) for p in pa.PHOTOGRAPHS)
    single, rows = pa.PHOTOGRAPHS[2], pa.PHOTOGRAPHS[-1]
    assert single.readings[0].ratio == pytest.approx(-0.139, abs=1e-3)
    assert single.readings[0].period_ratio is None
    assert rows.readings[0].period_ratio == pytest.approx(-0.213, abs=1e-3)


def test_single_cells_against_another_code():
    """On the axes, at small strains: the ratio and the stiffness (N/mm for 1 MPa) that a code with
    nothing in common finds, on the outline closed by shapely and meshed by Triangle. It rounds
    the outer corners by 1 mm and not by 2 mm, which accounts for 1 to 2 % of the stiffness."""
    other = ((-0.210, 0.0671), (-0.104, 0.0219), (-0.039, 0.0104))
    for cell, (ratio, stiffness) in zip(pa.THREE, other, strict=True):
        body = pa.specimen(*cell, size=1.2)
        pulled = PlaneSpecimen(body.mesh, UNIT).elongate(1.0)
        assert body.ratio(pulled) == pytest.approx(ratio, abs=2e-3)
        assert pulled.stiffness[0] == pytest.approx(stiffness, rel=0.02)
        begun = PlaneSpecimen(body.mesh, UNIT).elongate(1e-3, large=True)
        assert body.ratio(begun) == pytest.approx(body.ratio(pulled), abs=1e-4)


def test_the_ratio_depends_on_the_marks():
    """The corner marks of the cell of 20 mm moved by 1.5 mm along its side walls: about half the
    ratio."""
    body = pa.specimen(20.0, 60.0, size=1.2)
    pulled = PlaneSpecimen(body.mesh, UNIT).elongate(1.0)
    lower = body.ratio(pulled, body.marks.inset(0.0, 1.5, 0.0))
    assert lower / body.ratio(pulled) == pytest.approx(0.53, abs=0.05)


def test_the_photographs_against_the_model():
    """At a quarter of strain between its marks, the cell of 30 mm follows its photograph; that of
    20 mm widens half as much again as the model."""
    for index, within in ((3, True), (2, False)):
        photo = pa.PHOTOGRAPHS[index]
        body = pa.specimen(*photo.cell, size=1.5)
        pulled = PlaneSpecimen(body.mesh, UNIT).elongate([0.01, 1.5, 3.5], large=True)
        reading = photo.readings[0]
        found = body.ratio_at(pulled, reading.along, photo.marks.shifted(body.centre))
        assert (abs(found - reading.ratio) < 2.0 * reading.error) == within
        if not within:
            assert reading.ratio / found == pytest.approx(1.45, abs=0.15)
    with pytest.raises(ValueError, match="covers strains"):
        body.interval_ratio(pulled, interval=(0.1, 0.9))
    assert -0.21 < body.interval_ratio(pulled) < -0.16


def test_five_rows_and_the_infinite_lattice():
    """The central cell of five rows has the ratio of a cell of the infinite lattice, and a
    period of the lattice strains less than its apexes."""
    body = pa.specimen(30.0, 70.0, rows=5, columns=3, size=1.8)
    pulled = PlaneSpecimen(body.mesh, UNIT).elongate(1.0)
    lattice = pa.periodic_cell(30.0, 70.0, size=1.2)
    infinite = PlaneCell(lattice.mesh, UNIT)
    assert body.ratio(pulled) == pytest.approx(lattice.ratio(infinite), abs=3e-3)
    m = lattice.marks
    pairs = np.stack([m.upper, m.lower]), np.array([m.below[0], m.above[0]])
    assert lattice.ratio(infinite) == pytest.approx(infinite.poisson(*pairs), rel=1e-4)
    assert infinite.moduli()["nu21"] == pytest.approx(-0.211, abs=0.003)
    with pytest.raises(ValueError, match="rows"):
        pa.specimen(30.0, 70.0, rows=3, columns=3)


def test_the_filament():
    """The modulus of the data sheet along the fibres, the composite cylinders across, and paths
    that fit in the walls."""
    ply = pa.glass_filament(matrix=350.0)
    q = ply.Q()
    assert 1.0 / np.linalg.inv(q)[0, 0] == pytest.approx(21000.0)
    assert 1.0 / np.linalg.inv(q)[1, 1] == pytest.approx(800.0, rel=0.02)
    lining = Lining(**pa.LINING)
    assert 0.5 * (lining.offset + lining.reach) == pytest.approx(0.93)
    assert lining.reach < 0.5 * pa.WALL
