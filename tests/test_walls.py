"""The shape of a deposited wall measured on its scan (analysis.walls), against walls whose
faces are known in closed form."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from morphogen.analysis.walls import WallScan, measure_wall
from morphogen.io import read_stl, write_stl
from morphogen.mesh.surface import SurfaceMesh

X = np.linspace(-60.0, 60.0, 241)
Z = np.linspace(0.0, 40.0, 161)


def _scan(right, left) -> WallScan:
    x, z = np.meshgrid(X, Z, indexing="ij")
    return WallScan(X, Z, right(x, z) + 0.0 * x, left(x, z) + 0.0 * x)


def _patch(points, outward):
    """The triangles of a grid of points, turned to look along ``outward``."""
    a, b, c, d = points[:-1, :-1], points[1:, :-1], points[1:, 1:], points[:-1, 1:]
    tri = np.concatenate([np.stack(t, axis=2).reshape(-1, 3, 3) for t in ((a, b, c), (a, c, d))])
    looks = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ np.asarray(outward, float)
    tri[looks < 0] = tri[looks < 0][:, ::-1]
    return tri


def _box(centre, size, step=1.0):
    """The faces of a box standing on z = 0 (its centre in the plane, its three sizes)."""
    (cx, cy), (sx, sy, sz) = centre, size
    out = []
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1)):
        u, v = (k for k in range(3) if k != axis)
        spans = [(-sx / 2, sx / 2), (-sy / 2, sy / 2), (0.0, sz)]
        grids = [np.linspace(*spans[k], max(2, round(np.ptp(spans[k]) / step) + 1)) for k in (u, v)]
        p = np.zeros((len(grids[0]), len(grids[1]), 3))
        p[..., u], p[..., v] = np.meshgrid(*grids, indexing="ij")
        p[..., axis] = spans[axis][1] if sign > 0 else spans[axis][0]
        outward = np.zeros(3)
        outward[axis] = sign
        out.append(_patch(p + np.array([cx, cy, 0.0]), outward))
    return np.concatenate(out)


def _surface(*parts, turn=None) -> SurfaceMesh:
    """The parts on a plate of 200 x 120 mm, 12 mm thick, on a table, turned in space."""
    x, y = np.meshgrid(np.linspace(-100, 100, 81), np.linspace(-60, 60, 49), indexing="ij")
    plate = _patch(np.stack([x, y, 0.0 * x], axis=2), (0, 0, 1))
    table = _patch(np.stack([1.6 * x, 1.6 * y, 0.0 * x - 12.0], axis=2), (0, 0, 1))
    tri = np.concatenate([plate, table, *parts]).reshape(-1, 3)
    if turn is not None:
        tri = turn.apply(tri) + np.array([12.0, -7.0, 300.0])
    return SurfaceMesh(tri, np.arange(len(tri)).reshape(-1, 3))


def test_a_plain_wall_turned_in_space(tmp_path):
    turn = Rotation.from_euler("zyx", [0.7, -0.4, 1.1])
    surface = _surface(_box((0.0, 0.0), (120.0, 5.0, 45.0), 0.4), turn=turn)
    wall = measure_wall(surface)
    measures = wall.summary()
    assert measures["height"] == pytest.approx(45.0, abs=1e-6)
    assert measures["length"] == pytest.approx(120.0, abs=1.0)
    assert measures["volume"] == pytest.approx(120.0 * 5.0 * (45.0 - 3.0), rel=0.02)
    for name in ("thickness", "p5", "p95", "foot", "top", "tension_low", "tension_high",
                 "bending_low", "bending_high", "machined"):  # fmt: skip
        assert measures[name] == pytest.approx(5.0, abs=1e-6), name
    assert measures["waviness"] < 1e-6 and measures["coverage"] == 1.0
    assert measures["share"] == pytest.approx(1.0)
    along, across, up = wall.axes
    np.testing.assert_allclose(up, turn.apply([0, 0, 1]), atol=1e-9)
    assert abs(along @ turn.apply([1, 0, 0])) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(np.cross(along, across), up, atol=1e-9)
    np.testing.assert_allclose(wall.origin, [12.0, -7.0, 300.0], atol=0.6)
    # the same through a file, to the precision of its numbers
    write_stl(tmp_path / "wall.stl", surface)
    again = measure_wall(read_stl(tmp_path / "wall.stl"))
    assert np.nanmean(again.thickness) == pytest.approx(5.0, abs=1e-4)


def test_what_stands_beside_the_wall_is_left_out():
    """A post beyond the end, a stud beside the wall and a hole in a face change nothing."""
    wall = _box((0.0, 0.0), (120.0, 5.0, 45.0), 0.4)
    alone = measure_wall(_surface(wall)).summary()
    centres = wall.mean(axis=1)
    hole = (centres[:, 1] > 2.4) & (np.hypot(centres[:, 0] - 10.0, centres[:, 2] - 20.0) < 2.0)
    post, stud = _box((88.0, 1.0), (10.0, 8.0, 60.0)), _box((-20.0, 30.0), (6.0, 6.0, 8.0))
    crowded = measure_wall(_surface(wall[~hole], post, stud))
    measures = crowded.summary()
    assert 0.99 < measures["coverage"] < 1.0
    for name in ("height", "thickness", "bending_low", "machined"):
        assert measures[name] == pytest.approx(alone[name], abs=1e-5), name
    assert np.ptp(crowded.along) < 91.0


def test_equivalent_thickness():
    """A wall that thickens from a to b with the height: across its layers the harmonic means
    in closed form, the two bounds together; along them, the means of t and of t³."""
    a, b = 4.0, 8.0
    x, z = np.linspace(-60, 60, 41), (np.arange(4000) + 0.5) / 4000 * 40.0
    t = np.broadcast_to(a + (b - a) * z / 40.0, (41, 4000))
    wall = WallScan(x, z, 0.5 * t, -0.5 * t)
    tension = (b - a) / np.log(b / a)
    bending = ((a**-2 - b**-2) / (2.0 * (b - a))) ** (-1.0 / 3.0)
    assert wall.equivalent_thickness("tension") == pytest.approx((tension, tension), rel=1e-6)
    assert wall.equivalent_thickness("bending") == pytest.approx((bending, bending), rel=1e-6)
    cube = ((b**4 - a**4) / (4.0 * (b - a))) ** (1.0 / 3.0)
    along = wall.equivalent_thickness("bending", "along")
    assert along == pytest.approx((cube, cube), rel=1e-6)
    assert wall.equivalent_thickness("tension", "along") == pytest.approx((6.0, 6.0), rel=1e-6)
    np.testing.assert_allclose(wall.profile(), t[0])
    # thick and thin squares: the bounds part, about the exact geometric mean of a
    # checkerboard (Keller 1964, Dykhne 1970)
    x = z = np.arange(64) + 0.5
    board = np.where((np.add.outer(x // 8, z // 8) % 2) == 0, 2.0, 8.0)
    low, high = WallScan(x, z, board, 0.0 * board).equivalent_thickness("tension")
    assert low == pytest.approx(3.2) and high == pytest.approx(5.0)
    assert low < np.sqrt(2.0 * 8.0) < high


def test_waviness():
    """Waves up the wall on a tilted and bowed face: the form is taken off, the rms and the
    correlation length of a sine found; a face measured outwards either way."""
    amplitude, wave = 0.3, 4.0
    form = lambda x, z: 0.02 * z - 1e-3 * x + 2e-4 * x**2  # noqa: E731
    waves = lambda z: amplitude * np.sin(2.0 * np.pi * z / wave)  # noqa: E731
    wall = _scan(lambda x, z: 2.5 + form(x, z) + waves(z), lambda x, z: -2.5 + form(x, z))
    right, left = wall.waviness("right"), wall.waviness("left")
    assert right["rms"] == pytest.approx(amplitude / np.sqrt(2.0), rel=0.02)
    assert right["up"] == pytest.approx(np.arccos(0.2) / (2.0 * np.pi) * wave, rel=0.02)
    assert np.isnan(right["along"])  # the crests run along the whole wall
    assert left["rms"] < 1e-12
    mirror = _scan(lambda x, z: 2.5 + 0.0 * x, lambda x, z: -2.5 - waves(z))
    np.testing.assert_allclose(mirror.residual("left"), wall.residual("right"), atol=1e-9)


def test_correlation_length_of_a_random_face():
    """A Gaussian field smoothed over s has the correlation exp(-r²/4s²), 0.2 at
    2 s sqrt(ln 5), also where a tenth of its points are missing."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(1)
    s, cell = 6.0, 0.5
    field = gaussian_filter(rng.standard_normal((1600, 800)), s, mode="wrap")
    field *= 0.3 / field.std()
    field[rng.random(field.shape) < 0.1] = np.nan
    x, z = cell * np.arange(1600), cell * np.arange(800)
    waves = WallScan(x, z, 2.5 + field, np.full(field.shape, -2.5)).waviness("right", degree=0)
    assert waves["rms"] == pytest.approx(0.3, rel=0.01)
    expected = 2.0 * s * cell * np.sqrt(np.log(5.0))
    assert waves["along"] == pytest.approx(expected, rel=0.08)
    assert waves["up"] == pytest.approx(expected, rel=0.08)


def test_machined_plate():
    """The plate inside a leaning wall with waves on one face: between the bottom of the
    waves and the other face, measured across it."""
    lean, turn, amplitude = 0.1, -0.02, 0.4
    wall = _scan(
        lambda x, z: 2.5 + lean * z + turn * x + amplitude * np.cos(2.0 * np.pi * z / 4.0),
        lambda x, z: -2.5 + lean * z + turn * x,
    )
    plate = wall.machined()
    assert plate["lean"] == pytest.approx(lean, abs=1e-6)
    assert plate["turn"] == pytest.approx(turn, abs=1e-6)
    expected = (5.0 - amplitude) / np.sqrt(1.0 + lean**2 + turn**2)
    assert plate["thickness"] == pytest.approx(expected, rel=1e-6)
    assert plate["share"] == pytest.approx(expected / np.mean(wall.thickness), rel=1e-6)
    # one mark, cut 2 mm into a crest and so 1.2 mm below the troughs, thins the plate by as
    # much; it is left out with one point in a thousand
    right = wall.right.copy()
    right[100, 80] -= 2.0
    marked = WallScan(X, Z, right, wall.left)
    assert marked.machined()["thickness"] == pytest.approx(expected - 1.2, abs=0.02)
    assert marked.machined(0.999)["thickness"] == pytest.approx(expected, abs=0.02)
    # a wall that bows more than its thickness holds no plate
    bow = _scan(lambda x, z: 1.0 + 4e-3 * x**2, lambda x, z: -1.0 + 4e-3 * x**2)
    assert bow.machined()["thickness"] == 0.0


def test_errors():
    flat = np.ones((4, 5))
    with pytest.raises(ValueError, match="as the grid"):
        WallScan(np.arange(4), np.arange(4), flat, 0.0 * flat)
    with pytest.raises(ValueError, match="two faces are seen"):
        WallScan(np.arange(4), np.arange(5), flat, np.nan * flat)
    wall = WallScan(np.arange(4), np.arange(5), flat, 0.0 * flat)
    with pytest.raises(ValueError, match="'tension' or 'bending'"):
        wall.equivalent_thickness("shear")
    with pytest.raises(ValueError, match="'up' or 'along'"):
        wall.equivalent_thickness("tension", "across")
    with pytest.raises(ValueError, match="'right' or 'left'"):
        wall.waviness("top")
    with pytest.raises(ValueError, match="clear"):
        wall.machined(0.2)
    box = _box((0.0, 0.0), (120.0, 5.0, 45.0), 1.0)
    with pytest.raises(ValueError, match="nothing stands"):
        measure_wall(_surface())
    inside_out = SurfaceMesh(box[:, ::-1].reshape(-1, 3), np.arange(3 * len(box)).reshape(-1, 3))
    with pytest.raises(ValueError, match="look into the wall"):
        measure_wall(inside_out, up=(0, 0, 1), foot=0.0)
    with pytest.raises(ValueError, match="smaller than what is left out"):
        measure_wall(_surface(box), margin=60.0)
    with pytest.raises(ValueError, match="triangles larger than the cell"):
        measure_wall(_surface(_box((0.0, 0.0), (120.0, 5.0, 45.0), 30.0)))
    with pytest.raises(ValueError, match="cell > 0"):
        measure_wall(_surface(box), cell=0.0)
