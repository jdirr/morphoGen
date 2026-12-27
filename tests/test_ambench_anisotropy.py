"""The reader of the maps of IN625 of AM Bench 2022
(:mod:`morphogen.validation.ambench_anisotropy`), from a small archive of their form, and the
polycrystals made from them."""

import io
import zipfile

import numpy as np
import pytest

from morphogen.homogenization.crystal import HallPetch
from morphogen.io.ebsd import read_ang
from morphogen.validation import _remote
from morphogen.validation import ambench_anisotropy as aa

HEADER = """# TEM_PIXperUM          1.000000
#
# Phase 1
# MaterialName  \tNickel
# Symmetry              43
# LatticeConstants      3.560 3.560 3.560  90.000  90.000  90.000
#
# GRID: SqrGrid
# XSTEP: 0.500000
# YSTEP: 0.500000
# NCOLS_ODD: {columns}
# NCOLS_EVEN: {columns}
# NROWS: {rows}
#
"""


def _map(rows, columns, width, height, seed):
    """An ``.ang`` file of rectangular grains of ``width`` x ``height`` points, whose cube is
    turned about the axis of the columns."""
    rng = np.random.default_rng(seed)
    y, x = np.divmod(np.arange(rows * columns), columns)
    # five orientations at 18° from each other, the cube coming back after 90°
    angles = np.radians(18.0 * ((2 * (y // height) + x // width) % 5))
    lines = [
        f"  {np.pi / 2:.5f}   {a:.5f}   0.00000 {0.5 * i:12.5f} {0.5 * j:12.5f} {q:.1f}  0.900  0"
        "      1  0.610"
        for a, i, j, q in zip(angles, x, y, 1e5 * rng.random(len(x)), strict=True)
    ]
    # the last line without its end, those before with that of Windows
    return (HEADER.format(rows=rows, columns=columns) + "\r\n".join(lines)).encode()


def test_a_thinned_map_is_the_map_at_the_points_kept(tmp_path):
    data = _map(23, 41, 5, 6, 0)
    (tmp_path / "map.ang").write_bytes(data)
    whole = read_ang(tmp_path / "map.ang", axes="file")
    for size in (1 << 25, 700):  # in one piece, and in pieces that cut lines

        class Pieces(io.BytesIO):
            def read(self, count=-1, size=size):
                return super().read(min(count, size))

        points, steps = aa.thin(Pieces(data), 4)
        assert steps == (2.0, 2.0) and points.shape == (6, 11, 4)
        assert np.allclose(np.degrees(points[..., :3]), whole.euler[::4, ::4])
        assert np.allclose(points[..., 3], 0.9)
    with pytest.raises(ValueError, match="announced"):
        aa.thin(io.BytesIO(data[: len(data) // 2]), 4)
    with pytest.raises(ValueError, match="square"):
        aa.thin(io.BytesIO(data.replace(b"SqrGrid", b"HexGrid")), 4)


def test_intercepts_of_a_brick_wall():
    labels = np.kron(np.arange(200).reshape(10, 20), np.ones((8, 4), dtype=int))
    along, across = aa.intercepts(labels, (0.5, 2.0))
    # the edges of the map are no boundaries: 79 steps for 19 of them, 79 for 9
    assert along == pytest.approx(0.5 * 79 / 19) and across == pytest.approx(2.0 * 79 / 9)


@pytest.fixture
def maps(tmp_path, monkeypatch):
    """The maps of two blocks of columnar grains in an archive on this disk."""
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as whole:
        for block, member in aa.BLOCKS.items():
            inner = io.BytesIO()
            with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as archive:
                for k, plane in enumerate(aa.PLANES):
                    height = 16 if plane == "XY" else 80
                    name = f"{block}/{plane}/stitched/{plane}plane.ang"
                    archive.writestr(name, _map(320, 160, 16, height, k))
                    archive.writestr(f"{block}/{plane}/all tiles/r0c0.ang", b"")
            whole.writestr(member, inner.getvalue())
    read = []

    def nested(url, member, *, block):
        read.append(member)
        with zipfile.ZipFile(outer) as whole:
            return zipfile.ZipFile(io.BytesIO(whole.read(member)))

    monkeypatch.setattr(_remote, "nested", nested)
    return tmp_path / "maps", read


def test_texture_of_the_maps(maps):
    folder, read = maps
    paths = aa.fetch(folder)
    assert len(paths) == 6 and all(p.is_file() for p in paths.values()) and len(read) == 2
    aa.fetch(folder)
    assert len(read) == 2  # nothing is read again
    grains = aa.texture(folder, "XY")
    assert grains.weights.sum() == pytest.approx(1.0)
    # 8 µm wide and 40 µm high, read every 2 µm: the edges of the maps are no boundaries
    wide, high = 2 * 39 / 9, 2 * 79 / 19
    assert grains.lengths == pytest.approx((wide, (high + wide) / 2, 2 * 79 / 3))
    # the axis about which the cubes of a map are turned: the columns of each plane upwards
    for plane, axes in aa.PLANES.items():
        turned = aa.read_map(paths["XY", plane]).grains(10.0)
        from morphogen.orientations import euler_to_matrix

        g = euler_to_matrix(turned.orientations) @ np.array(axes, dtype=float)
        still = np.abs(g).max(axis=1) > 1 - 1e-4  # the axes of the block along an edge
        assert still.all(axis=0).sum() == 1


def test_bounds_and_polycrystal(maps):
    """Crystals whose cubes are along the axes of the block: Young's modulus of the edge of a
    cube, and the yield of its Schmid law between the bounds."""
    cube = aa.Texture(np.eye(3)[None], np.ones(1), (4.0, 4.0, 20.0))
    size = HallPetch(200.0, cube.lengths)
    for found in aa.bounds(cube, 0, 100.0), aa.bounds(cube, 90, 100.0):
        assert found == pytest.approx((100 * 6**0.5,) * 2)
    lower, upper = aa.bounds(cube, 90, 100.0, size)
    assert lower == pytest.approx(upper) and lower > 100 * 6**0.5
    modulus, stress = aa.tension(cube, "X", 100.0, size, count=3, side=3)
    c11, c12, _ = aa.STIFFNESS
    assert modulus == pytest.approx(c11 - 2 * c12**2 / (c11 + c12), rel=1e-3)
    viscous = 10.0 * (1e-3 * 6**0.5 / 8) ** (1 / 15) * 6**0.5
    assert stress == pytest.approx(lower + viscous, rel=0.02)


def test_the_tension_and_the_compression_disagree_on_the_strong_direction():
    ratios = np.array(list(aa.asymmetry()))
    assert ratios[0] == pytest.approx([1.142, 0.987, 1.059], abs=1e-3)
    assert np.all(ratios[:, 0] > 1.13) and np.all(ratios[:, 1] < 1.0)
