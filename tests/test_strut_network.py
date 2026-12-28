"""The struts found in an image (``analysis.strut_network``), on images of struts that are known."""

import math

import numpy as np
import pytest

from morphogen.analysis.strut_network import strut_network
from morphogen.image import VoxelImage

pytest.importorskip("skimage")


def _rods(shape, rods):
    """The voxels within the radius of segments (start, end, radius), in voxels."""
    x = np.stack(np.indices(shape), axis=-1) + 0.5
    solid = np.zeros(shape, dtype=np.uint8)
    for start, end, radius in rods:
        p, d = np.asarray(start, float), np.subtract(end, start).astype(float)
        t = np.clip((x - p) @ d / (d @ d), 0, 1)
        solid |= np.linalg.norm(x - p - t[..., None] * d, axis=-1) < radius
    return solid


def _lattice(cells=2, pitch=20, radius=3.0, beyond=9):
    """A cubic lattice of nodes at half a pitch from the faces of the box, its struts ``beyond`` the
    box (cut by it), or between its nodes alone (None)."""
    n = cells * pitch
    at = [pitch * (k + 0.5) for k in range(cells)]
    low, high = (at[0], at[-1]) if beyond is None else (-beyond, n + beyond)
    rods = []
    for a in at:
        for b in at:
            rods += [((low, a, b), (high, a, b), radius), ((a, low, b), (a, high, b), radius),
                     ((a, b, low), (a, b, high), radius)]  # fmt: skip
    return _rods((n,) * 3, rods)


def test_a_cubic_lattice():
    """The nodes, the struts, their lengths and their radii."""
    net = strut_network(VoxelImage(_lattice(beyond=None), spacing=(0.5,) * 3))
    assert net.n_nodes == 8 and net.n_struts == 12
    assert net.coordination().tolist() == [3] * 8
    near = np.round(net.nodes / 10 - 0.5)
    assert sorted(map(tuple, near.astype(int).tolist())) == sorted(np.ndindex(2, 2, 2))
    # within two voxels, less than the radius of the struts, of the centres
    np.testing.assert_allclose(net.nodes, 10 * (near + 0.5), atol=1.0)
    np.testing.assert_allclose(net.lengths, 10.0, rtol=0.1)
    np.testing.assert_allclose(net.radii, 1.5, rtol=0.1)
    # the struts that a face cuts are free ends, and go
    assert strut_network(_lattice()).n_struts == 12


def test_the_struts_kept_on_two_faces():
    """With the faces of one axis kept, the struts that reach them end on them."""
    net = strut_network(_lattice(), keep=("x-", "x+"))
    assert net.n_nodes == 16 and net.n_struts == 20
    ends = net.nodes[net.coordination() == 1]
    assert sorted(np.round(ends[:, 0]).astype(int).tolist()) == [0] * 4 + [40] * 4
    with pytest.raises(ValueError, match="keep"):
        strut_network(_lattice(), keep=("top",))


def test_the_sections_from_a_blurred_image():
    """A blur spreads the solid of a thin strut: the share of the voxels, counted around the
    thresholded strut too, gives its section, which the threshold alone misses."""
    from scipy.ndimage import gaussian_filter

    sharp = _rods((60, 30, 30), [((-9, 15, 15), (69, 15, 15), 2.0)])
    blurred = gaussian_filter(sharp.astype(float), 1.5, mode="nearest")
    options = {"keep": ("x-", "x+"), "merge": 0}
    thresholded = blurred > 0.1
    net = strut_network(thresholded, content=blurred, reach=4, **options)
    assert net.n_struts == 1
    section = sharp[30].sum()
    assert math.pi * net.radii[0] ** 2 == pytest.approx(section, rel=0.02)
    plain = strut_network(thresholded, **options)
    assert math.pi * plain.radii[0] ** 2 > 2 * section


def test_close_nodes_are_one_and_a_bent_strut_is_one():
    """Four struts that meet by pairs at two points, some 10 voxels apart, and a bent strut: one
    node with a longer ``merge``, two without; the bend is no node, and the pieces follow it."""
    rods = [((-9, -19, 10), (30, 20, 10), 2.0), ((-9, 59, 10), (30, 20, 10), 2.0),
            ((36, 20, 10), (75, -19, 10), 2.0), ((36, 20, 10), (75, 59, 10), 2.0),
            ((30, 20, 10), (36, 20, 10), 2.0)]  # fmt: skip
    solid = _rods((66, 40, 20), rods)
    faces = ("x-", "x+")
    two = strut_network(solid, keep=("x-", "x+", "y-", "y+"), merge=0)
    assert two.n_struts == 5 and np.sort(two.coordination()).tolist() == [1] * 4 + [3] * 2
    one = strut_network(solid, keep=("x-", "x+", "y-", "y+"), merge=14.0)
    assert one.n_struts == 4 and one.coordination().max() == 4 and one.info["merged"] == 1

    bent = _rods((60, 40, 20), [((-9, 8, 10), (30, 30, 10), 2.0), ((30, 30, 10), (69, 8, 10), 2.0)])
    net = strut_network(bent, keep=faces)
    assert net.n_struts == 1
    straight = np.linalg.norm(np.diff(net.nodes, axis=0))
    assert net.lengths[0] == pytest.approx(2 * math.hypot(30, 30 * 22 / 39), rel=0.03)
    assert net.lengths[0] > 1.1 * straight
    points, pairs, _, owner = net.pieces(6)
    assert (owner == 0).all() and points[:, 1].max() == pytest.approx(30, abs=2.0)
    drawn = np.linalg.norm(points[pairs[:, 1]] - points[pairs[:, 0]], axis=1).sum()
    assert drawn == pytest.approx(net.lengths[0], rel=0.03)


def test_the_frame_keeps_the_volume_and_the_stiffness():
    """The pieces hold the volume of the solid, that of the nodes shared between the ends that enter
    them. The frame of a straight strut has its stiffness."""
    from morphogen.lattices.nonlinear import NonlinearFrame

    solid = _lattice()
    net = strut_network(solid, keep=("x-", "x+", "y-", "y+", "z-", "z+"))
    for number in (1, 3):
        points, pairs, radii, owner = net.pieces(number)
        lengths = np.linalg.norm(points[pairs[:, 1]] - points[pairs[:, 0]], axis=1)
        volume = (math.pi * radii**2 * lengths).sum()
        assert volume == pytest.approx(solid.sum(), rel=0.03)
        assert set(owner) == set(range(net.n_struts))
    with pytest.raises(ValueError, match="pieces"):
        net.pieces(0)

    bar = _rods((40, 16, 16), [((-9, 8, 8), (49, 8, 8), 3.0)])
    frame = strut_network(bar, keep=("x-", "x+")).frame(210.0, pieces=4)
    solver = NonlinearFrame(frame, elements=1, joints="none")
    first, last = np.argmin(frame.nodes[:, 0]), np.argmax(frame.nodes[:, 0])
    length = np.ptp(frame.nodes[:, 0])
    fixed = {solver.dof(first, c): 0.0 for c in range(6)}
    fixed |= {solver.dof(last, c): 0.0 for c in range(1, 6)}
    path = solver.path(fixed, {solver.dof(last, 0): length}, 1e-4, steps=1)
    assert path.force[-1] / length / 1e-4 == pytest.approx(210.0 * bar[20].sum(), rel=0.02)
