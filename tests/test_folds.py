"""The folds of triangulated surfaces ironed out on an exact one, and triangles that cross."""

import numpy as np
import pytest

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.mesh.distance import is_closed
from morphogen.mesh.folds import (
    INNER,
    _cost,
    _Ironing,
    _patch_cost,
    crossings,
    folds,
    ironed,
)
from morphogen.mesh.surface import SurfaceMesh, surface_mesh

TETRAHEDRON = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])


def rods(x, blend=0.15):
    """Three rods that meet, their function negative inside and their corners rounded."""
    parts = []
    for start, end, radius in (((-3, 0, 0), (3, 0, 0), 0.6), ((-2, -2, 0), (2, 2, 0), 0.5),
                               ((0, 0, -2), (1.5, 0, 2), 0.5)):  # fmt: skip
        p, d = np.array(start, dtype=float), np.subtract(end, start).astype(float)
        t = np.clip((x - p) @ d / (d @ d), 0, 1)
        parts.append(np.linalg.norm(x - p - t[:, None] * d, axis=1) - radius)
    return -blend * np.log(np.exp(-np.array(parts) / blend).sum(axis=0))


@pytest.fixture(scope="module")
def junction():
    """Their surface in triangles too coarse for its valleys."""
    h, shape = 0.3, (26, 22, 22)
    size = h * np.array(shape)
    grid = Grid(Domain(size=tuple(size), origin=tuple(-size / 2), periodic=False), shape)
    axes = [o + (np.arange(n) + 0.5) * h for n, o in zip(shape, grid.origin, strict=True)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return surface_mesh(VoxelImage.from_grid(rods(points).reshape(shape), grid, name="rods"))


def test_the_folds_of_a_cube_are_its_edges():
    x = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    cube = SurfaceMesh(x, faces)
    assert cube.volume() == pytest.approx(1.0)
    found = folds(cube)
    assert sorted(found.angles) == pytest.approx([0.0] * 6 + [90.0] * 12)
    assert not found.inner[found.angles > 1].any()
    hollow = folds(SurfaceMesh(x, faces[:, ::-1]))  # the same seen from inside
    assert hollow.inner[hollow.angles > 1].all()


def test_the_cost_of_a_patch_is_that_of_its_triangles(junction):
    faces = junction.faces[:300].astype(np.int64)
    move = np.random.default_rng(3).uniform(-0.05, 0.05, junction.vertices.shape)
    cost = _cost(junction.vertices + move, faces, 0.2)
    assert cost > 10
    assert _patch_cost(junction.vertices + move, faces, 0.2) == pytest.approx(cost, rel=1e-9)


def test_the_folds_of_a_junction_are_ironed_out_on_its_surface(junction):
    before = folds(junction)
    smooth = ironed(junction, rods, 0.2)
    after = folds(smooth)
    assert before.angles[before.inner].max() > 80
    assert after.angles[after.inner].max() < 50
    assert after.excess().sum() < 0.35 * before.excess().sum()
    assert is_closed(smooth) and not len(crossings(smooth))
    assert np.abs(rods(smooth.vertices)).max() < 0.05 * 0.6
    assert smooth.volume() == pytest.approx(junction.volume(), rel=0.01)


def test_a_surface_without_folds_keeps_its_triangles():
    from scipy.spatial import ConvexHull

    k = np.arange(400) + 0.5
    height, turn = 1 - 2 * k / 400, np.pi * (1 + 5**0.5) * k
    ring = np.sqrt(1 - height**2)
    x = np.stack([ring * np.cos(turn), ring * np.sin(turn), height], axis=1)
    faces = ConvexHull(x).simplices
    normal = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
    faces = np.where(((normal * x[faces].mean(axis=1)).sum(axis=1) > 0)[:, None], faces,
                     faces[:, ::-1])  # fmt: skip
    ball = SurfaceMesh(x, faces)
    assert folds(ball).angles.max() < INNER
    out = ironed(ball, lambda p: np.linalg.norm(p, axis=1) - 1.0, 0.15)
    assert out.faces.shape == ball.faces.shape and (out.vertices == x).all()


def test_triangles_that_cross_are_found_and_taken_apart(junction):
    x = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 3]], dtype=float)
    apart = SurfaceMesh(np.vstack([x, x + 5]), np.vstack([TETRAHEDRON, TETRAHEDRON + 4]))
    assert not len(crossings(apart))  # (the triangles of one touch along their edges)
    through = SurfaceMesh(np.vstack([x, x + 0.3]), np.vstack([TETRAHEDRON, TETRAHEDRON + 4]))
    found = crossings(through)
    assert len(found) and all((a < 4) != (b < 4) for a, b in found)
    # the corners of the junction moved at random, by a third of its edges
    move = np.random.default_rng(1).uniform(-0.11, 0.11, junction.vertices.shape)
    work = _Ironing(SurfaceMesh(junction.vertices + move, junction.faces), rods, 0.2)
    assert len(crossings(work.surface())) > 100
    assert work.uncrossed() == 0
    out = work.surface()
    assert not len(crossings(out)) and is_closed(out)


def test_a_surface_that_still_crosses_is_left_as_it_was(junction, monkeypatch, caplog):
    monkeypatch.setattr(_Ironing, "uncrossed", lambda self: 3)
    assert ironed(junction, rods, 0.2, rounds=1) is junction
    assert "3 pairs of triangles" in caplog.text
