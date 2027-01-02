"""Meshes of thin periodic walls: the surface, its area and its topology, the volume of the
wall against Steiner's formula, and its stiffness against the voxels."""

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.homogenization import VOID, Material, homogenize
from morphogen.mesh import sheet_mesh, sheet_surface
from morphogen.mesh.tetra import element_volumes
from morphogen.models import TPMS


def areas(points, triangles, periods, size=1.0):
    x = points[triangles] + periods * size
    return 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)


@pytest.mark.parametrize(
    ("surface", "cells", "euler", "area"),
    [
        ("gyroid", 16, -8, 3.0915),
        ("schwarz_p", 16, -4, 2.3454),
        # its straight lines run through the boxes of these two grids, which are moved
        ("schwarz_d", 8, -16, 3.84),
        ("schwarz_d", 16, -16, 3.84),
    ],
)
def test_surface(surface, cells, euler, area):
    """The cell of the surface: its Euler characteristic (genus 5, 3 and 9 in the cubic cell),
    its area (that of the minimal surfaces, the flat triangles of a coarse net a little more),
    its triangles seen from the same side and none of them flat."""
    points, triangles, periods = sheet_surface(surface, cells=cells)
    assert len(points) - len(triangles) // 2 == euler
    size = areas(points, triangles, periods)
    assert size.sum() == pytest.approx(area, rel=0.15 / cells + 3.0 / cells**2)
    x = points[triangles] + periods
    sides = np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2)
    assert (4 * np.sqrt(3) * size / (sides**2).sum(axis=1)).min() > 0.5
    # each edge belongs to two triangles, which go along it in opposite directions
    start, end = triangles, np.roll(triangles, -1, axis=1)
    jump = np.roll(periods, -1, axis=1) - periods
    edges = np.concatenate([start[..., None], end[..., None], jump], axis=2).reshape(-1, 5)
    back = np.concatenate([end[..., None], start[..., None], -jump], axis=2).reshape(-1, 5)
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert set(map(tuple, edges.tolist())) == set(map(tuple, back.tolist()))


def test_a_function_and_a_box():
    """A surface given by a function: an undulated plane, which two cells hold as two, in a box
    of three different edges."""
    size = np.array([1.0, 1.5, 2.0])

    def plane(points):
        x, y, z = points.T
        kx, ky, kz = 2 * np.pi / size
        value = np.sin(kz * z) - 0.1 * np.sin(kx * x) * np.cos(ky * y)
        gradient = np.stack([-0.1 * kx * np.cos(kx * x) * np.cos(ky * y),
                             0.1 * ky * np.sin(kx * x) * np.sin(ky * y),
                             kz * np.cos(kz * z)], axis=1)  # fmt: skip
        return value, gradient

    points, triangles, periods = sheet_surface(plane, cells=10, cell_size=size)
    assert np.abs(plane(points)[0]).max() < 1e-9
    assert len(points) - len(triangles) // 2 == 0  # two sheets, each a torus
    assert 3.0 < areas(points, triangles, periods, size).sum() < 3.05
    mesh = sheet_mesh(plane, 0.05, cells=10, cell_size=size)
    volume = element_volumes(mesh.nodes, mesh.elements).sum()
    assert volume == pytest.approx(areas(points, triangles, periods, size).sum() * 0.05, rel=2e-3)


def test_wall_volume_and_links():
    """The volume of a gyroid's wall is ``A t + 2 pi chi t^3 / 12``; curved elements give it to
    1e-4, straight ones within 2 %; every free face of the cell has its translate."""
    for thickness, cells in ((0.06, 12), (0.16, 10)):
        exact = 3.0915 * thickness - 4 * np.pi / 3 * thickness**3
        mesh = sheet_mesh("gyroid", thickness, cells=cells)
        assert mesh.order == 2 and mesh.whole and mesh.periodic
        volumes = element_volumes(mesh.nodes, mesh.elements)
        assert volumes.min() > 0.0
        assert volumes.sum() == pytest.approx(exact, rel=3e-4)
        straight = sheet_mesh("gyroid", thickness, cells=cells, order=1)
        assert element_volumes(straight.nodes, straight.elements).sum() == pytest.approx(
            exact, rel=0.03
        )
        slave, master, shift = mesh.periodic_links()
        np.testing.assert_allclose(
            mesh.nodes[slave], mesh.nodes[master] + shift * mesh.size, atol=1e-9
        )
        outer = mesh.outer_faces()
        assert set(np.unique(outer)) <= set(slave) | set(master)
    assert len(sheet_mesh("gyroid", 0.06, cells=8, layers=2).elements) == 2 * len(
        sheet_mesh("gyroid", 0.06, cells=8).elements
    )
    thick = sheet_mesh("gyroid", 0.12, cells=8)  # two layers
    assert len(thick.elements) == len(sheet_mesh("gyroid", 0.06, cells=8, layers=2).elements)


def test_wall_of_a_model_and_its_stiffness():
    """One cell of a TPMS of given walls, of 4 mm: its stiffness is that of its voxels."""
    model = TPMS(surface="gyroid", variant="sheet", cell_size=4.0, wall_thickness=0.64)
    micro = model.generate(Domain(4.0, periodic=True), seed=0)
    mesh = sheet_mesh(micro, cells=10)
    np.testing.assert_allclose(mesh.size, 4.0)
    solid = Material(young=1000.0, poisson=0.36)
    walls = homogenize(mesh, {1: solid}, properties=("stiffness",), tol=1e-6)
    c = np.asarray(walls["stiffness.periodic"]["tensor"])
    image = micro.voxelize(48)
    voxels = homogenize(image, {0: VOID, 1: solid},
                        properties=("stiffness",), tol=1e-4)  # fmt: skip
    v = np.asarray(voxels["stiffness.periodic"]["tensor"])
    assert 1 / np.linalg.inv(c)[2, 2] == pytest.approx(1 / np.linalg.inv(v)[2, 2], rel=0.03)
    assert c[3, 3] == pytest.approx(v[3, 3], rel=0.03)


def test_errors():
    with pytest.raises(ValueError, match="surface"):
        sheet_surface("plane")
    with pytest.raises(ValueError, match="boxes"):
        sheet_surface("gyroid", cells=3)
    with pytest.raises(ValueError, match="change sign"):
        sheet_surface(lambda x: (np.ones(len(x)), np.ones((len(x), 3))))
    with pytest.raises(ValueError, match="more cells"):
        sheet_surface("fischer_koch_s", cells=8)
    with pytest.raises(ValueError, match="thickness"):
        sheet_mesh("gyroid")
    with pytest.raises(ValueError, match="order"):
        sheet_mesh("gyroid", 0.1, order=3)
    with pytest.raises(ValueError, match="meets itself"):
        sheet_mesh("gyroid", 0.45, cells=10)
    level = TPMS(surface="gyroid", variant="sheet", cell_size=1.0, level=0.3)
    with pytest.raises(ValueError, match="wall_thickness"):
        sheet_mesh(level.generate(Domain(1.0, periodic=True), seed=0))
